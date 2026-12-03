// SPDX-License-Identifier: Apache-2.0
#include "magi2-preview-denoiser.h"

#if defined(LLAMA_SSD_STORE)
#include "magi2-attention.h"
#include "magi2-preview-adapters.h"
#include "magi2-preview-model.h"
#include "magi2-transformer.h"
#include "ggml-alloc.h"
#include "ggml-ssd/gpu/shared-memory.h"
#include "ggml-ssd/gpu/transport.h"
#include "ggml-ssd/gpu/vram-tier-api.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "ssd/compute-graph.h"
#include "ssd/dense-homes.h"
#include "ssd/resident-tensors.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace llama_magi2 {
namespace {
constexpr int64_t phase_count = 3 * preview_head_dim / 8;
constexpr int64_t weight_bands = preview_head_dim / 8;
constexpr int64_t residual_width = preview_hidden * preview_streams;

struct modality_state {
    std::array<ggml_tensor *, 2> sample{}, corrected{};
    std::array<ggml_tensor *, 3> x0{};
};

struct request_tensors {
    ggml_tensor * residual = nullptr;
    ggml_tensor * cond = nullptr, * uncond = nullptr;
    ggml_tensor * time = nullptr, * clean_time = nullptr;
    ggml_tensor * sin = nullptr, * cos = nullptr;
    llama_magi2_row_order order;
    preview_grouped_prediction prediction{};
    modality_state video, audio;
};

using tensor_context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

tensor_context request_context() {
    tensor_context ctx(ggml_init({64 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!ctx) { throw std::runtime_error("MAGI-2 Preview request metadata allocation failed"); }
    return ctx;
}

request_tensors declare_request_tensors(ggml_context * ctx, const preview_t2v_layout & layout, int32_t steps) {
    const auto f32 = [&](int64_t n, int64_t l = 1) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, l); };
    const auto & seg = layout.segments();
    const int64_t rows = layout.packed_rows(), nv = layout.video_rows(), na = layout.audio_rows();
    const int64_t nu = seg[1].end - seg[1].text_begin;
    request_tensors t;
    t.cond = f32(preview_text_channels, seg[0].end - seg[0].text_begin);
    if (nu) { t.uncond = f32(preview_text_channels, nu); }
    t.time = f32(preview_time_channels);
    t.clean_time = f32(preview_time_channels);
    t.sin = f32(phase_count, rows);
    t.cos = f32(phase_count, rows);
    t.order.grouped_to_original = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    t.order.original_to_grouped = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    t.residual = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, residual_width, rows);
    t.prediction = {f32(preview_video_channels, nv * 2), f32(preview_audio_channels, na * 2)};
    const auto states = [&](modality_state & m, int64_t cols, int64_t count) {
        for (auto & x : m.sample) { x = f32(cols, count); }
        if (steps > 1) {
            for (auto & x : m.corrected) { x = f32(cols, count); }
            for (auto & x : m.x0)        { x = f32(cols, count); }
        }
    };
    states(t.video, preview_video_channels, nv);
    states(t.audio, preview_audio_channels, na);
    return t;
}

void append_copy(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * src, ggml_tensor * dst) {
    ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));
}

llama_diffusion::flow_history history_for(const modality_state & m, size_t step, int order) {
    return {
        order > 0 ? m.corrected[(step - 1) % m.corrected.size()] : nullptr,
        order > 0 ? m.x0[(step - 1) % m.x0.size()] : nullptr,
        order > 1 ? m.x0[(step - 2) % m.x0.size()] : nullptr,
    };
}

void save_step(ggml_context * ctx, ggml_cgraph * gf, const llama_diffusion::flow_step & step,
        const modality_state & m, size_t i) {
    append_copy(ctx, gf, step.next_sample, m.sample[(i + 1) % m.sample.size()]);
    if (step.history.previous_sample) {
        append_copy(ctx, gf, step.history.previous_sample, m.corrected[i % m.corrected.size()]);
        append_copy(ctx, gf, step.history.previous_x0, m.x0[i % m.x0.size()]);
    }
}

struct scheduler_scope {
    ggml_backend_sched_t sched;
    ~scheduler_scope() {
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_reset(sched);
    }
};

struct stream_reservation_scope {
    llama_magi2_preview_model & model;
    explicit stream_reservation_scope(llama_magi2_preview_model & model) : model(model) {
        model.set_dense_reserve_only(true);
    }
    ~stream_reservation_scope() { model.set_dense_reserve_only(false); }
};

struct preview_workspace_error : std::runtime_error {
    using std::runtime_error::runtime_error;
    bool expert_overlap = false;
    preview_workspace_error(const std::string & error, bool expert_overlap)
        : std::runtime_error(error), expert_overlap(expert_overlap) {}
};

struct request_phase {
    llama_ssd_cpu_sink_runtime & runtime;
    ggml_backend_sched_t sched;
    bool completed = false;
    ~request_phase() {
        ggml_backend_sched_synchronize(sched);
        if (!completed) { (void) runtime.phase_complete(false); }
        runtime.release_multihead_workspace();
    }
};
// Only the shared opt-in profile channel inserts these observation fences.
struct phase_profile {
    ggml_backend_sched_t scheduler;
    ggml_backend_t target;
    ssd::telemetry::writer * events;
    size_t step;
    int32_t layer;
    int64_t previous = ggml_time_us();
};

bool phase_eval(ggml_tensor * t, bool ask, void * data) {
    constexpr char prefix[] = "magi2.phase.";
    const auto * name = ggml_get_name(t);
    // GGML propagates names to generated '(view)' and '(copy)' nodes. They
    // are not user-defined stage barriers and would perturb this probe.
    if (std::strncmp(name, prefix, sizeof(prefix) - 1) != 0 || std::strchr(name, ' ')) { return false; }
    if (ask) { return true; }
    auto & p = *static_cast<phase_profile *>(data);
    const auto now = ggml_time_us();
    auto * device = ggml_backend_sched_get_tensor_backend(p.scheduler, t);
    double active = -1.0, scheduled = -1.0, queued = -1.0;
    if (device && device == p.target &&
            ggml_backend_dev_type(ggml_backend_get_device(device)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(device));
        using graph_times = bool (*)(ggml_backend_t, double *, double *, double *);
        const auto times = reinterpret_cast<graph_times>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_graph_times"));
        if (times && !times(device, &active, &scheduled, &queued)) { active = scheduled = queued = -1.0; }
    }
    const auto number = [](double v) { return v < 0 ? std::string("null") : std::to_string(v); };
    const auto recorded = p.events->event("ssd.magi2.graph.phase", "{\"step\":" + std::to_string(p.step) +
        ",\"layer\":" + std::to_string(p.layer) + ",\"phase\":\"" + (name + sizeof(prefix) - 1) +
        "\",\"backend\":\"" + (device == p.target ? "target" : "host_or_other") +
        "\",\"wall_us\":" + std::to_string(now - p.previous) +
        ",\"gpu_command_active_us\":" + number(active) + ",\"driver_schedule_us\":" + number(scheduled) +
        ",\"post_schedule_queue_us\":" + number(queued) + "}");
    if (!recorded) { throw std::runtime_error(recorded.error); }
    p.previous = ggml_time_us();
    return true;
}
} // namespace

size_t preview_request_bytes(const preview_t2v_layout & layout, int32_t steps, ggml_backend_buffer_type_t buft) {
    auto store = request_context();
    (void) declare_request_tensors(store.get(), layout, steps);
    return ggml_backend_alloc_ctx_tensors_from_buft_size(store.get(), buft);
}

bool preview_reclaim_workspace(const std::function<uint64_t()> & shortage,
        const std::function<void()> & release_workspace,
        const std::function<bool(uint64_t)> & return_dense) {
    if (!shortage()) { return true; }
    release_workspace();
    while (const uint64_t missing = shortage()) {
        if (!return_dense(missing)) { return false; }
    }
    return true;
}

ssd::result<ssd::host::allocation_ticket> preview_admit_workspace(
        const std::function<ssd::result<ssd::host::allocation_ticket>()> & acquire,
        const std::function<void()> & release_workspace,
        const std::function<bool(uint64_t)> & return_dense) {
    auto room = acquire();
    const auto shortage = [&] {
        return room || room.code != ssd::status::resource ? uint64_t(0) :
            std::max<uint64_t>(1, room.value.observation().limits_shortage);
    };
    (void) preview_reclaim_workspace(shortage,
        [&] {
            release_workspace();
            room = acquire();
        },
        [&](uint64_t bytes) {
            if (!return_dense(bytes)) { return false; }
            room = acquire();
            return true;
        });
    return room;
}

struct resident_probe {
    llama_ssd_admitted_tensor_set weights;
    uint64_t weights_bytes = 0;
    uint64_t working_bytes = 0;
};

static preview_denoise_stats run_preview_denoiser_impl(
        llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps,
        const preview_replay_inputs & input, const preview_denoise_outputs & output,
        const preview_block_progress & progress, resident_probe * probe) {
    const auto started = ggml_time_us();
    const int64_t rows = layout.packed_rows();
    const int64_t nv = layout.video_rows(), na = layout.audio_rows();
    const auto & segments = layout.segments();
    const int64_t nc = segments[0].end - segments[0].text_begin;
    const int64_t nu = segments[1].end - segments[1].text_begin;
    const size_t n_v = size_t(nv * preview_video_channels), n_a = size_t(na * preview_audio_channels);
    const size_t n_c = size_t(nc * preview_text_channels), n_u = size_t(nu * preview_text_channels);
    if (!sched || !cpu || !target || rows <= 0 || rows > INT32_MAX / preview_routed_heads ||
            (!probe && (!model.materialized() || !input.video || input.video_elements != n_v || !input.audio || input.audio_elements != n_a ||
            !input.cond_text || input.cond_elements != n_c || (n_u && !input.uncond_text) || input.uncond_elements != n_u ||
            !output.video || output.video_elements != n_v || !output.audio || output.audio_elements != n_a))) {
        throw std::invalid_argument("invalid materialized model or MAGI-2 Preview request tensor spans");
    }
    const auto * layout_abi = runtime.layout.abi();
    if (!layout_abi || layout_abi->n_layers != preview_layers - 4 ||
            (target != cpu && !runtime.services.gpu)) {
        throw std::invalid_argument("MAGI-2 Preview must use its native SSD context and requested GPU provider");
    }
    const llama_diffusion::flow_unipc_schedule schedule(preview_training_steps, steps, preview_flow_shift);
    const ggml_backend_buffer_type_t buft = ggml_backend_sched_get_buffer_type(sched, target);
    if (!buft) {
        throw std::invalid_argument("MAGI-2 Preview target is not in the native scheduler");
    }
    const auto note_memory_change = [&] {
        if (runtime.services.host) { (void) runtime.services.host->note_known_memory_change(); }
    };
    const auto parameter = [&](const std::string & name) {
        auto * t = probe ? probe->weights.get(name.c_str()) : model.resident(name.c_str());
        if (!t) { throw std::runtime_error("missing MAGI-2 Preview resident parameter: " + name); }
        return t;
    };
    const auto linear = [&](const char * name) {
        const auto prefix = std::string("pre_adapter.") + name + "_embedder";
        return preview_linear{parameter(prefix + ".weight"), parameter(prefix + ".bias")};
    };
    const preview_pre_weights pre{linear("video"), linear("audio"), linear("text")};
    const preview_post_weights post{
        parameter("post_adapter.final_norm_video.weight"), parameter("post_adapter.final_norm_audio.weight"),
        parameter("post_adapter.final_linear_video.weight"), parameter("post_adapter.final_linear_audio.weight")};
    std::array<preview_block_weights, preview_layers> blocks;
    for (int32_t i = 0; i < preview_layers; ++i) {
        blocks[i] = bind_preview_block(i, parameter);
    }

    // Only the request's latents, residual, conditioning and solver history
    // span graphs. Everything else is ordinary GGML scratch.
    auto store = request_context();
    auto * s = store.get();
    auto t = declare_request_tensors(s, layout, steps);
    const auto persist_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(s, buft);
    const bool is_host = ggml_backend_buft_is_host(buft);
    auto * target_device = ggml_backend_get_device(target);
    const bool charges_host_commit = llama_ssd_device_charges_host_commit(target_device);
    const bool shared_device_memory = ssd::gpu::shares_host_memory(target_device);
    ssd_vram_grouped_pass_memory pending_experts;
    const auto keep_device_room = [&](int32_t layer) {
        if (charges_host_commit) {
            const auto reclaim = model.reclaim_dense_commit(runtime.services);
            if (reclaim.released) {
                note_memory_change();
                LLAMA_LOG_INFO("MAGI-2 WDDM reclaim before layer %d: %zu bytes released at a shared commit shortage of %" PRIu64 "\n",
                    layer, reclaim.released, reclaim.shortage);
            }
            if (reclaim.released < reclaim.shortage && model.stream_ring_bytes() && model.shrink_stream_ring()) {
                note_memory_change();
                LLAMA_LOG_INFO("MAGI-2 WDDM reclaim before layer %d: shrinking the dense ring to %u slots\n",
                    layer, model.stream_ring_weights());
            }
        } else if (shared_device_memory && model.stream_ring_bytes() && runtime.services.host) {
            const auto room = runtime.services.host->measure(0);
            if (room && room.value.shortage()) {
                const auto released = model.give_back_dense(size_t(std::min<uint64_t>(room.value.shortage(), SIZE_MAX)));
                if (released) {
                    note_memory_change();
                    LLAMA_LOG_INFO("MAGI-2 shared memory reclaim before layer %d: %zu bytes released\n", layer, released);
                }
                if (released < room.value.shortage() && model.shrink_stream_ring()) {
                    note_memory_change();
                    LLAMA_LOG_INFO("MAGI-2 shared memory reclaim before layer %d: shrinking the dense ring to %u slots\n",
                        layer, model.stream_ring_weights());
                }
            }
        }
    };
    const auto release_previous_workspace = [&] {
        const auto released = ggml_backend_sched_release_compute_buffers(sched);
        const auto ring = model.release_stream_ring();
        if (released || ring) { note_memory_change(); }
    };
    const auto return_dense = [&](uint64_t bytes) {
        ggml_backend_sched_synchronize(sched);
        const auto released = model.give_back_dense(size_t(std::min<uint64_t>(bytes, SIZE_MAX)));
        if (released) {
            note_memory_change();
            LLAMA_LOG_INFO("MAGI-2 returned %zu optional dense bytes to SSD for request workspace\n", released);
        }
        return released != 0;
    };
    const auto device_shortfall = [&] {
        const auto need = ssd::host::add(persist_bytes, ssd::host::add(model.stream_ring_bytes(),
            ggml_backend_sched_get_buffer_size(sched, target)));
        const auto room = model.device_workspace_room();
        uint64_t missing = need - std::min(need, room);
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(target_device, &free, &total);
        if (total) { missing = std::max(missing, uint64_t(persist_bytes - std::min(persist_bytes, free))); }
        if (charges_host_commit) {
            const llama_dense_commit_request pending{runtime.services.host,
                ssd::host::add(persist_bytes, runtime.services.gpu_reserve_bytes), 0, 0};
            if (const auto live = llama_dense_homes::commit_room(pending)) {
                missing = std::max(missing, live->shortage);
            }
        }
        return missing;
    };
    if (!is_host && !preview_reclaim_workspace(device_shortfall, release_previous_workspace, return_dense)) {
        throw std::runtime_error("MAGI-2 request buffers exceed the available device workspace");
    }
    const bool dense_shares_host = target != cpu && (shared_device_memory || charges_host_commit);
    const auto take_required_room = [&](uint64_t host_bytes, uint64_t device_bytes) {
        const auto acquire = [&] { return runtime.take_room(host_bytes, device_bytes); };
        return preview_admit_workspace(acquire, release_previous_workspace, [&](uint64_t bytes) {
            return (device_bytes || dense_shares_host) && return_dense(bytes);
        });
    };
    auto room = take_required_room(is_host ? persist_bytes : 0, is_host ? 0 : persist_bytes);
    if (!room) { throw std::runtime_error("MAGI-2 Preview request buffer admission: " + room.error); }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(s, buft), ggml_backend_buffer_free);
    if (!buffer) { throw std::runtime_error("MAGI-2 Preview request buffer allocation failed"); }
    ggml_backend_buffer_clear(buffer.get(), 0); // materialize all pages before releasing shared admission
    room.value.commit();

    const uint64_t init_bytes = uint64_t(rows) *
        ((preview_coordinate_width + 2 * phase_count) * sizeof(float) + 3 * sizeof(int32_t));
    // Graph building uses only the grouped modality counts. Position data and
    // source weights are needed only by the real request.
    if (probe) {
        t.order.counts[0] = 2 * nv;
        t.order.counts[1] = 2 * na;
        t.order.counts[2] = nc + nu;
    } else {
        // Host-side positions, rotary phases and permutations are mandatory, even
        // when the device graph was admitted. On shared memory, older dense copies
        // can be what prevents staging this request.
        auto init_room = take_required_room(init_bytes, 0);
        if (!init_room) { throw std::runtime_error("MAGI-2 Preview request staging admission: " + init_room.error); }
        {
            std::vector<float> coords(size_t(rows * preview_coordinate_width)), sin(size_t(rows * phase_count)), cos(sin.size());
            std::vector<int32_t> mod(static_cast<size_t>(rows)), g2o(mod.size()), o2g(mod.size());
            init_room.value.commit();
            fill_preview_row_metadata(layout, coords.data(), coords.size(), mod.data(), mod.size());
            std::array<float, weight_bands> bands;
            auto * rope = parameter("pre_adapter.rope.bands");
            if (rope->type != GGML_TYPE_F32 || ggml_nbytes(rope) != sizeof(bands)) {
                throw std::runtime_error("invalid MAGI-2 Preview rotary frequency bands");
            }
            ggml_backend_tensor_get(rope, bands.data(), 0, sizeof(bands));
            if (!llama_magi2_prepare_rotary(preview_head_dim, rows, coords.data(), sin.data(), cos.data(), bands.data()) ||
                    !llama_magi2_prepare_row_order(rows, mod.data(), g2o.data(), o2g.data(), t.order.counts)) {
                throw std::runtime_error("invalid MAGI-2 Preview row coordinates");
            }
            ggml_backend_tensor_set(t.sin, sin.data(), 0, sin.size() * sizeof(float));
            ggml_backend_tensor_set(t.cos, cos.data(), 0, cos.size() * sizeof(float));
            ggml_backend_tensor_set(t.order.grouped_to_original, g2o.data(), 0, g2o.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t.order.original_to_grouped, o2g.data(), 0, o2g.size() * sizeof(int32_t));
        }
        note_memory_change();
        ggml_backend_tensor_set(t.video.sample[0], input.video, 0, n_v * sizeof(float));
        ggml_backend_tensor_set(t.audio.sample[0], input.audio, 0, n_a * sizeof(float));
        ggml_backend_tensor_set(t.cond, input.cond_text, 0, n_c * sizeof(float));
        if (nu) { ggml_backend_tensor_set(t.uncond, input.uncond_text, 0, n_u * sizeof(float)); }
        const auto clean = preview_time_embedding(0.0f);
        ggml_backend_tensor_set(t.clean_time, clean.data(), 0, sizeof(clean));
    }

    llm_graph_result graph(preview_graph_nodes);
    scheduler_scope guard{sched};
    std::vector<size_t> required;
    uint64_t peak_device_workspace = is_host ? 0 : persist_bytes;
    bool split_blocks = false;
    int64_t dense_mlp_rows = rows;
    int64_t routed_mhc_rows = rows;
    std::array<bool, 2> separate_attention_samples{}; // routed and dense layer shapes
    const auto samples_separate = [&](int32_t layer) -> bool & {
        return separate_attention_samples[size_t(preview_layer_is_dense(layer))];
    };
    const auto target_workspace = [&] {
        return persist_bytes + model.stream_ring_bytes() + ggml_backend_sched_get_buffer_size(sched, target);
    };
    enum class graph_mode { run, measure, reserve };
    const auto compute = [&](const std::string & label, size_t step = 0, int32_t layer = -1,
            graph_mode mode = graph_mode::run) {
        auto * gf = graph.get_gf();
        std::vector<const ggml_tensor *> streamed_weights;
        if (model.streams_block(layer)) {
            for (int32_t n = 0; n < ggml_graph_n_nodes(gf); ++n) {
                const auto * node = ggml_graph_node(gf, n);
                const auto * weight = node->src[0];
                if (node->op == GGML_OP_MUL_MAT && model.is_streamed_weight(weight) &&
                        std::find(streamed_weights.begin(), streamed_weights.end(), weight) == streamed_weights.end()) {
                    streamed_weights.push_back(weight);
                }
            }
            if (streamed_weights.empty()) {
                throw std::runtime_error("MAGI-2 had no file-backed matrix operands to prepare: " + label);
            }
        }
        if (!llama_ssd_prepare_compute_graph(sched, gf, required, note_memory_change)) {
            throw preview_workspace_error("cannot prepare native MAGI-2 graph: " + label);
        }
        if (!streamed_weights.empty() && size_t(ggml_backend_sched_ssd_prepared_streams(sched)) != streamed_weights.size()) {
            throw preview_workspace_error("native SSD transport could not place the MAGI-2 file operands: " + label);
        }
        if (!is_host) {
            // The native Preview session always lists its target backend first.
            const auto graph_bytes = std::max(required.front(), ggml_backend_sched_get_buffer_size(sched, target));
            const auto needed = persist_bytes + model.stream_ring_bytes() + graph_bytes;
            if (!model.device_workspace_fits(needed)) {
                throw preview_workspace_error("MAGI-2 prepared graph exceeds the configured device budget: " + label +
                    " needs " + std::to_string(needed) + " bytes (" + std::to_string(graph_bytes) + " graph bytes), " +
                    std::to_string(model.device_workspace_room()) + " bytes available after resident weights");
            }
        }
        if (mode == graph_mode::measure) {
            ggml_backend_sched_reset(sched);
            graph.reset();
            return;
        }
        int target_nodes = 0, other_nodes = 0, target_matmul = 0, target_flash = 0;
        const bool profile = mode == graph_mode::run && layer >= 0 && runtime.services.events &&
            runtime.services.debug && runtime.services.debug->profile;
        for (int32_t n = 0; n < ggml_graph_n_nodes(gf); ++n) {
            auto * node = ggml_graph_node(gf, n);
            const bool on_target = ggml_backend_sched_get_tensor_backend(sched, node) == target;
            const bool matmul = node->op == GGML_OP_MUL_MAT, flash = node->op == GGML_OP_FLASH_ATTN_EXT;
            if (target != cpu && (matmul || flash || node->op == GGML_OP_DSV4_HC_PRE) && !on_target) {
                throw std::runtime_error("MAGI-2 matrix/attention would fall back from the requested GPU: " + label);
            }
            if (profile) {
                switch (node->op) {
                    case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE:
                    case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: continue;
                    default: break;
                }
                (on_target ? target_nodes : other_nodes)++;
                if (on_target && matmul) { ++target_matmul; }
                if (on_target && flash) { ++target_flash; }
            }
        }
        if (!llama_ssd_reserve_prepared_compute_graph(sched, gf, required, runtime, UINT64_MAX, {})) {
            throw preview_workspace_error("cannot reserve native MAGI-2 graph: " + label);
        }
        if (!is_host) {
            peak_device_workspace = std::max(peak_device_workspace, target_workspace());
        }
        if (mode == graph_mode::reserve) {
            ggml_backend_sched_reset(sched);
            graph.reset();
            return;
        }
        if (!ggml_backend_sched_alloc_prepared(sched, gf)) {
            throw preview_workspace_error("cannot allocate native MAGI-2 graph: " + label);
        }
        if (profile) {
            const auto recorded = runtime.services.events->event("ssd.magi2.graph.placement", "{\"step\":" + std::to_string(step) +
                ",\"layer\":" + std::to_string(layer) + ",\"graph\":\"" + label + "\",\"split_graph\":" +
                (split_blocks ? "true" : "false") +
                ",\"target_nodes\":" + std::to_string(target_nodes) +
                ",\"other_nodes\":" + std::to_string(other_nodes) + ",\"target_matmul\":" + std::to_string(target_matmul) +
                ",\"target_flash_attn\":" + std::to_string(target_flash) + "}");
            if (!recorded) { throw std::runtime_error(recorded.error); }
        }
        phase_profile event{sched, target, runtime.services.events, step, layer};
        if (profile) { ggml_backend_sched_set_eval_callback(sched, phase_eval, &event); }
        const auto status = ggml_backend_sched_graph_compute(sched, gf);
        if (profile) { ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr); }
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("native MAGI-2 compute failed: " + label);
        }
        ggml_backend_sched_reset(sched);
        graph.reset();
    };

    auto * registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    runtime.prepare_graph(registry);
    runtime.begin_request();
    request_phase phase{runtime, sched};
    const auto read_start = runtime.read_requests, bytes_start = runtime.read_bytes,
        calls_start = runtime.calls, errors_start = runtime.read_errors, fallback_start = runtime.fallback_count;
    const std::array<int64_t, 3> offsets{0, segments[0].end, rows};
    const auto build_pre = [&](size_t i) {
        auto * v = t.video.sample[i % t.video.sample.size()];
        auto * a = t.audio.sample[i % t.audio.sample.size()];
        const preview_pre_inputs in{v, a, t.cond, t.uncond, t.time, t.clean_time};
        build_preview_pre_adapter(graph.get_ctx(), graph.get_gf(), layout, pre, in, t.residual);
    };
    const auto build_block = [&](int32_t layer) {
        auto * ctx = graph.get_ctx();
        auto * state = build_preview_block(ctx, sched, cpu, graph.cpu_sink_nodes, runtime, t.residual,
            blocks[layer], t.order, t.sin, t.cos, offsets.data(), 2);
        // The new residual is separate scratch, and the final copy depends on
        // every read of the previous residual. Compute synchronizes before reuse.
        append_copy(ctx, graph.get_gf(), state, t.residual);
    };
    const auto build_attention = [&](int32_t layer, int sample = -1) {
        auto * ctx = graph.get_ctx();
        auto * gf = graph.get_gf();
        const auto * fused = runtime.settings.integer("model.hc_fused");
        const bool fused_pre = fused && *fused != 0;
        const auto mhc_rows = preview_layer_is_dense(layer) ? 0 : routed_mhc_rows;
        if (sample >= 0) {
            const auto & segment = segments[size_t(sample)];
            const std::array<int64_t, 3> first{sample * nv, 2 * nv + sample * na, 2 * (nv + na) + (sample ? nc : 0)};
            const std::array<int64_t, 3> counts{nv, na, segment.end - segment.text_begin};
            build_preview_attention_sample(ctx, gf, t.residual, blocks[layer], first, counts, t.sin, t.cos,
                segment.video_begin, fused_pre, mhc_rows);
            return;
        }
        auto * state = build_preview_attention(ctx, t.residual, blocks[layer],
            t.order, t.sin, t.cos, offsets.data(), 2, fused_pre, mhc_rows);
        append_copy(ctx, gf, state, t.residual);
    };
    const auto build_mlp = [&](int32_t layer, int64_t first, int64_t count) {
        auto * ctx = graph.get_ctx();
        auto * updated = build_preview_mlp_update(ctx, sched, cpu, graph.cpu_sink_nodes, runtime, t.residual,
            blocks[layer], t.order, first, count, preview_layer_is_dense(layer) ? 0 : routed_mhc_rows);
        ggml_build_forward_expand(graph.get_gf(), updated);
    };
    const auto build_post = [&](size_t i) {
        auto * ctx = graph.get_ctx();
        auto * gf = graph.get_gf();
        const auto prediction = build_preview_post_adapter(ctx, gf, layout, post, t.residual, t.prediction);
        const int order = schedule.corrector_order(i);
        const auto update = build_preview_grouped_cfg_step(ctx, layout, schedule, i, prediction,
            t.video.sample[i % t.video.sample.size()], t.audio.sample[i % t.audio.sample.size()],
            history_for(t.video, i, order), history_for(t.audio, i, order));
        save_step(ctx, gf, update.video, t.video, i);
        save_step(ctx, gf, update.audio, t.audio, i);
    };
    const auto discard_compute = [&] {
        // A refused reservation can still grow one backend's arena before
        // another backend refuses. Rebuild the new shape without that memory.
        const auto released = ggml_backend_sched_release_compute_buffers(sched);
        note_memory_change();
        if (released) { LLAMA_LOG_INFO("MAGI-2 released %zu bytes of abandoned graph workspace\n", released); }
    };
    const auto shrink_after_refusal = [&](const preview_workspace_error & error) {
        ggml_backend_sched_reset(sched);
        graph.reset();
        if (model.shrink_stream_ring()) {
            discard_compute();
            LLAMA_LOG_INFO("MAGI-2 retrying graph admission with %u dense ring slots: %s\n",
                model.stream_ring_weights(), error.what());
            return true;
        }
        if (!is_host) {
            const size_t needed = required.empty() ? 1 : std::max<size_t>(1, required.front());
            if (return_dense(needed)) {
                discard_compute();
                LLAMA_LOG_INFO("MAGI-2 retrying admission after dense giveback: %s\n", error.what());
                return true;
            }
        }
        return false;
    };
    const auto tile_routed_mhc = [&](const preview_workspace_error & error) {
        if (routed_mhc_rows < rows || rows <= 1) { return false; }
        // Partition only the row-local residual mix. Attention sequences and
        // the routed expert pass still see the full batch.
        routed_mhc_rows = (rows + 3) / 4;
        discard_compute();
        LLAMA_LOG_INFO("MAGI-2 retrying routed residual mix with up to %lld rows per tile: %s\n",
            static_cast<long long>(routed_mhc_rows), error.what());
        return true;
    };
    const auto split_attention_samples = [&](int32_t layer, const preview_workspace_error & error) {
        if (samples_separate(layer)) { return false; }
        samples_separate(layer) = true;
        discard_compute();
        LLAMA_LOG_INFO("MAGI-2 retrying attention with separate conditional and unconditional samples: %s\n", error.what());
        return true;
    };
    const auto execute = [&](const auto & build, const std::string & label, size_t step = 0, int32_t layer = -1) {
        for (;;) {
            build();
            try {
                compute(label, step, layer);
                return;
            } catch (const preview_workspace_error & error) {
                if (shrink_after_refusal(error)) { continue; }
                if (split_blocks && layer >= 0 && !preview_layer_is_dense(layer) && tile_routed_mhc(error)) { continue; }
                throw;
            }
        }
    };
    const auto shrink_dense_mlp = [&](const preview_workspace_error & error) {
        if (dense_mlp_rows <= 1) { return false; }
        dense_mlp_rows = (dense_mlp_rows + 1) / 2;
        discard_compute();
        LLAMA_LOG_INFO("MAGI-2 retrying dense MLP with at most %lld rows per graph: %s\n",
            static_cast<long long>(dense_mlp_rows), error.what());
        return true;
    };
    const auto mlp_label = [&](const std::string & label, int64_t start, int64_t count) {
        return count == rows ? label + " MLP" : label + " MLP rows " + std::to_string(start) +
            "-" + std::to_string(start + count);
    };
    ggml_backend_sched_reset(sched);
    {
        const bool place_dense = model.needs_dense_placement();
        stream_reservation_scope sizing(model);
        // Size the graph variants before taking any compute memory. An oversized
        // combined graph must leave no allocation behind when we select its phases.
        size_t longest_step = 0;
        for (size_t i = 1; i < schedule.size(); ++i) {
            if (schedule.corrector_order(i) > schedule.corrector_order(longest_step)) { longest_step = i; }
        }
        bool sizing_block = false;
        bool sizing_dense_mlp = false;
        bool sizing_routed = false;
        int32_t sizing_attention = -1;
        bool require_pending_commit = true;
        bool pending_commit_refused = false;
        uint64_t expert_host_workspace = 0;
        const auto templates = [&](graph_mode mode) {
            sizing_block = false;
            sizing_dense_mlp = false;
            sizing_routed = false;
            sizing_attention = -1;
            build_pre(0);
            compute("pre-adapter reserve", 0, -1, mode);
            sizing_block = true;
            for (int32_t layer : {0, model.routed_layers().front().id}) {
                const auto label = "block " + std::to_string(layer);
                sizing_routed = !preview_layer_is_dense(layer);
                if (split_blocks) {
                    sizing_attention = layer;
                    if (samples_separate(layer)) {
                        for (int sample = 0; sample < 2; ++sample) {
                            build_attention(layer, sample);
                            compute(label + " attention sample " + std::to_string(sample) + " reserve", 0, layer, mode);
                        }
                    } else {
                        build_attention(layer);
                        compute(label + " attention reserve", 0, layer, mode);
                    }
                    sizing_attention = -1;
                    sizing_dense_mlp = preview_layer_is_dense(layer);
                    const int64_t per_graph = sizing_dense_mlp ? dense_mlp_rows : rows;
                    for (int64_t first = 0; first < rows; first += per_graph) {
                        const auto count = std::min(per_graph, rows - first);
                        build_mlp(layer, first, count);
                        compute(mlp_label(label, first, count) + " reserve", 0, layer, mode);
                    }
                    sizing_dense_mlp = false;
                } else {
                    build_block(layer);
                    compute(label + " reserve", 0, layer, mode);
                }
            }
            sizing_block = false;
            sizing_routed = false;
            build_post(longest_step);
            compute("post-adapter and solver reserve", 0, -1, mode);
        };
        for (;;) {
            peak_device_workspace = is_host ? 0 : target_workspace();
            pending_commit_refused = false;
            try {
                templates(graph_mode::measure);
                templates(graph_mode::reserve);
                const llama_ssd_prefill_pass pass{true, preview_routes_per_head, true, false};
                const int selected = llama_ssd_reserve_prefill_heads(uint32_t(rows), preview_routed_heads,
                    [&](uint32_t pass_rows, int passes) {
                        ssd_vram_grouped_pass_memory pending{};
                        if (!runtime.reserve_multihead_workspace(pass_rows, passes, pass, pending)) { return false; }
                        if (require_pending_commit && charges_host_commit && pending.commit()) {
                            const llama_dense_commit_request commit{runtime.services.host,
                                runtime.services.gpu_reserve_bytes, 0, 0};
                            const auto live = llama_dense_homes::commit_room(commit);
                            if (live && pending.commit() > live->spare) {
                                pending_commit_refused = true;
                                runtime.release_multihead_workspace();
                                return false;
                            }
                        }
                        pending_experts = pending;
                        if (probe) {
                            const size_t values = size_t(pass_rows) * layout_abi->latent;
                            const size_t slots = passes > 1 ? size_t(pass_rows) * size_t(pass.slots) : 0;
                            expert_host_workspace = ssd::host::add(runtime.prefill_workspace,
                                llama_ssd_prefill_gather::bytes(values, slots));
                        }
                        return true;
                    });
                if (!selected) {
                    throw preview_workspace_error("the MAGI-2 graph and routed expert workspace do not fit together", true);
                }
                if (selected > 1) {
                    LLAMA_LOG_INFO("MAGI-2 host admission: routing through %d independent expert heads\n", selected);
                }
                break;
            } catch (const preview_workspace_error & error) {
                if (shrink_after_refusal(error)) { continue; }
                if (sizing_dense_mlp && (!error.expert_overlap || dense_mlp_rows > (rows + 7) / 8) &&
                        shrink_dense_mlp(error)) { continue; }
                if (split_blocks && sizing_routed && tile_routed_mhc(error)) { continue; }
                if (sizing_attention >= 0 && split_attention_samples(sizing_attention, error)) { continue; }
                if ((sizing_block || error.expert_overlap) && !split_blocks) {
                    split_blocks = true;
                    discard_compute();
                    LLAMA_LOG_INFO("MAGI-2 reserving separate attention and MLP graphs: %s\n", error.what());
                    continue;
                }
                if (error.expert_overlap) {
                    if (split_attention_samples(0, error) ||
                            split_attention_samples(model.routed_layers().front().id, error)) { continue; }
                    if (pending_commit_refused) {
                        // CUDA's group is optional and may still admit on each layer before starting reads.
                        // Keep its actual outstanding reservation in the optional dense placement price.
                        require_pending_commit = false;
                        discard_compute();
                        LLAMA_LOG_INFO("MAGI-2 will admit optional CUDA expert scratch per layer: %s\n", error.what());
                        continue;
                    }
                }
                throw;
            }
        }
        if (probe) {
            const auto host_graph = ggml_backend_sched_get_buffer_size(sched, cpu);
            const auto live_host_work = ssd::host::add(host_graph, expert_host_workspace);
            const auto host_work = std::max(init_bytes, ssd::host::add(live_host_work, pending_experts.host));
            const auto resident_device = ssd::host::add(probe->weights_bytes, pending_experts.device);
            // The graph and expert host allocations are already live. Test the
            // yet-unallocated weights, pending provider scratch and startup
            // metadata against the same shared arbiter before offering the GPU.
            auto resident_room = runtime.take_room(host_work - live_host_work, resident_device);
            if (!resident_room) {
                throw preview_workspace_error("MAGI-2 resident request admission: " + resident_room.error);
            }
            const auto device_work = ssd::host::add(resident_device, peak_device_workspace);
            probe->working_bytes = shared_device_memory ? ssd::host::add(device_work, host_work) : device_work;
            return {};
        }
        if (place_dense) {
            LLAMA_LOG_INFO("MAGI-2 dense SSD ring: %u slots, %llu allocated bytes\n",
                model.stream_ring_weights(), (unsigned long long) model.stream_ring_bytes());
            const auto outstanding_graph = peak_device_workspace - target_workspace();
            model.hold_dense(peak_device_workspace, ssd::host::add(outstanding_graph, pending_experts.device),
                pending_experts.host, runtime.services);
            const auto pinned = pending_experts.commit() ? 0 : model.pin_dense(runtime.services.host);
            if (pinned && runtime.services.events) {
                const auto recorded = runtime.services.events->event("ssd.magi2.dense.pin",
                    "{\"bytes\":" + std::to_string(pinned) + "}");
                if (!recorded) { throw std::runtime_error(recorded.error); }
            }
            note_memory_change();
        }
    }
    const auto denoise_start = ggml_time_us();
    for (size_t i = 0; i < schedule.size(); ++i) {
        keep_device_room(-1);
        const auto emb = preview_time_embedding(schedule.normalized_timestep(i));
        ggml_backend_tensor_set(t.time, emb.data(), 0, sizeof(emb));
        execute([&] { build_pre(i); }, "pre-adapter");
        for (int32_t layer = 0; layer < preview_layers; ++layer) {
            keep_device_room(layer);
            const auto before = ggml_time_us();
            ggml_backend_sched_ssd_copy_stats start{};
            const bool report_stream = model.streams_block(layer) && runtime.services.events;
            ssd::gpu::stream_totals sources_start;
            if (report_stream) {
                ggml_backend_sched_ssd_copy_stats_get(sched, &start);
                sources_start = model.copy_sources();
            }
            const auto label = "block " + std::to_string(layer);
            if (!split_blocks) {
                try {
                    execute([&] { build_block(layer); }, label, i, layer);
                } catch (const preview_workspace_error & error) {
                    // Workspace failure occurs before submission, so both phases can reuse the untouched residual.
                    split_blocks = true;
                    discard_compute();
                    LLAMA_LOG_INFO("MAGI-2 using separate attention and MLP graphs: %s\n", error.what());
                }
            }
            if (split_blocks) {
                if (!samples_separate(layer)) {
                    try {
                        execute([&] { build_attention(layer); }, label + " attention", i, layer);
                    } catch (const preview_workspace_error & error) {
                        if (!split_attention_samples(layer, error)) { throw; }
                    }
                }
                if (samples_separate(layer)) {
                    for (int sample = 0; sample < 2; ++sample) {
                        execute([&] { build_attention(layer, sample); }, label + " attention sample " + std::to_string(sample), i, layer);
                    }
                }
                const bool dense = preview_layer_is_dense(layer);
                for (int64_t first = 0; first < rows;) {
                    const auto count = dense ? std::min(dense_mlp_rows, rows - first) : rows;
                    try {
                        execute([&] { build_mlp(layer, first, count); }, mlp_label(label, first, count), i, layer);
                        first += count;
                    } catch (const preview_workspace_error & error) {
                        if (!dense || !shrink_dense_mlp(error)) { throw; }
                    }
                }
            }
            if (report_stream) {
                ggml_backend_sched_ssd_copy_stats final{};
                ggml_backend_sched_ssd_copy_stats_get(sched, &final);
                const auto sources = model.copy_sources();
                using ssd::gpu::stream_source;
                const auto from = [&](stream_source source) { return sources.from(source) - sources_start.from(source); };
                const std::string backend = sources.direct.backend && sources.direct.reads > sources_start.direct.reads ?
                    ("\"" + std::string(sources.direct.backend) + "\"") : "null";
                const auto recorded = runtime.services.events->event("ssd.magi2.dense.block", "{\"step\":" +
                    std::to_string(i) + ",\"layer\":" + std::to_string(layer) +
                    ",\"streamed_tensors\":" + std::to_string(final.dense_tensors - start.dense_tensors) +
                    ",\"logical_copy_bytes\":" + std::to_string(final.dense_bytes - start.dense_bytes) +
                    ",\"logical_read_bytes\":" + std::to_string(from(stream_source::direct) + from(stream_source::mapped)) +
                    ",\"direct_copy_bytes\":" + std::to_string(from(stream_source::direct)) +
                    ",\"direct_read_bytes\":" + std::to_string(sources.direct.read_bytes - sources_start.direct.read_bytes) +
                    ",\"direct_reads\":" + std::to_string(sources.direct.reads - sources_start.direct.reads) +
                    ",\"mapped_copy_bytes\":" + std::to_string(from(stream_source::mapped)) +
                    ",\"pinned_copy_bytes\":" + std::to_string(from(stream_source::pinned)) +
                    ",\"host_copy_bytes\":" + std::to_string(from(stream_source::host)) +
                    ",\"backend\":" + backend +
                    ",\"read_us\":" + std::to_string(final.dense_read_us - start.dense_read_us) +
                    ",\"split_graph\":" + std::string(split_blocks ? "true" : "false") +
                    ",\"dense_mlp_max_rows\":" + std::to_string(split_blocks && preview_layer_is_dense(layer) ? dense_mlp_rows : rows) +
                    ",\"routed_mhc_max_rows\":" + std::to_string(split_blocks && !preview_layer_is_dense(layer) ? routed_mhc_rows : rows) +
                    ",\"attention_samples_separate\":" + (samples_separate(layer) ? "true" : "false") +
                    ",\"ring_slots\":" + std::to_string(model.stream_ring_weights()) +
                    ",\"ring_bytes\":" + std::to_string(model.stream_ring_bytes()) + "}");
                if (!recorded) { throw std::runtime_error(recorded.error); }
            }
            if (progress) { progress(i, layer, uint64_t(ggml_time_us() - before)); }
        }
        keep_device_room(preview_layers);
        execute([&] { build_post(i); }, "post-adapter and solver");
    }

    if (runtime.calls - calls_start != schedule.size() * (preview_layers - 4) ||
            runtime.read_errors != errors_start || runtime.fallback_count != fallback_start) {
        throw std::runtime_error("MAGI-2 Preview did not complete the expected shared expert passes without errors");
    }
    if (!runtime.phase_complete(false)) {
        throw std::runtime_error("MAGI-2 Preview could not complete the shared SSD request phase");
    }
    phase.completed = true;
    const auto denoise_end = ggml_time_us();
    ggml_backend_tensor_get(t.video.sample[schedule.size() % t.video.sample.size()], output.video, 0, n_v * sizeof(float));
    ggml_backend_tensor_get(t.audio.sample[schedule.size() % t.audio.sample.size()], output.audio, 0, n_a * sizeof(float));
    return {runtime.calls - calls_start, runtime.read_requests - read_start, runtime.read_bytes - bytes_start,
        uint64_t(denoise_start - started), uint64_t(denoise_end - denoise_start),
        peak_device_workspace};
}
uint64_t preview_resident_working_bytes(
        llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps) {
    const auto & schema = llama_magi2_preview_tensor_schema();
    const auto buft = ggml_backend_sched_get_buffer_type(sched, target);
    resident_probe probe;
    probe.weights.ctx.reset(ggml_init({(schema.resident.size() + 1) * ggml_tensor_overhead(), nullptr, true}));
    probe.weights.buffer.reset(ggml_backend_buft_alloc_buffer(buft, 0));
    if (!probe.weights.ctx || !probe.weights.buffer) {
        throw std::runtime_error("cannot declare MAGI-2 resident workspace measurement");
    }
    ggml_backend_buffer_set_usage(probe.weights.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & spec : schema.resident) {
        llama_ssd_resident_tensor_metadata(probe.weights.ctx.get(), spec);
    }
    probe.weights_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(probe.weights.ctx.get(), buft);
    // As in the ordinary no-allocation GGUF fit, the dummy buffer selects a
    // backend without allocating or touching weight payloads.
    for (auto * weight = ggml_get_first_tensor(probe.weights.ctx.get()); weight;
            weight = ggml_get_next_tensor(probe.weights.ctx.get(), weight)) {
        weight->buffer = probe.weights.buffer.get();
    }
    (void) run_preview_denoiser_impl(model, runtime, sched, cpu, target, layout, steps, {}, {}, {}, &probe);
    return probe.working_bytes;
}

preview_denoise_stats run_preview_denoiser(
        llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps,
        const preview_replay_inputs & input, const preview_denoise_outputs & output,
        const preview_block_progress & progress) {
    return run_preview_denoiser_impl(model, runtime, sched, cpu, target, layout, steps, input, output, progress, nullptr);
}
} // namespace llama_magi2
#endif // LLAMA_SSD_STORE
