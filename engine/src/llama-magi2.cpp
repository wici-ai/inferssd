// SPDX-License-Identifier: Apache-2.0
#include "llama-magi2.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "models/magi2-preview-denoiser.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

#if defined(LLAMA_SSD_STORE)
#include "../vendor/nlohmann/json.hpp"
#include "ggml-ssd/gpu/provider.h"
#include "models/magi2-preview-model.h"
#include "models/magi2-turbo-runtime.h"
#include "models/magi2-audio-runtime.h"
#include "models/magi2-transformer.h"
#include "ssd/options.h"
#include "ssd/dense-homes.h"
#include "ssd/cpu-runtime.h"

struct llama_magi2_preview_session {
    // Same teardown order as llama_context: graph and sink release borrowed
    // backends/sources before their owners; shared process admission survives.
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu{nullptr, ggml_backend_free};
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu{nullptr, ggml_backend_free};
    ggml_backend_t target = nullptr;
    std::unique_ptr<llama_magi2_preview_model> model;
    std::unique_ptr<llama_ssd_context> runtime;
    llama_ssd_executor_group experts;
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched{nullptr, ggml_backend_sched_free};

    ~llama_magi2_preview_session() {
        release_denoiser();
        // CUDA borrows runtime services through backend destruction.
        gpu.reset();
    }

    void release_denoiser() noexcept {
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
            sched.reset();
        }
        if (!experts.executors.empty()) { experts.primary().release_storage(); }
        if (runtime) {
            runtime->stream.release_ring();
            runtime->gpu_transport.reset();
            runtime->services.gpu_transport = nullptr;
        }
        model.reset();
        if (runtime) {
            runtime->sources = {};
            runtime->source_owner.reset();
            if (runtime->services.host) { (void) runtime->services.host->note_known_memory_change(); }
        }
    }

    void bind_graph(llama_magi2_preview_model & source) {
        source.bind_experts(*runtime, experts, llama_ssd_next_context_epoch());
        create_scheduler();
        runtime->stream.attach(sched.get());
    }

    void create_scheduler() {
        ggml_backend_t backends[] = {target, cpu.get()};
        ggml_backend_buffer_type_t bufts[] = {ggml_backend_get_default_buffer_type(target),
            ggml_backend_get_default_buffer_type(cpu.get())};
        sched.reset(ggml_backend_sched_new(backends, bufts, gpu ? 2 : 1,
            llama_magi2::preview_graph_nodes, false, false));
        if (!sched) { throw std::runtime_error("cannot create native MAGI-2 graph scheduler"); }
    }
};
#endif

namespace {
void error_to(char * error, size_t n, const char * msg) noexcept {
    if (error && n) { std::snprintf(error, n, "%s", msg); }
}
struct request_cancelled {};

#if defined(LLAMA_SSD_STORE)
uint64_t resident_device_working_bytes(llama_magi2_preview_model & model, ggml_backend_dev_t cpu,
        ggml_backend_dev_t device, const llama_magi2::preview_t2v_layout & layout, int32_t steps) {
    llama_magi2_preview_session probe;
    char error[256]{};
    const std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
        llama_ssd_options_create(nullptr, nullptr, 0, nullptr, error, sizeof(error)), llama_ssd_options_free);
    if (!options) { throw std::runtime_error(error); }
    probe.cpu.reset(ggml_backend_dev_init(cpu, nullptr));
    probe.gpu.reset(ggml_backend_dev_init(device, nullptr));
    if (!probe.cpu || !probe.gpu) { throw std::runtime_error("cannot initialize the MAGI-2 workspace probe"); }
    probe.target = probe.gpu.get();
    probe.runtime = model.make_runtime(*options);
    probe.runtime->attach_backend(probe.target, LLAMA_SPLIT_MODE_NONE);
    if (!probe.runtime->services.gpu) { throw std::runtime_error("cannot attach the MAGI-2 workspace probe"); }
    probe.bind_graph(model);
    return llama_magi2::preview_resident_working_bytes(model, probe.experts.primary(),
        probe.sched.get(), probe.cpu.get(), probe.target, layout, steps);
}

bool supports_preview_graph(ggml_backend_dev_t device) {
    using namespace llama_magi2;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
            ggml_init({16 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!context) { throw std::runtime_error("cannot create MAGI-2 device probe"); }
    auto * ctx = context.get();
    constexpr int64_t rows = 256;
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, preview_hidden, preview_hidden);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, preview_hidden, rows);
    auto * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, preview_head_dim, rows, preview_attention_heads);
    auto * key = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, preview_head_dim, rows, preview_attention_heads);
    auto * value = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, preview_head_dim, rows, preview_attention_heads);
    auto * attention = ggml_flash_attn_ext(ctx, query, key, value, nullptr, 1.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(attention, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, preview_attention_heads));
    return ggml_backend_dev_supports_op(device, ggml_mul_mat(ctx, weights, input)) &&
           ggml_backend_dev_supports_op(device, attention);
}

#endif
} // namespace

static llama_ssd_options * preview_encoder_options(const llama_ssd_options * settings, int32_t reserve_mib,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
#if defined(LLAMA_SSD_STORE)
    try {
        constexpr std::array<const char *, 2> host_keys = {"host.budget_mib", "host.headroom_mib"};
        std::array<std::string, host_keys.size() + 1> literals;
        std::array<llama_ssd_override, host_keys.size() + 1> overrides{};
        size_t count = 0;
        if (settings) {
            for (const auto * key : host_keys) {
                const auto * setting = settings->settings.find(key);
                if (!setting || setting->origin == "default") { continue; }
                literals[count] = std::to_string(*settings->settings.integer(key));
                overrides[count] = {key, literals[count].c_str()};
                ++count;
            }
        }
        if (reserve_mib >= 0) {
            literals[count] = std::to_string(reserve_mib);
            overrides[count] = {"vram.reserve_mib", literals[count].c_str()};
            ++count;
        }
        return llama_ssd_options_create(nullptr, overrides.data(), count, nullptr, error, error_size);
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "cannot prepare MAGI-2 text encoder settings");
    }
#else
    (void) settings; (void) reserve_mib;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return nullptr;
}

llama_ssd_options * llama_magi2_preview_encoder_options(const llama_ssd_options * denoiser,
        char * error, size_t error_size) {
    return preview_encoder_options(denoiser, -1, error, error_size);
}

int32_t llama_magi2_preview_encoder_explicit_vram_reserve(const llama_ssd_options * settings) {
#if defined(LLAMA_SSD_STORE)
    if (settings) {
        const auto * value = settings->settings.find("vram.reserve_mib");
        if (value && value->origin != "default") {
            return int32_t(*settings->settings.integer("vram.reserve_mib"));
        }
    }
#else
    (void) settings;
#endif
    return -1;
}

llama_ssd_options * llama_magi2_preview_encoder_gpu_options(const llama_ssd_options * settings, int32_t reserve_mib,
        char * error, size_t error_size) {
    return preview_encoder_options(settings, reserve_mib, error, error_size);
}

bool llama_magi2_preview_facts(const char * manifest, int32_t width, int32_t height, int32_t steps,
        llama_magi2_preview_facts_sink sink, void * userdata, char * error, size_t error_size) {
    return llama_magi2_preview_facts_for_request(manifest, width, height, steps, 1, 0, sink, userdata, error, error_size);
}

bool llama_magi2_preview_facts_for_request(const char * manifest, int32_t width, int32_t height, int32_t steps,
        int32_t cond_rows, int32_t uncond_rows, llama_magi2_preview_facts_sink sink, void * userdata,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
#if defined(LLAMA_SSD_STORE)
    try {
        if (!manifest || !manifest[0] || !sink || steps < 1 || steps > llama_magi2::preview_inference_steps) {
            throw std::invalid_argument("invalid MAGI-2 Preview planning request");
        }
        using nlohmann::json;
        using namespace llama_magi2;
        const preview_t2v_layout request(width, height, cond_rows, uncond_rows);
        const auto model = llama_magi2_preview_model::open(manifest);
        const auto layout = ssd::store::expert_layout::build(model->routed_layers(), model->source());
        const auto & experts = *layout.abi(); // This checkpoint has one logical BF16 expert layout.
        json roles = json::object();
        uint64_t cache_bytes = 0, read_bytes = 0;
        constexpr const char * names[] = {"up", "gate", "down"};
        for (int r = 0; r < SSD_EXPERT_ROLES; ++r) {
            const auto & role = experts.formats[0].role[r];
            roles[names[r]] = {{"rows", role.rows}, {"cols", role.columns},
                {"formats", {{"BF16", experts.n_layers, role.bytes}}}};
            cache_bytes += role.bytes;
            uint64_t max_read = 0;
            for (int layer = 0; layer < experts.n_layers; ++layer) {
                for (int expert = 0; expert < experts.experts; ++expert) {
                    const auto & extent = experts.layers[layer].extents[expert * SSD_EXPERT_ROLES + r];
                    uint64_t bytes = ssd_expert_read_of(extent.offset, experts.nvfp4 ? role.bytes / 4 : role.bytes).bytes;
                    if (experts.nvfp4) {
                        bytes += ssd_expert_read_of(extent.scales.block_scales, role.bytes / 32).bytes;
                        bytes += ssd_expert_read_of(extent.scales.expert_scale, sizeof(float)).bytes;
                    }
                    max_read = std::max(max_read, bytes);
                }
            }
            read_bytes += max_read;
        }
        const auto & schema = llama_magi2_preview_tensor_schema();
        uint64_t f32_bytes = 0;
        for (const auto & spec : schema.resident) {
            if (spec.dtype != "F32") { continue; }
            uint64_t bytes = sizeof(float);
            for (uint32_t dim : spec.shape) { bytes *= dim; }
            f32_bytes += bytes;
        }
        const json facts = {
            {"paths", {manifest}}, {"architecture", "magi2-preview"},
            {"dense_bytes", schema.resident_bytes},
            {"layer_format_bytes", json::array({{"BF16", schema.resident_bytes - f32_bytes}, {"F32", f32_bytes}})},
            {"experts", {{"layers", experts.n_layers}, {"count", experts.experts},
                {"used", preview_routed_heads * preview_routes_per_head}, {"roles", roles},
                {"expert_bytes", cache_bytes}, {"expert_read_bytes", read_bytes},
                {"format_bytes", json::array({{"BF16", cache_bytes * experts.experts * experts.n_layers}})}}},
        };
        ggml_backend_load_all();
        auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu) { throw std::runtime_error("MAGI-2 Preview requires a CPU backend"); }
        const auto workspace = preview_request_bytes(request, steps, ggml_backend_dev_buffer_type(cpu));
        json devices = json::array();
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) { continue; }
            auto * reg = ggml_backend_dev_backend_reg(dev);
            const auto get_dev = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_provider_v1"));
            const auto get = reinterpret_cast<ssd::gpu::get_provider_v1>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_provider_v1"));
            const auto * provider = get_dev ? get_dev(dev) : get ? get() : nullptr;
            if (!provider || provider->version != 2 || provider->size != sizeof(*provider)) { continue; }
            using device_support = bool (*)(ggml_backend_dev_t);
            const auto bf16 = reinterpret_cast<device_support>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_bf16_output_inner"));
            // The shared graph lane transposes these weights even if it also exposes a decode format.
            // A device-resident tier must report its output-inner support explicitly.
            if (!bf16 && provider->residency) { continue; }
            const auto shared = reinterpret_cast<device_support>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_shares_host_memory"));
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(dev, &props);
            if (!bf16 && type != GGML_BACKEND_DEVICE_TYPE_IGPU && !props.caps.buffer_from_host_ptr) { continue; }
            if (!supports_preview_graph(dev)) { continue; }
            const auto buft = ggml_backend_dev_buffer_type(dev);
            if (!buft) { continue; }
            const uint64_t request_bytes = preview_request_bytes(request, steps, buft);
            json candidate = {{"name", props.name}, {"backend", ggml_backend_reg_name(reg)},
                {"free_bytes", props.memory_free}, {"gpu_experts", !bf16 || bf16(dev)},
                {"pci_bus_id", props.device_id ? json(props.device_id) : json(nullptr)},
                {"shared_memory", shared ? shared(dev) : type == GGML_BACKEND_DEVICE_TYPE_IGPU}};
            if (llama_ssd_device_streams(dev)) {
                // The native scheduler establishes dense residency after reserving this request's graph.
                candidate["staged_working_bytes"] = llama_magi2_preview_resident_bytes(buft, true) +
                    llama_magi2_preview_stream_workspace(request_bytes, 1);
            } else {
                // Skip the scratch probe if even resident payloads and
                // persistent tensors cannot fit this advertised device.
                if (ssd::host::add(llama_magi2_preview_resident_bytes(buft), request_bytes) > props.memory_free) {
                    continue;
                }
                try {
                    candidate["resident_working_bytes"] = resident_device_working_bytes(*model, cpu, dev, request, steps);
                } catch (const std::exception & e) {
                    std::fprintf(stderr, "MAGI-2 resident workspace on %s is unavailable: %s\n", props.name, e.what());
                    continue;
                }
            }
            devices.push_back(std::move(candidate));
        }
        const auto payload = json{{"model", facts}, {"cpu", ggml_backend_dev_name(cpu)}, {"cond_rows", cond_rows},
            {"uncond_rows", uncond_rows},
            {"devices", devices}, {"minimum_workspace_bytes", workspace},
            {"checkpoint_format", experts.nvfp4 ? "NVFP4" : "BF16"}}.dump();
        sink(payload.data(), payload.size(), userdata);
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 planning error");
    }
#else
    (void) manifest; (void) width; (void) height; (void) steps; (void) cond_rows; (void) uncond_rows;
    (void) sink; (void) userdata;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return false;
}

bool llama_magi2_preview_latent_sizes(int32_t width, int32_t height, size_t * video, size_t * audio,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
    try {
        if (!video || !audio || video == audio) { throw std::invalid_argument("missing or aliased latent sizes"); }
        const llama_magi2::preview_t2v_layout layout(width, height, 1, 0);
        *video = layout.video_rows() * llama_magi2::preview_video_channels;
        *audio = layout.audio_rows() * llama_magi2::preview_audio_channels;
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
        return false;
    }
}

bool llama_magi2_preview_initialize_noise(int32_t width, int32_t height, uint64_t seed,
        llama_magi2_f32 video, llama_magi2_f32 audio, char * error, size_t error_size) {
    error_to(error, error_size, "");
    try {
        const llama_magi2::preview_t2v_layout layout(width, height, 1, 0);
        llama_magi2::initialize_preview_noise(layout, seed, video.data, video.count, audio.data, audio.count);
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
        return false;
    }
}

llama_magi2_preview_session * llama_magi2_preview_open(
        const char * manifest, const char * device, int32_t cpu_threads,
        const llama_ssd_options * options, char * error, size_t error_size) {
    return llama_magi2_preview_open_budgeted(manifest, device, cpu_threads, options, nullptr, error, error_size);
}

llama_magi2_preview_session * llama_magi2_preview_open_budgeted(
        const char * manifest, const char * device, int32_t cpu_threads,
        const llama_ssd_options * options, const llama_magi2_preview_dense_budget * budget,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
#if defined(LLAMA_SSD_STORE)
    try {
        if (!manifest || !manifest[0] || !device || !device[0] || cpu_threads < 1) {
            throw std::invalid_argument("missing MAGI-2 Preview manifest, exact device name or CPU thread count");
        }
        if (budget && (budget->steps < 1 || budget->steps > llama_magi2::preview_inference_steps)) {
            throw std::invalid_argument("invalid MAGI-2 placement request");
        }
        ggml_backend_load_all();
        auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto * target_device = ggml_backend_dev_by_name(device);
        if (!cpu_device || !target_device) {
            throw std::runtime_error("requested MAGI-2 backend or required CPU support is unavailable");
        }
        auto result = std::make_unique<llama_magi2_preview_session>();
        result->cpu.reset(ggml_backend_dev_init(cpu_device, nullptr));
        if (!result->cpu) { throw std::runtime_error("cannot initialize MAGI-2 CPU backend"); }
        auto * reg = ggml_backend_dev_backend_reg(cpu_device);
        const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (set_threads) { set_threads(result->cpu.get(), cpu_threads); }
        if (target_device == cpu_device) {
            result->target = result->cpu.get();
        } else {
            const auto type = ggml_backend_dev_type(target_device);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                throw std::invalid_argument("MAGI-2 Preview expects one CPU or GPU device");
            }
            result->gpu.reset(ggml_backend_dev_init(target_device, nullptr));
            result->target = result->gpu.get();
            if (!result->target) { throw std::runtime_error("cannot initialize requested MAGI-2 GPU"); }
        }

        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> defaults(nullptr, llama_ssd_options_free);
        if (!options) {
            char msg[512]{};
            defaults.reset(llama_ssd_options_create(nullptr, nullptr, 0, nullptr, msg, sizeof(msg)));
            if (!defaults) { throw std::runtime_error(msg); }
            options = defaults.get();
        }
        result->model = llama_magi2_preview_model::open(manifest);
        result->runtime = result->model->make_runtime(*options);
        if (result->gpu) {
            result->runtime->attach_backend(result->target, LLAMA_SPLIT_MODE_NONE);
            if (!result->runtime->services.gpu) {
                throw std::runtime_error("requested GPU lacks a native InferSSD expert provider");
            }
        }
        const auto resident_type = ggml_backend_get_default_buffer_type(result->target);
        const uint64_t workspace = budget ? llama_magi2::preview_request_bytes(
                llama_magi2::preview_t2v_layout(budget->width, budget->height, budget->cond_rows, budget->uncond_rows),
                budget->steps, resident_type) : 0;
        uint64_t dense_budget = budget ? budget->bytes : 0;
        if (result->gpu && result->runtime->services.gpu_transport && llama_ssd_device_streams(target_device)) {
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(target_device, &available, &total);
            if (total) {
                // The planner's budget is already net of reserve. Refresh it from the same backend
                // that fits GGUF models and intersect only once with its new net device room.
                const auto reserve = result->runtime->services.gpu_reserve_bytes;
                uint64_t room = available > reserve ? available - reserve : 0;
                const auto & services = result->runtime->services;
                const bool shared = services.gpu->device_is_unified(services.gpu_device);
                if (shared && services.host) {
                    const auto host_room = services.host->measure(0);
                    if (host_room) { room = std::min(room, host_room.value.surplus()); }
                }
                if (!room) { throw std::runtime_error("no MAGI-2 GPU placement room remains"); }
                dense_budget = dense_budget ? std::min(dense_budget, room) : room;
            }
        }
        if (result->gpu && !llama_ssd_device_streams(target_device) && budget) {
            // Text encoding or another process may have changed the room
            // since planning. Recheck the exact graph before reading weights.
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(target_device, &free, &total);
            const auto reserve = result->runtime->services.gpu_reserve_bytes;
            const uint64_t available = free - std::min<uint64_t>(free, reserve);
            const auto resident = llama_magi2_preview_resident_bytes(resident_type);
            if (ssd::host::add(resident, workspace) > available) {
                throw std::runtime_error("MAGI-2 resident weights and request do not fit this device");
            }
            result->bind_graph(*result->model);
            const auto working = llama_magi2::preview_resident_working_bytes(*result->model, result->experts.primary(),
                result->sched.get(), result->cpu.get(), result->target, llama_magi2::preview_t2v_layout(
                    budget->width, budget->height, budget->cond_rows, budget->uncond_rows), budget->steps);
            if (working > available) {
                throw std::runtime_error("MAGI-2 resident weights and graph workspace do not fit this device");
            }
        }
        result->model->materialize(*result->runtime, result->cpu.get(),
            resident_type, dense_budget, workspace);
        if (!result->sched) { result->bind_graph(*result->model); }
        return result.release();
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 open error");
    }
#else
    (void) manifest; (void) device; (void) cpu_threads; (void) options; (void) budget;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return nullptr;
}

void llama_magi2_preview_close(llama_magi2_preview_session * session) {
#if defined(LLAMA_SSD_STORE)
    delete session;
#else
    (void) session;
#endif
}

bool llama_magi2_preview_set_threadpool(llama_magi2_preview_session * session, ggml_threadpool_t threadpool,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
#if defined(LLAMA_SSD_STORE)
    if (session && threadpool) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(session->cpu.get()));
        const auto attach = reinterpret_cast<decltype(ggml_backend_cpu_set_threadpool) *>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool"));
        if (attach) {
            attach(session->cpu.get(), threadpool);
            return true;
        }
    }
#else
    (void) session; (void) threadpool;
#endif
    error_to(error, error_size, "MAGI-2 Preview cannot attach the CPU threadpool");
    return false;
}

enum llama_magi2_preview_status llama_magi2_preview_denoise(
        llama_magi2_preview_session * session, const llama_magi2_preview_request * request,
        llama_magi2_preview_stats * stats, llama_magi2_preview_progress progress, void * userdata,
        char * error, size_t error_size) {
    error_to(error, error_size, "");
    if (stats) { *stats = {}; }
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session || !session->model || !request) {
            throw std::invalid_argument("MAGI-2 denoising requires an open denoiser and request");
        }
        const auto & r = *request;
        const llama_magi2::preview_t2v_layout layout(r.width, r.height, r.cond_rows, r.uncond_rows);
        const llama_magi2::preview_replay_inputs input{r.initial_video.data, r.initial_audio.data,
            r.cond_text.data, r.uncond_text.data, r.initial_video.count, r.initial_audio.count, r.cond_text.count, r.uncond_text.count};
        const llama_magi2::preview_denoise_outputs output{r.result_video.data, r.result_audio.data,
            r.result_video.count, r.result_audio.count};
        const llama_magi2::preview_block_progress on_progress = [=](size_t step, int32_t layer, uint64_t wall) {
            if (progress && !progress(step, layer, wall, userdata)) { throw request_cancelled{}; }
        };
        const auto observed = llama_magi2::run_preview_denoiser(*session->model, session->experts.primary(),
            session->sched.get(), session->cpu.get(), session->target, layout, r.steps, input, output, on_progress);
        if (session->runtime->events) { (void) session->runtime->events->flush(); }
        if (stats) {
            *stats = {observed.expert_calls, observed.expert_reads, observed.expert_read_bytes,
                observed.preparation_us, observed.denoise_us, observed.peak_device_workspace_bytes};
        }
        return LLAMA_MAGI2_PREVIEW_OK;
    } catch (const request_cancelled &) {
        if (session->runtime->events) { (void) session->runtime->events->flush(); }
        return LLAMA_MAGI2_PREVIEW_CANCELLED;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 request error");
    }
#else
    (void) session; (void) request; (void) progress; (void) userdata;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return LLAMA_MAGI2_PREVIEW_ERROR;
}

bool llama_magi2_preview_begin_media(llama_magi2_preview_session * session, char * error, size_t error_size) {
    error_to(error, error_size, "");
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session) { throw std::invalid_argument("missing native MAGI-2 session"); }
        if (session->model) { session->release_denoiser(); }
        if (!session->sched) { session->create_scheduler(); }
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "cannot release the native MAGI-2 denoiser");
    }
#else
    (void) session;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return false;
}

bool llama_magi2_preview_decode_video_rgb8(llama_magi2_preview_session * session, const char * turbo_manifest,
        int32_t width, int32_t height, llama_magi2_const_f32 denoised_video, uint8_t * rgb, size_t rgb_bytes,
        llama_magi2_preview_video_stats * stats, char * error, size_t error_size) {
    error_to(error, error_size, "");
    if (stats) { *stats = {}; }
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session || !session->sched || !turbo_manifest || !turbo_manifest[0]) {
            throw std::invalid_argument("missing MAGI-2 session or Turbo Video VAE manifest");
        }
        const llama_magi2::preview_t2v_layout layout(width, height, 1, 0);
        auto result = llama_magi2::run_turbo_native_video(session->experts.primary(), session->sched.get(),
            session->target, turbo_manifest, layout.grid_w(), layout.grid_h(), layout.grid_t(),
            denoised_video.data, denoised_video.count, rgb, rgb_bytes);
        if (stats) {
            *stats = {result.graph_wall_us, result.readback_us, result.stages, result.peak_persistent_bytes, result.peak_graph_bytes};
        }
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 video decode error");
    }
#else
    (void) session; (void) turbo_manifest; (void) width; (void) height;
    (void) denoised_video; (void) rgb; (void) rgb_bytes;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return false;
}

bool llama_magi2_preview_decode_audio_pcm(llama_magi2_preview_session * session, const char * audio_manifest,
        llama_magi2_const_f32 denoised_audio, llama_magi2_f32 stereo,
        llama_magi2_preview_audio_stats * stats, char * error, size_t error_size) {
    error_to(error, error_size, "");
    if (stats) { *stats = {}; }
#if defined(LLAMA_SSD_STORE)
    try {
        if (!session || !session->sched || !audio_manifest || !audio_manifest[0]) {
            throw std::invalid_argument("missing MAGI-2 session or Stable Audio manifest");
        }
        auto result = llama_magi2::run_magi2_audio_native_pcm(session->experts.primary(), session->sched.get(),
            session->target, audio_manifest, llama_magi2::preview_audio_rows, denoised_audio.data, denoised_audio.count,
            stereo.data, stereo.count);
        if (stats) {
            *stats = {result.resident_load_us, result.graph_wall_us, result.readback_us, result.resample_us,
                result.stages, result.peak_persistent_bytes, result.peak_graph_bytes};
        }
        return true;
    } catch (const std::exception & e) {
        error_to(error, error_size, e.what());
    } catch (...) {
        error_to(error, error_size, "unknown native MAGI-2 audio decode error");
    }
#else
    (void) session; (void) audio_manifest; (void) denoised_audio; (void) stereo;
    error_to(error, error_size, "this build lacks the native InferSSD source store");
#endif
    return false;
}
