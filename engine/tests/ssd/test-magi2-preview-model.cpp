// SPDX-License-Identifier: Apache-2.0
#include "llama-magi2.h"

#if defined(LLAMA_MAGI2_TEST_SCHEMA)
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "llama-graph.h"
#include "models/magi2-preview-denoiser.h"
#include "models/magi2-preview-model.h"
#include "models/magi2-preview-pipeline.h"
#include "models/magi2-transformer.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/host/ledger-native.h"
#include "ggml-ssd/stream/cpu-weights.h"
#include "ssd/compute-graph.h"
#include "ssd/options.h"
#include "ssd/cpu-runtime.h"
#include "ssd/resident-tensors.h"
#endif

#include "nlohmann/json.hpp"
extern "C" {
#include "sha256.h"
}

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <chrono>
#include <memory>
#include <cstring>
#include <string>
#include <vector>
#include <utility>
#include <cstdio>
#include <cmath>
#include <set>
#include <stdexcept>

#ifdef __APPLE__
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

struct process_usage {
    uint64_t disk_read_bytes = 0, lifetime_peak_footprint = 0;
    bool observed = false;
};

static process_usage process_usage_now() {
#ifdef __APPLE__
    rusage_info_v4 value{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&value)) == 0) {
        return {value.ri_diskio_bytesread, value.ri_lifetime_max_phys_footprint, true};
    }
#endif
    return {};
}


static void require(bool condition, const char * message) {
    if (!condition) { throw std::runtime_error(message); }
}

static std::string sha_hex(const void * data, size_t bytes);

#if defined(LLAMA_MAGI2_TEST_SCHEMA)
static void test_dense_device_without_expert_provider() {
    char error[256]{};
    const std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
        llama_ssd_options_create(nullptr, nullptr, 0, nullptr, error, sizeof(error)), llama_ssd_options_free);
    require(bool(options), error);
    ggml_backend_reg registry{};
    ggml_backend_device device{};
    device.reg = &registry;
    device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; };
    ggml_backend dense{};
    dense.device = &device;
    llama_ssd_context runtime(*options);
    runtime.attach_backend(&dense, LLAMA_SPLIT_MODE_NONE);
    require(!runtime.services.gpu && !runtime.services.gpu_transport && runtime.services.dense_gpu_shares_host_memory,
        "a shared dense GPU without an expert provider did not preserve CPU expert placement and host accounting");

    const auto get_cpu = reinterpret_cast<ssd::cpu::get_api_v2>(
        ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(), "ggml_backend_cpu_ssd_api_v2"));
    require(get_cpu && ssd::cpu::valid(get_cpu()), "cannot find native SSD CPU admission API");
    const auto envelope = get_cpu()->take_room(nullptr, &runtime.settings, &runtime.services, 0, 0, UINT64_MAX);
    const auto combined = runtime.services.host->dram_bytes(4096, 8192);
    require(bool(envelope) && bool(combined) && combined.value == 12288,
        "dense GPU allocation without an expert provider bypassed shared host accounting");
}

static void reject_invalid_cpu_weight_sources(const char * fixture_path) {
    const std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> weights(
        ggml_ssd_weights_create(ggml_ssd_weights_minimum_budget()), ggml_ssd_weights_free);
    require(bool(weights), "cannot create the CPU SSD reader for invalid source fixture");
    require(!ggml_ssd_buffer_open(weights.get(), "", -1, 0, 1), "CPU SSD reader accepted a missing path");
    require(!ggml_ssd_buffer_from_direct(weights.get(), -1, 0, 1), "CPU SSD reader accepted an invalid descriptor");

    const int source = ssd::platform::open_direct(fixture_path);
    require(source >= 0, "cannot open the CPU SSD invalid-range fixture");
    const auto buffer = ggml_ssd_buffer_from_direct(weights.get(), source, UINT64_MAX, 1);
    ssd::platform::close_fd(source);
    require(!buffer, "CPU SSD reader accepted a range beyond its verified source");
}

static int compare_routed_heads(const char * manifest) {
    using namespace llama_magi2;
    constexpr int rows = 3, heads = preview_routed_heads, slots = 3, latent = preview_hidden / heads;
    std::vector<float> input(latent * heads * rows);
    std::vector<ggml_bf16_t> compact_input(input.size());
    std::vector<int32_t> ids(slots * heads * rows);
    std::vector<float> weights(ids.size());
    for (size_t i = 0; i < input.size(); ++i) {
        compact_input[i] = ggml_fp32_to_bf16(.03f * std::sin(float(i) * .013f));
        input[i] = ggml_bf16_to_fp32(compact_input[i]);
    }
    for (size_t i = 0; i < ids.size(); i += slots) {
        ids[i] = 13;
        ids[i + 1] = 89;
        ids[i + 2] = 13;
        weights[i] = .3f;
        weights[i + 1] = .4f;
        weights[i + 2] = .2f;
    }
    struct result {
        std::vector<float> output;
        uint64_t reads, bytes;
    };
    const auto run = [&](bool segmented, bool compact) {
        char error[512] = {};
        const llama_ssd_override edits[] = {{"host.budget_mib", "3072"}, {"vram.budget", "0"},
            {"host.headroom_mib", segmented ? "65536" : "512"}};
        const std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
            llama_ssd_options_create(nullptr, edits, 3, nullptr, error, sizeof(error)), llama_ssd_options_free);
        require(bool(options), error);
        auto model = llama_magi2_preview_model::open(manifest);
        auto runtime = model->make_runtime(*options);
        const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_init_by_type(
            GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), ggml_backend_free);
        require(bool(backend), "CPU backend unavailable");
        auto * cpu = backend.get();
        ggml_backend_cpu_set_n_threads(cpu, 2);
        auto * buft = ggml_backend_get_default_buffer_type(cpu);
        llama_ssd_executor_group executors;
        model->bind_experts(*runtime, executors, llama_ssd_next_context_epoch());
        auto & executor = executors.primary();
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        executor.prepare_graph(reg);
        executor.begin_request();
        llm_graph_result graph(preview_graph_nodes);
        const std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
            ggml_backend_sched_new(&cpu, &buft, 1, preview_graph_nodes, false, false), ggml_backend_sched_free);
        require(bool(sched), "CPU scheduler unavailable");
        auto * ctx = graph.get_ctx();
        auto * x = ggml_new_tensor_3d(ctx, compact ? GGML_TYPE_BF16 : GGML_TYPE_F32, latent, heads, rows);
        auto * i = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, slots, heads, rows);
        auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, slots, heads, rows);
        ggml_set_input(x);
        ggml_set_input(i);
        ggml_set_input(w);
        const ssd_cpu_sink_activation activation{SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_BF16, 0, 0, 7, nullptr, 0};
        auto * out = llama_ssd_multihead_expert_graph_node(ctx, sched.get(), cpu, graph.cpu_sink_nodes, executor, 2,
            activation, executor.layout.abi()->experts / heads, x, i, w, compact);
        require(out->type == x->type, "routed data was widened across the backend boundary");
        ggml_set_output(out);
        auto * g = graph.get_gf();
        ggml_build_forward_expand(g, out);
        std::vector<size_t> sizes;
        require(llama_ssd_prepare_compute_graph(sched.get(), g, sizes, {}), "cannot prepare the routed head fixture");
        require(llama_ssd_reserve_prepared_compute_graph(sched.get(), g, sizes, executor, UINT64_MAX, {}) &&
            ggml_backend_sched_alloc_prepared(sched.get(), g), "cannot allocate the routed head fixture");
        ggml_backend_tensor_set(x, compact ? static_cast<const void *>(compact_input.data()) : input.data(), 0,
            ggml_nbytes(x));
        ggml_backend_tensor_set(i, ids.data(), 0, ids.size() * sizeof(ids.front()));
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size() * sizeof(weights.front()));
        require(ggml_backend_sched_graph_compute(sched.get(), g) == GGML_STATUS_SUCCESS, "routed head compute failed");
        require(executor.prefill_headwise == segmented, "the live host budget selected the wrong prefill shape");
        require(executor.calls == 1 && executor.read_requests && !executor.read_errors && !executor.fallback_count,
            "not a single successful native routed layer with direct SSD reads");
        result evidence{std::vector<float>(input.size()), executor.read_requests, executor.read_bytes};
        if (compact) {
            std::vector<ggml_bf16_t> compact_output(input.size());
            ggml_backend_tensor_get(out, compact_output.data(), 0, ggml_nbytes(out));
            ggml_bf16_to_fp32_row(compact_output.data(), evidence.output.data(), compact_output.size());
        } else {
            ggml_backend_tensor_get(out, evidence.output.data(), 0, ggml_nbytes(out));
        }
        return evidence;
    };
    const auto grouped = run(false, false);
    const auto segmented = run(true, false);
    require(grouped.reads == segmented.reads && grouped.bytes == segmented.bytes,
        "separate head passes changed direct expert reads");
    require(std::all_of(segmented.output.begin(), segmented.output.end(), [](float value) { return std::isfinite(value); }),
        "nonfinite head-pass output");
    require(!std::memcmp(grouped.output.data(), segmented.output.data(), grouped.output.size() * sizeof(float)),
        "separate head passes changed expert output or duplicate-slot reduction");
    const auto compact_grouped = run(false, true);
    const auto compact_heads = run(true, true);
    require(grouped.reads == compact_grouped.reads && grouped.bytes == compact_grouped.bytes &&
        grouped.reads == compact_heads.reads && grouped.bytes == compact_heads.bytes,
        "packed routed inputs changed direct expert reads");
    for (size_t i = 0; i < grouped.output.size(); ++i) {
        const float expected = ggml_bf16_to_fp32(ggml_fp32_to_bf16(grouped.output[i]));
        require(compact_grouped.output[i] == expected && compact_heads.output[i] == expected,
            "packed BF16 output differs from the original cast of the F32 sink result");
    }
    const auto sha = sha_hex(segmented.output.data(), segmented.output.size() * sizeof(float));
    std::printf("MAGI2_SSD_HEAD_PASSES_PASS heads=%d rows=%d direct_reads=%llu direct_bytes=%llu fp32_sha256=%s\n",
        heads, rows, (unsigned long long) segmented.reads, (unsigned long long) segmented.bytes, sha.c_str());
    return 0;
}

static int compare_cpu_ssd_first_block(const char * manifest, const char * headroom) {
    using namespace llama_magi2;
    constexpr int rows = 12, columns = preview_hidden * preview_streams, phases = 3 * preview_head_dim / 8;
    std::vector<ggml_bf16_t> input(columns * rows);
    std::vector<float> sin(phases * rows), cos(sin.size());
    for (size_t i = 0; i < input.size(); ++i) { input[i] = ggml_fp32_to_bf16(.03f * std::sin(float(i) * .013f)); }
    for (size_t i = 0; i < sin.size(); ++i) {
        sin[i] = std::sin(float(i) * .017f);
        cos[i] = std::cos(float(i) * .017f);
    }
    enum class weight_path { resident, streamed, inplace, split, tiled };
    const auto run = [&](weight_path path) {
        const bool streamed = path != weight_path::resident;
        char error[512] = {};
        const llama_ssd_override overrides[] = {{"host.budget_mib", "3072"}, {"host.headroom_mib", headroom},
            {"model.hc_fused", "1"}};
        const std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
            llama_ssd_options_create(nullptr, overrides, 3, nullptr, error, sizeof(error)), llama_ssd_options_free);
        require(bool(options), error);
        auto model = llama_magi2_preview_model::open(manifest);
        auto runtime = model->make_runtime(*options);
        const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_init_by_type(
            GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), ggml_backend_free);
        require(bool(backend), "CPU backend unavailable");
        auto * cpu = backend.get();
        ggml_backend_cpu_set_n_threads(cpu, 2);
        auto * buft = ggml_backend_get_default_buffer_type(cpu);
        llama_ssd_executor_group executors;
        model->bind_experts(*runtime, executors, llama_ssd_next_context_epoch());
        llama_ssd_admitted_tensor_set resident;
        const auto & schema = llama_magi2_preview_tensor_schema();
        if (streamed) {
            model->materialize(*runtime, cpu, buft, 0, input.size() * sizeof(ggml_bf16_t));
        } else {
            const std::vector<ssd::store::safetensor_resident_tensor> specs(schema.resident.begin(),
                schema.resident.begin() + schema.block_ends.front());
            resident = llama_ssd_materialize_resident_set(*runtime->source_owner, specs, buft,
                [&](uint64_t host, uint64_t device) { return executors.primary().take_room(host, device); }, {});
        }
        const auto weights = bind_preview_block(0, [&](const std::string & name) {
            return streamed ? model->resident(name.c_str()) : resident.get(name.c_str());
        });
        require(ggml_ssd_tensor_is_weight(weights.attention.qkv) == streamed,
            "first block does not use the requested weight path");
        llm_graph_result graph(preview_graph_nodes);
        const std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
            ggml_backend_sched_new(&cpu, &buft, 1, preview_graph_nodes, false, false), ggml_backend_sched_free);
        require(bool(sched), "CPU scheduler unavailable");
        const std::unique_ptr<ggml_context, decltype(&ggml_free)> persistent(
            ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
        require(bool(persistent), "cannot create persistent first-block tensors");
        auto * residual = ggml_new_tensor_2d(persistent.get(), GGML_TYPE_BF16, columns, rows);
        const bool reuse_state = path == weight_path::inplace || path == weight_path::tiled;
        auto * output = reuse_state ? residual : ggml_new_tensor_2d(persistent.get(), GGML_TYPE_BF16, columns, rows);
        auto * s = ggml_new_tensor_2d(persistent.get(), GGML_TYPE_F32, phases, rows);
        auto * c = ggml_new_tensor_2d(persistent.get(), GGML_TYPE_F32, phases, rows);
        const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> state(
            ggml_backend_alloc_ctx_tensors_from_buft(persistent.get(), buft), ggml_backend_buffer_free);
        require(bool(state), "cannot allocate persistent first-block tensors");
        const llama_magi2_row_order order{{4, 4, 4}};
        const int64_t offsets[] = {0, rows / 2, rows};
        ggml_backend_tensor_set(residual, input.data(), 0, input.size() * sizeof(input.front()));
        ggml_backend_tensor_set(s, sin.data(), 0, sin.size() * sizeof(sin.front()));
        ggml_backend_tensor_set(c, cos.data(), 0, cos.size() * sizeof(cos.front()));
        const auto compute = [&](ggml_tensor * update) {
            require(update->op == GGML_OP_CPY && update->type == GGML_TYPE_BF16, "first dense output shape/type");
            auto * gf = graph.get_gf();
            ggml_build_forward_expand(gf, update);
            std::vector<size_t> required;
            require(llama_ssd_prepare_compute_graph(sched.get(), gf, required, {}), "cannot prepare the first-block graph");
            require(llama_ssd_reserve_prepared_compute_graph(sched.get(), gf, required, executors.primary(), UINT64_MAX, {}),
                "cannot reserve the first-block graph");
            require(ggml_backend_sched_alloc_prepared(sched.get(), gf), "cannot allocate the first-block graph");
            require(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS, "first dense block compute failed");
            ggml_backend_sched_reset(sched.get());
            graph.reset();
        };
        if (path == weight_path::split || path == weight_path::tiled) {
            auto * attention = build_preview_attention(graph.get_ctx(), residual, weights, order, s, c, offsets, 2, true);
            compute(ggml_cpy(graph.get_ctx(), attention, output));
            // Five rows cuts through a modality, exercising both offset and row counts.
            const int64_t per_graph = path == weight_path::tiled ? 5 : rows;
            for (int64_t first = 0; first < rows; first += per_graph) {
                compute(build_preview_mlp_update(graph.get_ctx(), sched.get(), cpu, graph.cpu_sink_nodes, executors.primary(),
                    output, weights, order, first, std::min<int64_t>(per_graph, rows - first)));
            }
        } else {
            auto * block = build_preview_block(graph.get_ctx(), sched.get(), cpu, graph.cpu_sink_nodes, executors.primary(),
                residual, weights, order, s, c, offsets, 2);
            compute(ggml_cpy(graph.get_ctx(), block, output));
        }
        std::vector<ggml_bf16_t> result(input.size());
        ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(result.front()));
        return result;
    };
    const auto resident = run(weight_path::resident);
    const auto streamed = run(weight_path::streamed);
    const auto inplace = run(weight_path::inplace);
    const auto split = run(weight_path::split);
    const auto tiled = run(weight_path::tiled);
    require(std::all_of(streamed.begin(), streamed.end(), [](ggml_bf16_t v) { return std::isfinite(ggml_bf16_to_fp32(v)); }),
        "nonfinite native CPU SSD output");
    require(!std::memcmp(resident.data(), streamed.data(), streamed.size() * sizeof(streamed.front())),
        "native CPU SSD and resident first dense block output differs");
    require(!std::memcmp(inplace.data(), streamed.data(), streamed.size() * sizeof(streamed.front())),
        "reusing the first dense block residual changed output");
    require(!std::memcmp(split.data(), streamed.data(), streamed.size() * sizeof(streamed.front())),
        "separate attention and MLP changed the first dense block output");
    require(!std::memcmp(tiled.data(), streamed.data(), streamed.size() * sizeof(streamed.front())),
        "row-tiled dense MLP changed the first dense block output");
    const auto sha = sha_hex(streamed.data(), streamed.size() * sizeof(streamed.front()));
    std::printf("MAGI2_CPU_SSD_BLOCK_TWIN_PASS layer=0 rows=%d output_elements=%zu bf16_sha256=%s\n", rows, streamed.size(), sha.c_str());
    return 0;
}
#endif

struct native_smoke_media {
    const char * turbo_manifest = nullptr, * rgb_output = nullptr;
    const char * audio_manifest = nullptr, * pcm_output = nullptr;
};

struct native_smoke_conditioning {
    std::vector<float> positive, negative;
    std::string capture_sha256;
};


static int run_denoise_smoke(const char * source, const char * device, const char * trace,
        int width, int height, int stop_after, bool fused_hc,
        const native_smoke_media & media = {}, const native_smoke_conditioning * real = nullptr, int32_t steps = 1,
        const char * host_budget = nullptr) {
    require(steps >= 1 && steps <= 100, "invalid Preview smoke step count");
    require(bool(media.turbo_manifest) == bool(media.rgb_output) &&
            bool(media.audio_manifest) == bool(media.pcm_output) &&
            (!media.pcm_output || media.rgb_output), "incomplete native media proof paths");
    if (media.rgb_output) {
        require(!std::filesystem::exists(std::filesystem::u8path(media.rgb_output)), "refusing to replace RGB proof file");
    }
    if (media.pcm_output) {
        require(!std::filesystem::exists(std::filesystem::u8path(media.pcm_output)) &&
                std::filesystem::absolute(std::filesystem::u8path(media.rgb_output)).lexically_normal() !=
                std::filesystem::absolute(std::filesystem::u8path(media.pcm_output)).lexically_normal(),
            "PCM proof file exists or aliases RGB");
    }
    char error[512] = {};
    const llama_ssd_override config[] = {{"vram.budget", "auto"}, {"model.hc_fused", fused_hc ? "1" : "0"},
        {"host.budget_mib", host_budget}};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
        llama_ssd_options_create(nullptr, config, host_budget ? 3 : 2, trace, error, sizeof(error)), llama_ssd_options_free);
    require(bool(options), error);

    const auto before_load = std::chrono::steady_clock::now();
    const auto load_counters = process_usage_now();
    const llama_magi2_preview_dense_budget layout = {0, width, height, steps, real ? 14 : 2, real ? 429 : 1};
    std::unique_ptr<llama_magi2_preview_session, decltype(&llama_magi2_preview_close)> session(
        llama_magi2_preview_open_budgeted(source, device, host_budget ? 3 : 6, options.get(),
            host_budget ? &layout : nullptr, error, sizeof(error)), llama_magi2_preview_close);
    require(bool(session), error);
    const auto load_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - before_load).count();
    std::printf("MAGI2_PREVIEW_RESIDENT_PASS device=%s load_us=%lld\n", device, static_cast<long long>(load_us));
    std::fflush(stdout);

    size_t nv = 0, na = 0;
    require(llama_magi2_preview_latent_sizes(width, height, &nv, &na, error, sizeof(error)), error);
    std::vector<float> v(nv), a(na), c, u;
    std::vector<float> result_v(v.size()), result_a(a.size());
    require(llama_magi2_preview_initialize_noise(width, height, 42, {v.data(), v.size()},
        {a.data(), a.size()}, error, sizeof(error)), error);
    if (!real) {
        // Deliberately synthetic conditioning to verify wiring only.
        c.resize(LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS * 2);
        u.resize(LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS);
        for (size_t i = 0; i < c.size(); ++i) { c[i] = .07f * std::sin(.013f * float(i)); }
        for (size_t i = 0; i < u.size(); ++i) { u[i] = .05f * std::cos(.009f * float(i)); }
    } else {
        std::printf("MAGI2_PREVIEW_NATIVE_CONDITION capture_sha256=%s native_rng=1 exact_reference=0\n",
            real->capture_sha256.c_str());
    }
    const auto & cond = real ? real->positive : c;
    const auto & uncond = real ? real->negative : u;
    const int32_t nc = real ? 14 : 2, nu = real ? 429 : 1;
    std::printf("MAGI2_PREVIEW_INPUT_HASH video=%s audio=%s cond=%s uncond=%s\n",
        sha_hex(v.data(), v.size()*sizeof(float)).c_str(), sha_hex(a.data(), a.size()*sizeof(float)).c_str(),
        sha_hex(cond.data(), cond.size()*sizeof(float)).c_str(), sha_hex(uncond.data(), uncond.size()*sizeof(float)).c_str());
    const llama_magi2_preview_request request{width, height, steps, nc, nu, {v.data(), v.size()}, {a.data(), a.size()},
        {cond.data(), cond.size()}, {uncond.data(), uncond.size()}, {result_v.data(), result_v.size()}, {result_a.data(), result_a.size()}};
    llama_magi2_preview_stats stats{};
    const auto denoise_counters = process_usage_now();
    const auto status = llama_magi2_preview_denoise(session.get(), &request, &stats,
        [](size_t step, int32_t layer, uint64_t us, void * data) {
            const int stop = *static_cast<const int *>(data);
            if (layer % 5 == 0 || layer == 39 || layer == stop) {
                std::printf("MAGI2_PREVIEW_BLOCK step=%zu layer=%d wall_us=%llu\n", step, layer,
                            static_cast<unsigned long long>(us));
                std::fflush(stdout);
            }
            return layer != stop;
        }, &stop_after, error, sizeof(error));
    if (stop_after >= 0) {
        require(status == LLAMA_MAGI2_PREVIEW_CANCELLED, error[0] ? error : "did not cancel after the requested block");
        const auto nonzero = [](float x) { return x != 0.0f; };
        require(std::none_of(result_v.begin(), result_v.end(), nonzero) &&
            std::none_of(result_a.begin(), result_a.end(), nonzero), "cancelled graph published partial latents");
        std::printf("MAGI2_PREVIEW_BLOCK_PROBE layer=%d shape=%dx%d cancelled_without_outputs=1\n", stop_after, width, height);
        return 0;
    }
    require(status == LLAMA_MAGI2_PREVIEW_OK, error);
    const auto final_counters = process_usage_now();
    const auto delta = [](const std::vector<float> & a0, const std::vector<float> & a1) {
        double sum = 0;
        for (size_t i = 0; i < a0.size(); ++i) {
            require(std::isfinite(a1[i]), "nonfinite denoiser output");
            const double d = double(a1[i]) - a0[i];
            sum += d * d;
        }
        return std::sqrt(sum / a0.size());
    };
    const double d_v = delta(v, result_v), d_a = delta(a, result_a);
    require(d_v > 1e-6 && d_a > 1e-6 && stats.expert_calls == 36*uint64_t(steps) && stats.expert_reads > 0,
        "denoiser did not update both native latents or did not read actual experts");
    std::printf("MAGI2_PREVIEW_DENOISE_SMOKE device=%s shape=%dx%d steps=%d blocks=40 synthetic_conditioning=%d "
        "expert_calls=%llu read_requests=%llu runtime_bytes=%llu request_prepare_us=%llu denoise_us=%llu "
        "peak_device_workspace_bytes=%zu video_update_rms=%.7g audio_update_rms=%.7g\n",
        device, width, height, steps, real ? 0 : 1, static_cast<unsigned long long>(stats.expert_calls),
        static_cast<unsigned long long>(stats.expert_reads), static_cast<unsigned long long>(stats.expert_read_bytes),
        static_cast<unsigned long long>(stats.preparation_us), static_cast<unsigned long long>(stats.denoise_us),
        stats.peak_device_workspace_bytes, d_v, d_a);
    if (load_counters.observed && denoise_counters.observed && final_counters.observed &&
            load_counters.disk_read_bytes <= denoise_counters.disk_read_bytes &&
            denoise_counters.disk_read_bytes <= final_counters.disk_read_bytes) {
        std::printf("MAGI2_PREVIEW_DARWIN_USAGE load_disk_read_bytes=%llu request_disk_read_bytes=%llu "
            "lifetime_peak_phys_footprint=%llu\n",
            static_cast<unsigned long long>(denoise_counters.disk_read_bytes - load_counters.disk_read_bytes),
            static_cast<unsigned long long>(final_counters.disk_read_bytes - denoise_counters.disk_read_bytes),
            static_cast<unsigned long long>(final_counters.lifetime_peak_footprint));
    }
    require(llama_magi2_preview_begin_media(session.get(), error, sizeof(error)), error);
    require(llama_magi2_preview_begin_media(session.get(), error, sizeof(error)), error);
    llama_magi2_preview_stats released_stats{};
    require(llama_magi2_preview_denoise(session.get(), &request, &released_stats, nullptr, nullptr,
                error, sizeof(error)) == LLAMA_MAGI2_PREVIEW_ERROR && error[0] && released_stats.expert_calls == 0,
            "denoising after media transition must fail before running experts");
    std::puts("MAGI2_PREVIEW_MEDIA_PHASE_PASS");
    if (media.turbo_manifest && media.rgb_output) {
        // Keep the validated full-shape denoised latents independently
        // recoverable. A later codec/device refusal must not turn into an
        // unnecessary repeat of the original expensive expert pass.
        if (real && width == 448 && height == 256) {
            const auto video_path = std::filesystem::u8path(std::string(media.rgb_output) + ".video-latent.f32le");
            const auto audio_path = std::filesystem::u8path(std::string(media.rgb_output) + ".audio-latent.f32le");
            require(!std::filesystem::exists(video_path) && !std::filesystem::exists(audio_path),
                "refusing to replace completed latent checkpoints");
            const auto write_latent = [](const std::filesystem::path & path, const std::vector<float> & data) {
                const size_t bytes = data.size()*sizeof(float);
                std::ofstream out(path, std::ios::binary);
                require(bool(out.write(reinterpret_cast<const char *>(data.data()), bytes)) && bool(out.flush()),
                    "cannot write completed native latent checkpoint");
                return sha_hex(data.data(), bytes);
            };
            const auto video_sha = write_latent(video_path, result_v);
            const auto audio_sha = write_latent(audio_path, result_a);
            std::printf("MAGI2_PREVIEW_LATENT_CHECKPOINT video_floats=%zu audio_floats=%zu video_sha=%s audio_sha=%s\n",
                result_v.size(), result_a.size(), video_sha.c_str(), audio_sha.c_str());
        }
        std::puts("MAGI2_PREVIEW_NATIVE_VIDEO_BEGIN");
        std::fflush(stdout);
        constexpr size_t frames = 125, channels = 3;
        std::vector<uint8_t> rgb(size_t(width)*height*frames*channels);
        llama_magi2_preview_video_stats decode{};
        const auto started = std::chrono::steady_clock::now();
        require(llama_magi2_preview_decode_video_rgb8(session.get(), media.turbo_manifest, width, height,
            {result_v.data(), result_v.size()}, rgb.data(), rgb.size(), &decode, error, sizeof(error)), error);
        const auto video_wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
        const auto extrema = std::minmax_element(rgb.begin(), rgb.end());
        require(*extrema.first < *extrema.second && decode.stages > 0, "constant or empty RGB output");

        std::vector<float> pcm;
        llama_magi2_preview_audio_stats audio{};
        constexpr size_t stereo_frames = 441000;
        long long audio_wall_us = 0;
        double stereo_rms = 0, stereo_diff_rms = 0;
        if (media.audio_manifest && media.pcm_output) {
            std::puts("MAGI2_PREVIEW_NATIVE_AUDIO_BEGIN");
            std::fflush(stdout);
            pcm.resize(stereo_frames*2);
            const auto audio_started = std::chrono::steady_clock::now();
            require(llama_magi2_preview_decode_audio_pcm(session.get(), media.audio_manifest,
                {result_a.data(), result_a.size()}, {pcm.data(), pcm.size()}, &audio, error, sizeof(error)), error);
            audio_wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - audio_started).count();
            double sq = 0, stereo_diff = 0;
            for (size_t i = 0; i < stereo_frames; ++i) {
                const double left = pcm[i*2], right = pcm[i*2+1];
                require(std::isfinite(left) && std::isfinite(right), "nonfinite native PCM");
                sq += left*left + right*right;
                stereo_diff += (left-right)*(left-right);
            }
            stereo_rms = std::sqrt(sq/(stereo_frames*2));
            stereo_diff_rms = std::sqrt(stereo_diff/stereo_frames);
            require(stereo_rms > 1e-6 && stereo_diff_rms > 1e-6 && audio.stages > 0, "empty or mono native PCM");
        }

        // Do not write a partial pair if either requested native decoder fails.
        std::ofstream rgb_file(std::filesystem::u8path(media.rgb_output), std::ios::binary);
        require(bool(rgb_file.write(reinterpret_cast<const char *>(rgb.data()), rgb.size())) && bool(rgb_file.flush()),
            "cannot write RGB proof");
        std::printf("MAGI2_PREVIEW_VIDEO_SMOKE shape=%dx%d frames=%zu fps=12.5 decode_graph_us=%llu decode_wall_us=%lld "
            "rgb_sha=%s synthetic_conditioning=%d audio_decoded=%d\n", width, height, frames,
            static_cast<unsigned long long>(decode.graph_wall_us), static_cast<long long>(video_wall_us),
            sha_hex(rgb.data(), rgb.size()).c_str(), real ? 0 : 1, pcm.empty() ? 0 : 1);
        if (!pcm.empty()) {
            std::ofstream pcm_file(std::filesystem::u8path(media.pcm_output), std::ios::binary);
            const size_t bytes = pcm.size()*sizeof(float);
            require(bool(pcm_file.write(reinterpret_cast<const char *>(pcm.data()), bytes)) && bool(pcm_file.flush()),
                "cannot write PCM proof");
            std::printf("MAGI2_PREVIEW_AUDIO_SMOKE stereo_frames=%zu hz=44100 rms=%.8g stereo_diff_rms=%.8g "
                "decode_graph_us=%llu resample_us=%llu audio_wall_us=%lld pcm_sha=%s\n",
                stereo_frames, stereo_rms, stereo_diff_rms, static_cast<unsigned long long>(audio.graph_wall_us),
                static_cast<unsigned long long>(audio.resample_us), audio_wall_us, sha_hex(pcm.data(), bytes).c_str());
        }
        const auto after_media = process_usage_now();
        if (final_counters.observed && after_media.observed && after_media.disk_read_bytes >= final_counters.disk_read_bytes) {
            std::printf("MAGI2_PREVIEW_DARWIN_MEDIA_USAGE media_disk_read_bytes=%llu lifetime_peak_phys_footprint=%llu\n",
                static_cast<unsigned long long>(after_media.disk_read_bytes - final_counters.disk_read_bytes),
                static_cast<unsigned long long>(after_media.lifetime_peak_footprint));
        }
    }
    return 0;
}

using json = nlohmann::json;
namespace fs = std::filesystem;

static std::string sha_hex(const void * data, size_t bytes) {
    const char digits[] = "0123456789abcdef";
    unsigned char sum[SHA256_DIGEST_SIZE]{};
    sha256_hash(sum, static_cast<const unsigned char *>(data), bytes);
    std::string result(2 * sizeof(sum), 0);
    for (size_t i = 0; i < sizeof(sum); ++i) {
        result[2*i] = digits[sum[i] >> 4];
        result[2*i+1] = digits[sum[i] & 0x0f];
    }
    return result;
}

static std::vector<char> read_metadata(const fs::path & file, size_t limit) {
    const auto size = fs::file_size(file);
    require(size && size <= limit, "unexpected metadata file size");
    std::ifstream in(file, std::ios::binary);
    std::vector<char> bytes(static_cast<size_t>(size));
    require(bool(in.read(bytes.data(), bytes.size())) && in.peek() == std::ifstream::traits_type::eof(),
        "cannot read fixed metadata file");
    return bytes;
}

static std::vector<float> read_tensor(const fs::path & entries_dir, const json & j,
        size_t rows, size_t channels, const char * order) {
    require(j.at("dtype") == "f32le" && j.at("shape") == json::array({rows, channels}) && j.at("row_order") == order,
        "replay tensor dtype, shape or row order mismatch");
    const fs::path name = fs::u8path(j.at("file").get<std::string>());
    require(!name.empty() && name.filename() == name && name != "." && name != ".." && !name.has_root_name(),
        "replay tensors must be named siblings of the input manifest");
    const auto where = entries_dir / name;
    const auto count = rows*channels, bytes = count*sizeof(float);
    require(fs::is_regular_file(where) && fs::file_size(where) == bytes, "replay tensor size mismatch");
    std::ifstream in(where, std::ios::binary);
    std::vector<float> values(count);
    require(bool(in.read(reinterpret_cast<char *>(values.data()), bytes)) && in.peek() == std::ifstream::traits_type::eof(),
        "cannot read exact replay tensor bytes");
    require(j.at("sha256") == sha_hex(values.data(), bytes), "replay tensor checksum mismatch");
    require(std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }), "nonfinite replay tensor");
    return values;
}

static json write_tensor(const fs::path & directory, const char * file, const std::vector<float> & values,
        size_t rows, size_t channels, const char * order) {
    const size_t bytes = values.size()*sizeof(float);
    require(values.size() == rows*channels && std::all_of(values.begin(), values.end(),
        [](float v) { return std::isfinite(v); }), "native decoded latent has an invalid shape or nonfinite values");
    std::ofstream out(directory / file, std::ios::binary | std::ios::out);
    require(bool(out.write(reinterpret_cast<const char *>(values.data()), bytes)) && bool(out.flush()),
        "cannot write native denoiser output");
    return {{"file", file}, {"dtype", "f32le"}, {"shape", json::array({rows, channels})},
        {"row_order", order}, {"sha256", sha_hex(values.data(), bytes)}};
}

static int run_denoise_replay(const char * source, const char * device, const char * trace, const char * input_manifest,
        const char * output_directory) {
    const uint32_t little = 1;
    require(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
        *reinterpret_cast<const unsigned char *>(&little) == 1, "replay requires IEEE F32 little-endian host");
    const auto fixture = fs::u8path(input_manifest);
    const auto bytes = read_metadata(fixture, 1u << 20);
    const auto j = json::parse(bytes);
    const auto model = read_metadata(fs::u8path(source), 16u << 20);
    constexpr char expected_model[] = "1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c";
    constexpr char expected_revision[] = "2dea51b64db47ee5b4402d36fd90829a0c58913b";
    constexpr char expected_prompt[] = "A small brass bell swings and rings three times in a quiet room.";
    constexpr char negative_sha[] = "5ac0746de6c7e0388a16122d9c7e751b1cb067242218bf6f41ec1e88271cdcb9";
    require(j.at("format") == "inferssd-magi2-preview-replay-v1" &&
            j.at("model_revision") == expected_revision && j.at("model_index_sha256") == expected_model &&
            sha_hex(model.data(), model.size()) == expected_model, "unrecognized Preview replay fixture or checkpoint");
    require(j.at("prompt") == expected_prompt && j.at("negative_prompt_sha256") == negative_sha &&
            j.at("seed") == 42 && j.at("width") == 448 && j.at("height") == 256 &&
            j.at("refiner") == false && j.at("prompt_enhancement") == false,
            "replay fixture differs from the fixed Preview reference");
    const int steps = j.at("steps").get<int32_t>();
    require(steps >= 1 && steps <= 100, "unsupported replay step count");
    const auto & tensors = j.at("tensors");
    auto v = read_tensor(fixture.parent_path(), tensors.at("initial_video"), 14336, 48, "t,h,w,channel");
    auto a = read_tensor(fixture.parent_path(), tensors.at("initial_audio"), 250, 64, "time,channel");
    auto c = read_tensor(fixture.parent_path(), tensors.at("cond_text"), 14, 5120, "token,channel");
    auto u = read_tensor(fixture.parent_path(), tensors.at("uncond_text"), 429, 5120, "token,channel");

    const auto out_dir = fs::u8path(output_directory);
    require(!fs::exists(out_dir), "replay output directory already exists");
    require(!fs::exists(fs::u8path(trace)), "replay trace path already exists");
    std::vector<float> result_v(v.size()), result_a(a.size());
    const llama_magi2_preview_request request{448, 256, steps, 14, 429, {v.data(), v.size()}, {a.data(), a.size()},
        {c.data(), c.size()}, {u.data(), u.size()}, {result_v.data(), result_v.size()}, {result_a.data(), result_a.size()}};
    char error[512]{};
    const llama_ssd_override conf[] = {{"vram.budget", "auto"}};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> settings(
        llama_ssd_options_create(nullptr, conf, 1, trace, error, sizeof(error)), llama_ssd_options_free);
    require(bool(settings), error);
    std::unique_ptr<llama_magi2_preview_session, decltype(&llama_magi2_preview_close)> session(
        llama_magi2_preview_open(source, device, 6, settings.get(), error, sizeof(error)), llama_magi2_preview_close);
    require(bool(session), error);
    llama_magi2_preview_stats stats{};
    require(llama_magi2_preview_denoise(session.get(), &request, &stats,
        [](size_t step, int32_t layer, uint64_t wall, void *) {
            if (layer == 39) {
                std::printf("MAGI2_PREVIEW_REPLAY_STEP step=%zu last_block_wall_us=%llu\n",
                            step, static_cast<unsigned long long>(wall));
                std::fflush(stdout);
            }
            return true;
        }, nullptr, error, sizeof(error)) == LLAMA_MAGI2_PREVIEW_OK, error);
    require(fs::create_directory(out_dir), "could not create the new output directory");
    const auto video = write_tensor(out_dir, "video-latent.f32", result_v, 14336, 48, "t,h,w,channel");
    const auto audio = write_tensor(out_dir, "audio-latent.f32", result_a, 250, 64, "time,channel");
    const json result = {{"format", "inferssd-magi2-preview-denoiser-output-v1"},
        {"input_fixture_sha256", sha_hex(bytes.data(), bytes.size())}, {"model_index_sha256", expected_model},
        {"device", device}, {"steps", steps}, {"denoiser_only", true}, {"denoise_us", stats.denoise_us},
        {"runtime_expert_read_bytes", stats.expert_read_bytes}, {"video_latent", video}, {"audio_latent", audio}};
    std::ofstream report(out_dir / "manifest.json");
    require(bool(report << result.dump(2) << '\n') && bool(report.flush()), "cannot write replay result metadata");
    std::printf("MAGI2_PREVIEW_REPLAY_PASS steps=%d denoiser_only=1\n", steps);
    return 0;
}

static native_smoke_conditioning read_native_conditioning(const char * manifest) {
    const uint32_t little = 1;
    require(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
        *reinterpret_cast<const unsigned char *>(&little) == 1, "conditioning fixture requires IEEE F32 little endian");
    const fs::path path = fs::u8path(manifest);
    const auto bytes = read_metadata(path, 1u << 20);
    const auto j = json::parse(bytes);
    constexpr char prompt[] = "A small brass bell swings and rings three times in a quiet room.";
    const bool has_prompt = j.contains("prompt"), has_prompt_sha = j.contains("prompt_sha256");
    require(j.at("format") == "inferssd-magi2-preview-native-conditioning-v1" &&
            j.at("model_revision") == "2dea51b64db47ee5b4402d36fd90829a0c58913b" &&
            (has_prompt || has_prompt_sha) && (!has_prompt || j.at("prompt") == prompt) &&
            (!has_prompt_sha || j.at("prompt_sha256") == sha_hex(prompt, sizeof(prompt)-1)) &&
            (!j.contains("denoiser_seed") || j.at("denoiser_seed") == 42) &&
            j.at("negative_prompt_sha256") == "5ac0746de6c7e0388a16122d9c7e751b1cb067242218bf6f41ec1e88271cdcb9" &&
            j.at("hidden_layer") == 62 && j.at("native_encoder") == true,
        "native conditioning fixture does not identify the fixed Preview Qwen encoder/case");
    const auto & tensors = j.at("tensors");
    auto cond = read_tensor(path.parent_path(), tensors.at("cond_text"), 14, 5120, "token,channel");
    auto uncond = read_tensor(path.parent_path(), tensors.at("uncond_text"), 429, 5120, "token,channel");
    return {std::move(cond), std::move(uncond), sha_hex(bytes.data(), bytes.size())};
}

int main(int argc, char ** argv) {
    try {
#if defined(LLAMA_MAGI2_TEST_SCHEMA)
        test_dense_device_without_expert_provider();
        constexpr uint64_t mib = 1 << 20;
        const auto select = [mib](uint64_t available) {
            const auto room = ssd::host::dense_device_commit_budget(available, 512 * mib, 384 * mib, 32 * mib, 32 * mib);
            const auto reserve = [&](uint32_t pass_rows, int) {
                return uint64_t(pass_rows) * mib <= room.spare;
            };
            return llama_ssd_reserve_prefill_heads(16, 12, reserve);
        };
        require(select(1088 * mib) == 1 && select(1088 * mib - 1) == 12 &&
                select(912 * mib) == 12 && select(912 * mib - 1) == 0,
            "grouped and independent expert passes respect the commit remaining after graph and ring reservation");
        uint64_t free_workspace = 256 * mib, dense_held = 48 * mib, request = 200 * mib;
        bool release_started = false;
        const auto missing = [&] { return request - std::min(request, free_workspace); };
        const auto release_previous = [&] { release_started = true; };
        const auto return_optional = [&](uint64_t bytes) {
            require(release_started && bytes == 44 * mib, "only the new request deficit is reclaimed");
            if (!dense_held) { return false; }
            free_workspace += dense_held;
            dense_held = 0;
            return true;
        };
        require(llama_magi2::preview_reclaim_workspace(missing, release_previous, return_optional) &&
                !release_started && dense_held == 48 * mib, "the small request retains its optional layers");
        request = 300 * mib;
        require(llama_magi2::preview_reclaim_workspace(missing, release_previous, return_optional) &&
                release_started && !dense_held && free_workspace == 304 * mib,
                "the larger request succeeds after returning the older request's optional layer");
        {
            // Two requests reuse one admission context with a retained device
            // allocation and an old graph arena debited to the same host budget.
            ssd::host::client_config config;
            config.unified = true;
            ssd::host::process_arbiter::reader reader;
#if defined(__linux__)
            reader = [mib](const std::string & path, std::string & out) {
                if (path == "/proc/self/cgroup") { out = "0::/magi2-pressure\n"; }
                else if (path == "/sys/fs/cgroup/magi2-pressure/memory.max") { out = std::to_string(128 * mib); }
                else if (path == "/sys/fs/cgroup/magi2-pressure/memory.current") { out = "0"; }
                else if (path == "/sys/fs/cgroup/magi2-pressure/memory.stat") {
                    out = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
                }
                else if (path == "/proc/meminfo") { out = "MemAvailable: 4194304 kB\n"; }
                else { return false; }
                return true;
            };
#else
            uint64_t process_use = 0;
            require(ssd::host::native::process_use(process_use), "cannot read process memory for the staging fixture");
            config.budget_bytes = process_use + 128 * mib;
#endif
            const auto owner = std::make_shared<ssd::host::process_arbiter>(reader);
            auto context = owner->make_client();
            require(bool(context) && bool(context.value->configure(config)), "cannot configure the shared staging fixture");
            auto old_dense = context.value->take(0, 80 * mib);
            auto old_arena = context.value->take(16 * mib);
            require(bool(old_dense) && bool(old_arena), "cannot reserve the earlier request's optional memory");
            int releases = 0, returns = 0;
            const auto release_arena = [&] { ++releases; old_arena.value.cancel(); };
            const auto give_back = [&](uint64_t bytes) {
                require(releases == 1 && bytes > 0 && returns == 0, "host staging must reclaim after the old arena");
                ++returns;
                old_dense.value.cancel();
                return true;
            };
            auto small = llama_magi2::preview_admit_workspace([&] { return context.value->take(16 * mib); },
                release_arena, give_back);
            require(bool(small) && !releases && !returns, "small host staging should retain prior dense placement");
            small.value.cancel();
            require(!context.value->take(80 * mib), "the larger host staging must initially be refused");
            auto large = llama_magi2::preview_admit_workspace([&] { return context.value->take(80 * mib); },
                release_arena, give_back);
            require(bool(large) && releases == 1 && returns == 1,
                "the same denoiser context should admit host staging after synchronized dense giveback");
        }
        ssd::host::room unbounded;
        unbounded.system = true;
        unbounded.available = 5120 * mib;
        unbounded.floor = 512 * mib;
        unbounded.system_surplus = 4608 * mib;
        require(llama_magi2_preview_cpu_weight_budget(unbounded, 608 * mib, 10 * 1024 * mib) == 4000 * mib,
                "an unbounded cgroup still limits the CPU matrix cache by readable system room");
        require(llama_magi2_preview_cpu_weight_budget(unbounded, 4608 * mib, 10 * 1024 * mib) ==
                ggml_ssd_weights_minimum_budget(),
                "mandatory request buffers at the room boundary leave only the reader minimum");
        constexpr auto full_pass = ssd_vram_grouped_pass_size(29189, 3248);
        constexpr uint64_t free_vram = 1024 * mib;
        const auto commit_only = ssd::host::dense_device_commit_budget(3 * 1024 * mib, 0, full_pass.commit(), 0, 0);
        require(full_pass.device == 762183168 && full_pass.host == 762183168 &&
                full_pass.commit() == 1524366336 && full_pass.device < free_vram &&
                full_pass.commit() > free_vram && commit_only.spare > free_vram - full_pass.device,
                "ample commit and tight VRAM must leave room for dense weights beside the device portion of the pass");
        constexpr uint64_t shared_room = 2048 * mib, first_dense_layer = 679919616;
        require(first_dense_layer <= shared_room - full_pass.device &&
                first_dense_layer > shared_room - full_pass.commit(),
                "the same cold pass should admit this layer on discrete VRAM and stream it on shared memory");
#if defined(__linux__)
        {
            auto owner = std::make_shared<ssd::host::process_arbiter>([](const std::string & path, std::string & out) {
                if (path == "/proc/self/cgroup") { out = "0::/magi2-pass\n"; }
                else if (path == "/sys/fs/cgroup/magi2-pass/memory.max") { out = "2684354560"; }
                else if (path == "/sys/fs/cgroup/magi2-pass/memory.current") { out = "0"; }
                else if (path == "/sys/fs/cgroup/magi2-pass/memory.stat") {
                    out = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
                }
                else if (path == "/proc/meminfo") { out = "MemAvailable: 2621440 kB\n"; }
                else { return false; }
                return true;
            });
            auto context = owner->make_client();
            ssd::host::client_config config;
            config.unified = true;
            require(bool(context) && bool(context.value->configure(config)), "cannot configure the unified pass ledger");
            auto & client = *context.value;
            auto device_only = client.take(0, full_pass.device, ssd::host::requester::pass);
            require(bool(device_only) && bool(client.take(first_dense_layer, 0, ssd::host::requester::ram_cache)),
                "the fixture must expose the mistaken device-only placement");
            device_only.value.cancel();
            auto both = client.take(full_pass.host, full_pass.device, ssd::host::requester::pass);
            require(bool(both) && !client.take(first_dense_layer, 0, ssd::host::requester::ram_cache),
                "both outstanding pass allocations must stay charged through optional admission");
            both.value.cancel();
            require(bool(client.take(first_dense_layer, 0, ssd::host::requester::ram_cache)),
                "returning the forecast ticket must restore its host budget");
        }
#endif
        if (argc == 3 && std::string(argv[1]) == "--compare-routed-heads") {
            return compare_routed_heads(argv[2]);
        }
        if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--compare-cpu-ssd-first-block") {
            return compare_cpu_ssd_first_block(argv[2], argc == 4 ? argv[3] : "512");
        }
#endif
        if (argc == 4 && std::string(argv[1]) == "--denoise-cpu-ssd-probe") {
            // An explicit host cap fits the request and one dense block's working graph, with no room for the full model.
            return run_denoise_smoke(argv[2], "CPU", argv[3], 16, 16, 0, true, {}, nullptr, 1, "2048");
        }
        if (argc == 13 && std::string(argv[1]) == "--denoise-native-conditioned-av") {
            const auto condition = read_native_conditioning(argv[9]);
            const auto raw_model = read_metadata(fs::u8path(argv[2]), 16u << 20);
            require(sha_hex(raw_model.data(), raw_model.size()) ==
                "1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c",
                "native conditioned smoke requires the pinned original denoiser index");
            return run_denoise_smoke(argv[2], argv[3], argv[4], std::stoi(argv[10]), std::stoi(argv[11]), -1,
                true, {argv[5], argv[7], argv[6], argv[8]}, &condition, std::stoi(argv[12]));
        }
        if (argc == 7 && std::string(argv[1]) == "--denoise-video-smoke") {
            return run_denoise_smoke(argv[2], argv[3], argv[4], 16, 16, -1, true, {argv[5], argv[6], nullptr, nullptr});
        }
        if (argc == 9 && std::string(argv[1]) == "--denoise-av-smoke") {
            return run_denoise_smoke(argv[2], argv[3], argv[4], 16, 16, -1, true, {argv[5], argv[7], argv[6], argv[8]});
        }
        if (argc == 7 && std::string(argv[1]) == "--denoise-replay") {
            return run_denoise_replay(argv[2], argv[3], argv[4], argv[5], argv[6]);
        }
        if (argc >= 7 && argc <= 9 && std::string(argv[1]) == "--denoise-smoke") {
            const int stop = argc >= 8 ? std::stoi(argv[7]) : -1;
            const int fused = argc == 9 ? std::stoi(argv[8]) : 1;
            require(stop >= -1 && stop <= 39 && (fused == 0 || fused == 1), "invalid layer/HC probe");
            return run_denoise_smoke(argv[2], argv[3], argv[4], std::stoi(argv[5]), std::stoi(argv[6]), stop, fused != 0);
        }
        require(sha_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "native replay SHA-256 test vector");
        char msg[256]{};
        size_t v = 0, a = 0;
        require(llama_magi2_preview_latent_sizes(448, 256, &v, &a, msg, sizeof(msg)) && v == 688128 && a == 16000,
            "public Preview geometry for official workload changed");
        require(!llama_magi2_preview_latent_sizes(0, 0, &v, &a, msg, sizeof(msg)) && msg[0],
            "public geometry did not reject an invalid shape");
        require(!llama_magi2_preview_begin_media(nullptr, msg, sizeof(msg)) && msg[0],
            "media transition did not reject a null session");
#if defined(LLAMA_MAGI2_TEST_SCHEMA)
        reject_invalid_cpu_weight_sources(argv[0]);
        const llama_ssd_override settings[] = {{"host.budget_mib", "1536"}, {"host.headroom_mib", "128"},
            {"vram.budget", "536870912"}, {"vram.reserve_mib", "128"}};
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> denoiser(
            llama_ssd_options_create(nullptr, settings, 4, "denoiser.jsonl", msg, sizeof(msg)), llama_ssd_options_free);
        require(bool(denoiser), msg);
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> encoder(
            llama_magi2_preview_encoder_options(denoiser.get(), msg, sizeof(msg)), llama_ssd_options_free);
        require(bool(encoder), msg);
        require(encoder->telemetry_file.empty() && *encoder->settings.integer("host.budget_mib") == 1536 &&
                *encoder->settings.integer("host.headroom_mib") == 128 &&
                encoder->settings.find("vram.budget")->origin == "default" &&
                encoder->settings.find("vram.reserve_mib")->origin == "default" &&
                *denoiser->settings.integer("vram.reserve_mib") == 128,
                "MAGI-2 CPU encoder has incorrect host limits or denoiser settings");
        require(llama_magi2_preview_encoder_explicit_vram_reserve(denoiser.get()) == 128 &&
                llama_magi2_preview_encoder_explicit_vram_reserve(encoder.get()) == -1,
                "MAGI-2 encoder lost the provenance of the user's VRAM reserve");
        for (int32_t reserve : {0, 1024, 4096}) {
            std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> gpu_encoder(
                llama_magi2_preview_encoder_gpu_options(encoder.get(), reserve, msg, sizeof(msg)), llama_ssd_options_free);
            require(bool(gpu_encoder), msg);
            llama_ssd_context gpu_context(*gpu_encoder);
            require(gpu_context.services.gpu_reserve_bytes == (uint64_t(reserve) << 20) &&
                    gpu_context.settings.find("vram.budget")->origin == "default" &&
                    *gpu_context.settings.integer("host.budget_mib") == 1536,
                    "MAGI-2 GPU encoder did not apply the fitted VRAM allocation floor");
        }
        const llama_magi2::preview_t2v_layout direct_layout(16, 16, 2, 1);
        std::vector<float> direct_v(size_t(direct_layout.video_rows()*48)), direct_a(size_t(direct_layout.audio_rows()*64));
        std::vector<float> api_v(direct_v.size()), api_a(direct_a.size());
        llama_magi2::initialize_preview_noise(direct_layout, 42, direct_v.data(), direct_v.size(), direct_a.data(), direct_a.size());
        require(llama_magi2_preview_initialize_noise(16, 16, 42, {api_v.data(), api_v.size()},
            {api_a.data(), api_a.size()}, msg, sizeof(msg)), msg);
        require(api_v == direct_v && api_a == direct_a, "public vs direct fixture changed initial latents");
        const auto & schema = llama_magi2_preview_tensor_schema();
        require(schema.experts.size() == 108 && schema.resident.size() == 1227, "Preview geometry changed");
        require(schema.resident_bytes == 10674696448ull, "Preview resident byte total changed");
        const auto buft = ggml_backend_cpu_buffer_type();
        const llama_magi2::preview_t2v_layout short_request(16, 16, 1, 0), long_request(16, 16, 1025, 0);
        const auto short_workspace = llama_magi2::preview_request_bytes(short_request, 1, buft);
        const auto long_workspace = llama_magi2::preview_request_bytes(long_request, 1, buft);
        const auto multi_step = llama_magi2::preview_request_bytes(long_request, 2, buft);
        const auto aligned_weights = llama_magi2_preview_resident_bytes(buft);
        const uint64_t room = 10220ull << 20;
        require(long_workspace >= 60947240 && multi_step > long_workspace &&
                aligned_weights + short_workspace <= room && aligned_weights + long_workspace > room,
                "native MAGI-2 residency omits aligned conditioning, rotary tables, indices, times or solver history");
        std::printf("MAGI2_PREVIEW_REQUEST_BYTES positive=1025 negative=0 aligned=%zu full=%zu multi_step=%zu\n",
                long_workspace, aligned_weights + long_workspace, multi_step);
        // 448×256 now keeps one 29,189 × 12,288 BF16 residual across graphs.
        constexpr uint64_t windows_mandatory = 475513984, windows_request = 740406016;
        const auto floor = [&](unsigned weights) {
            return windows_mandatory + llama_magi2_preview_stream_workspace(windows_request, weights);
        };
        const auto slots = [&](uint64_t budget) {
            return llama_magi2_preview_ring_weights(budget, windows_mandatory, windows_request);
        };
        require(floor(4) == 3408372920 && floor(2) == 2804393144 && floor(1) == 2502403256 &&
                slots(0) == 4 && slots(floor(4)) == 4 && slots(floor(4) - 1) == 2 &&
                slots(3000000000) == 2 && slots(floor(2) - 1) == 1 &&
                slots(floor(1)) == 1 && slots(floor(1) - 1) == 0,
                "MAGI-2 staged workspace must match the allocated ring width at each budget boundary");
        size_t f32 = 0, bf16 = 0, ema = 0;
        std::set<std::string> names;
        for (const auto & tensor : schema.experts) {
            require(names.insert(tensor.name).second && tensor.experts == 3072, "expert declaration");
        }
        for (const auto & tensor : schema.resident) {
            require(names.insert(tensor.name).second, "resident/expert name collision");
            if (!tensor.preferred_if_same_shape.empty()) {
                require(tensor.preferred_if_same_shape == tensor.name + "_ema", "unexpected EMA replacement");
                ++ema;
            }
            if (tensor.dtype == "F32") { ++f32; }
            else if (tensor.dtype == "BF16") { ++bf16; }
            else { throw std::runtime_error("unsupported Preview resident dtype"); }
        }
        require(f32 == 883 && bf16 == 344 && ema == 36, "Preview resident dtype count changed");
        require(names.count("block.layers.2.mlp.moe_mlp.gate") &&
                names.count("block.layers.37.mlp.moe_mlp.router.expert_bias"), "resident router missing");
        std::puts("MAGI2_PREVIEW_SCHEMA_PASS resident_tensors=1227 resident_bytes=10674696448 expert_tensors=108 ema_aliases=36");
        if (argc == 2) {
            // Opt-in original checkpoint check: headers and logical expert metadata
            // only, no model/session execution, buffers, GPU or weights materialized.
            auto model = llama_magi2_preview_model::open(argv[1]);
            require(!model->materialized() && model->resident("pre_adapter.video_embedder.weight") == nullptr,
                    "metadata open materialized resident payload");
            const auto layout = ssd::store::expert_layout::build(model->routed_layers(), model->source());
            const auto & abi = *layout.abi();
            require(abi.n_layers == 36 && abi.experts == 3072 && abi.latent == 256 &&
                    abi.hidden == 1280 && abi.formats[0].output_inner_roles == 7, "real Preview expert layout");
            std::puts("MAGI2_PREVIEW_MANIFEST_PASS 36_routed_layers=1 metadata_only=1");

            // Use the normal immutable settings and context owner, then resolve
            // two small actual resident tensors through that very same index.
            char error[512] = {};
            std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
                llama_ssd_options_create(nullptr, nullptr, 0, nullptr, error, sizeof(error)), llama_ssd_options_free);
            require(bool(options), error);
            auto runtime = model->make_runtime(*options);
            require(runtime->sources.userdata == model->source().userdata, "context opened a second source");
            {
                llama_ssd_executor_group group;
                model->bind_experts(*runtime, group, 1);
                require(group.executors.size() == 1 && group.by_layer.at(2) == group.by_layer.at(37),
                        "routed layers did not share one runtime");
            }
            // The source remains owned by the existing context, including after
            // the metadata model object is released (no graph/executor survives it).
            model.reset();
            auto read_hash = [&](const char * name, size_t bytes) {
                std::vector<unsigned char> raw(bytes);
                require(runtime->source_owner->read_resident(name, bytes, 0, raw.data(), raw.size()),
                        "actual checkpoint resident read failed after lifetime transfer");
                uint64_t hash = 1469598103934665603ull;
                for (auto byte : raw) { hash = (hash ^ byte) * 1099511628211ull; }
                return hash;
            };
            const auto bands = read_hash("pre_adapter.rope.bands", 16 * sizeof(float));
            const auto bias = read_hash("block.layers.10.mlp.moe_mlp.router.expert_bias", 3072 * sizeof(float));
            std::printf("MAGI2_PREVIEW_RESIDENT_SAMPLE_PASS bytes=12352 bands_fnv=%016llx ema_bias_fnv=%016llx\n",
                (unsigned long long)bands, (unsigned long long)bias);
        } else {
            require(argc == 1, "usage: test-magi2-preview-model [model.safetensors.index.json]");
        }
#else
        require(argc == 1, "usage: test-magi2-preview-model [--denoise-smoke manifest device trace width height [stop_layer [fused_hc]]]");
#endif
    } catch (const std::exception & e) {
        std::fprintf(stderr, "MAGI2_PREVIEW_FAILED: %s\n", e.what());
        return 1;
    }
}
