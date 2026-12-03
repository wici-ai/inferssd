// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/runtime-services.h"
#include "ggml-ssd/stream/cpu-weights.h"
#include "ggml-ssd/stream/runtime.h"
#include "test-resources.h"

#ifdef INFERSSD_TEST_METAL
#include "ggml-metal.h"
#endif

#include <cinttypes>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

namespace {
using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

void require(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

struct fixture {
    fixture(size_t bytes) : path(test_resources::temp_file("ssd-staged-batch")), bytes(bytes) {
        try {
            std::vector<ggml_bf16_t> weights(bytes / sizeof(ggml_bf16_t));
            for (size_t i = 0; i < weights.size(); ++i) {
                weights[i] = ggml_fp32_to_bf16(float(int(i % 37) - 18) / 64.0f);
            }
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char *>(weights.data()), bytes);
            file.close();
            require(file.good(), "write bounded BF16 file");
            ssd::platform::close_fd(test_resources::open_direct(path));
            indexed = ssd::platform::open_buffered(path.c_str());
            require(indexed >= 0, "open indexed file");
        } catch (...) {
            test_resources::remove_file(path);
            throw;
        }
    }
    ~fixture() {
        ssd::platform::close_fd(indexed);
        test_resources::remove_file(path);
    }
    std::string path;
    size_t bytes;
    int indexed = -1;
};

struct observation {
    uint64_t calls = 0, bytes = 0, gpu_matmuls = 0, gpu_bytes = 0;
    size_t peak = 0;
};

void record(enum ggml_log_level, const char * line, void * payload) {
    auto & data = *static_cast<observation *>(payload);
    if (std::sscanf(line, "InferSSD SSD I/O {\"direct_read_calls\":%" SCNu64
        ",\"direct_read_bytes\":%" SCNu64, &data.calls, &data.bytes) != 2) {
        std::fputs(line, stderr);
        return;
    }
    if (const char * stats = std::strstr(line, "\"staged_gpu_matmuls\":")) {
        const int count = std::sscanf(stats, "\"staged_gpu_matmuls\":%" SCNu64
            ",\"staged_gpu_weight_bytes\":%" SCNu64, &data.gpu_matmuls, &data.gpu_bytes);
        require(count == 2, "read staged GPU counters");
    }
    if (const char * peak = std::strstr(line, "\"peak_weight_bytes\":")) {
        const int count = std::sscanf(peak, "\"peak_weight_bytes\":%zu", &data.peak);
        require(count == 1, "read staged peak");
    }
}

const ggml_ssd_matmul_backend * native_metal = nullptr;
int attempts = 0;
int succeed_until = 0;

bool refuse(ggml_backend_t backend, ggml_tensor * output, const ggml_ssd_matmul_tile * tile) {
    ++attempts;
    auto * weight = output->src[0];
    const auto address = reinterpret_cast<uintptr_t>(weight->data);
    const auto base = reinterpret_cast<uintptr_t>(tile->arena);
    require(tile->arena && tile->host && address >= base && address - base <= tile->arena_bytes &&
        ggml_nbytes(weight) <= tile->arena_bytes - (address - base), "stream provided a bounded resident tile");
    if (native_metal && attempts == 1) {
        require(native_metal->compute(backend, output, tile), "native Metal produced the initial real output tile");
    }
    for (int64_t token = 0; token < output->ne[1]; ++token) {
        auto * row = reinterpret_cast<float *>(static_cast<char *>(output->data) + token * output->nb[1]);
        row[0] = std::numeric_limits<float>::quiet_NaN();
    }
    return attempts <= succeed_until;
}

struct placement {
    ggml_backend_t device = nullptr;
    bool offload = true;
    bool prefill = true;
    bool cpu_arithmetic = false;
    bool explicit_cpu = false;
    bool consumer = false;
    size_t weight_budget = 4 << 20;
    size_t injected_rows = 0;
    uint64_t device_reserve = 0;
};

std::vector<float> run(ggml_backend_t cpu, void * host, const fixture & source,
        int64_t width, int64_t rows, int64_t tokens, observation & io, placement request = {}) {
    context_ptr context(ggml_init({5 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_2d(context.get(), GGML_TYPE_BF16, width, rows);
    auto * input = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, width, tokens);
    ggml_set_input(input);
    auto * output = ggml_mul_mat(context.get(), weight, input);
    auto * final = request.consumer ? ggml_scale(context.get(), output, 2.0f) : output;
    auto * graph = ggml_new_graph_custom(context.get(), 16, false);
    ggml_build_forward_expand(graph, final);
    std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> store(
        ggml_ssd_weights_create(request.weight_budget), ggml_ssd_weights_free);
    require(bool(store), "allocate SSD weight state");
    buffer_ptr file(ggml_ssd_buffer_open(store.get(), source.path.c_str(), source.indexed, 0, source.bytes),
        ggml_backend_buffer_free);
    require(file && ggml_backend_tensor_alloc(file.get(), weight, ggml_backend_buffer_get_base(file.get())) == GGML_STATUS_SUCCESS,
        "bind file-backed BF16 matrix");
    ssd::runtime_services services{};
    services.host = static_cast<ssd::host::context_client *>(host);
    services.gpu_reserve_bytes = request.device_reserve;
    ssd::stream::runtime stream(services);
    buffer_ptr values(nullptr, ggml_backend_buffer_free);
    ggml_backend_t backends[] = {request.device, cpu};
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
        request.device && !request.injected_rows ?
            ggml_backend_sched_new(backends, nullptr, 2, 16, false, request.offload) : nullptr,
        ggml_backend_sched_free);
    if (sched) {
        stream.attach(sched.get());
        ggml_backend_sched_set_ssd_staged_backends(sched.get(), request.device, nullptr, request.cpu_arithmetic);
        ggml_backend_sched_set_ssd_staged_prefill(sched.get(), request.prefill);
        if (request.explicit_cpu) {
            ggml_backend_sched_set_tensor_backend(sched.get(), output, cpu);
        }
        require(ggml_backend_sched_alloc_graph(sched.get(), graph), "schedule native file-weight graph");
        const bool gpu = request.offload && request.prefill && !request.cpu_arithmetic && !request.explicit_cpu;
        require(ggml_backend_sched_get_tensor_backend(sched.get(), output) == (gpu ? request.device : cpu),
                "scheduler reports the actual matmul executor");
    } else {
        values.reset(ggml_backend_alloc_ctx_tensors_from_buft(context.get(), ggml_backend_get_default_buffer_type(cpu)));
        require(bool(values), "allocate native CPU input/output buffers");
    }
    std::vector<float> activations(width * tokens);
    for (size_t i = 0; i < activations.size(); ++i) { activations[i] = float(int(i % 17) - 8) / 64.0f; }
    ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));

    ggml_log_set(record, &io);
    enum ggml_status result = GGML_STATUS_SUCCESS;
    if (request.injected_rows != 0) {
        const ggml_ssd_matmul_backend injected{true, nullptr, nullptr, refuse, nullptr};
        const auto staged = ggml_ssd_matmul_stream(request.device ? request.device : cpu, cpu, output, &injected,
                                                   request.injected_rows, host, 0);
        result = staged.completed ? staged.status : ggml_backend_graph_compute(cpu, graph);
    } else {
        result = sched ? ggml_backend_sched_graph_compute(sched.get(), graph) : ggml_backend_graph_compute(cpu, graph);
    }
    ggml_log_set(nullptr, nullptr);
    require(result == GGML_STATUS_SUCCESS, "native SSD graph executes after optional accelerator refusal");
    std::vector<float> saved(rows * tokens);
    ggml_backend_tensor_get(final, saved.data(), 0, ggml_nbytes(final));
    return saved;
}

void verify(bool on_metal) {
    test_resources::io_ring();
    backend_ptr metal(nullptr, ggml_backend_free);
#ifdef INFERSSD_TEST_METAL
    if (on_metal) {
        auto * reg = ggml_backend_metal_reg();
        test_resources::need(reg && ggml_backend_reg_dev_count(reg), "no native Metal device");
        auto * dev = ggml_backend_reg_dev_get(reg, 0);
        using shares_fn = bool (*)(ggml_backend_dev_t);
        const auto shares = reinterpret_cast<shares_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_shares_host_memory"));
        test_resources::need(shares && shares(dev) && !std::getenv("GGML_METAL_SHARED_BUFFERS_DISABLE"), "Metal needs shared storage");
        context_ptr probe(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
        require(bool(probe), "allocate Metal capability probe metadata");
        auto * weight = ggml_new_tensor_2d(probe.get(), GGML_TYPE_BF16, 2048, 256);
        auto * input = ggml_new_tensor_2d(probe.get(), GGML_TYPE_F32, 2048, 32);
        test_resources::need(ggml_backend_dev_supports_op(dev, ggml_mul_mat(probe.get(), weight, input)),
                             "Metal device cannot compute BF16 matrix multiplication");
        metal.reset(ggml_backend_dev_init(dev, nullptr));
        require(bool(metal), "Metal backend unavailable");
        const auto get = reinterpret_cast<ggml_ssd_matmul_backend_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_matmul_provider"));
        require(get && (native_metal = get()), "Metal staged matmul registry hook");
    }
#else
    test_resources::need(!on_metal, "Metal not built");
#endif
    const int64_t width = on_metal ? 2048 : 128;
    const int64_t rows = on_metal ? 272 : 96;
    const int64_t tokens = on_metal ? 32 : 8;
    const fixture file(size_t(width * rows) * sizeof(ggml_bf16_t));
    auto owner = std::make_shared<ssd::host::process_arbiter>();
    auto client = owner->make_client();
    require(bool(client), "make a native host client");
    ssd::host::client_config config;
    config.unified = on_metal;
    require(bool(client.value->configure(config)), "configure host budget");
    ssd::runtime_services services{};
    services.host = client.value.get();
    backend_ptr cpu(ggml_backend_cpu_init(), ggml_backend_free);
    require(bool(cpu), "create ordinary CPU backend");
    ggml_backend_cpu_set_n_threads(cpu.get(), 2);
    auto * reg = ggml_backend_cpu_reg();
    using bind_fn = bool (*)(ggml_backend_t, const ssd::runtime_services *);
    const auto bind = reinterpret_cast<bind_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_ssd_runtime_services"));
    require(bind && bind(cpu.get(), &services), "bind CPU host admission");

    const auto infer = [&](const fixture & source, int64_t count, observation & io, placement plan = {}) {
        return run(cpu.get(), services.host, source, width, count, tokens, io, plan);
    };
    observation baseline, refusal, partial;
    const auto reference = infer(file, rows, baseline);
    placement injection{metal.get()};
    injection.injected_rows = rows;
    require(infer(file, rows, refusal, injection) == reference && attempts == 1,
            "the CPU replays an explicitly refused full resident operand");
    require(refusal.calls == baseline.calls && refusal.bytes == baseline.bytes,
            "a complete staged input is reused after refusal");
    attempts = 0;
    succeed_until = 1;
    injection.injected_rows = rows / 2;
    require(infer(file, rows, partial, injection) == reference && attempts == 2,
            "CPU replay replaces every output after a partially executed provider");
    require(partial.calls > baseline.calls && partial.bytes <= 2 * baseline.bytes + 65536,
            "partial failure rereads only the bounded native file operands");

    if (metal) {
        observation active, disabled, precision, pinned, decode, denied;
        placement gpu{metal.get()};
        require(infer(file, rows, active, gpu) == reference && active.gpu_matmuls == 1 &&
                active.gpu_bytes == file.bytes && active.bytes == baseline.bytes,
                "the scheduler executes the streamed input on its selected Metal backend");
        auto control = gpu;
        control.offload = false;
        require(infer(file, rows, disabled, control) == reference && disabled.gpu_matmuls == 0,
                "no-op-offload leaves the file operand on the CPU");
        control = gpu;
        control.cpu_arithmetic = true;
        require(infer(file, rows, precision, control) == reference && precision.gpu_matmuls == 0,
                "router precision excludes Metal BF16 arithmetic");
        control = gpu;
        control.explicit_cpu = true;
        require(infer(file, rows, pinned, control) == reference && pinned.gpu_matmuls == 0,
                "the scheduler preserves an explicit CPU assignment");
        control = gpu;
        control.prefill = false;
        require(infer(file, rows, decode, control) == reference && decode.gpu_matmuls == 0,
                "decode retains the ordinary CPU placement");
        control = gpu;
        control.device_reserve = UINT64_MAX;
        require(infer(file, rows, denied, control) == reference && denied.gpu_matmuls == 0 &&
                denied.bytes == baseline.bytes,
                "selected Metal buffer accepts complete CPU replay when admission declines");
        constexpr size_t tile_budget = 2 << 20;
        const int64_t tiled_rows = rows * 2;
        const fixture tiled_file(size_t(width * tiled_rows) * sizeof(ggml_bf16_t));
        observation tiled_reference, tiled_actual;
        placement resident;
        resident.weight_budget = tile_budget;
        resident.consumer = true;
        const auto expected = infer(tiled_file, tiled_rows, tiled_reference, resident);
        gpu.weight_budget = tile_budget;
        gpu.consumer = true;
        const auto actual = infer(tiled_file, tiled_rows, tiled_actual, gpu);
        require(actual == expected && tiled_actual.gpu_matmuls == 1 && tiled_actual.gpu_bytes == tiled_file.bytes &&
                tiled_actual.calls > 1 && tiled_actual.bytes == tiled_file.bytes && tiled_actual.peak <= tile_budget,
                "file larger than the host weight cap uses multiple Metal tiles and a host consumer");
        std::printf("Metal staged matmul: %" PRIu64 " direct bytes in %" PRIu64 " reads, peak %zu of %zu bytes\n",
            tiled_actual.bytes, tiled_actual.calls, tiled_actual.peak, tile_budget);
    }
    std::printf("staged fallback: %zu output values and %" PRIu64 " direct bytes\n", reference.size(), baseline.bytes);
}
}

int main(int argc, char ** argv) {
    try {
        const bool metal = argc == 2 && std::strcmp(argv[1], "--metal") == 0;
        require(argc == 1 || metal, "usage: test-ssd-staged-batch [--metal]");
        verify(metal);
        return 0;
    } catch (const std::exception & error) {
        return test_resources::report("SSD_STAGED_BATCH", error);
    }
}
