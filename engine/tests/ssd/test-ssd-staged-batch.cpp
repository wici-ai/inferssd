// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/runtime-services.h"
#include "ggml-ssd/stream/cpu-weights.h"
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
    uint64_t calls = 0, bytes = 0;
};

void record(enum ggml_log_level, const char * line, void * payload) {
    auto * data = static_cast<observation *>(payload);
    const int fields = std::sscanf(line, "InferSSD SSD I/O {\"direct_read_calls\":%" SCNu64
        ",\"direct_read_bytes\":%" SCNu64, &data->calls, &data->bytes);
    if (fields != 2) { std::fputs(line, stderr); }
}

ggml_ssd_batch_fn native_metal_compute = nullptr;
bool first_tile_completed = false;
int attempts = 0;
int blas_attempts = 0;

size_t count_blas(const ggml_tensor *) {
    ++blas_attempts;
    return SIZE_MAX;
}

void unused_blas(ggml_backend_t, ggml_tensor *, void *) {}

bool reject_after_first_tile(ggml_backend_t backend, ggml_tensor * output, const void * arena, size_t bytes,
        void * host, uint64_t device_reserve) {
    ++attempts;
    auto * weight = output->src[0];
    const auto address = reinterpret_cast<uintptr_t>(weight->data);
    const auto base = reinterpret_cast<uintptr_t>(arena);
    if (!arena || !host || address < base || address - base > bytes || ggml_nbytes(weight) > bytes - (address - base)) {
        return false;
    }
    if (native_metal_compute) {
        // A real first tile commits some output rows. Simulate refusal of the
        // following tile without changing the production Metal error policy.
        ggml_tensor first_weight = *weight;
        ggml_tensor first_result = *output;
        first_weight.ne[1] = first_result.ne[0] = 256;
        first_result.src[0] = &first_weight;
        first_tile_completed = native_metal_compute(backend, &first_result, arena, bytes, host, device_reserve);
    } else {
        first_tile_completed = true;
    }
    for (int64_t token = 0; token < output->ne[1]; ++token) {
        auto * row = reinterpret_cast<float *>(static_cast<char *>(output->data) + token * output->nb[1]);
        row[0] = std::numeric_limits<float>::quiet_NaN();
    }
    return false;
}

std::vector<float> run(ggml_backend_t cpu, const fixture & source, int64_t width, int64_t rows, int64_t tokens,
        observation & io, ggml_backend_t device = nullptr, bool plan_tile = false, bool op_offload = true,
        bool prefill = true, bool cpu_arithmetic = false, ggml_backend_t blas = nullptr,
        size_t weight_budget = 4 << 20) {
    context_ptr context(ggml_init({4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_2d(context.get(), GGML_TYPE_BF16, width, rows);
    auto * input = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, width, tokens);
    auto * output = ggml_mul_mat(context.get(), weight, input);
    auto * graph = ggml_new_graph_custom(context.get(), 16, false);
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> store(
        ggml_ssd_weights_create(weight_budget), ggml_ssd_weights_free);
    require(bool(store), "allocate SSD weight state");
    buffer_ptr file(ggml_ssd_buffer_open(store.get(), source.path.c_str(), source.indexed, 0, source.bytes),
        ggml_backend_buffer_free);
    require(file && ggml_backend_tensor_alloc(file.get(), weight, ggml_backend_buffer_get_base(file.get())) == GGML_STATUS_SUCCESS,
        "bind file-backed BF16 matrix");
    buffer_ptr values(ggml_backend_alloc_ctx_tensors_from_buft(context.get(), ggml_backend_get_default_buffer_type(cpu)),
        ggml_backend_buffer_free);
    require(bool(values), "allocate native input/output buffers");
    std::vector<float> activations(width * tokens);
    for (size_t i = 0; i < activations.size(); ++i) { activations[i] = float(int(i % 17) - 8) / 64.0f; }
    ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
    ggml_backend_t backends[] = { device, cpu };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
        device ? ggml_backend_sched_new(backends, nullptr, 2, 16, false, op_offload) : nullptr,
        ggml_backend_sched_free);
    if (sched) {
        ggml_backend_sched_set_ssd_staged_backends(sched.get(), device, blas, cpu_arithmetic);
        ggml_backend_sched_set_ssd_staged_prefill(sched.get(), prefill);
    } else if (plan_tile) {
        output->flags |= GGML_SSD_STAGED_DEVICE; // Inject a scheduler plan for portable fallback coverage.
    }
    ggml_log_set(record, &io);
    const auto result = sched ? ggml_backend_sched_graph_compute(sched.get(), graph) :
        ggml_backend_graph_compute(cpu, graph);
    ggml_log_set(nullptr, nullptr);
    require(bool(output->flags & GGML_SSD_STAGED_DEVICE) == plan_tile, "scheduler tile placement follows policy");
    if (plan_tile) {
        require(!(output->flags & GGML_SSD_STAGED_BLAS), "scheduler selects one executor for each staged multiply");
    }
    require(result == GGML_STATUS_SUCCESS, "native SSD graph executes after optional accelerator refusal");
    std::vector<float> saved(rows * tokens);
    ggml_backend_tensor_get(output, saved.data(), 0, ggml_nbytes(output));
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
        test_resources::need(bool(metal), "Metal backend unavailable");
        native_metal_compute = reinterpret_cast<ggml_ssd_batch_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_staged_batch_matmul"));
        require(native_metal_compute != nullptr, "Metal staged matmul registry hook");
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
    const auto set_batch = reinterpret_cast<ggml_ssd_set_batch_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_ssd_batch"));
    const auto set_blas = reinterpret_cast<ggml_ssd_set_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_ssd_blas"));
    require(bind && set_batch && set_blas && bind(cpu.get(), &services), "bind ordinary CPU staged runtime callbacks");

    observation baseline, late_refusal, decode, disabled, cpu_precision;
    const auto reference = run(cpu.get(), file, width, rows, tokens, baseline);
    const ggml_ssd_batch injection{metal.get(), reject_after_first_tile, 0};
    set_batch(cpu.get(), &injection);
    const ggml_ssd_blas competing_blas{cpu.get(), count_blas, unused_blas};
    set_blas(cpu.get(), &competing_blas);
    const auto recovered = run(cpu.get(), file, width, rows, tokens, late_refusal, metal.get(), true, true, true,
        false, metal ? cpu.get() : nullptr);
    require(blas_attempts == 0, "a late device refusal must use the original CPU executor");
    require(attempts == 1 && first_tile_completed, "optional first tile completed before simulated late refusal");
    require(std::memcmp(reference.data(), recovered.data(), reference.size() * sizeof(float)) == 0,
        "the CPU overwrites every output with its original result");
    require(baseline.calls && late_refusal.calls == baseline.calls && late_refusal.bytes == baseline.bytes,
        "late refusal reuses the existing staged file reads");
    if (metal) {
        const auto cpu_control = run(cpu.get(), file, width, rows, tokens, disabled, metal.get(), false, false);
        require(attempts == 1 && cpu_control == reference && disabled.bytes == baseline.bytes,
            "the scheduler's host operation policy disables staged device work");
        const auto precision = run(cpu.get(), file, width, rows, tokens, cpu_precision, metal.get(), false,
            true, true, true);
        require(attempts == 1 && precision == reference && cpu_precision.bytes == baseline.bytes,
            "an operation requiring the CPU arithmetic does not run the Metal approximation");
        constexpr size_t tile_budget = 2 << 20;
        const int64_t tiled_rows = rows * 2;
        const fixture tiled_file(size_t(width * tiled_rows) * sizeof(ggml_bf16_t));
        observation tiled_reference, tiled_actual;
        const auto expected = run(cpu.get(), tiled_file, width, tiled_rows, tokens, tiled_reference, nullptr,
            false, true, true, false, nullptr, tile_budget);
        const auto actual = run(cpu.get(), tiled_file, width, tiled_rows, tokens, tiled_actual, metal.get(),
            false, true, true, false, nullptr, tile_budget);
        require(attempts == 1 && actual == expected && tiled_actual.calls > 1 &&
                tiled_actual.calls == tiled_reference.calls && tiled_actual.bytes == tiled_reference.bytes,
            "a genuinely tiled BF16 source uses the CPU's reference plan");
    }
    const auto decode_control = run(cpu.get(), file, width, rows, tokens, decode, metal.get(), false, true, false);
    require(attempts == 1 && decode_control == reference && decode.calls == baseline.calls && decode.bytes == baseline.bytes,
        "decode keeps the CPU path even when the batch callback is bound");
    std::printf("staged GPU fallback: %s, %zu output values and %" PRIu64 " direct bytes\n",
        on_metal ? "native Metal first tile" : "injected CPU-only callback", reference.size(), baseline.bytes);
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
