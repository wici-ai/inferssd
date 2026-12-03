// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/stream/cpu-weights.h"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {
struct matmul_shape {
    ggml_type type;
    int width;
    int rows;
    int tokens;
};

constexpr matmul_shape quantized_shape{GGML_TYPE_Q8_0, 384, 1536, 48};
const ggml_ssd_blas * native_blas = nullptr;
size_t blas_executions = 0;

void record_blas_compute(ggml_backend_t backend, ggml_tensor * node, void * workspace) {
    ++blas_executions;
    native_blas->compute(backend, node, workspace);
}

struct temporary_weights {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("inferssd-blas-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    int fd = -1;

    explicit temporary_weights(const std::vector<uint8_t> & data) {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char *>(data.data()), data.size());
        file.close();
        GGML_ASSERT(file.good());
        fd = ssd::platform::open_buffered(path.u8string().c_str());
        GGML_ASSERT(fd >= 0);
    }
    ~temporary_weights() {
        ssd::platform::close_fd(fd);
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct direct_reads {
    uint64_t calls = 0;
    uint64_t bytes = 0;
};

void record_reads(enum ggml_log_level, const char * message, void * user_data) {
    auto & reads = *static_cast<direct_reads *>(user_data);
    std::sscanf(message, "InferSSD SSD I/O {\"direct_read_calls\":%" SCNu64 ",\"direct_read_bytes\":%" SCNu64,
        &reads.calls, &reads.bytes);
    std::fputs(message, stderr);
}

std::vector<float> run(ggml_backend_t backend, const std::vector<float> & inputs,
        const temporary_weights & source, const std::vector<uint8_t> & weights, size_t budget,
        ggml_backend_sched_t sched = nullptr, int expected_executor = 0,
        matmul_shape shape = quantized_shape) {
    auto * weights_ctx = ggml_init({ggml_tensor_overhead(), nullptr, true});
    auto * matrix = ggml_new_tensor_2d(weights_ctx, shape.type, shape.width, shape.rows);
    auto * store = budget ? ggml_ssd_weights_create(budget) : nullptr;
    const auto type = ggml_backend_get_default_buffer_type(backend);
    auto * buffer = store ? ggml_ssd_buffer_open(store, source.path.u8string().c_str(), source.fd, 0, weights.size()) :
        ggml_backend_buft_alloc_buffer(type, weights.size());
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_tensor_alloc(buffer, matrix, ggml_backend_buffer_get_base(buffer)) == GGML_STATUS_SUCCESS);
    if (!store) {
        ggml_backend_tensor_set(matrix, weights.data(), 0, weights.size());
    }
    auto * ctx = ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape.width, shape.tokens);
    ggml_set_input(x);
    auto * y = ggml_mul_mat(ctx, matrix, x);
    ggml_set_output(y);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * allocator = ggml_gallocr_new(type);
    GGML_ASSERT(ggml_gallocr_alloc_graph(allocator, graph));
    ggml_backend_tensor_set(x, inputs.data(), 0, inputs.size() * sizeof(float));
    direct_reads reads;
    ggml_log_set(record_reads, &reads);
    const auto status = sched ? ggml_backend_sched_graph_compute(sched, graph) :
        ggml_backend_graph_compute(backend, graph);
    ggml_log_set(nullptr, nullptr);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    GGML_ASSERT((y->flags & GGML_SSD_STAGED_MASK) == expected_executor);
    if (store) {
        GGML_ASSERT(reads.calls >= 1 && reads.bytes == weights.size());
        if (weights.size() > budget) {
            GGML_ASSERT(reads.calls > 1);
        }
    }
    std::vector<float> output(shape.rows * shape.tokens);
    ggml_backend_tensor_get(y, output.data(), 0, output.size() * sizeof(float));
    ggml_gallocr_free(allocator);
    ggml_free(ctx);
    ggml_backend_buffer_free(buffer);
    ggml_ssd_weights_free(store);
    ggml_free(weights_ctx);
    return output;
}
}

int main() {
    ggml_backend_load_all();
    auto * blas_reg = ggml_backend_reg_by_name("BLAS");
    if (!blas_reg) {
        return 77;
    }
    auto * blas = ggml_backend_dev_init(ggml_backend_reg_dev_get(blas_reg, 0), nullptr);
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(blas && cpu);
    const auto get_provider = reinterpret_cast<ggml_ssd_get_blas_fn>(
        ggml_backend_reg_get_proc_address(blas_reg, "ggml_backend_blas_ssd_provider"));
    auto * cpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    const auto set_provider = reinterpret_cast<ggml_ssd_set_blas_fn>(
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_ssd_blas"));
    GGML_ASSERT(get_provider && set_provider);

    std::mt19937 random(27);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    const auto [type, width, rows, tokens] = quantized_shape;
    std::vector<float> original(width * rows), input(width * tokens);
    for (auto & value : original) { value = sample(random); }
    for (auto & value : input) { value = sample(random); }
    std::vector<uint8_t> quantized(ggml_row_size(type, width) * rows);
    GGML_ASSERT(ggml_quantize_chunk(type, original.data(), quantized.data(), 0, rows, width, nullptr) == quantized.size());
    const temporary_weights file(quantized);

    constexpr size_t small = 2 * 1024 * 1024;
    constexpr size_t large = 8 * 1024 * 1024;
    const auto resident = run(blas, input, file, quantized, 0);
    const auto ordinary_cpu = run(cpu, input, file, quantized, small);
    native_blas = get_provider(blas);
    GGML_ASSERT(native_blas);
    const ggml_ssd_blas observed{blas, native_blas->workspace, record_blas_compute};
    set_provider(cpu, &observed);
    const auto admitted = run(cpu, input, file, quantized, large);
    const auto refused = run(cpu, input, file, quantized, small);

    GGML_ASSERT(admitted == resident);
    GGML_ASSERT(refused == ordinary_cpu);
    GGML_ASSERT(admitted != refused);
    GGML_ASSERT(blas_executions == 1);

    ggml_backend_t backends[] = {cpu};
    auto * scheduled = ggml_backend_sched_new(backends, nullptr, 1, 16, false, true);
    ggml_backend_sched_set_ssd_staged_backends(scheduled, nullptr, blas, false);
    GGML_ASSERT(run(cpu, input, file, quantized, large, scheduled, GGML_SSD_STAGED_BLAS) == resident);
    GGML_ASSERT(blas_executions == 2);
    ggml_backend_sched_reset(scheduled);
    GGML_ASSERT(run(cpu, input, file, quantized, small, scheduled, GGML_SSD_STAGED_CPU) == ordinary_cpu);

    // The resident BLAS geometry is valid, but the SSD view must be streamed in rows.
    constexpr matmul_shape tiled{GGML_TYPE_F32, 2048, 2048, 32};
    std::vector<float> dense(tiled.width * tiled.rows), dense_inputs(tiled.width * tiled.tokens);
    for (auto & value : dense) { value = sample(random); }
    for (auto & value : dense_inputs) { value = sample(random); }
    const auto * dense_begin = reinterpret_cast<const uint8_t *>(dense.data());
    const std::vector<uint8_t> dense_bytes(dense_begin, dense_begin + dense.size() * sizeof(float));
    const temporary_weights dense_file(dense_bytes);
    auto * dense_context = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    auto * full_matrix = ggml_new_tensor_2d(dense_context, tiled.type, tiled.width, tiled.rows);
    auto * full_input = ggml_new_tensor_2d(dense_context, GGML_TYPE_F32, tiled.width, tiled.tokens);
    GGML_ASSERT(ggml_backend_supports_op(blas, ggml_mul_mat(dense_context, full_matrix, full_input)));
    ggml_free(dense_context);
    ggml_backend_sched_reset(scheduled);
    const auto cpu_tiled = run(cpu, dense_inputs, dense_file, dense_bytes, small, nullptr, 0, tiled);
    GGML_ASSERT(run(cpu, dense_inputs, dense_file, dense_bytes, small, scheduled, GGML_SSD_STAGED_CPU, tiled) == cpu_tiled);

    using reference_fn = void (*)(ggml_backend_t, bool);
    const auto set_reference = reinterpret_cast<reference_fn>(
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_use_ref"));
    GGML_ASSERT(set_reference);
    set_reference(cpu, true);
    const auto reference_cpu = run(cpu, input, file, quantized, large);
    ggml_backend_sched_reset(scheduled);
    GGML_ASSERT(run(cpu, input, file, quantized, large, scheduled, GGML_SSD_STAGED_CPU) == reference_cpu);
    set_reference(cpu, false);

    ggml_backend_sched_free(scheduled);

    auto * cpu_only = ggml_backend_sched_new(backends, nullptr, 1, 16, false, false);
    ggml_backend_sched_set_ssd_staged_backends(cpu_only, nullptr, blas, false);
    GGML_ASSERT(run(cpu, input, file, quantized, large, cpu_only, GGML_SSD_STAGED_CPU) == ordinary_cpu);
    GGML_ASSERT(blas_executions == 2);
    ggml_backend_sched_free(cpu_only);

    ggml_backend_free(cpu);
    ggml_backend_free(blas);
}
