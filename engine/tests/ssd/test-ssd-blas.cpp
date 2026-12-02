// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/stream/cpu-weights.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {
constexpr int width = 384;
constexpr int rows = 1536;
constexpr int tokens = 48;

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

std::vector<float> run(ggml_backend_t backend, const std::vector<float> & inputs,
        const temporary_weights & source, const std::vector<uint8_t> & weights, size_t budget) {
    auto * weights_ctx = ggml_init({ggml_tensor_overhead(), nullptr, true});
    auto * matrix = ggml_new_tensor_2d(weights_ctx, GGML_TYPE_Q8_0, width, rows);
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
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    ggml_set_input(x);
    auto * y = ggml_mul_mat(ctx, matrix, x);
    ggml_set_output(y);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * allocator = ggml_gallocr_new(type);
    GGML_ASSERT(ggml_gallocr_alloc_graph(allocator, graph));
    ggml_backend_tensor_set(x, inputs.data(), 0, inputs.size() * sizeof(float));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> output(rows * tokens);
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
    std::vector<float> original(width * rows), input(width * tokens);
    for (auto & value : original) { value = sample(random); }
    for (auto & value : input) { value = sample(random); }
    std::vector<uint8_t> quantized(ggml_row_size(GGML_TYPE_Q8_0, width) * rows);
    GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q8_0, original.data(), quantized.data(), 0, rows, width, nullptr) == quantized.size());
    const temporary_weights file(quantized);

    constexpr size_t small = 2 * 1024 * 1024;
    constexpr size_t large = 8 * 1024 * 1024;
    const auto resident = run(blas, input, file, quantized, 0);
    const auto ordinary_cpu = run(cpu, input, file, quantized, small);
    set_provider(cpu, get_provider(blas));
    const auto admitted = run(cpu, input, file, quantized, large);
    const auto refused = run(cpu, input, file, quantized, small);

    GGML_ASSERT(admitted == resident);
    GGML_ASSERT(refused == ordinary_cpu);
    GGML_ASSERT(admitted != refused);
    ggml_backend_free(cpu);
    ggml_backend_free(blas);
}
