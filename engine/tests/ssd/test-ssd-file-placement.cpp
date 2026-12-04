// SPDX-License-Identifier: Apache-2.0
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/stream/cpu-weights.h"
#include "ggml-ssd/stream/runtime.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

namespace {
constexpr size_t budget = 2 * 1024 * 1024;
constexpr size_t cast_elements = 1024 * 640; // 1.25 MiB of F16 weights.
constexpr float cast_value = -3.0f;

struct matmul_shape {
    ggml_type type;
    int width;
    int rows;
    int tokens;
};

enum class cast_order { none, before_matmul, after_matmul };

struct temporary_weights {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("inferssd-file-placement-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    int fd = -1;

    temporary_weights(const std::vector<uint8_t> & matrix, bool with_cast) {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char *>(matrix.data()), matrix.size());
        if (with_cast) {
            const std::vector<ggml_fp16_t> cast(cast_elements, ggml_fp32_to_fp16(cast_value));
            file.write(reinterpret_cast<const char *>(cast.data()), cast.size() * sizeof(cast.front()));
        }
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

struct weight_io {
    uint64_t calls = 0;
    uint64_t bytes = 0;
    size_t peak = 0;
    size_t cap = 0;
};

void record_weight_io(enum ggml_log_level, const char * message, void * user_data) {
    weight_io io;
    if (std::sscanf(message, "InferSSD SSD I/O {\"direct_read_calls\":%" SCNu64 ",\"direct_read_bytes\":%" SCNu64,
                    &io.calls, &io.bytes) == 2) {
        const auto * peak = std::strstr(message, "\"peak_weight_bytes\":");
        const auto * cap = std::strstr(message, "\"weight_budget_bytes\":");
        GGML_ASSERT(peak && std::sscanf(peak, "\"peak_weight_bytes\":%zu", &io.peak) == 1);
        GGML_ASSERT(cap && std::sscanf(cap, "\"weight_budget_bytes\":%zu", &io.cap) == 1);
        *static_cast<weight_io *>(user_data) = io;
    }
    std::fputs(message, stderr);
}

std::vector<float> run(ggml_backend_t cpu, ggml_backend_sched_t sched, matmul_shape shape,
        const std::vector<float> & inputs, const std::vector<uint8_t> & weights,
        const temporary_weights * file = nullptr, cast_order order = cast_order::none) {
    const size_t file_bytes = weights.size() + (order == cast_order::none ? 0 : cast_elements * sizeof(ggml_fp16_t));
    auto * store = file ? ggml_ssd_weights_create(budget) : nullptr;
    auto * buffer = file
        ? ggml_ssd_buffer_open(store, file->path.u8string().c_str(), file->fd, 0, file_bytes)
        : ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(cpu), weights.size());
    GGML_ASSERT(buffer);
    auto * ctx = ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true});
    auto * matrix = ggml_new_tensor_2d(ctx, shape.type, shape.width, shape.rows);
    auto * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_tensor_alloc(buffer, matrix, base) == GGML_STATUS_SUCCESS);
    if (!file) {
        ggml_backend_tensor_set(matrix, weights.data(), 0, weights.size());
    }
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape.width, shape.tokens);
    ggml_set_input(input);
    auto * product = ggml_mul_mat(ctx, matrix, input);
    ggml_set_output(product);
    auto * graph = ggml_new_graph(ctx);

    ggml_tensor * cast = nullptr;
    if (order != cast_order::none) {
        GGML_ASSERT(file);
        auto * source = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cast_elements);
        GGML_ASSERT(ggml_backend_tensor_alloc(buffer, source, base + weights.size()) == GGML_STATUS_SUCCESS);
        cast = ggml_cast(ctx, source, GGML_TYPE_F32);
        ggml_set_output(cast);
    }
    if (order == cast_order::before_matmul) {
        ggml_build_forward_expand(graph, cast);
    }
    ggml_build_forward_expand(graph, product);
    if (order == cast_order::after_matmul) {
        ggml_build_forward_expand(graph, cast);
    }

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, product) == cpu);
    GGML_ASSERT(!cast || ggml_backend_sched_get_tensor_backend(sched, cast) == cpu);
    ggml_backend_tensor_set(input, inputs.data(), 0, inputs.size() * sizeof(float));

    weight_io io;
    ggml_log_set(record_weight_io, &io);
    const auto status = ggml_backend_sched_graph_compute(sched, graph);
    ggml_log_set(nullptr, nullptr);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    if (file) {
        GGML_ASSERT(io.calls > 0 && io.bytes >= file_bytes && io.bytes <= file_bytes + 65536);
        GGML_ASSERT(io.cap == budget && io.peak > 0 && io.peak <= io.cap);
        GGML_ASSERT(file_bytes <= budget || io.calls > 1);
        std::printf("File %s%s on %s: %" PRIu64 " read bytes, %zu/%zu peak weight bytes\n",
            ggml_type_name(shape.type), !cast ? "" :
                (order == cast_order::before_matmul ? " after cast" : " before cast"),
            ggml_backend_name(cpu), io.bytes, io.peak, io.cap);
    }
    if (cast) {
        std::vector<float> result(cast_elements);
        ggml_backend_tensor_get(cast, result.data(), 0, result.size() * sizeof(float));
        GGML_ASSERT(std::all_of(result.begin(), result.end(), [](float value) { return value == cast_value; }));
    }

    std::vector<float> output(shape.rows * shape.tokens);
    ggml_backend_tensor_get(product, output.data(), 0, output.size() * sizeof(float));
    ggml_backend_sched_reset(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(buffer);
    ggml_ssd_weights_free(store);
    return output;
}
}

int main() {
    ggml_backend_load_all();
    std::vector<ggml_backend_t> backends;
    for (const char * name : {"MTL", "BLAS"}) {
        const auto reg = ggml_backend_reg_by_name(name);
        if (reg && ggml_backend_reg_dev_count(reg) > 0) {
            auto * backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
            GGML_ASSERT(backend);
            backends.push_back(backend);
            std::printf("Placement scheduler includes %s\n", ggml_backend_name(backend));
        }
    }
    auto * cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    backends.push_back(cpu);

    auto owner = std::make_shared<ssd::host::process_arbiter>();
    auto client = owner->make_client();
    GGML_ASSERT(bool(client) && bool(client.value->configure({})));
    ssd::runtime_services services{};
    services.host = client.value.get();
    ssd::stream::runtime stream(services);
    auto * scheduled = ggml_backend_sched_new(backends.data(), nullptr, backends.size(), 16, false, true);
    auto * resident = ggml_backend_sched_new(&cpu, nullptr, 1, 16, false, false);
    // The normal SSD hook is attached, with no native GPU transport available for these file operands.
    stream.attach(scheduled);

    std::mt19937 random(27);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    for (const matmul_shape shape : {matmul_shape{GGML_TYPE_Q8_0, 384, 1536, 48},
                                    matmul_shape{GGML_TYPE_F32, 512, 1089, 32}}) {
        std::vector<float> original(shape.width * shape.rows), input(shape.width * shape.tokens);
        for (auto & value : original) { value = sample(random); }
        for (auto & value : input) { value = sample(random); }
        std::vector<uint8_t> weights(ggml_row_size(shape.type, shape.width) * shape.rows);
        GGML_ASSERT(ggml_quantize_chunk(shape.type, original.data(), weights.data(), 0, shape.rows, shape.width,
            nullptr) == weights.size());
        const auto expected = run(cpu, resident, shape, input, weights);
        const auto check = [&](const temporary_weights & file, cast_order order) {
            const auto result = run(cpu, scheduled, shape, input, weights, &file, order);
            GGML_ASSERT(std::equal(result.begin(), result.end(), expected.begin(),
                [](float actual, float reference) { return std::abs(actual - reference) <= 0.0002f; }));
        };
        const bool with_cast = shape.type == GGML_TYPE_F32;
        const temporary_weights file(weights, with_cast);
        if (with_cast) {
            check(file, cast_order::before_matmul);
            check(file, cast_order::after_matmul);
        } else {
            check(file, cast_order::none);
        }
    }

    ggml_backend_sched_free(resident);
    ggml_backend_sched_free(scheduled);
    for (auto * backend : backends) {
        ggml_backend_free(backend);
    }
}
