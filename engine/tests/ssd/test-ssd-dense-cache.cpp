// SPDX-License-Identifier: Apache-2.0
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-ssd/store/source.h"
#include "ggml-ssd/stream/cpu-weights.h"
#include "test-resources.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

namespace {
constexpr size_t chunk = 1 << 20;
constexpr size_t chunks = 384;

void require(bool ok, const char * what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct observation {
    uint64_t calls = 0, bytes = 0, hits = 0, fills = UINT64_MAX;
    uint64_t expert_calls = 0, expert_bytes = 0, routed_cache_calls = UINT64_MAX;
};

void record(enum ggml_log_level, const char * line, void * payload) {
    auto & out = *static_cast<observation *>(payload);
    const int fields = std::sscanf(line, "InferSSD SSD I/O {\"direct_read_calls\":%" SCNu64
        ",\"direct_read_bytes\":%" SCNu64 ",\"cache_hit_calls\":%" SCNu64, &out.calls, &out.bytes, &out.hits);
    if (fields == 3) {
        if (const char * expert = std::strstr(line, "\"indexed_expert_read_calls\":")) {
            std::sscanf(expert, "\"indexed_expert_read_calls\":%" SCNu64
                ",\"indexed_expert_read_bytes\":%" SCNu64 ",\"routed_weight_cache_calls\":%" SCNu64,
                &out.expert_calls, &out.expert_bytes, &out.routed_cache_calls);
        }
        if (const char * fills = std::strstr(line, "\"cache_fills\":")) {
            std::sscanf(fills, "\"cache_fills\":%" SCNu64, &out.fills);
        }
    } else {
        std::fputs(line, stderr);
    }
}

observation read_ranges(const std::string & path, int fd, const std::vector<size_t> & indices) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({3 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_1d(context.get(), GGML_TYPE_I8, chunks * chunk);
    std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> weights(
        ggml_ssd_weights_create(64 * chunk), ggml_ssd_weights_free);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_ssd_buffer_open(weights.get(), path.c_str(), fd, 0, chunks * chunk), ggml_backend_buffer_free);
    require(buffer && ggml_backend_tensor_alloc(buffer.get(), weight, ggml_backend_buffer_get_base(buffer.get())) == GGML_STATUS_SUCCESS,
        "bind bounded SSD weights");
    auto * graph = ggml_new_graph_custom(context.get(), 16, false);
    ggml_build_forward_expand(graph, ggml_sum(context.get(), weight));
    std::unique_ptr<ggml_ssd_node, decltype(&ggml_ssd_node_free)> stage(ggml_ssd_node_create(graph, nullptr), ggml_ssd_node_free);
    require(bool(stage), "open weight I/O accounting");
    std::vector<char> bytes(chunk);
    for (const size_t i : indices) {
        ggml_backend_tensor_get(weight, bytes.data(), i * chunk, bytes.size());
        uint32_t marker = 0;
        std::memcpy(&marker, bytes.data(), sizeof(marker));
        require(marker == i + 1 && std::all_of(bytes.begin() + sizeof(marker), bytes.end(), [](char b) { return b == 0; }),
            "cache policy preserves checkpoint bytes");
    }
    observation result;
    ggml_log_set(record, &result);
    stage.reset();
    ggml_log_set(nullptr, nullptr);
    return result;
}

void verify(const std::string & path, int fd) {
    std::vector<size_t> scan(chunks * 2);
    for (size_t i = 0; i < scan.size(); ++i) { scan[i] = i % chunks; }
    const auto cold = read_ranges(path, fd, scan);
    require(cold.bytes == scan.size() * chunk && cold.hits == 0 && cold.fills <= 224,
        "repeated non-local scans keep direct reads and extend fill bypass");

    std::vector<size_t> warm(20);
    for (size_t i = 0; i < warm.size(); ++i) { warm[i] = i % 4; }
    require(read_ranges(path, fd, warm).hits == 16, "warm ranges keep their hits");

    std::vector<size_t> local(168);
    std::iota(local.begin(), local.end(), 0);
    for (size_t pass = 0; pass < 3; ++pass) {
        local.insert(local.end(), {146, 147, 148, 149});
    }
    require(read_ranges(path, fd, local).hits == 8, "a new local working set fills during a longer window");

    local.resize(84);
    local.insert(local.end(), {64, 64});
    require(read_ranges(path, fd, local).hits == 1, "a range repeated after twenty misses closes bypass before the next read");
}

// The ordinary ggml graph reads only the selected expert row tiles. The expert
// exceeds the complete file budget and the last tile covers fewer rows.
void verify_routed_tiles() {
    constexpr int width = 512, rows = 1537, experts = 3;
    constexpr size_t offset = 4112, expert_bytes = size_t(width) * rows * sizeof(float);
    const auto path = test_resources::temp_file("ssd-routed-tiles");
    try {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.seekp(offset);
        std::vector<float> row(width);
        for (int expert = 0; expert < experts; ++expert) {
            for (int r = 0; r < rows; ++r) {
                std::fill(row.begin(), row.end(), float(1 + expert + r % 13) / width);
                file.write(reinterpret_cast<const char *>(row.data()), width * sizeof(float));
            }
        }
        file.close();
        require(file.good(), "write routed tile fixture");
        struct native_file {
            int fd;
            ~native_file() { ssd::platform::close_fd(fd); }
        } source{test_resources::open_direct(path)};
        const ssd::store::source_view verified{&source, [](void * userdata, const char * name, int expert,
                size_t bytes, int64_t count, int * fd, uint64_t * start, size_t * logical) noexcept {
            if (std::strcmp(name, "experts") || expert < 0 || expert >= experts ||
                    bytes != expert_bytes || count != experts) { return false; }
            *fd = static_cast<native_file *>(userdata)->fd;
            *start = offset + size_t(expert) * expert_bytes;
            *logical = expert_bytes;
            return true;
        }, [](void *, const char * name, size_t bytes, size_t * block) noexcept -> size_t {
            if (std::strcmp(name, "experts") || bytes != experts * expert_bytes) { return 0; }
            *block = expert_bytes;
            return experts;
        }};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
            ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
        auto * matrix = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, width, rows, experts);
        ggml_set_name(matrix, "experts");
        auto * input = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, width, 2, 2);
        auto * ids = ggml_new_tensor_2d(context.get(), GGML_TYPE_I32, 2, 2);
        auto * output = ggml_mul_mat_id(context.get(), matrix, input, ids);
        auto * graph = ggml_new_graph_custom(context.get(), 16, false);
        ggml_build_forward_expand(graph, output);

        std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> weights(
            ggml_ssd_weights_create(2 * chunk), ggml_ssd_weights_free);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> file_buffer(
            ggml_ssd_buffer_open(weights.get(), path.c_str(), source.fd, offset, experts * expert_bytes),
            ggml_backend_buffer_free);
        require(file_buffer && ggml_backend_tensor_alloc(file_buffer.get(), matrix,
            ggml_backend_buffer_get_base(file_buffer.get())) == GGML_STATUS_SUCCESS, "bind routed file matrix");
        ggml_ssd_require_expert_source(file_buffer.get());
        require(ggml_ssd_bind_expert_source(matrix, verified), "bind verified expert ranges");

        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
        ggml_backend_cpu_set_n_threads(cpu.get(), 2);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host(
            ggml_backend_alloc_ctx_tensors(context.get(), cpu.get()), ggml_backend_buffer_free);
        require(bool(host), "allocate routed graph operands");
        const std::vector<float> ones(width * 4, 1.0f);
        const int32_t selected[] = {2, 0, -1, 2};
        ggml_backend_tensor_set(input, ones.data(), 0, ones.size() * sizeof(float));
        ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));

        observation reads;
        ggml_log_set(record, &reads);
        const auto status = ggml_backend_graph_compute(cpu.get(), graph);
        ggml_log_set(nullptr, nullptr);
        require(status == GGML_STATUS_SUCCESS, "run ordinary routed graph");
        require(reads.expert_calls == reads.calls && reads.expert_bytes == reads.bytes && reads.hits == 0 &&
                reads.routed_cache_calls == 0 && reads.expert_calls > 2 && reads.expert_bytes < 3 * expert_bytes,
                "selected expert tiles use expert I/O only");
        std::vector<float> result(rows * 4);
        ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(float));
        for (int slot = 0; slot < 4; ++slot) {
            for (int r = 0; r < rows; ++r) {
                const float expected = selected[slot] < 0 ? 0 : float(1 + selected[slot] + r % 13);
                require(result[slot * rows + r] == expected, "routed tile preserves output and skipped routes");
            }
        }
        std::printf("ordinary routed tiles: %llu indexed expert reads, %llu bytes, no dense cache reads\n",
            (unsigned long long) reads.expert_calls, (unsigned long long) reads.expert_bytes);
    } catch (...) {
        test_resources::remove_file(path);
        throw;
    }
    test_resources::remove_file(path);
}

}

int main() {
    const std::string path = test_resources::temp_file("ssd-dense-cache");
    int fd = -1;
    int status = 0;
    try {
        test_resources::io_ring();
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        for (size_t i = 0; i < chunks; ++i) {
            const uint32_t marker = uint32_t(i + 1);
            file.seekp(i * chunk);
            file.write(reinterpret_cast<const char *>(&marker), sizeof(marker));
        }
        file.seekp(chunks * chunk - 1);
        file.put('\0');
        file.close();
        require(file.good(), "write SSD scan fixture");
        ssd::platform::close_fd(test_resources::open_direct(path));
        fd = ssd::platform::open_buffered(path.c_str());
        require(fd >= 0, "open fixture identity");
        verify(path, fd);
        verify_routed_tiles();
    } catch (const std::exception & error) {
        status = test_resources::report("SSD_DENSE_CACHE", error);
    }
    if (fd >= 0) { ssd::platform::close_fd(fd); }
    test_resources::remove_file(path);
    return status;
}
