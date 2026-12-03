// SPDX-License-Identifier: Apache-2.0
#include "ggml-backend.h"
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
};

void record(enum ggml_log_level, const char * line, void * payload) {
    auto & out = *static_cast<observation *>(payload);
    const int fields = std::sscanf(line, "InferSSD SSD I/O {\"direct_read_calls\":%" SCNu64
        ",\"direct_read_bytes\":%" SCNu64 ",\"cache_hit_calls\":%" SCNu64, &out.calls, &out.bytes, &out.hits);
    if (fields == 3) {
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
    } catch (const std::exception & error) {
        status = test_resources::report("SSD_DENSE_CACHE", error);
    }
    if (fd >= 0) { ssd::platform::close_fd(fd); }
    test_resources::remove_file(path);
    return status;
}
