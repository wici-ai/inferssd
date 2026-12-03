// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "ggml-ssd/gpu/provider.h"
#include "test-resources.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <fcntl.h>

constexpr size_t values = 2048;
constexpr size_t bytes = values * sizeof(float);
constexpr size_t weight_count = 5;
constexpr size_t offset = 37;

static void require(bool value, const char * what) {
    if (!value) { throw std::runtime_error(what); }
}

static void verify(bool private_buffers, size_t slots) {
    auto * reg = ggml_backend_metal_reg();
    if (!reg || !ggml_backend_reg_dev_count(reg)) {
        throw test_resources::unavailable("no Metal device is available");
    }
    auto * dev = ggml_backend_reg_dev_get(reg, 0);
    const auto get = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_provider_v1"));
    require(get != nullptr, "device-specific native Metal provider registry");
    const auto * provider = get(dev);
    require(provider != nullptr, "Metal expert provider missing");
    if (private_buffers) {
        require(provider->transport == nullptr, "private default Metal buffers exposed CPU addressability");
        std::puts("private Metal dense disabled");
        return;
    }
    using shared_memory = bool (*)(ggml_backend_dev_t);
    const auto shared = reinterpret_cast<shared_memory>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_shares_host_memory"));
    if (!shared || !shared(dev)) { throw test_resources::unavailable("Metal device has discrete memory"); }
    const auto * transport = provider->transport;
    require(transport && transport->version == ssd::gpu::transport_version, "shared Metal transport missing");
    const auto path = test_resources::temp_file("metal-shared-dense-ssd");
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        std::array<char, offset> header{};
        file.write(header.data(), header.size());
        for (size_t i = 0; i < weight_count; ++i) {
            std::array<float, values> payload{};
            for (size_t j = 0; j < payload.size(); ++j) { payload[j] = float(i + 1) + float(j % 17) / 16.0f; }
            file.write(reinterpret_cast<const char *>(payload.data()), bytes);
        }
    }
    const size_t file_size = offset + weight_count * bytes;
    const int buffered = open(path.c_str(), O_RDONLY);
    require(buffered >= 0, "open buffered fixture");
    const int direct = test_resources::open_direct(path);
    void * mapped = ssd::platform::map_readonly(buffered, file_size);
    require(mapped != nullptr, "map backed fixture");
    auto * backend = ggml_backend_dev_init(dev, nullptr);
    require(backend != nullptr, "Metal init");
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    const size_t ring_bytes = slots * bytes;
    auto * ring = ggml_backend_buft_alloc_buffer(buft, ring_bytes);
    require(ring != nullptr, "Metal ring");
    auto * base = static_cast<char *>(ggml_backend_buffer_get_base(ring));
    char error[256] = {};
    ssd::runtime_services services{};
    void * owner = transport->create(&services, provider->device_ordinal(backend), error, sizeof(error));
    require(owner != nullptr, error);
    const ssd::gpu::stream_file source{mapped, file_size, direct};
    require(transport->stream_files(owner, &source, 1), "verified F_NOCACHE file");
    std::array<ssd::gpu::stream_item, weight_count> items{};
    std::array<std::array<ggml_tensor *, weight_count>, 2> results{};
    std::array<std::array<ggml_cgraph *, weight_count>, 2> graphs{};
    ggml_context * meta = ggml_init({ggml_tensor_overhead() * 64 +
        2 * weight_count * ggml_graph_overhead_custom(32, false), nullptr, true});
    require(meta != nullptr, "metadata");
    for (size_t i = 0; i < items.size(); ++i) {
        items[i] = {"matrix", static_cast<char *>(mapped) + offset + i * bytes, bytes,
            base + (i % slots) * bytes, i * bytes, false, true};
        auto * w = ggml_new_tensor_1d(meta, GGML_TYPE_F32, values);
        require(ggml_backend_tensor_alloc(ring, w, items[i].device) == GGML_STATUS_SUCCESS, "ring weight");
        for (size_t pass = 0; pass < results.size(); ++pass) {
            results[pass][i] = ggml_scale(meta, w, float(pass + 2));
            graphs[pass][i] = ggml_new_graph_custom(meta, 32, false);
            ggml_build_forward_expand(graphs[pass][i], results[pass][i]);
        }
    }
    auto * output = ggml_backend_alloc_ctx_tensors_from_buft(meta, buft);
    require(output != nullptr, "Metal graph output buffers");
    void * stream = provider->stream(backend);
    const size_t pass_bytes = ((items.size() + slots - 1) / slots) * ring_bytes;
    require(transport->stream_plan(owner, items.data(), items.size(), ring_bytes, pass_bytes, true, stream),
        "bounded direct plan");
    uint64_t total = 0, reads = 0, ahead = 0;
    const char * driver = nullptr;
    for (const auto & pass : graphs) {
        require(transport->stream_plan(owner, items.data(), items.size(), ring_bytes, pass_bytes, true, stream),
            "repeat the same ring plan at a graph boundary");
        for (size_t i = 0; i < pass.size(); ++i) {
            ssd::gpu::stream_io io;
            bool ready = false;
            require(transport->stream_use(owner, i, stream, &ready, &io), "staged source use");
            require(io.source == ssd::gpu::stream_source::direct && io.read_bytes == bytes && io.reads != 0,
                "actual physical read must use the file extent");
            total += io.read_bytes;
            reads += io.reads;
            ahead += ready;
            driver = io.backend;
            require(ggml_backend_graph_compute_async(backend, pass[i]) == GGML_STATUS_SUCCESS, "consumer graph");
            if (i == 0) {
                auto identical = items;
                char name[] = "matrix";
                identical.front().name = name;
                require(transport->stream_plan(owner, identical.data(), identical.size(), ring_bytes, pass_bytes, true, stream),
                    "resubmit the same plan after its first read with a different name storage");
            }
            if (slots > 1 && i == 0) { continue; }
            require(transport->stream_release(owner, i, stream), "record Metal slot fence");
            if (slots > 1 && i == 1) {
                require(transport->stream_release(owner, 0, stream), "record earlier item's later release");
            }
        }
    }
    ggml_backend_synchronize(backend);
    for (size_t pass = 0; pass < results.size(); ++pass) {
        for (size_t i = 0; i < results[pass].size(); ++i) {
            std::array<float, values> observed{};
            ggml_backend_tensor_get(results[pass][i], observed.data(), 0, bytes);
            for (size_t j = 0; j < observed.size(); ++j) {
                require(observed[j] == float(pass + 2) * (float(i + 1) + float(j % 17) / 16.0f),
                    "Metal observed overwritten or wrong source bytes");
            }
        }
    }
    require(transport->stream_use(owner, 0, stream, nullptr, nullptr), "start a partial pass");
    require(ggml_backend_graph_compute_async(backend, graphs[0][0]) == GGML_STATUS_SUCCESS, "queue partial consumer");
    require(transport->stream_plan(owner, items.data(), items.size(), ring_bytes, pass_bytes, true, stream),
        "resubmit an identical plan after a partial pass");
    require(transport->stream_use(owner, 0, stream, nullptr, nullptr), "restart a partial pass without an old release");
    require(transport->stream_release(owner, 0, stream), "release the restarted pass");
    transport->quiesce(owner);
    const int writable = open(path.c_str(), O_WRONLY);
    require(writable >= 0 && ftruncate(writable, offset) == 0, "truncate borrowed file for the I/O error oracle");
    close(writable);
    require(transport->stream_plan(owner, items.data(), 1, ring_bytes, ring_bytes, false, stream), "plan error case");
    require(!transport->stream_use(owner, 0, stream, nullptr, nullptr), "short direct read must refuse the plan");
    transport->destroy(owner);
    ggml_backend_buffer_free(output);
    ggml_backend_buffer_free(ring);
    ggml_free(meta);
    ggml_backend_free(backend);
    ssd::platform::unmap_view(mapped, file_size);
    close(buffered);
    test_resources::remove_file(path);
    std::printf("Metal direct async ring: slots=%zu ring_bytes=%zu backend=%s bytes=%llu reads=%llu ahead=%llu values=%zu short_read_refused=1\n",
        slots, ring_bytes, driver, (unsigned long long) total, (unsigned long long) reads, (unsigned long long) ahead,
        results.size() * results[0].size() * values);
}

int main(int argc, char ** argv) {
    try {
        const bool private_buffers = argc == 2 && std::strcmp(argv[1], "--private") == 0;
        require(argc == 1 || private_buffers, "usage: test-ssd-metal-dense-transport [--private]");
        if (private_buffers) {
            verify(true, 0);
        } else {
            for (size_t slots : {4, 2, 1}) { verify(false, slots); }
        }
        return 0;
    } catch (const std::exception & error) {
        return test_resources::report("METAL_DENSE_TRANSPORT", error);
    }
}
