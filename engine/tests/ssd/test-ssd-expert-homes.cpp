// SPDX-License-Identifier: Apache-2.0
// Unit tests for llama_expert_homes: eligibility filtering, contiguous prefix holding across
// both host-accessible unified GPUs and discrete GPUs, direct I/O and host-copy payload parity,
// tail-first elastic eviction with device/unified filters, allocation-failure rollback, and
// destructor pointer restoration.
#include "ssd/expert-homes.h"
#include "ggml-ssd/place/runtime-policy.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

struct mock_buf_ctx {
    std::vector<uint8_t> storage;
    std::atomic<int> * live_buffers = nullptr;
};

struct mock_gpu_state {
    const char * name = "MOCK_GPU";
    bool unified = false;
    bool host_accessible = false;
    int fail_after_allocs = -1; // >= 0: fail alloc once alloc_count reaches this
    int alloc_count = 0;
    std::atomic<int> live_buffers{0};
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend_buffer_type buft{};
};

static bool mock_shares_host_memory(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st && st->unified;
}

static bool mock_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    return st && st->host_accessible;
}

static const char * mock_reg_get_name(ggml_backend_reg_t reg) {
    auto * st = static_cast<mock_gpu_state *>(reg->context);
    return st ? st->name : "MOCK";
}
static size_t mock_reg_get_device_count(ggml_backend_reg_t) { return 1; }
static ggml_backend_dev_t mock_reg_get_device(ggml_backend_reg_t reg, size_t) {
    auto * st = static_cast<mock_gpu_state *>(reg->context);
    return &st->dev;
}
static void * mock_reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    if (std::strcmp(name, "ggml_backend_ssd_dev_shares_host_memory") == 0) {
        return reinterpret_cast<void *>(&mock_shares_host_memory);
    }
    if (std::strcmp(name, "ggml_backend_buft_is_host_accessible") == 0) {
        return reinterpret_cast<void *>(&mock_buft_is_host_accessible);
    }
    return nullptr;
}

static const char * mock_dev_get_name(ggml_backend_dev_t dev) {
    return static_cast<mock_gpu_state *>(dev->context)->name;
}
static const char * mock_dev_get_desc(ggml_backend_dev_t dev) { return mock_dev_get_name(dev); }
static void mock_dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free = 16ULL << 30;
    *total = 16ULL << 30;
}
static enum ggml_backend_dev_type mock_dev_get_type(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st->unified ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}
static ggml_backend_buffer_type_t mock_dev_get_buft(ggml_backend_dev_t dev) {
    return &static_cast<mock_gpu_state *>(dev->context)->buft;
}

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    if (ctx) {
        if (ctx->live_buffers) {
            ctx->live_buffers->fetch_sub(1, std::memory_order_relaxed);
        }
        delete ctx;
    }
}
static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    return ctx->storage.data();
}
static enum ggml_status mock_buf_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}
static void mock_buf_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
}
static void mock_buf_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
}
static void mock_buf_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
}
static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    std::memset(ctx->storage.data(), value, ctx->storage.size());
}

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft) {
    return static_cast<mock_gpu_state *>(buft->context)->name;
}
static ggml_backend_buffer_t mock_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    if (st->fail_after_allocs >= 0 && st->alloc_count >= st->fail_after_allocs) {
        return nullptr;
    }
    ++st->alloc_count;
    auto * ctx = new mock_buf_ctx();
    ctx->storage.resize(size, 0);
    ctx->live_buffers = &st->live_buffers;
    st->live_buffers.fetch_add(1, std::memory_order_relaxed);
    ggml_backend_buffer_i iface{};
    iface.free_buffer = mock_buf_free;
    iface.get_base = mock_buf_get_base;
    iface.init_tensor = mock_buf_init_tensor;
    iface.memset_tensor = mock_buf_memset_tensor;
    iface.set_tensor = mock_buf_set_tensor;
    iface.get_tensor = mock_buf_get_tensor;
    iface.clear = mock_buf_clear;
    return ggml_backend_buffer_init(buft, iface, ctx, size);
}
static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t) { return 64; }
static size_t mock_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * tensor) {
    return ggml_nbytes(tensor);
}
static bool mock_buft_is_host(ggml_backend_buffer_type_t) { return false; }

void init_mock_gpu(mock_gpu_state & st, const char * name, bool unified, bool host_accessible) {
    st.name = name;
    st.unified = unified;
    st.host_accessible = host_accessible;
    st.fail_after_allocs = -1;
    st.alloc_count = 0;

    st.reg = {};
    st.reg.api_version = GGML_BACKEND_API_VERSION;
    st.reg.iface.get_name = mock_reg_get_name;
    st.reg.iface.get_device_count = mock_reg_get_device_count;
    st.reg.iface.get_device = mock_reg_get_device;
    st.reg.iface.get_proc_address = mock_reg_get_proc_address;
    st.reg.context = &st;

    st.dev = {};
    st.dev.iface.get_name = mock_dev_get_name;
    st.dev.iface.get_description = mock_dev_get_desc;
    st.dev.iface.get_memory = mock_dev_get_memory;
    st.dev.iface.get_type = mock_dev_get_type;
    st.dev.iface.get_buffer_type = mock_dev_get_buft;
    st.dev.reg = &st.reg;
    st.dev.context = &st;

    st.buft = {};
    st.buft.iface.get_name = mock_buft_get_name;
    st.buft.iface.alloc_buffer = mock_buft_alloc;
    st.buft.iface.get_alignment = mock_buft_get_alignment;
    st.buft.iface.get_alloc_size = mock_buft_get_alloc_size;
    st.buft.iface.is_host = mock_buft_is_host;
    st.buft.device = &st.dev;
    st.buft.context = &st;
}

struct host_tensor_fixture {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t host_buf = nullptr;
    std::vector<ggml_tensor *> tensors;
    std::vector<void *> orig_data;

    host_tensor_fixture(int n_layers, int tensors_per_layer, int64_t ne0, int64_t ne1) {
        const size_t n = size_t(n_layers) * size_t(tensors_per_layer);
        ggml_init_params p{ ggml_tensor_overhead() * (n + 4), nullptr, true };
        ctx = ggml_init(p);
        require(ctx != nullptr, "ggml_init failed");
        for (size_t i = 0; i < n; ++i) {
            tensors.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1));
        }
        host_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        require(host_buf != nullptr, "host buffer allocation failed");
        orig_data.resize(n);
        for (size_t i = 0; i < n; ++i) {
            orig_data[i] = tensors[i]->data;
            auto * bytes = static_cast<uint8_t *>(tensors[i]->data);
            const size_t sz = ggml_nbytes(tensors[i]);
            for (size_t b = 0; b < sz; ++b) {
                bytes[b] = static_cast<uint8_t>((i * 37 + b * 13 + 7) & 0xff);
            }
        }
    }

    ~host_tensor_fixture() {
        if (host_buf) { ggml_backend_buffer_free(host_buf); }
        if (ctx) { ggml_free(ctx); }
    }
};

struct temp_weights_file {
    std::filesystem::path path;
    std::vector<size_t> offsets;

    temp_weights_file(const std::string & tag, const std::vector<ggml_tensor *> & tensors) {
        path = std::filesystem::temp_directory_path() / ("inferssd-expert-homes-" + tag + ".bin");
        std::FILE * f = std::fopen(path.string().c_str(), "wb");
        require(f != nullptr, "failed to create temp weights file");
        // Deliberately start at a non-4K-aligned offset (32 bytes, like GGUF) to test unaligned direct I/O spans.
        std::vector<uint8_t> pad(32, 0xA5);
        require(std::fwrite(pad.data(), 1, pad.size(), f) == pad.size(), "fwrite header failed");
        size_t off = pad.size();
        for (auto * t : tensors) {
            offsets.push_back(off);
            const size_t sz = ggml_nbytes(t);
            require(std::fwrite(t->data, 1, sz, f) == sz, "fwrite tensor failed");
            off += sz;
        }
        std::fclose(f);
    }

    ~temp_weights_file() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void verify_tensor_bytes(const ggml_tensor * t, const void * expected) {
    const size_t sz = ggml_nbytes(t);
    std::vector<uint8_t> actual(sz, 0);
    ggml_backend_tensor_get(t, actual.data(), 0, sz);
    require(std::memcmp(actual.data(), expected, sz) == 0, "tensor payload mismatch on device");
}

void test_full_fit_and_elastic_eviction(bool unified, bool host_accessible, bool with_file) {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, unified ? "MOCK_UMA" : "MOCK_DISCRETE", unified, host_accessible);

    constexpr int n_layers = 4;
    constexpr int per_layer = 3; // up, gate, down
    host_tensor_fixture fix(n_layers, per_layer, 64, 32); // 8 KiB each, 24 KiB per layer
    std::unique_ptr<temp_weights_file> file;
    if (with_file) {
        file = std::make_unique<temp_weights_file>(
            std::string(unified ? "uma-" : "disc-") + (host_accessible ? "ha" : "noha"),
            fix.tensors);
    }

    int drop_calls = 0;
    {
        llama_expert_homes homes;
        if (file) {
            homes.add_file(file->path.string());
        }
        for (int il = 0; il < n_layers; ++il) {
            for (int r = 0; r < per_layer; ++r) {
                const size_t idx = size_t(il * per_layer + r);
                homes.add_tensor(il, &gpu.buft, fix.tensors[idx],
                    file ? 0u : UINT32_MAX, file ? file->offsets[idx] : 0);
            }
        }
        homes.set_drop_pages([&](const void *, size_t) { ++drop_calls; });
        homes.finish();

        require(homes.total_layers() == n_layers, "total_layers mismatch");
        require(homes.eligible_layers() == n_layers, "eligible_layers mismatch");
        require(homes.held_layers() == 0 && !homes.all_held(), "initial held state wrong");
        require(homes.generation() == 0, "initial generation wrong");

        const size_t layer_bytes = homes.next_bytes();
        require(layer_bytes >= 3 * 8192, "layer_bytes too small");
        require(homes.total_bytes() == layer_bytes * n_layers, "total_bytes mismatch");

        // Plan hold for 2 layers via dev budget.
        std::map<ggml_backend_dev_t, size_t> budget = { { &gpu.dev, layer_bytes * 2 } };
        size_t planned_unified = 0;
        const size_t planned = homes.plan_hold(budget, SIZE_MAX, n_layers, &planned_unified);
        require(planned == 2, "plan_hold should select 2 layers");
        require(planned_unified == (unified ? layer_bytes * 2 : 0), "planned_unified mismatch");

        // Hold first 2 layers.
        const size_t held1 = homes.hold_to(2);
        require(held1 == layer_bytes * 2, "hold_to(2) bytes mismatch");
        require(homes.held_layers() == 2 && !homes.all_held(), "held_layers after hold_to(2)");
        require(homes.is_held(0) && homes.is_held(1) && !homes.is_held(2) && !homes.is_held(3), "prefix mask wrong");
        require(homes.generation() == 1, "generation should increment to 1");
        require(drop_calls == 2 * per_layer, "drop_pages count mismatch");
        require(gpu.live_buffers.load() == 2, "expected 2 live GPU buffers");

        for (int il = 0; il < 2; ++il) {
            for (int r = 0; r < per_layer; ++r) {
                const size_t idx = size_t(il * per_layer + r);
                require(fix.tensors[idx]->buffer != fix.host_buf, "held tensor should point to device buffer");
                verify_tensor_bytes(fix.tensors[idx], fix.orig_data[idx]);
            }
        }
        for (int il = 2; il < n_layers; ++il) {
            for (int r = 0; r < per_layer; ++r) {
                const size_t idx = size_t(il * per_layer + r);
                require(fix.tensors[idx]->buffer == fix.host_buf && fix.tensors[idx]->data == fix.orig_data[idx],
                    "unheld tensor should stay on host");
            }
        }

        // Hold remaining layers -> all_held().
        const size_t held2 = homes.hold_to(n_layers);
        require(held2 == layer_bytes * 2, "hold_to(4) delta bytes mismatch");
        require(homes.all_held() && homes.held_layers() == n_layers, "all_held should be true");
        require(homes.held_unified_bytes() == (unified ? layer_bytes * n_layers : 0), "held_unified_bytes mismatch");
        require(homes.generation() == 2, "generation should increment to 2");
        require(gpu.live_buffers.load() == n_layers, "expected 4 live GPU buffers");

        for (size_t idx = 0; idx < fix.tensors.size(); ++idx) {
            verify_tensor_bytes(fix.tensors[idx], fix.orig_data[idx]);
        }

        // If discrete, unified_only give_back must be a no-op.
        if (!unified) {
            const size_t noop = homes.give_back(nullptr, layer_bytes, /*unified_only=*/true);
            require(noop == 0 && homes.all_held() && homes.generation() == 2,
                "unified_only give_back must not evict discrete GPU layers");
        }

        // Evict 1 layer from tail (layer 3).
        const size_t evicted1 = homes.give_back(&gpu.dev, 1, unified);
        require(evicted1 == layer_bytes, "should evict exactly 1 tail layer");
        require(homes.held_layers() == 3 && !homes.all_held(), "held_layers after tail eviction");
        require(homes.is_held(0) && homes.is_held(1) && homes.is_held(2) && !homes.is_held(3),
            "tail-first eviction order violated");
        require(homes.generation() == 3, "generation should increment to 3");
        require(gpu.live_buffers.load() == 3, "expected 3 live GPU buffers after evicting 1");
        for (int r = 0; r < per_layer; ++r) {
            const size_t idx = size_t(3 * per_layer + r);
            require(fix.tensors[idx]->buffer == fix.host_buf && fix.tensors[idx]->data == fix.orig_data[idx],
                "evicted layer tensor was not restored to host");
        }

        // Re-promote layer 3 back to full fit.
        const size_t held3 = homes.hold_to(n_layers);
        require(held3 == layer_bytes && homes.all_held() && homes.generation() == 4, "re-promotion failed");
        verify_tensor_bytes(fix.tensors[3 * per_layer], fix.orig_data[3 * per_layer]);
    }

    // Destructor must restore all tensors to host buffers and free all GPU buffers.
    require(gpu.live_buffers.load() == 0, "destructor leaked GPU buffers");
    for (size_t idx = 0; idx < fix.tensors.size(); ++idx) {
        require(fix.tensors[idx]->buffer == fix.host_buf && fix.tensors[idx]->data == fix.orig_data[idx],
            "destructor did not restore tensor to host");
    }
}

void test_eligibility_and_alloc_failure() {
    mock_gpu_state gpu0, gpu1;
    init_mock_gpu(gpu0, "MOCK_GPU0", false, false);
    init_mock_gpu(gpu1, "MOCK_GPU1", true, true);

    // 4 layers:
    //   layer 0: eligible on gpu0
    //   layer 1: ineligible (one tensor has host/null buft)
    //   layer 2: ineligible (mixed bufts across tensors)
    //   layer 3: eligible on gpu1 (unified)
    host_tensor_fixture fix(4, 2, 32, 16);

    llama_expert_homes homes;
    homes.add_tensor(0, &gpu0.buft, fix.tensors[0]);
    homes.add_tensor(0, &gpu0.buft, fix.tensors[1]);

    homes.add_tensor(1, &gpu0.buft, fix.tensors[2]);
    homes.add_tensor(1, ggml_backend_cpu_buffer_type(), fix.tensors[3]); // host buft -> layer 1 ineligible

    homes.add_tensor(2, &gpu0.buft, fix.tensors[4]);
    homes.add_tensor(2, &gpu1.buft, fix.tensors[5]); // mixed devices -> layer 2 ineligible

    homes.add_tensor(3, &gpu1.buft, fix.tensors[6]);
    homes.add_tensor(3, &gpu1.buft, fix.tensors[7]);

    homes.finish();
    require(homes.total_layers() == 4, "total_layers should include ineligible layers");
    require(homes.eligible_layers() == 2, "only layers 0 and 3 should be eligible");
    require(homes.devices().size() == 2, "should track both eligible devices");

    // Hold both eligible layers: all_held() must remain false because layers 1 & 2 are ineligible!
    const size_t held = homes.hold_to(2);
    require(held == homes.total_bytes(), "held bytes should match eligible total");
    require(homes.held_layers() == 2 && !homes.all_held(), "all_held must be false when ineligible layers exist");
    require(homes.is_held(0) && !homes.is_held(1) && !homes.is_held(2) && homes.is_held(3), "held mask wrong");
    require(homes.held_bytes_on(&gpu0.dev) > 0 && homes.held_bytes_on(&gpu1.dev) > 0, "per-dev held bytes wrong");
    require(homes.held_unified_bytes() == homes.held_bytes_on(&gpu1.dev), "held_unified_bytes wrong");

    // unified_only eviction peels tail layer 3 (gpu1) without touching layer 0 (gpu0).
    const size_t evicted = homes.give_back(nullptr, 1, /*unified_only=*/true);
    require(evicted == homes.total_bytes_on(&gpu1.dev), "unified_only should evict layer 3");
    require(homes.is_held(0) && !homes.is_held(3), "layer 0 should stay held");
    require(homes.held_unified_bytes() == 0, "held_unified_bytes should be 0");

    // Allocation failure on re-holding layer 3 leaves state unchanged with zero buffer leaks.
    gpu1.fail_after_allocs = gpu1.alloc_count;
    const uint64_t gen_before = homes.generation();
    const size_t failed_hold = homes.hold_to(2);
    require(failed_hold == 0 && homes.held_layers() == 1 && homes.generation() == gen_before,
        "failed alloc should be a clean no-op");
    require(fix.tensors[6]->buffer == fix.host_buf && fix.tensors[6]->data == fix.orig_data[6],
        "failed alloc must keep tensor on host");
}

void test_uma_coverage_preserving_homing() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t GiB = 1ULL << 30;

    // 1. 4-bit full-fit (19.3 GiB total / 33 GiB host budget): all 41 layers homed.
    {
        std::vector<uint64_t> q4(41, 480 * MiB);
        q4[40] = 560 * MiB; // total ~19.3 GiB
        const size_t k = ssd::place::uma_homing_prefix(q4, 33 * GiB, 41);
        require(k == 41, "4-bit full-fit must home all 41/41 layers");
    }

    // 2. 8-bit near-fit (layers 0..39 = 31.87 GiB, layer 40 MTP = 1.50 GiB -> total 33.38 GiB,
    //    host budget = 33.06 GiB): K = 40/41 because R(40) = 1.19 GiB >= 0.70 * 1.50 GiB (1.05 GiB).
    {
        const uint64_t main_layer = uint64_t(31.87 * double(GiB)) / 40;
        const uint64_t mtp_layer  = uint64_t(1.50 * double(GiB));
        std::vector<uint64_t> q8(41, main_layer);
        q8[40] = mtp_layer;
        const uint64_t b_host = uint64_t(33.06 * double(GiB));
        const size_t k = ssd::place::uma_homing_prefix(q8, b_host, 40);
        require(k == 40, "8-bit near-fit must home 40/41 layers leaving ~79% RAM cache coverage for layer 40");
        // Verify that if residual drops below 70% of layer 40 (e.g. host budget = 32.80 GiB -> R(40) = 0.93 GiB < 1.05),
        // prefix smoothly steps down to preserve >= 70% coverage on the unheld tail.
        const uint64_t tighter = uint64_t(32.80 * double(GiB));
        const size_t k_tight = ssd::place::uma_homing_prefix(q8, tighter, 40);
        require(k_tight > 0 && k_tight < 40, "tighter 8-bit budget should step down smoothly below 40");
        uint64_t added = 0, total = 0;
        for (size_t i = 0; i < q8.size(); ++i) {
            total += q8[i];
            if (i < k_tight) { added += q8[i]; }
        }
        require(double(tighter - added) >= 0.70 * double(total - added),
            "stepped-down 8-bit prefix must still satisfy >= 70% tail coverage");
    }

    // 3. 16-bit SSD-spilled (61.5 GiB total / 32.5 GiB host budget = 52.8% < 70%): K = 0/41.
    {
        std::vector<uint64_t> f16(41, uint64_t(1.50 * double(GiB)));
        const uint64_t b_host = uint64_t(32.50 * double(GiB));
        const size_t k = ssd::place::uma_homing_prefix(f16, b_host, 21);
        require(k == 0, "16-bit SSD-spilled (52.8% < 70%) must home 0/41 layers");
    }

    // 4. End-to-end integration with llama_expert_homes::plan_hold on a heterogeneous 5-layer UMA model:
    //    layers 0..3 = 24 KiB each (96 KiB), layer 4 = 48 KiB (total 144 KiB), host budget = 136 KiB -> K = 4/5
    //    (residual 40 KiB / 48 KiB = 83.3% >= 70%), while host budget = 80 KiB (55.6% < 70%) -> K = 0/5.
    {
        mock_gpu_state uma;
        init_mock_gpu(uma, "MOCK_UMA_ELASTIC", /*unified=*/true, /*host_accessible=*/true);
        ggml_init_params p{ ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        require(ctx != nullptr, "ggml_init failed");
        std::vector<ggml_tensor *> ts;
        for (int il = 0; il < 4; ++il) { ts.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 96)); } // 24 KiB
        ts.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 192)); // 48 KiB
        ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        require(hbuf != nullptr, "host alloc failed");

        llama_expert_homes homes;
        for (int il = 0; il < 5; ++il) { homes.add_tensor(il, &uma.buft, ts[size_t(il)]); }
        homes.finish();
        require(homes.eligible_layers() == 5, "expected 5 eligible layers");

        std::map<ggml_backend_dev_t, size_t> unlimited = { { &uma.dev, SIZE_MAX } };
        std::vector<uint64_t> layer_bytes;
        size_t prev = 0;
        for (size_t k = 1; k <= 5; ++k) {
            size_t cum = 0;
            (void) homes.plan_hold(unlimited, SIZE_MAX, k, &cum);
            layer_bytes.push_back(uint64_t(cum - prev));
            prev = cum;
        }
        const size_t total = homes.unheld_unified_bytes();
        const size_t near_budget = total - layer_bytes[4] / 6; // fits 4 layers, leaves 5/6 = 83.3% of layer 4
        std::map<ggml_backend_dev_t, size_t> near_dev = { { &uma.dev, near_budget } };
        const size_t max_fit = homes.plan_hold(near_dev, SIZE_MAX, 5, nullptr);
        require(max_fit == 4, "plan_hold should fit 4 layers under near_budget");
        const size_t add_near = ssd::place::uma_homing_prefix(layer_bytes, near_budget, max_fit);
        require(add_near == 4, "near-fit UMA model must hold 4/5 layers");

        const size_t spill_budget = total / 2; // 50% < 70%
        std::map<ggml_backend_dev_t, size_t> spill_dev = { { &uma.dev, spill_budget } };
        const size_t spill_fit = homes.plan_hold(spill_dev, SIZE_MAX, 5, nullptr);
        const size_t add_spill = ssd::place::uma_homing_prefix(layer_bytes, spill_budget, spill_fit);
        require(add_spill == 0, "SSD-spilled UMA model must hold 0/5 layers");

        ggml_backend_buffer_free(hbuf);
        ggml_free(ctx);
    }
}

} // namespace

int main() {
    try {
        test_full_fit_and_elastic_eviction(/*unified=*/true,  /*host_accessible=*/true,  /*with_file=*/true);
        test_full_fit_and_elastic_eviction(/*unified=*/false, /*host_accessible=*/false, /*with_file=*/true);
        test_full_fit_and_elastic_eviction(/*unified=*/false, /*host_accessible=*/false, /*with_file=*/false);
        test_eligibility_and_alloc_failure();
        test_uma_coverage_preserving_homing();
        std::printf("expert homes: UMA direct I/O, discrete direct I/O ring, host-copy fallback, eligibility, tail eviction, rollback, UMA elastic coverage homing and teardown passed\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-ssd-expert-homes FAILED: %s\n", e.what());
        return 1;
    }
}
