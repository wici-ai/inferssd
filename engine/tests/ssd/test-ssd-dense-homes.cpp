// Unit tests for llama_dense_homes and its host-arbiter integration:
// bit-reversed holding order, plan_hold parity, pinned-host copy pin/unpin lifecycle
// (reverse order, zero thrashing with try_take_free, arbiter reclaim_cache callback),
// unified-memory behavior (no duplicate pinned copies, held_unified_bytes, unified_only
// give_back via arbiter homes_reclaimer), generation tracking, and destructor restoration.
#include "ssd/dense-homes.h"
#include "llama-direct-transfer.h"
#include "llama-mmap.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

struct mock_gpu_state;

struct mock_buf_ctx {
    std::vector<uint8_t> storage;
    std::atomic<int> * live_buffers = nullptr;
    mock_gpu_state * owner = nullptr;
};

struct mock_gpu_state {
    const char * name = "MOCK_GPU";
    bool unified = false;
    bool has_host_buft = true;
    bool support_async = false;
    bool host_accessible_dev = false;
    bool fallback_pin_to_cpu = false;
    int fail_after_allocs = -1;
    int alloc_count = 0;
    std::atomic<int> live_dev_buffers{0};
    std::atomic<int> live_pin_buffers{0};
    std::atomic<int> live_events{0};
    std::atomic<int> async_set_calls{0};
    std::atomic<int> event_sync_calls{0};
    std::atomic<int> backend_free_calls{0};
    std::function<void()> on_free_dev_buffer;
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend_buffer_type dev_buft{};
    ggml_backend_buffer_type pin_buft{};
};

static bool mock_shares_host_memory(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st && st->unified;
}
static bool mock_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    return st && st->host_accessible_dev && buft == &st->dev_buft;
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
static void mock_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    *props = {};
    props->name = mock_dev_get_name(dev);
    props->description = mock_dev_get_desc(dev);
    props->type = mock_dev_get_type(dev);
    mock_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async       = st->support_async;
    props->caps.host_buffer = st->has_host_buft;
    props->caps.events      = st->support_async;
}
struct mock_event_ctx {
    mock_gpu_state * st = nullptr;
    bool recorded = false;
};

static ggml_backend_event_t mock_dev_event_new(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    if (!st->support_async) {
        return nullptr;
    }
    auto * ev = new ggml_backend_event{ dev, new mock_event_ctx{ st, false } };
    st->live_events.fetch_add(1, std::memory_order_relaxed);
    return ev;
}
static void mock_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t ev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    if (ev) {
        delete static_cast<mock_event_ctx *>(ev->context);
        st->live_events.fetch_sub(1, std::memory_order_relaxed);
        delete ev;
    }
}
static void mock_dev_event_sync(ggml_backend_dev_t dev, ggml_backend_event_t ev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    auto * ectx = static_cast<mock_event_ctx *>(ev->context);
    require(ectx && ectx->recorded, "mock_dev_event_sync: synchronized an unrecorded event");
    ectx->recorded = false;
    st->event_sync_calls.fetch_add(1, std::memory_order_relaxed);
}
static const char * mock_backend_get_name(ggml_backend_t b) {
    return static_cast<mock_gpu_state *>(b->context)->name;
}
static void mock_backend_free(ggml_backend_t b) {
    auto * st = static_cast<mock_gpu_state *>(b->context);
    st->backend_free_calls.fetch_add(1, std::memory_order_relaxed);
    delete b;
}
static void mock_backend_set_tensor_async(ggml_backend_t b, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * st = static_cast<mock_gpu_state *>(b->context);
    st->async_set_calls.fetch_add(1, std::memory_order_relaxed);
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
}
static void mock_backend_event_record(ggml_backend_t, ggml_backend_event_t ev) {
    auto * ectx = static_cast<mock_event_ctx *>(ev->context);
    require(ectx != nullptr, "mock_backend_event_record: null event context");
    ectx->recorded = true;
}
static ggml_backend_t mock_dev_init_backend(ggml_backend_dev_t dev, const char *) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    auto * b = new ggml_backend{};
    b->device = dev;
    b->context = st;
    b->iface.get_name         = mock_backend_get_name;
    b->iface.free             = mock_backend_free;
    b->iface.set_tensor_async = mock_backend_set_tensor_async;
    b->iface.event_record     = mock_backend_event_record;
    return b;
}
static ggml_backend_buffer_type_t mock_dev_get_buft(ggml_backend_dev_t dev) {
    return &static_cast<mock_gpu_state *>(dev->context)->dev_buft;
}
static ggml_backend_buffer_type_t mock_dev_get_host_buft(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st->has_host_buft ? &st->pin_buft : nullptr;
}

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    if (ctx) {
        if (ctx->owner && ctx->owner->on_free_dev_buffer) {
            ctx->owner->on_free_dev_buffer();
        }
        if (ctx->live_buffers) {
            ctx->live_buffers->fetch_sub(1, std::memory_order_relaxed);
        }
        delete ctx;
    }
}
static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<mock_buf_ctx *>(buffer->context)->storage.data();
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
static ggml_backend_buffer_t mock_dev_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    if (st->fail_after_allocs >= 0 && st->alloc_count >= st->fail_after_allocs) {
        return nullptr;
    }
    ++st->alloc_count;
    auto * ctx = new mock_buf_ctx();
    ctx->storage.resize(size, 0);
    ctx->live_buffers = &st->live_dev_buffers;
    ctx->owner = st;
    st->live_dev_buffers.fetch_add(1, std::memory_order_relaxed);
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
static ggml_backend_buffer_t mock_pin_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * st = static_cast<mock_gpu_state *>(buft->context);
    if (st->fallback_pin_to_cpu) {
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }
    auto * ctx = new mock_buf_ctx();
    ctx->storage.resize(size, 0);
    ctx->live_buffers = &st->live_pin_buffers;
    st->live_pin_buffers.fetch_add(1, std::memory_order_relaxed);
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
static bool mock_dev_buft_is_host(ggml_backend_buffer_type_t) { return false; }
static bool mock_pin_buft_is_host(ggml_backend_buffer_type_t) { return true; }

void init_mock_gpu(mock_gpu_state & st, const char * name, bool unified, bool has_host_buft = true) {
    st.name = name;
    st.unified = unified;
    st.has_host_buft = has_host_buft;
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
    st.dev.iface.get_props = mock_dev_get_props;
    st.dev.iface.init_backend = mock_dev_init_backend;
    st.dev.iface.get_buffer_type = mock_dev_get_buft;
    st.dev.iface.get_host_buffer_type = mock_dev_get_host_buft;
    st.dev.iface.event_new = mock_dev_event_new;
    st.dev.iface.event_free = mock_dev_event_free;
    st.dev.iface.event_synchronize = mock_dev_event_sync;
    st.dev.reg = &st.reg;
    st.dev.context = &st;

    st.dev_buft = {};
    st.dev_buft.iface.get_name = mock_buft_get_name;
    st.dev_buft.iface.alloc_buffer = mock_dev_buft_alloc;
    st.dev_buft.iface.get_alignment = mock_buft_get_alignment;
    st.dev_buft.iface.get_alloc_size = mock_buft_get_alloc_size;
    st.dev_buft.iface.is_host = mock_dev_buft_is_host;
    st.dev_buft.device = &st.dev;
    st.dev_buft.context = &st;

    st.pin_buft = {};
    st.pin_buft.iface.get_name = mock_buft_get_name;
    st.pin_buft.iface.alloc_buffer = mock_pin_buft_alloc;
    st.pin_buft.iface.get_alignment = mock_buft_get_alignment;
    st.pin_buft.iface.get_alloc_size = mock_buft_get_alloc_size;
    st.pin_buft.iface.is_host = mock_pin_buft_is_host;
    st.pin_buft.device = &st.dev;
    st.pin_buft.context = &st;
}

struct host_tensor_fixture {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t host_buf = nullptr;
    std::vector<ggml_tensor *> tensors;
    std::vector<void *> orig_data;
    std::vector<std::vector<uint8_t>> expected_bytes;

    host_tensor_fixture(int n_layers, int matrices_per_layer, int64_t ne0, int64_t ne1) {
        const size_t n = size_t(n_layers) * size_t(matrices_per_layer);
        ggml_init_params p{ ggml_tensor_overhead() * (n + 4), nullptr, true };
        ctx = ggml_init(p);
        require(ctx != nullptr, "ggml_init failed");
        for (size_t i = 0; i < n; ++i) {
            tensors.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1));
        }
        host_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        require(host_buf != nullptr, "host buffer allocation failed");
        orig_data.resize(n);
        expected_bytes.resize(n);
        for (size_t i = 0; i < n; ++i) {
            orig_data[i] = tensors[i]->data;
            const size_t sz = ggml_nbytes(tensors[i]);
            expected_bytes[i].resize(sz);
            auto * bytes = static_cast<uint8_t *>(tensors[i]->data);
            for (size_t b = 0; b < sz; ++b) {
                const uint8_t v = static_cast<uint8_t>((i * 41 + b * 17 + 3) & 0xff);
                bytes[b] = v;
                expected_bytes[i][b] = v;
            }
        }
    }

    ~host_tensor_fixture() {
        if (host_buf) { ggml_backend_buffer_free(host_buf); }
        if (ctx) { ggml_free(ctx); }
    }

    void verify_payloads() const {
        for (size_t i = 0; i < tensors.size(); ++i) {
            std::vector<uint8_t> got(expected_bytes[i].size());
            ggml_backend_tensor_get(tensors[i], got.data(), 0, got.size());
            require(got == expected_bytes[i], "tensor payload mismatch at index " + std::to_string(i));
        }
    }
};

void test_discrete_hold_pin_unpin_and_destructor() {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, "MOCK_DISCRETE", /*unified=*/false, /*has_host_buft=*/true);

    // 4 layers, 2 matrices per layer => bit-reversed holding order is [0, 2, 1, 3].
    host_tensor_fixture fix(4, 2, 32, 16);
    {
        llama_dense_homes homes;
        int dropped_calls = 0;
        homes.set_drop_pages([&](const void *, size_t) { ++dropped_calls; });
        for (int il = 0; il < 4; ++il) {
            homes.add(il, &gpu.dev, fix.tensors[il * 2]);
            homes.add(il, &gpu.dev, fix.tensors[il * 2 + 1]);
        }
        homes.finish();

        const size_t one_layer = homes.next_bytes();
        require(one_layer > 0, "expected positive per-layer bytes");
        require(homes.generation() == 0, "initial generation should be 0");
        require(homes.held_unified_bytes() == 0, "discrete GPU must report 0 unified held bytes");

        // Hold 2 layers (layers 0 and 2 in bit-reversed order).
        require(homes.plan_hold(one_layer * 2) == one_layer * 2, "plan_hold should match 2 layers");
        const size_t held = homes.hold(one_layer * 2);
        require(held == one_layer * 2, "hold should allocate 2 layers");
        require(homes.generation() == 1, "hold must bump generation");
        require(gpu.live_dev_buffers.load() == 2, "expected 2 live device buffers");
        require(dropped_calls == 4, "drop_pages should run for 4 held matrices");
        require(fix.tensors[0]->buffer != fix.host_buf && fix.tensors[4]->buffer != fix.host_buf,
                "layers 0 and 2 must be held on device");
        require(fix.tensors[2]->buffer == fix.host_buf && fix.tensors[6]->buffer == fix.host_buf,
                "layers 1 and 3 must remain on host");
        fix.verify_payloads();

        // Pin the 2 streamed layers: pin_next pins from the back of order ([3] then [1]).
        const size_t pin_layer_bytes = homes.next_pin_bytes();
        require(pin_layer_bytes > 0, "expected pin bytes for discrete GPU");
        require(homes.pin_next(), "first pin_next must pin layer 3");
        require(homes.generation() == 2, "pin_next must bump generation");
        require(ggml_backend_buffer_get_type(fix.tensors[6]->buffer) == &gpu.pin_buft,
                "layer 3 must be pinned first");
        require(fix.tensors[2]->buffer == fix.host_buf, "layer 1 must not be pinned yet");

        require(homes.pin_next(), "second pin_next must pin layer 1");
        require(homes.generation() == 3, "second pin_next must bump generation");
        require(homes.next_pin_bytes() == 0, "all streamed layers are now pinned");
        require(gpu.live_pin_buffers.load() == 2, "expected 2 live pinned buffers");
        require(homes.pinned_bytes() == pin_layer_bytes * 2, "pinned_bytes mismatch");
        fix.verify_payloads();

        // unpin 1 layer: must evict layer 1 first (order[n_held], reverse of pin_next), leaving layer 3 pinned.
        const size_t unpinned1 = homes.unpin(1);
        require(unpinned1 == pin_layer_bytes, "unpin(1) must free 1 pinned layer");
        require(homes.generation() == 4, "unpin must bump generation");
        require(gpu.live_pin_buffers.load() == 1, "1 pinned buffer should remain");
        require(fix.tensors[2]->buffer == fix.host_buf && fix.tensors[2]->data == fix.orig_data[2],
                "layer 1 must be restored to original host buffer");
        require(ggml_backend_buffer_get_type(fix.tensors[6]->buffer) == &gpu.pin_buft,
                "layer 3 must stay pinned");
        fix.verify_payloads();

        // unified_only give_back on discrete GPU must be a no-op.
        require(homes.give_back(SIZE_MAX, /*unified_only=*/true) == 0,
                "unified_only give_back must not evict discrete GPU layers");
        require(homes.generation() == 4, "no-op give_back must not bump generation");

        // Regular give_back evicts 1 layer (layer 2).
        const size_t given = homes.give_back(1);
        require(given == one_layer, "give_back(1) must evict 1 layer");
        require(homes.generation() == 5, "give_back must bump generation");
        require(fix.tensors[4]->buffer == fix.host_buf && fix.tensors[4]->data == fix.orig_data[4],
                "layer 2 must be restored to original host buffer");
        require(gpu.live_dev_buffers.load() == 1, "1 device buffer should remain");
        fix.verify_payloads();
    }

    // Destructor must have freed all remaining device & pinned buffers and restored every tensor pointer.
    require(gpu.live_dev_buffers.load() == 0, "destructor leaked device buffer");
    require(gpu.live_pin_buffers.load() == 0, "destructor leaked pinned buffer");
    for (size_t i = 0; i < fix.tensors.size(); ++i) {
        require(fix.tensors[i]->buffer == fix.host_buf && fix.tensors[i]->data == fix.orig_data[i],
                "destructor failed to restore tensor " + std::to_string(i));
    }
    fix.verify_payloads();

    // Silent pageable CPU fallback from host_buffer_type (e.g. ROCm/CUDA TTM/pinned-memory ceiling)
    // must be rejected cleanly by pin_next() instead of duplicating layers into pageable RAM.
    {
        mock_gpu_state fallback_gpu;
        init_mock_gpu(fallback_gpu, "MOCK_TTM_FALLBACK", /*unified=*/false, /*has_host_buft=*/true);
        fallback_gpu.fallback_pin_to_cpu = true;
        llama_dense_homes homes;
        for (int il = 0; il < 2; ++il) {
            homes.add(il, &fallback_gpu.dev, fix.tensors[il * 2]);
            homes.add(il, &fallback_gpu.dev, fix.tensors[il * 2 + 1]);
        }
        homes.finish();
        require(!homes.pin_next(), "pin_next must reject silent fallback to non-matching pageable CPU buffer type");
        require(homes.pinned_bytes() == 0, "rejected fallback must leave pinned_bytes at 0");
        require(homes.generation() == 0, "rejected fallback must not bump generation");
        for (size_t i = 0; i < 4; ++i) {
            require(fix.tensors[i]->buffer == fix.host_buf && fix.tensors[i]->data == fix.orig_data[i],
                    "rejected fallback must leave tensor " + std::to_string(i) + " on original host buffer");
        }
    }
}

void test_unified_gpu_no_pin_and_unified_evict() {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, "MOCK_UMA", /*unified=*/true, /*has_host_buft=*/true);

    host_tensor_fixture fix(4, 2, 32, 16);
    llama_dense_homes homes;
    for (int il = 0; il < 4; ++il) {
        homes.add(il, &gpu.dev, fix.tensors[il * 2]);
        homes.add(il, &gpu.dev, fix.tensors[il * 2 + 1]);
    }
    homes.finish();

    const size_t one_layer = homes.next_bytes();
    require(homes.next_pin_bytes() == 0, "UMA GPU must not advertise pinned host copies");
    require(!homes.pin_next(), "UMA GPU must refuse pin_next");
    require(gpu.live_pin_buffers.load() == 0, "no pinned buffers on UMA");

    const size_t held = homes.hold(one_layer * 3);
    require(held == one_layer * 3, "UMA hold should hold 3 layers");
    require(homes.held_unified_bytes() == held, "held_unified_bytes must equal held device bytes on UMA");

    const size_t evicted = homes.give_back(one_layer, /*unified_only=*/true);
    require(evicted == one_layer, "unified_only give_back must evict on UMA");
    require(homes.held_unified_bytes() == one_layer * 2, "held_unified_bytes must decrease after eviction");
    fix.verify_payloads();
}

#if defined(__linux__)
void test_arbiter_reclaims_pinned_and_uma_dense_homes() {
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    // Case 1: Discrete GPU pinned copies registered via set_reclaimer(reclaim_cache).
    // Pinning via try_take_free must NOT self-reclaim, while an outside admission under pressure
    // must trigger reclaim_cache -> homes.unpin().
    {
        std::atomic<uint64_t> limit{ 4 * GiB };
        std::atomic<uint64_t> current{ 2 * GiB };
        std::atomic<uint64_t> available{ 4 * GiB };

        auto reader = [&](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/dense-fixture\n"; return true; }
            if (path == "/sys/fs/cgroup/dense-fixture/memory.max") { out = std::to_string(limit.load()); return true; }
            if (path == "/sys/fs/cgroup/dense-fixture/memory.current") { out = std::to_string(current.load()); return true; }
            if (path == "/sys/fs/cgroup/dense-fixture/memory.stat") {
                out = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
                return true;
            }
            if (path == "/proc/meminfo") {
                out = "MemAvailable: " + std::to_string(available.load() / 1024) + " kB\n";
                return true;
            }
            return false;
        };

        auto arbiter = std::make_shared<ssd::host::process_arbiter>(reader);
        auto client_res = arbiter->make_client();
        require(bool(client_res), "make_client failed: " + client_res.error);
        auto client = std::move(client_res.value);

        ssd::host::client_config cfg;
        cfg.unified = false;
        cfg.reserve_bytes = 512 * MiB;
        cfg.margin_bytes = 512 * MiB;
        require(bool(client->configure(cfg)), "configure failed");

        mock_gpu_state gpu;
        init_mock_gpu(gpu, "MOCK_DISCRETE_ARB", /*unified=*/false, /*has_host_buft=*/true);
        host_tensor_fixture fix(2, 1, 1024, 64); // 256 KiB per layer
        llama_dense_homes homes;
        for (int il = 0; il < 2; ++il) {
            homes.add(il, &gpu.dev, fix.tensors[il]);
        }
        homes.finish();

        std::atomic<int> unpin_calls{0};
        ssd::host::actions act;
        act.reclaim_cache = [&](uint64_t bytes, uint64_t) {
            ++unpin_calls;
            const size_t freed = homes.unpin(size_t(std::min<uint64_t>(bytes, SIZE_MAX)));
            if (freed > 0) {
                // Reflect reclaimed RSS back into the mock cgroup ledger.
                const uint64_t cur = current.load();
                const uint64_t drop = std::min<uint64_t>(cur, 256 * MiB);
                current.store(cur - drop);
                return true;
            }
            return false;
        };
        require(bool(client->set_reclaimer(act)), "set_reclaimer failed");

        // Pin both layers using try_take_free: plenty of headroom (512 MiB free vs 256 MiB reserve).
        for (size_t b = homes.next_pin_bytes(); b; b = homes.next_pin_bytes()) {
            auto ticket = client->try_take_free(b, 0, ssd::host::requester::ram_cache);
            require(bool(ticket), "try_take_free should succeed while surplus exists");
            require(homes.pin_next(), "pin_next failed");
            ticket.value.commit();
        }
        require(homes.pinned_bytes() > 0 && unpin_calls.load() == 0,
                "try_take_free must not invoke reclaim_cache");

        // Tighten cgroup usage to 3584 MiB (only 512 MiB below 4 GiB limit == reserve) and request
        // 128 MiB for an outside allocation (e.g. KV cache growth / compute graph).
        current.store(3584 * MiB);
        auto outside = client->take(128 * MiB, 0, ssd::host::requester::outside);
        require(bool(outside), "outside take should succeed after reclaiming pinned dense layers");
        require(unpin_calls.load() >= 1, "arbiter must invoke reclaim_cache to unpin dense layers");
        require(homes.pinned_bytes() == 0, "pinned dense layers should have been released");
        outside.value.commit();

        client->clear_reclaimer();
        client->close();
    }

    // Case 2: Unified GPU homed dense layers registered via set_homes_reclaimer + set_homes_device_held.
    {
        std::atomic<uint64_t> limit{ 4 * GiB };
        std::atomic<uint64_t> current{ 3200 * MiB };
        std::atomic<uint64_t> available{ 4 * GiB };

        auto reader = [&](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/dense-uma\n"; return true; }
            if (path == "/sys/fs/cgroup/dense-uma/memory.max") { out = std::to_string(limit.load()); return true; }
            if (path == "/sys/fs/cgroup/dense-uma/memory.current") { out = std::to_string(current.load()); return true; }
            if (path == "/sys/fs/cgroup/dense-uma/memory.stat") {
                out = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
                return true;
            }
            if (path == "/proc/meminfo") {
                out = "MemAvailable: " + std::to_string(available.load() / 1024) + " kB\n";
                return true;
            }
            return false;
        };

        auto arbiter = std::make_shared<ssd::host::process_arbiter>(reader);
        auto client = arbiter->make_client().value;
        ssd::host::client_config cfg;
        cfg.unified = true;
        cfg.reserve_bytes = 512 * MiB;
        cfg.margin_bytes = 512 * MiB;
        require(bool(client->configure(cfg)), "UMA configure failed");

        mock_gpu_state gpu;
        init_mock_gpu(gpu, "MOCK_UMA_ARB", /*unified=*/true, /*has_host_buft=*/true);
        host_tensor_fixture fix(2, 1, 1024, 64);
        llama_dense_homes homes;
        for (int il = 0; il < 2; ++il) {
            homes.add(il, &gpu.dev, fix.tensors[il]);
        }
        homes.finish();

        const size_t held = homes.hold(SIZE_MAX);
        require(held > 0, "UMA hold failed");
        // Publish a large simulated unified device hold so the arbiter sees memory pressure.
        require(bool(client->set_homes_device_held(384 * MiB)), "set_homes_device_held failed");

        std::atomic<int> homes_reclaim_calls{0};
        require(bool(client->set_homes_reclaimer([&](uint64_t bytes) {
            ++homes_reclaim_calls;
            const size_t given = homes.give_back(size_t(std::min<uint64_t>(bytes, SIZE_MAX)), /*unified_only=*/true);
            if (given > 0) {
                (void) client->set_homes_device_held(homes.held_unified_bytes());
                return true;
            }
            return false;
        })), "set_homes_reclaimer failed");

        // 3200 MiB current + 384 MiB homes_device_held = 3584 MiB against 4096 MiB limit:
        // taking 128 MiB + 512 MiB reserve triggers homes_reclaimer -> evicts UMA dense layers.
        auto outside = client->take(128 * MiB, 0, ssd::host::requester::outside);
        require(bool(outside), "UMA outside take should succeed after reclaiming dense homes");
        require(homes_reclaim_calls.load() >= 1, "arbiter must invoke homes_reclaimer on UMA");
        require(homes.held_bytes() == 0, "UMA dense layers should have been evicted");
        outside.value.commit();

        client->clear_homes_reclaimer();
        client->close();
    }

    // Case 3 (F9 + N1): Peer client visibility during unified hold (including partial hold where
    // held < planned) when set_homes_device_held() is published BEFORE ticket.commit(), plus
    // verifying cancelled compatibility probes do not inflate committed_grants.
    {
        std::atomic<uint64_t> limit{ 4 * GiB };
        std::atomic<uint64_t> current{ 2 * GiB };
        std::atomic<uint64_t> available{ 4 * GiB };

        auto reader = [&](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/dense-f9\n"; return true; }
            if (path == "/sys/fs/cgroup/dense-f9/memory.max") { out = std::to_string(limit.load()); return true; }
            if (path == "/sys/fs/cgroup/dense-f9/memory.current") { out = std::to_string(current.load()); return true; }
            if (path == "/sys/fs/cgroup/dense-f9/memory.stat") {
                out = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
                return true;
            }
            if (path == "/proc/meminfo") {
                out = "MemAvailable: " + std::to_string(available.load() / 1024) + " kB\n";
                return true;
            }
            return false;
        };

        auto arbiter = std::make_shared<ssd::host::process_arbiter>(reader);
        auto owner = arbiter->make_client().value;
        auto peer  = arbiter->make_client().value;
        ssd::host::client_config cfg;
        cfg.unified = true;
        cfg.reserve_bytes = 512 * MiB;
        cfg.margin_bytes = 512 * MiB;
        require(bool(owner->configure(cfg)) && bool(peer->configure(cfg)), "F9 configure failed");

        const uint64_t baseline_surplus = peer->measure(0).value.surplus();
        const uint64_t planned = 512 * MiB;
        const uint64_t partial_held = 256 * MiB;

        auto ticket = owner->try_take_free(0, planned, ssd::host::requester::gpu_tier,
            false, ssd::host::allocation_class::tracked);
        require(bool(ticket), "F9 try_take_free failed");

        // Peer sees pending planned debit before hold finishes.
        const uint64_t surplus_pending = peer->measure(0).value.surplus();
        require(surplus_pending + planned <= baseline_surplus,
                "F9 peer must see pending debit while ticket is open");

        // Publish actual partial held bytes BEFORE committing ticket.
        require(bool(owner->set_homes_device_held(partial_held)), "F9 set_homes_device_held failed");
        const uint64_t surplus_overlap = peer->measure(0).value.surplus();
        require(surplus_overlap <= surplus_pending,
                "F9 peer must not see surplus jump while held is published before commit");

        ticket.value.commit();
        const uint64_t surplus_after = peer->measure(0).value.surplus();
        require(surplus_after + partial_held <= baseline_surplus,
                "F9 peer must immediately see actual partial_held bytes after commit (never zero gap)");

        // N1: Cancelled probe ticket must not inflate granted counter.
        const uint64_t grants_before = owner->state().value.granted;
        {
            auto probe = owner->take(64 * MiB, 0);
            require(bool(probe), "N1 probe take should succeed");
            // destructor cancels unmaterialized probe
        }
        require(owner->state().value.granted == grants_before,
                "N1 cancelled probe ticket must not inflate granted counter");

        // F9 (mixed non-SSD + SSD + last detach accounting continuity):
        // Attach non-SSD consumer A (can_publish=false) first, then SSD consumer B (can_publish=true).
        // Verify B becomes publisher, publishes unified hold on partial hold, and keeps peer's
        // arbiter debit active through the actual free on last-publisher detach.
        require(bool(owner->set_homes_device_held(0)), "reset owner homes_device_held");
        const uint64_t clean_surplus = peer->measure(0).value.surplus();
        mock_gpu_state mgpu;
        init_mock_gpu(mgpu, "MOCK_F9_MIXED", /*unified=*/true, /*has_host_buft=*/false);
        host_tensor_fixture mfix(2, 1, 1024, 64);
        llama_dense_homes mhomes;
        for (int il = 0; il < 2; ++il) {
            mhomes.add(il, &mgpu.dev, mfix.tensors[il]);
        }
        mhomes.finish();
        const uint64_t sim_held_debit = 256 * MiB;
        uint64_t id_owner = 0;
        std::atomic<uint64_t> peer_surplus_during_detach{ UINT64_MAX };
        const uint64_t id_plain = mhomes.attach_consumer({
            [&]() {
                // Runs on non-SSD peer A inside B's detach_consumer right BEFORE give_back frees
                // the unified copies: B's debit must STILL be visible to peer on the arbiter!
                peer_surplus_during_detach.store(peer->measure(0).value.surplus(), std::memory_order_release);
            },
            [](uint64_t) {},
            /*can_publish=*/false,
        });
        id_owner = mhomes.attach_consumer({
            []() {},
            [&](uint64_t bytes) {
                const uint64_t pub = (bytes > 0) ? sim_held_debit : 0;
                (void) owner->set_homes_device_held(pub);
            },
            /*can_publish=*/true,
        });
        require(!mhomes.is_publisher(id_plain) && mhomes.is_publisher(id_owner),
                "F9 arbiter: SSD consumer B must be publisher even when non-SSD A attached first");
        {
            llama_dense_homes::scoped_mutate guard(&mhomes, id_owner);
            require(mhomes.hold(mhomes.next_bytes()) > 0, "F9 arbiter: partial unified hold succeeded");
            mhomes.notify_publisher();
        }
        require(peer->measure(0).value.surplus() + sim_held_debit <= clean_surplus,
                "F9 arbiter: peer sees owner's unified debit immediately after partial hold");
        // Detach sole publisher B while non-SSD A stays alive: A's before_mutate must observe
        // B's debit STILL active before give_back frees the unified copies!
        (void) mhomes.detach_consumer(id_owner);
        require(mhomes.held_unified_bytes() == 0,
                "F9 arbiter: detach_consumer freed unified copies before returning");
        require(peer_surplus_during_detach.load() + sim_held_debit <= clean_surplus,
                "F9 arbiter: peer still observed unified debit through last-publisher detach free");
        require(bool(owner->set_homes_device_held(0)), "clear owner debit after copies freed");
        require(mhomes.detach_consumer(id_plain) == 0, "detaching remaining non-SSD A leaves 0");

        owner->close();
        peer->close();
    }
}
#endif

// Consumer coordination unit test (F7 + F9):
// - scoped_use / scoped_mutate mutual exclusion through peer callbacks AND actual buffer mutation
// - barrier-synchronized reader-vs-mutator interleaving (paused after zero-use check)
// - barrier-synchronized callback-vs-detach drain before target destruction
// - writer-writer serialization across scoped_mutate
// - publisher selection restricted to host-backed consumers (mixed non-SSD + SSD) and
//   continuous unified accounting through last-publisher / last-consumer detach
static void test_dense_homes_consumer_coordination() {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, "MOCK_COORD_UMA", /*unified=*/true, /*has_host_buft=*/false);
    host_tensor_fixture fix(2, 1, 256, 64);

    llama_dense_homes homes;
    for (int il = 0; il < 2; ++il) {
        homes.add(il, &gpu.dev, fix.tensors[il]);
    }
    homes.finish();

    // 1. Mixed consumers (F9): non-SSD consumer attaches first (can_publish=false), then SSD
    //    consumer B (can_publish=true). Only B may become publisher.
    std::atomic<int> mut_a{ 0 }, mut_b{ 0 }, pub_a{ 0 }, pub_b{ 0 };
    const uint64_t id_a = homes.attach_consumer({
        [&]() { ++mut_a; },
        [&](uint64_t) { ++pub_a; },
        /*can_publish=*/false,
    });
    require(homes.consumer_count() == 1 && !homes.is_publisher(id_a),
            "non-SSD consumer (can_publish=false) must not become publisher");

    const uint64_t id_b = homes.attach_consumer({
        [&]() { ++mut_b; },
        [&](uint64_t) { ++pub_b; },
        /*can_publish=*/true,
    });
    require(homes.consumer_count() == 2 && !homes.is_publisher(id_a) && homes.is_publisher(id_b) && pub_b.load() == 1,
            "first host-backed consumer B must become publisher and publish immediately");

    // 2. Barrier test (F7 interleaving #1): pause mutator A inside scoped_mutate (both during
    //    peer callback AND before actual homes.hold()), verify reader B calling scoped_use()
    //    blocks until A completes the actual mutation and exits scoped_mutate.
    {
        std::mutex bmtx;
        std::condition_variable bcv;
        bool in_cb = false;
        bool release_cb = false;
        bool allow_hold_finish = false;

        const uint64_t id_c = homes.attach_consumer({
            [&]() {
                std::unique_lock<std::mutex> lk(bmtx);
                in_cb = true;
                bcv.notify_all();
                bcv.wait(lk, [&]() { return release_cb; });
            },
            [](uint64_t) {},
            /*can_publish=*/false,
        });

        std::atomic<bool> hold_done{ false };
        std::thread writer([&]() {
            llama_dense_homes::scoped_mutate guard(&homes, id_a);
            // Still under scoped_mutate: pause again before actual hold() to verify reader
            // cannot sneak in between peer callback and buffer mutation.
            {
                std::unique_lock<std::mutex> lk(bmtx);
                bcv.wait(lk, [&]() { return allow_hold_finish; });
            }
            const size_t h = homes.hold(SIZE_MAX);
            require(h > 0, "writer hold under scoped_mutate must succeed");
            hold_done.store(true, std::memory_order_release);
        });

        // Wait until writer is paused inside peer C's before_mutate callback.
        {
            std::unique_lock<std::mutex> lk(bmtx);
            bcv.wait(lk, [&]() { return in_cb; });
        }

        // Launch a concurrent reader and a concurrent second writer: both must block!
        std::atomic<bool> reader_entered{ false };
        std::atomic<size_t> reader_observed_held{ 0 };
        std::thread reader([&]() {
            llama_dense_homes::scoped_use use(&homes);
            reader_observed_held.store(homes.held_bytes(), std::memory_order_release);
            reader_entered.store(true, std::memory_order_release);
        });

        std::atomic<bool> writer2_entered{ false };
        std::thread writer2([&]() {
            llama_dense_homes::scoped_mutate guard2(&homes, id_b);
            writer2_entered.store(true, std::memory_order_release);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        require(!reader_entered.load(std::memory_order_acquire),
                "F7: reader must block while mutator is in peer callback");
        require(!writer2_entered.load(std::memory_order_acquire),
                "F7: second writer must serialize behind active scoped_mutate");

        // Release peer callback, keeping writer paused BEFORE actual hold(): reader & writer2
        // must STILL stay blocked!
        {
            std::lock_guard<std::mutex> lk(bmtx);
            release_cb = true;
            bcv.notify_all();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        require(!reader_entered.load(std::memory_order_acquire) &&
                !writer2_entered.load(std::memory_order_acquire),
                "F7: reader and writer2 must stay blocked through actual buffer mutation");

        // Let writer complete hold() and exit scoped_mutate.
        {
            std::lock_guard<std::mutex> lk(bmtx);
            allow_hold_finish = true;
            bcv.notify_all();
        }
        writer.join();
        reader.join();
        writer2.join();
        require(hold_done.load() && reader_entered.load() && reader_observed_held.load() > 0 && writer2_entered.load(),
                "F7: reader must observe completed buffer mutation after scoped_mutate exits");

        require(homes.detach_consumer(id_c) == 2, "detaching temporary consumer C leaves A and B");
    }

    // 3. Barrier test (F7 interleaving #2): detach_consumer(D) must wait for an in-flight
    //    before_mutate callback targeting D to finish before returning to D's destructor.
    {
        std::mutex dmtx;
        std::condition_variable dcv;
        bool cb_started = false;
        bool allow_cb_exit = false;
        std::atomic<bool> target_alive{ true };
        std::atomic<bool> saw_alive_at_end{ false };

        const uint64_t id_d = homes.attach_consumer({
            [&]() {
                {
                    std::lock_guard<std::mutex> lk(dmtx);
                    cb_started = true;
                    dcv.notify_all();
                }
                {
                    std::unique_lock<std::mutex> lk(dmtx);
                    dcv.wait(lk, [&]() { return allow_cb_exit; });
                }
                saw_alive_at_end.store(target_alive.load(std::memory_order_acquire), std::memory_order_release);
            },
            [](uint64_t) {},
            /*can_publish=*/false,
        });

        std::thread mutator([&]() {
            llama_dense_homes::scoped_mutate guard(&homes, id_a);
        });

        {
            std::unique_lock<std::mutex> lk(dmtx);
            dcv.wait(lk, [&]() { return cb_started; });
        }

        // Start detaching D while its before_mutate callback is in flight.
        std::atomic<bool> detach_finished{ false };
        std::thread detacher([&]() {
            (void) homes.detach_consumer(id_d);
            target_alive.store(false, std::memory_order_release);
            detach_finished.store(true, std::memory_order_release);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        require(!detach_finished.load(std::memory_order_acquire) && target_alive.load(std::memory_order_acquire),
                "F7: detach_consumer must drain in-flight callback before returning to destroy target");

        {
            std::lock_guard<std::mutex> lk(dmtx);
            allow_cb_exit = true;
            dcv.notify_all();
        }
        mutator.join();
        detacher.join();
        require(detach_finished.load() && saw_alive_at_end.load(),
                "F7: target stayed alive through callback completion and detached cleanly");
    }

    // 4. Last-publisher detach with non-SSD peer remaining (F9):
    //    B is the only host-backed publisher (A has can_publish=false) while unified layers are held.
    //    Detaching B must keep B as publisher while freeing unified layers so unified copies never
    //    outlive the last host-backed publisher's ledger debit.
    require(homes.held_unified_bytes() > 0 && homes.is_publisher(id_b),
            "F9 setup: unified layers held with B as sole publisher");
    const size_t rem_after_b = homes.detach_consumer(id_b);
    require(rem_after_b == 1 && !homes.is_publisher(id_b) && !homes.is_publisher(id_a),
            "F9: detaching sole publisher B leaves non-SSD A without promoting A to publisher");
    require(homes.held_unified_bytes() == 0,
            "F9: detaching last publisher freed unified copies before clearing its ledger debit");

    // 5. Publisher handoff between two host-backed consumers, then last consumer detach frees all.
    std::atomic<int> pub_e{ 0 }, pub_f{ 0 };
    const uint64_t id_e = homes.attach_consumer({ []() {}, [&](uint64_t) { ++pub_e; }, /*can_publish=*/true });
    const uint64_t id_f = homes.attach_consumer({ []() {}, [&](uint64_t) { ++pub_f; }, /*can_publish=*/true });
    require(homes.is_publisher(id_e) && !homes.is_publisher(id_f), "E should be publisher over F");
    require(homes.hold(SIZE_MAX) > 0, "re-hold unified layers for handoff check");
    const int pub_f_before = pub_f.load();
    require(homes.detach_consumer(id_e) == 2 && homes.is_publisher(id_f) && pub_f.load() == pub_f_before + 1,
            "F9: publisher role must hand off to surviving host-backed consumer F and notify immediately");
    require(homes.held_unified_bytes() > 0, "unified copies stay held while surviving publisher F lives");
    require(homes.detach_consumer(id_a) == 1, "detaching non-SSD A leaves F");
    require(homes.detach_consumer(id_f) == 0 && homes.held_bytes() == 0 && !homes.is_publisher(id_f),
            "F9: last detach frees all held copies before caller clears its ledger debit");

    // 6. Barrier test (F9): Publisher handoff serialized against concurrent promotion on real process_arbiter.
    //    Pause A's handoff inside B's on_publish_change callback (with old held total), start B
    //    promoting more layers + publishing + committing, and verify B serializes behind handoff so
    //    A's callback never overwrites B's newer debit in arbiter state().value.all_device_held.
    {
        auto arbiter = std::make_shared<ssd::host::process_arbiter>();
        auto client_a = arbiter->make_client().value;
        auto client_b = arbiter->make_client().value;
        ssd::host::client_config cfg;
        cfg.unified = true;
        cfg.budget_bytes = 4ull << 30;
        require(bool(client_a->configure(cfg)) && bool(client_b->configure(cfg)),
                "F9 barrier: configured arbiter clients A and B");

        std::mutex fmtx;
        std::condition_variable fcv;
        bool pause_next_b_publish = false;
        bool b_pub_paused = false;
        bool allow_b_pub_finish = false;

        const uint64_t cid_a = homes.attach_consumer({
            []() {},
            [&](uint64_t bytes) { (void) client_a->set_homes_device_held(bytes); },
            /*can_publish=*/true,
        });
        const uint64_t cid_b = homes.attach_consumer({
            []() {},
            [&](uint64_t bytes) {
                {
                    std::unique_lock<std::mutex> lk(fmtx);
                    if (pause_next_b_publish) {
                        pause_next_b_publish = false;
                        b_pub_paused = true;
                        fcv.notify_all();
                        fcv.wait(lk, [&]() { return allow_b_pub_finish; });
                    }
                }
                (void) client_b->set_homes_device_held(bytes);
            },
            /*can_publish=*/true,
        });
        require(homes.is_publisher(cid_a), "F9 barrier: A starts as publisher");

        // Hold only 1 of the 2 layers first so B can promote the 2nd layer concurrently with handoff.
        const size_t one_layer = homes.next_bytes();
        require(one_layer > 0, "F9 barrier: expected non-zero first layer size");
        {
            llama_dense_homes::scoped_mutate g(&homes, cid_a);
            require(homes.hold(one_layer) == one_layer, "F9 barrier: held first layer");
            homes.notify_publisher();
        }
        const uint64_t held1 = uint64_t(homes.held_unified_bytes());
        require(held1 == one_layer && client_b->state().value.all_device_held == held1,
                "F9 barrier: peer sees first-layer debit before handoff");

        {
            std::lock_guard<std::mutex> lk(fmtx);
            pause_next_b_publish = true;
        }
        std::thread detacher_a([&]() {
            (void) homes.detach_consumer(cid_a);
            (void) client_a->set_homes_device_held(0);
        });

        // Wait until A's handoff is paused inside B's on_publish_change(held1).
        {
            std::unique_lock<std::mutex> lk(fmtx);
            fcv.wait(lk, [&]() { return b_pub_paused; });
        }

        // Now B attempts to promote the remaining layer, publish, and commit.
        std::atomic<bool> b_promoted{ false };
        std::thread promoter_b([&]() {
            auto tkt = client_b->try_take_free(0, homes.next_bytes(), ssd::host::requester::gpu_tier,
                false, ssd::host::allocation_class::tracked);
            {
                llama_dense_homes::scoped_mutate g(&homes, cid_b);
                const size_t more = homes.hold(SIZE_MAX);
                require(more > 0, "F9 barrier: B promoted second layer");
                homes.notify_publisher();
                if (tkt) { tkt.value.commit(); }
            }
            b_promoted.store(true, std::memory_order_release);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        require(!b_promoted.load(std::memory_order_acquire),
                "F9 barrier: B's promotion must serialize behind A's in-flight publisher handoff");

        // Release A's handoff callback; both threads finish cleanly without overwriting B's debit.
        {
            std::lock_guard<std::mutex> lk(fmtx);
            allow_b_pub_finish = true;
            fcv.notify_all();
        }
        detacher_a.join();
        promoter_b.join();

        const uint64_t held2 = uint64_t(homes.held_unified_bytes());
        const auto st_b = client_b->state();
        require(held2 > held1 && st_b && st_b.value.all_device_held == held2,
                "F9 barrier: arbiter all_device_held must equal final held total after handoff + promotion");

        (void) homes.detach_consumer(cid_b);
        (void) client_b->set_homes_device_held(0);
        require(homes.held_unified_bytes() == 0 && client_b->state().value.all_device_held == 0,
                "F9 barrier: final detach freed unified copies and cleared arbiter debit");
        client_a->close();
        client_b->close();
    }

    // 6b. Barrier test (F9 reverse order): B holds mutating_ and promotes layer 2 while publisher A
    //     enters detach_consumer() and marks itself detaching before B calls notify_publisher() and
    //     commits its tracked host ticket. notify_publisher() MUST hand off publication to live
    //     host-backed peer B and publish held2 BEFORE commit() so third observer C never observes a
    //     stale all_device_held + pending_bytes gap even while B still holds mutating_.
    {
        auto arbiter  = std::make_shared<ssd::host::process_arbiter>();
        auto client_a = arbiter->make_client().value;
        auto client_b = arbiter->make_client().value;
        auto client_c = arbiter->make_client().value;
        ssd::host::client_config cfg;
        cfg.unified = true;
        cfg.budget_bytes = 4ull << 30;
        require(bool(client_a->configure(cfg)) && bool(client_b->configure(cfg)) && bool(client_c->configure(cfg)),
                "F9 reverse: configured arbiter clients A, B, C");

        const uint64_t cid_a = homes.attach_consumer({
            []() {},
            [&](uint64_t bytes) { (void) client_a->set_homes_device_held(bytes); },
            /*can_publish=*/true,
        });
        const uint64_t cid_b = homes.attach_consumer({
            []() {},
            [&](uint64_t bytes) { (void) client_b->set_homes_device_held(bytes); },
            /*can_publish=*/true,
        });
        require(homes.is_publisher(cid_a) && homes.consumer_count() == 2,
                "F9 reverse: A starts as publisher with 2 live consumers");

        const size_t one_layer = homes.next_bytes();
        require(one_layer > 0, "F9 reverse: expected non-zero first layer size");
        {
            llama_dense_homes::scoped_mutate g(&homes, cid_a);
            require(homes.hold(one_layer) == one_layer, "F9 reverse: A held first layer");
            require(homes.notify_publisher(), "F9 reverse: A published first layer");
        }
        const uint64_t held1 = uint64_t(homes.held_unified_bytes());
        require(held1 == one_layer && client_c->state().value.all_device_held == held1,
                "F9 reverse: observer C sees held1 before reverse-order promotion");

        // B acquires mutating_, promotes layer 2 with a tracked ticket, then A starts detaching
        // BEFORE B notifies/commits. Wait deterministically until A is marked detaching.
        std::thread detacher_a;
        uint64_t held2 = 0;
        {
            const size_t next_sz = homes.next_bytes();
            auto tkt = client_b->try_take_free(0, next_sz, ssd::host::requester::gpu_tier,
                false, ssd::host::allocation_class::tracked);
            require(bool(tkt), "F9 reverse: B reserved tracked ticket for layer 2");

            llama_dense_homes::scoped_mutate g(&homes, cid_b);
            const size_t more = homes.hold(SIZE_MAX);
            held2 = uint64_t(homes.held_unified_bytes());
            require(more > 0 && held2 > held1, "F9 reverse: B promoted second layer under mutating_");

            detacher_a = std::thread([&]() {
                (void) homes.detach_consumer(cid_a);
                (void) client_a->set_homes_device_held(0);
            });
            // Deterministically wait until A has marked itself detaching and parked behind B's mutating_.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (homes.consumer_count() != 1) {
                require(std::chrono::steady_clock::now() < deadline,
                        "F9 reverse: timed out waiting for A to mark itself detaching");
                std::this_thread::yield();
            }

            // Now B publishes and commits WHILE still holding mutating_ and while A is detaching!
            require(homes.notify_publisher(),
                    "F9 reverse: notify_publisher must hand off from detaching A to live peer B");
            require(homes.is_publisher(cid_b),
                    "F9 reverse: B must be promoted to active publisher before commit");
            tkt.value.commit();

            // Check observer C IMMEDIATELY after commit() while B STILL holds mutating_!
            const auto st_mid = client_c->state();
            require(bool(st_mid) && st_mid.value.all_device_held >= held2 && st_mid.value.pending_bytes == 0,
                    "F9 reverse: observer C must see all_device_held >= held2 immediately after commit with 0 pending");
        }
        detacher_a.join();

        const auto st_final = client_c->state();
        require(bool(st_final) && st_final.value.all_device_held == held2 && st_final.value.pending_bytes == 0,
                "F9 reverse: after A finishes detaching, all_device_held equals exact held2");

        (void) homes.detach_consumer(cid_b);
        (void) client_b->set_homes_device_held(0);
        require(homes.held_unified_bytes() == 0 && client_c->state().value.all_device_held == 0,
                "F9 reverse: final detach cleared unified copies and arbiter debit");
        client_a->close();
        client_b->close();
        client_c->close();
    }

    // 7. Barrier test (F13): Three-consumer concurrent-attach during plain consumer detach.
    //    Sole publisher A starts freeing unified copies under mutating_ (paused inside give_back's
    //    buffer free AFTER B's before_mutate has already completed, so B.inflight_cbs == 0). Plain
    //    consumer B enters detach_consumer(), sees 0 other live consumers (A is detaching), and
    //    blocks on !mutating_. Attach third consumer C before releasing A's free. When B resumes,
    //    B acquires mutating_, re-checks peers, sees C alive, exits without freeing, and MUST
    //    release mutating_ so C never hangs on scoped_use or scoped_mutate.
    {
        std::mutex xmtx;
        std::condition_variable xcv;
        bool arm_free_pause = false;
        bool a_in_free = false;
        bool allow_a_free_exit = false;

        const uint64_t cid_a = homes.attach_consumer({
            []() {},
            [](uint64_t) {},
            /*can_publish=*/true,
        });
        const uint64_t cid_b = homes.attach_consumer({
            []() {},
            [](uint64_t) {},
            /*can_publish=*/false,
        });
        {
            llama_dense_homes::scoped_mutate g(&homes, cid_a);
            require(homes.hold(SIZE_MAX) > 0, "F13: held unified layers with A as sole publisher");
        }

        gpu.on_free_dev_buffer = [&]() {
            std::unique_lock<std::mutex> lk(xmtx);
            if (arm_free_pause) {
                arm_free_pause = false;
                a_in_free = true;
                xcv.notify_all();
                xcv.wait(lk, [&]() { return allow_a_free_exit; });
            }
        };
        {
            std::lock_guard<std::mutex> lk(xmtx);
            arm_free_pause = true;
        }

        // Start detaching sole publisher A: acquires mutating_, drains B's before_mutate, and
        // pauses inside give_back() freeing unified buffers.
        std::thread detach_a([&]() {
            (void) homes.detach_consumer(cid_a);
        });
        {
            std::unique_lock<std::mutex> lk(xmtx);
            xcv.wait(lk, [&]() { return a_in_free; });
        }

        // Start detaching plain consumer B while A holds mutating_ inside give_back(): B has
        // inflight_cbs == 0, sees other_live == 0 (A is detaching), and parks on wait(!mutating_).
        std::atomic<bool> b_detached{ false };
        std::thread detach_b([&]() {
            (void) homes.detach_consumer(cid_b);
            b_detached.store(true, std::memory_order_release);
        });
        // Deterministically wait until B has marked itself detaching (live count drops 1 -> 0)
        // before attaching C so B cannot enter late and take the fast exit.
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (homes.consumer_count() != 0) {
                require(std::chrono::steady_clock::now() < deadline,
                        "F13: timed out waiting for B to enter detach_consumer");
                std::this_thread::yield();
            }
        }
        require(!b_detached.load(std::memory_order_acquire),
                "F13: plain consumer B must wait behind A's active mutating_");

        // Attach a third consumer C BEFORE releasing A so when B resumes after A finishes, B acquires
        // mutating_, sees C alive (other_live == 1, !was_publisher), and must release mutating_ cleanly!
        const uint64_t cid_c = homes.attach_consumer({
            []() {},
            [](uint64_t) {},
            /*can_publish=*/true,
        });

        {
            std::lock_guard<std::mutex> lk(xmtx);
            allow_a_free_exit = true;
            xcv.notify_all();
        }
        detach_a.join();
        detach_b.join();
        gpu.on_free_dev_buffer = nullptr;
        require(b_detached.load() && homes.consumer_count() == 1,
                "F13: A and B detached cleanly leaving newly attached C");

        // Verify mutating_ was NOT leaked: C can immediately acquire scoped_use and scoped_mutate!
        {
            llama_dense_homes::scoped_use use(&homes);
        }
        {
            llama_dense_homes::scoped_mutate mut(&homes, cid_c);
            require(homes.hold(SIZE_MAX) > 0, "F13: C acquired scoped_mutate and held layers cleanly");
        }
        require(homes.detach_consumer(cid_c) == 0 && homes.held_bytes() == 0,
                "F13: final detach of C freed all held layers cleanly");
    }
}

void test_direct_io_hold_async_uma_and_rollback() {
    namespace fs = std::filesystem;
    const auto unique_tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path tmp_dir = fs::temp_directory_path() / ("inferssd-test-dense-homes-direct-" + unique_tag);
    fs::create_directories(tmp_dir);
    struct tmp_dir_cleanup {
        fs::path dir;
        ~tmp_dir_cleanup() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{ tmp_dir };
    const fs::path backing_path = tmp_dir / "weights.bin";

    // Build a deterministic 4-layer x 2-matrix backing file (each matrix 64 KiB + unaligned
    // header padding to exercise alignment rounding, coalescing, and bit-reversed re-sorting).
    constexpr int kLayers = 4;
    constexpr int kMatsPerLayer = 2;
    constexpr int64_t kNe0 = 128;
    constexpr int64_t kNe1 = 128; // 64 KiB F32 per matrix
    constexpr size_t kMatBytes = size_t(kNe0 * kNe1) * sizeof(float);
    constexpr size_t kHeaderPad = 137; // intentionally non-page-aligned offset
    constexpr size_t kGapBytes  = 512; // small gap (< 64 KiB) to test batch coalescing
    const size_t n_mats = size_t(kLayers * kMatsPerLayer);
    const size_t total_file_bytes = kHeaderPad + n_mats * (kMatBytes + kGapBytes) + 73;

    std::vector<uint8_t> file_bytes(total_file_bytes, 0xA5);
    std::vector<size_t> mat_offs(n_mats);
    std::vector<std::vector<uint8_t>> expected(n_mats, std::vector<uint8_t>(kMatBytes));
    for (size_t i = 0; i < n_mats; ++i) {
        mat_offs[i] = kHeaderPad + i * (kMatBytes + kGapBytes);
        for (size_t b = 0; b < kMatBytes; ++b) {
            const uint8_t v = static_cast<uint8_t>((i * 53 + b * 29 + 11) & 0xff);
            file_bytes[mat_offs[i] + b] = v;
            expected[i][b] = v;
        }
    }
    {
        std::ofstream ofs(backing_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(file_bytes.data()), std::streamsize(file_bytes.size()));
        require(ofs.good(), "direct_hold: failed to write backing file");
    }

    // Scope backing_file + backing_map so all OS file handles/mappings close BEFORE tmp_dir_cleanup
    // removes the directory (required on Windows).
    {
        llama_file backing_file(backing_path.string().c_str(), "rb", /*use_direct_io=*/false);
        llama_mmap backing_map(&backing_file, /*prefetch=*/0);
        const bool direct_supported = [&]() {
            llama_file probe(backing_path.string().c_str(), "rb", /*use_direct_io=*/true);
            return probe.has_direct_io() && probe.supports_concurrent_read();
        }();

        auto make_mapped_tensors = [&](ggml_context *& ctx_out, ggml_backend_buffer_t & host_buf_out, std::vector<ggml_tensor *> & tensors_out) {
            ggml_init_params p{ ggml_tensor_overhead() * (n_mats + 4), nullptr, true };
            ctx_out = ggml_init(p);
            require(ctx_out != nullptr, "direct_hold: ggml_init failed");
            host_buf_out = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64);
            require(host_buf_out != nullptr, "direct_hold: dummy host buf failed");
            tensors_out.clear();
            for (size_t i = 0; i < n_mats; ++i) {
                ggml_tensor * t = ggml_new_tensor_2d(ctx_out, GGML_TYPE_F32, kNe0, kNe1);
                t->buffer = host_buf_out;
                t->data = static_cast<uint8_t *>(backing_map.addr()) + mat_offs[i];
                tensors_out.push_back(t);
            }
        };
        auto verify_all = [&](const std::vector<ggml_tensor *> & tensors, const char * label) {
            for (size_t i = 0; i < n_mats; ++i) {
                std::vector<uint8_t> got(kMatBytes);
                ggml_backend_tensor_get(tensors[i], got.data(), 0, got.size());
                require(got == expected[i], std::string(label) + ": payload mismatch at tensor " + std::to_string(i));
            }
        };

        // Case 1: Discrete GPU with async + pinned host staging + caller-owned upload backend.
        {
            mock_gpu_state gpu;
            init_mock_gpu(gpu, "MOCK_ASYNC_DIRECT", /*unified=*/false, /*has_host_buft=*/true);
            gpu.support_async = true;
            ggml_backend_t caller_backend = mock_dev_init_backend(&gpu.dev, nullptr);

            ggml_context * ctx = nullptr;
            ggml_backend_buffer_t host_buf = nullptr;
            std::vector<ggml_tensor *> tensors;
            make_mapped_tensors(ctx, host_buf, tensors);

            {
                llama_dense_homes homes;
                for (int il = 0; il < kLayers; ++il) {
                    homes.add(il, &gpu.dev, tensors[il * 2]);
                    homes.add(il, &gpu.dev, tensors[il * 2 + 1]);
                }
                homes.add_file(backing_path.string(), backing_map.addr(), backing_map.size());
                homes.finish();

                const size_t one_layer = homes.next_bytes();
                // Hold 2 layers (layers 0 and 2 in bit-reversed order) via direct async upload.
                require(homes.hold(one_layer * 2, caller_backend) == one_layer * 2,
                        "direct_hold[async]: expected 2 layers held");
                require(gpu.live_dev_buffers.load() == 2, "direct_hold[async]: expected 2 live device buffers");
                require(gpu.live_pin_buffers.load() == 0, "direct_hold[async]: temporary staging buffers leaked");
                require(gpu.live_events.load() == 0, "direct_hold[async]: events leaked");
                require(gpu.backend_free_calls.load() == 0, "direct_hold[async]: caller backend must not be freed");
                if (direct_supported) {
                    require(gpu.async_set_calls.load() >= 4 && gpu.event_sync_calls.load() >= 1,
                            "direct_hold[async]: expected async H2D uploads and event syncs");
                }
                verify_all(tensors, "direct_hold[async-first2]");

                // Pin remaining 2 streamed layers via direct read into pinned host RAM, then hold
                // them using the already-pinned async H2D path (zero disk re-reads, old pinned freed after sync).
                require(homes.pin_next() && homes.pin_next(), "direct_hold[async]: pin_next for remaining 2 layers");
                require(gpu.live_pin_buffers.load() == 2, "direct_hold[async]: expected 2 pinned layers");
                verify_all(tensors, "direct_hold[pinned]");

                const int async_before = gpu.async_set_calls.load();
                const int sync_before  = gpu.event_sync_calls.load();
                require(homes.hold(SIZE_MAX, caller_backend) == one_layer * 2,
                        "direct_hold[async-from-pinned]: expected remaining 2 layers held");
                require(gpu.live_pin_buffers.load() == 0, "direct_hold[async-from-pinned]: old pinned buffers leaked");
                require(gpu.live_events.load() == 0, "direct_hold[async-from-pinned]: events leaked");
                require(gpu.async_set_calls.load() >= async_before + 4 && gpu.event_sync_calls.load() > sync_before,
                        "direct_hold[async-from-pinned]: expected async H2D + sync for pinned layers");
                verify_all(tensors, "direct_hold[all4]");
            }

            ggml_backend_free(caller_backend);
            require(gpu.live_dev_buffers.load() == 0 && gpu.live_pin_buffers.load() == 0 && gpu.live_events.load() == 0,
                    "direct_hold[async]: destructor leaked resources");
            ggml_backend_buffer_free(host_buf);
            ggml_free(ctx);
        }

        // Case 2: Host-accessible UMA device buffer receives parallel direct reads straight into device memory.
        {
            mock_gpu_state gpu;
            init_mock_gpu(gpu, "MOCK_UMA_DIRECT", /*unified=*/true, /*has_host_buft=*/false);
            gpu.host_accessible_dev = true;

            ggml_context * ctx = nullptr;
            ggml_backend_buffer_t host_buf = nullptr;
            std::vector<ggml_tensor *> tensors;
            make_mapped_tensors(ctx, host_buf, tensors);

            {
                llama_dense_homes homes;
                for (int il = 0; il < kLayers; ++il) {
                    homes.add(il, &gpu.dev, tensors[il * 2]);
                    homes.add(il, &gpu.dev, tensors[il * 2 + 1]);
                }
                homes.add_file(backing_path.string(), backing_map.addr(), backing_map.size());
                homes.finish();

                const size_t all_bytes = homes.plan_hold(SIZE_MAX);
                require(homes.hold(SIZE_MAX) == all_bytes, "direct_hold[uma]: expected all layers held");
                require(gpu.live_pin_buffers.load() == 0, "direct_hold[uma]: must not allocate pinned staging");
                require(gpu.async_set_calls.load() == 0, "direct_hold[uma]: direct-to-host skips async staging");
                verify_all(tensors, "direct_hold[uma]");
            }

            require(gpu.live_dev_buffers.load() == 0, "direct_hold[uma]: destructor leaked device buffers");
            ggml_backend_buffer_free(host_buf);
            ggml_free(ctx);
        }

        // Case 3: Truncated backing file triggers direct I/O error -> clean rollback with zero leaks and
        // untouched bindings / generation (only when the filesystem supports direct I/O).
        if (direct_supported) {
            const fs::path short_path = tmp_dir / "truncated.bin";
            {
                std::ofstream ofs(short_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char *>(file_bytes.data()), 4096); // shorter than tensor offsets
                require(ofs.good(), "direct_hold[rollback]: failed to write short file");
            }
            mock_gpu_state gpu;
            init_mock_gpu(gpu, "MOCK_ROLLBACK", /*unified=*/false, /*has_host_buft=*/true);
            gpu.support_async = true;

            ggml_context * ctx = nullptr;
            ggml_backend_buffer_t host_buf = nullptr;
            std::vector<ggml_tensor *> tensors;
            make_mapped_tensors(ctx, host_buf, tensors);

            {
                llama_dense_homes homes;
                for (int il = 0; il < kLayers; ++il) {
                    homes.add(il, &gpu.dev, tensors[il * 2]);
                    homes.add(il, &gpu.dev, tensors[il * 2 + 1]);
                }
                // Register the truncated file path against the larger mapping span so direct I/O
                // detects EOF out-of-bounds and rolls back cleanly.
                homes.add_file(short_path.string(), backing_map.addr(), backing_map.size());
                homes.finish();

                require(homes.hold(SIZE_MAX) == 0, "direct_hold[rollback]: truncated file must return 0 held");
                require(homes.held_bytes() == 0 && homes.generation() == 0,
                        "direct_hold[rollback]: state and generation must stay unchanged on I/O error");
                require(gpu.live_dev_buffers.load() == 0 && gpu.live_pin_buffers.load() == 0 && gpu.live_events.load() == 0,
                        "direct_hold[rollback]: leaked buffers or events on rollback");
                for (size_t i = 0; i < n_mats; ++i) {
                    require(tensors[i]->buffer == host_buf &&
                            tensors[i]->data == static_cast<uint8_t *>(backing_map.addr()) + mat_offs[i],
                            "direct_hold[rollback]: tensor binding not restored at " + std::to_string(i));
                }
                require(!homes.pin_next() && homes.pinned_bytes() == 0 && gpu.live_pin_buffers.load() == 0,
                        "direct_hold[rollback]: pin_next must also fail cleanly on truncated file");
            }

            ggml_backend_buffer_free(host_buf);
            ggml_free(ctx);
            fs::remove(short_path);
        }

        // Case 3b: Same-size file replacement must never mix replacement bytes into a live context
        // during pin_next() or hold() re-promotion.
        {
            std::vector<uint8_t> repl_bytes(file_bytes.size());
            for (size_t i = 0; i < file_bytes.size(); ++i) {
                repl_bytes[i] = static_cast<uint8_t>(file_bytes[i] ^ 0x5A);
            }
            const fs::path repl_path = tmp_dir / "replacement_same_size.bin";
            {
                std::ofstream ofs(repl_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char *>(repl_bytes.data()), std::streamsize(repl_bytes.size()));
                require(ofs.good(), "direct_hold[identity]: failed to write same-size replacement file");
            }

            // 3b-1 (all OSes): Pre-registration identity mismatch (same-size distinct file passed
            // alongside backing_file) must be rejected so pin_next() and hold() read original bytes.
            {
                mock_gpu_state gpu;
                init_mock_gpu(gpu, "MOCK_ID_MISMATCH", /*unified=*/false, /*has_host_buft=*/true);
                gpu.support_async = true;
                ggml_backend_t caller_backend = mock_dev_init_backend(&gpu.dev, nullptr);

                ggml_context * ctx = nullptr;
                ggml_backend_buffer_t host_buf = nullptr;
                std::vector<ggml_tensor *> tensors;
                make_mapped_tensors(ctx, host_buf, tensors);
                {
                    llama_dense_homes homes;
                    for (int il = 0; il < kLayers; ++il) {
                        homes.add(il, &gpu.dev, tensors[il * 2]);
                        homes.add(il, &gpu.dev, tensors[il * 2 + 1]);
                    }
                    homes.add_file(repl_path.string(), backing_map.addr(), backing_map.size(), &backing_file);
                    homes.finish();

                    for (int il = 0; il < kLayers; ++il) {
                        require(homes.pin_next(), "direct_hold[id-mismatch]: pin_next failed");
                    }
                    verify_all(tensors, "direct_hold[id-mismatch-pin]");

                    require(homes.unpin(SIZE_MAX) > 0, "direct_hold[id-mismatch]: unpin failed");
                    const size_t all_bytes = homes.plan_hold(SIZE_MAX);
                    require(homes.hold(SIZE_MAX, caller_backend) == all_bytes,
                            "direct_hold[id-mismatch]: hold failed");
                    require(gpu.async_set_calls.load() == 0,
                            "direct_hold[id-mismatch]: mismatched file must not use direct async upload");
                    verify_all(tensors, "direct_hold[id-mismatch-hold]");
                }
                ggml_backend_free(caller_backend);
                ggml_backend_buffer_free(host_buf);
                ggml_free(ctx);
            }

#if !defined(_WIN32)
            // 3b-2 (POSIX): Atomic rename replacement after initialization + eviction -> pin_next()
            // and re-promotion hold() must continue reading original mapped file bytes, never
            // replacement bytes.
            {
                const fs::path live_path = tmp_dir / "live_atomic.bin";
                const fs::path live_new  = tmp_dir / "live_atomic.new";
                {
                    std::ofstream ofs(live_path, std::ios::binary | std::ios::trunc);
                    ofs.write(reinterpret_cast<const char *>(file_bytes.data()), std::streamsize(file_bytes.size()));
                    require(ofs.good(), "direct_hold[atomic-rename]: failed to write live_path");
                }
                {
                    std::ofstream ofs(live_new, std::ios::binary | std::ios::trunc);
                    ofs.write(reinterpret_cast<const char *>(repl_bytes.data()), std::streamsize(repl_bytes.size()));
                    require(ofs.good(), "direct_hold[atomic-rename]: failed to write live_new");
                }

                llama_file live_file(live_path.string().c_str(), "rb", /*use_direct_io=*/false);
                llama_mmap live_map(&live_file, /*prefetch=*/0);

                mock_gpu_state gpu;
                init_mock_gpu(gpu, "MOCK_ATOMIC_RENAME", /*unified=*/false, /*has_host_buft=*/true);
                gpu.support_async = true;
                ggml_backend_t caller_backend = mock_dev_init_backend(&gpu.dev, nullptr);

                ggml_init_params p{ ggml_tensor_overhead() * (n_mats + 4), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                require(ctx != nullptr, "direct_hold[atomic-rename]: ggml_init failed");
                ggml_backend_buffer_t host_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 64);
                require(host_buf != nullptr, "direct_hold[atomic-rename]: host buf failed");
                std::vector<ggml_tensor *> tensors;
                for (size_t i = 0; i < n_mats; ++i) {
                    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kNe0, kNe1);
                    t->buffer = host_buf;
                    t->data = static_cast<uint8_t *>(live_map.addr()) + mat_offs[i];
                    tensors.push_back(t);
                }

                {
                    llama_dense_homes homes;
                    for (int il = 0; il < kLayers; ++il) {
                        homes.add(il, &gpu.dev, tensors[il * 2]);
                        homes.add(il, &gpu.dev, tensors[il * 2 + 1]);
                    }
                    homes.add_file(live_path.string(), live_map.addr(), live_map.size(), &live_file);
                    homes.finish();

                    const size_t one_layer = homes.next_bytes();
                    require(homes.hold(one_layer * 2, caller_backend) == one_layer * 2,
                            "direct_hold[atomic-rename]: initial hold failed");
                    verify_all(tensors, "direct_hold[atomic-rename-init]");

                    // Atomically replace pathname on disk with same-size different bytes, then
                    // evict all held layers (as KV growth does) and test both pin_next and re-hold.
                    fs::rename(live_new, live_path);
                    require(homes.give_back(SIZE_MAX) == one_layer * 2,
                            "direct_hold[atomic-rename]: give_back failed");

                    for (int il = 0; il < kLayers; ++il) {
                        require(homes.pin_next(), "direct_hold[atomic-rename]: pin_next after rename failed");
                    }
                    verify_all(tensors, "direct_hold[atomic-rename-pin]");

                    require(homes.unpin(SIZE_MAX) > 0, "direct_hold[atomic-rename]: unpin after rename failed");
                    const int async_before = gpu.async_set_calls.load();
                    require(homes.hold(SIZE_MAX, caller_backend) == one_layer * kLayers,
                            "direct_hold[atomic-rename]: re-hold after rename failed");
                    if (direct_supported) {
                        require(gpu.async_set_calls.load() > async_before,
                                "direct_hold[atomic-rename]: retained handle should still stream direct from original inode");
                    }
                    verify_all(tensors, "direct_hold[atomic-rename-rehold]");
                }

                // Also verify a fresh add_file() after atomic rename detects the identity mismatch
                // and refuses to read replacement bytes.
                for (size_t i = 0; i < n_mats; ++i) {
                    tensors[i]->buffer = host_buf;
                    tensors[i]->data = static_cast<uint8_t *>(live_map.addr()) + mat_offs[i];
                }
                {
                    llama_dense_homes homes_after;
                    for (int il = 0; il < kLayers; ++il) {
                        homes_after.add(il, &gpu.dev, tensors[il * 2]);
                        homes_after.add(il, &gpu.dev, tensors[il * 2 + 1]);
                    }
                    homes_after.add_file(live_path.string(), live_map.addr(), live_map.size(), &live_file);
                    homes_after.finish();
                    const int async_before = gpu.async_set_calls.load();
                    require(homes_after.pin_next(), "direct_hold[post-rename-add]: pin_next failed");
                    verify_all(tensors, "direct_hold[post-rename-add-pin]");
                    require(homes_after.unpin(SIZE_MAX) > 0, "direct_hold[post-rename-add]: unpin failed");
                    const size_t all_bytes = homes_after.plan_hold(SIZE_MAX);
                    require(homes_after.hold(SIZE_MAX, caller_backend) == all_bytes,
                            "direct_hold[post-rename-add]: hold failed");
                    require(gpu.async_set_calls.load() == async_before,
                            "direct_hold[post-rename-add]: replaced path must fall back to original mapping");
                    verify_all(tensors, "direct_hold[post-rename-add-hold]");
                }

                ggml_backend_free(caller_backend);
                ggml_backend_buffer_free(host_buf);
                ggml_free(ctx);
            }
#endif
        }

        // Case 4: Shared direct transfer progress reporting and cancellation (both host-read and
        // device-upload paths) leave zero leaked resources or unrecorded event synchronizations.
        if (direct_supported) {
            std::vector<std::unique_ptr<llama_file>> direct_files;
            direct_files.push_back(std::make_unique<llama_file>(backing_path.string().c_str(), "rb", /*use_direct_io=*/true));
            const size_t align = direct_files[0]->read_alignment();

            // 4a: Host read progress reaches exact total_bytes, and cancellation stops cleanly.
            {
                std::vector<uint8_t> dst_full(n_mats * kMatBytes, 0);
                std::vector<llama_direct_host_span> spans;
                for (size_t i = 0; i < n_mats; ++i) {
                    spans.push_back({ 0, mat_offs[i], dst_full.data() + i * kMatBytes, kMatBytes });
                }
                size_t done = 0;
                int ticks = 0;
                float last_frac = 0.0f;
                auto on_prog = [](float frac, void * ud) -> bool {
                    auto * st = static_cast<std::pair<int *, float *> *>(ud);
                    ++(*st->first);
                    *st->second = frac;
                    return true;
                };
                std::pair<int *, float *> ud{ &ticks, &last_frac };
                const llama_direct_progress prog{ on_prog, &ud, &done, n_mats * kMatBytes };
                require(llama_direct_read_to_host(direct_files, spans, align, "test_direct_prog_host", &prog),
                        "direct_transfer[prog-host]: expected completion");
                require(done == n_mats * kMatBytes && ticks >= 1 && last_frac >= 0.999f,
                        "direct_transfer[prog-host]: expected full progress accounting");
                for (size_t i = 0; i < n_mats; ++i) {
                    require(std::memcmp(dst_full.data() + i * kMatBytes, expected[i].data(), kMatBytes) == 0,
                            "direct_transfer[prog-host]: payload mismatch at " + std::to_string(i));
                }

                size_t cancel_done = 0;
                auto on_cancel = [](float, void *) -> bool { return false; };
                const llama_direct_progress cancel_prog{ on_cancel, nullptr, &cancel_done, n_mats * kMatBytes };
                require(!llama_direct_read_to_host(direct_files, spans, align, "test_direct_cancel_host", &cancel_prog),
                        "direct_transfer[cancel-host]: expected cancellation to return false");
            }

            // 4b: Device upload progress reaches exact total_bytes and cancellation drains cleanly.
            {
                mock_gpu_state gpu;
                init_mock_gpu(gpu, "MOCK_DIRECT_PROG", /*unified=*/false, /*has_host_buft=*/true);
                gpu.support_async = true;

                ggml_context * ctx = nullptr;
                ggml_backend_buffer_t host_buf = nullptr;
                std::vector<ggml_tensor *> tensors;
                make_mapped_tensors(ctx, host_buf, tensors);
                ggml_backend_buffer_t dev_buf = ggml_backend_buft_alloc_buffer(&gpu.dev_buft, n_mats * kMatBytes);
                require(dev_buf != nullptr, "direct_transfer[prog-dev]: failed to alloc mock dev buf");
                uint8_t * dev_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(dev_buf));
                std::vector<llama_direct_device_span> dev_spans;
                for (size_t i = 0; i < n_mats; ++i) {
                    tensors[i]->buffer = dev_buf;
                    tensors[i]->data = dev_base + i * kMatBytes;
                    dev_spans.push_back({ 0, mat_offs[i], tensors[i], 0, kMatBytes });
                }

                const size_t usable = llama_direct_upload_slot_usable_bytes(kMatBytes, align);
                {
                    llama_direct_upload_ring ring;
                    require(ring.init(&gpu.dev, 4, 2, usable + align, nullptr, "test_direct_prog_dev"),
                            "direct_transfer[prog-dev]: ring.init failed");
                    size_t done = 0;
                    int ticks = 0;
                    auto on_prog = [](float, void * ud) -> bool {
                        ++(*static_cast<int *>(ud));
                        return true;
                    };
                    const llama_direct_progress prog{ on_prog, &ticks, &done, n_mats * kMatBytes };
                    require(llama_direct_upload_to_device(ring, direct_files, dev_spans, align, usable,
                                "test_direct_prog_dev", &prog),
                            "direct_transfer[prog-dev]: expected completion");
                    require(done == n_mats * kMatBytes && ticks >= 1,
                            "direct_transfer[prog-dev]: expected full progress accounting");
                    verify_all(tensors, "direct_transfer[prog-dev]");

                    size_t cancel_done = 0;
                    int cancel_ticks = 0;
                    auto on_cancel = [](float, void * ud) -> bool {
                        // Allow initial 0% tick so workers start, cancel on first batch completion.
                        return (++(*static_cast<int *>(ud))) == 1;
                    };
                    const llama_direct_progress cancel_prog{ on_cancel, &cancel_ticks, &cancel_done, n_mats * kMatBytes };
                    require(!llama_direct_upload_to_device(ring, direct_files, dev_spans, align, usable,
                                "test_direct_cancel_dev", &cancel_prog),
                            "direct_transfer[cancel-dev]: expected cancellation to return false");
                }
                require(gpu.live_pin_buffers.load() == 0 && gpu.live_events.load() == 0 &&
                        gpu.backend_free_calls.load() == 1,
                        "direct_transfer[prog-dev]: ring destructor leaked staging/events or owned backend");
                ggml_backend_buffer_free(dev_buf);
                ggml_backend_buffer_free(host_buf);
                ggml_free(ctx);
            }

            // 4c: Aligned direct upload worker must not eagerly allocate slot_usable_bytes bounce scratch.
            // Supplying an unallocatably large virtual slot_usable_bytes (16 TiB) with real aligned staging
            // slots fails immediately if upload_worker reverts to eager aligned_scratch(align, slot_usable_bytes),
            // and passes with zero llama_direct_scratch allocations on the zero-copy fast path.
            {
                const size_t span_bytes = std::max<size_t>(align, 4096) * 8; // 32 KiB, block-aligned
                const size_t second_off = span_bytes + 128 * 1024;           // > LLAMA_DIRECT_COALESCE_MAX_GAP
                const size_t aligned_file_size = second_off + span_bytes;
                const fs::path aligned_path = tmp_dir / "aligned-upload.bin";
                std::vector<uint8_t> aligned_bytes(aligned_file_size);
                for (size_t i = 0; i < aligned_file_size; ++i) {
                    aligned_bytes[i] = static_cast<uint8_t>((i * 73 + (i >> 8) * 19 + 7) & 0xff);
                }
                {
                    std::ofstream ofs(aligned_path, std::ios::binary | std::ios::trunc);
                    ofs.write(reinterpret_cast<const char *>(aligned_bytes.data()),
                              static_cast<std::streamsize>(aligned_bytes.size()));
                    require(ofs.good(), "direct_transfer[lazy-upload]: failed to write aligned backing file");
                }
                std::vector<std::unique_ptr<llama_file>> aligned_files;
                aligned_files.push_back(std::make_unique<llama_file>(
                    aligned_path.string().c_str(), "rb", /*use_direct_io=*/true));
                const size_t a = aligned_files[0]->read_alignment();

                mock_gpu_state gpu;
                init_mock_gpu(gpu, "MOCK_DIRECT_LAZY", /*unified=*/false, /*has_host_buft=*/true);
                gpu.support_async = true;

                ggml_init_params p{ ggml_tensor_overhead() * 8, nullptr, true };
                ggml_context * ctx = ggml_init(p);
                require(ctx != nullptr, "direct_transfer[lazy-upload]: ggml_init failed");
                ggml_backend_buffer_t dev_buf = ggml_backend_buft_alloc_buffer(&gpu.dev_buft, 2 * span_bytes);
                require(dev_buf != nullptr, "direct_transfer[lazy-upload]: dev_buf alloc failed");
                uint8_t * dev_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(dev_buf));
                ggml_tensor * t0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(span_bytes / sizeof(float)));
                ggml_tensor * t1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(span_bytes / sizeof(float)));
                t0->buffer = dev_buf;
                t0->data   = dev_base;
                t1->buffer = dev_buf;
                t1->data   = dev_base + span_bytes;

                std::vector<llama_direct_device_span> aligned_spans = {
                    { 0, 0,          t0, 0, span_bytes },
                    { 0, second_off, t1, 0, span_bytes },
                };

                const size_t real_usable = llama_direct_upload_slot_usable_bytes(span_bytes, a);
                const size_t huge_usable = (size_t(1) << 44) & ~(a - 1); // 16 TiB, unallocatable eagerly
                {
                    llama_direct_upload_ring ring;
                    require(ring.init(&gpu.dev, 4, 2, real_usable + a, nullptr, "test_direct_lazy"),
                            "direct_transfer[lazy-upload]: ring.init failed");
                    const size_t saved_slot_alloc = ring.slot_alloc_bytes;
                    ring.slot_alloc_bytes = huge_usable + a;

                    const uint64_t allocs_before = llama_direct_scratch::allocation_count();
                    const bool ok = llama_direct_upload_to_device(
                        ring, aligned_files, aligned_spans, a, huge_usable, "test_direct_lazy");
                    const uint64_t allocs_after = llama_direct_scratch::allocation_count();
                    ring.slot_alloc_bytes = saved_slot_alloc;

                    require(ok, "direct_transfer[lazy-upload]: aligned direct upload failed");
                    require(allocs_after == allocs_before,
                            "direct_transfer[lazy-upload]: aligned direct upload allocated bounce scratch");
                }

                std::vector<uint8_t> got0(span_bytes), got1(span_bytes);
                ggml_backend_tensor_get(t0, got0.data(), 0, span_bytes);
                ggml_backend_tensor_get(t1, got1.data(), 0, span_bytes);
                require(std::memcmp(got0.data(), aligned_bytes.data(), span_bytes) == 0,
                        "direct_transfer[lazy-upload]: tensor 0 payload mismatch");
                require(std::memcmp(got1.data(), aligned_bytes.data() + second_off, span_bytes) == 0,
                        "direct_transfer[lazy-upload]: tensor 1 payload mismatch");

                ggml_backend_buffer_free(dev_buf);
                ggml_free(ctx);
            }
        }
    }
}

} // namespace

int main() {
    try {
        test_discrete_hold_pin_unpin_and_destructor();
        test_unified_gpu_no_pin_and_unified_evict();
        test_dense_homes_consumer_coordination();
        test_direct_io_hold_async_uma_and_rollback();
#if defined(__linux__)
        test_arbiter_reclaims_pinned_and_uma_dense_homes();
#endif
        std::printf("SSD_DENSE_HOMES_OK\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "SSD_DENSE_HOMES_FAILED: %s\n", e.what());
        return 1;
    }
}
