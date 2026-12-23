// Unit tests for llama_dense_homes and its host-arbiter integration:
// bit-reversed holding order, plan_hold parity, pinned-host copy pin/unpin lifecycle
// (reverse order, zero thrashing with try_take_free, arbiter reclaim_cache callback),
// unified-memory behavior (no duplicate pinned copies, held_unified_bytes, unified_only
// give_back via arbiter homes_reclaimer), generation tracking, and destructor restoration.
#include "ssd/dense-homes.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

struct mock_buf_ctx {
    std::vector<uint8_t> storage;
    std::atomic<int> * live_buffers = nullptr;
};

struct mock_gpu_state {
    const char * name = "MOCK_GPU";
    bool unified = false;
    bool has_host_buft = true;
    int fail_after_allocs = -1;
    int alloc_count = 0;
    std::atomic<int> live_dev_buffers{0};
    std::atomic<int> live_pin_buffers{0};
    ggml_backend_reg reg{};
    ggml_backend_device dev{};
    ggml_backend_buffer_type dev_buft{};
    ggml_backend_buffer_type pin_buft{};
};

static bool mock_shares_host_memory(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st && st->unified;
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
    return &static_cast<mock_gpu_state *>(dev->context)->dev_buft;
}
static ggml_backend_buffer_type_t mock_dev_get_host_buft(ggml_backend_dev_t dev) {
    auto * st = static_cast<mock_gpu_state *>(dev->context);
    return st->has_host_buft ? &st->pin_buft : nullptr;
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
    st.dev.iface.get_buffer_type = mock_dev_get_buft;
    st.dev.iface.get_host_buffer_type = mock_dev_get_host_buft;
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
        act.reclaim_cache = [&](uint64_t bytes) {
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

        owner->close();
        peer->close();
    }
}
#endif

// Consumer coordination unit test (F7 + F6): refcounted lifetimes, publisher handoff, peer
// before_mutate invalidation, and begin_use/end_use mutual exclusion with prepare_mutate.
static void test_dense_homes_consumer_coordination() {
    mock_gpu_state gpu;
    init_mock_gpu(gpu, "MOCK_COORD_UMA", /*unified=*/true, /*has_host_buft=*/false);
    host_tensor_fixture fix(2, 1, 256, 64);

    llama_dense_homes homes;
    for (int il = 0; il < 2; ++il) {
        homes.add(il, &gpu.dev, fix.tensors[il]);
    }
    homes.finish();

    int mut_a = 0, mut_b = 0;
    int pub_a = 0, pub_b = 0;
    const uint64_t id_a = homes.attach_consumer({ [&]() { ++mut_a; }, [&]() { ++pub_a; } });
    const uint64_t id_b = homes.attach_consumer({ [&]() { ++mut_b; }, [&]() { ++pub_b; } });
    require(homes.consumer_count() == 2, "expected 2 attached consumers");
    require(homes.is_publisher(id_a) && !homes.is_publisher(id_b), "first consumer should be publisher");

    // prepare_mutate(A) notifies only peer B, not caller A.
    homes.prepare_mutate(id_a);
    require(mut_a == 0 && mut_b == 1, "prepare_mutate should notify peer B only");

    // prepare_mutate waits until in-flight begin_use() completes.
    homes.begin_use();
    std::atomic<bool> mutate_done{ false };
    std::thread waiter([&]() {
        homes.prepare_mutate(id_b);
        mutate_done.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    require(!mutate_done.load(), "prepare_mutate must wait while begin_use is active");
    homes.end_use();
    waiter.join();
    require(mutate_done.load() && mut_a == 1, "prepare_mutate should complete and notify peer A after end_use");

    // Detaching publisher A hands off publisher status to B and returns remaining == 1.
    const size_t rem_after_a = homes.detach_consumer(id_a);
    require(rem_after_a == 1, "expected 1 remaining consumer after detaching A");
    require(!homes.is_publisher(id_a) && homes.is_publisher(id_b) && pub_b == 1,
            "publisher role must hand off to surviving consumer B");

    // Detaching last consumer B returns remaining == 0.
    const size_t rem_after_b = homes.detach_consumer(id_b);
    require(rem_after_b == 0 && !homes.is_publisher(id_b), "expected 0 remaining consumers after detaching B");
}

} // namespace

int main() {
    try {
        test_discrete_hold_pin_unpin_and_destructor();
        test_unified_gpu_no_pin_and_unified_evict();
        test_dense_homes_consumer_coordination();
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
