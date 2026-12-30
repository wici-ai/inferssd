#undef NDEBUG
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/host/arbiter.h"
#if !defined(__linux__)
#include "ggml-ssd/host/ledger-native.h"
#endif
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/stream/transport-core.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <system_error>
#include <vector>

static thread_local bool fail_next_allocation = false;
void * operator new(std::size_t size) {
    if (fail_next_allocation) {
        fail_next_allocation = false;
        throw std::bad_alloc();
    }
    if (void * ptr = std::malloc(size ? size : 1)) { return ptr; }
    throw std::bad_alloc();
}
void operator delete(void * ptr) noexcept { std::free(ptr); }
void operator delete(void * ptr, std::size_t) noexcept { std::free(ptr); }

static void test_transport_owner_allocation_failure() {
    ssd::runtime_services services{};
    ssd::gpu::stream_transport_ops ops{};
    int destroyed = 0;
    ops.destroy_backend = [](void * ctx) noexcept { ++*static_cast<int *>(ctx); };
    // The caller has handed over its backend even if the owner cannot be allocated.
    fail_next_allocation = true;
    void * handle = ssd::gpu::stream_transport_create(&services, &ops, &destroyed, nullptr, 0);
    assert(!handle && !fail_next_allocation && destroyed == 1);
}

static void test_transport_stage_nonreclaiming_admission() {
    constexpr uint64_t MiB = 1ull << 20;
    ssd::host::client_config cfg{};
    cfg.unified = true; // A reclaiming admission would reach the tier and homes callbacks as well.
#if defined(__linux__)
    const uint64_t limit = cfg.reserve_bytes + 64 * MiB;
    auto owner = std::make_shared<ssd::host::process_arbiter>(
        [limit](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/test\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.max") { out = std::to_string(limit) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.current") { out = "0\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
            if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
            if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
            if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
            if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
            return false;
        });
#else
    auto owner = std::make_shared<ssd::host::process_arbiter>();
    // A Windows job limit can bind before the configured budget, so its surplus
    // cannot tell us how much memory this process uses. Match the client's empty GPU set.
    uint64_t used = 0;
    assert(ssd::host::native::process_use(used, {}));
    cfg.budget_bytes = used + cfg.reserve_bytes + 64 * MiB;
    cfg.machine_room_bytes = cfg.budget_bytes;
#endif
    auto made = owner->make_client();
    assert(bool(made));
    auto & client = *made.value;
    assert(bool(client.configure(cfg)));

    struct fake_backend {
        int stage_attempts = 0;
    } backend;

    ssd::gpu::stream_transport_ops ops{};
    ops.stage_unpinned_host = true;
    ops.plan_begin = [](void *, const ssd::gpu::stream_item *, size_t, void *, uint64_t *) noexcept { return true; };
    ops.plan_drop = [](void *) noexcept { return true; };
    ops.is_pinned_host = [](void *, const void *, size_t) noexcept { return false; };
    ops.stage_alloc = [](void * p, ssd::host::context_client * host,
                         size_t n_slots, size_t slot_bytes, size_t align, void **) noexcept {
        ++static_cast<fake_backend *>(p)->stage_attempts;
        const size_t bytes = slot_bytes * n_slots + align;
        auto ticket = ssd::gpu::stream_transport_admit_stage(host, bytes);
        return bool(ticket);
    };
    ops.stage_free = [](void *) noexcept { return true; };

    ssd::runtime_services services{};
    services.host = &client;
    void * handle = ssd::gpu::stream_transport_create(&services, &ops, &backend, nullptr, 0);
    assert(handle != nullptr);

    // Register reclaimers mirroring llama_context (whose reclaim_cache calls
    // unpin_dense_layers -> release_ring -> stream_plan and would deadlock on
    // transport_owner::mutex if invoked synchronously). Returning false lets a
    // regression fail immediately on reclaim_calls == 0 instead of hanging.
    int reclaim_calls = 0;
    ssd::host::actions reclaimer{};
    reclaimer.reclaim_tier = [&](uint64_t, uint64_t) -> bool {
        ++reclaim_calls;
        return false;
    };
    reclaimer.reclaim_cache = [&](uint64_t, uint64_t) -> bool {
        ++reclaim_calls;
        return false;
    };
    assert(bool(client.set_reclaimer(reclaimer)));
    assert(bool(client.set_homes_reclaimer([&](uint64_t) -> bool {
        ++reclaim_calls;
        return false;
    })));

    char host_buf[64]{};
    char dev_buf[64]{};
    const ssd::gpu::stream_item item = { "w0", host_buf, sizeof(host_buf), dev_buf, 0, nullptr, 0 };
    assert(!ssd::gpu::stream_transport_plan(handle, &item, 1, 256, 256, &backend));
    assert(backend.stage_attempts == 1);
    assert(reclaim_calls == 0);

    // Confirm the same helper admits when free room fits (no reclaimer invoked).
    auto ok_ticket = ssd::gpu::stream_transport_admit_stage(&client, 16 * MiB);
    assert(bool(ok_ticket));
    ok_ticket.commit();
    assert(reclaim_calls == 0);

    client.clear_homes_reclaimer();
    client.clear_reclaimer();
    ssd::gpu::stream_transport_destroy(handle);
}

static void test_transport_mixed_size_wrap_wait_dependency() {
    // Reproduces mixed-size ring wraparound with out-of-order release:
    //   A (8.5 units) @ 0, B (8.5) @ 8.5, C (17) @ 17, D (17) @ 34, E (17) @ 51, F (17) @ 68
    // in a 68-unit ring (pass_bytes = 136). Reading A B C D A E F records releases B=2, C=3, D=4, A=5.
    // F wraps over both A and B and MUST wait on A (item 0, token 5), not B (item 1, token 2).
    // Also checks Pass 1 A -> waits on F (item 5, token 7), Pass 1 C -> waits on Pass 0 C (item 2, token 3),
    // and short reuse A, B, A without wraparound on both inline and worker-staged paths.
    auto owner = std::make_shared<ssd::host::process_arbiter>();
    auto made = owner->make_client();
    assert(bool(made));

    for (bool staged_worker : { false, true }) {
        struct mock_copy {
            size_t item = 0;
            int64_t wait_item = -1;
            uint64_t wait_token = 0;
        };
        struct mock_backend {
            std::mutex mtx;
            uint64_t rel_token = 0;
            uint64_t ready_token = 0;
            std::vector<mock_copy> copies;
            std::vector<std::vector<char>> stage_slots;
        } b2;

        ssd::gpu::stream_transport_ops ops{};
        ops.stage_unpinned_host = staged_worker;
        ops.plan_begin = [](void * p, const ssd::gpu::stream_item *, size_t, void *, uint64_t * out_barrier) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            b.rel_token = 1;
            b.ready_token = 0;
            b.copies.clear();
            if (out_barrier) { *out_barrier = 1; }
            return true;
        };
        ops.plan_drop = [](void *) noexcept { return true; };
        ops.is_pinned_host = [](void *, const void *, size_t) noexcept { return false; };
        ops.stage_alloc = [](void * p, ssd::host::context_client *,
                             size_t n_slots, size_t, size_t, void ** out_ptrs) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            b.stage_slots.assign(n_slots, std::vector<char>(32768, 0));
            for (size_t i = 0; i < n_slots; ++i) {
                out_ptrs[i] = b.stage_slots[i].data();
            }
            return true;
        };
        ops.stage_free = [](void * p) noexcept {
            static_cast<mock_backend *>(p)->stage_slots.clear();
            return true;
        };
        ops.wait_stage_slot = [](void *, size_t, uint64_t) noexcept { return true; };
        ops.copy_host_async = [](void * p, size_t item_index, const ssd::gpu::stream_item &,
                                 int64_t wait_item, uint64_t wait_token, uint64_t * out_ready) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            b.copies.push_back({ item_index, wait_item, wait_token });
            if (out_ready) { *out_ready = ++b.ready_token; }
            return true;
        };
        ops.copy_stage_chunk = [](void * p, size_t item_index, const ssd::gpu::stream_item &,
                                  size_t, size_t, size_t, size_t, bool first_chunk,
                                  int64_t wait_item, uint64_t wait_token,
                                  uint64_t * in_out_ready, uint64_t * out_slot) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            if (first_chunk) {
                b.copies.push_back({ item_index, wait_item, wait_token });
            }
            const uint64_t tok = ++b.ready_token;
            if (in_out_ready) { *in_out_ready = tok; }
            if (out_slot) { *out_slot = tok; }
            return true;
        };
        ops.wait_ready = [](void *, size_t, uint64_t, void *) noexcept { return true; };
        ops.record_release = [](void * p, size_t, void *, uint64_t * out_rel) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            if (out_rel) { *out_rel = ++b.rel_token; }
            return true;
        };

        ssd::runtime_services services{};
        services.host = made.value.get();
        void * handle = ssd::gpu::stream_transport_create(&services, &ops, &b2, nullptr, 0);
        assert(handle != nullptr);

        std::vector<char> host_mem(17000, 1);
        std::vector<char> dev_mem(68000, 0);
        const ssd::gpu::stream_item items[6] = {
            { "A", host_mem.data(),  8500, dev_mem.data() +     0,     0, dev_mem.data(),     0 },
            { "B", host_mem.data(),  8500, dev_mem.data() +  8500,  8500, dev_mem.data(),  8500 },
            { "C", host_mem.data(), 17000, dev_mem.data() + 17000, 17000, dev_mem.data(), 17000 },
            { "D", host_mem.data(), 17000, dev_mem.data() + 34000, 34000, dev_mem.data(), 34000 },
            { "E", host_mem.data(), 17000, dev_mem.data() + 51000, 51000, dev_mem.data(), 51000 },
            { "F", host_mem.data(), 17000, dev_mem.data() +     0, 68000, dev_mem.data(),     0 },
        };
        assert(ssd::gpu::stream_transport_plan(handle, items, 6, 68000, 136000, &b2));

        bool ahead = false;
        // Pass 0: A B C D A E F -> releases B=2, C=3, D=4, A=5, E=6, F=7.
        assert(ssd::gpu::stream_transport_use(handle, 0, &b2, &ahead));
        assert(ssd::gpu::stream_transport_use(handle, 1, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 1, &b2)); // B=2
        assert(ssd::gpu::stream_transport_use(handle, 2, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 2, &b2)); // C=3
        assert(ssd::gpu::stream_transport_use(handle, 3, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 3, &b2)); // D=4
        assert(ssd::gpu::stream_transport_release(handle, 0, &b2)); // A=5 (late reuse!)
        assert(ssd::gpu::stream_transport_use(handle, 4, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 4, &b2)); // E=6
        assert(ssd::gpu::stream_transport_use(handle, 5, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 5, &b2)); // F=7

        // Pass 1: verify A waits on Pass 0 F (item 5, token 7) and C waits on Pass 0 C (item 2, token 3)
        // despite the virtual gap between F@68000..85000 and Pass 1 A@136000.
        assert(ssd::gpu::stream_transport_use(handle, 0, &b2, &ahead));
        assert(ssd::gpu::stream_transport_use(handle, 1, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 1, &b2));
        assert(ssd::gpu::stream_transport_use(handle, 2, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 2, &b2));
        assert(ssd::gpu::stream_transport_release(handle, 0, &b2));

        {
            std::lock_guard<std::mutex> lock(b2.mtx);
            assert(b2.copies.size() >= 9);
            // Pass 0 F (copies[5]) wraps over A (token 5) and B (token 2): must wait on A (item 0, token 5).
            assert(b2.copies[5].item == 5);
            assert(b2.copies[5].wait_item == 0);
            assert(b2.copies[5].wait_token == 5);
            // Pass 1 A (copies[6]) overlaps Pass 0 F (item 5, token 7).
            assert(b2.copies[6].item == 0);
            assert(b2.copies[6].wait_item == 5);
            assert(b2.copies[6].wait_token == 7);
            // Pass 1 C (copies[8]) overlaps Pass 0 C (item 2, token 3) across the pass-end virtual gap.
            assert(b2.copies[8].item == 2);
            assert(b2.copies[8].wait_item == 2);
            assert(b2.copies[8].wait_token == 3);
        }

        // Short reuse without wraparound (A, B, A in 17000-unit ring): Pass 0 needs no wait, Pass 1 A waits on A=3.
        const ssd::gpu::stream_item short_items[2] = {
            { "A", host_mem.data(), 8500, dev_mem.data() +    0,    0, dev_mem.data(),    0 },
            { "B", host_mem.data(), 8500, dev_mem.data() + 8500, 8500, dev_mem.data(), 8500 },
        };
        assert(ssd::gpu::stream_transport_plan(handle, short_items, 2, 17000, 17000, &b2));
        assert(ssd::gpu::stream_transport_use(handle, 0, &b2, &ahead));
        assert(ssd::gpu::stream_transport_use(handle, 1, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 1, &b2)); // B=2
        assert(ssd::gpu::stream_transport_release(handle, 0, &b2)); // A=3
        assert(ssd::gpu::stream_transport_use(handle, 0, &b2, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, 0, &b2));
        {
            std::lock_guard<std::mutex> lock(b2.mtx);
            assert(b2.copies.size() >= 3);
            assert(b2.copies[0].wait_item == -1 && b2.copies[0].wait_token == 1);
            assert(b2.copies[1].wait_item == -1 && b2.copies[1].wait_token == 1);
            assert(b2.copies[2].item == 0 && b2.copies[2].wait_item == 0 && b2.copies[2].wait_token == 3);
        }

        ssd::gpu::stream_transport_destroy(handle);
    }
}

static void test_transport_padded_device_range_mixed_worker_inline() {
    // Reproduces mixed worker/inline next-pass padding hazard:
    //   A (worker-managed, offset 0, payload 9792, device 9792)
    //   B (inline pinned, offset 9792, payload 17408, device 17408)
    //   C (inline pinned, offset 27200, payload 17408, device 17408)
    //   D (inline pinned, offset 44608, payload 17408, device 17408)
    //   E (inline pinned, offset 0 after wrap in 69632-byte ring, payload 9792, device 10064 = +272 pad)
    // E's compute-side padding clear touches [9792, 10064), overlapping B's start.
    // On E's release, stream_ahead skips worker-managed Pass 1 A and submits Pass 1 B inline:
    // Pass 1 B MUST wait on E (item 4, token 6), NOT old B (item 1, token 3), while host copies
    // remain strictly limited to payload bytes (9792 for E, 17408 for B).
    auto owner = std::make_shared<ssd::host::process_arbiter>();
    auto made = owner->make_client();
    assert(bool(made));

    struct copy_rec {
        size_t item = 0;
        size_t bytes = 0;
        int64_t wait_item = -1;
        uint64_t wait_token = 0;
        bool staged = false;
    };
    struct mock_backend {
        std::mutex mtx;
        uint64_t rel_token = 0;
        uint64_t ready_token = 0;
        const void * worker_host = nullptr;
        std::vector<copy_rec> copies;
        std::vector<std::vector<char>> stage_slots;
    } b;

    std::vector<char> host_a(9792, 1);
    std::vector<char> host_pin(17408, 2);
    std::vector<char> dev_mem(69632, 0);
    b.worker_host = host_a.data();

    ssd::gpu::stream_transport_ops ops{};
    ops.stage_unpinned_host = true;
    ops.plan_begin = [](void * p, const ssd::gpu::stream_item *, size_t, void *, uint64_t * out_barrier) noexcept {
        auto & st = *static_cast<mock_backend *>(p);
        std::lock_guard<std::mutex> lock(st.mtx);
        st.rel_token = 1;
        st.ready_token = 0;
        st.copies.clear();
        if (out_barrier) { *out_barrier = 1; }
        return true;
    };
    ops.plan_drop = [](void *) noexcept { return true; };
    ops.is_pinned_host = [](void * p, const void * host, size_t) noexcept {
        return host != static_cast<mock_backend *>(p)->worker_host;
    };
    ops.stage_alloc = [](void * p, ssd::host::context_client *,
                         size_t n_slots, size_t, size_t, void ** out_ptrs) noexcept {
        auto & st = *static_cast<mock_backend *>(p);
        st.stage_slots.assign(n_slots, std::vector<char>(32768, 0));
        for (size_t i = 0; i < n_slots; ++i) {
            out_ptrs[i] = st.stage_slots[i].data();
        }
        return true;
    };
    ops.stage_free = [](void * p) noexcept {
        static_cast<mock_backend *>(p)->stage_slots.clear();
        return true;
    };
    ops.wait_stage_slot = [](void *, size_t, uint64_t) noexcept { return true; };
    ops.copy_host_async = [](void * p, size_t item_index, const ssd::gpu::stream_item & item,
                             int64_t wait_item, uint64_t wait_token, uint64_t * out_ready) noexcept {
        auto & st = *static_cast<mock_backend *>(p);
        std::lock_guard<std::mutex> lock(st.mtx);
        st.copies.push_back({ item_index, item.bytes, wait_item, wait_token, false });
        if (out_ready) { *out_ready = ++st.ready_token; }
        return true;
    };
    ops.copy_stage_chunk = [](void * p, size_t item_index, const ssd::gpu::stream_item &,
                              size_t, size_t, size_t, size_t bytes, bool first_chunk,
                              int64_t wait_item, uint64_t wait_token,
                              uint64_t * in_out_ready, uint64_t * out_slot) noexcept {
        auto & st = *static_cast<mock_backend *>(p);
        std::lock_guard<std::mutex> lock(st.mtx);
        if (first_chunk) {
            st.copies.push_back({ item_index, bytes, wait_item, wait_token, true });
        }
        const uint64_t tok = ++st.ready_token;
        if (in_out_ready) { *in_out_ready = tok; }
        if (out_slot) { *out_slot = tok; }
        return true;
    };
    ops.wait_ready = [](void *, size_t, uint64_t, void *) noexcept { return true; };
    ops.record_release = [](void * p, size_t, void *, uint64_t * out_rel) noexcept {
        auto & st = *static_cast<mock_backend *>(p);
        std::lock_guard<std::mutex> lock(st.mtx);
        if (out_rel) { *out_rel = ++st.rel_token; }
        return true;
    };

    ssd::runtime_services services{};
    services.host = made.value.get();
    void * handle = ssd::gpu::stream_transport_create(&services, &ops, &b, nullptr, 0);
    assert(handle != nullptr);

    const ssd::gpu::stream_item items[5] = {
        { "A", host_a.data(),    9792, dev_mem.data() +     0,     0, dev_mem.data(),     0,  9792 },
        { "B", host_pin.data(), 17408, dev_mem.data() +  9792,  9792, dev_mem.data(),  9792, 17408 },
        { "C", host_pin.data(), 17408, dev_mem.data() + 27200, 27200, dev_mem.data(), 27200, 17408 },
        { "D", host_pin.data(), 17408, dev_mem.data() + 44608, 44608, dev_mem.data(), 44608, 17408 },
        { "E", host_pin.data(),  9792, dev_mem.data() +     0, 69632, dev_mem.data(),     0, 10064 },
    };
    assert(ssd::gpu::stream_transport_plan(handle, items, 5, 69632, 139264, &b));

    bool ahead = false;
    // Pass 0: A(=2), B(=3), C(=4), D(=5), E(=6).
    for (size_t i = 0; i < 5; ++i) {
        assert(ssd::gpu::stream_transport_use(handle, i, &b, &ahead));
        assert(ssd::gpu::stream_transport_release(handle, i, &b));
    }
    // Pass 1: A and B.
    assert(ssd::gpu::stream_transport_use(handle, 0, &b, &ahead));
    assert(ssd::gpu::stream_transport_release(handle, 0, &b));
    assert(ssd::gpu::stream_transport_use(handle, 1, &b, &ahead));
    assert(ssd::gpu::stream_transport_release(handle, 1, &b));

    {
        std::lock_guard<std::mutex> lock(b.mtx);
        int seen_b = 0;
        int seen_e = 0;
        for (const auto & rec : b.copies) {
            if (rec.item == 4) {
                ++seen_e;
                if (seen_e == 1) {
                    // Pass 0 E overlaps A (token 2) and B's first 272 bytes (token 3), transferring only payload 9792.
                    assert(!rec.staged && rec.bytes == 9792);
                    assert(rec.wait_item == 1 && rec.wait_token == 3);
                }
            } else if (rec.item == 1) {
                ++seen_b;
                if (seen_b == 2) {
                    // Pass 1 B submitted inline right after E's release must wait on E (item 4, token 6), not old B (item 1, token 3).
                    assert(!rec.staged && rec.bytes == 17408);
                    assert(rec.wait_item == 4 && rec.wait_token == 6);
                }
            }
        }
        assert(seen_e >= 1 && seen_b >= 2);
    }

    ssd::gpu::stream_transport_destroy(handle);
}

static void test_transport_direct_alignment_floor() {
    namespace fs = std::filesystem;
    struct temp_dir_guard {
        fs::path path;
        ~temp_dir_guard() {
            std::error_code ec;
            if (!path.empty()) {
                fs::remove_all(path, ec);
            }
        }
    };

    auto pattern_byte = [](uint64_t idx) -> char {
        uint64_t x = (idx + 1) * 0x9E3779B97F4A7C15ull;
        x ^= x >> 31;
        x *= 0xBF58476D1CE4E5B9ull;
        return static_cast<char>(x >> 56);
    };

    const fs::path base = fs::temp_directory_path();
    temp_dir_guard dir{ base / ("inferssd-gpu-contract-" + std::to_string(std::random_device{}())) };
    fs::create_directories(dir.path);

    const fs::path fixture_path = dir.path / "weights.bin";
    const size_t file_bytes = 65536 + 1234; // non-4096-aligned EOF tail
    std::vector<char> expected(file_bytes);
    for (size_t i = 0; i < file_bytes; ++i) {
        expected[i] = pattern_byte(uint64_t(i));
    }
    {
        std::ofstream out(fixture_path, std::ios::binary | std::ios::trunc);
        assert(bool(out));
        out.write(expected.data(), std::streamsize(expected.size()));
        out.close();
        assert(bool(out));
    }

    const auto u8_path = fixture_path.u8string();
    const std::string utf8_path(u8_path.begin(), u8_path.end());

    // Poison the host mapping range so an accidental fallback read through the mapping never matches file bytes.
    std::vector<char> mapping_range(file_bytes, char(0xCC));
    std::vector<char> dev_mem(16384, 0);

    const uint64_t offsets[3] = { 512, 3 * 4096 + 512, file_bytes - 1500 };
    const size_t sizes[3] = { 4096, 3584, 1500 };
    const ssd::gpu::stream_item items[3] = {
        { "w0", mapping_range.data() + offsets[0], sizes[0], dev_mem.data() +    0,    0, dev_mem.data(),    0 },
        { "w1", mapping_range.data() + offsets[1], sizes[1], dev_mem.data() + 4096, 4096, dev_mem.data(), 4096 },
        { "w2", mapping_range.data() + offsets[2], sizes[2], dev_mem.data() + 7680, 7680, dev_mem.data(), 7680 },
    };

    struct chunk_rec {
        size_t item = 0;
        size_t slot_idx = 0;
        size_t slot_offset = 0;
        size_t dst_offset = 0;
        size_t bytes = 0;
    };

    struct mock_backend {
        std::mutex mtx;
        size_t injected_align = 0;
        int stage_alloc_calls = 0;
        size_t allocated_align = 0;
        size_t allocated_slot_bytes = 0;
        void * raw_stage = nullptr;
        std::vector<char *> slot_ptrs;
        uint64_t ready_token = 0;
        uint64_t rel_token = 0;
        int host_copy_calls = 0;
        std::vector<chunk_rec> chunks;
        std::vector<std::vector<char>> captured;

        ~mock_backend() {
            std::free(raw_stage);
            raw_stage = nullptr;
        }
    };

    auto make_ops = [](bool stage_unpinned_host) {
        ssd::gpu::stream_transport_ops ops{};
        ops.stage_unpinned_host = stage_unpinned_host;
        ops.plan_begin = [](void * p, const ssd::gpu::stream_item *, size_t, void *, uint64_t * out_barrier) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            b.rel_token = 1;
            b.ready_token = 0;
            if (out_barrier) { *out_barrier = 1; }
            return true;
        };
        ops.plan_drop = [](void *) noexcept { return true; };
        ops.is_pinned_host = [](void *, const void *, size_t) noexcept { return false; };
        ops.stage_alloc = [](void * p, ssd::host::context_client *,
                             size_t n_slots, size_t slot_bytes, size_t align, void ** out_ptrs) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            ++b.stage_alloc_calls;
            b.allocated_align = align;
            b.allocated_slot_bytes = slot_bytes;
            if (align == 0 || n_slots == 0 || slot_bytes == 0 || !out_ptrs) {
                return false;
            }
            const size_t total = slot_bytes * n_slots + 2 * align;
            void * raw = std::malloc(total);
            if (!raw) {
                return false;
            }
            b.raw_stage = raw;
            // Mirror cuda_stage_alloc (first + i * slot_bytes) and deterministically avoid accidental
            // 4096-byte alignment whenever align < 4096.
            char * first = static_cast<char *>(raw) +
                (align - reinterpret_cast<uintptr_t>(raw) % align) % align;
            if (align < 4096 && reinterpret_cast<uintptr_t>(first) % 4096 == 0) {
                first += align;
            }
            try {
                b.slot_ptrs.resize(n_slots);
            } catch (...) {
                std::free(raw);
                b.raw_stage = nullptr;
                return false;
            }
            for (size_t i = 0; i < n_slots; ++i) {
                b.slot_ptrs[i] = first + i * slot_bytes;
                out_ptrs[i] = b.slot_ptrs[i];
            }
            return true;
        };
        ops.stage_free = [](void * p) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::free(b.raw_stage);
            b.raw_stage = nullptr;
            b.slot_ptrs.clear();
            return true;
        };
        ops.wait_stage_slot = [](void *, size_t, uint64_t) noexcept { return true; };
        ops.copy_host_async = [](void * p, size_t, const ssd::gpu::stream_item &,
                                 int64_t, uint64_t, uint64_t * out_ready) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            ++b.host_copy_calls;
            if (out_ready) { *out_ready = ++b.ready_token; }
            return true;
        };
        ops.copy_stage_chunk = [](void * p, size_t item_index, const ssd::gpu::stream_item & item,
                                  size_t slot_idx, size_t slot_offset, size_t dst_offset_in_item, size_t bytes,
                                  bool, int64_t, uint64_t,
                                  uint64_t * in_out_ready, uint64_t * out_slot) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            if (slot_idx >= b.slot_ptrs.size() || item_index >= b.captured.size() ||
                    dst_offset_in_item + bytes > item.bytes ||
                    dst_offset_in_item + bytes > b.captured[item_index].size()) {
                return false;
            }
            if (bytes > 0) {
                std::memcpy(b.captured[item_index].data() + dst_offset_in_item,
                            b.slot_ptrs[slot_idx] + slot_offset, bytes);
            }
            b.chunks.push_back({ item_index, slot_idx, slot_offset, dst_offset_in_item, bytes });
            const uint64_t tok = ++b.ready_token;
            if (in_out_ready) { *in_out_ready = tok; }
            if (out_slot) { *out_slot = tok; }
            return true;
        };
        ops.wait_ready = [](void *, size_t, uint64_t, void *) noexcept { return true; };
        ops.record_release = [](void * p, size_t, void *, uint64_t * out_rel) noexcept {
            auto & b = *static_cast<mock_backend *>(p);
            std::lock_guard<std::mutex> lock(b.mtx);
            if (out_rel) { *out_rel = ++b.rel_token; }
            return true;
        };
        ops.direct_alignment = [](void * p, int) noexcept {
            return static_cast<mock_backend *>(p)->injected_align;
        };
        return ops;
    };

    auto owner = std::make_shared<ssd::host::process_arbiter>();
    auto made = owner->make_client();
    assert(bool(made));

    auto run_valid = [&](size_t injected_align, bool stage_unpinned_host) {
        mock_backend b;
        b.injected_align = injected_align;
        b.captured.resize(3);
        for (size_t i = 0; i < 3; ++i) {
            b.captured[i].assign(sizes[i], 0);
        }
        auto ops = make_ops(stage_unpinned_host);
        ssd::runtime_services services{};
        services.host = made.value.get();
        void * handle = ssd::gpu::stream_transport_create(&services, &ops, &b, nullptr, 0);
        assert(handle != nullptr);

        std::string error;
        const int fd = ssd::platform::open_direct(utf8_path.c_str(), &error);
        assert(fd >= 0);
        const ssd::gpu::stream_file sf = { mapping_range.data(), uint64_t(file_bytes), fd };
        assert(ssd::gpu::stream_transport_files(handle, &sf, 1));
        assert(ssd::gpu::stream_transport_plan(handle, items, 3, 16384, 16384, &b));

        bool ahead = false;
        for (size_t i = 0; i < 3; ++i) {
            assert(ssd::gpu::stream_transport_use(handle, i, &b, &ahead));
            assert(ssd::gpu::stream_transport_release(handle, i, &b));
        }

        ssd::gpu::stream_transport_destroy(handle);

        const size_t expected_align = std::max<size_t>(injected_align, 4096);
        assert(b.stage_alloc_calls == 1);
        assert(b.allocated_align == expected_align);
        assert(b.allocated_slot_bytes % 4096 == 0 && b.allocated_slot_bytes % expected_align == 0);
        assert(b.host_copy_calls == 0);
        assert(b.chunks.size() >= 3);
        bool seen[3] = { false, false, false };
        bool used_nonzero_slot = false;
        for (const auto & c : b.chunks) {
            assert(c.item < 3);
            assert(c.slot_offset == size_t(offsets[c.item] % expected_align));
            assert(c.dst_offset == 0 && c.bytes == sizes[c.item]);
            seen[c.item] = true;
            if (c.slot_idx >= 1) {
                used_nonzero_slot = true;
            }
        }
        assert(seen[0] && seen[1] && seen[2] && used_nonzero_slot);
        for (size_t i = 0; i < 3; ++i) {
            assert(std::memcmp(b.captured[i].data(), expected.data() + offsets[i], sizes[i]) == 0);
        }
    };

    // Sub-4096 alignments (Windows 512n, macOS F_NOCACHE) clamp to 4096 on both backend classes;
    // wider sector alignments (8192) are preserved.
    run_valid(512, false);
    run_valid(512, true);
    run_valid(1, false);
    run_valid(1, true);
    run_valid(8192, false);

    // Invalid alignments (0, non-divisor of 4096, non-pow2 > 4096, and > drive_chunk) are rejected
    // cleanly, their descriptors are closed, and items fall back to host copies.
    for (size_t bad_align : { size_t(0), size_t(3072), size_t(6144), size_t(32) << 20 }) {
        mock_backend b;
        b.injected_align = bad_align;
        auto ops = make_ops(false);
        ssd::runtime_services services{};
        services.host = made.value.get();
        void * handle = ssd::gpu::stream_transport_create(&services, &ops, &b, nullptr, 0);
        assert(handle != nullptr);

        std::string error;
        const int fd = ssd::platform::open_direct(utf8_path.c_str(), &error);
        assert(fd >= 0);
        const ssd::gpu::stream_file sf = { mapping_range.data(), uint64_t(file_bytes), fd };
        assert(ssd::gpu::stream_transport_files(handle, &sf, 1));
        assert(!ssd::platform::is_direct(fd));
        assert(ssd::gpu::stream_transport_plan(handle, items, 3, 16384, 16384, &b));

        bool ahead = false;
        for (size_t i = 0; i < 3; ++i) {
            assert(ssd::gpu::stream_transport_use(handle, i, &b, &ahead));
            assert(ssd::gpu::stream_transport_release(handle, i, &b));
        }

        ssd::gpu::stream_transport_destroy(handle);

        assert(b.stage_alloc_calls == 0);
        assert(b.chunks.empty());
        assert(b.host_copy_calls >= 3);
    }
}

int main() {
    test_transport_owner_allocation_failure();
    test_transport_stage_nonreclaiming_admission();
    test_transport_mixed_size_wrap_wait_dependency();
    test_transport_padded_device_range_mixed_worker_inline();
    test_transport_direct_alignment_floor();
    ssd::platform::file_identity file;
    file.device = 7; file.id_lo = 11; file.id_hi = 29; file.size = 4096;
    file.mtime_ns = 13000000017; file.ctime_ns = -1000000000 + 23; // before the epoch: -1 s + 23 ns
    const auto source = ssd_vram_source_identity(file, 32, 64);
    assert(source.device == 7 && source.inode == 11 && source.inode_hi == 29 && source.size == 4096 &&
           source.offset == 32 && source.bytes == 64);
    // Seconds and nanoseconds as POSIX stat splits them.
    assert(source.mtime_s == 13 && source.mtime_ns == 17 && source.ctime_s == -1 && source.ctime_ns == 23);
    file.ctime_ns = -1; // 1 ns before the epoch
    const auto early = ssd_vram_source_identity(file, 32, 64);
    assert(early.ctime_s == -1 && early.ctime_ns == 999999999);
}
