#undef NDEBUG
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/stream/transport-core.h"
#include <cassert>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>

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
    {
        auto probe_owner = std::make_shared<ssd::host::process_arbiter>();
        auto probe_client = probe_owner->make_client();
        assert(bool(probe_client));
        ssd::host::client_config pcfg{};
        pcfg.budget_bytes = 64ull << 30;
        assert(bool(probe_client.value->configure(pcfg)));
        auto m = probe_client.value->measure(0);
        assert(bool(m) && m.value.cgroup != ssd::host::room_unreadable);
        const uint64_t avail_plus_res = m.value.cgroup_surplus + pcfg.reserve_bytes;
        const uint64_t used = pcfg.budget_bytes > avail_plus_res ? pcfg.budget_bytes - avail_plus_res : 0;
        cfg.budget_bytes = used + cfg.reserve_bytes + 64 * MiB;
    }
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
    reclaimer.reclaim_tier = [&](uint64_t) -> bool {
        ++reclaim_calls;
        return false;
    };
    reclaimer.reclaim_cache = [&](uint64_t) -> bool {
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

int main() {
    test_transport_owner_allocation_failure();
    test_transport_stage_nonreclaiming_admission();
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
