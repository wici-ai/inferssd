// SPDX-License-Identifier: Apache-2.0
// The native host budget sources (macOS, Windows) on the running machine: the ledger reads a finite envelope and
// a system term of sane magnitude; the arbiter admits a small take, holds the RAM cache to the envelope, and lets an
// allocation the run needs go up to the limit itself.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/stream/cpu-weights.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/host/ledger-native.h"
#include "ggml-ssd/platform/memory.h"
#include "ggml-cuda/ssd/reserve-budget.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace ssd::host;
constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

static unsigned long long mib(uint64_t bytes) { return (unsigned long long) (bytes / MiB); }

static void print(const char * label, const room & r) {
    std::printf("%s: envelope %s surplus %llu MiB shortage %llu MiB; system %s available %llu MiB floor %llu MiB\n",
                label, r.cgroup == room_ok ? "ok" : r.cgroup == room_pressure ? "pressure" : "unreadable",
                mib(r.cgroup_surplus), mib(r.cgroup_shortage), r.system ? "read" : "unreadable", mib(r.available),
                mib(r.floor));
}

static void print(const char * label, const envelopes & e) {
    for (size_t i = 0; i < e.count; ++i) {
        std::printf("%s: %s limit %llu MiB used %llu MiB\n", label, e.item[i].source, mib(e.item[i].limit),
                    mib(e.item[i].used));
    }
}

static uint64_t process_use() {
    uint64_t used = 0;
    require(native::process_use(used) && used > 0, "process use readable");
    return used;
}

static std::unique_ptr<context_client> client(const std::shared_ptr<process_arbiter> & owner,
                                              const client_config & config) {
    auto made = owner->make_client();
    require(bool(made), "make_client");
    require(bool(made.value->configure(config)), "configure");
    return std::move(made.value);
}

// The arbiter on the real sources: a 64 MiB take fits. The RAM cache's growth `past` (less than the reserve) beyond
// the envelope's surplus is refused by the envelope. An allocation the run needs of the same size goes ahead, as the
// reserve is the caches', and one `past` beyond the limit itself is refused.
static void admission(const char * label, context_client & c, uint64_t past) {
    const uint64_t reserve = client_config{}.reserve_bytes;
    require(past < reserve, "admission: past must be less than the reserve");
    const auto measured = c.measure(0);
    require(bool(measured), "measure");
    print(label, measured.value);
    require(measured.value.cgroup == room_ok && measured.value.limits == room_ok, "envelope readable with room");
    {
        auto small = c.take(64 * MiB, 0, requester::outside, true);
        require(bool(small) && bool(small.value), "small take admitted");
        small.value.cancel();
    }
    const uint64_t surplus = measured.value.cgroup_surplus;
    auto cache = c.take(surplus + past, 0, requester::ram_cache, true, allocation_class::tracked);
    require(!cache && cache.code == ssd::status::resource && !cache.value, "the RAM cache grew past the envelope");
    require(cache.value.observation().cgroup_shortage > 0, "the envelope refused it");
    {
        auto needed = c.take(surplus + past);
        require(bool(needed) && bool(needed.value), "an allocation the run needs was held to the caches' reserve");
        needed.value.cancel();
    }
    auto large = c.take(surplus + reserve + past);
    require(!large && large.code == ssd::status::resource && !large.value && large.error == "host memory limit refused",
            "an allocation past the limit itself was admitted");
    require(large.value.observation().limits_shortage > 0, "the limit refused it");
}

// Use is the process's own memory: touching 128 MiB of heap raises it by about that much.
static void use_tracks_allocation() {
    const uint64_t before = process_use();
    const size_t bytes = size_t(128 * MiB);
    // Volatile, so the compiler cannot drop an allocation nobody reads.
    char * volatile block = static_cast<char *>(std::malloc(bytes));
    require(block != nullptr, "allocation");
    std::memset(block, 1, bytes);
    const uint64_t after = process_use();
    std::printf("use: %llu MiB before, %llu MiB with 128 MiB touched\n", mib(before), mib(after));
    require(after >= before + 120 * MiB && after <= before + 256 * MiB, "use follows the process's own memory");
    std::free(block);
}

// host.budget_mib 0 and no job limit: the limit is the machine's physical memory against the process's own use.
static void machine() {
    uint64_t total = 0;
    require(native::physical(total) && total > 0, "physical memory readable");
    native_ledger ledger;
    require(ledger.machine == total, "the ledger read the machine's memory");
    envelopes found;
    require(ledger.limits(found) && found.count >= 1, "envelope readable");
    print("machine", found);
    const envelope & e = found.item[found.count - 1];
    if (std::strcmp(e.source, "machine") == 0) {
        require(e.limit == total && e.used < total, "the machine envelope is its physical memory");
    } else {
        std::printf("machine: this process runs under a job memory limit (%s)\n", e.source);
    }
    const room r = ledger.measure(0);
    print("machine", r);
    require(r.cgroup == room_ok && r.cgroup_surplus > 0 && r.cgroup_surplus < total, "envelope room sane");
    require(r.limits == room_ok && !r.limits_shortage, "the limits hold nothing more");
    require(r.system && r.available <= total, "system term within physical memory");
#if defined(_WIN32)
    const auto & wddm = r.wddm;
    require(r.available == native::host_placement_room(wddm.physical_available,
                    add(wddm.commit_available, wddm.pagefile_growth), wddm.local_claimable),
            "WDDM diagnostics reproduce the same system term");
    require(!wddm.local_budget && !wddm.local_used && !wddm.local_claimable,
            "a ledger without named devices keeps no GPU commitment");
#endif
    require(r.floor == 512 * MiB, "floor is the margin");
    const room full = ledger.measure(0, true);
    require(full.system && full.boost_headroom == 0, "no watermark boost");
    const room over = ledger.measure(r.cgroup_surplus + GiB);
    require(over.cgroup == room_pressure && over.cgroup_shortage > GiB / 2, "envelope binds past its surplus");
    require(over.limits == room_pressure && over.limits_shortage > 256 * MiB && over.limits_shortage <= GiB,
            "the limits bind past the limit itself");
    const room within = ledger.measure(r.cgroup_surplus + 256 * MiB);
    require(within.cgroup == room_pressure && within.limits == room_ok, "the reserve is the envelope's, not the limits'");
    require(!ledger.update_file_reserve() && ledger.floor() == 512 * MiB, "file reserve stays inert");
    ledger.prefill_pages = 256 * MiB;
    const room held = ledger.measure(0);
    const uint64_t need = held.floor + 256 * MiB; // whatever the machine has available now
    require(held.system && held.system_surplus == (held.available > need ? held.available - need : 0) &&
            held.system_shortage == (need > held.available ? need - held.available : 0),
            "the system term holds prefill pages");
    require(held.cgroup_surplus + 16 * MiB >= r.cgroup_surplus, "the envelope does not hold prefill pages");
    require(held.limits == room_ok, "the limits do not hold prefill pages");

    auto owner = std::make_shared<process_arbiter>();
    auto c = client(owner, client_config{});
    admission("machine arbiter", *c, 64 * MiB);
}

// host.budget_mib against the process's own memory; the tightest client budget binds.
static void explicit_budget() {
    const uint64_t budget = process_use() + 512 * MiB + 256 * MiB;
    native_ledger ledger;
    ledger.budget = budget;
    envelopes found;
    require(ledger.limits(found) && found.count >= 1, "budget envelope readable");
    print("budget", found);
    const envelope & set = found.item[found.count - 1];
    require(std::strcmp(set.source, "budget") == 0 && set.limit == budget, "budget envelope in force");
    const room r = ledger.measure(0);
    print("budget", r);
    require(r.cgroup == room_ok && r.cgroup_surplus <= 256 * MiB && r.cgroup_surplus > 128 * MiB,
            "budget room is the budget less use and reserve");

    auto owner = std::make_shared<process_arbiter>();
    client_config config;
    config.budget_bytes = budget;
    auto tight = client(owner, config);
    admission("budget arbiter", *tight, 64 * MiB);
    config.budget_bytes = budget + 4 * GiB;
    auto loose = client(owner, config);
    // The tighter budget binds every client: the loose one's RAM cache within the envelope, and what its run needs
    // within the limit.
    auto refused = loose->take(512 * MiB, 0, requester::ram_cache, true, allocation_class::tracked);
    require(!refused && refused.code == ssd::status::resource, "the tighter budget did not bind the RAM cache");
    auto past = loose->take(GiB);
    require(!past && past.code == ssd::status::resource, "the tighter budget did not limit what the run needs");
    require(!client(std::make_shared<process_arbiter>(), config)->configure(client_config{}), "budget change refused");
}

#if defined(_WIN32)
// Host use is the commit less the video memory held in discrete adapters' local segments, and the system term stays
// within the physical memory available however far the paging files may grow, leaving the commit the process's
// discrete-GPU allocations may still take.
static void host_use_and_commit() {
    uint64_t commit = 0, device = 0, host = 0, claimable = 0;
    require(native::commit_use(commit) && native::device_commit(device) && native::process_use(host) &&
            native::device_claimable(claimable), "commit, device, host use and claimable video memory read");
    std::printf("commit %llu MiB, device %llu MiB, host %llu MiB, claimable %llu MiB\n", mib(commit), mib(device),
            mib(host), mib(claimable));
    require(host <= commit && host + device + 16 * MiB >= commit && host + device <= commit + 16 * MiB,
            "host use is the commit less the device memory");
    require(device || !claimable, "video memory is claimable only on an adapter the process holds memory on");
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    uint64_t room = 0;
    require(GlobalMemoryStatusEx(&status) != 0 && native::available(room), "available memory read");
    const uint64_t commit_room = status.ullAvailPageFile > claimable ? status.ullAvailPageFile - claimable : 0;
    require(room <= status.ullAvailPhys + 64 * MiB && room + 64 * MiB >= std::min<uint64_t>(status.ullAvailPhys,
            commit_room), "the system term is physical memory, bounded by growable commit less claimable video memory");
}

// A job memory limit on commit (the job's and the process's), set the way a deployment would.
static void job_limit() {
    // Commit made before joining the job must count as the job's use too.
    const size_t bytes = size_t(128 * MiB);
    char * volatile block = static_cast<char *>(std::malloc(bytes));
    require(block != nullptr, "allocation");
    std::memset(block, 1, bytes);
    const uint64_t used = process_use();
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    require(job != nullptr, "CreateJobObject");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limits.JobMemoryLimit = SIZE_T(used + 512 * MiB + 512 * MiB);
    limits.ProcessMemoryLimit = SIZE_T(used + 512 * MiB + 256 * MiB);
    require(SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) != 0,
            "SetInformationJobObject");
    // The process may already be in a job without limits (OpenSSH); this one nests under it.
    if (!AssignProcessToJobObject(job, GetCurrentProcess())) {
        std::fprintf(stderr, "AssignProcessToJobObject: error %lu\n", GetLastError());
        require(false, "AssignProcessToJobObject");
    }
    native_ledger ledger;
    envelopes found;
    require(ledger.limits(found) && found.count == 2, "both job limits read");
    print("job", found);
    require(std::strcmp(found.item[0].source, "job process") == 0 &&
                found.item[0].limit == uint64_t(limits.ProcessMemoryLimit), "process memory limit");
    require(std::strcmp(found.item[1].source, "job") == 0 && found.item[1].limit == uint64_t(limits.JobMemoryLimit),
            "job memory limit");
    const uint64_t job_used = found.item[1].used, own = found.item[0].used;
    require(own >= 120 * MiB && job_used + 16 * MiB >= own && job_used <= own + 64 * MiB,
            "job commit is the process's commit, from before it joined");
    const room r = ledger.measure(0);
    print("job", r);
    require(r.cgroup == room_ok && r.cgroup_surplus <= 256 * MiB && r.cgroup_surplus > 128 * MiB,
            "the tighter (process) limit binds");
    auto owner = std::make_shared<process_arbiter>();
    auto c = client(owner, client_config{});
    admission("job arbiter", *c, 64 * MiB);

    constexpr uint64_t file_ring = 384 * MiB;
    const auto remaining = c->device_commit_room(0);
    const auto growing = c->device_commit_room(0, file_ring);
    const auto reusing = c->device_commit_room(0, file_ring, file_ring);
    require(remaining && remaining->spare < file_ring && growing && growing->shortage > 0,
            "the measured Job refuses an optional file ring larger than its remaining commit");
    require(reusing && reusing->shortage < growing->shortage,
            "a live Job observation already counts a file ring that was allocated earlier");
    auto staging = c->take(2 * MiB);
    require(bool(staging) && bool(staging.value), "a refused optional WDDM ring leaves room for CPU file staging");
    staging.value.cancel();

    std::free(block);
    envelopes after;
    require(ledger.limits(after) && after.count == 2 && after.item[1].used + 100 * MiB <= job_used,
            "job commit follows a free");
    print("job after free", after);
    CloseHandle(job);
}
#endif

static void matmul_recovers_from_live_admission() {
    constexpr int width = 256;
    constexpr int rows = 32 * 1024;
    constexpr int tokens = 7;
    constexpr size_t weight_bytes = size_t(width) * rows * sizeof(float);

    const auto path = std::filesystem::temp_directory_path() /
            ("inferssd-admission-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    {
        std::ofstream file(path, std::ios::binary);
        std::vector<float> stripe(width);
        for (int r = 0; r < rows; ++r) {
            for (int x = 0; x < width; ++x) {
                stripe[x] = float((r * 7 + x * 11) % 101 - 50) / 128.0f;
            }
            file.write(reinterpret_cast<const char *>(stripe.data()), stripe.size() * sizeof(float));
        }
        file.close();
        require(file.good(), "write file-backed matrix");
    }
    const auto name = path.u8string();
    const int fd = ssd::platform::open_buffered(name.c_str());
    require(fd >= 0, "open file-backed matrix");

    const auto run = [&](size_t weight_budget, bool pressure) {
        auto * wctx = ggml_init({ggml_tensor_overhead(), nullptr, true});
        auto * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, width, rows);
        auto * store = ggml_ssd_weights_create(weight_budget);
        auto * buffer = ggml_ssd_buffer_open(store, name.c_str(), fd, 0, weight_bytes);
        require(ggml_backend_tensor_alloc(buffer, w, ggml_backend_buffer_get_base(buffer)) == GGML_STATUS_SUCCESS, "bind SSD matrix");

        auto * gctx = ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true});
        auto * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, width, tokens);
        ggml_set_input(x);
        auto * y = ggml_mul_mat(gctx, w, x);
        ggml_set_output(y);
        ggml_set_name(y, "admission-pressure-test");
        auto * graph = ggml_new_graph(gctx);
        ggml_build_forward_expand(graph, y);
        auto * allocator = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        require(ggml_gallocr_alloc_graph(allocator, graph), "allocate matmul graph");

        std::vector<float> input(width * tokens);
        for (size_t j = 0; j < input.size(); ++j) {
            input[j] = float(int(j * 13 % 53) - 26) / 32.0f;
        }
        ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
        auto plan = ggml_graph_plan(graph, 2, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        std::vector<float> result(rows * tokens);

        auto owner = std::make_shared<process_arbiter>();
        std::unique_ptr<context_client> host;
        if (pressure) {
            client_config config;
            config.budget_bytes = process_use() + 8 * MiB;
            host = client(owner, config);
            require(ggml_ssd_node_fits(y), "matrix fits the configured SSD budget before admission");
            require(!host->take(weight_bytes), "whole matrix exceeds the live host envelope");
            require(bool(host->take(2 * MiB)), "a bounded tile fits the live host envelope");
        }
        require(ggml_graph_compute_with_ssd_host(graph, &plan, host.get()) == GGML_STATUS_SUCCESS,
                "file-backed matmul completes under live admission pressure");
        ggml_backend_tensor_get(y, result.data(), 0, result.size() * sizeof(float));

        ggml_gallocr_free(allocator);
        ggml_free(gctx);
        ggml_backend_buffer_free(buffer);
        ggml_ssd_weights_free(store);
        ggml_free(wctx);
        return result;
    };

    const auto budget_tiled = run(4 * MiB, false);
    const auto live_tiled = run(48 * MiB, true);
    require(budget_tiled == live_tiled, "live recovery matches the native matrix tiling path exactly");
    ssd::platform::close_fd(fd);
    std::error_code error;
    std::filesystem::remove(path, error);
}

static void wddm_optional_decode_cache_respects_commit() {
    ssd::gpu::decode_cache_activity cache;
    constexpr uint64_t floor = 512 * MiB;
    constexpr uint64_t first = 288309248, second = 272199680, third = 450056192;
    const size_t block = ssd::gpu::device_pages(343932928);
    cache.observe(false, 0, 2088);
    require(!cache.yield(first, floor), "prefill misses do not make the decode cache idle");
    cache.observe(true, 0, 2088 + 504);
    require(!cache.yield(second, floor), "one cold decode token keeps resident candidates");
    cache.observe(true, 0, 2088 + 2 * 504);
    require(cache.yield(third, floor), "two cold decode tokens yield under observed WDDM commit pressure");
    require(!cache.yield(floor, floor), "a cold cache may stay when commit covers the host floor");
    require(cache.yield(floor, floor + 2 * MiB), "open host tickets also keep room");

    cache.released(block);
    require(cache.waiting() && cache.growth_room(third + block, floor) == 0,
            "releasing the block cannot immediately pay its own restoration");
    require(cache.growth_room(floor + block - 1, floor) == 0, "one byte short must keep the block free");
    require(cache.growth_room(floor + block, floor) == block, "a full block may return above the same floor");
    cache.restored();
    require(!cache.waiting(), "successful regrowth clears the wait");
    cache.observe(true, 1, 2088 + 3 * 504);
    require(!cache.yield(first, floor), "a measured resident hit keeps the cache");
    cache.observe(true, 1, 2088 + 4 * 504);
    cache.observe(false, 1, 2088 + 5 * 504);
    cache.observe(true, 1, 2088 + 6 * 504);
    require(!cache.yield(second, floor), "a break between decode tokens resets the cold streak");
}

// A small output keeps dense placement. The subsequent 80 MiB output
// refuses the live native envelope until a real mapped allocation is freed.
static void mandatory_dense_giveback() {
    const auto owner = std::make_shared<process_arbiter>();
    client_config config;
    config.unified = true;
    config.budget_bytes = process_use() + 112 * MiB;
    auto c = client(owner, config);
    const auto materialize = [](size_t bytes) {
        void * p = ssd::platform::arena_reserve(bytes, nullptr, 0);
        require(p && ssd::platform::arena_commit(p, bytes), "backing memory for dense giveback");
        ssd::platform::arena_populate(p, bytes);
        return p;
    };

    constexpr size_t dense_bytes = 64 * MiB, first_bytes = 16 * MiB, second_bytes = 80 * MiB;
    void * dense = materialize(dense_bytes);
    int takes = 0, returns = 0;
    const auto no_commit_shortage = [](const auto &) -> uint64_t { return 0; };
    const auto give_back = [&](uint64_t bytes) {
        require(bytes > 0 && bytes <= dense_bytes && dense, "real shortage before releasing dense backing");
        const auto before = process_use();
        require(bool(c->state()), "giveback may reacquire the host ledger");
        ssd::platform::arena_release(dense, dense_bytes);
        dense = nullptr;
        require(bool(c->note_known_memory_change()), "publish the released backing");
        require(process_use() + 56 * MiB <= before, "releasing dense backing must give real memory back");
        ++returns;
        return true;
    };
    auto first = take_with_dense_giveback(true, [&] { ++takes; return c->take(first_bytes); },
        no_commit_shortage, give_back);
    require(bool(first) && takes == 1 && returns == 0 && dense, "first branch keeps optional dense memory");
    void * first_output = materialize(first_bytes);
    first.value.commit();

    auto second = take_with_dense_giveback(true, [&] { ++takes; return c->take(second_bytes); },
        no_commit_shortage, give_back);
    require(bool(second) && takes == 3 && returns == 1 && !dense, "second branch fits after the dense release and retry");
    void * second_output = materialize(second_bytes);
    second.value.commit();
    require(c->state().value.pending_bytes == 0, "successful tickets leave no pending memory");

    int refused = 0;
    auto failure = take_with_dense_giveback(true, [&] { ++takes; return c->take(second_bytes); },
        no_commit_shortage, [&](uint64_t bytes) { require(bytes > 0, "native hard shortage"); ++refused; return false; });
    require(!failure && failure.error == "host memory limit refused" && takes == 4 && refused == 1 &&
        c->state().value.pending_bytes == 0, "preserve the native refusal when no dense capacity can be freed");
    ssd::platform::arena_release(second_output, second_bytes);
    ssd::platform::arena_release(first_output, first_bytes);
    std::puts("mandatory dense admission: native 64 MiB giveback, 80 MiB retry, no-release refusal");
}

static void mandatory_wddm_giveback() {
    // Simulate the WDDM system-commit reading while exercising live accounting.
    // The process envelope allows a take; only current shared commit is short.
    const auto owner = std::make_shared<process_arbiter>();
    client_config config;
    config.budget_bytes = process_use() + 160 * MiB;
    auto c = client(owner, config);
    constexpr uint64_t requested = 80 * MiB;
    uint64_t available_commit = 32 * MiB;
    int takes = 0, returns = 0;
    const auto take = [&] {
        require(c->state().value.pending_bytes == 0, "retry replaced the earlier, unmaterialized reservation");
        ++takes;
        return c->take(requested);
    };
    const auto shortage = [&](const auto & grant) {
        require(bool(grant) && c->state().value.pending_bytes == requested, "charge the pending reservation exactly once");
        return dense_device_commit_budget(available_commit, c->state().value.pending_bytes, 0, 0, 0).shortage;
    };
    auto success = take_with_dense_giveback(false, take, shortage, [&](uint64_t bytes) {
        require(bytes == 48 * MiB, "real WDDM commit deficit, excluding optional headroom");
        ++returns;
        available_commit += 64 * MiB;
        return true;
    });
    require(bool(success) && takes == 2 && returns == 1, "WDDM grant survives after giveback");
    success.value.cancel();

    available_commit = 32 * MiB;
    auto failure = take_with_dense_giveback(false, take, shortage, [](uint64_t) { return false; });
    require(!failure && failure.error == "host WDDM commit refused" && takes == 3 &&
        c->state().value.pending_bytes == 0, "WDDM refusal rolls back the ticket when no layer is available");
    std::puts("mandatory WDDM admission: simulated commit giveback, pending rollback, no-release refusal");
}

static void dense_wddm_commit() {
    const uint64_t host_reserve = 640 * MiB; // the shared floor and an outstanding host allocation
    const uint64_t device_reserve = 1280 * MiB;
    const uint64_t full_ring = 768 * MiB;
    const uint64_t held_ring = 512 * MiB;
    const auto before = dense_device_commit_budget(6000 * MiB, host_reserve, device_reserve, full_ring, held_ring);
    const auto after = dense_device_commit_budget(6512 * MiB, host_reserve, device_reserve, full_ring, 0);
    require(before.spare == 3824 * MiB && before.shortage == 0, "live room subtracts only pending streaming workspace");
    require(after.spare == before.spare, "giving back the paid-for ring preserves the optional layer budget");
    const auto refreshed = dense_device_commit_budget(3600 * MiB, host_reserve, device_reserve, full_ring, 0);
    require(refreshed.spare == 912 * MiB && refreshed.spare < 1024 * MiB,
            "later layers see current commit instead of the earlier placement snapshot");
    const auto deficit = dense_device_commit_budget(1081 * MiB, 512 * MiB, 1024 * MiB, full_ring, full_ring);
    require(deficit.spare == 0 && deficit.shortage == 455 * MiB, "a warm ring already counts toward observed commit");
    const auto empty = dense_device_commit_budget(1536 * MiB, 512 * MiB, 1024 * MiB, full_ring, full_ring + MiB);
    require(empty.spare == 0 && empty.shortage == 0, "a fully paid larger ring and exact headroom need no reclaim");

    // Text residency and host work are outstanding before load. After load,
    // both observations already charge them and the ring is still pending.
    const uint64_t job_available = 8 * GiB;
    const uint64_t text = 2 * GiB;
    const uint64_t work = 2 * GiB;
    const uint64_t ring = 2 * MiB;
    const uint64_t reserve = 512 * MiB;
    const auto forecast = dense_device_commit_budget(16 * GiB, reserve, text, 0, 0);
    const auto after_load = dense_device_commit_budget(16 * GiB - text - work, reserve, 0, ring, 0);
    envelopes limits;
    limits.push({"budget", GiB, 0});
    require(limits.bound_device_commit(forecast, reserve, text, 0, 0).spare == forecast.spare,
        "a host-only budget cannot consume dedicated device commit");
    limits.push({"job", job_available, 0, true});
    const auto fitted = limits.bound_device_commit(forecast, reserve, text, 0, 0);
    const auto projector_room = fitted.spare - work - ring;
    require(projector_room == job_available - text - work - reserve - ring && projector_room < 5 * GiB,
        "a commit-charging Job bounds optional projector residency before text load");
    limits.item[1].used = text + work;
    const auto live = limits.bound_device_commit(after_load, reserve, 0, ring, 0);
    require(live.spare == projector_room && live.shortage == 0,
        "measured resident text and host work are not charged twice after load");
    limits.item[1].used += ring;
    const auto paid_ring = limits.bound_device_commit(after_load, reserve, 0, ring, ring);
    require(paid_ring.spare == live.spare, "a paid-for ring is already part of measured Job use");

    limits.push({"job process", 7 * GiB, text + work + ring, true});
    const auto both = limits.bound_device_commit(after_load, reserve, 0, ring, ring);
    require(both.spare == paid_ring.spare - GiB && both.shortage == 0,
        "the tighter process limit binds alongside the total Job limit");
    limits.item[2].used = limits.item[2].limit - 256 * MiB;
    const auto declined = limits.bound_device_commit(after_load, reserve, 0, ring, ring);
    require(declined.spare == 0 && declined.shortage == 256 * MiB,
        "a refreshed process observation can decline optional residency");
    limits.item[2].used -= 768 * MiB;
    const auto recovered = limits.bound_device_commit(after_load, reserve, 0, ring, ring);
    require(recovered.spare == 512 * MiB && recovered.shortage == 0, "a later attempt sees released process commit");
    limits.item[1].used = limits.item[1].limit - 128 * MiB;
    const auto job_declined = limits.bound_device_commit(after_load, reserve, 0, ring, ring);
    require(job_declined.spare == 0 && job_declined.shortage == 384 * MiB,
        "pressure in the whole Job still binds after process commit is released");
}

static void placement_envelopes() {
    envelopes limits;
    limits.push({"budget", 6 * 1024 * MiB, 3 * 1024 * MiB});
    limits.push({"job", 10 * 1024 * MiB, 3 * 1024 * MiB, true});
    require(limits.placement_room(1024 * MiB) == 3 * 1024 * MiB,
            "dedicated device allocations do not consume the explicit host envelope");
    require(limits.placement_room(5 * 1024 * MiB) == 2 * 1024 * MiB,
            "the fitted device charge consumes the WDDM job envelope");
    ledger_terms terms;
    terms.margin = 8 * 1024 * MiB;
    const auto fit = terms.fit_room(16 * 1024 * MiB, limits.placement_room(1024 * MiB), UINT64_MAX);
    require(fit.hard == 3 * 1024 * MiB && fit.preferred == 3 * 1024 * MiB - terms.reserve,
            "device commit and the budget's own reserve bind independently of the system floor");
}

int main() {
    placement_envelopes();
    dense_wddm_commit();
    mandatory_dense_giveback();
    mandatory_wddm_giveback();
    wddm_optional_decode_cache_respects_commit();
    matmul_recovers_from_live_admission();
    use_tracks_allocation();
    machine();
    explicit_budget();
#if defined(_WIN32)
    host_use_and_commit();
    require(native::device_placement_room(14 * GiB, 0, 9 * GiB) == 9 * GiB, "idle WDDM card still observes commit");
    require(native::device_placement_room(14 * GiB, 8 * GiB, 9 * GiB) == 6 * GiB, "current WDDM usage is subtracted");
    require(native::device_placement_room(14 * GiB, 15 * GiB, 9 * GiB) == 0, "exhausted WDDM budget clamps to zero");
    require(native::device_placement_room(14 * GiB, 0, 0) == 0, "exhausted commit clamps to zero");
    require(native::host_placement_room(12 * GiB, 11 * GiB, 9 * GiB) == 2 * GiB,
            "a fitted GPU preserves commit for host SSD staging");
    require(native::host_placement_room(512 * MiB, 11 * GiB, 9 * GiB) == 512 * MiB,
            "local DRAM bounds the remaining host stage");
    require(native::host_placement_room(12 * GiB, 4 * GiB, 9 * GiB) == 0,
            "oversubscribed device commitment leaves no host allocations");
    uint64_t bytes = MiB;
    require(!native::device_placement_room(bytes, "0001:00:04.0") && bytes == MiB, "PCI domain is not inferred");
    require(!native::device_placement_room(bytes, "0000:00:04.0garbage") && bytes == MiB, "malformed PCI is unavailable");
    job_limit(); // last: the process stays in the job
#endif
    std::printf("ok\n");
    return 0;
}
