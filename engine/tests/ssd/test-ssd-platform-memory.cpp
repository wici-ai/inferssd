// Platform memory layer: aligned blocks and the elastic arena round trip,
// checking that discard returns a slot's charge where each OS accounts it
// (Linux residency, macOS phys_footprint, Windows commit charge).
#include "ggml-ssd/platform/memory.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/mman.h>
#else
#include <sys/mman.h>
#endif

using namespace ssd::platform;

static void require(bool value, const std::string & why) {
    if (!value) { throw std::runtime_error(why); }
}

// Bytes the OS charges for `slot` (Linux) or for the process (macOS, Windows).
static uint64_t charged(const unsigned char * slot, size_t bytes) {
#if defined(_WIN32)
    (void) slot;
    (void) bytes;
    PROCESS_MEMORY_COUNTERS_EX counters = {};
    require(GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
            sizeof(counters)) != 0, "GetProcessMemoryInfo");
    return counters.PrivateUsage;
#elif defined(__APPLE__)
    (void) slot;
    (void) bytes;
    task_vm_info_data_t info = {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    require(task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS,
            "task_info");
    return info.phys_footprint;
#else
    const size_t page = page_size();
    std::vector<unsigned char> resident((bytes + page - 1) / page);
    require(mincore(const_cast<unsigned char *>(slot), bytes, resident.data()) == 0, "mincore");
    uint64_t total = 0;
    for (unsigned char r : resident) { total += (r & 1) ? page : 0; }
    return total;
#endif
}

#if !defined(_WIN32)
// Bytes of [p, p + bytes) resident in this process.
static uint64_t resident(const unsigned char * p, size_t bytes) {
    const size_t page = page_size();
#if defined(__APPLE__)
    std::vector<char> pages((bytes + page - 1) / page);
    require(mincore(reinterpret_cast<caddr_t>(const_cast<unsigned char *>(p)), bytes, pages.data()) == 0, "mincore");
#else
    std::vector<unsigned char> pages((bytes + page - 1) / page);
    require(mincore(const_cast<unsigned char *>(p), bytes, pages.data()) == 0, "mincore");
#endif
    uint64_t total = 0;
    for (auto r : pages) { total += (r & 1) ? page : 0; }
    return total;
}
#endif

static void fill(unsigned char * p, size_t bytes, unsigned seed) {
    for (size_t i = 0; i < bytes; ++i) { p[i] = static_cast<unsigned char>(i * 131 + seed); }
}

static bool holds(const unsigned char * p, size_t bytes, unsigned seed) {
    for (size_t i = 0; i < bytes; ++i) {
        if (p[i] != static_cast<unsigned char>(i * 131 + seed)) { return false; }
    }
    return true;
}

static void test_aligned() {
    const size_t page = page_size();
    require(page >= 4096 && (page & (page - 1)) == 0, "page size is a power of two of at least 4 KiB");
    for (size_t alignment : { sizeof(void *), size_t(64), size_t(4096), page }) {
        auto * p = static_cast<unsigned char *>(aligned_alloc_bytes(alignment, 12345));
        require(p && reinterpret_cast<uintptr_t>(p) % alignment == 0, "aligned to " + std::to_string(alignment));
        fill(p, 12345, 7);
        require(holds(p, 12345, 7), "aligned block holds data");
        aligned_free(p);
    }
}

#if defined(__linux__)
static size_t linux_map_count() {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    size_t count = 0;
    while (std::getline(maps, line)) { ++count; }
    return count;
}
#endif

static void test_arena() {
    const size_t page = page_size(), slot = size_t(32) << 20, slots = 4, bytes = slot * slots;
    const size_t margin = slot / 8; // other allocations of this process during a step
    std::string why;
    std::vector<uint64_t> units(slots + 1);
    for (size_t i = 0; i <= slots; ++i) { units[i] = uint64_t(i) * slot; }
    auto * arena = static_cast<unsigned char *>(arena_reserve(bytes, units.data(), slots, &why));
    require(arena != nullptr, "arena_reserve: " + why);
    require(reinterpret_cast<uintptr_t>(arena) % page == 0, "the arena is page aligned");
    require(arena_no_hugepage(arena, bytes), "arena_no_hugepage");
    unsigned char * a = arena + slot, * b = arena + 2 * slot;

    const uint64_t base = charged(a, slot);
    require(arena_commit(a, slot), "commit a slot");
    fill(a, slot, 1);
    require(holds(a, slot, 1), "a committed slot holds data");
    const uint64_t loaded = charged(a, slot);
    require(loaded >= base + slot - margin, "a written slot is charged");

    require(arena_discard(a, slot), "discard a slot");
    const uint64_t dropped = charged(a, slot);
    std::printf("slot charge: before=%llu written=%llu discarded=%llu (MiB, %s)\n",
                (unsigned long long) (base >> 20), (unsigned long long) (loaded >> 20), (unsigned long long) (dropped >> 20),
#if defined(_WIN32)
                "commit charge"
#elif defined(__APPLE__)
                "phys_footprint"
#else
                "resident"
#endif
                );
    require(dropped + slot - margin <= loaded, "discard returns the slot's charge");
#if !defined(_WIN32)
    // and its pages, at once: none of them stays resident
    require(resident(a, slot) == 0, "discard gives the slot's pages back");
#endif

    require(arena_commit(a, slot), "commit the slot again");
    fill(a, slot, 2);
    require(holds(a, slot, 2), "a recommitted slot holds new data");
    require(charged(a, slot) >= dropped + slot - margin, "a rewritten slot is charged again");

    require(arena_commit(b, slot), "commit a second slot");
    const uint64_t before_populate = charged(b, slot);
    const bool kernel = arena_populate(b, slot);
    const uint64_t populated = charged(b, slot);
    std::printf("populate: %s, %llu MiB\n", kernel ? "kernel" : "touched",
                (unsigned long long) ((populated - before_populate) >> 20));
#if defined(_WIN32)
    (void) populated; // commit charge was taken by arena_commit already
#else
    require(populated >= before_populate + slot - margin, "populate makes the slot resident");
#endif
    require(arena_populate(b, 0), "an empty populate is a no-op");
    fill(b, slot, 3);
    require(holds(b, slot, 3) && holds(a, slot, 2), "slots are independent");
    require(arena_commit(b, 0) && arena_discard(b, 0), "empty ranges are no-ops");

    // Repeated slot discard zeroes pages, keeps adjacent slots intact, and merges VMAs back on Linux.
#if defined(__linux__)
    const size_t maps_before = linux_map_count();
#endif
    for (int round = 0; round < 4; ++round) {
        require(arena_discard(a, slot), "repeated discard");
#if !defined(_WIN32)
        require(resident(a, slot) == 0, "repeated discard left pages resident");
#endif
        require(holds(b, slot, 3), "discard corrupted adjacent slot");
        require(arena_commit(a, slot), "recommit after discard");
        require(a[0] == 0 && a[slot / 2] == 0 && a[slot - 1] == 0, "discarded slot did not read as zero");
        fill(a, slot, unsigned(10 + round));
        require(holds(a, slot, unsigned(10 + round)), "refilled slot holds new data");
    }
#if defined(__linux__)
    require(arena_discard(a, slot), "final discard for VMA merge check");
    require(linux_map_count() <= maps_before + 2, "repeated arena_discard leaked Linux VMAs");
#endif

    arena_release(arena, bytes);
}

static void test_arena_populate_parallel() {
    using namespace ssd::platform;

    // Small thread counts skip probing altogether.
    int calls = 0;
    const auto count_only = [](int, void * raw) -> double {
        ++(*static_cast<int *>(raw));
        return 1.0;
    };
    require(arena_populate_select_threads(1, count_only, &calls) == 1 && calls == 0, "1 thread does not probe");
    require(arena_populate_select_threads(4, count_only, &calls) == 4 && calls == 0, "4 threads do not probe");

    struct curve_ctx {
        std::vector<std::pair<int, double>> bw;
        std::vector<int> probed;
    };
    const auto eval_curve = [](int w, void * raw) -> double {
        auto & c = *static_cast<curve_ctx *>(raw);
        c.probed.push_back(w);
        for (const auto & [k, v] : c.bw) {
            if (k == w) { return v; }
        }
        return 0.0;
    };

    // High-core contention curve (e.g. dual-die Apple Silicon): collapses at 32/16, peaks at 6.
    {
        curve_ctx c{ { {4, 58.0}, {6, 68.0}, {8, 46.0}, {16, 17.0}, {32, 11.0} }, {} };
        require(arena_populate_select_threads(32, eval_curve, &c) == 6, "contention curve picks midpoint peak 6");
        require(c.probed == std::vector<int>({32, 16, 8, 4, 6}), "contention curve descends and refines midpoint");
    }

    // Flat lock-saturated tail: 32 and 16 tie at low bandwidth, still descends to discover peak at 6.
    {
        curve_ctx c{ { {4, 58.0}, {6, 68.0}, {8, 46.0}, {16, 12.0}, {32, 12.0} }, {} };
        require(arena_populate_select_threads(32, eval_curve, &c) == 6, "flat saturated tail picks midpoint peak 6");
        require(c.probed == std::vector<int>({32, 16, 8, 4, 6}), "flat saturated tail does not stop at 16");
    }

    // Scaling curve (e.g. Apple M5 Max): fast-exits after a single half-width check at 9.
    {
        curve_ctx c{ { {4, 62.0}, {9, 72.0}, {18, 79.0} }, {} };
        require(arena_populate_select_threads(18, eval_curve, &c) == 18, "scaling curve keeps all 18 threads");
        require(c.probed == std::vector<int>({18, 9}), "scaling curve fast-exits after two probes");
    }

    // Shallow scaling curve: checks 4 when 18 vs 9 is within 2%, then keeps 18 without midpoint probes.
    {
        curve_ctx c{ { {4, 62.0}, {9, 77.0}, {18, 78.0} }, {} };
        require(arena_populate_select_threads(18, eval_curve, &c) == 18, "shallow scaling curve keeps all 18 threads");
        require(c.probed == std::vector<int>({18, 9, 4}), "shallow scaling curve checks 4 then keeps 18");
    }

    // Mid-range peak on 18 cores: descends to 9, drops at 4, refines both brackets (13 and 6).
    {
        curve_ctx c{ { {4, 62.0}, {6, 75.0}, {9, 86.0}, {13, 89.0}, {18, 60.0} }, {} };
        require(arena_populate_select_threads(18, eval_curve, &c) == 13, "mid-range peak picks upper midpoint 13");
        require(c.probed == std::vector<int>({18, 9, 4, 13, 6}), "mid-range peak refines brackets around 9");
    }

    // Mild contention on 14 cores (e.g. M4 Pro): peaks at midpoint 5.
    {
        curve_ctx c{ { {4, 77.0}, {5, 79.0}, {7, 76.0}, {14, 73.0} }, {} };
        require(arena_populate_select_threads(14, eval_curve, &c) == 5, "mild contention picks midpoint 5");
        require(c.probed == std::vector<int>({14, 7, 4, 5}), "mild contention descends and refines midpoint");
    }

    // Multi-span parallel populate makes every page resident across disjoint spans.
    const size_t page = page_size();
    const size_t slot = ((size_t(8) << 20) + page - 1) & ~(page - 1);
    const uint64_t units[] = { 0, slot, 2 * slot, 3 * slot };
    const size_t bytes = size_t(units[3]);
    std::string why;
    auto * arena = static_cast<uint8_t *>(arena_reserve(bytes, units, 3, &why));
    require(arena != nullptr, why.c_str());
    (void) arena_no_hugepage(arena, bytes);
    require(arena_commit(arena, slot) && arena_commit(arena + 2 * slot, slot), "commit disjoint spans");
    const arena_span spans[] = { { arena, slot }, { arena + 2 * slot, slot } };
    size_t used = 0;
    (void) arena_populate_parallel(spans, 2, 4, &used);
    require(used >= 1 && used <= 4, "parallel populate reports used workers");
#if !defined(_WIN32)
    require(resident(arena, slot) == slot, "first span fully resident");
    require(resident(arena + slot, slot) == 0, "uncommitted middle span untouched");
    require(resident(arena + 2 * slot, slot) == slot, "second span fully resident");
#endif
    arena_release(arena, bytes);
}

int main() {
    try {
        test_aligned();
        test_arena();
        test_arena_populate_parallel();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("ssd platform memory: OK\n");
    return 0;
}
