#include "memory.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ssd { namespace platform {

size_t page_size() {
    static const size_t value = [] {
#if defined(_WIN32)
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return size_t(info.dwPageSize);
#else
        return size_t(sysconf(_SC_PAGESIZE));
#endif
    }();
    return value;
}

size_t heap_page_size() {
#if defined(__linux__)
    return page_size() * (page_size() / sizeof(uint64_t));
#else
    return page_size();
#endif
}

uint64_t arena_regrow_headroom_bytes() {
#if defined(_WIN32)
    // Keep 256 MiB above the host-ledger floor when regrowing an active cache
    // so Windows retains standby/working-set headroom instead of trimming cache
    // arena pages (measured transition between ~120 MiB and ~240 MiB surplus).
    return 256ull << 20;
#else
    return 0;
#endif
}

void * aligned_alloc_bytes(size_t alignment, size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void * p = nullptr;
    return posix_memalign(&p, alignment, bytes) == 0 ? p : nullptr;
#endif
}

void aligned_free(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void * arena_reserve(size_t bytes, const uint64_t * units, size_t n, std::string * why) {
#if defined(_WIN32)
    (void) units;
    (void) n;
    void * p = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (!p && why) {
        const DWORD error = GetLastError();
        *why = "VirtualAlloc reserve failed: error " + std::to_string(error);
    }
    return p;
#else
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        const int error = errno;
        if (why) { *why = std::string("mmap: ") + std::strerror(error); }
        return nullptr;
    }
#if defined(__APPLE__)
    // Every unit its own VM object, which a discard replaces whole: a fresh mapping over part of one object frees
    // only some of that part's pages at once and keeps the rest out of phys_footprint until the object goes.
    bool whole = units && n && units[0] == 0 && units[n] == bytes;
    for (size_t i = 0; whole && i < n; ++i) {
        whole = units[i + 1] > units[i] && units[i] % page_size() == 0 && units[i + 1] % page_size() == 0;
    }
    if (whole) {
        for (size_t i = 0; i < n; ++i) {
            const size_t at = size_t(units[i]), unit = size_t(units[i + 1] - units[i]);
            if (mmap(static_cast<char *>(p) + at, unit, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED) {
                const int error = errno;
                munmap(p, bytes);
                if (why) { *why = std::string("mmap unit: ") + std::strerror(error); }
                return nullptr;
            }
        }
    }
#else
    (void) units;
    (void) n;
#endif
    return p;
#endif
}

bool arena_commit(void * p, size_t bytes) {
    if (!bytes) { return true; }
#if defined(_WIN32)
    return VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    (void) p; // first touch charges
    return true;
#endif
}

bool arena_discard(void * p, size_t bytes) {
    if (!bytes) { return true; } // VirtualFree would read 0 as the whole region
#if defined(_WIN32)
    return VirtualFree(p, bytes, MEM_DECOMMIT) != 0;
#elif defined(__APPLE__)
    // A fresh mapping over the unit (arena_reserve): its object goes, and its pages are free at once. Reusable pages
    // (MADV_FREE_REUSABLE) would leave phys_footprint but stay resident, and the kernel compresses other memory
    // before it takes them.
    return mmap(p, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) !=
        MAP_FAILED;
#elif defined(__linux__)
    // Replacing the mapping tears down the VMA (MMU_NOTIFY_UNMAP) instead of only zapping PTEs
    // (MMU_NOTIFY_CLEAR). On Linux GPU drivers with deferred MMU-notifier userptr cleanup, MADV_DONTNEED
    // returns 0 and clears residency transiently before the driver's restore worker asynchronously re-faults
    // zero pages back into the intact VMA. Reapplying MADV_NOHUGEPAGE merges the VMA back with adjacent slots.
    const size_t page = page_size();
    if (reinterpret_cast<uintptr_t>(p) % page != 0 || bytes % page != 0) {
        return madvise(p, bytes, MADV_DONTNEED) == 0;
    }
    if (mmap(p, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) ==
            MAP_FAILED) {
        return false;
    }
    (void) madvise(p, bytes, MADV_NOHUGEPAGE);
    return true;
#else
    return madvise(p, bytes, MADV_DONTNEED) == 0;
#endif
}

bool arena_no_hugepage(void * p, size_t bytes) {
#if defined(__linux__)
    return madvise(p, bytes, MADV_NOHUGEPAGE) == 0;
#else
    (void) p;
    (void) bytes;
    return true;
#endif
}

bool arena_populate(void * begin, size_t bytes) {
    if (!bytes) { return true; }
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    if (madvise(begin, bytes, MADV_POPULATE_WRITE) == 0) { return true; }
#endif
    auto * data = static_cast<volatile char *>(begin);
    const size_t page = page_size();
    for (size_t at = 0; at < bytes; at += page) { data[at] = 0; }
    return false;
}

int arena_populate_select_threads(int max_threads, double (*measure)(int, void *), void * ctx) {
    if (max_threads <= 4 || !measure) {
        return std::max(1, max_threads);
    }

    // Probe from full concurrency downward so non-contended hardware (e.g. Apple M5 Max)
    // runs the first probe at full speed and exits after a single half-width comparison.
    int best_w = max_threads;
    double best_bw = measure(max_threads, ctx);
    if (best_bw <= 0.0) {
        return max_threads;
    }

    // 2% exceeds normal per-window jitter on 256+ MiB slices (~3.5+ ms on M5 Max);
    // an 8% drop signals descending past the contention-free throughput band.
    constexpr double scale_margin = 1.02;
    constexpr double drop_ratio   = 0.92;

    struct sample {
        int w;
        double bw;
    };
    std::vector<sample> samples;
    samples.push_back({ max_threads, best_bw });

    int cur = std::max(4, max_threads / 2);
    while (cur < samples.back().w) {
        const double bw = measure(cur, ctx);
        samples.push_back({ cur, bw });
        if (bw > best_bw) {
            best_bw = bw;
            best_w = cur;
        }
        // Fast-exit when full concurrency beats half concurrency by >2% (no VM contention).
        if (samples.size() == 2 && samples[0].bw > bw * scale_margin) {
            return max_threads;
        }
        // Stop descending once fewer workers lose >8% to under-parallelism.
        if (best_bw > 0.0 && bw < best_bw * drop_ratio) {
            break;
        }
        if (cur <= 4) {
            break;
        }
        cur = std::max(4, cur / 2);
    }

    // Refine the bracket around a lower peak with midpoint probes (e.g. 6 between 4 and 8).
    if (best_w < max_threads) {
        const int peak_w = best_w;
        size_t peak_idx = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            if (samples[i].w == peak_w) {
                peak_idx = i;
                break;
            }
        }
        auto probe_mid = [&](int lo, int hi) {
            const int mid = lo + (hi - lo) / 2;
            if (mid > lo && mid < hi) {
                const double mid_bw = measure(mid, ctx);
                if (mid_bw > best_bw) {
                    best_bw = mid_bw;
                    best_w = mid;
                }
            }
        };
        if (peak_idx > 0) {
            probe_mid(peak_w, samples[peak_idx - 1].w);
        }
        if (peak_idx + 1 < samples.size()) {
            probe_mid(samples[peak_idx + 1].w, peak_w);
        }
    }

    return best_bw > 0.0 ? best_w : max_threads;
}

namespace {

void populate_slice(const arena_span * spans, size_t n_spans, size_t total_bytes, size_t page,
        size_t worker, size_t workers, std::atomic<bool> & touched) {
    const size_t total_pages = (total_bytes + page - 1) / page;
    const size_t p0 = total_pages * worker / workers;
    const size_t p1 = total_pages * (worker + 1) / workers;
    const size_t lo = std::min(total_bytes, p0 * page);
    const size_t hi = std::min(total_bytes, p1 * page);
    if (hi <= lo) { return; }

    size_t off = 0;
    for (size_t i = 0; i < n_spans && off < hi; ++i) {
        const size_t end = off + spans[i].bytes;
        if (end > lo) {
            const size_t a = std::max(lo, off);
            const size_t b = std::min(hi, end);
            char * ptr = static_cast<char *>(spans[i].begin) + (a - off);
            if (!arena_populate(ptr, b - a)) {
                touched.store(true, std::memory_order_relaxed);
            }
        }
        off = end;
    }
}

#if defined(__APPLE__)
struct populate_pool {
    const size_t page;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    const arena_span * chunk = nullptr;
    size_t n_chunk = 0;
    size_t chunk_bytes = 0;
    size_t active_workers = 0;
    std::atomic<size_t> remaining{0};
    uint64_t generation = 0;
    bool stop = false;
    bool stop_after_work = false;
    std::atomic<bool> touched{false};

    explicit populate_pool(size_t page_bytes) : page(page_bytes) {}

    ~populate_pool() {
        shutdown();
    }

    void shutdown() {
        if (threads.empty()) { return; }
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : threads) {
            if (t.joinable()) { t.join(); }
        }
        threads.clear();
    }

    size_t grow(size_t target_workers) {
        const size_t target_helpers = target_workers > 1 ? target_workers - 1 : 0;
        if (threads.size() < target_helpers) {
            const uint64_t initial_gen = generation;
            try {
                threads.reserve(target_helpers);
                while (threads.size() < target_helpers) {
                    const size_t id = threads.size() + 1;
                    threads.emplace_back([this, id, initial_gen]() {
                        uint64_t seen = initial_gen;
                        for (;;) {
                            size_t active = 0;
                            const arena_span * spans = nullptr;
                            size_t n_spans = 0;
                            size_t total_bytes = 0;
                            bool exit_after = false;
                            {
                                std::unique_lock<std::mutex> lock(mutex);
                                cv_work.wait(lock, [&] {
                                    return stop || (generation != seen && (id < active_workers || stop_after_work));
                                });
                                if (stop) { return; }
                                seen = generation;
                                exit_after = stop_after_work;
                                if (id >= active_workers) {
                                    if (exit_after) { return; }
                                    continue;
                                }
                                active = active_workers;
                                spans = chunk;
                                n_spans = n_chunk;
                                total_bytes = chunk_bytes;
                            }
                            populate_slice(spans, n_spans, total_bytes, page, id, active, touched);
                            if (exit_after) {
                                return;
                            }
                            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                std::lock_guard<std::mutex> lock(mutex);
                                cv_done.notify_one();
                            }
                        }
                    });
                }
            } catch (...) {}
        }
        return std::min(target_workers, threads.size() + 1);
    }

    size_t run(const arena_span * spans, size_t n_spans, size_t total_bytes, size_t requested_workers,
               bool final_pass = false) {
        const size_t workers = std::max<size_t>(1, grow(requested_workers));
        if (workers == 1) {
            populate_slice(spans, n_spans, total_bytes, page, 0, 1, touched);
            if (final_pass) { shutdown(); }
            return 1;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            chunk = spans;
            n_chunk = n_spans;
            chunk_bytes = total_bytes;
            active_workers = workers;
            stop_after_work = final_pass;
            if (!final_pass) {
                remaining.store(workers - 1, std::memory_order_relaxed);
            }
            ++generation;
        }
        cv_work.notify_all();
        populate_slice(spans, n_spans, total_bytes, page, 0, workers, touched);
        if (final_pass) {
            for (auto & t : threads) {
                if (t.joinable()) { t.join(); }
            }
            threads.clear();
        } else {
            std::unique_lock<std::mutex> lock(mutex);
            cv_done.wait(lock, [&] { return remaining.load(std::memory_order_acquire) == 0; });
        }
        return workers;
    }
};

struct span_cursor {
    const arena_span * spans;
    size_t n_spans;
    size_t index = 0;
    size_t offset = 0;

    size_t take(size_t max_bytes, std::vector<arena_span> & out) {
        out.clear();
        size_t taken = 0;
        while (index < n_spans && taken < max_bytes) {
            const size_t avail = spans[index].bytes - offset;
            if (avail == 0) {
                ++index;
                offset = 0;
                continue;
            }
            const size_t step = std::min(avail, max_bytes - taken);
            out.push_back({ static_cast<char *>(spans[index].begin) + offset, step });
            offset += step;
            taken += step;
            if (offset == spans[index].bytes) {
                ++index;
                offset = 0;
            }
        }
        return taken;
    }
};
#endif

} // namespace

bool arena_populate_parallel(const arena_span * spans, size_t n_spans, int max_threads, size_t * out_threads) {
    size_t total_bytes = 0;
    for (size_t i = 0; i < n_spans; ++i) {
        total_bytes += spans[i].bytes;
    }
    if (total_bytes == 0) {
        if (out_threads) { *out_threads = 1; }
        return true;
    }

    const size_t page = page_size();
    const size_t total_pages = (total_bytes + page - 1) / page;
    const size_t max_workers = std::min<size_t>(size_t(std::max(1, max_threads)), std::max<size_t>(1, total_pages));

#if defined(__APPLE__)
    // Amortization & per-slot Mach VM object geometry:
    // - On macOS each cache slot is a separate mmap VMA (~14-16 MiB in production MoE caches).
    //   Sizing each probe window to at least 16 MiB per worker (256-288 MiB) ensures workers fault
    //   distinct Mach VM objects just as they do during the multi-GiB bulk pass, preventing false
    //   per-object lock contention that occurs with smaller windows.
    // - 16 MiB warmup pipelines helper-thread startup (no separate ready barrier) and primes VM state.
    // - At >= 16 GiB, fast-exit touches one half-width window (~1.8% of 16 GiB, ~0.3 ms delta out of
    //   >210 ms), while the bulk pass joins workers directly on exit with no extra teardown wakeup.
    //   Smaller arenas (< 16 GiB) run directly in one pass with zero probe or pool overhead.
    constexpr size_t probe_min_arena = size_t(16) << 30;
    constexpr size_t warmup_bytes    = size_t(16) << 20;
    if (max_workers > 4 && total_bytes >= probe_min_arena) {
        populate_pool pool(page);
        const size_t pool_workers = std::max<size_t>(1, pool.grow(max_workers));
        const size_t target_probe = std::min<size_t>(
            size_t(288) << 20,
            std::max<size_t>(size_t(256) << 20, pool_workers * (size_t(16) << 20)));
        const size_t probe_bytes = std::max(page, std::min(target_probe, (total_bytes / 16) & ~(page - 1)));
        span_cursor cursor{ spans, n_spans };
        std::vector<arena_span> slice;
        slice.reserve(n_spans);

        // Warm up Mach VM object / page-table state and pipeline worker boot at full concurrency.
        const size_t warm = cursor.take(warmup_bytes, slice);
        if (warm > 0) { pool.run(slice.data(), slice.size(), warm, pool_workers); }

        struct probe_state {
            populate_pool & pool;
            span_cursor & cursor;
            std::vector<arena_span> & slice;
            size_t probe_bytes;
        } state{ pool, cursor, slice, probe_bytes };

        const auto measure = [](int w, void * raw) -> double {
            auto & st = *static_cast<probe_state *>(raw);
            const size_t got = st.cursor.take(st.probe_bytes, st.slice);
            if (got == 0) { return 0.0; }
            const auto t0 = std::chrono::steady_clock::now();
            st.pool.run(st.slice.data(), st.slice.size(), got, size_t(std::max(1, w)));
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return sec > 0.0 ? double(got) / sec : 0.0;
        };

        const size_t best_workers = size_t(arena_populate_select_threads(int(pool_workers), measure, &state));
        const size_t rest = cursor.take(total_bytes, slice);
        size_t used = best_workers;
        if (rest > 0) {
            used = pool.run(slice.data(), slice.size(), rest, best_workers, /*final_pass=*/true);
        }
        if (out_threads) { *out_threads = used; }
        return !pool.touched.load(std::memory_order_relaxed);
    }
#endif

    // Direct single-pass path for Linux, Windows, and macOS arenas below the probe crossover:
    // no worker pool, one start gate.
    std::atomic<bool> touched{false};
    if (max_workers == 1) {
        populate_slice(spans, n_spans, total_bytes, page, 0, 1, touched);
        if (out_threads) { *out_threads = 1; }
        return !touched.load(std::memory_order_relaxed);
    }
    // No worker pages anything in until all of them exist: creating a thread maps its stack, which waits for the
    // process's memory map lock, and on Linux a worker holds that lock for as long as it populates.
    std::mutex mutex;
    std::condition_variable cv;
    bool open = false;
    std::vector<std::thread> workers;
    workers.reserve(max_workers - 1);
    size_t started = 1;
    try {
        for (; started < max_workers; ++started) {
            workers.emplace_back([&, started]() {
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock, [&] { return open; });
                }
                populate_slice(spans, n_spans, total_bytes, page, started, max_workers, touched);
            });
        }
    } catch (...) {}
    {
        std::lock_guard<std::mutex> lock(mutex);
        open = true;
    }
    cv.notify_all();
    for (size_t w = started; w < max_workers; ++w) {
        populate_slice(spans, n_spans, total_bytes, page, w, max_workers, touched);
    }
    populate_slice(spans, n_spans, total_bytes, page, 0, max_workers, touched);
    for (auto & t : workers) { t.join(); }
    if (out_threads) { *out_threads = started; }
    return !touched.load(std::memory_order_relaxed);
}

void arena_release(void * p, size_t bytes) {
    if (!p) { return; }
#if defined(_WIN32)
    (void) bytes;
    const bool released = VirtualFree(p, 0, MEM_RELEASE) != 0;
#else
    const bool released = munmap(p, bytes) == 0;
#endif
    if (!released) {
        std::fprintf(stderr, "[ssd_platform] cannot release arena; aborting\n");
        std::abort();
    }
}

} } // namespace ssd::platform
