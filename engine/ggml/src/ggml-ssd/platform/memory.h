#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ssd { namespace platform {

// The commit and discard granularity: 4 KiB on x86, 16 KiB on Apple silicon.
size_t page_size();
// The largest page an ordinary heap allocation may land on: Linux's PMD-sized
// transparent huge page (page_size() * page_size() / 8); page_size() on macOS
// and Windows, whose heaps use ordinary pages.
size_t heap_page_size();
// Extra physical headroom kept free when an already-populated room-sized cache
// regrows enabled slots after a shrink. Linux (si_mem_available + watermark
// boost) and macOS (vm_page_free_target + vm_page_filecache_min) already deduct
// kernel reclaim watermarks from ledger availability, so 0 suffices beyond one
// slot. Windows GlobalMemoryStatusEx().ullAvailPhys includes the entire Standby
// List without a working-set watermark; regrowing down to one slot above the
// host-ledger floor triggers working-set trimming on the cache arena and decode
// shrink/regrow thrashing, slowing IoRing buffer probing and page_in refaults.
uint64_t arena_regrow_headroom_bytes();

// Heap blocks with a power-of-two alignment that is a multiple of
// sizeof(void *); nullptr on failure. Release only with aligned_free.
void * aligned_alloc_bytes(size_t alignment, size_t bytes);
void aligned_free(void * p);

// An elastic arena such as the RAM expert cache: address space is reserved
// once, and a slot holds memory and accounting only while it holds data.
//
//   reserve -> [no_hugepage] -> per slot: commit -> [populate] -> use
//                                         -> discard -> commit -> use ...
//   -> release
//
// commit is where Windows charges commit, as the host ledger charges; Linux and
// macOS charge at first touch. discard drops the slot's memory and accounting
// without keeping its contents and gives its pages back to the OS at once, as
// the ledger then measures them free; a discarded slot must be committed again
// before it is touched. Ranges are page aligned, and a discard covers whole units.

// Address space only: the ledger admits each resident slot, so the OS must not
// refuse an arena larger than RAM plus swap. units: the n + 1 bounds of the n
// ranges one discard each gives back (the slots, units[0] = 0 and units[n] =
// bytes), each a page multiple; n = 0 when nothing is discarded. nullptr, with
// the reason in *why.
void * arena_reserve(size_t bytes, const uint64_t * units, size_t n, std::string * why = nullptr);
bool arena_commit(void * p, size_t bytes);
bool arena_discard(void * p, size_t bytes);
// Ordinary pages, so a discard returns exactly one slot (Linux THP).
bool arena_no_hugepage(void * p, size_t bytes);
// Makes every page of a committed range resident before its first use. True
// when the kernel populated it in one call (Linux MADV_POPULATE_WRITE), false
// when it was touched page by page; either way the range is resident.
bool arena_populate(void * begin, size_t bytes);
// Selects a worker count up to max_threads from measured first-touch throughput
// (bytes/s returned by measure(workers, ctx)), descending from max_threads so
// non-contended hardware exits after one half-width check, and probing midpoints
// around any lower peak found under kernel VM contention.
int arena_populate_select_threads(int max_threads, double (*measure)(int, void *), void * ctx);

struct arena_span {
    void * begin;
    size_t bytes;
};

// Populates every committed span in spans using up to max_threads threads.
// On macOS, when max_threads > 4 and the spans total at least 16 GiB, measures
// first-touch scaling on the opening slices of the spans themselves and runs
// the rest at the fastest measured concurrency. Smaller arenas and non-Apple
// platforms run directly in one pass without probe or pool overhead. Writes
// the worker count used for the bulk pass to *out_threads when non-null.
// Returns true iff every slice was populated by a kernel bulk call.
bool arena_populate_parallel(const arena_span * spans, size_t n_spans, int max_threads, size_t * out_threads = nullptr);
// Aborts on failure: the arena handle would be corrupt.
void arena_release(void * p, size_t bytes);

} } // namespace ssd::platform
