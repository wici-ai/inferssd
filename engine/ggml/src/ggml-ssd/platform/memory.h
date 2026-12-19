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
// The most threads that populate an arena faster together than fewer do.
int arena_populate_threads();
// Aborts on failure: the arena handle would be corrupt.
void arena_release(void * p, size_t bytes);

} } // namespace ssd::platform
