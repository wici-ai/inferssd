// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace ssd {

// A private, zero-filled temporary file mapping with OS page-cache governance and
// Direct I/O bulk transfer support. The file's disk space is reserved before mapping;
// creating the mapping does not fault in its pages.
class kv_backing {
public:
    kv_backing(const std::filesystem::path & directory, size_t bytes);
    ~kv_backing();

    kv_backing(const kv_backing &) = delete;
    kv_backing & operator=(const kv_backing &) = delete;

    // Minimum byte alignment for disjoint per-layer regions (max of OS page size and 4096).
    // Safe to call before constructing a kv_backing instance when laying out layer offsets.
    static size_t alignment() noexcept;

    void * data() const noexcept;
    size_t size() const noexcept;

    // Effective page / direct-I/O alignment for this backing instance (>= alignment()).
    size_t page_alignment() const noexcept;

    // True when bulk Direct I/O cache bypass is active on this backing
    // (O_DIRECT on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING reads + flushed/trimmed writes on Windows).
    bool is_direct_io() const noexcept;

    // True when page-cache bypass is enabled on the backing descriptor/handle.
    bool is_nocache() const noexcept;

    // Returns true when [ptr, ptr + bytes) falls within [data(), data() + size()).
    // When out_offset is non-null and true is returned, stores byte offset from data().
    bool contains(const void * ptr, size_t bytes, size_t * out_offset = nullptr) const noexcept;

    // Name of the active async direct-read ring backend once initialized ("io_uring",
    // "pool_ring", "ioring", "overlapped", or "sync"), or "uninitialized" beforehand.
    const char * async_backend_name() const noexcept;

    // Flush dirty mapped pages covering [offset, offset + bytes) (and invalidate Linux page cache
    // or call FlushFileBuffers once on Windows) so subsequent read_direct / begin_read_direct calls
    // with already_flushed = true are strictly coherent without repeating per-chunk flushes.
    bool flush_for_direct_read(size_t offset, size_t bytes) noexcept;

    // Bulk write [src, src + bytes) to backing range [offset, offset + bytes) bypassing the OS
    // page cache when supported, while maintaining strict coherency with the mmap view.
    // When already_flushed is true, caller guarantees covering mapped pages were already flushed
    // and evicted (avoiding repeated pre-write msync/fadvise on multi-chunk writes).
    // Falls back cleanly to buffered positional writes with page-cache eviction if needed.
    bool write_direct(size_t offset, const void * src, size_t bytes, bool already_flushed = false) noexcept;

    // Zero backing range [offset, offset + bytes) without bloating OS page cache.
    // On Linux uses fallocate(FALLOC_FL_ZERO_RANGE | FALLOC_FL_KEEP_SIZE) over the aligned
    // interior (preserving disk reservation in O(1) metadata time) with a 4 MiB aligned
    // write_direct fallback; on macOS uses a single pre/post flush with 4 MiB F_NOCACHE writes;
    // on Windows zeroes coherently through the mapped view in 4 MiB flushed/trimmed chunks.
    bool zero_direct(size_t offset, size_t bytes) noexcept;

    // Bulk read backing range [offset, offset + bytes) into [dst, dst + bytes) bypassing the OS
    // page cache when supported. When already_flushed is false, flushes any dirty mapped pages in
    // the range first so recent in-place mmap writes are strictly coherent with the direct read.
    // Large aligned reads (>= 2 MiB) execute in parallel through ssd::io::read_ring.
    bool read_direct(size_t offset, void * dst, size_t bytes, bool already_flushed = false) noexcept;

    // Begin an asynchronous direct read of [offset, offset + bytes) into [dst, dst + bytes) via
    // ssd::io::read_ring. Returns a non-zero token for wait_read_direct(), or 0 on invalid args.
    // Caller must keep [dst, dst + bytes) valid until wait_read_direct(token) returns.
    uint64_t begin_read_direct(size_t offset, void * dst, size_t bytes, bool already_flushed = false) noexcept;

    // Wait for an asynchronous read created by begin_read_direct(token). Returns true iff all
    // requested bytes were read coherently into dst. Each non-zero token must be waited once.
    bool wait_read_direct(uint64_t token) noexcept;

    // Evict OS page-cache residency for whole aligned pages inside [offset, offset + bytes).
    // When dirty is true, flushes modified mapped pages to storage before evicting so live data
    // is never discarded. When dirty is false, evicts clean cached pages only.
    void evict_pages(size_t offset, size_t bytes, bool dirty = false) noexcept;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

} // namespace ssd
