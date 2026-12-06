// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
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

    // Bulk write [src, src + bytes) to backing range [offset, offset + bytes) bypassing the OS
    // page cache when supported, while maintaining strict coherency with the mmap view.
    // Falls back cleanly to buffered positional writes with page-cache eviction if needed.
    bool write_direct(size_t offset, const void * src, size_t bytes) noexcept;

    // Bulk read backing range [offset, offset + bytes) into [dst, dst + bytes) bypassing the OS
    // page cache when supported. Flushes any dirty mapped pages in the range first so recent
    // in-place mmap writes are strictly coherent with the direct read.
    bool read_direct(size_t offset, void * dst, size_t bytes) noexcept;

    // Evict OS page-cache residency for whole aligned pages inside [offset, offset + bytes).
    // When dirty is true, flushes modified mapped pages to storage before evicting so live data
    // is never discarded. When dirty is false, evicts clean cached pages only.
    void evict_pages(size_t offset, size_t bytes, bool dirty = false) noexcept;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

} // namespace ssd
