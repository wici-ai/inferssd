// SPDX-License-Identifier: Apache-2.0
#include "kv-backing.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <atomic>
#include <chrono>
#include <malloc.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#endif

namespace ssd {

namespace {

constexpr size_t k_max_bounce_bytes = size_t(4) << 20; // 4 MiB reusable aligned bounce buffer

size_t system_page_size() noexcept {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const size_t ps = info.dwPageSize ? size_t(info.dwPageSize) : 4096;
#else
    const long ps_long = sysconf(_SC_PAGESIZE);
    const size_t ps = ps_long > 0 ? size_t(ps_long) : 4096;
#endif
    return std::max<size_t>(ps, 4096);
}

inline size_t align_down(size_t value, size_t align) noexcept {
    return value & ~(align - 1);
}

inline size_t align_up(size_t value, size_t align) noexcept {
    return (value + align - 1) & ~(align - 1);
}

#ifdef _WIN32

bool win_pread_exact(HANDLE handle, void * buffer, size_t bytes, uint64_t offset) noexcept {
    if (bytes == 0) {
        return true;
    }
    struct scoped_event {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~scoped_event() {
            if (h) { CloseHandle(h); }
        }
    } ev;
    if (!ev.h) {
        return false;
    }

    auto * ptr = static_cast<uint8_t *>(buffer);
    size_t done = 0;
    while (done < bytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes - done, size_t(64) << 20));
        OVERLAPPED ov{};
        const uint64_t pos = offset + uint64_t(done);
        ov.Offset     = static_cast<DWORD>(pos & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        ov.hEvent     = ev.h;
        ResetEvent(ev.h);

        const BOOL ok = ReadFile(handle, ptr + done, chunk, nullptr, &ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            return false;
        }
        DWORD transferred = 0;
        if (!GetOverlappedResult(handle, &ov, &transferred, TRUE) || transferred == 0) {
            return false;
        }
        done += size_t(transferred);
    }
    return true;
}

#else

bool pread_exact_fd(int fd, void * dst, size_t bytes, size_t offset) noexcept {
    auto * out = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < bytes) {
        // Cap per-call size at 1 GiB (macOS rejects > INT_MAX; Linux caps at ~2 GiB).
        const size_t chunk = std::min<size_t>(bytes - done, size_t(1) << 30);
        const ssize_t n = ::pread(fd, out + done, chunk, off_t(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += size_t(n);
    }
    return true;
}

bool pwrite_exact_fd(int fd, const void * src, size_t bytes, size_t offset) noexcept {
    const auto * in = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min<size_t>(bytes - done, size_t(1) << 30);
        const ssize_t n = ::pwrite(fd, in + done, chunk, off_t(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        done += size_t(n);
    }
    return true;
}

#endif

} // namespace

struct kv_backing::impl {
    void * address       = nullptr;
    size_t logical_bytes = 0;
    size_t alloc_bytes   = 0;
    size_t page_size     = 4096;
    size_t direct_align  = 4096;
    bool   direct_io     = false;
    bool   nocache       = false;

    std::mutex bounce_mutex;
    void * bounce_buf = nullptr;
    size_t bounce_cap = 0;

#ifdef _WIN32
    HANDLE file        = INVALID_HANDLE_VALUE;
    HANDLE direct_file = INVALID_HANDLE_VALUE;
    HANDLE mapping     = nullptr;

    ~impl() {
        if (bounce_buf) { _aligned_free(bounce_buf); }
        if (address) { UnmapViewOfFile(address); }
        if (mapping) { CloseHandle(mapping); }
        if (direct_file != INVALID_HANDLE_VALUE) { CloseHandle(direct_file); }
        if (file != INVALID_HANDLE_VALUE) { CloseHandle(file); }
    }
#else
    int file        = -1;
    int direct_file = -1; // companion O_DIRECT fd on Linux; -1 on macOS (F_NOCACHE is set on `file`)

    ~impl() {
        if (bounce_buf) { std::free(bounce_buf); }
        if (address) { munmap(address, alloc_bytes); }
        if (direct_file >= 0) { close(direct_file); }
        if (file >= 0) { close(file); }
    }
#endif

    void * ensure_bounce_locked(size_t need_bytes) noexcept {
        const size_t align = std::max<size_t>(direct_align, 4096);
        const size_t target = std::min<size_t>(k_max_bounce_bytes, std::max<size_t>(align, align_up(need_bytes, align)));
        if (bounce_buf && bounce_cap >= target) {
            return bounce_buf;
        }
        void * next = nullptr;
#ifdef _WIN32
        next = _aligned_malloc(target, align);
        if (!next) {
            return bounce_buf;
        }
        if (bounce_buf) { _aligned_free(bounce_buf); }
#else
        if (posix_memalign(&next, align, target) != 0 || !next) {
            return bounce_buf;
        }
        if (bounce_buf) { std::free(bounce_buf); }
#endif
        bounce_buf = next;
        bounce_cap = target;
        return bounce_buf;
    }

    // Flush any dirty mapped pages in page-aligned [page_start, page_start + page_len) to storage
    // and evict the range from the OS page cache so Direct I/O and mmap remain strictly coherent.
    void flush_and_evict_covering(size_t page_start, size_t page_len) noexcept {
        if (page_len == 0 || !address) {
            return;
        }
        auto * base = static_cast<uint8_t *>(address) + page_start;
#if defined(__linux__)
        (void) msync(base, page_len, MS_SYNC);
        (void) madvise(base, page_len, MADV_DONTNEED);
        (void) posix_fadvise(file, off_t(page_start), off_t(page_len), POSIX_FADV_DONTNEED);
#elif defined(__APPLE__)
        (void) msync(base, page_len, MS_SYNC | MS_INVALIDATE);
#elif defined(_WIN32)
        (void) FlushViewOfFile(base, page_len);
        (void) VirtualUnlock(base, page_len);
#else
        (void) msync(base, page_len, MS_SYNC);
        (void) madvise(base, page_len, MADV_DONTNEED);
#endif
    }

    // Flush dirty mapped pages in page-aligned [page_start, page_start + page_len) to storage
    // without forcing eviction of unrelated resident bytes.
    void flush_covering(size_t page_start, size_t page_len) noexcept {
        if (page_len == 0 || !address) {
            return;
        }
        auto * base = static_cast<uint8_t *>(address) + page_start;
#if defined(_WIN32)
        (void) FlushViewOfFile(base, page_len);
#else
        (void) msync(base, page_len, MS_SYNC);
#endif
    }
};

static std::runtime_error backing_error(const std::filesystem::path & directory,
        const char * operation, int error) {
#ifdef _WIN32
    const std::error_code code(error, std::system_category());
#else
    const std::error_code code(error, std::generic_category());
#endif
    return std::runtime_error("SSD-backed KV cache: " + std::string(operation) + " in '" +
        directory.u8string() + "': " + code.message() +
        ". Use a writable local SSD directory with enough free space for the entire KV cache.");
}

size_t kv_backing::alignment() noexcept {
    return system_page_size();
}

kv_backing::kv_backing(const std::filesystem::path & directory, size_t bytes) : pimpl(new impl) {
    if (!bytes) { throw std::invalid_argument("SSD-backed KV cache: mapping size must be positive"); }
    pimpl->logical_bytes = bytes;
    pimpl->page_size     = system_page_size();

#ifdef _WIN32
    pimpl->direct_align = 4096;
    if (bytes > size_t(std::numeric_limits<LONGLONG>::max()) - pimpl->page_size) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    static std::atomic<unsigned long long> next{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path created_path;
    for (int attempt = 0; attempt < 128; ++attempt) {
        const auto path = directory / ("inferssd-kv-" + std::to_string(GetCurrentProcessId()) + "-" +
            std::to_string(stamp) + "-" + std::to_string(next.fetch_add(1)) + ".tmp");
        // Omit FILE_ATTRIBUTE_TEMPORARY (which instructs Windows Cache Manager to keep pages
        // resident in RAM aggressively); use FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_DELETE_ON_CLOSE
        // with shared access so we can attach a companion FILE_FLAG_NO_BUFFERING handle.
        pimpl->file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
            CREATE_NEW, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (pimpl->file != INVALID_HANDLE_VALUE) {
            created_path = path;
            break;
        }
        const DWORD error = GetLastError();
        if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS) {
            throw backing_error(directory, "cannot create a private temporary backing file", int(error));
        }
    }
    if (pimpl->file == INVALID_HANDLE_VALUE) {
        throw backing_error(directory, "cannot create a unique backing file", ERROR_FILE_EXISTS);
    }

    // Best-effort companion unbuffered read handle for Direct I/O bulk restore.
    // Writes stay on the coherent mapped view (flushed and trimmed in bounded chunks)
    // because Windows cannot purge active MapViewOfFile pages on non-cached WriteFile.
    HANDLE dh = CreateFileW(created_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (dh != INVALID_HANDLE_VALUE) {
        size_t sector = 4096;
#if _WIN32_WINNT >= 0x0602
        FILE_STORAGE_INFO storage_info{};
        if (GetFileInformationByHandleEx(dh, FileStorageInfo, &storage_info, sizeof(storage_info))) {
            const size_t reported = std::max<size_t>(
                storage_info.LogicalBytesPerSector,
                storage_info.PhysicalBytesPerSectorForAtomicity);
            if (reported > sector && (reported & (reported - 1)) == 0 && reported <= 65536) {
                sector = reported;
            }
        }
#endif
        pimpl->direct_file  = dh;
        pimpl->direct_align = sector;
        pimpl->direct_io    = true;
        pimpl->nocache      = true;
    }

    const size_t effective_align = std::max(pimpl->page_size, pimpl->direct_align);
    if (bytes > size_t(std::numeric_limits<LONGLONG>::max()) - effective_align) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    pimpl->alloc_bytes = align_up(bytes, effective_align);

    FILE_ALLOCATION_INFO allocation{};
    allocation.AllocationSize.QuadPart = LONGLONG(pimpl->alloc_bytes);
    if (!SetFileInformationByHandle(pimpl->file, FileAllocationInfo, &allocation, sizeof(allocation))) {
        throw backing_error(directory, "cannot reserve disk space", int(GetLastError()));
    }
    LARGE_INTEGER end{};
    end.QuadPart = LONGLONG(pimpl->alloc_bytes);
    if (!SetFilePointerEx(pimpl->file, end, nullptr, FILE_BEGIN) || !SetEndOfFile(pimpl->file)) {
        throw backing_error(directory, "cannot set the backing file size", int(GetLastError()));
    }
    // Explicitly guarantee zero contents without touching the future mapped pages.
    // SetFileValidData must not be used: it can expose uninitialized disk contents.
    FILE_ZERO_DATA_INFORMATION zero{};
    zero.BeyondFinalZero.QuadPart = LONGLONG(pimpl->alloc_bytes);
    DWORD returned = 0;
    if (!DeviceIoControl(pimpl->file, FSCTL_SET_ZERO_DATA, &zero, sizeof(zero),
            nullptr, 0, &returned, nullptr)) {
        throw backing_error(directory, "cannot zero the backing file", int(GetLastError()));
    }
    FILE_STANDARD_INFO info{};
    if (!GetFileInformationByHandleEx(pimpl->file, FileStandardInfo, &info, sizeof(info))) {
        throw backing_error(directory, "cannot verify reserved disk space", int(GetLastError()));
    }
    if (info.AllocationSize.QuadPart < LONGLONG(pimpl->alloc_bytes)) {
        throw std::runtime_error("SSD-backed KV cache: backing file is not fully allocated; "
            "use an uncompressed, non-sparse local SSD directory");
    }
    pimpl->mapping = CreateFileMappingW(pimpl->file, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (!pimpl->mapping) {
        throw backing_error(directory, "cannot create the shared file mapping", int(GetLastError()));
    }
    pimpl->address = MapViewOfFile(pimpl->mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, pimpl->alloc_bytes);
    if (!pimpl->address) {
        throw backing_error(directory, "cannot map the backing file", int(GetLastError()));
    }
#else
    if (bytes > size_t(std::numeric_limits<off_t>::max()) - pimpl->page_size) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    auto name = (directory / "inferssd-kv-XXXXXX").string();
    std::vector<char> path(name.begin(), name.end());
    path.push_back('\0');
    pimpl->file = mkstemp(path.data()); // private mode 0600, exclusive creation
    if (pimpl->file < 0) { throw backing_error(directory, "cannot create a private backing file", errno); }
    if (fcntl(pimpl->file, F_SETFD, FD_CLOEXEC) == -1) {
        const int error = errno;
        unlink(path.data());
        throw backing_error(directory, "cannot protect the backing descriptor", error);
    }

#if defined(__linux__)
    // Open companion O_DIRECT descriptor BEFORE unlinking the path so both fds share the
    // exact same private anonymous inode with zero path exposure after unlink().
    // Filesystems without O_DIRECT (e.g. tmpfs) return EINVAL and degrade gracefully.
    pimpl->direct_align = 4096;
    {
        const int dfd = ::open(path.data(), O_RDWR | O_DIRECT | O_CLOEXEC | O_NOFOLLOW);
        if (dfd >= 0) {
            struct stat st_main{};
            struct stat st_dir{};
            if (fstat(pimpl->file, &st_main) == 0 && fstat(dfd, &st_dir) == 0 &&
                st_main.st_dev == st_dir.st_dev && st_main.st_ino == st_dir.st_ino) {
                size_t align = 4096;
#if defined(STATX_DIOALIGN)
                struct statx stx{};
                if (statx(dfd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
                    (stx.stx_mask & STATX_DIOALIGN) != 0) {
                    const size_t reported = std::max<size_t>(stx.stx_dio_mem_align, stx.stx_dio_offset_align);
                    if (reported >= 512 && reported <= 65536 && (reported & (reported - 1)) == 0) {
                        align = std::max(align, reported);
                    }
                }
#endif
                pimpl->direct_file  = dfd;
                pimpl->direct_align = align;
                pimpl->direct_io    = true;
                pimpl->nocache      = true;
            } else {
                close(dfd);
            }
        }
    }
#elif defined(__APPLE__)
    pimpl->direct_align = 1; // F_NOCACHE has no sector alignment restriction
#else
    pimpl->direct_align = pimpl->page_size;
#endif

    if (unlink(path.data()) != 0) {
        const int error = errno;
        throw backing_error(directory, "cannot unlink the temporary backing file", error);
    }

    const size_t effective_align = std::max(pimpl->page_size, pimpl->direct_align);
    if (bytes > size_t(std::numeric_limits<off_t>::max()) - effective_align) {
        throw std::invalid_argument("SSD-backed KV cache: file size exceeds the platform limit");
    }
    pimpl->alloc_bytes = align_up(bytes, effective_align);

#ifdef __APPLE__
    fstore_t store{};
    store.fst_flags = F_ALLOCATECONTIG | F_ALLOCATEALL;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_length = off_t(pimpl->alloc_bytes);
    if (fcntl(pimpl->file, F_PREALLOCATE, &store) == -1) {
        store.fst_flags = F_ALLOCATEALL;
        if (fcntl(pimpl->file, F_PREALLOCATE, &store) == -1) {
            throw backing_error(directory, "cannot reserve disk space", errno);
        }
    }
    if (store.fst_bytesalloc < off_t(pimpl->alloc_bytes)) {
        throw std::runtime_error("SSD-backed KV cache: filesystem did not reserve the entire backing file");
    }
#else
    const int allocated = posix_fallocate(pimpl->file, 0, off_t(pimpl->alloc_bytes));
    if (allocated) { throw backing_error(directory, "cannot reserve disk space", allocated); }
#endif
    // Extending a fresh POSIX file supplies zero bytes, including allocated but unwritten extents.
    if (ftruncate(pimpl->file, off_t(pimpl->alloc_bytes)) != 0) {
        throw backing_error(directory, "cannot set the backing file size", errno);
    }

#if defined(__APPLE__)
    // Bypass macOS Unified Buffer Cache (UBC) on positional reads/writes and disable speculative
    // sequential readahead so Tier-3 spilled KV never starves Metal or RAM expert caches.
    if (fcntl(pimpl->file, F_NOCACHE, 1) == 0) {
        pimpl->direct_io = true;
        pimpl->nocache   = true;
    }
    (void) fcntl(pimpl->file, F_RDAHEAD, 0);
#elif defined(__linux__)
    (void) posix_fadvise(pimpl->file, 0, 0, POSIX_FADV_RANDOM);
    // Probe one aligned block to confirm the filesystem actually executes O_DIRECT I/O
    // (some stacked filesystems accept open(O_DIRECT) but fail at I/O time with EINVAL).
    if (pimpl->direct_file >= 0) {
        void * probe = nullptr;
        if (posix_memalign(&probe, pimpl->direct_align, pimpl->direct_align) == 0 && probe) {
            const bool ok = pread_exact_fd(pimpl->direct_file, probe, pimpl->direct_align, 0);
            std::free(probe);
            if (!ok) {
                close(pimpl->direct_file);
                pimpl->direct_file = -1;
                pimpl->direct_io   = false;
                pimpl->nocache     = false;
            }
        }
    }
#endif

    void * address = mmap(nullptr, pimpl->alloc_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, pimpl->file, 0);
    if (address == MAP_FAILED) { throw backing_error(directory, "cannot map the backing file", errno); }
    pimpl->address = address;
    (void) madvise(pimpl->address, pimpl->alloc_bytes, MADV_RANDOM);
#endif
}

kv_backing::~kv_backing() = default;
void * kv_backing::data() const noexcept { return pimpl->address; }
size_t kv_backing::size() const noexcept { return pimpl->logical_bytes; }
size_t kv_backing::page_alignment() const noexcept { return std::max(pimpl->page_size, pimpl->direct_align); }
bool   kv_backing::is_direct_io() const noexcept { return pimpl->direct_io; }
bool   kv_backing::is_nocache() const noexcept { return pimpl->nocache; }

bool kv_backing::write_direct(size_t offset, const void * src, size_t bytes) noexcept {
    if (bytes == 0) {
        return true;
    }
    if (!src || offset > pimpl->logical_bytes || bytes > pimpl->logical_bytes - offset) {
        return false;
    }

#if !defined(_WIN32)
    const size_t page_start = align_down(offset, pimpl->page_size);
    const size_t page_end   = std::min(pimpl->alloc_bytes, align_up(offset + bytes, pimpl->page_size));
    const size_t page_len   = page_end - page_start;
#endif

#if defined(__APPLE__)
    // Flush any dirty mapped pages in covering pages (preserving untouched bytes of partial pages)
    // and synchronously invalidate UBC pages before and after pwrite(). Even with F_NOCACHE=1,
    // XNU cluster_write_ext on an active MAP_SHARED mapping (or unaligned user pointer / fresh
    // APFS extent) can leave transient UBC pages unless synchronously invalidated with MS_SYNC.
    pimpl->flush_and_evict_covering(page_start, page_len);
    const bool ok = pwrite_exact_fd(pimpl->file, src, bytes, offset);
    pimpl->flush_and_evict_covering(page_start, page_len);
    return ok;
#elif defined(__linux__)
    // Flush any dirty mmap pages (also ensuring unwritten extent conversions complete cleanly)
    // and drop page-cache entries before Direct I/O so mmap and O_DIRECT stay 100% coherent.
    pimpl->flush_and_evict_covering(page_start, page_len);

    if (pimpl->direct_io && pimpl->direct_file >= 0) {
        const size_t align = pimpl->direct_align;
        const size_t mask  = align - 1;
        if (((offset & mask) == 0) && ((bytes & mask) == 0) &&
            ((reinterpret_cast<uintptr_t>(src) & mask) == 0)) {
            if (pwrite_exact_fd(pimpl->direct_file, src, bytes, offset)) {
                return true;
            }
        }

        std::lock_guard<std::mutex> lock(pimpl->bounce_mutex);
        void * bounce = pimpl->ensure_bounce_locked(bytes + 2 * align);
        if (bounce && pimpl->bounce_cap >= align) {
            const auto * in = static_cast<const uint8_t *>(src);
            size_t done = 0;
            bool direct_ok = true;
            while (done < bytes) {
                const size_t cur_off   = offset + done;
                const size_t blk_start = align_down(cur_off, align);
                const size_t head_pad  = cur_off - blk_start;
                const size_t max_pay   = pimpl->bounce_cap - head_pad;
                const size_t pay       = std::min(bytes - done, max_pay);
                const size_t blk_end   = align_up(cur_off + pay, align);
                const size_t blk_len   = blk_end - blk_start;
                const size_t tail_pad  = blk_end - (cur_off + pay);

                if (head_pad > 0) {
                    if (!pread_exact_fd(pimpl->direct_file, bounce, align, blk_start)) {
                        direct_ok = false;
                        break;
                    }
                }
                if (tail_pad > 0) {
                    const size_t last_blk = blk_end - align;
                    if (head_pad == 0 || last_blk != blk_start) {
                        if (!pread_exact_fd(pimpl->direct_file,
                                static_cast<uint8_t *>(bounce) + (blk_len - align),
                                align, last_blk)) {
                            direct_ok = false;
                            break;
                        }
                    }
                }

                std::memcpy(static_cast<uint8_t *>(bounce) + head_pad, in + done, pay);
                if (!pwrite_exact_fd(pimpl->direct_file, bounce, blk_len, blk_start)) {
                    direct_ok = false;
                    break;
                }
                done += pay;
            }
            if (direct_ok) {
                return true;
            }
        }
    }

    // Graceful buffered fallback (e.g. tmpfs or filesystem refusing O_DIRECT).
    const bool ok = pwrite_exact_fd(pimpl->file, src, bytes, offset);
    pimpl->flush_and_evict_covering(page_start, page_len);
    return ok;
#elif defined(_WIN32)
    // Windows cannot purge resident pages of an active MapViewOfFile section on non-cached
    // WriteFile(FILE_FLAG_NO_BUFFERING), so writing through a companion unbuffered handle would
    // leave stale bytes visible in the mapped view. Write coherently through the mapping in
    // bounded chunks, flushing and trimming each chunk from the working set immediately.
    const auto * in = static_cast<const uint8_t *>(src);
    auto * mapped   = static_cast<uint8_t *>(pimpl->address);
    size_t done = 0;
    while (done < bytes) {
        const size_t cur_off = offset + done;
        const size_t chunk   = std::min(bytes - done, k_max_bounce_bytes);
        std::memcpy(mapped + cur_off, in + done, chunk);
        const size_t cs = align_down(cur_off, pimpl->page_size);
        const size_t ce = std::min(pimpl->alloc_bytes, align_up(cur_off + chunk, pimpl->page_size));
        pimpl->flush_and_evict_covering(cs, ce - cs);
        done += chunk;
    }
    return true;
#else
    pimpl->flush_and_evict_covering(page_start, page_len);
    const bool ok = pwrite_exact_fd(pimpl->file, src, bytes, offset);
    pimpl->flush_and_evict_covering(page_start, page_len);
    return ok;
#endif
}

bool kv_backing::read_direct(size_t offset, void * dst, size_t bytes) noexcept {
    if (bytes == 0) {
        return true;
    }
    if (!dst || offset > pimpl->logical_bytes || bytes > pimpl->logical_bytes - offset) {
        return false;
    }

    const size_t page_start = align_down(offset, pimpl->page_size);
    const size_t page_end   = std::min(pimpl->alloc_bytes, align_up(offset + bytes, pimpl->page_size));
    const size_t page_len   = page_end - page_start;

#if defined(__APPLE__)
    // Flush any dirty mapped pages first so recent in-place mmap writes are visible to pread(),
    // then synchronously invalidate any transient UBC pages populated by unaligned/mapped I/O.
    pimpl->flush_covering(page_start, page_len);
    const bool ok = pread_exact_fd(pimpl->file, dst, bytes, offset);
    pimpl->flush_and_evict_covering(page_start, page_len);
    return ok;
#elif defined(__linux__)
    // Flush dirty mapped pages (ensuring in-place mmap writes are on disk and extents converted)
    // and drop page-cache entries before O_DIRECT pread().
    pimpl->flush_and_evict_covering(page_start, page_len);

    if (pimpl->direct_io && pimpl->direct_file >= 0) {
        const size_t align = pimpl->direct_align;
        const size_t mask  = align - 1;
        if (((offset & mask) == 0) && ((bytes & mask) == 0) &&
            ((reinterpret_cast<uintptr_t>(dst) & mask) == 0)) {
            if (pread_exact_fd(pimpl->direct_file, dst, bytes, offset)) {
                return true;
            }
        }

        std::lock_guard<std::mutex> lock(pimpl->bounce_mutex);
        void * bounce = pimpl->ensure_bounce_locked(bytes + 2 * align);
        if (bounce && pimpl->bounce_cap >= align) {
            auto * out = static_cast<uint8_t *>(dst);
            size_t done = 0;
            bool direct_ok = true;
            while (done < bytes) {
                const size_t cur_off   = offset + done;
                const size_t blk_start = align_down(cur_off, align);
                const size_t head_pad  = cur_off - blk_start;
                const size_t max_pay   = pimpl->bounce_cap - head_pad;
                const size_t pay       = std::min(bytes - done, max_pay);
                const size_t blk_end   = align_up(cur_off + pay, align);
                const size_t blk_len   = blk_end - blk_start;

                if (!pread_exact_fd(pimpl->direct_file, bounce, blk_len, blk_start)) {
                    direct_ok = false;
                    break;
                }
                std::memcpy(out + done, static_cast<const uint8_t *>(bounce) + head_pad, pay);
                done += pay;
            }
            if (direct_ok) {
                return true;
            }
        }
    }

    const bool ok = pread_exact_fd(pimpl->file, dst, bytes, offset);
    (void) posix_fadvise(pimpl->file, off_t(page_start), off_t(page_len), POSIX_FADV_DONTNEED);
    return ok;
#elif defined(_WIN32)
    // FlushViewOfFile is asynchronous on Windows; FlushFileBuffers guarantees mapped writes
    // have reached storage before unbuffered ReadFile(FILE_FLAG_NO_BUFFERING) reads from disk.
    pimpl->flush_covering(page_start, page_len);

    if (pimpl->direct_io && pimpl->direct_file != INVALID_HANDLE_VALUE &&
            FlushFileBuffers(pimpl->file)) {
        const size_t align = pimpl->direct_align;
        const size_t mask  = align - 1;
        if (((offset & mask) == 0) && ((bytes & mask) == 0) &&
            ((reinterpret_cast<uintptr_t>(dst) & mask) == 0)) {
            if (win_pread_exact(pimpl->direct_file, dst, bytes, uint64_t(offset))) {
                return true;
            }
        }

        std::lock_guard<std::mutex> lock(pimpl->bounce_mutex);
        void * bounce = pimpl->ensure_bounce_locked(bytes + 2 * align);
        if (bounce && pimpl->bounce_cap >= align) {
            auto * out = static_cast<uint8_t *>(dst);
            size_t done = 0;
            bool direct_ok = true;
            while (done < bytes) {
                const size_t cur_off   = offset + done;
                const size_t blk_start = align_down(cur_off, align);
                const size_t head_pad  = cur_off - blk_start;
                const size_t max_pay   = pimpl->bounce_cap - head_pad;
                const size_t pay       = std::min(bytes - done, max_pay);
                const size_t blk_end   = align_up(cur_off + pay, align);
                const size_t blk_len   = blk_end - blk_start;

                if (!win_pread_exact(pimpl->direct_file, bounce, blk_len, uint64_t(blk_start))) {
                    direct_ok = false;
                    break;
                }
                std::memcpy(out + done, static_cast<const uint8_t *>(bounce) + head_pad, pay);
                done += pay;
            }
            if (direct_ok) {
                return true;
            }
        }
    }

    std::memcpy(dst, static_cast<const uint8_t *>(pimpl->address) + offset, bytes);
    (void) VirtualUnlock(static_cast<uint8_t *>(pimpl->address) + page_start, page_len);
    return true;
#else
    pimpl->flush_and_evict_covering(page_start, page_len);
    return pread_exact_fd(pimpl->file, dst, bytes, offset);
#endif
}

void kv_backing::evict_pages(size_t offset, size_t bytes, bool dirty) noexcept {
    if (bytes == 0 || !pimpl->address || offset >= pimpl->alloc_bytes) {
        return;
    }
    const size_t clamped = std::min(bytes, pimpl->alloc_bytes - offset);
    const size_t ps      = pimpl->page_size;

    const size_t flush_start = align_down(offset, ps);
    const size_t flush_end   = std::min(pimpl->alloc_bytes, align_up(offset + clamped, ps));
    const size_t evict_start = align_up(offset, ps);
    const size_t evict_end   = align_down(offset + clamped, ps);

    auto * base = static_cast<uint8_t *>(pimpl->address);

#if defined(__linux__)
    if (dirty && flush_end > flush_start) {
        (void) msync(base + flush_start, flush_end - flush_start, MS_SYNC);
    }
    if (evict_end > evict_start) {
        const size_t evict_len = evict_end - evict_start;
        (void) madvise(base + evict_start, evict_len, MADV_DONTNEED);
        (void) posix_fadvise(pimpl->file, off_t(evict_start), off_t(evict_len), POSIX_FADV_DONTNEED);
    }
#elif defined(__APPLE__)
    // On Darwin/XNU writable MAP_SHARED mappings, MS_ASYNC | MS_INVALIDATE does not reliably
    // evict UBC pages synchronously; MS_SYNC | MS_INVALIDATE drops clean pages with zero writes
    // and flushes any dirty pages safely before invalidating so live data is never discarded.
    if (dirty && flush_end > flush_start && flush_start == evict_start && flush_end == evict_end) {
        (void) msync(base + evict_start, evict_end - evict_start, MS_SYNC | MS_INVALIDATE);
    } else {
        if (dirty && flush_end > flush_start) {
            (void) msync(base + flush_start, flush_end - flush_start, MS_SYNC);
        }
        if (evict_end > evict_start) {
            (void) msync(base + evict_start, evict_end - evict_start, MS_SYNC | MS_INVALIDATE);
        }
    }
#elif defined(_WIN32)
    if (dirty && flush_end > flush_start) {
        (void) FlushViewOfFile(base + flush_start, flush_end - flush_start);
    }
    if (evict_end > evict_start) {
        (void) VirtualUnlock(base + evict_start, evict_end - evict_start);
    }
#else
    if (dirty && flush_end > flush_start) {
        (void) msync(base + flush_start, flush_end - flush_start, MS_SYNC);
    }
    if (evict_end > evict_start) {
        (void) madvise(base + evict_start, evict_end - evict_start, MADV_DONTNEED);
    }
#endif
}

} // namespace ssd
