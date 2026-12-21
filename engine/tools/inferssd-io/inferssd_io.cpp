#include "inferssd_io.h"

#include "io/read-ring.h"
#include "platform/file.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

struct inferssd_io_ring {
    ssd::io::read_ring ring;
    uint32_t           depth = 0;
};

namespace {

constexpr uint64_t k_alignment = 4096u;
/* Maximum single-request transfer size fitting in signed 32-bit io_uring res
 * while remaining 4096-byte aligned (2 GiB - 4 KiB). */
constexpr uint64_t k_max_single_read = 0x7ffff000ULL;

inline void set_errno_out(int32_t * out_errno, int code) noexcept {
    if (out_errno) {
        *out_errno = static_cast<int32_t>(code);
    }
}

inline int errno_from_status(ssd::status code, int fallback_errno) noexcept {
    if (fallback_errno > 0) {
        return fallback_errno;
    }
    switch (code) {
        case ssd::status::ok:
            return 0;
        case ssd::status::invalid:
            return EINVAL;
        case ssd::status::resource:
            return ENOMEM;
        case ssd::status::io:
        default:
            return EIO;
    }
}

void discard_completion(void *, const ssd::io::completion &) {}

// As in the CPU sink, never return caller buffers still owned by the OS.
void drain_all(inferssd_io_ring * ring) noexcept {
    const auto drained = ring->ring.drain(nullptr, discard_completion);
    if (!drained) {
        std::fprintf(stderr, "[inferssd_io] cannot drain reads: %s\n", drained.error.c_str());
        std::abort();
    }
}

bool valid_range(const inferssd_io_read_req & req) noexcept {
    // Offsets are positional. io_uring interprets UINT64_MAX as the shared file position.
    if (req.offset > INT64_MAX || req.nbytes > k_max_single_read) {
        return false;
    }
#if defined(_WIN32)
    // win_ring::queue rejects these ranges before submission, even on 512-byte sectors.
    if (req.offset % k_alignment || req.nbytes % k_alignment) {
        return false;
    }
#endif
    return true;
}

} // namespace

extern "C" {

uint32_t inferssd_io_abi_version(void) {
    return INFERSSD_IO_ABI_VERSION;
}

const char * inferssd_io_backend_name(const inferssd_io_ring * ring) {
#if defined(__linux__)
    (void) ring;
    return "io_uring";
#elif defined(_WIN32)
    return ring ? ring->ring.backend_name() : "ioring";
#else
    return ring ? ring->ring.backend_name() : "pool";
#endif
}

int32_t inferssd_io_open_direct(const char * utf8_path, int32_t * out_errno) {
    try {
        if (!utf8_path || !*utf8_path) {
            set_errno_out(out_errno, EINVAL);
            return -1;
        }
        errno = 0;
        const int fd = ssd::platform::open_direct(utf8_path);
        if (fd < 0) {
            const int err = errno ? errno : EIO;
            set_errno_out(out_errno, err);
            return -1;
        }
        set_errno_out(out_errno, 0);
        return static_cast<int32_t>(fd);
    } catch (const std::bad_alloc &) {
        set_errno_out(out_errno, ENOMEM);
        return -1;
    } catch (...) {
        set_errno_out(out_errno, EIO);
        return -1;
    }
}

int32_t inferssd_io_open_buffered(const char * utf8_path, int32_t * out_errno) {
    try {
        if (!utf8_path || !*utf8_path) {
            set_errno_out(out_errno, EINVAL);
            return -1;
        }
        errno = 0;
        const int fd = ssd::platform::open_buffered(utf8_path);
        if (fd < 0) {
            const int err = errno ? errno : EIO;
            set_errno_out(out_errno, err);
            return -1;
        }
        set_errno_out(out_errno, 0);
        return static_cast<int32_t>(fd);
    } catch (const std::bad_alloc &) {
        set_errno_out(out_errno, ENOMEM);
        return -1;
    } catch (...) {
        set_errno_out(out_errno, EIO);
        return -1;
    }
}

void inferssd_io_close(int32_t fd) {
    try {
        if (fd >= 0) {
            ssd::platform::close_fd(static_cast<int>(fd));
        }
    } catch (...) {
    }
}

int32_t inferssd_io_is_direct(int32_t fd) {
    try {
        if (fd < 0) {
            return 0;
        }
        return ssd::platform::is_direct(static_cast<int>(fd)) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

uint64_t inferssd_io_direct_alignment(int32_t fd) {
    try {
        if (fd < 0) {
            return k_alignment;
        }
        return static_cast<uint64_t>(ssd::platform::direct_alignment(static_cast<int>(fd)));
    } catch (...) {
        return k_alignment;
    }
}

int32_t inferssd_io_file_identity_get(int32_t fd, inferssd_io_file_identity * out) {
    try {
        if (!out) {
            return -EINVAL;
        }
        if (fd < 0) {
            return -EBADF;
        }
        ssd::platform::file_identity ident;
        errno = 0;
        if (!ssd::platform::identity(static_cast<int>(fd), ident)) {
            const int err = errno ? errno : EIO;
            return -static_cast<int32_t>(err);
        }
        out->device   = ident.device;
        out->id_lo    = ident.id_lo;
        out->id_hi    = ident.id_hi;
        out->size     = ident.size;
        out->mtime_ns = ident.mtime_ns;
        out->ctime_ns = ident.ctime_ns;
        return 0;
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    } catch (...) {
        return -EIO;
    }
}

int64_t inferssd_io_pread_some(int32_t fd, void * dst, uint64_t nbytes, uint64_t offset) {
    try {
        if (nbytes == 0u) {
            return 0;
        }
        if (fd < 0) {
            return -EBADF;
        }
        if (!dst || offset > INT64_MAX) {
            return -EINVAL;
        }
        const bool   direct = ssd::platform::is_direct(static_cast<int>(fd));
        const size_t align  = direct ? ssd::platform::direct_alignment(static_cast<int>(fd)) : 1u;

        uint8_t * ptr  = static_cast<uint8_t *>(dst);
        uint64_t  done = 0u;
        while (done < nbytes) {
            const uint64_t remaining = nbytes - done;
            const size_t   chunk     = static_cast<size_t>(std::min<uint64_t>(remaining, k_max_single_read));
            const int64_t  n         = ssd::platform::pread_some(static_cast<int>(fd), ptr + done, chunk, offset + done);
            if (n < 0) {
                return n;
            }
            if (n == 0) {
                break;
            }
            done += static_cast<uint64_t>(n);
            if (static_cast<uint64_t>(n) < static_cast<uint64_t>(chunk)) {
                /* A short direct read at an unaligned EOF leaves offset+done unaligned;
                 * issuing another O_DIRECT read there would fail with EINVAL. */
                uint64_t fsize = 0u;
                if (ssd::platform::file_size(static_cast<int>(fd), fsize) && offset + done >= fsize) {
                    break;
                }
                if (direct && align > 1u && (((offset + done) % align) != 0u || ((nbytes - done) % align) != 0u)) {
                    break;
                }
            }
        }
        return static_cast<int64_t>(done);
    } catch (const std::bad_alloc &) {
        return -ENOMEM;
    } catch (...) {
        return -EIO;
    }
}

inferssd_io_ring * inferssd_io_ring_create(uint32_t depth, int32_t * out_errno) {
    try {
        if (depth == 0u) {
            set_errno_out(out_errno, EINVAL);
            return nullptr;
        }
        inferssd_io_ring * handle = new (std::nothrow) inferssd_io_ring();
        if (!handle) {
            set_errno_out(out_errno, ENOMEM);
            return nullptr;
        }
        errno = 0;
        const auto res = handle->ring.init(depth, false);
        if (!res) {
            const int err = errno_from_status(res.code, errno);
            delete handle;
            set_errno_out(out_errno, err);
            return nullptr;
        }
        handle->depth = depth;
        set_errno_out(out_errno, 0);
        return handle;
    } catch (const std::bad_alloc &) {
        set_errno_out(out_errno, ENOMEM);
        return nullptr;
    } catch (...) {
        set_errno_out(out_errno, EIO);
        return nullptr;
    }
}

void inferssd_io_ring_destroy(inferssd_io_ring * ring) {
    try {
        if (!ring) {
            return;
        }
        drain_all(ring);
        ring->ring.close_ring();
        delete ring;
    } catch (...) {
    }
}

int32_t inferssd_io_ring_read_batch(
        inferssd_io_ring *           ring,
        const inferssd_io_read_req * reqs,
        uint32_t                     count,
        inferssd_io_completion *     out_completions) {
    try {
        if (!ring) {
            return -EINVAL;
        }
        if (count == 0u) {
            return 0;
        }
        if (!reqs || !out_completions) {
            return -EINVAL;
        }

        for (uint32_t i = 0u; i < count; ++i) {
            out_completions[i].user_data = reqs[i].user_data;
            out_completions[i].res       = -EIO;
            out_completions[i].flags     = 0u;
            out_completions[i]._pad      = 0u;
        }

        uint32_t next      = 0u;
        uint32_t in_flight = 0u;

        auto harvest = [&]() noexcept -> int32_t {
            ssd::io::completion cqe{};
            for (;;) {
                const auto popped = ring->ring.pop(cqe);
                if (!popped) {
                    return -static_cast<int32_t>(errno_from_status(popped.code, 0));
                }
                if (!popped.value) {
                    return 0;
                }
                if (cqe.user_data < static_cast<uint64_t>(count)) {
                    const uint32_t idx        = static_cast<uint32_t>(cqe.user_data);
                    out_completions[idx].res   = static_cast<int64_t>(cqe.res);
                    out_completions[idx].flags = cqe.flags;
                }
                if (in_flight > 0u) {
                    --in_flight;
                }
            }
        };

        while (next < count || in_flight > 0u) {
            uint32_t queued = 0u;
            while (next < count && in_flight < ring->depth) {
                const uint32_t               idx = next++;
                const inferssd_io_read_req & req = reqs[idx];

                if (req.nbytes == 0u) {
                    out_completions[idx].res   = 0;
                    out_completions[idx].flags = 0u;
                    continue;
                }
                if (req.fd < 0) {
                    out_completions[idx].res   = -EBADF;
                    out_completions[idx].flags = 0u;
                    continue;
                }
                const uintptr_t addr = reinterpret_cast<uintptr_t>(req.dst);
                if (!req.dst || !valid_range(req) || (addr % k_alignment) != 0u) {
                    out_completions[idx].res   = -EINVAL;
                    out_completions[idx].flags = 0u;
                    continue;
                }

                const ssd::io::read_range range{
                    static_cast<int>(req.fd),
                    req.offset,
                    static_cast<size_t>(req.nbytes),
                };
                const auto qres = ring->ring.queue(range, req.dst, static_cast<uint64_t>(idx), false);
                if (!qres) {
                    drain_all(ring);
                    return -static_cast<int32_t>(errno_from_status(qres.code, 0));
                }
                ++queued;
                ++in_flight;
            }

            if (queued > 0u) {
                const auto sres = ring->ring.submit(queued);
                if (!sres) {
                    drain_all(ring);
                    return -static_cast<int32_t>(errno_from_status(sres.code, 0));
                }
            }

            const int32_t h1 = harvest();
            if (h1 < 0) {
                drain_all(ring);
                return h1;
            }

            if (in_flight > 0u && (next == count || in_flight >= ring->depth)) {
                const auto wres = ring->ring.wait();
                if (!wres) {
                    drain_all(ring);
                    return -static_cast<int32_t>(errno_from_status(wres.code, 0));
                }
                const int32_t h2 = harvest();
                if (h2 < 0) {
                    drain_all(ring);
                    return h2;
                }
            }
        }

        return 0;
    } catch (const std::bad_alloc &) {
        drain_all(ring);
        return -ENOMEM;
    } catch (...) {
        drain_all(ring);
        return -EIO;
    }
}

} // extern "C"
