#ifndef INFERSSD_IO_H
#define INFERSSD_IO_H

#include <stddef.h>
#include <stdint.h>

#define INFERSSD_IO_ABI_VERSION 1u

#if defined(_WIN32)
#  if defined(INFERSSD_IO_BUILD)
#    define INFERSSD_IO_API __declspec(dllexport)
#  else
#    define INFERSSD_IO_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define INFERSSD_IO_API __attribute__((visibility("default")))
#else
#  define INFERSSD_IO_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct inferssd_io_ring inferssd_io_ring;

typedef struct inferssd_io_file_identity {
    uint64_t device;
    uint64_t id_lo;
    uint64_t id_hi;
    uint64_t size;
    int64_t  mtime_ns;
    int64_t  ctime_ns;
} inferssd_io_file_identity;

typedef struct inferssd_io_read_req {
    int32_t  fd;
    uint32_t _pad;
    uint64_t offset;
    uint64_t nbytes;
    void *   dst;
    uint64_t user_data;
} inferssd_io_read_req;

typedef struct inferssd_io_completion {
    uint64_t user_data;
    int64_t  res;
    uint32_t flags;
    uint32_t _pad;
} inferssd_io_completion;

/* Returns INFERSSD_IO_ABI_VERSION. */
INFERSSD_IO_API uint32_t inferssd_io_abi_version(void);

/* Returns the active OS read ring backend name (e.g. "io_uring", "ioring",
 * "overlapped", "pool"). When ring is NULL, returns the OS default name. */
INFERSSD_IO_API const char * inferssd_io_backend_name(const inferssd_io_ring * ring);

/* Opens a read-only regular file bypassing the OS page cache.
 * Returns a non-negative descriptor on success, or -1 with *out_errno set. */
INFERSSD_IO_API int32_t inferssd_io_open_direct(const char * utf8_path, int32_t * out_errno);

/* Opens a read-only regular file using buffered OS I/O.
 * Returns a non-negative descriptor on success, or -1 with *out_errno set. */
INFERSSD_IO_API int32_t inferssd_io_open_buffered(const char * utf8_path, int32_t * out_errno);

/* Closes a descriptor returned by inferssd_io_open_direct or open_buffered. */
INFERSSD_IO_API void inferssd_io_close(int32_t fd);

/* Returns 1 if fd bypasses the OS page cache, 0 otherwise. */
INFERSSD_IO_API int32_t inferssd_io_is_direct(int32_t fd);

/* Returns the alignment granularity in bytes required for direct reads on fd. */
INFERSSD_IO_API uint64_t inferssd_io_direct_alignment(int32_t fd);

/* Populates out with the file identity for fd.
 * Returns 0 on success or a negative errno code on failure. */
INFERSSD_IO_API int32_t inferssd_io_file_identity_get(int32_t fd, inferssd_io_file_identity * out);

/* Positional read up to nbytes starting at offset (loops until nbytes or EOF).
 * Returns bytes read (>= 0) on success or a negative errno code on failure. */
INFERSSD_IO_API int64_t inferssd_io_pread_some(int32_t fd, void * dst, uint64_t nbytes, uint64_t offset);

/* Creates a single-owner asynchronous read ring with the requested queue depth.
 * Returns NULL on failure with *out_errno set. */
INFERSSD_IO_API inferssd_io_ring * inferssd_io_ring_create(uint32_t depth, int32_t * out_errno);

/* Drains any pending I/O and destroys the read ring. Safe to call with NULL. */
INFERSSD_IO_API void inferssd_io_ring_destroy(inferssd_io_ring * ring);

/* Submits count read requests through ring (pipelining safely when count > depth)
 * and writes 1:1 completions into out_completions[0..count-1] preserving each
 * request's user_data. Keep descriptors and buffers alive until return.
 * For non-empty reads, dst must be 4096-byte aligned, offset must fit in
 * int64_t and nbytes must be at most 0x7ffff000. Direct reads also require
 * the file's alignment. Windows rings require 4096-byte multiples for offset
 * and nbytes. Returns 0 on ring-level success (inspect out_completions[i].res
 * for a byte count or negative errno), or a negative errno on ring-level failure.
 * If the OS cannot drain outstanding I/O, the process aborts to prevent reuse
 * of buffers that are still in flight. */
INFERSSD_IO_API int32_t inferssd_io_ring_read_batch(
    inferssd_io_ring *           ring,
    const inferssd_io_read_req * reqs,
    uint32_t                     count,
    inferssd_io_completion *     out_completions);

#ifdef __cplusplus
}
#endif

#endif /* INFERSSD_IO_H */
