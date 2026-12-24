#pragma once

#include "ggml-backend.h"
#include "llama.h"
#include "llama-mmap.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

constexpr size_t LLAMA_DIRECT_READ_CHUNK_UNALIGNED = 16 * 1024 * 1024;
constexpr size_t LLAMA_DIRECT_READ_CHUNK_ALIGNED   =  8 * 1024 * 1024;
constexpr size_t LLAMA_DIRECT_UPLOAD_CHUNK_BYTES   =  8 * 1024 * 1024;
constexpr size_t LLAMA_DIRECT_COALESCE_MAX_GAP     = 64 * 1024;
constexpr size_t LLAMA_DIRECT_UPLOAD_SLOTS         =  8;

inline size_t llama_direct_upload_slot_usable_bytes(size_t chunk_bytes, size_t max_alignment) {
    const size_t a = std::max<size_t>(1, max_alignment);
    return (chunk_bytes + 2 * a + a - 1) & ~(a - 1);
}

struct llama_direct_host_span {
    size_t file_idx  = 0;
    size_t file_offs = 0;
    void * dst       = nullptr;
    size_t len       = 0;
};

struct llama_direct_device_span {
    size_t        file_idx    = 0;
    size_t        file_offs   = 0;
    ggml_tensor * tensor      = nullptr;
    size_t        tensor_offs = 0;
    size_t        len         = 0;
};

struct llama_direct_progress {
    llama_progress_callback callback  = nullptr;
    void *                  user_data = nullptr;
    size_t *                size_done = nullptr;
    size_t                  size_data = 0;
};

// RAII ring of pinned host staging buffers, synchronization events, and an async upload backend
// (either borrowed from the caller or privately initialized for the target device).
struct llama_direct_upload_ring {
    ggml_backend_dev_t                 dev              = nullptr;
    ggml_backend_t                     backend          = nullptr;
    bool                               owned_backend    = false;
    size_t                             slot_alloc_bytes = 0;
    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<void *>                host_ptrs;
    std::vector<ggml_backend_event_t>  events;
    std::vector<bool>                  event_recorded;

    llama_direct_upload_ring() = default;
    ~llama_direct_upload_ring() { reset(); }

    llama_direct_upload_ring(const llama_direct_upload_ring &) = delete;
    llama_direct_upload_ring & operator=(const llama_direct_upload_ring &) = delete;

    // Allocates up to `want_slots` pinned host buffers and events for `dev` (requiring at least
    // `min_slots`) and binds either `borrowed_backend` (when non-null and matching `dev`) or a
    // newly initialized backend. Returns false and frees any partial allocations if unsupported.
    bool init(
            ggml_backend_dev_t dev,
            size_t want_slots,
            size_t min_slots,
            size_t slot_bytes,
            ggml_backend_t borrowed_backend = nullptr,
            const char * log_tag = nullptr);

    size_t slot_count() const { return host_buffers.size(); }
    bool   ready()      const { return backend != nullptr && !host_buffers.empty(); }

    void record_slot(size_t idx);
    void sync_slot(size_t idx);
    void reset();
};

// Reads file spans into host-accessible memory (UMA device storage or pinned host RAM) using
// parallel Direct I/O: unaligned zero-copy pread when `max_alignment == 1` (e.g., macOS F_NOCACHE),
// or coalesced aligned batches via per-worker aligned scratch buffers otherwise.
// Returns false only if cancelled by `progress`. Throws std::runtime_error on bounds or I/O error.
bool llama_direct_read_to_host(
        const std::vector<std::unique_ptr<llama_file>> & files,
        const std::vector<llama_direct_host_span> & raw_spans,
        size_t max_alignment,
        const char * log_tag,
        const llama_direct_progress * progress = nullptr);

// Uploads file spans into discrete device tensors via parallel Direct I/O into `ring`'s pinned
// host staging slots overlapped with async H2D transfers and event-based slot recycling.
// Reserves staging slots using the worker-based policy:
//   max_inflight = n_slots > n_workers ? (n_slots - n_workers) : max(1, n_slots - 1).
// Synchronizes all recorded events before returning. Returns false only if cancelled by `progress`.
// Throws std::runtime_error on bounds or I/O error.
bool llama_direct_upload_to_device(
        llama_direct_upload_ring & ring,
        const std::vector<std::unique_ptr<llama_file>> & files,
        const std::vector<llama_direct_device_span> & raw_spans,
        size_t max_alignment,
        size_t slot_usable_bytes,
        const char * log_tag,
        const llama_direct_progress * progress = nullptr);
