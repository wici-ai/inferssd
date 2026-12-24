#pragma once

#include "gpu/transport.h"
#include "host/arbiter.h"

#include <cstddef>
#include <cstdint>

namespace ssd { namespace gpu {

// Backend-specific GPU primitive table used by the shared dense weight streaming transport core.
// Concrete GPU backends (CUDA, Vulkan, etc.) supply only device binding, staging allocation,
// async H2D transfers, and compute/copy synchronization; ring scheduling, overwrite tracking,
// Direct I/O read rings, and worker coordination live once in transport-core.cpp.
struct stream_transport_ops {
    const char * log_prefix = "[ssd.transport]";

    // When true, host items that are neither in a registered Direct I/O file nor recognized by
    // is_pinned_host() are copied through the staging worker (required by Vulkan; CUDA copies
    // pageable host memory inline via cudaMemcpyAsync).
    bool stage_unpinned_host = false;

    // Bind calling thread to the target GPU (e.g. cudaSetDevice); optional (null = always ok).
    bool (*bind_thread)(void * ctx) noexcept = nullptr;

    // Called during quiesce() after worker join, copy drain, and stage_free. Owns freeing `ctx`.
    void (*destroy_backend)(void * ctx) noexcept = nullptr;

    // Prepares per-item backend sync state for `n_items` (> 0) and ensures subsequent copies wait
    // on work already queued on `compute_stream`. Writes optional plan barrier token.
    bool (*plan_begin)(void * ctx, const stream_item * items, size_t n_items, void * compute_stream, uint64_t * out_plan_barrier) noexcept = nullptr;

    // Drains all in-flight copies and releases per-item sync state from the current plan.
    bool (*plan_drop)(void * ctx) noexcept = nullptr;

    // Called on out-of-order use recovery after draining in-flight copies; records a barrier on
    // `compute_stream` so subsequent copies wait for prior compute work.
    bool (*plan_resync)(void * ctx, size_t item_index, void * compute_stream, uint64_t * out_plan_barrier) noexcept = nullptr;

    // Returns true when [host, host + bytes) is eligible for direct inline copy_host_async().
    // Only consulted when `stage_unpinned_host` is true.
    bool (*is_pinned_host)(void * ctx, const void * host, size_t bytes) noexcept = nullptr;

    // Allocates `n_slots` aligned staging slots of `slot_bytes` bytes each (aligned to `align`),
    // writing each slot's host pointer to out_slot_ptrs[0..n_slots-1]. Runs under
    // transport_owner::mutex: implementations must admit their actual aligned host footprint
    // (including any bounce buffer) via `stream_transport_admit_stage(host, bytes)` so a
    // synchronous cache reclaimer cannot re-enter stream_plan() or invalidate the ring under
    // construction, keep each ticket alive through first touch, and commit only on success.
    bool (*stage_alloc)(void * ctx, ssd::host::context_client * host,
                        size_t n_slots, size_t slot_bytes, size_t align, void ** out_slot_ptrs) noexcept = nullptr;

    // Waits for any remaining copies reading staging slots and frees staging memory.
    bool (*stage_free)(void * ctx) noexcept = nullptr;

    // Blocks on host until staging slot `slot_idx`'s last copy (`slot_token != 0`) completes.
    bool (*wait_stage_slot)(void * ctx, size_t slot_idx, uint64_t slot_token) noexcept = nullptr;

    // Submits an inline async H2D copy for `item_index` from host memory into the device ring.
    bool (*copy_host_async)(void * ctx, size_t item_index, const stream_item & item,
                            int64_t wait_release_item, uint64_t wait_release_token,
                            uint64_t * out_ready_token) noexcept = nullptr;

    // Submits an async H2D copy of a single chunk from staging slot `slot_idx` + `slot_offset`
    // into `item_index`'s device ring location + `dst_offset_in_item`.
    bool (*copy_stage_chunk)(void * ctx, size_t item_index, const stream_item & item,
                             size_t slot_idx, size_t slot_offset, size_t dst_offset_in_item, size_t bytes,
                             bool first_chunk, int64_t wait_release_item, uint64_t wait_release_token,
                             uint64_t * in_out_ready_token, uint64_t * out_slot_token) noexcept = nullptr;

    // Optional hook called after the last staged chunk of `item_index` is submitted (e.g., CUDA
    // records the item's ready event on the copy stream).
    bool (*finish_staged_item)(void * ctx, size_t item_index, uint64_t * in_out_ready_token) noexcept = nullptr;

    // Orders `compute_stream` to wait for `item_index`'s copy (`ready_token`) before reading it.
    bool (*wait_ready)(void * ctx, size_t item_index, uint64_t ready_token, void * compute_stream) noexcept = nullptr;

    // Records on `compute_stream` that all reads of `item_index` have been queued.
    bool (*record_release)(void * ctx, size_t item_index, void * compute_stream, uint64_t * out_release_token) noexcept = nullptr;
};

// Non-reclaiming host admission for staging buffers allocated inside stage_alloc() while
// transport_owner::mutex is held. Refuses cleanly when free room is insufficient instead of
// invoking synchronous cache reclaimers that can re-enter stream_plan().
ssd::host::allocation_ticket stream_transport_admit_stage(
    ssd::host::context_client * host, size_t bytes) noexcept;

// Shared transport_v2 implementation backed by `stream_transport_ops`. On failure, `destroy_backend`
// is invoked before returning nullptr so callers never leak `backend_ctx`.
void * stream_transport_create(const runtime_services * services,
                               const stream_transport_ops * ops,
                               void * backend_ctx,
                               char * error,
                               size_t error_size) noexcept;

void stream_transport_quiesce(void * handle) noexcept;
void stream_transport_destroy(void * handle) noexcept;
bool stream_transport_plan(void * handle, const stream_item * items, size_t n,
                           uint64_t ring_bytes, uint64_t pass_bytes, void * stream) noexcept;
bool stream_transport_use(void * handle, size_t index, void * stream, bool * ahead) noexcept;
bool stream_transport_release(void * handle, size_t index, void * stream) noexcept;
bool stream_transport_files(void * handle, const stream_file * files, size_t n) noexcept;

}} // namespace ssd::gpu
