#pragma once

#include "ggml-backend.h"
#include "gpu/transport.h"

#include <cstddef>
#include <cstdint>

namespace ssd { namespace host { class context_client; } }

namespace ssd { namespace gpu {

struct vk_dense_stream;

// Native Vulkan dense weight streaming transport for discrete GPUs.
const transport_v2 * vulkan_dense_transport_v2();

// Native Vulkan dense weight streaming transport for UMA / integrated GPUs (host-direct ring
// writes via HOST_VISIBLE|HOST_COHERENT memory + Vulkan timeline release synchronization).
const transport_v2 * vulkan_uma_dense_transport_v2();

// Attaches ssd::runtime_services to a Vulkan backend so ggml_backend_vk_free() quiesces
// the dense transport before releasing Vulkan device resources.
bool vk_dense_stream_attach_services(ggml_backend_t backend, const runtime_services * services,
                                     char * error, size_t error_size) noexcept;

// Internal Vulkan timeline-semaphore and async DMA primitives implemented in ggml-vulkan.cpp.
vk_dense_stream * vk_dense_stream_create(int device) noexcept;
vk_dense_stream * vk_dense_stream_create_uma(ggml_backend_dev_t dev) noexcept;
void              vk_dense_stream_destroy(vk_dense_stream * s) noexcept;
bool              vk_dense_stream_wait_all(vk_dense_stream * s) noexcept;
bool              vk_dense_stream_wait_ready_value(vk_dense_stream * s, uint64_t ready_val) noexcept;
bool              vk_dense_stream_buffer_is_host_direct(vk_dense_stream * s,
                                                        ggml_backend_buffer_t buf,
                                                        uint64_t offset,
                                                        size_t bytes) noexcept;

// Records a release point on compute_backend's compute queue after all previously queued
// compute work. Returns a monotonic >0 timeline value, or 0 on failure.
uint64_t          vk_dense_stream_record_release(vk_dense_stream * s, ggml_backend_t compute_backend) noexcept;

// Queues a GPU-side timeline wait for `ready_val` onto compute_backend's next compute submission.
bool              vk_dense_stream_wait_ready(vk_dense_stream * s, ggml_backend_t compute_backend,
                                             uint64_t ready_val) noexcept;

// Returns true when [host, host + bytes) resides in a Vulkan_Host / imported pinned host buffer
// eligible for direct zero-copy async DMA without staging.
bool              vk_dense_stream_is_pinned_host(vk_dense_stream * s, const void * host, size_t bytes) noexcept;

// Submits a zero-copy async H2D copy from a registered pinned host buffer into a Vulkan device
// buffer at dst_offset, waiting on release_sem >= wait_release_val (when non-zero) and signaling
// ready_sem = *out_ready_val. Thread-safe across main and worker threads.
bool              vk_dense_stream_copy_pinned_async(vk_dense_stream * s,
                                                    const void * src_host,
                                                    ggml_backend_buffer_t dst_buf,
                                                    uint64_t dst_offset,
                                                    size_t bytes,
                                                    uint64_t wait_release_val,
                                                    uint64_t * out_ready_val) noexcept;

// Allocates `n_slots` staging slots of at least `slot_bytes` each, aligned to `align` (suitable
// for Direct I/O) and backed by a zero-copy imported host vk_buffer when VK_EXT_external_memory_host
// is available (or a host-visible coherent Vulkan bounce buffer otherwise). Admits the full actual
// aligned host footprint (including the bounce buffer when needed) via `stream_transport_admit_stage()`
// before allocation, keeps each ticket alive through first touch, and commits only on success.
bool              vk_dense_stream_stage_alloc(vk_dense_stream * s, ssd::host::context_client * host,
                                              size_t n_slots, size_t slot_bytes,
                                              size_t align, void ** out_slot_ptrs) noexcept;
void              vk_dense_stream_stage_free(vk_dense_stream * s) noexcept;

// Allocates the dense stream device ring buffer with cross-queue-family concurrent sharing
// (when compute and transfer queue families differ) so regular VRAM buffers stay exclusive.
ggml_backend_buffer_t vk_dense_stream_alloc_ring_buffer(ggml_backend_t compute_backend, size_t bytes) noexcept;

// Allocates a HOST_VISIBLE | HOST_COHERENT ring buffer for UMA / integrated Vulkan GPUs
// (preferring DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) with exclusive queue sharing.
ggml_backend_buffer_t vk_dense_stream_alloc_uma_ring_buffer(ggml_backend_t compute_backend, size_t bytes) noexcept;

// Allocates 1x OS-aligned Direct I/O staging slots (no Vulkan bounce buffer or host import)
// for UMA host-direct dense streaming, admitted via stream_transport_admit_stage().
bool              vk_dense_stream_stage_alloc_uma(vk_dense_stream * s, ssd::host::context_client * host,
                                                  size_t n_slots, size_t slot_bytes,
                                                  size_t align, void ** out_slot_ptrs) noexcept;

// Host-waits on release_sem >= wait_release_val and copies directly into a mapped coherent ring buffer.
bool              vk_dense_stream_copy_host_direct(vk_dense_stream * s,
                                                   const void * src_host,
                                                   ggml_backend_buffer_t dst_buf,
                                                   uint64_t dst_offset,
                                                   size_t bytes,
                                                   uint64_t wait_release_val) noexcept;

bool              vk_dense_stream_copy_stage_direct(vk_dense_stream * s,
                                                    size_t slot_idx,
                                                    size_t slot_offset,
                                                    ggml_backend_buffer_t dst_buf,
                                                    uint64_t dst_offset,
                                                    size_t bytes,
                                                    uint64_t wait_release_val) noexcept;

// Submits an async H2D copy from staging slot `slot_idx` + `slot_offset` into a Vulkan device
// buffer at dst_offset, waiting on release_sem >= wait_release_val (when non-zero) and signaling
// ready_sem = *out_ready_val.
bool              vk_dense_stream_copy_stage_async(vk_dense_stream * s,
                                                   size_t slot_idx,
                                                   size_t slot_offset,
                                                   ggml_backend_buffer_t dst_buf,
                                                   uint64_t dst_offset,
                                                   size_t bytes,
                                                   uint64_t wait_release_val,
                                                   uint64_t * out_ready_val) noexcept;

}} // namespace ssd::gpu
