#pragma once

#include "ggml-backend.h"
#include "gpu/provider.h"

#include <cstddef>
#include <cstdint>

namespace ssd { namespace gpu {

// Return codes for Vulkan OOM reclaimer callbacks (matching CUDA's convention):
//   > 0: freed *freed_bytes, retry allocation
//     0: nothing could be freed
//   < 0: reclaimer error / poisoned
using vk_oom_reclaimer_fn = int (*)(void * userdata, size_t requested_bytes, size_t * freed_bytes);
// Optional headroom query (bytes of DEVICE_LOCAL budget an armed elastic tier wants kept free
// after non-tier allocations, e.g. watermark_low_mib = vram.reserve_mib + 256 MiB). Returns 0
// when disarmed or at its final block. When non-null, `*out_uncredited_bytes` reports bytes
// already released during the current prefill phase that lagged driver budget telemetry has not
// yet credited back to `(heapBudget - heapUsage)`.
using vk_oom_headroom_fn  = size_t (*)(void * userdata, size_t * out_uncredited_bytes);

bool vk_oom_reclaimer_register(int device, vk_oom_reclaimer_fn callback, void * userdata,
                               vk_oom_headroom_fn headroom = nullptr);
bool vk_oom_reclaimer_unregister(int device, vk_oom_reclaimer_fn callback, void * userdata);
// Suppresses invoking the OOM reclaimer on the calling thread while the tier itself allocates blocks.
struct vk_oom_reclaimer_suppress {
    bool prev;
    vk_oom_reclaimer_suppress();
    ~vk_oom_reclaimer_suppress();
    vk_oom_reclaimer_suppress(const vk_oom_reclaimer_suppress &) = delete;
    vk_oom_reclaimer_suppress & operator=(const vk_oom_reclaimer_suppress &) = delete;
};

int vk_backend_device_index(ggml_backend_t backend);
ggml_backend_dev_t vk_device_from_index(int index);
bool vk_device_is_rebar(int index);
// Queries free/total bytes for the primary discrete DEVICE_LOCAL heap used by device buffers
// (excluding secondary small BAR heaps on non-ReBAR GPUs). Returns false when unavailable or UMA.
bool vk_device_primary_heap_memory(int index, size_t * free_bytes, size_t * total_bytes);
// Queries the primary discrete DEVICE_LOCAL heap's size-bounded budget and reported usage.
bool vk_device_primary_heap_budget(int index, uint64_t * budget_bytes, uint64_t * usage_bytes);

struct vk_buffer_read_region {
    ggml_backend_buffer_t buffer;
    size_t offset;
    void * dst;
    size_t nbytes;
};

// Reads one or more device-buffer regions into host memory using batched transfer-queue
// submissions through bounded staging memory (direct memcpy for UMA host-visible coherent buffers).
// All non-empty regions must belong to the same Vulkan device and lie within their buffers.
bool vk_buffer_read_batch(const vk_buffer_read_region * regions, size_t count);

struct vk_prefill_scatter_item {
    size_t   down_offset;
    size_t   idx_offset;
    size_t   w_offset;
    uint32_t nr;
};

// Asynchronously zero [offset, offset + size) of a Vulkan device buffer on the backend compute queue.
bool vk_prefill_zero_async(ggml_backend_t backend, ggml_backend_buffer_t buf, size_t offset, size_t size);

// Asynchronously scatter-add weighted (and optionally post-normalized) expert outputs from down_buf
// into acc_buf in deterministic item order on the backend compute queue.
bool vk_prefill_scatter_add_async(ggml_backend_t backend,
                                  ggml_backend_buffer_t down_buf,
                                  ggml_backend_buffer_t idx_buf,
                                  ggml_backend_buffer_t w_buf,
                                  ggml_backend_buffer_t norm_buf,
                                  ggml_backend_buffer_t acc_buf,
                                  uint32_t latent,
                                  float post_norm_eps,
                                  const vk_prefill_scatter_item * items,
                                  size_t count);

// Resident VRAM tier provider for discrete Vulkan GPUs. Pass with_dense_transport=false for
// devices lacking timeline-semaphore async support or CPU/software Vulkan devices.
const provider_v1 * vulkan_vram_tier_provider(bool with_dense_transport = true);

}} // namespace ssd::gpu
