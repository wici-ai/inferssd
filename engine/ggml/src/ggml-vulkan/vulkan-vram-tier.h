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
// when disarmed or at its final block once optional Bank 1 is no longer available (stays non-zero
// at the final block while optional Bank 1 remains allocated so proactive reclaim can release
// Bank 1 without touching resident blocks). When non-null, `*out_uncredited_bytes` reports bytes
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
// Queries raw VK_EXT_memory_budget (budget, usage) for the primary discrete DEVICE_LOCAL heap.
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

static constexpr uint32_t kVkBatchTimerSlots = 2;

// Returns true when backend supports deferred single-submit graph recording and
// timeline-semaphore event pipelining (false on !support_async, perf logger, or check-results builds).
bool vk_backend_supports_async(ggml_backend_t backend);

// Returns current total allocated bytes of backend's preallocated compute scratch buffers.
size_t vk_backend_scratch_bytes(ggml_backend_t backend);

// Non-blocking readiness check for a Vulkan timeline-semaphore backend event.
// Returns false on invalid/null inputs or query errors so callers fall back to blocking wait.
bool vk_event_is_ready(ggml_backend_t backend, ggml_backend_event_t event);

// Records cgraph into backend's open compute command buffer without closing/submitting on
// last_node, suppressing node/byte/flops_submit/almost_ready splits while keeping pre_flush
// pacing on max_flops_per_submit overflow.
// Clears dangling unsynced node pointers before returning so trailing transfers, scatter-add,
// timestamps, and event_record coalesce into one vkQueueSubmit. When emit_trailing_barrier is
// true (default), also emits a compute+transfer barrier before returning; callers may pass false
// only when the immediately following recorded op on the same compute context unconditionally
// emits ggml_vk_sync_buffers (or ggml_vk_sync_host via synchronize) before reading graph outputs.
// Requires no abort_callback on the private tier backend (an abort triggers full sync+cleanup).
ggml_status vk_graph_record_async(ggml_backend_t backend, ggml_cgraph * cgraph,
                                  bool emit_trailing_barrier = true);

// Synchronizes the Vulkan backend and runs graph cleanup, waiting on the final fence via
// blocking vkWaitForFences instead of CPU busy-spinning so worker threads yield cores to
// concurrent CPU expert execution and read-ahead I/O.
void vk_backend_synchronize_blocking(ggml_backend_t backend);

// Records a GPU timestamp begin/end pair (Vulkan 1.0 command-buffer query reset + eTopOfPipe/eBottomOfPipe)
// into the backend's open compute command buffer. Read back in FIFO submission order after event_synchronize
// without eWait; marginal delta clamps overlap against the previous batch end and rejects negative skew.
bool vk_batch_timer_begin(ggml_backend_t backend, uint32_t slot);
bool vk_batch_timer_end(ggml_backend_t backend, uint32_t slot);
bool vk_batch_timer_read_us(ggml_backend_t backend, uint32_t slot, double * out_us);

// Test-only inspection of a Vulkan VRAM tier instance's current prefill workspace bank count
// (1, 2, or -1 if partial Bank 1 buffers remain allocated), last prefill pass batch breakdown,
// and optional live Bank 1 byte size.
bool vk_tier_test_get_prefill_state(void * tier,
                                    int * out_workspace_banks,
                                    uint64_t * out_last_async_batches,
                                    uint64_t * out_last_sync_batches,
                                    uint64_t * out_last_timed_batches,
                                    uint64_t * out_last_untimed_batches,
                                    size_t * out_dual_bank_bytes = nullptr);

// Resident VRAM tier provider for discrete Vulkan GPUs. Pass with_dense_transport=false for
// devices lacking timeline-semaphore async support or CPU/software Vulkan devices.
const provider_v1 * vulkan_vram_tier_provider(bool with_dense_transport = true);

}} // namespace ssd::gpu
