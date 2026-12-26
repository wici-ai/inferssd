#pragma once
#include "ggml-cuda.h"
#include "gpu-runtime.h"

// Private normal-link boundaries inside ggml-cuda. Definitions are backend
// kernels/services in this same library, never runtime-discovered DSOs.
extern "C" {
bool ggml_cuda_moe_stream_mmvf_dev(int, const void *, int64_t, int64_t, size_t,
    const float *, float *, int64_t, cudaStream_t);
bool ggml_cuda_moe_stream_mmvq_quantize_dev(int, const float *, int64_t, int64_t, void *, cudaStream_t);
bool ggml_cuda_moe_stream_mmvq_q8_dev(int, const void *, int64_t, int64_t, size_t, const void *, float *, cudaStream_t);
bool ggml_cuda_moe_stream_mmvq_supports(int);
bool ggml_cuda_moe_stream_mm_supports(int);
void * ggml_cuda_moe_stream_mm_create(int);
void ggml_cuda_moe_stream_mm_destroy(void *);
void ggml_cuda_moe_stream_mm_release(void *);
bool ggml_cuda_moe_stream_mm_reserve(void *, int, int64_t, int64_t, int64_t, cudaStream_t);
size_t ggml_cuda_moe_stream_mm_operand_bytes(void *, int, int64_t, int64_t);
bool ggml_cuda_moe_stream_mm_quantize(void *, int, const float *, const int32_t *, int64_t, int64_t, int64_t, void *, cudaStream_t);
bool ggml_cuda_moe_stream_mm(void *, int, const void *, int64_t, int64_t, const void *, int64_t, float *, cudaStream_t);
size_t ggml_cuda_moe_stream_mm_device_bytes(void *);
// cudaMalloc for device memory outside ggml's buffers, admitted against the VRAM reserve and retried after the OOM
// reclaimer gives memory back, as a backend buffer's allocation is. Freed with cudaFree.
cudaError_t ggml_cuda_malloc_reclaiming(void ** ptr, size_t size, int device);
// Structured admission failure from the calling thread's most recent failed ggml_cuda_malloc_reclaiming().
bool ggml_cuda_malloc_reclaiming_last_failure(bool * is_memory_pressure, bool * has_deficit, size_t * deficit_bytes);
// Enqueues a stream wait on `event` without colliding with an active HIP graph capture on the
// event's originating stream (ROCm returns hipErrorStreamCaptureIsolation / 905 if another thread
// calls hipStreamWaitEvent while the event's stream is capturing, even in Relaxed capture mode).
cudaError_t ggml_cuda_stream_wait_event_capture_safe(cudaStream_t stream, cudaEvent_t event);
}
