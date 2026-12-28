#pragma once

#include "common.cuh"

// Fused IQ1_M -> FP16 TensorCore GEMM (FP16 weights x FP16 activations -> FP32 accumulation).
// Preserves exact FP16 activation/weight precision of dequantize_block_iq1_m<half> + cuBLAS/hipBLAS
// while avoiding 9.14x FP16 VRAM roundtrip and host-synchronized CPU token sorting on MUL_MAT_ID.

bool ggml_cuda_mmf_iq1m_supported(int cc);

bool ggml_cuda_should_use_mmf_iq1m(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        int cc, int64_t ncols, bool mul_mat_id);

size_t ggml_cuda_mul_mat_f_iq1m_pool_size(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);

void ggml_cuda_mul_mat_f_iq1m(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// Grouped-expert streaming entrypoints (ssd/group-matmul.cu) taking pre-gathered FP16 activations directly.
size_t ggml_cuda_moe_stream_mm_iq1m_scratch_bytes(int device, int64_t nrows, int64_t ncols, int64_t n);
size_t ggml_cuda_moe_stream_mm_iq1m_pool_size(int device, int64_t nrows, int64_t ncols, int64_t max_columns);

bool ggml_cuda_moe_stream_mm_iq1m(
        ggml_backend_cuda_context & ctx,
        const void * w, int64_t nrows, int64_t ncols,
        const half * y_f16, int64_t n, float * dst, cudaStream_t stream);
