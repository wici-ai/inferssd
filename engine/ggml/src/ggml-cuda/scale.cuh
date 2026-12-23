#pragma once
#include "common.cuh"

#define CUDA_SCALE_BLOCK_SIZE 256

static inline bool ggml_cuda_scale_input_layout(const ggml_tensor * src) {
    return ggml_is_contiguous(src) ||
        (ggml_is_matrix(src) && src->nb[0] == sizeof(float) && src->nb[1] % sizeof(float) == 0);
}

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
