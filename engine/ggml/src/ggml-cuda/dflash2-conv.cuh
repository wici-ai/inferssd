#pragma once

#include "common.cuh"
#include "dflash2-conv-match.h"

// Fused 2-tap grouped depthwise convolution for DFlash2 build_dflash2_conv():
// Replaces 11 compute ops (2x cont, 4x mul, fill, concat, 3x add) per call
// with a single coalesced F32 kernel.
// Each thread owns (blk, h) and scans pos = 0..block_size-1 carrying prev_v in a register,
// reading hidden once per element and remaining safe when dst == hidden (in-place).
// Explicit non-contracted F32 multiply/add helpers so fused rounding matches
// unfused separate MUL + ADD kernels bit-for-bit on both CUDA and HIP.
// On ROCm/HIP, header __fmul_rn/__fadd_rn lower to plain operators that Clang
// may contract into v_fma_f32/v_fmac_f32; disable FP contraction & reassociation
// and insert a zero-cost VGPR barrier on the product so AMDGPU emits separate
// v_mul_f32 + v_add_f32 instructions.
static __device__ __forceinline__ float dflash2_fmul_rn(const float a, const float b) {
#if defined(GGML_USE_HIP)
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    float res = a * b;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(res));
#endif
    return res;
#else
    return __fmul_rn(a, b);
#endif
}

static __device__ __forceinline__ float dflash2_fadd_rn(const float a, const float b) {
#if defined(GGML_USE_HIP)
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

static __global__ void dflash2_conv2_f32_kernel(
        const float * hidden,               // [hidden_size, n_tokens] contiguous (may alias dst)
        const float * __restrict__ dyn0,    // dynamic + off_c0, stride dyn_tok_stride floats per token
        const float * __restrict__ dyn1,    // dynamic + off_c1, stride dyn_tok_stride floats per token
        const float * __restrict__ base0,   // [hidden_size]
        const float * __restrict__ base1,   // [hidden_size]
        float * dst,                        // [hidden_size, n_tokens] contiguous
        const int hidden_size,
        const int block_size,
        const int group_size,
        const int dyn_tok_stride) {
    const int blk = blockIdx.x;
    const int h   = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= hidden_size) {
        return;
    }
    const int grp = h / group_size;
    const float b0 = base0[h];
    const float b1 = base1[h];
    const int tok0 = blk * block_size;

    float prev_v = 0.0f;
    for (int pos = 0; pos < block_size; ++pos) {
        const int tok = tok0 + pos;
        const float cur_v = hidden[(size_t) tok * hidden_size + h];
        const float t0 = dflash2_fadd_rn(
            dflash2_fmul_rn(cur_v, dyn0[(size_t) tok * dyn_tok_stride + grp]),
            dflash2_fmul_rn(cur_v, b0));
        const float t1 = dflash2_fadd_rn(
            dflash2_fmul_rn(prev_v, dyn1[(size_t) tok * dyn_tok_stride + grp]),
            dflash2_fmul_rn(prev_v, b1));
        prev_v = cur_v;
        dst[(size_t) tok * hidden_size + h] = dflash2_fadd_rn(t0, t1);
    }
}

static inline void ggml_cuda_launch_dflash2_conv2(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_dflash2_conv2_match & m) {
    const dim3 grid((unsigned int) m.n_blocks, (unsigned int) ((m.hidden_size + 255) / 256), 1);
    dflash2_conv2_f32_kernel<<<grid, 256, 0, ctx.stream()>>>(
        (const float *) m.hidden->data,
        (const float *) m.dyn0->data,
        (const float *) m.dyn1->data,
        (const float *) m.base0->data,
        (const float *) m.base1->data,
        (float *) m.result->data,
        (int) m.hidden_size,
        (int) m.block_size,
        (int) m.group_size,
        (int) m.dyn_tok_stride);
}
