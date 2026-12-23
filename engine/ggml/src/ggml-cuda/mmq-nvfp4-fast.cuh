#pragma once

#include "common.cuh"
#include "mmq.cuh"
#include "mmq-q8-fast.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace ggml_cuda_nvfp4_fast {

// 4 consecutive block_nvfp4 = 256 elements = 4 * 36 = 144 bytes = 9 * 16 bytes (16B aligned).
struct __align__(16) block_nvfp4_4 {
    block_nvfp4 b[4];
};
static_assert(sizeof(block_nvfp4_4) == 144, "block_nvfp4_4 must be 144 bytes");

static __device__ __forceinline__ void mma_nvfp4_m16n8k64(
        float & d0, float & d1, float & d2, float & d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        uint32_t sa, uint32_t sb) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sa), "r"(sb));
#else
    GGML_UNUSED_VARS(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb);
#endif
}

// Quantizes FP32 activations [K, N] into K-major block_nvfp4_4 [K/256, N] + per-token alpha [N].
static __global__ void quantize_nvfp4_fast_kernel(
        const float * __restrict__ x,
        block_nvfp4_4 * __restrict__ Y,
        float * __restrict__ alpha_y,
        const int K_blocks256,
        const int N,
        const int64_t s11) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    const int col = (int) blockIdx.x;
    if (col >= N) {
        return;
    }
    const int tid = (int) threadIdx.x;
    const int K   = K_blocks256 * 256;
    const float * x_col = x + (int64_t) col * s11;

    // Pass 1: per-token row amax across K
    float tmax = 0.0f;
    if ((((uintptr_t) x_col) & 15u) == 0u) {
        const float4 * x4 = reinterpret_cast<const float4 *>(x_col);
        const int K4 = K >> 2;
        for (int i = tid; i < K4; i += 256) {
            const float4 xv = x4[i];
            const float m0  = fmaxf(fabsf(xv.x), fabsf(xv.y));
            const float m1  = fmaxf(fabsf(xv.z), fabsf(xv.w));
            tmax = fmaxf(tmax, fmaxf(m0, m1));
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            tmax = fmaxf(tmax, fabsf(x_col[i]));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    __shared__ float s_wmax[8];
    if ((tid & 31) == 0) {
        s_wmax[tid >> 5] = tmax;
    }
    __syncthreads();
    if (tid < 8) {
        float wv = s_wmax[tid];
        wv = fmaxf(wv, __shfl_xor_sync(0xffu, wv, 4));
        wv = fmaxf(wv, __shfl_xor_sync(0xffu, wv, 2));
        wv = fmaxf(wv, __shfl_xor_sync(0xffu, wv, 1));
        if (tid == 0) {
            const float alpha = (wv > 0.0f) ? (wv / (6.0f * 448.0f)) : 0.0f;
            s_wmax[0]    = alpha;
            alpha_y[col] = alpha;
        }
    }
    __syncthreads();

    const float alpha       = s_wmax[0];
    const float inv_alpha_6 = (alpha > 0.0f) ? (1.0f / (6.0f * alpha)) : 0.0f;

    // Pass 2: 16 half-warps quantize 16 sub-blocks (= 256 elements = 1 block_nvfp4_4) per iteration
    const int hw      = tid >> 4;  // 0..15
    const int lane16  = tid & 15;  // 0..15
    const int blk_idx = hw >> 2;   // 0..3
    const int sub_idx = hw & 3;    // 0..3

    for (int kb = 0; kb < K_blocks256; ++kb) {
        const int k   = kb * 256 + hw * 16 + lane16;
        const float v = x_col[k];

        float smax = fabsf(v);
        smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 8, 16));
        smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 4, 16));
        smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 2, 16));
        smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 1, 16));

        const float s_rel = fminf(smax * inv_alpha_6, 448.0f);
        const __nv_fp8_storage_t ue_raw = __nv_cvt_float_to_fp8(s_rel, __NV_SATFINITE, __NV_E4M3);
        const uint8_t ue = ((ue_raw & 0x7fu) == 0x7fu) ? 0x7eu : static_cast<uint8_t>(ue_raw & 0x7fu);
        const float d_q  = __half2float(__nv_cvt_fp8_to_halfraw(ue, __NV_E4M3));
        const float inv_d = (d_q > 0.0f && alpha > 0.0f) ? __frcp_rn(d_q * alpha) : 0.0f;
        const float sv    = v * inv_d;

        const float v0 = sv;
        const float v1 = __shfl_down_sync(0xffffffffu, sv, 8, 16);
        const float v2 = __shfl_down_sync(0xffffffffu, sv, 1, 16);
        const float v3 = __shfl_down_sync(0xffffffffu, sv, 9, 16);

        block_nvfp4 & dst_b = Y[(size_t) kb * N + col].b[blk_idx];
        if (lane16 == 0) {
            dst_b.d[sub_idx] = ue;
        }
        if ((lane16 & 9) == 0) { // lane16 in {0, 2, 4, 6}
            __nv_fp4x4_e2m1 packed(make_float4(v0, v1, v2, v3));
            const uint16_t raw = *reinterpret_cast<const uint16_t *>(&packed);
            *reinterpret_cast<uint16_t *>(&dst_b.qs[sub_idx * 8 + lane16]) = raw;
        }
    }
#else
    GGML_UNUSED_VARS(x, Y, alpha_y, K_blocks256, N, s11);
#endif
}

// Double-buffered cp.async native Blackwell NVFP4 x NVFP4 GEMM.
// Feeds raw block_nvfp4 weights and activations directly to hardware m16n8k64 UE4M3 MMA.
template <int BM, int BN, int NWARPS, int MIN_BLOCKS, bool STREAM_K>
static __global__ __launch_bounds__(NWARPS * 32, MIN_BLOCKS)
void nvfp4_gemm_fast_kernel(
        const char * __restrict__ X_bytes,
        const block_nvfp4_4 * __restrict__ Y,
        const float * __restrict__ alpha_y,
        float * __restrict__ D,
        float * __restrict__ tmp_fixup,
        const int M,
        const int N,
        const int K_blocks256,
        const int64_t x_row_stride_bytes,
        const int64_t d_col_stride) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr int NTHREADS      = NWARPS * 32;
    constexpr int W_N           = (NWARPS == 8 && (BN % 16 == 0)) ? 2 : 1;
    constexpr int W_M           = NWARPS / W_N;
    constexpr int ROWS_PER_WARP = BM / W_M;
    constexpr int NT_M          = ROWS_PER_WARP / 16;
    constexpr int COLS_PER_WARP = BN / W_N;
    constexpr int NT_N          = COLS_PER_WARP / 8;
    constexpr int W_CHUNKS      = BM * 9;
    constexpr int Y_CHUNKS      = BN * 9;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = warp_id / W_N;
    const int wn      = warp_id % W_N;
    const int lane_r0 = lane >> 2;
    const int lane_k4 = lane & 3;
    const int lane_c  = (lane & 3) * 2;

    extern __shared__ char smem[];
    block_nvfp4_4 * sW[2];
    sW[0] = reinterpret_cast<block_nvfp4_4 *>(smem);
    sW[1] = sW[0] + BM;
    block_nvfp4_4 * sY[2];
    sY[0] = sW[1] + BM;
    sY[1] = sY[0] + BN;

    const int ntm         = (M + BM - 1) / BM;
    const int ntn         = (N + BN - 1) / BN;
    const int total_tiles = ntm * ntn;
    const int total_iters = total_tiles * K_blocks256;

    int iter_start, iter_end;
    if constexpr (STREAM_K) {
        iter_start = (int) ((int64_t) blockIdx.x * total_iters / gridDim.x);
        iter_end   = (int) ((int64_t) (blockIdx.x + 1) * total_iters / gridDim.x);
    } else {
        const int tile_id = (int) blockIdx.y * ntm + (int) blockIdx.x;
        iter_start = tile_id * K_blocks256;
        iter_end   = iter_start + K_blocks256;
    }

    int cur_iter = iter_start;
    while (cur_iter < iter_end) {
        const int tile_id       = cur_iter / K_blocks256;
        const int kb_start      = cur_iter % K_blocks256;
        const int tile_end_iter = (tile_id + 1) * K_blocks256;
        const int kb_end        = (iter_end < tile_end_iter) ? (iter_end - tile_id * K_blocks256) : K_blocks256;
        const int tm            = tile_id % ntm;
        const int bn_base       = (tile_id / ntm) * BN;
        const int bm_base       = tm * BM;

        float acc[NT_M][NT_N][4];
#pragma unroll
        for (int m = 0; m < NT_M; ++m) {
#pragma unroll
            for (int n = 0; n < NT_N; ++n) {
                acc[m][n][0] = 0.0f;
                acc[m][n][1] = 0.0f;
                acc[m][n][2] = 0.0f;
                acc[m][n][3] = 0.0f;
            }
        }

        auto issue_W = [&](int stage, int kb) {
            char * dst = reinterpret_cast<char *>(sW[stage]);
            const int64_t kb_off = (int64_t) kb * 144;
#pragma unroll
            for (int c = tid; c < W_CHUNKS; c += NTHREADS) {
                const int r   = c / 9;
                const int off = (c % 9) * 16;
                const int gr  = (bm_base + r < M) ? (bm_base + r) : (M - 1);
                ggml_cuda_q8_fast::cp_async_cg_16(dst + r * 144 + off, X_bytes + (int64_t) gr * x_row_stride_bytes + kb_off + off);
            }
        };
        auto issue_Y = [&](int stage, int kb) {
            char * dst = reinterpret_cast<char *>(sY[stage]);
            const block_nvfp4_4 * src_row = Y + (size_t) kb * N;
#pragma unroll
            for (int c = tid; c < Y_CHUNKS; c += NTHREADS) {
                const int col = c / 9;
                const int off = (c % 9) * 16;
                const int gc  = (bn_base + col < N) ? (bn_base + col) : (N - 1);
                ggml_cuda_q8_fast::cp_async_cg_16(dst + col * 144 + off, reinterpret_cast<const char *>(src_row + gc) + off);
            }
        };

        issue_W(0, kb_start);
        issue_Y(0, kb_start);
        ggml_cuda_q8_fast::cp_async_commit();

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int cur = (kb - kb_start) & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < kb_end) {
                issue_W(nxt, kb + 1);
                issue_Y(nxt, kb + 1);
                ggml_cuda_q8_fast::cp_async_commit();
                ggml_cuda_q8_fast::cp_async_wait<1>();
            } else {
                ggml_cuda_q8_fast::cp_async_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int k64 = 0; k64 < 4; ++k64) {
                uint32_t a0[NT_M], a1[NT_M], a2[NT_M], a3[NT_M], sa[NT_M];
#pragma unroll
                for (int m = 0; m < NT_M; ++m) {
                    const int r0 = wm * ROWS_PER_WARP + m * 16 + lane_r0;
                    const block_nvfp4 & b0 = sW[cur][r0].b[k64];
                    const block_nvfp4 & b1 = sW[cur][r0 + 8].b[k64];
                    const uint32_t * q0 = reinterpret_cast<const uint32_t *>(b0.qs);
                    const uint32_t * q1 = reinterpret_cast<const uint32_t *>(b1.qs);
                    a0[m] = q0[lane_k4];
                    a1[m] = q1[lane_k4];
                    a2[m] = q0[4 + lane_k4];
                    a3[m] = q1[4 + lane_k4];
                    sa[m] = (lane_k4 == 0) ? *reinterpret_cast<const uint32_t *>(b0.d)
                          : ((lane_k4 == 1) ? *reinterpret_cast<const uint32_t *>(b1.d) : 0u);
                }

#pragma unroll
                for (int n = 0; n < NT_N; ++n) {
                    const int col = wn * COLS_PER_WARP + n * 8 + lane_r0;
                    const block_nvfp4 & yb = sY[cur][col].b[k64];
                    const uint32_t * yq = reinterpret_cast<const uint32_t *>(yb.qs);
                    const uint32_t b0_v = yq[lane_k4];
                    const uint32_t b1_v = yq[4 + lane_k4];
                    const uint32_t sb   = (lane_k4 == 0) ? *reinterpret_cast<const uint32_t *>(yb.d) : 0u;

#pragma unroll
                    for (int m = 0; m < NT_M; ++m) {
                        mma_nvfp4_m16n8k64(
                            acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                            a0[m], a1[m], a2[m], a3[m],
                            b0_v, b1_v, sa[m], sb);
                    }
                }
            }
        }

        const bool to_fixup = STREAM_K && (kb_start > 0);
        float * fix_dst = to_fixup ? (tmp_fixup + (size_t) blockIdx.x * (BM * BN)) : nullptr;

#pragma unroll
        for (int m = 0; m < NT_M; ++m) {
            const int lr0 = wm * ROWS_PER_WARP + m * 16 + lane_r0;
            const int lr1 = lr0 + 8;
            const int gr0 = bm_base + lr0;
            const int gr1 = bm_base + lr1;
#pragma unroll
            for (int n = 0; n < NT_N; ++n) {
                const int lc0 = wn * COLS_PER_WARP + n * 8 + lane_c;
                const int lc1 = lc0 + 1;
                const int gc0 = bn_base + lc0;
                const int gc1 = gc0 + 1;
                const float s0 = (gc0 < N) ? alpha_y[gc0] : 0.0f;
                const float s1 = (gc1 < N) ? alpha_y[gc1] : 0.0f;
                const float v0 = acc[m][n][0] * s0;
                const float v1 = acc[m][n][1] * s1;
                const float v2 = acc[m][n][2] * s0;
                const float v3 = acc[m][n][3] * s1;
                if (to_fixup) {
                    fix_dst[lc0 * BM + lr0] = v0;
                    fix_dst[lc1 * BM + lr0] = v1;
                    fix_dst[lc0 * BM + lr1] = v2;
                    fix_dst[lc1 * BM + lr1] = v3;
                } else {
                    if (gr0 < M && gc0 < N) { D[(int64_t) gc0 * d_col_stride + gr0] = v0; }
                    if (gr0 < M && gc1 < N) { D[(int64_t) gc1 * d_col_stride + gr0] = v1; }
                    if (gr1 < M && gc0 < N) { D[(int64_t) gc0 * d_col_stride + gr1] = v2; }
                    if (gr1 < M && gc1 < N) { D[(int64_t) gc1 * d_col_stride + gr1] = v3; }
                }
            }
        }

        cur_iter = tile_id * K_blocks256 + kb_end;
        if (cur_iter < iter_end) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(X_bytes, Y, alpha_y, D, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride);
#endif
}

// Deterministic parallel coalesced float4 Stream-K fixup for BM=64 NVFP4 GEMM.
template <int BN>
static __global__ void nvfp4_gemm_fast_fixup_kernel(
        const float * __restrict__ tmp_fixup,
        float * __restrict__ D,
        const int M,
        const int N,
        const int K_blocks256,
        const int64_t d_col_stride,
        const int nblocks) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr int BM = 64;
    const int tile_id = (int) blockIdx.x;
    const int ntm     = (M + BM - 1) / BM;
    const int ntn     = (N + BN - 1) / BN;
    const int total_iters = ntm * ntn * K_blocks256;

    const int tile_start_iter = tile_id * K_blocks256;
    const int tile_end_iter   = tile_start_iter + K_blocks256;

    int b0 = (int) (((int64_t) (tile_start_iter + 1) * nblocks - 1) / total_iters);
    while (b0 + 1 < nblocks && (int) ((int64_t) (b0 + 1) * total_iters / nblocks) <= tile_start_iter) {
        ++b0;
    }
    while (b0 > 0 && (int) ((int64_t) b0 * total_iters / nblocks) > tile_start_iter) {
        --b0;
    }
    const int b0_end = (int) ((int64_t) (b0 + 1) * total_iters / nblocks);
    if (b0_end >= tile_end_iter) {
        return;
    }

    const int tm      = tile_id % ntm;
    const int bn_base = (tile_id / ntm) * BN;
    const int bm_base = tm * BM;

    const int c_loc = (int) blockIdx.y * 4 + ((int) threadIdx.x >> 4);
    const int r_loc = ((int) threadIdx.x & 15) * 4;
    const int gc    = bn_base + c_loc;
    const int gr    = bm_base + r_loc;
    if (gc >= N || gr >= M) {
        return;
    }

    const int idx = c_loc * BM + r_loc;
    const bool vec4_ok = (gr + 3 < M) && ((d_col_stride & 3) == 0) && ((((uintptr_t) D) & 15u) == 0u);
    if (vec4_ok) {
        float4 acc = *reinterpret_cast<const float4 *>(D + (int64_t) gc * d_col_stride + gr);
        for (int b = b0 + 1; b < nblocks; ++b) {
            const int b_start = (int) ((int64_t) b * total_iters / nblocks);
            if (b_start >= tile_end_iter) {
                break;
            }
            const float4 v = *reinterpret_cast<const float4 *>(tmp_fixup + (size_t) b * (BM * BN) + idx);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        *reinterpret_cast<float4 *>(D + (int64_t) gc * d_col_stride + gr) = acc;
    } else {
        for (int dr = 0; dr < 4 && gr + dr < M; ++dr) {
            float acc = D[(int64_t) gc * d_col_stride + gr + dr];
            for (int b = b0 + 1; b < nblocks; ++b) {
                const int b_start = (int) ((int64_t) b * total_iters / nblocks);
                if (b_start >= tile_end_iter) {
                    break;
                }
                acc += tmp_fixup[(size_t) b * (BM * BN) + idx + dr];
            }
            D[(int64_t) gc * d_col_stride + gr + dr] = acc;
        }
    }
#else
    GGML_UNUSED_VARS(tmp_fixup, D, M, N, K_blocks256, d_col_stride, nblocks);
#endif
}

template <int BM, int BN, int NWARPS, int MIN_BLOCKS>
static void launch_nvfp4_fast_2d(
        const char * X_bytes,
        const block_nvfp4_4 * Y,
        const float * alpha_y,
        float * D,
        const int M,
        const int N,
        const int K_blocks256,
        const int64_t x_row_stride_bytes,
        const int64_t d_col_stride,
        cudaStream_t stream) {
    const int ntm = (M + BM - 1) / BM;
    const int ntn = (N + BN - 1) / BN;
    constexpr int smem = (2 * BM + 2 * BN) * (int) sizeof(block_nvfp4_4);
    CUDA_SET_SHARED_MEMORY_LIMIT((nvfp4_gemm_fast_kernel<BM, BN, NWARPS, MIN_BLOCKS, false>), smem);
    nvfp4_gemm_fast_kernel<BM, BN, NWARPS, MIN_BLOCKS, false><<<dim3(ntm, ntn, 1), NWARPS * 32, smem, stream>>>(
        X_bytes, Y, alpha_y, D, nullptr, M, N, K_blocks256, x_row_stride_bytes, d_col_stride);
}

template <int BN>
static void launch_nvfp4_fast_bm64(
        ggml_backend_cuda_context & ctx,
        const char * X_bytes,
        const block_nvfp4_4 * Y,
        const float * alpha_y,
        float * D,
        const int M,
        const int N,
        const int K_blocks256,
        const int64_t x_row_stride_bytes,
        const int64_t d_col_stride,
        cudaStream_t stream) {
    constexpr int BM = 64;
    const int nsm           = ggml_cuda_info().devices[ctx.device].nsm;
    const int ntm           = (M + BM - 1) / BM;
    const int ntn           = (N + BN - 1) / BN;
    const int total_tiles   = ntm * ntn;
    const int total_iters   = total_tiles * K_blocks256;
    const int target_blocks = nsm * 2;
    constexpr int smem      = (2 * BM + 2 * BN) * (int) sizeof(block_nvfp4_4);

    const bool use_2d = (K_blocks256 <= 2) ||
                        (total_tiles >= target_blocks) ||
                        (total_tiles >= nsm && (total_tiles % nsm) >= (nsm * 3) / 4);
    if (use_2d) {
        CUDA_SET_SHARED_MEMORY_LIMIT((nvfp4_gemm_fast_kernel<BM, BN, 4, 2, false>), smem);
        nvfp4_gemm_fast_kernel<BM, BN, 4, 2, false><<<dim3(ntm, ntn, 1), 128, smem, stream>>>(
            X_bytes, Y, alpha_y, D, nullptr, M, N, K_blocks256, x_row_stride_bytes, d_col_stride);
    } else {
        const int nblocks = std::min(target_blocks, std::min(total_iters, total_tiles * 12));
        ggml_cuda_pool_alloc<float> tmp_fixup(ctx.pool(), (size_t) nblocks * BM * BN);
        CUDA_SET_SHARED_MEMORY_LIMIT((nvfp4_gemm_fast_kernel<BM, BN, 4, 2, true>), smem);
        nvfp4_gemm_fast_kernel<BM, BN, 4, 2, true><<<dim3(nblocks, 1, 1), 128, smem, stream>>>(
            X_bytes, Y, alpha_y, D, tmp_fixup.get(), M, N, K_blocks256, x_row_stride_bytes, d_col_stride);
        nvfp4_gemm_fast_fixup_kernel<BN><<<dim3(total_tiles, BN / 4, 1), 64, 0, stream>>>(
            tmp_fixup.get(), D, M, N, K_blocks256, d_col_stride, nblocks);
    }
}

static inline bool nvfp4_fast_can_use(
        const int dev_id,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        int64_t & N_eff_out) {
    const auto & dev = ggml_cuda_info().devices[dev_id];
    if (!blackwell_mma_available(dev.cc) || dev.smpbo < 82944) {
        return false;
    }
    if (!src0 || !src1 ||
        src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 ||
        (dst && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (ne00 != ne10 || ne00 < 256 || (ne00 % 256) != 0 || ne00 > INT_MAX ||
        ne01 < 1 || ne01 > INT_MAX || ne11 < 1 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_nvfp4) || src1->nb[0] != sizeof(float) || (dst && dst->nb[0] != sizeof(float))) {
        return false;
    }
    if ((src0->nb[1] & 15) != 0 || (src0->data != nullptr && (((uintptr_t) src0->data) & 15u) != 0u)) {
        return false;
    }
    if ((src1->nb[1] % sizeof(float)) != 0 || (dst && (dst->nb[1] % sizeof(float)) != 0)) {
        return false;
    }
    const int64_t s11 = (int64_t) (src1->nb[1] / sizeof(float));
    int64_t N_eff = ne11;
    if (ne12 != 1 || ne13 != 1) {
        if (s11 != ne10 || (int64_t) (src1->nb[2] / sizeof(float)) != ne11 * s11 ||
            (int64_t) (src1->nb[3] / sizeof(float)) != ne12 * ne11 * s11) {
            return false;
        }
        if (dst) {
            const int64_t s1 = (int64_t) (dst->nb[1] / sizeof(float));
            if (s1 != ne01 || dst->nb[2] != (size_t) ne11 * dst->nb[1] || dst->nb[3] != (size_t) ne12 * dst->nb[2]) {
                return false;
            }
        }
        N_eff = ne11 * ne12 * ne13;
    }
    if (N_eff < 1 || N_eff > 65535) {
        return false;
    }
    const int64_t k_blocks256 = ne00 / 256;
    if (N_eff <= 160) {
        const int64_t ntm64   = (ne01 + 63) / 64;
        const int64_t ntn_min = (N_eff + 7) / 8;
        if (ntm64 > 65535 || ntn_min > 65535 || ntm64 * ntn_min > 65535 ||
            ntm64 * ntn_min * k_blocks256 > INT_MAX) {
            return false;
        }
    } else {
        const int64_t ntm128 = (ne01 + 127) / 128;
        const int64_t ntn128 = (N_eff + 127) / 128;
        if (ntm128 > 65535 || ntn128 > 65535 || ntm128 * ntn128 * k_blocks256 > INT_MAX) {
            return false;
        }
    }
    N_eff_out = N_eff;
    return true;
}

static inline size_t nvfp4_fast_pool_size(const int dev_id, const ggml_tensor * src0, const ggml_tensor * src1) {
    int64_t N_eff = 0;
    if (!nvfp4_fast_can_use(dev_id, src0, src1, nullptr, N_eff)) {
        return 0;
    }
    const int64_t k_blocks256 = src0->ne[0] / 256;
    const size_t y_bytes     = ggml_cuda_pool_alloc_size((size_t) k_blocks256 * (size_t) N_eff * sizeof(block_nvfp4_4) +
                                                         (size_t) N_eff * sizeof(float) + 16);
    const int nsm            = ggml_cuda_info().devices[dev_id].nsm;
    const size_t fixup_bytes = (N_eff <= 160)
        ? ggml_cuda_pool_alloc_size((size_t) (nsm * 2) * 64 * 80 * sizeof(float))
        : 0;
    return y_bytes + fixup_bytes;
}

static inline bool try_mul_mat_nvfp4_fast(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        cudaStream_t stream) {
    int64_t N_eff = 0;
    if (!nvfp4_fast_can_use(ctx.device, src0, src1, dst, N_eff)) {
        return false;
    }
    const int M           = (int) src0->ne[1];
    const int N           = (int) N_eff;
    const int K_blocks256 = (int) (src0->ne[0] / 256);
    const int64_t s11     = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t s1      = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t x_row_stride_bytes = (int64_t) src0->nb[1];

    const size_t y_bytes = ((size_t) K_blocks256 * (size_t) N * sizeof(block_nvfp4_4) + 15) & ~size_t(15);
    const size_t a_bytes = (size_t) N * sizeof(float);
    ggml_cuda_pool_alloc<char> act_buf(ctx.pool(), y_bytes + a_bytes);
    auto * Y       = reinterpret_cast<block_nvfp4_4 *>(act_buf.get());
    auto * alpha_y = reinterpret_cast<float *>(act_buf.get() + y_bytes);

    quantize_nvfp4_fast_kernel<<<dim3(N, 1, 1), 256, 0, stream>>>(
        (const float *) src1->data, Y, alpha_y, K_blocks256, N, s11);

    const char * X_bytes = (const char *) src0->data;
    float * D            = (float *) dst->data;
    const int nsm        = ggml_cuda_info().devices[ctx.device].nsm;
    const int ntm128     = (M + 127) / 128;
    const bool use_bm128_wide = (ntm128 >= (nsm * 3) / 4);

    if (N <= 8) {
        launch_nvfp4_fast_bm64<8>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 16) {
        launch_nvfp4_fast_bm64<16>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 24) {
        launch_nvfp4_fast_bm64<24>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 32) {
        launch_nvfp4_fast_bm64<32>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 40) {
        launch_nvfp4_fast_bm64<40>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 48) {
        launch_nvfp4_fast_bm64<48>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 56) {
        launch_nvfp4_fast_bm64<56>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 64) {
        if (use_bm128_wide) {
            launch_nvfp4_fast_2d<128, 64, 8, 1>(X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
        } else {
            launch_nvfp4_fast_bm64<64>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
        }
    } else if (N <= 72) {
        launch_nvfp4_fast_bm64<72>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 80) {
        if (use_bm128_wide) {
            launch_nvfp4_fast_2d<128, 80, 8, 1>(X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
        } else {
            launch_nvfp4_fast_bm64<80>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
        }
    } else if (N <= 128 && use_bm128_wide) {
        launch_nvfp4_fast_2d<128, 128, 8, 1>(X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 160 && use_bm128_wide) {
        launch_nvfp4_fast_2d<128, 160, 8, 1>(X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else if (N <= 160) {
        launch_nvfp4_fast_bm64<80>(ctx, X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    } else {
        launch_nvfp4_fast_2d<128, 128, 8, 1>(X_bytes, Y, alpha_y, D, M, N, K_blocks256, x_row_stride_bytes, s1, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ggml_cuda_nvfp4_fast

#else

namespace ggml_cuda_nvfp4_fast {

static inline size_t nvfp4_fast_pool_size(const int dev_id, const ggml_tensor * src0, const ggml_tensor * src1) {
    GGML_UNUSED_VARS(dev_id, src0, src1);
    return 0;
}

static inline bool try_mul_mat_nvfp4_fast(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        cudaStream_t stream) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, stream);
    return false;
}

} // namespace ggml_cuda_nvfp4_fast

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
