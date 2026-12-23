#pragma once

#include "common.cuh"
#include "mmq-q8-fast.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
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

    const float alpha     = s_wmax[0];
    const float inv_alpha = (alpha > 0.0f) ? (1.0f / alpha) : 0.0f;

    // Pass 2: 16 half-warps quantize 16 sub-blocks (= 256 elements = 1 block_nvfp4_4) per iteration
    // using the upstream 5-candidate squared-error UE4M3 scale search ({0, -1, +1, -2, +2}).
    const int hw      = tid >> 4;  // 0..15
    const int lane16  = tid & 15;  // 0..15
    const int blk_idx = hw >> 2;   // 0..3
    const int sub_idx = hw & 3;    // 0..3

    for (int kb = 0; kb < K_blocks256; ++kb) {
        const int k       = kb * 256 + hw * 16 + lane16;
        const float v     = x_col[k];
        const float v_nrm = v * inv_alpha;
        const float abs_v = fabsf(v_nrm);

        float amax_sub = abs_v;
        amax_sub = fmaxf(amax_sub, __shfl_xor_sync(0xffffffffu, amax_sub, 8, 16));
        amax_sub = fmaxf(amax_sub, __shfl_xor_sync(0xffffffffu, amax_sub, 4, 16));
        amax_sub = fmaxf(amax_sub, __shfl_xor_sync(0xffffffffu, amax_sub, 2, 16));
        amax_sub = fmaxf(amax_sub, __shfl_xor_sync(0xffffffffu, amax_sub, 1, 16));

        const float s_rel = fminf(amax_sub / 6.0f, 448.0f);
        const __nv_fp8_storage_t first_raw = __nv_cvt_float_to_fp8(s_rel, __NV_SATFINITE, __NV_E4M3);
        const int first_code = ((first_raw & 0x7fu) == 0x7fu) ? 0x7e : static_cast<int>(first_raw & 0x7fu);

        static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
        uint8_t ue   = static_cast<uint8_t>(first_code);
        float   d_q  = __half2float(__nv_cvt_fp8_to_halfraw(ue, __NV_E4M3));
        float   best_err = 0.0f;

#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const int tc = first_code + test_offsets[i];
            const bool valid = (i == 0) || (tc >= 0 && tc <= 0x7e);
            const uint8_t cand_ue = static_cast<uint8_t>(valid ? tc : first_code);
            const float cand_d   = __half2float(__nv_cvt_fp8_to_halfraw(cand_ue, __NV_E4M3));
            const float cand_inv = (cand_d > 0.0f) ? (1.0f / cand_d) : 0.0f;
            const __nv_fp4_storage_t q_raw = __nv_cvt_float_to_fp4(abs_v * cand_inv, __NV_E2M1, cudaRoundNearest);
            const float dq   = __half2float(static_cast<__half>(__nv_cvt_fp4_to_halfraw(q_raw, __NV_E2M1)));
            const float diff = abs_v - dq * cand_d;
            float sq = diff * diff;
            sq += __shfl_xor_sync(0xffffffffu, sq, 8, 16);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4, 16);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2, 16);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1, 16);
            if (i == 0 || (valid && sq < best_err)) {
                best_err = sq;
                ue       = cand_ue;
                d_q      = cand_d;
            }
        }

        const float inv_d = (d_q > 0.0f && alpha > 0.0f) ? (inv_alpha / d_q) : 0.0f;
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
            // Ensure all warps finish reading sW[cur]/sY[cur] before the next iteration
            // or next Stream-K tile overwrites that shared-memory stage via cp.async.
            __syncthreads();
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

static inline constexpr size_t nvfp4_fast_smem_bytes(int bm, int bn) {
    return (size_t) (2 * bm + 2 * bn) * sizeof(block_nvfp4_4);
}

static inline size_t nvfp4_fast_act_y_bytes(int64_t k_blocks256, int64_t n_eff) {
    return ((size_t) k_blocks256 * (size_t) n_eff * sizeof(block_nvfp4_4) + 15u) & ~size_t(15u);
}

static inline size_t nvfp4_fast_act_bytes(int64_t k_blocks256, int64_t n_eff) {
    return nvfp4_fast_act_y_bytes(k_blocks256, n_eff) + (size_t) n_eff * sizeof(float);
}

static inline int nvfp4_fast_select_bn_bm64(int n_eff) {
    return std::min(80, ((n_eff + 7) / 8) * 8);
}

static inline int nvfp4_fast_select_bn_bm128(int n_eff) {
    if (n_eff <= 64) {
        return 64;
    }
    if (n_eff <= 80) {
        return 80;
    }
    if (n_eff <= 128 || n_eff > 160) {
        return 128;
    }
    return 160;
}

template <int BN>
static inline int nvfp4_fast_bm64_max_blocks_per_sm_t(int dev_id, size_t smem) {
    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    int mb = cache[dev_id].load(std::memory_order_relaxed);
    if (mb > 0) {
        return mb;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((nvfp4_gemm_fast_kernel<64, BN, 4, 2, true>), (int) smem);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, nvfp4_gemm_fast_kernel<64, BN, 4, 2, true>, 128, smem));
    mb = mb > 0 ? mb : 1;
    cache[dev_id].store(mb, std::memory_order_relaxed);
    return mb;
}

static inline int nvfp4_fast_bm64_max_blocks_per_sm(int dev_id, int bn, size_t smem) {
    switch (bn) {
        case  8: return nvfp4_fast_bm64_max_blocks_per_sm_t< 8>(dev_id, smem);
        case 16: return nvfp4_fast_bm64_max_blocks_per_sm_t<16>(dev_id, smem);
        case 24: return nvfp4_fast_bm64_max_blocks_per_sm_t<24>(dev_id, smem);
        case 32: return nvfp4_fast_bm64_max_blocks_per_sm_t<32>(dev_id, smem);
        case 40: return nvfp4_fast_bm64_max_blocks_per_sm_t<40>(dev_id, smem);
        case 48: return nvfp4_fast_bm64_max_blocks_per_sm_t<48>(dev_id, smem);
        case 56: return nvfp4_fast_bm64_max_blocks_per_sm_t<56>(dev_id, smem);
        case 64: return nvfp4_fast_bm64_max_blocks_per_sm_t<64>(dev_id, smem);
        case 72: return nvfp4_fast_bm64_max_blocks_per_sm_t<72>(dev_id, smem);
        case 80: return nvfp4_fast_bm64_max_blocks_per_sm_t<80>(dev_id, smem);
        default: return 1;
    }
}

static inline void quantize_nvfp4_fast(
        const float * src1_d,
        char * act_buf,
        int K_blocks256,
        int N,
        int64_t s11,
        cudaStream_t stream) {
    const size_t y_bytes = nvfp4_fast_act_y_bytes(K_blocks256, N);
    auto * Y       = reinterpret_cast<block_nvfp4_4 *>(act_buf);
    auto * alpha_y = reinterpret_cast<float *>(act_buf + y_bytes);
    quantize_nvfp4_fast_kernel<<<dim3(N, 1, 1), 256, 0, stream>>>(
        src1_d, Y, alpha_y, K_blocks256, N, s11);
}

template <int BM, int BN, int NWARPS, int MIN_BLOCKS>
static void launch_nvfp4_fast_2d_impl(
        const char * X_bytes,
        const block_nvfp4_4 * Y,
        const float * alpha_y,
        float * D,
        int M,
        int N,
        int K_blocks256,
        int64_t x_row_stride_bytes,
        int64_t d_col_stride,
        cudaStream_t stream) {
    const int ntm  = (M + BM - 1) / BM;
    const int ntn  = (N + BN - 1) / BN;
    constexpr int smem = (2 * BM + 2 * BN) * (int) sizeof(block_nvfp4_4);
    CUDA_SET_SHARED_MEMORY_LIMIT((nvfp4_gemm_fast_kernel<BM, BN, NWARPS, MIN_BLOCKS, false>), smem);
    nvfp4_gemm_fast_kernel<BM, BN, NWARPS, MIN_BLOCKS, false><<<dim3(ntm, ntn, 1), NWARPS * 32, smem, stream>>>(
        X_bytes, Y, alpha_y, D, nullptr, M, N, K_blocks256, x_row_stride_bytes, d_col_stride);
}

template <int BN>
static void launch_nvfp4_fast_bm64_impl(
        const char * X_bytes,
        const block_nvfp4_4 * Y,
        const float * alpha_y,
        float * D,
        float * tmp_fixup,
        int M,
        int N,
        int K_blocks256,
        int64_t x_row_stride_bytes,
        int64_t d_col_stride,
        bool use_stream_k,
        int grid_x,
        cudaStream_t stream) {
    constexpr int BM   = 64;
    const int ntm      = (M + BM - 1) / BM;
    const int ntn      = (N + BN - 1) / BN;
    const int total_tiles = ntm * ntn;
    constexpr int smem = (2 * BM + 2 * BN) * (int) sizeof(block_nvfp4_4);
    if (!use_stream_k) {
        CUDA_SET_SHARED_MEMORY_LIMIT((nvfp4_gemm_fast_kernel<BM, BN, 4, 2, false>), smem);
        nvfp4_gemm_fast_kernel<BM, BN, 4, 2, false><<<dim3(ntm, ntn, 1), 128, smem, stream>>>(
            X_bytes, Y, alpha_y, D, nullptr, M, N, K_blocks256, x_row_stride_bytes, d_col_stride);
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT((nvfp4_gemm_fast_kernel<BM, BN, 4, 2, true>), smem);
        nvfp4_gemm_fast_kernel<BM, BN, 4, 2, true><<<dim3(grid_x, 1, 1), 128, smem, stream>>>(
            X_bytes, Y, alpha_y, D, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride);
        nvfp4_gemm_fast_fixup_kernel<BN><<<dim3(total_tiles, BN / 4, 1), 64, 0, stream>>>(
            tmp_fixup, D, M, N, K_blocks256, d_col_stride, grid_x);
    }
}

static inline void launch_nvfp4_fast(
        const void * x,
        const void * act_buf,
        float * dst,
        float * tmp_fixup,
        int M,
        int N,
        int K_blocks256,
        int64_t x_row_stride_bytes,
        int64_t d_col_stride,
        int bm,
        int bn,
        bool use_stream_k,
        int grid_x,
        cudaStream_t stream) {
    const auto * X_bytes = reinterpret_cast<const char *>(x);
    const auto * act     = reinterpret_cast<const char *>(act_buf);
    const size_t y_bytes = nvfp4_fast_act_y_bytes(K_blocks256, N);
    const auto * Y       = reinterpret_cast<const block_nvfp4_4 *>(act);
    const auto * alpha_y = reinterpret_cast<const float *>(act + y_bytes);

    if (bm == 128) {
        switch (bn) {
            case  64: launch_nvfp4_fast_2d_impl<128,  64, 8, 1>(X_bytes, Y, alpha_y, dst, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, stream); break;
            case  80: launch_nvfp4_fast_2d_impl<128,  80, 8, 1>(X_bytes, Y, alpha_y, dst, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, stream); break;
            case 128: launch_nvfp4_fast_2d_impl<128, 128, 8, 1>(X_bytes, Y, alpha_y, dst, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, stream); break;
            case 160: launch_nvfp4_fast_2d_impl<128, 160, 8, 1>(X_bytes, Y, alpha_y, dst, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, stream); break;
            default:  GGML_ABORT("unsupported NVFP4 fast BM=128 BN=%d", bn);
        }
        return;
    }
    switch (bn) {
        case  8: launch_nvfp4_fast_bm64_impl< 8>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 16: launch_nvfp4_fast_bm64_impl<16>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 24: launch_nvfp4_fast_bm64_impl<24>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 32: launch_nvfp4_fast_bm64_impl<32>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 40: launch_nvfp4_fast_bm64_impl<40>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 48: launch_nvfp4_fast_bm64_impl<48>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 56: launch_nvfp4_fast_bm64_impl<56>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 64: launch_nvfp4_fast_bm64_impl<64>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 72: launch_nvfp4_fast_bm64_impl<72>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        case 80: launch_nvfp4_fast_bm64_impl<80>(X_bytes, Y, alpha_y, dst, tmp_fixup, M, N, K_blocks256, x_row_stride_bytes, d_col_stride, use_stream_k, grid_x, stream); break;
        default: GGML_ABORT("unsupported NVFP4 fast BM=64 BN=%d", bn);
    }
}

} // namespace ggml_cuda_nvfp4_fast

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
