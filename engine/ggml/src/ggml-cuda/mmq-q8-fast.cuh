#pragma once

#include "common.cuh"

#include <algorithm>
#include <cstdint>

namespace ggml_cuda_q8_fast {

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ void cp_async_ca_8(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint2 *>(smem_ptr) = *reinterpret_cast<const uint2 *>(glob_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_ca_16(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(glob_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_cg_16(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(glob_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int & d0, int & d1, int & d2, int & d3,
        int a0, int a1, int a2, int a3,
        int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#endif
}

template <int ALIGN_MOD4>
static __device__ __forceinline__ int load_smem_i32_static(const uint8_t * base, int byte_off) {
    if constexpr (ALIGN_MOD4 == 0) {
        return *reinterpret_cast<const int *>(base + byte_off);
    } else {
        const uint32_t * p = reinterpret_cast<const uint32_t *>(base + byte_off - 2);
        return (int) __byte_perm(p[0], p[1], 0x5432);
    }
}

static __device__ __forceinline__ float load_smem_half_as_f32(const uint8_t * base, int byte_off) {
    const uint16_t bits = *reinterpret_cast<const uint16_t *>(base + byte_off);
    return __half2float(__ushort_as_half(bits));
}

template <int BN, int PARITY>
static __device__ __forceinline__ void q8_0_compute_block(
        const uint8_t * __restrict__ sr0,
        const uint8_t * __restrict__ sr1,
        const uint8_t * __restrict__ sy_base,
        int b_local, int group, int sub,
        float acc[BN / 8][4]) {
    constexpr int Y_BLK_BYTES = sizeof(block_q8_1_mmq);
    constexpr int NTILES_N    = BN / 8;
    constexpr int QS_MOD4     = (PARITY == 0) ? 2 : 0;

    const int x_blk_off = b_local * 34;
    const int y_d_off   = b_local * 4;        // block_q8_1_mmq::d4[b_local]
    const int y_qs_off  = 16 + b_local * 32;  // block_q8_1_mmq::qs[b_local * 32]

    const float dx0 = load_smem_half_as_f32(sr0, x_blk_off);
    const float dx1 = load_smem_half_as_f32(sr1, x_blk_off);
    const int a0 = load_smem_i32_static<QS_MOD4>(sr0, x_blk_off + 2 + sub * 4);
    const int a1 = load_smem_i32_static<QS_MOD4>(sr1, x_blk_off + 2 + sub * 4);
    const int a2 = load_smem_i32_static<QS_MOD4>(sr0, x_blk_off + 2 + 16 + sub * 4);
    const int a3 = load_smem_i32_static<QS_MOD4>(sr1, x_blk_off + 2 + 16 + sub * 4);

#pragma unroll
    for (int j = 0; j < NTILES_N; ++j) {
        const int n_tile = j * 8;
        const uint8_t * sy_col = sy_base + (n_tile + group) * Y_BLK_BYTES + y_qs_off;
        const int b0 = *reinterpret_cast<const int *>(sy_col + sub * 4);
        const int b1 = *reinterpret_cast<const int *>(sy_col + 16 + sub * 4);
        const float dy0 = *reinterpret_cast<const float *>(sy_base + (n_tile + sub * 2 + 0) * Y_BLK_BYTES + y_d_off);
        const float dy1 = *reinterpret_cast<const float *>(sy_base + (n_tile + sub * 2 + 1) * Y_BLK_BYTES + y_d_off);
        int d0, d1, d2, d3;
        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        acc[j][0] = fmaf((float) d0, dx0 * dy0, acc[j][0]);
        acc[j][1] = fmaf((float) d1, dx0 * dy1, acc[j][1]);
        acc[j][2] = fmaf((float) d2, dx1 * dy0, acc[j][2]);
        acc[j][3] = fmaf((float) d3, dx1 * dy1, acc[j][3]);
    }
}

template <int BM, int BN>
static __device__ __forceinline__ void q8_0_run_k_range(
        const uint8_t * __restrict__ X,
        const block_q8_1_mmq * __restrict__ Y,
        uint8_t * __restrict__ smem,
        int M, int N, int64_t x_row_stride_g,
        int m_tile, int kb_beg, int kb_end,
        float acc[BN / 8][4]) {
    constexpr int NWARPS        = BM / 16;
    constexpr int X_ROW_BYTES   = 136;
    constexpr bool USE_CG16     = (BM == 128);
    constexpr int X_ROW_STRIDE  = USE_CG16 ? 160 : 144;
    constexpr int Y_BLK_BYTES   = sizeof(block_q8_1_mmq);
    constexpr int X_STAGE_BYTES = BM * X_ROW_STRIDE;
    constexpr int Y_STAGE_BYTES = BN * Y_BLK_BYTES;
    constexpr int STAGE_BYTES   = X_STAGE_BYTES + Y_STAGE_BYTES;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int sub     = lane & 3;
    const int m0      = m_tile * BM;
    const bool x_16b_aligned = USE_CG16 && ((((uintptr_t) X) & 15u) == 0) && ((x_row_stride_g & 15) == 0);

    auto issue_stage = [&](int s, int kb) {
        uint8_t * sx = smem + s * STAGE_BYTES;
        uint8_t * sy = sx + X_STAGE_BYTES;
        const int64_t x_k_off = (int64_t) kb * X_ROW_BYTES;
        if constexpr (USE_CG16) {
            if (x_16b_aligned) {
                const int odd = kb & 1;
                constexpr int tot_x16 = BM * 8;
#pragma unroll
                for (int idx = tid; idx < tot_x16; idx += NWARPS * 32) {
                    const int r   = idx >> 3;
                    const int c16 = idx & 7;
                    const int gr  = m0 + r;
                    const int g_off = odd ? (8 + c16 * 16) : (c16 * 16);
                    const int s_off = odd ? (16 + c16 * 16) : (c16 * 16);
                    uint8_t * dst = sx + r * X_ROW_STRIDE + s_off;
                    if (gr < M) {
                        cp_async_cg_16(dst, X + (int64_t) gr * x_row_stride_g + x_k_off + g_off);
                    } else {
                        *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                    }
                }
#pragma unroll
                for (int r = tid; r < BM; r += NWARPS * 32) {
                    const int gr = m0 + r;
                    const int g_off = odd ? 0 : 128;
                    const int s_off = odd ? 8 : 128;
                    uint8_t * dst = sx + r * X_ROW_STRIDE + s_off;
                    if (gr < M) {
                        cp_async_ca_8(dst, X + (int64_t) gr * x_row_stride_g + x_k_off + g_off);
                    } else {
                        *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
                    }
                }
            } else {
                const int half_w = lane >> 4;
                const int c8     = lane & 15;
#pragma unroll
                for (int r0 = warp_id * 2; r0 < BM; r0 += NWARPS * 2) {
                    const int r  = r0 + half_w;
                    const int gr = m0 + r;
                    uint8_t * dst = sx + r * X_ROW_STRIDE + c8 * 8;
                    if (gr < M) {
                        cp_async_ca_8(dst, X + (int64_t) gr * x_row_stride_g + x_k_off + c8 * 8);
                    } else {
                        *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
                    }
                }
#pragma unroll
                for (int r = tid; r < BM; r += NWARPS * 32) {
                    const int gr = m0 + r;
                    uint8_t * dst = sx + r * X_ROW_STRIDE + 128;
                    if (gr < M) {
                        cp_async_ca_8(dst, X + (int64_t) gr * x_row_stride_g + x_k_off + 128);
                    } else {
                        *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
                    }
                }
            }
        } else {
            const int half_w = lane >> 4;
            const int c8     = lane & 15;
#pragma unroll
            for (int r0 = warp_id * 2; r0 < BM; r0 += NWARPS * 2) {
                const int r  = r0 + half_w;
                const int gr = m0 + r;
                uint8_t * dst = sx + r * X_ROW_STRIDE + c8 * 8;
                if (gr < M) {
                    cp_async_ca_8(dst, X + (int64_t) gr * x_row_stride_g + x_k_off + c8 * 8);
                } else {
                    *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
                }
            }
#pragma unroll
            for (int r = tid; r < BM; r += NWARPS * 32) {
                const int gr = m0 + r;
                uint8_t * dst = sx + r * X_ROW_STRIDE + 128;
                if (gr < M) {
                    cp_async_ca_8(dst, X + (int64_t) gr * x_row_stride_g + x_k_off + 128);
                } else {
                    *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
                }
            }
        }
        const uint8_t * src_y = reinterpret_cast<const uint8_t *>(Y + (int64_t) kb * N);
        const int total_u4 = (N * Y_BLK_BYTES) >> 4;
#pragma unroll
        for (int idx = tid; idx < total_u4; idx += NWARPS * 32) {
            cp_async_ca_16(sy + idx * 16, src_y + idx * 16);
        }
        cp_async_commit();
    };

    issue_stage(0, kb_beg);
    int stage = 0;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        if (kb + 1 < kb_end) {
            issue_stage(stage ^ 1, kb + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t * sx  = smem + stage * STAGE_BYTES;
        const uint8_t * sy  = sx + X_STAGE_BYTES;
        const int row_shift = x_16b_aligned ? ((kb & 1) << 3) : 0;
        const uint8_t * sr0 = sx + (warp_id * 16 + group) * X_ROW_STRIDE + row_shift;
        const uint8_t * sr1 = sx + (warp_id * 16 + group + 8) * X_ROW_STRIDE + row_shift;

        q8_0_compute_block<BN, 0>(sr0, sr1, sy, 0, group, sub, acc);
        q8_0_compute_block<BN, 1>(sr0, sr1, sy, 1, group, sub, acc);
        q8_0_compute_block<BN, 0>(sr0, sr1, sy, 2, group, sub, acc);
        q8_0_compute_block<BN, 1>(sr0, sr1, sy, 3, group, sub, acc);

        stage ^= 1;
        __syncthreads();
    }
}

template <int BM, int BN, int MIN_BLOCKS_PER_SM>
static __global__ __launch_bounds__((BM / 16) * 32, MIN_BLOCKS_PER_SM)
void q8_0_gemm_fast_splitk(
        const uint8_t * __restrict__ X,
        const block_q8_1_mmq * __restrict__ Y,
        float * __restrict__ D,
        float * __restrict__ tmp_splitk,
        int M, int N, int K,
        int64_t x_row_stride_g, int64_t d_col_stride, int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES_N = BN / 8;
    const int m_tile = blockIdx.x;
    const int sk_id  = blockIdx.y;
    const int n_kb   = K >> 7;
    const int kb_beg = (n_kb * sk_id) / split_k;
    const int kb_end = (n_kb * (sk_id + 1)) / split_k;
    if (kb_beg >= kb_end) {
        return;
    }

    extern __shared__ uint8_t smem[];
    float acc[NTILES_N][4];
#pragma unroll
    for (int j = 0; j < NTILES_N; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    q8_0_run_k_range<BM, BN>(X, Y, smem, M, N, x_row_stride_g, m_tile, kb_beg, kb_end, acc);

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int sub     = lane & 3;
    const int r0      = m_tile * BM + warp_id * 16 + group;
    const int r1      = r0 + 8;

    float * out_base = (split_k == 1) ? D : (tmp_splitk + (size_t) sk_id * (size_t) N * (size_t) M);
    const int64_t out_stride = (split_k == 1) ? d_col_stride : (int64_t) M;
#pragma unroll
    for (int j = 0; j < NTILES_N; ++j) {
        const int c0 = j * 8 + sub * 2;
        const int c1 = c0 + 1;
        if (c0 < N) {
            if (r0 < M) { out_base[(int64_t) c0 * out_stride + r0] = acc[j][0]; }
            if (r1 < M) { out_base[(int64_t) c0 * out_stride + r1] = acc[j][2]; }
        }
        if (c1 < N) {
            if (r0 < M) { out_base[(int64_t) c1 * out_stride + r0] = acc[j][1]; }
            if (r1 < M) { out_base[(int64_t) c1 * out_stride + r1] = acc[j][3]; }
        }
    }
#else
    GGML_UNUSED_VARS(X, Y, D, tmp_splitk, M, N, K, x_row_stride_g, d_col_stride, split_k);
#endif
}

static __global__ void q8_0_splitk_reduce_kernel(
        const float * __restrict__ tmp_splitk,
        float * __restrict__ D,
        int M, int N, int64_t d_col_stride, int split_k) {
    const int64_t total = (int64_t) M * (int64_t) N;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int c = (int) (idx / M);
    const int r = (int) (idx - (int64_t) c * M);
    const size_t slice = (size_t) M * (size_t) N;
    float sum = tmp_splitk[idx];
    for (int s = 1; s < split_k; ++s) {
        sum += tmp_splitk[(size_t) s * slice + idx];
    }
    D[(int64_t) c * d_col_stride + r] = sum;
}

template <int BM, int BN, int MIN_BLOCKS_PER_SM>
static __global__ __launch_bounds__((BM / 16) * 32, MIN_BLOCKS_PER_SM)
void q8_0_gemm_fast_sk2(
        const uint8_t * __restrict__ X,
        const block_q8_1_mmq * __restrict__ Y,
        float * __restrict__ D,
        float * __restrict__ tmp_fixup,
        int M, int N, int K,
        int64_t x_row_stride_g, int64_t d_col_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES_N = BN / 8;
    const int cid     = blockIdx.x;
    const int n_ctas  = gridDim.x;
    const int nty     = (M + BM - 1) / BM;
    const int n_kb128 = K >> 7;
    const int total_tiles = nty * n_kb128;
    const int t_beg = (int) (((int64_t) cid * total_tiles) / n_ctas);
    const int t_end = (int) (((int64_t) (cid + 1) * total_tiles) / n_ctas);
    if (t_beg >= t_end) { return; }

    extern __shared__ uint8_t smem[];
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int sub     = lane & 3;

    int t = t_beg;
    while (t < t_end) {
        const int m_tile = t / n_kb128;
        const int kb_beg = t - m_tile * n_kb128;
        const int kb_end = min(n_kb128, kb_beg + (t_end - t));
        float acc[NTILES_N][4];
#pragma unroll
        for (int j = 0; j < NTILES_N; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f; }
        q8_0_run_k_range<BM, BN>(X, Y, smem, M, N, x_row_stride_g, m_tile, kb_beg, kb_end, acc);

        if (kb_beg == 0) {
            const int r0 = m_tile * BM + warp_id * 16 + group;
            const int r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < NTILES_N; ++j) {
                const int c0 = j * 8 + sub * 2;
                if (c0 < N) {
                    if (r0 < M) { D[(int64_t) c0 * d_col_stride + r0] = acc[j][0]; }
                    if (r1 < M) { D[(int64_t) c0 * d_col_stride + r1] = acc[j][2]; }
                }
                if (c0 + 1 < N) {
                    if (r0 < M) { D[(int64_t) (c0 + 1) * d_col_stride + r0] = acc[j][1]; }
                    if (r1 < M) { D[(int64_t) (c0 + 1) * d_col_stride + r1] = acc[j][3]; }
                }
            }
        } else {
            float * fx = tmp_fixup + (size_t) cid * (BM * BN);
            const int r0 = warp_id * 16 + group;
            const int r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < NTILES_N; ++j) {
                const int c0 = j * 8 + sub * 2;
                fx[(size_t) (c0 + 0) * BM + r0] = acc[j][0];
                fx[(size_t) (c0 + 1) * BM + r0] = acc[j][1];
                fx[(size_t) (c0 + 0) * BM + r1] = acc[j][2];
                fx[(size_t) (c0 + 1) * BM + r1] = acc[j][3];
            }
        }
        t += (kb_end - kb_beg);
        if (t < t_end) { __syncthreads(); }
    }
#else
    GGML_UNUSED_VARS(X, Y, D, tmp_fixup, M, N, K, x_row_stride_g, d_col_stride);
#endif
}

template <int BM, int BN>
static __global__ void q8_0_gemm_fast_sk2_fixup(
        float * __restrict__ D,
        const float * __restrict__ tmp_fixup,
        int M, int N, int n_kb128, int n_ctas, int64_t d_col_stride) {
    const int cid = blockIdx.x;
    const int nty = (M + BM - 1) / BM;
    const int total_tiles = nty * n_kb128;
    const int t_beg = (int) (((int64_t) cid * total_tiles) / n_ctas);
    const int t_end = (int) (((int64_t) (cid + 1) * total_tiles) / n_ctas);
    if (t_beg >= t_end) { return; }

    const int m_tile = t_beg / n_kb128;
    const int kb_beg = t_beg - m_tile * n_kb128;
    if (kb_beg == 0) { return; }

    // Unique deterministic reduction owner for m_tile (matching mul_mat_q_stream_k_fixup):
    // only the CTA whose interval reaches or crosses the end of m_tile reduces all fixup
    // partials for m_tile in ascending CTA / K-chunk order.
    const int tile_end = (m_tile + 1) * n_kb128;
    if (t_end < tile_end) { return; }

    // Because mmq_make_launch_plan enters stream-K only when nty64 >= nsm (nty >= nsm/2)
    // and n_kb128 >= 4, total_tiles >= 2*nsm > n_ctas, so every CTA in [c_first, cid] is non-empty.
    // Still handle total_tiles < n_ctas defensively outside the inner element loop.
    int c_first = cid;
    while (c_first > 0) {
        const int prev_beg = (int) (((int64_t) (c_first - 1) * total_tiles) / n_ctas);
        const int prev_end = (int) (((int64_t) c_first * total_tiles) / n_ctas);
        if (prev_beg >= prev_end) {
            --c_first;
            continue;
        }
        const int prev_tile = prev_beg / n_kb128;
        const int prev_kb   = prev_beg - prev_tile * n_kb128;
        if (prev_tile == m_tile && prev_kb != 0) {
            --c_first;
        } else {
            break;
        }
    }
    const bool all_nonempty = (total_tiles >= n_ctas);

    const int m0 = m_tile * BM;
    const size_t slot_elems = (size_t) BM * (size_t) BN;
    if (m0 + BM <= M && (((uintptr_t) D) & 15u) == 0u && (d_col_stride & 3) == 0 && (m0 & 3) == 0) {
        constexpr int BM4 = BM / 4;
        const int total_v4 = BM4 * N;
        for (int idx = threadIdx.x; idx < total_v4; idx += blockDim.x) {
            const int c  = idx / BM4;
            const int r4 = idx - c * BM4;
            float4 * dst4 = reinterpret_cast<float4 *>(D + (int64_t) c * d_col_stride + m0) + r4;
            float4 acc = *dst4;
            if (all_nonempty) {
                for (int k_cid = c_first; k_cid <= cid; ++k_cid) {
                    const float * fx = tmp_fixup + (size_t) k_cid * slot_elems;
                    const float4 b = reinterpret_cast<const float4 *>(fx + (size_t) c * BM)[r4];
                    acc.x += b.x;
                    acc.y += b.y;
                    acc.z += b.z;
                    acc.w += b.w;
                }
            } else {
                for (int k_cid = c_first; k_cid <= cid; ++k_cid) {
                    const int kb0 = (int) (((int64_t) k_cid * total_tiles) / n_ctas);
                    const int kb1 = (int) (((int64_t) (k_cid + 1) * total_tiles) / n_ctas);
                    if (kb0 >= kb1) { continue; }
                    const float * fx = tmp_fixup + (size_t) k_cid * slot_elems;
                    const float4 b = reinterpret_cast<const float4 *>(fx + (size_t) c * BM)[r4];
                    acc.x += b.x;
                    acc.y += b.y;
                    acc.z += b.z;
                    acc.w += b.w;
                }
            }
            __stcs(dst4, acc);
        }
    } else {
        const int total_elems = BM * N;
        for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
            const int c = idx / BM, r = idx - c * BM, gr = m0 + r;
            if (gr < M) {
                float acc = D[(int64_t) c * d_col_stride + gr];
                for (int k_cid = c_first; k_cid <= cid; ++k_cid) {
                    if (!all_nonempty) {
                        const int kb0 = (int) (((int64_t) k_cid * total_tiles) / n_ctas);
                        const int kb1 = (int) (((int64_t) (k_cid + 1) * total_tiles) / n_ctas);
                        if (kb0 >= kb1) { continue; }
                    }
                    const float * fx = tmp_fixup + (size_t) k_cid * slot_elems;
                    acc += fx[(size_t) c * BM + r];
                }
                D[(int64_t) c * d_col_stride + gr] = acc;
            }
        }
    }
}

static inline constexpr bool q8_0_fast_bn_supported(int bn) {
    return bn == 16 || bn == 24 || bn == 32 || bn == 40 || bn == 48 || bn == 64 || bn == 80;
}

static inline size_t q8_0_fast_smem_bytes(int bm, int bn) {
    return (size_t) 2 * ((size_t) bm * (bm == 128 ? 160 : 144) + (size_t) bn * sizeof(block_q8_1_mmq));
}

template <int BN>
static inline int q8_0_fast_bm64_max_blocks_per_sm(int dev_id, size_t smem) {
    static int cache[GGML_CUDA_MAX_DEVICES] = {};
    int mb = cache[dev_id];
    if (mb > 0) {
        return mb;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<64, BN, 2>), smem);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, q8_0_gemm_fast_splitk<64, BN, 2>, 128, smem));
    cache[dev_id] = mb > 0 ? mb : 1;
    return cache[dev_id];
}

template <int BN>
static inline void launch_q8_0_fast_direct(
        const void * x, const void * y, float * dst,
        int M, int N, int K, int64_t x_row_stride_bytes, int64_t d_col_stride,
        int grid_x, size_t smem, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<128, BN, 1>), smem);
    q8_0_gemm_fast_splitk<128, BN, 1><<<dim3(grid_x, 1, 1), 256, smem, stream>>>(
        reinterpret_cast<const uint8_t *>(x),
        reinterpret_cast<const block_q8_1_mmq *>(y),
        dst, nullptr, M, N, K, x_row_stride_bytes, d_col_stride, 1);
}

template <int BN>
static inline void launch_q8_0_fast_stream_k(
        const void * x, const void * y, float * dst, float * tmp_fixup,
        int M, int N, int K, int64_t x_row_stride_bytes, int64_t d_col_stride,
        int grid_x, size_t smem, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_sk2<128, BN, 1>), smem);
    q8_0_gemm_fast_sk2<128, BN, 1><<<grid_x, 256, smem, stream>>>(
        reinterpret_cast<const uint8_t *>(x),
        reinterpret_cast<const block_q8_1_mmq *>(y),
        dst, tmp_fixup, M, N, K, x_row_stride_bytes, d_col_stride);
    CUDA_CHECK(cudaGetLastError());
    q8_0_gemm_fast_sk2_fixup<128, BN><<<grid_x, 128, 0, stream>>>(
        dst, tmp_fixup, M, N, K >> 7, grid_x, d_col_stride);
}

template <int BN>
static inline void launch_q8_0_fast_split_k(
        const void * x, const void * y, float * dst, float * tmp_splitk,
        int M, int N, int K, int64_t x_row_stride_bytes, int64_t d_col_stride,
        int grid_x, int split_k, size_t smem, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<64, BN, 2>), smem);
    q8_0_gemm_fast_splitk<64, BN, 2><<<dim3(grid_x, split_k, 1), 128, smem, stream>>>(
        reinterpret_cast<const uint8_t *>(x),
        reinterpret_cast<const block_q8_1_mmq *>(y),
        dst, split_k > 1 ? tmp_splitk : nullptr, M, N, K, x_row_stride_bytes, d_col_stride, split_k);
    if (split_k > 1) {
        CUDA_CHECK(cudaGetLastError());
        const int64_t total = (int64_t) M * (int64_t) N;
        const int rgrid = (int) ((total + 255) / 256);
        q8_0_splitk_reduce_kernel<<<rgrid, 256, 0, stream>>>(tmp_splitk, dst, M, N, d_col_stride, split_k);
    }
}

#else

static inline constexpr bool q8_0_fast_bn_supported(int bn) {
    GGML_UNUSED(bn);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace ggml_cuda_q8_fast
