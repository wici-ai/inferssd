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
    const float * fx = tmp_fixup + (size_t) cid * (BM * BN);
    const int m0 = m_tile * BM;
    if (m0 + BM <= M && (((uintptr_t) D) & 15u) == 0u && (d_col_stride & 3) == 0 && (m0 & 3) == 0) {
        constexpr int BM4 = BM / 4;
        const int total_v4 = BM4 * N;
        for (int idx = threadIdx.x; idx < total_v4; idx += blockDim.x) {
            const int c  = idx / BM4;
            const int r4 = idx - c * BM4;
            float4 * dst4 = reinterpret_cast<float4 *>(D + (int64_t) c * d_col_stride + m0) + r4;
            const float4 a = *dst4;
            const float4 b = reinterpret_cast<const float4 *>(fx + (size_t) c * BM)[r4];
            __stcs(dst4, make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w));
        }
    } else {
        const int total_elems = BM * N;
        for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
            const int c = idx / BM, r = idx - c * BM, gr = m0 + r;
            if (gr < M) { D[(int64_t) c * d_col_stride + gr] += fx[(size_t) c * BM + r]; }
        }
    }
}

static inline size_t q8_0_fast_smem_bytes(int BM, int BN) {
    return (size_t) 2 * ((size_t) BM * (BM == 128 ? 160 : 144) + (size_t) BN * sizeof(block_q8_1_mmq));
}

template <int BN>
static inline int q8_0_fast_max_blocks_per_sm(int dev_id, int BM, size_t smem) {
    static int cache[GGML_CUDA_MAX_DEVICES][2] = {};
    const int slot = (BM == 32) ? 0 : 1;
    int mb = cache[dev_id][slot];
    if (mb > 0) {
        return mb;
    }
    if (BM == 32) {
        CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<32, BN, 3>), smem);
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, q8_0_gemm_fast_splitk<32, BN, 3>, 64, smem));
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<64, BN, 2>), smem);
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, q8_0_gemm_fast_splitk<64, BN, 2>, 128, smem));
    }
    cache[dev_id][slot] = mb > 0 ? mb : 1;
    return cache[dev_id][slot];
}

struct q8_0_fast_plan {
    bool   eligible   = false;
    int    bm         = 0;
    int    sk         = 1;
    bool   use_sk2    = false;
    bool   need_fixup = false;
    size_t smem       = 0;
    size_t pool_bytes = 0;
};

// Unified tile & split-K planner shared by launch_mul_mat_q<GGML_TYPE_Q8_0, BN>
// and ggml_cuda_mul_mat_q_pool_size. All cutoffs derive from tile geometry,
// device SM count, dynamic shared-memory limit, and launch_mul_mat_q wave efficiency:
//  - BM=128 (8 warps/CTA, 16-byte cp.async.cg): chosen whenever M-tiles fill >= 1 full
//    SM wave (nty128 >= nsm) or >= 75% of one wave with >= 3 K-tiles (amortizing K-loop
//    pipelining without split-K reduction overhead). Whole-tile multiples (nty128 % nsm == 0)
//    and >= 90% wave-efficient grids run direct with zero fixup, matching launch_mul_mat_q.
//  - BM=64 (4 warps/CTA) / BM=32 (2 warps/CTA): chosen when BM=128 underfills the GPU.
//    BM=32 is used when BM=64 produces <= nsm/8 tiles (small M <= 512 on ~64-82 SM GPUs),
//    doubling M-parallelism before splitting K. Split-K fills one resident occupancy wave
//    (max_blocks_per_sm * nsm, or 2*nsm upper bound for pool sizing without kernel handle),
//    capped at n_kb128 / 2 so each split keeps >= 2 K-tiles for double-buffered overlap.
static inline q8_0_fast_plan q8_0_fast_make_plan(
        int BN,
        int64_t ne00, int64_t ne01, int64_t ne11,
        int64_t x_row_stride_bytes,
        const void * src0_d, const void * src1_q8_1_ptr,
        int max_blocks_per_sm_hint = 0) {
    q8_0_fast_plan plan;
    const int id = ggml_cuda_get_device();
    const auto & dev = ggml_cuda_info().devices[id];
    const int cc = dev.cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
        ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return plan;
    }
    if (BN != 16 && BN != 32 && BN != 48 && BN != 64 && BN != 80) {
        return plan;
    }
    if (ne00 < 128 || ne00 > INT_MAX || (ne00 % 128) != 0 ||
        ne01 < 32 || ne01 > INT_MAX || ne11 < 9 || ne11 > BN) {
        return plan;
    }
    if ((x_row_stride_bytes & 7) != 0) {
        return plan;
    }
    if (src0_d != nullptr && ((((uintptr_t) src0_d) & 7u) != 0u)) {
        return plan;
    }
    if (src1_q8_1_ptr != nullptr && ((((uintptr_t) src1_q8_1_ptr) & 15u) != 0u)) {
        return plan;
    }

    const int M = (int) ne01;
    const int N = (int) ne11;
    const int K = (int) ne00;
    const int nsm = dev.nsm;
    const int n_kb128 = K >> 7;
    const int nty128  = (M + 127) / 128;

    if (nty128 >= nsm) {
        plan.bm = 128;
        const int tiles_nwaves = (nty128 + nsm - 1) / nsm;
        const int tiles_efficiency_percent = 100 * nty128 / (nsm * tiles_nwaves);
        const bool whole_tiles = (nty128 % nsm) == 0;
        if (whole_tiles || tiles_efficiency_percent >= 90 || n_kb128 < 4) {
            plan.use_sk2    = false;
            plan.need_fixup = false;
            plan.sk         = 1;
            plan.pool_bytes = 0;
        } else {
            plan.use_sk2    = true;
            plan.need_fixup = true;
            plan.sk         = 1;
            plan.pool_bytes = ggml_cuda_pool_alloc_size((size_t) nsm * 128 * (size_t) BN * sizeof(float));
        }
    } else if (nty128 * 4 >= nsm * 3 && n_kb128 > 2) {
        // >= 75% of 1 wave at BM=128 with > 2 K-tiles: direct 128-row cp.async.cg avoids split-K reduction.
        plan.bm         = 128;
        plan.use_sk2    = false;
        plan.need_fixup = false;
        plan.sk         = 1;
        plan.pool_bytes = 0;
    } else {
        const int nty64 = (M + 63) / 64;
        // Prefer BM=32 when BM=64 produces <= nsm/8 tiles so M-parallelism doubles before splitting K.
        const bool use_bm32 = (nty64 * 8 <= nsm);
        plan.bm = use_bm32 ? 32 : 64;
        const int nty = (M + plan.bm - 1) / plan.bm;
        const int mb_sm = max_blocks_per_sm_hint > 0 ? max_blocks_per_sm_hint : (use_bm32 ? 3 : 2);
        const int target_ctas = mb_sm * nsm;
        int sk = 1;
        if (nty < nsm && n_kb128 >= 2) {
            const int sk_wave = std::max(1, target_ctas / nty);
            // Keep >= 2 K-tiles per split so double-buffered cp.async overlaps compute.
            const int sk_max  = std::max(1, n_kb128 / 2);
            sk = std::min(sk_wave, sk_max);
        }
        plan.sk         = sk;
        plan.use_sk2    = false;
        plan.need_fixup = (sk > 1);
        plan.pool_bytes = sk > 1 ? ggml_cuda_pool_alloc_size((size_t) sk * (size_t) M * (size_t) N * sizeof(float)) : 0;
    }

    plan.smem = q8_0_fast_smem_bytes(plan.bm, BN);
    if (plan.smem > dev.smpbo) {
        return plan;
    }
    plan.eligible = true;
    return plan;
}

static inline size_t q8_0_fast_scratch_pool_size(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids) {
    if (ids != nullptr || src0->type != GGML_TYPE_Q8_0) {
        return 0;
    }
    if (src0->ne[2] != 1 || src1->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return 0;
    }
    const int64_t N = src1->ne[1];
    if (N < 9 || N > 80) {
        return 0;
    }
    const int BN = (int) (((N + 15) / 16) * 16);
    const q8_0_fast_plan plan = q8_0_fast_make_plan(
        BN, src0->ne[0], src0->ne[1], N, (int64_t) src0->nb[1], nullptr, nullptr, 0);
    return plan.eligible ? plan.pool_bytes : 0;
}

template <int BN>
static inline bool try_launch_q8_0_fast_from_args(
        ggml_backend_cuda_context & ctx,
        const mmq_args & args,
        cudaStream_t stream) {
    if constexpr (BN != 16 && BN != 32 && BN != 48 && BN != 64 && BN != 80) {
        GGML_UNUSED_VARS(ctx, args, stream);
        return false;
    } else {
        if (!args.use_stream_k ||
            args.ids_dst != nullptr || args.expert_bounds != nullptr || args.x_channel_ids != nullptr ||
            args.nchannels_x != 1 || args.nchannels_y != 1 ||
            args.nsamples_x != 1 || args.nsamples_y != 1) {
            return false;
        }
        const int64_t x_row_stride_g = (int64_t) args.stride_row_x * (int64_t) sizeof(block_q8_0);
        // Probe quick eligibility first to get bm/smem, then refine sk with actual device occupancy.
        q8_0_fast_plan plan = q8_0_fast_make_plan(
            BN, args.ncols_x, args.nrows_x, args.ncols_dst, x_row_stride_g, args.x, args.y, 0);
        if (!plan.eligible) {
            return false;
        }
        const int id  = ggml_cuda_get_device();
        const int nsm = ggml_cuda_info().devices[id].nsm;
        if (plan.bm < 128) {
            const int mb_sm = q8_0_fast_max_blocks_per_sm<BN>(id, plan.bm, plan.smem);
            plan = q8_0_fast_make_plan(
                BN, args.ncols_x, args.nrows_x, args.ncols_dst, x_row_stride_g, args.x, args.y, mb_sm);
            if (!plan.eligible) {
                return false;
            }
        }

        const uint8_t * X = reinterpret_cast<const uint8_t *>(args.x);
        const block_q8_1_mmq * Y = reinterpret_cast<const block_q8_1_mmq *>(args.y);
        float * D = args.dst;
        const int M = (int) args.nrows_x;
        const int N = (int) args.ncols_dst;
        const int K = (int) args.ncols_x;
        const int64_t d_col_stride = args.nrows_dst;
        const int n_kb128 = K >> 7;

        if (plan.bm == 128 && !plan.use_sk2) {
            const int nty128 = (M + 127) / 128;
            CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<128, BN, 1>), plan.smem);
            q8_0_gemm_fast_splitk<128, BN, 1><<<dim3(nty128, 1, 1), 256, plan.smem, stream>>>(
                X, Y, D, nullptr, M, N, K, x_row_stride_g, d_col_stride, 1);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }

        if (plan.use_sk2) {
            // nty128 > nsm guarantees each CTA spans > n_kb128 tiles, so at most one CTA
            // splits any m_tile boundary (kb_beg > 0) and fixup writes are race-free.
            CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_sk2<128, BN, 1>), plan.smem);
            ggml_cuda_pool_alloc<float> tmp_fixup(ctx.pool(id), (size_t) nsm * 128 * BN);
            q8_0_gemm_fast_sk2<128, BN, 1><<<dim3(nsm, 1, 1), 256, plan.smem, stream>>>(
                X, Y, D, tmp_fixup.get(), M, N, K, x_row_stride_g, d_col_stride);
            CUDA_CHECK(cudaGetLastError());
            q8_0_gemm_fast_sk2_fixup<128, BN><<<dim3(nsm, 1, 1), 256, 0, stream>>>(
                D, tmp_fixup.get(), M, N, n_kb128, nsm, d_col_stride);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }

        const int nty = (M + plan.bm - 1) / plan.bm;
        ggml_cuda_pool_alloc<float> tmp_splitk(ctx.pool(id));
        if (plan.sk > 1) {
            tmp_splitk.alloc((size_t) plan.sk * (size_t) M * (size_t) N);
        }

        if (plan.bm == 32) {
            CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<32, BN, 3>), plan.smem);
            q8_0_gemm_fast_splitk<32, BN, 3><<<dim3(nty, plan.sk, 1), 64, plan.smem, stream>>>(
                X, Y, D, tmp_splitk.get(), M, N, K, x_row_stride_g, d_col_stride, plan.sk);
        } else {
            CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<64, BN, 2>), plan.smem);
            q8_0_gemm_fast_splitk<64, BN, 2><<<dim3(nty, plan.sk, 1), 128, plan.smem, stream>>>(
                X, Y, D, tmp_splitk.get(), M, N, K, x_row_stride_g, d_col_stride, plan.sk);
        }
        if (plan.sk > 1) {
            CUDA_CHECK(cudaGetLastError());
            const int64_t total = (int64_t) M * (int64_t) N;
            const int blocks = (int) ((total + 255) / 256);
            q8_0_splitk_reduce_kernel<<<blocks, 256, 0, stream>>>(
                tmp_splitk.get(), D, M, N, d_col_stride, plan.sk);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
}

#else
static inline size_t q8_0_fast_scratch_pool_size(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {
    return 0;
}

template <int BN>
static inline bool try_launch_q8_0_fast_from_args(
        ggml_backend_cuda_context & /*ctx*/,
        const mmq_args & /*args*/,
        cudaStream_t /*stream*/) {
    return false;
}
#endif

} // namespace ggml_cuda_q8_fast
