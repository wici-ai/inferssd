#pragma once

#include "common.cuh"
#include "mmq-q8-fast.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace ggml_cuda_q4_k_fast {

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ void unpack_pair_sc_m(
        int p, uint32_t s0, uint32_t s1, uint32_t s2,
        int & sc0, int & m0, int & sc1, int & m1) {
    if (p == 0) {
        sc0 = s0 & 63u;        m0 = s1 & 63u;
        sc1 = (s0 >> 8) & 63u; m1 = (s1 >> 8) & 63u;
    } else if (p == 1) {
        sc0 = (s0 >> 16) & 63u; m0 = (s1 >> 16) & 63u;
        sc1 = (s0 >> 24) & 63u; m1 = (s1 >> 24) & 63u;
    } else if (p == 2) {
        sc0 = (s2 & 15u) | ((s0 >> 2) & 48u);
        m0  = ((s2 >> 4) & 15u) | ((s1 >> 2) & 48u);
        sc1 = ((s2 >> 8) & 15u) | ((s0 >> 10) & 48u);
        m1  = ((s2 >> 12) & 15u) | ((s1 >> 10) & 48u);
    } else {
        sc0 = ((s2 >> 16) & 15u) | ((s0 >> 18) & 48u);
        m0  = ((s2 >> 20) & 15u) | ((s1 >> 18) & 48u);
        sc1 = ((s2 >> 24) & 15u) | ((s0 >> 26) & 48u);
        m1  = ((s2 >> 28) & 15u) | ((s1 >> 26) & 48u);
    }
}

// Double-buffered cp.async + s8 MMA BM=64 split-K GEMM for Q4_K x Q8_1_MMQ on Ampere+.
template <int BM, int BN, int MIN_BLOCKS_PER_SM>
static __global__ __launch_bounds__((BM / 16) * 32, MIN_BLOCKS_PER_SM)
void q4_k_gemm_fast_splitk(
        const uint8_t * __restrict__ X,
        const block_q8_1_mmq * __restrict__ Y,
        float * __restrict__ D,
        float * __restrict__ tmp_splitk,
        int M, int N, int K,
        int64_t x_row_stride_g, int64_t d_col_stride,
        int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(BM == 64, "q4_k_gemm_fast_splitk requires BM == 64");
    static_assert(sizeof(block_q4_K) == 144, "unexpected block_q4_K size");
    static_assert(sizeof(block_q8_1_mmq) == 144, "unexpected block_q8_1_mmq size");

    constexpr int NWARPS   = BM / 16;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int NTILES_N = BN / 8;
    constexpr int W_CHUNKS = BM * 9;
    constexpr int Y_CHUNKS = BN * 9;

    const int m_tile    = (int) blockIdx.x;
    const int split_idx = (int) blockIdx.y;
    const int n_kb256   = K >> 8;
    const int kb_beg    = (n_kb256 * split_idx) / split_k;
    const int kb_end    = (n_kb256 * (split_idx + 1)) / split_k;
    if (kb_beg >= kb_end) {
        return;
    }

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int lane_r0 = lane >> 2;
    const int lane_k4 = lane & 3;
    const int lane_c  = (lane & 3) * 2;
    const int bm_base = m_tile * BM;

    extern __shared__ uint8_t smem[];
    // Use base pointers + stage offsets instead of pointer arrays so ptxas does not spill a
    // 16-byte stack frame into local memory for dynamic stage indexing.
    block_q4_K * const sW_base     = reinterpret_cast<block_q4_K *>(smem);
    block_q8_1_mmq * const sY_base = reinterpret_cast<block_q8_1_mmq *>(sW_base + 2 * BM);

    float acc[NTILES_N][4];
#pragma unroll
    for (int n = 0; n < NTILES_N; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    }

    auto issue_W = [&](int stage, int kb) {
        uint8_t * dst = reinterpret_cast<uint8_t *>(sW_base + stage * BM);
#pragma unroll
        for (int c = tid; c < W_CHUNKS; c += NTHREADS) {
            const int r   = c / 9;
            const int off = (c % 9) * 16;
            const int gr  = (bm_base + r < M) ? (bm_base + r) : (M - 1);
            const uint8_t * src = X + (int64_t) gr * x_row_stride_g + (int64_t) kb * 144 + off;
            ggml_cuda_q8_fast::cp_async_cg_16(dst + r * 144 + off, src);
        }
    };
    auto issue_Y = [&](int stage, int ky128) {
        uint8_t * dst = reinterpret_cast<uint8_t *>(sY_base + stage * BN);
        const block_q8_1_mmq * src_row = Y + (int64_t) ky128 * N;
#pragma unroll
        for (int c = tid; c < Y_CHUNKS; c += NTHREADS) {
            const int col = c / 9;
            const int off = (c % 9) * 16;
            const int gc  = (col < N) ? col : (N - 1);
            const uint8_t * src = reinterpret_cast<const uint8_t *>(src_row + gc) + off;
            ggml_cuda_q8_fast::cp_async_ca_16(dst + col * 144 + off, src);
        }
    };

    const int r0_local = warp_id * 16 + lane_r0;
    const int r1_local = r0_local + 8;

    issue_W(0, kb_beg);
    issue_Y(0, kb_beg * 2);
    ggml_cuda_q8_fast::cp_async_commit();

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const int cur = (kb - kb_beg) & 1;
        const int nxt = cur ^ 1;

        ggml_cuda_q8_fast::cp_async_wait<0>();
        __syncthreads();

        issue_Y(1, kb * 2 + 1);
        ggml_cuda_q8_fast::cp_async_commit();
        if (kb + 1 < kb_end) {
            issue_W(nxt, kb + 1);
        }
        ggml_cuda_q8_fast::cp_async_commit();

        const block_q4_K * b0 = sW_base + cur * BM + r0_local;
        const block_q4_K * b1 = sW_base + cur * BM + r1_local;
        const float2 dm_r0 = __half22float2(b0->dm);
        const float2 dm_r1 = __half22float2(b1->dm);
        const uint32_t * p0 = reinterpret_cast<const uint32_t *>(b0->scales);
        const uint32_t * p1 = reinterpret_cast<const uint32_t *>(b1->scales);
        const uint32_t sc0_0 = p0[0], sc0_1 = p0[1], sc0_2 = p0[2];
        const uint32_t sc1_0 = p1[0], sc1_1 = p1[1], sc1_2 = p1[2];

#pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            if (half_idx == 1) {
                ggml_cuda_q8_fast::cp_async_wait<1>();
                __syncthreads();
                if (kb + 1 < kb_end) {
                    issue_Y(0, (kb + 1) * 2);
                }
                ggml_cuda_q8_fast::cp_async_commit();
            }
            const block_q8_1_mmq * ycur = sY_base + half_idx * BN;

#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int p_idx       = half_idx * 2 + pair;
                const int qs_byte_off = p_idx * 32;

                const uint32_t q0 = *reinterpret_cast<const uint32_t *>(b0->qs + qs_byte_off + lane_k4 * 4);
                const uint32_t q1 = *reinterpret_cast<const uint32_t *>(b1->qs + qs_byte_off + lane_k4 * 4);
                const uint32_t q2 = *reinterpret_cast<const uint32_t *>(b0->qs + qs_byte_off + 16 + lane_k4 * 4);
                const uint32_t q3 = *reinterpret_cast<const uint32_t *>(b1->qs + qs_byte_off + 16 + lane_k4 * 4);

                int sc0_lo, m0_lo, sc0_hi, m0_hi;
                int sc1_lo, m1_lo, sc1_hi, m1_hi;
                unpack_pair_sc_m(p_idx, sc0_0, sc0_1, sc0_2, sc0_lo, m0_lo, sc0_hi, m0_hi);
                unpack_pair_sc_m(p_idx, sc1_0, sc1_1, sc1_2, sc1_lo, m1_lo, sc1_hi, m1_hi);

#pragma unroll
                for (int nib = 0; nib < 2; ++nib) {
                    const int y_sb = pair * 2 + nib;
                    int a0, a1, a2, a3;
                    float2 dm0, dm1;
                    if (nib == 0) {
                        a0 = q0 & 0x0F0F0F0Fu;
                        a1 = q1 & 0x0F0F0F0Fu;
                        a2 = q2 & 0x0F0F0F0Fu;
                        a3 = q3 & 0x0F0F0F0Fu;
                        dm0 = make_float2(dm_r0.x * sc0_lo, -dm_r0.y * m0_lo);
                        dm1 = make_float2(dm_r1.x * sc1_lo, -dm_r1.y * m1_lo);
                    } else {
                        a0 = (q0 >> 4) & 0x0F0F0F0Fu;
                        a1 = (q1 >> 4) & 0x0F0F0F0Fu;
                        a2 = (q2 >> 4) & 0x0F0F0F0Fu;
                        a3 = (q3 >> 4) & 0x0F0F0F0Fu;
                        dm0 = make_float2(dm_r0.x * sc0_hi, -dm_r0.y * m0_hi);
                        dm1 = make_float2(dm_r1.x * sc1_hi, -dm_r1.y * m1_hi);
                    }

#pragma unroll
                    for (int n = 0; n < NTILES_N; ++n) {
                        const int c_base = n * 8;
                        const int32_t * y_qs = reinterpret_cast<const int32_t *>(ycur[c_base + lane_r0].qs);
                        const int b0_val = y_qs[y_sb * 8 + lane_k4];
                        const int b1_val = y_qs[y_sb * 8 + 4 + lane_k4];
                        const float2 ds0 = __half22float2(ycur[c_base + lane_c + 0].ds4[y_sb]);
                        const float2 ds1 = __half22float2(ycur[c_base + lane_c + 1].ds4[y_sb]);

                        int c0, c1, c2, c3;
                        ggml_cuda_q8_fast::mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0_val, b1_val);
                        acc[n][0] = fmaf(dm0.x * ds0.x, (float) c0, fmaf(dm0.y, ds0.y, acc[n][0]));
                        acc[n][1] = fmaf(dm0.x * ds1.x, (float) c1, fmaf(dm0.y, ds1.y, acc[n][1]));
                        acc[n][2] = fmaf(dm1.x * ds0.x, (float) c2, fmaf(dm1.y, ds0.y, acc[n][2]));
                        acc[n][3] = fmaf(dm1.x * ds1.x, (float) c3, fmaf(dm1.y, ds1.y, acc[n][3]));
                    }
                }
            }
        }
    }

    float * out_base   = (split_k > 1) ? (tmp_splitk + (size_t) split_idx * (size_t) M * (size_t) N) : D;
    int64_t out_stride = (split_k > 1) ? (int64_t) M : d_col_stride;
    const int r0 = bm_base + r0_local;
    const int r1 = bm_base + r1_local;
#pragma unroll
    for (int n = 0; n < NTILES_N; ++n) {
        const int c0 = n * 8 + lane_c;
        const int c1 = c0 + 1;
        if (c0 < N) {
            if (r0 < M) { out_base[(int64_t) c0 * out_stride + r0] = acc[n][0]; }
            if (r1 < M) { out_base[(int64_t) c0 * out_stride + r1] = acc[n][2]; }
        }
        if (c1 < N) {
            if (r0 < M) { out_base[(int64_t) c1 * out_stride + r0] = acc[n][1]; }
            if (r1 < M) { out_base[(int64_t) c1 * out_stride + r1] = acc[n][3]; }
        }
    }
#else
    GGML_UNUSED_VARS(X, Y, D, tmp_splitk, M, N, K, x_row_stride_g, d_col_stride, split_k);
#endif
}

static inline constexpr bool q4_k_fast_bn_supported(int bn) {
    return ggml_cuda_q8_fast::q8_0_fast_bn_supported(bn);
}

static inline size_t q4_k_fast_smem_bytes(int bm, int bn) {
    return (size_t) 2 * ((size_t) bm * sizeof(block_q4_K) + (size_t) bn * sizeof(block_q8_1_mmq));
}

template <int BN>
static inline int q4_k_fast_bm64_max_blocks_per_sm(int dev_id, size_t smem) {
    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    int mb = cache[dev_id].load(std::memory_order_relaxed);
    if (mb > 0) {
        return mb;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((q4_k_gemm_fast_splitk<64, BN, 2>), smem);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, q4_k_gemm_fast_splitk<64, BN, 2>, 128, smem));
    mb = mb > 0 ? mb : 1;
    cache[dev_id].store(mb, std::memory_order_relaxed);
    return mb;
}

template <int BN>
static inline void launch_q4_k_fast_split_k(
        const void * x, const void * y, float * dst, float * tmp_splitk,
        int M, int N, int K, int64_t x_row_stride_bytes, int64_t d_col_stride,
        int grid_x, int split_k, int nsm, size_t smem, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT((q4_k_gemm_fast_splitk<64, BN, 2>), smem);
    q4_k_gemm_fast_splitk<64, BN, 2><<<dim3(grid_x, split_k, 1), 128, smem, stream>>>(
        reinterpret_cast<const uint8_t *>(x),
        reinterpret_cast<const block_q8_1_mmq *>(y),
        dst, split_k > 1 ? tmp_splitk : nullptr, M, N, K, x_row_stride_bytes, d_col_stride, split_k);
    if (split_k > 1) {
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_q8_fast::launch_splitk_reduce(tmp_splitk, dst, M, N, d_col_stride, split_k, nsm, stream);
    }
}

#else

static inline constexpr bool q4_k_fast_bn_supported(int bn) {
    GGML_UNUSED(bn);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace ggml_cuda_q4_k_fast
