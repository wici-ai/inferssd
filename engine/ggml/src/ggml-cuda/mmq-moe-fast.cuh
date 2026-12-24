#pragma once

// High-bandwidth 2-stage cp.async sparse MoE MMQ kernels for Q4_K and Q5_K (BM=64, BN=8/16/32, sm_80+).
// Fuses active-tile prefix-sum compaction of expert_bounds directly into the kernel prologue (zero
// extra kernel launch, zero scratch buffer), double-buffers async global->SMEM weight fetches over
// register weight unpack and mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 Tensor Core math, and
// uses a single-buffered SMEM activation tile (sY) so BN=32 fits at high occupancy.
//
// Each tile unpacks its 64 weight rows once and dynamically iterates over n_groups = ceil(n_cols / 8)
// active 8-column activation groups (1 <= n_groups <= MAX_G), so sparse experts (<= 8 cols) pay
// BN=8 activation/MMA cost while skewed hot experts (> 8 cols) reuse unpacked weights across up to
// 32 columns in a single weight load.

#include "common.cuh"
#include "mma.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define MMQ_MOE_FAST_CPASYNC 1
#endif

static constexpr int MOE_FAST_MAX_EXPERTS = 512;

static __device__ __forceinline__ void moe_cp_async_16(void * smem_ptr, const void * glob_ptr) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    GGML_UNUSED_VARS(smem_ptr, glob_ptr);
#endif
}

static __device__ __forceinline__ void moe_cp_async_commit() {
#if defined(MMQ_MOE_FAST_CPASYNC)
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N>
static __device__ __forceinline__ void moe_cp_async_wait() {
#if defined(MMQ_MOE_FAST_CPASYNC)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

static __device__ __forceinline__ void moe_mma_m16n8k32_s8(
        int32_t * d, const uint32_t * a, const uint32_t * b, const int32_t * c) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    GGML_UNUSED_VARS(d, a, b, c);
#endif
}

// Register-only compile-time Q4_K / Q5_K scale & min decoder (zero local memory / stack frame).
template <int J>
static __device__ __forceinline__ void moe_decode_k45_scale_min(
        const uint32_t s0, const uint32_t s1, const uint32_t s2, float & sc_f, float & m_f) {
    uint32_t sc, m;
    if constexpr (J == 0)      { sc =  s0        & 63u; m =  s1        & 63u; }
    else if constexpr (J == 1) { sc = (s0 >>  8) & 63u; m = (s1 >>  8) & 63u; }
    else if constexpr (J == 2) { sc = (s0 >> 16) & 63u; m = (s1 >> 16) & 63u; }
    else if constexpr (J == 3) { sc = (s0 >> 24) & 63u; m = (s1 >> 24) & 63u; }
    else if constexpr (J == 4) { sc = ( s2        & 15u) | (((s0 >>  6) & 3u) << 4); m = ((s2 >>  4) & 15u) | (((s1 >>  6) & 3u) << 4); }
    else if constexpr (J == 5) { sc = ((s2 >>  8) & 15u) | (((s0 >> 14) & 3u) << 4); m = ((s2 >> 12) & 15u) | (((s1 >> 14) & 3u) << 4); }
    else if constexpr (J == 6) { sc = ((s2 >> 16) & 15u) | (((s0 >> 22) & 3u) << 4); m = ((s2 >> 20) & 15u) | (((s1 >> 22) & 3u) << 4); }
    else                       { sc = ((s2 >> 24) & 15u) | (((s0 >> 30) & 3u) << 4); m = ((s2 >> 28) & 15u) | (((s1 >> 30) & 3u) << 4); }
    sc_f = __uint2float_rn(sc);
    m_f  = __uint2float_rn(m);
}

// Load 2 K-slices (256 elems) for n_groups active 8-column groups of block_q8_1_mmq into sY.
// Only active columns (lc < g_n_cols) issue global cp.async loads; padded columns zero-fill SMEM
// locally so sparse tiles avoid redundant L2 traffic while keeping SMEM fully initialized.
template <int NTHREADS, int MAX_G>
static __device__ __forceinline__ void moe_issue_load_y256_groups(
        uint8_t * dstY,
        const block_q8_1_mmq * y_blocks,
        const int kb,
        const int64_t ncols_y,
        const int col_base,
        const int n_cols,
        const int n_groups,
        const int tid) {
    constexpr int NB_Y_GROUP = 2 * 8 * (int) sizeof(block_q8_1_mmq); // 2304 B
    #pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
        if (g >= n_groups) {
            break;
        }
        const int g_col_base = col_base + g * 8;
        const int g_n_cols   = min(8, n_cols - g * 8);
        uint8_t * dst_g      = dstY + g * NB_Y_GROUP;
        #pragma unroll
        for (int v = tid; v < 144; v += NTHREADS) {
            const int sl_col = v / 9;       // 0..15
            const int c16    = v - sl_col * 9;
            const int sl     = sl_col >> 3; // 0..1
            const int lc     = sl_col & 7;  // 0..7
            if (lc < g_n_cols) {
                const uint8_t * src = reinterpret_cast<const uint8_t *>(
                    y_blocks + (size_t) (kb * 2 + sl) * (size_t) ncols_y + (size_t) (g_col_base + lc)) + c16 * 16;
                moe_cp_async_16(dst_g + v * 16, src);
            } else {
                *reinterpret_cast<uint4 *>(dst_g + v * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

static __device__ __forceinline__ void moe_write_back_bn8(
        const float acc[4],
        const int r0,
        const int r1,
        const int n_cols,
        const int t4,
        const int * __restrict__ ids_dst_s,
        float * __restrict__ dst,
        const int64_t stride_col_dst) {
    const int c0 = 2 * t4 + 0;
    const int c1 = 2 * t4 + 1;
    if (c0 < n_cols) {
        const int d0 = ids_dst_s[c0];
        __stcs(&dst[(size_t) d0 * (size_t) stride_col_dst + r0], acc[0]);
        __stcs(&dst[(size_t) d0 * (size_t) stride_col_dst + r1], acc[2]);
    }
    if (c1 < n_cols) {
        const int d1 = ids_dst_s[c1];
        __stcs(&dst[(size_t) d1 * (size_t) stride_col_dst + r0], acc[1]);
        __stcs(&dst[(size_t) d1 * (size_t) stride_col_dst + r1], acc[3]);
    }
}

// Compute one 64-element Q4_K or Q5_K chunk (even 32 + odd 32) across n_groups active 8-column groups.
// Unpacks the 64 weight rows once in registers and reuses them across all active groups in the tile.
template <ggml_type TYPE, int C_IDX, int MAX_G>
static __device__ __forceinline__ void moe_q45k_chunk_compute(
        const uint8_t * b0,
        const uint8_t * b1,
        const float2 dm0,
        const float2 dm1,
        const uint32_t s00, const uint32_t s01, const uint32_t s02,
        const uint32_t s10, const uint32_t s11, const uint32_t s12,
        const uint8_t * curY,
        const int n_groups,
        const int grp,
        const int t4,
        float acc[MAX_G][4]) {
    constexpr int QS_OFF     = (TYPE == GGML_TYPE_Q4_K) ? 16 : 48;
    constexpr int NB_Y_GROUP = 2 * 8 * (int) sizeof(block_q8_1_mmq); // 2304 B
    const uint32_t * q0 = reinterpret_cast<const uint32_t *>(b0 + QS_OFF + C_IDX * 32);
    const uint32_t * q1 = reinterpret_cast<const uint32_t *>(b1 + QS_OFF + C_IDX * 32);
    const uint32_t w0_lo = q0[t4], w0_hi = q0[4 + t4];
    const uint32_t w1_lo = q1[t4], w1_hi = q1[4 + t4];

    uint32_t a_e[4] = {
        w0_lo & 0x0F0F0F0Fu, w1_lo & 0x0F0F0F0Fu,
        w0_hi & 0x0F0F0F0Fu, w1_hi & 0x0F0F0F0Fu
    };
    uint32_t a_o[4] = {
        (w0_lo >> 4) & 0x0F0F0F0Fu, (w1_lo >> 4) & 0x0F0F0F0Fu,
        (w0_hi >> 4) & 0x0F0F0F0Fu, (w1_hi >> 4) & 0x0F0F0F0Fu
    };

    if constexpr (TYPE == GGML_TYPE_Q5_K) {
        const uint32_t * h0 = reinterpret_cast<const uint32_t *>(b0 + 16);
        const uint32_t * h1 = reinterpret_cast<const uint32_t *>(b1 + 16);
        const uint32_t h0_lo = h0[t4], h0_hi = h0[4 + t4];
        const uint32_t h1_lo = h1[t4], h1_hi = h1[4 + t4];
        constexpr uint32_t BE = 2 * C_IDX;
        constexpr uint32_t BO = 2 * C_IDX + 1;
        a_e[0] |= ((h0_lo >> BE) & 0x01010101u) << 4;
        a_e[1] |= ((h1_lo >> BE) & 0x01010101u) << 4;
        a_e[2] |= ((h0_hi >> BE) & 0x01010101u) << 4;
        a_e[3] |= ((h1_hi >> BE) & 0x01010101u) << 4;
        a_o[0] |= ((h0_lo >> BO) & 0x01010101u) << 4;
        a_o[1] |= ((h1_lo >> BO) & 0x01010101u) << 4;
        a_o[2] |= ((h0_hi >> BO) & 0x01010101u) << 4;
        a_o[3] |= ((h1_hi >> BO) & 0x01010101u) << 4;
    }

    float s0e, m0e, s1e, m1e, s0o, m0o, s1o, m1o;
    moe_decode_k45_scale_min<2 * C_IDX + 0>(s00, s01, s02, s0e, m0e);
    moe_decode_k45_scale_min<2 * C_IDX + 0>(s10, s11, s12, s1e, m1e);
    moe_decode_k45_scale_min<2 * C_IDX + 1>(s00, s01, s02, s0o, m0o);
    moe_decode_k45_scale_min<2 * C_IDX + 1>(s10, s11, s12, s1o, m1o);

    const float d0e = dm0.x * s0e, n0e = dm0.y * m0e;
    const float d1e = dm1.x * s1e, n1e = dm1.y * m1e;
    const float d0o = dm0.x * s0o, n0o = dm0.y * m0o;
    const float d1o = dm1.x * s1o, n1o = dm1.y * m1o;

    constexpr int Y_SL = C_IDX >> 1;
    constexpr int Y_SE = (C_IDX & 1) * 2;
    constexpr int Y_SO = Y_SE + 1;

    #pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
        if (g >= n_groups) {
            break;
        }
        const block_q8_1_mmq * y_slice = reinterpret_cast<const block_q8_1_mmq *>(curY + g * NB_Y_GROUP) + Y_SL * 8;
        const block_q8_1_mmq * yb      = y_slice + grp;

        const uint32_t * ye = reinterpret_cast<const uint32_t *>(yb->qs + Y_SE * 32);
        const uint32_t * yo = reinterpret_cast<const uint32_t *>(yb->qs + Y_SO * 32);
        uint32_t be[2] = { ye[t4], ye[4 + t4] };
        uint32_t bo[2] = { yo[t4], yo[4 + t4] };

        int32_t cz[4] = {0, 0, 0, 0}, re[4], ro[4];
        moe_mma_m16n8k32_s8(re, a_e, be, cz);
        moe_mma_m16n8k32_s8(ro, a_o, bo, cz);

        const block_q8_1_mmq * yc0 = y_slice + (2 * t4 + 0);
        const block_q8_1_mmq * yc1 = y_slice + (2 * t4 + 1);
        const float2 dsc0e = __half22float2(yc0->ds4[Y_SE]);
        const float2 dsc1e = __half22float2(yc1->ds4[Y_SE]);
        const float2 dsc0o = __half22float2(yc0->ds4[Y_SO]);
        const float2 dsc1o = __half22float2(yc1->ds4[Y_SO]);

        acc[g][0] += __int2float_rn(re[0]) * d0e * dsc0e.x - n0e * dsc0e.y
                   + __int2float_rn(ro[0]) * d0o * dsc0o.x - n0o * dsc0o.y;
        acc[g][1] += __int2float_rn(re[1]) * d0e * dsc1e.x - n0e * dsc1e.y
                   + __int2float_rn(ro[1]) * d0o * dsc1o.x - n0o * dsc1o.y;
        acc[g][2] += __int2float_rn(re[2]) * d1e * dsc0e.x - n1e * dsc0e.y
                   + __int2float_rn(ro[2]) * d1o * dsc0o.x - n1o * dsc0o.y;
        acc[g][3] += __int2float_rn(re[3]) * d1e * dsc1e.x - n1e * dsc1e.y
                   + __int2float_rn(ro[3]) * d1o * dsc1o.x - n1o * dsc1o.y;
    }
}

template <ggml_type TYPE, int MAX_G>
static __global__ __launch_bounds__(128)
void moe_q45k_cpasync_kernel(
        const char * __restrict__ x,
        const int * __restrict__ y,
        const int * __restrict__ ids_dst,
        const int * __restrict__ expert_bounds,
        float * __restrict__ dst,
        const int n_experts,
        const int nrows_x,
        const int stride_row_x,
        const int64_t stride_channel_x,
        const int64_t ncols_y,
        const int64_t stride_col_dst,
        const uint3 nty_fd) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    constexpr int BM = 64;
    constexpr int BN = 8 * MAX_G;
    constexpr int NB_W = (TYPE == GGML_TYPE_Q4_K) ? 144 : 176;
    constexpr int VEC16_PER_BLK = NB_W / 16; // 9 (Q4_K) or 11 (Q5_K)
    constexpr int W_VEC16 = BM * VEC16_PER_BLK;
    constexpr int NB_W_STAGE = BM * NB_W;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    extern __shared__ uint8_t smem[];
    __shared__ int ids_dst_s[BN];
    __shared__ int tile_prefix[MOE_FAST_MAX_EXPERTS + 1];
    __shared__ int warp_sums[4];

    // Fused deterministic inclusive scan of active tile counts over expert_bounds[0..n_experts].
    if (tid == 0) {
        tile_prefix[0] = 0;
    }
    int running = 0;
    for (int base = 0; base < n_experts; base += 128) {
        const int e = base + tid;
        int nt = 0;
        if (e < n_experts) {
            const int diff = expert_bounds[e + 1] - expert_bounds[e];
            nt = diff > 0 ? ((diff + BN - 1) / BN) : 0;
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, nt, off);
            if (lane >= off) {
                nt += v;
            }
        }
        if (lane == 31) {
            warp_sums[warp] = nt;
        }
        __syncthreads();
        int w_add = 0;
        for (int w = 0; w < warp; ++w) {
            w_add += warp_sums[w];
        }
        if (e < n_experts) {
            tile_prefix[e + 1] = running + w_add + nt;
        }
        running += warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        __syncthreads();
    }

    const int n_active    = tile_prefix[n_experts];
    const int nty         = (int) nty_fd.z;
    const int total_tiles = n_active * nty;
    if (total_tiles == 0) {
        return;
    }
    const int kb_total = stride_row_x;

    const block_q8_1_mmq * y_blocks = reinterpret_cast<const block_q8_1_mmq *>(y);
    uint8_t * sY = smem + 2 * NB_W_STAGE;

    // Balanced contiguous tile partitioning: each CTA processes consecutive row-tiles of the
    // same active expert for DRAM row-buffer locality and L1/L2 reuse of activations/bounds.
    const int q     = total_tiles / (int) gridDim.x;
    const int r     = total_tiles - q * (int) gridDim.x;
    const int t_beg = (int) blockIdx.x * q + min((int) blockIdx.x, r);
    const int t_end = t_beg + q + ((int) blockIdx.x < r ? 1 : 0);

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int active_idx = fastdiv(tile, nty_fd);
        const int it         = tile - active_idx * nty;

        // Binary search tile_prefix[0..n_experts] for largest zt with tile_prefix[zt] <= active_idx.
        int lo = 0;
        int hi = n_experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (tile_prefix[mid] <= active_idx) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const int zt = lo;
        const int jt = active_idx - tile_prefix[zt];

        const int col_low  = expert_bounds[zt];
        const int col_high = expert_bounds[zt + 1];
        const int col_base = col_low + jt * BN;
        const int n_cols   = min(BN, col_high - col_base);
        const int n_groups = (n_cols + 7) >> 3;
        const int m0       = it * BM;

        if (tid < BN) {
            const int idx = col_base + tid;
            ids_dst_s[tid] = tid < n_cols ? ids_dst[idx] : 0;
        }

        const uint8_t * W_base = reinterpret_cast<const uint8_t *>(x)
            + ((size_t) zt * (size_t) stride_channel_x + (size_t) m0 * (size_t) stride_row_x) * NB_W;

        float acc[MAX_G][4];
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
        }

        auto issue_load_w = [&](int kb, int st) {
            uint8_t * dstW = smem + st * NB_W_STAGE;
            #pragma unroll
            for (int v = tid; v < W_VEC16; v += 128) {
                const int row = v / VEC16_PER_BLK;
                const int c16 = v - row * VEC16_PER_BLK;
                const uint8_t * src = W_base + ((size_t) row * (size_t) stride_row_x + kb) * NB_W + c16 * 16;
                moe_cp_async_16(dstW + v * 16, src);
            }
        };

        issue_load_w(0, 0);
        moe_issue_load_y256_groups<128, MAX_G>(sY, y_blocks, 0, ncols_y, col_base, n_cols, n_groups, tid);
        moe_cp_async_commit();
        moe_cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (int kb = 0; kb < kb_total; ++kb) {
            if (kb + 1 < kb_total) {
                issue_load_w(kb + 1, stage ^ 1);
                moe_cp_async_commit();
            }

            const uint8_t * curW = smem + stage * NB_W_STAGE;
            const int r0 = warp * 16 + grp;
            const int r1 = r0 + 8;
            const uint8_t * b0 = curW + r0 * NB_W;
            const uint8_t * b1 = curW + r1 * NB_W;
            const float2 dm0 = __half22float2(*reinterpret_cast<const half2 *>(b0));
            const float2 dm1 = __half22float2(*reinterpret_cast<const half2 *>(b1));
            const uint32_t s00 = *reinterpret_cast<const uint32_t *>(b0 + 4);
            const uint32_t s01 = *reinterpret_cast<const uint32_t *>(b0 + 8);
            const uint32_t s02 = *reinterpret_cast<const uint32_t *>(b0 + 12);
            const uint32_t s10 = *reinterpret_cast<const uint32_t *>(b1 + 4);
            const uint32_t s11 = *reinterpret_cast<const uint32_t *>(b1 + 8);
            const uint32_t s12 = *reinterpret_cast<const uint32_t *>(b1 + 12);

            moe_q45k_chunk_compute<TYPE, 0, MAX_G>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, sY, n_groups, grp, t4, acc);
            moe_q45k_chunk_compute<TYPE, 1, MAX_G>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, sY, n_groups, grp, t4, acc);
            moe_q45k_chunk_compute<TYPE, 2, MAX_G>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, sY, n_groups, grp, t4, acc);
            moe_q45k_chunk_compute<TYPE, 3, MAX_G>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, sY, n_groups, grp, t4, acc);

            if (kb + 1 < kb_total) {
                __syncthreads();
                moe_issue_load_y256_groups<128, MAX_G>(sY, y_blocks, kb + 1, ncols_y, col_base, n_cols, n_groups, tid);
                moe_cp_async_commit();
                moe_cp_async_wait<0>();
                __syncthreads();
            }
            stage ^= 1;
        }

        const int r0 = m0 + warp * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int g = 0; g < MAX_G; ++g) {
            if (g >= n_groups) {
                break;
            }
            const int g_n_cols = min(8, n_cols - g * 8);
            moe_write_back_bn8(acc[g], r0, r1, g_n_cols, t4, ids_dst_s + g * 8, dst, stride_col_dst);
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, expert_bounds, dst, n_experts,
        nrows_x, stride_row_x, stride_channel_x, ncols_y, stride_col_dst, nty_fd);
#endif
}

template <ggml_type TYPE, int MAX_G>
static inline int moe_q45k_cpasync_max_blocks_per_sm(int dev_id, size_t smem) {
    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    int mb = cache[dev_id].load(std::memory_order_relaxed);
    if (mb > 0) {
        return mb;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((moe_q45k_cpasync_kernel<TYPE, MAX_G>), smem);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, moe_q45k_cpasync_kernel<TYPE, MAX_G>, 128, smem));
    mb = mb > 0 ? mb : 1;
    cache[dev_id].store(mb, std::memory_order_relaxed);
    return mb;
}

// Query hardware cudaDevAttrIntegrated directly (cached per device) because ggml_cuda_info().devices[].integrated
// is forced false for buffer placement. On integrated unified-memory GPUs (e.g., LPDDR5X SoCs), standard
// BM=128 L1/L2-cached MMQ already saturates memory bandwidth on sparse MoE, whereas discrete GDDR/HBM GPUs
// are padding/compute-bound in standard MMQ and gain 1.4x-3.2x from this compact cp.async kernel.
static inline bool moe_fast_device_is_integrated(int dev_id) {
    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    int state = cache[dev_id].load(std::memory_order_relaxed);
    if (state != 0) {
        return state > 0;
    }
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev_id) != cudaSuccess) {
        integrated = 0;
    }
    state = integrated ? 1 : -1;
    cache[dev_id].store(state, std::memory_order_relaxed);
    return state > 0;
}

static inline int ggml_cuda_moe_fast_select_max_g(const int64_t ncols_max) {
    if (ncols_max <= 8) {
        return 1; // BN = 8
    }
    if (ncols_max <= 16) {
        return 2; // BN = 16
    }
    return 4;     // BN = 32
}

template <ggml_type TYPE>
static inline bool ggml_cuda_moe_fast_eligible(
        const int dev_id,
        const int cc,
        const int mmq_x,
        const bool has_ids,
        const bool has_x_channel_ids,
        const int64_t ncols_x,
        const int64_t nrows_x,
        const int64_t ncols_dst,
        const int64_t nchannels_x,
        const int64_t nchannels_y,
        const int64_t nsamples_y,
        const int64_t stride_row_x_bytes,
        const void * x,
        const void * y) {
    if constexpr (TYPE != GGML_TYPE_Q4_K && TYPE != GGML_TYPE_Q5_K) {
        GGML_UNUSED_VARS(dev_id, cc, mmq_x, has_ids, has_x_channel_ids, ncols_x, nrows_x, ncols_dst,
            nchannels_x, nchannels_y, nsamples_y, stride_row_x_bytes, x, y);
        return false;
    } else {
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
            moe_fast_device_is_integrated(dev_id)) {
            return false;
        }
        constexpr int BN_BASE = 8;
        // Fused prefix-sum table invariant: tile_prefix holds MOE_FAST_MAX_EXPERTS + 1 entries.
        // Tile-width crossover: compact active-tile cp.async handles sparse (<= 8 cols) and skewed
        // hot experts (up to BN=32 cols/tile) whenever avg_cols <= BN_BASE (ncols_dst <= 8 * nchannels_x).
        if (mmq_x != BN_BASE || !has_ids || has_x_channel_ids || nsamples_y != 1 ||
            nchannels_y != nchannels_x || nchannels_y < 2 || nchannels_y > MOE_FAST_MAX_EXPERTS ||
            ncols_dst <= 0 || ncols_dst > 65535 ||
            ncols_dst > (int64_t) BN_BASE * nchannels_x) {
            return false;
        }
        if (ncols_x <= 0 || (ncols_x % QK_K) != 0) {
            return false;
        }
        if (GGML_PAD(ncols_x, MATRIX_ROW_PADDING) != ncols_x) {
            return false;
        }
        if (stride_row_x_bytes != (ncols_x / QK_K) * (int64_t) ggml_type_size(TYPE)) {
            return false;
        }
        constexpr int BM = 64;
        if (nrows_x < BM || (nrows_x % BM) != 0) {
            return false;
        }
        if ((((uintptr_t) x) & 15u) != 0 || (((uintptr_t) y) & 15u) != 0) {
            return false;
        }
        return true;
    }
}

template <ggml_type TYPE, int MAX_G>
static void ggml_cuda_launch_moe_fast_cpasync_g(
        const mmq_args & args,
        const int nsm,
        cudaStream_t stream) {
    constexpr int BM   = 64;
    constexpr int NB_W = (TYPE == GGML_TYPE_Q4_K) ? 144 : 176;
    constexpr size_t smem = 2 * BM * NB_W + MAX_G * 2 * 8 * sizeof(block_q8_1_mmq);
    const int nty = (int) (args.nrows_x / BM);
    const uint3 nty_fd = init_fastdiv_values(nty);
    const int64_t max_tiles = (int64_t) nty * args.ncols_dst;
    const int dev_id = ggml_cuda_get_device();
    const int ctas_per_sm = moe_q45k_cpasync_max_blocks_per_sm<TYPE, MAX_G>(dev_id, smem);
    const int n_ctas = (int) std::min<int64_t>((int64_t) nsm * ctas_per_sm, max_tiles);
    if (n_ctas <= 0) {
        return;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((moe_q45k_cpasync_kernel<TYPE, MAX_G>), smem);
    moe_q45k_cpasync_kernel<TYPE, MAX_G><<<n_ctas, 128, smem, stream>>>(
        args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
        (int) args.nchannels_y, (int) args.nrows_x, (int) args.stride_row_x,
        args.stride_channel_x, args.ncols_y, args.nrows_dst, nty_fd);
}

template <ggml_type TYPE>
static void ggml_cuda_launch_moe_fast_cpasync(
        const mmq_args & args,
        const int nsm,
        cudaStream_t stream) {
    if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
        const int max_g = ggml_cuda_moe_fast_select_max_g(args.ncols_max);
        if (max_g == 1) {
            ggml_cuda_launch_moe_fast_cpasync_g<TYPE, 1>(args, nsm, stream);
        } else if (max_g == 2) {
            ggml_cuda_launch_moe_fast_cpasync_g<TYPE, 2>(args, nsm, stream);
        } else {
            ggml_cuda_launch_moe_fast_cpasync_g<TYPE, 4>(args, nsm, stream);
        }
    } else {
        GGML_UNUSED_VARS(args, nsm, stream);
        GGML_ABORT("ggml_cuda_launch_moe_fast_cpasync called for unsupported type");
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
