#pragma once

// High-bandwidth 2-stage cp.async sparse MoE kernels for Q4_K, Q5_K, IQ4_XS, Q6_K (BN=8, sm_80+).
// Eliminates SMEM unpacked-weight round-trip and overlaps GDDR7 weight fetches with register unpack + MMA.
// Also uses read-only active_tiles + active_meta[0] with grid-stride scheduling so active_tiles can be
// cached and reused across gate_exps, up_exps, and down_exps.

#include "common.cuh"
#include "mma.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#define MMQ_MOE_FAST_CPASYNC 1
#endif

static __device__ __forceinline__ void moe_cp_async_16(void * smem_ptr, const void * glob_ptr) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

static __device__ __forceinline__ void moe_cp_async_8(void * smem_ptr, const void * glob_ptr) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

static __device__ __forceinline__ void moe_cp_async_4(void * smem_ptr, const void * glob_ptr) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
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
#endif
}

static __device__ __forceinline__ void moe_mma_m16n8k16_s8(
        int32_t * d, const uint32_t * a, const uint32_t b0, const int32_t * c) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b0),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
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

static __device__ __forceinline__ uint32_t moe_load_u32_b2(const uint8_t * p) {
    uint32_t lo = *reinterpret_cast<const uint16_t *>(p);
    uint32_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return lo | (hi << 16);
}

// Helper: load 2 K-slices (256 elems) of up to 8 columns of block_q8_1_mmq into sY[stage]
// sY[stage] layout: [2 slices][8 cols] of block_q8_1_mmq (2 * 8 * 144 = 2304 B = 144 x 16B).
template <int NTHREADS>
static __device__ __forceinline__ void moe_issue_load_y256(
        uint8_t * dstY,
        const block_q8_1_mmq * y_blocks,
        const int kb,
        const int ncols_y,
        const int col_base,
        const int n_cols,
        const int tid) {
    // 144 x 16B loads: slice in [0..1], col in [0..7], c16 in [0..8]
    #pragma unroll
    for (int v = tid; v < 144; v += NTHREADS) {
        const int sl_col = v / 9;       // 0..15
        const int c16    = v - sl_col * 9;
        const int sl     = sl_col >> 3; // 0..1
        const int lc     = sl_col & 7;  // 0..7
        const int c_use  = lc < n_cols ? lc : (n_cols - 1);
        const uint8_t * src = reinterpret_cast<const uint8_t *>(
            y_blocks + (size_t)(kb * 2 + sl) * ncols_y + (col_base + c_use)) + c16 * 16;
        moe_cp_async_16(dstY + v * 16, src);
    }
}

template <bool MOE_REDUCE>
static __device__ __forceinline__ void moe_write_back_bn8(
        const float acc[4],
        const int r0,
        const int r1,
        const int n_cols,
        const int t4,
        const int * __restrict__ ids_dst_s,
        const float * __restrict__ probs_s,
        float * __restrict__ dst,
        const int stride_col_dst) {
    const int c0 = 2 * t4 + 0;
    const int c1 = 2 * t4 + 1;
    if constexpr (MOE_REDUCE) {
        if (c0 < n_cols) {
            const float p0 = probs_s ? probs_s[c0] : 1.0f;
            const int d0 = ids_dst_s[c0];
            atomicAdd(&dst[(size_t) d0 * stride_col_dst + r0], acc[0] * p0);
            atomicAdd(&dst[(size_t) d0 * stride_col_dst + r1], acc[2] * p0);
        }
        if (c1 < n_cols) {
            const float p1 = probs_s ? probs_s[c1] : 1.0f;
            const int d1 = ids_dst_s[c1];
            atomicAdd(&dst[(size_t) d1 * stride_col_dst + r0], acc[1] * p1);
            atomicAdd(&dst[(size_t) d1 * stride_col_dst + r1], acc[3] * p1);
        }
    } else {
        if (c0 < n_cols) {
            const int d0 = ids_dst_s[c0];
            __stcs(&dst[(size_t) d0 * stride_col_dst + r0], acc[0]);
            __stcs(&dst[(size_t) d0 * stride_col_dst + r1], acc[2]);
        }
        if (c1 < n_cols) {
            const int d1 = ids_dst_s[c1];
            __stcs(&dst[(size_t) d1 * stride_col_dst + r0], acc[1]);
            __stcs(&dst[(size_t) d1 * stride_col_dst + r1], acc[3]);
        }
    }
}

// ============================================================================
// 1. Q4_K & Q5_K 2-stage cp.async MoE kernel (BM=64, BN=8, 4 warps = 128 threads, 4 CTAs/SM)
// ============================================================================
template <ggml_type TYPE, int C_IDX>
static __device__ __forceinline__ void moe_q45k_chunk_compute(
        const uint8_t * b0_ptr, const uint8_t * b1_ptr,
        const float2 dm0, const float2 dm1,
        const uint32_t s00, const uint32_t s01, const uint32_t s02,
        const uint32_t s10, const uint32_t s11, const uint32_t s12,
        const uint8_t * curY,
        const int grp, const int t4,
        float acc[4]) {
    constexpr int Q_OFF  = (TYPE == GGML_TYPE_Q4_K) ? 16 : 48; // offset of qs[128]
    const uint32_t * qs0 = reinterpret_cast<const uint32_t *>(b0_ptr + Q_OFF + C_IDX * 32);
    const uint32_t * qs1 = reinterpret_cast<const uint32_t *>(b1_ptr + Q_OFF + C_IDX * 32);
    const uint32_t q0_lo = qs0[t4];
    const uint32_t q0_hi = qs0[4 + t4];
    const uint32_t q1_lo = qs1[t4];
    const uint32_t q1_hi = qs1[4 + t4];

    uint32_t a_e[4] = {
        q0_lo & 0x0F0F0F0Fu, q1_lo & 0x0F0F0F0Fu,
        q0_hi & 0x0F0F0F0Fu, q1_hi & 0x0F0F0F0Fu
    };
    uint32_t a_o[4] = {
        (q0_lo >> 4) & 0x0F0F0F0Fu, (q1_lo >> 4) & 0x0F0F0F0Fu,
        (q0_hi >> 4) & 0x0F0F0F0Fu, (q1_hi >> 4) & 0x0F0F0F0Fu
    };

    if constexpr (TYPE == GGML_TYPE_Q5_K) {
        const uint32_t * qh0 = reinterpret_cast<const uint32_t *>(b0_ptr + 16);
        const uint32_t * qh1 = reinterpret_cast<const uint32_t *>(b1_ptr + 16);
        const uint32_t h0_lo = qh0[t4];
        const uint32_t h0_hi = qh0[4 + t4];
        const uint32_t h1_lo = qh1[t4];
        const uint32_t h1_hi = qh1[4 + t4];
        constexpr int BE = 2 * C_IDX;
        constexpr int BO = 2 * C_IDX + 1;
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

    constexpr int Y_SL  = C_IDX >> 1;
    constexpr int Y_SE  = (C_IDX & 1) * 2;
    constexpr int Y_SO  = Y_SE + 1;
    const block_q8_1_mmq * y_slice = reinterpret_cast<const block_q8_1_mmq *>(curY) + Y_SL * 8;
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

    acc[0] += __int2float_rn(re[0]) * d0e * dsc0e.x - n0e * dsc0e.y
            + __int2float_rn(ro[0]) * d0o * dsc0o.x - n0o * dsc0o.y;
    acc[1] += __int2float_rn(re[1]) * d0e * dsc1e.x - n0e * dsc1e.y
            + __int2float_rn(ro[1]) * d0o * dsc1o.x - n0o * dsc1o.y;
    acc[2] += __int2float_rn(re[2]) * d1e * dsc0e.x - n1e * dsc0e.y
            + __int2float_rn(ro[2]) * d1o * dsc0o.x - n1o * dsc0o.y;
    acc[3] += __int2float_rn(re[3]) * d1e * dsc1e.x - n1e * dsc1e.y
            + __int2float_rn(ro[3]) * d1o * dsc1o.x - n1o * dsc1o.y;
}

template <ggml_type TYPE, bool MOE_REDUCE>
__global__ __launch_bounds__(128, (TYPE == GGML_TYPE_Q4_K ? 4 : 3))
void moe_q45k_cpasync_kernel(
        const char * __restrict__ x,
        const int * __restrict__ y,
        const int * __restrict__ ids_dst,
        const int * __restrict__ expert_bounds,
        float * __restrict__ dst,
        const uint32_t * __restrict__ active_tiles,
        const int32_t * __restrict__ active_meta,
        const int nrows_x,
        const int stride_row_x,      // in block_q{4,5}_K units (= K / 256)
        const int stride_channel_x,  // in block_q{4,5}_K units (= M * K / 256)
        const int ncols_y,
        const int stride_col_dst,
        const uint3 nty_fd,
        const float * __restrict__ probs,
        const int probs_stride_e,
        const int probs_stride_t,
        const uint3 n_expert_used_fd) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    constexpr int BM = 64;
    constexpr int NB_W = (TYPE == GGML_TYPE_Q4_K) ? 144 : 176;
    constexpr int VEC16_PER_BLK = NB_W / 16; // 9 or 11
    constexpr int W_VEC16 = BM * VEC16_PER_BLK;
    constexpr int NB_Y_STAGE = 2 * 8 * sizeof(block_q8_1_mmq); // 2304 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int n_active = active_meta[0];
    const int nty      = (int) nty_fd.z;
    const int total_tiles = n_active * nty;
    const int kb_total = stride_row_x;

    extern __shared__ uint8_t smem[];
    uint8_t * sW[2] = { smem, smem + BM * NB_W };
    uint8_t * sY[2] = { smem + 2 * BM * NB_W, smem + 2 * BM * NB_W + NB_Y_STAGE };
    __shared__ int   ids_dst_s[8];
    __shared__ float probs_s[8];

    const block_q8_1_mmq * y_blocks = reinterpret_cast<const block_q8_1_mmq *>(y);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int active_idx  = fastdiv(tile, nty_fd);
        const int it          = tile - active_idx * nty;
        const uint32_t packed = active_tiles[active_idx];
        const int zt          = (int) (packed >> 16);
        const int jt          = (int) (packed & 0xFFFFu);

        const int col_low  = expert_bounds[zt];
        const int col_high = expert_bounds[zt + 1];
        const int col_base = col_low + jt * 8;
        const int n_cols   = min(8, col_high - col_base);
        const int m0       = it * BM;

        if (tid < 8) {
            const int idx = col_base + tid;
            if constexpr (MOE_REDUCE) {
                const int raw = tid < n_cols ? ids_dst[idx] : 0;
                const uint2 ts = fast_div_modulo(raw, n_expert_used_fd);
                ids_dst_s[tid] = (int) ts.x;
                if (probs) {
                    probs_s[tid] = tid < n_cols ? probs[(int) ts.x * probs_stride_t + (int) ts.y * probs_stride_e] : 0.0f;
                }
            } else {
                ids_dst_s[tid] = tid < n_cols ? ids_dst[idx] : 0;
            }
        }

        const uint8_t * W_base = reinterpret_cast<const uint8_t *>(x)
            + ((size_t) zt * stride_channel_x + (size_t) m0 * stride_row_x) * NB_W;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto issue_load = [&](int kb, int stage) {
            uint8_t * dstW = sW[stage];
            #pragma unroll
            for (int v = tid; v < W_VEC16; v += 128) {
                const int row = v / VEC16_PER_BLK;
                const int c16 = v - row * VEC16_PER_BLK;
                const uint8_t * src = W_base + ((size_t) row * stride_row_x + kb) * NB_W + c16 * 16;
                moe_cp_async_16(dstW + v * 16, src);
            }
            moe_issue_load_y256<128>(sY[stage], y_blocks, kb, ncols_y, col_base, n_cols, tid);
            moe_cp_async_commit();
        };

        issue_load(0, 0);
        int stage = 0;

        for (int kb = 0; kb < kb_total; ++kb) {
            if (kb + 1 < kb_total) {
                issue_load(kb + 1, stage ^ 1);
                moe_cp_async_wait<1>();
            } else {
                moe_cp_async_wait<0>();
            }
            __syncthreads();

            const uint8_t * curW = sW[stage];
            const uint8_t * curY = sY[stage];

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

            moe_q45k_chunk_compute<TYPE, 0>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, curY, grp, t4, acc);
            moe_q45k_chunk_compute<TYPE, 1>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, curY, grp, t4, acc);
            moe_q45k_chunk_compute<TYPE, 2>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, curY, grp, t4, acc);
            moe_q45k_chunk_compute<TYPE, 3>(b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12, curY, grp, t4, acc);

            stage ^= 1;
            __syncthreads();
        }

        const int r0 = m0 + warp * 16 + grp;
        const int r1 = r0 + 8;
        moe_write_back_bn8<MOE_REDUCE>(acc, r0, r1, n_cols, t4, ids_dst_s, probs ? probs_s : nullptr, dst, stride_col_dst);
        __syncthreads();
    }
#endif
}

// ============================================================================
// 2. IQ4_XS 2-stage cp.async MoE kernel (BM=64, BN=8, 128 threads, 4 CTAs/SM, 8B cp.async)
// ============================================================================
static __device__ __forceinline__ void moe_iq4_xs_compute_blk(
        const block_iq4_xs * b0, const block_iq4_xs * b1,
        const uint8_t * curY, const int grp, const int t4, float acc[4]) {
    const float d0 = __half2float(b0->d);
    const float d1 = __half2float(b1->d);
    const uint32_t sh0 = b0->scales_h;
    const uint32_t sh1 = b1->scales_h;
    const uint32_t sl0 = *reinterpret_cast<const uint32_t *>(b0->scales_l);
    const uint32_t sl1 = *reinterpret_cast<const uint32_t *>(b1->scales_l);

    #pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        const uint32_t q0_w = reinterpret_cast<const uint32_t *>(b0->qs + sb * 16)[t4];
        const uint32_t q1_w = reinterpret_cast<const uint32_t *>(b1->qs + sb * 16)[t4];
        const int2 v0 = get_int_from_table_16((int) q0_w, kvalues_iq4nl);
        const int2 v1 = get_int_from_table_16((int) q1_w, kvalues_iq4nl);
        uint32_t a_w[4] = { (uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v0.y, (uint32_t) v1.y };

        const int ls0 = (int)(((sl0 >> (4 * sb)) & 0xFu) | (((sh0 >> (2 * sb)) & 3u) << 4)) - 32;
        const int ls1 = (int)(((sl1 >> (4 * sb)) & 0xFu) | (((sh1 >> (2 * sb)) & 3u) << 4)) - 32;
        const float dl0 = d0 * __int2float_rn(ls0);
        const float dl1 = d1 * __int2float_rn(ls1);

        const int y_sl  = sb >> 2;
        const int y_sub = sb & 3;
        const block_q8_1_mmq * y_slice = reinterpret_cast<const block_q8_1_mmq *>(curY) + y_sl * 8;
        const uint32_t * yqs = reinterpret_cast<const uint32_t *>(y_slice[grp].qs + y_sub * 32);
        uint32_t b_w[2] = { yqs[t4], yqs[4 + t4] };

        int32_t cz[4] = {0, 0, 0, 0}, res[4];
        moe_mma_m16n8k32_s8(res, a_w, b_w, cz);

        const float dy0 = y_slice[2 * t4 + 0].d4[y_sub];
        const float dy1 = y_slice[2 * t4 + 1].d4[y_sub];

        acc[0] += __int2float_rn(res[0]) * dl0 * dy0;
        acc[1] += __int2float_rn(res[1]) * dl0 * dy1;
        acc[2] += __int2float_rn(res[2]) * dl1 * dy0;
        acc[3] += __int2float_rn(res[3]) * dl1 * dy1;
    }
}

// 2-block (K_tile=512) 16B cp.async.cg.16 IQ4_XS MoE kernel: 2 * 136 = 272 B = 17 x 16B per row!
template <bool MOE_REDUCE, int NSTAGES>
static __global__ __launch_bounds__(128, NSTAGES == 1 ? 4 : 2)
void moe_iq4_xs_cg16_2blk_kernel(
        const char * __restrict__ x,
        const int * __restrict__ y,
        const int * __restrict__ ids_dst,
        const int * __restrict__ expert_bounds,
        float * __restrict__ dst,
        const uint32_t * __restrict__ active_tiles,
        const int32_t * __restrict__ active_meta,
        const int nrows_x,
        const int stride_row_x,
        const int stride_channel_x,
        const int ncols_y,
        const int stride_col_dst,
        const uint3 nty_fd,
        const float * __restrict__ probs,
        const int probs_stride_e,
        const int probs_stride_t,
        const uint3 n_expert_used_fd) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    constexpr int BM = 64;
    constexpr int NB_W2 = 272; // 2 * sizeof(block_iq4_xs) = 17 * 16B
    constexpr int VEC16_PER_BLK2 = 17;
    constexpr int W_VEC16 = BM * VEC16_PER_BLK2; // 1088
    constexpr int NB_Y_256 = 2 * 8 * sizeof(block_q8_1_mmq); // 2304 B
    constexpr int NB_Y_512 = 2 * NB_Y_256;                   // 4608 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int n_active    = active_meta[0];
    const int nty         = (int) nty_fd.z;
    const int total_tiles = n_active * nty;
    const int kb2_total   = stride_row_x >> 1;

    extern __shared__ uint8_t smem[];
    uint8_t * sW[NSTAGES];
    uint8_t * sY[NSTAGES];
    constexpr size_t STAGE_W = BM * NB_W2;
    for (int s = 0; s < NSTAGES; ++s) {
        sW[s] = smem + s * STAGE_W;
        sY[s] = smem + NSTAGES * STAGE_W + s * NB_Y_512;
    }
    __shared__ int   ids_dst_s[8];
    __shared__ float probs_s[8];

    const block_q8_1_mmq * y_blocks = reinterpret_cast<const block_q8_1_mmq *>(y);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int active_idx  = fastdiv(tile, nty_fd);
        const int it          = tile - active_idx * nty;
        const uint32_t packed = active_tiles[active_idx];
        const int zt          = (int) (packed >> 16);
        const int jt          = (int) (packed & 0xFFFFu);

        const int col_low  = expert_bounds[zt];
        const int col_high = expert_bounds[zt + 1];
        const int col_base = col_low + jt * 8;
        const int n_cols   = min(8, col_high - col_base);
        const int m0       = it * BM;

        if (tid < 8) {
            const int idx = col_base + tid;
            if constexpr (MOE_REDUCE) {
                const int raw = tid < n_cols ? ids_dst[idx] : 0;
                const uint2 ts = fast_div_modulo(raw, n_expert_used_fd);
                ids_dst_s[tid] = (int) ts.x;
                if (probs) {
                    probs_s[tid] = tid < n_cols ? probs[(int) ts.x * probs_stride_t + (int) ts.y * probs_stride_e] : 0.0f;
                }
            } else {
                ids_dst_s[tid] = tid < n_cols ? ids_dst[idx] : 0;
            }
        }

        const uint8_t * W_base = reinterpret_cast<const uint8_t *>(x)
            + ((size_t) zt * stride_channel_x + (size_t) m0 * stride_row_x) * 136u;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto issue_load = [&](int kb2, int stage) {
            uint8_t * dstW = sW[stage];
            #pragma unroll
            for (int v = tid; v < W_VEC16; v += 128) {
                const int row = v / VEC16_PER_BLK2;
                const int c16 = v - row * VEC16_PER_BLK2;
                const uint8_t * src = W_base + ((size_t) row * stride_row_x + kb2 * 2) * 136u + c16 * 16;
                moe_cp_async_16(dstW + v * 16, src);
            }
            moe_issue_load_y256<128>(sY[stage],            y_blocks, kb2 * 2 + 0, ncols_y, col_base, n_cols, tid);
            moe_issue_load_y256<128>(sY[stage] + NB_Y_256, y_blocks, kb2 * 2 + 1, ncols_y, col_base, n_cols, tid);
            moe_cp_async_commit();
        };

        if constexpr (NSTAGES == 1) {
            issue_load(0, 0);
            moe_cp_async_wait<0>();
            __syncthreads();
            const uint8_t * curW = sW[0];
            const uint8_t * curY = sY[0];
            const int r0 = warp * 16 + grp;
            const int r1 = r0 + 8;
            const uint8_t * p0 = curW + r0 * NB_W2;
            const uint8_t * p1 = curW + r1 * NB_W2;
            moe_iq4_xs_compute_blk(reinterpret_cast<const block_iq4_xs *>(p0),       reinterpret_cast<const block_iq4_xs *>(p1),       curY,            grp, t4, acc);
            moe_iq4_xs_compute_blk(reinterpret_cast<const block_iq4_xs *>(p0 + 136), reinterpret_cast<const block_iq4_xs *>(p1 + 136), curY + NB_Y_256, grp, t4, acc);
        } else {
            issue_load(0, 0);
            int stage = 0;
            for (int kb2 = 0; kb2 < kb2_total; ++kb2) {
                if (kb2 + 1 < kb2_total) {
                    issue_load(kb2 + 1, stage ^ 1);
                    moe_cp_async_wait<1>();
                } else {
                    moe_cp_async_wait<0>();
                }
                __syncthreads();
                const uint8_t * curW = sW[stage];
                const uint8_t * curY = sY[stage];
                const int r0 = warp * 16 + grp;
                const int r1 = r0 + 8;
                const uint8_t * p0 = curW + r0 * NB_W2;
                const uint8_t * p1 = curW + r1 * NB_W2;
                moe_iq4_xs_compute_blk(reinterpret_cast<const block_iq4_xs *>(p0),       reinterpret_cast<const block_iq4_xs *>(p1),       curY,            grp, t4, acc);
                moe_iq4_xs_compute_blk(reinterpret_cast<const block_iq4_xs *>(p0 + 136), reinterpret_cast<const block_iq4_xs *>(p1 + 136), curY + NB_Y_256, grp, t4, acc);
                stage ^= 1;
                __syncthreads();
            }
        }

        const int r0 = m0 + warp * 16 + grp;
        const int r1 = r0 + 8;
        moe_write_back_bn8<MOE_REDUCE>(acc, r0, r1, n_cols, t4, ids_dst_s, probs ? probs_s : nullptr, dst, stride_col_dst);
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, expert_bounds, dst, active_tiles, active_meta,
        nrows_x, stride_row_x, stride_channel_x, ncols_y, stride_col_dst,
        nty_fd, probs, probs_stride_e, probs_stride_t, n_expert_used_fd);
#endif
}

template <bool MOE_REDUCE>
__global__ __launch_bounds__(128, 4)
void moe_iq4_xs_cpasync_kernel(
        const char * __restrict__ x,
        const int * __restrict__ y,
        const int * __restrict__ ids_dst,
        const int * __restrict__ expert_bounds,
        float * __restrict__ dst,
        const uint32_t * __restrict__ active_tiles,
        const int32_t * __restrict__ active_meta,
        const int nrows_x,
        const int stride_row_x,
        const int stride_channel_x,
        const int ncols_y,
        const int stride_col_dst,
        const uint3 nty_fd,
        const float * __restrict__ probs,
        const int probs_stride_e,
        const int probs_stride_t,
        const uint3 n_expert_used_fd) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    constexpr int BM = 64;
    constexpr int NB_W = 136; // sizeof(block_iq4_xs) = 17 x 8B
    constexpr int VEC8_PER_BLK = 17;
    constexpr int W_VEC8 = BM * VEC8_PER_BLK; // 1088
    constexpr int NB_Y_STAGE = 2 * 8 * sizeof(block_q8_1_mmq); // 2304 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int n_active = active_meta[0];
    const int nty      = (int) nty_fd.z;
    const int total_tiles = n_active * nty;
    const int kb_total = stride_row_x;

    extern __shared__ uint8_t smem[];
    uint8_t * sW[2] = { smem, smem + BM * NB_W };
    uint8_t * sY[2] = { smem + 2 * BM * NB_W, smem + 2 * BM * NB_W + NB_Y_STAGE };
    __shared__ int   ids_dst_s[8];
    __shared__ float probs_s[8];

    const block_q8_1_mmq * y_blocks = reinterpret_cast<const block_q8_1_mmq *>(y);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int active_idx  = fastdiv(tile, nty_fd);
        const int it          = tile - active_idx * nty;
        const uint32_t packed = active_tiles[active_idx];
        const int zt          = (int) (packed >> 16);
        const int jt          = (int) (packed & 0xFFFFu);

        const int col_low  = expert_bounds[zt];
        const int col_high = expert_bounds[zt + 1];
        const int col_base = col_low + jt * 8;
        const int n_cols   = min(8, col_high - col_base);
        const int m0       = it * BM;

        if (tid < 8) {
            const int idx = col_base + tid;
            if constexpr (MOE_REDUCE) {
                const int raw = tid < n_cols ? ids_dst[idx] : 0;
                const uint2 ts = fast_div_modulo(raw, n_expert_used_fd);
                ids_dst_s[tid] = (int) ts.x;
                if (probs) {
                    probs_s[tid] = tid < n_cols ? probs[(int) ts.x * probs_stride_t + (int) ts.y * probs_stride_e] : 0.0f;
                }
            } else {
                ids_dst_s[tid] = tid < n_cols ? ids_dst[idx] : 0;
            }
        }

        const uint8_t * W_base = reinterpret_cast<const uint8_t *>(x)
            + ((size_t) zt * stride_channel_x + (size_t) m0 * stride_row_x) * NB_W;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto issue_load = [&](int kb, int stage) {
            uint8_t * dstW = sW[stage];
            #pragma unroll
            for (int v = tid; v < W_VEC8; v += 128) {
                const int row = v / VEC8_PER_BLK;
                const int c8  = v - row * VEC8_PER_BLK;
                const uint8_t * src = W_base + ((size_t) row * stride_row_x + kb) * NB_W + c8 * 8;
                moe_cp_async_8(dstW + v * 8, src);
            }
            moe_issue_load_y256<128>(sY[stage], y_blocks, kb, ncols_y, col_base, n_cols, tid);
            moe_cp_async_commit();
        };

        issue_load(0, 0);
        int stage = 0;

        for (int kb = 0; kb < kb_total; ++kb) {
            if (kb + 1 < kb_total) {
                issue_load(kb + 1, stage ^ 1);
                moe_cp_async_wait<1>();
            } else {
                moe_cp_async_wait<0>();
            }
            __syncthreads();

            const uint8_t * curW = sW[stage];
            const uint8_t * curY = sY[stage];

            const int r0 = warp * 16 + grp;
            const int r1 = r0 + 8;
            const block_iq4_xs * b0 = reinterpret_cast<const block_iq4_xs *>(curW + r0 * NB_W);
            const block_iq4_xs * b1 = reinterpret_cast<const block_iq4_xs *>(curW + r1 * NB_W);
            const float d0 = __half2float(b0->d);
            const float d1 = __half2float(b1->d);
            const uint32_t sh0 = b0->scales_h;
            const uint32_t sh1 = b1->scales_h;
            const uint32_t sl0 = *reinterpret_cast<const uint32_t *>(b0->scales_l);
            const uint32_t sl1 = *reinterpret_cast<const uint32_t *>(b1->scales_l);

            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const uint32_t q0_w = reinterpret_cast<const uint32_t *>(b0->qs + sb * 16)[t4];
                const uint32_t q1_w = reinterpret_cast<const uint32_t *>(b1->qs + sb * 16)[t4];
                const int2 v0 = get_int_from_table_16((int) q0_w, kvalues_iq4nl);
                const int2 v1 = get_int_from_table_16((int) q1_w, kvalues_iq4nl);
                uint32_t a_w[4] = { (uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v0.y, (uint32_t) v1.y };

                const int ls0 = (int)(((sl0 >> (4 * sb)) & 0xFu) | (((sh0 >> (2 * sb)) & 3u) << 4)) - 32;
                const int ls1 = (int)(((sl1 >> (4 * sb)) & 0xFu) | (((sh1 >> (2 * sb)) & 3u) << 4)) - 32;
                const float dl0 = d0 * __int2float_rn(ls0);
                const float dl1 = d1 * __int2float_rn(ls1);

                const int y_sl  = sb >> 2; // 0 or 1
                const int y_sub = sb & 3;  // 0..3
                const block_q8_1_mmq * y_slice = reinterpret_cast<const block_q8_1_mmq *>(curY) + y_sl * 8;
                const uint32_t * yqs = reinterpret_cast<const uint32_t *>(y_slice[grp].qs + y_sub * 32);
                uint32_t b_w[2] = { yqs[t4], yqs[4 + t4] };

                int32_t cz[4] = {0, 0, 0, 0}, res[4];
                moe_mma_m16n8k32_s8(res, a_w, b_w, cz);

                const float dy0 = y_slice[2 * t4 + 0].d4[y_sub];
                const float dy1 = y_slice[2 * t4 + 1].d4[y_sub];

                acc[0] += __int2float_rn(res[0]) * dl0 * dy0;
                acc[1] += __int2float_rn(res[1]) * dl0 * dy1;
                acc[2] += __int2float_rn(res[2]) * dl1 * dy0;
                acc[3] += __int2float_rn(res[3]) * dl1 * dy1;
            }

            stage ^= 1;
            __syncthreads();
        }

        const int r0 = m0 + warp * 16 + grp;
        const int r1 = r0 + 8;
        moe_write_back_bn8<MOE_REDUCE>(acc, r0, r1, n_cols, t4, ids_dst_s, probs ? probs_s : nullptr, dst, stride_col_dst);
        __syncthreads();
    }
#endif
}

// ============================================================================
// 3. Q6_K 2-stage cp.async MoE kernel (BM=32, BN=8, 2 warps = 64 threads, 3 CTAs/SM, 2-block 4B cp.async)
// ============================================================================
static __device__ __forceinline__ void moe_q6k_block_compute(
        const uint8_t * b0, const uint8_t * b1,
        const uint8_t * curY_256,
        const int grp, const int t4,
        float acc[4]) {
    const float d0 = __half2float(*reinterpret_cast<const half *>(b0 + 208));
    const float d1 = __half2float(*reinterpret_cast<const half *>(b1 + 208));
    const int8_t * sc0 = reinterpret_cast<const int8_t *>(b0 + 192);
    const int8_t * sc1 = reinterpret_cast<const int8_t *>(b1 + 192);

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t * ql0 = b0 + h * 64;
        const uint8_t * qh0 = b0 + 128 + h * 32;
        const uint8_t * ql1 = b1 + h * 64;
        const uint8_t * qh1 = b1 + 128 + h * 32;
        const block_q8_1_mmq * y_slice = reinterpret_cast<const block_q8_1_mmq *>(curY_256) + h * 8;
        const block_q8_1_mmq * yb = y_slice + grp;
        const block_q8_1_mmq * yc0 = y_slice + (2 * t4 + 0);
        const block_q8_1_mmq * yc1 = y_slice + (2 * t4 + 1);

        #pragma unroll
        for (int lb = 0; lb < 2; ++lb) {
            const int loff = lb * 16 + 4 * t4;
            const uint32_t ql0_a = moe_load_u32_b2(ql0 + loff);
            const uint32_t ql0_b = moe_load_u32_b2(ql0 + 32 + loff);
            const uint32_t qh0_w = moe_load_u32_b2(qh0 + loff);
            const uint32_t ql1_a = moe_load_u32_b2(ql1 + loff);
            const uint32_t ql1_b = moe_load_u32_b2(ql1 + 32 + loff);
            const uint32_t qh1_w = moe_load_u32_b2(qh1 + loff);

            const uint32_t q0_0 = __vsubss4(( ql0_a       & 0x0F0F0F0Fu) | (((qh0_w >> 0) & 0x03030303u) << 4), 0x20202020u);
            const uint32_t q1_0 = __vsubss4(( ql1_a       & 0x0F0F0F0Fu) | (((qh1_w >> 0) & 0x03030303u) << 4), 0x20202020u);
            const uint32_t q0_1 = __vsubss4(( ql0_b       & 0x0F0F0F0Fu) | (((qh0_w >> 2) & 0x03030303u) << 4), 0x20202020u);
            const uint32_t q1_1 = __vsubss4(( ql1_b       & 0x0F0F0F0Fu) | (((qh1_w >> 2) & 0x03030303u) << 4), 0x20202020u);
            const uint32_t q0_2 = __vsubss4(((ql0_a >> 4) & 0x0F0F0F0Fu) | (((qh0_w >> 4) & 0x03030303u) << 4), 0x20202020u);
            const uint32_t q1_2 = __vsubss4(((ql1_a >> 4) & 0x0F0F0F0Fu) | (((qh1_w >> 4) & 0x03030303u) << 4), 0x20202020u);
            const uint32_t q0_3 = __vsubss4(((ql0_b >> 4) & 0x0F0F0F0Fu) | (((qh0_w >> 6) & 0x03030303u) << 4), 0x20202020u);
            const uint32_t q1_3 = __vsubss4(((ql1_b >> 4) & 0x0F0F0F0Fu) | (((qh1_w >> 6) & 0x03030303u) << 4), 0x20202020u);

            const uint32_t a0[2] = { q0_0, q1_0 };
            const uint32_t a1[2] = { q0_1, q1_1 };
            const uint32_t a2[2] = { q0_2, q1_2 };
            const uint32_t a3[2] = { q0_3, q1_3 };

            const uint32_t b_0 = reinterpret_cast<const uint32_t *>(yb->qs + (0 + lb) * 16)[t4];
            const uint32_t b_1 = reinterpret_cast<const uint32_t *>(yb->qs + (2 + lb) * 16)[t4];
            const uint32_t b_2 = reinterpret_cast<const uint32_t *>(yb->qs + (4 + lb) * 16)[t4];
            const uint32_t b_3 = reinterpret_cast<const uint32_t *>(yb->qs + (6 + lb) * 16)[t4];

            int32_t cz[4] = {0, 0, 0, 0}, r0v[4], r1v[4], r2v[4], r3v[4];
            moe_mma_m16n8k16_s8(r0v, a0, b_0, cz);
            moe_mma_m16n8k16_s8(r1v, a1, b_1, cz);
            moe_mma_m16n8k16_s8(r2v, a2, b_2, cz);
            moe_mma_m16n8k16_s8(r3v, a3, b_3, cz);

            const float f00 = d0 * float(sc0[h * 8 + 0 + lb]), f10 = d1 * float(sc1[h * 8 + 0 + lb]);
            const float f01 = d0 * float(sc0[h * 8 + 2 + lb]), f11 = d1 * float(sc1[h * 8 + 2 + lb]);
            const float f02 = d0 * float(sc0[h * 8 + 4 + lb]), f12 = d1 * float(sc1[h * 8 + 4 + lb]);
            const float f03 = d0 * float(sc0[h * 8 + 6 + lb]), f13 = d1 * float(sc1[h * 8 + 6 + lb]);

            const float dy0_0 = yc0->d4[0], dy1_0 = yc1->d4[0];
            const float dy0_1 = yc0->d4[1], dy1_1 = yc1->d4[1];
            const float dy0_2 = yc0->d4[2], dy1_2 = yc1->d4[2];
            const float dy0_3 = yc0->d4[3], dy1_3 = yc1->d4[3];

            acc[0] += __int2float_rn(r0v[0]) * f00 * dy0_0 + __int2float_rn(r1v[0]) * f01 * dy0_1
                    + __int2float_rn(r2v[0]) * f02 * dy0_2 + __int2float_rn(r3v[0]) * f03 * dy0_3;
            acc[1] += __int2float_rn(r0v[1]) * f00 * dy1_0 + __int2float_rn(r1v[1]) * f01 * dy1_1
                    + __int2float_rn(r2v[1]) * f02 * dy1_2 + __int2float_rn(r3v[1]) * f03 * dy1_3;
            acc[2] += __int2float_rn(r0v[2]) * f10 * dy0_0 + __int2float_rn(r1v[2]) * f11 * dy0_1
                    + __int2float_rn(r2v[2]) * f12 * dy0_2 + __int2float_rn(r3v[2]) * f13 * dy0_3;
            acc[3] += __int2float_rn(r0v[3]) * f10 * dy1_0 + __int2float_rn(r1v[3]) * f11 * dy1_1
                    + __int2float_rn(r2v[3]) * f12 * dy1_2 + __int2float_rn(r3v[3]) * f13 * dy1_3;
        }
    }
}

template <bool MOE_REDUCE>
__global__ __launch_bounds__(64, 3)
void moe_q6_k_cpasync_kernel(
        const char * __restrict__ x,
        const int * __restrict__ y,
        const int * __restrict__ ids_dst,
        const int * __restrict__ expert_bounds,
        float * __restrict__ dst,
        const uint32_t * __restrict__ active_tiles,
        const int32_t * __restrict__ active_meta,
        const int nrows_x,
        const int stride_row_x,
        const int stride_channel_x,
        const int ncols_y,
        const int stride_col_dst,
        const uint3 nty_fd,
        const float * __restrict__ probs,
        const int probs_stride_e,
        const int probs_stride_t,
        const uint3 n_expert_used_fd) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    constexpr int BM = 32;
    constexpr int NB_W2 = 420; // 2 x block_q6_K = 105 x 4B
    constexpr int VEC4_PER_ROW = 105;
    constexpr int W_VEC4 = BM * VEC4_PER_ROW; // 3360
    constexpr int NB_Y_STAGE = 4 * 8 * sizeof(block_q8_1_mmq); // 4608 B (512 elems)

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int n_active    = active_meta[0];
    const int nty         = (int) nty_fd.z;
    const int total_tiles = n_active * nty;
    const int kb2_total   = stride_row_x >> 1; // pairs of block_q6_K

    extern __shared__ uint8_t smem[];
    uint8_t * sW[2] = { smem, smem + BM * NB_W2 };
    uint8_t * sY[2] = { smem + 2 * BM * NB_W2, smem + 2 * BM * NB_W2 + NB_Y_STAGE };
    __shared__ int   ids_dst_s[8];
    __shared__ float probs_s[8];

    const block_q8_1_mmq * y_blocks = reinterpret_cast<const block_q8_1_mmq *>(y);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int active_idx  = fastdiv(tile, nty_fd);
        const int it          = tile - active_idx * nty;
        const uint32_t packed = active_tiles[active_idx];
        const int zt          = (int) (packed >> 16);
        const int jt          = (int) (packed & 0xFFFFu);

        const int col_low  = expert_bounds[zt];
        const int col_high = expert_bounds[zt + 1];
        const int col_base = col_low + jt * 8;
        const int n_cols   = min(8, col_high - col_base);
        const int m0       = it * BM;

        if (tid < 8) {
            const int idx = col_base + tid;
            if constexpr (MOE_REDUCE) {
                const int raw = tid < n_cols ? ids_dst[idx] : 0;
                const uint2 ts = fast_div_modulo(raw, n_expert_used_fd);
                ids_dst_s[tid] = (int) ts.x;
                if (probs) {
                    probs_s[tid] = tid < n_cols ? probs[(int) ts.x * probs_stride_t + (int) ts.y * probs_stride_e] : 0.0f;
                }
            } else {
                ids_dst_s[tid] = tid < n_cols ? ids_dst[idx] : 0;
            }
        }

        const uint8_t * W_base = reinterpret_cast<const uint8_t *>(x)
            + ((size_t) zt * stride_channel_x + (size_t) m0 * stride_row_x) * 210;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto issue_load = [&](int kb2, int stage) {
            uint8_t * dstW = sW[stage];
            for (int v = tid; v < W_VEC4; v += 64) {
                const int row = v / VEC4_PER_ROW;
                const int c4  = v - row * VEC4_PER_ROW;
                const uint8_t * src = W_base + ((size_t) row * stride_row_x + kb2 * 2) * 210 + c4 * 4;
                moe_cp_async_4(dstW + v * 4, src);
            }
            moe_issue_load_y256<64>(sY[stage],        y_blocks, kb2 * 2 + 0, ncols_y, col_base, n_cols, tid);
            moe_issue_load_y256<64>(sY[stage] + 2304, y_blocks, kb2 * 2 + 1, ncols_y, col_base, n_cols, tid);
            moe_cp_async_commit();
        };

        issue_load(0, 0);
        int stage = 0;

        for (int kb2 = 0; kb2 < kb2_total; ++kb2) {
            if (kb2 + 1 < kb2_total) {
                issue_load(kb2 + 1, stage ^ 1);
                moe_cp_async_wait<1>();
            } else {
                moe_cp_async_wait<0>();
            }
            __syncthreads();

            const uint8_t * curW = sW[stage];
            const uint8_t * curY = sY[stage];
            const int r0 = warp * 16 + grp;
            const int r1 = r0 + 8;
            const uint8_t * b0 = curW + r0 * NB_W2;
            const uint8_t * b1 = curW + r1 * NB_W2;

            moe_q6k_block_compute(b0,       b1,       curY,        grp, t4, acc);
            moe_q6k_block_compute(b0 + 210, b1 + 210, curY + 2304, grp, t4, acc);

            stage ^= 1;
            __syncthreads();
        }

        const int r0 = m0 + warp * 16 + grp;
        const int r1 = r0 + 8;
        moe_write_back_bn8<MOE_REDUCE>(acc, r0, r1, n_cols, t4, ids_dst_s, probs ? probs_s : nullptr, dst, stride_col_dst);
        __syncthreads();
    }
#endif
}

// Contiguous 16B cp.async.cg.16 single-stage Q6_K MoE kernel for K=512 (stride_row_x == 2):
// BM=64 rows x 420 B = 26,880 B = 1,680 x 16B contiguous, 128 threads (4 warps), 3 CTAs/SM (31.5 KiB smem).
template <bool MOE_REDUCE>
static __global__ __launch_bounds__(128, 3)
void moe_q6_k_k512_cg16_kernel(
        const char * __restrict__ x,
        const int * __restrict__ y,
        const int * __restrict__ ids_dst,
        const int * __restrict__ expert_bounds,
        float * __restrict__ dst,
        const uint32_t * __restrict__ active_tiles,
        const int32_t * __restrict__ active_meta,
        const int nrows_x,
        const int stride_row_x,
        const int stride_channel_x,
        const int ncols_y,
        const int stride_col_dst,
        const uint3 nty_fd,
        const float * __restrict__ probs,
        const int probs_stride_e,
        const int probs_stride_t,
        const uint3 n_expert_used_fd) {
#if defined(MMQ_MOE_FAST_CPASYNC)
    constexpr int BM = 64;
    constexpr int NB_W2 = 420; // 2 * sizeof(block_q6_K)
    constexpr int W_BYTES = BM * NB_W2; // 26,880 B = 1,680 x 16B
    constexpr int W_VEC16 = W_BYTES / 16; // 1,680
    constexpr int NB_Y_256 = 2 * 8 * sizeof(block_q8_1_mmq); // 2,304 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int n_active    = active_meta[0];
    const int nty         = (int) nty_fd.z;
    const int total_tiles = n_active * nty;

    extern __shared__ uint8_t smem[];
    uint8_t * sW = smem;
    uint8_t * sY = smem + W_BYTES;
    __shared__ int   ids_dst_s[8];
    __shared__ float probs_s[8];

    const block_q8_1_mmq * y_blocks = reinterpret_cast<const block_q8_1_mmq *>(y);

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int active_idx  = fastdiv(tile, nty_fd);
        const int it          = tile - active_idx * nty;
        const uint32_t packed = active_tiles[active_idx];
        const int zt          = (int) (packed >> 16);
        const int jt          = (int) (packed & 0xFFFFu);

        const int col_low  = expert_bounds[zt];
        const int col_high = expert_bounds[zt + 1];
        const int col_base = col_low + jt * 8;
        const int n_cols   = min(8, col_high - col_base);
        const int m0       = it * BM;

        if (tid < 8) {
            const int idx = col_base + tid;
            if constexpr (MOE_REDUCE) {
                const int raw = tid < n_cols ? ids_dst[idx] : 0;
                const uint2 ts = fast_div_modulo(raw, n_expert_used_fd);
                ids_dst_s[tid] = (int) ts.x;
                if (probs) {
                    probs_s[tid] = tid < n_cols ? probs[(int) ts.x * probs_stride_t + (int) ts.y * probs_stride_e] : 0.0f;
                }
            } else {
                ids_dst_s[tid] = tid < n_cols ? ids_dst[idx] : 0;
            }
        }

        const uint8_t * W_base = reinterpret_cast<const uint8_t *>(x)
            + ((size_t) zt * stride_channel_x + (size_t) m0 * stride_row_x) * 210u;

        #pragma unroll
        for (int v = tid; v < W_VEC16; v += 128) {
            moe_cp_async_16(sW + v * 16, W_base + v * 16);
        }
        moe_issue_load_y256<128>(sY,            y_blocks, 0, ncols_y, col_base, n_cols, tid);
        moe_issue_load_y256<128>(sY + NB_Y_256, y_blocks, 1, ncols_y, col_base, n_cols, tid);
        moe_cp_async_commit();
        moe_cp_async_wait<0>();
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r0 = warp * 16 + grp;
        const int r1 = r0 + 8;
        const uint8_t * b0 = sW + r0 * NB_W2;
        const uint8_t * b1 = sW + r1 * NB_W2;
        moe_q6k_block_compute(b0,       b1,       sY,            grp, t4, acc);
        moe_q6k_block_compute(b0 + 210, b1 + 210, sY + NB_Y_256, grp, t4, acc);

        moe_write_back_bn8<MOE_REDUCE>(acc, m0 + r0, m0 + r1, n_cols, t4, ids_dst_s, probs ? probs_s : nullptr, dst, stride_col_dst);
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, expert_bounds, dst, active_tiles, active_meta,
        nrows_x, stride_row_x, stride_channel_x, ncols_y, stride_col_dst,
        nty_fd, probs, probs_stride_e, probs_stride_t, n_expert_used_fd);
#endif
}

template <ggml_type TYPE>
static bool ggml_cuda_try_moe_fast_cpasync(
        const ggml_backend_cuda_context & /*ctx*/,
        const mmq_args & args,
        const uint32_t * active_tiles,
        const int32_t * active_meta,
        const int mmq_x,
        const int cc,
        const int nsm,
        cudaStream_t stream) {
    if constexpr (TYPE != GGML_TYPE_Q4_K && TYPE != GGML_TYPE_Q5_K &&
                  TYPE != GGML_TYPE_IQ4_XS && TYPE != GGML_TYPE_Q6_K) {
        return false;
    } else {
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
            return false;
        }
        if (mmq_x != 8 || args.ids_dst == nullptr || args.x_channel_ids != nullptr ||
            args.nsamples_y != 1 || args.nchannels_y != args.nchannels_x) {
            return false;
        }
        if (args.ncols_x <= 0 || (args.ncols_x % QK_K) != 0) {
            return false;
        }
        if (args.stride_row_x != args.ncols_x / QK_K) {
            return false;
        }
        const int64_t ne_x_padded = GGML_PAD(args.ncols_x, MATRIX_ROW_PADDING);
        if (ne_x_padded != args.ncols_x) {
            // Note: K=512, 2048, etc. are already multiples of MATRIX_ROW_PADDING=512
            return false;
        }
        constexpr int BM = 64;
        if (args.nrows_x < BM || (args.nrows_x % BM) != 0) {
            return false;
        }
        if constexpr (TYPE == GGML_TYPE_Q6_K) {
            // Only dispatch fast contiguous 16B cp.async.cg kernel for K=512 (stride_row_x == 2)
            // where 64 rows * 420 B = 26,880 B is an exact 16B-aligned contiguous tile!
            if (args.stride_row_x != 2 || (args.stride_channel_x % 8) != 0 || (((uintptr_t) args.x) & 15u) != 0) {
                return false;
            }
        } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
            if ((((uintptr_t) args.x) & 7u) != 0) {
                return false;
            }
        } else {
            if ((((uintptr_t) args.x) & 15u) != 0) {
                return false;
            }
        }
        if ((((uintptr_t) args.y) & 15u) != 0) {
            return false;
        }

        const int nty = (int) (args.nrows_x / BM);
        const uint3 nty_fd = init_fastdiv_values(nty);
        const uint3 n_expert_used_fd = init_fastdiv_values(std::max(1, args.n_expert_used));
        const int64_t max_tiles = (int64_t) nty * args.ncols_dst;

        if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
            constexpr int NB_W = (TYPE == GGML_TYPE_Q4_K) ? 144 : 176;
            constexpr size_t smem = 2 * (BM * NB_W + 2 * 8 * sizeof(block_q8_1_mmq));
            const int ctas_per_sm = (TYPE == GGML_TYPE_Q4_K) ? 4 : 3;
            const int n_ctas = (int) std::min<int64_t>((int64_t) nsm * ctas_per_sm, max_tiles);
            if (args.moe_reduce) {
                moe_q45k_cpasync_kernel<TYPE, true><<<n_ctas, 128, smem, stream>>>(
                    args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                    active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                    (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                    nty_fd, args.probs, args.probs_stride_e, args.probs_stride_t, n_expert_used_fd);
            } else {
                moe_q45k_cpasync_kernel<TYPE, false><<<n_ctas, 128, smem, stream>>>(
                    args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                    active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                    (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                    nty_fd, nullptr, 0, 0, n_expert_used_fd);
            }
            return true;
        } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
            const bool can_cg16_2blk =
                (args.stride_row_x % 2) == 0 && (args.stride_channel_x % 2) == 0 &&
                (((uintptr_t) args.x) & 15u) == 0;
            if (can_cg16_2blk && args.stride_row_x == 2) {
                constexpr size_t smem = BM * 272 + 4 * 8 * sizeof(block_q8_1_mmq);
                const int n_ctas = (int) std::min<int64_t>((int64_t) nsm * 4, max_tiles);
                if (args.moe_reduce) {
                    moe_iq4_xs_cg16_2blk_kernel<true, 1><<<n_ctas, 128, smem, stream>>>(
                        args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                        active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                        (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                        nty_fd, args.probs, args.probs_stride_e, args.probs_stride_t, n_expert_used_fd);
                } else {
                    moe_iq4_xs_cg16_2blk_kernel<false, 1><<<n_ctas, 128, smem, stream>>>(
                        args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                        active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                        (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                        nty_fd, nullptr, 0, 0, n_expert_used_fd);
                }
                return true;
            }
            constexpr size_t smem = 2 * (BM * 136 + 2 * 8 * sizeof(block_q8_1_mmq));
            const int n_ctas = (int) std::min<int64_t>((int64_t) nsm * 4, max_tiles);
            if (args.moe_reduce) {
                moe_iq4_xs_cpasync_kernel<true><<<n_ctas, 128, smem, stream>>>(
                    args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                    active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                    (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                    nty_fd, args.probs, args.probs_stride_e, args.probs_stride_t, n_expert_used_fd);
            } else {
                moe_iq4_xs_cpasync_kernel<false><<<n_ctas, 128, smem, stream>>>(
                    args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                    active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                    (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                    nty_fd, nullptr, 0, 0, n_expert_used_fd);
            }
            return true;
        } else { // GGML_TYPE_Q6_K (K=512 single-stage contiguous 16B cp.async.cg)
            constexpr size_t smem = BM * 420 + 4 * 8 * sizeof(block_q8_1_mmq);
            const int n_ctas = (int) std::min<int64_t>((int64_t) nsm * 3, max_tiles);
            if (args.moe_reduce) {
                moe_q6_k_k512_cg16_kernel<true><<<n_ctas, 128, smem, stream>>>(
                    args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                    active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                    (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                    nty_fd, args.probs, args.probs_stride_e, args.probs_stride_t, n_expert_used_fd);
            } else {
                moe_q6_k_k512_cg16_kernel<false><<<n_ctas, 128, smem, stream>>>(
                    args.x, args.y, args.ids_dst, args.expert_bounds, args.dst,
                    active_tiles, active_meta, (int) args.nrows_x, (int) args.stride_row_x,
                    (int) args.stride_channel_x, (int) args.ncols_y, (int) args.nrows_dst,
                    nty_fd, nullptr, 0, 0, n_expert_used_fd);
            }
            return true;
        }
    }
}

#else
template <ggml_type TYPE>
static bool ggml_cuda_try_moe_fast_cpasync(
        const ggml_backend_cuda_context & /*ctx*/,
        const mmq_args & /*args*/,
        const uint32_t * /*active_tiles*/,
        const int32_t * /*active_meta*/,
        const int /*mmq_x*/,
        const int /*cc*/,
        const int /*nsm*/,
        cudaStream_t /*stream*/) {
    return false;
}
#endif
