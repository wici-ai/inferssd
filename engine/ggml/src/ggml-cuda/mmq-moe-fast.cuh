#pragma once

// High-bandwidth 2-stage cp.async sparse MoE MMQ kernels for Q4_K and Q5_K (BM=64, BN=8/16/32, sm_80+).
// Fuses active-tile prefix-sum compaction of expert_bounds directly into the kernel prologue (zero
// extra kernel launch, zero scratch buffer), schedules full BN-column tiles ahead of partial tail
// tiles for balanced wave utilization, double-buffers L1-cached async global->SMEM weight fetches,
// and half-slice-pipelines sY (sY_lo/sY_hi) over register weight unpack and mma.sync.aligned.m16n8k32
// Tensor Core math so activation loads overlap compute without increasing SMEM footprint.
//
// Full BN=32 tiles execute a branchless sub-block-outer 4-group-inner MMA schedule that issues all
// four group MMAs back-to-back to hide Tensor Core latency and pre-multiplies min terms once per
// row; partial/sparse tiles dynamically iterate over only n_groups = ceil(n_cols / 8) active groups.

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
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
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
// Returns integer scale sc in [0, 63] for INT32 multiplication with MMA dot products (|re*sc| < 8e6)
// and float min m_f in [0, 63] for hoisted block-scale accumulation.
template <int J>
static __device__ __forceinline__ void moe_decode_k45_scale_min_int(
        const uint32_t s0, const uint32_t s1, const uint32_t s2, int & sc_i, float & m_f) {
    uint32_t sc, m;
    if constexpr (J == 0)      { sc =  s0        & 63u; m =  s1        & 63u; }
    else if constexpr (J == 1) { sc = (s0 >>  8) & 63u; m = (s1 >>  8) & 63u; }
    else if constexpr (J == 2) { sc = (s0 >> 16) & 63u; m = (s1 >> 16) & 63u; }
    else if constexpr (J == 3) { sc = (s0 >> 24) & 63u; m = (s1 >> 24) & 63u; }
    else if constexpr (J == 4) { sc = ( s2        & 15u) | (((s0 >>  6) & 3u) << 4); m = ((s2 >>  4) & 15u) | (((s1 >>  6) & 3u) << 4); }
    else if constexpr (J == 5) { sc = ((s2 >>  8) & 15u) | (((s0 >> 14) & 3u) << 4); m = ((s2 >> 12) & 15u) | (((s1 >> 14) & 3u) << 4); }
    else if constexpr (J == 6) { sc = ((s2 >> 16) & 15u) | (((s0 >> 22) & 3u) << 4); m = ((s2 >> 20) & 15u) | (((s1 >> 22) & 3u) << 4); }
    else                       { sc = ((s2 >> 24) & 15u) | (((s0 >> 30) & 3u) << 4); m = ((s2 >> 28) & 15u) | (((s1 >> 30) & 3u) << 4); }
    sc_i = (int) sc;
    m_f  = __uint2float_rn(m);
}

// Flat half-slice activation loader for dynamic n_cols <= 8 * MAX_G.
// Padded columns are zero-filled once in the tile prologue (ZERO_PAD = true) and skipped afterwards.
template <int MAX_G, bool ZERO_PAD>
static __device__ __forceinline__ void moe_issue_load_y128_half(
        uint8_t * dstY_half,
        const block_q8_1_mmq * y_blocks,
        const int kslice,
        const int64_t ncols_y,
        const int col_base,
        const int n_cols,
        const int n_groups,
        const int tid) {
    const int total_v = n_groups * 72; // 8 cols * 9 vec16 per group
    const block_q8_1_mmq * y_row = y_blocks + (size_t) kslice * (size_t) ncols_y + col_base;
    #pragma unroll
    for (int iter = 0; iter < (MAX_G * 72 + 127) / 128; ++iter) {
        const int v = iter * 128 + tid;
        if (v >= total_v) {
            break;
        }
        const int col = v / 9;
        const int c16 = v - col * 9;
        if (col < n_cols) {
            moe_cp_async_16(dstY_half + v * 16, reinterpret_cast<const uint8_t *>(y_row + col) + c16 * 16);
        } else if constexpr (ZERO_PAD) {
            *reinterpret_cast<uint4 *>(dstY_half + v * 16) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Branchless full-tile half-slice activation loader for exactly 32 columns (288 x 16B = 2*128 + 32).
static __device__ __forceinline__ void moe_issue_load_y128_full32(
        uint8_t * dstY_half,
        const block_q8_1_mmq * y_blocks,
        const int kslice,
        const int64_t ncols_y,
        const int col_base,
        const int tid) {
    const block_q8_1_mmq * y_row = y_blocks + (size_t) kslice * (size_t) ncols_y + col_base;
    {
        const int v = tid;
        const int col = v / 9;
        const int c16 = v - col * 9;
        moe_cp_async_16(dstY_half + v * 16, reinterpret_cast<const uint8_t *>(y_row + col) + c16 * 16);
    }
    {
        const int v = tid + 128;
        const int col = v / 9;
        const int c16 = v - col * 9;
        moe_cp_async_16(dstY_half + v * 16, reinterpret_cast<const uint8_t *>(y_row + col) + c16 * 16);
    }
    if (tid < 32) {
        const int v = tid + 256;
        const int col = v / 9;
        const int c16 = v - col * 9;
        moe_cp_async_16(dstY_half + v * 16, reinterpret_cast<const uint8_t *>(y_row + col) + c16 * 16);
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

// Branchless sub-block-outer 4-group-inner MMA schedule for full BN=32 tiles (n_groups == 4).
// Issues all four group MMAs back-to-back per sub-block to hide Tensor Core latency and
// pre-multiplies row min scales outside the group loop.
template <ggml_type TYPE, int C0>
static __device__ __forceinline__ void moe_q45k_pair_compute_full4(
        const uint8_t * b0,
        const uint8_t * b1,
        const float2 dm0,
        const float2 dm1,
        const uint32_t s00, const uint32_t s01, const uint32_t s02,
        const uint32_t s10, const uint32_t s11, const uint32_t s12,
        const block_q8_1_mmq * sY_half,
        const int grp,
        const int t4,
        float acc[4][4]) {
    constexpr int QS_OFF = (TYPE == GGML_TYPE_Q4_K) ? 16 : 48;

    int sc00, sc10, sc01, sc11, sc02, sc12, sc03, sc13;
    float m00, m10, m01, m11, m02, m12, m03, m13;
    moe_decode_k45_scale_min_int<2 * C0 + 0>(s00, s01, s02, sc00, m00);
    moe_decode_k45_scale_min_int<2 * C0 + 0>(s10, s11, s12, sc10, m10);
    moe_decode_k45_scale_min_int<2 * C0 + 1>(s00, s01, s02, sc01, m01);
    moe_decode_k45_scale_min_int<2 * C0 + 1>(s10, s11, s12, sc11, m11);
    moe_decode_k45_scale_min_int<2 * C0 + 2>(s00, s01, s02, sc02, m02);
    moe_decode_k45_scale_min_int<2 * C0 + 2>(s10, s11, s12, sc12, m12);
    moe_decode_k45_scale_min_int<2 * C0 + 3>(s00, s01, s02, sc03, m03);
    moe_decode_k45_scale_min_int<2 * C0 + 3>(s10, s11, s12, sc13, m13);

    const float n00 = -dm0.y * m00, n01 = -dm0.y * m01, n02 = -dm0.y * m02, n03 = -dm0.y * m03;
    const float n10 = -dm1.y * m10, n11 = -dm1.y * m11, n12 = -dm1.y * m12, n13 = -dm1.y * m13;

    const uint32_t * q0a = reinterpret_cast<const uint32_t *>(b0 + QS_OFF + C0 * 32);
    const uint32_t * q1a = reinterpret_cast<const uint32_t *>(b1 + QS_OFF + C0 * 32);
    const uint32_t w0a_lo = q0a[t4], w0a_hi = q0a[4 + t4];
    const uint32_t w1a_lo = q1a[t4], w1a_hi = q1a[4 + t4];

    const uint32_t * q0b = reinterpret_cast<const uint32_t *>(b0 + QS_OFF + (C0 + 1) * 32);
    const uint32_t * q1b = reinterpret_cast<const uint32_t *>(b1 + QS_OFF + (C0 + 1) * 32);
    const uint32_t w0b_lo = q0b[t4], w0b_hi = q0b[4 + t4];
    const uint32_t w1b_lo = q1b[t4], w1b_hi = q1b[4 + t4];

    uint32_t ae0[4] = { w0a_lo & 0x0F0F0F0Fu, w1a_lo & 0x0F0F0F0Fu, w0a_hi & 0x0F0F0F0Fu, w1a_hi & 0x0F0F0F0Fu };
    uint32_t ao0[4] = { (w0a_lo >> 4) & 0x0F0F0F0Fu, (w1a_lo >> 4) & 0x0F0F0F0Fu, (w0a_hi >> 4) & 0x0F0F0F0Fu, (w1a_hi >> 4) & 0x0F0F0F0Fu };
    uint32_t ae1[4] = { w0b_lo & 0x0F0F0F0Fu, w1b_lo & 0x0F0F0F0Fu, w0b_hi & 0x0F0F0F0Fu, w1b_hi & 0x0F0F0F0Fu };
    uint32_t ao1[4] = { (w0b_lo >> 4) & 0x0F0F0F0Fu, (w1b_lo >> 4) & 0x0F0F0F0Fu, (w0b_hi >> 4) & 0x0F0F0F0Fu, (w1b_hi >> 4) & 0x0F0F0F0Fu };

    if constexpr (TYPE == GGML_TYPE_Q5_K) {
        const uint32_t * h0 = reinterpret_cast<const uint32_t *>(b0 + 16);
        const uint32_t * h1 = reinterpret_cast<const uint32_t *>(b1 + 16);
        const uint32_t h0_lo = h0[t4], h0_hi = h0[4 + t4];
        const uint32_t h1_lo = h1[t4], h1_hi = h1[4 + t4];
        constexpr uint32_t B0 = 2 * C0 + 0;
        constexpr uint32_t B1 = 2 * C0 + 1;
        constexpr uint32_t B2 = 2 * C0 + 2;
        constexpr uint32_t B3 = 2 * C0 + 3;
        ae0[0] |= ((h0_lo >> B0) & 0x01010101u) << 4;
        ae0[1] |= ((h1_lo >> B0) & 0x01010101u) << 4;
        ae0[2] |= ((h0_hi >> B0) & 0x01010101u) << 4;
        ae0[3] |= ((h1_hi >> B0) & 0x01010101u) << 4;
        ao0[0] |= ((h0_lo >> B1) & 0x01010101u) << 4;
        ao0[1] |= ((h1_lo >> B1) & 0x01010101u) << 4;
        ao0[2] |= ((h0_hi >> B1) & 0x01010101u) << 4;
        ao0[3] |= ((h1_hi >> B1) & 0x01010101u) << 4;
        ae1[0] |= ((h0_lo >> B2) & 0x01010101u) << 4;
        ae1[1] |= ((h1_lo >> B2) & 0x01010101u) << 4;
        ae1[2] |= ((h0_hi >> B2) & 0x01010101u) << 4;
        ae1[3] |= ((h1_hi >> B2) & 0x01010101u) << 4;
        ao1[0] |= ((h0_lo >> B3) & 0x01010101u) << 4;
        ao1[1] |= ((h1_lo >> B3) & 0x01010101u) << 4;
        ao1[2] |= ((h0_hi >> B3) & 0x01010101u) << 4;
        ao1[3] |= ((h1_hi >> B3) & 0x01010101u) << 4;
    }

    float td[4][4];
    auto do_sub = [&](const uint32_t a[4], const int sb, const int sc0, const int sc1, const float n0, const float n1) {
        int32_t cz[4] = {0, 0, 0, 0};
        int32_t r[4][4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t * yq = reinterpret_cast<const uint32_t *>((sY_half + g * 8 + grp)->qs + sb * 32);
            uint32_t bv[2] = { yq[t4], yq[4 + t4] };
            moe_mma_m16n8k32_s8(r[g], a, bv, cz);
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const block_q8_1_mmq * yg = sY_half + g * 8;
            const float2 d0 = __half22float2(yg[2 * t4 + 0].ds4[sb]);
            const float2 d1 = __half22float2(yg[2 * t4 + 1].ds4[sb]);
            if (sb == 0) {
                td[g][0] = __int2float_rn(r[g][0] * sc0) * d0.x;
                td[g][1] = __int2float_rn(r[g][1] * sc0) * d1.x;
                td[g][2] = __int2float_rn(r[g][2] * sc1) * d0.x;
                td[g][3] = __int2float_rn(r[g][3] * sc1) * d1.x;
            } else {
                td[g][0] = fmaf(__int2float_rn(r[g][0] * sc0), d0.x, td[g][0]);
                td[g][1] = fmaf(__int2float_rn(r[g][1] * sc0), d1.x, td[g][1]);
                td[g][2] = fmaf(__int2float_rn(r[g][2] * sc1), d0.x, td[g][2]);
                td[g][3] = fmaf(__int2float_rn(r[g][3] * sc1), d1.x, td[g][3]);
            }
            acc[g][0] = fmaf(n0, d0.y, acc[g][0]);
            acc[g][1] = fmaf(n0, d1.y, acc[g][1]);
            acc[g][2] = fmaf(n1, d0.y, acc[g][2]);
            acc[g][3] = fmaf(n1, d1.y, acc[g][3]);
        }
    };

    do_sub(ae0, 0, sc00, sc10, n00, n10);
    do_sub(ao0, 1, sc01, sc11, n01, n11);
    do_sub(ae1, 2, sc02, sc12, n02, n12);
    do_sub(ao1, 3, sc03, sc13, n03, n13);

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        acc[g][0] = fmaf(dm0.x, td[g][0], acc[g][0]);
        acc[g][1] = fmaf(dm0.x, td[g][1], acc[g][1]);
        acc[g][2] = fmaf(dm1.x, td[g][2], acc[g][2]);
        acc[g][3] = fmaf(dm1.x, td[g][3], acc[g][3]);
    }
}

// Compute one 128-element Q4_K or Q5_K half-block (chunks C0 and C0+1, 4 sub-blocks of 32) across
// n_groups active 8-column groups using sY_half for partial or narrow (MAX_G < 4) tiles.
template <ggml_type TYPE, int C0, int MAX_G>
static __device__ __forceinline__ void moe_q45k_pair_compute(
        const uint8_t * b0,
        const uint8_t * b1,
        const float2 dm0,
        const float2 dm1,
        const uint32_t s00, const uint32_t s01, const uint32_t s02,
        const uint32_t s10, const uint32_t s11, const uint32_t s12,
        const block_q8_1_mmq * sY_half,
        const int n_groups,
        const int grp,
        const int t4,
        float acc[MAX_G][4]) {
    constexpr int QS_OFF = (TYPE == GGML_TYPE_Q4_K) ? 16 : 48;

    int sc00, sc10, sc01, sc11, sc02, sc12, sc03, sc13;
    float m00, m10, m01, m11, m02, m12, m03, m13;
    moe_decode_k45_scale_min_int<2 * C0 + 0>(s00, s01, s02, sc00, m00);
    moe_decode_k45_scale_min_int<2 * C0 + 0>(s10, s11, s12, sc10, m10);
    moe_decode_k45_scale_min_int<2 * C0 + 1>(s00, s01, s02, sc01, m01);
    moe_decode_k45_scale_min_int<2 * C0 + 1>(s10, s11, s12, sc11, m11);
    moe_decode_k45_scale_min_int<2 * C0 + 2>(s00, s01, s02, sc02, m02);
    moe_decode_k45_scale_min_int<2 * C0 + 2>(s10, s11, s12, sc12, m12);
    moe_decode_k45_scale_min_int<2 * C0 + 3>(s00, s01, s02, sc03, m03);
    moe_decode_k45_scale_min_int<2 * C0 + 3>(s10, s11, s12, sc13, m13);

    const uint32_t * q0a = reinterpret_cast<const uint32_t *>(b0 + QS_OFF + C0 * 32);
    const uint32_t * q1a = reinterpret_cast<const uint32_t *>(b1 + QS_OFF + C0 * 32);
    const uint32_t w0a_lo = q0a[t4], w0a_hi = q0a[4 + t4];
    const uint32_t w1a_lo = q1a[t4], w1a_hi = q1a[4 + t4];

    const uint32_t * q0b = reinterpret_cast<const uint32_t *>(b0 + QS_OFF + (C0 + 1) * 32);
    const uint32_t * q1b = reinterpret_cast<const uint32_t *>(b1 + QS_OFF + (C0 + 1) * 32);
    const uint32_t w0b_lo = q0b[t4], w0b_hi = q0b[4 + t4];
    const uint32_t w1b_lo = q1b[t4], w1b_hi = q1b[4 + t4];

    uint32_t ae0[4] = {
        w0a_lo & 0x0F0F0F0Fu, w1a_lo & 0x0F0F0F0Fu,
        w0a_hi & 0x0F0F0F0Fu, w1a_hi & 0x0F0F0F0Fu
    };
    uint32_t ao0[4] = {
        (w0a_lo >> 4) & 0x0F0F0F0Fu, (w1a_lo >> 4) & 0x0F0F0F0Fu,
        (w0a_hi >> 4) & 0x0F0F0F0Fu, (w1a_hi >> 4) & 0x0F0F0F0Fu
    };
    uint32_t ae1[4] = {
        w0b_lo & 0x0F0F0F0Fu, w1b_lo & 0x0F0F0F0Fu,
        w0b_hi & 0x0F0F0F0Fu, w1b_hi & 0x0F0F0F0Fu
    };
    uint32_t ao1[4] = {
        (w0b_lo >> 4) & 0x0F0F0F0Fu, (w1b_lo >> 4) & 0x0F0F0F0Fu,
        (w0b_hi >> 4) & 0x0F0F0F0Fu, (w1b_hi >> 4) & 0x0F0F0F0Fu
    };

    if constexpr (TYPE == GGML_TYPE_Q5_K) {
        const uint32_t * h0 = reinterpret_cast<const uint32_t *>(b0 + 16);
        const uint32_t * h1 = reinterpret_cast<const uint32_t *>(b1 + 16);
        const uint32_t h0_lo = h0[t4], h0_hi = h0[4 + t4];
        const uint32_t h1_lo = h1[t4], h1_hi = h1[4 + t4];
        constexpr uint32_t B0 = 2 * C0 + 0;
        constexpr uint32_t B1 = 2 * C0 + 1;
        constexpr uint32_t B2 = 2 * C0 + 2;
        constexpr uint32_t B3 = 2 * C0 + 3;
        ae0[0] |= ((h0_lo >> B0) & 0x01010101u) << 4;
        ae0[1] |= ((h1_lo >> B0) & 0x01010101u) << 4;
        ae0[2] |= ((h0_hi >> B0) & 0x01010101u) << 4;
        ae0[3] |= ((h1_hi >> B0) & 0x01010101u) << 4;
        ao0[0] |= ((h0_lo >> B1) & 0x01010101u) << 4;
        ao0[1] |= ((h1_lo >> B1) & 0x01010101u) << 4;
        ao0[2] |= ((h0_hi >> B1) & 0x01010101u) << 4;
        ao0[3] |= ((h1_hi >> B1) & 0x01010101u) << 4;
        ae1[0] |= ((h0_lo >> B2) & 0x01010101u) << 4;
        ae1[1] |= ((h1_lo >> B2) & 0x01010101u) << 4;
        ae1[2] |= ((h0_hi >> B2) & 0x01010101u) << 4;
        ae1[3] |= ((h1_hi >> B2) & 0x01010101u) << 4;
        ao1[0] |= ((h0_lo >> B3) & 0x01010101u) << 4;
        ao1[1] |= ((h1_lo >> B3) & 0x01010101u) << 4;
        ao1[2] |= ((h0_hi >> B3) & 0x01010101u) << 4;
        ao1[3] |= ((h1_hi >> B3) & 0x01010101u) << 4;
    }

    #pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
        if (g >= n_groups) {
            break;
        }
        const block_q8_1_mmq * yg  = sY_half + g * 8;
        const block_q8_1_mmq * yb  = yg + grp;
        const block_q8_1_mmq * yc0 = yg + (2 * t4 + 0);
        const block_q8_1_mmq * yc1 = yg + (2 * t4 + 1);

        const uint32_t * y0 = reinterpret_cast<const uint32_t *>(yb->qs + 0);
        const uint32_t * y1 = reinterpret_cast<const uint32_t *>(yb->qs + 32);
        const uint32_t * y2 = reinterpret_cast<const uint32_t *>(yb->qs + 64);
        const uint32_t * y3 = reinterpret_cast<const uint32_t *>(yb->qs + 96);
        uint32_t bv0[2] = { y0[t4], y0[4 + t4] };
        uint32_t bv1[2] = { y1[t4], y1[4 + t4] };
        uint32_t bv2[2] = { y2[t4], y2[4 + t4] };
        uint32_t bv3[2] = { y3[t4], y3[4 + t4] };

        int32_t cz[4] = {0, 0, 0, 0}, r0[4], r1[4], r2[4], r3[4];
        moe_mma_m16n8k32_s8(r0, ae0, bv0, cz);
        moe_mma_m16n8k32_s8(r1, ao0, bv1, cz);
        moe_mma_m16n8k32_s8(r2, ae1, bv2, cz);
        moe_mma_m16n8k32_s8(r3, ao1, bv3, cz);

        const float2 d00 = __half22float2(yc0->ds4[0]);
        const float2 d10 = __half22float2(yc1->ds4[0]);
        const float2 d01 = __half22float2(yc0->ds4[1]);
        const float2 d11 = __half22float2(yc1->ds4[1]);
        const float2 d02 = __half22float2(yc0->ds4[2]);
        const float2 d12 = __half22float2(yc1->ds4[2]);
        const float2 d03 = __half22float2(yc0->ds4[3]);
        const float2 d13 = __half22float2(yc1->ds4[3]);

        const float td0 = __int2float_rn(r0[0] * sc00) * d00.x + __int2float_rn(r1[0] * sc01) * d01.x
                        + __int2float_rn(r2[0] * sc02) * d02.x + __int2float_rn(r3[0] * sc03) * d03.x;
        const float tm0 = m00 * d00.y + m01 * d01.y + m02 * d02.y + m03 * d03.y;
        const float td1 = __int2float_rn(r0[1] * sc00) * d10.x + __int2float_rn(r1[1] * sc01) * d11.x
                        + __int2float_rn(r2[1] * sc02) * d12.x + __int2float_rn(r3[1] * sc03) * d13.x;
        const float tm1 = m00 * d10.y + m01 * d11.y + m02 * d12.y + m03 * d13.y;
        const float td2 = __int2float_rn(r0[2] * sc10) * d00.x + __int2float_rn(r1[2] * sc11) * d01.x
                        + __int2float_rn(r2[2] * sc12) * d02.x + __int2float_rn(r3[2] * sc13) * d03.x;
        const float tm2 = m10 * d00.y + m11 * d01.y + m12 * d02.y + m13 * d03.y;
        const float td3 = __int2float_rn(r0[3] * sc10) * d10.x + __int2float_rn(r1[3] * sc11) * d11.x
                        + __int2float_rn(r2[3] * sc12) * d12.x + __int2float_rn(r3[3] * sc13) * d13.x;
        const float tm3 = m10 * d10.y + m11 * d11.y + m12 * d12.y + m13 * d13.y;

        acc[g][0] = fmaf(dm0.x, td0, fmaf(-dm0.y, tm0, acc[g][0]));
        acc[g][1] = fmaf(dm0.x, td1, fmaf(-dm0.y, tm1, acc[g][1]));
        acc[g][2] = fmaf(dm1.x, td2, fmaf(-dm1.y, tm2, acc[g][2]));
        acc[g][3] = fmaf(dm1.x, td3, fmaf(-dm1.y, tm3, acc[g][3]));
    }
}

template <ggml_type TYPE, int MAX_G>
static __global__ __launch_bounds__(128, (TYPE == GGML_TYPE_Q4_K ? 3 : 2))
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
    constexpr int NB_Y_HALF  = MAX_G * 8 * (int) sizeof(block_q8_1_mmq);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    extern __shared__ uint8_t smem[];
    __shared__ int ids_dst_s[BN];
    // Eligibility caps ncols_dst <= 8 * MOE_FAST_MAX_EXPERTS = 4096 (and n_experts <= 512),
    // so both full_prefix and tail_prefix are bounded by 512 <= UINT16_MAX.
    __shared__ uint16_t full_prefix[MOE_FAST_MAX_EXPERTS + 1];
    __shared__ uint16_t tail_prefix[MOE_FAST_MAX_EXPERTS + 1];
    __shared__ int warp_sums[8];

    // Fused deterministic inclusive scan separating full BN-column tiles from partial tail tiles
    // so heavy full tiles are scheduled first and never double-up behind partial tiles.
    if (tid == 0) {
        full_prefix[0] = 0;
        tail_prefix[0] = 0;
    }
    int run_f = 0;
    int run_t = 0;
    for (int base = 0; base < n_experts; base += 128) {
        const int e = base + tid;
        int nf = 0;
        int nt = 0;
        if (e < n_experts) {
            const int diff = expert_bounds[e + 1] - expert_bounds[e];
            nf = diff / BN;
            nt = (diff - nf * BN) > 0 ? 1 : 0;
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int vf = __shfl_up_sync(0xFFFFFFFFu, nf, off);
            const int vt = __shfl_up_sync(0xFFFFFFFFu, nt, off);
            if (lane >= off) {
                nf += vf;
                nt += vt;
            }
        }
        if (lane == 31) {
            warp_sums[warp]     = nf;
            warp_sums[4 + warp] = nt;
        }
        __syncthreads();
        int wf = 0;
        int wt = 0;
        for (int w = 0; w < warp; ++w) {
            wf += warp_sums[w];
            wt += warp_sums[4 + w];
        }
        if (e < n_experts) {
            full_prefix[e + 1] = (uint16_t) (run_f + wf + nf);
            tail_prefix[e + 1] = (uint16_t) (run_t + wt + nt);
        }
        run_f += warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        run_t += warp_sums[4] + warp_sums[5] + warp_sums[6] + warp_sums[7];
        __syncthreads();
    }

    const int n_full      = (int) full_prefix[n_experts];
    const int n_tail      = (int) tail_prefix[n_experts];
    const int n_active    = n_full + n_tail;
    const int nty         = (int) nty_fd.z;
    const int total_tiles = n_active * nty;
    if (total_tiles == 0) {
        return;
    }
    const int kb_total = stride_row_x;

    const block_q8_1_mmq * y_blocks = reinterpret_cast<const block_q8_1_mmq *>(y);
    uint8_t * sY_lo = smem + 2 * NB_W_STAGE;
    uint8_t * sY_hi = sY_lo + NB_Y_HALF;

    for (int tile = (int) blockIdx.x; tile < total_tiles; tile += (int) gridDim.x) {
        const int active_idx = fastdiv(tile, nty_fd);
        const int it         = tile - active_idx * nty;
        const bool is_full   = active_idx < n_full;

        int zt;
        int jt;
        if (is_full) {
            int lo = 0;
            int hi = n_experts;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if ((int) full_prefix[mid] <= active_idx) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            zt = lo;
            jt = active_idx - (int) full_prefix[zt];
        } else {
            const int t_idx = active_idx - n_full;
            int lo = 0;
            int hi = n_experts;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if ((int) tail_prefix[mid] <= t_idx) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            zt = lo;
            jt = (int) full_prefix[zt + 1] - (int) full_prefix[zt];
        }

        const int col_low  = expert_bounds[zt];
        const int col_high = expert_bounds[zt + 1];
        const int col_base = col_low + jt * BN;
        const int m0       = it * BM;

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

        if constexpr (MAX_G == 4) {
            if (is_full) {
                if (tid < BN) {
                    ids_dst_s[tid] = ids_dst[col_base + tid];
                }
                issue_load_w(0, 0);
                moe_issue_load_y128_full32(sY_lo, y_blocks, 0, ncols_y, col_base, tid);
                moe_cp_async_commit();
                moe_issue_load_y128_full32(sY_hi, y_blocks, 1, ncols_y, col_base, tid);
                moe_cp_async_commit();
                moe_cp_async_wait<1>();
                __syncthreads();

                int stage = 0;
                for (int kb = 0; kb < kb_total; ++kb) {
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

                    moe_q45k_pair_compute_full4<TYPE, 0>(
                        b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12,
                        reinterpret_cast<const block_q8_1_mmq *>(sY_lo), grp, t4, acc);

                    __syncthreads();
                    if (kb + 1 < kb_total) {
                        issue_load_w(kb + 1, stage ^ 1);
                        moe_issue_load_y128_full32(sY_lo, y_blocks, (kb + 1) * 2 + 0, ncols_y, col_base, tid);
                        moe_cp_async_commit();
                        moe_cp_async_wait<1>();
                    } else {
                        moe_cp_async_wait<0>();
                    }
                    __syncthreads();

                    moe_q45k_pair_compute_full4<TYPE, 2>(
                        b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12,
                        reinterpret_cast<const block_q8_1_mmq *>(sY_hi), grp, t4, acc);

                    if (kb + 1 < kb_total) {
                        __syncthreads();
                        moe_issue_load_y128_full32(sY_hi, y_blocks, (kb + 1) * 2 + 1, ncols_y, col_base, tid);
                        moe_cp_async_commit();
                        moe_cp_async_wait<1>();
                        __syncthreads();
                    }
                    stage ^= 1;
                }

                const int r0 = m0 + warp * 16 + grp;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int d0 = ids_dst_s[g * 8 + 2 * t4 + 0];
                    const int d1 = ids_dst_s[g * 8 + 2 * t4 + 1];
                    __stcs(&dst[(size_t) d0 * (size_t) stride_col_dst + r0], acc[g][0]);
                    __stcs(&dst[(size_t) d0 * (size_t) stride_col_dst + r1], acc[g][2]);
                    __stcs(&dst[(size_t) d1 * (size_t) stride_col_dst + r0], acc[g][1]);
                    __stcs(&dst[(size_t) d1 * (size_t) stride_col_dst + r1], acc[g][3]);
                }
                __syncthreads();
                continue;
            }
        }

        const int n_cols   = min(BN, col_high - col_base);
        const int n_groups = (n_cols + 7) >> 3;

        if (tid < BN) {
            const int idx = col_base + tid;
            ids_dst_s[tid] = tid < n_cols ? ids_dst[idx] : 0;
        }

        // Prologue: Group 0 = [sW(0), sY_lo(0)], Group 1 = [sY_hi(0)].
        issue_load_w(0, 0);
        moe_issue_load_y128_half<MAX_G, true>(sY_lo, y_blocks, 0, ncols_y, col_base, n_cols, n_groups, tid);
        moe_cp_async_commit();
        moe_issue_load_y128_half<MAX_G, true>(sY_hi, y_blocks, 1, ncols_y, col_base, n_cols, n_groups, tid);
        moe_cp_async_commit();
        moe_cp_async_wait<1>();
        __syncthreads();

        int stage = 0;
        for (int kb = 0; kb < kb_total; ++kb) {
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

            // Phase 1: chunks 0 & 1 consume sY_lo(kb) while sY_hi(kb) completes in background.
            moe_q45k_pair_compute<TYPE, 0, MAX_G>(
                b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12,
                reinterpret_cast<const block_q8_1_mmq *>(sY_lo), n_groups, grp, t4, acc);

            __syncthreads();
            if (kb + 1 < kb_total) {
                issue_load_w(kb + 1, stage ^ 1);
                moe_issue_load_y128_half<MAX_G, false>(sY_lo, y_blocks, (kb + 1) * 2 + 0, ncols_y, col_base, n_cols, n_groups, tid);
                moe_cp_async_commit();
                moe_cp_async_wait<1>();
            } else {
                moe_cp_async_wait<0>();
            }
            __syncthreads();

            // Phase 2: chunks 2 & 3 consume sY_hi(kb) while [sW(kb+1), sY_lo(kb+1)] complete in background.
            moe_q45k_pair_compute<TYPE, 2, MAX_G>(
                b0, b1, dm0, dm1, s00, s01, s02, s10, s11, s12,
                reinterpret_cast<const block_q8_1_mmq *>(sY_hi), n_groups, grp, t4, acc);

            if (kb + 1 < kb_total) {
                __syncthreads();
                moe_issue_load_y128_half<MAX_G, false>(sY_hi, y_blocks, (kb + 1) * 2 + 1, ncols_y, col_base, n_cols, n_groups, tid);
                moe_cp_async_commit();
                moe_cp_async_wait<1>();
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
    // Three Q4_K BN=32 CTAs need 3 * 27 KiB of dynamic SMEM alone, more than a 64 KiB carveout.
    // Prefer the maximum carveout and use the occupancy query below to size the grid.
    CUDA_CHECK(cudaFuncSetAttribute(
        moe_q45k_cpasync_kernel<TYPE, MAX_G>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, moe_q45k_cpasync_kernel<TYPE, MAX_G>, 128, smem));
    mb = mb > 0 ? mb : 1;
    cache[dev_id].store(mb, std::memory_order_relaxed);
    return mb;
}

// Query hardware cudaDevAttrIntegrated directly (cached per device) because ggml_cuda_info().devices[].integrated
// is forced false for buffer placement. On integrated unified-memory GPUs (e.g., LPDDR5X SoCs), standard
// BM=128 L1/L2-cached MMQ already saturates memory bandwidth on sparse MoE, whereas discrete GDDR/HBM GPUs
// avoid wasted padded columns and achieve strong speedups on sparse and skewed MoE workloads.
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
        // Fused prefix-sum table invariant: full_prefix/tail_prefix hold MOE_FAST_MAX_EXPERTS + 1
        // uint16_t entries, bounded by ncols_dst <= 8 * MOE_FAST_MAX_EXPERTS = 4096.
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
    constexpr int BN   = 8 * MAX_G;
    constexpr int NB_W = (TYPE == GGML_TYPE_Q4_K) ? 144 : 176;
    constexpr size_t smem = 2 * BM * NB_W + MAX_G * 2 * 8 * sizeof(block_q8_1_mmq);
    const int nty = (int) (args.nrows_x / BM);
    const uint3 nty_fd = init_fastdiv_values(nty);
    const int64_t max_active = std::min<int64_t>(args.ncols_dst, args.nchannels_y + args.ncols_dst / BN);
    const int64_t max_tiles  = (int64_t) nty * max_active;
    const int dev_id = ggml_cuda_get_device();
    const int ctas_per_sm = moe_q45k_cpasync_max_blocks_per_sm<TYPE, MAX_G>(dev_id, smem);
    // Launch up to 2 waves of CTAs so the hardware block scheduler immediately packs trailing light
    // tiles onto SMs that finish partial-column tiles early, avoiding persistent-CTA wave-tail stalls.
    const int n_ctas = (int) std::min<int64_t>((int64_t) nsm * ctas_per_sm * 2, max_tiles);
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
