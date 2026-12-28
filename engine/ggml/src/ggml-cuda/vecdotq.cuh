#pragma once

#include "common.cuh"

#include <cstdint>
#include <cstring>

template <bool stream = false, typename T>
static __device__ __forceinline__ T ggml_cuda_ld_weight(const T * ptr) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    if constexpr (stream) {
        if constexpr (sizeof(T) == 1) {
            const uint8_t raw = __ldcs(reinterpret_cast<const uint8_t *>(ptr));
            T val;
            memcpy(&val, &raw, sizeof(T));
            return val;
        } else if constexpr (sizeof(T) == 2) {
            const uint16_t raw = __ldcs(reinterpret_cast<const uint16_t *>(ptr));
            T val;
            memcpy(&val, &raw, sizeof(T));
            return val;
        } else if constexpr (sizeof(T) == 4) {
            const uint32_t raw = __ldcs(reinterpret_cast<const uint32_t *>(ptr));
            T val;
            memcpy(&val, &raw, sizeof(T));
            return val;
        }
    }
#endif
    return *ptr;
}

template <bool stream = false>
static __device__ __forceinline__ int get_int_b1(const void * x, const int & i32) {
    const uint8_t * x8 = (const uint8_t *) x;

    int x32  = ggml_cuda_ld_weight<stream>(&x8[4*i32 + 0]) <<  0;
    x32     |= ggml_cuda_ld_weight<stream>(&x8[4*i32 + 1]) <<  8;
    x32     |= ggml_cuda_ld_weight<stream>(&x8[4*i32 + 2]) << 16;
    x32     |= ggml_cuda_ld_weight<stream>(&x8[4*i32 + 3]) << 24;

    return x32;
}

template <bool stream = false>
static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment

    int x32  = ggml_cuda_ld_weight<stream>(&x16[2*i32 + 0]) <<  0;
    x32     |= ggml_cuda_ld_weight<stream>(&x16[2*i32 + 1]) << 16;

    return x32;
}

template <bool stream = false>
static __device__ __forceinline__ int get_int_b4(const void * x, const int & i32) {
    return ggml_cuda_ld_weight<stream>(&((const int *) x)[i32]); // assume at least 4 byte alignment
}

// q4 contains 8 indices with 4 bit each.
// This function selects those bytes from table that are at those indices and returns them as int2.
// The first int contains the bytes with even indices in q4, the second int contains the bytes with odd indices in q4.
static __device__ __forceinline__ int2 get_int_from_table_16(const int & q4, const int8_t * table) {
#if defined(GGML_USE_HIP)
    // Load the 16-byte table into four 32-bit unsigned integers.
    const uint32_t *values = (const uint32_t *)table;

    const uint32_t q_even = q4;
    const uint32_t q_odd  = (q4 >> 4);

    // Perform lookups in the lower half of the table (indices 0-7).
    uint32_t v_even_low = __builtin_amdgcn_perm(values[1], values[0], q_even & 0x07070707);
    uint32_t v_odd_low = __builtin_amdgcn_perm(values[1], values[0], q_odd & 0x07070707);

    // Perform lookups in the upper half of the table (indices 8-15).
    uint32_t v_even_high = __builtin_amdgcn_perm(values[3], values[2], q_even & 0x07070707);
    uint32_t v_odd_high = __builtin_amdgcn_perm(values[3], values[2], q_odd & 0x07070707);

    // Select between the low and high results based on the MSB of each index nibble.
    uint32_t mask_even = 0x03020100 | ((q_even & 0x08080808) >> 1);
    uint32_t res_x = __builtin_amdgcn_perm(v_even_high, v_even_low, mask_even);
    uint32_t mask_odd = 0x03020100 | ((q_odd & 0x08080808) >> 1);
    uint32_t res_y = __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd);

    return make_int2(res_x, res_y);
#elif !defined(GGML_USE_MUSA)
    // CUDA does not have an instruction for selecting bytes with 4 bit indices.
    // However, __byte_perm is an instruction that selects bytes with 3 bit indices that can be used instead.
    const uint32_t * table32 = (const uint32_t *) table;

    // __byte_perm selects bytes based on the lower 16 bits in its third argument.
    // Therefore, do 2 iterations over the 32 bits in q4 with 0 and 16 shift.
    // To handle the fourth bit, first call _byte_perm both for the low and the high 64 bit of table, using the low 3 bits.
    // Then, call __byte_perm again to select from the low and high bytes based on the fourth bit.
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;

        const uint32_t low  = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }

    // tmp contains the bytes from tyble in the same order as the 4 bit indices in q4.
    // However, for the result we need ints with all even/odd 4 bit indices in q4.
    // Therefore, 2 more calls to __byte_perm to put the bytes in the correct order.
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#else
    // Generic implementation.
    const int      q0_32  = (q4 >> 0) & 0x0F0F0F0F;
    const int8_t * q0_8   = (const int8_t *) &q0_32;
    const char4    val0_8 = make_char4(
        table[q0_8[0]], table[q0_8[1]], table[q0_8[2]], table[q0_8[3]]);

    const int      q1_32  = (q4 >> 4) & 0x0F0F0F0F;
    const int8_t * q1_8   = (const int8_t *) &q1_32;
    const char4    val1_8 = make_char4(
        table[q1_8[0]], table[q1_8[1]], table[q1_8[2]], table[q1_8[3]]);

    return make_int2(*((const int *) &val0_8), *((const int *) &val1_8));
#endif
}

static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    // v is a 7 bit int, with the 8th sign being encodable as popcnt
    // with xor we can "correct" the bit instead of having to mask
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    // broadcast over uint to allow for 0x08040201 / 0x80402010 as selectors
    return s * 0x01010101;
}

// VDR = vec dot ratio, how many contiguous integers each thread processes when the vec dot kernel is called
// MMVQ = mul_mat_vec_q, MMQ = mul_mat_q

#define VDR_Q1_0_Q8_1_MMVQ 1  // Process one 32-element chunk at a time for parallelism
#define VDR_Q1_0_Q8_1_MMQ  4  // Q1_0 has 128 bits (4 ints) per block

#define VDR_Q2_0_Q8_1_MMVQ 1  // Process one 32-element chunk at a time for parallelism
#define VDR_Q2_0_Q8_1_MMQ  2  // Q2_0 group 64: 128 bits (4 ints) per block, 2 32-element chunks

#define VDR_Q4_0_Q8_1_MMVQ 2
#define VDR_Q4_0_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_0_q8_1_impl(
    const int * v, const int * u, const float & d4, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }

    const float2 ds8f = __half22float2(ds8);

    // second part effectively subtracts 8 from each quant value
    return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);
}

#define VDR_Q4_1_Q8_1_MMVQ 2
#define VDR_Q4_1_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q4_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm4, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
        const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;

        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
    }

#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(__hmul2(dm4, ds8));
    const float d4d8 = tmp.x;
    const float m4s8 = tmp.y;
#else
    const float2 dm4f = __half22float2(dm4);
    const float2 ds8f = __half22float2(ds8);
    const float d4d8 = dm4f.x * ds8f.x;
    const float m4s8 = dm4f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

    // scale second part of sum by QI8_1/(vdr * QR4_1) to compensate for multiple threads adding it
    return sumi * d4d8 + m4s8 / (QI8_1 / (vdr * QR4_1));
}

#define VDR_Q5_0_Q8_1_MMVQ 2
#define VDR_Q5_0_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_0_q8_1_impl(
    const int * vl, const int * vh, const int * u, const float & d5, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

    const float2 ds8f = __half22float2(ds8);

    // second part effectively subtracts 16 from each quant value
    return d5 * (sumi * ds8f.x - (16*vdr/QI5_0) * ds8f.y);
}

#define VDR_Q5_1_Q8_1_MMVQ 2
#define VDR_Q5_1_Q8_1_MMQ  4

template <int vdr> static __device__ __forceinline__ float vec_dot_q5_1_q8_1_impl(
    const int * vl, const int * vh, const int * u, const half2 & dm5, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F; // lower 4 qs bits, still need qh as 5th bits
        vi0    |= (vh[i] <<  4) & 0x00000010; // 0 ->  4
        vi0    |= (vh[i] << 11) & 0x00001000; // 1 -> 12
        vi0    |= (vh[i] << 18) & 0x00100000; // 2 -> 20
        vi0    |= (vh[i] << 25) & 0x10000000; // 3 -> 28
        sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi); // SIMD dot product of quantized values

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F; // upper 4 qs bits, still need qh as 5th bits
        vi1    |= (vh[i] >> 12) & 0x00000010; // 16 ->  4
        vi1    |= (vh[i] >>  5) & 0x00001000; // 17 -> 12
        vi1    |= (vh[i] <<  2) & 0x00100000; // 18 -> 20
        vi1    |= (vh[i] <<  9) & 0x10000000; // 19 -> 28
        sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi); // SIMD dot product of quantized values
    }

#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(__hmul2(dm5, ds8));
    const float d5d8 = tmp.x;
    const float m5s8 = tmp.y;
#else
    const float2 dm5f = __half22float2(dm5);
    const float2 ds8f = __half22float2(ds8);
    const float d5d8 = dm5f.x * ds8f.x;
    const float m5s8 = dm5f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

    // scale second part of sum by QI5_1 / vdr to compensate for multiple threads adding it
    return sumi*d5d8 + m5s8 / (QI5_1 / vdr);
}

#define VDR_Q8_0_Q8_1_MMVQ 2
#define VDR_Q8_0_Q8_1_MMQ 8

template <typename T, int vdr> static __device__ __forceinline__ T vec_dot_q8_0_q8_1_impl(
    const int * v, const int * u, const T & d8_0, const T & d8_1) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }

    return d8_0*d8_1 * ((T) sumi);
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_1_q8_1_impl(
    const int * v, const int * u, const half2 & dm8, const half2 & ds8) {

    int sumi = 0;

#pragma unroll
    for (int i = 0; i < vdr; ++i) {
        // SIMD dot product of quantized values
        sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
    }

#ifdef FAST_FP16_AVAILABLE
    const float2 tmp = __half22float2(__hmul2(dm8, ds8));
    const float d8d8 = tmp.x;
    const float m8s8 = tmp.y;
#else
    const float2 dm8f = __half22float2(dm8);
    const float2 ds8f = __half22float2(ds8);
    const float d8d8 = dm8f.x * ds8f.x;
    const float m8s8 = dm8f.y * ds8f.y;
#endif // FAST_FP16_AVAILABLE

    // scale second part of sum by QI8_1/ vdr to compensate for multiple threads adding it
    return sumi*d8d8 + m8s8 / (QI8_1 / vdr);
}

template <int vdr> static __device__ __forceinline__ float vec_dot_q8_0_16_q8_1_impl(
    const int * v, const int * u, const float * d8_0, const float & d8_1) {

    float sumf = 0.0f;

#pragma unroll
    for (int i0 = 0; i0 < vdr; i0 += QI8_0/2) {
        int sumi = 0;

#pragma unroll
        for (int i = i0; i < i0 + QI8_0/2; ++i) {
            // SIMD dot product of quantized values
            sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
        }

        sumf += d8_0[i0/(QI8_0/2)]*sumi;
    }

    return d8_1*sumf;
}

#define VDR_MXFP4_Q8_1_MMVQ 4
#define VDR_MXFP4_Q8_1_MMQ  4

template <bool stream = false, typename T>
static __device__ __forceinline__ T ggml_cuda_ld_mxfp4_aligned(const void * ptr) {
    const T * typed = reinterpret_cast<const T *>(ptr);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    if constexpr (stream) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        return __ldcs(typed);
#endif
    }
#if __CUDA_ARCH__ >= 350
    return __ldg(typed);
#else
    return *typed;
#endif
#else
    return ggml_cuda_ld_weight<stream>(typed);
#endif
}

// Zero-OOB, branchless 4-residue aligned loader for 17-byte block_mxfp4 (1-byte aligned).
// Reads strictly within [bq4, bq4 + 17) using 6 naturally aligned loads
// (3x 32-bit, 2x 16-bit, 1x 8-bit) uniformly across all 4 address residues,
// avoiding warp divergence and reconvergence barriers.
template <bool stream = false>
static __device__ __forceinline__ void load_mxfp4_block(
    const block_mxfp4 * __restrict__ bq4, uint32_t (&qs)[4], uint8_t & e) {

    const uint8_t * p     = reinterpret_cast<const uint8_t *>(bq4);
    const uint32_t  rem   = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 3u);
    const uint32_t  pad   = (4u - rem) & 3u;
    const uint8_t * b4    = p + pad;
    const bool      is_03 = ((rem + 1u) & 2u) == 0u;

    const uint32_t off_u1 = is_03 ? (pad + 14u) : (rem & 1u);
    const uint32_t off_b8 = (rem & 1u) ? 0u : 16u;

    const uint32_t w0     = ggml_cuda_ld_mxfp4_aligned<stream, uint32_t>(b4 + 0);
    const uint32_t w1     = ggml_cuda_ld_mxfp4_aligned<stream, uint32_t>(b4 + 4);
    const uint32_t w2     = ggml_cuda_ld_mxfp4_aligned<stream, uint32_t>(b4 + 8);
    const uint32_t u0     = ggml_cuda_ld_mxfp4_aligned<stream, uint16_t>(b4 + 12);
    const uint32_t u1     = ggml_cuda_ld_mxfp4_aligned<stream, uint16_t>(p + off_u1);
    const uint8_t  extra8 = ggml_cuda_ld_mxfp4_aligned<stream, uint8_t>(p + off_b8);

    const uint32_t w3  = u0 | (u1 << 16);
    const uint32_t a0  = is_03 ? w0 : (u1 << 16);
    const uint32_t a1  = is_03 ? w1 : w0;
    const uint32_t a2  = is_03 ? w2 : w1;
    const uint32_t a3  = is_03 ? w3 : w2;
    const uint32_t a4  = is_03 ? uint32_t(extra8) : (u0 | (uint32_t(extra8) << 16));
    const uint32_t rsh = ((rem + 1u) & 3u) << 3;

    e = (rem & 1u) ? extra8 : uint8_t(rem == 0u ? w0 : u1);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    qs[0] = __funnelshift_r(a0, a1, rsh);
    qs[1] = __funnelshift_r(a1, a2, rsh);
    qs[2] = __funnelshift_r(a2, a3, rsh);
    qs[3] = __funnelshift_r(a3, a4, rsh);
#else
    qs[0] = static_cast<uint32_t>(((uint64_t(a1) << 32) | uint64_t(a0)) >> rsh);
    qs[1] = static_cast<uint32_t>(((uint64_t(a2) << 32) | uint64_t(a1)) >> rsh);
    qs[2] = static_cast<uint32_t>(((uint64_t(a3) << 32) | uint64_t(a2)) >> rsh);
    qs[3] = static_cast<uint32_t>(((uint64_t(a4) << 32) | uint64_t(a3)) >> rsh);
#endif
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_mxfp4_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;

    uint32_t qs[4];
    uint8_t  e;
    load_mxfp4_block<stream>(bq4, qs, e);

    const int * q8 = (const int *) bq8_1->qs + iqs;

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        const int2 v = get_int_from_table_16(int(qs[l]), kvalues_mxfp4);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }

    const float d = ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(bq8_1->ds);
    return d * sumi;
}

#define VDR_NVFP4_Q8_1_MMVQ 4
#define VDR_NVFP4_Q8_1_MMQ  8

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_nvfp4_q8_1(
                                        const void * __restrict__ vbq,
                                        const block_q8_1 * __restrict__ bq8_1,
                                        const int32_t & kbx,
                                        const int32_t & iqs) {

    const block_nvfp4 * bq4 = (const block_nvfp4 *) vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; i++) {
        const int32_t iqs0 = iqs + 2*i;
        const int32_t iqs1 = iqs0 + 1;
        const int32_t is = iqs0 >> 1;
        const int2 v0 = get_int_from_table_16(get_int_b4<stream>(bq4->qs, iqs0), kvalues_mxfp4);
        const int2 v1 = get_int_from_table_16(get_int_b4<stream>(bq4->qs, iqs1), kvalues_mxfp4);
        const block_q8_1 * bq8 = bq8_1 + (is >> 1);
        const int32_t i8 = ((is & 1) << 2);

        int sumi = ggml_cuda_dp4a(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);

        const float d = ggml_cuda_ue4m3_to_fp32(ggml_cuda_ld_weight<stream>(&bq4->d[is])) * __low2float(bq8->ds);
        sum += d * float(sumi);
    }

    return sum;
}
#define VDR_Q2_K_Q8_1_MMVQ 1
#define VDR_Q2_K_Q8_1_MMQ  4

// contiguous v/x values
template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmvq(
    const int & v, const int * __restrict__ u, const uint8_t * __restrict__ scales,
    const half2 & dm2, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = ggml_cuda_ld_weight<stream>(&scales[2*i]);

        const int vi = (v >> (2*i)) & 0x03030303;

        sumf_d += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * (sc & 0xF)); // SIMD dot product

        // fill int with 4x m
        int m = sc >> 4;
        m |= m <<  8;
        m |= m << 16;
        sumf_m += d8[i] * ggml_cuda_dp4a(m, u[i], 0); // multiply constant q2_K part with sum of q8_1 values
    }

    const float2 dm2f = __half22float2(dm2);

    return dm2f.x*sumf_d - dm2f.y*sumf_m;
}

// contiguous v/x + u/y values
template <int ns8>
static __device__ __forceinline__ float vec_dot_q2_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const half2 * dm2, const float & d8, const half2 * s8) {

    float sumf    = 0.0f;
    float sumf_d8 = 0.0f;

#pragma unroll
    for (int i0 = 0; i0 < QR2_K*VDR_Q2_K_Q8_1_MMQ; i0 += QI8_1) {
        const float2 dm2f0 = __half22float2(dm2[i0/(QI8_1/2) + 0]);
        int sumi_d0 = 0;

        const float2 dm2f1 = __half22float2(dm2[i0/(QI8_1/2) + 1]);
        int sumi_d1 = 0;

#pragma unroll
        for (int i = i0; i < i0 + QI8_1/2; ++i) {
            sumi_d0 = ggml_cuda_dp4a(v[i], u[i], sumi_d0);
        }
        sumf_d8 += dm2f0.x * sumi_d0;

#pragma unroll
        for (int i = i0 + QI8_1/2; i < i0 + QI8_1; ++i) {
            sumi_d1 = ggml_cuda_dp4a(v[i], u[i], sumi_d1);
        }
        sumf_d8 += dm2f1.x * sumi_d1;

        if (i0/QI8_1 < ns8) {
            const float2 s8f = __half22float2(s8[i0/QI8_1]);
            sumf -= dm2f0.y*s8f.x;
            sumf -= dm2f1.y*s8f.y;
        } else {
            int sumi_m0 = 0;
#pragma unroll
            for (int i = i0; i < i0 + QI8_1/2; ++i) {
                sumi_m0 = ggml_cuda_dp4a(0x01010101, u[i], sumi_m0);
            }
            sumf_d8 -= dm2f0.y * sumi_m0;

            int sumi_m1 = 0;
#pragma unroll
            for (int i = i0 + QI8_1/2; i < i0 + QI8_1; ++i) {
                sumi_m1 = ggml_cuda_dp4a(0x01010101, u[i], sumi_m1);
            }
            sumf_d8 -= dm2f1.y * sumi_m1;
        }
    }

    return sumf + d8*sumf_d8;
}

#define VDR_Q3_K_Q8_1_MMVQ 1
#define VDR_Q3_K_Q8_1_MMQ  2

// contiguous v/x values
template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmvq(
    const int & vl, const int & vh, const int * __restrict__ u, const uint8_t * __restrict__ scales,
    const int & scale_offset, const float & d3, const float * __restrict__ d8) {

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2*i;

        const int isc_low = isc % (QK_K/32);
        const int sc_shift_low = 4 * (isc / (QK_K/32));
        const int sc_low  = (ggml_cuda_ld_weight<stream>(&scales[isc_low]) >> sc_shift_low) & 0xF;

        const int isc_high = isc % (QK_K/64);
        const int sc_shift_high = 2 * (isc / (QK_K/64));
        const int sc_high = ((ggml_cuda_ld_weight<stream>(&scales[(QK_K/32) + isc_high]) >> sc_shift_high) & 3) << 4;

        const int sc = (sc_low | sc_high) - 32;

        const int vil = (vl >> (2*i)) & 0x03030303;

        const int vih = ((vh >> i) << 2) & 0x04040404;

        const int vi = __vsubss4(vil, vih);

        sumf += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * sc); // SIMD dot product
    }

    return d3 * sumf;
}

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const int8_t * __restrict__ scales,
    const float & d3, const float & d8) {

    int sumi = 0;

#pragma unroll
    for (int i0 = 0; i0 < QR3_K*VDR_Q3_K_Q8_1_MMQ; i0 += QI8_1/2) {
        int sumi_sc = 0;

#pragma unroll
        for (int i = i0; i < i0 + QI8_1/2; ++i) {
            sumi_sc = ggml_cuda_dp4a(v[i], u[i], sumi_sc); // SIMD dot product
        }

        sumi += sumi_sc * scales[i0 / (QI8_1/2)];
    }

    return d3*d8 * sumi;
}

#define VDR_Q4_K_Q8_1_MMVQ 2
#define VDR_Q4_K_Q8_1_MMQ  8

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;

        const int dot1 = ggml_cuda_dp4a(v1i, u[2*i+1], ggml_cuda_dp4a(v0i, u[2*i+0], 0)); // SIMD dot product
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+1], ggml_cuda_dp4a(0x01010101, u[2*i+0], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);  // multiply constant part of q4_K with sum of q8_1 values
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const half2 * __restrict__ ds8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K*VDR_Q4_K_Q8_1_MMQ/QI8_1; ++i) {
        int sumi_d = 0;

#pragma unroll
        for (int j = 0; j < QI8_1; ++j) {
            sumi_d = ggml_cuda_dp4a((v[j] >> (4*i)) & 0x0F0F0F0F, u[i*QI8_1 + j], sumi_d); // SIMD dot product
        }

        const float2 ds8f = __half22float2(ds8[i]);

        sumf_d += ds8f.x * (sc[i] * sumi_d);
        sumf_m += ds8f.y *   m[i]; // sum of q8_1 block * q4_K min val
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

#define VDR_Q5_K_Q8_1_MMVQ 2
#define VDR_Q5_K_Q8_1_MMQ  8

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(
    const int * __restrict__ vl, const int * __restrict__ vh, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm5, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;

        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;

        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;

        const int dot1 = ggml_cuda_dp4a(v0i, u[2*i+0], ggml_cuda_dp4a(v1i, u[2*i+1], 0)); // SIMD dot product
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+0], ggml_cuda_dp4a(0x01010101, u[2*i+1], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);

    }

    const float2 dm5f = __half22float2(dm5);

    return dm5f.x*sumf_d - dm5f.y*sumf_m;
}

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const half2 * __restrict__ ds8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR5_K*VDR_Q5_K_Q8_1_MMQ/QI8_1; ++i) {
        int sumi_d = 0;

#pragma unroll
        for (int j = 0; j < QI8_1; ++j) {
            sumi_d = ggml_cuda_dp4a(v[i*QI8_1 + j], u[i*QI8_1 + j], sumi_d); // SIMD dot product
        }

        const float2 ds8f = __half22float2(ds8[i]);

        sumf_d += ds8f.x * (sc[i] * sumi_d);
        sumf_m += ds8f.y *   m[i]; // sum of q8_1 block * q4_K min val
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

#define VDR_Q6_K_Q8_1_MMVQ 1
#define VDR_Q6_K_Q8_1_MMQ  8

// contiguous v/x values
template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(
    const int & vl, const int & vh, const int * __restrict__ u, const int8_t * __restrict__ scales,
    const float & d, const float * __restrict__ d8) {

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = ggml_cuda_ld_weight<stream>(&scales[4*i]);

        const int vil = (vl >> (4*i)) & 0x0F0F0F0F;

        const int vih = ((vh >> (4*i)) << 4) & 0x30303030;

        const int vi = __vsubss4((vil | vih), 0x20202020); // vi = (vil | vih) - 32

        sumf += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * sc); // SIMD dot product
    }

    return d*sumf;
}

// contiguous v/x + u/y values
static __device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmq(
    const int * __restrict__ v, const int * __restrict__ u, const int8_t * __restrict__ sc,
    const float & d6, const float * __restrict__ d8) {

    float sumf_d = 0.0f;

    const int      sc_packed = get_int_b4(sc, 0);
    const int8_t * sc_reg    = (const int8_t *) &sc_packed;

#pragma unroll
    for (int i0 = 0; i0 < VDR_Q6_K_Q8_1_MMQ; i0 += 4) {
        int2 sumi_d = {0, 0}; // 2 q6_K scales per q8_1 scale

#pragma unroll
        for (int i = i0; i < i0 + 2; ++i) {
            sumi_d.x = ggml_cuda_dp4a(v[2*i+0], u[2*i+0], sumi_d.x); // SIMD dot product
            sumi_d.x = ggml_cuda_dp4a(v[2*i+1], u[2*i+1], sumi_d.x); // SIMD dot product

            sumi_d.y = ggml_cuda_dp4a(v[2*i+4], u[2*i+4], sumi_d.y); // SIMD dot product
            sumi_d.y = ggml_cuda_dp4a(v[2*i+5], u[2*i+5], sumi_d.y); // SIMD dot product
        }

        sumf_d += d8[i0/4] * (sc_reg[i0/2+0]*sumi_d.x + sc_reg[i0/2+1]*sumi_d.y);
    }

    return d6 * sumf_d;
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q1_0 * bq1_0 = (const block_q1_0 *) vbq + kbx;

    // Q1_0: 128 elements with ONE scale
    // Q8_1: 32 elements per block with individual scales
    // iqs selects which of the 4 chunks of 32 elements to process (0-3)

    const float d1 = ggml_cuda_ld_weight<stream>(&bq1_0->d);

    // Process only the chunk specified by iqs
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    // Load 32 bits (4 bytes) for this chunk from Q1_0
    const int offset = iqs * 4;
    const int v = ggml_cuda_ld_weight<stream>(&bq1_0->qs[offset + 0]) | (ggml_cuda_ld_weight<stream>(&bq1_0->qs[offset + 1]) << 8) |
                  (ggml_cuda_ld_weight<stream>(&bq1_0->qs[offset + 2]) << 16) | (ggml_cuda_ld_weight<stream>(&bq1_0->qs[offset + 3]) << 24);

    // Unpack 32 bits into 32 signed values (-1 or +1)
    int vi_bytes[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int shift = j * 4;
        const int bits4 = (v >> shift) & 0x0F;
        const int b0 = (bits4 & 0x01) ? 1 : -1;
        const int b1 = (bits4 & 0x02) ? 1 : -1;
        const int b2 = (bits4 & 0x04) ? 1 : -1;
        const int b3 = (bits4 & 0x08) ? 1 : -1;
        vi_bytes[j] = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24);
    }

    // Compute dot product for this 32-element chunk
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int u = get_int_b4(bq8_1_chunk->qs, j);
        sumi = ggml_cuda_dp4a(vi_bytes[j], u, sumi);
    }

    // Apply Q1_0's single scale and this chunk's Q8_1 scale
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d1 * d8 * sumi;
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q2_0 * bq2_0 = (const block_q2_0 *) vbq + kbx;

    // Q2_0 (group 64): 64 elements with ONE scale, 2 bits per element (4 elements per byte)
    // Q8_1: 32 elements per block with individual scales
    // iqs selects which of the 2 chunks of 32 elements to process (0-1)

    const float d2 = ggml_cuda_ld_weight<stream>(&bq2_0->d);

    // Process only the chunk specified by iqs
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    // Load 64 bits (8 bytes) for this chunk from Q2_0: bytes [8*iqs, 8*iqs+8)
    const int offset = iqs * 8;
    const int v0 = ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 0]) | (ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 1]) << 8) |
                   (ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 2]) << 16) | (ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 3]) << 24);
    const int v1 = ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 4]) | (ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 5]) << 8) |
                   (ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 6]) << 16) | (ggml_cuda_ld_weight<stream>(&bq2_0->qs[offset + 7]) << 24);

    // Unpack 32 2-bit codes into 8 int32s, each holding 4 signed int8 symbols in {-1,0,1,2}.
    // Stored code c in {0,1,2,3} -> symbol s = c - 1.
    int vi_bytes[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int shift = j * 8;
        const int codes = (v0 >> shift) & 0xFF;
        const int c0 = ((codes >> 0) & 0x3) - 1;
        const int c1 = ((codes >> 2) & 0x3) - 1;
        const int c2 = ((codes >> 4) & 0x3) - 1;
        const int c3 = ((codes >> 6) & 0x3) - 1;
        vi_bytes[j] = (c0 & 0xFF) | ((c1 & 0xFF) << 8) | ((c2 & 0xFF) << 16) | ((c3 & 0xFF) << 24);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int shift = j * 8;
        const int codes = (v1 >> shift) & 0xFF;
        const int c0 = ((codes >> 0) & 0x3) - 1;
        const int c1 = ((codes >> 2) & 0x3) - 1;
        const int c2 = ((codes >> 4) & 0x3) - 1;
        const int c3 = ((codes >> 6) & 0x3) - 1;
        vi_bytes[4 + j] = (c0 & 0xFF) | ((c1 & 0xFF) << 8) | ((c2 & 0xFF) << 16) | ((c3 & 0xFF) << 24);
    }

    // Compute dot product for this 32-element chunk
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int u = get_int_b4(bq8_1_chunk->qs, j);
        sumi = ggml_cuda_dp4a(vi_bytes[j], u, sumi);
    }

    // Apply Q2_0's single scale and this chunk's Q8_1 scale
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q4_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_0 * bq4_0 = (const block_q4_0 *) vbq + kbx;

    int v[VDR_Q4_0_Q8_1_MMVQ];
    int u[2*VDR_Q4_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        v[i]     = get_int_b2<stream>(bq4_0->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_0);
    }

    return vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMVQ>(v, u, ggml_cuda_ld_weight<stream>(&bq4_0->d), bq8_1->ds);
}


template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q4_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_1 * bq4_1 = (const block_q4_1 *) vbq + kbx;

    int v[VDR_Q4_1_Q8_1_MMVQ];
    int u[2*VDR_Q4_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        v[i]     = get_int_b4<stream>(bq4_1->qs, iqs + i);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
    }

    return vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v, u, ggml_cuda_ld_weight<stream>(&bq4_1->dm), bq8_1->ds);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q5_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q5_0 * bq5_0 = (const block_q5_0 *) vbq + kbx;

    int vl[VDR_Q5_0_Q8_1_MMVQ];
    int vh[VDR_Q5_0_Q8_1_MMVQ];
    int  u[2*VDR_Q5_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_b2<stream>(bq5_0->qs, iqs + i);
        vh[i]    = get_int_b2<stream>(bq5_0->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
    }

    return vec_dot_q5_0_q8_1_impl<VDR_Q5_0_Q8_1_MMVQ>(vl, vh, u, ggml_cuda_ld_weight<stream>(&bq5_0->d), bq8_1->ds);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q5_1_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q5_1 * bq5_1 = (const block_q5_1 *) vbq + kbx;

    int vl[VDR_Q5_1_Q8_1_MMVQ];
    int vh[VDR_Q5_1_Q8_1_MMVQ];
    int  u[2*VDR_Q5_1_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_b4<stream>(bq5_1->qs, iqs + i);
        vh[i]    = get_int_b4<stream>(bq5_1->qh, 0) >> (4 * (iqs + i));
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
    }

    return vec_dot_q5_1_q8_1_impl<VDR_Q5_1_Q8_1_MMVQ>(vl, vh, u, ggml_cuda_ld_weight<stream>(&bq5_1->dm), bq8_1->ds);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q8_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;

    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2<stream>(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }

    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, ggml_cuda_ld_weight<stream>(&bq8_0->d), __low2half(bq8_1->ds));
}


template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q2_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q2_K * bq2_K = (const block_q2_K *) vbq + kbx;

    const int bq8_offset = QR2_K * (iqs / QI8_1);
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);

    const uint8_t * scales = bq2_K->scales + scale_offset;

    const int v = get_int_b4<stream>(bq2_K->qs, iqs);
    int    u[QR2_K];
    float d8[QR2_K];

#pragma unroll
    for (int i = 0; i < QR2_K; ++ i) {
        u[i]  = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q2_K_q8_1_impl_mmvq<stream>(v, u, scales, ggml_cuda_ld_weight<stream>(&bq2_K->dm), d8);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q3_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q3_K * bq3_K = (const block_q3_K *) vbq + kbx;

    const int bq8_offset = QR3_K * (iqs / (QI3_K/2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);

    const float d = ggml_cuda_ld_weight<stream>(&bq3_K->d);

    const int vl = get_int_b2<stream>(bq3_K->qs, iqs);

    // invert the mask with ~ so that a 0/1 results in 4/0 being subtracted
    const int vh = ~get_int_b2<stream>(bq3_K->hmask, iqs % (QI3_K/2)) >> bq8_offset;

    int    u[QR3_K];
    float d8[QR3_K];

#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        u[i]  = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }

    return vec_dot_q3_K_q8_1_impl_mmvq<stream>(vl, vh, u, bq3_K->scales, scale_offset, d, d8);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q4_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    int    v[2];
    int    u[2*QR4_K];
    float d8[QR4_K];

    // iqs is in 0,2..30. bq8_offset = iqs/4 -> bq8_offset = 0, 2, 4, 6
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));

    // iqs = 0....3 -> bq8_offset = 0, want q4_offset = 0, 4, 8, 12
    // iqs = 4....7 -> bq8_offset = 2, want q4_offset = 32, 36, 40, 44
    // iqs = 8...11 -> bq8_offset = 4, want q4_offset = 64, 68, 72, 76
    // iqs = 12..15 -> bq8_offset = 6, want q4_offset = 96, 100, 104, 108

    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = ggml_cuda_ld_weight<stream>(&q4[0]);
    v[1] = ggml_cuda_ld_weight<stream>(&q4[4]);

    const uint16_t * scales = (const uint16_t *)bq4_K->scales;
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = ggml_cuda_ld_weight<stream>(&scales[j+0]) & 0x3f3f;
        aux[1] = ggml_cuda_ld_weight<stream>(&scales[j+2]) & 0x3f3f;
    } else {
        aux[0] = ((ggml_cuda_ld_weight<stream>(&scales[j+2]) >> 0) & 0x0f0f) | ((ggml_cuda_ld_weight<stream>(&scales[j-2]) & 0xc0c0) >> 2);
        aux[1] = ((ggml_cuda_ld_weight<stream>(&scales[j+2]) >> 4) & 0x0f0f) | ((ggml_cuda_ld_weight<stream>(&scales[j-0]) & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, ggml_cuda_ld_weight<stream>(&bq4_K->dm), d8);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q5_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;

    int   vl[2];
    int   vh[2];
    int    u[2*QR5_K];
    float d8[QR5_K];

    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));

    vl[0] = ggml_cuda_ld_weight<stream>(&ql[0]);
    vl[1] = ggml_cuda_ld_weight<stream>(&ql[4]);

    vh[0] = ggml_cuda_ld_weight<stream>(&qh[0]) >> bq8_offset;
    vh[1] = ggml_cuda_ld_weight<stream>(&qh[4]) >> bq8_offset;

    const uint16_t * scales = (const uint16_t *)bq5_K->scales;
    uint16_t aux[2];
    const int j = bq8_offset/2;
    if (j < 2) {
        aux[0] = ggml_cuda_ld_weight<stream>(&scales[j+0]) & 0x3f3f;
        aux[1] = ggml_cuda_ld_weight<stream>(&scales[j+2]) & 0x3f3f;
    } else {
        aux[0] = ((ggml_cuda_ld_weight<stream>(&scales[j+2]) >> 0) & 0x0f0f) | ((ggml_cuda_ld_weight<stream>(&scales[j-2]) & 0xc0c0) >> 2);
        aux[1] = ((ggml_cuda_ld_weight<stream>(&scales[j+2]) >> 4) & 0x0f0f) | ((ggml_cuda_ld_weight<stream>(&scales[j-0]) & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, ggml_cuda_ld_weight<stream>(&bq5_K->dm), d8);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_q6_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;

    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));

    const int vl = get_int_b2<stream>(bq6_K->ql, iqs);
    const int vh = get_int_b2<stream>(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;

    const int8_t * scales = bq6_K->scales + scale_offset;

    int    u[QR6_K];
    float d8[QR6_K];

#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i]  = get_int_b4(bq8_1[bq8_offset + 2*i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2*i].ds);
    }

    return vec_dot_q6_K_q8_1_impl_mmvq<stream>(vl, vh, u, scales, ggml_cuda_ld_weight<stream>(&bq6_K->d), d8);
}

#define VDR_IQ2_XXS_Q8_1_MMVQ 2
#define VDR_IQ2_XXS_Q8_1_MMQ  2

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;

    const int q2 = get_int_b2<stream>(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2<stream>(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[k0/2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
    sumi = sumi * ls / 8;           // (sumi * scale + sumi / 2) / 4
    const float d = __half2float(ggml_cuda_ld_weight<stream>(&bq2->d)) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ2_XS_Q8_1_MMVQ 2
#define VDR_IQ2_XS_Q8_1_MMQ  2

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;

    const int2 q2_packed = make_int2(get_int_b2<stream>(bq2->qs, iqs + 0), get_int_b2<stream>(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const uint8_t sc_byte = ggml_cuda_ld_weight<stream>(&bq2->scales[iqs/2]);
    const int ls0 = sc_byte & 0x0F;
    const int ls1 = sc_byte >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l0/2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0/2] >> 9);

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(ggml_cuda_ld_weight<stream>(&bq2->d)) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ2_S_Q8_1_MMVQ 2
#define VDR_IQ2_S_Q8_1_MMQ  2

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;

    const int       qs_packed = get_int_b2<stream>(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = ggml_cuda_ld_weight<stream>(&bq2->qh[iqs/2]);

    const int       signs_packed_32 = get_int_b2<stream>(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    const uint8_t sc_byte = ggml_cuda_ld_weight<stream>(&bq2->scales[iqs/2]);
    const int ls0 = sc_byte & 0x0F;
    const int ls1 = sc_byte >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int * grid_pos = (const int *)(iq2s_grid + (qs[l0/2] | ((qh << (8-l0)) & 0x300)));

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;

    const float d = __half2float(ggml_cuda_ld_weight<stream>(&bq2->d)) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ3_XXS_Q8_1_MMVQ 2
#define VDR_IQ3_XXS_Q8_1_MMQ  2

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;

    const int2 q3_packed = make_int2(get_int_b2<stream>(bq3->qs, iqs), get_int_b2<stream>(bq3->qs, iqs+1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2<stream>(bq3->qs, QK_K/16 + iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    const float d = __half2float(ggml_cuda_ld_weight<stream>(&bq3->d)) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ3_S_Q8_1_MMVQ 2
#define VDR_IQ3_S_Q8_1_MMQ  2

// TODO: don't use lookup table for signs
template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

    const int2      qs_packed = make_int2(get_int_b2<stream>(bq3->qs, iqs + 0), get_int_b2<stream>(bq3->qs, iqs + 1));
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = ggml_cuda_ld_weight<stream>(&bq3->qh[iqs/2]);

    const int       signs_packed_32 = get_int_b2<stream>(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(
            iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    sumi *= 1 + 2*((ggml_cuda_ld_weight<stream>(&bq3->scales[iqs/4]) >> ((iqs << 1) & 0x04)) & 0x0F);

    const float d = __half2float(ggml_cuda_ld_weight<stream>(&bq3->d)) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ1_S_Q8_1_MMVQ 1
#define VDR_IQ1_S_Q8_1_MMQ  1

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx;

    const int       qs_packed = get_int_b2<stream>(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = ggml_cuda_ld_weight<stream>(&bq1->qh[iqs]);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const float  d1q   = __half2float(ggml_cuda_ld_weight<stream>(&bq1->d)) * (((qh >> 11) & 0x0E) + 1);
    const float  delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    const float2 ds    = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x*sumi + ds.y*delta);
}

#define VDR_IQ1_M_Q8_1_MMVQ 1
#define VDR_IQ1_M_Q8_1_MMQ  1

// Exact int8 SWAR unpack for IQ1_M: each 4-bit nibble g in iq1s_grid_gpu is in {0, 1, 2},
// so 8*(g - 1 +/- 1/8) is in {-9, -7, -1, +1, +7, +9} with scale factor 0.125f absorbed into d.
// Adding bias in {0x77, 0x79} keeps every byte in [0x77, 0x89] (zero cross-byte carry),
// and XOR 0x80 converts the biased unsigned byte back to signed two's-complement int8.
static __device__ __forceinline__ int2 unpack_iq1_m_grid(const uint32_t grid, const int qhl) {
    static_assert(IQ1M_DELTA == 0.125f, "IQ1_M int8 SWAR unpack requires IQ1M_DELTA == 0.125f");
    const uint32_t bias = (qhl & 0x08) ? 0x77777777u : 0x79797979u;
    const int q0 = int((((grid << 3) & 0x18181818u) + bias) ^ 0x80808080u);
    const int q1 = int((((grid >> 1) & 0x18181818u) + bias) ^ 0x80808080u);
    return make_int2(q0, q1);
}

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx;

    const uint32_t qs_packed = uint32_t(get_int_b4<stream>(bq1->qs, iqs));
    const uint32_t qh16      = uint32_t(ggml_cuda_ld_weight<stream>(&((const uint16_t *) bq1->qh)[iqs]));

    int sumi[2] = {0, 0};
#if defined(GGML_USE_HIP)
    // On AMD GPUs, v_dot4_i32_iu8 executes at full VALU rate and the compiler CSEs
    // dp4a(0x01010101, u) across rows in multi-row kernels, so direct nibble extraction
    // uses fewer VALU instructions than single-column SWAR bias+xor unpacking.
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int      qhl   = int((qh16 >> (4 * l)) & 0x0Fu);
        const uint32_t qs_l  = (qs_packed >> (8 * l)) & 0xFFu;
        const uint32_t grid  = iq1s_grid_gpu[qs_l | ((qhl & 0x07) << 8)];
        const int      grid1 = int(grid & 0x0F0F0F0Fu);
        const int      grid2 = int((grid >> 4) & 0x0F0F0F0Fu);

        const int u0 = get_int_b4(bq8_1[iqs].qs, 2 * l + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, 2 * l + 1);

        sumi[l >> 1] = ggml_cuda_dp4a(grid1, u0, sumi[l >> 1]);
        sumi[l >> 1] = ggml_cuda_dp4a(grid2, u1, sumi[l >> 1]);

        const int   sum_u = ggml_cuda_dp4a(0x01010101, u0, ggml_cuda_dp4a(0x01010101, u1, 0));
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        sumf[l >> 1] += delta * float(sum_u);
    }
#else
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int      qhl  = int((qh16 >> (4 * l)) & 0x0Fu);
        const uint32_t qs_l = (qs_packed >> (8 * l)) & 0xFFu;
        const uint32_t grid = iq1s_grid_gpu[qs_l | ((qhl & 0x07) << 8)];
        const int2     q    = unpack_iq1_m_grid(grid, qhl);

        const int u0 = get_int_b4(bq8_1[iqs].qs, 2 * l + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, 2 * l + 1);

        sumi[l >> 1] = ggml_cuda_dp4a(q.x, u0, sumi[l >> 1]);
        sumi[l >> 1] = ggml_cuda_dp4a(q.y, u1, sumi[l >> 1]);
    }
#endif // defined(GGML_USE_HIP)

    const uint32_t * sc32 = (const uint32_t *) bq1->scales;
    const uint32_t   sc01 = ggml_cuda_ld_weight<stream>(&sc32[0]);
    const uint32_t   sc23 = ggml_cuda_ld_weight<stream>(&sc32[1]);

    iq1m_scale_t scale;
    scale.u16 = uint16_t(((sc01 >> 12) & 0x000Fu) | ((sc01 >> 24) & 0x00F0u) |
                         ((sc23 >>  4) & 0x0F00u) | ((sc23 >> 16) & 0xF000u));
    const uint32_t sc_pair = (iqs & 4) ? sc23 : sc01;
    const uint32_t tmp     = sc_pair >> (8 * (iqs & 2) + 6 * (iqs & 1));
    const int      sc0     = int(((tmp << 1) & 0x0Eu) | 1u);
    const int      sc1     = int(((tmp >> 2) & 0x0Eu) | 1u);

#if defined(GGML_USE_HIP)
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    return d * ((float(sumi[0]) + sumf[0]) * float(sc0) + (float(sumi[1]) + sumf[1]) * float(sc1));
#else
    const float d = (0.125f * __half2float(scale.f16)) * __low2float(bq8_1[iqs].ds);
    return d * (float(sumi[0]) * float(sc0) + float(sumi[1]) * float(sc1));
#endif // defined(GGML_USE_HIP)
}

#define VDR_IQ4_NL_Q8_1_MMVQ 2
#define VDR_IQ4_NL_Q8_1_MMQ  4

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq4_nl * bq4 = (const block_iq4_nl *) vbq + kbx;

    const int * q8 = (const int *) bq8_1->qs + iqs;

    int sumi = 0;
#pragma unroll
    for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
        const int aux_q4 = get_int_b2<stream>(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }

    const float d = __half2float(ggml_cuda_ld_weight<stream>(&bq4->d)) * __low2float(bq8_1->ds);
    return d * sumi;
}

#define VDR_IQ4_XS_Q8_1_MMVQ 4
#define VDR_IQ4_XS_Q8_1_MMQ  4

template <bool stream = false>
static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4<stream>(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);

        const int u0 = get_int_b4(bq8_1[iqs/4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs/4].qs, j + 4);

        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }

    const int ls = ((ggml_cuda_ld_weight<stream>(&bq4->scales_l[iqs/8]) >> (iqs & 0x04)) & 0x0F) | (((ggml_cuda_ld_weight<stream>(&bq4->scales_h) >> (iqs/2)) & 0x03) << 4);
    sumi *= ls - 32;

    const float d = __half2float(ggml_cuda_ld_weight<stream>(&bq4->d)) * __low2float(bq8_1[iqs/4].ds);
    return d * sumi;
}

// Branchless 6-bit scale/min unpacking for Q4_K and Q5_K blocks.
// j_sc is bq8_offset / 2 in {0, 1, 2, 3}; returns packed bytes [sc0, sc1, m0, m1].
template <bool stream = false>
static __device__ __forceinline__ uint32_t load_q45_k_scales_packed(const uint16_t * scales, const int j_sc) {
    const int hi = j_sc >> 1;
    const uint16_t s0 = ggml_cuda_ld_weight<stream>(&scales[j_sc - 2*hi]);
    const uint16_t s1 = ggml_cuda_ld_weight<stream>(&scales[j_sc]);
    const uint16_t s2 = ggml_cuda_ld_weight<stream>(&scales[j_sc + 2]);
    const uint16_t a0 = hi ? (((s2 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) : (s0 & 0x3f3f);
    const uint16_t a1 = hi ? (((s2 >> 4) & 0x0f0f) | ((s1 & 0xc0c0) >> 2)) : (s2 & 0x3f3f);
    return uint32_t(a0) | (uint32_t(a1) << 16);
}

// Multi-column hoisted MMVQ dot products (ncols_dst > 1) for Q4_K and Q5_K:
// Load and unpack each weight block and its 6-bit scales once per row before
// accumulating across all ncols_dst activation columns. In the per-column helpers,
// the j < 2 branch and local aux[] array prevent nvcc from CSE-hoisting weight
// loads across columns; hoisting removes redundant loads/unpacking, reduces
// register pressure, and enables streaming weight loads (__ldcs on Ampere+)
// without DRAM refetches.

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_q4_K_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));
    const int q8_off     = (iqs/2) % 4;
    const int * q4       = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * q8_off);

    const int v0 = ggml_cuda_ld_weight<stream>(&q4[0]);
    const int v1 = ggml_cuda_ld_weight<stream>(&q4[4]);
    int v0_u[QR4_K];
    int v1_u[QR4_K];
#pragma unroll
    for (int r = 0; r < QR4_K; ++r) {
        v0_u[r] = (v0 >> (4*r)) & 0x0F0F0F0F;
        v1_u[r] = (v1 >> (4*r)) & 0x0F0F0F0F;
    }

    const uint32_t sc_packed = load_q45_k_scales_packed<stream>((const uint16_t *) bq4_K->scales, bq8_offset / 2);
    const uint8_t sc[QR4_K] = { uint8_t(sc_packed >>  0), uint8_t(sc_packed >>  8) };
    const uint8_t m[QR4_K]  = { uint8_t(sc_packed >> 16), uint8_t(sc_packed >> 24) };
    const float2 dm4f       = __half22float2(ggml_cuda_ld_weight<stream>(&bq4_K->dm));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + bq8_offset;

        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int r = 0; r < QR4_K; ++r) {
            const float d8 = __low2float(bq8_1[r].ds);
            const int * q8 = (const int *) bq8_1[r].qs + q8_off;
            const int u0   = q8[0];
            const int u1   = q8[4];

            const int dot1 = ggml_cuda_dp4a(v1_u[r], u1, ggml_cuda_dp4a(v0_u[r], u0, 0));
            const int dot2 = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, 0));

            sumf_d += d8 * (dot1 * sc[r]);
            sumf_m += d8 * (dot2 * m[r]);
        }

        acc[j] += dm4f.x*sumf_d - dm4f.y*sumf_m;
    }
}

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_q5_K_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_q5_K * bq5_K = (const block_q5_K *) vbq + kbx;

    const int bq8_offset = QR5_K * ((iqs/2) / (QI8_1/2));
    const int q8_off     = (iqs/2) % 4;
    const int * ql       = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * q8_off);
    const int * qh       = (const int *)(bq5_K->qh + 4 * q8_off);

    const int vl0 = ggml_cuda_ld_weight<stream>(&ql[0]);
    const int vl1 = ggml_cuda_ld_weight<stream>(&ql[4]);
    const int vh0 = ggml_cuda_ld_weight<stream>(&qh[0]) >> bq8_offset;
    const int vh1 = ggml_cuda_ld_weight<stream>(&qh[4]) >> bq8_offset;

    int v0_u[QR5_K];
    int v1_u[QR5_K];
#pragma unroll
    for (int r = 0; r < QR5_K; ++r) {
        v0_u[r] = ((vl0 >> (4*r)) & 0x0F0F0F0F) | (((vh0 >> r) << 4) & 0x10101010);
        v1_u[r] = ((vl1 >> (4*r)) & 0x0F0F0F0F) | (((vh1 >> r) << 4) & 0x10101010);
    }

    const uint32_t sc_packed = load_q45_k_scales_packed<stream>((const uint16_t *) bq5_K->scales, bq8_offset / 2);
    const uint8_t sc[QR5_K] = { uint8_t(sc_packed >>  0), uint8_t(sc_packed >>  8) };
    const uint8_t m[QR5_K]  = { uint8_t(sc_packed >> 16), uint8_t(sc_packed >> 24) };
    const float2 dm5f       = __half22float2(ggml_cuda_ld_weight<stream>(&bq5_K->dm));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + bq8_offset;

        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int r = 0; r < QR5_K; ++r) {
            const float d8 = __low2float(bq8_1[r].ds);
            const int * q8 = (const int *) bq8_1[r].qs + q8_off;
            const int u0   = q8[0];
            const int u1   = q8[4];

            const int dot1 = ggml_cuda_dp4a(v0_u[r], u0, ggml_cuda_dp4a(v1_u[r], u1, 0));
            const int dot2 = ggml_cuda_dp4a(0x01010101, u0, ggml_cuda_dp4a(0x01010101, u1, 0));

            sumf_d += d8 * (dot1 * sc[r]);
            sumf_m += d8 * (dot2 * m[r]);
        }

        acc[j] += dm5f.x*sumf_d - dm5f.y*sumf_m;
    }
}

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_q6_K_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;

    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/4);
    const int scale_offset = (QI6_K/4) * (iqs / (QI6_K/2)) + (iqs % (QI6_K/2)) / (QI6_K/8);
    const int vh_shift     = 2 * ((iqs % (QI6_K/2)) / (QI6_K/4));
    const int q8_off       = iqs % QI8_1;

    const int vl = get_int_b2<stream>(bq6_K->ql, iqs);
    const int vh = get_int_b2<stream>(bq6_K->qh, (QI6_K/4) * (iqs / (QI6_K/2)) + iqs % (QI6_K/4)) >> vh_shift;

    const int8_t * scales = bq6_K->scales + scale_offset;
    const float    d      = __half2float(ggml_cuda_ld_weight<false>(&bq6_K->d));

    int vi[QR6_K];
    int sc[QR6_K];
#pragma unroll
    for (int r = 0; r < QR6_K; ++r) {
        sc[r] = ggml_cuda_ld_weight<stream>(&scales[4*r]);
        const int vil = (vl >> (4*r)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4*r)) << 4) & 0x30303030;
        vi[r] = __vsubss4((vil | vih), 0x20202020);
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + bq8_offset;
        float sumf = 0.0f;
#pragma unroll
        for (int r = 0; r < QR6_K; ++r) {
            const int   u  = get_int_b4(bq8_1[2*r].qs, q8_off);
            const float d8 = __low2float(bq8_1[2*r].ds);
            sumf += d8 * (ggml_cuda_dp4a(vi[r], u, 0) * sc[r]);
        }
        acc[j] += d * sumf;
    }
}

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_q8_0_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;

    // Stream qs payloads (evict-first __ldcs on Ampere+ CUDA) while keeping the warp-shared
    // 2-byte block scale d cached so the 4 threads sharing each block hit L1 broadcast.
    const int   v0   = get_int_b2<stream>(bq8_0->qs, iqs + 0);
    const int   v1   = get_int_b2<stream>(bq8_0->qs, iqs + 1);
    const float d8_0 = __half2float(ggml_cuda_ld_weight<false>(&bq8_0->d));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
        const int u0   = get_int_b4(bq8_1->qs, iqs + 0);
        const int u1   = get_int_b4(bq8_1->qs, iqs + 1);
        const int sumi = ggml_cuda_dp4a(v1, u1, ggml_cuda_dp4a(v0, u0, 0));
        acc[j] += (d8_0 * __low2float(bq8_1->ds)) * float(sumi);
    }
}

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_mxfp4_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;

    uint32_t qs[4];
    uint8_t  e;
    load_mxfp4_block<stream>(bq4, qs, e);

    int2 v[VDR_MXFP4_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        v[l] = get_int_from_table_16(int(qs[l]), kvalues_mxfp4);
    }
    const float dw = ggml_cuda_e8m0_to_fp32(e) * 0.5f;

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby];
        const int * q8 = (const int *) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
            sumi = ggml_cuda_dp4a(v[l].x, q8[l + 0], sumi);
            sumi = ggml_cuda_dp4a(v[l].y, q8[l + 4], sumi);
        }
        acc[j] += (dw * __low2float(bq8_1->ds)) * float(sumi);
    }
}

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_iq4_xs_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;
    const int bq8_sub = iqs / 4;

    const int aux_q4[4] = {
        get_int_b4<stream>(bq4->qs, iqs + 0),
        get_int_b4<stream>(bq4->qs, iqs + 1),
        get_int_b4<stream>(bq4->qs, iqs + 2),
        get_int_b4<stream>(bq4->qs, iqs + 3),
    };

    // Keep only one unpacked int2 live at a time to stay below register occupancy cliffs.
    int sumi[ncols_dst] = {0};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int2 v = get_int_from_table_16(aux_q4[l], kvalues_iq4nl);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + bq8_sub;
            sumi[j] = ggml_cuda_dp4a(v.x, get_int_b4(bq8_1->qs, l + 0), sumi[j]);
            sumi[j] = ggml_cuda_dp4a(v.y, get_int_b4(bq8_1->qs, l + 4), sumi[j]);
        }
    }

    const int   ls     = ((ggml_cuda_ld_weight<stream>(&bq4->scales_l[iqs/8]) >> (iqs & 0x04)) & 0x0F)
                       | (((ggml_cuda_ld_weight<stream>(&bq4->scales_h) >> (iqs/2)) & 0x03) << 4);
    const int   ls_m32 = ls - 32;
    const float d      = __half2float(ggml_cuda_ld_weight<stream>(&bq4->d));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + bq8_sub;
        acc[j] += (d * __low2float(bq8_1->ds)) * float(sumi[j] * ls_m32);
    }
}

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_iq2_xxs_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;
    const int bq8_sub = iqs / 2;

    const uint32_t q2    = uint32_t(get_int_b2<stream>(bq2->qs, iqs));
    const uint32_t aux32 = uint32_t(get_int_b2<stream>(bq2->qs, iqs + 1));

    int sumi[ncols_dst] = {0};
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint32_t idx   = (q2 >> (4 * k0)) & 0xFFu;
        const uint2 grid_pos = ((const uint2 *) iq2xxs_grid)[idx];
        const uint32_t signs = unpack_ksigns(uint8_t(aux32 >> (7 * k0 / 2)));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + bq8_sub;
            const int u0 = get_int_b4(bq8_1->qs, k0 + 0);
            const int u1 = get_int_b4(bq8_1->qs, k0 + 1);
            sumi[j] = ggml_cuda_dp4a(grid0, u0, sumi[j]);
            sumi[j] = ggml_cuda_dp4a(grid1, u1, sumi[j]);
        }
    }

    const float d  = __half2float(ggml_cuda_ld_weight<false>(&bq2->d));
    const int   ls = int(aux32 >> 27) | 1; // (scale * 2 + 1)

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + bq8_sub;
        const int s = (sumi[j] * ls) / 8;
        acc[j] += (d * __low2float(bq8_1->ds)) * float(s);
    }
}

template <int ncols_dst, bool stream = false>
static __device__ __forceinline__ void vec_dot_iq1_m_q8_1_ncols(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
    const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx;

    const uint32_t qs_packed = uint32_t(get_int_b4<stream>(bq1->qs, iqs));
    const uint32_t qh16      = uint32_t(ggml_cuda_ld_weight<stream>(&((const uint16_t *) bq1->qh)[iqs]));

    int sumi0[ncols_dst] = {0};
    int sumi1[ncols_dst] = {0};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int      qhl  = int((qh16 >> (4 * l)) & 0x0Fu);
        const uint32_t qs_l = (qs_packed >> (8 * l)) & 0xFFu;
        const uint32_t grid = iq1s_grid_gpu[qs_l | ((qhl & 0x07) << 8)];
        const int2     q    = unpack_iq1_m_grid(grid, qhl);

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + iqs;
            const int u0 = get_int_b4(bq8_1->qs, 2 * l + 0);
            const int u1 = get_int_b4(bq8_1->qs, 2 * l + 1);
            if (l < 2) {
                sumi0[j] = ggml_cuda_dp4a(q.x, u0, sumi0[j]);
                sumi0[j] = ggml_cuda_dp4a(q.y, u1, sumi0[j]);
            } else {
                sumi1[j] = ggml_cuda_dp4a(q.x, u0, sumi1[j]);
                sumi1[j] = ggml_cuda_dp4a(q.y, u1, sumi1[j]);
            }
        }
    }

    const uint32_t * sc32 = (const uint32_t *) bq1->scales;
    const uint32_t   sc01 = ggml_cuda_ld_weight<stream>(&sc32[0]);
    const uint32_t   sc23 = ggml_cuda_ld_weight<stream>(&sc32[1]);

    iq1m_scale_t scale;
    scale.u16 = uint16_t(((sc01 >> 12) & 0x000Fu) | ((sc01 >> 24) & 0x00F0u) |
                         ((sc23 >>  4) & 0x0F00u) | ((sc23 >> 16) & 0xF000u));
    const float d = 0.125f * __half2float(scale.f16);

    const uint32_t sc_pair = (iqs & 4) ? sc23 : sc01;
    const uint32_t tmp     = sc_pair >> (8 * (iqs & 2) + 6 * (iqs & 1));
    const int      sc0     = int(((tmp << 1) & 0x0Eu) | 1u);
    const int      sc1     = int(((tmp >> 2) & 0x0Eu) | 1u);

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = &y[j*stride_col_y + kby] + iqs;
        acc[j] += (d * __low2float(bq8_1->ds)) * (float(sumi0[j]) * float(sc0) + float(sumi1[j]) * float(sc1));
    }
}
