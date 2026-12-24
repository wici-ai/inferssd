#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"

#include "../../quants.h"
#include "../../ggml-cpu-impl.h"

#include <math.h>
#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

#if defined(__ARM_NEON)
#define B1(c,s,n)  0x ## n ## c ,  0x ## n ## s
#define B2(c,s,n) B1(c,s,n ## c), B1(c,s,n ## s)
#define B3(c,s,n) B2(c,s,n ## c), B2(c,s,n ## s)
#define B4(c,s,n) B3(c,s,n ## c), B3(c,s,n ## s)
#define B5(c,s,n) B4(c,s,n ## c), B4(c,s,n ## s)
#define B6(c,s,n) B5(c,s,n ## c), B5(c,s,n ## s)
#define B7(c,s,n) B6(c,s,n ## c), B6(c,s,n ## s)
#define B8(c,s  ) B7(c,s,     c), B7(c,s,     s)

// precomputed tables for expanding 8bits to 8 bytes:
static const uint64_t table_b2b_0[1 << 8] = { B8(00, 10) }; // ( b) << 4
static const uint64_t table_b2b_1[1 << 8] = { B8(10, 00) }; // (!b) << 4
#endif

void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON)
    for (int i = 0; i < nb; i++) {
        float32x4_t srcv [8];
        float32x4_t asrcv[8];
        float32x4_t amaxv[8];

        for (int j = 0; j < 8; j++) srcv[j]  = vld1q_f32(x + i*32 + 4*j);
        for (int j = 0; j < 8; j++) asrcv[j] = vabsq_f32(srcv[j]);

        for (int j = 0; j < 4; j++) amaxv[2*j] = vmaxq_f32(asrcv[2*j], asrcv[2*j+1]);
        for (int j = 0; j < 2; j++) amaxv[4*j] = vmaxq_f32(amaxv[4*j], amaxv[4*j+2]);
        for (int j = 0; j < 1; j++) amaxv[8*j] = vmaxq_f32(amaxv[8*j], amaxv[8*j+4]);

        const float amax = vmaxvq_f32(amaxv[0]);

        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_CPU_FP32_TO_FP16(d);

        int32x4_t vi[8];
        for (int j = 0; j < 8; j++) {
            vi[j] = vcvtnq_s32_f32(vmulq_n_f32(srcv[j], id));
        }

        const int16x8_t v01 = vcombine_s16(vqmovn_s32(vi[0]), vqmovn_s32(vi[1]));
        const int16x8_t v23 = vcombine_s16(vqmovn_s32(vi[2]), vqmovn_s32(vi[3]));
        const int16x8_t v45 = vcombine_s16(vqmovn_s32(vi[4]), vqmovn_s32(vi[5]));
        const int16x8_t v67 = vcombine_s16(vqmovn_s32(vi[6]), vqmovn_s32(vi[7]));

        vst1q_s8(y[i].qs +  0, vcombine_s8(vqmovn_s16(v01), vqmovn_s16(v23)));
        vst1q_s8(y[i].qs + 16, vcombine_s8(vqmovn_s16(v45), vqmovn_s16(v67)));
    }
#else
    GGML_UNUSED(nb);
    // scalar
    quantize_row_q8_0_ref(x, y, k);
#endif
}

void quantize_row_q8_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK8_1 == 0);
    const int nb = k / QK8_1;

    block_q8_1 * GGML_RESTRICT y = vy;
#if defined(__ARM_NEON)
    for (int i = 0; i < nb; i++) {
        float32x4_t srcv [8];
        float32x4_t asrcv[8];
        float32x4_t amaxv[8];

        for (int j = 0; j < 8; j++) srcv[j]  = vld1q_f32(x + i*32 + 4*j);
        for (int j = 0; j < 8; j++) asrcv[j] = vabsq_f32(srcv[j]);

        for (int j = 0; j < 4; j++) amaxv[2*j] = vmaxq_f32(asrcv[2*j], asrcv[2*j+1]);
        for (int j = 0; j < 2; j++) amaxv[4*j] = vmaxq_f32(amaxv[4*j], amaxv[4*j+2]);
        for (int j = 0; j < 1; j++) amaxv[8*j] = vmaxq_f32(amaxv[8*j], amaxv[8*j+4]);

        const float amax = vmaxvq_f32(amaxv[0]);

        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;

        y[i].d = GGML_CPU_FP32_TO_FP16(d);

        int32x4_t accv = vdupq_n_s32(0);

        for (int j = 0; j < 8; j++) {
            const float32x4_t v  = vmulq_n_f32(srcv[j], id);
            const int32x4_t   vi = vcvtnq_s32_f32(v);

            y[i].qs[4*j + 0] = vgetq_lane_s32(vi, 0);
            y[i].qs[4*j + 1] = vgetq_lane_s32(vi, 1);
            y[i].qs[4*j + 2] = vgetq_lane_s32(vi, 2);
            y[i].qs[4*j + 3] = vgetq_lane_s32(vi, 3);

            accv = vaddq_s32(accv, vi);
        }

        y[i].s = GGML_CPU_FP32_TO_FP16(d * vaddvq_s32(accv));
    }
#else
    GGML_UNUSED(nb);
    // scalar
    quantize_row_q8_1_ref(x, y, k);
#endif
}

void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;

    block_q8_K * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    for (int64_t i = 0; i < nb; ++i) {
        float32x4_t vmin0 = vld1q_f32(x +  0);
        float32x4_t vmin1 = vld1q_f32(x +  4);
        float32x4_t vmin2 = vld1q_f32(x +  8);
        float32x4_t vmin3 = vld1q_f32(x + 12);
        float32x4_t vmax0 = vmin0;
        float32x4_t vmax1 = vmin1;
        float32x4_t vmax2 = vmin2;
        float32x4_t vmax3 = vmin3;

        for (int j = 16; j < QK_K; j += 16) {
            const float32x4_t v0 = vld1q_f32(x + j +  0);
            const float32x4_t v1 = vld1q_f32(x + j +  4);
            const float32x4_t v2 = vld1q_f32(x + j +  8);
            const float32x4_t v3 = vld1q_f32(x + j + 12);
            vmin0 = vminq_f32(vmin0, v0);
            vmin1 = vminq_f32(vmin1, v1);
            vmin2 = vminq_f32(vmin2, v2);
            vmin3 = vminq_f32(vmin3, v3);
            vmax0 = vmaxq_f32(vmax0, v0);
            vmax1 = vmaxq_f32(vmax1, v1);
            vmax2 = vmaxq_f32(vmax2, v2);
            vmax3 = vmaxq_f32(vmax3, v3);
        }

        const float min_v = vminvq_f32(vminq_f32(vminq_f32(vmin0, vmin1), vminq_f32(vmin2, vmin3)));
        const float max_v = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
        const float neg_min = -min_v;
        float max = 0.0f;
        float amax = 0.0f;
        if (max_v > neg_min) {
            max = max_v;
            amax = max_v;
        } else if (neg_min > max_v) {
            max = min_v;
            amax = neg_min;
        } else if (max_v > 0.0f) {
            amax = max_v;
            for (int j = 0; j < QK_K; ++j) {
                if (fabsf(x[j]) == amax) {
                    max = x[j];
                    break;
                }
            }
        }

        if (!amax) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }

        const float iscale = -127.0f / max;
        const int32x4_t v127 = vdupq_n_s32(127);

        for (int j = 0; j < QK_K; j += 16) {
            const int32x4_t vi0 = vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j +  0), iscale)), v127);
            const int32x4_t vi1 = vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j +  4), iscale)), v127);
            const int32x4_t vi2 = vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j +  8), iscale)), v127);
            const int32x4_t vi3 = vminq_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 12), iscale)), v127);

            const int16x8_t v01 = vcombine_s16(vqmovn_s32(vi0), vqmovn_s32(vi1));
            const int16x8_t v23 = vcombine_s16(vqmovn_s32(vi2), vqmovn_s32(vi3));
            const int8x16_t q8  = vcombine_s8(vqmovn_s16(v01), vqmovn_s16(v23));
            vst1q_s8(y[i].qs + j, q8);
            y[i].bsums[j / 16] = vaddlvq_s8(q8);
        }

        y[i].d = 1.0f / iscale;
        x += QK_K;
    }
#else
    GGML_UNUSED(nb);
    quantize_row_q8_K_ref(x, y, k);
#endif
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;  // 128
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON)
    float32x4_t sumv = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        // Process 4 Q8_0 blocks (each has 32 elements)
        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);

            // Get the 4 bytes of bits for this Q8_0 block (32 bits = 4 bytes)
            // Bits are at offset k*4 bytes in x[i].qs
            const uint8_t * bits = &x[i].qs[k * 4];

            // Load 32 int8 values from y
            const int8x16_t y0 = vld1q_s8(yb->qs);
            const int8x16_t y1 = vld1q_s8(yb->qs + 16);

            // Byte 0-1: bits for y0[0..15]
            const uint64_t expand0 = table_b2b_0[bits[0]];
            const uint64_t expand1 = table_b2b_0[bits[1]];
            // Byte 2-3: bits for y1[0..15]
            const uint64_t expand2 = table_b2b_0[bits[2]];
            const uint64_t expand3 = table_b2b_0[bits[3]];

            // Build the sign vectors by reinterpreting the table values
            uint8x8_t e0 = vcreate_u8(expand0);
            uint8x8_t e1 = vcreate_u8(expand1);
            uint8x8_t e2 = vcreate_u8(expand2);
            uint8x8_t e3 = vcreate_u8(expand3);

            // Shift right by 4 to get 0 or 1
            int8x8_t s0 = vreinterpret_s8_u8(vshr_n_u8(e0, 4));
            int8x8_t s1 = vreinterpret_s8_u8(vshr_n_u8(e1, 4));
            int8x8_t s2 = vreinterpret_s8_u8(vshr_n_u8(e2, 4));
            int8x8_t s3 = vreinterpret_s8_u8(vshr_n_u8(e3, 4));

            // Convert 0/1 to -1/+1: sign = 2*val - 1
            int8x8_t one = vdup_n_s8(1);
            s0 = vsub_s8(vadd_s8(s0, s0), one);  // 2*s0 - 1
            s1 = vsub_s8(vadd_s8(s1, s1), one);
            s2 = vsub_s8(vadd_s8(s2, s2), one);
            s3 = vsub_s8(vadd_s8(s3, s3), one);

            // Combine into 16-element vectors
            int8x16_t signs0 = vcombine_s8(s0, s1);
            int8x16_t signs1 = vcombine_s8(s2, s3);

            // Multiply signs with y values and accumulate
            // dot(signs, y) where signs are +1/-1
            int32x4_t p0 = ggml_vdotq_s32(vdupq_n_s32(0), signs0, y0);
            int32x4_t p1 = ggml_vdotq_s32(p0, signs1, y1);

            // Scale by d1 and accumulate
            sumv = vmlaq_n_f32(sumv, vcvtq_f32_s32(p1), d0 * d1);
        }
    }

    *s = vaddvq_f32(sumv);
#else
    UNUSED(nb);
    UNUSED(x);
    UNUSED(y);
    ggml_vec_dot_q1_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}


void ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

#if defined(__ARM_NEON)
    // Replicate pattern: each byte repeated 4 times
    static const uint8_t tbl_idx_lo[16] = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3};
    static const uint8_t tbl_idx_hi[16] = {4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7};
    // Right-shift amounts: 0,2,4,6 repeated for each group of 4
    static const int8_t shift_vals[16] = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};

    const uint8x16_t idx_lo  = vld1q_u8(tbl_idx_lo);
    const uint8x16_t idx_hi  = vld1q_u8(tbl_idx_hi);
    const int8x16_t  shifts  = vld1q_s8(shift_vals);
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const int8x16_t  one     = vdupq_n_s8(1);

    float32x4_t sumv = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);

            // Load 8 bytes of packed 2-bit values
            const uint8x8_t raw = vld1_u8(&x[i].qs[k * 8]);
            const uint8x16_t raw16 = vcombine_u8(raw, raw);

            // First 16 elements: replicate bytes 0-3, shift, mask, subtract 1
            uint8x16_t bytes0 = ggml_vqtbl1q_u8(raw16, idx_lo);
            int8x16_t qv0 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes0, shifts), mask2)),
                one);

            // Second 16 elements: replicate bytes 4-7, shift, mask, subtract 1
            uint8x16_t bytes1 = ggml_vqtbl1q_u8(raw16, idx_hi);
            int8x16_t qv1 = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes1, shifts), mask2)),
                one);

            // Load Q8_0 values and dot product
            const int8x16_t y0 = vld1q_s8(yb->qs);
            const int8x16_t y1 = vld1q_s8(yb->qs + 16);

            int32x4_t p0 = ggml_vdotq_s32(vdupq_n_s32(0), qv0, y0);
            int32x4_t p1 = ggml_vdotq_s32(p0, qv1, y1);

            sumv = vmlaq_n_f32(sumv, vcvtq_f32_s32(p1), d0 * d1);
        }
    }

    sumf = vaddvq_f32(sumv);
#else
    UNUSED(nb);
    UNUSED(x);
    UNUSED(y);
    ggml_vec_dot_q2_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
    return;
#endif

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q4_0 * GGML_RESTRICT vx0 = vx;
        const block_q4_0 * GGML_RESTRICT vx1 = (const block_q4_0 *) ((const uint8_t*)vx + bx);
        const block_q8_0 * GGML_RESTRICT vy0 = vy;
        const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t*)vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; i++) {
            const block_q4_0 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q4_0 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_0 * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_0 * GGML_RESTRICT b_y1 = &vy1[i];

            const uint8x16_t m4b = vdupq_n_u8(0x0F);
            const int8x16_t  s8b = vdupq_n_s8(0x8);

            const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

            // 4-bit -> 8-bit
            const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
            const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
            const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
            const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

            // sub 8
            const int8x16_t x0_l = vsubq_s8(v0_0l, s8b);
            const int8x16_t x0_h = vsubq_s8(v0_0h, s8b);
            const int8x16_t x1_l = vsubq_s8(v0_1l, s8b);
            const int8x16_t x1_h = vsubq_s8(v0_1h, s8b);

            // load y
            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            float32_t _scale[4] = {
                GGML_CPU_FP16_TO_FP32(b_x0->d)*GGML_CPU_FP16_TO_FP32(b_y0->d),
                GGML_CPU_FP16_TO_FP32(b_x0->d)*GGML_CPU_FP16_TO_FP32(b_y1->d),
                GGML_CPU_FP16_TO_FP32(b_x1->d)*GGML_CPU_FP16_TO_FP32(b_y0->d),
                GGML_CPU_FP16_TO_FP32(b_x1->d)*GGML_CPU_FP16_TO_FP32(b_y1->d)
            };
            float32x4_t scale = vld1q_f32(_scale);

            int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));
            int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));

            int8x16_t l2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));
            int8x16_t l3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));

            int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));

            int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

            sumv0 = vmlaq_f32(sumv0,(vcvtq_f32_s32(vmmlaq_s32((vmmlaq_s32((vmmlaq_s32((vmmlaq_s32(vdupq_n_s32(0), l0, r0)),
                                                l1, r1)), l2, r2)), l3, r3))), scale);
        }

        float32x4_t sumv1 = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv2 = vzip1q_f32(sumv0, sumv1);

        vst1_f32(s,      vget_low_f32 (sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));

        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined(__ARM_FEATURE_SVE)
    svfloat32_t sumv0 = svdup_n_f32(0.0f);
    svfloat32_t sumv1 = svdup_n_f32(0.0f);

    const int vector_length = ggml_cpu_get_sve_cnt()*8;

    // VLA Implementation using switch case
    switch (vector_length) {
        case 128:
            {
                // predicate for activating higher lanes for 4 float32 elements
                const svbool_t ph4 = svptrue_pat_b32(SV_VL4);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svuint8_t qx0r = svld1rq_u8(svptrue_b8(), x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(svptrue_b8(), x1->qs);

                    // 4-bit -> 8-bit
                    const svint8_t qx0l = svreinterpret_s8_u8(svand_n_u8_m(svptrue_b8(), qx0r, 0x0F));
                    const svint8_t qx0h = svreinterpret_s8_u8(svlsr_n_u8_m(svptrue_b8(), qx0r, 0x04));
                    const svint8_t qx1l = svreinterpret_s8_u8(svand_n_u8_m(svptrue_b8(), qx1r, 0x0F));
                    const svint8_t qx1h = svreinterpret_s8_u8(svlsr_n_u8_m(svptrue_b8(), qx1r, 0x04));

                    // sub 8
                    const svint8_t qx0ls = svsub_n_s8_x(svptrue_b8(), qx0h, 8);
                    const svint8_t qx0hs = svsub_n_s8_x(svptrue_b8(), qx0l, 8);
                    const svint8_t qx1ls = svsub_n_s8_x(svptrue_b8(), qx1h, 8);
                    const svint8_t qx1hs = svsub_n_s8_x(svptrue_b8(), qx1l, 8);

                    // load y
                    const svint8_t qy0h = svld1_s8(svptrue_b8(), y0->qs);
                    const svint8_t qy0l = svld1_s8(svptrue_b8(), y0->qs + 16);
                    const svint8_t qy1h = svld1_s8(svptrue_b8(), y1->qs);
                    const svint8_t qy1l = svld1_s8(svptrue_b8(), y1->qs + 16);

                    // dot product
                    sumv0 = svmla_n_f32_x(ph4, sumv0, svcvt_f32_s32_x(ph4, svadd_x(ph4,
                                    svdot_s32(svdup_n_s32(0), qx0ls, qy0l),
                                    svdot_s32(svdup_n_s32(0), qx0hs, qy0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(ph4, sumv1, svcvt_f32_s32_x(ph4, svadd_x(ph4,
                                    svdot_s32(svdup_n_s32(0), qx1ls, qy1l),
                                    svdot_s32(svdup_n_s32(0), qx1hs, qy1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), sumv0, sumv1));
            } break;
        case 256:
            {
                // predicate for activating higher lanes for 16 int8 elements
                const svbool_t ph16 = svptrue_pat_b8(SV_VL16);
                // predicate for activating lower lanes for  16 int8 elements
                const svbool_t pl16 = svnot_b_z(svptrue_b8(), ph16);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svuint8_t qx0r = svld1rq_u8(svptrue_b8(), x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(svptrue_b8(), x1->qs);

                    // 4-bit -> 8-bit
                    const svint8_t qx0 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx0r, 0x0F), 0x04));
                    const svint8_t qx1 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx1r, 0x0F), 0x04));

                    // sub 8
                    const svint8_t qx0s = svsub_n_s8_x(svptrue_b8(), qx0, 8);
                    const svint8_t qx1s = svsub_n_s8_x(svptrue_b8(), qx1, 8);

                    // load y
                    const svint8_t qy0 = svld1_s8(svptrue_b8(), y0->qs);
                    const svint8_t qy1 = svld1_s8(svptrue_b8(), y1->qs);

                    // dot product
                    sumv0 = svmla_n_f32_x(svptrue_b32(), sumv0, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx0s, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(svptrue_b32(), sumv1, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx1s, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), sumv0, sumv1));
            } break;
        case 512:
            {
                // predicate for activating higher lanes for 32 int8 elements
                const svbool_t ph32 = svptrue_pat_b8(SV_VL32);

                // predicate for activating higher lanes for 16 int8 elements
                const svbool_t ph16 = svptrue_pat_b8(SV_VL16);
                // predicate for activating lower lanes for 16 int8 elements from first 32 int8 activated lanes
                const svbool_t pl16 = svnot_b_z(ph32, ph16);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svuint8_t qx0r = svld1rq_u8(ph32, x0->qs);
                    const svuint8_t qx1r = svld1rq_u8(ph32, x1->qs);

                    // 4-bit -> 8-bit
                    const svint8_t qx0 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx0r, 0x0F), 0x04));
                    const svint8_t qx1 = svreinterpret_s8_u8(svlsr_n_u8_m(pl16, svand_n_u8_m(ph16, qx1r, 0x0F), 0x04));

                    // sub 8
                    const svint8_t qx0s = svsub_n_s8_x(ph32, qx0, 8);
                    const svint8_t qx1s = svsub_n_s8_x(ph32, qx1, 8);

                    // load y
                    const svint8_t qy0 = svld1_s8(ph32, y0->qs);
                    const svint8_t qy1 = svld1_s8(ph32, y1->qs);

                    // dot product
                    sumv0 = svmla_n_f32_x(ph32, sumv0, svcvt_f32_s32_x(ph32,
                                svdot_s32(svdup_n_s32(0), qx0s, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(ph32, sumv1, svcvt_f32_s32_x(ph32,
                                svdot_s32(svdup_n_s32(0), qx1s, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(ph32, svadd_f32_x(ph32, sumv0, sumv1));
            } break;
        default:
            assert(false && "Unsupported vector length");
            break;
    }

#elif defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    for (; ib + 1 < nb; ib += 2) {
        const block_q4_0 * GGML_RESTRICT x0 = &x[ib + 0];
        const block_q4_0 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
        const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t  s8b = vdupq_n_s8(0x8);

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // sub 8
        const int8x16_t v0_0ls = vsubq_s8(v0_0l, s8b);
        const int8x16_t v0_0hs = vsubq_s8(v0_0h, s8b);
        const int8x16_t v0_1ls = vsubq_s8(v0_1l, s8b);
        const int8x16_t v0_1hs = vsubq_s8(v0_1h, s8b);

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        // dot product into int32x4_t
        const int32x4_t p_0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_0ls, v1_0l), v0_0hs, v1_0h);
        const int32x4_t p_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_1ls, v1_1l), v0_1hs, v1_1h);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
#endif
    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

void ggml_vec_dot_q4_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q4_1 * GGML_RESTRICT vx0 = vx;
        const block_q4_1 * GGML_RESTRICT vx1 = (const block_q4_1 *) ((const uint8_t*)vx + bx);
        const block_q8_1 * GGML_RESTRICT vy0 = vy;
        const block_q8_1 * GGML_RESTRICT vy1 = (const block_q8_1 *) ((const uint8_t*)vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);
        float32x4_t summs0 = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; i++) {
            const block_q4_1 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q4_1 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_1 * GGML_RESTRICT b_y0 = &vy0[i];
            const block_q8_1 * GGML_RESTRICT b_y1 = &vy1[i];

            float32_t summs_t[4] = {
                GGML_CPU_FP16_TO_FP32(b_x0->m) * GGML_CPU_FP16_TO_FP32(b_y0->s),
                GGML_CPU_FP16_TO_FP32(b_x1->m) * GGML_CPU_FP16_TO_FP32(b_y0->s),
                GGML_CPU_FP16_TO_FP32(b_x0->m) * GGML_CPU_FP16_TO_FP32(b_y1->s),
                GGML_CPU_FP16_TO_FP32(b_x1->m) * GGML_CPU_FP16_TO_FP32(b_y1->s)
            };
            summs0 = vaddq_f32(summs0, vld1q_f32(summs_t));

            const uint8x16_t m4b = vdupq_n_u8(0x0F);

            const uint8x16_t v0_0 = vld1q_u8(b_x0->qs);
            const uint8x16_t v0_1 = vld1q_u8(b_x1->qs);

            // 4-bit -> 8-bit
            const int8x16_t x0_l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
            const int8x16_t x0_h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
            const int8x16_t x1_l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
            const int8x16_t x1_h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

            // load y
            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            // mmla into int32x4_t
            float32_t _scale[4] = {
                GGML_CPU_FP16_TO_FP32(b_x0->d)*GGML_CPU_FP16_TO_FP32(b_y0->d),
                GGML_CPU_FP16_TO_FP32(b_x0->d)*GGML_CPU_FP16_TO_FP32(b_y1->d),
                GGML_CPU_FP16_TO_FP32(b_x1->d)*GGML_CPU_FP16_TO_FP32(b_y0->d),
                GGML_CPU_FP16_TO_FP32(b_x1->d)*GGML_CPU_FP16_TO_FP32(b_y1->d)
            };
            float32x4_t scale = vld1q_f32(_scale);

            int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));
            int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));

            int8x16_t l2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));
            int8x16_t l3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));

            int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));

            int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            sumv0 = vmlaq_f32(sumv0,(vcvtq_f32_s32(vmmlaq_s32((vmmlaq_s32((vmmlaq_s32((vmmlaq_s32(vdupq_n_s32(0), l0, r0)),
                                                l1, r1)), l2, r2)), l3, r3))), scale);
        }

        float32x4_t sumv1 = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv2 = vzip1q_f32(sumv0, sumv1);

        sumv2 = vaddq_f32(sumv2, summs0);

        vst1_f32(s,      vget_low_f32 (sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));

        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    float summs = 0;

    for (; ib + 1 < nb; ib += 2) {
        const block_q4_1 * GGML_RESTRICT x0 = &x[ib + 0];
        const block_q4_1 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_1 * GGML_RESTRICT y0 = &y[ib + 0];
        const block_q8_1 * GGML_RESTRICT y1 = &y[ib + 1];

        summs += GGML_CPU_FP16_TO_FP32(x0->m) * GGML_CPU_FP16_TO_FP32(y0->s) + GGML_CPU_FP16_TO_FP32(x1->m) * GGML_CPU_FP16_TO_FP32(y1->s);

        const uint8x16_t m4b = vdupq_n_u8(0x0F);

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        // dot product into int32x4_t
        const int32x4_t p_0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_0l, v1_0l), v0_0h, v1_0h);
        const int32x4_t p_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), v0_1l, v1_1l), v0_1h, v1_1h);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p_0), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p_1), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs;

#endif
    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

#if defined(__ARM_NEON)
static inline float ggml_arm_mxfp4_pair_sum(float d0, int32_t a0, float d1, int32_t a1) {
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
    // Under -ffp-contract=fast, d0 * a0 + d1 * a1 has two contractible products,
    // so GCC can fuse opposite terms between 1x and multi-row/column loops.
    // Pinning p0 in a register selects fma(d1, a1, d0 * a0) consistently under
    // fast contraction while still emitting two separate muls under -ffp-contract=off.
    float p0 = d0 * (float)a0;
    __asm__("" : "+w"(p0));
    return p0 + d1 * (float)a1;
#elif defined(__aarch64__) && defined(__clang__)
    // Pin p1 in a register to match Clang's 1x contraction fma(d0, a0, d1 * a1)
    // under fast contraction while still emitting separate muls under -ffp-contract=off.
    float p1 = d1 * (float)a1;
    __asm__("" : "+w"(p1));
    return d0 * (float)a0 + p1;
#else
    return d0 * (float)a0 + d1 * (float)a1;
#endif
}
#endif

#if defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
static inline float ggml_arm_mxfp4_e8m0_half(uint8_t e) {
    return ggml_table_f32_e8m0_half[e];
}

#if defined(__GNUC__) || defined(__clang__)
#define GGML_ARM_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define GGML_ARM_NOINLINE __declspec(noinline)
#else
#define GGML_ARM_NOINLINE
#endif
#endif

void ggml_vec_dot_mxfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

#if defined __ARM_NEON
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    uint8x16x2_t q4bits;
    int8x16x4_t q4b;
    int8x16x4_t q8b;
    int32x4_t prod_1;
    int32x4_t prod_2;

    for (; ib + 1 < nb; ib += 2) {
        q4bits.val[0] = vld1q_u8(x[ib + 0].qs);
        q4bits.val[1] = vld1q_u8(x[ib + 1].qs);
        q8b.val[0]    = vld1q_s8(y[ib + 0].qs);
        q8b.val[1]    = vld1q_s8(y[ib + 0].qs + 16);
        q8b.val[2]    = vld1q_s8(y[ib + 1].qs);
        q8b.val[3]    = vld1q_s8(y[ib + 1].qs + 16);

        q4b.val[0] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[0], m4b));
        q4b.val[1] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[0], 4));
        q4b.val[2] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[1], m4b));
        q4b.val[3] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[1], 4));

        prod_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[0], q8b.val[0]), q4b.val[1], q8b.val[1]);
        prod_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[2], q8b.val[2]), q4b.val[3], q8b.val[3]);

        sumf += ggml_arm_mxfp4_pair_sum(
            GGML_E8M0_TO_FP32_HALF(x[ib + 0].e) * GGML_CPU_FP16_TO_FP32(y[ib + 0].d), vaddvq_s32(prod_1),
            GGML_E8M0_TO_FP32_HALF(x[ib + 1].e) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d), vaddvq_s32(prod_2));
    }

#endif
    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);
        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_NEON)
static inline void ggml_arm_mxfp4_acc_pair_2x2(float s[4],
        float e00, float e01, float dy00, float dy01, int32x4_t p0,
        float e10, float e11, float dy10, float dy11, int32x4_t p1) {
    int32_t a0[4], a1[4];
    vst1q_s32(a0, p0);
    vst1q_s32(a1, p1);
    s[0] += ggml_arm_mxfp4_pair_sum(e00 * dy00, a0[0], e10 * dy10, a1[0]);
    s[1] += ggml_arm_mxfp4_pair_sum(e00 * dy01, a0[1], e10 * dy11, a1[1]);
    s[2] += ggml_arm_mxfp4_pair_sum(e01 * dy00, a0[2], e11 * dy10, a1[2]);
    s[3] += ggml_arm_mxfp4_pair_sum(e01 * dy01, a0[3], e11 * dy11, a1[3]);
}

static inline void ggml_arm_mxfp4_acc_single_2x2(float s[4],
        float e0, float e1, float dy0, float dy1, int32x4_t p) {
    int32_t a[4];
    vst1q_s32(a, p);
    s[0] += (dy0 * e0) * a[0];
    s[1] += (dy1 * e0) * a[1];
    s[2] += (dy0 * e1) * a[2];
    s[3] += (dy1 * e1) * a[3];
}

static inline int32x2_t ggml_arm_mxfp4_dot_1x2_block(
        const block_mxfp4 * GGML_RESTRICT x,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        int8x16_t values, uint8x16_t m4b) {
    const uint8x16_t q4bits = vld1q_u8(x->qs);
    const int8x16_t q4_l = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits, m4b));
    const int8x16_t q4_h = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits, 4));
    const int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4_l, vld1q_s8(y0->qs)),
                                        q4_h, vld1q_s8(y0->qs + 16));
    const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4_l, vld1q_s8(y1->qs)),
                                        q4_h, vld1q_s8(y1->qs + 16));
    const int32x4_t p01 = vpaddq_s32(p0, p1);
    return vpadd_s32(vget_low_s32(p01), vget_high_s32(p01));
}

static inline int32x4_t ggml_arm_mxfp4_dot_1x4_block(
        const block_mxfp4 * GGML_RESTRICT x,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        const block_q8_0 * GGML_RESTRICT y2, const block_q8_0 * GGML_RESTRICT y3,
        int8x16_t values, uint8x16_t m4b) {
    const uint8x16_t q4bits = vld1q_u8(x->qs);
    const int8x16_t q4_l = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits, m4b));
    const int8x16_t q4_h = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits, 4));
    const int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4_l, vld1q_s8(y0->qs)),
                                        q4_h, vld1q_s8(y0->qs + 16));
    const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4_l, vld1q_s8(y1->qs)),
                                        q4_h, vld1q_s8(y1->qs + 16));
    const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4_l, vld1q_s8(y2->qs)),
                                        q4_h, vld1q_s8(y2->qs + 16));
    const int32x4_t p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4_l, vld1q_s8(y3->qs)),
                                        q4_h, vld1q_s8(y3->qs + 16));
    return vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
}
#endif

void ggml_vec_dot_mxfp4_q8_0_2x(int n, float * s, const void * vx, const void * vy0, const void * vy1) {
    assert(n % QK_MXFP4 == 0);
#if defined(__ARM_NEON)
    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y0 = vy0;
    const block_q8_0 * GGML_RESTRICT y1 = vy1;
    const int nb = n / QK_MXFP4;
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    float sum0 = 0.0f, sum1 = 0.0f;
    int ib = 0;

    for (; ib + 1 < nb; ib += 2) {
        const int32x2_t p0 = ggml_arm_mxfp4_dot_1x2_block(&x[ib + 0], &y0[ib + 0], &y1[ib + 0], values, m4b);
        const int32x2_t p1 = ggml_arm_mxfp4_dot_1x2_block(&x[ib + 1], &y0[ib + 1], &y1[ib + 1], values, m4b);
        int32_t a0[2], a1[2];
        vst1_s32(a0, p0);
        vst1_s32(a1, p1);
        const float e0 = ggml_arm_mxfp4_e8m0_half(x[ib + 0].e);
        const float e1 = ggml_arm_mxfp4_e8m0_half(x[ib + 1].e);
        sum0 += ggml_arm_mxfp4_pair_sum(e0 * GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), a0[0],
                                        e1 * GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), a1[0]);
        sum1 += ggml_arm_mxfp4_pair_sum(e0 * GGML_CPU_FP16_TO_FP32(y1[ib + 0].d), a0[1],
                                        e1 * GGML_CPU_FP16_TO_FP32(y1[ib + 1].d), a1[1]);
    }
    if (ib < nb) {
        const int32x2_t p0 = ggml_arm_mxfp4_dot_1x2_block(&x[ib], &y0[ib], &y1[ib], values, m4b);
        int32_t a0[2];
        vst1_s32(a0, p0);
        const float e0 = ggml_arm_mxfp4_e8m0_half(x[ib].e);
        sum0 += (GGML_CPU_FP16_TO_FP32(y0[ib].d) * e0) * a0[0];
        sum1 += (GGML_CPU_FP16_TO_FP32(y1[ib].d) * e0) * a0[1];
    }

    s[0] = sum0;
    s[1] = sum1;
#else
    ggml_vec_dot_mxfp4_q8_0(n, s + 0, 0, vx, 0, vy0, 0, 1);
    ggml_vec_dot_mxfp4_q8_0(n, s + 1, 0, vx, 0, vy1, 0, 1);
#endif
}

void ggml_vec_dot_mxfp4_q8_0_4x(int n, float * s, const void * vx,
        const void * vy0, const void * vy1, const void * vy2, const void * vy3) {
    assert(n % QK_MXFP4 == 0);
#if defined(__ARM_NEON)
    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y0 = vy0;
    const block_q8_0 * GGML_RESTRICT y1 = vy1;
    const block_q8_0 * GGML_RESTRICT y2 = vy2;
    const block_q8_0 * GGML_RESTRICT y3 = vy3;
    const int nb = n / QK_MXFP4;
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int ib = 0;

    for (; ib + 1 < nb; ib += 2) {
        const int32x4_t p0 = ggml_arm_mxfp4_dot_1x4_block(&x[ib + 0], &y0[ib + 0], &y1[ib + 0], &y2[ib + 0], &y3[ib + 0], values, m4b);
        const int32x4_t p1 = ggml_arm_mxfp4_dot_1x4_block(&x[ib + 1], &y0[ib + 1], &y1[ib + 1], &y2[ib + 1], &y3[ib + 1], values, m4b);
        int32_t a0[4], a1[4];
        vst1q_s32(a0, p0);
        vst1q_s32(a1, p1);
        const float e0 = ggml_arm_mxfp4_e8m0_half(x[ib + 0].e);
        const float e1 = ggml_arm_mxfp4_e8m0_half(x[ib + 1].e);
        sum[0] += ggml_arm_mxfp4_pair_sum(e0 * GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), a0[0],
                                          e1 * GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), a1[0]);
        sum[1] += ggml_arm_mxfp4_pair_sum(e0 * GGML_CPU_FP16_TO_FP32(y1[ib + 0].d), a0[1],
                                          e1 * GGML_CPU_FP16_TO_FP32(y1[ib + 1].d), a1[1]);
        sum[2] += ggml_arm_mxfp4_pair_sum(e0 * GGML_CPU_FP16_TO_FP32(y2[ib + 0].d), a0[2],
                                          e1 * GGML_CPU_FP16_TO_FP32(y2[ib + 1].d), a1[2]);
        sum[3] += ggml_arm_mxfp4_pair_sum(e0 * GGML_CPU_FP16_TO_FP32(y3[ib + 0].d), a0[3],
                                          e1 * GGML_CPU_FP16_TO_FP32(y3[ib + 1].d), a1[3]);
    }
    if (ib < nb) {
        const int32x4_t p0 = ggml_arm_mxfp4_dot_1x4_block(&x[ib], &y0[ib], &y1[ib], &y2[ib], &y3[ib], values, m4b);
        int32_t a0[4];
        vst1q_s32(a0, p0);
        const float e0 = ggml_arm_mxfp4_e8m0_half(x[ib].e);
        sum[0] += (GGML_CPU_FP16_TO_FP32(y0[ib].d) * e0) * a0[0];
        sum[1] += (GGML_CPU_FP16_TO_FP32(y1[ib].d) * e0) * a0[1];
        sum[2] += (GGML_CPU_FP16_TO_FP32(y2[ib].d) * e0) * a0[2];
        sum[3] += (GGML_CPU_FP16_TO_FP32(y3[ib].d) * e0) * a0[3];
    }

    s[0] = sum[0]; s[1] = sum[1]; s[2] = sum[2]; s[3] = sum[3];
#else
    ggml_vec_dot_mxfp4_q8_0_2x(n, s + 0, vx, vy0, vy1);
    ggml_vec_dot_mxfp4_q8_0_2x(n, s + 2, vx, vy2, vy3);
#endif
}

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_mxfp4_unpack_pair_i8mm(
        const block_mxfp4 * GGML_RESTRICT b0,
        const block_mxfp4 * GGML_RESTRICT b1,
        int8x16_t values, uint8x16_t m4b,
        int8x16_t * a0, int8x16_t * a1, int8x16_t * a2, int8x16_t * a3) {
    const uint64x2_t q0 = vreinterpretq_u64_u8(vld1q_u8(b0->qs));
    const uint64x2_t q1 = vreinterpretq_u64_u8(vld1q_u8(b1->qs));
    const uint8x16_t z0 = vreinterpretq_u8_u64(vzip1q_u64(q0, q1));
    const uint8x16_t z1 = vreinterpretq_u8_u64(vzip2q_u64(q0, q1));
    *a0 = vqtbl1q_s8(values, vandq_u8  (z0, m4b));
    *a1 = vqtbl1q_s8(values, vandq_u8  (z1, m4b));
    *a2 = vqtbl1q_s8(values, vshrq_n_u8(z0, 4));
    *a3 = vqtbl1q_s8(values, vshrq_n_u8(z1, 4));
}

static inline void ggml_arm_q8_0_load_pair_i8mm(
        const block_q8_0 * GGML_RESTRICT b0,
        const block_q8_0 * GGML_RESTRICT b1,
        int8x16_t * r0, int8x16_t * r1, int8x16_t * r2, int8x16_t * r3) {
    const int64x2_t y0_l = vreinterpretq_s64_s8(vld1q_s8(b0->qs));
    const int64x2_t y0_h = vreinterpretq_s64_s8(vld1q_s8(b0->qs + 16));
    const int64x2_t y1_l = vreinterpretq_s64_s8(vld1q_s8(b1->qs));
    const int64x2_t y1_h = vreinterpretq_s64_s8(vld1q_s8(b1->qs + 16));
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(y0_l, y1_l));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(y0_l, y1_l));
    *r2 = vreinterpretq_s8_s64(vzip1q_s64(y0_h, y1_h));
    *r3 = vreinterpretq_s8_s64(vzip2q_s64(y0_h, y1_h));
}

static inline int32x4_t ggml_arm_mxfp4_mmla_2x2(
        int8x16_t a0, int8x16_t a1, int8x16_t a2, int8x16_t a3,
        int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3) {
    int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, r0);
    p = vmmlaq_s32(p, a1, r1);
    p = vmmlaq_s32(p, a2, r2);
    return vmmlaq_s32(p, a3, r3);
}

static GGML_ARM_NOINLINE void ggml_arm_mxfp4_rows_4x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];
    const block_q8_0 * GGML_RESTRICT y3 = (const block_q8_0 *)(store_c3 ? vy[3] : vy[2]);
    float * GGML_RESTRICT o0 = out[0];
    float * GGML_RESTRICT o1 = out[1];
    float * GGML_RESTRICT o2 = out[2];
    float * GGML_RESTRICT o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 3 < n_rows; r += 4) {
        const block_mxfp4 * GGML_RESTRICT x0 = (const block_mxfp4 *)(base + (size_t)(r + 0) * bx);
        const block_mxfp4 * GGML_RESTRICT x1 = (const block_mxfp4 *)(base + (size_t)(r + 1) * bx);
        const block_mxfp4 * GGML_RESTRICT x2 = (const block_mxfp4 *)(base + (size_t)(r + 2) * bx);
        const block_mxfp4 * GGML_RESTRICT x3 = (const block_mxfp4 *)(base + (size_t)(r + 3) * bx);
        float s00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float s01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float s10[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float s11[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int ib = 0;

        for (; ib + 1 < nb; ib += 2) {
            int8x16_t a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;

            // Block ib + 0
            ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x2[ib + 0], &x3[ib + 0], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 0], &y1[ib + 0], &r0, &r1, &r2, &r3);
            const int32x4_t p00_0 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p10_0 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);
            ggml_arm_q8_0_load_pair_i8mm(&y2[ib + 0], &y3[ib + 0], &r0, &r1, &r2, &r3);
            const int32x4_t p01_0 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p11_0 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);

            // Block ib + 1
            ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x2[ib + 1], &x3[ib + 1], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 1], &y1[ib + 1], &r0, &r1, &r2, &r3);
            const int32x4_t p00_1 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p10_1 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);
            ggml_arm_q8_0_load_pair_i8mm(&y2[ib + 1], &y3[ib + 1], &r0, &r1, &r2, &r3);
            const int32x4_t p01_1 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p11_1 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);

            const float ex0_0 = ggml_arm_mxfp4_e8m0_half(x0[ib + 0].e), ex1_0 = ggml_arm_mxfp4_e8m0_half(x1[ib + 0].e);
            const float ex2_0 = ggml_arm_mxfp4_e8m0_half(x2[ib + 0].e), ex3_0 = ggml_arm_mxfp4_e8m0_half(x3[ib + 0].e);
            const float ex0_1 = ggml_arm_mxfp4_e8m0_half(x0[ib + 1].e), ex1_1 = ggml_arm_mxfp4_e8m0_half(x1[ib + 1].e);
            const float ex2_1 = ggml_arm_mxfp4_e8m0_half(x2[ib + 1].e), ex3_1 = ggml_arm_mxfp4_e8m0_half(x3[ib + 1].e);
            const float dy0_0 = GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), dy1_0 = GGML_CPU_FP16_TO_FP32(y1[ib + 0].d);
            const float dy2_0 = GGML_CPU_FP16_TO_FP32(y2[ib + 0].d), dy3_0 = GGML_CPU_FP16_TO_FP32(y3[ib + 0].d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), dy1_1 = GGML_CPU_FP16_TO_FP32(y1[ib + 1].d);
            const float dy2_1 = GGML_CPU_FP16_TO_FP32(y2[ib + 1].d), dy3_1 = GGML_CPU_FP16_TO_FP32(y3[ib + 1].d);

            ggml_arm_mxfp4_acc_pair_2x2(s00, ex0_0, ex1_0, dy0_0, dy1_0, p00_0, ex0_1, ex1_1, dy0_1, dy1_1, p00_1);
            ggml_arm_mxfp4_acc_pair_2x2(s10, ex2_0, ex3_0, dy0_0, dy1_0, p10_0, ex2_1, ex3_1, dy0_1, dy1_1, p10_1);
            ggml_arm_mxfp4_acc_pair_2x2(s01, ex0_0, ex1_0, dy2_0, dy3_0, p01_0, ex0_1, ex1_1, dy2_1, dy3_1, p01_1);
            ggml_arm_mxfp4_acc_pair_2x2(s11, ex2_0, ex3_0, dy2_0, dy3_0, p11_0, ex2_1, ex3_1, dy2_1, dy3_1, p11_1);
        }
        if (ib < nb) {
            int8x16_t a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;
            ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x2[ib], &x3[ib], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_q8_0_load_pair_i8mm(&y0[ib], &y1[ib], &r0, &r1, &r2, &r3);
            const int32x4_t p00 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p10 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);
            ggml_arm_q8_0_load_pair_i8mm(&y2[ib], &y3[ib], &r0, &r1, &r2, &r3);
            const int32x4_t p01 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p11 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);

            const float ex0 = ggml_arm_mxfp4_e8m0_half(x0[ib].e), ex1 = ggml_arm_mxfp4_e8m0_half(x1[ib].e);
            const float ex2 = ggml_arm_mxfp4_e8m0_half(x2[ib].e), ex3 = ggml_arm_mxfp4_e8m0_half(x3[ib].e);
            const float dy0 = GGML_CPU_FP16_TO_FP32(y0[ib].d), dy1 = GGML_CPU_FP16_TO_FP32(y1[ib].d);
            const float dy2 = GGML_CPU_FP16_TO_FP32(y2[ib].d), dy3 = GGML_CPU_FP16_TO_FP32(y3[ib].d);

            ggml_arm_mxfp4_acc_single_2x2(s00, ex0, ex1, dy0, dy1, p00);
            ggml_arm_mxfp4_acc_single_2x2(s10, ex2, ex3, dy0, dy1, p10);
            ggml_arm_mxfp4_acc_single_2x2(s01, ex0, ex1, dy2, dy3, p01);
            ggml_arm_mxfp4_acc_single_2x2(s11, ex2, ex3, dy2, dy3, p11);
        }

        o0[r + 0] = s00[0]; o1[r + 0] = s00[1];
        o0[r + 1] = s00[2]; o1[r + 1] = s00[3];
        o0[r + 2] = s10[0]; o1[r + 2] = s10[1];
        o0[r + 3] = s10[2]; o1[r + 3] = s10[3];

        o2[r + 0] = s01[0]; o2[r + 1] = s01[2];
        o2[r + 2] = s11[0]; o2[r + 3] = s11[2];
        if (store_c3) {
            o3[r + 0] = s01[1]; o3[r + 1] = s01[3];
            o3[r + 2] = s11[1]; o3[r + 3] = s11[3];
        }
    }
}

static GGML_ARM_NOINLINE void ggml_arm_mxfp4_rows_2x4_i8mm(
        int nb, int r, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];
    const block_q8_0 * GGML_RESTRICT y3 = (const block_q8_0 *)(store_c3 ? vy[3] : vy[2]);
    const block_mxfp4 * GGML_RESTRICT x0 = (const block_mxfp4 *)(base + (size_t)(r + 0) * bx);
    const block_mxfp4 * GGML_RESTRICT x1 = (const block_mxfp4 *)(base + (size_t)(r + 1) * bx);
    float s00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float s01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int ib = 0;

    for (; ib + 1 < nb; ib += 2) {
        int8x16_t a0, a1, a2, a3, r0, r1, r2, r3;
        ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 0], &y1[ib + 0], &r0, &r1, &r2, &r3);
        const int32x4_t p00_0 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
        ggml_arm_q8_0_load_pair_i8mm(&y2[ib + 0], &y3[ib + 0], &r0, &r1, &r2, &r3);
        const int32x4_t p01_0 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);

        ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 1], &y1[ib + 1], &r0, &r1, &r2, &r3);
        const int32x4_t p00_1 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
        ggml_arm_q8_0_load_pair_i8mm(&y2[ib + 1], &y3[ib + 1], &r0, &r1, &r2, &r3);
        const int32x4_t p01_1 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);

        const float ex0_0 = ggml_arm_mxfp4_e8m0_half(x0[ib + 0].e), ex1_0 = ggml_arm_mxfp4_e8m0_half(x1[ib + 0].e);
        const float ex0_1 = ggml_arm_mxfp4_e8m0_half(x0[ib + 1].e), ex1_1 = ggml_arm_mxfp4_e8m0_half(x1[ib + 1].e);
        ggml_arm_mxfp4_acc_pair_2x2(s00, ex0_0, ex1_0, GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), GGML_CPU_FP16_TO_FP32(y1[ib + 0].d), p00_0,
                                         ex0_1, ex1_1, GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), GGML_CPU_FP16_TO_FP32(y1[ib + 1].d), p00_1);
        ggml_arm_mxfp4_acc_pair_2x2(s01, ex0_0, ex1_0, GGML_CPU_FP16_TO_FP32(y2[ib + 0].d), GGML_CPU_FP16_TO_FP32(y3[ib + 0].d), p01_0,
                                         ex0_1, ex1_1, GGML_CPU_FP16_TO_FP32(y2[ib + 1].d), GGML_CPU_FP16_TO_FP32(y3[ib + 1].d), p01_1);
    }
    if (ib < nb) {
        int8x16_t a0, a1, a2, a3, r0, r1, r2, r3;
        ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_q8_0_load_pair_i8mm(&y0[ib], &y1[ib], &r0, &r1, &r2, &r3);
        const int32x4_t p00 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
        ggml_arm_q8_0_load_pair_i8mm(&y2[ib], &y3[ib], &r0, &r1, &r2, &r3);
        const int32x4_t p01 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
        const float ex0 = ggml_arm_mxfp4_e8m0_half(x0[ib].e), ex1 = ggml_arm_mxfp4_e8m0_half(x1[ib].e);
        ggml_arm_mxfp4_acc_single_2x2(s00, ex0, ex1, GGML_CPU_FP16_TO_FP32(y0[ib].d), GGML_CPU_FP16_TO_FP32(y1[ib].d), p00);
        ggml_arm_mxfp4_acc_single_2x2(s01, ex0, ex1, GGML_CPU_FP16_TO_FP32(y2[ib].d), GGML_CPU_FP16_TO_FP32(y3[ib].d), p01);
    }

    out[0][r + 0] = s00[0]; out[1][r + 0] = s00[1];
    out[0][r + 1] = s00[2]; out[1][r + 1] = s00[3];
    out[2][r + 0] = s01[0]; out[2][r + 1] = s01[2];
    if (store_c3) {
        out[3][r + 0] = s01[1];
        out[3][r + 1] = s01[3];
    }
}

static GGML_ARM_NOINLINE void ggml_arm_mxfp4_rows_4x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        float * GGML_RESTRICT o0, float * GGML_RESTRICT o1) {
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    for (int r = 0; r + 3 < n_rows; r += 4) {
        const block_mxfp4 * GGML_RESTRICT x0 = (const block_mxfp4 *)(base + (size_t)(r + 0) * bx);
        const block_mxfp4 * GGML_RESTRICT x1 = (const block_mxfp4 *)(base + (size_t)(r + 1) * bx);
        const block_mxfp4 * GGML_RESTRICT x2 = (const block_mxfp4 *)(base + (size_t)(r + 2) * bx);
        const block_mxfp4 * GGML_RESTRICT x3 = (const block_mxfp4 *)(base + (size_t)(r + 3) * bx);
        float s0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float s1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int ib = 0;

        for (; ib + 1 < nb; ib += 2) {
            int8x16_t r0, r1, r2, r3, a0, a1, a2, a3, b0, b1, b2, b3;
            ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 0], &y1[ib + 0], &r0, &r1, &r2, &r3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x2[ib + 0], &x3[ib + 0], values, m4b, &b0, &b1, &b2, &b3);
            const int32x4_t p0_0 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p1_0 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);

            ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 1], &y1[ib + 1], &r0, &r1, &r2, &r3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x2[ib + 1], &x3[ib + 1], values, m4b, &b0, &b1, &b2, &b3);
            const int32x4_t p0_1 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p1_1 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);

            const float dy0_0 = GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), dy1_0 = GGML_CPU_FP16_TO_FP32(y1[ib + 0].d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), dy1_1 = GGML_CPU_FP16_TO_FP32(y1[ib + 1].d);
            ggml_arm_mxfp4_acc_pair_2x2(s0, ggml_arm_mxfp4_e8m0_half(x0[ib + 0].e), ggml_arm_mxfp4_e8m0_half(x1[ib + 0].e), dy0_0, dy1_0, p0_0,
                                            ggml_arm_mxfp4_e8m0_half(x0[ib + 1].e), ggml_arm_mxfp4_e8m0_half(x1[ib + 1].e), dy0_1, dy1_1, p0_1);
            ggml_arm_mxfp4_acc_pair_2x2(s1, ggml_arm_mxfp4_e8m0_half(x2[ib + 0].e), ggml_arm_mxfp4_e8m0_half(x3[ib + 0].e), dy0_0, dy1_0, p1_0,
                                            ggml_arm_mxfp4_e8m0_half(x2[ib + 1].e), ggml_arm_mxfp4_e8m0_half(x3[ib + 1].e), dy0_1, dy1_1, p1_1);
        }
        if (ib < nb) {
            int8x16_t r0, r1, r2, r3, a0, a1, a2, a3, b0, b1, b2, b3;
            ggml_arm_q8_0_load_pair_i8mm(&y0[ib], &y1[ib], &r0, &r1, &r2, &r3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_mxfp4_unpack_pair_i8mm(&x2[ib], &x3[ib], values, m4b, &b0, &b1, &b2, &b3);
            const int32x4_t p0 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p1 = ggml_arm_mxfp4_mmla_2x2(b0, b1, b2, b3, r0, r1, r2, r3);
            const float dy0 = GGML_CPU_FP16_TO_FP32(y0[ib].d), dy1 = GGML_CPU_FP16_TO_FP32(y1[ib].d);
            ggml_arm_mxfp4_acc_single_2x2(s0, ggml_arm_mxfp4_e8m0_half(x0[ib].e), ggml_arm_mxfp4_e8m0_half(x1[ib].e), dy0, dy1, p0);
            ggml_arm_mxfp4_acc_single_2x2(s1, ggml_arm_mxfp4_e8m0_half(x2[ib].e), ggml_arm_mxfp4_e8m0_half(x3[ib].e), dy0, dy1, p1);
        }

        o0[r + 0] = s0[0]; o1[r + 0] = s0[1];
        o0[r + 1] = s0[2]; o1[r + 1] = s0[3];
        o0[r + 2] = s1[0]; o1[r + 2] = s1[1];
        o0[r + 3] = s1[2]; o1[r + 3] = s1[3];
    }
}

static GGML_ARM_NOINLINE void ggml_arm_mxfp4_rows_2x2_i8mm(
        int nb, int r, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        float * GGML_RESTRICT o0, float * GGML_RESTRICT o1) {
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const block_mxfp4 * GGML_RESTRICT x0 = (const block_mxfp4 *)(base + (size_t)(r + 0) * bx);
    const block_mxfp4 * GGML_RESTRICT x1 = (const block_mxfp4 *)(base + (size_t)(r + 1) * bx);
    float s0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int ib = 0;

    for (; ib + 1 < nb; ib += 2) {
        int8x16_t a0, a1, a2, a3, r0, r1, r2, r3;
        ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 0], &y1[ib + 0], &r0, &r1, &r2, &r3);
        const int32x4_t p0 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);

        ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_q8_0_load_pair_i8mm(&y0[ib + 1], &y1[ib + 1], &r0, &r1, &r2, &r3);
        const int32x4_t p1 = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);

        ggml_arm_mxfp4_acc_pair_2x2(s0, ggml_arm_mxfp4_e8m0_half(x0[ib + 0].e), ggml_arm_mxfp4_e8m0_half(x1[ib + 0].e),
                                        GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), GGML_CPU_FP16_TO_FP32(y1[ib + 0].d), p0,
                                        ggml_arm_mxfp4_e8m0_half(x0[ib + 1].e), ggml_arm_mxfp4_e8m0_half(x1[ib + 1].e),
                                        GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), GGML_CPU_FP16_TO_FP32(y1[ib + 1].d), p1);
    }
    if (ib < nb) {
        int8x16_t a0, a1, a2, a3, r0, r1, r2, r3;
        ggml_arm_mxfp4_unpack_pair_i8mm(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_q8_0_load_pair_i8mm(&y0[ib], &y1[ib], &r0, &r1, &r2, &r3);
        const int32x4_t p = ggml_arm_mxfp4_mmla_2x2(a0, a1, a2, a3, r0, r1, r2, r3);
        ggml_arm_mxfp4_acc_single_2x2(s0, ggml_arm_mxfp4_e8m0_half(x0[ib].e), ggml_arm_mxfp4_e8m0_half(x1[ib].e),
                                      GGML_CPU_FP16_TO_FP32(y0[ib].d), GGML_CPU_FP16_TO_FP32(y1[ib].d), p);
    }

    o0[r + 0] = s0[0]; o1[r + 0] = s0[1];
    o0[r + 1] = s0[2]; o1[r + 1] = s0[3];
}
#endif

#if defined(__ARM_NEON)
static inline int32x4_t ggml_arm_mxfp4_dot_4x1_block(
        const block_mxfp4 * GGML_RESTRICT x0, const block_mxfp4 * GGML_RESTRICT x1,
        const block_mxfp4 * GGML_RESTRICT x2, const block_mxfp4 * GGML_RESTRICT x3,
        const block_q8_0 * GGML_RESTRICT y0, int8x16_t values, uint8x16_t m4b) {
    const int8x16_t q8_l = vld1q_s8(y0->qs);
    const int8x16_t q8_h = vld1q_s8(y0->qs + 16);
    const uint8x16_t b0 = vld1q_u8(x0->qs);
    const uint8x16_t b1 = vld1q_u8(x1->qs);
    const uint8x16_t b2 = vld1q_u8(x2->qs);
    const uint8x16_t b3 = vld1q_u8(x3->qs);
    const int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), ggml_vqtbl1q_s8(values, vandq_u8(b0, m4b)), q8_l),
                                        ggml_vqtbl1q_s8(values, vshrq_n_u8(b0, 4)), q8_h);
    const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), ggml_vqtbl1q_s8(values, vandq_u8(b1, m4b)), q8_l),
                                        ggml_vqtbl1q_s8(values, vshrq_n_u8(b1, 4)), q8_h);
    const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), ggml_vqtbl1q_s8(values, vandq_u8(b2, m4b)), q8_l),
                                        ggml_vqtbl1q_s8(values, vshrq_n_u8(b2, 4)), q8_h);
    const int32x4_t p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), ggml_vqtbl1q_s8(values, vandq_u8(b3, m4b)), q8_l),
                                        ggml_vqtbl1q_s8(values, vshrq_n_u8(b3, 4)), q8_h);
    return vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
}

static GGML_ARM_NOINLINE void ggml_arm_mxfp4_rows_4x1_neon(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * GGML_RESTRICT y0, float * GGML_RESTRICT o0) {
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    for (int r = 0; r + 3 < n_rows; r += 4) {
        const block_mxfp4 * GGML_RESTRICT x0 = (const block_mxfp4 *)(base + (size_t)(r + 0) * bx);
        const block_mxfp4 * GGML_RESTRICT x1 = (const block_mxfp4 *)(base + (size_t)(r + 1) * bx);
        const block_mxfp4 * GGML_RESTRICT x2 = (const block_mxfp4 *)(base + (size_t)(r + 2) * bx);
        const block_mxfp4 * GGML_RESTRICT x3 = (const block_mxfp4 *)(base + (size_t)(r + 3) * bx);
        float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int ib = 0;

        for (; ib + 1 < nb; ib += 2) {
            const int32x4_t p0 = ggml_arm_mxfp4_dot_4x1_block(&x0[ib + 0], &x1[ib + 0], &x2[ib + 0], &x3[ib + 0], &y0[ib + 0], values, m4b);
            const int32x4_t p1 = ggml_arm_mxfp4_dot_4x1_block(&x0[ib + 1], &x1[ib + 1], &x2[ib + 1], &x3[ib + 1], &y0[ib + 1], values, m4b);
            int32_t a0[4], a1[4];
            vst1q_s32(a0, p0);
            vst1q_s32(a1, p1);
            const float dy0 = GGML_CPU_FP16_TO_FP32(y0[ib + 0].d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(y0[ib + 1].d);
            sum[0] += ggml_arm_mxfp4_pair_sum(ggml_arm_mxfp4_e8m0_half(x0[ib + 0].e) * dy0, a0[0],
                                              ggml_arm_mxfp4_e8m0_half(x0[ib + 1].e) * dy1, a1[0]);
            sum[1] += ggml_arm_mxfp4_pair_sum(ggml_arm_mxfp4_e8m0_half(x1[ib + 0].e) * dy0, a0[1],
                                              ggml_arm_mxfp4_e8m0_half(x1[ib + 1].e) * dy1, a1[1]);
            sum[2] += ggml_arm_mxfp4_pair_sum(ggml_arm_mxfp4_e8m0_half(x2[ib + 0].e) * dy0, a0[2],
                                              ggml_arm_mxfp4_e8m0_half(x2[ib + 1].e) * dy1, a1[2]);
            sum[3] += ggml_arm_mxfp4_pair_sum(ggml_arm_mxfp4_e8m0_half(x3[ib + 0].e) * dy0, a0[3],
                                              ggml_arm_mxfp4_e8m0_half(x3[ib + 1].e) * dy1, a1[3]);
        }
        if (ib < nb) {
            const int32x4_t p0 = ggml_arm_mxfp4_dot_4x1_block(&x0[ib], &x1[ib], &x2[ib], &x3[ib], &y0[ib], values, m4b);
            int32_t a0[4];
            vst1q_s32(a0, p0);
            const float dy0 = GGML_CPU_FP16_TO_FP32(y0[ib].d);
            sum[0] += (dy0 * ggml_arm_mxfp4_e8m0_half(x0[ib].e)) * a0[0];
            sum[1] += (dy0 * ggml_arm_mxfp4_e8m0_half(x1[ib].e)) * a0[1];
            sum[2] += (dy0 * ggml_arm_mxfp4_e8m0_half(x2[ib].e)) * a0[2];
            sum[3] += (dy0 * ggml_arm_mxfp4_e8m0_half(x3[ib].e)) * a0[3];
        }

        o0[r + 0] = sum[0]; o0[r + 1] = sum[1];
        o0[r + 2] = sum[2]; o0[r + 3] = sum[3];
    }
}
#endif

void ggml_vec_dot_mxfp4_q8_0_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_MXFP4 == 0);
    assert(n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_MXFP4;
    const uint8_t * base = (const uint8_t *)vx;

    if (n_cols == 1) {
        const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
        float * GGML_RESTRICT o0 = out[0];
        const int r4 = n_rows & ~3;
        if (r4 > 0) {
            ggml_arm_mxfp4_rows_4x1_neon(nb, r4, base, bx, y0, o0);
        }
        for (int r = r4; r < n_rows; ++r) {
            ggml_vec_dot_mxfp4_q8_0(n, &o0[r], 0, base + (size_t)r * bx, 0, y0, 0, 1);
        }
        return;
    }

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (n_cols >= 3) {
        const int store_c3 = n_cols == 4;
        const int r4 = n_rows & ~3;
        if (r4 > 0) {
            ggml_arm_mxfp4_rows_4x4_i8mm(nb, r4, base, bx, vy, out, store_c3);
        }
        int r = r4;
        if (r + 1 < n_rows) {
            ggml_arm_mxfp4_rows_2x4_i8mm(nb, r, base, bx, vy, out, store_c3);
            r += 2;
        }
        if (r < n_rows) {
            float tmp[4];
            const void * y3 = store_c3 ? vy[3] : vy[2];
            ggml_vec_dot_mxfp4_q8_0_4x(n, tmp, base + (size_t)r * bx, vy[0], vy[1], vy[2], y3);
            out[0][r] = tmp[0];
            out[1][r] = tmp[1];
            out[2][r] = tmp[2];
            if (store_c3) {
                out[3][r] = tmp[3];
            }
        }
        return;
    }

    if (n_cols == 2) {
        const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
        const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
        float * GGML_RESTRICT o0 = out[0];
        float * GGML_RESTRICT o1 = out[1];

        const int r4 = n_rows & ~3;
        if (r4 > 0) {
            ggml_arm_mxfp4_rows_4x2_i8mm(nb, r4, base, bx, y0, y1, o0, o1);
        }
        int r = r4;
        if (r + 1 < n_rows) {
            ggml_arm_mxfp4_rows_2x2_i8mm(nb, r, base, bx, y0, y1, o0, o1);
            r += 2;
        }
        if (r < n_rows) {
            float tmp[2];
            ggml_vec_dot_mxfp4_q8_0_2x(n, tmp, base + (size_t)r * bx, y0, y1);
            o0[r] = tmp[0];
            o1[r] = tmp[1];
        }
        return;
    }
#else
    if (n_cols >= 3) {
        const void * y3 = n_cols == 4 ? vy[3] : vy[2];
        for (int r = 0; r < n_rows; ++r) {
            float tmp[4];
            ggml_vec_dot_mxfp4_q8_0_4x(n, tmp, base + (size_t)r * bx, vy[0], vy[1], vy[2], y3);
            out[0][r] = tmp[0];
            out[1][r] = tmp[1];
            out[2][r] = tmp[2];
            if (n_cols == 4) {
                out[3][r] = tmp[3];
            }
        }
        return;
    }

    if (n_cols == 2) {
        for (int r = 0; r < n_rows; ++r) {
            float tmp[2];
            ggml_vec_dot_mxfp4_q8_0_2x(n, tmp, base + (size_t)r * bx, vy[0], vy[1]);
            out[0][r] = tmp[0];
            out[1][r] = tmp[1];
        }
        return;
    }
#endif
#else
    const uint8_t * base = (const uint8_t *)vx;
    for (int r = 0; r < n_rows; ++r) {
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_mxfp4_q8_0(n, &out[c][r], 0, base + (size_t)r * bx, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif

void ggml_vec_dot_nvfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    // Each NVFP4 super-block (64 elements) spans 2 q8_0 blocks
    const int nb = n / QK_NVFP4;

    float sumf = 0;

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
    const int8x16_t values = vld1q_s8(kvalues_mxfp4);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    float32x4_t acc = vdupq_n_f32(0.0f);

    for (int ib = 0; ib < nb; ++ib) {
        const uint8x16_t q4bits_0 = vld1q_u8(x[ib].qs);
        const uint8x16_t q4bits_1 = vld1q_u8(x[ib].qs + 16);

        const int8x16_t q4_lo_0 = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits_0, m4b));
        const int8x16_t q4_hi_0 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits_0, 4));
        const int8x16_t q4_lo_1 = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits_1, m4b));
        const int8x16_t q4_hi_1 = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits_1, 4));

#if defined(__ARM_FEATURE_DOTPROD)
        const int8x16_t q8_0a = vld1q_s8(y[2*ib].qs);
        const int8x16_t q8_0b = vld1q_s8(y[2*ib].qs + 16);
        const int8x16_t q8_lo_0 = vcombine_s8(vget_low_s8(q8_0a), vget_low_s8(q8_0b));
        const int8x16_t q8_hi_0 = vcombine_s8(vget_high_s8(q8_0a), vget_high_s8(q8_0b));

        const int8x16_t q8_1a = vld1q_s8(y[2*ib+1].qs);
        const int8x16_t q8_1b = vld1q_s8(y[2*ib+1].qs + 16);
        const int8x16_t q8_lo_1 = vcombine_s8(vget_low_s8(q8_1a), vget_low_s8(q8_1b));
        const int8x16_t q8_hi_1 = vcombine_s8(vget_high_s8(q8_1a), vget_high_s8(q8_1b));

        const int32x4_t p0 = vaddq_s32(
            vdotq_s32(vdupq_n_s32(0), q4_lo_0, q8_lo_0),
            vdotq_s32(vdupq_n_s32(0), q4_hi_0, q8_hi_0));
        const int32x4_t p1 = vaddq_s32(
            vdotq_s32(vdupq_n_s32(0), q4_lo_1, q8_lo_1),
            vdotq_s32(vdupq_n_s32(0), q4_hi_1, q8_hi_1));

        const int32x4_t sumi = vpaddq_s32(p0, p1);
#else
        const int8x8_t q4_0_lo = vget_low_s8(q4_lo_0);
        const int8x8_t q4_0_hi = vget_low_s8(q4_hi_0);
        const int8x8_t q4_1_lo = vget_high_s8(q4_lo_0);
        const int8x8_t q4_1_hi = vget_high_s8(q4_hi_0);
        const int8x8_t q4_2_lo = vget_low_s8(q4_lo_1);
        const int8x8_t q4_2_hi = vget_low_s8(q4_hi_1);
        const int8x8_t q4_3_lo = vget_high_s8(q4_lo_1);
        const int8x8_t q4_3_hi = vget_high_s8(q4_hi_1);

        const int8x8_t q8_0_lo = vld1_s8(y[2*ib].qs);
        const int8x8_t q8_0_hi = vld1_s8(y[2*ib].qs + 8);
        const int8x8_t q8_1_lo = vld1_s8(y[2*ib].qs + 16);
        const int8x8_t q8_1_hi = vld1_s8(y[2*ib].qs + 24);
        const int8x8_t q8_2_lo = vld1_s8(y[2*ib+1].qs);
        const int8x8_t q8_2_hi = vld1_s8(y[2*ib+1].qs + 8);
        const int8x8_t q8_3_lo = vld1_s8(y[2*ib+1].qs + 16);
        const int8x8_t q8_3_hi = vld1_s8(y[2*ib+1].qs + 24);

        const int32x4_t sumi = (int32x4_t){
            vaddvq_s32(ggml_nvfp4_dot8(q4_0_lo, q8_0_lo, q4_0_hi, q8_0_hi)),
            vaddvq_s32(ggml_nvfp4_dot8(q4_1_lo, q8_1_lo, q4_1_hi, q8_1_hi)),
            vaddvq_s32(ggml_nvfp4_dot8(q4_2_lo, q8_2_lo, q4_2_hi, q8_2_hi)),
            vaddvq_s32(ggml_nvfp4_dot8(q4_3_lo, q8_3_lo, q4_3_hi, q8_3_hi)),
        };
#endif

        const float dy0 = GGML_CPU_FP16_TO_FP32(y[2*ib].d);
        const float dy1 = GGML_CPU_FP16_TO_FP32(y[2*ib+1].d);
        const float32x4_t nvsc = {
            ggml_ue4m3_to_fp32(x[ib].d[0]),
            ggml_ue4m3_to_fp32(x[ib].d[1]),
            ggml_ue4m3_to_fp32(x[ib].d[2]),
            ggml_ue4m3_to_fp32(x[ib].d[3])
        };
        const float32x4_t scales = vmulq_f32(nvsc, (float32x4_t){dy0, dy0, dy1, dy1});

        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi), scales);
    }
    sumf = vaddvq_f32(acc);
#else
    for (int ib = 0; ib < nb; ++ib) {
        for (int si = 0; si < 4; ++si) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[si]);
            const int q8b = si / 2;
            const int q8o = (si % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8b].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[si*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8b].qs[q8o + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8b].qs[q8o + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }
            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
#endif
    *s = sumf;
}

void ggml_vec_dot_q5_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    uint32_t qh0;
    uint32_t qh1;

    uint64_t tmp0[4];
    uint64_t tmp1[4];

    for (; ib + 1 < nb; ib += 2) {
        const block_q5_0 * GGML_RESTRICT x0 = &x[ib];
        const block_q5_0 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_0 * GGML_RESTRICT y0 = &y[ib];
        const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

        const uint8x16_t m4b = vdupq_n_u8(0x0F);

        // extract the 5th bit via lookup table ((!b) << 4)
        memcpy(&qh0, x0->qh, sizeof(qh0));
        memcpy(&qh1, x1->qh, sizeof(qh1));

        tmp0[0] = table_b2b_1[(qh0 >>  0) & 0xFF];
        tmp0[1] = table_b2b_1[(qh0 >>  8) & 0xFF];
        tmp0[2] = table_b2b_1[(qh0 >> 16) & 0xFF];
        tmp0[3] = table_b2b_1[(qh0 >> 24)       ];

        tmp1[0] = table_b2b_1[(qh1 >>  0) & 0xFF];
        tmp1[1] = table_b2b_1[(qh1 >>  8) & 0xFF];
        tmp1[2] = table_b2b_1[(qh1 >> 16) & 0xFF];
        tmp1[3] = table_b2b_1[(qh1 >> 24)       ];

        const int8x16_t qhl0 = vld1q_s8((const int8_t *)(tmp0 + 0));
        const int8x16_t qhh0 = vld1q_s8((const int8_t *)(tmp0 + 2));
        const int8x16_t qhl1 = vld1q_s8((const int8_t *)(tmp1 + 0));
        const int8x16_t qhh1 = vld1q_s8((const int8_t *)(tmp1 + 2));

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // add high bit and sub 16 (equivalent to sub 0x10 when bit is zero)
        const int8x16_t v0_0lf = vsubq_s8(v0_0l, qhl0);
        const int8x16_t v0_0hf = vsubq_s8(v0_0h, qhh0);
        const int8x16_t v0_1lf = vsubq_s8(v0_1l, qhl1);
        const int8x16_t v0_1hf = vsubq_s8(v0_1h, qhh1);

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0lf, v1_0l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0hf, v1_0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1lf, v1_1l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1hf, v1_1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);

#endif
    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

#if defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    float summs0 = 0.0f;
    float summs1 = 0.0f;

    uint32_t qh0;
    uint32_t qh1;

    uint64_t tmp0[4];
    uint64_t tmp1[4];

    for (; ib + 1 < nb; ib += 2) {
        const block_q5_1 * GGML_RESTRICT x0 = &x[ib];
        const block_q5_1 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_1 * GGML_RESTRICT y0 = &y[ib];
        const block_q8_1 * GGML_RESTRICT y1 = &y[ib + 1];

        const uint8x16_t m4b = vdupq_n_u8(0x0F);

        summs0 += GGML_CPU_FP16_TO_FP32(x0->m) * GGML_CPU_FP16_TO_FP32(y0->s);
        summs1 += GGML_CPU_FP16_TO_FP32(x1->m) * GGML_CPU_FP16_TO_FP32(y1->s);

        // extract the 5th bit via lookup table ((b) << 4)
        memcpy(&qh0, x0->qh, sizeof(qh0));
        memcpy(&qh1, x1->qh, sizeof(qh1));

        tmp0[0] = table_b2b_0[(qh0 >>  0) & 0xFF];
        tmp0[1] = table_b2b_0[(qh0 >>  8) & 0xFF];
        tmp0[2] = table_b2b_0[(qh0 >> 16) & 0xFF];
        tmp0[3] = table_b2b_0[(qh0 >> 24)       ];

        tmp1[0] = table_b2b_0[(qh1 >>  0) & 0xFF];
        tmp1[1] = table_b2b_0[(qh1 >>  8) & 0xFF];
        tmp1[2] = table_b2b_0[(qh1 >> 16) & 0xFF];
        tmp1[3] = table_b2b_0[(qh1 >> 24)       ];

        const int8x16_t qhl0 = vld1q_s8((const int8_t *)(tmp0 + 0));
        const int8x16_t qhh0 = vld1q_s8((const int8_t *)(tmp0 + 2));
        const int8x16_t qhl1 = vld1q_s8((const int8_t *)(tmp1 + 0));
        const int8x16_t qhh1 = vld1q_s8((const int8_t *)(tmp1 + 2));

        const uint8x16_t v0_0 = vld1q_u8(x0->qs);
        const uint8x16_t v0_1 = vld1q_u8(x1->qs);

        // 4-bit -> 8-bit
        const int8x16_t v0_0l = vreinterpretq_s8_u8(vandq_u8  (v0_0, m4b));
        const int8x16_t v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));
        const int8x16_t v0_1l = vreinterpretq_s8_u8(vandq_u8  (v0_1, m4b));
        const int8x16_t v0_1h = vreinterpretq_s8_u8(vshrq_n_u8(v0_1, 4));

        // add high bit
        const int8x16_t v0_0lf = vorrq_s8(v0_0l, qhl0);
        const int8x16_t v0_0hf = vorrq_s8(v0_0h, qhh0);
        const int8x16_t v0_1lf = vorrq_s8(v0_1l, qhl1);
        const int8x16_t v0_1hf = vorrq_s8(v0_1h, qhh1);

        // load y
        const int8x16_t v1_0l = vld1q_s8(y0->qs);
        const int8x16_t v1_0h = vld1q_s8(y0->qs + 16);
        const int8x16_t v1_1l = vld1q_s8(y1->qs);
        const int8x16_t v1_1h = vld1q_s8(y1->qs + 16);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0lf, v1_0l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_0hf, v1_0h))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1lf, v1_1l),
                        ggml_vdotq_s32(vdupq_n_s32(0), v0_1hf, v1_1h))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs0 + summs1;

#endif
    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
#if defined(__ARM_FEATURE_MATMUL_INT8)
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q8_0 * GGML_RESTRICT vx0 = vx;
        const block_q8_0 * GGML_RESTRICT vx1 = (const block_q8_0 *) ((const uint8_t*)vx + bx);
        const block_q8_0 * GGML_RESTRICT vy0 = vy;
        const block_q8_0 * GGML_RESTRICT vy1 = (const block_q8_0 *) ((const uint8_t*)vy + by);

        float32x4_t sumv0 = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; i++) {
            const block_q8_0 * GGML_RESTRICT b_x0 = &vx0[i];
            const block_q8_0 * GGML_RESTRICT b_y0 = &vy0[i];

            const block_q8_0 * GGML_RESTRICT b_x1 = &vx1[i];
            const block_q8_0 * GGML_RESTRICT b_y1 = &vy1[i];

            const int8x16_t x0_l = vld1q_s8(b_x0->qs);
            const int8x16_t x0_h = vld1q_s8(b_x0->qs + 16);
            const int8x16_t x1_l = vld1q_s8(b_x1->qs);
            const int8x16_t x1_h = vld1q_s8(b_x1->qs + 16);

            // load y
            const int8x16_t y0_l = vld1q_s8(b_y0->qs);
            const int8x16_t y0_h = vld1q_s8(b_y0->qs + 16);
            const int8x16_t y1_l = vld1q_s8(b_y1->qs);
            const int8x16_t y1_h = vld1q_s8(b_y1->qs + 16);

            float32_t _scale[4] = {
                GGML_CPU_FP16_TO_FP32(b_x0->d)*GGML_CPU_FP16_TO_FP32(b_y0->d),
                GGML_CPU_FP16_TO_FP32(b_x0->d)*GGML_CPU_FP16_TO_FP32(b_y1->d),
                GGML_CPU_FP16_TO_FP32(b_x1->d)*GGML_CPU_FP16_TO_FP32(b_y0->d),
                GGML_CPU_FP16_TO_FP32(b_x1->d)*GGML_CPU_FP16_TO_FP32(b_y1->d)
            };
            float32x4_t scale = vld1q_f32(_scale);

            int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));
            int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_l), vreinterpretq_s64_s8(x1_l)));

            int8x16_t l2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));
            int8x16_t l3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0_h), vreinterpretq_s64_s8(x1_h)));

            int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));
            int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_l), vreinterpretq_s64_s8(y1_l)));

            int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));
            int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0_h), vreinterpretq_s64_s8(y1_h)));

            sumv0 = vmlaq_f32(sumv0,(vcvtq_f32_s32(vmmlaq_s32((vmmlaq_s32((vmmlaq_s32((vmmlaq_s32(vdupq_n_s32(0), l0, r0)),
                                                l1, r1)), l2, r2)), l3, r3))), scale);
        }

        float32x4_t sumv1 = vextq_f32 (sumv0, sumv0, 2);
        float32x4_t sumv2 = vzip1q_f32(sumv0, sumv1);

        vst1_f32(s,      vget_low_f32 (sumv2));
        vst1_f32(s + bs, vget_high_f32(sumv2));

        return;
    }
#endif

    int ib = 0;
    float sumf = 0;

#if defined(__ARM_FEATURE_SVE)
    svfloat32_t sumv0 = svdup_n_f32(0.0f);
    svfloat32_t sumv1 = svdup_n_f32(0.0f);

    const int vector_length = ggml_cpu_get_sve_cnt()*8;

    //VLA Implementation for SVE
    switch (vector_length) {
        case 128:
            {
                // predicate for activating lanes for 16 Int8 elements
                const svbool_t ph16 = svptrue_pat_b8 (SV_VL16);
                const svbool_t pl16 = svptrue_pat_b32(SV_VL4);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svint8_t qx0_0 = svld1_s8(ph16, x0->qs);
                    const svint8_t qx0_1 = svld1_s8(ph16, x0->qs+16);
                    const svint8_t qx1_0 = svld1_s8(ph16, x1->qs);
                    const svint8_t qx1_1 = svld1_s8(ph16, x1->qs+16);

                    // load y
                    const svint8_t qy0_0 = svld1_s8(ph16, y0->qs);
                    const svint8_t qy0_1 = svld1_s8(ph16, y0->qs+16);
                    const svint8_t qy1_0 = svld1_s8(ph16, y1->qs);
                    const svint8_t qy1_1 = svld1_s8(ph16, y1->qs+16);

                    sumv0 = svmla_n_f32_x(pl16, sumv0, svcvt_f32_s32_x(pl16, svadd_x(pl16,
                                    svdot_s32(svdup_n_s32(0), qx0_0, qy0_0),
                                    svdot_s32(svdup_n_s32(0), qx0_1, qy0_1))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(pl16, sumv1, svcvt_f32_s32_x(pl16, svadd_x(pl16,
                                    svdot_s32(svdup_n_s32(0), qx1_0, qy1_0),
                                    svdot_s32(svdup_n_s32(0), qx1_1, qy1_1))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(pl16, svadd_f32_x(pl16, sumv0, sumv1));
            } break;
        case 256:
            {
                //printf("sve256");
                for (; ib + 1 < nb; ib += 2) {
                    const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    // load x
                    const svint8_t qx0 = svld1_s8(svptrue_b8(), x0->qs);
                    const svint8_t qx1 = svld1_s8(svptrue_b8(), x1->qs);

                    // load y
                    const svint8_t qy0 = svld1_s8(svptrue_b8(), y0->qs);
                    const svint8_t qy1 = svld1_s8(svptrue_b8(), y1->qs);

                    sumv0 = svmla_n_f32_x(svptrue_b32(), sumv0, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx0, qy0)), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));
                    sumv1 = svmla_n_f32_x(svptrue_b32(), sumv1, svcvt_f32_s32_x(svptrue_b32(),
                                svdot_s32(svdup_n_s32(0), qx1, qy1)), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
                }

                sumf = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), sumv0, sumv1));
            } break;
        case 512:
            {
                // predicate for activating high 256 bit
                const svbool_t ph32 = svptrue_pat_b8(SV_VL32);
                // predicate for activating low 256 bit
                const svbool_t pl32 = svnot_b_z(svptrue_b8(), ph32);

                // predicate for activating high lanes for 8 float32 elements
                const svbool_t ph8 = svptrue_pat_b32(SV_VL8);
                // predicate for activating low lanes for 8 float32 elements
                const svbool_t pl8 = svnot_b_z(svptrue_b32(), ph8);

                svfloat32_t sumv00 = svdup_n_f32(0.0f);

                for (; ib + 1 < nb; ib += 2) {
                    const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
                    const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
                    const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
                    const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

                    //load 32 int8_t in first half of vector and put another 32 int8_t in second vector lower bits
                    // and add them to make one 64 element vector
                    // load x
                    const svint8_t qx_32 = svld1_s8(ph32, x0->qs);
                          svint8_t qx_64 = svld1_s8(pl32, x0->qs + 2);

                    qx_64 = svadd_s8_x(svptrue_b8(), qx_32, qx_64);

                    // load y
                    const svint8_t qy_32 = svld1_s8(ph32, y0->qs);
                          svint8_t qy_64 = svld1_s8(pl32, y0->qs + 2);

                    qy_64 = svadd_s8_x(svptrue_b8(), qy_32, qy_64);

                    // scale creation
                    const float32_t deq1 = GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d);
                    const float32_t deq2 = GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d);

                    // duplicate deq1 in first half of vector and deq2 in second half of vector
                    const svfloat32_t temp = svdup_f32_m(svdup_f32_z(ph8, deq1), pl8, deq2);

                    const svfloat32_t sumvt = svcvt_f32_s32_x(svptrue_b32(), svdot_s32(svdup_n_s32(0), qx_64, qy_64));

                    sumv00 = svmla_f32_m(svptrue_b32(), sumv00, sumvt, temp);
                }

                sumf = svaddv_f32(svptrue_b32(), sumv00);
                break;
            }
        default:
            assert(false && "Unsupported vector length");
            break;
    }
#elif defined(__ARM_NEON)
    float32x4_t sumv0 = vdupq_n_f32(0.0f);
    float32x4_t sumv1 = vdupq_n_f32(0.0f);

    for (; ib + 1 < nb; ib += 2) {
        const block_q8_0 * GGML_RESTRICT x0 = &x[ib + 0];
        const block_q8_0 * GGML_RESTRICT x1 = &x[ib + 1];
        const block_q8_0 * GGML_RESTRICT y0 = &y[ib + 0];
        const block_q8_0 * GGML_RESTRICT y1 = &y[ib + 1];

        const int8x16_t x0_0 = vld1q_s8(x0->qs);
        const int8x16_t x0_1 = vld1q_s8(x0->qs + 16);
        const int8x16_t x1_0 = vld1q_s8(x1->qs);
        const int8x16_t x1_1 = vld1q_s8(x1->qs + 16);

        // load y
        const int8x16_t y0_0 = vld1q_s8(y0->qs);
        const int8x16_t y0_1 = vld1q_s8(y0->qs + 16);
        const int8x16_t y1_0 = vld1q_s8(y1->qs);
        const int8x16_t y1_1 = vld1q_s8(y1->qs + 16);

        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), x0_0, y0_0),
                        ggml_vdotq_s32(vdupq_n_s32(0), x0_1, y0_1))), GGML_CPU_FP16_TO_FP32(x0->d)*GGML_CPU_FP16_TO_FP32(y0->d));

        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(
                        ggml_vdotq_s32(vdupq_n_s32(0), x1_0, y1_0),
                        ggml_vdotq_s32(vdupq_n_s32(0), x1_1, y1_1))), GGML_CPU_FP16_TO_FP32(x1->d)*GGML_CPU_FP16_TO_FP32(y1->d));
    }

    sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
#endif
    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)
    float sumf = 0.0f;

    uint8_t k_shift[16] = {1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27};

    const uint8x16_t shift = vld1q_u8(k_shift);

    for (int i = 0; i < nb; ++i) {
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t sumi0 = vdupq_n_s32(0);
        int32x4_t sumi1 = vdupq_n_s32(0);
#else
        int16x8_t sumi0 = vdupq_n_s16(0);
        int16x8_t sumi1 = vdupq_n_s16(0);
#endif

        // first 32 bytes of 5 elements
        {
            uint8x16_t qx0 = vld1q_u8(x[i].qs + 0);
            uint8x16_t qx1 = vld1q_u8(x[i].qs + 16);
            uint8x16_t qx2 = vmulq_u8(qx0, vdupq_n_u8(3));
            uint8x16_t qx3 = vmulq_u8(qx1, vdupq_n_u8(3));
            uint8x16_t qx4 = vmulq_u8(qx0, vdupq_n_u8(9));
            uint8x16_t qx5 = vmulq_u8(qx1, vdupq_n_u8(9));
            uint8x16_t qx6 = vmulq_u8(qx0, vdupq_n_u8(27));
            uint8x16_t qx7 = vmulq_u8(qx1, vdupq_n_u8(27));
            uint8x16_t qx8 = vmulq_u8(qx0, vdupq_n_u8(81));
            uint8x16_t qx9 = vmulq_u8(qx1, vdupq_n_u8(81));

            // multiply by 3 and keep the 2 bits above 8 bits
            int8x16_t sqx0 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx0, vshrq_n_u8(qx0, 1)), 6));
            int8x16_t sqx1 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx1, vshrq_n_u8(qx1, 1)), 6));
            int8x16_t sqx2 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx2, vshrq_n_u8(qx2, 1)), 6));
            int8x16_t sqx3 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx3, vshrq_n_u8(qx3, 1)), 6));
            int8x16_t sqx4 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx4, vshrq_n_u8(qx4, 1)), 6));
            int8x16_t sqx5 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx5, vshrq_n_u8(qx5, 1)), 6));
            int8x16_t sqx6 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx6, vshrq_n_u8(qx6, 1)), 6));
            int8x16_t sqx7 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx7, vshrq_n_u8(qx7, 1)), 6));
            int8x16_t sqx8 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx8, vshrq_n_u8(qx8, 1)), 6));
            int8x16_t sqx9 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx9, vshrq_n_u8(qx9, 1)), 6));

            const int8x16_t qy0 = vld1q_s8(y[i].qs +   0);
            const int8x16_t qy1 = vld1q_s8(y[i].qs +  16);
            const int8x16_t qy2 = vld1q_s8(y[i].qs +  32);
            const int8x16_t qy3 = vld1q_s8(y[i].qs +  48);
            const int8x16_t qy4 = vld1q_s8(y[i].qs +  64);
            const int8x16_t qy5 = vld1q_s8(y[i].qs +  80);
            const int8x16_t qy6 = vld1q_s8(y[i].qs +  96);
            const int8x16_t qy7 = vld1q_s8(y[i].qs + 112);
            const int8x16_t qy8 = vld1q_s8(y[i].qs + 128);
            const int8x16_t qy9 = vld1q_s8(y[i].qs + 144);

#if defined(__ARM_FEATURE_DOTPROD)
            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi0 = vdotq_s32(sumi0, sqx2, qy2);
            sumi1 = vdotq_s32(sumi1, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
            sumi0 = vdotq_s32(sumi0, sqx6, qy6);
            sumi1 = vdotq_s32(sumi1, sqx7, qy7);
            sumi0 = vdotq_s32(sumi0, sqx8, qy8);
            sumi1 = vdotq_s32(sumi1, sqx9, qy9);
#else
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx0), vget_low_s8(qy0));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx0), vget_high_s8(qy0));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx1), vget_low_s8(qy1));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx1), vget_high_s8(qy1));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx2), vget_low_s8(qy2));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx2), vget_high_s8(qy2));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx3), vget_low_s8(qy3));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx3), vget_high_s8(qy3));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx4), vget_low_s8(qy4));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx4), vget_high_s8(qy4));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx5), vget_low_s8(qy5));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx5), vget_high_s8(qy5));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx6), vget_low_s8(qy6));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx6), vget_high_s8(qy6));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx7), vget_low_s8(qy7));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx7), vget_high_s8(qy7));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx8), vget_low_s8(qy8));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx8), vget_high_s8(qy8));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx9), vget_low_s8(qy9));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx9), vget_high_s8(qy9));
#endif
        }

        // last 16 bytes of 5-element, along with the 4 bytes of 4 elements
        {
            uint8x16_t qx0 = vld1q_u8(x[i].qs + 32);
            uint8x16_t qx1 = vmulq_u8(qx0, vdupq_n_u8(3));
            uint8x16_t qx2 = vmulq_u8(qx0, vdupq_n_u8(9));
            uint8x16_t qx3 = vmulq_u8(qx0, vdupq_n_u8(27));
            uint8x16_t qx4 = vmulq_u8(qx0, vdupq_n_u8(81));
            uint32_t qh;
            memcpy(&qh, x[i].qh, sizeof(qh)); // potentially unaligned
            uint8x16_t qx5 = vreinterpretq_u8_u32(vdupq_n_u32(qh));
            qx5 = vmulq_u8(qx5, shift);

            // multiply by 3 and keep the 2 bits above 8 bits
            int8x16_t sqx0 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx0, vshrq_n_u8(qx0, 1)), 6));
            int8x16_t sqx1 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx1, vshrq_n_u8(qx1, 1)), 6));
            int8x16_t sqx2 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx2, vshrq_n_u8(qx2, 1)), 6));
            int8x16_t sqx3 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx3, vshrq_n_u8(qx3, 1)), 6));
            int8x16_t sqx4 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx4, vshrq_n_u8(qx4, 1)), 6));
            int8x16_t sqx5 = vreinterpretq_s8_u8(vshrq_n_u8(vhaddq_u8(qx5, vshrq_n_u8(qx5, 1)), 6));

            const int8x16_t qy0 = vld1q_s8(y[i].qs + 160);
            const int8x16_t qy1 = vld1q_s8(y[i].qs + 176);
            const int8x16_t qy2 = vld1q_s8(y[i].qs + 192);
            const int8x16_t qy3 = vld1q_s8(y[i].qs + 208);
            const int8x16_t qy4 = vld1q_s8(y[i].qs + 224);
            const int8x16_t qy5 = vld1q_s8(y[i].qs + 240);

#if defined(__ARM_FEATURE_DOTPROD)
            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi0 = vdotq_s32(sumi0, sqx2, qy2);
            sumi1 = vdotq_s32(sumi1, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
#else
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx0), vget_low_s8(qy0));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx0), vget_high_s8(qy0));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx1), vget_low_s8(qy1));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx1), vget_high_s8(qy1));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx2), vget_low_s8(qy2));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx2), vget_high_s8(qy2));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx3), vget_low_s8(qy3));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx3), vget_high_s8(qy3));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx4), vget_low_s8(qy4));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx4), vget_high_s8(qy4));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx5), vget_low_s8(qy5));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx5), vget_high_s8(qy5));
#endif
        }

        const int16x8_t ysum0 = vld1q_s16(y[i].bsums);
        const int16x8_t ysum1 = vld1q_s16(y[i].bsums + 8);

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;

#if defined(__ARM_FEATURE_DOTPROD)
        sumi0 = vaddq_s32(sumi0, sumi1);
        sumi0 = vsubq_s32(sumi0, vpaddlq_s16(vaddq_s16(ysum0, ysum1)));

        sumf += d * (float) vaddvq_s32(sumi0);
#else
        sumi0 = vaddq_s16(sumi0, sumi1);
        sumi0 = vsubq_s16(sumi0, vaddq_s16(ysum0, ysum1));

        sumf += d * (float) vaddlvq_s16(sumi0);
#endif
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq1_0_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_tq2_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)
    float sumf = 0.0f;

    const uint8x16_t m3 = vdupq_n_u8(3);

    for (int i = 0; i < nb; ++i) {
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t sumi0 = vdupq_n_s32(0);
        int32x4_t sumi1 = vdupq_n_s32(0);
#else
        int16x8_t sumi0 = vdupq_n_s16(0);
        int16x8_t sumi1 = vdupq_n_s16(0);
#endif

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            uint8x16_t qx0 = vld1q_u8(x[i].qs + j);
            uint8x16_t qx1 = vld1q_u8(x[i].qs + j + 16);
            uint8x16_t qx2 = vshrq_n_u8(qx0, 2);
            uint8x16_t qx3 = vshrq_n_u8(qx1, 2);
            uint8x16_t qx4 = vshrq_n_u8(qx0, 4);
            uint8x16_t qx5 = vshrq_n_u8(qx1, 4);
            uint8x16_t qx6 = vshrq_n_u8(qx0, 6);
            uint8x16_t qx7 = vshrq_n_u8(qx1, 6);

            int8x16_t sqx0 = vreinterpretq_s8_u8(vandq_u8(qx0, m3));
            int8x16_t sqx1 = vreinterpretq_s8_u8(vandq_u8(qx1, m3));
            int8x16_t sqx2 = vreinterpretq_s8_u8(vandq_u8(qx2, m3));
            int8x16_t sqx3 = vreinterpretq_s8_u8(vandq_u8(qx3, m3));
            int8x16_t sqx4 = vreinterpretq_s8_u8(vandq_u8(qx4, m3));
            int8x16_t sqx5 = vreinterpretq_s8_u8(vandq_u8(qx5, m3));
            int8x16_t sqx6 = vreinterpretq_s8_u8(vandq_u8(qx6, m3));
            int8x16_t sqx7 = vreinterpretq_s8_u8(vandq_u8(qx7, m3));

            const int8x16_t qy0 = vld1q_s8(y[i].qs + j*4 +   0);
            const int8x16_t qy1 = vld1q_s8(y[i].qs + j*4 +  16);
            const int8x16_t qy2 = vld1q_s8(y[i].qs + j*4 +  32);
            const int8x16_t qy3 = vld1q_s8(y[i].qs + j*4 +  48);
            const int8x16_t qy4 = vld1q_s8(y[i].qs + j*4 +  64);
            const int8x16_t qy5 = vld1q_s8(y[i].qs + j*4 +  80);
            const int8x16_t qy6 = vld1q_s8(y[i].qs + j*4 +  96);
            const int8x16_t qy7 = vld1q_s8(y[i].qs + j*4 + 112);

#if defined(__ARM_FEATURE_DOTPROD)
            sumi0 = vdotq_s32(sumi0, sqx0, qy0);
            sumi1 = vdotq_s32(sumi1, sqx1, qy1);
            sumi0 = vdotq_s32(sumi0, sqx2, qy2);
            sumi1 = vdotq_s32(sumi1, sqx3, qy3);
            sumi0 = vdotq_s32(sumi0, sqx4, qy4);
            sumi1 = vdotq_s32(sumi1, sqx5, qy5);
            sumi0 = vdotq_s32(sumi0, sqx6, qy6);
            sumi1 = vdotq_s32(sumi1, sqx7, qy7);
#else
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx0), vget_low_s8(qy0));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx0), vget_high_s8(qy0));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx1), vget_low_s8(qy1));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx1), vget_high_s8(qy1));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx2), vget_low_s8(qy2));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx2), vget_high_s8(qy2));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx3), vget_low_s8(qy3));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx3), vget_high_s8(qy3));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx4), vget_low_s8(qy4));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx4), vget_high_s8(qy4));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx5), vget_low_s8(qy5));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx5), vget_high_s8(qy5));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx6), vget_low_s8(qy6));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx6), vget_high_s8(qy6));
            sumi0 = vmlal_s8(sumi0, vget_low_s8(sqx7), vget_low_s8(qy7));
            sumi1 = vmlal_s8(sumi1, vget_high_s8(sqx7), vget_high_s8(qy7));
#endif
        }

        const int16x8_t ysum0 = vld1q_s16(y[i].bsums);
        const int16x8_t ysum1 = vld1q_s16(y[i].bsums + 8);

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;

#if defined(__ARM_FEATURE_DOTPROD)
        sumi0 = vaddq_s32(sumi0, sumi1);
        sumi0 = vsubq_s32(sumi0, vpaddlq_s16(vaddq_s16(ysum0, ysum1)));

        sumf += d * (float) vaddvq_s32(sumi0);
#else
        sumi0 = vaddq_s16(sumi0, sumi1);
        sumi0 = vsubq_s16(sumi0, vaddq_s16(ysum0, ysum1));

        sumf += d * (float) vaddlvq_s16(sumi0);
#endif
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq2_0_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#ifdef __ARM_FEATURE_SVE
    const int vector_length = svcntb()*8;
    const svuint8_t m3s = svdup_n_u8(0x3);
    const svuint32_t m4s = svdup_n_u32(0xF);
    const svint32_t vzero_sv = svdup_n_s32(0);
    svfloat32_t acc_sum = svdup_n_f32(0);
    svbool_t pred_s32 = svptrue_pat_b32(SV_VL4);

    switch (vector_length) {
        case 128:
            for (int i = 0; i < nb; ++i) {
                const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
                svfloat32_t d_broad = svdup_n_f32((float32_t)d);
                const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);
                svfloat32_t dmin_broad = svdup_n_f32((float32_t)dmin);

                const uint8_t * GGML_RESTRICT q2 = x[i].qs;
                const int8_t  * GGML_RESTRICT q8_sv = y[i].qs;
                const uint8_t * GGML_RESTRICT sc = x[i].scales;

                svuint32_t mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc);
                const svint32_t mins_sv_1 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc+4);
                const svint32_t mins_sv_2 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                svint32_t q8sums_sv_1 = svld1sh_s32(svptrue_b32(), y[i].bsums);
                svint32_t q8sums_sv_2 = svld1sh_s32(svptrue_b32(), y[i].bsums+4);

                const svint32_t s0 = svadd_s32_x(svptrue_b32(), svmul_s32_x(svptrue_b32(), mins_sv_1, q8sums_sv_1), svmul_s32_x(svptrue_b32(), mins_sv_2, q8sums_sv_2));

                mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc+8);
                const svint32_t mins_sv_3 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                mins_and_scales_sve = svld1ub_u32(svptrue_b32(), sc+12);
                const svint32_t mins_sv_4 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_b32(), mins_and_scales_sve, 4));

                q8sums_sv_1 = svld1sh_s32(svptrue_b32(), y[i].bsums+8);
                q8sums_sv_2 = svld1sh_s32(svptrue_b32(), y[i].bsums+12);

                svint32_t s1 = svadd_s32_x(svptrue_b32(), svmul_s32_x(svptrue_b32(), mins_sv_3, q8sums_sv_1), svmul_s32_x(svptrue_b32(), mins_sv_4, q8sums_sv_2));

                svfloat32_t temp = svcvt_f32_s32_x(svptrue_b32(), svadd_s32_x(svptrue_b32(), s0, s1));

                acc_sum = svmla_f32_m(svptrue_b32(), acc_sum, temp, dmin_broad);

                svint32_t sumi1 = svdup_n_s32(0);

                {
                    const svuint8_t q2bits_1 = svld1_u8(svptrue_b8(), q2);
                    svint8_t q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_1, m3s));
                    svint8_t q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                    const svint32_t scales_sv = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc), m4s));

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 0));

                    const svuint8_t q2bits_3 = svld1_u8(svptrue_b8(), q2+16);
                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_3, m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 1));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_1, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_3, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv, 3));


                    const svint32_t scales_sv_1 = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc+4), m4s));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_1, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 0));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_3, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 1));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_1, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_3, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_1, 3));

                    //-------------------------------

                    q2 += 32;
                    const svint32_t scales_sv_2 = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc+8), m4s));
                    const svuint8_t q2bits_2 = svld1_u8(svptrue_b8(), q2);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_2, m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 0));

                    const svuint8_t q2bits_4 = svld1_u8(svptrue_b8(), q2+16);
                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), q2bits_4, m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 1));


                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_2, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_4, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_2, 3));


                    const svint32_t scales_sv_3 = svreinterpret_s32_u32(svand_u32_m(svptrue_b32(), svld1ub_u32(svptrue_b32(), sc+12), m4s));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_2, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 0));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_4, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 1));



                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_2, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 2));

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q2bits_4, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                    sumi1 = svmla_s32_m(svptrue_b32(), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), svdup_lane_s32(scales_sv_3, 3));
                }
                acc_sum = svmla_f32_m(svptrue_b32(), acc_sum, svcvt_f32_s32_x(svptrue_b32(), sumi1), d_broad);
            }
            *s = svaddv_f32(svptrue_b32(), acc_sum);
            break;

        case 256:
        case 512:
            for (int i = 0; i < nb; ++i) {
                const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
                svfloat32_t d_broad = svdup_n_f32((float32_t)d);
                const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);
                svfloat32_t dmin_broad = svdup_n_f32((float32_t)dmin);

                const uint8_t * GGML_RESTRICT q2 = x[i].qs;
                const int8_t  * GGML_RESTRICT q8_sv = y[i].qs;
                const uint8_t * GGML_RESTRICT sc = x[i].scales;

                const svuint32_t mins_and_scales_sve = svld1ub_u32(svptrue_pat_b32(SV_VL8), sc); sc += 8;
                const svint32_t scales_sv = svreinterpret_s32_u32(svand_u32_m(svptrue_pat_b32(SV_VL8), mins_and_scales_sve, m4s));
                const svint32_t mins_sv_1 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_pat_b32(SV_VL8), mins_and_scales_sve, 4));
                svint32_t q8sums_sv_1 = svld1sh_s32(svptrue_pat_b32(SV_VL8), y[i].bsums);

                const svuint32_t mins_and_scales_sve_1 = svld1ub_u32(svptrue_pat_b32(SV_VL8), sc);
                const svint32_t scales_sv_1 = svreinterpret_s32_u32(svand_u32_m(svptrue_pat_b32(SV_VL8), mins_and_scales_sve_1, m4s));
                const svint32_t mins_sv_2 = svreinterpret_s32_u32(svlsr_n_u32_x(svptrue_pat_b32(SV_VL8), mins_and_scales_sve_1, 4));

                svint32_t q8sums_sv_2 = svld1sh_s32(svptrue_pat_b32(SV_VL8), y[i].bsums+8);

                svfloat32_t temp = svcvt_f32_s32_x(svptrue_pat_b32(SV_VL8), svadd_s32_x(svptrue_pat_b32(SV_VL8), svmul_s32_x(svptrue_pat_b32(SV_VL8), mins_sv_1, q8sums_sv_1), svmul_s32_x(svptrue_pat_b32(SV_VL8), mins_sv_2, q8sums_sv_2)));

                acc_sum = svmla_f32_m(svptrue_pat_b32(SV_VL8), acc_sum, temp, dmin_broad);

                svint32_t sumi1 = svdup_n_s32(0);

                {
                    const svuint8_t q2bits_1 = svld1_u8(svptrue_pat_b8(SV_VL32), q2);
                    svint8_t q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), q2bits_1, m3s));
                    svint8_t q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    svint32_t scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv, 0), svdup_lane_s32(scales_sv, 1));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_1, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    svint32_t scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv, 2), svdup_lane_s32(scales_sv, 3));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(svdup_n_s32(0), q2bytes_sv, q8bytes_sv), scale_2);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_1, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv, 4), svdup_lane_s32(scales_sv, 5));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_1, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv, 6), svdup_lane_s32(scales_sv, 7));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_2);

                    q2 += 32;

                    const svuint8_t q2bits_2 = svld1_u8(svptrue_pat_b8(SV_VL32), q2);
                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), q2bits_2, m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 0), svdup_lane_s32(scales_sv_1, 1));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_2, 2), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 2), svdup_lane_s32(scales_sv_1, 3));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_2);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_2, 4), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_1 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 4), svdup_lane_s32(scales_sv_1, 5));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_1);

                    q2bytes_sv = svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q2bits_2, 6), m3s));
                    q8bytes_sv = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                    scale_2 = svsel(pred_s32, svdup_lane_s32(scales_sv_1, 6), svdup_lane_s32(scales_sv_1, 7));
                    sumi1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(vzero_sv, q2bytes_sv, q8bytes_sv), scale_2);
                }
                acc_sum = svmla_f32_m(svptrue_pat_b32(SV_VL8), acc_sum, svcvt_f32_s32_x(svptrue_pat_b32(SV_VL8), sumi1), d_broad);
            }
            *s = svaddv_f32(svptrue_pat_b32(SV_VL8), acc_sum);
            break;

        default:
            assert(false && "Unsupported vector length");
            break;
    }

#elif __ARM_NEON
    const uint8x16_t m3 = vdupq_n_u8(0x3);
    const uint8x16_t m4 = vdupq_n_u8(0xF);

    const int32x4_t vzero = vdupq_n_s32(0);

    ggml_int8x16x2_t q2bytes;
    uint8_t aux[16];

    float sum = 0;

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        const uint8_t * GGML_RESTRICT sc = x[i].scales;

        const uint8x16_t mins_and_scales = vld1q_u8(sc);
        const uint8x16_t scales = vandq_u8(mins_and_scales, m4);
        vst1q_u8(aux, scales);

        const uint8x16_t mins = vshrq_n_u8(mins_and_scales, 4);
        const ggml_int16x8x2_t q8sums = ggml_vld1q_s16_x2(y[i].bsums);
        const ggml_int16x8x2_t mins16 = {{vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins))), vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins)))}};
        const int32x4_t s0 = vaddq_s32(vmull_s16(vget_low_s16 (mins16.val[0]), vget_low_s16 (q8sums.val[0])),
                                       vmull_s16(vget_high_s16(mins16.val[0]), vget_high_s16(q8sums.val[0])));
        const int32x4_t s1 = vaddq_s32(vmull_s16(vget_low_s16 (mins16.val[1]), vget_low_s16 (q8sums.val[1])),
                                       vmull_s16(vget_high_s16(mins16.val[1]), vget_high_s16(q8sums.val[1])));
        sum += dmin * vaddvq_s32(vaddq_s32(s0, s1));

        int isum = 0;
        int is = 0;

// We use this macro instead of a function call because for some reason
// the code runs 2-3% slower, even if the function is declared inline
#define MULTIPLY_ACCUM_WITH_SCALE(index)\
        isum += vaddvq_s32(ggml_vdotq_s32(vzero, q2bytes.val[0], q8bytes.val[0])) * aux[is+(index)];\
        isum += vaddvq_s32(ggml_vdotq_s32(vzero, q2bytes.val[1], q8bytes.val[1])) * aux[is+1+(index)];

#define SHIFT_MULTIPLY_ACCUM_WITH_SCALE(shift, index)\
        q8bytes = ggml_vld1q_s8_x2(q8); q8 += 32;\
        q2bytes.val[0] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.val[0], (shift)), m3));\
        q2bytes.val[1] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.val[1], (shift)), m3));\
        MULTIPLY_ACCUM_WITH_SCALE((index));

        for (int j = 0; j < QK_K/128; ++j) {
            const ggml_uint8x16x2_t q2bits = ggml_vld1q_u8_x2(q2); q2 += 32;

            ggml_int8x16x2_t q8bytes = ggml_vld1q_s8_x2(q8); q8 += 32;
            q2bytes.val[0] = vreinterpretq_s8_u8(vandq_u8(q2bits.val[0], m3));
            q2bytes.val[1] = vreinterpretq_s8_u8(vandq_u8(q2bits.val[1], m3));

            MULTIPLY_ACCUM_WITH_SCALE(0);

            SHIFT_MULTIPLY_ACCUM_WITH_SCALE(2, 2);
            SHIFT_MULTIPLY_ACCUM_WITH_SCALE(4, 4);
            SHIFT_MULTIPLY_ACCUM_WITH_SCALE(6, 6);

            is += 8;
        }

        sum += d * isum;
    }

    *s = sum;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q2_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q3_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_FEATURE_SVE)

    uint32_t aux[3];
    uint32_t utmp[4];

    const int8_t m32 = 32;
    const int vector_length = svcntb()*8;
    const svuint8_t m3b_sv = svdup_n_u8(0x3);
    const svint32_t vzero_sv = svdup_n_s32(0);

    const svuint8_t m0_sv = svdup_n_u8(1);
    const svuint8_t m1_sv = svlsl_n_u8_x(svptrue_b8(), m0_sv, 1);
    const svuint8_t m2_sv = svlsl_n_u8_x(svptrue_b8(), m0_sv, 2);
    const svuint8_t m3_sv = svlsl_n_u8_x(svptrue_b8(), m0_sv, 3);

    float sum = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q3_sv = x[i].qs;
        const uint8_t * GGML_RESTRICT qh_sv = x[i].hmask;
        const int8_t  * GGML_RESTRICT q8_sv = y[i].qs;

        // Set up scales
        memcpy(aux, x[i].scales, 12);
        utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
        utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
        utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
        utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);

        int8_t * scale = (int8_t *)utmp;

        for (int j = 0; j < 16; ++j) scale[j] -= m32;

        switch (vector_length) {
            case 128:
                {
                    svuint8_t qhbits_sv_1 = svld1_u8(svptrue_b8(), qh_sv);
                    svuint8_t qhbits_sv_2 = svld1_u8(svptrue_b8(), qh_sv+16);
                    svuint8_t q3h_sv;

                    svint32_t sumi1_1 = svdup_n_s32(0);
                    svint8_t q3bytes_sv;

                    for (int j = 0; j < QK_K/128; ++j) {

                        const svuint8_t q3bits_sv = svld1_u8(svptrue_b8(), q3_sv); q3_sv += 16;
                        const svuint8_t q3bits_sv_1 = svld1_u8(svptrue_b8(), q3_sv); q3_sv += 16;
                        svint8_t q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        svint8_t q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m0_sv, qhbits_sv_1), 2);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), q3bits_sv, m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[0]));

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m0_sv, qhbits_sv_2), 2);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), q3bits_sv_1, m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[1]));

                        q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m1_sv, qhbits_sv_1), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv, 2), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[2]));

                        q3h_sv = svlsl_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m1_sv, qhbits_sv_2), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv_1, 2), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[3]));


                        scale += 4;
                        q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svbic_u8_x(svptrue_b8(), m2_sv, qhbits_sv_1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv, 4), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[0]));

                        q3h_sv = svbic_u8_x(svptrue_b8(), m2_sv, qhbits_sv_2);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv_1, 4), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[1]));


                        q8bytes_1_sv_1 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_b8(), q8_sv); q8_sv += 16;

                        q3h_sv = svlsr_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m3_sv, qhbits_sv_1), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv, 6), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), svdup_n_s32((int32_t)scale[2]));

                        q3h_sv = svlsr_n_u8_x(svptrue_b8(), svbic_u8_x(svptrue_b8(), m3_sv, qhbits_sv_2), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_b8(), svreinterpret_s8_u8(svand_u8_m(svptrue_b8(), svlsr_n_u8_x(svptrue_b8(), q3bits_sv_1, 6), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        sumi1_1 = svmla_s32_m(svptrue_b32(), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), svdup_n_s32((int32_t)scale[3]));

                        if (j == 0) {
                            qhbits_sv_1 = svlsr_n_u8_x(svptrue_b8(), qhbits_sv_1, 4);
                            qhbits_sv_2 = svlsr_n_u8_x(svptrue_b8(), qhbits_sv_2, 4);
                        }

                        scale += 4;
                    }

                    sum += d * (svaddv_s32(svptrue_b32(), sumi1_1));
                } break;
            case 256:
            case 512:
                {
                    svuint8_t qhbits_sv = svld1_u8(svptrue_pat_b8(SV_VL32), qh_sv);
                    svuint8_t q3h_sv;

                    svint32_t sumi1_1 = svdup_n_s32(0);
                    svint8_t q3bytes_sv;

                    for (int j = 0; j < QK_K/128; ++j) {

                        const svuint8_t q3bits_sv = svld1_u8(svptrue_pat_b8(SV_VL32), q3_sv); q3_sv += 32;
                        svint8_t q8bytes_1_sv_1 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;
                        svint8_t q8bytes_1_sv_2 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                        q3h_sv = svlsl_n_u8_x(svptrue_pat_b8(SV_VL32), svbic_u8_x(svptrue_pat_b8(SV_VL32), m0_sv, qhbits_sv), 2);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), q3bits_sv, m3b_sv)), svreinterpret_s8_u8(q3h_sv));


                        svint32_t scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[0]), svdup_n_s32((int32_t)scale[1]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), scale_1);

                        q3h_sv = svlsl_n_u8_x(svptrue_pat_b8(SV_VL32), svbic_u8_x(svptrue_pat_b8(SV_VL32), m1_sv, qhbits_sv), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q3bits_sv, 2), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[2]), svdup_n_s32((int32_t)scale[3]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), scale_1);

                        scale += 4;
                        q8bytes_1_sv_1 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;
                        q8bytes_1_sv_2 = svld1_s8(svptrue_pat_b8(SV_VL32), q8_sv); q8_sv += 32;

                        q3h_sv = svbic_u8_x(svptrue_pat_b8(SV_VL32), m2_sv, qhbits_sv);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q3bits_sv, 4), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[0]), svdup_n_s32((int32_t)scale[1]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_1), scale_1);

                        q3h_sv = svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), svbic_u8_x(svptrue_pat_b8(SV_VL32), m3_sv, qhbits_sv), 1);
                        q3bytes_sv = svsub_s8_x(svptrue_pat_b8(SV_VL32), svreinterpret_s8_u8(svand_u8_m(svptrue_pat_b8(SV_VL32), svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q3bits_sv, 6), m3b_sv)), svreinterpret_s8_u8(q3h_sv));

                        scale_1 = svsel_s32(svptrue_pat_b32(SV_VL4), svdup_n_s32((int32_t)scale[2]), svdup_n_s32((int32_t)scale[3]));
                        sumi1_1 = svmla_s32_m(svptrue_pat_b32(SV_VL8), sumi1_1, svdot_s32(vzero_sv, q3bytes_sv, q8bytes_1_sv_2), scale_1);

                        if (j == 0) {
                            qhbits_sv = svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), qhbits_sv, 4);
                        }

                        scale += 4;
                    }

                    sum += d * (svaddv_s32(svptrue_pat_b32(SV_VL8), sumi1_1));
                } break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }
    }
    *s = sum;

#elif __ARM_NEON

    uint32_t aux[3];
    uint32_t utmp[4];

    const uint8x16_t m3b = vdupq_n_u8(0x3);
    const int32x4_t  vzero = vdupq_n_s32(0);

    const uint8x16_t m0 = vdupq_n_u8(1);
    const uint8x16_t m1 = vshlq_n_u8(m0, 1);
    const uint8x16_t m2 = vshlq_n_u8(m0, 2);
    const uint8x16_t m3 = vshlq_n_u8(m0, 3);
    const int8_t m32 = 32;

    ggml_int8x16x4_t q3bytes;

    float sum = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].hmask;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        ggml_uint8x16x2_t qhbits = ggml_vld1q_u8_x2(qh);

        ggml_uint8x16x4_t q3h;

        int32_t isum = 0;

        // Set up scales
        memcpy(aux, x[i].scales, 12);
        utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
        utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
        utmp[1] = (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4);
        utmp[0] = (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4);

        int8_t * scale = (int8_t *)utmp;
        for (int j = 0; j < 16; ++j) scale[j] -= m32;

        for (int j = 0; j < QK_K/128; ++j) {

            const ggml_uint8x16x2_t q3bits = ggml_vld1q_u8_x2(q3); q3 += 32;
            const ggml_int8x16x4_t q8bytes_1 = ggml_vld1q_s8_x4(q8); q8 += 64;
            const ggml_int8x16x4_t q8bytes_2 = ggml_vld1q_s8_x4(q8); q8 += 64;

            q3h.val[0] = vshlq_n_u8(vbicq_u8(m0, qhbits.val[0]), 2);
            q3h.val[1] = vshlq_n_u8(vbicq_u8(m0, qhbits.val[1]), 2);
            q3h.val[2] = vshlq_n_u8(vbicq_u8(m1, qhbits.val[0]), 1);
            q3h.val[3] = vshlq_n_u8(vbicq_u8(m1, qhbits.val[1]), 1);

            q3bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3bits.val[0], m3b)), vreinterpretq_s8_u8(q3h.val[0]));
            q3bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3bits.val[1], m3b)), vreinterpretq_s8_u8(q3h.val[1]));
            q3bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 2), m3b)), vreinterpretq_s8_u8(q3h.val[2]));
            q3bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 2), m3b)), vreinterpretq_s8_u8(q3h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[0], q8bytes_1.val[0])) * scale[0];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[1], q8bytes_1.val[1])) * scale[1];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[2], q8bytes_1.val[2])) * scale[2];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[3], q8bytes_1.val[3])) * scale[3];

            scale += 4;

            q3h.val[0] = vbicq_u8(m2, qhbits.val[0]);
            q3h.val[1] = vbicq_u8(m2, qhbits.val[1]);
            q3h.val[2] = vshrq_n_u8(vbicq_u8(m3, qhbits.val[0]), 1);
            q3h.val[3] = vshrq_n_u8(vbicq_u8(m3, qhbits.val[1]), 1);

            q3bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 4), m3b)), vreinterpretq_s8_u8(q3h.val[0]));
            q3bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 4), m3b)), vreinterpretq_s8_u8(q3h.val[1]));
            q3bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 6), m3b)), vreinterpretq_s8_u8(q3h.val[2]));
            q3bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 6), m3b)), vreinterpretq_s8_u8(q3h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[0], q8bytes_2.val[0])) * scale[0];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[1], q8bytes_2.val[1])) * scale[1];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[2], q8bytes_2.val[2])) * scale[2];
            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q3bytes.val[3], q8bytes_2.val[3])) * scale[3];

            scale += 4;

            if (j == 0) {
                qhbits.val[0] = vshrq_n_u8(qhbits.val[0], 4);
                qhbits.val[1] = vshrq_n_u8(qhbits.val[1], 4);
            }

        }
        sum += d * isum;

    }

    *s = sum;

#else
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q3_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif

}

#if defined(__aarch64__) || defined(_M_ARM64)

#if defined(__ARM_NEON)
static inline void ggml_arm_q3k_unpack_scales(const uint8_t * GGML_RESTRICT raw, int8_t scales[16]) {
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[3];
    uint32_t utmp[4];
    memcpy(aux, raw, 12);
    utmp[0] = (aux[0] & kmask2)        | (((aux[2] >> 0) & kmask1) << 4);
    utmp[1] = (aux[1] & kmask2)        | (((aux[2] >> 2) & kmask1) << 4);
    utmp[2] = ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4);
    utmp[3] = ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4);
    vst1q_s8(scales, vsubq_s8(vreinterpretq_s8_u32(vld1q_u32(utmp)), vdupq_n_s8(32)));
}

static inline void ggml_arm_q3k_unpack_half(
        const uint8_t * GGML_RESTRICT q3,
        const uint8x16_t qh0, const uint8x16_t qh1,
        int8x16_t out[8]) {
    const uint8x16_t m3b = vdupq_n_u8(0x3);
    const uint8x16_t m0  = vdupq_n_u8(1);
    const uint8x16_t m1  = vdupq_n_u8(2);
    const uint8x16_t m2  = vdupq_n_u8(4);
    const uint8x16_t m3  = vdupq_n_u8(8);

    const ggml_uint8x16x2_t q3bits = ggml_vld1q_u8_x2(q3);

    out[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3bits.val[0], m3b)),
                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh0), 2)));
    out[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3bits.val[1], m3b)),
                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m0, qh1), 2)));
    out[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 2), m3b)),
                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh0), 1)));
    out[3] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 2), m3b)),
                      vreinterpretq_s8_u8(vshlq_n_u8(vbicq_u8(m1, qh1), 1)));
    out[4] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 4), m3b)),
                      vreinterpretq_s8_u8(vbicq_u8(m2, qh0)));
    out[5] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 4), m3b)),
                      vreinterpretq_s8_u8(vbicq_u8(m2, qh1)));
    out[6] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[0], 6), m3b)),
                      vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh0), 1)));
    out[7] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.val[1], 6), m3b)),
                      vreinterpretq_s8_u8(vshrq_n_u8(vbicq_u8(m3, qh1), 1)));
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline int32x4_t ggml_arm_q3k_mmla_16(
        const int8x16_t a0, const int8x16_t a1,
        const int8_t * GGML_RESTRICT y0, const int8_t * GGML_RESTRICT y1) {
    const int8x16_t q8_0 = vld1q_s8(y0);
    const int8x16_t q8_1 = vld1q_s8(y1);
    const int8x16_t b0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(q8_0), vreinterpretq_s64_s8(q8_1)));
    const int8x16_t b1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(q8_0), vreinterpretq_s64_s8(q8_1)));
    return vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0), a1, b1);
}

static void ggml_vec_dot_q3_K_q8_K_rows_2x2_i8mm(
        int nb, const block_q3_K * GGML_RESTRICT x0, const block_q3_K * GGML_RESTRICT x1,
        const block_q8_K * GGML_RESTRICT y0, const block_q8_K * GGML_RESTRICT y1,
        float * out00, float * out01, float * out10, float * out11) {
    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int8_t sc0[16], sc1[16];
        ggml_arm_q3k_unpack_scales(x0[i].scales, sc0);
        ggml_arm_q3k_unpack_scales(x1[i].scales, sc1);

        ggml_uint8x16x2_t qh0 = ggml_vld1q_u8_x2(x0[i].hmask);
        ggml_uint8x16x2_t qh1 = ggml_vld1q_u8_x2(x1[i].hmask);

        int32x4_t isum = vdupq_n_s32(0);
        for (int j = 0; j < 2; ++j) {
            int8x16_t q3_0[8], q3_1[8];
            ggml_arm_q3k_unpack_half(x0[i].qs + j * 32, qh0.val[0], qh0.val[1], q3_0);
            ggml_arm_q3k_unpack_half(x1[i].qs + j * 32, qh1.val[0], qh1.val[1], q3_1);

            const int sg_base = j * 8;
            const int y_base = j * 128;
            for (int g = 0; g < 8; ++g) {
                const int8x16_t a0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(q3_0[g]), vreinterpretq_s64_s8(q3_1[g])));
                const int8x16_t a1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(q3_0[g]), vreinterpretq_s64_s8(q3_1[g])));
                const int32x4_t vsc = vcombine_s32(vdup_n_s32(sc0[sg_base + g]), vdup_n_s32(sc1[sg_base + g]));
                const int off = y_base + g * 16;
                isum = vmlaq_s32(isum, ggml_arm_q3k_mmla_16(a0, a1, y0[i].qs + off, y1[i].qs + off), vsc);
            }

            if (j == 0) {
                qh0.val[0] = vshrq_n_u8(qh0.val[0], 4);
                qh0.val[1] = vshrq_n_u8(qh0.val[1], 4);
                qh1.val[0] = vshrq_n_u8(qh1.val[0], 4);
                qh1.val[1] = vshrq_n_u8(qh1.val[1], 4);
            }
        }

        const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
        const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
        s00 += (y0[i].d * xd0) * vgetq_lane_s32(isum, 0);
        s01 += (y1[i].d * xd0) * vgetq_lane_s32(isum, 1);
        s10 += (y0[i].d * xd1) * vgetq_lane_s32(isum, 2);
        s11 += (y1[i].d * xd1) * vgetq_lane_s32(isum, 3);
    }
    *out00 = s00;
    *out01 = s01;
    *out10 = s10;
    *out11 = s11;
}

static void ggml_vec_dot_q3_K_q8_K_rows_2x4_i8mm(
        int nb, const block_q3_K * GGML_RESTRICT x0, const block_q3_K * GGML_RESTRICT x1,
        const block_q8_K * GGML_RESTRICT y0, const block_q8_K * GGML_RESTRICT y1,
        const block_q8_K * GGML_RESTRICT y2, const block_q8_K * GGML_RESTRICT y3,
        float * out00, float * out01, float * out02, float * out03,
        float * out10, float * out11, float * out12, float * out13,
        int store_c3) {
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int8_t sc0[16], sc1[16];
        ggml_arm_q3k_unpack_scales(x0[i].scales, sc0);
        ggml_arm_q3k_unpack_scales(x1[i].scales, sc1);

        ggml_uint8x16x2_t qh0 = ggml_vld1q_u8_x2(x0[i].hmask);
        ggml_uint8x16x2_t qh1 = ggml_vld1q_u8_x2(x1[i].hmask);

        int32x4_t isum01 = vdupq_n_s32(0);
        int32x4_t isum23 = vdupq_n_s32(0);
        for (int j = 0; j < 2; ++j) {
            int8x16_t q3_0[8], q3_1[8];
            ggml_arm_q3k_unpack_half(x0[i].qs + j * 32, qh0.val[0], qh0.val[1], q3_0);
            ggml_arm_q3k_unpack_half(x1[i].qs + j * 32, qh1.val[0], qh1.val[1], q3_1);

            const int sg_base = j * 8;
            const int y_base = j * 128;
            for (int g = 0; g < 8; ++g) {
                const int8x16_t a0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(q3_0[g]), vreinterpretq_s64_s8(q3_1[g])));
                const int8x16_t a1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(q3_0[g]), vreinterpretq_s64_s8(q3_1[g])));
                const int32x4_t vsc = vcombine_s32(vdup_n_s32(sc0[sg_base + g]), vdup_n_s32(sc1[sg_base + g]));
                const int off = y_base + g * 16;
                isum01 = vmlaq_s32(isum01, ggml_arm_q3k_mmla_16(a0, a1, y0[i].qs + off, y1[i].qs + off), vsc);
                isum23 = vmlaq_s32(isum23, ggml_arm_q3k_mmla_16(a0, a1, y2[i].qs + off, y3[i].qs + off), vsc);
            }

            if (j == 0) {
                qh0.val[0] = vshrq_n_u8(qh0.val[0], 4);
                qh0.val[1] = vshrq_n_u8(qh0.val[1], 4);
                qh1.val[0] = vshrq_n_u8(qh1.val[0], 4);
                qh1.val[1] = vshrq_n_u8(qh1.val[1], 4);
            }
        }

        const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
        const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
        s00 += (y0[i].d * xd0) * vgetq_lane_s32(isum01, 0);
        s01 += (y1[i].d * xd0) * vgetq_lane_s32(isum01, 1);
        s10 += (y0[i].d * xd1) * vgetq_lane_s32(isum01, 2);
        s11 += (y1[i].d * xd1) * vgetq_lane_s32(isum01, 3);
        s02 += (y2[i].d * xd0) * vgetq_lane_s32(isum23, 0);
        s12 += (y2[i].d * xd1) * vgetq_lane_s32(isum23, 2);
        if (store_c3) {
            s03 += (y3[i].d * xd0) * vgetq_lane_s32(isum23, 1);
            s13 += (y3[i].d * xd1) * vgetq_lane_s32(isum23, 3);
        }
    }
    *out00 = s00;
    *out01 = s01;
    *out02 = s02;
    *out10 = s10;
    *out11 = s11;
    *out12 = s12;
    if (store_c3) {
        *out03 = s03;
        *out13 = s13;
    }
}
#endif // defined(__ARM_FEATURE_MATMUL_INT8)

#if defined(_MSC_VER)
#define GGML_ARM_Q3K_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_Q3K_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

GGML_ARM_Q3K_ALWAYS_INLINE void ggml_vec_dot_q3_K_q8_K_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * const y[4], float * const * out, int C) {
    const int32x4_t vzero = vdupq_n_s32(0);
    for (int r = r_start; r < n_rows; ++r) {
        const block_q3_K * GGML_RESTRICT x = (const block_q3_K *)(base + (size_t)r * bx);
        float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int i = 0; i < nb; ++i) {
            int8_t sc[16];
            ggml_arm_q3k_unpack_scales(x[i].scales, sc);
            ggml_uint8x16x2_t qh = ggml_vld1q_u8_x2(x[i].hmask);

            int32x4_t sumi[4];
            for (int c = 0; c < C; ++c) {
                sumi[c] = vzero;
            }
            for (int j = 0; j < 2; ++j) {
                int8x16_t q3[8];
                ggml_arm_q3k_unpack_half(x[i].qs + j * 32, qh.val[0], qh.val[1], q3);
                const int sg_base = j * 8;
                const int y_base = j * 128;
                for (int g = 0; g < 8; ++g) {
                    const int32_t s_val = (int32_t)sc[sg_base + g];
                    const int off = y_base + g * 16;
                    for (int c = 0; c < C; ++c) {
                        const int8x16_t q8 = vld1q_s8(y[c][i].qs + off);
                        sumi[c] = vmlaq_n_s32(sumi[c], ggml_vdotq_s32(vzero, q3[g], q8), s_val);
                    }
                }
                if (j == 0) {
                    qh.val[0] = vshrq_n_u8(qh.val[0], 4);
                    qh.val[1] = vshrq_n_u8(qh.val[1], 4);
                }
            }
            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            for (int c = 0; c < C; ++c) {
                sum[c] += (y[c][i].d * xd) * vaddvq_s32(sumi[c]);
            }
        }
        for (int c = 0; c < C; ++c) {
            out[c][r] = sum[c];
        }
    }
}

static void ggml_vec_dot_q3_K_q8_K_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * const y[4], float * const * out) {
    ggml_vec_dot_q3_K_q8_K_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, y, out, 2);
}

static void ggml_vec_dot_q3_K_q8_K_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * const y[4], float * const * out) {
    ggml_vec_dot_q3_K_q8_K_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, y, out, 3);
}

static void ggml_vec_dot_q3_K_q8_K_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * const y[4], float * const * out) {
    ggml_vec_dot_q3_K_q8_K_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, y, out, 4);
}
#undef GGML_ARM_Q3K_ALWAYS_INLINE
#endif // defined(__ARM_NEON)

void ggml_vec_dot_q3_K_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
    const int nb = n / QK_K;
    int r = 0;
#if defined(__ARM_NEON)
    const block_q8_K * y[4] = { NULL, NULL, NULL, NULL };
    for (int c = 0; c < n_cols; ++c) {
        y[c] = (const block_q8_K *)vy[c];
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (n_cols == 4 || n_cols == 3) {
        const block_q8_K * y3 = (n_cols == 4) ? y[3] : y[2];
        const int store_c3 = (n_cols == 4);
        for (; r + 1 < n_rows; r += 2) {
            const block_q3_K * x0 = (const block_q3_K *)((const char *)vx + (size_t)(r + 0) * bx);
            const block_q3_K * x1 = (const block_q3_K *)((const char *)vx + (size_t)(r + 1) * bx);
            ggml_vec_dot_q3_K_q8_K_rows_2x4_i8mm(
                    nb, x0, x1, y[0], y[1], y[2], y3,
                    &out[0][r + 0], &out[1][r + 0], &out[2][r + 0], store_c3 ? &out[3][r + 0] : NULL,
                    &out[0][r + 1], &out[1][r + 1], &out[2][r + 1], store_c3 ? &out[3][r + 1] : NULL,
                    store_c3);
        }
    } else if (n_cols == 2) {
        for (; r + 1 < n_rows; r += 2) {
            const block_q3_K * x0 = (const block_q3_K *)((const char *)vx + (size_t)(r + 0) * bx);
            const block_q3_K * x1 = (const block_q3_K *)((const char *)vx + (size_t)(r + 1) * bx);
            ggml_vec_dot_q3_K_q8_K_rows_2x2_i8mm(
                    nb, x0, x1, y[0], y[1],
                    &out[0][r + 0], &out[1][r + 0],
                    &out[0][r + 1], &out[1][r + 1]);
        }
    }
#endif // defined(__ARM_FEATURE_MATMUL_INT8)
    if (n_cols >= 2) {
        if (r < n_rows) {
            if (n_cols == 2) {
                ggml_vec_dot_q3_K_q8_K_rows_1x2_neon(nb, r, n_rows, (const uint8_t *)vx, bx, y, out);
            } else if (n_cols == 3) {
                ggml_vec_dot_q3_K_q8_K_rows_1x3_neon(nb, r, n_rows, (const uint8_t *)vx, bx, y, out);
            } else {
                ggml_vec_dot_q3_K_q8_K_rows_1x4_neon(nb, r, n_rows, (const uint8_t *)vx, bx, y, out);
            }
        }
        return;
    }
#endif // defined(__ARM_NEON)
    UNUSED(nb);
    for (; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_q3_K_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
}

#endif // defined(__aarch64__) || defined(_M_ARM64)

#ifdef __ARM_FEATURE_SVE
static inline svuint32_t ggml_decode_q4scales_and_mins_for_mmla(const uint32_t * vx_scales) {
    const svbool_t pg_all   = svptrue_pat_b32(SV_VL4);
    const svbool_t pg_false = svpfalse_b();            // 0x0000
    const svbool_t pg_lo_8  = svwhilelt_b8_s32(0,  8); // 0x00ff
    const svbool_t pg_odd   = svzip1_b32(pg_false, pg_lo_8);

    svuint32_t vutmp_hi, vutmp_lo;
    svuint32_t vx01 = svld1_u32(pg_lo_8, vx_scales);
    vutmp_hi = svzip1_u32(vx01, vx01);
    vutmp_hi = svlsr_n_u32_m(pg_odd, vutmp_hi, 2);
    vutmp_hi = svreinterpret_u32_u64(svand_n_u64_x(pg_all, svreinterpret_u64_u32(vutmp_hi), UINT64_C(0x303030303f3f3f3f)));
    const svuint32_t vx2 = svdup_u32(vx_scales[2]);
    vutmp_lo = svlsr_u32_x(pg_all, vx2, svreinterpret_u32_s32(svindex_s32(-2, 2)));
    vutmp_lo = svand_n_u32_z(pg_odd, vutmp_lo, UINT32_C(0x0f0f0f0f));
    svuint32_t vutmp = svorr_u32_z(pg_all, vutmp_hi, vutmp_lo);
    return vutmp;
}
#endif

void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#ifdef __ARM_FEATURE_MATMUL_INT8
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];
#ifdef __ARM_FEATURE_SVE
    const int vector_length = ggml_cpu_get_sve_cnt()*8;
#endif

#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        svbool_t pg32_2 = svptrue_pat_b32(SV_VL2);

        const block_q4_K * GGML_RESTRICT vx0 = vx;
        const block_q8_K * GGML_RESTRICT vy0 = vy;
        const block_q4_K * GGML_RESTRICT vx1 = (const block_q4_K *) ((const uint8_t*)vx + bx);
        const block_q8_K * GGML_RESTRICT vy1 = (const block_q8_K *) ((const uint8_t*)vy + by);

        union {
            uint32_t u32[8];
            uint64_t u64[4];
        } new_utmp;

        svfloat32_t sumf1 = svdup_n_f32(0);

        switch (vector_length) {
            case 128:
                {
                    svbool_t pg_false = svpfalse_b();
                    svbool_t pg_lo_8  = svwhilelt_b8_s32(0,  8);
                    svbool_t vmins_mask1= svzip1_b32(pg_lo_8, pg_false);
                    svbool_t vmins_mask2 = svzip1_b32(pg_false, pg_lo_8);
                    svbool_t pg128_all  = svptrue_pat_b8(SV_VL16);
                    for (int i = 0; i < nb; ++i) {
                        svfloat32_t vy_d = svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d));
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat32_t svsuper_block_scales = svmul_f32_x(pg128_all, vy_d, vx_d);
                        svfloat32_t vx_dmins = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].dmin)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].dmin)));
                        svfloat32_t vy_dmins = svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d));
                        svfloat32_t svdmins = svmul_n_f32_x(pg128_all, svmul_f32_x(pg128_all, vy_dmins, vx_dmins), -1);
                        const uint8_t * GGML_RESTRICT q4_0 = vx0[i].qs;
                        const int8_t  * GGML_RESTRICT q8_0 = vy0[i].qs;
                        const uint8_t * GGML_RESTRICT q4_1 = vx1[i].qs;
                        const int8_t  * GGML_RESTRICT q8_1 = vy1[i].qs;
                        svint16_t lo = svld1_s16(pg128_all, vy0[i].bsums + 0);
                        svint16_t hi = svld1_s16(pg128_all, vy0[i].bsums + 8);
                        svint16_t sum_tmp1 = svuzp1_s16(lo, hi);
                        svint16_t sum_tmp2 = svuzp2_s16(lo, hi);
                        svint16_t svq8sums_0 = svadd_s16_x(pg128_all, sum_tmp1, sum_tmp2);
                        lo = svld1_s16(pg128_all, vy1[i].bsums + 0);
                        hi = svld1_s16(pg128_all, vy1[i].bsums + 8);
                        sum_tmp1 = svuzp1(lo, hi);
                        sum_tmp2 = svuzp2(lo, hi);
                        svint16_t svq8sums_1 = svadd_s16_x(pg128_all, sum_tmp1, sum_tmp2);
                        svuint32_t decoded_scales0 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx0[i].scales);
                        svuint32_t decoded_scales1 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx1[i].scales);
                        svuint32x2_t decoded_scales = svcreate2_u32(decoded_scales0, decoded_scales1);
                        svst2_u32(pg128_all, new_utmp.u32, decoded_scales);
                        svint16_t svmins8_0 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u32(svuzp1_u32(svld1_u32(vmins_mask1, new_utmp.u32+4), svdup_n_u32(0)))));
                        svint16_t svmins8_1 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u32(svuzp2_u32(svld1_u32(vmins_mask2, new_utmp.u32+4), svdup_n_u32(0)))));
                        svint32_t svsumfs_tmp1 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_0, svmins8_0));
                        svint32_t svsumfs_tmp2 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_0, svmins8_1));
                        svint32_t svsumfs_tmp3 = svtrn1_s32(svsumfs_tmp1, svsumfs_tmp2);
                        svint32_t svsumfs_tmp4 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_1, svmins8_0));
                        svint32_t svsumfs_tmp5 = svreinterpret_s32_s64(svdot_s64(svdup_n_s64(0), svq8sums_1, svmins8_1));
                        svint32_t svsumfs_tmp6 = svtrn1_s32(svsumfs_tmp4, svsumfs_tmp5);
                        svint32_t svsumfs_tmp7 = svreinterpret_s32_s64(svtrn2_s64(svreinterpret_s64_s32(svsumfs_tmp3), svreinterpret_s64_s32(svsumfs_tmp6)));
                        svint32_t svsumfs_tmp8 = svreinterpret_s32_s64(svtrn1_s64(svreinterpret_s64_s32(svsumfs_tmp3), svreinterpret_s64_s32(svsumfs_tmp6)));
                        svint32_t svsumfs_tmp = svadd_s32_x(pg128_all, svsumfs_tmp7, svsumfs_tmp8);
                        svint32_t svscales, sumi1, sumi2;
                        svint32_t acc_sumif1 = svdup_n_s32(0);
                        svint32_t acc_sumif2 = svdup_n_s32(0);
                        svint8_t q4bytes_0_l, q4bytes_0_h, q4bytes_1_l, q4bytes_1_h, l0, l1, l2, l3,
                                 q8bytes_0_h, q8bytes_0_l, q8bytes_1_h, q8bytes_1_l, r0, r1, r2, r3;
#pragma GCC unroll 1
                        for (int j = 0; j < QK_K/64; ++j) {
                            q4bytes_0_l = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0), 0xf));
                            q4bytes_1_l = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1), 0xf));
                            q4bytes_0_h = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0+16), 0xf));
                            q4bytes_1_h = svreinterpret_s8_u8(svand_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1+16), 0xf));
                            l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            l3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            q8bytes_0_h = svld1_s8(pg128_all, q8_0);
                            q8bytes_1_h = svld1_s8(pg128_all, q8_1);
                            q8bytes_0_l = svld1_s8(pg128_all, q8_0+16);
                            q8bytes_1_l = svld1_s8(pg128_all, q8_1+16);
                            r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            r3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            sumi1 = svmmla_s32(svmmla_s32(svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1), r2, l2), r3, l3);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg128_all, svlsl_n_u32_x(pg128_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-1)), 24));
                            acc_sumif1 = svmla_s32_x(pg128_all, acc_sumif1, svscales, sumi1);

                            q4bytes_0_l = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0), 4));
                            q4bytes_1_l = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1), 4));
                            q4bytes_0_h = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_0+16), 4));
                            q4bytes_1_h = svreinterpret_s8_u8(svlsr_n_u8_x(pg128_all, svld1_u8(pg128_all, q4_1+16), 4));
                            l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_l), svreinterpret_s64_s8(q4bytes_1_l)));
                            l2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            l3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q4bytes_0_h), svreinterpret_s64_s8(q4bytes_1_h)));
                            q8bytes_0_h = svld1_s8(pg128_all, q8_0+32);
                            q8bytes_1_h = svld1_s8(pg128_all, q8_1+32);
                            q8bytes_0_l = svld1_s8(pg128_all, q8_0+48);
                            q8bytes_1_l = svld1_s8(pg128_all, q8_1+48);
                            r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_h), svreinterpret_s64_s8(q8bytes_1_h)));
                            r2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            r3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0_l), svreinterpret_s64_s8(q8bytes_1_l)));
                            sumi2 = svmmla_s32(svmmla_s32(svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1), r2, l2), r3, l3);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg128_all, svlsl_n_u32_x(pg128_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-2)), 24));
                            acc_sumif2 = svmla_s32_x(pg128_all, acc_sumif2, svscales, sumi2);
                            q4_0 += 32; q4_1 += 32; q8_0 += 64; q8_1 += 64;
                        }
                        sumf1 = svmla_f32_x(pg128_all,
                                svmla_f32_x(pg128_all,
                                    sumf1,
                                    svcvt_f32_x(pg128_all,
                                        svadd_s32_x(pg128_all, acc_sumif1, acc_sumif2)),
                                    svsuper_block_scales),
                                svdmins,
                                svcvt_f32_s32_x(pg128_all, svsumfs_tmp));
                    }  //end of for nb
                } // end of case 128
                break;
            case 256:
            case 512:
                {
                    const svbool_t pg32_4 = svptrue_pat_b32(SV_VL4);
                    const svbool_t pg8_16 = svptrue_pat_b8(SV_VL16);
                    const svbool_t pg256_all = svptrue_pat_b8(SV_ALL);
                    for (int i = 0; i < nb; ++i) {
                        const uint8_t * GGML_RESTRICT q4_0 = vx0[i].qs;
                        const int8_t  * GGML_RESTRICT q8_0 = vy0[i].qs;
                        const uint8_t * GGML_RESTRICT q4_1 = vx1[i].qs;
                        const int8_t  * GGML_RESTRICT q8_1 = vy1[i].qs;
                        svint32_t svscales, sumi1, sumi2;
                        svint32_t acc_sumif1 = svdup_n_s32(0);
                        svint32_t acc_sumif2 = svdup_n_s32(0);
                        svint8_t l0, l1, l2, l3, r0, r1, r2, r3;
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat64_t vy_d_tmp = svreinterpret_f64_f32(svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d)));
                        svfloat32_t vy_d = svreinterpret_f32_f64(svuzp1_f64(vy_d_tmp, vy_d_tmp));
                        svfloat32_t svsuper_block_scales = svmul_f32_z(pg32_4, vy_d, vx_d);
                        svfloat32_t vx_dmins = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].dmin)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].dmin)));
                        svfloat64_t vy_dmins_tmp = svreinterpret_f64_f32(svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d)));
                        svfloat32_t vy_dmins = svreinterpret_f32_f64(svuzp1_f64(vy_dmins_tmp, vy_dmins_tmp));
                        svfloat32_t svdmins = svmul_n_f32_x(pg32_4, svmul_f32_x(pg32_4, vx_dmins, vy_dmins), -1);
                        svint16_t rc1 = svuzp1_s16(svld1_s16(pg256_all, vy0[i].bsums), svld1_s16(pg256_all, vy1[i].bsums));
                        svint16_t rc2 = svuzp2_s16(svld1_s16(pg256_all, vy0[i].bsums), svld1_s16(pg256_all, vy1[i].bsums));
                        svint16_t svq8sums = svadd_s16_x(pg256_all, rc1, rc2);
                        svuint32_t decoded_scales0 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx0[i].scales);
                        svuint32_t decoded_scales1 = ggml_decode_q4scales_and_mins_for_mmla((const uint32_t *)vx1[i].scales);
                        svuint32x2_t decoded_scales = svcreate2_u32(decoded_scales0, decoded_scales1);
                        svst2_u32(pg8_16, new_utmp.u32, decoded_scales);
                        svint16_t new_svq8sums_0 = svreinterpret_s16_u64(svtrn1_u64(svreinterpret_u64_s16(svq8sums), svreinterpret_u64_s16(svq8sums)));
                        svint16_t new_svq8sums_1 = svreinterpret_s16_u64(svtrn2_u64(svreinterpret_u64_s16(svq8sums), svreinterpret_u64_s16(svq8sums)));
                        svuint64_t new_mins_0 = svdup_u64(new_utmp.u64[2]);
                        svuint64_t new_mins_1 = svdup_u64(new_utmp.u64[3]);
                        svint16_t new_svmins8_0 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u64(new_mins_0)));
                        svint16_t new_svmins8_1 = svreinterpret_s16_u16(svunpklo_u16(svreinterpret_u8_u64(new_mins_1)));
                        svint64_t dot_prod_0 = svdot_s64(svdup_s64(0), new_svmins8_0, new_svq8sums_0);
                        svint64_t dot_prod_1 = svdot_s64(dot_prod_0, new_svmins8_1, new_svq8sums_1);
                        svfloat32_t converted_dot_prod_1 = svcvt_f32_s64_x(pg256_all, dot_prod_1);
                        svfloat32_t svsumfs_tmp = svuzp1_f32(converted_dot_prod_1, converted_dot_prod_1);

#pragma GCC unroll 1
                        for (int j = 0; j < QK_K/64; ++j) {
                            svuint8_t q4bytes_0 = svand_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_0), 0xf);
                            svuint8_t q4bytes_1 = svand_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_1), 0xf);
                            svuint8_t q4bytes_2 = svlsr_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_0), 4);
                            svuint8_t q4bytes_3 = svlsr_n_u8_x(pg256_all, svld1_u8(pg256_all, q4_1), 4);
                            l0 = svreinterpret_s8_u64(svzip1_u64(svreinterpret_u64_u8(q4bytes_0), svreinterpret_u64_u8(q4bytes_1)));
                            l1 = svreinterpret_s8_u64(svzip2_u64(svreinterpret_u64_u8(q4bytes_0), svreinterpret_u64_u8(q4bytes_1)));
                            l2 = svreinterpret_s8_u64(svzip1_u64(svreinterpret_u64_u8(q4bytes_2), svreinterpret_u64_u8(q4bytes_3)));
                            l3 = svreinterpret_s8_u64(svzip2_u64(svreinterpret_u64_u8(q4bytes_2), svreinterpret_u64_u8(q4bytes_3)));
                            svint8_t q8bytes_0 = svld1_s8(pg256_all, q8_0);
                            svint8_t q8bytes_1 = svld1_s8(pg256_all, q8_1);
                            svint8_t q8bytes_2 = svld1_s8(pg256_all, q8_0+32);
                            svint8_t q8bytes_3 = svld1_s8(pg256_all, q8_1+32);
                            r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                            r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                            r2 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_2), svreinterpret_s64_s8(q8bytes_3)));
                            r3 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_2), svreinterpret_s64_s8(q8bytes_3)));
                            sumi1 = svmmla(svmmla(svdup_n_s32(0), r0, l0), r1, l1);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg256_all, svlsl_n_u32_x(pg256_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-1)), 24));
                            acc_sumif1 = svmla_s32_x(pg256_all, acc_sumif1, svscales, sumi1);
                            sumi2 = svmmla(svmmla(svdup_n_s32(0), r2, l2), r3, l3);
                            svscales = svreinterpret_s32_u32(svlsr_n_u32_x(pg256_all, svlsl_n_u32_x(pg256_all, svreinterpret_u32_u64(svdup_n_u64(new_utmp.u64[j/2])), 8*(4-2*(j%2)-2)), 24));
                            acc_sumif2 = svmla_s32_x(pg256_all, acc_sumif2, svscales, sumi2);
                            q4_0 += 32; q4_1 += 32; q8_0 += 64; q8_1 += 64;
                        }
                        svint32_t acc_sumif = svadd_s32_x(pg256_all, acc_sumif1, acc_sumif2);
                        svint32_t swap_acc_sumif = svext_s32(acc_sumif, acc_sumif, 4);
                        acc_sumif = svadd_s32_x(pg32_4, acc_sumif, swap_acc_sumif);
                        sumf1 = svmla_f32_x(pg32_4,
                                svmla_f32_x(pg32_4,
                                    sumf1,
                                    svcvt_f32_x(pg32_4, acc_sumif),
                                    svsuper_block_scales),
                                svdmins,
                                svsumfs_tmp);
                    } // end of for nb
                } // end of case 256-512
                break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }

        svst1_f32(pg32_2, s, sumf1);
        svst1_f32(pg32_2, s + bs, svreinterpret_f32_u8(svext_u8(svreinterpret_u8_f32(sumf1), svdup_n_u8(0), 8)));

        return;
    }
#elif defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q4_K * GGML_RESTRICT x0 = x;
        const block_q4_K * GGML_RESTRICT x1 = (const block_q4_K *) ((const uint8_t *)vx + bx);
        const block_q8_K * GGML_RESTRICT y0 = y;
        const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *) ((const uint8_t *)vy + by);

        const uint8x16_t m4b = vdupq_n_u8(0x0f);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i, ++x0, ++x1, ++y0, ++y1) {
            const uint8_t * GGML_RESTRICT qx0 = x0->qs;
            const uint8_t * GGML_RESTRICT qx1 = x1->qs;
            const  int8_t * GGML_RESTRICT qy0 = y0->qs;
            const  int8_t * GGML_RESTRICT qy1 = y1->qs;

            // decode scales and mins
            int8_t x0_scales[8], x1_scales[8];
            int16x8_t x0_mins, x1_mins;
            {
                uint32_t scales_mins[3];
                memcpy(scales_mins, x0->scales, 12);
                const uint32_t mins_0_3 = scales_mins[1] & kmask1;
                const uint32_t mins_4_7 = ((scales_mins[2] >> 4) & kmask2) | (((scales_mins[1] >> 6) & kmask3) << 4);
                const uint32x2_t mins = {mins_0_3, mins_4_7};
                x0_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins)));
                uint32_t scales[2];
                scales[0] = scales_mins[0] & kmask1; // scales 0~3
                scales[1] = (scales_mins[2] & kmask2) | (((scales_mins[0] >> 6) & kmask3) << 4); // scales 4~7
                memcpy(x0_scales, scales, 8);
            }
            {
                uint32_t scales_mins[3];
                memcpy(scales_mins, x1->scales, 12);
                const uint32_t mins_0_3 = scales_mins[1] & kmask1;
                const uint32_t mins_4_7 = ((scales_mins[2] >> 4) & kmask2) | (((scales_mins[1] >> 6) & kmask3) << 4);
                const uint32x2_t mins = {mins_0_3, mins_4_7};
                x1_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins)));
                uint32_t scales[2];
                scales[0] = scales_mins[0] & kmask1; // scales 0~3
                scales[1] = (scales_mins[2] & kmask2) | (((scales_mins[0] >> 6) & kmask3) << 4); // scales 4~7
                memcpy(x1_scales, scales, 8);
            }

            int32x4_t visum = {0};

            // process 64 data points per iteration, totally 256 data points
            for (int j = 0; j < QK_K / 64; ++j, qx0 += 32, qx1 += 32, qy0 += 64, qy1 += 64) {
                const int8x16x4_t vy0 = vld1q_s8_x4(qy0);
                const int8x16x4_t vy1 = vld1q_s8_x4(qy1);

                int8x16_t vx0[4], vx1[4];
                {
                    const uint8x16x2_t vv = vld1q_u8_x2(qx0);
                    vx0[0] = vreinterpretq_s8_u8(vandq_u8(vv.val[0], m4b));
                    vx0[1] = vreinterpretq_s8_u8(vandq_u8(vv.val[1], m4b));
                    vx0[2] = vreinterpretq_s8_u8(vshrq_n_u8(vv.val[0], 4));
                    vx0[3] = vreinterpretq_s8_u8(vshrq_n_u8(vv.val[1], 4));
                }
                {
                    const uint8x16x2_t vv = vld1q_u8_x2(qx1);
                    vx1[0] = vreinterpretq_s8_u8(vandq_u8(vv.val[0], m4b));
                    vx1[1] = vreinterpretq_s8_u8(vandq_u8(vv.val[1], m4b));
                    vx1[2] = vreinterpretq_s8_u8(vshrq_n_u8(vv.val[0], 4));
                    vx1[3] = vreinterpretq_s8_u8(vshrq_n_u8(vv.val[1], 4));
                }

                // process 32 data points (share same block scale) per iteration
                for (int k = 0; k < 2; ++k) {
                    const int blk = j * 2 + k;
                    const int32x4_t block_scale = {
                        x0_scales[blk],
                        x0_scales[blk],
                        x1_scales[blk],
                        x1_scales[blk],
                    };

                    int32x4_t vr = {0};
                    for (int l = 0; l < 2; ++l) {
                        const int idx = k * 2 + l;
                        const int64x2_t vx0_s64 = vreinterpretq_s64_s8(vx0[idx]);
                        const int64x2_t vx1_s64 = vreinterpretq_s64_s8(vx1[idx]);
                        const int64x2_t vy0_s64 = vreinterpretq_s64_s8(vy0.val[idx]);
                        const int64x2_t vy1_s64 = vreinterpretq_s64_s8(vy1.val[idx]);
                        const int8x16_t vx_l = vreinterpretq_s8_s64(vzip1q_s64(vx0_s64, vx1_s64));
                        const int8x16_t vx_h = vreinterpretq_s8_s64(vzip2q_s64(vx0_s64, vx1_s64));
                        const int8x16_t vy_l = vreinterpretq_s8_s64(vzip1q_s64(vy0_s64, vy1_s64));
                        const int8x16_t vy_h = vreinterpretq_s8_s64(vzip2q_s64(vy0_s64, vy1_s64));
                        vr = vmmlaq_s32(vr, vx_l, vy_l);
                        vr = vmmlaq_s32(vr, vx_h, vy_h);
                    }
                    // apply block scale, will NOT overflow
                    // block_scale * sum_256(int4*int8) <= 2^(8+8+4+8) = 28 bits
                    visum = vmlaq_s32(visum, vr, block_scale);
                }
            }

            // adjust bias, apply superblock scale
            {
                int32_t bias[4];
                // no obvious uplift from sve sdot-16, just use neon mul add
                const int16x8_t y0_sums = vpaddq_s16(vld1q_s16(y0->bsums), vld1q_s16(y0->bsums+8));
                const int16x8_t y1_sums = vpaddq_s16(vld1q_s16(y1->bsums), vld1q_s16(y1->bsums+8));
                bias[0] = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x0_mins)),
                                               vmull_s16(vget_high_s16(y0_sums), vget_high_s16(x0_mins))));
                bias[1] = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x0_mins)),
                                               vmull_s16(vget_high_s16(y1_sums), vget_high_s16(x0_mins))));
                bias[2] = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(y0_sums), vget_low_s16(x1_mins)),
                                               vmull_s16(vget_high_s16(y0_sums), vget_high_s16(x1_mins))));
                bias[3] = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(y1_sums), vget_low_s16(x1_mins)),
                                               vmull_s16(vget_high_s16(y1_sums), vget_high_s16(x1_mins))));
                const float32x4_t dmins = {
                    GGML_CPU_FP16_TO_FP32(x0->dmin) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x0->dmin) * y1->d,
                    GGML_CPU_FP16_TO_FP32(x1->dmin) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x1->dmin) * y1->d,
                };
                vfsum = vmlsq_f32(vfsum, vcvtq_f32_s32(vld1q_s32(bias)), dmins);

                const float32x4_t superblock_scale = {
                    GGML_CPU_FP16_TO_FP32(x0->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x0->d) * y1->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y1->d,
                };
                vfsum = vmlaq_f32(vfsum, vcvtq_f32_s32(visum), superblock_scale);
            }
        }

        // vfsum = ABCD -> ACBD
        // AC -> s, BD -> (s+bs)
        vfsum = vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2));
        vst1_f32(s,      vget_low_f32 (vfsum));
        vst1_f32(s + bs, vget_high_f32(vfsum));

        return;
    }
#endif

#ifdef __ARM_FEATURE_SVE
    float sumf = 0;
    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));

        memcpy(utmp, x[i].scales, K_SCALE_SIZE);

        uint32x2_t mins8 = { 0 };
        mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);

        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[0] &= kmask1;

        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16 (q8sums), vget_low_s16 (mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        sumf -= dmin * vaddvq_s32(prod);

        const uint8_t * scales = (const uint8_t *)utmp;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const svuint8_t m4b = svdup_n_u8(0xf);
        const svint32_t mzero = svdup_n_s32(0);
        svint32_t sumi1 = svdup_n_s32(0);
        svint32_t sumi1_1 = svdup_n_s32(0);
        svint32_t sumi1_2 = svdup_n_s32(0);
        svint32_t sumi2 = svdup_n_s32(0);
        svint32_t sumi2_1 = svdup_n_s32(0);
        svint32_t sumi2_2 = svdup_n_s32(0);
        switch (vector_length) {
            case 128:
                {
                    for (int j = 0; j < QK_K/64; ++j) {
                        svint8_t q4bytes = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4), m4b));
                        svint8_t q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi1_1 = svmla_n_s32_x(svptrue_b32(), sumi1_1, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+0]);
                        q4bytes = svreinterpret_s8_u8(svand_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4+16), m4b));
                        q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi1_2 = svmla_n_s32_x(svptrue_b32(), sumi1_2, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+0]);

                        q4bytes = svreinterpret_s8_u8(svlsr_n_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4), 4));
                        q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi2_1 = svmla_n_s32_x(svptrue_b32(), sumi2_1, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+1]);
                        q4bytes = svreinterpret_s8_u8(svlsr_n_u8_x(svptrue_b8(), svld1_u8(svptrue_b8(), q4+16), 4));
                        q8bytes = svld1_s8(svptrue_b8(), q8); q8 += 16;
                        sumi2_2 = svmla_n_s32_x(svptrue_b32(), sumi2_2, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+1]);
                        q4 += 32;
                    }
                    sumi1 = svadd_s32_x(svptrue_b32(), sumi1_1, sumi1_2);
                    sumi2 = svadd_s32_x(svptrue_b32(), sumi2_1, sumi2_2);
                    sumf += d * (svaddv_s32(svptrue_b32(), svadd_s32_x(svptrue_b32(), sumi1, sumi2)));
                } break;
            case 256:
            case 512:
                {
                    for (int j = 0; j < QK_K/64; ++j) {
                        const svuint8_t q4bits  = svld1_u8(svptrue_pat_b8(SV_VL32), q4); q4 += 32;
                        svint8_t q4bytes = svreinterpret_s8_u8(svand_u8_x(svptrue_pat_b8(SV_VL32), q4bits, m4b));
                        svint8_t q8bytes = svld1_s8(svptrue_pat_b8(SV_VL32), q8); q8 += 32;
                        sumi1 = svmla_n_s32_x(svptrue_pat_b32(SV_VL8), sumi1, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+0]);

                        q4bytes = svreinterpret_s8_u8(svlsr_n_u8_x(svptrue_pat_b8(SV_VL32), q4bits, 4));
                        q8bytes = svld1_s8(svptrue_pat_b8(SV_VL32), q8); q8 += 32;
                        sumi2 = svmla_n_s32_x(svptrue_pat_b32(SV_VL8), sumi2, svdot_s32(mzero, q4bytes, q8bytes), scales[2*j+1]);
                    }
                    sumf += d * (svaddv_s32(svptrue_pat_b32(SV_VL8), svadd_s32_x(svptrue_pat_b32(SV_VL8), sumi1, sumi2)));
                } break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }
    }
    *s = sumf;
#elif defined __ARM_NEON
    const uint8x16_t m4b = vdupq_n_u8(0xf);
    const int32x4_t mzero = vdupq_n_s32(0);

    ggml_int8x16x2_t q4bytes;
    ggml_int8x16x2_t q8bytes;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));

        memcpy(utmp, x[i].scales, 12);

        uint32x2_t mins8 = { 0 };
        mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);

        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[0] &= kmask1;

        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16 (q8sums), vget_low_s16 (mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        sumf -= dmin * vaddvq_s32(prod);

        const uint8_t * scales = (const uint8_t *)utmp;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        int32_t sumi1 = 0;
        int32_t sumi2 = 0;

        for (int j = 0; j < QK_K/64; ++j) {
            const ggml_uint8x16x2_t q4bits = ggml_vld1q_u8_x2(q4); q4 += 32;

            q8bytes = ggml_vld1q_s8_x2(q8); q8 += 32;
            q4bytes.val[0] = vreinterpretq_s8_u8(vandq_u8  (q4bits.val[0], m4b));
            q4bytes.val[1] = vreinterpretq_s8_u8(vandq_u8  (q4bits.val[1], m4b));

            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(mzero, q4bytes.val[0], q8bytes.val[0]), q4bytes.val[1], q8bytes.val[1]);
            sumi1 += vaddvq_s32(p1) * scales[2*j+0];

            q8bytes = ggml_vld1q_s8_x2(q8); q8 += 32;
            q4bytes.val[0] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[0], 4));
            q4bytes.val[1] = vreinterpretq_s8_u8(vshrq_n_u8(q4bits.val[1], 4));

            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(mzero, q4bytes.val[0], q8bytes.val[0]), q4bytes.val[1], q8bytes.val[1]);

            sumi2 += vaddvq_s32(p2) * scales[2*j+1];
        }

        sumf += d * (sumi1 + sumi2);

    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(kmask3);
    UNUSED(utmp);
    ggml_vec_dot_q4_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__GNUC__) || defined(__clang__)
#define GGML_ARM_Q4K_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define GGML_ARM_Q4K_NOINLINE __declspec(noinline)
#else
#define GGML_ARM_Q4K_NOINLINE
#endif

#if defined(__ARM_NEON)
static inline void ggml_arm_q4_K_decode_scales_mins(
        const uint8_t * GGML_RESTRICT raw_scales,
        uint8_t scales[8], int16x8_t * mins_out) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    memcpy(utmp, raw_scales, 12);
    uint32x2_t mins8 = vdup_n_u32(0);
    mins8 = vset_lane_u32(utmp[1] & kmask1, mins8, 0);
    mins8 = vset_lane_u32(((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4), mins8, 1);
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[0] &= kmask1;
    memcpy(scales, utmp, 8);
    *mins_out = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
}

static inline int32_t ggml_arm_q4_K_bias_dot(int16x8_t q8sums, int16x8_t mins) {
    const int32x4_t prod = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums),  vget_low_s16(mins)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
    return vaddvq_s32(prod);
}

static inline int16x8_t ggml_arm_q8_K_bsums_pair(const block_q8_K * b) {
    return vpaddq_s16(vld1q_s16(b->bsums), vld1q_s16(b->bsums + 8));
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_q4_K_zip_32(
        int8x16_t w0_l, int8x16_t w0_h, int8x16_t w1_l, int8x16_t w1_h,
        int8x16_t * r0, int8x16_t * r1, int8x16_t * r2, int8x16_t * r3) {
    const int64x2_t x0l = vreinterpretq_s64_s8(w0_l);
    const int64x2_t x0h = vreinterpretq_s64_s8(w0_h);
    const int64x2_t x1l = vreinterpretq_s64_s8(w1_l);
    const int64x2_t x1h = vreinterpretq_s64_s8(w1_h);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(x0l, x1l));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(x0l, x1l));
    *r2 = vreinterpretq_s8_s64(vzip1q_s64(x0h, x1h));
    *r3 = vreinterpretq_s8_s64(vzip2q_s64(x0h, x1h));
}

static GGML_ARM_Q4K_NOINLINE void ggml_arm_q4_K_rows_2x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_q4_K * GGML_RESTRICT x0 = (const block_q4_K *)(base + (size_t)(r + 0) * bx);
        const block_q4_K * GGML_RESTRICT x1 = (const block_q4_K *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sum01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc0[8], sc1[8];
            int16x8_t mins0, mins1;
            ggml_arm_q4_K_decode_scales_mins(x0[i].scales, sc0, &mins0);
            ggml_arm_q4_K_decode_scales_mins(x1[i].scales, sc1, &mins1);

            const int16x8_t ys0 = ggml_arm_q8_K_bsums_pair(&y0[i]);
            const int16x8_t ys1 = ggml_arm_q8_K_bsums_pair(&y1[i]);
            const int16x8_t ys2 = ggml_arm_q8_K_bsums_pair(&y2[i]);
            const int16x8_t ys3 = ggml_arm_q8_K_bsums_pair(&y3[i]);

            const int32_t b00_arr[4] = {
                ggml_arm_q4_K_bias_dot(ys0, mins0), ggml_arm_q4_K_bias_dot(ys1, mins0),
                ggml_arm_q4_K_bias_dot(ys0, mins1), ggml_arm_q4_K_bias_dot(ys1, mins1),
            };
            const int32_t b01_arr[4] = {
                ggml_arm_q4_K_bias_dot(ys2, mins0), ggml_arm_q4_K_bias_dot(ys3, mins0),
                ggml_arm_q4_K_bias_dot(ys2, mins1), ggml_arm_q4_K_bias_dot(ys3, mins1),
            };

            const float xdmin0 = GGML_CPU_FP16_TO_FP32(x0[i].dmin);
            const float xdmin1 = GGML_CPU_FP16_TO_FP32(x1[i].dmin);
            sum00[0] -= (y0[i].d * xdmin0) * b00_arr[0];
            sum00[1] -= (y1[i].d * xdmin0) * b00_arr[1];
            sum00[2] -= (y0[i].d * xdmin1) * b00_arr[2];
            sum00[3] -= (y1[i].d * xdmin1) * b00_arr[3];
            sum01[0] -= (y2[i].d * xdmin0) * b01_arr[0];
            sum01[1] -= (y3[i].d * xdmin0) * b01_arr[1];
            sum01[2] -= (y2[i].d * xdmin1) * b01_arr[2];
            sum01[3] -= (y3[i].d * xdmin1) * b01_arr[3];

            int32x4_t acc00 = vdupq_n_s32(0);
            int32x4_t acc01 = vdupq_n_s32(0);
            const uint8_t * GGML_RESTRICT q4_0 = x0[i].qs;
            const uint8_t * GGML_RESTRICT q4_1 = x1[i].qs;

            for (int j = 0; j < QK_K / 64; ++j) {
                const uint8x16_t raw0_l = vld1q_u8(q4_0 + 32 * j);
                const uint8x16_t raw0_h = vld1q_u8(q4_0 + 32 * j + 16);
                const uint8x16_t raw1_l = vld1q_u8(q4_1 + 32 * j);
                const uint8x16_t raw1_h = vld1q_u8(q4_1 + 32 * j + 16);
                const int off_lo = 64 * j;
                const int off_hi = 64 * j + 32;

                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                // Low nibbles (32 elements, scale 2*j + 0)
                ggml_arm_q4_K_zip_32(
                        vreinterpretq_s8_u8(vandq_u8(raw0_l, m4b)),
                        vreinterpretq_s8_u8(vandq_u8(raw0_h, m4b)),
                        vreinterpretq_s8_u8(vandq_u8(raw1_l, m4b)),
                        vreinterpretq_s8_u8(vandq_u8(raw1_h, m4b)),
                        &a0, &a1, &a2, &a3);
                const int32x4_t sc_lo = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 0]),
                        vdup_n_s32((int32_t)sc1[2 * j + 0]));

                ggml_arm_q4_K_zip_32(
                        vld1q_s8(y0[i].qs + off_lo), vld1q_s8(y0[i].qs + off_lo + 16),
                        vld1q_s8(y1[i].qs + off_lo), vld1q_s8(y1[i].qs + off_lo + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc_lo);

                ggml_arm_q4_K_zip_32(
                        vld1q_s8(y2[i].qs + off_lo), vld1q_s8(y2[i].qs + off_lo + 16),
                        vld1q_s8(y3[i].qs + off_lo), vld1q_s8(y3[i].qs + off_lo + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                p1 = vmmlaq_s32(p1, a2, b2);
                p1 = vmmlaq_s32(p1, a3, b3);
                acc01 = vmlaq_s32(acc01, p1, sc_lo);

                // High nibbles (32 elements, scale 2*j + 1)
                ggml_arm_q4_K_zip_32(
                        vreinterpretq_s8_u8(vshrq_n_u8(raw0_l, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(raw0_h, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(raw1_l, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(raw1_h, 4)),
                        &a0, &a1, &a2, &a3);
                const int32x4_t sc_hi = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 1]),
                        vdup_n_s32((int32_t)sc1[2 * j + 1]));

                ggml_arm_q4_K_zip_32(
                        vld1q_s8(y0[i].qs + off_hi), vld1q_s8(y0[i].qs + off_hi + 16),
                        vld1q_s8(y1[i].qs + off_hi), vld1q_s8(y1[i].qs + off_hi + 16),
                        &b0, &b1, &b2, &b3);
                p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc_hi);

                ggml_arm_q4_K_zip_32(
                        vld1q_s8(y2[i].qs + off_hi), vld1q_s8(y2[i].qs + off_hi + 16),
                        vld1q_s8(y3[i].qs + off_hi), vld1q_s8(y3[i].qs + off_hi + 16),
                        &b0, &b1, &b2, &b3);
                p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                p1 = vmmlaq_s32(p1, a2, b2);
                p1 = vmmlaq_s32(p1, a3, b3);
                acc01 = vmlaq_s32(acc01, p1, sc_hi);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4], a01[4];
            vst1q_s32(a00, acc00);
            vst1q_s32(a01, acc01);
            sum00[0] += (y0[i].d * xd0) * a00[0];
            sum00[1] += (y1[i].d * xd0) * a00[1];
            sum00[2] += (y0[i].d * xd1) * a00[2];
            sum00[3] += (y1[i].d * xd1) * a00[3];
            sum01[0] += (y2[i].d * xd0) * a01[0];
            sum01[1] += (y3[i].d * xd0) * a01[1];
            sum01[2] += (y2[i].d * xd1) * a01[2];
            sum01[3] += (y3[i].d * xd1) * a01[3];
        }

        o0[r + 0] = sum00[0];
        o1[r + 0] = sum00[1];
        o0[r + 1] = sum00[2];
        o1[r + 1] = sum00[3];
        o2[r + 0] = sum01[0];
        o2[r + 1] = sum01[2];
        if (store_c3) {
            o3[r + 0] = sum01[1];
            o3[r + 1] = sum01[3];
        }
    }
}

static GGML_ARM_Q4K_NOINLINE void ggml_arm_q4_K_rows_2x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * y0, const block_q8_K * y1,
        float * o0, float * o1) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_q4_K * GGML_RESTRICT x0 = (const block_q4_K *)(base + (size_t)(r + 0) * bx);
        const block_q4_K * GGML_RESTRICT x1 = (const block_q4_K *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc0[8], sc1[8];
            int16x8_t mins0, mins1;
            ggml_arm_q4_K_decode_scales_mins(x0[i].scales, sc0, &mins0);
            ggml_arm_q4_K_decode_scales_mins(x1[i].scales, sc1, &mins1);

            const int16x8_t ys0 = ggml_arm_q8_K_bsums_pair(&y0[i]);
            const int16x8_t ys1 = ggml_arm_q8_K_bsums_pair(&y1[i]);
            const int32_t b00_arr[4] = {
                ggml_arm_q4_K_bias_dot(ys0, mins0), ggml_arm_q4_K_bias_dot(ys1, mins0),
                ggml_arm_q4_K_bias_dot(ys0, mins1), ggml_arm_q4_K_bias_dot(ys1, mins1),
            };

            const float xdmin0 = GGML_CPU_FP16_TO_FP32(x0[i].dmin);
            const float xdmin1 = GGML_CPU_FP16_TO_FP32(x1[i].dmin);
            sum00[0] -= (y0[i].d * xdmin0) * b00_arr[0];
            sum00[1] -= (y1[i].d * xdmin0) * b00_arr[1];
            sum00[2] -= (y0[i].d * xdmin1) * b00_arr[2];
            sum00[3] -= (y1[i].d * xdmin1) * b00_arr[3];

            int32x4_t acc00 = vdupq_n_s32(0);
            const uint8_t * GGML_RESTRICT q4_0 = x0[i].qs;
            const uint8_t * GGML_RESTRICT q4_1 = x1[i].qs;

            for (int j = 0; j < QK_K / 64; ++j) {
                const uint8x16_t raw0_l = vld1q_u8(q4_0 + 32 * j);
                const uint8x16_t raw0_h = vld1q_u8(q4_0 + 32 * j + 16);
                const uint8x16_t raw1_l = vld1q_u8(q4_1 + 32 * j);
                const uint8x16_t raw1_h = vld1q_u8(q4_1 + 32 * j + 16);
                const int off_lo = 64 * j;
                const int off_hi = 64 * j + 32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                ggml_arm_q4_K_zip_32(
                        vreinterpretq_s8_u8(vandq_u8(raw0_l, m4b)),
                        vreinterpretq_s8_u8(vandq_u8(raw0_h, m4b)),
                        vreinterpretq_s8_u8(vandq_u8(raw1_l, m4b)),
                        vreinterpretq_s8_u8(vandq_u8(raw1_h, m4b)),
                        &a0, &a1, &a2, &a3);
                ggml_arm_q4_K_zip_32(
                        vld1q_s8(y0[i].qs + off_lo), vld1q_s8(y0[i].qs + off_lo + 16),
                        vld1q_s8(y1[i].qs + off_lo), vld1q_s8(y1[i].qs + off_lo + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                const int32x4_t sc_lo = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 0]),
                        vdup_n_s32((int32_t)sc1[2 * j + 0]));
                acc00 = vmlaq_s32(acc00, p0, sc_lo);

                ggml_arm_q4_K_zip_32(
                        vreinterpretq_s8_u8(vshrq_n_u8(raw0_l, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(raw0_h, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(raw1_l, 4)),
                        vreinterpretq_s8_u8(vshrq_n_u8(raw1_h, 4)),
                        &a0, &a1, &a2, &a3);
                ggml_arm_q4_K_zip_32(
                        vld1q_s8(y0[i].qs + off_hi), vld1q_s8(y0[i].qs + off_hi + 16),
                        vld1q_s8(y1[i].qs + off_hi), vld1q_s8(y1[i].qs + off_hi + 16),
                        &b0, &b1, &b2, &b3);
                p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                const int32x4_t sc_hi = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 1]),
                        vdup_n_s32((int32_t)sc1[2 * j + 1]));
                acc00 = vmlaq_s32(acc00, p0, sc_hi);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4];
            vst1q_s32(a00, acc00);
            sum00[0] += (y0[i].d * xd0) * a00[0];
            sum00[1] += (y1[i].d * xd0) * a00[1];
            sum00[2] += (y0[i].d * xd1) * a00[2];
            sum00[3] += (y1[i].d * xd1) * a00[3];
        }

        o0[r + 0] = sum00[0];
        o1[r + 0] = sum00[1];
        o0[r + 1] = sum00[2];
        o1[r + 1] = sum00[3];
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

static GGML_ARM_Q4K_NOINLINE void ggml_arm_q4_K_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)(n_cols > 1 ? vy[1] : vy[0]);
    const block_q8_K * y2 = (const block_q8_K *)(n_cols > 2 ? vy[2] : vy[0]);
    const block_q8_K * y3 = (const block_q8_K *)(n_cols > 3 ? vy[3] : vy[0]);

    for (int r = r_start; r < n_rows; ++r) {
        const block_q4_K * GGML_RESTRICT x = (const block_q4_K *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc[8];
            int16x8_t mins;
            ggml_arm_q4_K_decode_scales_mins(x[i].scales, sc, &mins);

            const int16x8_t ys0 = ggml_arm_q8_K_bsums_pair(&y0[i]);
            const int16x8_t ys1 = ggml_arm_q8_K_bsums_pair(&y1[i]);
            const int16x8_t ys2 = ggml_arm_q8_K_bsums_pair(&y2[i]);
            const int16x8_t ys3 = ggml_arm_q8_K_bsums_pair(&y3[i]);
            const int32_t b_arr[4] = {
                ggml_arm_q4_K_bias_dot(ys0, mins),
                ggml_arm_q4_K_bias_dot(ys1, mins),
                ggml_arm_q4_K_bias_dot(ys2, mins),
                ggml_arm_q4_K_bias_dot(ys3, mins),
            };

            const float xdmin = GGML_CPU_FP16_TO_FP32(x[i].dmin);
            sumv[0] -= (y0[i].d * xdmin) * b_arr[0];
            sumv[1] -= (y1[i].d * xdmin) * b_arr[1];
            sumv[2] -= (y2[i].d * xdmin) * b_arr[2];
            sumv[3] -= (y3[i].d * xdmin) * b_arr[3];

            int32x4_t acc = vdupq_n_s32(0);
            const uint8_t * GGML_RESTRICT q4 = x[i].qs;

            for (int j = 0; j < QK_K / 64; ++j) {
                const uint8x16_t raw_l = vld1q_u8(q4 + 32 * j);
                const uint8x16_t raw_h = vld1q_u8(q4 + 32 * j + 16);
                const int off_lo = 64 * j;
                const int off_hi = 64 * j + 32;

                int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw_l, m4b));
                int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(raw_h, m4b));
                int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y0[i].qs + off_lo)), w1, vld1q_s8(y0[i].qs + off_lo + 16));
                int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y1[i].qs + off_lo)), w1, vld1q_s8(y1[i].qs + off_lo + 16));
                int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y2[i].qs + off_lo)), w1, vld1q_s8(y2[i].qs + off_lo + 16));
                int32x4_t p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y3[i].qs + off_lo)), w1, vld1q_s8(y3[i].qs + off_lo + 16));
                int32x4_t dots = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                acc = vmlaq_n_s32(acc, dots, (int32_t)sc[2 * j + 0]);

                w0 = vreinterpretq_s8_u8(vshrq_n_u8(raw_l, 4));
                w1 = vreinterpretq_s8_u8(vshrq_n_u8(raw_h, 4));
                p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y0[i].qs + off_hi)), w1, vld1q_s8(y0[i].qs + off_hi + 16));
                p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y1[i].qs + off_hi)), w1, vld1q_s8(y1[i].qs + off_hi + 16));
                p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y2[i].qs + off_hi)), w1, vld1q_s8(y2[i].qs + off_hi + 16));
                p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y3[i].qs + off_hi)), w1, vld1q_s8(y3[i].qs + off_hi + 16));
                dots = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                acc = vmlaq_n_s32(acc, dots, (int32_t)sc[2 * j + 1]);
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            int32_t a[4];
            vst1q_s32(a, acc);
            sumv[0] += (y0[i].d * xd) * a[0];
            sumv[1] += (y1[i].d * xd) * a[1];
            sumv[2] += (y2[i].d * xd) * a[2];
            sumv[3] += (y3[i].d * xd) * a[3];
        }

        out[0][r] = sumv[0];
        if (n_cols > 1) { out[1][r] = sumv[1]; }
        if (n_cols > 2) { out[2][r] = sumv[2]; }
        if (n_cols > 3) { out[3][r] = sumv[3]; }
    }
}
#endif // __ARM_NEON

void ggml_vec_dot_q4_K_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_q4_K_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_q4_K_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        if (r2 < n_rows) {
            ggml_arm_q4_K_rows_1x4_neon(nb, r2, n_rows, base, bx, vy, out, n_cols);
        }
        return;
    }
    if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_q4_K_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        if (r2 < n_rows) {
            ggml_arm_q4_K_rows_1x4_neon(nb, r2, n_rows, base, bx, vy, out, 2);
        }
        return;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    ggml_arm_q4_K_rows_1x4_neon(nb, 0, n_rows, base, bx, vy, out, n_cols);
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_q4_K_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];


#ifdef __ARM_NEON
    const uint8x16_t m4b = vdupq_n_u8(0xf);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);
    const int32x4_t mzero = vdupq_n_s32(0);

    ggml_int8x16x4_t q5bytes;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const int16x8_t q8sums = vpaddq_s16(vld1q_s16(y[i].bsums), vld1q_s16(y[i].bsums + 8));

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8x8_t mins8 = vld1_u8((const uint8_t*)utmp + 8);
        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(mins8));
        const int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16 (q8sums), vget_low_s16 (mins)),
                                         vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
        int32_t sumi_mins = vaddvq_s32(prod);

        const uint8_t * scales = (const uint8_t *)utmp;

        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        ggml_uint8x16x2_t qhbits = ggml_vld1q_u8_x2(qh);

        ggml_uint8x16x4_t q5h;

        int32_t sumi = 0;

        for (int j = 0; j < QK_K/64; ++j) {

            const ggml_uint8x16x2_t q5bits = ggml_vld1q_u8_x2(q5); q5 += 32;
            const ggml_int8x16x4_t q8bytes = ggml_vld1q_s8_x4(q8); q8 += 64;

            q5h.val[0] = vshlq_n_u8(vandq_u8(mone, qhbits.val[0]), 4);
            q5h.val[1] = vshlq_n_u8(vandq_u8(mone, qhbits.val[1]), 4);
            q5h.val[2] = vshlq_n_u8(vandq_u8(mtwo, qhbits.val[0]), 3);
            q5h.val[3] = vshlq_n_u8(vandq_u8(mtwo, qhbits.val[1]), 3);
            qhbits.val[0] = vshrq_n_u8(qhbits.val[0], 2);
            qhbits.val[1] = vshrq_n_u8(qhbits.val[1], 2);

            q5bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.val[0], m4b), q5h.val[0]));
            q5bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.val[1], m4b), q5h.val[1]));
            q5bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.val[0], 4), q5h.val[2]));
            q5bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.val[1], 4), q5h.val[3]));

            sumi += vaddvq_s32(ggml_vdotq_s32(ggml_vdotq_s32(mzero, q5bytes.val[0], q8bytes.val[0]), q5bytes.val[1], q8bytes.val[1])) * *scales++;
            sumi += vaddvq_s32(ggml_vdotq_s32(ggml_vdotq_s32(mzero, q5bytes.val[2], q8bytes.val[2]), q5bytes.val[3], q8bytes.val[3])) * *scales++;
        }

        sumf += d * sumi - dmin * sumi_mins;
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(kmask3);
    UNUSED(utmp);
    ggml_vec_dot_q5_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__GNUC__) || defined(__clang__)
#define GGML_ARM_Q5K_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define GGML_ARM_Q5K_NOINLINE __declspec(noinline)
#else
#define GGML_ARM_Q5K_NOINLINE
#endif

#if defined(__ARM_NEON)
static inline void ggml_arm_q5_K_decode_scales_mins(
        const uint8_t * GGML_RESTRICT raw_scales,
        uint8_t scales[8], int16x8_t * mins_out) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    memcpy(utmp, raw_scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    memcpy(scales, utmp, 8);
    *mins_out = vreinterpretq_s16_u16(vmovl_u8(vld1_u8((const uint8_t *)utmp + 8)));
}

static inline int32_t ggml_arm_q5_K_bias_dot(int16x8_t q8sums, int16x8_t mins) {
    const int32x4_t prod = vaddq_s32(
            vmull_s16(vget_low_s16(q8sums),  vget_low_s16(mins)),
            vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)));
    return vaddvq_s32(prod);
}

static inline int16x8_t ggml_arm_q5_K_bsums_pair(const block_q8_K * b) {
    return vpaddq_s16(vld1q_s16(b->bsums), vld1q_s16(b->bsums + 8));
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_q5_K_zip_32(
        int8x16_t w0_l, int8x16_t w0_h, int8x16_t w1_l, int8x16_t w1_h,
        int8x16_t * r0, int8x16_t * r1, int8x16_t * r2, int8x16_t * r3) {
    const int64x2_t x0l = vreinterpretq_s64_s8(w0_l);
    const int64x2_t x0h = vreinterpretq_s64_s8(w0_h);
    const int64x2_t x1l = vreinterpretq_s64_s8(w1_l);
    const int64x2_t x1h = vreinterpretq_s64_s8(w1_h);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(x0l, x1l));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(x0l, x1l));
    *r2 = vreinterpretq_s8_s64(vzip1q_s64(x0h, x1h));
    *r3 = vreinterpretq_s8_s64(vzip2q_s64(x0h, x1h));
}

static GGML_ARM_Q5K_NOINLINE void ggml_arm_q5_K_rows_2x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    const uint8x16_t m4b  = vdupq_n_u8(0x0f);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_q5_K * GGML_RESTRICT x0 = (const block_q5_K *)(base + (size_t)(r + 0) * bx);
        const block_q5_K * GGML_RESTRICT x1 = (const block_q5_K *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sum01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc0[8], sc1[8];
            int16x8_t mins0, mins1;
            ggml_arm_q5_K_decode_scales_mins(x0[i].scales, sc0, &mins0);
            ggml_arm_q5_K_decode_scales_mins(x1[i].scales, sc1, &mins1);

            const int16x8_t ys0 = ggml_arm_q5_K_bsums_pair(&y0[i]);
            const int16x8_t ys1 = ggml_arm_q5_K_bsums_pair(&y1[i]);
            const int16x8_t ys2 = ggml_arm_q5_K_bsums_pair(&y2[i]);
            const int16x8_t ys3 = ggml_arm_q5_K_bsums_pair(&y3[i]);

            const int32_t b00[4] = {
                ggml_arm_q5_K_bias_dot(ys0, mins0), ggml_arm_q5_K_bias_dot(ys1, mins0),
                ggml_arm_q5_K_bias_dot(ys0, mins1), ggml_arm_q5_K_bias_dot(ys1, mins1),
            };
            const int32_t b01[4] = {
                ggml_arm_q5_K_bias_dot(ys2, mins0), ggml_arm_q5_K_bias_dot(ys3, mins0),
                ggml_arm_q5_K_bias_dot(ys2, mins1), ggml_arm_q5_K_bias_dot(ys3, mins1),
            };

            uint8x16_t qh0_l = vld1q_u8(x0[i].qh +  0);
            uint8x16_t qh0_h = vld1q_u8(x0[i].qh + 16);
            uint8x16_t qh1_l = vld1q_u8(x1[i].qh +  0);
            uint8x16_t qh1_h = vld1q_u8(x1[i].qh + 16);

            int32x4_t acc00 = vdupq_n_s32(0);
            int32x4_t acc01 = vdupq_n_s32(0);
            const uint8_t * GGML_RESTRICT q5_0 = x0[i].qs;
            const uint8_t * GGML_RESTRICT q5_1 = x1[i].qs;

            for (int j = 0; j < QK_K / 64; ++j) {
                const uint8x16_t raw0_l = vld1q_u8(q5_0 + 32 * j);
                const uint8x16_t raw0_h = vld1q_u8(q5_0 + 32 * j + 16);
                const uint8x16_t raw1_l = vld1q_u8(q5_1 + 32 * j);
                const uint8x16_t raw1_h = vld1q_u8(q5_1 + 32 * j + 16);

                const uint8x16_t h0_0 = vshlq_n_u8(vandq_u8(mone, qh0_l), 4);
                const uint8x16_t h0_1 = vshlq_n_u8(vandq_u8(mone, qh0_h), 4);
                const uint8x16_t h0_2 = vshlq_n_u8(vandq_u8(mtwo, qh0_l), 3);
                const uint8x16_t h0_3 = vshlq_n_u8(vandq_u8(mtwo, qh0_h), 3);
                qh0_l = vshrq_n_u8(qh0_l, 2);
                qh0_h = vshrq_n_u8(qh0_h, 2);

                const uint8x16_t h1_0 = vshlq_n_u8(vandq_u8(mone, qh1_l), 4);
                const uint8x16_t h1_1 = vshlq_n_u8(vandq_u8(mone, qh1_h), 4);
                const uint8x16_t h1_2 = vshlq_n_u8(vandq_u8(mtwo, qh1_l), 3);
                const uint8x16_t h1_3 = vshlq_n_u8(vandq_u8(mtwo, qh1_h), 3);
                qh1_l = vshrq_n_u8(qh1_l, 2);
                qh1_h = vshrq_n_u8(qh1_h, 2);

                const int off_lo = 64 * j;
                const int off_hi = 64 * j + 32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                // Low 32 elements (scale 2*j + 0)
                ggml_arm_q5_K_zip_32(
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0_l, m4b), h0_0)),
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0_h, m4b), h0_1)),
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1_l, m4b), h1_0)),
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1_h, m4b), h1_1)),
                        &a0, &a1, &a2, &a3);
                const int32x4_t sc_lo = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 0]),
                        vdup_n_s32((int32_t)sc1[2 * j + 0]));

                ggml_arm_q5_K_zip_32(
                        vld1q_s8(y0[i].qs + off_lo), vld1q_s8(y0[i].qs + off_lo + 16),
                        vld1q_s8(y1[i].qs + off_lo), vld1q_s8(y1[i].qs + off_lo + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc_lo);

                ggml_arm_q5_K_zip_32(
                        vld1q_s8(y2[i].qs + off_lo), vld1q_s8(y2[i].qs + off_lo + 16),
                        vld1q_s8(y3[i].qs + off_lo), vld1q_s8(y3[i].qs + off_lo + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                p1 = vmmlaq_s32(p1, a2, b2);
                p1 = vmmlaq_s32(p1, a3, b3);
                acc01 = vmlaq_s32(acc01, p1, sc_lo);

                // High 32 elements (scale 2*j + 1)
                ggml_arm_q5_K_zip_32(
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw0_l, 4), h0_2)),
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw0_h, 4), h0_3)),
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw1_l, 4), h1_2)),
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw1_h, 4), h1_3)),
                        &a0, &a1, &a2, &a3);
                const int32x4_t sc_hi = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 1]),
                        vdup_n_s32((int32_t)sc1[2 * j + 1]));

                ggml_arm_q5_K_zip_32(
                        vld1q_s8(y0[i].qs + off_hi), vld1q_s8(y0[i].qs + off_hi + 16),
                        vld1q_s8(y1[i].qs + off_hi), vld1q_s8(y1[i].qs + off_hi + 16),
                        &b0, &b1, &b2, &b3);
                p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc_hi);

                ggml_arm_q5_K_zip_32(
                        vld1q_s8(y2[i].qs + off_hi), vld1q_s8(y2[i].qs + off_hi + 16),
                        vld1q_s8(y3[i].qs + off_hi), vld1q_s8(y3[i].qs + off_hi + 16),
                        &b0, &b1, &b2, &b3);
                p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                p1 = vmmlaq_s32(p1, a2, b2);
                p1 = vmmlaq_s32(p1, a3, b3);
                acc01 = vmlaq_s32(acc01, p1, sc_hi);
            }

            const float xd0    = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1    = GGML_CPU_FP16_TO_FP32(x1[i].d);
            const float xdmin0 = GGML_CPU_FP16_TO_FP32(x0[i].dmin);
            const float xdmin1 = GGML_CPU_FP16_TO_FP32(x1[i].dmin);
            int32_t a00[4], a01[4];
            vst1q_s32(a00, acc00);
            vst1q_s32(a01, acc01);
            sum00[0] += (y0[i].d * xd0) * a00[0] - (y0[i].d * xdmin0) * b00[0];
            sum00[1] += (y1[i].d * xd0) * a00[1] - (y1[i].d * xdmin0) * b00[1];
            sum00[2] += (y0[i].d * xd1) * a00[2] - (y0[i].d * xdmin1) * b00[2];
            sum00[3] += (y1[i].d * xd1) * a00[3] - (y1[i].d * xdmin1) * b00[3];
            sum01[0] += (y2[i].d * xd0) * a01[0] - (y2[i].d * xdmin0) * b01[0];
            sum01[1] += (y3[i].d * xd0) * a01[1] - (y3[i].d * xdmin0) * b01[1];
            sum01[2] += (y2[i].d * xd1) * a01[2] - (y2[i].d * xdmin1) * b01[2];
            sum01[3] += (y3[i].d * xd1) * a01[3] - (y3[i].d * xdmin1) * b01[3];
        }

        o0[r + 0] = sum00[0];
        o1[r + 0] = sum00[1];
        o0[r + 1] = sum00[2];
        o1[r + 1] = sum00[3];
        o2[r + 0] = sum01[0];
        o2[r + 1] = sum01[2];
        if (store_c3) {
            o3[r + 0] = sum01[1];
            o3[r + 1] = sum01[3];
        }
    }
}

static GGML_ARM_Q5K_NOINLINE void ggml_arm_q5_K_rows_2x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * y0, const block_q8_K * y1,
        float * o0, float * o1) {
    const uint8x16_t m4b  = vdupq_n_u8(0x0f);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_q5_K * GGML_RESTRICT x0 = (const block_q5_K *)(base + (size_t)(r + 0) * bx);
        const block_q5_K * GGML_RESTRICT x1 = (const block_q5_K *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc0[8], sc1[8];
            int16x8_t mins0, mins1;
            ggml_arm_q5_K_decode_scales_mins(x0[i].scales, sc0, &mins0);
            ggml_arm_q5_K_decode_scales_mins(x1[i].scales, sc1, &mins1);

            const int16x8_t ys0 = ggml_arm_q5_K_bsums_pair(&y0[i]);
            const int16x8_t ys1 = ggml_arm_q5_K_bsums_pair(&y1[i]);
            const int32_t b00[4] = {
                ggml_arm_q5_K_bias_dot(ys0, mins0), ggml_arm_q5_K_bias_dot(ys1, mins0),
                ggml_arm_q5_K_bias_dot(ys0, mins1), ggml_arm_q5_K_bias_dot(ys1, mins1),
            };

            uint8x16_t qh0_l = vld1q_u8(x0[i].qh +  0);
            uint8x16_t qh0_h = vld1q_u8(x0[i].qh + 16);
            uint8x16_t qh1_l = vld1q_u8(x1[i].qh +  0);
            uint8x16_t qh1_h = vld1q_u8(x1[i].qh + 16);

            int32x4_t acc00 = vdupq_n_s32(0);
            const uint8_t * GGML_RESTRICT q5_0 = x0[i].qs;
            const uint8_t * GGML_RESTRICT q5_1 = x1[i].qs;

            for (int j = 0; j < QK_K / 64; ++j) {
                const uint8x16_t raw0_l = vld1q_u8(q5_0 + 32 * j);
                const uint8x16_t raw0_h = vld1q_u8(q5_0 + 32 * j + 16);
                const uint8x16_t raw1_l = vld1q_u8(q5_1 + 32 * j);
                const uint8x16_t raw1_h = vld1q_u8(q5_1 + 32 * j + 16);

                const uint8x16_t h0_0 = vshlq_n_u8(vandq_u8(mone, qh0_l), 4);
                const uint8x16_t h0_1 = vshlq_n_u8(vandq_u8(mone, qh0_h), 4);
                const uint8x16_t h0_2 = vshlq_n_u8(vandq_u8(mtwo, qh0_l), 3);
                const uint8x16_t h0_3 = vshlq_n_u8(vandq_u8(mtwo, qh0_h), 3);
                qh0_l = vshrq_n_u8(qh0_l, 2);
                qh0_h = vshrq_n_u8(qh0_h, 2);

                const uint8x16_t h1_0 = vshlq_n_u8(vandq_u8(mone, qh1_l), 4);
                const uint8x16_t h1_1 = vshlq_n_u8(vandq_u8(mone, qh1_h), 4);
                const uint8x16_t h1_2 = vshlq_n_u8(vandq_u8(mtwo, qh1_l), 3);
                const uint8x16_t h1_3 = vshlq_n_u8(vandq_u8(mtwo, qh1_h), 3);
                qh1_l = vshrq_n_u8(qh1_l, 2);
                qh1_h = vshrq_n_u8(qh1_h, 2);

                const int off_lo = 64 * j;
                const int off_hi = 64 * j + 32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                ggml_arm_q5_K_zip_32(
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0_l, m4b), h0_0)),
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw0_h, m4b), h0_1)),
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1_l, m4b), h1_0)),
                        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw1_h, m4b), h1_1)),
                        &a0, &a1, &a2, &a3);
                ggml_arm_q5_K_zip_32(
                        vld1q_s8(y0[i].qs + off_lo), vld1q_s8(y0[i].qs + off_lo + 16),
                        vld1q_s8(y1[i].qs + off_lo), vld1q_s8(y1[i].qs + off_lo + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                const int32x4_t sc_lo = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 0]),
                        vdup_n_s32((int32_t)sc1[2 * j + 0]));
                acc00 = vmlaq_s32(acc00, p0, sc_lo);

                ggml_arm_q5_K_zip_32(
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw0_l, 4), h0_2)),
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw0_h, 4), h0_3)),
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw1_l, 4), h1_2)),
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw1_h, 4), h1_3)),
                        &a0, &a1, &a2, &a3);
                ggml_arm_q5_K_zip_32(
                        vld1q_s8(y0[i].qs + off_hi), vld1q_s8(y0[i].qs + off_hi + 16),
                        vld1q_s8(y1[i].qs + off_hi), vld1q_s8(y1[i].qs + off_hi + 16),
                        &b0, &b1, &b2, &b3);
                p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                const int32x4_t sc_hi = vcombine_s32(
                        vdup_n_s32((int32_t)sc0[2 * j + 1]),
                        vdup_n_s32((int32_t)sc1[2 * j + 1]));
                acc00 = vmlaq_s32(acc00, p0, sc_hi);
            }

            const float xd0    = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1    = GGML_CPU_FP16_TO_FP32(x1[i].d);
            const float xdmin0 = GGML_CPU_FP16_TO_FP32(x0[i].dmin);
            const float xdmin1 = GGML_CPU_FP16_TO_FP32(x1[i].dmin);
            int32_t a00[4];
            vst1q_s32(a00, acc00);
            sum00[0] += (y0[i].d * xd0) * a00[0] - (y0[i].d * xdmin0) * b00[0];
            sum00[1] += (y1[i].d * xd0) * a00[1] - (y1[i].d * xdmin0) * b00[1];
            sum00[2] += (y0[i].d * xd1) * a00[2] - (y0[i].d * xdmin1) * b00[2];
            sum00[3] += (y1[i].d * xd1) * a00[3] - (y1[i].d * xdmin1) * b00[3];
        }

        o0[r + 0] = sum00[0];
        o1[r + 0] = sum00[1];
        o0[r + 1] = sum00[2];
        o1[r + 1] = sum00[3];
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

static GGML_ARM_Q5K_NOINLINE void ggml_arm_q5_K_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    const uint8x16_t m4b  = vdupq_n_u8(0x0f);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)(n_cols > 1 ? vy[1] : vy[0]);
    const block_q8_K * y2 = (const block_q8_K *)(n_cols > 2 ? vy[2] : vy[0]);
    const block_q8_K * y3 = (const block_q8_K *)(n_cols > 3 ? vy[3] : vy[0]);

    for (int r = r_start; r < n_rows; ++r) {
        const block_q5_K * GGML_RESTRICT x = (const block_q5_K *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc[8];
            int16x8_t mins;
            ggml_arm_q5_K_decode_scales_mins(x[i].scales, sc, &mins);

            const int16x8_t ys0 = ggml_arm_q5_K_bsums_pair(&y0[i]);
            const int16x8_t ys1 = ggml_arm_q5_K_bsums_pair(&y1[i]);
            const int16x8_t ys2 = ggml_arm_q5_K_bsums_pair(&y2[i]);
            const int16x8_t ys3 = ggml_arm_q5_K_bsums_pair(&y3[i]);
            const int32_t b_arr[4] = {
                ggml_arm_q5_K_bias_dot(ys0, mins),
                ggml_arm_q5_K_bias_dot(ys1, mins),
                ggml_arm_q5_K_bias_dot(ys2, mins),
                ggml_arm_q5_K_bias_dot(ys3, mins),
            };

            uint8x16_t qh_l = vld1q_u8(x[i].qh +  0);
            uint8x16_t qh_h = vld1q_u8(x[i].qh + 16);
            int32x4_t acc = vdupq_n_s32(0);
            const uint8_t * GGML_RESTRICT q5 = x[i].qs;

            for (int j = 0; j < QK_K / 64; ++j) {
                const uint8x16_t raw_l = vld1q_u8(q5 + 32 * j);
                const uint8x16_t raw_h = vld1q_u8(q5 + 32 * j + 16);
                const uint8x16_t h0 = vshlq_n_u8(vandq_u8(mone, qh_l), 4);
                const uint8x16_t h1 = vshlq_n_u8(vandq_u8(mone, qh_h), 4);
                const uint8x16_t h2 = vshlq_n_u8(vandq_u8(mtwo, qh_l), 3);
                const uint8x16_t h3 = vshlq_n_u8(vandq_u8(mtwo, qh_h), 3);
                qh_l = vshrq_n_u8(qh_l, 2);
                qh_h = vshrq_n_u8(qh_h, 2);

                const int off_lo = 64 * j;
                const int off_hi = 64 * j + 32;

                int8x16_t w0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw_l, m4b), h0));
                int8x16_t w1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw_h, m4b), h1));
                int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y0[i].qs + off_lo)), w1, vld1q_s8(y0[i].qs + off_lo + 16));
                int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y1[i].qs + off_lo)), w1, vld1q_s8(y1[i].qs + off_lo + 16));
                int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y2[i].qs + off_lo)), w1, vld1q_s8(y2[i].qs + off_lo + 16));
                int32x4_t p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y3[i].qs + off_lo)), w1, vld1q_s8(y3[i].qs + off_lo + 16));
                int32x4_t dots = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                acc = vmlaq_n_s32(acc, dots, (int32_t)sc[2 * j + 0]);

                w0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw_l, 4), h2));
                w1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw_h, 4), h3));
                p0 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y0[i].qs + off_hi)), w1, vld1q_s8(y0[i].qs + off_hi + 16));
                p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y1[i].qs + off_hi)), w1, vld1q_s8(y1[i].qs + off_hi + 16));
                p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y2[i].qs + off_hi)), w1, vld1q_s8(y2[i].qs + off_hi + 16));
                p3 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(y3[i].qs + off_hi)), w1, vld1q_s8(y3[i].qs + off_hi + 16));
                dots = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
                acc = vmlaq_n_s32(acc, dots, (int32_t)sc[2 * j + 1]);
            }

            const float xd    = GGML_CPU_FP16_TO_FP32(x[i].d);
            const float xdmin = GGML_CPU_FP16_TO_FP32(x[i].dmin);
            int32_t a[4];
            vst1q_s32(a, acc);
            sumv[0] += (y0[i].d * xd) * a[0] - (y0[i].d * xdmin) * b_arr[0];
            sumv[1] += (y1[i].d * xd) * a[1] - (y1[i].d * xdmin) * b_arr[1];
            sumv[2] += (y2[i].d * xd) * a[2] - (y2[i].d * xdmin) * b_arr[2];
            sumv[3] += (y3[i].d * xd) * a[3] - (y3[i].d * xdmin) * b_arr[3];
        }

        out[0][r] = sumv[0];
        if (n_cols > 1) { out[1][r] = sumv[1]; }
        if (n_cols > 2) { out[2][r] = sumv[2]; }
        if (n_cols > 3) { out[3][r] = sumv[3]; }
    }
}
#endif // __ARM_NEON

void ggml_vec_dot_q5_K_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_q5_K_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_q5_K_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        if (r2 < n_rows) {
            ggml_arm_q5_K_rows_1x4_neon(nb, r2, n_rows, base, bx, vy, out, n_cols);
        }
        return;
    }
    if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_q5_K_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        if (r2 < n_rows) {
            ggml_arm_q5_K_rows_1x4_neon(nb, r2, n_rows, base, bx, vy, out, 2);
        }
        return;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    ggml_arm_q5_K_rows_1x4_neon(nb, 0, n_rows, base, bx, vy, out, n_cols);
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_q5_K_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#ifdef __ARM_FEATURE_MATMUL_INT8
    assert((nrc == 2) || (nrc == 1));
#else
    assert(nrc == 1);
#endif
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#ifdef __ARM_FEATURE_SVE
    const int vector_length = ggml_cpu_get_sve_cnt()*8;
#endif
#if defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const svbool_t pg32_2 = svptrue_pat_b32(SV_VL2);

        svfloat32_t sum = svdup_n_f32(0);

        const block_q6_K * GGML_RESTRICT vx0 = vx;
        const block_q8_K * GGML_RESTRICT vy0 = vy;
        const block_q6_K * GGML_RESTRICT vx1 = (const block_q6_K *) ((const uint8_t*)vx + bx);
        const block_q8_K * GGML_RESTRICT vy1 = (const block_q8_K *) ((const uint8_t*)vy + by);

        switch (vector_length) {
            case 128:
                {
                    const svbool_t pg128_all = svptrue_pat_b8(SV_ALL);
                    for (int i = 0; i < nb; ++i) {
                        const uint8_t * GGML_RESTRICT ql0 = vx0[i].ql;
                        const uint8_t * GGML_RESTRICT qh0 = vx0[i].qh;
                        const uint8_t * GGML_RESTRICT ql1 = vx1[i].ql;
                        const uint8_t * GGML_RESTRICT qh1 = vx1[i].qh;
                        const int8_t  * GGML_RESTRICT q80 = vy0[i].qs;
                        const int8_t  * GGML_RESTRICT q81 = vy1[i].qs;

                        const int8_t * GGML_RESTRICT scale0 = vx0[i].scales;
                        const int8_t * GGML_RESTRICT scale1 = vx1[i].scales;

                        svfloat32_t vy_d = svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d));
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat32_t svsuper_block_scales = svmul_f32_x(pg128_all, vy_d, vx_d);
                        // process q8sum summation 128 bit route
                        const svint16_t q8sums_01 = svld1_s16(pg128_all, vy0[i].bsums);
                        const svint16_t q8sums_02 = svld1_s16(pg128_all, vy0[i].bsums + 8);
                        const svint16_t q8sums_11 = svld1_s16(pg128_all, vy1[i].bsums);
                        const svint16_t q8sums_12 = svld1_s16(pg128_all, vy1[i].bsums + 8);
                        const svint64x2_t q6scales_0_tmp = svld2_s64(pg128_all, (const int64_t *)scale0);
                        const svint16_t q6scales_01 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_0_tmp, 0)));
                        const svint16_t q6scales_02 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_0_tmp, 1)));
                        const svint64x2_t q6scales_1_tmp = svld2_s64(pg128_all, (const int64_t *)scale1);
                        const svint16_t q6scales_11 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_1_tmp, 0)));
                        const svint16_t q6scales_12 = svunpklo_s16(svreinterpret_s8_s64(svget2_s64(q6scales_1_tmp, 1)));
                        const svint64_t prod = svdup_n_s64(0);

                        svint32_t isum_tmp1 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_01, q6scales_01), q8sums_02, q6scales_02));
                        svint32_t isum_tmp2 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_01, q6scales_11), q8sums_02, q6scales_12));
                        svint32_t isum_tmp3 = svtrn1_s32(isum_tmp1, isum_tmp2);
                        svint32_t isum_tmp4 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_11, q6scales_01), q8sums_12, q6scales_02));
                        svint32_t isum_tmp5 = svreinterpret_s32_s64(svdot_s64(svdot_s64(prod, q8sums_11, q6scales_11), q8sums_12, q6scales_12));
                        svint32_t isum_tmp6 = svtrn1_s32(isum_tmp4, isum_tmp5);
                        svint32_t isum_tmp7 = svreinterpret_s32_s64(svtrn2_s64(svreinterpret_s64_s32(isum_tmp3), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t isum_tmp8 = svreinterpret_s32_s64(svtrn1_s64(svreinterpret_s64_s32(isum_tmp3), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t svisum_mins = svadd_s32_x(pg128_all, isum_tmp7, isum_tmp8);

                        // process mmla
                        svint8_t  l0, l1, r0, r1;
                        svint32_t isum_tmp = svdup_n_s32(0);
                        for (int j = 0; j < QK_K/128; ++j) {
                            for (int k = 0; k < 8; ++k) {
                                svuint8_t qhbits_0 = svld1_u8(pg128_all, qh0+16*(k%2));
                                svuint8_t qhbits_1 = svld1_u8(pg128_all, qh1+16*(k%2));
                                svuint8_t q6bits_0 = svld1_u8(pg128_all, ql0+16*(k%4));
                                svuint8_t q6bits_1 = svld1_u8(pg128_all, ql1+16*(k%4));
                                const int ql_pos = (k/4)*4;
                                svuint8_t q6bytes_0_lo = (ql_pos < 4) ? svand_n_u8_x(pg128_all, q6bits_0, 0xf) : svlsr_n_u8_x(pg128_all, q6bits_0, 4);
                                svuint8_t q6bytes_1_lo = (ql_pos < 4) ? svand_n_u8_x(pg128_all, q6bits_1, 0xf) : svlsr_n_u8_x(pg128_all, q6bits_1, 4);
                                const int qh_pos = (k/2)*2;
                                svuint8_t q6bytes_0_hi = svand_n_u8_x(pg128_all, qhbits_0, 0x3 << qh_pos);
                                svuint8_t q6bytes_1_hi = svand_n_u8_x(pg128_all, qhbits_1, 0x3 << qh_pos);
                                svint8_t  q6bytes_0, q6bytes_1;
                                if (qh_pos <= 4) {
                                    q6bytes_0 = svreinterpret_s8_u8(svmla_n_u8_x(pg128_all, q6bytes_0_lo, q6bytes_0_hi, 1 << (4 - qh_pos)));
                                    q6bytes_1 = svreinterpret_s8_u8(svmla_n_u8_x(pg128_all, q6bytes_1_lo, q6bytes_1_hi, 1 << (4 - qh_pos)));
                                } else {
                                    q6bytes_0 = svreinterpret_s8_u8(svorr_u8_x(pg128_all, q6bytes_0_lo, svlsr_n_u8_x(pg128_all, q6bytes_0_hi, (qh_pos - 4))));
                                    q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg128_all, q6bytes_1_lo, svlsr_n_u8_x(pg128_all, q6bytes_1_hi, (qh_pos - 4))));
                                }
                                svint8_t  q8bytes_0 = svld1_s8(pg128_all, q80+16*(k%8));
                                svint8_t  q8bytes_1 = svld1_s8(pg128_all, q81+16*(k%8));
                                l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                svint32_t svscale = svzip1_s32(svdup_n_s32(scale0[k]), svdup_n_s32(scale1[k]));
                                isum_tmp = svmla_s32_x(pg128_all, isum_tmp, svmmla_s32(svmmla_s32(svdup_n_s32(0), r0, l0), r1, l1), svscale);
                            }
                            qh0 += 32;  qh1 += 32;
                            ql0 += 64;  ql1 += 64;
                            q80 += 128; q81 += 128;
                            scale0 += 8; scale1 += 8;
                        }
                        sum = svmla_f32_x(pg128_all, sum,
                                svcvt_f32_x(pg128_all, svmla_s32_x(pg128_all, isum_tmp,
                                        svisum_mins, svdup_n_s32(-32))),
                                svsuper_block_scales);
                    }
                } // end of case 128
                break;
            case 256:
            case 512:
                {
                    const svbool_t pg256_all = svptrue_pat_b8(SV_ALL);
                    const svbool_t pg32_4 = svptrue_pat_b32(SV_VL4);
                    for (int i = 0; i < nb; ++i) {
                        const uint8_t * GGML_RESTRICT ql0 = vx0[i].ql;
                        const uint8_t * GGML_RESTRICT qh0 = vx0[i].qh;
                        const uint8_t * GGML_RESTRICT ql1 = vx1[i].ql;
                        const uint8_t * GGML_RESTRICT qh1 = vx1[i].qh;
                        const int8_t  * GGML_RESTRICT q80 = vy0[i].qs;
                        const int8_t  * GGML_RESTRICT q81 = vy1[i].qs;

                        const int8_t * GGML_RESTRICT scale0 = vx0[i].scales;
                        const int8_t * GGML_RESTRICT scale1 = vx1[i].scales;
                        svfloat32_t vx_d = svzip1_f32(svdup_n_f32(GGML_FP16_TO_FP32(vx0[i].d)), svdup_n_f32(GGML_FP16_TO_FP32(vx1[i].d)));
                        svfloat64_t vy_d_tmp = svreinterpret_f64_f32(svuzp1_f32(svdup_n_f32(vy0[i].d), svdup_n_f32(vy1[i].d)));
                        svfloat32_t vy_d = svreinterpret_f32_f64(svuzp1_f64(vy_d_tmp, vy_d_tmp));
                        svfloat32_t svsuper_block_scales = svmul_f32_x(pg32_4, vy_d, vx_d);
                        // process q8sum summation 256 bit route
                        const svint16_t q8sums_0 = svld1_s16(pg256_all, vy0[i].bsums);
                        const svint16_t q8sums_1 = svld1_s16(pg256_all, vy1[i].bsums);
                        const svint16_t q6scales_0 = svunpklo_s16(svld1_s8(pg256_all, scale0));
                        const svint16_t q6scales_1 = svunpklo_s16(svld1_s8(pg256_all, scale1));
                        const svint64_t prod = svdup_n_s64(0);
                        svint32_t isum_tmp1  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_0, q6scales_0));
                        svint32_t isum_tmp2  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_0, q6scales_1));
                        svint32_t isum_tmp3  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_1, q6scales_0));
                        svint32_t isum_tmp4  = svreinterpret_s32_s64(svdot_s64(prod, q8sums_1, q6scales_1));
                        svint32_t isum_tmp5  = svtrn1_s32(isum_tmp1, isum_tmp2);
                        svint32_t isum_tmp6  = svtrn1_s32(isum_tmp3, isum_tmp4);
                        svint32_t isum_tmp7  = svreinterpret_s32_s64(svtrn2_s64(svreinterpret_s64_s32(isum_tmp5), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t isum_tmp8  = svreinterpret_s32_s64(svtrn1_s64(svreinterpret_s64_s32(isum_tmp5), svreinterpret_s64_s32(isum_tmp6)));
                        svint32_t isum_tmp9  = svadd_s32_x(pg256_all, isum_tmp7, isum_tmp8);
                        svint32_t isum_tmp10 = svreinterpret_s32_u8(svext_u8(svreinterpret_u8_s32(isum_tmp9), svreinterpret_u8_s32(isum_tmp9), 16));
                        svint32_t svisum_mins = svadd_s32_z(pg32_4, isum_tmp9, isum_tmp10);

                        // process mmla
                        svint8_t l0, l1, r0, r1;
                        svint32_t isum_tmp = svdup_n_s32(0);
                        for (int j = 0; j < QK_K/128; ++j) {
                            for (int k = 0; k < 8; k+=2) { // process 2 block
                                svuint8_t qhbits_0  = svld1_u8(pg256_all, qh0);
                                svuint8_t qhbits_1  = svld1_u8(pg256_all, qh1);
                                svuint8_t q6bits_0  = svld1_u8(pg256_all, ql0+32*((k%4)/2));
                                svuint8_t q6bits_1  = svld1_u8(pg256_all, ql1+32*((k%4)/2));
                                const int ql_pos = (k/4)*4;
                                svuint8_t q6bytes_0_lo = (ql_pos < 4) ? svand_n_u8_x(pg256_all, q6bits_0, 0xf) : svlsr_n_u8_x(pg256_all, q6bits_0, 4);
                                svuint8_t q6bytes_1_lo = (ql_pos < 4) ? svand_n_u8_x(pg256_all, q6bits_1, 0xf) : svlsr_n_u8_x(pg256_all, q6bits_1, 4);
                                const int qh_pos = (k/2)*2;
                                svuint8_t q6bytes_0_hi = svand_n_u8_x(pg256_all, qhbits_0, 0x3 << qh_pos);
                                svuint8_t q6bytes_1_hi = svand_n_u8_x(pg256_all, qhbits_1, 0x3 << qh_pos);
                                svint8_t  q6bytes_0, q6bytes_1;
                                if (qh_pos <= 4) {
                                    q6bytes_0 = svreinterpret_s8_u8(svmla_n_u8_x(pg256_all, q6bytes_0_lo, q6bytes_0_hi, 1 << (4 - qh_pos)));
                                    q6bytes_1 = svreinterpret_s8_u8(svmla_n_u8_x(pg256_all, q6bytes_1_lo, q6bytes_1_hi, 1 << (4 - qh_pos)));
                                } else {
                                    q6bytes_0 = svreinterpret_s8_u8(svorr_u8_x(pg256_all, q6bytes_0_lo, svlsr_n_u8_x(pg256_all, q6bytes_0_hi, (qh_pos - 4))));
                                    q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg256_all, q6bytes_1_lo, svlsr_n_u8_x(pg256_all, q6bytes_1_hi, (qh_pos - 4))));
                                }
                                svint8_t  q8bytes_0 = svld1_s8(pg256_all, q80+32*(k/2));
                                svint8_t  q8bytes_1 = svld1_s8(pg256_all, q81+32*(k/2));
                                l0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                l1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q6bytes_0), svreinterpret_s64_s8(q6bytes_1)));
                                r0 = svreinterpret_s8_s64(svzip1_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                r1 = svreinterpret_s8_s64(svzip2_s64(svreinterpret_s64_s8(q8bytes_0), svreinterpret_s64_s8(q8bytes_1)));
                                svint32_t svscale0 = svzip1_s32(svdup_n_s32(scale0[k]), svdup_n_s32(scale1[k]));
                                svint32_t svscale1 = svzip1_s32(svdup_n_s32(scale0[k+1]), svdup_n_s32(scale1[k+1]));
                                isum_tmp = svmla_s32_x(pg256_all, isum_tmp, svmmla_s32(svdup_n_s32(0), r0, l0), svscale0);
                                isum_tmp = svmla_s32_x(pg256_all, isum_tmp, svmmla_s32(svdup_n_s32(0), r1, l1), svscale1);
                            }
                            qh0 += 32;  qh1 += 32;
                            ql0 += 64;  ql1 += 64;
                            q80 += 128; q81 += 128;
                            scale0 += 8; scale1 += 8;
                        } // end of for
                        svint32_t swap_isum_tmp = svext_s32(isum_tmp, isum_tmp, 4);
                        isum_tmp = svadd_s32_x(pg32_4, isum_tmp, swap_isum_tmp);
                        sum = svmla_f32_x(pg32_4, sum,
                                svcvt_f32_x(pg32_4, svmla_s32_x(pg32_4, isum_tmp,
                                        svisum_mins, svdup_n_s32(-32))),
                                svsuper_block_scales);
                    }
                } // end of case 256
                break;
            default:
                assert(false && "Unsupported vector length");
                break;
        } // end of switch

        svst1_f32(pg32_2, s, sum);
        svst1_f32(pg32_2, s + bs, svreinterpret_f32_u8(svext_u8(svreinterpret_u8_f32(sum), svdup_n_u8(0), 8)));

        return;
    }
#elif defined(__ARM_FEATURE_MATMUL_INT8)
    if (nrc == 2) {
        const block_q6_K * GGML_RESTRICT x0 = x;
        const block_q6_K * GGML_RESTRICT x1 = (const block_q6_K *) ((const uint8_t *)vx + bx);
        const block_q8_K * GGML_RESTRICT y0 = y;
        const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *) ((const uint8_t *)vy + by);

        float32x4_t vfsum = vdupq_n_f32(0.0f);

        for (int i = 0; i < nb; ++i, ++x0, ++x1, ++y0, ++y1) {
            const uint8_t * GGML_RESTRICT ql0 = x0->ql;
            const uint8_t * GGML_RESTRICT ql1 = x1->ql;
            const uint8_t * GGML_RESTRICT qh0 = x0->qh;
            const uint8_t * GGML_RESTRICT qh1 = x1->qh;
            const  int8_t * GGML_RESTRICT qy0 = y0->qs;
            const  int8_t * GGML_RESTRICT qy1 = y1->qs;

            const uint8x16_t mone = vdupq_n_u8(0x30);
            const uint8x16_t  m4b = vdupq_n_u8(0x0f);

            int32x4_t visum = vdupq_n_s32(0);

            // process 8 blocks per iteration, totally 16 blocks
            for (int j = 0; j < 2; ++j, qh0 += 32, ql0 += 64, qh1 += 32, ql1 += 64) {
                int8x16_t vx0[8], vx1[8];

                // de-quantize vx0[8]
                {
                    const uint8x16x2_t qh_bits = vld1q_u8_x2(qh0);
                    const uint8x16x4_t ql_bits = vld1q_u8_x4(ql0);

                    uint8x16_t q6h_0 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 4));
                    uint8x16_t q6h_1 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 4));
                    uint8x16_t q6h_2 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 2));
                    uint8x16_t q6h_3 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 2));

                    vx0[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[0], m4b), q6h_0));
                    vx0[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[1], m4b), q6h_1));
                    vx0[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[2], m4b), q6h_2));
                    vx0[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[3], m4b), q6h_3));

                    q6h_0 = vandq_u8(mone, qh_bits.val[0]);
                    q6h_1 = vandq_u8(mone, qh_bits.val[1]);
                    q6h_2 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[0], 2));
                    q6h_3 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[1], 2));

                    vx0[4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[0], 4), q6h_0));
                    vx0[5] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[1], 4), q6h_1));
                    vx0[6] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[2], 4), q6h_2));
                    vx0[7] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[3], 4), q6h_3));
                }

                // de-quantize vx1[8]
                {
                    const uint8x16x2_t qh_bits = vld1q_u8_x2(qh1);
                    const uint8x16x4_t ql_bits = vld1q_u8_x4(ql1);

                    uint8x16_t q6h_0 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 4));
                    uint8x16_t q6h_1 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 4));
                    uint8x16_t q6h_2 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 2));
                    uint8x16_t q6h_3 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 2));

                    vx1[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[0], m4b), q6h_0));
                    vx1[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[1], m4b), q6h_1));
                    vx1[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[2], m4b), q6h_2));
                    vx1[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[3], m4b), q6h_3));

                    q6h_0 = vandq_u8(mone, qh_bits.val[0]);
                    q6h_1 = vandq_u8(mone, qh_bits.val[1]);
                    q6h_2 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[0], 2));
                    q6h_3 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[1], 2));

                    vx1[4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[0], 4), q6h_0));
                    vx1[5] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[1], 4), q6h_1));
                    vx1[6] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[2], 4), q6h_2));
                    vx1[7] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[3], 4), q6h_3));
                }

                // process 16 elements (one block with same scale) per iteration
                // - vx = concat(ql, qh) - 32
                // - r1,r2,r3,r4 = smmla(vx, vy)
                for (int k = 0; k < 8; ++k) {
                    const int blk = j * 8 + k;

                    const int8x16_t vy0 = vld1q_s8(qy0);
                    const int8x16_t vy1 = vld1q_s8(qy1);
                    qy0 += 16;
                    qy1 += 16;

                    const int32x4_t block_scale = {
                        x0->scales[blk],
                        x0->scales[blk],
                        x1->scales[blk],
                        x1->scales[blk],
                    };

                    // calculate four results at once with outer product
                    const int8x16_t vx_l = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vx0[k]), vreinterpretq_s64_s8(vx1[k])));
                    const int8x16_t vx_h = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vx0[k]), vreinterpretq_s64_s8(vx1[k])));
                    const int8x16_t vy_l = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(vy0), vreinterpretq_s64_s8(vy1)));
                    const int8x16_t vy_h = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(vy0), vreinterpretq_s64_s8(vy1)));
                    int32x4_t vr = vdupq_n_s32(0);
                    vr = vmmlaq_s32(vr, vx_l, vy_l);
                    vr = vmmlaq_s32(vr, vx_h, vy_h);

                    // apply block scale, will NOT overflow
                    // block_scale * sum_256(int6*int8) <= 2^(8+8+6+8) = 30 bits
                    visum = vmlaq_s32(visum, vr, block_scale);
                }
            }

            // adjust bias, apply superblock scale
            {
                int32_t bias[4];
                // NEON doesn't support int16 dot product, fallback to separated mul and add
                const int16x8x2_t q8sums0 = vld1q_s16_x2(y0->bsums);
                const int16x8x2_t q8sums1 = vld1q_s16_x2(y1->bsums);

                int8x16_t scales_s8 = vld1q_s8(x0->scales);
                const int16x8x2_t q6scales0 = {{vmovl_s8(vget_low_s8(scales_s8)), vmovl_s8(vget_high_s8(scales_s8))}};
                scales_s8 = vld1q_s8(x1->scales);
                const int16x8x2_t q6scales1 = {{vmovl_s8(vget_low_s8(scales_s8)), vmovl_s8(vget_high_s8(scales_s8))}};

                int32x4_t prod;
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[0]), vget_low_s16 (q6scales0.val[0])),
                                           vmull_s16(vget_high_s16(q8sums0.val[0]), vget_high_s16(q6scales0.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[1]), vget_low_s16 (q6scales0.val[1])),
                                           vmull_s16(vget_high_s16(q8sums0.val[1]), vget_high_s16(q6scales0.val[1]))));
                bias[0] = vaddvq_s32(prod);
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[0]), vget_low_s16 (q6scales0.val[0])),
                                           vmull_s16(vget_high_s16(q8sums1.val[0]), vget_high_s16(q6scales0.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[1]), vget_low_s16 (q6scales0.val[1])),
                                           vmull_s16(vget_high_s16(q8sums1.val[1]), vget_high_s16(q6scales0.val[1]))));
                bias[1] = vaddvq_s32(prod);
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[0]), vget_low_s16 (q6scales1.val[0])),
                                           vmull_s16(vget_high_s16(q8sums0.val[0]), vget_high_s16(q6scales1.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums0.val[1]), vget_low_s16 (q6scales1.val[1])),
                                           vmull_s16(vget_high_s16(q8sums0.val[1]), vget_high_s16(q6scales1.val[1]))));
                bias[2] = vaddvq_s32(prod);
                prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[0]), vget_low_s16 (q6scales1.val[0])),
                                           vmull_s16(vget_high_s16(q8sums1.val[0]), vget_high_s16(q6scales1.val[0]))),
                                 vaddq_s32(vmull_s16(vget_low_s16 (q8sums1.val[1]), vget_low_s16 (q6scales1.val[1])),
                                           vmull_s16(vget_high_s16(q8sums1.val[1]), vget_high_s16(q6scales1.val[1]))));
                bias[3] = vaddvq_s32(prod);

                const int32x4_t vibias = vmulq_n_s32(vld1q_s32(bias), 32);

                const float32x4_t superblock_scale = {
                    GGML_CPU_FP16_TO_FP32(x0->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x0->d) * y1->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y0->d,
                    GGML_CPU_FP16_TO_FP32(x1->d) * y1->d,
                };

                visum = vsubq_s32(visum, vibias);
                vfsum = vmlaq_f32(vfsum, vcvtq_f32_s32(visum), superblock_scale);
            }
        }

        // vfsum = ABCD -> ACBD
        // AC -> s, BD -> (s+bs)
        vfsum = vzip1q_f32(vfsum, vextq_f32(vfsum, vfsum, 2));
        vst1_f32(s,      vget_low_f32 (vfsum));
        vst1_f32(s + bs, vget_high_f32(vfsum));

        return;
    }
#endif

#ifdef __ARM_FEATURE_SVE
    float sum = 0;
    svuint8_t m4b = svdup_n_u8(0xf);
    svint32_t vzero = svdup_n_s32(0);
    svuint8_t mone = svdup_n_u8(0x30);
    svint8_t q6bytes_1, q6bytes_2, q6bytes_3, q6bytes_4;
    svuint8_t q6h_1, q6h_2, q6h_3, q6h_4;

    for (int i = 0; i < nb; ++i) {
        const float d_all = GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q6 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const int8_t * GGML_RESTRICT scale = x[i].scales;

        const svbool_t pg16_8 = svptrue_pat_b16(SV_VL8);
        const svint16_t q8sums_1 = svld1_s16(pg16_8, y[i].bsums);
        const svint16_t q8sums_2 = svld1_s16(pg16_8, y[i].bsums + 8);
        const svint16_t q6scales_1 = svunpklo_s16(svld1_s8(svptrue_pat_b8(SV_VL8), scale));
        const svint16_t q6scales_2 = svunpklo_s16(svld1_s8(svptrue_pat_b8(SV_VL8), scale + 8));
        const svint64_t prod = svdup_n_s64(0);
        int32_t isum_mins = svaddv_s64(svptrue_b64(), svadd_s64_x(svptrue_b64(), svdot_s64(prod, q8sums_1, q6scales_1),
                                                                                 svdot_s64(prod, q8sums_2, q6scales_2)));
        int32_t isum = 0;

        switch (vector_length) {
            case 128:
                {
                    const svbool_t pg32_4 = svptrue_pat_b32(SV_VL4);
                    const svbool_t pg8_16 = svptrue_pat_b8(SV_VL16);
                    svint32_t isum_tmp = svdup_n_s32(0);
                    for (int j = 0; j < QK_K/128; ++j) {
                        svuint8_t qhbits_1 = svld1_u8(pg8_16, qh);
                        svuint8_t qhbits_2 = svld1_u8(pg8_16, qh+16);
                        qh += 32;
                        svuint8_t q6bits_1 = svld1_u8(pg8_16, q6);
                        svuint8_t q6bits_2 = svld1_u8(pg8_16, q6+16);
                        svuint8_t q6bits_3 = svld1_u8(pg8_16, q6+32);
                        svuint8_t q6bits_4 = svld1_u8(pg8_16, q6+48);
                        q6 += 64;
                        svint8_t q8bytes_1 = svld1_s8(pg8_16, q8);
                        svint8_t q8bytes_2 = svld1_s8(pg8_16, q8+16);
                        svint8_t q8bytes_3 = svld1_s8(pg8_16, q8+32);
                        svint8_t q8bytes_4 = svld1_s8(pg8_16, q8+48);
                        q8 += 64;

                        q6h_1 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_1, 4));
                        q6h_2 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_2, 4));
                        q6h_3 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_1, 2));
                        q6h_4 = svand_u8_x(pg16_8, mone, svlsl_n_u8_x(pg16_8, qhbits_2, 2));
                        q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_1, m4b), q6h_1));
                        q6bytes_2 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_2, m4b), q6h_2));
                        q6bytes_3 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_3, m4b), q6h_3));
                        q6bytes_4 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svand_u8_x(pg8_16, q6bits_4, m4b), q6h_4));
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_1, q8bytes_1), scale[0]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_2, q8bytes_2), scale[1]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_3, q8bytes_3), scale[2]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_4, q8bytes_4), scale[3]);

                        scale += 4;
                        q8bytes_1 = svld1_s8(pg8_16, q8);
                        q8bytes_2 = svld1_s8(pg8_16, q8+16);
                        q8bytes_3 = svld1_s8(pg8_16, q8+32);
                        q8bytes_4 = svld1_s8(pg8_16, q8+48);
                        q8 += 64;

                        q6h_1 = svand_u8_x(pg16_8, mone, qhbits_1);
                        q6h_2 = svand_u8_x(pg16_8, mone, qhbits_2);
                        q6h_3 = svand_u8_x(pg16_8, mone, svlsr_n_u8_x(pg16_8, qhbits_1, 2));
                        q6h_4 = svand_u8_x(pg16_8, mone, svlsr_n_u8_x(pg16_8, qhbits_2, 2));
                        q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_1, 4), q6h_1));
                        q6bytes_2 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_2, 4), q6h_2));
                        q6bytes_3 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_3, 4), q6h_3));
                        q6bytes_4 = svreinterpret_s8_u8(svorr_u8_x(pg8_16, svlsr_n_u8_x(pg8_16, q6bits_4, 4), q6h_4));
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_1, q8bytes_1), scale[0]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_2, q8bytes_2), scale[1]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_3, q8bytes_3), scale[2]);
                        isum_tmp = svmla_n_s32_x(pg32_4, isum_tmp, svdot_s32(vzero, q6bytes_4, q8bytes_4), scale[3]);
                        scale += 4;
                    }
                    isum += svaddv_s32(pg32_4, isum_tmp);
                    sum += d_all * y[i].d * (isum - 32 * isum_mins);
                }
                break;
            case 256:
            case 512:
                {
                    const svbool_t pg8_2 = svptrue_pat_b8(SV_VL2);
                    const svbool_t pg32_8 = svptrue_pat_b32(SV_VL8);
                    const svbool_t pg8_32 = svptrue_pat_b8(SV_VL32);
                    svint32_t isum_tmp = svdup_n_s32(0);
                    for (int j = 0; j < QK_K/128; j++) {
                        svuint8_t qhbits_1 = svld1_u8(pg8_32, qh);
                        qh += 32;
                        svuint8_t q6bits_1 = svld1_u8(pg8_32, q6);
                        svuint8_t q6bits_2 = svld1_u8(pg8_32, q6+32);
                        q6 += 64;
                        svint8_t q8bytes_1 = svld1_s8(pg8_32, q8);
                        svint8_t q8bytes_2 = svld1_s8(pg8_32, q8+32);
                        svint8_t q8bytes_3 = svld1_s8(pg8_32, q8+64);
                        svint8_t q8bytes_4 = svld1_s8(pg8_32, q8+96);
                        q8 += 128;
                        q6h_1 = svand_u8_x(pg8_32, mone, svlsl_n_u8_x(pg8_32, qhbits_1, 4));
                        q6h_2 = svand_u8_x(pg8_32, mone, svlsl_n_u8_x(pg8_32, qhbits_1, 2));
                        q6h_3 = svand_u8_x(pg8_32, mone, qhbits_1);
                        q6h_4 = svand_u8_x(pg8_32, mone, svlsr_n_u8_x(pg8_32, qhbits_1, 2));
                        q6bytes_1 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svand_u8_x(pg8_32, q6bits_1, m4b), q6h_1));
                        q6bytes_2 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svand_u8_x(pg8_32, q6bits_2, m4b), q6h_2));
                        q6bytes_3 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svlsr_n_u8_x(pg8_32, q6bits_1, 4), q6h_3));
                        q6bytes_4 = svreinterpret_s8_u8(svorr_u8_x(pg8_32, svlsr_n_u8_x(pg8_32, q6bits_2, 4), q6h_4));

                        svint8_t scale_lane_1_tmp = svld1_s8(pg8_2, scale);
                        scale_lane_1_tmp= svzip1_s8(scale_lane_1_tmp, scale_lane_1_tmp);
                        scale_lane_1_tmp= svzip1_s8(scale_lane_1_tmp, scale_lane_1_tmp);
                        svint8_t scale_lane_2_tmp = svld1_s8(pg8_2, scale+2);
                        scale_lane_2_tmp = svzip1_s8(scale_lane_2_tmp, scale_lane_2_tmp);
                        scale_lane_2_tmp = svzip1_s8(scale_lane_2_tmp, scale_lane_2_tmp);
                        svint8_t scale_lane_3_tmp = svld1_s8(pg8_2, scale+4);
                        scale_lane_3_tmp = svzip1_s8(scale_lane_3_tmp, scale_lane_3_tmp);
                        scale_lane_3_tmp = svzip1_s8(scale_lane_3_tmp, scale_lane_3_tmp);
                        svint8_t scale_lane_4_tmp = svld1_s8(pg8_2, scale+6);
                        scale_lane_4_tmp = svzip1_s8(scale_lane_4_tmp, scale_lane_4_tmp);
                        scale_lane_4_tmp = svzip1_s8(scale_lane_4_tmp, scale_lane_4_tmp);
                        svint32_t scale_lane_1 = svunpklo_s32(svunpklo_s16(scale_lane_1_tmp));
                        svint32_t scale_lane_2 = svunpklo_s32(svunpklo_s16(scale_lane_2_tmp));
                        svint32_t scale_lane_3 = svunpklo_s32(svunpklo_s16(scale_lane_3_tmp));
                        svint32_t scale_lane_4 = svunpklo_s32(svunpklo_s16(scale_lane_4_tmp));

                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_1, q8bytes_1), scale_lane_1);
                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_2, q8bytes_2), scale_lane_2);
                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_3, q8bytes_3), scale_lane_3);
                        isum_tmp = svmla_s32_x(pg32_8, isum_tmp, svdot_s32(vzero, q6bytes_4, q8bytes_4), scale_lane_4);
                        scale += 8;
                    }
                    isum += svaddv_s32(pg32_8, isum_tmp);
                    sum += d_all * y[i].d * (isum - 32 * isum_mins);
                }
                break;
            default:
                assert(false && "Unsupported vector length");
                break;
        }
    }

    *s = sum;

#elif __ARM_NEON
    float sum = 0;

    const uint8x16_t m4b = vdupq_n_u8(0xF);
    const int32x4_t  vzero = vdupq_n_s32(0);
    //const int8x16_t  m32s = vdupq_n_s8(32);

    const uint8x16_t mone = vdupq_n_u8(3);

    ggml_int8x16x4_t q6bytes;
    ggml_uint8x16x4_t q6h;

    for (int i = 0; i < nb; ++i) {

        const float d_all = GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q6 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const int8_t * GGML_RESTRICT scale = x[i].scales;

        const ggml_int16x8x2_t q8sums = ggml_vld1q_s16_x2(y[i].bsums);
        const int8x16_t scales = vld1q_s8(scale);
        const ggml_int16x8x2_t q6scales = {{vmovl_s8(vget_low_s8(scales)), vmovl_s8(vget_high_s8(scales))}};

        const int32x4_t prod = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16 (q8sums.val[0]), vget_low_s16 (q6scales.val[0])),
                                                   vmull_s16(vget_high_s16(q8sums.val[0]), vget_high_s16(q6scales.val[0]))),
                                         vaddq_s32(vmull_s16(vget_low_s16 (q8sums.val[1]), vget_low_s16 (q6scales.val[1])),
                                                   vmull_s16(vget_high_s16(q8sums.val[1]), vget_high_s16(q6scales.val[1]))));
        int32_t isum_mins = vaddvq_s32(prod);

        int32_t isum = 0;

        for (int j = 0; j < QK_K/128; ++j) {

            ggml_uint8x16x2_t qhbits = ggml_vld1q_u8_x2(qh); qh += 32;
            ggml_uint8x16x4_t q6bits = ggml_vld1q_u8_x4(q6); q6 += 64;
            ggml_int8x16x4_t q8bytes = ggml_vld1q_s8_x4(q8); q8 += 64;

            q6h.val[0] = vshlq_n_u8(vandq_u8(mone, qhbits.val[0]), 4);
            q6h.val[1] = vshlq_n_u8(vandq_u8(mone, qhbits.val[1]), 4);
            uint8x16_t shifted = vshrq_n_u8(qhbits.val[0], 2);
            q6h.val[2] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 2);
            q6h.val[3] = vshlq_n_u8(vandq_u8(mone, shifted), 4);

            //q6bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[0], m4b), q6h.val[0])), m32s);
            //q6bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[1], m4b), q6h.val[1])), m32s);
            //q6bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[2], m4b), q6h.val[2])), m32s);
            //q6bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[3], m4b), q6h.val[3])), m32s);
            q6bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[0], m4b), q6h.val[0]));
            q6bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[1], m4b), q6h.val[1]));
            q6bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[2], m4b), q6h.val[2]));
            q6bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.val[3], m4b), q6h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[0], q8bytes.val[0])) * scale[0] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[1], q8bytes.val[1])) * scale[1] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[2], q8bytes.val[2])) * scale[2] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[3], q8bytes.val[3])) * scale[3];

            scale += 4;

            q8bytes = ggml_vld1q_s8_x4(q8); q8 += 64;

            shifted = vshrq_n_u8(qhbits.val[0], 4);
            q6h.val[0] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 4);
            q6h.val[1] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[0], 6);
            q6h.val[2] = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qhbits.val[1], 6);
            q6h.val[3] = vshlq_n_u8(vandq_u8(mone, shifted), 4);

            //q6bytes.val[0] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[0], 4), q6h.val[0])), m32s);
            //q6bytes.val[1] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[1], 4), q6h.val[1])), m32s);
            //q6bytes.val[2] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[2], 4), q6h.val[2])), m32s);
            //q6bytes.val[3] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[3], 4), q6h.val[3])), m32s);
            q6bytes.val[0] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[0], 4), q6h.val[0]));
            q6bytes.val[1] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[1], 4), q6h.val[1]));
            q6bytes.val[2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[2], 4), q6h.val[2]));
            q6bytes.val[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.val[3], 4), q6h.val[3]));

            isum += vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[0], q8bytes.val[0])) * scale[0] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[1], q8bytes.val[1])) * scale[1] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[2], q8bytes.val[2])) * scale[2] +
                    vaddvq_s32(ggml_vdotq_s32(vzero, q6bytes.val[3], q8bytes.val[3])) * scale[3];
            scale += 4;
        }
        //sum += isum * d_all * y[i].d;
        sum += d_all * y[i].d * (isum - 32 * isum_mins);

    }
    *s = sum;
#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q6_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_NEON)
#if defined(_MSC_VER)
#define GGML_ARM_Q6K_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_Q6K_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

static inline int32_t ggml_arm_q6_K_bias_dot(const ggml_int16x8x2_t q8sums, const ggml_int16x8x2_t q6scales) {
    const int32x4_t prod = vaddq_s32(
        vaddq_s32(vmull_s16(vget_low_s16 (q8sums.val[0]), vget_low_s16 (q6scales.val[0])),
                  vmull_s16(vget_high_s16(q8sums.val[0]), vget_high_s16(q6scales.val[0]))),
        vaddq_s32(vmull_s16(vget_low_s16 (q8sums.val[1]), vget_low_s16 (q6scales.val[1])),
                  vmull_s16(vget_high_s16(q8sums.val[1]), vget_high_s16(q6scales.val[1]))));
    return vaddvq_s32(prod);
}

static inline void ggml_arm_q6_K_unpack_128(const uint8_t * GGML_RESTRICT ql, const uint8_t * GGML_RESTRICT qh,
        const uint8x16_t mone, const uint8x16_t m4b, int8x16_t vx[8]) {
    const ggml_uint8x16x2_t qh_bits = ggml_vld1q_u8_x2(qh);
    const ggml_uint8x16x4_t ql_bits = ggml_vld1q_u8_x4(ql);

    uint8x16_t q6h_0 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 4));
    uint8x16_t q6h_1 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 4));
    uint8x16_t q6h_2 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[0], 2));
    uint8x16_t q6h_3 = vandq_u8(mone, vshlq_n_u8(qh_bits.val[1], 2));

    vx[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[0], m4b), q6h_0));
    vx[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[1], m4b), q6h_1));
    vx[2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[2], m4b), q6h_2));
    vx[3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_bits.val[3], m4b), q6h_3));

    q6h_0 = vandq_u8(mone, qh_bits.val[0]);
    q6h_1 = vandq_u8(mone, qh_bits.val[1]);
    q6h_2 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[0], 2));
    q6h_3 = vandq_u8(mone, vshrq_n_u8(qh_bits.val[1], 2));

    vx[4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[0], 4), q6h_0));
    vx[5] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[1], 4), q6h_1));
    vx[6] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[2], 4), q6h_2));
    vx[7] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql_bits.val[3], 4), q6h_3));
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void ggml_arm_q6_K_rows_2x4_i8mm(
        int nb, int n_rows_even, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, bool store_c3) {
    const uint8x16_t mone = vdupq_n_u8(0x30);
    const uint8x16_t m4b  = vdupq_n_u8(0x0f);
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r < n_rows_even; r += 2) {
        const block_q6_K * GGML_RESTRICT x0 = (const block_q6_K *)(base + (size_t)r * bx);
        const block_q6_K * GGML_RESTRICT x1 = (const block_q6_K *)(base + (size_t)(r + 1) * bx);
        float sum00 = 0.0f, sum01 = 0.0f, sum02 = 0.0f, sum03 = 0.0f;
        float sum10 = 0.0f, sum11 = 0.0f, sum12 = 0.0f, sum13 = 0.0f;

        for (int i = 0; i < nb; ++i) {
            const int8x16_t sc0_s8 = vld1q_s8(x0[i].scales);
            const int8x16_t sc1_s8 = vld1q_s8(x1[i].scales);
            const ggml_int16x8x2_t q6s0 = {{vmovl_s8(vget_low_s8(sc0_s8)), vmovl_s8(vget_high_s8(sc0_s8))}};
            const ggml_int16x8x2_t q6s1 = {{vmovl_s8(vget_low_s8(sc1_s8)), vmovl_s8(vget_high_s8(sc1_s8))}};

            const ggml_int16x8x2_t ys0 = ggml_vld1q_s16_x2(y0[i].bsums);
            const ggml_int16x8x2_t ys1 = ggml_vld1q_s16_x2(y1[i].bsums);
            const ggml_int16x8x2_t ys2 = ggml_vld1q_s16_x2(y2[i].bsums);
            const ggml_int16x8x2_t ys3 = ggml_vld1q_s16_x2(y3[i].bsums);

            const int32_t b00 = ggml_arm_q6_K_bias_dot(ys0, q6s0);
            const int32_t b01 = ggml_arm_q6_K_bias_dot(ys1, q6s0);
            const int32_t b02 = ggml_arm_q6_K_bias_dot(ys2, q6s0);
            const int32_t b03 = ggml_arm_q6_K_bias_dot(ys3, q6s0);
            const int32_t b10 = ggml_arm_q6_K_bias_dot(ys0, q6s1);
            const int32_t b11 = ggml_arm_q6_K_bias_dot(ys1, q6s1);
            const int32_t b12 = ggml_arm_q6_K_bias_dot(ys2, q6s1);
            const int32_t b13 = ggml_arm_q6_K_bias_dot(ys3, q6s1);

            int32x4_t visum01 = vdupq_n_s32(0);
            int32x4_t visum23 = vdupq_n_s32(0);

            for (int j = 0; j < QK_K / 128; ++j) {
                int8x16_t vx0[8], vx1[8];
                ggml_arm_q6_K_unpack_128(x0[i].ql + 64 * j, x0[i].qh + 32 * j, mone, m4b, vx0);
                ggml_arm_q6_K_unpack_128(x1[i].ql + 64 * j, x1[i].qh + 32 * j, mone, m4b, vx1);

                const int8_t * qy0 = y0[i].qs + 128 * j;
                const int8_t * qy1 = y1[i].qs + 128 * j;
                const int8_t * qy2 = y2[i].qs + 128 * j;
                const int8_t * qy3 = y3[i].qs + 128 * j;

                for (int k = 0; k < 8; ++k) {
                    const int blk = j * 8 + k;
                    const int32x4_t block_scale = {
                        x0[i].scales[blk], x0[i].scales[blk],
                        x1[i].scales[blk], x1[i].scales[blk],
                    };
                    const int64x2_t vx0_64 = vreinterpretq_s64_s8(vx0[k]);
                    const int64x2_t vx1_64 = vreinterpretq_s64_s8(vx1[k]);
                    const int8x16_t vx_l = vreinterpretq_s8_s64(vzip1q_s64(vx0_64, vx1_64));
                    const int8x16_t vx_h = vreinterpretq_s8_s64(vzip2q_s64(vx0_64, vx1_64));

                    const int64x2_t vy0_64 = vreinterpretq_s64_s8(vld1q_s8(qy0 + 16 * k));
                    const int64x2_t vy1_64 = vreinterpretq_s64_s8(vld1q_s8(qy1 + 16 * k));
                    int32x4_t vr01 = vmmlaq_s32(vdupq_n_s32(0), vx_l, vreinterpretq_s8_s64(vzip1q_s64(vy0_64, vy1_64)));
                    vr01 = vmmlaq_s32(vr01, vx_h, vreinterpretq_s8_s64(vzip2q_s64(vy0_64, vy1_64)));
                    visum01 = vmlaq_s32(visum01, vr01, block_scale);

                    const int64x2_t vy2_64 = vreinterpretq_s64_s8(vld1q_s8(qy2 + 16 * k));
                    const int64x2_t vy3_64 = vreinterpretq_s64_s8(vld1q_s8(qy3 + 16 * k));
                    int32x4_t vr23 = vmmlaq_s32(vdupq_n_s32(0), vx_l, vreinterpretq_s8_s64(vzip1q_s64(vy2_64, vy3_64)));
                    vr23 = vmmlaq_s32(vr23, vx_h, vreinterpretq_s8_s64(vzip2q_s64(vy2_64, vy3_64)));
                    visum23 = vmlaq_s32(visum23, vr23, block_scale);
                }
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a01[4], a23[4];
            vst1q_s32(a01, visum01);
            vst1q_s32(a23, visum23);

            sum00 += xd0 * y0[i].d * (a01[0] - 32 * b00);
            sum01 += xd0 * y1[i].d * (a01[1] - 32 * b01);
            sum02 += xd0 * y2[i].d * (a23[0] - 32 * b02);
            sum03 += xd0 * y3[i].d * (a23[1] - 32 * b03);
            sum10 += xd1 * y0[i].d * (a01[2] - 32 * b10);
            sum11 += xd1 * y1[i].d * (a01[3] - 32 * b11);
            sum12 += xd1 * y2[i].d * (a23[2] - 32 * b12);
            sum13 += xd1 * y3[i].d * (a23[3] - 32 * b13);
        }

        o0[r] = sum00; o0[r + 1] = sum10;
        o1[r] = sum01; o1[r + 1] = sum11;
        o2[r] = sum02; o2[r + 1] = sum12;
        if (store_c3) { o3[r] = sum03; o3[r + 1] = sum13; }
    }
}

static void ggml_arm_q6_K_rows_2x2_i8mm(
        int nb, int n_rows_even, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * GGML_RESTRICT y0, const block_q8_K * GGML_RESTRICT y1,
        float * GGML_RESTRICT o0, float * GGML_RESTRICT o1) {
    const uint8x16_t mone = vdupq_n_u8(0x30);
    const uint8x16_t m4b  = vdupq_n_u8(0x0f);

    for (int r = 0; r < n_rows_even; r += 2) {
        const block_q6_K * GGML_RESTRICT x0 = (const block_q6_K *)(base + (size_t)r * bx);
        const block_q6_K * GGML_RESTRICT x1 = (const block_q6_K *)(base + (size_t)(r + 1) * bx);
        float sum00 = 0.0f, sum01 = 0.0f;
        float sum10 = 0.0f, sum11 = 0.0f;

        for (int i = 0; i < nb; ++i) {
            const int8x16_t sc0_s8 = vld1q_s8(x0[i].scales);
            const int8x16_t sc1_s8 = vld1q_s8(x1[i].scales);
            const ggml_int16x8x2_t q6s0 = {{vmovl_s8(vget_low_s8(sc0_s8)), vmovl_s8(vget_high_s8(sc0_s8))}};
            const ggml_int16x8x2_t q6s1 = {{vmovl_s8(vget_low_s8(sc1_s8)), vmovl_s8(vget_high_s8(sc1_s8))}};

            const ggml_int16x8x2_t ys0 = ggml_vld1q_s16_x2(y0[i].bsums);
            const ggml_int16x8x2_t ys1 = ggml_vld1q_s16_x2(y1[i].bsums);

            const int32_t b00 = ggml_arm_q6_K_bias_dot(ys0, q6s0);
            const int32_t b01 = ggml_arm_q6_K_bias_dot(ys1, q6s0);
            const int32_t b10 = ggml_arm_q6_K_bias_dot(ys0, q6s1);
            const int32_t b11 = ggml_arm_q6_K_bias_dot(ys1, q6s1);

            int32x4_t visum = vdupq_n_s32(0);

            for (int j = 0; j < QK_K / 128; ++j) {
                int8x16_t vx0[8], vx1[8];
                ggml_arm_q6_K_unpack_128(x0[i].ql + 64 * j, x0[i].qh + 32 * j, mone, m4b, vx0);
                ggml_arm_q6_K_unpack_128(x1[i].ql + 64 * j, x1[i].qh + 32 * j, mone, m4b, vx1);

                const int8_t * qy0 = y0[i].qs + 128 * j;
                const int8_t * qy1 = y1[i].qs + 128 * j;

                for (int k = 0; k < 8; ++k) {
                    const int blk = j * 8 + k;
                    const int32x4_t block_scale = {
                        x0[i].scales[blk], x0[i].scales[blk],
                        x1[i].scales[blk], x1[i].scales[blk],
                    };
                    const int64x2_t vx0_64 = vreinterpretq_s64_s8(vx0[k]);
                    const int64x2_t vx1_64 = vreinterpretq_s64_s8(vx1[k]);
                    const int64x2_t vy0_64 = vreinterpretq_s64_s8(vld1q_s8(qy0 + 16 * k));
                    const int64x2_t vy1_64 = vreinterpretq_s64_s8(vld1q_s8(qy1 + 16 * k));
                    int32x4_t vr = vmmlaq_s32(vdupq_n_s32(0),
                            vreinterpretq_s8_s64(vzip1q_s64(vx0_64, vx1_64)),
                            vreinterpretq_s8_s64(vzip1q_s64(vy0_64, vy1_64)));
                    vr = vmmlaq_s32(vr,
                            vreinterpretq_s8_s64(vzip2q_s64(vx0_64, vx1_64)),
                            vreinterpretq_s8_s64(vzip2q_s64(vy0_64, vy1_64)));
                    visum = vmlaq_s32(visum, vr, block_scale);
                }
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a[4];
            vst1q_s32(a, visum);

            sum00 += xd0 * y0[i].d * (a[0] - 32 * b00);
            sum01 += xd0 * y1[i].d * (a[1] - 32 * b01);
            sum10 += xd1 * y0[i].d * (a[2] - 32 * b10);
            sum11 += xd1 * y1[i].d * (a[3] - 32 * b11);
        }

        o0[r] = sum00; o0[r + 1] = sum10;
        o1[r] = sum01; o1[r + 1] = sum11;
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

GGML_ARM_Q6K_ALWAYS_INLINE void ggml_arm_q6_K_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int C) {
    const uint8x16_t mone = vdupq_n_u8(0x30);
    const uint8x16_t m4b  = vdupq_n_u8(0x0f);
    const int32x4_t vzero = vdupq_n_s32(0);
    const block_q8_K * y[4];
    for (int c = 0; c < C; ++c) {
        y[c] = (const block_q8_K *)vy[c];
    }

    for (int r = r_start; r < n_rows; ++r) {
        const block_q6_K * GGML_RESTRICT x = (const block_q6_K *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            const int8x16_t sc_s8 = vld1q_s8(x[i].scales);
            const ggml_int16x8x2_t q6s = {{vmovl_s8(vget_low_s8(sc_s8)), vmovl_s8(vget_high_s8(sc_s8))}};
            int32_t b_arr[4];
            int32x4_t acc[4];
            for (int c = 0; c < C; ++c) {
                b_arr[c] = ggml_arm_q6_K_bias_dot(ggml_vld1q_s16_x2(y[c][i].bsums), q6s);
                acc[c] = vzero;
            }

            for (int j = 0; j < QK_K / 128; ++j) {
                int8x16_t vx[8];
                ggml_arm_q6_K_unpack_128(x[i].ql + 64 * j, x[i].qh + 32 * j, mone, m4b, vx);
                const int32x4_t sc0 = vmovl_s16(vget_low_s16(q6s.val[j]));
                const int32x4_t sc1 = vmovl_s16(vget_high_s16(q6s.val[j]));
                for (int c = 0; c < C; ++c) {
                    const int8_t * qy = y[c][i].qs + 128 * j;
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[0], vld1q_s8(qy +   0)), sc0, 0);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[1], vld1q_s8(qy +  16)), sc0, 1);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[2], vld1q_s8(qy +  32)), sc0, 2);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[3], vld1q_s8(qy +  48)), sc0, 3);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[4], vld1q_s8(qy +  64)), sc1, 0);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[5], vld1q_s8(qy +  80)), sc1, 1);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[6], vld1q_s8(qy +  96)), sc1, 2);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, vx[7], vld1q_s8(qy + 112)), sc1, 3);
                }
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            for (int c = 0; c < C; ++c) {
                sumv[c] += xd * y[c][i].d * (vaddvq_s32(acc[c]) - 32 * b_arr[c]);
            }
        }

        for (int c = 0; c < C; ++c) {
            out[c][r] = sumv[c];
        }
    }
}

static void ggml_arm_q6_K_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_q6_K_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 2);
}

static void ggml_arm_q6_K_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_q6_K_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 3);
}

static void ggml_arm_q6_K_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_q6_K_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 4);
}
#undef GGML_ARM_Q6K_ALWAYS_INLINE
#endif // __ARM_NEON

void ggml_vec_dot_q6_K_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_q6_K_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
    int r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_q6_K_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        r = r2;
    } else if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_q6_K_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        r = r2;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    if (r < n_rows) {
        if (n_cols == 2) {
            ggml_arm_q6_K_rows_1x2_neon(nb, r, n_rows, base, bx, vy, out);
        } else if (n_cols == 3) {
            ggml_arm_q6_K_rows_1x3_neon(nb, r, n_rows, base, bx, vy, out);
        } else {
            ggml_arm_q6_K_rows_1x4_neon(nb, r, n_rows, base, bx, vy, out);
        }
    }
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_q6_K_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

#if defined (__ARM_NEON)
static const int8_t keven_signs_q2xs[1024] = {
     1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1,  1,
     1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1,
     1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1, -1,
     1,  1, -1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1,  1,
     1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,
     1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,
     1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1, -1,
     1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,  1,
     1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1,  1,
     1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1, -1,
     1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1,  1,
     1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1, -1,
     1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1,  1,
     1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1, -1,
     1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1,  1,
     1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1,  1,
     1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1, -1,
     1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1,  1,
     1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1, -1,
     1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,  1,
     1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1, -1,
     1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1,  1,
     1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1,  1,
     1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1,
};
#endif

void ggml_vec_dot_iq2_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    ggml_int8x16x4_t q2u;
    ggml_int8x16x4_t q2s;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        float sumf1 = 0, sumf2 = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            q2u.val[0] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[ 0])), vld1_s8((const void *)(iq2xxs_grid + aux8[ 1])));
            q2u.val[1] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[ 2])), vld1_s8((const void *)(iq2xxs_grid + aux8[ 3])));
            q2u.val[2] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[ 8])), vld1_s8((const void *)(iq2xxs_grid + aux8[ 9])));
            q2u.val[3] = vcombine_s8(vld1_s8((const void *)(iq2xxs_grid + aux8[10])), vld1_s8((const void *)(iq2xxs_grid + aux8[11])));
            q2s.val[0] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >>  7) & 127))));
            q2s.val[1] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >> 21) & 127))));
            q2s.val[2] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[3] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[3] >>  7) & 127))));
            q2s.val[3] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[3] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[3] >> 21) & 127))));
            q2u.val[0] = vmulq_s8(q2u.val[0], q2s.val[0]);
            q2u.val[1] = vmulq_s8(q2u.val[1], q2s.val[1]);
            q2u.val[2] = vmulq_s8(q2u.val[2], q2s.val[2]);
            q2u.val[3] = vmulq_s8(q2u.val[3], q2s.val[3]);
            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[0], q8b.val[0]), q2u.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[2], q8b.val[2]), q2u.val[3], q8b.val[3]);
            sumf1 += vaddvq_s32(p1) * (0.5f + (aux32[1] >> 28));
            sumf2 += vaddvq_s32(p2) * (0.5f + (aux32[3] >> 28));
        }
        sumf += d*(sumf1 + sumf2);
    }
    *s = 0.25f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_xxs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__GNUC__) || defined(__clang__)
#define GGML_ARM_IQ2_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define GGML_ARM_IQ2_NOINLINE __declspec(noinline)
#else
#define GGML_ARM_IQ2_NOINLINE
#endif

#if defined(__ARM_NEON)
static inline int32_t ggml_arm_iq2xxs_unpack_32(
        const uint16_t * GGML_RESTRICT q2, const uint64_t * signs64,
        int8x16_t * w0, int8x16_t * w1) {
    uint32_t aux32[2];
    memcpy(aux32, q2, sizeof(aux32));
    const uint8_t * aux8 = (const uint8_t *)aux32;
    const int8x16_t u0 = vcombine_s8(
            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[0])),
            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[1])));
    const int8x16_t u1 = vcombine_s8(
            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[2])),
            vld1_s8((const int8_t *)(iq2xxs_grid + aux8[3])));
    const int8x16_t s0 = vcombine_s8(
            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  0) & 127))),
            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  7) & 127))));
    const int8x16_t s1 = vcombine_s8(
            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 14) & 127))),
            vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 21) & 127))));
    *w0 = vmulq_s8(u0, s0);
    *w1 = vmulq_s8(u1, s1);
    return (int32_t)(2u * (aux32[1] >> 28) + 1u);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_iq2xxs_zip_32(
        int8x16_t w0_l, int8x16_t w0_h, int8x16_t w1_l, int8x16_t w1_h,
        int8x16_t * r0, int8x16_t * r1, int8x16_t * r2, int8x16_t * r3) {
    const int64x2_t x0l = vreinterpretq_s64_s8(w0_l);
    const int64x2_t x0h = vreinterpretq_s64_s8(w0_h);
    const int64x2_t x1l = vreinterpretq_s64_s8(w1_l);
    const int64x2_t x1h = vreinterpretq_s64_s8(w1_h);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(x0l, x1l));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(x0l, x1l));
    *r2 = vreinterpretq_s8_s64(vzip1q_s64(x0h, x1h));
    *r3 = vreinterpretq_s8_s64(vzip2q_s64(x0h, x1h));
}

static GGML_ARM_IQ2_NOINLINE void ggml_arm_iq2_xxs_rows_2x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq2_xxs * GGML_RESTRICT x0 = (const block_iq2_xxs *)(base + (size_t)(r + 0) * bx);
        const block_iq2_xxs * GGML_RESTRICT x1 = (const block_iq2_xxs *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sum01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            const uint16_t * GGML_RESTRICT q2_0 = x0[i].qs;
            const uint16_t * GGML_RESTRICT q2_1 = x1[i].qs;
            int32x4_t acc00 = vdupq_n_s32(0);
            int32x4_t acc01 = vdupq_n_s32(0);

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                int8x16_t w0_l, w0_h, w1_l, w1_h, a0, a1, a2, a3, b0, b1, b2, b3;
                const int32_t sc0 = ggml_arm_iq2xxs_unpack_32(q2_0 + 4 * ib32, signs64, &w0_l, &w0_h);
                const int32_t sc1 = ggml_arm_iq2xxs_unpack_32(q2_1 + 4 * ib32, signs64, &w1_l, &w1_h);
                ggml_arm_iq2xxs_zip_32(w0_l, w0_h, w1_l, w1_h, &a0, &a1, &a2, &a3);
                const int32x4_t sc01 = vcombine_s32(vdup_n_s32(sc0), vdup_n_s32(sc1));
                const int off = 32 * ib32;

                ggml_arm_iq2xxs_zip_32(
                        vld1q_s8(y0[i].qs + off), vld1q_s8(y0[i].qs + off + 16),
                        vld1q_s8(y1[i].qs + off), vld1q_s8(y1[i].qs + off + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc01);

                ggml_arm_iq2xxs_zip_32(
                        vld1q_s8(y2[i].qs + off), vld1q_s8(y2[i].qs + off + 16),
                        vld1q_s8(y3[i].qs + off), vld1q_s8(y3[i].qs + off + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                p1 = vmmlaq_s32(p1, a2, b2);
                p1 = vmmlaq_s32(p1, a3, b3);
                acc01 = vmlaq_s32(acc01, p1, sc01);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4], a01[4];
            vst1q_s32(a00, acc00);
            vst1q_s32(a01, acc01);
            sum00[0] += (xd0 * y0[i].d) * (0.5f * a00[0]);
            sum00[1] += (xd0 * y1[i].d) * (0.5f * a00[1]);
            sum00[2] += (xd1 * y0[i].d) * (0.5f * a00[2]);
            sum00[3] += (xd1 * y1[i].d) * (0.5f * a00[3]);
            sum01[0] += (xd0 * y2[i].d) * (0.5f * a01[0]);
            sum01[1] += (xd0 * y3[i].d) * (0.5f * a01[1]);
            sum01[2] += (xd1 * y2[i].d) * (0.5f * a01[2]);
            sum01[3] += (xd1 * y3[i].d) * (0.5f * a01[3]);
        }

        o0[r + 0] = 0.25f * sum00[0];
        o1[r + 0] = 0.25f * sum00[1];
        o0[r + 1] = 0.25f * sum00[2];
        o1[r + 1] = 0.25f * sum00[3];
        o2[r + 0] = 0.25f * sum01[0];
        o2[r + 1] = 0.25f * sum01[2];
        if (store_c3) {
            o3[r + 0] = 0.25f * sum01[1];
            o3[r + 1] = 0.25f * sum01[3];
        }
    }
}

static GGML_ARM_IQ2_NOINLINE void ggml_arm_iq2_xxs_rows_2x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * GGML_RESTRICT y0, const block_q8_K * GGML_RESTRICT y1,
        float * GGML_RESTRICT o0, float * GGML_RESTRICT o1) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq2_xxs * GGML_RESTRICT x0 = (const block_iq2_xxs *)(base + (size_t)(r + 0) * bx);
        const block_iq2_xxs * GGML_RESTRICT x1 = (const block_iq2_xxs *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            const uint16_t * GGML_RESTRICT q2_0 = x0[i].qs;
            const uint16_t * GGML_RESTRICT q2_1 = x1[i].qs;
            int32x4_t acc00 = vdupq_n_s32(0);

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                int8x16_t w0_l, w0_h, w1_l, w1_h, a0, a1, a2, a3, b0, b1, b2, b3;
                const int32_t sc0 = ggml_arm_iq2xxs_unpack_32(q2_0 + 4 * ib32, signs64, &w0_l, &w0_h);
                const int32_t sc1 = ggml_arm_iq2xxs_unpack_32(q2_1 + 4 * ib32, signs64, &w1_l, &w1_h);
                ggml_arm_iq2xxs_zip_32(w0_l, w0_h, w1_l, w1_h, &a0, &a1, &a2, &a3);
                const int32x4_t sc01 = vcombine_s32(vdup_n_s32(sc0), vdup_n_s32(sc1));
                const int off = 32 * ib32;

                ggml_arm_iq2xxs_zip_32(
                        vld1q_s8(y0[i].qs + off), vld1q_s8(y0[i].qs + off + 16),
                        vld1q_s8(y1[i].qs + off), vld1q_s8(y1[i].qs + off + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc01);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4];
            vst1q_s32(a00, acc00);
            sum00[0] += (xd0 * y0[i].d) * (0.5f * a00[0]);
            sum00[1] += (xd0 * y1[i].d) * (0.5f * a00[1]);
            sum00[2] += (xd1 * y0[i].d) * (0.5f * a00[2]);
            sum00[3] += (xd1 * y1[i].d) * (0.5f * a00[3]);
        }

        o0[r + 0] = 0.25f * sum00[0];
        o1[r + 0] = 0.25f * sum00[1];
        o0[r + 1] = 0.25f * sum00[2];
        o1[r + 1] = 0.25f * sum00[3];
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

#if defined(_MSC_VER)
#define GGML_ARM_IQ2_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_IQ2_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

GGML_ARM_IQ2_ALWAYS_INLINE void ggml_arm_iq2_xxs_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int C) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t vzero = vdupq_n_s32(0);
    const block_q8_K * y[4];
    for (int c = 0; c < C; ++c) {
        y[c] = (const block_q8_K *)vy[c];
    }

    for (int r = r_start; r < n_rows; ++r) {
        const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            const uint16_t * GGML_RESTRICT q2 = x[i].qs;
            int32x4_t acc[4];
            for (int c = 0; c < C; ++c) {
                acc[c] = vzero;
            }

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                int8x16_t w0, w1;
                const int32_t sc = ggml_arm_iq2xxs_unpack_32(q2 + 4 * ib32, signs64, &w0, &w1);
                const int off = 32 * ib32;
                for (int c = 0; c < C; ++c) {
                    const int32x4_t p = ggml_vdotq_s32(
                            ggml_vdotq_s32(vzero, w0, vld1q_s8(y[c][i].qs + off)),
                            w1, vld1q_s8(y[c][i].qs + off + 16));
                    acc[c] = vmlaq_n_s32(acc[c], p, sc);
                }
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            for (int c = 0; c < C; ++c) {
                sumv[c] += (xd * y[c][i].d) * (0.5f * vaddvq_s32(acc[c]));
            }
        }

        for (int c = 0; c < C; ++c) {
            out[c][r] = 0.25f * sumv[c];
        }
    }
}

static GGML_ARM_IQ2_NOINLINE void ggml_arm_iq2_xxs_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_xxs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 2);
}

static GGML_ARM_IQ2_NOINLINE void ggml_arm_iq2_xxs_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_xxs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 3);
}

static GGML_ARM_IQ2_NOINLINE void ggml_arm_iq2_xxs_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_xxs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 4);
}
#undef GGML_ARM_IQ2_ALWAYS_INLINE
#endif // __ARM_NEON

void ggml_vec_dot_iq2_xxs_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_iq2_xxs_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
    int r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_iq2_xxs_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        r = r2;
    } else if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_iq2_xxs_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        r = r2;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    if (r < n_rows) {
        if (n_cols == 2) {
            ggml_arm_iq2_xxs_rows_1x2_neon(nb, r, n_rows, base, bx, vy, out);
        } else if (n_cols == 3) {
            ggml_arm_iq2_xxs_rows_1x3_neon(nb, r, n_rows, base, bx, vy, out);
        } else {
            ggml_arm_iq2_xxs_rows_1x4_neon(nb, r, n_rows, base, bx, vy, out);
        }
    }
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_iq2_xxs_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_iq2_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    ggml_int8x16x4_t q2u;
    ggml_int8x16x4_t q2s;
    ggml_int8x16x4_t q8b;

    int32x4x4_t scales32;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        const uint8x8_t scales8 = vld1_u8(x[i].scales);
        const uint8x8_t scales_l = vand_u8(scales8, vdup_n_u8(0xf));
        const uint8x8_t scales_h = vshr_n_u8(scales8, 4);
        uint8x16_t scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
        scales = vaddq_u8(vshlq_n_u8(scales, 1), vdupq_n_u8(1));
        const uint16x8_t scales1 = vmovl_u8(vget_low_u8(scales));
        const uint16x8_t scales2 = vmovl_u8(vget_high_u8(scales));
        scales32.val[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales1)));
        scales32.val[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales1)));
        scales32.val[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales2)));
        scales32.val[3] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales2)));
        int32x4_t sumi = vdupq_n_s32(0);
        for (int ib64 = 0; ib64 < QK_K/64; ++ib64) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            q2u.val[0] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[0] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[1] & 511))));
            q2u.val[1] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[2] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[3] & 511))));
            q2u.val[2] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[4] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[5] & 511))));
            q2u.val[3] = vcombine_s8(vld1_s8((const void *)(iq2xs_grid + (q2[6] & 511))), vld1_s8((const void *)(iq2xs_grid + (q2[7] & 511))));
            q2s.val[0] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[0] >> 9))), vld1_s8((const void *)(signs64 + (q2[1] >> 9))));
            q2s.val[1] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[2] >> 9))), vld1_s8((const void *)(signs64 + (q2[3] >> 9))));
            q2s.val[2] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[4] >> 9))), vld1_s8((const void *)(signs64 + (q2[5] >> 9))));
            q2s.val[3] = vcombine_s8(vld1_s8((const void *)(signs64 + (q2[6] >> 9))), vld1_s8((const void *)(signs64 + (q2[7] >> 9))));
            q2u.val[0] = vmulq_s8(q2u.val[0], q2s.val[0]);
            q2u.val[1] = vmulq_s8(q2u.val[1], q2s.val[1]);
            q2u.val[2] = vmulq_s8(q2u.val[2], q2s.val[2]);
            q2u.val[3] = vmulq_s8(q2u.val[3], q2s.val[3]);
            const int32x4_t p1 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[0], q8b.val[0]);
            const int32x4_t p2 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[1], q8b.val[1]);
            const int32x4_t p3 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[2], q8b.val[2]);
            const int32x4_t p4 = ggml_vdotq_s32(vdupq_n_s32(0), q2u.val[3], q8b.val[3]);
            const int32x4_t p = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
            sumi = vmlaq_s32(sumi, p, scales32.val[ib64]);
            q2 += 8;
        }
        sumf += d*vaddvq_s32(sumi);
    }
    *s = 0.125f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_xs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__GNUC__) || defined(__clang__)
#define GGML_ARM_IQ2XS_NOINLINE __attribute__((noinline))
#define GGML_ARM_IQ2XS_ALWAYS_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define GGML_ARM_IQ2XS_NOINLINE __declspec(noinline)
#define GGML_ARM_IQ2XS_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_IQ2XS_NOINLINE
#define GGML_ARM_IQ2XS_ALWAYS_INLINE static inline
#endif

#if defined(__ARM_NEON)
static inline int8x16_t ggml_arm_iq2_xs_unpack_16(const uint16_t * GGML_RESTRICT q2, const uint64_t * GGML_RESTRICT signs64) {
    const int8x16_t w = vcombine_s8(
            vld1_s8((const int8_t *)(iq2xs_grid + (q2[0] & 511))),
            vld1_s8((const int8_t *)(iq2xs_grid + (q2[1] & 511))));
    const int8x16_t s = vcombine_s8(
            vld1_s8((const int8_t *)(signs64 + (q2[0] >> 9))),
            vld1_s8((const int8_t *)(signs64 + (q2[1] >> 9))));
    return vmulq_s8(w, s);
}

static inline void ggml_arm_iq2_xs_decode_scales(const uint8_t * GGML_RESTRICT raw, uint8_t out_sc[16]) {
    const uint8x8_t scales8 = vld1_u8(raw);
    const uint8x8_t scales_l = vand_u8(scales8, vdup_n_u8(0xf));
    const uint8x8_t scales_h = vshr_n_u8(scales8, 4);
    uint8x16_t scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
    scales = vaddq_u8(vshlq_n_u8(scales, 1), vdupq_n_u8(1));
    vst1q_u8(out_sc, scales);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_iq2_xs_zip_16(int8x16_t v0, int8x16_t v1, int8x16_t * r0, int8x16_t * r1) {
    const int64x2_t a = vreinterpretq_s64_s8(v0);
    const int64x2_t b = vreinterpretq_s64_s8(v1);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(a, b));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(a, b));
}

static GGML_ARM_IQ2XS_NOINLINE void ggml_arm_iq2_xs_rows_2x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq2_xs * GGML_RESTRICT x0 = (const block_iq2_xs *)(base + (size_t)(r + 0) * bx);
        const block_iq2_xs * GGML_RESTRICT x1 = (const block_iq2_xs *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sum01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc0[16], sc1[16];
            ggml_arm_iq2_xs_decode_scales(x0[i].scales, sc0);
            ggml_arm_iq2_xs_decode_scales(x1[i].scales, sc1);

            int32x4_t acc00 = vdupq_n_s32(0);
            int32x4_t acc01 = vdupq_n_s32(0);
            const uint16_t * GGML_RESTRICT q2_0 = x0[i].qs;
            const uint16_t * GGML_RESTRICT q2_1 = x1[i].qs;

            for (int k = 0; k < QK_K / 16; ++k) {
                const int8x16_t w0 = ggml_arm_iq2_xs_unpack_16(q2_0 + 2 * k, signs64);
                const int8x16_t w1 = ggml_arm_iq2_xs_unpack_16(q2_1 + 2 * k, signs64);
                int8x16_t a0, a1, b0, b1;
                ggml_arm_iq2_xs_zip_16(w0, w1, &a0, &a1);

                const int32x4_t sc = vcombine_s32(vdup_n_s32((int32_t)sc0[k]), vdup_n_s32((int32_t)sc1[k]));
                const int off = 16 * k;

                ggml_arm_iq2_xs_zip_16(vld1q_s8(y0[i].qs + off), vld1q_s8(y1[i].qs + off), &b0, &b1);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                acc00 = vmlaq_s32(acc00, p0, sc);

                ggml_arm_iq2_xs_zip_16(vld1q_s8(y2[i].qs + off), vld1q_s8(y3[i].qs + off), &b0, &b1);
                int32x4_t p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                acc01 = vmlaq_s32(acc01, p1, sc);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4], a01[4];
            vst1q_s32(a00, acc00);
            vst1q_s32(a01, acc01);
            sum00[0] += (xd0 * y0[i].d) * a00[0];
            sum00[1] += (xd0 * y1[i].d) * a00[1];
            sum00[2] += (xd1 * y0[i].d) * a00[2];
            sum00[3] += (xd1 * y1[i].d) * a00[3];
            sum01[0] += (xd0 * y2[i].d) * a01[0];
            sum01[1] += (xd0 * y3[i].d) * a01[1];
            sum01[2] += (xd1 * y2[i].d) * a01[2];
            sum01[3] += (xd1 * y3[i].d) * a01[3];
        }

        o0[r + 0] = 0.125f * sum00[0];
        o1[r + 0] = 0.125f * sum00[1];
        o0[r + 1] = 0.125f * sum00[2];
        o1[r + 1] = 0.125f * sum00[3];
        o2[r + 0] = 0.125f * sum01[0];
        o2[r + 1] = 0.125f * sum01[2];
        if (store_c3) {
            o3[r + 0] = 0.125f * sum01[1];
            o3[r + 1] = 0.125f * sum01[3];
        }
    }
}

static GGML_ARM_IQ2XS_NOINLINE void ggml_arm_iq2_xs_rows_2x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * y0, const block_q8_K * y1,
        float * o0, float * o1) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq2_xs * GGML_RESTRICT x0 = (const block_iq2_xs *)(base + (size_t)(r + 0) * bx);
        const block_iq2_xs * GGML_RESTRICT x1 = (const block_iq2_xs *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint8_t sc0[16], sc1[16];
            ggml_arm_iq2_xs_decode_scales(x0[i].scales, sc0);
            ggml_arm_iq2_xs_decode_scales(x1[i].scales, sc1);

            int32x4_t acc00 = vdupq_n_s32(0);
            const uint16_t * GGML_RESTRICT q2_0 = x0[i].qs;
            const uint16_t * GGML_RESTRICT q2_1 = x1[i].qs;

            for (int k = 0; k < QK_K / 16; ++k) {
                const int8x16_t w0 = ggml_arm_iq2_xs_unpack_16(q2_0 + 2 * k, signs64);
                const int8x16_t w1 = ggml_arm_iq2_xs_unpack_16(q2_1 + 2 * k, signs64);
                int8x16_t a0, a1, b0, b1;
                ggml_arm_iq2_xs_zip_16(w0, w1, &a0, &a1);

                const int32x4_t sc = vcombine_s32(vdup_n_s32((int32_t)sc0[k]), vdup_n_s32((int32_t)sc1[k]));
                const int off = 16 * k;

                ggml_arm_iq2_xs_zip_16(vld1q_s8(y0[i].qs + off), vld1q_s8(y1[i].qs + off), &b0, &b1);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                acc00 = vmlaq_s32(acc00, p0, sc);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4];
            vst1q_s32(a00, acc00);
            sum00[0] += (xd0 * y0[i].d) * a00[0];
            sum00[1] += (xd0 * y1[i].d) * a00[1];
            sum00[2] += (xd1 * y0[i].d) * a00[2];
            sum00[3] += (xd1 * y1[i].d) * a00[3];
        }

        o0[r + 0] = 0.125f * sum00[0];
        o1[r + 0] = 0.125f * sum00[1];
        o0[r + 1] = 0.125f * sum00[2];
        o1[r + 1] = 0.125f * sum00[3];
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

GGML_ARM_IQ2XS_ALWAYS_INLINE void ggml_arm_iq2_xs_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int C) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t vzero = vdupq_n_s32(0);
    const block_q8_K * y[4];
    for (int c = 0; c < C; ++c) {
        y[c] = (const block_q8_K *)vy[c];
    }

    for (int r = r_start; r < n_rows; ++r) {
        const block_iq2_xs * GGML_RESTRICT x = (const block_iq2_xs *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            const uint8x8_t scales8 = vld1_u8(x[i].scales);
            const uint8x8_t scales_l = vand_u8(scales8, vdup_n_u8(0xf));
            const uint8x8_t scales_h = vshr_n_u8(scales8, 4);
            uint8x16_t scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
            scales = vaddq_u8(vshlq_n_u8(scales, 1), vdupq_n_u8(1));
            const uint16x8_t scales1 = vmovl_u8(vget_low_u8(scales));
            const uint16x8_t scales2 = vmovl_u8(vget_high_u8(scales));
            int32x4x4_t scales32;
            scales32.val[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales1)));
            scales32.val[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales1)));
            scales32.val[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales2)));
            scales32.val[3] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales2)));

            int32x4_t acc[4];
            for (int c = 0; c < C; ++c) {
                acc[c] = vdupq_n_s32(0);
            }

            const uint16_t * GGML_RESTRICT q2 = x[i].qs;
            for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
                const int8x16_t w0 = ggml_arm_iq2_xs_unpack_16(q2 + 0, signs64);
                const int8x16_t w1 = ggml_arm_iq2_xs_unpack_16(q2 + 2, signs64);
                const int8x16_t w2 = ggml_arm_iq2_xs_unpack_16(q2 + 4, signs64);
                const int8x16_t w3 = ggml_arm_iq2_xs_unpack_16(q2 + 6, signs64);
                q2 += 8;
                const int32x4_t sc = scales32.val[ib64];
                const int off = 64 * ib64;
                for (int c = 0; c < C; ++c) {
                    const ggml_int8x16x4_t q8b = ggml_vld1q_s8_x4(y[c][i].qs + off);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, w0, q8b.val[0]), sc, 0);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, w1, q8b.val[1]), sc, 1);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, w2, q8b.val[2]), sc, 2);
                    acc[c] = vmlaq_laneq_s32(acc[c], ggml_vdotq_s32(vzero, w3, q8b.val[3]), sc, 3);
                }
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            for (int c = 0; c < C; ++c) {
                sumv[c] += (xd * y[c][i].d) * vaddvq_s32(acc[c]);
            }
        }

        for (int c = 0; c < C; ++c) {
            out[c][r] = 0.125f * sumv[c];
        }
    }
}

static GGML_ARM_IQ2XS_NOINLINE void ggml_arm_iq2_xs_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_xs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 2);
}

static GGML_ARM_IQ2XS_NOINLINE void ggml_arm_iq2_xs_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_xs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 3);
}

static GGML_ARM_IQ2XS_NOINLINE void ggml_arm_iq2_xs_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_xs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 4);
}
#undef GGML_ARM_IQ2XS_ALWAYS_INLINE
#endif // __ARM_NEON

void ggml_vec_dot_iq2_xs_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_iq2_xs_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
    int r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_iq2_xs_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        r = r2;
    } else if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_iq2_xs_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        r = r2;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    if (r < n_rows) {
        if (n_cols == 2) {
            ggml_arm_iq2_xs_rows_1x2_neon(nb, r, n_rows, base, bx, vy, out);
        } else if (n_cols == 3) {
            ggml_arm_iq2_xs_rows_1x3_neon(nb, r, n_rows, base, bx, vy, out);
        } else {
            ggml_arm_iq2_xs_rows_1x4_neon(nb, r, n_rows, base, bx, vy, out);
        }
    }
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_iq2_xs_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_iq2_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,};

    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t        mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    uint8x16x2_t vs;
    ggml_int8x16x4_t q2s;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;

        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)(x[i].qs + QK_K/8);
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        int sumi1 = 0, sumi2 = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            q2s.val[0] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[0] | ((qh[ib32+0] << 8) & 0x300)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[1] | ((qh[ib32+0] << 6) & 0x300)))));
            q2s.val[1] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[2] | ((qh[ib32+0] << 4) & 0x300)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[3] | ((qh[ib32+0] << 2) & 0x300)))));
            q2s.val[2] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[4] | ((qh[ib32+1] << 8) & 0x300)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[5] | ((qh[ib32+1] << 6) & 0x300)))));
            q2s.val[3] = vcombine_s8(vld1_s8((const int8_t *)(iq2s_grid + (qs[6] | ((qh[ib32+1] << 4) & 0x300)))),
                                     vld1_s8((const int8_t *)(iq2s_grid + (qs[7] | ((qh[ib32+1] << 2) & 0x300)))));
            qs += 8;

            vs.val[0] = vreinterpretq_u8_u32(vdupq_n_u32(signs[0] | ((uint32_t) signs[1] << 16)));
            vs.val[1] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[1]), mask2);
            vs.val[0] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[0]), mask2);
            vs.val[0] = vceqq_u8(vs.val[0], mask2);
            vs.val[1] = vceqq_u8(vs.val[1], mask2);

            q2s.val[0] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vs.val[0], m1)), q2s.val[0]);
            q2s.val[1] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vs.val[1], m1)), q2s.val[1]);

            vs.val[0] = vreinterpretq_u8_u32(vdupq_n_u32(signs[2] | ((uint32_t) signs[3] << 16)));
            vs.val[1] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[1]), mask2);
            vs.val[0] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[0]), mask2);
            vs.val[0] = vceqq_u8(vs.val[0], mask2);
            vs.val[1] = vceqq_u8(vs.val[1], mask2);

            signs += 4;

            q2s.val[2] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vs.val[0], m1)), q2s.val[2]);
            q2s.val[3] = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vs.val[1], m1)), q2s.val[3]);

            const int32x4_t p1 = ggml_vdotq_s32(vzero, q2s.val[0], q8b.val[0]);
            const int32x4_t p2 = ggml_vdotq_s32(vzero, q2s.val[1], q8b.val[1]);
            const int32x4_t p3 = ggml_vdotq_s32(vzero, q2s.val[2], q8b.val[2]);
            const int32x4_t p4 = ggml_vdotq_s32(vzero, q2s.val[3], q8b.val[3]);

            sumi1 += vaddvq_s32(p1) * (1 + 2*(x[i].scales[ib32+0] & 0xf));
            sumi2 += vaddvq_s32(p2) * (1 + 2*(x[i].scales[ib32+0] >>  4));
            sumi1 += vaddvq_s32(p3) * (1 + 2*(x[i].scales[ib32+1] & 0xf));
            sumi2 += vaddvq_s32(p4) * (1 + 2*(x[i].scales[ib32+1] >>  4));
        }
        sumf += d*(sumi1 + sumi2);
    }

    *s = 0.125f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif

}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__GNUC__) || defined(__clang__)
#define GGML_ARM_IQ2S_NOINLINE __attribute__((noinline))
#define GGML_ARM_IQ2S_ALWAYS_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define GGML_ARM_IQ2S_NOINLINE __declspec(noinline)
#define GGML_ARM_IQ2S_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_IQ2S_NOINLINE
#define GGML_ARM_IQ2S_ALWAYS_INLINE static inline
#endif

#if defined(__ARM_NEON)
static inline void ggml_arm_iq2_s_unpack_32(
        const uint8_t * GGML_RESTRICT qs, uint8_t qh_byte, const uint16_t * GGML_RESTRICT signs,
        ggml_uint8x16x2_t mask1, uint8x16_t mask2, uint8x16_t m1,
        int8x16_t * w0, int8x16_t * w1) {
    int8x16_t q0 = vcombine_s8(
            vld1_s8((const int8_t *)(iq2s_grid + (qs[0] | ((qh_byte << 8) & 0x300)))),
            vld1_s8((const int8_t *)(iq2s_grid + (qs[1] | ((qh_byte << 6) & 0x300)))));
    int8x16_t q1 = vcombine_s8(
            vld1_s8((const int8_t *)(iq2s_grid + (qs[2] | ((qh_byte << 4) & 0x300)))),
            vld1_s8((const int8_t *)(iq2s_grid + (qs[3] | ((qh_byte << 2) & 0x300)))));
    uint8x16_t vs_raw = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[0] | ((uint32_t)signs[1] << 16)));
    uint8x16_t vs0 = vceqq_u8(vandq_u8(ggml_vqtbl1q_u8(vs_raw, mask1.val[0]), mask2), mask2);
    uint8x16_t vs1 = vceqq_u8(vandq_u8(ggml_vqtbl1q_u8(vs_raw, mask1.val[1]), mask2), mask2);
    *w0 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vs0, m1)), q0);
    *w1 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(vs1, m1)), q1);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_iq2_s_zip_16(int8x16_t v0, int8x16_t v1, int8x16_t * r0, int8x16_t * r1) {
    const int64x2_t a = vreinterpretq_s64_s8(v0);
    const int64x2_t b = vreinterpretq_s64_s8(v1);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(a, b));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(a, b));
}

static GGML_ARM_IQ2S_NOINLINE void ggml_arm_iq2_s_rows_2x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
    };
    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1 = vdupq_n_u8(1);

    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq2_s * GGML_RESTRICT x0 = (const block_iq2_s *)(base + (size_t)(r + 0) * bx);
        const block_iq2_s * GGML_RESTRICT x1 = (const block_iq2_s *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sum01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            int32x4_t acc00 = vdupq_n_s32(0);
            int32x4_t acc01 = vdupq_n_s32(0);
            const uint8_t  * qs0 = x0[i].qs;
            const uint8_t  * qs1 = x1[i].qs;
            const uint16_t * sg0 = (const uint16_t *)(x0[i].qs + QK_K / 8);
            const uint16_t * sg1 = (const uint16_t *)(x1[i].qs + QK_K / 8);

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                int8x16_t w00, w01, w10, w11;
                ggml_arm_iq2_s_unpack_32(qs0 + 4 * ib32, x0[i].qh[ib32], sg0 + 2 * ib32, mask1, mask2, m1, &w00, &w01);
                ggml_arm_iq2_s_unpack_32(qs1 + 4 * ib32, x1[i].qh[ib32], sg1 + 2 * ib32, mask1, mask2, m1, &w10, &w11);

                const int off = 32 * ib32;
                int8x16_t a0, a1, b0, b1;

                ggml_arm_iq2_s_zip_16(w00, w10, &a0, &a1);
                const int32x4_t sc_lo = vcombine_s32(
                        vdup_n_s32(1 + 2 * (x0[i].scales[ib32] & 0xf)),
                        vdup_n_s32(1 + 2 * (x1[i].scales[ib32] & 0xf)));
                ggml_arm_iq2_s_zip_16(vld1q_s8(y0[i].qs + off), vld1q_s8(y1[i].qs + off), &b0, &b1);
                acc00 = vmlaq_s32(acc00, vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0), a1, b1), sc_lo);
                ggml_arm_iq2_s_zip_16(vld1q_s8(y2[i].qs + off), vld1q_s8(y3[i].qs + off), &b0, &b1);
                acc01 = vmlaq_s32(acc01, vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0), a1, b1), sc_lo);

                ggml_arm_iq2_s_zip_16(w01, w11, &a0, &a1);
                const int32x4_t sc_hi = vcombine_s32(
                        vdup_n_s32(1 + 2 * (x0[i].scales[ib32] >> 4)),
                        vdup_n_s32(1 + 2 * (x1[i].scales[ib32] >> 4)));
                ggml_arm_iq2_s_zip_16(vld1q_s8(y0[i].qs + off + 16), vld1q_s8(y1[i].qs + off + 16), &b0, &b1);
                acc00 = vmlaq_s32(acc00, vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0), a1, b1), sc_hi);
                ggml_arm_iq2_s_zip_16(vld1q_s8(y2[i].qs + off + 16), vld1q_s8(y3[i].qs + off + 16), &b0, &b1);
                acc01 = vmlaq_s32(acc01, vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0), a1, b1), sc_hi);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4], a01[4];
            vst1q_s32(a00, acc00);
            vst1q_s32(a01, acc01);
            sum00[0] += (xd0 * y0[i].d) * a00[0];
            sum00[1] += (xd0 * y1[i].d) * a00[1];
            sum00[2] += (xd1 * y0[i].d) * a00[2];
            sum00[3] += (xd1 * y1[i].d) * a00[3];
            sum01[0] += (xd0 * y2[i].d) * a01[0];
            sum01[1] += (xd0 * y3[i].d) * a01[1];
            sum01[2] += (xd1 * y2[i].d) * a01[2];
            sum01[3] += (xd1 * y3[i].d) * a01[3];
        }

        o0[r + 0] = 0.125f * sum00[0];
        o1[r + 0] = 0.125f * sum00[1];
        o0[r + 1] = 0.125f * sum00[2];
        o1[r + 1] = 0.125f * sum00[3];
        o2[r + 0] = 0.125f * sum01[0];
        o2[r + 1] = 0.125f * sum01[2];
        if (store_c3) {
            o3[r + 0] = 0.125f * sum01[1];
            o3[r + 1] = 0.125f * sum01[3];
        }
    }
}

static GGML_ARM_IQ2S_NOINLINE void ggml_arm_iq2_s_rows_2x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * y0, const block_q8_K * y1,
        float * o0, float * o1) {
    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
    };
    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1 = vdupq_n_u8(1);

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq2_s * GGML_RESTRICT x0 = (const block_iq2_s *)(base + (size_t)(r + 0) * bx);
        const block_iq2_s * GGML_RESTRICT x1 = (const block_iq2_s *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            int32x4_t acc00 = vdupq_n_s32(0);
            const uint8_t  * qs0 = x0[i].qs;
            const uint8_t  * qs1 = x1[i].qs;
            const uint16_t * sg0 = (const uint16_t *)(x0[i].qs + QK_K / 8);
            const uint16_t * sg1 = (const uint16_t *)(x1[i].qs + QK_K / 8);

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                int8x16_t w00, w01, w10, w11;
                ggml_arm_iq2_s_unpack_32(qs0 + 4 * ib32, x0[i].qh[ib32], sg0 + 2 * ib32, mask1, mask2, m1, &w00, &w01);
                ggml_arm_iq2_s_unpack_32(qs1 + 4 * ib32, x1[i].qh[ib32], sg1 + 2 * ib32, mask1, mask2, m1, &w10, &w11);

                const int off = 32 * ib32;
                int8x16_t a0, a1, b0, b1;

                ggml_arm_iq2_s_zip_16(w00, w10, &a0, &a1);
                const int32x4_t sc_lo = vcombine_s32(
                        vdup_n_s32(1 + 2 * (x0[i].scales[ib32] & 0xf)),
                        vdup_n_s32(1 + 2 * (x1[i].scales[ib32] & 0xf)));
                ggml_arm_iq2_s_zip_16(vld1q_s8(y0[i].qs + off), vld1q_s8(y1[i].qs + off), &b0, &b1);
                acc00 = vmlaq_s32(acc00, vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0), a1, b1), sc_lo);

                ggml_arm_iq2_s_zip_16(w01, w11, &a0, &a1);
                const int32x4_t sc_hi = vcombine_s32(
                        vdup_n_s32(1 + 2 * (x0[i].scales[ib32] >> 4)),
                        vdup_n_s32(1 + 2 * (x1[i].scales[ib32] >> 4)));
                ggml_arm_iq2_s_zip_16(vld1q_s8(y0[i].qs + off + 16), vld1q_s8(y1[i].qs + off + 16), &b0, &b1);
                acc00 = vmlaq_s32(acc00, vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, b0), a1, b1), sc_hi);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a00[4];
            vst1q_s32(a00, acc00);
            sum00[0] += (xd0 * y0[i].d) * a00[0];
            sum00[1] += (xd0 * y1[i].d) * a00[1];
            sum00[2] += (xd1 * y0[i].d) * a00[2];
            sum00[3] += (xd1 * y1[i].d) * a00[3];
        }

        o0[r + 0] = 0.125f * sum00[0];
        o1[r + 0] = 0.125f * sum00[1];
        o0[r + 1] = 0.125f * sum00[2];
        o1[r + 1] = 0.125f * sum00[3];
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

GGML_ARM_IQ2S_ALWAYS_INLINE void ggml_arm_iq2_s_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int C) {
    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
    };
    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    const block_q8_K * y[4];
    for (int c = 0; c < C; ++c) {
        y[c] = (const block_q8_K *)vy[c];
    }

    for (int r = r_start; r < n_rows; ++r) {
        const block_iq2_s * GGML_RESTRICT x = (const block_iq2_s *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            int32x4_t acc[4];
            for (int c = 0; c < C; ++c) {
                acc[c] = vdupq_n_s32(0);
            }
            const uint8_t  * qs = x[i].qs;
            const uint16_t * sg = (const uint16_t *)(x[i].qs + QK_K / 8);

            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                int8x16_t w0, w1;
                ggml_arm_iq2_s_unpack_32(qs + 4 * ib32, x[i].qh[ib32], sg + 2 * ib32, mask1, mask2, m1, &w0, &w1);
                const int32_t s0 = 1 + 2 * (x[i].scales[ib32] & 0xf);
                const int32_t s1 = 1 + 2 * (x[i].scales[ib32] >> 4);
                const int off = 32 * ib32;
                for (int c = 0; c < C; ++c) {
                    const ggml_int8x16x2_t q8 = ggml_vld1q_s8_x2(y[c][i].qs + off);
                    acc[c] = vmlaq_n_s32(acc[c], ggml_vdotq_s32(vzero, w0, q8.val[0]), s0);
                    acc[c] = vmlaq_n_s32(acc[c], ggml_vdotq_s32(vzero, w1, q8.val[1]), s1);
                }
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            for (int c = 0; c < C; ++c) {
                sumv[c] += (xd * y[c][i].d) * vaddvq_s32(acc[c]);
            }
        }

        for (int c = 0; c < C; ++c) {
            out[c][r] = 0.125f * sumv[c];
        }
    }
}

static GGML_ARM_IQ2S_NOINLINE void ggml_arm_iq2_s_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_s_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 2);
}

static GGML_ARM_IQ2S_NOINLINE void ggml_arm_iq2_s_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_s_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 3);
}

static GGML_ARM_IQ2S_NOINLINE void ggml_arm_iq2_s_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq2_s_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 4);
}
#undef GGML_ARM_IQ2S_ALWAYS_INLINE
#endif // __ARM_NEON

void ggml_vec_dot_iq2_s_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_iq2_s_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
    int r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_iq2_s_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        r = r2;
    } else if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_iq2_s_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        r = r2;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    if (r < n_rows) {
        if (n_cols == 2) {
            ggml_arm_iq2_s_rows_1x2_neon(nb, r, n_rows, base, bx, vy, out);
        } else if (n_cols == 3) {
            ggml_arm_iq2_s_rows_1x3_neon(nb, r, n_rows, base, bx, vy, out);
        } else {
            ggml_arm_iq2_s_rows_1x4_neon(nb, r, n_rows, base, bx, vy, out);
        }
    }
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_iq2_s_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_iq3_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[2];

    ggml_int8x16x4_t q3s;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        float sumf1 = 0, sumf2 = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;
            memcpy(aux32, gas, 2*sizeof(uint32_t)); gas += 2*sizeof(uint32_t);
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3xxs_grid[q3[ 0]], iq3xxs_grid[q3[ 1]], iq3xxs_grid[q3[ 2]], iq3xxs_grid[q3[ 3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3xxs_grid[q3[ 4]], iq3xxs_grid[q3[ 5]], iq3xxs_grid[q3[ 6]], iq3xxs_grid[q3[ 7]]);
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3xxs_grid[q3[ 8]], iq3xxs_grid[q3[ 9]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[11]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3xxs_grid[q3[12]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[15]]);
            q3 += 16;
            q3s.val[0] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[0] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[0] >>  7) & 127))));
            q3s.val[1] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[0] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[0] >> 21) & 127))));
            q3s.val[2] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >>  0) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >>  7) & 127))));
            q3s.val[3] = vcombine_s8(vld1_s8((const void *)(signs64 + ((aux32[1] >> 14) & 127))), vld1_s8((const void *)(signs64 + ((aux32[1] >> 21) & 127))));
            q3s.val[0] = vmulq_s8(q3s.val[0], vreinterpretq_s8_u32(aux32x4_0));
            q3s.val[1] = vmulq_s8(q3s.val[1], vreinterpretq_s8_u32(aux32x4_1));
            q3s.val[2] = vmulq_s8(q3s.val[2], vreinterpretq_s8_u32(aux32x4_2));
            q3s.val[3] = vmulq_s8(q3s.val[3], vreinterpretq_s8_u32(aux32x4_3));
            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q3s.val[0], q8b.val[0]), q3s.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q3s.val[2], q8b.val[2]), q3s.val[3], q8b.val[3]);
            sumf1 += vaddvq_s32(p1) * (0.5f + (aux32[0] >> 28));
            sumf2 += vaddvq_s32(p2) * (0.5f + (aux32[1] >> 28));
        }
        sumf += d*(sumf1 + sumf2);
    }
    *s = 0.5f * sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq3_xxs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_NEON)
static inline void ggml_arm_iq3_xxs_unpack_64(
        const uint8_t * GGML_RESTRICT q3, const uint32_t aux32[2], const uint64_t * signs64,
        int8x16_t out[4]) {
    const uint32x4_t g0 = ggml_vld1q_u32(iq3xxs_grid[q3[ 0]], iq3xxs_grid[q3[ 1]], iq3xxs_grid[q3[ 2]], iq3xxs_grid[q3[ 3]]);
    const uint32x4_t g1 = ggml_vld1q_u32(iq3xxs_grid[q3[ 4]], iq3xxs_grid[q3[ 5]], iq3xxs_grid[q3[ 6]], iq3xxs_grid[q3[ 7]]);
    const uint32x4_t g2 = ggml_vld1q_u32(iq3xxs_grid[q3[ 8]], iq3xxs_grid[q3[ 9]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[11]]);
    const uint32x4_t g3 = ggml_vld1q_u32(iq3xxs_grid[q3[12]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[15]]);
    const int8x16_t s0 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[0] >>  0) & 127))),
                                     vld1_s8((const int8_t *)(signs64 + ((aux32[0] >>  7) & 127))));
    const int8x16_t s1 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[0] >> 14) & 127))),
                                     vld1_s8((const int8_t *)(signs64 + ((aux32[0] >> 21) & 127))));
    const int8x16_t s2 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  0) & 127))),
                                     vld1_s8((const int8_t *)(signs64 + ((aux32[1] >>  7) & 127))));
    const int8x16_t s3 = vcombine_s8(vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 14) & 127))),
                                     vld1_s8((const int8_t *)(signs64 + ((aux32[1] >> 21) & 127))));
    out[0] = vmulq_s8(s0, vreinterpretq_s8_u32(g0));
    out[1] = vmulq_s8(s1, vreinterpretq_s8_u32(g1));
    out[2] = vmulq_s8(s2, vreinterpretq_s8_u32(g2));
    out[3] = vmulq_s8(s3, vreinterpretq_s8_u32(g3));
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_iq3_xxs_zip_32(
        int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1,
        int8x16_t * r0, int8x16_t * r1, int8x16_t * r2, int8x16_t * r3) {
    const int64x2_t a0_64 = vreinterpretq_s64_s8(a0);
    const int64x2_t a1_64 = vreinterpretq_s64_s8(a1);
    const int64x2_t b0_64 = vreinterpretq_s64_s8(b0);
    const int64x2_t b1_64 = vreinterpretq_s64_s8(b1);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(a0_64, b0_64));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(a0_64, b0_64));
    *r2 = vreinterpretq_s8_s64(vzip1q_s64(a1_64, b1_64));
    *r3 = vreinterpretq_s8_s64(vzip2q_s64(a1_64, b1_64));
}

static void ggml_arm_iq3_xxs_rows_2x4_i8mm(
        int nb, int n_rows_even, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, bool store_c3) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    uint32_t aux0[2], aux1[2];

    for (int r = 0; r < n_rows_even; r += 2) {
        const block_iq3_xxs * GGML_RESTRICT x0 = (const block_iq3_xxs *)(base + (size_t)r * bx);
        const block_iq3_xxs * GGML_RESTRICT x1 = (const block_iq3_xxs *)(base + (size_t)(r + 1) * bx);
        float sum00 = 0.0f, sum01 = 0.0f, sum02 = 0.0f, sum03 = 0.0f;
        float sum10 = 0.0f, sum11 = 0.0f, sum12 = 0.0f, sum13 = 0.0f;

        for (int i = 0; i < nb; ++i) {
            const uint8_t * GGML_RESTRICT q3_0  = x0[i].qs;
            const uint8_t * GGML_RESTRICT gas_0 = x0[i].qs + QK_K / 4;
            const uint8_t * GGML_RESTRICT q3_1  = x1[i].qs;
            const uint8_t * GGML_RESTRICT gas_1 = x1[i].qs + QK_K / 4;

            int32x4_t acc01_1 = vdupq_n_s32(0), acc01_2 = vdupq_n_s32(0);
            int32x4_t acc23_1 = vdupq_n_s32(0), acc23_2 = vdupq_n_s32(0);

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                memcpy(aux0, gas_0, 2 * sizeof(uint32_t)); gas_0 += 2 * sizeof(uint32_t);
                memcpy(aux1, gas_1, 2 * sizeof(uint32_t)); gas_1 += 2 * sizeof(uint32_t);
                int8x16_t w0[4], w1[4];
                ggml_arm_iq3_xxs_unpack_64(q3_0, aux0, signs64, w0); q3_0 += 16;
                ggml_arm_iq3_xxs_unpack_64(q3_1, aux1, signs64, w1); q3_1 += 16;

                const int off = 32 * ib32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                // First 32 elements
                ggml_arm_iq3_xxs_zip_32(w0[0], w0[1], w1[0], w1[1], &a0, &a1, &a2, &a3);
                const int32x4_t sc1 = vcombine_s32(
                        vdup_n_s32((int32_t)(2 * (aux0[0] >> 28) + 1)),
                        vdup_n_s32((int32_t)(2 * (aux1[0] >> 28) + 1)));

                ggml_arm_iq3_xxs_zip_32(
                        vld1q_s8(y0[i].qs + off), vld1q_s8(y0[i].qs + off + 16),
                        vld1q_s8(y1[i].qs + off), vld1q_s8(y1[i].qs + off + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1);
                p = vmmlaq_s32(p, a2, b2);
                p = vmmlaq_s32(p, a3, b3);
                acc01_1 = vmlaq_s32(acc01_1, p, sc1);

                ggml_arm_iq3_xxs_zip_32(
                        vld1q_s8(y2[i].qs + off), vld1q_s8(y2[i].qs + off + 16),
                        vld1q_s8(y3[i].qs + off), vld1q_s8(y3[i].qs + off + 16),
                        &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1);
                p = vmmlaq_s32(p, a2, b2);
                p = vmmlaq_s32(p, a3, b3);
                acc23_1 = vmlaq_s32(acc23_1, p, sc1);

                // Second 32 elements
                ggml_arm_iq3_xxs_zip_32(w0[2], w0[3], w1[2], w1[3], &a0, &a1, &a2, &a3);
                const int32x4_t sc2 = vcombine_s32(
                        vdup_n_s32((int32_t)(2 * (aux0[1] >> 28) + 1)),
                        vdup_n_s32((int32_t)(2 * (aux1[1] >> 28) + 1)));

                ggml_arm_iq3_xxs_zip_32(
                        vld1q_s8(y0[i].qs + off + 32), vld1q_s8(y0[i].qs + off + 48),
                        vld1q_s8(y1[i].qs + off + 32), vld1q_s8(y1[i].qs + off + 48),
                        &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1);
                p = vmmlaq_s32(p, a2, b2);
                p = vmmlaq_s32(p, a3, b3);
                acc01_2 = vmlaq_s32(acc01_2, p, sc2);

                ggml_arm_iq3_xxs_zip_32(
                        vld1q_s8(y2[i].qs + off + 32), vld1q_s8(y2[i].qs + off + 48),
                        vld1q_s8(y3[i].qs + off + 32), vld1q_s8(y3[i].qs + off + 48),
                        &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1);
                p = vmmlaq_s32(p, a2, b2);
                p = vmmlaq_s32(p, a3, b3);
                acc23_2 = vmlaq_s32(acc23_2, p, sc2);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t s01_1[4], s01_2[4], s23_1[4], s23_2[4];
            vst1q_s32(s01_1, acc01_1); vst1q_s32(s01_2, acc01_2);
            vst1q_s32(s23_1, acc23_1); vst1q_s32(s23_2, acc23_2);

            sum00 += (xd0 * y0[i].d) * (0.5f * (float)s01_1[0] + 0.5f * (float)s01_2[0]);
            sum01 += (xd0 * y1[i].d) * (0.5f * (float)s01_1[1] + 0.5f * (float)s01_2[1]);
            sum02 += (xd0 * y2[i].d) * (0.5f * (float)s23_1[0] + 0.5f * (float)s23_2[0]);
            sum03 += (xd0 * y3[i].d) * (0.5f * (float)s23_1[1] + 0.5f * (float)s23_2[1]);
            sum10 += (xd1 * y0[i].d) * (0.5f * (float)s01_1[2] + 0.5f * (float)s01_2[2]);
            sum11 += (xd1 * y1[i].d) * (0.5f * (float)s01_1[3] + 0.5f * (float)s01_2[3]);
            sum12 += (xd1 * y2[i].d) * (0.5f * (float)s23_1[2] + 0.5f * (float)s23_2[2]);
            sum13 += (xd1 * y3[i].d) * (0.5f * (float)s23_1[3] + 0.5f * (float)s23_2[3]);
        }

        o0[r] = 0.5f * sum00; o0[r + 1] = 0.5f * sum10;
        o1[r] = 0.5f * sum01; o1[r + 1] = 0.5f * sum11;
        o2[r] = 0.5f * sum02; o2[r + 1] = 0.5f * sum12;
        if (store_c3) { o3[r] = 0.5f * sum03; o3[r + 1] = 0.5f * sum13; }
    }
}

static void ggml_arm_iq3_xxs_rows_2x2_i8mm(
        int nb, int n_rows_even, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * GGML_RESTRICT y0, const block_q8_K * GGML_RESTRICT y1,
        float * GGML_RESTRICT o0, float * GGML_RESTRICT o1) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    uint32_t aux0[2], aux1[2];

    for (int r = 0; r < n_rows_even; r += 2) {
        const block_iq3_xxs * GGML_RESTRICT x0 = (const block_iq3_xxs *)(base + (size_t)r * bx);
        const block_iq3_xxs * GGML_RESTRICT x1 = (const block_iq3_xxs *)(base + (size_t)(r + 1) * bx);
        float sum00 = 0.0f, sum01 = 0.0f;
        float sum10 = 0.0f, sum11 = 0.0f;

        for (int i = 0; i < nb; ++i) {
            const uint8_t * GGML_RESTRICT q3_0  = x0[i].qs;
            const uint8_t * GGML_RESTRICT gas_0 = x0[i].qs + QK_K / 4;
            const uint8_t * GGML_RESTRICT q3_1  = x1[i].qs;
            const uint8_t * GGML_RESTRICT gas_1 = x1[i].qs + QK_K / 4;

            int32x4_t acc1 = vdupq_n_s32(0), acc2 = vdupq_n_s32(0);

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                memcpy(aux0, gas_0, 2 * sizeof(uint32_t)); gas_0 += 2 * sizeof(uint32_t);
                memcpy(aux1, gas_1, 2 * sizeof(uint32_t)); gas_1 += 2 * sizeof(uint32_t);
                int8x16_t w0[4], w1[4];
                ggml_arm_iq3_xxs_unpack_64(q3_0, aux0, signs64, w0); q3_0 += 16;
                ggml_arm_iq3_xxs_unpack_64(q3_1, aux1, signs64, w1); q3_1 += 16;

                const int off = 32 * ib32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                ggml_arm_iq3_xxs_zip_32(w0[0], w0[1], w1[0], w1[1], &a0, &a1, &a2, &a3);
                ggml_arm_iq3_xxs_zip_32(
                        vld1q_s8(y0[i].qs + off), vld1q_s8(y0[i].qs + off + 16),
                        vld1q_s8(y1[i].qs + off), vld1q_s8(y1[i].qs + off + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1);
                p = vmmlaq_s32(p, a2, b2);
                p = vmmlaq_s32(p, a3, b3);
                acc1 = vmlaq_s32(acc1, p, vcombine_s32(
                        vdup_n_s32((int32_t)(2 * (aux0[0] >> 28) + 1)),
                        vdup_n_s32((int32_t)(2 * (aux1[0] >> 28) + 1))));

                ggml_arm_iq3_xxs_zip_32(w0[2], w0[3], w1[2], w1[3], &a0, &a1, &a2, &a3);
                ggml_arm_iq3_xxs_zip_32(
                        vld1q_s8(y0[i].qs + off + 32), vld1q_s8(y0[i].qs + off + 48),
                        vld1q_s8(y1[i].qs + off + 32), vld1q_s8(y1[i].qs + off + 48),
                        &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1);
                p = vmmlaq_s32(p, a2, b2);
                p = vmmlaq_s32(p, a3, b3);
                acc2 = vmlaq_s32(acc2, p, vcombine_s32(
                        vdup_n_s32((int32_t)(2 * (aux0[1] >> 28) + 1)),
                        vdup_n_s32((int32_t)(2 * (aux1[1] >> 28) + 1))));
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t s1[4], s2[4];
            vst1q_s32(s1, acc1); vst1q_s32(s2, acc2);

            sum00 += (xd0 * y0[i].d) * (0.5f * (float)s1[0] + 0.5f * (float)s2[0]);
            sum01 += (xd0 * y1[i].d) * (0.5f * (float)s1[1] + 0.5f * (float)s2[1]);
            sum10 += (xd1 * y0[i].d) * (0.5f * (float)s1[2] + 0.5f * (float)s2[2]);
            sum11 += (xd1 * y1[i].d) * (0.5f * (float)s1[3] + 0.5f * (float)s2[3]);
        }

        o0[r] = 0.5f * sum00; o0[r + 1] = 0.5f * sum10;
        o1[r] = 0.5f * sum01; o1[r + 1] = 0.5f * sum11;
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

static void ggml_arm_iq3_xxs_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    const int32x4_t vzero = vdupq_n_s32(0);
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)(n_cols > 1 ? vy[1] : vy[0]);
    const block_q8_K * y2 = (const block_q8_K *)(n_cols > 2 ? vy[2] : vy[0]);
    const block_q8_K * y3 = (const block_q8_K *)(n_cols > 3 ? vy[3] : vy[0]);
    uint32_t aux32[2];

    for (int r = r_start; r < n_rows; ++r) {
        const block_iq3_xxs * GGML_RESTRICT x = (const block_iq3_xxs *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            const uint8_t * GGML_RESTRICT q3  = x[i].qs;
            const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K / 4;
            int32x4_t acc1 = vdupq_n_s32(0), acc2 = vdupq_n_s32(0);

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                memcpy(aux32, gas, 2 * sizeof(uint32_t)); gas += 2 * sizeof(uint32_t);
                int8x16_t w[4];
                ggml_arm_iq3_xxs_unpack_64(q3, aux32, signs64, w); q3 += 16;
                const int off = 32 * ib32;

                int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[0], vld1q_s8(y0[i].qs + off)), w[1], vld1q_s8(y0[i].qs + off + 16));
                int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[0], vld1q_s8(y1[i].qs + off)), w[1], vld1q_s8(y1[i].qs + off + 16));
                int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[0], vld1q_s8(y2[i].qs + off)), w[1], vld1q_s8(y2[i].qs + off + 16));
                int32x4_t p3 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[0], vld1q_s8(y3[i].qs + off)), w[1], vld1q_s8(y3[i].qs + off + 16));
                acc1 = vmlaq_n_s32(acc1, vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), (int32_t)(2 * (aux32[0] >> 28) + 1));

                p0 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[2], vld1q_s8(y0[i].qs + off + 32)), w[3], vld1q_s8(y0[i].qs + off + 48));
                p1 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[2], vld1q_s8(y1[i].qs + off + 32)), w[3], vld1q_s8(y1[i].qs + off + 48));
                p2 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[2], vld1q_s8(y2[i].qs + off + 32)), w[3], vld1q_s8(y2[i].qs + off + 48));
                p3 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[2], vld1q_s8(y3[i].qs + off + 32)), w[3], vld1q_s8(y3[i].qs + off + 48));
                acc2 = vmlaq_n_s32(acc2, vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), (int32_t)(2 * (aux32[1] >> 28) + 1));
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            int32_t s1[4], s2[4];
            vst1q_s32(s1, acc1); vst1q_s32(s2, acc2);
            sumv[0] += (xd * y0[i].d) * (0.5f * (float)s1[0] + 0.5f * (float)s2[0]);
            sumv[1] += (xd * y1[i].d) * (0.5f * (float)s1[1] + 0.5f * (float)s2[1]);
            sumv[2] += (xd * y2[i].d) * (0.5f * (float)s1[2] + 0.5f * (float)s2[2]);
            sumv[3] += (xd * y3[i].d) * (0.5f * (float)s1[3] + 0.5f * (float)s2[3]);
        }

        out[0][r] = 0.5f * sumv[0];
        if (n_cols > 1) { out[1][r] = 0.5f * sumv[1]; }
        if (n_cols > 2) { out[2][r] = 0.5f * sumv[2]; }
        if (n_cols > 3) { out[3][r] = 0.5f * sumv[3]; }
    }
}
#endif // __ARM_NEON

void ggml_vec_dot_iq3_xxs_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_iq3_xxs_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_iq3_xxs_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        if (r2 < n_rows) {
            ggml_arm_iq3_xxs_rows_1x4_neon(nb, r2, n_rows, base, bx, vy, out, n_cols);
        }
        return;
    }
    if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_iq3_xxs_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        if (r2 < n_rows) {
            ggml_arm_iq3_xxs_rows_1x4_neon(nb, r2, n_rows, base, bx, vy, out, 2);
        }
        return;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    ggml_arm_iq3_xxs_rows_1x4_neon(nb, 0, n_rows, base, bx, vy, out, n_cols);
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_iq3_xxs_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_iq3_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__ARM_NEON)

    typedef union {
        uint16x8_t vec_index;
        uint16_t   index[8];
    } vec_index_t;

   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,};

    static const int16_t k_shift[8] = {8, 7, 6, 5, 4, 3, 2, 1};

    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t        mask2 = vld1q_u8(k_mask2);

    const int16x8_t  hshift = vld1q_s16(k_shift);
    const uint16x8_t m256   = vdupq_n_u16(256);
    const uint8x16_t m1     = vdupq_n_u8(1);

    uint8x16x2_t vs;
    ggml_int8x16x4_t q3s;
    ggml_int8x16x4_t q8b;
    vec_index_t idx;

    uint32_t scales32[2];
    const uint8_t * scales8 = (const uint8_t *)scales32;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)x[i].signs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;

        memcpy(scales32, x[i].scales, 4);
        scales32[1] = (((scales32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
        scales32[0] = ((scales32[0] & 0x0f0f0f0f) << 1) | 0x01010101;

        int sumi1 = 0, sumi2 = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;

            const uint8x16_t idx_l = vld1q_u8(qs); qs += 16;
            idx.vec_index = vorrq_u16(vmovl_u8(vget_low_u8 (idx_l)), vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32+0]), hshift), m256));
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);
            idx.vec_index = vorrq_u16(vmovl_u8(vget_high_u8(idx_l)), vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32+1]), hshift), m256));
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);


            vs.val[0] = vreinterpretq_u8_u32(vdupq_n_u32(signs[0] | ((uint32_t) signs[1] << 16)));
            vs.val[1] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[1]), mask2);
            vs.val[0] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[0]), mask2);
            vs.val[0] = vorrq_u8(vceqq_u8(vs.val[0], mask2), m1);
            vs.val[1] = vorrq_u8(vceqq_u8(vs.val[1], mask2), m1);

            q3s.val[0] = vmulq_s8(vreinterpretq_s8_u8(vs.val[0]), vreinterpretq_s8_u32(aux32x4_0));
            q3s.val[1] = vmulq_s8(vreinterpretq_s8_u8(vs.val[1]), vreinterpretq_s8_u32(aux32x4_1));

            vs.val[0] = vreinterpretq_u8_u32(vdupq_n_u32(signs[2] | ((uint32_t) signs[3] << 16)));
            vs.val[1] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[1]), mask2);
            vs.val[0] = vandq_u8(ggml_vqtbl1q_u8(vs.val[0], mask1.val[0]), mask2);
            vs.val[0] = vorrq_u8(vceqq_u8(vs.val[0], mask2), m1);
            vs.val[1] = vorrq_u8(vceqq_u8(vs.val[1], mask2), m1);

            signs += 4;

            q3s.val[2] = vmulq_s8(vreinterpretq_s8_u8(vs.val[0]), vreinterpretq_s8_u32(aux32x4_2));
            q3s.val[3] = vmulq_s8(vreinterpretq_s8_u8(vs.val[1]), vreinterpretq_s8_u32(aux32x4_3));

            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q3s.val[0], q8b.val[0]), q3s.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q3s.val[2], q8b.val[2]), q3s.val[3], q8b.val[3]);

            sumi1 += vaddvq_s32(p1) * scales8[ib32/2+0];
            sumi2 += vaddvq_s32(p2) * scales8[ib32/2+4];
        }
        sumf += d*(sumi1 + sumi2);
    }
    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq3_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_NEON)
static inline void ggml_arm_iq3_s_unpack_64(
        const uint8_t * GGML_RESTRICT qs, const uint8_t qh0, const uint8_t qh1,
        const uint16_t * GGML_RESTRICT signs,
        const ggml_uint8x16x2_t mask1, const uint8x16_t mask2,
        const int16x8_t hshift, const uint16x8_t m256, const uint8x16_t m1,
        int8x16_t out[4]) {
    typedef union {
        uint16x8_t vec_index;
        uint16_t   index[8];
    } vec_index_t;

    vec_index_t idx;
    const uint8x16_t idx_l = vld1q_u8(qs);
    idx.vec_index = vorrq_u16(vmovl_u8(vget_low_u8(idx_l)), vandq_u16(vshlq_u16(vdupq_n_u16(qh0), hshift), m256));
    const uint32x4_t g0 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]], iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
    const uint32x4_t g1 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);
    idx.vec_index = vorrq_u16(vmovl_u8(vget_high_u8(idx_l)), vandq_u16(vshlq_u16(vdupq_n_u16(qh1), hshift), m256));
    const uint32x4_t g2 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]], iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
    const uint32x4_t g3 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);

    uint8x16_t vs0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[0] | ((uint32_t)signs[1] << 16)));
    uint8x16_t vs1 = vandq_u8(ggml_vqtbl1q_u8(vs0, mask1.val[1]), mask2);
    vs0 = vandq_u8(ggml_vqtbl1q_u8(vs0, mask1.val[0]), mask2);
    vs0 = vorrq_u8(vceqq_u8(vs0, mask2), m1);
    vs1 = vorrq_u8(vceqq_u8(vs1, mask2), m1);
    out[0] = vmulq_s8(vreinterpretq_s8_u8(vs0), vreinterpretq_s8_u32(g0));
    out[1] = vmulq_s8(vreinterpretq_s8_u8(vs1), vreinterpretq_s8_u32(g1));

    vs0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[2] | ((uint32_t)signs[3] << 16)));
    vs1 = vandq_u8(ggml_vqtbl1q_u8(vs0, mask1.val[1]), mask2);
    vs0 = vandq_u8(ggml_vqtbl1q_u8(vs0, mask1.val[0]), mask2);
    vs0 = vorrq_u8(vceqq_u8(vs0, mask2), m1);
    vs1 = vorrq_u8(vceqq_u8(vs1, mask2), m1);
    out[2] = vmulq_s8(vreinterpretq_s8_u8(vs0), vreinterpretq_s8_u32(g2));
    out[3] = vmulq_s8(vreinterpretq_s8_u8(vs1), vreinterpretq_s8_u32(g3));
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_iq3_s_zip_32(
        int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1,
        int8x16_t * r0, int8x16_t * r1, int8x16_t * r2, int8x16_t * r3) {
    const int64x2_t a0_64 = vreinterpretq_s64_s8(a0);
    const int64x2_t a1_64 = vreinterpretq_s64_s8(a1);
    const int64x2_t b0_64 = vreinterpretq_s64_s8(b0);
    const int64x2_t b1_64 = vreinterpretq_s64_s8(b1);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(a0_64, b0_64));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(a0_64, b0_64));
    *r2 = vreinterpretq_s8_s64(vzip1q_s64(a1_64, b1_64));
    *r3 = vreinterpretq_s8_s64(vzip2q_s64(a1_64, b1_64));
}

static void ggml_arm_iq3_s_rows_2x4_i8mm(
        int nb, int n_rows_even, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, bool store_c3) {
    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const int16_t k_shift[8] = { 8, 7, 6, 5, 4, 3, 2, 1 };

    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t        mask2 = vld1q_u8(k_mask2);
    const int16x8_t        hshift = vld1q_s16(k_shift);
    const uint16x8_t         m256 = vdupq_n_u16(256);
    const uint8x16_t           m1 = vdupq_n_u8(1);

    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r < n_rows_even; r += 2) {
        const block_iq3_s * GGML_RESTRICT x0 = (const block_iq3_s *)(base + (size_t)r * bx);
        const block_iq3_s * GGML_RESTRICT x1 = (const block_iq3_s *)(base + (size_t)(r + 1) * bx);
        float sum00 = 0.0f, sum01 = 0.0f, sum02 = 0.0f, sum03 = 0.0f;
        float sum10 = 0.0f, sum11 = 0.0f, sum12 = 0.0f, sum13 = 0.0f;

        for (int i = 0; i < nb; ++i) {
            uint32_t sc0_32[2], sc1_32[2];
            memcpy(sc0_32, x0[i].scales, 4);
            sc0_32[1] = (((sc0_32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
            sc0_32[0] = ((sc0_32[0] & 0x0f0f0f0f) << 1) | 0x01010101;
            memcpy(sc1_32, x1[i].scales, 4);
            sc1_32[1] = (((sc1_32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
            sc1_32[0] = ((sc1_32[0] & 0x0f0f0f0f) << 1) | 0x01010101;
            const uint8_t * sc0 = (const uint8_t *)sc0_32;
            const uint8_t * sc1 = (const uint8_t *)sc1_32;

            const uint8_t  * GGML_RESTRICT qs0    = x0[i].qs;
            const uint8_t  * GGML_RESTRICT qs1    = x1[i].qs;
            const uint16_t * GGML_RESTRICT signs0 = (const uint16_t *)x0[i].signs;
            const uint16_t * GGML_RESTRICT signs1 = (const uint16_t *)x1[i].signs;

            int32x4_t acc01 = vdupq_n_s32(0), acc23 = vdupq_n_s32(0);

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                int8x16_t w0[4], w1[4];
                ggml_arm_iq3_s_unpack_64(qs0, x0[i].qh[ib32 + 0], x0[i].qh[ib32 + 1], signs0,
                        mask1, mask2, hshift, m256, m1, w0);
                ggml_arm_iq3_s_unpack_64(qs1, x1[i].qh[ib32 + 0], x1[i].qh[ib32 + 1], signs1,
                        mask1, mask2, hshift, m256, m1, w1);
                qs0 += 16; qs1 += 16;
                signs0 += 4; signs1 += 4;

                const int off = 32 * ib32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                ggml_arm_iq3_s_zip_32(w0[0], w0[1], w1[0], w1[1], &a0, &a1, &a2, &a3);
                const int32x4_t s1 = vcombine_s32(vdup_n_s32((int32_t)sc0[ib32 / 2 + 0]),
                                                  vdup_n_s32((int32_t)sc1[ib32 / 2 + 0]));
                ggml_arm_iq3_s_zip_32(vld1q_s8(y0[i].qs + off), vld1q_s8(y0[i].qs + off + 16),
                                      vld1q_s8(y1[i].qs + off), vld1q_s8(y1[i].qs + off + 16), &b0, &b1, &b2, &b3);
                int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                acc01 = vmlaq_s32(acc01, p, s1);

                ggml_arm_iq3_s_zip_32(vld1q_s8(y2[i].qs + off), vld1q_s8(y2[i].qs + off + 16),
                                      vld1q_s8(y3[i].qs + off), vld1q_s8(y3[i].qs + off + 16), &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                acc23 = vmlaq_s32(acc23, p, s1);

                ggml_arm_iq3_s_zip_32(w0[2], w0[3], w1[2], w1[3], &a0, &a1, &a2, &a3);
                const int32x4_t s2 = vcombine_s32(vdup_n_s32((int32_t)sc0[ib32 / 2 + 4]),
                                                  vdup_n_s32((int32_t)sc1[ib32 / 2 + 4]));
                ggml_arm_iq3_s_zip_32(vld1q_s8(y0[i].qs + off + 32), vld1q_s8(y0[i].qs + off + 48),
                                      vld1q_s8(y1[i].qs + off + 32), vld1q_s8(y1[i].qs + off + 48), &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                acc01 = vmlaq_s32(acc01, p, s2);

                ggml_arm_iq3_s_zip_32(vld1q_s8(y2[i].qs + off + 32), vld1q_s8(y2[i].qs + off + 48),
                                      vld1q_s8(y3[i].qs + off + 32), vld1q_s8(y3[i].qs + off + 48), &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                acc23 = vmlaq_s32(acc23, p, s2);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a01[4], a23[4];
            vst1q_s32(a01, acc01); vst1q_s32(a23, acc23);
            sum00 += (xd0 * y0[i].d) * a01[0];
            sum01 += (xd0 * y1[i].d) * a01[1];
            sum02 += (xd0 * y2[i].d) * a23[0];
            sum03 += (xd0 * y3[i].d) * a23[1];
            sum10 += (xd1 * y0[i].d) * a01[2];
            sum11 += (xd1 * y1[i].d) * a01[3];
            sum12 += (xd1 * y2[i].d) * a23[2];
            sum13 += (xd1 * y3[i].d) * a23[3];
        }

        o0[r] = sum00; o0[r + 1] = sum10;
        o1[r] = sum01; o1[r + 1] = sum11;
        o2[r] = sum02; o2[r + 1] = sum12;
        if (store_c3) { o3[r] = sum03; o3[r + 1] = sum13; }
    }
}

static void ggml_arm_iq3_s_rows_2x2_i8mm(
        int nb, int n_rows_even, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * GGML_RESTRICT y0, const block_q8_K * GGML_RESTRICT y1,
        float * GGML_RESTRICT o0, float * GGML_RESTRICT o1) {
    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const int16_t k_shift[8] = { 8, 7, 6, 5, 4, 3, 2, 1 };

    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t        mask2 = vld1q_u8(k_mask2);
    const int16x8_t        hshift = vld1q_s16(k_shift);
    const uint16x8_t         m256 = vdupq_n_u16(256);
    const uint8x16_t           m1 = vdupq_n_u8(1);

    for (int r = 0; r < n_rows_even; r += 2) {
        const block_iq3_s * GGML_RESTRICT x0 = (const block_iq3_s *)(base + (size_t)r * bx);
        const block_iq3_s * GGML_RESTRICT x1 = (const block_iq3_s *)(base + (size_t)(r + 1) * bx);
        float sum00 = 0.0f, sum01 = 0.0f, sum10 = 0.0f, sum11 = 0.0f;

        for (int i = 0; i < nb; ++i) {
            uint32_t sc0_32[2], sc1_32[2];
            memcpy(sc0_32, x0[i].scales, 4);
            sc0_32[1] = (((sc0_32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
            sc0_32[0] = ((sc0_32[0] & 0x0f0f0f0f) << 1) | 0x01010101;
            memcpy(sc1_32, x1[i].scales, 4);
            sc1_32[1] = (((sc1_32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
            sc1_32[0] = ((sc1_32[0] & 0x0f0f0f0f) << 1) | 0x01010101;
            const uint8_t * sc0 = (const uint8_t *)sc0_32;
            const uint8_t * sc1 = (const uint8_t *)sc1_32;

            const uint8_t  * GGML_RESTRICT qs0    = x0[i].qs;
            const uint8_t  * GGML_RESTRICT qs1    = x1[i].qs;
            const uint16_t * GGML_RESTRICT signs0 = (const uint16_t *)x0[i].signs;
            const uint16_t * GGML_RESTRICT signs1 = (const uint16_t *)x1[i].signs;
            int32x4_t acc = vdupq_n_s32(0);

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                int8x16_t w0[4], w1[4];
                ggml_arm_iq3_s_unpack_64(qs0, x0[i].qh[ib32 + 0], x0[i].qh[ib32 + 1], signs0,
                        mask1, mask2, hshift, m256, m1, w0);
                ggml_arm_iq3_s_unpack_64(qs1, x1[i].qh[ib32 + 0], x1[i].qh[ib32 + 1], signs1,
                        mask1, mask2, hshift, m256, m1, w1);
                qs0 += 16; qs1 += 16;
                signs0 += 4; signs1 += 4;

                const int off = 32 * ib32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                ggml_arm_iq3_s_zip_32(w0[0], w0[1], w1[0], w1[1], &a0, &a1, &a2, &a3);
                ggml_arm_iq3_s_zip_32(vld1q_s8(y0[i].qs + off), vld1q_s8(y0[i].qs + off + 16),
                                      vld1q_s8(y1[i].qs + off), vld1q_s8(y1[i].qs + off + 16), &b0, &b1, &b2, &b3);
                int32x4_t p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                acc = vmlaq_s32(acc, p, vcombine_s32(vdup_n_s32((int32_t)sc0[ib32 / 2 + 0]),
                                                     vdup_n_s32((int32_t)sc1[ib32 / 2 + 0])));

                ggml_arm_iq3_s_zip_32(w0[2], w0[3], w1[2], w1[3], &a0, &a1, &a2, &a3);
                ggml_arm_iq3_s_zip_32(vld1q_s8(y0[i].qs + off + 32), vld1q_s8(y0[i].qs + off + 48),
                                      vld1q_s8(y1[i].qs + off + 32), vld1q_s8(y1[i].qs + off + 48), &b0, &b1, &b2, &b3);
                p = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p = vmmlaq_s32(p, a1, b1); p = vmmlaq_s32(p, a2, b2); p = vmmlaq_s32(p, a3, b3);
                acc = vmlaq_s32(acc, p, vcombine_s32(vdup_n_s32((int32_t)sc0[ib32 / 2 + 4]),
                                                     vdup_n_s32((int32_t)sc1[ib32 / 2 + 4])));
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[i].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[i].d);
            int32_t a[4];
            vst1q_s32(a, acc);
            sum00 += (xd0 * y0[i].d) * a[0];
            sum01 += (xd0 * y1[i].d) * a[1];
            sum10 += (xd1 * y0[i].d) * a[2];
            sum11 += (xd1 * y1[i].d) * a[3];
        }

        o0[r] = sum00; o0[r + 1] = sum10;
        o1[r] = sum01; o1[r + 1] = sum11;
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

#if defined(_MSC_VER)
#define GGML_ARM_IQ3S_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_IQ3S_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

GGML_ARM_IQ3S_ALWAYS_INLINE void ggml_arm_iq3_s_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int C) {
    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const int16_t k_shift[8] = { 8, 7, 6, 5, 4, 3, 2, 1 };

    const ggml_uint8x16x2_t mask1 = ggml_vld1q_u8_x2(k_mask1);
    const uint8x16_t        mask2 = vld1q_u8(k_mask2);
    const int16x8_t        hshift = vld1q_s16(k_shift);
    const uint16x8_t         m256 = vdupq_n_u16(256);
    const uint8x16_t           m1 = vdupq_n_u8(1);
    const int32x4_t         vzero = vdupq_n_s32(0);

    const block_q8_K * y[4];
    for (int c = 0; c < C; ++c) {
        y[c] = (const block_q8_K *)vy[c];
    }

    for (int r = r_start; r < n_rows; ++r) {
        const block_iq3_s * GGML_RESTRICT x = (const block_iq3_s *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int i = 0; i < nb; ++i) {
            uint32_t sc32[2];
            memcpy(sc32, x[i].scales, 4);
            sc32[1] = (((sc32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
            sc32[0] = ((sc32[0] & 0x0f0f0f0f) << 1) | 0x01010101;
            const uint8_t * sc = (const uint8_t *)sc32;

            const uint8_t  * GGML_RESTRICT qs    = x[i].qs;
            const uint16_t * GGML_RESTRICT signs = (const uint16_t *)x[i].signs;
            int32x4_t acc[4];
            for (int c = 0; c < C; ++c) {
                acc[c] = vzero;
            }

            for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
                int8x16_t w[4];
                ggml_arm_iq3_s_unpack_64(qs, x[i].qh[ib32 + 0], x[i].qh[ib32 + 1], signs,
                        mask1, mask2, hshift, m256, m1, w);
                qs += 16; signs += 4;
                const int off = 32 * ib32;
                const int32_t s1 = (int32_t)sc[ib32 / 2 + 0];
                const int32_t s2 = (int32_t)sc[ib32 / 2 + 4];

                for (int c = 0; c < C; ++c) {
                    const int8_t * qy = y[c][i].qs + off;
                    const int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[0], vld1q_s8(qy)), w[1], vld1q_s8(qy + 16));
                    const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w[2], vld1q_s8(qy + 32)), w[3], vld1q_s8(qy + 48));
                    acc[c] = vmlaq_n_s32(acc[c], p0, s1);
                    acc[c] = vmlaq_n_s32(acc[c], p1, s2);
                }
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[i].d);
            for (int c = 0; c < C; ++c) {
                sumv[c] += (xd * y[c][i].d) * vaddvq_s32(acc[c]);
            }
        }

        for (int c = 0; c < C; ++c) {
            out[c][r] = sumv[c];
        }
    }
}

static void ggml_arm_iq3_s_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq3_s_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 2);
}

static void ggml_arm_iq3_s_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq3_s_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 3);
}

static void ggml_arm_iq3_s_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq3_s_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 4);
}
#undef GGML_ARM_IQ3S_ALWAYS_INLINE
#endif // __ARM_NEON

void ggml_vec_dot_iq3_s_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_iq3_s_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
    int r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_iq3_s_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        r = r2;
    } else if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_iq3_s_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        r = r2;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    if (r < n_rows) {
        if (n_cols == 2) {
            ggml_arm_iq3_s_rows_1x2_neon(nb, r, n_rows, base, bx, vy, out);
        } else if (n_cols == 3) {
            ggml_arm_iq3_s_rows_1x3_neon(nb, r, n_rows, base, bx, vy, out);
        } else {
            ggml_arm_iq3_s_rows_1x4_neon(nb, r, n_rows, base, bx, vy, out);
        }
    }
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_iq3_s_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_iq1_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined __ARM_NEON

    ggml_int8x16x4_t q1b;
    ggml_int8x16x4_t q8b;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi1 = 0, sumi2 = 0, sumi3 = 0;

        for (int ib = 0; ib < QK_K/32; ib += 2) {

            q1b.val[0] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | ((qh[ib+0] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | ((qh[ib+0] << 5) & 0x700)))));
            q1b.val[1] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | ((qh[ib+0] << 2) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | ((qh[ib+0] >> 1) & 0x700)))));
            q1b.val[2] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | ((qh[ib+1] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | ((qh[ib+1] << 5) & 0x700)))));
            q1b.val[3] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | ((qh[ib+1] << 2) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | ((qh[ib+1] >> 1) & 0x700)))));
            qs += 8;

            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;

            const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q1b.val[0], q8b.val[0]), q1b.val[1], q8b.val[1]);
            const int32x4_t p2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q1b.val[2], q8b.val[2]), q1b.val[3], q8b.val[3]);

            const int ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            sumi1 += vaddvq_s32(p1) * ls1;
            sumi2 += vaddvq_s32(p2) * ls2;
            sumi3 += (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]) * ls1 * (qh[ib+0] & 0x8000 ? -1 : 1)
                   + (y[i].bsums[2*ib+2] + y[i].bsums[2*ib+3]) * ls2 * (qh[ib+1] & 0x8000 ? -1 : 1);

        }

        sumf += y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d) * (sumi1 + sumi2 + IQ1S_DELTA * sumi3);
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq1_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq1_m_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

#if defined __ARM_NEON
    const int32x4_t mask  = vdupq_n_s32(0x7);
    const int32x4_t mone  = vdupq_n_s32(1);
    const int32x4_t mzero = vdupq_n_s32(0);

    ggml_int8x16x4_t deltas;
    deltas.val[0] = vcombine_s8(vdup_n_s8(+1), vdup_n_s8(+1));
    deltas.val[1] = vcombine_s8(vdup_n_s8(-1), vdup_n_s8(+1));
    deltas.val[2] = vcombine_s8(vdup_n_s8(+1), vdup_n_s8(-1));
    deltas.val[3] = vcombine_s8(vdup_n_s8(-1), vdup_n_s8(-1));

    ggml_int8x16x4_t q1b;
    ggml_int8x16x4_t q8b;

    uint32_t aux32;
    const uint8_t * aux8 = (const uint8_t *)&aux32;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int32x4_t sumi1 = mzero;
        int32x4_t sumi2 = mzero;

        for (int ib = 0; ib < QK_K/32; ib += 2) {

            q1b.val[0] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[0] | ((qh[0] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[1] | ((qh[0] << 4) & 0x700)))));
            q1b.val[1] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[2] | ((qh[1] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[3] | ((qh[1] << 4) & 0x700)))));
            q1b.val[2] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[4] | ((qh[2] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[5] | ((qh[2] << 4) & 0x700)))));
            q1b.val[3] = vcombine_s8(vld1_s8((const int8_t *)(iq1s_grid + (qs[6] | ((qh[3] << 8) & 0x700)))),
                                     vld1_s8((const int8_t *)(iq1s_grid + (qs[7] | ((qh[3] << 4) & 0x700)))));

            q8b = ggml_vld1q_s8_x4(q8); q8 += 64;

            const int32x4_t p1 = vpaddq_s32(ggml_vdotq_s32(mzero, q1b.val[0], q8b.val[0]), ggml_vdotq_s32(mzero, q1b.val[1], q8b.val[1]));
            const int32x4_t p2 = vpaddq_s32(ggml_vdotq_s32(mzero, q1b.val[2], q8b.val[2]), ggml_vdotq_s32(mzero, q1b.val[3], q8b.val[3]));
            const int32x4_t p12 = vpaddq_s32(p1, p2);

            const uint32_t * qh32 = (const uint32_t *)qh; // we are 4-byte aligned, so we can do that
            aux32 = ((qh32[0] >> 3) & 0x01010101) | ((qh32[0] >> 6) & 0x02020202);

            const int32x4_t p3 = vpaddq_s32(ggml_vdotq_s32(mzero, deltas.val[aux8[0]], q8b.val[0]), ggml_vdotq_s32(mzero, deltas.val[aux8[1]], q8b.val[1]));
            const int32x4_t p4 = vpaddq_s32(ggml_vdotq_s32(mzero, deltas.val[aux8[2]], q8b.val[2]), ggml_vdotq_s32(mzero, deltas.val[aux8[3]], q8b.val[3]));
            const int32x4_t p34 = vpaddq_s32(p3, p4);

            int32x4_t scales_4 = ggml_vld1q_u32(sc[ib/2] >> 0, sc[ib/2] >> 3, sc[ib/2] >> 6, sc[ib/2] >> 9);

            scales_4 = vaddq_s32(vshlq_n_s32(vandq_s32(scales_4, mask), 1), mone);

            sumi1 = vmlaq_s32(sumi1, scales_4, p12);
            sumi2 = vmlaq_s32(sumi2, scales_4, p34);

            qs += 8; qh += 4;

        }

        sumf += y[i].d * GGML_CPU_FP16_TO_FP32(scale.f16) * (vaddvq_s32(sumi1) + IQ1M_DELTA * vaddvq_s32(sumi2));
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(scale);
    ggml_vec_dot_iq1_m_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

#if defined __ARM_NEON
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    uint8x16x2_t q4bits;
    int8x16x4_t q4b;
    int8x16x4_t q8b;
    int32x4_t prod_1, prod_2;

    for (; ib + 1 < nb; ib += 2) {

        q4bits.val[0] = vld1q_u8(x[ib + 0].qs);
        q4bits.val[1] = vld1q_u8(x[ib + 1].qs);
        q8b.val[0]    = vld1q_s8(y[ib + 0].qs);
        q8b.val[1]    = vld1q_s8(y[ib + 0].qs + 16);
        q8b.val[2]    = vld1q_s8(y[ib + 1].qs);
        q8b.val[3]    = vld1q_s8(y[ib + 1].qs + 16);

        q4b.val[0] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[0], m4b));
        q4b.val[1] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[0], 4));
        q4b.val[2] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[1], m4b));
        q4b.val[3] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[1], 4));

        prod_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[0], q8b.val[0]), q4b.val[1], q8b.val[1]);
        prod_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[2], q8b.val[2]), q4b.val[3], q8b.val[3]);

        sumf +=
            GGML_CPU_FP16_TO_FP32(x[ib+0].d) * GGML_CPU_FP16_TO_FP32(y[ib + 0].d) * vaddvq_s32(prod_1) +
            GGML_CPU_FP16_TO_FP32(x[ib+1].d) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d) * vaddvq_s32(prod_2);
    }

#endif
    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

#if defined(__aarch64__) || defined(_M_ARM64)

#if defined(__ARM_NEON)
#if defined(_MSC_VER)
#define GGML_ARM_IQ4NL_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_IQ4NL_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

static inline float32x4_t ggml_arm_iq4nl_acc_pair_2x2(float32x4_t sv,
        float dx00, float dx01, float dy00, float dy01, int32x4_t p0,
        float dx10, float dx11, float dy10, float dy11, int32x4_t p1) {
    const float32x4_t vx0 = vcombine_f32(vdup_n_f32(dx00), vdup_n_f32(dx01));
    const float32x4_t vy0 = vcombine_f32(vset_lane_f32(dy01, vdup_n_f32(dy00), 1),
                                         vset_lane_f32(dy01, vdup_n_f32(dy00), 1));
    const float32x4_t vx1 = vcombine_f32(vdup_n_f32(dx10), vdup_n_f32(dx11));
    const float32x4_t vy1 = vcombine_f32(vset_lane_f32(dy11, vdup_n_f32(dy10), 1),
                                         vset_lane_f32(dy11, vdup_n_f32(dy10), 1));
    const float32x4_t d0 = vmulq_f32(vx0, vy0);
    const float32x4_t d1 = vmulq_f32(vx1, vy1);
    const float32x4_t f0 = vcvtq_f32_s32(p0);
    const float32x4_t f1 = vcvtq_f32_s32(p1);
#if defined(__GNUC__) || defined(__clang__)
    sv += d0 * f0 + d1 * f1;
    return sv;
#else
    return vaddq_f32(sv, vaddq_f32(vmulq_f32(d0, f0), vmulq_f32(d1, f1)));
#endif
}

static inline float32x4_t ggml_arm_iq4nl_acc_single_2x2(float32x4_t sv,
        float dx0, float dx1, float dy0, float dy1, int32x4_t p) {
    const float32x4_t vx = vcombine_f32(vdup_n_f32(dx0), vdup_n_f32(dx1));
    const float32x4_t vy = vcombine_f32(vset_lane_f32(dy1, vdup_n_f32(dy0), 1),
                                        vset_lane_f32(dy1, vdup_n_f32(dy0), 1));
    const float32x4_t d  = vmulq_f32(vy, vx);
    const float32x4_t f  = vcvtq_f32_s32(p);
#if defined(__GNUC__) || defined(__clang__)
    sv += d * f;
    return sv;
#else
    return vaddq_f32(sv, vmulq_f32(d, f));
#endif
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_iq4nl_pack_x_pair(
        const block_iq4_nl * GGML_RESTRICT x0, const block_iq4_nl * GGML_RESTRICT x1,
        int8x16_t values, uint8x16_t m4b,
        int8x16_t * a0, int8x16_t * a1, int8x16_t * a2, int8x16_t * a3) {
    const uint8x16_t q0 = vld1q_u8(x0->qs);
    const uint8x16_t q1 = vld1q_u8(x1->qs);
    const int8x16_t x0l = ggml_vqtbl1q_s8(values, vandq_u8(q0, m4b));
    const int8x16_t x0h = ggml_vqtbl1q_s8(values, vshrq_n_u8(q0, 4));
    const int8x16_t x1l = ggml_vqtbl1q_s8(values, vandq_u8(q1, m4b));
    const int8x16_t x1h = ggml_vqtbl1q_s8(values, vshrq_n_u8(q1, 4));
    *a0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0l), vreinterpretq_s64_s8(x1l)));
    *a1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0l), vreinterpretq_s64_s8(x1l)));
    *a2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(x0h), vreinterpretq_s64_s8(x1h)));
    *a3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(x0h), vreinterpretq_s64_s8(x1h)));
}

static inline void ggml_arm_iq4nl_pack_y_pair(
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        int8x16_t * b0, int8x16_t * b1, int8x16_t * b2, int8x16_t * b3) {
    const int8x16_t y0l = vld1q_s8(y0->qs);
    const int8x16_t y0h = vld1q_s8(y0->qs + 16);
    const int8x16_t y1l = vld1q_s8(y1->qs);
    const int8x16_t y1h = vld1q_s8(y1->qs + 16);
    *b0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0l), vreinterpretq_s64_s8(y1l)));
    *b1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0l), vreinterpretq_s64_s8(y1l)));
    *b2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(y0h), vreinterpretq_s64_s8(y1h)));
    *b3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(y0h), vreinterpretq_s64_s8(y1h)));
}

static inline int32x4_t ggml_arm_iq4nl_mmla_32(
        int8x16_t a0, int8x16_t a1, int8x16_t a2, int8x16_t a3,
        int8x16_t b0, int8x16_t b1, int8x16_t b2, int8x16_t b3) {
    int32x4_t acc = vdupq_n_s32(0);
    acc = vmmlaq_s32(acc, a0, b0);
    acc = vmmlaq_s32(acc, a1, b1);
    acc = vmmlaq_s32(acc, a2, b2);
    acc = vmmlaq_s32(acc, a3, b3);
    return acc;
}

static __attribute__((noinline)) void ggml_vec_dot_iq4_nl_q8_0_rows_2x2_i8mm(
        int nb, const block_iq4_nl * GGML_RESTRICT x0, const block_iq4_nl * GGML_RESTRICT x1,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        float * out00, float * out01, float * out10, float * out11) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b   = vdupq_n_u8(0x0f);
    float32x4_t s = vdupq_n_f32(0.0f);
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;
        ggml_arm_iq4nl_pack_x_pair(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_iq4nl_pack_y_pair(&y0[ib + 0], &y1[ib + 0], &b0, &b1, &b2, &b3);
        const int32x4_t p0 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);

        ggml_arm_iq4nl_pack_x_pair(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_iq4nl_pack_y_pair(&y0[ib + 1], &y1[ib + 1], &b0, &b1, &b2, &b3);
        const int32x4_t p1 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);

        s = ggml_arm_iq4nl_acc_pair_2x2(s,
                GGML_CPU_FP16_TO_FP32(x0[ib + 0].d), GGML_CPU_FP16_TO_FP32(x1[ib + 0].d),
                GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), GGML_CPU_FP16_TO_FP32(y1[ib + 0].d), p0,
                GGML_CPU_FP16_TO_FP32(x0[ib + 1].d), GGML_CPU_FP16_TO_FP32(x1[ib + 1].d),
                GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), GGML_CPU_FP16_TO_FP32(y1[ib + 1].d), p1);
    }
    if (ib < nb) {
        int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;
        ggml_arm_iq4nl_pack_x_pair(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_iq4nl_pack_y_pair(&y0[ib], &y1[ib], &b0, &b1, &b2, &b3);
        const int32x4_t p = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);
        s = ggml_arm_iq4nl_acc_single_2x2(s,
                GGML_CPU_FP16_TO_FP32(x0[ib].d), GGML_CPU_FP16_TO_FP32(x1[ib].d),
                GGML_CPU_FP16_TO_FP32(y0[ib].d), GGML_CPU_FP16_TO_FP32(y1[ib].d), p);
    }
    *out00 = vgetq_lane_f32(s, 0);
    *out01 = vgetq_lane_f32(s, 1);
    *out10 = vgetq_lane_f32(s, 2);
    *out11 = vgetq_lane_f32(s, 3);
}

static __attribute__((noinline)) void ggml_vec_dot_iq4_nl_q8_0_rows_2x4_i8mm(
        int nb, const block_iq4_nl * GGML_RESTRICT x0, const block_iq4_nl * GGML_RESTRICT x1,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        const block_q8_0 * GGML_RESTRICT y2, const block_q8_0 * GGML_RESTRICT y3,
        float * out00, float * out01, float * out02, float * out03,
        float * out10, float * out11, float * out12, float * out13,
        int store_c3) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b   = vdupq_n_u8(0x0f);
    float32x4_t s01 = vdupq_n_f32(0.0f);
    float32x4_t s23 = vdupq_n_f32(0.0f);
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;
        ggml_arm_iq4nl_pack_x_pair(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_iq4nl_pack_y_pair(&y0[ib + 0], &y1[ib + 0], &b0, &b1, &b2, &b3);
        const int32x4_t p01_0 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);
        ggml_arm_iq4nl_pack_y_pair(&y2[ib + 0], &y3[ib + 0], &b0, &b1, &b2, &b3);
        const int32x4_t p23_0 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);

        ggml_arm_iq4nl_pack_x_pair(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_iq4nl_pack_y_pair(&y0[ib + 1], &y1[ib + 1], &b0, &b1, &b2, &b3);
        const int32x4_t p01_1 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);
        ggml_arm_iq4nl_pack_y_pair(&y2[ib + 1], &y3[ib + 1], &b0, &b1, &b2, &b3);
        const int32x4_t p23_1 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);

        const float dx0_0 = GGML_CPU_FP16_TO_FP32(x0[ib + 0].d);
        const float dx1_0 = GGML_CPU_FP16_TO_FP32(x1[ib + 0].d);
        const float dx0_1 = GGML_CPU_FP16_TO_FP32(x0[ib + 1].d);
        const float dx1_1 = GGML_CPU_FP16_TO_FP32(x1[ib + 1].d);
        s01 = ggml_arm_iq4nl_acc_pair_2x2(s01,
                dx0_0, dx1_0, GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), GGML_CPU_FP16_TO_FP32(y1[ib + 0].d), p01_0,
                dx0_1, dx1_1, GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), GGML_CPU_FP16_TO_FP32(y1[ib + 1].d), p01_1);
        s23 = ggml_arm_iq4nl_acc_pair_2x2(s23,
                dx0_0, dx1_0, GGML_CPU_FP16_TO_FP32(y2[ib + 0].d), GGML_CPU_FP16_TO_FP32(y3[ib + 0].d), p23_0,
                dx0_1, dx1_1, GGML_CPU_FP16_TO_FP32(y2[ib + 1].d), GGML_CPU_FP16_TO_FP32(y3[ib + 1].d), p23_1);
    }
    if (ib < nb) {
        int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;
        ggml_arm_iq4nl_pack_x_pair(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
        ggml_arm_iq4nl_pack_y_pair(&y0[ib], &y1[ib], &b0, &b1, &b2, &b3);
        const int32x4_t p01 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);
        ggml_arm_iq4nl_pack_y_pair(&y2[ib], &y3[ib], &b0, &b1, &b2, &b3);
        const int32x4_t p23 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, b0, b1, b2, b3);
        const float dx0 = GGML_CPU_FP16_TO_FP32(x0[ib].d);
        const float dx1 = GGML_CPU_FP16_TO_FP32(x1[ib].d);
        s01 = ggml_arm_iq4nl_acc_single_2x2(s01, dx0, dx1,
                GGML_CPU_FP16_TO_FP32(y0[ib].d), GGML_CPU_FP16_TO_FP32(y1[ib].d), p01);
        s23 = ggml_arm_iq4nl_acc_single_2x2(s23, dx0, dx1,
                GGML_CPU_FP16_TO_FP32(y2[ib].d), GGML_CPU_FP16_TO_FP32(y3[ib].d), p23);
    }
    *out00 = vgetq_lane_f32(s01, 0);
    *out01 = vgetq_lane_f32(s01, 1);
    *out02 = vgetq_lane_f32(s23, 0);
    *out10 = vgetq_lane_f32(s01, 2);
    *out11 = vgetq_lane_f32(s01, 3);
    *out12 = vgetq_lane_f32(s23, 2);
    if (store_c3) {
        *out03 = vgetq_lane_f32(s23, 1);
        *out13 = vgetq_lane_f32(s23, 3);
    }
}

static __attribute__((noinline)) void ggml_vec_dot_iq4_nl_q8_0_rows_4x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        const block_q8_0 * GGML_RESTRICT y2, const block_q8_0 * GGML_RESTRICT y3,
        float * const * out, int store_c3) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b   = vdupq_n_u8(0x0f);
    float * GGML_RESTRICT o0 = out[0];
    float * GGML_RESTRICT o1 = out[1];
    float * GGML_RESTRICT o2 = out[2];
    float * GGML_RESTRICT o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 3 < n_rows; r += 4) {
        const block_iq4_nl * GGML_RESTRICT x0 = (const block_iq4_nl *)(base + (size_t)(r + 0) * bx);
        const block_iq4_nl * GGML_RESTRICT x1 = (const block_iq4_nl *)(base + (size_t)(r + 1) * bx);
        const block_iq4_nl * GGML_RESTRICT x2 = (const block_iq4_nl *)(base + (size_t)(r + 2) * bx);
        const block_iq4_nl * GGML_RESTRICT x3 = (const block_iq4_nl *)(base + (size_t)(r + 3) * bx);
        float32x4_t s00 = vdupq_n_f32(0.0f);
        float32x4_t s01 = vdupq_n_f32(0.0f);
        float32x4_t s10 = vdupq_n_f32(0.0f);
        float32x4_t s11 = vdupq_n_f32(0.0f);
        int ib = 0;

        for (; ib + 1 < nb; ib += 2) {
            int8x16_t a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;

            ggml_arm_iq4nl_pack_x_pair(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_iq4nl_pack_x_pair(&x2[ib + 0], &x3[ib + 0], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_iq4nl_pack_y_pair(&y0[ib + 0], &y1[ib + 0], &r0, &r1, &r2, &r3);
            const int32x4_t p00_0 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p10_0 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);
            ggml_arm_iq4nl_pack_y_pair(&y2[ib + 0], &y3[ib + 0], &r0, &r1, &r2, &r3);
            const int32x4_t p01_0 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p11_0 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);

            ggml_arm_iq4nl_pack_x_pair(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_iq4nl_pack_x_pair(&x2[ib + 1], &x3[ib + 1], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_iq4nl_pack_y_pair(&y0[ib + 1], &y1[ib + 1], &r0, &r1, &r2, &r3);
            const int32x4_t p00_1 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p10_1 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);
            ggml_arm_iq4nl_pack_y_pair(&y2[ib + 1], &y3[ib + 1], &r0, &r1, &r2, &r3);
            const int32x4_t p01_1 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p11_1 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);

            const float dx0_0 = GGML_CPU_FP16_TO_FP32(x0[ib + 0].d), dx1_0 = GGML_CPU_FP16_TO_FP32(x1[ib + 0].d);
            const float dx2_0 = GGML_CPU_FP16_TO_FP32(x2[ib + 0].d), dx3_0 = GGML_CPU_FP16_TO_FP32(x3[ib + 0].d);
            const float dx0_1 = GGML_CPU_FP16_TO_FP32(x0[ib + 1].d), dx1_1 = GGML_CPU_FP16_TO_FP32(x1[ib + 1].d);
            const float dx2_1 = GGML_CPU_FP16_TO_FP32(x2[ib + 1].d), dx3_1 = GGML_CPU_FP16_TO_FP32(x3[ib + 1].d);
            const float dy0_0 = GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), dy1_0 = GGML_CPU_FP16_TO_FP32(y1[ib + 0].d);
            const float dy2_0 = GGML_CPU_FP16_TO_FP32(y2[ib + 0].d), dy3_0 = GGML_CPU_FP16_TO_FP32(y3[ib + 0].d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), dy1_1 = GGML_CPU_FP16_TO_FP32(y1[ib + 1].d);
            const float dy2_1 = GGML_CPU_FP16_TO_FP32(y2[ib + 1].d), dy3_1 = GGML_CPU_FP16_TO_FP32(y3[ib + 1].d);

            s00 = ggml_arm_iq4nl_acc_pair_2x2(s00, dx0_0, dx1_0, dy0_0, dy1_0, p00_0, dx0_1, dx1_1, dy0_1, dy1_1, p00_1);
            s10 = ggml_arm_iq4nl_acc_pair_2x2(s10, dx2_0, dx3_0, dy0_0, dy1_0, p10_0, dx2_1, dx3_1, dy0_1, dy1_1, p10_1);
            s01 = ggml_arm_iq4nl_acc_pair_2x2(s01, dx0_0, dx1_0, dy2_0, dy3_0, p01_0, dx0_1, dx1_1, dy2_1, dy3_1, p01_1);
            s11 = ggml_arm_iq4nl_acc_pair_2x2(s11, dx2_0, dx3_0, dy2_0, dy3_0, p11_0, dx2_1, dx3_1, dy2_1, dy3_1, p11_1);
        }
        if (ib < nb) {
            int8x16_t a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;
            ggml_arm_iq4nl_pack_x_pair(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_iq4nl_pack_x_pair(&x2[ib], &x3[ib], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_iq4nl_pack_y_pair(&y0[ib], &y1[ib], &r0, &r1, &r2, &r3);
            const int32x4_t p00 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p10 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);
            ggml_arm_iq4nl_pack_y_pair(&y2[ib], &y3[ib], &r0, &r1, &r2, &r3);
            const int32x4_t p01 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p11 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);

            const float dx0 = GGML_CPU_FP16_TO_FP32(x0[ib].d), dx1 = GGML_CPU_FP16_TO_FP32(x1[ib].d);
            const float dx2 = GGML_CPU_FP16_TO_FP32(x2[ib].d), dx3 = GGML_CPU_FP16_TO_FP32(x3[ib].d);
            const float dy0 = GGML_CPU_FP16_TO_FP32(y0[ib].d), dy1 = GGML_CPU_FP16_TO_FP32(y1[ib].d);
            const float dy2 = GGML_CPU_FP16_TO_FP32(y2[ib].d), dy3 = GGML_CPU_FP16_TO_FP32(y3[ib].d);

            s00 = ggml_arm_iq4nl_acc_single_2x2(s00, dx0, dx1, dy0, dy1, p00);
            s10 = ggml_arm_iq4nl_acc_single_2x2(s10, dx2, dx3, dy0, dy1, p10);
            s01 = ggml_arm_iq4nl_acc_single_2x2(s01, dx0, dx1, dy2, dy3, p01);
            s11 = ggml_arm_iq4nl_acc_single_2x2(s11, dx2, dx3, dy2, dy3, p11);
        }

        o0[r + 0] = vgetq_lane_f32(s00, 0); o1[r + 0] = vgetq_lane_f32(s00, 1);
        o0[r + 1] = vgetq_lane_f32(s00, 2); o1[r + 1] = vgetq_lane_f32(s00, 3);
        o0[r + 2] = vgetq_lane_f32(s10, 0); o1[r + 2] = vgetq_lane_f32(s10, 1);
        o0[r + 3] = vgetq_lane_f32(s10, 2); o1[r + 3] = vgetq_lane_f32(s10, 3);

        o2[r + 0] = vgetq_lane_f32(s01, 0); o2[r + 1] = vgetq_lane_f32(s01, 2);
        o2[r + 2] = vgetq_lane_f32(s11, 0); o2[r + 3] = vgetq_lane_f32(s11, 2);
        if (store_c3) {
            o3[r + 0] = vgetq_lane_f32(s01, 1); o3[r + 1] = vgetq_lane_f32(s01, 3);
            o3[r + 2] = vgetq_lane_f32(s11, 1); o3[r + 3] = vgetq_lane_f32(s11, 3);
        }
    }
}

static __attribute__((noinline)) void ggml_vec_dot_iq4_nl_q8_0_rows_4x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * GGML_RESTRICT y0, const block_q8_0 * GGML_RESTRICT y1,
        float * const * out) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b   = vdupq_n_u8(0x0f);
    float * GGML_RESTRICT o0 = out[0];
    float * GGML_RESTRICT o1 = out[1];

    for (int r = 0; r + 3 < n_rows; r += 4) {
        const block_iq4_nl * GGML_RESTRICT x0 = (const block_iq4_nl *)(base + (size_t)(r + 0) * bx);
        const block_iq4_nl * GGML_RESTRICT x1 = (const block_iq4_nl *)(base + (size_t)(r + 1) * bx);
        const block_iq4_nl * GGML_RESTRICT x2 = (const block_iq4_nl *)(base + (size_t)(r + 2) * bx);
        const block_iq4_nl * GGML_RESTRICT x3 = (const block_iq4_nl *)(base + (size_t)(r + 3) * bx);
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        int ib = 0;

        for (; ib + 1 < nb; ib += 2) {
            int8x16_t a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;
            ggml_arm_iq4nl_pack_x_pair(&x0[ib + 0], &x1[ib + 0], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_iq4nl_pack_x_pair(&x2[ib + 0], &x3[ib + 0], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_iq4nl_pack_y_pair(&y0[ib + 0], &y1[ib + 0], &r0, &r1, &r2, &r3);
            const int32x4_t p0_0 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p1_0 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);

            ggml_arm_iq4nl_pack_x_pair(&x0[ib + 1], &x1[ib + 1], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_iq4nl_pack_x_pair(&x2[ib + 1], &x3[ib + 1], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_iq4nl_pack_y_pair(&y0[ib + 1], &y1[ib + 1], &r0, &r1, &r2, &r3);
            const int32x4_t p0_1 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p1_1 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);

            const float dy0_0 = GGML_CPU_FP16_TO_FP32(y0[ib + 0].d), dy1_0 = GGML_CPU_FP16_TO_FP32(y1[ib + 0].d);
            const float dy0_1 = GGML_CPU_FP16_TO_FP32(y0[ib + 1].d), dy1_1 = GGML_CPU_FP16_TO_FP32(y1[ib + 1].d);

            s0 = ggml_arm_iq4nl_acc_pair_2x2(s0,
                    GGML_CPU_FP16_TO_FP32(x0[ib + 0].d), GGML_CPU_FP16_TO_FP32(x1[ib + 0].d), dy0_0, dy1_0, p0_0,
                    GGML_CPU_FP16_TO_FP32(x0[ib + 1].d), GGML_CPU_FP16_TO_FP32(x1[ib + 1].d), dy0_1, dy1_1, p0_1);
            s1 = ggml_arm_iq4nl_acc_pair_2x2(s1,
                    GGML_CPU_FP16_TO_FP32(x2[ib + 0].d), GGML_CPU_FP16_TO_FP32(x3[ib + 0].d), dy0_0, dy1_0, p1_0,
                    GGML_CPU_FP16_TO_FP32(x2[ib + 1].d), GGML_CPU_FP16_TO_FP32(x3[ib + 1].d), dy0_1, dy1_1, p1_1);
        }
        if (ib < nb) {
            int8x16_t a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;
            ggml_arm_iq4nl_pack_x_pair(&x0[ib], &x1[ib], values, m4b, &a0, &a1, &a2, &a3);
            ggml_arm_iq4nl_pack_x_pair(&x2[ib], &x3[ib], values, m4b, &b0, &b1, &b2, &b3);
            ggml_arm_iq4nl_pack_y_pair(&y0[ib], &y1[ib], &r0, &r1, &r2, &r3);
            const int32x4_t p0 = ggml_arm_iq4nl_mmla_32(a0, a1, a2, a3, r0, r1, r2, r3);
            const int32x4_t p1 = ggml_arm_iq4nl_mmla_32(b0, b1, b2, b3, r0, r1, r2, r3);
            const float dy0 = GGML_CPU_FP16_TO_FP32(y0[ib].d), dy1 = GGML_CPU_FP16_TO_FP32(y1[ib].d);
            s0 = ggml_arm_iq4nl_acc_single_2x2(s0, GGML_CPU_FP16_TO_FP32(x0[ib].d), GGML_CPU_FP16_TO_FP32(x1[ib].d), dy0, dy1, p0);
            s1 = ggml_arm_iq4nl_acc_single_2x2(s1, GGML_CPU_FP16_TO_FP32(x2[ib].d), GGML_CPU_FP16_TO_FP32(x3[ib].d), dy0, dy1, p1);
        }

        o0[r + 0] = vgetq_lane_f32(s0, 0); o1[r + 0] = vgetq_lane_f32(s0, 1);
        o0[r + 1] = vgetq_lane_f32(s0, 2); o1[r + 1] = vgetq_lane_f32(s0, 3);
        o0[r + 2] = vgetq_lane_f32(s1, 0); o1[r + 2] = vgetq_lane_f32(s1, 1);
        o0[r + 3] = vgetq_lane_f32(s1, 2); o1[r + 3] = vgetq_lane_f32(s1, 3);
    }
}
#endif // defined(__ARM_FEATURE_MATMUL_INT8)

GGML_ARM_IQ4NL_ALWAYS_INLINE void ggml_vec_dot_iq4_nl_q8_0_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * const y[4], float * const * out, int C) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b   = vdupq_n_u8(0x0f);
    const int32x4_t vzero  = vdupq_n_s32(0);
    for (int r = r_start; r < n_rows; ++r) {
        const block_iq4_nl * GGML_RESTRICT x = (const block_iq4_nl *)(base + (size_t)r * bx);
        float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const uint8x16_t q0 = vld1q_u8(x[ib + 0].qs);
            const uint8x16_t q1 = vld1q_u8(x[ib + 1].qs);
            const int8x16_t q4_0l = ggml_vqtbl1q_s8(values, vandq_u8(q0, m4b));
            const int8x16_t q4_0h = ggml_vqtbl1q_s8(values, vshrq_n_u8(q0, 4));
            const int8x16_t q4_1l = ggml_vqtbl1q_s8(values, vandq_u8(q1, m4b));
            const int8x16_t q4_1h = ggml_vqtbl1q_s8(values, vshrq_n_u8(q1, 4));
            const float dx0 = GGML_CPU_FP16_TO_FP32(x[ib + 0].d);
            const float dx1 = GGML_CPU_FP16_TO_FP32(x[ib + 1].d);
            for (int c = 0; c < C; ++c) {
                const int32x4_t p0 = ggml_vdotq_s32(
                        ggml_vdotq_s32(vzero, q4_0l, vld1q_s8(y[c][ib + 0].qs)),
                        q4_0h, vld1q_s8(y[c][ib + 0].qs + 16));
                const int32x4_t p1 = ggml_vdotq_s32(
                        ggml_vdotq_s32(vzero, q4_1l, vld1q_s8(y[c][ib + 1].qs)),
                        q4_1h, vld1q_s8(y[c][ib + 1].qs + 16));
                sumf[c] +=
                    dx0 * GGML_CPU_FP16_TO_FP32(y[c][ib + 0].d) * vaddvq_s32(p0) +
                    dx1 * GGML_CPU_FP16_TO_FP32(y[c][ib + 1].d) * vaddvq_s32(p1);
            }
        }
        if (ib < nb) {
            const uint8x16_t q0 = vld1q_u8(x[ib].qs);
            const int8x16_t q4_l = ggml_vqtbl1q_s8(values, vandq_u8(q0, m4b));
            const int8x16_t q4_h = ggml_vqtbl1q_s8(values, vshrq_n_u8(q0, 4));
            const float dx = GGML_CPU_FP16_TO_FP32(x[ib].d);
            for (int c = 0; c < C; ++c) {
                const int32x4_t p = ggml_vdotq_s32(
                        ggml_vdotq_s32(vzero, q4_l, vld1q_s8(y[c][ib].qs)),
                        q4_h, vld1q_s8(y[c][ib].qs + 16));
                sumf[c] += (GGML_CPU_FP16_TO_FP32(y[c][ib].d) * dx) * vaddvq_s32(p);
            }
        }
        for (int c = 0; c < C; ++c) {
            out[c][r] = sumf[c];
        }
    }
}

static void ggml_vec_dot_iq4_nl_q8_0_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * const y[4], float * const * out) {
    ggml_vec_dot_iq4_nl_q8_0_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, y, out, 2);
}

static void ggml_vec_dot_iq4_nl_q8_0_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * const y[4], float * const * out) {
    ggml_vec_dot_iq4_nl_q8_0_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, y, out, 3);
}

static void ggml_vec_dot_iq4_nl_q8_0_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_0 * const y[4], float * const * out) {
    ggml_vec_dot_iq4_nl_q8_0_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, y, out, 4);
}
#undef GGML_ARM_IQ4NL_ALWAYS_INLINE
#endif // defined(__ARM_NEON)

void ggml_vec_dot_iq4_nl_q8_0_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK4_NL == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
    const int nb = n / QK4_NL;
    int r = 0;
#if defined(__ARM_NEON)
    const block_q8_0 * y[4] = { NULL, NULL, NULL, NULL };
    for (int c = 0; c < n_cols; ++c) {
        y[c] = (const block_q8_0 *)vy[c];
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (n_cols == 4 || n_cols == 3) {
        const block_q8_0 * y3 = (n_cols == 4) ? y[3] : y[2];
        const int store_c3 = (n_cols == 4);
        const int r4 = n_rows & ~3;
        if (r4 > 0) {
            ggml_vec_dot_iq4_nl_q8_0_rows_4x4_i8mm(nb, r4, (const uint8_t *)vx, bx, y[0], y[1], y[2], y3, out, store_c3);
            r = r4;
        }
        for (; r + 1 < n_rows; r += 2) {
            const block_iq4_nl * x0 = (const block_iq4_nl *)((const char *)vx + (size_t)(r + 0) * bx);
            const block_iq4_nl * x1 = (const block_iq4_nl *)((const char *)vx + (size_t)(r + 1) * bx);
            ggml_vec_dot_iq4_nl_q8_0_rows_2x4_i8mm(
                    nb, x0, x1, y[0], y[1], y[2], y3,
                    &out[0][r + 0], &out[1][r + 0], &out[2][r + 0], store_c3 ? &out[3][r + 0] : NULL,
                    &out[0][r + 1], &out[1][r + 1], &out[2][r + 1], store_c3 ? &out[3][r + 1] : NULL,
                    store_c3);
        }
    } else if (n_cols == 2) {
        const int r4 = n_rows & ~3;
        if (r4 > 0) {
            ggml_vec_dot_iq4_nl_q8_0_rows_4x2_i8mm(nb, r4, (const uint8_t *)vx, bx, y[0], y[1], out);
            r = r4;
        }
        for (; r + 1 < n_rows; r += 2) {
            const block_iq4_nl * x0 = (const block_iq4_nl *)((const char *)vx + (size_t)(r + 0) * bx);
            const block_iq4_nl * x1 = (const block_iq4_nl *)((const char *)vx + (size_t)(r + 1) * bx);
            ggml_vec_dot_iq4_nl_q8_0_rows_2x2_i8mm(
                    nb, x0, x1, y[0], y[1],
                    &out[0][r + 0], &out[1][r + 0],
                    &out[0][r + 1], &out[1][r + 1]);
        }
    }
#endif // defined(__ARM_FEATURE_MATMUL_INT8)
    if (n_cols >= 2) {
        if (r < n_rows) {
            if (n_cols == 2) {
                ggml_vec_dot_iq4_nl_q8_0_rows_1x2_neon(nb, r, n_rows, (const uint8_t *)vx, bx, y, out);
            } else if (n_cols == 3) {
                ggml_vec_dot_iq4_nl_q8_0_rows_1x3_neon(nb, r, n_rows, (const uint8_t *)vx, bx, y, out);
            } else {
                ggml_vec_dot_iq4_nl_q8_0_rows_1x4_neon(nb, r, n_rows, (const uint8_t *)vx, bx, y, out);
            }
        }
        return;
    }
#endif // defined(__ARM_NEON)
    UNUSED(nb);
    for (; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_iq4_nl_q8_0(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
}

#endif // defined(__aarch64__) || defined(_M_ARM64)

void ggml_vec_dot_iq4_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined __ARM_NEON
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    ggml_uint8x16x2_t q4bits;
    ggml_int8x16x4_t q4b;
    ggml_int8x16x4_t q8b;
    int32x4_t prod_1, prod_2;

    float sumf = 0;

    for (int ibl = 0; ibl < nb; ++ibl) {

        const int8_t  * q8 = y[ibl].qs;
        const uint8_t * q4 = x[ibl].qs;
        uint16_t h = x[ibl].scales_h;

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/64; ++ib) {

            q4bits = ggml_vld1q_u8_x2(q4); q4 += 32;
            q8b    = ggml_vld1q_s8_x4(q8); q8 += 64;

            q4b.val[0] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[0], m4b));
            q4b.val[1] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[0], 4));
            q4b.val[2] = ggml_vqtbl1q_s8(values, vandq_u8  (q4bits.val[1], m4b));
            q4b.val[3] = ggml_vqtbl1q_s8(values, vshrq_n_u8(q4bits.val[1], 4));

            prod_1 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[0], q8b.val[0]), q4b.val[1], q8b.val[1]);
            prod_2 = ggml_vdotq_s32(ggml_vdotq_s32(vdupq_n_s32(0), q4b.val[2], q8b.val[2]), q4b.val[3], q8b.val[3]);

            int ls1 = ((x[ibl].scales_l[ib] & 0xf) | ((h << 4) & 0x30)) - 32;
            int ls2 = ((x[ibl].scales_l[ib] >>  4) | ((h << 2) & 0x30)) - 32;
            h >>= 4;
            sumi1 += vaddvq_s32(prod_1) * ls1;
            sumi2 += vaddvq_s32(prod_2) * ls2;

        }

        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * (sumi1 + sumi2);
    }

    *s = sumf;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq4_xs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__GNUC__) || defined(__clang__)
#define GGML_ARM_IQ4XS_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define GGML_ARM_IQ4XS_NOINLINE __declspec(noinline)
#else
#define GGML_ARM_IQ4XS_NOINLINE
#endif

#if defined(__ARM_NEON)
#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void ggml_arm_iq4_xs_zip_32(
        int8x16_t w0_l, int8x16_t w0_h, int8x16_t w1_l, int8x16_t w1_h,
        int8x16_t * r0, int8x16_t * r1, int8x16_t * r2, int8x16_t * r3) {
    const int64x2_t x0l = vreinterpretq_s64_s8(w0_l);
    const int64x2_t x0h = vreinterpretq_s64_s8(w0_h);
    const int64x2_t x1l = vreinterpretq_s64_s8(w1_l);
    const int64x2_t x1h = vreinterpretq_s64_s8(w1_h);
    *r0 = vreinterpretq_s8_s64(vzip1q_s64(x0l, x1l));
    *r1 = vreinterpretq_s8_s64(vzip2q_s64(x0l, x1l));
    *r2 = vreinterpretq_s8_s64(vzip1q_s64(x0h, x1h));
    *r3 = vreinterpretq_s8_s64(vzip2q_s64(x0h, x1h));
}

static GGML_ARM_IQ4XS_NOINLINE void ggml_arm_iq4_xs_rows_2x4_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int store_c3) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const block_q8_K * y0 = (const block_q8_K *)vy[0];
    const block_q8_K * y1 = (const block_q8_K *)vy[1];
    const block_q8_K * y2 = (const block_q8_K *)vy[2];
    const block_q8_K * y3 = (const block_q8_K *)(store_c3 ? vy[3] : vy[2]);
    float * o0 = out[0];
    float * o1 = out[1];
    float * o2 = out[2];
    float * o3 = store_c3 ? out[3] : NULL;

    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq4_xs * GGML_RESTRICT x0 = (const block_iq4_xs *)(base + (size_t)(r + 0) * bx);
        const block_iq4_xs * GGML_RESTRICT x1 = (const block_iq4_xs *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sum01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * GGML_RESTRICT q4_0 = x0[ibl].qs;
            const uint8_t * GGML_RESTRICT q4_1 = x1[ibl].qs;
            uint16_t h0 = x0[ibl].scales_h;
            uint16_t h1 = x1[ibl].scales_h;
            int32x4_t acc00 = vdupq_n_s32(0);
            int32x4_t acc01 = vdupq_n_s32(0);

            for (int ib = 0; ib < QK_K / 64; ++ib) {
                const uint8x16_t raw0_0 = vld1q_u8(q4_0 + 32 * ib);
                const uint8x16_t raw0_1 = vld1q_u8(q4_0 + 32 * ib + 16);
                const uint8x16_t raw1_0 = vld1q_u8(q4_1 + 32 * ib);
                const uint8x16_t raw1_1 = vld1q_u8(q4_1 + 32 * ib + 16);
                const int ls1_0 = ((x0[ibl].scales_l[ib] & 0xf) | ((h0 << 4) & 0x30)) - 32;
                const int ls2_0 = ((x0[ibl].scales_l[ib] >>  4) | ((h0 << 2) & 0x30)) - 32;
                const int ls1_1 = ((x1[ibl].scales_l[ib] & 0xf) | ((h1 << 4) & 0x30)) - 32;
                const int ls2_1 = ((x1[ibl].scales_l[ib] >>  4) | ((h1 << 2) & 0x30)) - 32;
                h0 >>= 4;
                h1 >>= 4;

                const int off0 = 64 * ib;
                const int off1 = 64 * ib + 32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                // First 32 elements (raw*_0 low then high)
                ggml_arm_iq4_xs_zip_32(
                        ggml_vqtbl1q_s8(values, vandq_u8(raw0_0, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw0_0, 4)),
                        ggml_vqtbl1q_s8(values, vandq_u8(raw1_0, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw1_0, 4)),
                        &a0, &a1, &a2, &a3);
                const int32x4_t sc1 = vcombine_s32(vdup_n_s32(ls1_0), vdup_n_s32(ls1_1));

                ggml_arm_iq4_xs_zip_32(
                        vld1q_s8(y0[ibl].qs + off0), vld1q_s8(y0[ibl].qs + off0 + 16),
                        vld1q_s8(y1[ibl].qs + off0), vld1q_s8(y1[ibl].qs + off0 + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc1);

                ggml_arm_iq4_xs_zip_32(
                        vld1q_s8(y2[ibl].qs + off0), vld1q_s8(y2[ibl].qs + off0 + 16),
                        vld1q_s8(y3[ibl].qs + off0), vld1q_s8(y3[ibl].qs + off0 + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                p1 = vmmlaq_s32(p1, a2, b2);
                p1 = vmmlaq_s32(p1, a3, b3);
                acc01 = vmlaq_s32(acc01, p1, sc1);

                // Second 32 elements (raw*_1 low then high)
                ggml_arm_iq4_xs_zip_32(
                        ggml_vqtbl1q_s8(values, vandq_u8(raw0_1, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw0_1, 4)),
                        ggml_vqtbl1q_s8(values, vandq_u8(raw1_1, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw1_1, 4)),
                        &a0, &a1, &a2, &a3);
                const int32x4_t sc2 = vcombine_s32(vdup_n_s32(ls2_0), vdup_n_s32(ls2_1));

                ggml_arm_iq4_xs_zip_32(
                        vld1q_s8(y0[ibl].qs + off1), vld1q_s8(y0[ibl].qs + off1 + 16),
                        vld1q_s8(y1[ibl].qs + off1), vld1q_s8(y1[ibl].qs + off1 + 16),
                        &b0, &b1, &b2, &b3);
                p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, sc2);

                ggml_arm_iq4_xs_zip_32(
                        vld1q_s8(y2[ibl].qs + off1), vld1q_s8(y2[ibl].qs + off1 + 16),
                        vld1q_s8(y3[ibl].qs + off1), vld1q_s8(y3[ibl].qs + off1 + 16),
                        &b0, &b1, &b2, &b3);
                p1 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p1 = vmmlaq_s32(p1, a1, b1);
                p1 = vmmlaq_s32(p1, a2, b2);
                p1 = vmmlaq_s32(p1, a3, b3);
                acc01 = vmlaq_s32(acc01, p1, sc2);
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[ibl].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[ibl].d);
            int32_t a00[4], a01[4];
            vst1q_s32(a00, acc00);
            vst1q_s32(a01, acc01);
            sum00[0] += xd0 * y0[ibl].d * a00[0];
            sum00[1] += xd0 * y1[ibl].d * a00[1];
            sum00[2] += xd1 * y0[ibl].d * a00[2];
            sum00[3] += xd1 * y1[ibl].d * a00[3];
            sum01[0] += xd0 * y2[ibl].d * a01[0];
            sum01[1] += xd0 * y3[ibl].d * a01[1];
            sum01[2] += xd1 * y2[ibl].d * a01[2];
            sum01[3] += xd1 * y3[ibl].d * a01[3];
        }

        o0[r + 0] = sum00[0];
        o1[r + 0] = sum00[1];
        o0[r + 1] = sum00[2];
        o1[r + 1] = sum00[3];
        o2[r + 0] = sum01[0];
        o2[r + 1] = sum01[2];
        if (store_c3) {
            o3[r + 0] = sum01[1];
            o3[r + 1] = sum01[3];
        }
    }
}

static GGML_ARM_IQ4XS_NOINLINE void ggml_arm_iq4_xs_rows_2x2_i8mm(
        int nb, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const block_q8_K * y0, const block_q8_K * y1,
        float * o0, float * o1) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    for (int r = 0; r + 1 < n_rows; r += 2) {
        const block_iq4_xs * GGML_RESTRICT x0 = (const block_iq4_xs *)(base + (size_t)(r + 0) * bx);
        const block_iq4_xs * GGML_RESTRICT x1 = (const block_iq4_xs *)(base + (size_t)(r + 1) * bx);
        float sum00[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * GGML_RESTRICT q4_0 = x0[ibl].qs;
            const uint8_t * GGML_RESTRICT q4_1 = x1[ibl].qs;
            uint16_t h0 = x0[ibl].scales_h;
            uint16_t h1 = x1[ibl].scales_h;
            int32x4_t acc00 = vdupq_n_s32(0);

            for (int ib = 0; ib < QK_K / 64; ++ib) {
                const uint8x16_t raw0_0 = vld1q_u8(q4_0 + 32 * ib);
                const uint8x16_t raw0_1 = vld1q_u8(q4_0 + 32 * ib + 16);
                const uint8x16_t raw1_0 = vld1q_u8(q4_1 + 32 * ib);
                const uint8x16_t raw1_1 = vld1q_u8(q4_1 + 32 * ib + 16);
                const int ls1_0 = ((x0[ibl].scales_l[ib] & 0xf) | ((h0 << 4) & 0x30)) - 32;
                const int ls2_0 = ((x0[ibl].scales_l[ib] >>  4) | ((h0 << 2) & 0x30)) - 32;
                const int ls1_1 = ((x1[ibl].scales_l[ib] & 0xf) | ((h1 << 4) & 0x30)) - 32;
                const int ls2_1 = ((x1[ibl].scales_l[ib] >>  4) | ((h1 << 2) & 0x30)) - 32;
                h0 >>= 4;
                h1 >>= 4;

                const int off0 = 64 * ib;
                const int off1 = 64 * ib + 32;
                int8x16_t a0, a1, a2, a3, b0, b1, b2, b3;

                ggml_arm_iq4_xs_zip_32(
                        ggml_vqtbl1q_s8(values, vandq_u8(raw0_0, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw0_0, 4)),
                        ggml_vqtbl1q_s8(values, vandq_u8(raw1_0, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw1_0, 4)),
                        &a0, &a1, &a2, &a3);
                ggml_arm_iq4_xs_zip_32(
                        vld1q_s8(y0[ibl].qs + off0), vld1q_s8(y0[ibl].qs + off0 + 16),
                        vld1q_s8(y1[ibl].qs + off0), vld1q_s8(y1[ibl].qs + off0 + 16),
                        &b0, &b1, &b2, &b3);
                int32x4_t p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, vcombine_s32(vdup_n_s32(ls1_0), vdup_n_s32(ls1_1)));

                ggml_arm_iq4_xs_zip_32(
                        ggml_vqtbl1q_s8(values, vandq_u8(raw0_1, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw0_1, 4)),
                        ggml_vqtbl1q_s8(values, vandq_u8(raw1_1, m4b)),
                        ggml_vqtbl1q_s8(values, vshrq_n_u8(raw1_1, 4)),
                        &a0, &a1, &a2, &a3);
                ggml_arm_iq4_xs_zip_32(
                        vld1q_s8(y0[ibl].qs + off1), vld1q_s8(y0[ibl].qs + off1 + 16),
                        vld1q_s8(y1[ibl].qs + off1), vld1q_s8(y1[ibl].qs + off1 + 16),
                        &b0, &b1, &b2, &b3);
                p0 = vmmlaq_s32(vdupq_n_s32(0), a0, b0);
                p0 = vmmlaq_s32(p0, a1, b1);
                p0 = vmmlaq_s32(p0, a2, b2);
                p0 = vmmlaq_s32(p0, a3, b3);
                acc00 = vmlaq_s32(acc00, p0, vcombine_s32(vdup_n_s32(ls2_0), vdup_n_s32(ls2_1)));
            }

            const float xd0 = GGML_CPU_FP16_TO_FP32(x0[ibl].d);
            const float xd1 = GGML_CPU_FP16_TO_FP32(x1[ibl].d);
            int32_t a00[4];
            vst1q_s32(a00, acc00);
            sum00[0] += xd0 * y0[ibl].d * a00[0];
            sum00[1] += xd0 * y1[ibl].d * a00[1];
            sum00[2] += xd1 * y0[ibl].d * a00[2];
            sum00[3] += xd1 * y1[ibl].d * a00[3];
        }

        o0[r + 0] = sum00[0];
        o1[r + 0] = sum00[1];
        o0[r + 1] = sum00[2];
        o1[r + 1] = sum00[3];
    }
}
#endif // __ARM_FEATURE_MATMUL_INT8

#if defined(_MSC_VER)
#define GGML_ARM_IQ4XS_ALWAYS_INLINE static __forceinline
#else
#define GGML_ARM_IQ4XS_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

GGML_ARM_IQ4XS_ALWAYS_INLINE void ggml_arm_iq4_xs_rows_1x_neon_impl(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out, int C) {
    const int8x16_t values = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const int32x4_t vzero = vdupq_n_s32(0);
    const block_q8_K * y[4];
    for (int c = 0; c < C; ++c) {
        y[c] = (const block_q8_K *)vy[c];
    }

    for (int r = r_start; r < n_rows; ++r) {
        const block_iq4_xs * GGML_RESTRICT x = (const block_iq4_xs *)(base + (size_t)r * bx);
        float sumv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int ibl = 0; ibl < nb; ++ibl) {
            const uint8_t * GGML_RESTRICT q4 = x[ibl].qs;
            uint16_t h = x[ibl].scales_h;
            int32x4_t acc[4];
            for (int c = 0; c < C; ++c) {
                acc[c] = vzero;
            }

            for (int ib = 0; ib < QK_K / 64; ++ib) {
                const uint8x16_t raw0 = vld1q_u8(q4 + 32 * ib);
                const uint8x16_t raw1 = vld1q_u8(q4 + 32 * ib + 16);
                const int ls1 = ((x[ibl].scales_l[ib] & 0xf) | ((h << 4) & 0x30)) - 32;
                const int ls2 = ((x[ibl].scales_l[ib] >>  4) | ((h << 2) & 0x30)) - 32;
                h >>= 4;

                const int off0 = 64 * ib;
                const int off1 = 64 * ib + 32;

                const int8x16_t w0 = ggml_vqtbl1q_s8(values, vandq_u8(raw0, m4b));
                const int8x16_t w1 = ggml_vqtbl1q_s8(values, vshrq_n_u8(raw0, 4));
                const int8x16_t w2 = ggml_vqtbl1q_s8(values, vandq_u8(raw1, m4b));
                const int8x16_t w3 = ggml_vqtbl1q_s8(values, vshrq_n_u8(raw1, 4));

                for (int c = 0; c < C; ++c) {
                    const int8_t * qy0 = y[c][ibl].qs + off0;
                    const int8_t * qy1 = y[c][ibl].qs + off1;
                    const int32x4_t p0 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w0, vld1q_s8(qy0)), w1, vld1q_s8(qy0 + 16));
                    const int32x4_t p1 = ggml_vdotq_s32(ggml_vdotq_s32(vzero, w2, vld1q_s8(qy1)), w3, vld1q_s8(qy1 + 16));
                    acc[c] = vmlaq_n_s32(acc[c], p0, ls1);
                    acc[c] = vmlaq_n_s32(acc[c], p1, ls2);
                }
            }

            const float xd = GGML_CPU_FP16_TO_FP32(x[ibl].d);
            for (int c = 0; c < C; ++c) {
                sumv[c] += xd * y[c][ibl].d * vaddvq_s32(acc[c]);
            }
        }

        for (int c = 0; c < C; ++c) {
            out[c][r] = sumv[c];
        }
    }
}

static GGML_ARM_IQ4XS_NOINLINE void ggml_arm_iq4_xs_rows_1x2_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq4_xs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 2);
}

static GGML_ARM_IQ4XS_NOINLINE void ggml_arm_iq4_xs_rows_1x3_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq4_xs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 3);
}

static GGML_ARM_IQ4XS_NOINLINE void ggml_arm_iq4_xs_rows_1x4_neon(
        int nb, int r_start, int n_rows, const uint8_t * GGML_RESTRICT base, size_t bx,
        const void * const * vy, float * const * out) {
    ggml_arm_iq4_xs_rows_1x_neon_impl(nb, r_start, n_rows, base, bx, vy, out, 4);
}
#undef GGML_ARM_IQ4XS_ALWAYS_INLINE
#endif // __ARM_NEON

void ggml_vec_dot_iq4_xs_q8_K_rows(int n, int n_rows, const void * GGML_RESTRICT vx, size_t bx,
        const void * const * vy, float * const * out, int n_cols) {
    assert(n % QK_K == 0 && n_cols >= 1 && n_cols <= 4);
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
#if defined(__ARM_NEON)
    const int nb = n / QK_K;
    const uint8_t * base = (const uint8_t *)vx;
    if (n_cols == 1) {
        for (int r = 0; r < n_rows; ++r) {
            ggml_vec_dot_iq4_xs_q8_K(n, &out[0][r], 0, base + (size_t)r * bx, 0, vy[0], 0, 1);
        }
        return;
    }
    int r = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const int r2 = n_rows & ~1;
    if (n_cols >= 3) {
        if (r2 > 0) {
            ggml_arm_iq4_xs_rows_2x4_i8mm(nb, r2, base, bx, vy, out, n_cols == 4);
        }
        r = r2;
    } else if (n_cols == 2) {
        if (r2 > 0) {
            ggml_arm_iq4_xs_rows_2x2_i8mm(nb, r2, base, bx,
                    (const block_q8_K *)vy[0], (const block_q8_K *)vy[1], out[0], out[1]);
        }
        r = r2;
    }
#endif // __ARM_FEATURE_MATMUL_INT8
    if (r < n_rows) {
        if (n_cols == 2) {
            ggml_arm_iq4_xs_rows_1x2_neon(nb, r, n_rows, base, bx, vy, out);
        } else if (n_cols == 3) {
            ggml_arm_iq4_xs_rows_1x3_neon(nb, r, n_rows, base, bx, vy, out);
        } else {
            ggml_arm_iq4_xs_rows_1x4_neon(nb, r, n_rows, base, bx, vy, out);
        }
    }
#else
    for (int r = 0; r < n_rows; ++r) {
        const void * xr = (const char *)vx + (size_t)r * bx;
        for (int c = 0; c < n_cols; ++c) {
            ggml_vec_dot_iq4_xs_q8_K(n, &out[c][r], 0, xr, 0, vy[c], 0, 1);
        }
    }
#endif
}
#endif // defined(__aarch64__) || defined(_M_ARM64)
