#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "types.glsl"

#if defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S) || defined(DATA_A_IQ4_NL)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib].d);
}
#endif

#if defined(DATA_A_IQ4_XS)
FLOAT_TYPE get_dm(uint ib) {
    const uint ib_k = ib / 8;
    const uint ib32 = ib % 8;
    const uint sl = (data_a_packed32[ib_k].scales_l >> (4 * ib32)) & 0xF;
    const uint sh = (data_a_packed32[ib_k].scales_h >> (2 * ib32)) & 3;
    return FLOAT_TYPE(float(data_a_packed32[ib_k].d) * float(int(sl | (sh << 4)) - 32));
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
FLOAT_TYPEV2 get_dm(uint ib) {
    return FLOAT_TYPEV2(data_a_packed32[ib].dm);
}
#endif

#if defined(DATA_A_MXFP4)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(e8m0_to_fp32(data_a[ib].e));
}
#endif

#if defined(DATA_A_Q2_K)
FLOAT_TYPEV2 get_dm(uint ib) {
    const uint ib_k = ib / 8;
    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm);
}
#endif

// Each iqs value maps to a 32-bit integer
#if defined(DATA_A_Q4_0)
// 2-byte loads for Q4_0 blocks (18 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (8 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q4_1)
// 4-byte loads for Q4_1 blocks (20 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t vui = data_a_packed32[ib].qs[iqs];
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q5_0)
// 2-byte loads for Q5_0 blocks (22 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t((uint32_t(data_a_packed16[ib].qh[1]) << 16 | data_a_packed16[ib].qh[0]) >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (16 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q5_1)
// 4-byte loads for Q5_1 blocks (24 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t(data_a_packed32[ib].qh >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q8_0)
// 2-byte loads for Q8_0 blocks (34 bytes)
int32_t repack(uint ib, uint iqs) {
    return pack32(i16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                          data_a_packed16[ib].qs[iqs * 2 + 1]));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * da * dsb.x);
}
#endif

#if defined(DATA_A_MXFP4)
// 1-byte loads for mxfp4 blocks (17 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t qs = pack32(u8vec4(data_a[ib].qs[iqs * 4    ],
                                      data_a[ib].qs[iqs * 4 + 1],
                                      data_a[ib].qs[iqs * 4 + 2],
                                      data_a[ib].qs[iqs * 4 + 3]));

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);

    return i32vec2(pack32(i8vec4(kvalues_mxfp4[i_a0.x], kvalues_mxfp4[i_a0.y], kvalues_mxfp4[i_a0.z], kvalues_mxfp4[i_a0.w])),
                   pack32(i8vec4(kvalues_mxfp4[i_a1.x], kvalues_mxfp4[i_a1.y], kvalues_mxfp4[i_a1.z], kvalues_mxfp4[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum) * 0.5);
}
#endif

#if defined(DATA_A_IQ4_NL)
// 2-byte loads for IQ4_NL blocks (18 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t qs = pack32(u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                       data_a_packed16[ib].qs[iqs * 2 + 1]));

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);

    return i32vec2(pack32(i8vec4(kvalues_iq4nl[i_a0.x], kvalues_iq4nl[i_a0.y], kvalues_iq4nl[i_a0.z], kvalues_iq4nl[i_a0.w])),
                   pack32(i8vec4(kvalues_iq4nl[i_a1.x], kvalues_iq4nl[i_a1.y], kvalues_iq4nl[i_a1.z], kvalues_iq4nl[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum));
}
#endif

#if defined(DATA_A_IQ4_XS)
// 4-byte loads for IQ4_XS blocks (136 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint ib32 = ib % 8;
    const uint32_t qs = data_a_packed32[ib_k].qs[4 * ib32 + iqs];

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);

    return i32vec2(pack32(i8vec4(kvalues_iq4nl[i_a0.x], kvalues_iq4nl[i_a0.y], kvalues_iq4nl[i_a0.z], kvalues_iq4nl[i_a0.w])),
                   pack32(i8vec4(kvalues_iq4nl[i_a1.x], kvalues_iq4nl[i_a1.y], kvalues_iq4nl[i_a1.z], kvalues_iq4nl[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum));
}
#endif

#if defined(DATA_A_QUANT_LEGACY) || defined(DATA_A_MXFP4) || defined(DATA_A_IQ4_NL) || defined(DATA_A_IQ4_XS)
void mmvq_dot_product_cols(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint n, const uint ib_a, const uint iqs, const uint col) {
#if QUANT_R == 2 || defined(DATA_A_IQ4_XS)
    const i32vec2 data_a_qs = repack(ib_a, iqs);
#else
    const i32vec2 data_a_qs = i32vec2(repack(ib_a, iqs * 2), repack(ib_a, iqs * 2 + 1));
#endif
#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
    const FLOAT_TYPEV2 dm = get_dm(ib_a);
#else
    const FLOAT_TYPE dm = get_dm(ib_a);
#endif

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t b_qs[2];
        vec2 b_ds;
        if (NUM_COLS == 1) {
            b_qs = cache_b_qs;
            b_ds = cache_b_ds;
        } else {
            load_b_col(col, iqs, j, b_qs, b_ds);
        }

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(data_a_qs.x, b_qs[0]);
        q_sum += dotPacked4x8EXT(data_a_qs.y, b_qs[1]);

        // 2 quants per call => divide sums by 8/2 = 4
        temp[j][n] += mul_q8_1(q_sum, dm, b_ds, 4);
    }
}
#endif

#if defined(DATA_A_Q2_K)
// 4-byte loads for Q2_K blocks (84 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;

    return i32vec4((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x03030303);
}

uint8_t get_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    return data_a[ib_k].scales[iqs_k / 4];
}

void mmvq_dot_product_cols(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint n, const uint ib_a, const uint iqs, const uint col) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const uint8_t scale = get_scale(ib_a, iqs * 4);
    const vec2 dm = vec2(get_dm(ib_a));
    const float dm_d = dm.x * float(scale & 0xF);
    const int32_t scale_m = int32_t(scale >> 4) * 0x01010101; // Duplicate 8-bit value across 32-bits.

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t b_qs[4];
        vec2 b_ds;
        if (NUM_COLS == 1) {
            b_qs = cache_b_qs;
            b_ds = cache_b_ds;
        } else {
            load_b_col(col, iqs, j, b_qs, b_ds);
        }

        int32_t sum_d = 0;
        int32_t sum_m = 0;
        sum_d += dotPacked4x8EXT(qs_a.x, b_qs[0]);
        sum_m += dotPacked4x8EXT(scale_m, b_qs[0]);
        sum_d += dotPacked4x8EXT(qs_a.y, b_qs[1]);
        sum_m += dotPacked4x8EXT(scale_m, b_qs[1]);
        sum_d += dotPacked4x8EXT(qs_a.z, b_qs[2]);
        sum_m += dotPacked4x8EXT(scale_m, b_qs[2]);
        sum_d += dotPacked4x8EXT(qs_a.w, b_qs[3]);
        sum_m += dotPacked4x8EXT(scale_m, b_qs[3]);

        temp[j][n] = fma(FLOAT_TYPE(b_ds.x), fma(dm_d, float(sum_d), -dm.y * float(sum_m)), temp[j][n]);
    }
}
#endif

#if defined(DATA_A_Q3_K)
// 2-byte loads for Q3_K blocks (110 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;
    const uint hm_shift = iqs_k / 8;

    // bitwise OR to add 4 if hmask is set, subtract later
    const i8vec2 vals00 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2    ] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2    ] >> hm_shift) & uint16_t(0x0101)) << 2));
    const i8vec2 vals01 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2 + 1] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2 + 1] >> hm_shift) & uint16_t(0x0101)) << 2));
    const i8vec2 vals10 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2 + 2] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2 + 2] >> hm_shift) & uint16_t(0x0101)) << 2));
    const i8vec2 vals11 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2 + 3] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2 + 3] >> hm_shift) & uint16_t(0x0101)) << 2));
    const i8vec2 vals20 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2 + 4] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2 + 4] >> hm_shift) & uint16_t(0x0101)) << 2));
    const i8vec2 vals21 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2 + 5] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2 + 5] >> hm_shift) & uint16_t(0x0101)) << 2));
    const i8vec2 vals30 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2 + 6] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2 + 6] >> hm_shift) & uint16_t(0x0101)) << 2));
    const i8vec2 vals31 = unpack8(int16_t((data_a_packed16[ib_k].qs[qs_idx  * 2 + 7] >> qs_shift) & uint16_t(0x0303))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].hmask[iqs * 2 + 7] >> hm_shift) & uint16_t(0x0101)) << 2));

    return i32vec4(pack32(i8vec4(vals00.x, vals00.y, vals01.x, vals01.y) - int8_t(4)),
                   pack32(i8vec4(vals10.x, vals10.y, vals11.x, vals11.y) - int8_t(4)),
                   pack32(i8vec4(vals20.x, vals20.y, vals21.x, vals21.y) - int8_t(4)),
                   pack32(i8vec4(vals30.x, vals30.y, vals31.x, vals31.y) - int8_t(4)));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 4;

    const int8_t scale = int8_t(((data_a[ib_k].scales[is % 8      ] >> (4 * (is / 8))) & 0x0F0F) |
                               (((data_a[ib_k].scales[8 + (is % 4)] >> (2 * (is / 4))) & 0x0303) << 4));
    return float(data_a[ib_k].d) * float(scale - 32);
}

void mmvq_dot_product_cols(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint n, const uint ib_a, const uint iqs, const uint col) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const float d_scale = get_d_scale(ib_a, iqs * 4);

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t b_qs[4];
        vec2 b_ds;
        if (NUM_COLS == 1) {
            b_qs = cache_b_qs;
            b_ds = cache_b_ds;
        } else {
            load_b_col(col, iqs, j, b_qs, b_ds);
        }

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a.x, b_qs[0]);
        q_sum += dotPacked4x8EXT(qs_a.y, b_qs[1]);
        q_sum += dotPacked4x8EXT(qs_a.z, b_qs[2]);
        q_sum += dotPacked4x8EXT(qs_a.w, b_qs[3]);

        temp[j][n] = fma(FLOAT_TYPE(b_ds.x) * d_scale, FLOAT_TYPE(q_sum), temp[j][n]);
    }
}
#endif

#if defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// 4-byte loads for Q4_K blocks (144 bytes) and Q5_K blocks (176 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 16) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 16) / 8) * 4;

#if defined(DATA_A_Q4_K)
    const uint32_t vals0 = (data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals1 = (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals2 = (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F;
    const uint32_t vals3 = (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F;

    return i32vec4(vals0, vals1, vals2, vals3);
#else // defined(DATA_A_Q5_K)
    const uint qh_idx = iqs;
    const uint qh_shift = iqs_k / 8;

    return i32vec4(((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx    ] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 1] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 2] >> qh_shift) & 0x01010101) << 4),
                   ((data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x0F0F0F0F) |
                  (((data_a_packed32[ib_k].qh[qh_idx + 3] >> qh_shift) & 0x01010101) << 4));
#endif
}

vec2 get_dm_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 8;
    u8vec2 scale_dm;
    if (is < 4) {
        scale_dm = u8vec2(data_a[ib_k].scales[is] & 0x3F, data_a[ib_k].scales[is + 4] & 0x3F);
    } else {
        scale_dm = u8vec2((data_a[ib_k].scales[is+4] & 0xF) | ((data_a[ib_k].scales[is-4] & 0xC0) >> 2),
                          (data_a[ib_k].scales[is+4] >>  4) | ((data_a[ib_k].scales[is  ] & 0xC0) >> 2));
    }

    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm) * FLOAT_TYPEV2(scale_dm);
}

void mmvq_dot_product_cols(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint n, const uint ib_a, const uint iqs, const uint col) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const vec2 dm_scale = get_dm_scale(ib_a, iqs * 4);

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t b_qs[4];
        vec2 b_ds;
        if (NUM_COLS == 1) {
            b_qs = cache_b_qs;
            b_ds = cache_b_ds;
        } else {
            load_b_col(col, iqs, j, b_qs, b_ds);
        }

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a.x, b_qs[0]);
        q_sum += dotPacked4x8EXT(qs_a.y, b_qs[1]);
        q_sum += dotPacked4x8EXT(qs_a.z, b_qs[2]);
        q_sum += dotPacked4x8EXT(qs_a.w, b_qs[3]);

        temp[j][n] += FLOAT_TYPE(float(b_ds.x) * float(dm_scale.x) * float(q_sum) - float(dm_scale.y) * float(b_ds.y * 0.5f));
    }
}
#endif

#if defined(DATA_A_Q6_K)
// 2-byte loads for Q6_K blocks (210 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint ql_idx = (iqs_k / 32) * 16 + iqs_k % 16;
    const uint ql_shift = ((iqs_k % 32) / 16) * 4;

    const uint qh_idx = (iqs_k / 32) * 8 + iqs;
    const uint qh_shift = ((iqs_k % 32) / 8) * 2;

    const i8vec2 vals00 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2    ] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2    ] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);
    const i8vec2 vals01 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2 + 1] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2 + 1] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);
    const i8vec2 vals10 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2 + 2] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2 + 2] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);
    const i8vec2 vals11 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2 + 3] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2 + 3] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);
    const i8vec2 vals20 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2 + 4] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2 + 4] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);
    const i8vec2 vals21 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2 + 5] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2 + 5] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);
    const i8vec2 vals30 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2 + 6] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2 + 6] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);
    const i8vec2 vals31 = (unpack8(int16_t((data_a_packed16[ib_k].ql[ql_idx * 2 + 7] >> ql_shift) & uint16_t(0x0F0F))) |
                          unpack8(int16_t(((data_a_packed16[ib_k].qh[qh_idx * 2 + 7] >> qh_shift) & uint16_t(0x0303)) << 4))) - int8_t(32);

    return i32vec4(pack32(i8vec4(vals00.x, vals00.y, vals01.x, vals01.y)),
                   pack32(i8vec4(vals10.x, vals10.y, vals11.x, vals11.y)),
                   pack32(i8vec4(vals20.x, vals20.y, vals21.x, vals21.y)),
                   pack32(i8vec4(vals30.x, vals30.y, vals31.x, vals31.y)));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    return float(data_a[ib_k].d) * float(data_a[ib_k].scales[iqs_k / 4]);
}

void mmvq_dot_product_cols(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint n, const uint ib_a, const uint iqs, const uint col) {
    const i32vec4 qs_a = repack4(ib_a, iqs * 4);
    const float d_scale = get_d_scale(ib_a, iqs * 4);

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t b_qs[4];
        vec2 b_ds;
        if (NUM_COLS == 1) {
            b_qs = cache_b_qs;
            b_ds = cache_b_ds;
        } else {
            load_b_col(col, iqs, j, b_qs, b_ds);
        }

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a.x, b_qs[0]);
        q_sum += dotPacked4x8EXT(qs_a.y, b_qs[1]);
        q_sum += dotPacked4x8EXT(qs_a.z, b_qs[2]);
        q_sum += dotPacked4x8EXT(qs_a.w, b_qs[3]);

        temp[j][n] = fma(FLOAT_TYPE(b_ds.x) * d_scale, FLOAT_TYPE(q_sum), temp[j][n]);
    }
}
#endif

#if defined(DATA_A_IQ1_S)
void mmvq_dot_product_cols(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint n, const uint ib_a, const uint iqs, const uint col) {
    const uint ib_k = ib_a / 8;
    const uint ib32 = ib_a % 8;

    const uint qh = data_a[ib_k].qh[ib32];

    const uint qs16_0 = data_a_packed16[ib_k].qs[2 * ib32 + 0];
    const uint qs16_1 = data_a_packed16[ib_k].qs[2 * ib32 + 1];

    const uint qs0 = qs16_0 & 0xFF;
    const uint qs1 = qs16_0 >> 8;
    const uint qs2 = qs16_1 & 0xFF;
    const uint qs3 = qs16_1 >> 8;

    const uint hi0 = bitfieldExtract(qh, 0, 3);
    const uint hi1 = bitfieldExtract(qh, 3, 3);
    const uint hi2 = bitfieldExtract(qh, 6, 3);
    const uint hi3 = bitfieldExtract(qh, 9, 3);

    const int32_t grid0 = int32_t(iq1s_grid_gpu[qs0 | (hi0 << 8)]);
    const int32_t grid1 = int32_t(iq1s_grid_gpu[qs1 | (hi1 << 8)]);
    const int32_t grid2 = int32_t(iq1s_grid_gpu[qs2 | (hi2 << 8)]);
    const int32_t grid3 = int32_t(iq1s_grid_gpu[qs3 | (hi3 << 8)]);

    const i32vec4 qs_a0 = i32vec4((grid0 >> 0) & 0x0F0F0F0F,
                                  (grid0 >> 4) & 0x0F0F0F0F,
                                  (grid1 >> 0) & 0x0F0F0F0F,
                                  (grid1 >> 4) & 0x0F0F0F0F);
    const i32vec4 qs_a1 = i32vec4((grid2 >> 0) & 0x0F0F0F0F,
                                  (grid2 >> 4) & 0x0F0F0F0F,
                                  (grid3 >> 0) & 0x0F0F0F0F,
                                  (grid3 >> 4) & 0x0F0F0F0F);

    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;
    const float dl = float(data_a[ib_k].d) * float(2 * bitfieldExtract(qh, 12, 3) + 1);
    // the -1 cancels out the bias in iq1s_grid_gpu
    const vec2 dm = vec2(dl, dl * (delta - 1.0f));

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        int32_t b_qs[8];
        vec2 b_ds;
        if (NUM_COLS == 1) {
            b_qs = cache_b_qs;
            b_ds = cache_b_ds;
        } else {
            load_b_col(col, iqs, j, b_qs, b_ds);
        }

        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT(qs_a0.x, b_qs[0]);
        q_sum += dotPacked4x8EXT(qs_a0.y, b_qs[1]);
        q_sum += dotPacked4x8EXT(qs_a0.z, b_qs[2]);
        q_sum += dotPacked4x8EXT(qs_a0.w, b_qs[3]);
        q_sum += dotPacked4x8EXT(qs_a1.x, b_qs[4]);
        q_sum += dotPacked4x8EXT(qs_a1.y, b_qs[5]);
        q_sum += dotPacked4x8EXT(qs_a1.z, b_qs[6]);
        q_sum += dotPacked4x8EXT(qs_a1.w, b_qs[7]);

        temp[j][n] += FLOAT_TYPE(float(b_ds.x) * float(dm.x) * float(q_sum) + float(dm.y) * float(b_ds.y));
    }
}
#endif

#if defined(DATA_A_IQ1_M)
void mmvq_dot_product_cols(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const uint n, const uint ib_a, const uint iqs, const uint col) {
    const uint ib_k = ib_a / 8;
    const uint ib32 = ib_a % 8;
    const uint ib64 = ib32 / 2;

    const uint16_t[4] scales = data_a[ib_k].scales;
    const uint qs32 = data_a_packed32[ib_k].qs[ib32];
    const uint qh16 = data_a_packed16[ib_k].qh[ib32];
    const uint sc = uint(scales[ib64]);

    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);

    if (NUM_COLS == 1) {
        const float dl0 = d * float(2 * bitfieldExtract(sc, 3 * int((2 * ib32    ) & 3), 3) + 1);
        const float dl1 = d * float(2 * bitfieldExtract(sc, 3 * int((2 * ib32 + 1) & 3), 3) + 1);

        float sum = 0.0f;
        [[unroll]] for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? dl0 : dl1;
            const uint qh = qh16 >> (4 * l);
            const uint qs = (qs32 >> (8 * l)) & 0xFF;
            const int32_t grid = int32_t(iq1s_grid_gpu[qs | ((qh & 7) << 8)]);
            // the -1 cancels out the bias in iq1s_grid_gpu
            const float delta_m1 = ((qh & 8) != 0) ? (-IQ1M_DELTA - 1.0f) : (IQ1M_DELTA - 1.0f);

            int32_t q_sum = dotPacked4x8EXT((grid >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0])
                          + dotPacked4x8EXT((grid >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);
            int32_t y_sum = dotPacked4x8EXT(int32_t(0x01010101), cache_b_qs[2 * l + 0])
                          + dotPacked4x8EXT(int32_t(0x01010101), cache_b_qs[2 * l + 1]);
            sum = fma(dl, fma(float(y_sum), delta_m1, float(q_sum)), sum);
        }
        temp[0][n] = fma(sum, float(cache_b_ds.x), temp[0][n]);
    } else {
        // For multiple columns, map each biased ternary grid value g in {0, 1, 2} to int8
        // (8 * (g - 1) +/- 1) in {-9, -7, -1, +1, +7, +9} once per row and reuse across
        // all NUM_COLS columns, eliminating per-column y_sum dot products.
        const float d_s = 0.125f * d;
        const float dl0_s = d_s * float(2 * bitfieldExtract(sc, 3 * int((2 * ib32    ) & 3), 3) + 1);
        const float dl1_s = d_s * float(2 * bitfieldExtract(sc, 3 * int((2 * ib32 + 1) & 3), 3) + 1);

        int32_t w[8];
        [[unroll]] for (int l = 0; l < 4; ++l) {
            const uint qh = qh16 >> (4 * l);
            const uint qs = (qs32 >> (8 * l)) & 0xFF;
            const uint32_t grid = iq1s_grid_gpu[qs | ((qh & 7) << 8)];
            const int32_t bias = ((qh & 8) != 0) ? int32_t(0x09090909) : int32_t(0x07070707);
            w[2 * l + 0] = (int32_t(((grid << 3) & 0x18181818u) | 0x80808080u) - bias) ^ int32_t(0x80808080u);
            w[2 * l + 1] = (int32_t(((grid >> 1) & 0x18181818u) | 0x80808080u) - bias) ^ int32_t(0x80808080u);
        }

        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            int32_t b_qs[8];
            vec2 b_ds;
            load_b_col(col, iqs, j, b_qs, b_ds);

            int32_t q_sum0 = 0;
            q_sum0 += dotPacked4x8EXT(w[0], b_qs[0]);
            q_sum0 += dotPacked4x8EXT(w[1], b_qs[1]);
            q_sum0 += dotPacked4x8EXT(w[2], b_qs[2]);
            q_sum0 += dotPacked4x8EXT(w[3], b_qs[3]);

            int32_t q_sum1 = 0;
            q_sum1 += dotPacked4x8EXT(w[4], b_qs[4]);
            q_sum1 += dotPacked4x8EXT(w[5], b_qs[5]);
            q_sum1 += dotPacked4x8EXT(w[6], b_qs[6]);
            q_sum1 += dotPacked4x8EXT(w[7], b_qs[7]);

            temp[j][n] = fma(fma(dl0_s, float(q_sum0), dl1_s * float(q_sum1)), b_ds.x, temp[j][n]);
        }
    }
}
#endif
