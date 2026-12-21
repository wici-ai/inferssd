#include "dsv4-hc.cuh"

#include <cstdint>
#include <type_traits>

// Extended hyper-connection kernels for 3-stream (NemoChonk), broadcast (ne[last] == 1),
// and F16/BF16 weight variants. Kept in a separate translation unit from dsv4-hc.cu so
// existing 4-stream per-token F32 DeepSeek-V4 kernels retain identical device codegen
// and code-object layout.

static constexpr int DSV4_HC_EXT_H4 = 4;
static constexpr int64_t DSV4_HC_EXT_MAX_GRID_YZ = 65535;

static inline int dsv4_hc_ext_pick_block_size(int64_t total_work) {
    return total_work > 8192 ? 128 : 64;
}

static inline unsigned int dsv4_hc_ext_grid_yz(int64_t n) {
    return (unsigned int) (n < DSV4_HC_EXT_MAX_GRID_YZ ? n : DSV4_HC_EXT_MAX_GRID_YZ);
}

static inline int dsv4_hc_weight_type_code(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return 0;
        case GGML_TYPE_F16:  return 1;
        case GGML_TYPE_BF16: return 2;
        default:             GGML_ABORT("unsupported dsv4_hc weight type");
    }
}

static __device__ __forceinline__ float dsv4_hc_load_scalar_f32(const char * ptr, int type_code) {
    if (type_code == 1) {
        return __half2float(*(const half *) ptr);
    }
    if (type_code == 2) {
        return __uint_as_float(uint32_t(*(const uint16_t *) ptr) << 16);
    }
    return *(const float *) ptr;
}

template <int c_hc>
static __global__ void dsv4_hc_pre_ext_vec4_f32(
        const float4 * __restrict__ x,
        const char   * __restrict__ w,
        float4       * __restrict__ dst,
        const int64_t n_vec,
        const int64_t n_tokens,
        const int64_t sx1_4,
        const int64_t sx2_4,
        const int64_t nbw0,
        const int64_t nbw1,
        const int64_t sd1_4) {
    const int64_t iv0    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t b = blockIdx.y; b < n_tokens; b += gridDim.y) {
        const float4 * xb = x + b * sx2_4;
        const char   * wb = w + b * nbw1;
        float4       * db = dst + b * sd1_4;

        float wv[c_hc];
#pragma unroll
        for (int h = 0; h < c_hc; ++h) {
            wv[h] = *(const float *) (wb + h * nbw0);
        }

        if constexpr (c_hc == 4) {
            const float w0 = wv[0];
            const float w1 = wv[1];
            const float w2 = wv[2];
            const float w3 = wv[3];
            for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                const float4 v0 = xb[0 * sx1_4 + iv];
                const float4 v1 = xb[1 * sx1_4 + iv];
                const float4 v2 = xb[2 * sx1_4 + iv];
                const float4 v3 = xb[3 * sx1_4 + iv];
                db[iv] = make_float4(
                    v0.x * w0 + v1.x * w1 + v2.x * w2 + v3.x * w3,
                    v0.y * w0 + v1.y * w1 + v2.y * w2 + v3.y * w3,
                    v0.z * w0 + v1.z * w1 + v2.z * w2 + v3.z * w3,
                    v0.w * w0 + v1.w * w1 + v2.w * w2 + v3.w * w3);
            }
        } else {
            for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                const float4 v0 = xb[0 * sx1_4 + iv];
                float s0 = v0.x * wv[0];
                float s1 = v0.y * wv[0];
                float s2 = v0.z * wv[0];
                float s3 = v0.w * wv[0];
#pragma unroll
                for (int h = 1; h < c_hc; ++h) {
                    const float4 v = xb[h * sx1_4 + iv];
                    const float  c = wv[h];
                    s0 += v.x * c;
                    s1 += v.y * c;
                    s2 += v.z * c;
                    s3 += v.w * c;
                }
                db[iv] = make_float4(s0, s1, s2, s3);
            }
        }
    }
}

template <int c_hc>
static __global__ void dsv4_hc_pre_ext_vec4_typed_f32(
        const float4 * __restrict__ x,
        const char   * __restrict__ w,
        float4       * __restrict__ dst,
        const int64_t n_vec,
        const int64_t n_tokens,
        const int64_t sx1_4,
        const int64_t sx2_4,
        const int64_t nbw0,
        const int64_t nbw1,
        const int64_t sd1_4,
        const int     w_type) {
    const int64_t iv0    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t b = blockIdx.y; b < n_tokens; b += gridDim.y) {
        const float4 * xb = x + b * sx2_4;
        const char   * wb = w + b * nbw1;
        float4       * db = dst + b * sd1_4;

        float wv[c_hc];
#pragma unroll
        for (int h = 0; h < c_hc; ++h) {
            wv[h] = dsv4_hc_load_scalar_f32(wb + h * nbw0, w_type);
        }

        if constexpr (c_hc == 4) {
            const float w0 = wv[0];
            const float w1 = wv[1];
            const float w2 = wv[2];
            const float w3 = wv[3];
            for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                const float4 v0 = xb[0 * sx1_4 + iv];
                const float4 v1 = xb[1 * sx1_4 + iv];
                const float4 v2 = xb[2 * sx1_4 + iv];
                const float4 v3 = xb[3 * sx1_4 + iv];
                db[iv] = make_float4(
                    v0.x * w0 + v1.x * w1 + v2.x * w2 + v3.x * w3,
                    v0.y * w0 + v1.y * w1 + v2.y * w2 + v3.y * w3,
                    v0.z * w0 + v1.z * w1 + v2.z * w2 + v3.z * w3,
                    v0.w * w0 + v1.w * w1 + v2.w * w2 + v3.w * w3);
            }
        } else {
            for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                const float4 v0 = xb[0 * sx1_4 + iv];
                float s0 = v0.x * wv[0];
                float s1 = v0.y * wv[0];
                float s2 = v0.z * wv[0];
                float s3 = v0.w * wv[0];
#pragma unroll
                for (int h = 1; h < c_hc; ++h) {
                    const float4 v = xb[h * sx1_4 + iv];
                    const float  c = wv[h];
                    s0 += v.x * c;
                    s1 += v.y * c;
                    s2 += v.z * c;
                    s3 += v.w * c;
                }
                db[iv] = make_float4(s0, s1, s2, s3);
            }
        }
    }
}

template <int c_hc>
static __global__ void dsv4_hc_pre_ext_static_f32(
        const char * __restrict__ x,
        const char * __restrict__ w,
        float      * __restrict__ dst,
        const int64_t n_embd,
        const int64_t n_tokens,
        const int64_t nbx0,
        const int64_t nbx1,
        const int64_t nbx2,
        const int64_t nbw0,
        const int64_t nbw1,
        const int64_t nbd0,
        const int64_t nbd1,
        const int     w_type) {
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t b = blockIdx.y; b < n_tokens; b += gridDim.y) {
        const char * xb = x + b*nbx2;
        const char * wb = w + b*nbw1;
        char       * db = ((char *) dst) + b*nbd1;

        float wv[c_hc];
#pragma unroll
        for (int h = 0; h < c_hc; ++h) {
            wv[h] = dsv4_hc_load_scalar_f32(wb + h * nbw0, w_type);
        }

        if constexpr (c_hc == 4) {
            const float w0 = wv[0];
            const float w1 = wv[1];
            const float w2 = wv[2];
            const float w3 = wv[3];
            for (int64_t e = tid; e < n_embd; e += stride) {
                const char * xe = xb + e*nbx0;
                const float v = *(const float *) (xe + 0*nbx1) * w0
                              + *(const float *) (xe + 1*nbx1) * w1
                              + *(const float *) (xe + 2*nbx1) * w2
                              + *(const float *) (xe + 3*nbx1) * w3;
                *(float *) (db + e*nbd0) = v;
            }
        } else {
            for (int64_t e = tid; e < n_embd; e += stride) {
                const char * xe = xb + e*nbx0;
                float v = *(const float *) (xe + 0*nbx1) * wv[0];
#pragma unroll
                for (int h = 1; h < c_hc; ++h) {
                    v += *(const float *) (xe + h*nbx1) * wv[h];
                }
                *(float *) (db + e*nbd0) = v;
            }
        }
    }
}

static __global__ void dsv4_hc_pre_ext_f32(
        const char * __restrict__ x,
        const char * __restrict__ w,
        float      * __restrict__ dst,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const int64_t nbx0,
        const int64_t nbx1,
        const int64_t nbx2,
        const int64_t nbw0,
        const int64_t nbw1,
        const int64_t nbd0,
        const int64_t nbd1,
        const int     w_type) {
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t b = blockIdx.y; b < n_tokens; b += gridDim.y) {
        const char * xb = x + b*nbx2;
        const char * wb = w + b*nbw1;
        char       * db = ((char *) dst) + b*nbd1;

        for (int64_t e = tid; e < n_embd; e += stride) {
            const char * xe = xb + e*nbx0;
            float sum = 0.0f;
            for (int64_t h = 0; h < hc; ++h) {
                sum += *(const float *) (xe + h*nbx1) * dsv4_hc_load_scalar_f32(wb + h*nbw0, w_type);
            }
            *(float *) (db + e*nbd0) = sum;
        }
    }
}

template <bool has_comb, int c_hc>
static __global__ void dsv4_hc_post_ext_vec4_f32(
        const float4 * x,
        const float4 * residual,
        const float  * post,
        const float  * comb,
        float4       * dst,
        int64_t n_vec,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4) {
    const int64_t iv0    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t it = blockIdx.z; it < n_tokens; it += gridDim.z) {
        const float4 * xt = x        + it * sx1_4;
        const float4 * rt = residual + it * sr2_4;
        float4       * dt = dst      + it * sd2_4;

        for (int64_t idst = blockIdx.y; idst < hc; idst += gridDim.y) {
            const float post_w = post[idst * sp0 + it * sp1];
            float4 * dtd = dt + idst * sd1_4;

            if constexpr (has_comb) {
                if constexpr (c_hc > 0) {
                    float cw[c_hc > 0 ? c_hc : 1];
#pragma unroll
                    for (int isrc = 0; isrc < c_hc; ++isrc) {
                        cw[isrc] = comb[idst * sc0 + isrc * sc1 + it * sc2];
                    }
                    for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                        const float4 xv = xt[iv];
                        float sum0 = xv.x * post_w;
                        float sum1 = xv.y * post_w;
                        float sum2 = xv.z * post_w;
                        float sum3 = xv.w * post_w;
#pragma unroll
                        for (int isrc = 0; isrc < c_hc; ++isrc) {
                            const float4 rv = rt[isrc * sr1_4 + iv];
                            const float c = cw[isrc];
                            sum0 += rv.x * c;
                            sum1 += rv.y * c;
                            sum2 += rv.z * c;
                            sum3 += rv.w * c;
                        }
                        dtd[iv] = make_float4(sum0, sum1, sum2, sum3);
                    }
                } else {
                    for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                        const float4 xv = xt[iv];
                        float sum0 = xv.x * post_w;
                        float sum1 = xv.y * post_w;
                        float sum2 = xv.z * post_w;
                        float sum3 = xv.w * post_w;
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            const float4 rv = rt[isrc * sr1_4 + iv];
                            const float c = comb[idst * sc0 + isrc * sc1 + it * sc2];
                            sum0 += rv.x * c;
                            sum1 += rv.y * c;
                            sum2 += rv.z * c;
                            sum3 += rv.w * c;
                        }
                        dtd[iv] = make_float4(sum0, sum1, sum2, sum3);
                    }
                }
            } else {
                (void) comb;
                (void) sc0;
                (void) sc1;
                (void) sc2;
                const float4 * rtd = rt + idst * sr1_4;
                for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                    const float4 xv = xt[iv];
                    const float4 rv = rtd[iv];
                    dtd[iv] = make_float4(
                        xv.x * post_w + rv.x,
                        xv.y * post_w + rv.y,
                        xv.z * post_w + rv.z,
                        xv.w * post_w + rv.w);
                }
            }
        }
    }
}

template <bool has_comb, int c_hc>
static __global__ void dsv4_hc_post_ext_vec4_typed_f32(
        const float4 * x,
        const float4 * residual,
        const char   * post,
        const char   * comb,
        float4       * dst,
        int64_t n_vec,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t nbp0,
        int64_t nbp1,
        int64_t nbc0,
        int64_t nbc1,
        int64_t nbc2,
        int64_t sd1_4,
        int64_t sd2_4,
        int     post_type,
        int     comb_type) {
    const int64_t iv0    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t it = blockIdx.z; it < n_tokens; it += gridDim.z) {
        const float4 * xt = x        + it * sx1_4;
        const float4 * rt = residual + it * sr2_4;
        float4       * dt = dst      + it * sd2_4;

        for (int64_t idst = blockIdx.y; idst < hc; idst += gridDim.y) {
            const float post_w = dsv4_hc_load_scalar_f32(post + idst * nbp0 + it * nbp1, post_type);
            float4 * dtd = dt + idst * sd1_4;

            if constexpr (has_comb) {
                if constexpr (c_hc > 0) {
                    float cw[c_hc > 0 ? c_hc : 1];
#pragma unroll
                    for (int isrc = 0; isrc < c_hc; ++isrc) {
                        cw[isrc] = dsv4_hc_load_scalar_f32(comb + idst * nbc0 + isrc * nbc1 + it * nbc2, comb_type);
                    }
                    for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                        const float4 xv = xt[iv];
                        float sum0 = xv.x * post_w;
                        float sum1 = xv.y * post_w;
                        float sum2 = xv.z * post_w;
                        float sum3 = xv.w * post_w;
#pragma unroll
                        for (int isrc = 0; isrc < c_hc; ++isrc) {
                            const float4 rv = rt[isrc * sr1_4 + iv];
                            const float c = cw[isrc];
                            sum0 += rv.x * c;
                            sum1 += rv.y * c;
                            sum2 += rv.z * c;
                            sum3 += rv.w * c;
                        }
                        dtd[iv] = make_float4(sum0, sum1, sum2, sum3);
                    }
                } else {
                    for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                        const float4 xv = xt[iv];
                        float sum0 = xv.x * post_w;
                        float sum1 = xv.y * post_w;
                        float sum2 = xv.z * post_w;
                        float sum3 = xv.w * post_w;
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            const float4 rv = rt[isrc * sr1_4 + iv];
                            const float c = dsv4_hc_load_scalar_f32(comb + idst * nbc0 + isrc * nbc1 + it * nbc2, comb_type);
                            sum0 += rv.x * c;
                            sum1 += rv.y * c;
                            sum2 += rv.z * c;
                            sum3 += rv.w * c;
                        }
                        dtd[iv] = make_float4(sum0, sum1, sum2, sum3);
                    }
                }
            } else {
                (void) comb;
                (void) nbc0;
                (void) nbc1;
                (void) nbc2;
                (void) comb_type;
                const float4 * rtd = rt + idst * sr1_4;
                for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                    const float4 xv = xt[iv];
                    const float4 rv = rtd[iv];
                    dtd[iv] = make_float4(
                        xv.x * post_w + rv.x,
                        xv.y * post_w + rv.y,
                        xv.z * post_w + rv.z,
                        xv.w * post_w + rv.w);
                }
            }
        }
    }
}

template <bool has_comb>
static __global__ void dsv4_hc_post_ext_f32(
        const float * x,
        const float * residual,
        const char  * post,
        const char  * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t nbp0,
        int64_t nbp1,
        int64_t nbc0,
        int64_t nbc1,
        int64_t nbc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        int     post_type,
        int     comb_type) {
    const int64_t i0_start = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride   = (int64_t) blockDim.x * gridDim.x;

    for (int64_t it = blockIdx.z; it < n_tokens; it += gridDim.z) {
        const float * xt = x        + it * sx1;
        const float * rt = residual + it * sr2;
        float       * dt = dst      + it * sd2;

        for (int64_t idst = blockIdx.y; idst < hc; idst += gridDim.y) {
            const float post_w = dsv4_hc_load_scalar_f32(post + idst * nbp0 + it * nbp1, post_type);
            float * dtd = dt + idst * sd1;

            for (int64_t i0 = i0_start; i0 < n_embd; i0 += stride) {
                float sum = xt[i0 * sx0] * post_w;
                if constexpr (has_comb) {
                    for (int64_t isrc = 0; isrc < hc; ++isrc) {
                        sum += rt[i0 * sr0 + isrc * sr1] * dsv4_hc_load_scalar_f32(comb + idst * nbc0 + isrc * nbc1 + it * nbc2, comb_type);
                    }
                } else {
                    (void) comb;
                    (void) nbc0;
                    (void) nbc1;
                    (void) nbc2;
                    (void) comb_type;
                    sum += rt[i0 * sr0 + idst * sr1];
                }
                dtd[i0 * sd0] = sum;
            }
        }
    }
}

void ggml_cuda_op_dsv4_hc_pre_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_get_op_params_i32(dst, 1) == 0);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    if (n_embd <= 0 || n_tokens <= 0) {
        return;
    }

    const int     w_type = dsv4_hc_weight_type_code(weights->type);
    const int64_t nbw1   = weights->ne[1] == 1 ? 0 : (int64_t) weights->nb[1];
    const char  * x_d    = (const char *) x->data;
    const char  * w_d    = (const char *) weights->data;
    float       * dst_d  = (float *) dst->data;
    const unsigned int grid_y = dsv4_hc_ext_grid_yz(n_tokens);

    if (hc == 3 || hc == DSV4_HC_EXT_H4) {
        const bool can_vec4 =
            (n_embd % 4 == 0) &&
            (x->nb[0] == sizeof(float)) &&
            (dst->nb[0] == sizeof(float)) &&
            (x->nb[1] % sizeof(float4) == 0) &&
            (x->nb[2] % sizeof(float4) == 0) &&
            (dst->nb[1] % sizeof(float4) == 0) &&
            (((uintptr_t) x->data & 15u) == 0) &&
            (((uintptr_t) dst->data & 15u) == 0);
        const auto launch_static = [&](auto hc_tag) {
            constexpr int c_hc = decltype(hc_tag)::value;
            if (can_vec4) {
                const int64_t n_vec = n_embd / 4;
                const int block_size = dsv4_hc_ext_pick_block_size(n_vec * n_tokens);
                const dim3 block_dims((unsigned int) block_size, 1, 1);
                const dim3 block_nums((unsigned int) ((n_vec + block_size - 1) / block_size), grid_y, 1);
                if (weights->type == GGML_TYPE_F32) {
                    dsv4_hc_pre_ext_vec4_f32<c_hc><<<block_nums, block_dims, 0, ctx.stream()>>>(
                            (const float4 *) x->data, w_d, (float4 *) dst->data,
                            n_vec, n_tokens,
                            (int64_t) (x->nb[1] / sizeof(float4)), (int64_t) (x->nb[2] / sizeof(float4)),
                            (int64_t) weights->nb[0], nbw1,
                            (int64_t) (dst->nb[1] / sizeof(float4)));
                } else {
                    dsv4_hc_pre_ext_vec4_typed_f32<c_hc><<<block_nums, block_dims, 0, ctx.stream()>>>(
                            (const float4 *) x->data, w_d, (float4 *) dst->data,
                            n_vec, n_tokens,
                            (int64_t) (x->nb[1] / sizeof(float4)), (int64_t) (x->nb[2] / sizeof(float4)),
                            (int64_t) weights->nb[0], nbw1,
                            (int64_t) (dst->nb[1] / sizeof(float4)), w_type);
                }
                return;
            }
            const int block_size = dsv4_hc_ext_pick_block_size(n_embd * n_tokens);
            const dim3 block_dims((unsigned int) block_size, 1, 1);
            const dim3 block_nums((unsigned int) ((n_embd + block_size - 1) / block_size), grid_y, 1);
            dsv4_hc_pre_ext_static_f32<c_hc><<<block_nums, block_dims, 0, ctx.stream()>>>(
                    x_d, w_d, dst_d, n_embd, n_tokens,
                    x->nb[0], x->nb[1], x->nb[2],
                    weights->nb[0], nbw1,
                    dst->nb[0], dst->nb[1], w_type);
        };
        if (hc == 3) {
            launch_static(std::integral_constant<int, 3>{});
        } else {
            launch_static(std::integral_constant<int, DSV4_HC_EXT_H4>{});
        }
    } else {
        const int block_size = dsv4_hc_ext_pick_block_size(n_embd * n_tokens);
        const dim3 block_dims((unsigned int) block_size, 1, 1);
        const dim3 block_nums((unsigned int) ((n_embd + block_size - 1) / block_size), grid_y, 1);
        dsv4_hc_pre_ext_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
                x_d, w_d, dst_d, n_embd, hc, n_tokens,
                x->nb[0], x->nb[1], x->nb[2],
                weights->nb[0], nbw1,
                dst->nb[0], dst->nb[1], w_type);
    }
}

void ggml_cuda_op_dsv4_hc_post_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if (n_embd <= 0 || n_tokens <= 0 || hc <= 0) {
        return;
    }

    const int post_type = dsv4_hc_weight_type_code(post->type);
    const int comb_type = comb ? dsv4_hc_weight_type_code(comb->type) : 0;
    const int64_t nbp0 = (int64_t) post->nb[0];
    const int64_t nbp1 = post->ne[1] == 1 ? 0 : (int64_t) post->nb[1];
    const int64_t nbc0 = comb ? (int64_t) comb->nb[0] : 0;
    const int64_t nbc1 = comb ? (int64_t) comb->nb[1] : 0;
    const int64_t nbc2 = (comb && comb->ne[2] != 1) ? (int64_t) comb->nb[2] : 0;
    const unsigned int grid_y = dsv4_hc_ext_grid_yz(hc);
    const unsigned int grid_z = dsv4_hc_ext_grid_yz(n_tokens);

    const bool can_vec4 =
        (n_embd % 4 == 0) &&
        (x->nb[0] == sizeof(float)) &&
        (residual->nb[0] == sizeof(float)) &&
        (dst->nb[0] == sizeof(float)) &&
        (x->nb[1] % sizeof(float4) == 0) &&
        (residual->nb[1] % sizeof(float4) == 0) &&
        (residual->nb[2] % sizeof(float4) == 0) &&
        (dst->nb[1] % sizeof(float4) == 0) &&
        (dst->nb[2] % sizeof(float4) == 0) &&
        (((uintptr_t) x->data & 15u) == 0) &&
        (((uintptr_t) residual->data & 15u) == 0) &&
        (((uintptr_t) dst->data & 15u) == 0);

    if (can_vec4) {
        const int64_t n_vec = n_embd / 4;
        const int block_size = dsv4_hc_ext_pick_block_size(n_vec * hc * n_tokens);
        const dim3 block_dims((unsigned int) block_size, 1, 1);
        const dim3 block_nums((unsigned int) ((n_vec + block_size - 1) / block_size), grid_y, grid_z);
        const bool all_f32 = (post->type == GGML_TYPE_F32) && (comb == nullptr || comb->type == GGML_TYPE_F32);
        const int64_t sp0 = (int64_t) (post->nb[0] / sizeof(float));
        const int64_t sp1 = post->ne[1] == 1 ? 0 : (int64_t) (post->nb[1] / sizeof(float));
        const int64_t sc0 = comb ? (int64_t) (comb->nb[0] / sizeof(float)) : 0;
        const int64_t sc1 = comb ? (int64_t) (comb->nb[1] / sizeof(float)) : 0;
        const int64_t sc2 = (comb && comb->ne[2] != 1) ? (int64_t) (comb->nb[2] / sizeof(float)) : 0;
        const auto launch_post_vec4 = [&](auto has_comb_tag, auto hc_tag) {
            constexpr bool has_comb = decltype(has_comb_tag)::value;
            constexpr int  c_hc     = decltype(hc_tag)::value;
            if (all_f32) {
                dsv4_hc_post_ext_vec4_f32<has_comb, c_hc><<<block_nums, block_dims, 0, ctx.stream()>>>(
                        (const float4 *) x->data, (const float4 *) residual->data,
                        (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float4 *) dst->data,
                        n_vec, hc, n_tokens,
                        (int64_t) (x->nb[1] / sizeof(float4)),
                        (int64_t) (residual->nb[1] / sizeof(float4)), (int64_t) (residual->nb[2] / sizeof(float4)),
                        sp0, sp1,
                        sc0, sc1, sc2,
                        (int64_t) (dst->nb[1] / sizeof(float4)), (int64_t) (dst->nb[2] / sizeof(float4)));
            } else {
                dsv4_hc_post_ext_vec4_typed_f32<has_comb, c_hc><<<block_nums, block_dims, 0, ctx.stream()>>>(
                        (const float4 *) x->data, (const float4 *) residual->data,
                        (const char *) post->data, comb ? (const char *) comb->data : nullptr, (float4 *) dst->data,
                        n_vec, hc, n_tokens,
                        (int64_t) (x->nb[1] / sizeof(float4)),
                        (int64_t) (residual->nb[1] / sizeof(float4)), (int64_t) (residual->nb[2] / sizeof(float4)),
                        nbp0, nbp1,
                        nbc0, nbc1, nbc2,
                        (int64_t) (dst->nb[1] / sizeof(float4)), (int64_t) (dst->nb[2] / sizeof(float4)),
                        post_type, comb_type);
            }
        };
        if (comb) {
            if (hc == 3) {
                launch_post_vec4(std::true_type{}, std::integral_constant<int, 3>{});
            } else if (hc == DSV4_HC_EXT_H4) {
                launch_post_vec4(std::true_type{}, std::integral_constant<int, DSV4_HC_EXT_H4>{});
            } else {
                launch_post_vec4(std::true_type{}, std::integral_constant<int, 0>{});
            }
        } else {
            launch_post_vec4(std::false_type{}, std::integral_constant<int, 0>{});
        }
        return;
    }

    const int block_size = dsv4_hc_ext_pick_block_size(n_embd * hc * n_tokens);
    const dim3 block_dims((unsigned int) block_size, 1, 1);
    const dim3 block_nums((unsigned int) ((n_embd + block_size - 1) / block_size), grid_y, grid_z);

    if (comb) {
        dsv4_hc_post_ext_f32<true><<<block_nums, block_dims, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) residual->data,
                (const char *) post->data, (const char *) comb->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                x->nb[0] / sizeof(float), x->nb[1] / sizeof(float),
                residual->nb[0] / sizeof(float), residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                nbp0, nbp1,
                nbc0, nbc1, nbc2,
                dst->nb[0] / sizeof(float), dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float),
                post_type, comb_type);
    } else {
        dsv4_hc_post_ext_f32<false><<<block_nums, block_dims, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) residual->data,
                (const char *) post->data, nullptr, (float *) dst->data,
                n_embd, hc, n_tokens,
                x->nb[0] / sizeof(float), x->nb[1] / sizeof(float),
                residual->nb[0] / sizeof(float), residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                nbp0, nbp1,
                nbc0, nbc1, nbc2,
                dst->nb[0] / sizeof(float), dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float),
                post_type, comb_type);
    }
}
