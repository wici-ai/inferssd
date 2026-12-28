#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn-wmma-f16.cuh"
#include "fattn-sparse.cuh"
#include "fattn.cuh"

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if ((turing_mma_available(cc) || amd_wmma_available(cc)) && Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    const bool rdna_cap_ncols32 = amd_wmma_available(cc) &&
        ((DKQ != 128 && DKQ != 256) || (DKQ == 128 && Q->ne[1] <= 128/ncols2));
    if (ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING || rdna_cap_ncols32 || Q->ne[1] <= 32/ncols2) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    const bool is_range_mask = mask && ggml_flash_attn_ext_get_mask_mode(KQV) == GGML_FLASH_ATTN_MASK_RANGE;
    bool use_gqa_opt = mask && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type) || (t == mask && is_range_mask)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
            return;
        } else {
            GGML_ABORT("fatal error");
        }
    }

    if constexpr (DKQ == 128 && DV == 128) {
        // ncols2=16 halves K/V reads for GQA-16 decode (nb=1) and 2-row verification (nb=2),
        // but halves output-tile parallelism (ntiles_dst) and cuts nb=1 nbatch_fa from 128 to 64.
        // Dispatch ncols2=16 only when:
        //  - Q->ne[1] <= 2 (nb >= 3, ncols = 64 hits register/smem pressure),
        //  - ntiles_dst_16 >= 2 (avoid single-tile stream-K split/fixup overhead),
        //  - kv_work >= 32768 (enough KV tiles to amortize smaller nbatch_fa / wider fixup), and
        //  - F16 K+V footprint fits within 2/3 of device L2 cache (leaving 1/3 L2 headroom for
        //    Q, dense mask, KQV output, stream-K fixup metadata, and set-associative conflicts;
        //    at 100% L2 occupancy K/V evicts to DRAM where ncols2=8 wins on larger nbatch_fa /
        //    tile parallelism).
        const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
        const int64_t kv_work       = K->ne[1] * K->ne[2] * K->ne[3];
        const int64_t ntiles_dst_16 = (Q->ne[2] / 16) * Q->ne[3];
        const size_t  kv_bytes      = (size_t) kv_work * (size_t) (DKQ + DV) * sizeof(half);
        if (use_gqa_opt && gqa_ratio > 8 && gqa_ratio % 16 == 0 &&
            Q->ne[1] <= 2 &&
            ntiles_dst_16 >= 2 &&
            kv_work >= 32768 &&
            dev.l2_cache_size > 0 && kv_bytes * 3 <= (size_t) dev.l2_cache_size * 2) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 16>(ctx, dst);
            return;
        }
    }

    if constexpr (DKQ == 512 && DV == 512) {
        // ncols2=16 improves 1- and 2-row 512/512 MLA decode by halving KV reads, but for
        // Q->ne[1] >= 3 it either drops CUDA occupancy (4x16 uses ncols=64, 256 thr, occ=1 vs
        // 4x8 ncols=32, 128 thr, occ=2) or underperforms 4x8 on RDNA4 (both capped at ncols=32).
        // On CUDA, require >= 2 output tiles and enough KV tiles relative to dev.nsm:
        //  - Q->ne[1] == 1: 1x16 lowers per-block warp parallelism vs 1x8 (np=1 vs np=2), so
        //    require 4 blocks/SM (total_tiles >= 4 * nsm).
        //  - Q->ne[1] == 2: 2x16 doubles threads/block vs 2x8 (128 vs 64) and halves tiles, so
        //    require total_tiles * 3 >= nsm (avoids short-KV underfill on 82-SM Ampere while
        //    retaining the win on 48-SM GB10 and longer KV).
        if (use_gqa_opt && gqa_ratio % 16 == 0 && Q->ne[1] <= 2) {
            if (amd_wmma_available(cc)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 16>(ctx, dst);
                return;
            }
            const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
            const int64_t ntiles_dst_16 = (Q->ne[2] / 16) * Q->ne[3];
            const int64_t kv_tiles      = K->ne[1] / 32;
            const int64_t total_tiles   = ntiles_dst_16 * kv_tiles;
            if (ntiles_dst_16 >= 2 &&
                (Q->ne[1] == 2 ? total_tiles * 3 >= (int64_t) dev.nsm
                               : total_tiles     >= 4 * (int64_t) dev.nsm)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 16>(ctx, dst);
                return;
            }
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if constexpr (DKQ <= 256) {
        if (use_gqa_opt && gqa_ratio > 1) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
            return;
        }

        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio == 20) { // GLM 4.7 Flash
                if (amd_wmma_available(cc)) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_DGX_SPARK) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

#define FATTN_VEC_CASE(D, type_K, type_V)                                                                        \
    {                                                                                                            \
        const bool type_K_okay = K->type == (type_K) || (K->type == GGML_TYPE_F32 && (type_K) == GGML_TYPE_F16); \
        const bool type_V_okay = V->type == (type_V) || (V->type == GGML_TYPE_F32 && (type_V) == GGML_TYPE_F16); \
        if (Q->ne[0] == (D) && type_K_okay && type_V_okay) {                                                     \
            ggml_cuda_flash_attn_ext_vec_case<D, type_K, type_V>(ctx, dst);                                      \
            return;                                                                                              \
        }                                                                                                        \
    }                                                                                                            \

#define FATTN_VEC_CASES_ALL_D(type_K, type_V) \
    FATTN_VEC_CASE( 64, type_K, type_V)       \
    FATTN_VEC_CASE(128, type_K, type_V)       \
    FATTN_VEC_CASE(256, type_K, type_V)       \

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * Q = dst->src[0];
    ggml_tensor * K = dst->src[1];
    ggml_tensor * V = dst->src[2];

#ifdef GGML_CUDA_FA_ALL_QUANTS
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_F16)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q4_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q4_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q4_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q5_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q5_1)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q5_1)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_Q8_0)

    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_1, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_0, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q5_1, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_BF16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_BF16)
#else
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_F16,  GGML_TYPE_F16)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASES_ALL_D(GGML_TYPE_BF16, GGML_TYPE_BF16)
#endif // GGML_CUDA_FA_ALL_QUANTS

    GGML_ABORT("fatal error");
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE     =   0,
    BEST_FATTN_KERNEL_TILE     = 200,
    BEST_FATTN_KERNEL_VEC      = 100,
    BEST_FATTN_KERNEL_WMMA_F16 = 300,
    BEST_FATTN_KERNEL_MMA_F16  = 400,
};

static best_fattn_kernel ggml_cuda_select_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    const enum ggml_flash_attn_mask_mode mask_mode = mask ? ggml_flash_attn_ext_get_mask_mode(KQV) : GGML_FLASH_ATTN_MASK_DENSE;
    const bool is_range_mask = mask_mode == GGML_FLASH_ATTN_MASK_RANGE;
    const bool is_sparse_idx = mask_mode == GGML_FLASH_ATTN_MASK_SPARSE_IDX;

    if (!is_sparse_idx && dst->src[5] != nullptr) {
        return BEST_FATTN_KERNEL_NONE;
    }

    const bool has_rel_bias = dst->src[6] != nullptr;
    const bool has_sinks_2d = dst->src[4] != nullptr && (dst->src[4]->ne[1] > 1 || dst->src[4]->ne[2] > 1);
    if (dst->src[4] != nullptr && (dst->src[4]->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst->src[4]))) {
        return BEST_FATTN_KERNEL_NONE;
    }
    if (has_rel_bias) {
        const ggml_tensor * rel_bias = dst->src[6];
        const ggml_tensor * kv_pos   = dst->src[7];
        const ggml_tensor * q_pos    = dst->src[8];
        if (!kv_pos || !q_pos || is_sparse_idx || max_bias != 0.0f || ggml_cuda_flash_attn_sparse_n_kv_max(dst) > 0) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (rel_bias->type != GGML_TYPE_F32 || kv_pos->type != GGML_TYPE_I32 || q_pos->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(rel_bias) || !ggml_is_contiguous(kv_pos) || !ggml_is_contiguous(q_pos)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (rel_bias->ne[0] <= 0 || rel_bias->ne[0] > INT32_MAX ||
                rel_bias->ne[1] != Q->ne[2] || rel_bias->ne[2] != Q->ne[1] || rel_bias->ne[3] != Q->ne[3] ||
                kv_pos->ne[0] != K->ne[1] || kv_pos->ne[1] != 1 || kv_pos->ne[2] != 1 || kv_pos->ne[3] != Q->ne[3] ||
                q_pos->ne[0] != Q->ne[1] || q_pos->ne[1] != 1 || q_pos->ne[2] != 1 || q_pos->ne[3] != Q->ne[3]) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }
    if (has_sinks_2d && (is_sparse_idx || ggml_cuda_flash_attn_sparse_n_kv_max(dst) > 0)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (is_sparse_idx) {
        if (!mask || mask->type != GGML_TYPE_I32 || mask->ne[0] < 1 || mask->ne[2] != 1 || max_bias != 0.0f) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (Q->type != GGML_TYPE_F32 || KQV->type != GGML_TYPE_F32 ||
                Q->ne[0] <= 0 || Q->ne[0] > 576 || Q->ne[0] % 2 != 0 ||
                V->ne[0] <= 0 || V->ne[0] > 512 || V->ne[0] % 2 != 0) {
            return BEST_FATTN_KERNEL_NONE;
        }
        auto kv_type_ok = [](ggml_type t) {
            switch (t) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return true;
                default:
                    return false;
            }
        };
        if (!kv_type_ok(K->type) || !kv_type_ok(V->type)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (ggml_cuda_flash_attn_sparse_n_kv_max(dst) <= 0) {
            return BEST_FATTN_KERNEL_NONE;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type) || (t == mask && is_range_mask)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

#ifndef GGML_CUDA_FA_ALL_QUANTS
    if (K->type != V->type) {
        return BEST_FATTN_KERNEL_NONE;
    }
#endif // GGML_CUDA_FA_ALL_QUANTS

    switch (K->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
            break;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
#ifndef GGML_CUDA_FA_ALL_QUANTS
            return BEST_FATTN_KERNEL_NONE;
#endif // GGML_CUDA_FA_ALL_QUANTS
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_BF16:
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (mask && (mask->ne[2] != 1 || (is_range_mask ? (mask->type != GGML_TYPE_I32 || mask->ne[0] != 2) : mask->type != GGML_TYPE_F16))) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 && !(gqa_ratio > 4 && K->ne[1] >= 8192)) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        int gqa_ratio_eff = 1;
        const int ncols2_max = Q->ne[0] == 576 ? 16 : 8;
        while (gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
            gqa_ratio_eff *= 2;
        }
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Use the WMMA kernel if possible:
    if (ggml_cuda_should_use_wmma_fattn(cc) && K->ne[1] % FATTN_KQ_STRIDE == 0 && Q->ne[0] != 40 && Q->ne[0] != 72 && Q->ne[0] != 512 && Q->ne[0] != 576) {
        if (can_use_vector_kernel && Q->ne[1] <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_WMMA_F16;
    }

    if (amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc) && gqa_opt_applies && Q->ne[0] != 40 && Q->ne[0] != 72 && !(Q->ne[0] == 512 && gqa_ratio <= 2)) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (Q->ne[1] == 1) {
                    if (!gqa_opt_applies) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            } else {
                if (Q->ne[1] <= 2) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        }
        int gqa_ratio_eff = 1;
        const int ncols2_max = (Q->ne[0] == 576 || Q->ne[0] == 512) ? 16 : 8;
        while (gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
            gqa_ratio_eff *= 2;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 8) {
            return BEST_FATTN_KERNEL_TILE; // AMD WMMA is only faster if the full tile width of 16 can be utilized.
        }
        const int64_t scores = int64_t(Q->ne[1]) * gqa_ratio * K->ne[1] * K->ne[2] * Q->ne[3];
        if (Q->ne[0] == 576 && scores < 393216) {
            return BEST_FATTN_KERNEL_TILE; // Below ~384K score elements, tile avoids stream-k fixup startup overhead.
        }
        if (Q->ne[0] == 512 && Q->ne[1] <= 2 && gqa_ratio % 4 == 0 &&
            scores < (Q->ne[1] == 1 ? 393216 : 196608)) {
            return BEST_FATTN_KERNEL_TILE; // Small single/pair-row 512/512 decode avoids stream-k fixup overhead; multi-row (N>=3) and non-div4 GQA stay on MMA.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Use MFMA flash attention for CDNA (MI100+):
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72 && Q->ne[0] != 256 && Q->ne[0] != 512 && Q->ne[0] != 576) {
        const int64_t eff_nq = Q->ne[1] * (gqa_opt_applies ? gqa_ratio : 1);
        // MMA vs tile crossover benchmarked on MI300X @ d32768:
        //   hsk=64  (gqa=4): MMA wins at eff >= 128 (+11%)
        //   hsk=128 (gqa=4): MMA wins at eff >= 128 (+4%)
        if (eff_nq >= (GGML_CUDA_CC_IS_CDNA1(cc) && Q->ne[0] == 64 ? 64 : 128)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        // Fall through to tile kernel for small effective batch sizes.
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
    const best_fattn_kernel best = ggml_cuda_select_fattn_kernel(device, dst);
    if (best == BEST_FATTN_KERNEL_NONE) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // Sparse execution (GGML_FLASH_ATTN_MASK_SPARSE_IDX or dense mask with n_kv_max > 0)
    // dispatches to ggml_cuda_flash_attn_ext_sparse(), which supports arbitrary gqa_ratio via its fallback.
    if (ggml_cuda_flash_attn_sparse_n_kv_max(dst) > 0) {
        return best;
    }

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const int gqa_ratio = (int) (Q->ne[2] / K->ne[2]);
    const int cc = ggml_cuda_info().devices[device].cc;

    // fattn-tile.cuh only dispatches multiples of 4 for DKQ >= 512 (DV == 512).
    if (best == BEST_FATTN_KERNEL_TILE && (Q->ne[0] == 512 || Q->ne[0] == 576) && gqa_ratio % 4 != 0) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // MMA_F16 dispatch for DKQ == 512 requires gqa_ratio % 4 == 0 on Volta and gqa_ratio > 2 elsewhere.
    if (best == BEST_FATTN_KERNEL_MMA_F16 && Q->ne[0] == 512 &&
            (cc == GGML_CUDA_CC_VOLTA ? (gqa_ratio % 4 != 0) : (gqa_ratio <= 2))) {
        return BEST_FATTN_KERNEL_NONE;
    }

    return best;
}

static void ggml_cuda_flash_attn_ext_sparse_single(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV = dst;
    const ggml_tensor * Q   = dst->src[0];
    const ggml_tensor * K   = dst->src[1];
    const ggml_tensor * V   = dst->src[2];

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = (int) (Q->ne[2] / K->ne[2]);
    const bool V_is_K_view = ggml_cuda_fattn_v_is_k_view(K, V);

    bool mma_aligned = max_bias == 0.0f;
    for (const ggml_tensor * t : {Q, K, V}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                mma_aligned = false;
                break;
            }
        }
    }

    const bool softcap_ok     = logit_softcap == 0.0f || Q->ne[0] == 128 || Q->ne[0] == 256 || Q->ne[0] == 512;
    const bool use_nvidia_mma = turing_mma_available(cc) && mma_aligned && softcap_ok && gqa_ratio >= 2;
    const bool use_rdna4_mma  = amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc) && mma_aligned && softcap_ok &&
                                gqa_ratio >= 4;
    const bool use_cdna_mma   = amd_mfma_available(cc) && mma_aligned && softcap_ok && gqa_ratio >= 8 &&
                                (Q->ne[0] == 64 || Q->ne[0] == 128);

    if (use_nvidia_mma || use_rdna4_mma || use_cdna_mma) {
        const bool use_16 = use_rdna4_mma || use_cdna_mma || gqa_ratio >= 16;
        switch (Q->ne[0]) {
            case 64:
                if (V->ne[0] == 64) {
                    if (use_16) {
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case< 64,  64, 1, 16>(ctx, dst);
                    } else {
#if !defined(GGML_USE_HIP)
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case< 64,  64, 1,  8>(ctx, dst);
#else
                        GGML_ABORT("fatal error");
#endif
                    }
                    return;
                }
                break;
            case 128:
                if (V->ne[0] == 128) {
                    if (use_16) {
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<128, 128, 1, 16>(ctx, dst);
                    } else {
#if !defined(GGML_USE_HIP)
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<128, 128, 1,  8>(ctx, dst);
#else
                        GGML_ABORT("fatal error");
#endif
                    }
                    return;
                }
                break;
            case 256:
                if (V->ne[0] == 256 && !use_cdna_mma) {
                    if (use_16) {
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<256, 256, 1, 16>(ctx, dst);
                    } else {
#if !defined(GGML_USE_HIP)
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<256, 256, 1,  8>(ctx, dst);
#else
                        GGML_ABORT("fatal error");
#endif
                    }
                    return;
                }
                break;
            case 512:
                if (V->ne[0] == 512 && !use_cdna_mma) {
                    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
                    const int64_t ncu           = GGML_CUDA_CC_IS_RDNA4(cc) ? 2 * (int64_t) dev.nsm : (int64_t) dev.nsm;
                    const int64_t ntiles_dst_32 = Q->ne[1] * (gqa_ratio / 32) * K->ne[2] * Q->ne[3];
                    const int64_t nbatch_fa_32  = use_rdna4_mma ? 64 : 32;
                    const int64_t ntiles_kv_32  = (ggml_cuda_flash_attn_sparse_n_kv_max(dst) + nbatch_fa_32 - 1) / nbatch_fa_32;
                    if (gqa_ratio >= 32 && gqa_ratio % 32 == 0 && logit_softcap == 0.0f &&
                        ntiles_dst_32 >= 2 && ntiles_dst_32 * ntiles_kv_32 * 3 >= 2 * ncu) {
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<512, 512, 1, 32>(ctx, dst);
                    } else if (use_16) {
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<512, 512, 1, 16>(ctx, dst);
                    } else {
#if !defined(GGML_USE_HIP)
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<512, 512, 1,  8>(ctx, dst);
#else
                        GGML_ABORT("fatal error");
#endif
                    }
                    return;
                }
                break;
            case 576:
                if (V->ne[0] == 512 && V_is_K_view && !use_cdna_mma) {
                    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
                    const int64_t ncu           = GGML_CUDA_CC_IS_RDNA4(cc) ? 2 * (int64_t) dev.nsm : (int64_t) dev.nsm;
                    const int64_t ntiles_dst_32 = Q->ne[1] * (gqa_ratio / 32) * K->ne[2] * Q->ne[3];
                    const int64_t nbatch_fa_32  = use_rdna4_mma ? 64 : 32;
                    const int64_t ntiles_kv_32  = (ggml_cuda_flash_attn_sparse_n_kv_max(dst) + nbatch_fa_32 - 1) / nbatch_fa_32;
                    if (gqa_ratio >= 32 && gqa_ratio % 32 == 0 &&
                        ntiles_dst_32 >= 2 && ntiles_dst_32 * ntiles_kv_32 * 3 >= 2 * ncu) {
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<576, 512, 1, 32>(ctx, dst);
                    } else {
                        ggml_cuda_flash_attn_ext_mma_f16_sparse_case<576, 512, 1, 16>(ctx, dst);
                    }
                    return;
                }
                break;
            default:
                break;
        }
    }

    ggml_cuda_flash_attn_ext_sparse_fallback(ctx, dst);
}

static void ggml_cuda_flash_attn_ext_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const bool is_sparse_idx = mask && ggml_flash_attn_ext_get_mask_mode(dst) == GGML_FLASH_ATTN_MASK_SPARSE_IDX;

    if (is_sparse_idx) {
        const int32_t n_kv_max   = ggml_cuda_flash_attn_sparse_n_kv_max(dst);
        const int64_t sp_stride  = GGML_PAD((int64_t) n_kv_max, 128);
        const int64_t n_rows     = Q->ne[1] * mask->ne[3];
        const int64_t count_ints = GGML_PAD(n_rows, 32);
        const size_t  idx_bytes  = size_t(count_ints + n_rows * sp_stride) * sizeof(int32_t);

        if (idx_bytes > GGML_CUDA_FA_SPARSE_MAX_BYTES) {
            const int64_t max_rows_fit = (int64_t) ((GGML_CUDA_FA_SPARSE_MAX_BYTES / sizeof(int32_t) - 32) / (size_t) sp_stride);
            const int64_t chunk_rows   = std::max<int64_t>(1, max_rows_fit);

            auto slice_dim = [](const ggml_tensor * t, int dim, int64_t off, int64_t len) -> ggml_tensor {
                ggml_tensor s = *t;
                const size_t boff = (size_t) off * t->nb[dim];
                s.ne[dim] = len;
                s.data = (char *) t->data + boff;
                if (t->view_src) {
                    s.view_offs += boff;
                }
                return s;
            };

            const ggml_tensor * prefix_vis = dst->src[5];
            for (int64_t is = 0; is < Q->ne[3]; ++is) {
                ggml_tensor q_s = Q->ne[3] > 1 ? slice_dim(Q, 3, is, 1) : *Q;
                ggml_tensor k_s = K->ne[3] > 1 ? slice_dim(K, 3, is, 1) : *K;
                ggml_tensor v_s = V->ne[3] > 1 ? slice_dim(V, 3, is, 1) : *V;
                ggml_tensor m_s = mask->ne[3] > 1 ? slice_dim(mask, 3, is % mask->ne[3], 1) : *mask;
                ggml_tensor p_s = {};
                if (prefix_vis != nullptr) {
                    p_s = prefix_vis->ne[3] > 1 ? slice_dim(prefix_vis, 3, is % prefix_vis->ne[3], 1) : *prefix_vis;
                }
                ggml_tensor d_s = dst->ne[3] > 1 ? slice_dim(dst, 3, is, 1) : *dst;

                if (V == K) {
                    v_s = k_s;
                } else if (V->view_src == K) {
                    v_s.view_src = &k_s;
                }

                for (int64_t r0 = 0; r0 < Q->ne[1]; r0 += chunk_rows) {
                    const int64_t rows = std::min(chunk_rows, Q->ne[1] - r0);
                    ggml_tensor q_r = slice_dim(&q_s, 1, r0, rows);
                    ggml_tensor m_r = slice_dim(&m_s, 1, r0, rows);
                    ggml_tensor p_r = prefix_vis != nullptr ? slice_dim(&p_s, 1, r0, rows) : ggml_tensor{};
                    ggml_tensor d_r = slice_dim(&d_s, 2, r0, rows);
                    d_r.src[0] = &q_r;
                    d_r.src[1] = &k_s;
                    d_r.src[2] = (V == K) ? &k_s : &v_s;
                    d_r.src[3] = &m_r;
                    d_r.src[5] = prefix_vis != nullptr ? &p_r : nullptr;
                    ggml_cuda_flash_attn_ext_sparse_single(ctx, &d_r);
                    if (ggml_cuda_fattn_pool_size_query != nullptr) {
                        return;
                    }
                }
            }
            return;
        }
    }

    ggml_cuda_flash_attn_ext_sparse_single(ctx, dst);
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    const best_fattn_kernel best = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
    if (best == BEST_FATTN_KERNEL_NONE) {
        GGML_ABORT("fatal error");
    }
    if (ggml_cuda_flash_attn_sparse_n_kv_max(dst) > 0) {
        ggml_cuda_flash_attn_ext_sparse(ctx, dst);
        return;
    }
    switch (best) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_WMMA_F16:
            ggml_cuda_flash_attn_ext_wmma_f16(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

thread_local size_t * ggml_cuda_fattn_pool_size_query = nullptr;

size_t ggml_cuda_flash_attn_ext_pool_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    size_t size = 0;
    ggml_cuda_fattn_pool_size_query = &size;
    ggml_cuda_flash_attn_ext(ctx, dst);
    ggml_cuda_fattn_pool_size_query = nullptr;
    return size;
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
