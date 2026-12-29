#include "mmf-iq1m.cuh"
#include "mma.cuh"
#include "mmid.cuh"

#include <algorithm>
#include <climits>

using namespace ggml_cuda_mma;

namespace {

constexpr int IQ1M_BM     = 64;
constexpr int IQ1M_SK     = 36; // 32 half2s (64 FP16) + 4 half2 padding (144 B/row, 16-byte aligned, bank-conflict-free)
constexpr int IQ1M_NWARPS = 4;
constexpr int IQ1M_SC_STRIDE = IQ1M_BM + 4; // 68 floats per column in epilogue SMEM
constexpr size_t IQ1M_MAX_SPLIT_K_BYTES = 8u << 20;

struct iq1m_launch_plan {
    int    bn            = 64;
    int    split_k       = 1;
    size_t scratch_elems = 0;
};

static inline iq1m_launch_plan iq1m_make_plan(
        const int cc, const int nsm,
        const int64_t nrows_x, const int64_t ncols_x, const int64_t ncols_dst,
        const int64_t batch_z, const bool has_ids,
        const int64_t n_experts = 1, const int64_t n_expert_used = 1) {
    iq1m_launch_plan plan;
    if (has_ids) {
        const int64_t avg_tok = (ncols_dst * n_expert_used + n_experts - 1) / std::max<int64_t>(1, n_experts);
        if (ncols_dst <= 16 || avg_tok <= 12) {
            plan.bn = 16;
        } else if (ncols_dst <= 32 || avg_tok <= 28) {
            plan.bn = 32;
        } else {
            plan.bn = 64;
        }
        plan.split_k = 1;
        plan.scratch_elems = 0;
        return plan;
    }

    // On RDNA4, hipDeviceProp::multiProcessorCount reports WGPs (2 CUs per WGP).
    const int64_t eff_sm = GGML_CUDA_CC_IS_RDNA4(cc) ? 2LL * nsm : (int64_t) nsm;
    const int64_t ntm    = (nrows_x + IQ1M_BM - 1) / IQ1M_BM;

    if (ncols_dst <= 16 || (ncols_dst <= 32 && ntm < eff_sm) ||
        (GGML_CUDA_CC_IS_RDNA4(cc) && ncols_dst <= 64 && ntm * 4 <= eff_sm)) {
        plan.bn = 16;
    } else if (ncols_dst <= 32 || (ncols_dst <= 64 && ntm < eff_sm) ||
               (GGML_CUDA_CC_IS_RDNA4(cc) && ncols_dst <= 128 && ntm * 2 <= eff_sm)) {
        plan.bn = 32;
    } else {
        plan.bn = 64;
    }

    const int64_t n_kb   = ncols_x / QK_K;
    const int64_t ntn    = (ncols_dst + plan.bn - 1) / plan.bn;
    const int64_t ntiles = ntm * ntn;
    const int64_t mn     = nrows_x * ncols_dst;

    if (batch_z == 1 && ntiles < eff_sm && n_kb >= 4 && mn > 0) {
        const int64_t target_blocks = GGML_CUDA_CC_IS_RDNA4(cc) ? eff_sm : 2LL * eff_sm;
        const int64_t sk_wave = std::max<int64_t>(1, target_blocks / std::max<int64_t>(1, ntiles));
        const int64_t sk_k    = std::max<int64_t>(1, n_kb / 2);
        const int64_t sk_mem  = std::max<int64_t>(1, (int64_t) (IQ1M_MAX_SPLIT_K_BYTES / ((size_t) mn * sizeof(float))));
        int sk = (int) std::min<int64_t>({ sk_wave, sk_k, sk_mem, 8 });
        while (sk > 1 && ((n_kb + sk - 1) / sk) == ((n_kb + (sk - 1) - 1) / (sk - 1))) {
            --sk;
        }
        if (sk > 1) {
            plan.split_k = sk;
            plan.scratch_elems = (size_t) sk * (size_t) mn;
        }
    }

    return plan;
}

#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
constexpr int IQ1M_BK = 64;

static __device__ __forceinline__ uint4 unpack_iq1_m_chunk8_f16(
        const uint32_t qs_byte, const int qhl, const float d_sub) {
    const uint32_t grid  = iq1s_grid_gpu[qs_byte | ((qhl & 0x07) << 8)];
    const float    delta = (qhl & 0x08) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
    const float    base  = d_sub * delta;

    // Every nibble g in iq1s_grid_gpu is strictly in {0, 1, 2}. Because d_sub has <= 15
    // mantissa bits (FP16 scale * odd 1..15) and delta is exact in 4 bits (-9/8 or -7/8),
    // fmaf(float(g), d_sub, d_sub * delta) is bit-identical to d_sub * (float(g) + delta).
    const half2 h0 = __floats2half2_rn(
        fmaf(float((grid >>  0) & 3u), d_sub, base),
        fmaf(float((grid >>  8) & 3u), d_sub, base));
    const half2 h1 = __floats2half2_rn(
        fmaf(float((grid >> 16) & 3u), d_sub, base),
        fmaf(float((grid >> 24) & 3u), d_sub, base));
    const half2 h2 = __floats2half2_rn(
        fmaf(float((grid >>  4) & 3u), d_sub, base),
        fmaf(float((grid >> 12) & 3u), d_sub, base));
    const half2 h3 = __floats2half2_rn(
        fmaf(float((grid >> 20) & 3u), d_sub, base),
        fmaf(float((grid >> 28) & 3u), d_sub, base));

    uint4 out;
    half2 * dst = reinterpret_cast<half2 *>(&out);
    dst[0] = h0;
    dst[1] = h1;
    dst[2] = h2;
    dst[3] = h3;
    return out;
}

template <typename act_t>
static __device__ __forceinline__ uint4 load_act8_f16(const act_t * __restrict__ ptr);

template <>
__device__ __forceinline__ uint4 load_act8_f16<float>(const float * __restrict__ ptr) {
    const float4 f0 = *reinterpret_cast<const float4 *>(ptr + 0);
    const float4 f1 = *reinterpret_cast<const float4 *>(ptr + 4);
    uint4 out;
    half2 * dst = reinterpret_cast<half2 *>(&out);
    dst[0] = __floats2half2_rn(f0.x, f0.y);
    dst[1] = __floats2half2_rn(f0.z, f0.w);
    dst[2] = __floats2half2_rn(f1.x, f1.y);
    dst[3] = __floats2half2_rn(f1.z, f1.w);
    return out;
}

template <>
__device__ __forceinline__ uint4 load_act8_f16<half>(const half * __restrict__ ptr) {
    return *reinterpret_cast<const uint4 *>(ptr);
}
#endif // defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)

static __global__ void iq1m_split_k_reduce(
        const float * __restrict__ partial, float * __restrict__ dst,
        const int nrows, const int ncols, const int stride_col_dst, const int split_k) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) nrows * ncols;
    if (idx >= total) {
        return;
    }
    const int col = (int) (idx / nrows);
    const int row = (int) (idx - (int64_t) col * nrows);
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += partial[(int64_t) s * total + idx];
    }
    dst[(int64_t) col * stride_col_dst + row] = acc;
}

template <typename act_t, int BN, bool has_ids>
__launch_bounds__(ggml_cuda_get_physical_warp_size() * IQ1M_NWARPS, 2)
static __global__ void mul_mat_f_iq1_m_kernel(
        const block_iq1_m * __restrict__ x,
        const act_t       * __restrict__ y,
        const int32_t     * __restrict__ ids_src_compact,
        const int32_t     * __restrict__ ids_dst_compact,
        const int32_t     * __restrict__ expert_bounds,
        float             * __restrict__ dst,
        float             * __restrict__ partial_buf,
        const int nrows_x,
        const int n_kb,
        const int ncols_dst,
        const int n_expert_used,
        const int64_t stride_row_x,
        const int64_t stride_col_y,
        const int64_t stride_col_dst,
        const int64_t stride_channel_x,
        const int64_t stride_channel_y,
        const int64_t stride_channel_dst,
        const int64_t stride_sample_x,
        const int64_t stride_sample_y,
        const int64_t stride_sample_dst,
        const int nchannels_y,
        const int channel_ratio,
        const int sample_ratio,
        const int split_k,
        const uint3 n_expert_used_fd) {
#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    constexpr data_layout dl_ab = get_input_data_layout();
    constexpr data_layout dl_c  = DATA_LAYOUT_J_MAJOR;
#else
    constexpr data_layout dl_ab = DATA_LAYOUT_I_MAJOR;
    constexpr data_layout dl_c  = DATA_LAYOUT_I_MAJOR;
#endif
    typedef tile<16,  8, half2, dl_ab> tile_A;
    typedef tile<16,  8, half2, dl_ab> tile_B;
    typedef tile<16, 16, float, dl_c>  tile_C;

    if constexpr (!tile_A::supported() || !tile_B::supported() || !tile_C::supported()) {
        NO_DEVICE_CODE;
        return;
    }

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nthreads  = IQ1M_NWARPS * warp_size;
    constexpr int w_m       = (BN == 16) ? 1 : 2; // 16x16 tiles along M per warp
    constexpr int w_n       = (BN == 16) ? 1 : (BN / 32); // 16x16 tiles along N per warp
    constexpr int bn_chunk  = (BN < 64) ? BN : 64;

    const int tid = threadIdx.y * warp_size + threadIdx.x;
    const int row0 = blockIdx.x * IQ1M_BM;
    if (row0 >= nrows_x) {
        return;
    }

    int col0 = 0;
    int ncols_active = ncols_dst;
    int kb_start = 0;
    int kb_end   = n_kb;
    int sk_idx   = 0;
    int expert_start = 0;

    if constexpr (has_ids) {
        const int expert = blockIdx.y;
        expert_start = expert_bounds[expert];
        const int expert_end = expert_bounds[expert + 1];
        ncols_active = expert_end - expert_start;
        col0 = blockIdx.z * BN;
        if (col0 >= ncols_active) {
            return;
        }
        x += (int64_t) expert * stride_channel_x;
    } else {
        col0 = blockIdx.y * BN;
        if (col0 >= ncols_dst) {
            return;
        }
        if (split_k > 1) {
            sk_idx = blockIdx.z;
            kb_start = (sk_idx * n_kb) / split_k;
            kb_end   = ((sk_idx + 1) * n_kb) / split_k;
        } else {
            const int bz = blockIdx.z;
            const int sample_dst  = bz / nchannels_y;
            const int channel_dst = bz - sample_dst * nchannels_y;
            const int sample_x    = sample_dst / sample_ratio;
            const int channel_x   = channel_dst / channel_ratio;
            x   += (int64_t) sample_x   * stride_sample_x   + (int64_t) channel_x   * stride_channel_x;
            y   += (int64_t) sample_dst * stride_sample_y   + (int64_t) channel_dst * stride_channel_y;
            dst += (int64_t) sample_dst * stride_sample_dst + (int64_t) channel_dst * stride_channel_dst;
        }
    }

    extern __shared__ char smem_raw[];
    half2 * sA = reinterpret_cast<half2 *>(smem_raw);
    half2 * sB = sA + IQ1M_BM * IQ1M_SK;
    constexpr size_t ab_bytes = (size_t) (IQ1M_BM + BN) * IQ1M_SK * sizeof(half2);
    constexpr size_t sc_bytes = (size_t) bn_chunk * IQ1M_SC_STRIDE * sizeof(float);
    constexpr size_t ids_off  = (ab_bytes > sc_bytes ? ab_bytes : sc_bytes);
    int32_t * s_src_ids = reinterpret_cast<int32_t *>(smem_raw + ids_off);

    if constexpr (has_ids) {
        if (tid < BN) {
            s_src_ids[tid] = (col0 + tid < ncols_active) ? ids_src_compact[expert_start + col0 + tid] : -1;
        }
        __syncthreads();
    }

    tile_C C[w_m][w_n];
    const int warp_row0 = (BN == 16) ? (threadIdx.y * 16) : ((threadIdx.y >> 1) * 32);
    const int warp_col0 = (BN == 16) ? 0 : ((threadIdx.y & 1) * (BN / 2));

    constexpr int a_threads_per_row = nthreads / IQ1M_BM; // 2 on 32-lane warps, 4 on 64-lane CDNA
    const int a_row  = tid / a_threads_per_row;
    const int a_lane = tid % a_threads_per_row;
    const int global_a_row = row0 + a_row;
    const bool a_row_valid = global_a_row < nrows_x;

    const int b_col_lane = tid & 7; // 8 threads per column -> 8 elements (4 half2s = 1 uint4) each
    constexpr int b_cols_per_step = nthreads / 8;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const block_iq1_m * bx = a_row_valid ? (x + (int64_t) global_a_row * stride_row_x + kb) : nullptr;
        uint32_t sc01 = 0, sc23 = 0;
        float d_block = 0.0f;
        if (a_row_valid) {
            const uint32_t * sc32 = reinterpret_cast<const uint32_t *>(bx->scales);
            sc01 = sc32[0];
            sc23 = sc32[1];
            iq1m_scale_t scale;
            scale.u16 = uint16_t(((sc01 >> 12) & 0x000Fu) | ((sc01 >> 24) & 0x00F0u) |
                                 ((sc23 >>  4) & 0x0F00u) | ((sc23 >> 16) & 0xF000u));
            d_block = __half2float(scale.f16);
        }

        const int64_t k_block_base = (int64_t) kb * QK_K;

#pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            // 1. Unpack 64 rows x 64 weights from block_iq1_m into sA (half2)
            if (a_row_valid) {
                if constexpr (a_threads_per_row == 2) {
                    const int ib = 2 * k_sub + a_lane;
                    const uint32_t qs32 = reinterpret_cast<const uint32_t *>(bx->qs)[ib];
                    const uint32_t qh16 = uint32_t(reinterpret_cast<const uint16_t *>(bx->qh)[ib]);
                    const uint32_t sc_pair = (ib & 4) ? sc23 : sc01;
                    const uint32_t tmp = sc_pair >> (8 * (ib & 2) + 6 * (ib & 1));
                    const float d0 = d_block * float(((tmp << 1) & 0x0Eu) | 1u);
                    const float d1 = d_block * float(((tmp >> 2) & 0x0Eu) | 1u);

                    uint4 * dst_a = reinterpret_cast<uint4 *>(&sA[a_row * IQ1M_SK + a_lane * 16]);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        const float d_sub = (il < 2) ? d0 : d1;
                        const int qhl = int((qh16 >> (4 * il)) & 0x0Fu);
                        const uint32_t qs_l = (qs32 >> (8 * il)) & 0xFFu;
                        dst_a[il] = unpack_iq1_m_chunk8_f16(qs_l, qhl, d_sub);
                    }
                } else {
                    // 4 threads per row (64-lane CDNA): each thread unpacks 16 weights (2 chunks of 8)
                    const int ib = 2 * k_sub + (a_lane >> 1);
                    const int half_sub = a_lane & 1;
                    const uint32_t qs32 = reinterpret_cast<const uint32_t *>(bx->qs)[ib];
                    const uint32_t qh16 = uint32_t(reinterpret_cast<const uint16_t *>(bx->qh)[ib]);
                    const uint32_t sc_pair = (ib & 4) ? sc23 : sc01;
                    const uint32_t tmp = sc_pair >> (8 * (ib & 2) + 6 * (ib & 1));
                    const float d_sub = d_block * float(half_sub ? (((tmp >> 2) & 0x0Eu) | 1u) : (((tmp << 1) & 0x0Eu) | 1u));

                    uint4 * dst_a = reinterpret_cast<uint4 *>(&sA[a_row * IQ1M_SK + (a_lane >> 1) * 16 + half_sub * 8]);
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int il = 2 * half_sub + l;
                        const int qhl = int((qh16 >> (4 * il)) & 0x0Fu);
                        const uint32_t qs_l = (qs32 >> (8 * il)) & 0xFFu;
                        dst_a[l] = unpack_iq1_m_chunk8_f16(qs_l, qhl, d_sub);
                    }
                }
            } else {
                const uint4 zero4 = make_uint4(0, 0, 0, 0);
                if constexpr (a_threads_per_row == 2) {
                    uint4 * dst_a = reinterpret_cast<uint4 *>(&sA[a_row * IQ1M_SK + a_lane * 16]);
#pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        dst_a[il] = zero4;
                    }
                } else {
                    uint4 * dst_a = reinterpret_cast<uint4 *>(&sA[a_row * IQ1M_SK + (a_lane >> 1) * 16 + (a_lane & 1) * 8]);
                    dst_a[0] = zero4;
                    dst_a[1] = zero4;
                }
            }

            // 2. Load BN columns x 64 activations into sB (converting F32 -> FP16 or copying FP16 directly)
            const int64_t k_base = k_block_base + k_sub * IQ1M_BK + b_col_lane * 8;
#pragma unroll
            for (int j0 = 0; j0 < BN; j0 += b_cols_per_step) {
                const int j = j0 + (tid >> 3);
                if (j < BN) {
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if constexpr (has_ids) {
                        const int32_t src_entry = s_src_ids[j];
                        if (src_entry >= 0) {
                            v = load_act8_f16<act_t>(y + (int64_t) src_entry * stride_channel_y + k_base);
                        }
                    } else {
                        const int global_col = col0 + j;
                        if (global_col < ncols_active) {
                            v = load_act8_f16<act_t>(y + (int64_t) global_col * stride_col_y + k_base);
                        }
                    }
                    *reinterpret_cast<uint4 *>(&sB[j * IQ1M_SK + b_col_lane * 4]) = v;
                }
            }

            __syncthreads();

            // 3. Pure unscaled FP16 x FP16 -> FP32 TensorCore MMA across BK = 64 (4 steps of K=16)
#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 8) {
                tile_A A[w_m];
#pragma unroll
                for (int m = 0; m < w_m; ++m) {
                    load_ldmatrix(A[m], &sA[(warp_row0 + m * 16) * IQ1M_SK + k0], IQ1M_SK);
                }
#pragma unroll
                for (int n = 0; n < w_n; ++n) {
                    tile_B B;
                    load_ldmatrix(B, &sB[(warp_col0 + n * 16) * IQ1M_SK + k0], IQ1M_SK);
#pragma unroll
                    for (int m = 0; m < w_m; ++m) {
                        mma(C[m][n], A[m], B);
                    }
                }
            }

            __syncthreads();
        }
    }

    // 4. Coalesced epilogue via SMEM staging (in chunks of <= 64 columns to reuse sA+sB SMEM)
    float * sC = reinterpret_cast<float *>(smem_raw);
    constexpr int n_chunks = BN / bn_chunk;
    const int e_row = tid & 63; // 0..63
    constexpr int e_cols_per_pass = nthreads / 64; // 2 on 32-lane warps, 4 on 64-lane CDNA
    const int global_e_row = row0 + e_row;

    if constexpr (has_ids) {
        if (tid < BN) {
            s_src_ids[tid] = (col0 + tid < ncols_active) ? ids_dst_compact[expert_start + col0 + tid] : -1;
        }
        __syncthreads();
    }

#pragma unroll
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int col_chunk_start = chunk * bn_chunk;
        const int col_chunk_end   = col_chunk_start + bn_chunk;

        if (chunk > 0) {
            __syncthreads();
        }

#pragma unroll
        for (int n = 0; n < w_n; ++n) {
            const int c0 = warp_col0 + n * 16;
            if (c0 >= col_chunk_start && c0 < col_chunk_end) {
#pragma unroll
                for (int m = 0; m < w_m; ++m) {
                    const int r0 = warp_row0 + m * 16;
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const int r = r0 + tile_C::get_i(l);
                        const int c = (c0 - col_chunk_start) + tile_C::get_j(l);
                        sC[c * IQ1M_SC_STRIDE + r] = C[m][n].x[l];
                    }
                }
            }
        }

        __syncthreads();

        if (global_e_row < nrows_x) {
#pragma unroll
            for (int j0 = 0; j0 < bn_chunk; j0 += e_cols_per_pass) {
                const int j_local = j0 + (tid >> 6);
                const int j = col_chunk_start + j_local;
                const int global_col = col0 + j;
                if (global_col < ncols_active) {
                    const float val = sC[j_local * IQ1M_SC_STRIDE + e_row];
                    if constexpr (has_ids) {
                        const int32_t dst_entry = s_src_ids[j];
                        const uint2 qrm = fast_div_modulo((uint32_t) dst_entry, n_expert_used_fd);
                        const int token = (int) qrm.x;
                        const int slot  = (int) qrm.y;
                        dst[(int64_t) slot * stride_channel_dst + (int64_t) token * stride_col_dst + global_e_row] = val;
                    } else if (split_k > 1) {
                        partial_buf[((int64_t) sk_idx * ncols_dst + global_col) * nrows_x + global_e_row] = val;
                    } else {
                        dst[(int64_t) global_col * stride_col_dst + global_e_row] = val;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, ids_src_compact, ids_dst_compact, expert_bounds, dst, partial_buf,
        nrows_x, n_kb, ncols_dst, n_expert_used,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst,
        nchannels_y, channel_ratio, sample_ratio, split_k, n_expert_used_fd);
    NO_DEVICE_CODE;
#endif
}

template <typename act_t, bool has_ids>
static void launch_iq1m_mmf_switch_bn(
        const int bn, const int warp_size,
        const block_iq1_m * x, const act_t * y,
        const int32_t * ids_src_compact, const int32_t * ids_dst_compact, const int32_t * expert_bounds,
        float * dst, float * partial_buf,
        const int nrows_x, const int n_kb, const int ncols_dst, const int n_experts, const int n_expert_used,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int nchannels_y, const int channel_ratio, const int sample_ratio,
        const int batch_z, const int split_k, cudaStream_t stream) {
    const int ntm = (nrows_x + IQ1M_BM - 1) / IQ1M_BM;
    const int ntn = (ncols_dst + bn - 1) / bn;
    const dim3 block_dims(warp_size, IQ1M_NWARPS, 1);
    const dim3 grid_dims = has_ids
        ? dim3(ntm, n_experts, ntn)
        : dim3(ntm, ntn, split_k > 1 ? split_k : batch_z);

    const uint3 n_expert_used_fd = has_ids ? init_fastdiv_values((uint32_t) n_expert_used) : make_uint3(0, 0, 1);

    auto run = [&](auto bn_tag) {
        constexpr int BN_VAL = decltype(bn_tag)::value;
        constexpr int bn_chunk = (BN_VAL < 64) ? BN_VAL : 64;
        constexpr size_t ab_bytes = (size_t) (IQ1M_BM + BN_VAL) * IQ1M_SK * sizeof(half2);
        constexpr size_t sc_bytes = (size_t) bn_chunk * IQ1M_SC_STRIDE * sizeof(float);
        constexpr size_t smem_bytes = (ab_bytes > sc_bytes ? ab_bytes : sc_bytes) + (has_ids ? (size_t) BN_VAL * sizeof(int32_t) : 0);
        mul_mat_f_iq1_m_kernel<act_t, BN_VAL, has_ids><<<grid_dims, block_dims, smem_bytes, stream>>>(
            x, y, ids_src_compact, ids_dst_compact, expert_bounds, dst, partial_buf,
            nrows_x, n_kb, ncols_dst, n_expert_used,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst,
            nchannels_y, channel_ratio, sample_ratio, split_k, n_expert_used_fd);
    };

    switch (bn) {
        case 16: run(std::integral_constant<int, 16>{}); break;
        case 32: run(std::integral_constant<int, 32>{}); break;
        case 64: run(std::integral_constant<int, 64>{}); break;
        default: GGML_ABORT("invalid IQ1_M MMF BN=%d", bn);
    }

    if constexpr (!has_ids) {
        if (split_k > 1) {
            const int64_t total = (int64_t) nrows_x * ncols_dst;
            const int blocks = (int) ((total + 255) / 256);
            iq1m_split_k_reduce<<<blocks, 256, 0, stream>>>(
                partial_buf, dst, nrows_x, ncols_dst, (int) stride_col_dst, split_k);
        }
    }
}

static bool iq1m_layout_supported(const ggml_tensor * src0, const ggml_tensor * src1, bool mul_mat_id) {
    const size_t ts_src0 = sizeof(block_iq1_m);
    const size_t row_bytes_src0 = (size_t) (src0->ne[0] / QK_K) * ts_src0;
    // Match baseline ggml_cuda_op_mul_mat_cublas FP16 contiguity contract:
    // non-contiguous dense weights or padded expert rows fall back to FP32 dequant + SGEMM.
    const bool src0_cont_ok = mul_mat_id
        ? (src0->ne[1] <= 1 || src0->nb[1] == row_bytes_src0)
        : ggml_is_contiguous(src0);
    return src0_cont_ok &&
           src0->nb[0] == ts_src0 &&
           (uintptr_t) src0->data % sizeof(uint32_t) == 0 &&
           src0->view_offs % sizeof(uint32_t) == 0 &&
           src0->nb[1] % ts_src0 == 0 &&
           src0->nb[2] % ts_src0 == 0 &&
           src0->nb[3] % ts_src0 == 0 &&
           src1->nb[0] == sizeof(float) &&
           (uintptr_t) src1->data % sizeof(float4) == 0 &&
           src1->view_offs % sizeof(float4) == 0 &&
           (src1->ne[1] <= 1 || src1->nb[1] % sizeof(float4) == 0) &&
           (src1->ne[2] <= 1 || src1->nb[2] % sizeof(float4) == 0) &&
           (src1->ne[3] <= 1 || src1->nb[3] % sizeof(float4) == 0);
}

} // namespace

bool ggml_cuda_mmf_iq1m_supported(int cc) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    GGML_UNUSED(cc);
    return false;
#else
    return fast_fp16_hardware_available(cc) &&
           (turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc));
#endif
}

bool ggml_cuda_should_use_mmf_iq1m(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst,
        int cc, int64_t ncols, bool mul_mat_id) {
    if (src0->type != GGML_TYPE_IQ1_M || !ggml_cuda_mmf_iq1m_supported(cc)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // Preserve exact baseline precision contract: only replace the FP16-input path (GGML_PREC_DEFAULT).
    // Explicit GGML_PREC_F32 keeps the FP32 dequant + SGEMM path.
    if (dst->op_params[0] != GGML_PREC_DEFAULT) {
        return false;
    }
    if (src0->ne[0] % QK_K != 0 || src0->ne[0] > INT_MAX || src0->ne[1] > INT_MAX ||
        ncols <= 0 || ncols > INT_MAX || (ncols + 15) / 16 > UINT16_MAX) {
        return false;
    }
    if (!iq1m_layout_supported(src0, src1, mul_mat_id)) {
        return false;
    }
    if (dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
        dst->nb[2] % sizeof(float) != 0 || dst->nb[3] % sizeof(float) != 0) {
        return false;
    }
    if (mul_mat_id) {
        if (!ids || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
            return false;
        }
        if (src1->ne[3] != 1 || src0->ne[3] != 1 || dst->ne[3] != 1) {
            return false;
        }
        if (src1->nb[1] == 0 || src1->nb[2] % src1->nb[1] != 0 || dst->nb[1] == 0 || dst->nb[2] % dst->nb[1] != 0) {
            return false;
        }
        if (src0->ne[2] > UINT16_MAX || ncols > UINT16_MAX) {
            return false;
        }
        return true;
    } else {
        // For wide dense batches (N > 128), or small matrices at N > 64 whose FP16 dequant fits in L2,
        // one vectorized dequantize_block_iq1_m<half> pass amortized across cuBLAS/hipBLAS FP16 GEMM wins.
        if (ncols > 128 || (ncols > 64 && src0->ne[1] * src0->ne[0] < 2048LL * 1024)) {
            return false;
        }
        if (src1->ne[2] * src1->ne[3] > UINT16_MAX) {
            return false;
        }
        if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
            return false;
        }
        return true;
    }
}

size_t ggml_cuda_mul_mat_f_iq1m_pool_size(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    if (ids) {
        const int64_t ne_get_rows = src1->ne[2] * ids->ne[0];
        return 2 * ggml_cuda_pool_alloc_size(ne_get_rows * sizeof(int32_t)) +
               ggml_cuda_pool_alloc_size((src0->ne[2] + 1) * sizeof(int32_t));
    }

    const int64_t batch_z = src1->ne[2] * src1->ne[3];
    const iq1m_launch_plan plan = iq1m_make_plan(cc, nsm, src0->ne[1], src0->ne[0], src1->ne[1], batch_z, false);
    GGML_UNUSED(dst);
    return plan.scratch_elems > 0 ? ggml_cuda_pool_alloc_size(plan.scratch_elems * sizeof(float)) : 0;
}

void ggml_cuda_mul_mat_f_iq1m(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    GGML_ASSERT(src0->type == GGML_TYPE_IQ1_M);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int id        = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[id].cc;
    const int nsm       = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    cudaStream_t stream = ctx.stream();

    const block_iq1_m * x = (const block_iq1_m *) src0->data;
    const float       * y = (const float       *) src1->data;
    float             * d = (float             *)  dst->data;

    const int64_t s01 = nb01 / sizeof(block_iq1_m);
    const int64_t s02 = nb02 / sizeof(block_iq1_m);
    const int64_t s03 = nb03 / sizeof(block_iq1_m);
    const int64_t s11 = nb11 / sizeof(float);
    const int64_t s12 = nb12 / sizeof(float);
    const int64_t s13 = nb13 / sizeof(float);
    const int64_t s1  = nb1  / sizeof(float);
    const int64_t s2  = nb2  / sizeof(float);
    const int64_t s3  = nb3  / sizeof(float);

    if (ids) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
        const int64_t n_experts     = ne02;
        const int64_t n_tokens      = ne12;
        const int64_t n_expert_used = ids->ne[0];
        const int64_t ne_get_rows   = n_tokens * n_expert_used;
        const int     si1           = (int) (ids->nb[1] / sizeof(int32_t));
        const int     sis1          = (int) (nb12 / nb11);

        ggml_cuda_pool_alloc<int32_t> ids_src_dev(ctx.pool(), ne_get_rows);
        ggml_cuda_pool_alloc<int32_t> ids_dst_dev(ctx.pool(), ne_get_rows);
        ggml_cuda_pool_alloc<int32_t> expert_bounds_dev(ctx.pool(), n_experts + 1);

        ggml_cuda_launch_mm_ids_helper(
            (const int32_t *) ids->data, ids_src_dev.get(), ids_dst_dev.get(), expert_bounds_dev.get(),
            (int) n_experts, (int) n_tokens, (int) n_expert_used, (int) ne11, si1, sis1, stream);
        CUDA_CHECK(cudaGetLastError());

        const iq1m_launch_plan plan = iq1m_make_plan(
            cc, nsm, ne01, ne00, n_tokens, 1, true, n_experts, n_expert_used);

        launch_iq1m_mmf_switch_bn<float, true>(
            plan.bn, warp_size,
            x, y, ids_src_dev.get(), ids_dst_dev.get(), expert_bounds_dev.get(), d, nullptr,
            (int) ne01, (int) (ne00 / QK_K), (int) n_tokens, (int) n_experts, (int) n_expert_used,
            s01, s12, s2,
            s02, s11, s1,
            s03, s13, s3,
            1, 1, 1, 1, 1, stream);
        return;
    }

    const int64_t batch_z = ne12 * ne13;
    const iq1m_launch_plan plan = iq1m_make_plan(cc, nsm, ne01, ne00, ne11, batch_z, false);

    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    if (plan.scratch_elems > 0) {
        partial.alloc(plan.scratch_elems);
    }

    launch_iq1m_mmf_switch_bn<float, false>(
        plan.bn, warp_size,
        x, y, nullptr, nullptr, nullptr, d, partial.get(),
        (int) ne01, (int) (ne00 / QK_K), (int) ne11, 1, 1,
        s01, s11, s1,
        s02, s12, s2,
        s03, s13, s3,
        (int) ne12, (int) (ne12 / ne02), (int) (ne13 / ne03),
        (int) batch_z, plan.split_k, stream);
}

size_t ggml_cuda_moe_stream_mm_iq1m_scratch_bytes(int device, int64_t nrows, int64_t ncols, int64_t n) {
    const int cc  = ggml_cuda_info().devices[device].cc;
    const int nsm = ggml_cuda_info().devices[device].nsm;
    if (!ggml_cuda_mmf_iq1m_supported(cc) || ncols % QK_K != 0 || n <= 0) {
        return 0;
    }
    const iq1m_launch_plan plan = iq1m_make_plan(cc, nsm, nrows, ncols, n, 1, false);
    return plan.scratch_elems > 0 ? ggml_cuda_pool_alloc_size(plan.scratch_elems * sizeof(float)) : 0;
}

size_t ggml_cuda_moe_stream_mm_iq1m_pool_size(int device, int64_t nrows, int64_t ncols, int64_t max_columns) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!ggml_cuda_mmf_iq1m_supported(cc) || ncols % QK_K != 0) {
        return 0;
    }
    size_t max_bytes = 0;
    for (int64_t n = 1; n <= max_columns; ++n) {
        max_bytes = std::max(max_bytes, ggml_cuda_moe_stream_mm_iq1m_scratch_bytes(device, nrows, ncols, n));
    }
    return max_bytes;
}

bool ggml_cuda_moe_stream_mm_iq1m(
        ggml_backend_cuda_context & ctx,
        const void * w, int64_t nrows, int64_t ncols,
        const half * y_f16, int64_t n, float * dst, cudaStream_t stream) {
    const int id        = ctx.device;
    const int cc        = ggml_cuda_info().devices[id].cc;
    const int nsm       = ggml_cuda_info().devices[id].nsm;
    const int warp_size = ggml_cuda_info().devices[id].warp_size;

    if (!ggml_cuda_mmf_iq1m_supported(cc) || ncols % QK_K != 0 || nrows > INT_MAX || ncols > INT_MAX || n > INT_MAX) {
        return false;
    }
    if ((uintptr_t) w % sizeof(uint32_t) != 0 || (uintptr_t) y_f16 % sizeof(uint4) != 0) {
        return false;
    }

    const iq1m_launch_plan plan = iq1m_make_plan(cc, nsm, nrows, ncols, n, 1, false);
    ggml_cuda_pool_alloc<float> partial(ctx.pool());
    if (plan.scratch_elems > 0) {
        partial.alloc(plan.scratch_elems);
    }

    launch_iq1m_mmf_switch_bn<half, false>(
        plan.bn, warp_size,
        (const block_iq1_m *) w, y_f16, nullptr, nullptr, nullptr, dst, partial.get(),
        (int) nrows, (int) (ncols / QK_K), (int) n, 1, 1,
        ncols / QK_K, ncols, nrows,
        0, 0, 0,
        0, 0, 0,
        1, 1, 1, 1, plan.split_k, stream);
    return cudaGetLastError() == cudaSuccess;
}
