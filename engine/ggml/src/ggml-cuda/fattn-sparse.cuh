#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

static constexpr size_t GGML_CUDA_FA_SPARSE_MAX_BYTES = 256ull * 1024ull * 1024ull;

// Returns the finite-entry upper bound n_kv_max when sparse execution applies, or 0 for dense execution.
static inline int32_t ggml_cuda_flash_attn_sparse_n_kv_max(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    if (!mask || mask->ne[2] != 1) {
        return 0;
    }
    const enum ggml_flash_attn_mask_mode mask_mode = ggml_flash_attn_ext_get_mask_mode(dst);
    if (mask_mode == GGML_FLASH_ATTN_MASK_SPARSE_IDX) {
        if (mask->type != GGML_TYPE_I32 || mask->ne[0] < 1 || Q->ne[1] <= 0 || mask->ne[3] <= 0) {
            return 0;
        }
        int64_t sp_cap = mask->ne[0];
        const ggml_tensor * prefix_vis = dst->src[5];
        if (prefix_vis != nullptr) {
            const int32_t prefix_offset = ggml_flash_attn_ext_get_sparse_prefix_offset(dst);
            const int32_t prefix_max    = ggml_flash_attn_ext_get_sparse_prefix_max(dst);
            if (prefix_vis->type != GGML_TYPE_I32 || !ggml_is_contiguous(prefix_vis) ||
                    prefix_vis->ne[0] != 1 || prefix_vis->ne[1] < Q->ne[1] || prefix_vis->ne[2] != 1 ||
                    (prefix_vis->ne[3] != 1 && prefix_vis->ne[3] != mask->ne[3]) ||
                    prefix_offset < 0 || prefix_max < 0 ||
                    (int64_t) prefix_offset + (int64_t) prefix_max > K->ne[1]) {
                return 0;
            }
            sp_cap += (int64_t) prefix_max;
        }
        if (sp_cap > INT32_MAX) {
            return 0;
        }
        int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
        if (n_kv_max <= 0 || n_kv_max > sp_cap) {
            n_kv_max = (int32_t) sp_cap;
        }
        const int64_t sp_stride = GGML_PAD((int64_t) n_kv_max, 128);
        const size_t  one_row_bytes = size_t(32 + sp_stride) * sizeof(int32_t);
        if (one_row_bytes > GGML_CUDA_FA_SPARSE_MAX_BYTES) {
            return 0;
        }
        return n_kv_max;
    }
    if (mask_mode != GGML_FLASH_ATTN_MASK_DENSE || mask->type != GGML_TYPE_F16) {
        return 0;
    }
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t kv       = K->ne[1];
    if (n_kv_max <= 0 || kv < ggml_flash_attn_sparse_min_kv(n_kv_max)) {
        return 0;
    }
    const int64_t sp_stride = GGML_PAD((int64_t) n_kv_max, 128);
    const int64_t n_rows    = Q->ne[1] * mask->ne[3];
    if (n_rows <= 0) {
        return 0;
    }
    const int64_t count_ints = GGML_PAD(n_rows, 32);
    const size_t  idx_bytes  = size_t(count_ints + n_rows * sp_stride) * sizeof(int32_t);
    const size_t  mask_bytes = size_t(n_rows * sp_stride) * sizeof(half);
    if (idx_bytes + mask_bytes > GGML_CUDA_FA_SPARSE_MAX_BYTES) {
        return 0;
    }
    return n_kv_max;
}

void ggml_cuda_flash_attn_sparse_compact(
        const ggml_tensor * Q,
        const ggml_tensor * K,
        const ggml_tensor * mask,
        const ggml_tensor * prefix_vis,
        int32_t             prefix_offset,
        int32_t             prefix_max,
        int32_t           * sp_buf,
        half              * sp_mask,
        int32_t             n_kv_max,
        int32_t             sp_stride,
        cudaStream_t        stream);

static inline bool ggml_cuda_flash_attn_sparse_type_can_gather(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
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
}

static inline bool ggml_cuda_flash_attn_sparse_can_gather_kv(
        const ggml_tensor * Q,
        const ggml_tensor * K,
        const ggml_tensor * V,
        const ggml_tensor * mask,
        const int32_t       n_kv_max,
        const bool          V_is_K_view) {
    if (!ggml_cuda_flash_attn_sparse_type_can_gather(K->type)) {
        return false;
    }
    if (!V_is_K_view && !ggml_cuda_flash_attn_sparse_type_can_gather(V->type)) {
        return false;
    }
    if (K->ne[3] != Q->ne[3] || (!V_is_K_view && V->ne[3] != K->ne[3])) {
        return false;
    }
    if (mask->ne[3] != 1 && mask->ne[3] != K->ne[3]) {
        return false;
    }
    if (K->ne[0] % 2 != 0 || (!V_is_K_view && V->ne[0] % 2 != 0)) {
        return false;
    }
    const size_t ts_k = ggml_type_size(K->type);
    if (K->nb[0] != ts_k || K->nb[1] % ts_k != 0 || K->nb[2] % ts_k != 0 || K->nb[3] % ts_k != 0) {
        return false;
    }
    if (!V_is_K_view) {
        const size_t ts_v = ggml_type_size(V->type);
        if (V->nb[0] != ts_v || V->nb[1] % ts_v != 0 || V->nb[2] % ts_v != 0 || V->nb[3] % ts_v != 0) {
            return false;
        }
    }
    const int64_t gathered_kv = Q->ne[1] * (int64_t) n_kv_max;
    if (gathered_kv <= 0 || gathered_kv > INT32_MAX) {
        return false;
    }
    if ((int64_t) n_kv_max * K->ne[2] > INT32_MAX || (!V_is_K_view && (int64_t) n_kv_max * V->ne[2] > INT32_MAX)) {
        return false;
    }
    // Head-inner gathered layout [D, ne12, gathered_kv, ne13] keeps nb12 = D*2 and nb11 = ne12*D*2 in int32_t.
    if ((int64_t) K->ne[2] * K->ne[0] * (int64_t) sizeof(half) > INT32_MAX ||
        (!V_is_K_view && (int64_t) V->ne[2] * V->ne[0] * (int64_t) sizeof(half) > INT32_MAX)) {
        return false;
    }
    if (gathered_kv * 2 > K->ne[1]) {
        return false;
    }
    // Require enough skipped K/V conversion work to amortize indexed gather and index remap.
    // - On CUDA: contiguous Q8_0 uses a fast shared-memory half2 converter (dequantize_block_q8_0_f16),
    //   so Q8_0 needs >= 6M saved elements (12 MiB F16) to win cleanly across Blackwell/Ampere;
    //   the remaining types win from >= 512K saved elements (1 MiB F16).
    // - On HIP/ROCm: large L3/Infinity Cache (64 MiB on RDNA4) keeps full conversion fast until
    //   the skipped F16 output reaches >= 16M elements (32 MiB F16), above which gather wins
    //   consistently across Q4_0/Q8_0/BF16/F32 and single/multi-query shapes.
    const int64_t saved_rows = K->ne[1] - gathered_kv;
    const int64_t row_el     = K->ne[0] * K->ne[2] + (V_is_K_view ? 0 : V->ne[0] * V->ne[2]);
    const bool    has_q8_0   = K->type == GGML_TYPE_Q8_0 || (!V_is_K_view && V->type == GGML_TYPE_Q8_0);
#ifdef GGML_USE_HIP
    GGML_UNUSED(has_q8_0);
    const int64_t min_saved  = 16LL << 20;
#else
    const int64_t min_saved  = has_q8_0 ? (6LL << 20) : (512LL << 10);
#endif
    if (row_el <= 0 || K->ne[3] <= 0) {
        return false;
    }
    if (row_el >= min_saved || K->ne[3] >= min_saved) {
        return saved_rows > 0;
    }
    const int64_t batch_row_el = row_el * K->ne[3];
    return saved_rows >= (min_saved + batch_row_el - 1) / batch_row_el;
}

void ggml_cuda_flash_attn_sparse_gather_to_fp16(
        const ggml_tensor * K,
        const ggml_tensor * V,
        const int32_t     * sp_buf,
        half              * dst_K,
        half              * dst_V,
        int64_t             ne01,
        int64_t             mask_ne3,
        int32_t             n_kv_max,
        int32_t             sp_stride,
        int32_t             count_ints,
        cudaStream_t        stream);

void ggml_cuda_flash_attn_sparse_remap_indices(
        int32_t    * sp_buf,
        int64_t      ne01,
        int64_t      mask_ne3,
        int32_t      n_kv_max,
        int32_t      sp_stride,
        int32_t      count_ints,
        cudaStream_t stream);

void ggml_cuda_flash_attn_ext_sparse_fallback(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Stream-K fixup kernels matching the L2-friendly (sequence, z_KV, jt, zt_gqa, k) sparse grid ordering.
template<int D, int ncols1, int ncols2>
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_uniform_sparse(
        float * __restrict__ dst,
        const float2 * __restrict__ dst_fixup,
        const int ne01, const int ne02,
        const int ne12, const int nblocks_stream_k,
        const int gqa_ratio,
        const int blocks_per_tile,
        const uint3 fd_iter_j_z_ne12,
        const uint3 fd_iter_j_z,
        const uint3 fd_iter_z) {
    constexpr int ncols = ncols1*ncols2;

    const int tile_idx = blockIdx.x;
    const int j        = blockIdx.y;
    const int c        = blockIdx.z;
    const int jc       = j*ncols2 + c;
    const int tid      = threadIdx.x;

    const int b_first = tile_idx * blocks_per_tile;
    const int b_last  = b_first + blocks_per_tile - 1;

    const float * dst_fixup_data = ((const float *) dst_fixup) + nblocks_stream_k*(2*2*ncols);

    const uint2 dm0 = fast_div_modulo(tile_idx, fd_iter_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y,    fd_iter_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y,    fd_iter_z);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int jt       = dm2.x;
    const int zt_gqa   = dm2.y;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2;

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[b_last*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    for (int bidx = b_last - 1; bidx >= b_first; --bidx) {
        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];
        const float2 tmp = dst_fixup[(nblocks_stream_k + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;
    }

    *dst = rowsum == 0.0f ? 0.0f : (dst_val / rowsum);
}

template <int D, int ncols1, int ncols2>
__launch_bounds__(D, 1)
static __global__ void flash_attn_stream_k_fixup_general_sparse(
        float * __restrict__ dst,
        const float2 * __restrict__ dst_fixup,
        const int ne01, const int ne02,
        const int gqa_ratio,
        const int total_work,
        const uint3 fd_iter_k_j_z_ne12,
        const uint3 fd_iter_k_j_z,
        const uint3 fd_iter_k_z,
        const uint3 fd_iter_k) {
    constexpr int ncols = ncols1*ncols2;

    const int bidx0 = blockIdx.x;
    const int j     = blockIdx.y;
    const int c     = blockIdx.z;
    const int jc    = j*ncols2 + c;
    const int tid   = threadIdx.x;

    const float * dst_fixup_data = ((const float *) dst_fixup) + gridDim.x*(2*2*ncols);

    const int kbc0      = int64_t(bidx0 + 0)*total_work / gridDim.x;
    const int kbc0_stop = int64_t(bidx0 + 1)*total_work / gridDim.x;

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, fd_iter_k) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, fd_iter_k) == fastdiv(kbc0_stop, fd_iter_k) && fastmodulo(kbc0_stop, fd_iter_k) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    const uint2 dm0 = fast_div_modulo(kbc0,  fd_iter_k_j_z_ne12);
    const uint2 dm1 = fast_div_modulo(dm0.y, fd_iter_k_j_z);
    const uint2 dm2 = fast_div_modulo(dm1.y, fd_iter_k_z);
    const uint2 dm3 = fast_div_modulo(dm2.y, fd_iter_k);

    const int sequence = dm0.x;
    const int z_KV     = dm1.x;
    const int jt       = dm2.x;
    const int zt_gqa   = dm3.x;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2;

    if (jt*ncols1 + j >= ne01 || zt_gqa*ncols2 + c >= gqa_ratio) {
        return;
    }

    dst += sequence*ne02*ne01*D + jt*ne02*(ncols1*D) + zt_Q*D + (j*ne02 + c)*D + tid;

    float dst_val = *dst;
    float max_val;
    float rowsum;
    {
        const float2 tmp = dst_fixup[bidx0*ncols + jc];
        max_val = tmp.x;
        rowsum  = tmp.y;
    }

    const int tile_kbc0 = fastdiv(kbc0, fd_iter_k);
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while (true) {
        const int kbc = int64_t(bidx)*total_work / gridDim.x;
        if (kbc == kbc_stop) {
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        const float dst_add = dst_fixup_data[bidx*ncols*D + jc*D + tid];
        const float2 tmp = dst_fixup[(gridDim.x + bidx)*ncols + jc];

        const float max_val_new = fmaxf(max_val, tmp.x);

        const float diff_val = max_val - max_val_new;
        const float diff_add = tmp.x   - max_val_new;

        const float scale_val = diff_val >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_val) : 0.0f;
        const float scale_add = diff_add >= SOFTMAX_FTZ_THRESHOLD ? expf(diff_add) : 0.0f;

        dst_val = scale_val*dst_val + scale_add*dst_add;
        rowsum  = scale_val*rowsum  + scale_add*tmp.y;

        max_val = max_val_new;

        if (fastmodulo(kbc, fd_iter_k) == 0 || fastdiv(kbc, fd_iter_k) < tile_kbc0) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    *dst = rowsum == 0.0f ? 0.0f : (dst_val / rowsum);
}

template <int DV, int ncols1, int ncols2>
void launch_fattn_sparse_mma(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const int nwarps,
    const size_t nbytes_shared, const int nbatch_fa, const int warp_size = WARP_SIZE
) {
    constexpr int ncols = ncols1 * ncols2;
    static_assert(ncols1 == 1, "sparse MMA requires ncols1 == 1");

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    ggml_tensor * KQV = dst;

    const bool V_is_K_view = ggml_cuda_fattn_v_is_k_view(K, V);

    const bool is_sparse_idx = mask && ggml_flash_attn_ext_get_mask_mode(dst) == GGML_FLASH_ATTN_MASK_SPARSE_IDX;
    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);
    GGML_ASSERT(mask && (is_sparse_idx ? mask->type == GGML_TYPE_I32 : mask->type == GGML_TYPE_F16) && mask->ne[2] == 1);

    const int32_t n_kv_max   = ggml_cuda_flash_attn_sparse_n_kv_max(dst);
    GGML_ASSERT(n_kv_max > 0);
    const int32_t sp_stride  = (int32_t) GGML_PAD((int64_t) n_kv_max, 128);
    const int64_t n_rows     = Q->ne[1] * mask->ne[3];
    const int64_t count_ints = GGML_PAD(n_rows, 32);
    const size_t  sp_buf_el  = size_t(count_ints + n_rows * sp_stride);
    const size_t  sp_mask_el = is_sparse_idx ? 0 : size_t(n_rows * sp_stride);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    size_t * pool_size_query = ggml_cuda_fattn_pool_size_query;
    auto counted = [pool_size_query](size_t bytes) {
        *pool_size_query += ggml_cuda_pool_alloc_size(bytes);
    };

    ggml_cuda_pool_alloc<half>    K_f16_full(pool);
    ggml_cuda_pool_alloc<half>    V_f16_full(pool);
    ggml_cuda_pool_alloc<int32_t> sp_buf(pool);
    ggml_cuda_pool_alloc<half>    sp_mask(pool);
    ggml_cuda_pool_alloc<half>    K_f16_gather(pool);
    ggml_cuda_pool_alloc<half>    V_f16_gather(pool);
    ggml_cuda_pool_alloc<float2>  dst_tmp_meta(pool);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    const bool gather_kv = ggml_cuda_flash_attn_sparse_can_gather_kv(Q, K, V, mask, n_kv_max, V_is_K_view);
    if (gather_kv) {
        if (pool_size_query) {
            counted(sp_buf_el * sizeof(int32_t));
            if (!is_sparse_idx) {
                counted(sp_mask_el * sizeof(half));
            }
        } else {
            sp_buf.alloc(sp_buf_el);
            if (!is_sparse_idx) {
                sp_mask.alloc(sp_mask_el);
            }
            ggml_cuda_flash_attn_sparse_compact(
                    Q, K, mask,
                    is_sparse_idx ? dst->src[5] : nullptr,
                    is_sparse_idx ? ggml_flash_attn_ext_get_sparse_prefix_offset(dst) : 0,
                    is_sparse_idx ? ggml_flash_attn_ext_get_sparse_prefix_max(dst) : 0,
                    sp_buf.ptr, is_sparse_idx ? nullptr : sp_mask.ptr, n_kv_max, sp_stride, main_stream);
        }

        const int64_t gathered_kv = Q->ne[1] * (int64_t) n_kv_max;
        const size_t  k_el        = (size_t) K->ne[0] * (size_t) gathered_kv * (size_t) K->ne[2] * (size_t) K->ne[3];
        if (pool_size_query) {
            counted(k_el * sizeof(half));
            if (!V_is_K_view) {
                const size_t v_el = (size_t) V->ne[0] * (size_t) gathered_kv * (size_t) V->ne[2] * (size_t) V->ne[3];
                counted(v_el * sizeof(half));
            }
        } else {
            K_f16_gather.alloc(k_el);
            // Head-inner layout [D, ne12, gathered_kv, ne13] keeps nb12 and nb12*z_KV tiny (<= nb11 <= INT32_MAX)
            // while row indexing uses int64_t(sp_idx)*stride_K, avoiding 32-bit head-stride overflow without
            // widening fattn_kernel_t's int32_t nb12/nb22 arguments.
            nb12   = K->ne[0] * sizeof(half);
            nb11   = (size_t) K->ne[2] * nb12;
            nb13   = (size_t) gathered_kv * nb11;
            K_data = (const char *) K_f16_gather.ptr;

            if (V_is_K_view) {
                ggml_cuda_flash_attn_sparse_gather_to_fp16(
                        K, nullptr, sp_buf.ptr, K_f16_gather.ptr, nullptr,
                        Q->ne[1], mask->ne[3], n_kv_max, sp_stride, (int32_t) count_ints, main_stream);
                V_data = K_data;
                nb21   = nb11;
                nb22   = nb12;
                nb23   = nb13;
            } else {
                const size_t v_el = (size_t) V->ne[0] * (size_t) gathered_kv * (size_t) V->ne[2] * (size_t) V->ne[3];
                V_f16_gather.alloc(v_el);
                if (K->type == V->type && K->ne[0] == V->ne[0] && K->ne[2] == V->ne[2]) {
                    ggml_cuda_flash_attn_sparse_gather_to_fp16(
                            K, V, sp_buf.ptr, K_f16_gather.ptr, V_f16_gather.ptr,
                            Q->ne[1], mask->ne[3], n_kv_max, sp_stride, (int32_t) count_ints, main_stream);
                } else {
                    ggml_cuda_flash_attn_sparse_gather_to_fp16(
                            K, nullptr, sp_buf.ptr, K_f16_gather.ptr, nullptr,
                            Q->ne[1], mask->ne[3], n_kv_max, sp_stride, (int32_t) count_ints, main_stream);
                    ggml_cuda_flash_attn_sparse_gather_to_fp16(
                            V, nullptr, sp_buf.ptr, V_f16_gather.ptr, nullptr,
                            Q->ne[1], mask->ne[3], n_kv_max, sp_stride, (int32_t) count_ints, main_stream);
                }
                nb22   = V->ne[0] * sizeof(half);
                nb21   = (size_t) V->ne[2] * nb22;
                nb23   = (size_t) gathered_kv * nb21;
                V_data = (const char *) V_f16_gather.ptr;
            }

            ggml_cuda_flash_attn_sparse_remap_indices(
                    sp_buf.ptr, Q->ne[1], mask->ne[3], n_kv_max, sp_stride, (int32_t) count_ints, main_stream);
        }
    } else {
        if (K->type != GGML_TYPE_F16 && pool_size_query) {
            counted(ggml_nelements(K)*sizeof(half));
        } else if (K->type != GGML_TYPE_F16) {
            const size_t bs = ggml_blck_size(K->type);
            const size_t ts = ggml_type_size(K->type);

            K_f16_full.alloc(ggml_nelements(K));
            if (ggml_is_contiguously_allocated(K)) {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
                to_fp16(K_data, K_f16_full.ptr, ggml_nelements(K), main_stream);
                nb11 = nb11*bs*sizeof(half)/ts;
                nb12 = nb12*bs*sizeof(half)/ts;
                nb13 = nb13*bs*sizeof(half)/ts;
            } else {
                GGML_ASSERT(K->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
                to_fp16(K_data, K_f16_full.ptr, K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                        nb11 / ts, nb12 / ts, nb13 / ts, main_stream);
                nb11 = K->ne[0] * sizeof(half);
                nb12 = K->ne[1] * nb11;
                nb13 = K->ne[2] * nb12;
            }
            K_data = (char *) K_f16_full.ptr;
        }

        if (V->type != GGML_TYPE_F16) {
            if (V_is_K_view) {
                V_data = K_data;
                nb21   = nb11;
                nb22   = nb12;
                nb23   = nb13;
            } else if (pool_size_query) {
                counted(ggml_nelements(V)*sizeof(half));
            } else {
                const size_t bs = ggml_blck_size(V->type);
                const size_t ts = ggml_type_size(V->type);

                V_f16_full.alloc(ggml_nelements(V));
                if (ggml_is_contiguously_allocated(V)) {
                    to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                    to_fp16(V_data, V_f16_full.ptr, ggml_nelements(V), main_stream);
                    nb21 = nb21*bs*sizeof(half)/ts;
                    nb22 = nb22*bs*sizeof(half)/ts;
                    nb23 = nb23*bs*sizeof(half)/ts;
                } else {
                    GGML_ASSERT(V->nb[0] == ts);
                    to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                    to_fp16(V_data, V_f16_full.ptr, V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                            nb21 / ts, nb22 / ts, nb23 / ts, main_stream);
                    nb21 = V->ne[0] * sizeof(half);
                    nb22 = V->ne[1] * nb21;
                    nb23 = V->ne[2] * nb22;
                }
                V_data = (char *) V_f16_full.ptr;
            }
        }

        if (pool_size_query) {
            counted(sp_buf_el * sizeof(int32_t));
            if (!is_sparse_idx) {
                counted(sp_mask_el * sizeof(half));
            }
        } else {
            sp_buf.alloc(sp_buf_el);
            if (!is_sparse_idx) {
                sp_mask.alloc(sp_mask_el);
            }
            ggml_cuda_flash_attn_sparse_compact(
                    Q, K, mask,
                    is_sparse_idx ? dst->src[5] : nullptr,
                    is_sparse_idx ? ggml_flash_attn_ext_get_sparse_prefix_offset(dst) : 0,
                    is_sparse_idx ? ggml_flash_attn_ext_get_sparse_prefix_max(dst) : 0,
                    sp_buf.ptr, is_sparse_idx ? nullptr : sp_mask.ptr, n_kv_max, sp_stride, main_stream);
        }
    }

    const int ntiles_x     = (int) Q->ne[1];
    const int gqa_ratio    = (int) (Q->ne[2] / K->ne[2]);
    const int ntiles_z_gqa = (gqa_ratio + ncols2 - 1) / ncols2;
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * (int) K->ne[2] * (int) Q->ne[3];
    const int ntiles_KV    = (n_kv_max + nbatch_fa - 1) / nbatch_fa;

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);

    // On RDNA4, dev.nsm reports WGPs (2 CUs/WGP) while occupancy is per-CU; scale to 2*nsm CUs,
    // use tile-parallel when ntiles_z_gqa == 1 and wave efficiency >= 75%, and retain Stream-K
    // when ntiles_z_gqa > 1 to preserve L1/L2 reuse of sparse KV rows across head groups.
    const int ncu = GGML_CUDA_CC_IS_RDNA4(cc) ? 2 * nsm : nsm;
    const int max_blocks = max_blocks_per_sm * ncu;
    const int tiles_nwaves = (ntiles_dst + max_blocks - 1) / max_blocks;
    const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks * tiles_nwaves);

    const bool use_stream_k = (!GGML_CUDA_CC_IS_RDNA4(cc) && (cc >= GGML_CUDA_CC_ADA_LOVELACE || amd_wmma_available(cc))) ||
                              (GGML_CUDA_CC_IS_RDNA4(cc) && ntiles_z_gqa > 1) ||
                              tiles_efficiency_percent < 75;

    dim3 blocks_num(ntiles_dst, 1, 1);
    if (use_stream_k) {
        // Balance main-loop KV work (KV / bpt) against serial Stream-K fixup reduction (2 * bpt):
        // optimal splits per output tile is bpt_opt = sqrt(KV / 2) = sqrt((nbatch_fa / 2) * ntiles_KV),
        // strictly monotonic in ntiles_KV and ntiles_dst, GPU-size independent, and invariant to nbatch_fa.
        const int ntiles_KV_sk = GGML_CUDA_CC_IS_NVIDIA(cc)
            ? std::min(ntiles_KV, std::max(1, (int) std::sqrt((double) (nbatch_fa / 2) * (double) ntiles_KV)))
            : ntiles_KV;
        const int max_blocks_sk = (GGML_CUDA_CC_IS_RDNA4(cc) && ntiles_dst < ncu)
            ? std::min(max_blocks, ncu)
            : max_blocks;
        const int nblocks_stream_k_raw = std::min(max_blocks_sk, ntiles_KV_sk * ntiles_dst);
        const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
        const int max_efficiency_loss_percent = 5;
        const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
            ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
            : 100;
        const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
            ? nblocks_stream_k_rounded
            : nblocks_stream_k_raw;
        blocks_num.x = nblocks_stream_k;
    }

    if (ntiles_dst % blocks_num.x != 0) {
        if (pool_size_query) {
            counted(size_t(blocks_num.x) * ncols * (2 + DV/2) * sizeof(float2));
        } else {
            dst_tmp_meta.alloc(size_t(blocks_num.x) * ncols * (2 + DV/2));
        }
    }

    if (pool_size_query) {
        return;
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = (uint32_t) Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const uint3 ne01 = init_fastdiv_values((uint32_t) Q->ne[1]);

    const int32_t sp_mask_nb31 = sp_stride * (int32_t) sizeof(half);
    const int64_t sp_mask_nb33 = (int64_t) Q->ne[1] * sp_mask_nb31;

    const fattn_rel_bias_args rb = {};
    GGML_ASSERT(block_dim.x % warp_size == 0);
    fattn_kernel<<<blocks_num, block_dim, nbytes_shared, main_stream>>>(
        (const char *) Q->data,
        K_data,
        V_data,
        (const char *) (is_sparse_idx ? nullptr : sp_mask.ptr),
        sinks ? ((const char *) sinks->data) : nullptr,
        sp_buf.ptr,
        (float *) KQV->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01, Q->ne[2], Q->ne[3], Q->nb[1], Q->nb[2], Q->nb[3],
        K->ne[0], n_kv_max, K->ne[2], K->ne[3], nb11, nb12, nb13,
        nb21, nb22, nb23,
        Q->ne[1], 1, mask->ne[3],
        sp_mask_nb31, sp_mask_nb33, sp_mask_nb33,
        rb
    );
    CUDA_CHECK(cudaGetLastError());

    if ((int) blocks_num.x % ntiles_dst == 0 && (int) blocks_num.x > ntiles_dst) {
        const int nblocks_sk = (int) blocks_num.x;
        const int bpt        = nblocks_sk / ntiles_dst;

        const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
        const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
        const uint3 fd2 = init_fastdiv_values(ntiles_z_gqa);

        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine = {(unsigned) ntiles_dst, ncols1, ncols2};

        flash_attn_stream_k_fixup_uniform_sparse<DV, ncols1, ncols2>
            <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
            ((float *) KQV->data, dst_tmp_meta.ptr,
             Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
             gqa_ratio, bpt, fd0, fd1, fd2);
    } else if (ntiles_dst % blocks_num.x != 0) {
        const int total_work = ntiles_KV * ntiles_dst;

        const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
        const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
        const uint3 fd_k_z        = init_fastdiv_values(ntiles_KV * ntiles_z_gqa);
        const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine = {blocks_num.x, ncols1, ncols2};

        flash_attn_stream_k_fixup_general_sparse<DV, ncols1, ncols2>
            <<<blocks_num_combine, block_dim_combine, 0, main_stream>>>
            ((float *) KQV->data, dst_tmp_meta.ptr,
             Q->ne[1], Q->ne[2], gqa_ratio, total_work,
             fd_k_j_z_ne12, fd_k_j_z, fd_k_z, fd_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

#define DECL_FATTN_MMA_F16_SPARSE_CASE(DKQ, DV, ncols1, ncols2)                    \
    template void ggml_cuda_flash_attn_ext_mma_f16_sparse_case                     \
    <DKQ, DV, ncols1, ncols2>(ggml_backend_cuda_context & ctx, ggml_tensor * dst)

template <int DKQ, int DV, int ncols1, int ncols2>
void ggml_cuda_flash_attn_ext_mma_f16_sparse_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if !defined(GGML_USE_HIP)
extern DECL_FATTN_MMA_F16_SPARSE_CASE( 64,  64, 1,  8);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(128, 128, 1,  8);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(256, 256, 1,  8);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(512, 512, 1,  8);
#endif
extern DECL_FATTN_MMA_F16_SPARSE_CASE( 64,  64, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(128, 128, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(256, 256, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(512, 512, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(512, 512, 1, 32);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(576, 512, 1, 16);
extern DECL_FATTN_MMA_F16_SPARSE_CASE(576, 512, 1, 32);
