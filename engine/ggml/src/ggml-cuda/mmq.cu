#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_q_case<GGML_TYPE_IQ1_M>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

size_t ggml_cuda_mul_mat_q_fixup_pool_size() {
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    // the stream-k fixup of mul_mat_q_case keeps at most one tile per SM
    return ggml_cuda_pool_alloc_size(size_t(nsm) * get_mmq_x_max_host(cc) * get_mmq_y_host(cc) * sizeof(float));
}

static size_t ggml_cuda_mul_mat_q_scratch_pool_size_switch_type(
        const ggml_type type, const int id, const mmq_plan_input & in) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q1_0>(id, in);
        case GGML_TYPE_Q2_0:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q2_0>(id, in);
        case GGML_TYPE_Q4_0:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q4_0>(id, in);
        case GGML_TYPE_Q4_1:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q4_1>(id, in);
        case GGML_TYPE_Q5_0:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q5_0>(id, in);
        case GGML_TYPE_Q5_1:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q5_1>(id, in);
        case GGML_TYPE_Q8_0:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q8_0>(id, in);
        case GGML_TYPE_MXFP4:   return mul_mat_q_scratch_pool_size<GGML_TYPE_MXFP4>(id, in);
        case GGML_TYPE_NVFP4:   return mul_mat_q_scratch_pool_size<GGML_TYPE_NVFP4>(id, in);
        case GGML_TYPE_Q2_K:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q2_K>(id, in);
        case GGML_TYPE_Q3_K:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q3_K>(id, in);
        case GGML_TYPE_Q4_K:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q4_K>(id, in);
        case GGML_TYPE_Q5_K:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q5_K>(id, in);
        case GGML_TYPE_Q6_K:    return mul_mat_q_scratch_pool_size<GGML_TYPE_Q6_K>(id, in);
        case GGML_TYPE_IQ2_XXS: return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ2_XXS>(id, in);
        case GGML_TYPE_IQ2_XS:  return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ2_XS>(id, in);
        case GGML_TYPE_IQ2_S:   return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ2_S>(id, in);
        case GGML_TYPE_IQ3_XXS: return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ3_XXS>(id, in);
        case GGML_TYPE_IQ3_S:   return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ3_S>(id, in);
        case GGML_TYPE_IQ1_S:   return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ1_S>(id, in);
        case GGML_TYPE_IQ1_M:   return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ1_M>(id, in);
        case GGML_TYPE_IQ4_XS:  return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ4_XS>(id, in);
        case GGML_TYPE_IQ4_NL:  return mul_mat_q_scratch_pool_size<GGML_TYPE_IQ4_NL>(id, in);
        default:
            return ggml_cuda_mul_mat_q_fixup_pool_size();
    }
}

static bool mmq_nvfp4_fast_tensors_compatible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!src0 || !src1 || src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 ||
        (dst && dst->type != GGML_TYPE_F32)) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] ||
        src0->nb[0] != sizeof(block_nvfp4) ||
        (src0->nb[1] % sizeof(block_nvfp4)) != 0 ||
        src1->nb[0] != sizeof(float) ||
        (src1->nb[1] % sizeof(float)) != 0 ||
        (dst && (dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0))) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1) {
        const int64_t s11 = (int64_t) (src1->nb[1] / sizeof(float));
        if (s11 != src1->ne[0] ||
            (int64_t) (src1->nb[2] / sizeof(float)) != src1->ne[1] * s11 ||
            (int64_t) (src1->nb[3] / sizeof(float)) != src1->ne[2] * src1->ne[1] * s11) {
            return false;
        }
        if (dst) {
            const int64_t s1 = (int64_t) (dst->nb[1] / sizeof(float));
            if (s1 != src0->ne[1] ||
                dst->nb[2] != (size_t) src1->ne[1] * dst->nb[1] ||
                dst->nb[3] != (size_t) src1->ne[2] * dst->nb[2]) {
                return false;
            }
        }
    }
    return true;
}

static mmq_plan_input mmq_build_plan_input(
        const int cc, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * dst) {
    return {
        src0->ne[0],
        src0->ne[1],
        ids ? ids->ne[0] * src1->ne[2] : src1->ne[1],
        ids ? src1->ne[2] : src1->ne[1],
        src0->ne[2],
        ids ? src0->ne[2] : src1->ne[2],
        src0->ne[3],
        ids ? 1 : src1->ne[3],
        (int64_t) src0->nb[1],
        mmq_use_stream_k(cc),
        ids != nullptr,
        src0->data,
        nullptr, // activation buffer is allocated from ctx.pool() (128-byte aligned)
        !ids && mmq_nvfp4_fast_tensors_compatible(src0, src1, dst),
        dst ? ggml_prec_get_src(dst, 1) : GGML_PREC_DEFAULT,
    };
}

size_t ggml_cuda_mul_mat_q_pool_size(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int     id          = ggml_cuda_get_device();
    const int     cc          = ggml_cuda_info().devices[id].cc;
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);

    const mmq_plan_input plan_in = mmq_build_plan_input(cc, src0, src1, ids, dst);

    if (!ids && src0->type == GGML_TYPE_NVFP4) {
        const mmq_launch_plan plan = mul_mat_q_plan<GGML_TYPE_NVFP4>(id, plan_in);
        if (plan.mode == MMQ_LAUNCH_NVFP4_FAST_2D || plan.mode == MMQ_LAUNCH_NVFP4_FAST_STREAM_K) {
            const size_t nvfp4_bytes = plan.act_pool_bytes + plan.scratch_pool_bytes;
            if (src0->data != nullptr && src1->ne[2] == 1 && src1->ne[3] == 1) {
                return nvfp4_bytes;
            }
            const int64_t rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
            const size_t std_act = ggml_cuda_pool_alloc_size(
                rows * ne10_padded * sizeof(block_q8_1) / QK8_1 +
                get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq));
            return std::max(nvfp4_bytes, std_act + ggml_cuda_mul_mat_q_fixup_pool_size());
        }
    }

    size_t  size = 0;
    int64_t rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (ids) {
        rows = src1->ne[2] * ids->ne[0];
        size += 2 * ggml_cuda_pool_alloc_size(rows * sizeof(int32_t)) +
                ggml_cuda_pool_alloc_size((src0->ne[2] + 1) * sizeof(int32_t));
    }
    size += ggml_cuda_pool_alloc_size(rows * ne10_padded * sizeof(block_q8_1) / QK8_1 +
                                      get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq));

    const size_t plan_scratch = ggml_cuda_mul_mat_q_scratch_pool_size_switch_type(src0->type, id, plan_in);
    const size_t scratch = (ids != nullptr || src0->data == nullptr)
        ? std::max(ggml_cuda_mul_mat_q_fixup_pool_size(), plan_scratch)
        : plan_scratch;
    return size + scratch;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool use_stream_k = mmq_use_stream_k(cc);

    // TODO: tighter pool buffer size vs q8 path
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!ids && src0->type == GGML_TYPE_NVFP4) {
        const mmq_plan_input  plan_in = mmq_build_plan_input(cc, src0, src1, nullptr, dst);
        const mmq_launch_plan plan    = mul_mat_q_plan<GGML_TYPE_NVFP4>(ctx.device, plan_in);
        if (plan.mode == MMQ_LAUNCH_NVFP4_FAST_2D || plan.mode == MMQ_LAUNCH_NVFP4_FAST_STREAM_K) {
            const int K_blocks256 = (int) (ne00 / 256);
            const int64_t s11     = src1->nb[1] / ts_src1;
            const size_t act_bytes = ggml_cuda_nvfp4_fast::nvfp4_fast_act_bytes(K_blocks256, plan.n_eff);
            ggml_cuda_pool_alloc<char> act_buf(ctx.pool(), act_bytes);
            ggml_cuda_nvfp4_fast::quantize_nvfp4_fast(src1_d, act_buf.get(), K_blocks256, plan.n_eff, s11, stream);
            CUDA_CHECK(cudaGetLastError());

            const mmq_args args = {
                src0_d, src0->type, (const int *) act_buf.ptr, nullptr, nullptr, nullptr, dst_d,
                ne00, ne01, ne1, s01, ne11, s1,
                ne02, ne12, s02, 0, s2,
                ne03, ne13, s03, 0, s3,
                use_stream_k, ne1, /*nvfp4_fast_act=*/true, plan_in.prec_src1};
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
#endif

    const bool use_native_mxfp4 = blackwell_mma_available(cc) && src0->type == GGML_TYPE_MXFP4;
    GGML_ASSERT(!(use_native_mxfp4 && dst && ggml_prec_get_src(dst, 1) == GGML_PREC_Q8));

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1 +
            get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_mxfp4) {
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_mxfp4_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_mxfp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) /
                                    (8 * QK_MXFP4 * sizeof(int))  // block_fp4_mmq holds 256 values (8 blocks of 32)
                                :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, nullptr, dst_d,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            use_stream_k, ne1};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, ne11, si1, sis1, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * sizeof(block_q8_1)/QK8_1 +
        get_mmq_x_max_host(cc)*sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_mxfp4) {
            quantize_mmq_mxfp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                    ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t s12 = use_native_mxfp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (8 * QK_MXFP4 * sizeof(int)) :
                                           ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), expert_bounds.get(), nullptr, dst_d,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        use_stream_k, ne12};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

#ifdef GGML_SSD_CUDA_EXECUTOR
void ggml_cuda_moe_stream_mmq(
        ggml_backend_cuda_context & ctx, ggml_type type, const char * x, int64_t ncols, int64_t nrows, int64_t stride_row_x,
        const int * y, int64_t n, float * dst, cudaStream_t stream) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const bool use_stream_k = mmq_use_stream_k(cc);
    const bool use_native_mxfp4 = blackwell_mma_available(cc) && type == GGML_TYPE_MXFP4;

    // the operand's layout is that of ggml_cuda_mul_mat_q without ids: one channel and one sample of n columns
    const int64_t ncols_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t s12 = use_native_mxfp4 ? n * ncols_padded * sizeof(block_fp4_mmq) / (8 * QK_MXFP4 * sizeof(int)) :
                                           n * ncols_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s02 = stride_row_x * nrows;
    const int64_t s2  = n * nrows;

    const mmq_args args = {
        x, type, y, nullptr, nullptr, nullptr, dst,
        ncols, nrows, n, stride_row_x, n, nrows,
        1, 1, s02, s12, s2,
        1, 1, s02, s12, s2,
        use_stream_k, n};
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}
#endif // GGML_SSD_CUDA_EXECUTOR

void ggml_cuda_op_mul_mat_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    const int64_t row_diff = row_high - row_low;
    const int64_t stride01 = ne00 / ggml_blck_size(src0->type);

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    // The stream-k decomposition is only faster for recent NVIDIA GPUs.
    // Also its fixup needs to allocate a temporary buffer in the memory pool.
    // There are multiple parallel CUDA streams for src1_ncols != ne11 which would introduce a race condition for this buffer.
    const bool use_stream_k = mmq_use_stream_k(cc) && src1_ncols == ne11;
    const mmq_args args = {
        src0_dd_i, src0->type, (const int *) src1_ddq_i, nullptr, nullptr, nullptr, dst_dd_i,
        ne00, row_diff, src1_ncols, stride01, ne11, nrows_dst,
        1, 1, 0, 0, 0,
        1, 1, 0, 0, 0,
        use_stream_k, src1_ncols};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_IQ1_M:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // IQ1_M uses 16-element FP32 sub-block scaling (vec_dot_q8_0_16_q8_1_mma);
        // on RDNA4 dense GEMMs at N >= 128 hipBLAS FP16 WMMA is faster, while small-batch
        // dense GEMMs (N <= 64) and MoE MUL_MAT_ID (n_experts > 0) benefit from MMQ.
        if (type == GGML_TYPE_IQ1_M && n_experts == 0) {
            return ne11 <= 64;
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
