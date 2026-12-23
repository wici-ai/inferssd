#include <algorithm>
#include "scale.cuh"

#define MAX_GRIDDIM_X 0x7FFFFFFF

static __global__ void scale_f32(const float * x, float * dst, const float scale, const float bias, const int64_t nelements) {
    int64_t tid = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    int64_t stride = (int64_t)blockDim.x * (int64_t)gridDim.x;

    for (int64_t i = tid; i < nelements; i += stride) {
        dst[i] = scale * x[i] + bias;
    }
}

static __global__ void scale_f32_2d(
        const float * x, float * dst,
        const float scale, const float bias,
        const int64_t ne0, const int64_t ne1, const int64_t sx1) {
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i1 = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 < ne0 && i1 < ne1) {
        dst[i1 * ne0 + i0] = scale * x[i1 * sx1 + i0] + bias;
    }
}

static __global__ void scale_f32_2d_flat(
        const float * x, float * dst,
        const float scale, const float bias,
        const int64_t ne0, const int64_t ne1, const int64_t sx1) {
    const int64_t total  = ne0 * ne1;
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t i = tid; i < total; i += stride) {
        const int64_t i1 = i / ne0;
        const int64_t i0 = i - i1 * ne0;
        dst[i] = scale * x[i1 * sx1 + i0] + bias;
    }
}

static void scale_f32_2d_cuda(
        const float * x, float * dst, const float scale, const float bias,
        const int64_t ne0, const int64_t ne1, const int64_t sx1, cudaStream_t stream) {
    const int64_t total = ne0 * ne1;
    if (total <= 0) {
        return;
    }
    constexpr int64_t kBlock = CUDA_SCALE_BLOCK_SIZE;
    const int64_t bx = std::min<int64_t>(ne0, kBlock);
    const int64_t by = std::min<int64_t>(ne1, std::max<int64_t>(1, kBlock / bx));
    const int64_t gx = (ne0 + bx - 1) / bx;
    const int64_t gy = (ne1 + by - 1) / by;
    if (gx <= 65535 && gy <= 65535) {
        scale_f32_2d<<<dim3((unsigned int) gx, (unsigned int) gy, 1), dim3((unsigned int) bx, (unsigned int) by, 1), 0, stream>>>(
            x, dst, scale, bias, ne0, ne1, sx1);
        return;
    }
    const int64_t num_blocks = (total + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    scale_f32_2d_flat<<<MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, stream>>>(
        x, dst, scale, bias, ne0, ne1, sx1);
}

static void scale_f32_cuda(const float * x, float * dst, const float scale, const float bias, const int64_t nelements, cudaStream_t stream) {
    const int64_t num_blocks = (nelements + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    scale_f32<<<MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, stream>>>(x, dst, scale, bias, nelements);
}

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    if (!ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
        src0->nb[0] == sizeof(float) && (src0->nb[1] % sizeof(float)) == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1) {
        scale_f32_2d_cuda(src0_d, dst_d, scale, bias, src0->ne[0], src0->ne[1], (int64_t) (src0->nb[1] / sizeof(float)), stream);
        return;
    }

    scale_f32_cuda(src0_d, dst_d, scale, bias, ggml_nelements(src0), stream);
}
