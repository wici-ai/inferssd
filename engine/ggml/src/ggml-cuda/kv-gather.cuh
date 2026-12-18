#pragma once

#include "ggml-kv-gather.h"

// Host KV is read over UVA only on a CLOCK miss. Ordinals are independent of
// slots so a hit and a miss produce exactly the same dense FA input layout.
static __global__ void kv_gather_rows(
        const uint4 * k, const uint4 * v, uint4 * hot_k, uint4 * hot_v,
        uint4 * out_k, uint4 * out_v, const int32_t * plan, int count, int stride) {
    const int row = blockIdx.x;
    const int src = row < count ? plan[row] : -1;
    const int slot = row < count ? plan[gridDim.x + row] : -1;
    for (int j = threadIdx.x; j < stride; j += blockDim.x) {
        uint4 key = {}, value = {};
        if (slot >= 0) {
            const size_t offset = size_t(slot)*stride + j;
            if (src >= 0) {
                key   = k[size_t(src)*stride + j];
                value = v[size_t(src)*stride + j];
                if (row == 0 || plan[gridDim.x + row - 1] != slot) {
                    hot_k[offset] = key;
                    hot_v[offset] = value;
                }
            } else {
                key   = hot_k[offset];
                value = hot_v[offset];
            }
        }
        out_k[row*stride + j] = key;
        out_v[row*stride + j] = value;
    }
}

static bool ggml_backend_cuda_kv_gather(
        ggml_backend_t backend, const ggml_tensor * k, const ggml_tensor * v,
        ggml_tensor * hot_k, ggml_tensor * hot_v, ggml_tensor * out_k, ggml_tensor * out_v,
        ggml_tensor * indices, const int32_t * plan, int32_t count) {
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    void * host_k = nullptr;
    void * host_v = nullptr;
    if (cudaHostGetDevicePointer(&host_k, k->data, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&host_v, v->data, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!plan) {
        return true; // capability probe, before allocating the device working set
    }
    const auto stream = ctx->stream();
    const int rows = int(out_k->ne[2]);
    const int stride = int(k->nb[2]/sizeof(uint4));
    CUDA_CHECK(cudaMemcpyAsync(indices->data, plan, ggml_nbytes(indices), cudaMemcpyHostToDevice, stream));
    kv_gather_rows<<<rows, 64, 0, stream>>>(
            (const uint4 *) host_k, (const uint4 *) host_v, (uint4 *) hot_k->data, (uint4 *) hot_v->data,
            (uint4 *) out_k->data, (uint4 *) out_v->data, (const int32_t *) indices->data, count, stride);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}
