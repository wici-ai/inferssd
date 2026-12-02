#include "argsort.cuh"

#include <algorithm>
#include <cstdint>

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
#    if (CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 1)
#        define STRIDED_ITERATOR_AVAILABLE
#        include <cuda/iterator>
#    endif
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

static __global__ void init_indices(int * indices, const int ncols, const int nrows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;

    if (col < ncols && row < nrows) {
        indices[row * ncols + col] = col;
    }
}

#ifndef STRIDED_ITERATOR_AVAILABLE
static __global__ void init_offsets(int * offsets, const int ncols, const int nrows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nrows) {
        offsets[idx] = idx * ncols;
    }
}
#endif  // STRIDED_ITERATOR_AVAILABLE

#ifdef GGML_CUDA_USE_CUB
// Sorts the rows of keys (in place), with their indices as values; with d_temp_storage == nullptr it only
// sets temp_storage_bytes to the scratch that cub needs.
template <typename offset_iterator_t>
static cudaError_t argsort_f32_i32_cub_sort(void *             d_temp_storage,
                                     size_t &           temp_storage_bytes,
                                     float *            keys,
                                     const int *        indices,
                                     int *              dst,
                                     const int          ncols,
                                     const int          nrows,
                                     ggml_sort_order    order,
                                     offset_iterator_t  offset_iterator,
                                     const bool         is_capturing,
                                     cudaStream_t       stream) {
    // Currently (confirmed for CCCL <= 3.2) DeviceSegmentedSort does not support stream capture, while DeviceSegmentedRadixSort does.
    // See https://github.com/NVIDIA/cccl/issues/5661#issuecomment-3229037149
    // TODO: constrain this to the CCCL versions that have this issue once it's resolved in a future CCCL release.
    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            return DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, keys, keys,  // keys (in-place)
                                                  indices, dst,  // values (indices)
                                                  ncols, 0, sizeof(float) * 8, stream);
        } else if (is_capturing) {
            return DeviceSegmentedRadixSort::SortPairs(
                d_temp_storage, temp_storage_bytes, keys, keys,  // keys (in-place)
                indices, dst,                                    // values (indices)
                ncols * nrows, nrows,                            // num items, num segments
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream);
        } else {
            return DeviceSegmentedSort::SortPairs(d_temp_storage, temp_storage_bytes, keys,
                                                      keys,                  // keys (in-place)
                                                      indices, dst,          // values (indices)
                                                      ncols * nrows, nrows,  // num items, num segments
                                                      offset_iterator, offset_iterator + 1, stream);
        }
    } else {
        if (nrows == 1) {
            return DeviceRadixSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, keys,
                                                            keys,          // keys (in-place)
                                                            indices, dst,  // values (indices)
                                                            ncols, 0, sizeof(float) * 8, stream);
        } else if (is_capturing) {
            return DeviceSegmentedRadixSort::SortPairsDescending(
                d_temp_storage, temp_storage_bytes, keys, keys, indices, dst, ncols * nrows, nrows,
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream);
        } else {
            return DeviceSegmentedSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, keys, keys,
                                                                indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream);
        }
    }
}

void argsort_f32_i32_cuda_cub(ggml_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              ggml_sort_order  order,
                              cudaStream_t     stream) {
    ggml_cuda_pool_alloc<int>   temp_indices_alloc(pool, ncols * nrows);
    ggml_cuda_pool_alloc<float> temp_keys_alloc(pool, ncols * nrows);

    int *   temp_indices = temp_indices_alloc.get();
    float * temp_keys    = temp_keys_alloc.get();

    static const int block_size = 256;
    const dim3 grid_size((ncols + block_size - 1) / block_size, nrows);
    init_indices<<<grid_size, block_size, 0, stream>>>(temp_indices, ncols, nrows);

#ifdef STRIDED_ITERATOR_AVAILABLE
    auto offset_iterator = cuda::make_strided_iterator(cuda::make_counting_iterator(0), ncols);
#else
    // offset_iterator needs to populate nrows + 1 elements, so we also have to ceildiv nrows + 1 by block_size
    const int                 nrows_offset = nrows + 1;
    ggml_cuda_pool_alloc<int> offsets_alloc(pool, nrows_offset);
    int *                     offset_iterator = offsets_alloc.get();
    const dim3                offset_grid((nrows_offset + block_size - 1) / block_size);
    init_offsets<<<offset_grid, block_size, 0, stream>>>(offset_iterator, ncols, nrows);
#endif
    CUDA_CHECK(cudaMemcpyAsync(temp_keys, x, ncols * nrows * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    bool is_capturing = false;
#ifdef USE_CUDA_GRAPH
    cudaStreamCaptureStatus capture_status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    is_capturing = (capture_status != cudaStreamCaptureStatusNone);
#endif  // USE_CUDA_GRAPH

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(argsort_f32_i32_cub_sort(nullptr, temp_storage_bytes, temp_keys, temp_indices, dst, ncols, nrows, order,
                             offset_iterator, is_capturing, stream));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    CUDA_CHECK(argsort_f32_i32_cub_sort(temp_storage_alloc.get(), temp_storage_bytes, temp_keys, temp_indices, dst, ncols, nrows,
                             order, offset_iterator, is_capturing, stream));
}

size_t argsort_f32_i32_cuda_cub_pool_size(const int ncols, const int nrows, ggml_sort_order order) {
    size_t size = ggml_cuda_pool_alloc_size(size_t(ncols) * nrows * sizeof(int)) +
                  ggml_cuda_pool_alloc_size(size_t(ncols) * nrows * sizeof(float));
#ifdef STRIDED_ITERATOR_AVAILABLE
    auto offset_iterator = cuda::make_strided_iterator(cuda::make_counting_iterator(0), ncols);
#else
    size += ggml_cuda_pool_alloc_size((nrows + 1) * sizeof(int));
    int   offsets[2] = {};  // not read by the size query
    int * offset_iterator = offsets;
#endif
    // the scratch differs while a CUDA graph is captured: take the larger
    const auto query_bytes = [&](bool capturing) {
        for (;;) {
            size_t bytes = 0;
            const auto status = argsort_f32_i32_cub_sort(nullptr, bytes, nullptr, nullptr, nullptr,
                                                         ncols, nrows, order, offset_iterator, capturing, 0);
            if (status == cudaErrorMemoryAllocation && ggml_cuda_reclaim_cub_query_oom()) {
                continue;
            }
            CUDA_CHECK(status);
            return bytes;
        }
    };
    const size_t ordinary = query_bytes(false);
    const size_t capturing = query_bytes(true);
    return size + ggml_cuda_pool_alloc_size(std::max(ordinary, capturing));
}
#endif  // GGML_CUDA_USE_CUB

// Bitonic sort implementation
template<typename T>
static inline __device__ void ggml_cuda_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32(const float * x, int * dst, const int ncols, int ncols_pad) {
    // bitonic sort
    int col = threadIdx.x;
    int row = blockIdx.x;

    if (col >= ncols_pad) {
        return;
    }

    const float * x_row = x + row * ncols;
    extern __shared__ int dst_row[];

    // initialize indices
    dst_row[col] = col;

    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (dst_row[col] >= ncols ||
                        (dst_row[ixj] < ncols && (order == GGML_SORT_ORDER_ASC ?
                            x_row[dst_row[col]] > x_row[dst_row[ixj]] :
                            x_row[dst_row[col]] < x_row[dst_row[ixj]]))
                    ) {
                        ggml_cuda_swap(dst_row[col], dst_row[ixj]);
                    }
                } else {
                    if (dst_row[ixj] >= ncols ||
                        (dst_row[col] < ncols && (order == GGML_SORT_ORDER_ASC ?
                            x_row[dst_row[col]] < x_row[dst_row[ixj]] :
                            x_row[dst_row[col]] > x_row[dst_row[ixj]]))
                    ) {
                        ggml_cuda_swap(dst_row[col], dst_row[ixj]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // copy the result to dst without the padding
    if (col < ncols) {
        dst[row * ncols + col] = dst_row[col];
    }
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

#ifndef GGML_CUDA_USE_CUB
struct alignas(8) bitonic_pair {
    int   idx;
    float val;
};

template<ggml_sort_order order>
static __device__ __forceinline__ bool bitonic_greater(
        const bitonic_pair & a, const bitonic_pair & b, const int ncols) {
    const bool a_oob = a.idx >= ncols;
    const bool b_oob = b.idx >= ncols;
    if (a_oob || b_oob) {
        return a_oob && !b_oob;
    }
    return order == GGML_SORT_ORDER_ASC ? (a.val > b.val) : (a.val < b.val);
}

static constexpr int BITONIC_LARGE_BLOCK_THREADS = 512;
static constexpr int BITONIC_LARGE_BLOCK_ELEMS   = 1024;

template<ggml_sort_order order>
static __global__ void k_bitonic_init_local(
        const float * __restrict__ x,
        bitonic_pair * __restrict__ tmp,
        const int ncols,
        const int ncols_pad,
        const int nrows) {
    __shared__ bitonic_pair sh[BITONIC_LARGE_BLOCK_ELEMS];

    const int tid  = threadIdx.x;
    const int base = blockIdx.x * BITONIC_LARGE_BLOCK_ELEMS;

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        const float * x_row = x + size_t(row) * ncols;
        bitonic_pair * tmp_row = tmp + size_t(row) * ncols_pad;

        const int g0 = base + tid;
        const int g1 = base + tid + BITONIC_LARGE_BLOCK_THREADS;
        sh[tid]                               = { g0, g0 < ncols ? x_row[g0] : 0.0f };
        sh[tid + BITONIC_LARGE_BLOCK_THREADS] = { g1, g1 < ncols ? x_row[g1] : 0.0f };
        __syncthreads();

        for (int k = 2; k <= BITONIC_LARGE_BLOCK_ELEMS; k <<= 1) {
            for (int j = k >> 1; j >= 1; j >>= 1) {
                const int p0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
                const int p1 = p0 | j;
                const bool dir_asc = (((base + p0) & k) == 0);
                const bitonic_pair a = sh[p0];
                const bitonic_pair b = sh[p1];
                if (dir_asc ? bitonic_greater<order>(a, b, ncols) : bitonic_greater<order>(b, a, ncols)) {
                    sh[p0] = b;
                    sh[p1] = a;
                }
                __syncthreads();
            }
        }

        tmp_row[g0] = sh[tid];
        tmp_row[g1] = sh[tid + BITONIC_LARGE_BLOCK_THREADS];
        __syncthreads();
    }
}

template<ggml_sort_order order>
static __global__ void k_bitonic_global_step(
        bitonic_pair * __restrict__ tmp,
        const int ncols,
        const int ncols_pad,
        const int nrows,
        const int k,
        const int j) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (ncols_pad >> 1)) {
        return;
    }

    const int p0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
    const int p1 = p0 | j;
    const bool dir_asc = ((p0 & k) == 0);

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        bitonic_pair * tmp_row = tmp + size_t(row) * ncols_pad;
        const bitonic_pair a = tmp_row[p0];
        const bitonic_pair b = tmp_row[p1];
        if (dir_asc ? bitonic_greater<order>(a, b, ncols) : bitonic_greater<order>(b, a, ncols)) {
            tmp_row[p0] = b;
            tmp_row[p1] = a;
        }
    }
}

template<ggml_sort_order order>
static __global__ void k_bitonic_local_merge(
        bitonic_pair * __restrict__ tmp,
        int * __restrict__ dst,
        const int ncols,
        const int ncols_pad,
        const int nrows,
        const int ncols_out,
        const int k,
        const bool is_final) {
    __shared__ bitonic_pair sh[BITONIC_LARGE_BLOCK_ELEMS];

    const int tid  = threadIdx.x;
    const int base = blockIdx.x * BITONIC_LARGE_BLOCK_ELEMS;
    const bool dir_asc = ((base & k) == 0);

    for (int row = blockIdx.y; row < nrows; row += gridDim.y) {
        bitonic_pair * tmp_row = tmp + size_t(row) * ncols_pad;
        const int g0 = base + tid;
        const int g1 = base + tid + BITONIC_LARGE_BLOCK_THREADS;

        sh[tid]                               = tmp_row[g0];
        sh[tid + BITONIC_LARGE_BLOCK_THREADS] = tmp_row[g1];
        __syncthreads();

        for (int j = BITONIC_LARGE_BLOCK_THREADS; j >= 1; j >>= 1) {
            const int p0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int p1 = p0 | j;
            const bitonic_pair a = sh[p0];
            const bitonic_pair b = sh[p1];
            if (dir_asc ? bitonic_greater<order>(a, b, ncols) : bitonic_greater<order>(b, a, ncols)) {
                sh[p0] = b;
                sh[p1] = a;
            }
            __syncthreads();
        }

        if (is_final) {
            int * dst_row = dst + size_t(row) * ncols_out;
            if (g0 < ncols_out) {
                dst_row[g0] = sh[tid].idx;
            }
            if (g1 < ncols_out) {
                dst_row[g1] = sh[tid + BITONIC_LARGE_BLOCK_THREADS].idx;
            }
        } else {
            tmp_row[g0] = sh[tid];
            tmp_row[g1] = sh[tid + BITONIC_LARGE_BLOCK_THREADS];
        }
        __syncthreads();
    }
}

template<ggml_sort_order order>
static void argsort_f32_i32_cuda_bitonic_large_impl(
        ggml_cuda_pool & pool,
        const float *    x,
        int *            dst,
        const int        ncols,
        const int        nrows,
        const int        ncols_out,
        cudaStream_t     stream) {
    const int ncols_pad = std::max(BITONIC_LARGE_BLOCK_ELEMS * 2, next_power_of_2(ncols));
    const size_t tmp_elems = size_t(ncols_pad) * size_t(nrows);
    ggml_cuda_pool_alloc<bitonic_pair> tmp_alloc(pool, tmp_elems);
    bitonic_pair * tmp = tmp_alloc.get();

    const int blocks_per_row = ncols_pad / BITONIC_LARGE_BLOCK_ELEMS;
    const int grid_y = std::min(nrows, 65535);
    const dim3 local_grid(blocks_per_row, grid_y, 1);
    const dim3 local_block(BITONIC_LARGE_BLOCK_THREADS, 1, 1);

    k_bitonic_init_local<order><<<local_grid, local_block, 0, stream>>>(x, tmp, ncols, ncols_pad, nrows);

    const int global_threads = 256;
    const dim3 global_grid(((ncols_pad >> 1) + global_threads - 1) / global_threads, grid_y, 1);
    const dim3 global_block(global_threads, 1, 1);

    for (uint32_t k = BITONIC_LARGE_BLOCK_ELEMS * 2; k <= (uint32_t) ncols_pad; k <<= 1) {
        for (uint32_t j = k >> 1; j >= BITONIC_LARGE_BLOCK_ELEMS; j >>= 1) {
            k_bitonic_global_step<order><<<global_grid, global_block, 0, stream>>>(tmp, ncols, ncols_pad, nrows, (int) k, (int) j);
        }
        const bool is_final = (k == (uint32_t) ncols_pad);
        k_bitonic_local_merge<order><<<local_grid, local_block, 0, stream>>>(
            tmp, dst, ncols, ncols_pad, nrows, ncols_out, (int) k, is_final);
    }
}

void argsort_f32_i32_cuda_bitonic_large(ggml_cuda_pool & pool,
                                        const float *    x,
                                        int *            dst,
                                        const int        ncols,
                                        const int        nrows,
                                        const int        ncols_out,
                                        ggml_sort_order  order,
                                        cudaStream_t     stream) {
    if (order == GGML_SORT_ORDER_ASC) {
        argsort_f32_i32_cuda_bitonic_large_impl<GGML_SORT_ORDER_ASC>(pool, x, dst, ncols, nrows, ncols_out, stream);
    } else if (order == GGML_SORT_ORDER_DESC) {
        argsort_f32_i32_cuda_bitonic_large_impl<GGML_SORT_ORDER_DESC>(pool, x, dst, ncols, nrows, ncols_out, stream);
    } else {
        GGML_ABORT("fatal error");
    }
}

size_t argsort_f32_i32_cuda_bitonic_large_pool_size(const int ncols, const int nrows) {
    const int ncols_pad = std::max(BITONIC_LARGE_BLOCK_ELEMS * 2, next_power_of_2(ncols));
    return ggml_cuda_pool_alloc_size(size_t(ncols_pad) * size_t(nrows) * sizeof(bitonic_pair));
}
#endif  // GGML_CUDA_USE_CUB

void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  ggml_sort_order order,
                                  cudaStream_t    stream) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);

    const dim3 block_dims(ncols_pad, 1, 1);
    const dim3 block_nums(nrows, 1, 1);
    const size_t shared_mem = ncols_pad * sizeof(int);

    // FIXME: this limit could be raised by ~2-4x on Ampere or newer
    GGML_ASSERT(shared_mem <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);

    if (order == GGML_SORT_ORDER_ASC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_ASC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else if (order == GGML_SORT_ORDER_DESC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_DESC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else {
        GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_argsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

#ifdef GGML_CUDA_USE_CUB
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    if (shared_mem > max_shared_mem || ncols > 1024) {
        ggml_cuda_pool & pool = ctx.pool();
        argsort_f32_i32_cuda_cub(pool, src0_d, (int *) dst_d, ncols, nrows, order, stream);
    } else {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
    }
#else
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    if (shared_mem > max_shared_mem || ncols > 1024) {
        ggml_cuda_pool & pool = ctx.pool();
        argsort_f32_i32_cuda_bitonic_large(pool, src0_d, (int *) dst_d, ncols, nrows, ncols, order, stream);
    } else {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
    }
#endif
}

size_t ggml_cuda_op_argsort_pool_size(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const size_t  shared_mem     = next_power_of_2(ncols) * sizeof(int);
    const size_t  max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    if (shared_mem > max_shared_mem || ncols > 1024) {
#ifdef GGML_CUDA_USE_CUB
        return argsort_f32_i32_cuda_cub_pool_size(ncols, nrows, (enum ggml_sort_order) dst->op_params[0]);
#else
        return argsort_f32_i32_cuda_bitonic_large_pool_size(ncols, nrows);
#endif
    }
    return 0;
}
