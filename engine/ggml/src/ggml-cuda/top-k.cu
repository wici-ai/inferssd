#include "argsort.cuh"
#include "top-k.cuh"

#include <cfloat>
#include <climits>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

// Do not dispatch to cub::DeviceTopK::MaxPairs on CCCL >= 3.2: CCCL enforces
// cuda::execution::determinism::not_guaranteed and output_ordering::unsorted,
// producing run-to-run non-deterministic index permutations and tie breaks
// (exposed directly by GGML_FLASH_ATTN_MASK_SPARSE_IDX, which no longer
// canonicalizes order through a dense mask scatter) while also issuing one
// serial per-row launch sequence when nrows > 1. Reuse the deterministic
// row-chunked argsort path below across all CUDA/CCCL versions.

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static size_t top_k_max_scratch_bytes() {
    static const size_t max_bytes = []() -> size_t {
        constexpr size_t default_bytes = size_t(128) << 20; // 128 MiB
        const char * env = std::getenv("GGML_CUDA_TOP_K_MAX_BYTES");
        if (env && env[0] != '\0') {
            char * end = nullptr;
            const unsigned long long val = std::strtoull(env, &end, 10);
            if (end != env && *end == '\0' && val > 0) {
                return (size_t) val;
            }
        }
        return default_bytes;
    }();
    return max_bytes;
}

static int64_t top_k_small_chunk_rows(const int64_t ncols, const int64_t nrows) {
    const size_t  per_row    = size_t(ncols) * sizeof(int);
    const int64_t max_by_mem = std::max<int64_t>(1, (int64_t) (top_k_max_scratch_bytes() / std::max<size_t>(per_row, 1)));
    const int64_t max_by_int = std::max<int64_t>(1, INT_MAX / ncols);
    return std::min<int64_t>(nrows, std::min<int64_t>(max_by_mem, max_by_int));
}

#ifdef GGML_CUDA_USE_CUB
static int64_t top_k_cub_chunk_rows(const int64_t ncols, const int64_t nrows) {
    // tmp_dst (4B) + temp_indices (4B) + temp_keys (4B) + CUB segmented/radix scratch (~12B) per element.
    const size_t  per_row_est = size_t(ncols) * 24;
    const int64_t max_by_mem  = std::max<int64_t>(1, (int64_t) (top_k_max_scratch_bytes() / std::max<size_t>(per_row_est, 1)));
    const int64_t max_by_grid = std::min<int64_t>(65535, std::max<int64_t>(1, INT_MAX / ncols));
    return std::min<int64_t>(nrows, std::min<int64_t>(max_by_mem, max_by_grid));
}
#else
static int64_t top_k_bitonic_large_chunk_rows(const int64_t ncols, const int64_t nrows) {
    const size_t  row_bytes  = argsort_f32_i32_cuda_bitonic_large_row_bytes((int) ncols);
    const int64_t max_by_mem = std::max<int64_t>(1, (int64_t) (top_k_max_scratch_bytes() / std::max<size_t>(row_bytes, 1)));
    return std::min<int64_t>(nrows, std::min<int64_t>(max_by_mem, INT_MAX));
}
#endif

template<int ncols>
static __global__ void top_k_warp_f32_i32(const float * src, int * dst, const int k, const int nrows) {
    constexpr int experts_per_thread = (ncols + WARP_SIZE - 1) / WARP_SIZE;

    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }

    const int lane = threadIdx.x;
    src += size_t(row) * ncols;
    dst += size_t(row) * k;

    float vals[experts_per_thread];
    uint32_t active_mask = 0;

#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = lane + i * WARP_SIZE;
        const bool active = idx < ncols;
        if (active) {
            active_mask |= 1u << i;
        }
        float val = active ? src[idx] : -INFINITY;
        vals[i] = __isnanf(val) ? -FLT_MAX : val;
    }

    for (int out = 0; out < k; ++out) {
        float max_val = -INFINITY;
        int   max_idx = INT_MAX;

#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            const int idx = lane + i * WARP_SIZE;
            if (((active_mask >> i) & 1u) && (vals[i] > max_val || (vals[i] == max_val && idx < max_idx))) {
                max_val = vals[i];
                max_idx = idx;
            }
        }

#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float other_val = __shfl_xor_sync(0xFFFFFFFF, max_val, mask, WARP_SIZE);
            const int   other_idx = __shfl_xor_sync(0xFFFFFFFF, max_idx, mask, WARP_SIZE);
            if (other_val > max_val || (other_val == max_val && other_idx < max_idx)) {
                max_val = other_val;
                max_idx = other_idx;
            }
        }

        if (lane == out) {
            dst[out] = max_idx;
        }

        if (max_idx < ncols && (max_idx & (WARP_SIZE - 1)) == lane) {
            active_mask &= ~(1u << (max_idx / WARP_SIZE));
        }

        // Volta and newer GPUs schedule warp lanes independently.  Make sure
        // the winning lane has removed this candidate before any lane starts
        // the next selection round, otherwise the top-k order can vary.
        __syncwarp();
    }
}

static bool kimi_pipeline_top_k_enabled() {
    return false; // Frozen production profile: historical unset default.
}

bool ggml_cuda_kimi_pipeline_top_k_self_test(char * digest, size_t digest_size) {
    constexpr int ncols = 896;
    constexpr int nrows = 4;
    constexpr int k = 16;
    constexpr int repeats = 32;

    std::vector<float> src((size_t) ncols * nrows);
    for (int row = 0; row < nrows; ++row) {
        for (int col = 0; col < ncols; ++col) {
            // Repeated values exercise the expert-id tie break.  NaNs exercise
            // the same canonicalization used by the device implementation.
            float value = (float) (((col * 17 + row * 29) % 41) - 20);
            if ((col + row * 7) % 223 == 0) {
                value = NAN;
            }
            src[(size_t) row * ncols + col] = value;
        }
    }

    std::vector<int> expected((size_t) nrows * k);
    for (int row = 0; row < nrows; ++row) {
        std::vector<int> ids(ncols);
        std::iota(ids.begin(), ids.end(), 0);
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            float va = src[(size_t) row * ncols + a];
            float vb = src[(size_t) row * ncols + b];
            va = std::isnan(va) ? -FLT_MAX : va;
            vb = std::isnan(vb) ? -FLT_MAX : vb;
            return va != vb ? va > vb : a < b;
        });
        std::copy_n(ids.begin(), k, expected.begin() + (size_t) row * k);
    }

    float * d_src = nullptr;
    int * d_dst = nullptr;
    cudaStream_t stream = nullptr;
    bool ok = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaMalloc((void **) &d_src, src.size() * sizeof(float)) == cudaSuccess &&
        cudaMalloc((void **) &d_dst, expected.size() * sizeof(int)) == cudaSuccess;
    std::vector<int> actual(expected.size());
    uint64_t fnv = UINT64_C(1469598103934665603);

    if (ok) {
        ok = cudaMemcpyAsync(d_src, src.data(), src.size() * sizeof(float),
                cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    for (int repeat = 0; ok && repeat < repeats; ++repeat) {
        const dim3 grid(1, 1, 1);
        const dim3 block(WARP_SIZE, nrows, 1);
        top_k_warp_f32_i32<ncols><<<grid, block, 0, stream>>>(d_src, d_dst, k, nrows);
        ok = cudaGetLastError() == cudaSuccess &&
            cudaMemcpyAsync(actual.data(), d_dst, actual.size() * sizeof(int),
                cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess &&
            actual == expected;
        if (ok) {
            const unsigned char * bytes = (const unsigned char *) actual.data();
            for (size_t i = 0; i < actual.size() * sizeof(int); ++i) {
                fnv = (fnv ^ bytes[i]) * UINT64_C(1099511628211);
            }
        }
    }

    if (d_dst) cudaFree(d_dst);
    if (d_src) cudaFree(d_src);
    if (stream) cudaStreamDestroy(stream);
    if (digest && digest_size > 0) {
        std::snprintf(digest, digest_size, "%016llx", (unsigned long long) fnv);
    }
    return ok;
}

// Returns whether a warp per row takes the top k; with launch == false it only answers that.
static bool top_k_warp(const float * src, int * dst, const int64_t ncols, const int64_t nrows, const int64_t k, cudaStream_t stream,
                       const bool launch = true) {
    if (k <= 0 || k > WARP_SIZE || nrows <= 0 || nrows > INT_MAX) {
        return false;
    }

    constexpr int rows_per_block = 4;
    const dim3 grid((unsigned int) ((nrows + rows_per_block - 1) / rows_per_block), 1, 1);
    const dim3 block(WARP_SIZE, rows_per_block, 1);

    switch (ncols) {
        case 128:
            if (launch) {
                top_k_warp_f32_i32<128><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 256:
            if (launch) {
                top_k_warp_f32_i32<256><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 384:
            if (launch) {
                top_k_warp_f32_i32<384><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 512:
            if (launch) {
                top_k_warp_f32_i32<512><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 576:
            if (launch) {
                top_k_warp_f32_i32<576><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            }
            return true;
        case 896:
            // Kimi K3 pipeline top-k (k = 16 over 896 columns). With the guard
            // absent, the 896-column path stays byte-for-byte on its former
            // CUB fallback.
            if (k != 16 || !kimi_pipeline_top_k_enabled()) {
                return false;
            }
            if (!launch) {
                return true;
            }
            top_k_warp_f32_i32<896><<<grid, block, 0, stream>>>(src, dst, (int) k, (int) nrows);
            {
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true)) {
                    std::fprintf(stderr,
                            "[kimi_pipeline_m1] deterministic top-k active: ncols=896 k=16 tie=expert_id_ascending\n");
                }
            }
            return true;
        default:
            return false;
    }
}


// Fast exact 1-kernel block Top-K for small k (k <= 32) over large rows (ncols > 1024),
// such as vocabulary-wide DFlash2 selector top-k. Uses 0 pool bytes, is 100% CUDA-graph
// capturable, and matches StableSortPairsDescending (value DESC, index ASC on ties).
static __device__ __forceinline__ uint32_t topk_ld_streaming_u32(const uint32_t * ptr) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return *ptr;
#else
    return __ldcs(ptr);
#endif
}

// Convert IEEE-754 float32 bits directly from uint32_t so nvcc --use_fast_math
// never routes values through FTZ float instructions (preserving subnormals).
static __device__ __forceinline__ uint32_t topk_u32_to_ordered_u32(uint32_t u) {
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) {
        return 0u; // NaN ordered lowest
    }
    if (abs_u == 0u) {
        return 0x80000000u; // -0.0f and +0.0f compare equal
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ __forceinline__ bool topk_pair_better(uint32_t ka, int ia, uint32_t kb, int ib) {
    if (ka != kb) {
        return ka > kb;
    }
    return ia < ib;
}

static constexpr int TOP_K_BLOCK_SMALL_K_MAX_CAND = 2048;

static __global__ void top_k_block_small_k_f32_i32_kernel(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int64_t ncols,
        const int64_t nrows,
        const int k) {
    constexpr int NTHREADS  = 1024;
    constexpr int NWARPS    = NTHREADS / WARP_SIZE;
    constexpr int NBINS_MAX = 2048;
    constexpr int MAX_CAND  = TOP_K_BLOCK_SMALL_K_MAX_CAND;

    __shared__ uint32_t hist[NBINS_MAX];
    __shared__ uint32_t warp_sum[NWARPS];
    __shared__ uint32_t cand_key[MAX_CAND];
    __shared__ int      cand_idx[MAX_CAND];
    __shared__ uint32_t s_thresh_bin;
    __shared__ uint32_t s_above_cnt;
    __shared__ uint32_t s_total_cnt;
    __shared__ uint32_t s_cand_cnt;

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    for (int64_t row = blockIdx.x; row < nrows; row += gridDim.x) {
        const uint32_t * row_u = reinterpret_cast<const uint32_t *>(src) + size_t(row) * ncols;
        int * row_dst       = dst + size_t(row) * k;

        // Exact 1-pass vectorized scan with zero shared-memory atomics:
        // Each of the 1024 threads keeps its exact top-2 (k1,i1),(k2,i2) plus 3rd-best guard (k3,i3).
        // We bitonic-sort the 2048 thread-top-2 candidates in shared memory and let T = candidate[k-1].
        // If no thread has (k3,i3) better than T, every omitted element is <= (k3,i3) <= T,
        // so the top-k of the 2048 candidates is mathematically guaranteed bit-exact (incl. ties & NaNs).
        {
            uint32_t k1 = 0u, k2 = 0u, k3 = 0u;
            int      i1 = INT_MAX, i2 = INT_MAX, i3 = INT_MAX;

            auto push_cand = [&](uint32_t key, int idx) {
                if (topk_pair_better(key, idx, k3, i3)) {
                    if (topk_pair_better(key, idx, k2, i2)) {
                        k3 = k2; i3 = i2;
                        if (topk_pair_better(key, idx, k1, i1)) {
                            k2 = k1; i2 = i1;
                            k1 = key; i1 = idx;
                        } else {
                            k2 = key; i2 = idx;
                        }
                    } else {
                        k3 = key; i3 = idx;
                    }
                }
            };

            // Coalesced stride-1024 streaming scan: adjacent token IDs map to distinct threads so
            // clustered vocabulary logits never collide in one thread's top-2 and trigger fallback.
            for (int64_t i = tid; i < ncols; i += NTHREADS) {
                push_cand(topk_u32_to_ordered_u32(topk_ld_streaming_u32(row_u + i)), (int) i);
            }

            cand_key[tid]            = k1;
            cand_idx[tid]            = i1;
            cand_key[tid + NTHREADS] = k2;
            cand_idx[tid + NTHREADS] = i2;
            __syncthreads();

            for (int size = 2; size <= MAX_CAND; size <<= 1) {
                for (int stride = size >> 1; stride >= 1; stride >>= 1) {
                    const int p0 = ((tid & ~(stride - 1)) << 1) | (tid & (stride - 1));
                    const int p1 = p0 | stride;
                    const bool want_better_first = ((p0 & size) == 0);
                    const uint32_t ka = cand_key[p0];
                    const int      ia = cand_idx[p0];
                    const uint32_t kb = cand_key[p1];
                    const int      ib = cand_idx[p1];
                    const bool b_better = topk_pair_better(kb, ib, ka, ia);
                    if (want_better_first ? b_better : !b_better) {
                        cand_key[p0] = kb;
                        cand_idx[p0] = ib;
                        cand_key[p1] = ka;
                        cand_idx[p1] = ia;
                    }
                    __syncthreads();
                }
            }

            const uint32_t thresh_key = cand_key[k - 1];
            const int      thresh_idx = cand_idx[k - 1];
            const int need_fallback = __syncthreads_or(i3 != INT_MAX && topk_pair_better(k3, i3, thresh_key, thresh_idx));
            if (!need_fallback) {
                if (tid < k) {
                    row_dst[tid] = cand_idx[tid];
                }
                __syncthreads();
                continue;
            }
        }

        uint32_t prefix_mask = 0u;
        uint32_t prefix_val  = 0u;
        int out_pos = 0;
        int need    = k;
        bool done_collect = false;

        constexpr int shifts[3] = { 21, 10, 0 };
        constexpr int nbins_arr[3] = { 2048, 2048, 1024 };

        for (int stage = 0; stage < 3 && !done_collect; ++stage) {
            const int shift    = shifts[stage];
            const int nbins    = nbins_arr[stage];
            const uint32_t bmask = uint32_t(nbins - 1);

            for (int b = tid; b < nbins; b += NTHREADS) {
                hist[b] = 0u;
            }
            __syncthreads();

            for (int64_t i = tid; i < ncols; i += NTHREADS) {
                const uint32_t key = topk_u32_to_ordered_u32(row_u[i]);
                if ((key & prefix_mask) == prefix_val) {
                    atomicAdd(&hist[(key >> shift) & bmask], 1u);
                }
            }
            __syncthreads();

            // Each warp sums its chunk of nbins/NWARPS bins to locate the threshold bin
            const int chunk = nbins / NWARPS;
            uint32_t wsum = 0u;
            for (int j = lane; j < chunk; j += WARP_SIZE) {
                wsum += hist[warp * chunk + j];
            }
            wsum = (uint32_t) warp_reduce_sum<WARP_SIZE>((int) wsum);
            if (lane == 0) {
                warp_sum[warp] = wsum;
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t acc = 0u;
                int tw = NWARPS - 1;
                for (int w = NWARPS - 1; w >= 0; --w) {
                    if (acc + warp_sum[w] >= (uint32_t) need) {
                        tw = w;
                        break;
                    }
                    acc += warp_sum[w];
                }
                int tb = tw * chunk;
                for (int b = (tw + 1) * chunk - 1; b >= tw * chunk; --b) {
                    const uint32_t c = hist[b];
                    if (acc + c >= (uint32_t) need) {
                        tb = b;
                        s_above_cnt = acc;
                        s_total_cnt = acc + c;
                        break;
                    }
                    acc += c;
                }
                s_thresh_bin = (uint32_t) tb;
                s_cand_cnt   = (uint32_t) out_pos;
            }
            __syncthreads();

            const uint32_t tb    = s_thresh_bin;
            const uint32_t above = s_above_cnt;
            const uint32_t total = s_total_cnt;

            if (out_pos + (int) total <= MAX_CAND) {
                for (int64_t i = tid; i < ncols; i += NTHREADS) {
                    const uint32_t key = topk_u32_to_ordered_u32(row_u[i]);
                    if ((key & prefix_mask) == prefix_val && ((key >> shift) & bmask) >= tb) {
                        const uint32_t p = atomicAdd(&s_cand_cnt, 1u);
                        if (p < MAX_CAND) {
                            cand_key[p] = key;
                            cand_idx[p] = (int) i;
                        }
                    }
                }
                __syncthreads();
                out_pos = (int) s_cand_cnt;
                done_collect = true;
            } else {
                if (above > 0u) {
                    for (int64_t i = tid; i < ncols; i += NTHREADS) {
                        const uint32_t key = topk_u32_to_ordered_u32(row_u[i]);
                        if ((key & prefix_mask) == prefix_val && ((key >> shift) & bmask) > tb) {
                            const uint32_t p = atomicAdd(&s_cand_cnt, 1u);
                            if (p < MAX_CAND) {
                                cand_key[p] = key;
                                cand_idx[p] = (int) i;
                            }
                        }
                    }
                    __syncthreads();
                    out_pos = (int) s_cand_cnt;
                    need   -= (int) above;
                }
                prefix_mask |= (bmask << shift);
                prefix_val  |= (tb << shift);
            }
        }

        // Exact-tie fallback (>2048 elements with identical float32 bits): take smallest `need` indices
        if (!done_collect) {
            __syncthreads();
            if (tid == 0) {
                int rem = need;
                for (int64_t i = 0; i < ncols && rem > 0; ++i) {
                    if (topk_u32_to_ordered_u32(row_u[i]) == prefix_val) {
                        cand_key[out_pos] = prefix_val;
                        cand_idx[out_pos] = (int) i;
                        ++out_pos;
                        --rem;
                    }
                }
                s_cand_cnt = (uint32_t) out_pos;
            }
            __syncthreads();
            out_pos = (int) s_cand_cnt;
        }

        // Pad unused candidate slots up to next power of 2 (<= MAX_CAND) with lowest sentinel
        if (out_pos > MAX_CAND) {
            out_pos = MAX_CAND;
        }
        int sort_n = 2;
        while (sort_n < out_pos && sort_n < MAX_CAND) {
            sort_n <<= 1;
        }
        for (int i = out_pos + tid; i < sort_n; i += NTHREADS) {
            cand_key[i] = 0u;
            cand_idx[i] = INT_MAX;
        }
        __syncthreads();

        // Bitonic sort of sort_n pairs in shared memory (all threads hit every barrier)
        const int half_sort = sort_n >> 1;
        for (int size = 2; size <= sort_n; size <<= 1) {
            for (int stride = size >> 1; stride >= 1; stride >>= 1) {
                if (tid < half_sort) {
                    const int p0 = ((tid & ~(stride - 1)) << 1) | (tid & (stride - 1));
                    const int p1 = p0 | stride;
                    const bool want_better_first = ((p0 & size) == 0);
                    const uint32_t ka = cand_key[p0];
                    const int      ia = cand_idx[p0];
                    const uint32_t kb = cand_key[p1];
                    const int      ib = cand_idx[p1];
                    const bool b_better = topk_pair_better(kb, ib, ka, ia);
                    if (want_better_first ? b_better : !b_better) {
                        cand_key[p0] = kb;
                        cand_idx[p0] = ib;
                        cand_key[p1] = ka;
                        cand_idx[p1] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (tid < k) {
            row_dst[tid] = cand_idx[tid];
        }
        __syncthreads();
    }
}

static bool top_k_block_small_k(
        const float * src, int * dst, const int64_t ncols, const int64_t nrows,
        const int64_t k, cudaStream_t stream, bool launch = true) {
    // Single-row TOP_K uses multi-block CUB radix sort (CUDA) or tiled bitonic merge (HIP) across
    // all SMs, and rows with ncols <= TOP_K_BLOCK_SMALL_K_MAX_CAND (2048) fit in <= 2 tiled bitonic
    // blocks on HIP (BITONIC_LARGE_BLOCK_ELEMS = 1024) where the 2048-wide shared-memory bitonic
    // sort in this kernel adds barrier overhead. Target batched rows (nrows >= 2) strictly wider
    // than TOP_K_BLOCK_SMALL_K_MAX_CAND so both backends avoid multi-pass scratch and global traffic.
    if (k <= 0 || k > 32 || nrows < 2 || ncols <= TOP_K_BLOCK_SMALL_K_MAX_CAND || ncols > INT_MAX) {
        return false;
    }
    if (launch) {
        const int grid_x = (int) std::min<int64_t>(nrows, 65535);
        top_k_block_small_k_f32_i32_kernel<<<grid_x, 1024, 0, stream>>>(src, dst, ncols, nrows, (int) k);
    }
    return true;
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    if (ncols <= 0 || nrows <= 0 || k <= 0) {
        return;
    }
    ggml_cuda_pool & pool  = ctx.pool();
    if (top_k_warp(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
    if (top_k_block_small_k(src0_d, dst_d, ncols, nrows, k, stream)) {
        return;
    }
#ifdef GGML_CUDA_USE_CUB
    // Fall back to row-chunked argsort + copy so pool scratch stays bounded.
    const size_t  max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool    use_cub        = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;
    const int64_t chunk_rows     = use_cub ? top_k_cub_chunk_rows(ncols, nrows) : top_k_small_chunk_rows(ncols, nrows);

    ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, size_t(ncols) * size_t(chunk_rows));
    int *                     tmp_dst = temp_dst_alloc.get();

    for (int64_t row0 = 0; row0 < nrows; row0 += chunk_rows) {
        const int n = (int) std::min<int64_t>(chunk_rows, nrows - row0);
        if (use_cub) {
            argsort_f32_i32_cuda_cub(pool, src0_d + row0 * ncols, tmp_dst, (int) ncols, n, GGML_SORT_ORDER_DESC, stream);
        } else {
            argsort_f32_i32_cuda_bitonic(src0_d + row0 * ncols, tmp_dst, (int) ncols, n, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst_d + row0 * k, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), n,
                                     cudaMemcpyDeviceToDevice, stream));
    }
#else                             // GGML_CUDA_USE_CUB
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_large      = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;

    if (use_large) {
        const int64_t chunk_rows = top_k_bitonic_large_chunk_rows(ncols, nrows);
        for (int64_t row0 = 0; row0 < nrows; row0 += chunk_rows) {
            const int n = (int) std::min<int64_t>(chunk_rows, nrows - row0);
            argsort_f32_i32_cuda_bitonic_large(pool, src0_d + row0 * ncols, dst_d + row0 * k, (int) ncols, n, (int) k,
                                               GGML_SORT_ORDER_DESC, stream);
        }
    } else {
        const int64_t             chunk_rows = top_k_small_chunk_rows(ncols, nrows);
        ggml_cuda_pool_alloc<int> temp_dst_alloc(pool, size_t(ncols) * size_t(chunk_rows));
        int *                     tmp_dst = temp_dst_alloc.get();
        for (int64_t row0 = 0; row0 < nrows; row0 += chunk_rows) {
            const int n = (int) std::min<int64_t>(chunk_rows, nrows - row0);
            argsort_f32_i32_cuda_bitonic(src0_d + row0 * ncols, tmp_dst, (int) ncols, n, GGML_SORT_ORDER_DESC, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(dst_d + row0 * k, k * sizeof(int), tmp_dst, ncols * sizeof(int), k * sizeof(int), n,
                                         cudaMemcpyDeviceToDevice, stream));
        }
    }
#endif
}

size_t ggml_cuda_op_top_k_pool_size(const ggml_tensor * dst) {
    const ggml_tensor * src0  = dst->src[0];
    const int64_t       ncols = src0->ne[0];
    const int64_t       nrows = ggml_nrows(src0);
    const int64_t       k     = dst->ne[0];
    if (ncols <= 0 || nrows <= 0 || k <= 0) {
        return 0;
    }
    if (top_k_warp(nullptr, nullptr, ncols, nrows, k, cudaStream_t{}, /*launch=*/false)) {
        return 0;
    }
    if (top_k_block_small_k(nullptr, nullptr, ncols, nrows, k, cudaStream_t{}, /*launch=*/false)) {
        return 0;
    }
#ifdef GGML_CUDA_USE_CUB
    GGML_UNUSED(k);
    const size_t  max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool    use_cub        = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;
    const int64_t chunk_rows     = use_cub ? top_k_cub_chunk_rows(ncols, nrows) : top_k_small_chunk_rows(ncols, nrows);
    size_t        size           = ggml_cuda_pool_alloc_size(size_t(ncols) * size_t(chunk_rows) * sizeof(int));
    if (use_cub) {
        size_t cub_size = argsort_f32_i32_cuda_cub_pool_size((int) ncols, (int) chunk_rows, GGML_SORT_ORDER_DESC);
        const int64_t tail_rows = nrows % chunk_rows;
        if (tail_rows > 0) {
            cub_size = std::max(cub_size, argsort_f32_i32_cuda_cub_pool_size((int) ncols, (int) tail_rows, GGML_SORT_ORDER_DESC));
        }
        size += cub_size;
    }
    return size;
#else
    GGML_UNUSED(k);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    const bool   use_large      = ncols > 1024 || size_t(next_power_of_2((int) ncols)) * sizeof(int) > max_shared_mem;
    if (use_large) {
        const int64_t chunk_rows = top_k_bitonic_large_chunk_rows(ncols, nrows);
        return argsort_f32_i32_cuda_bitonic_large_pool_size((int) ncols, (int) chunk_rows);
    }
    const int64_t chunk_rows = top_k_small_chunk_rows(ncols, nrows);
    return ggml_cuda_pool_alloc_size(size_t(ncols) * size_t(chunk_rows) * sizeof(int));
#endif
}
