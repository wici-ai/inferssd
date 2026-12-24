#pragma once

#include "common.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace ggml_cuda_q8_fast {

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ void cp_async_ca_8(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint2 *>(smem_ptr) = *reinterpret_cast<const uint2 *>(glob_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_ca_16(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(glob_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_cg_16(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(glob_ptr);
#endif
}

static __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
        int & d0, int & d1, int & d2, int & d3,
        int a0, int a1, int a2, int a3,
        int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#endif
}

template <int ALIGN_MOD4>
static __device__ __forceinline__ int load_smem_i32_static(const uint8_t * base, int byte_off) {
    if constexpr (ALIGN_MOD4 == 0) {
        return *reinterpret_cast<const int *>(base + byte_off);
    } else {
        const uint32_t * p = reinterpret_cast<const uint32_t *>(base + byte_off - 2);
        return (int) __byte_perm(p[0], p[1], 0x5432);
    }
}

static __device__ __forceinline__ float load_smem_half_as_f32(const uint8_t * base, int byte_off) {
    const uint16_t bits = *reinterpret_cast<const uint16_t *>(base + byte_off);
    return __half2float(__ushort_as_half(bits));
}

template <int BN, int PARITY>
static __device__ __forceinline__ void q8_0_compute_block(
        const uint8_t * __restrict__ sr0,
        const uint8_t * __restrict__ sr1,
        const uint8_t * __restrict__ sy_base,
        int b_local, int group, int sub,
        float acc[BN / 8][4]) {
    constexpr int Y_BLK_BYTES = sizeof(block_q8_1_mmq);
    constexpr int NTILES_N    = BN / 8;
    constexpr int QS_MOD4     = (PARITY == 0) ? 2 : 0;

    const int x_blk_off = b_local * 34;
    const int y_d_off   = b_local * 4;        // block_q8_1_mmq::d4[b_local]
    const int y_qs_off  = 16 + b_local * 32;  // block_q8_1_mmq::qs[b_local * 32]

    const float dx0 = load_smem_half_as_f32(sr0, x_blk_off);
    const float dx1 = load_smem_half_as_f32(sr1, x_blk_off);
    const int a0 = load_smem_i32_static<QS_MOD4>(sr0, x_blk_off + 2 + sub * 4);
    const int a1 = load_smem_i32_static<QS_MOD4>(sr1, x_blk_off + 2 + sub * 4);
    const int a2 = load_smem_i32_static<QS_MOD4>(sr0, x_blk_off + 2 + 16 + sub * 4);
    const int a3 = load_smem_i32_static<QS_MOD4>(sr1, x_blk_off + 2 + 16 + sub * 4);

#pragma unroll
    for (int j = 0; j < NTILES_N; ++j) {
        const int n_tile = j * 8;
        const uint8_t * sy_col = sy_base + (n_tile + group) * Y_BLK_BYTES + y_qs_off;
        const int b0 = *reinterpret_cast<const int *>(sy_col + sub * 4);
        const int b1 = *reinterpret_cast<const int *>(sy_col + 16 + sub * 4);
        const float dy0 = *reinterpret_cast<const float *>(sy_base + (n_tile + sub * 2 + 0) * Y_BLK_BYTES + y_d_off);
        const float dy1 = *reinterpret_cast<const float *>(sy_base + (n_tile + sub * 2 + 1) * Y_BLK_BYTES + y_d_off);
        int d0, d1, d2, d3;
        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        acc[j][0] = fmaf((float) d0, dx0 * dy0, acc[j][0]);
        acc[j][1] = fmaf((float) d1, dx0 * dy1, acc[j][1]);
        acc[j][2] = fmaf((float) d2, dx1 * dy0, acc[j][2]);
        acc[j][3] = fmaf((float) d3, dx1 * dy1, acc[j][3]);
    }
}

template <int BM, int BN>
static __device__ __forceinline__ void q8_0_run_k_range(
        const uint8_t * __restrict__ X,
        const block_q8_1_mmq * __restrict__ Y,
        uint8_t * __restrict__ smem,
        int M, int N, int64_t x_row_stride_g,
        int m_tile, int kb_beg, int kb_end,
        float acc[BN / 8][4]) {
    static_assert(BM == 64, "q8_0_run_k_range requires BM == 64");
    constexpr int NWARPS        = BM / 16;
    constexpr int X_ROW_BYTES   = 136;
    constexpr int X_ROW_STRIDE  = 144;
    constexpr int Y_BLK_BYTES   = sizeof(block_q8_1_mmq);
    constexpr int X_STAGE_BYTES = BM * X_ROW_STRIDE;
    constexpr int Y_STAGE_BYTES = BN * Y_BLK_BYTES;
    constexpr int STAGE_BYTES   = X_STAGE_BYTES + Y_STAGE_BYTES;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int sub     = lane & 3;
    const int m0      = m_tile * BM;
    const int half_w  = lane >> 4;
    const int c8      = lane & 15;

    auto issue_stage = [&](int s, int kb) {
        uint8_t * sx = smem + s * STAGE_BYTES;
        uint8_t * sy = sx + X_STAGE_BYTES;
        const int64_t x_k_off = (int64_t) kb * X_ROW_BYTES;
#pragma unroll
        for (int r0 = warp_id * 2; r0 < BM; r0 += NWARPS * 2) {
            const int r  = r0 + half_w;
            const int gr = (m0 + r < M) ? (m0 + r) : (M - 1);
            cp_async_ca_8(sx + r * X_ROW_STRIDE + c8 * 8, X + (int64_t) gr * x_row_stride_g + x_k_off + c8 * 8);
        }
        if (tid < BM) {
            const int gr = (m0 + tid < M) ? (m0 + tid) : (M - 1);
            cp_async_ca_8(sx + tid * X_ROW_STRIDE + 128, X + (int64_t) gr * x_row_stride_g + x_k_off + 128);
        }
        const uint8_t * src_y = reinterpret_cast<const uint8_t *>(Y + (int64_t) kb * N);
        const int total_u4 = (N * Y_BLK_BYTES) >> 4;
#pragma unroll
        for (int idx = tid; idx < total_u4; idx += NWARPS * 32) {
            cp_async_ca_16(sy + idx * 16, src_y + idx * 16);
        }
        cp_async_commit();
    };

    issue_stage(0, kb_beg);
    int stage = 0;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        if (kb + 1 < kb_end) {
            issue_stage(stage ^ 1, kb + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t * sx  = smem + stage * STAGE_BYTES;
        const uint8_t * sy  = sx + X_STAGE_BYTES;
        const uint8_t * sr0 = sx + (warp_id * 16 + group) * X_ROW_STRIDE;
        const uint8_t * sr1 = sx + (warp_id * 16 + group + 8) * X_ROW_STRIDE;

        q8_0_compute_block<BN, 0>(sr0, sr1, sy, 0, group, sub, acc);
        q8_0_compute_block<BN, 1>(sr0, sr1, sy, 1, group, sub, acc);
        q8_0_compute_block<BN, 0>(sr0, sr1, sy, 2, group, sub, acc);
        q8_0_compute_block<BN, 1>(sr0, sr1, sy, 3, group, sub, acc);

        stage ^= 1;
        if (kb + 1 < kb_end) {
            __syncthreads();
        }
    }
}

template <int BM, int BN, int MIN_BLOCKS_PER_SM>
static __global__ __launch_bounds__((BM / 16) * 32, MIN_BLOCKS_PER_SM)
void q8_0_gemm_fast_splitk(
        const uint8_t * __restrict__ X,
        const block_q8_1_mmq * __restrict__ Y,
        float * __restrict__ D,
        float * __restrict__ tmp_splitk,
        int M, int N, int K,
        int64_t x_row_stride_g, int64_t d_col_stride, int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES_N = BN / 8;
    const int m_tile = blockIdx.x;
    const int sk_id  = blockIdx.y;
    const int n_kb   = K >> 7;
    const int kb_beg = (n_kb * sk_id) / split_k;
    const int kb_end = (n_kb * (sk_id + 1)) / split_k;
    if (kb_beg >= kb_end) {
        return;
    }

    extern __shared__ uint8_t smem[];
    float acc[NTILES_N][4];
#pragma unroll
    for (int j = 0; j < NTILES_N; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    q8_0_run_k_range<BM, BN>(X, Y, smem, M, N, x_row_stride_g, m_tile, kb_beg, kb_end, acc);

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int sub     = lane & 3;
    const int r0      = m_tile * BM + warp_id * 16 + group;
    const int r1      = r0 + 8;

    float * out_base = (split_k == 1) ? D : (tmp_splitk + (size_t) sk_id * (size_t) N * (size_t) M);
    const int64_t out_stride = (split_k == 1) ? d_col_stride : (int64_t) M;
#pragma unroll
    for (int j = 0; j < NTILES_N; ++j) {
        const int c0 = j * 8 + sub * 2;
        const int c1 = c0 + 1;
        if (c0 < N) {
            if (r0 < M) { out_base[(int64_t) c0 * out_stride + r0] = acc[j][0]; }
            if (r1 < M) { out_base[(int64_t) c0 * out_stride + r1] = acc[j][2]; }
        }
        if (c1 < N) {
            if (r0 < M) { out_base[(int64_t) c1 * out_stride + r0] = acc[j][1]; }
            if (r1 < M) { out_base[(int64_t) c1 * out_stride + r1] = acc[j][3]; }
        }
    }
#else
    GGML_UNUSED_VARS(X, Y, D, tmp_splitk, M, N, K, x_row_stride_g, d_col_stride, split_k);
#endif
}

// Coalesced float4 1D split-K reduction for contiguous destinations (d_col_stride == M).
static __global__ void q8_0_splitk_reduce_1d_vec4_kernel(
        const float * __restrict__ tmp_splitk,
        float * __restrict__ D,
        int total4, int split_k) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total4) {
        return;
    }
    const size_t slice4 = (size_t) total4;
    const float4 * tmp4 = reinterpret_cast<const float4 *>(tmp_splitk);
    float4 sum = tmp4[idx];
#pragma unroll 4
    for (int s = 1; s < split_k; ++s) {
        const float4 v = tmp4[(size_t) s * slice4 + idx];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    reinterpret_cast<float4 *>(D)[idx] = sum;
}

// Coalesced scalar 1D split-K reduction for contiguous destinations (d_col_stride == M).
// Avoids 64-bit division and 2D per-column tail padding when vectorization would under-fill SMs.
static __global__ void q8_0_splitk_reduce_1d_kernel(
        const float * __restrict__ tmp_splitk,
        float * __restrict__ D,
        int total, int split_k) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) {
        return;
    }
    const size_t slice = (size_t) total;
    float sum = tmp_splitk[idx];
#pragma unroll 4
    for (int s = 1; s < split_k; ++s) {
        sum += tmp_splitk[(size_t) s * slice + idx];
    }
    D[idx] = sum;
}

// Scalar 2D-grid split-K reduction fallback for strided destinations (d_col_stride != M).
static __global__ void q8_0_splitk_reduce_2d_kernel(
        const float * __restrict__ tmp_splitk,
        float * __restrict__ D,
        int M, int N, int64_t d_col_stride, int split_k) {
    const int c = (int) blockIdx.y;
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= M) {
        return;
    }
    const size_t slice = (size_t) M * (size_t) N;
    const size_t base  = (size_t) c * (size_t) M + (size_t) r;
    float sum = tmp_splitk[base];
#pragma unroll 4
    for (int s = 1; s < split_k; ++s) {
        sum += tmp_splitk[(size_t) s * slice + base];
    }
    D[(int64_t) c * d_col_stride + r] = sum;
}

static inline int choose_splitk_reduce_bdim(int64_t rows, int64_t cols, int nsm) {
    // Start from 256 threads (matching standard MMQ / 1D reduce) and halve down to 1 warp
    // (32 threads) while the grid has fewer blocks than device SMs.
    int bdim = 256;
    while (bdim > 32 && ((rows + bdim - 1) / bdim) * cols < (int64_t) nsm) {
        bdim >>= 1;
    }
    return bdim;
}

static inline void launch_splitk_reduce(
        const float * tmp_splitk, float * dst,
        int M, int N, int64_t d_col_stride, int split_k, int nsm, cudaStream_t stream) {
    if (M <= 0 || N <= 0) {
        return;
    }
    const int64_t total = (int64_t) M * (int64_t) N;
    if (d_col_stride == M && total <= INT32_MAX) {
        // Use float4 vectorization only once each SM receives at least one full 256-thread block
        // of float4 vectors; below that, scalar 1D keeps 4x more warps in flight to hide latency.
        const bool vec4_ok =
            ((total & 3) == 0) &&
            ((((uintptr_t) dst) & 15u) == 0u) &&
            ((((uintptr_t) tmp_splitk) & 15u) == 0u) &&
            ((total >> 2) >= (int64_t) nsm * 256);
        if (vec4_ok) {
            const int total4 = (int) (total >> 2);
            const int bdim   = 256;
            const int rgrid  = (total4 + bdim - 1) / bdim;
            q8_0_splitk_reduce_1d_vec4_kernel<<<rgrid, bdim, 0, stream>>>(tmp_splitk, dst, total4, split_k);
        } else {
            const int bdim  = choose_splitk_reduce_bdim(total, 1, nsm);
            const int rgrid = (int) ((total + bdim - 1) / bdim);
            q8_0_splitk_reduce_1d_kernel<<<rgrid, bdim, 0, stream>>>(tmp_splitk, dst, (int) total, split_k);
        }
        return;
    }
    const int bdim = choose_splitk_reduce_bdim(M, N, nsm);
    const dim3 rgrid((M + bdim - 1) / bdim, N, 1);
    q8_0_splitk_reduce_2d_kernel<<<rgrid, bdim, 0, stream>>>(tmp_splitk, dst, M, N, d_col_stride, split_k);
}

static inline constexpr bool q8_0_fast_bn_supported(int bn) {
    return bn == 16 || bn == 24 || bn == 32 || bn == 40 || bn == 48 || bn == 64 || bn == 80;
}

static inline size_t q8_0_fast_smem_bytes(int bm, int bn) {
    return (size_t) 2 * ((size_t) bm * 144 + (size_t) bn * sizeof(block_q8_1_mmq));
}

template <int BN>
static inline int q8_0_fast_bm64_max_blocks_per_sm(int dev_id, size_t smem) {
    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    int mb = cache[dev_id].load(std::memory_order_relaxed);
    if (mb > 0) {
        return mb;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<64, BN, 2>), smem);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, q8_0_gemm_fast_splitk<64, BN, 2>, 128, smem));
    mb = mb > 0 ? mb : 1;
    cache[dev_id].store(mb, std::memory_order_relaxed);
    return mb;
}

template <int BN>
static inline void launch_q8_0_fast_split_k(
        const void * x, const void * y, float * dst, float * tmp_splitk,
        int M, int N, int K, int64_t x_row_stride_bytes, int64_t d_col_stride,
        int grid_x, int split_k, int nsm, size_t smem, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT((q8_0_gemm_fast_splitk<64, BN, 2>), smem);
    q8_0_gemm_fast_splitk<64, BN, 2><<<dim3(grid_x, split_k, 1), 128, smem, stream>>>(
        reinterpret_cast<const uint8_t *>(x),
        reinterpret_cast<const block_q8_1_mmq *>(y),
        dst, split_k > 1 ? tmp_splitk : nullptr, M, N, K, x_row_stride_bytes, d_col_stride, split_k);
    if (split_k > 1) {
        CUDA_CHECK(cudaGetLastError());
        launch_splitk_reduce(tmp_splitk, dst, M, N, d_col_stride, split_k, nsm, stream);
    }
}

#else

static inline constexpr bool q8_0_fast_bn_supported(int bn) {
    GGML_UNUSED(bn);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace ggml_cuda_q8_fast
