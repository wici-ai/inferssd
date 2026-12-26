#include "gated_delta_net.cuh"

#include <array>
#include <atomic>
#include <mutex>
#include <vector>

// planes_t: the state after token t into plane n_tokens - 1 - t of `planes` (strides sp1 from a plane to the next, sp2
// from a sequence to the next, in floats), and dst holds the attention output alone
template <int S_v, bool KDA, bool planes_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       t_begin,
                                     int64_t       t_end,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     float *       planes,
                                     int64_t       sp1,
                                     int64_t       sp2) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    float *       attn_data        = dst;
    float *       state            = dst + attn_score_elems;

    const int64_t state_offset = (sequence * H + h_idx) * S_v * S_v;
    state += state_offset;
    // with planes, a launch after the first starts from the plane of the token before it
    curr_state += (planes_t && t_begin > 0 ? sequence * sp2 + h_idx * S_v * S_v : state_offset) + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v + t_begin * S_v * H;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    for (int t = (int) t_begin; t < (int) t_end; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (planes_t) {
            float * plane = planes + (n_tokens - 1 - t) * sp1 + sequence * sp2 + h_idx * S_v * S_v + col * S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                plane[i]    = s_shard[r];
            }
        }
    }

    if constexpr (!planes_t) {
        // Write state back to global memory (transposed layout)
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// 4-column-per-warp F32 Gated Delta Net kernel for S_v == 128, !KDA, !planes_t, warp_size == 32.
// Processes 4 state columns per warp (8 cols/CTA with 2 warps/CTA), cutting q/k/g/beta
// global reads and expf 4x while preserving the exact element-to-lane mapping (r * 32 + lane)
// and arithmetic order of gated_delta_net_cuda for bitwise-identical F32 outputs.
static __global__ void __launch_bounds__(64, 4)
gated_delta_net_cuda_128_4col(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * curr_state, // later dispatches read the previous state in dst
        float *       dst,
        int64_t       H,
        int64_t       n_tokens,
        int64_t       t_begin,
        int64_t       t_end,
        int64_t       n_seqs,
        int64_t       sq1,
        int64_t       sq2,
        int64_t       sq3,
        int64_t       sv1,
        int64_t       sv2,
        int64_t       sv3,
        int64_t       sb1,
        int64_t       sb2,
        int64_t       sb3,
        const uint3   neqk1_magic,
        const uint3   rq3_magic,
        float         scale) {
    constexpr int S_v  = 128;
    constexpr int COLS = 4;
    constexpr int R    = S_v / 32; // 4
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      warp_id  = threadIdx.y;
    const int      col0     = (blockIdx.z * blockDim.y + warp_id) * COLS;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data    = dst + (sequence * n_tokens * H + h_idx) * S_v + t_begin * S_v * H;
    const int64_t state_offset = (sequence * H + h_idx) * S_v * S_v;
    const float * state_in_v   = curr_state + state_offset;

    float s_shard[COLS][R];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s_shard[c][r] = state_in_v[(col0 + c) * S_v + r * 32 + lane];
        }
    }

    for (int t = (int) t_begin; t < (int) t_end; ++t) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float beta_val = beta[gb_offset];
        const float g_val    = expf(g[gb_offset]);

        float k_reg[R];
        float q_reg[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = r * 32 + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        float kv[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                kv_shard += s_shard[c][r] * k_reg[r];
            }
            kv[c] = kv_shard;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                kv[c] += __shfl_xor_sync(0xffffffffu, kv[c], off, 32);
            }
        }

        float ap[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float delta_col = (v_t[col0 + c] - g_val * kv[c]) * beta_val;
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // Preserve the one-column kernel's FMA contraction so CUDA and HIP stay bitwise identical.
                s_shard[c][r] = fmaf(g_val, s_shard[c][r], k_reg[r] * delta_col);
                attn_partial += s_shard[c][r] * q_reg[r];
            }
            ap[c] = attn_partial;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                ap[c] += __shfl_xor_sync(0xffffffffu, ap[c], off, 32);
            }
        }

        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                attn_data[col0 + c] = ap[c] * scale;
            }
        }
        attn_data += S_v * H;
    }

    float * state_out_v = dst + S_v * H * n_tokens * n_seqs + state_offset;
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            state_out_v[(col0 + c) * S_v + r * 32 + lane] = s_shard[c][r];
        }
    }
}

template <bool KDA, bool planes_t>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, float * planes_d, int64_t sp1, int64_t sp2, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int dev_id    = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[dev_id].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    // at most GGML_GATED_DELTA_NET_TOKENS_PER_DISPATCH tokens a launch; a launch after the first starts from the state
    // the one before wrote to dst (with planes, to the plane of its last token), which the stream orders before it
    const int64_t chunk = GGML_GATED_DELTA_NET_TOKENS_PER_DISPATCH;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk) {
        const int64_t t1      = std::min(t0 + chunk, n_tokens);
        const float * state_d = t0 == 0 ? s_d : planes_t ? planes_d + (n_tokens - t0) * sp1 : dst_d + S_v * H * n_tokens * n_seqs;
        switch (S_v) {
            case 16:
                gated_delta_net_cuda<16, KDA, planes_t><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                    n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2);
                break;
            case 32:
                gated_delta_net_cuda<32, KDA, planes_t><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                    n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2);
                break;
            case 64: {
                gated_delta_net_cuda<64, KDA, planes_t><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                    n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2);
                break;
            }
            case 128: {
                // Only use 4-col for final-state (!planes_t) dispatches: when rollback planes
                // are enabled, every token writes the entire S_v*S_v state (2 MiB/token at H=32),
                // making the kernel global-store-bound. For these stores, 1-col exposes twice
                // as many blocks and four times as many warps as 4-col.
                if constexpr (!KDA && !planes_t) {
                    const int nsm = ggml_cuda_info().devices[dev_id].nsm;
                    // Query how many 1-col blocks fit simultaneously in one full GPU wave.
                    // When the 1-col grid (H * n_seqs * 32 blocks) fits inside a single wave,
                    // each warp finishes 1 column in parallel; switching to 4 columns/warp
                    // serializes 4 columns per warp and loses ~8-10%. Once 1-col spills beyond
                    // one wave (grid_1col > max_blocks_1col * nsm), 4-col keeps work in fewer
                    // waves while cutting q/k/g/beta loads and expf 4x.
                    static std::array<std::atomic<int>, GGML_CUDA_MAX_DEVICES> max_blocks_1col_cache = {};
                    int max_blocks_1col = max_blocks_1col_cache[dev_id].load(std::memory_order_relaxed);
                    if (max_blocks_1col == 0) {
                        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &max_blocks_1col,
                            gated_delta_net_cuda<128, false, planes_t>,
                            block_dims.x * block_dims.y * block_dims.z, 0));
                        max_blocks_1col = max_blocks_1col > 0 ? max_blocks_1col : 1;
                        max_blocks_1col_cache[dev_id].store(max_blocks_1col, std::memory_order_relaxed);
                    }
                    const int64_t chunk_tokens = t1 - t0;
                    const int64_t grid_1col    = H * n_seqs * (int64_t) grid_dims.z;
                    // Per-dispatch chunk_tokens >= 4 amortizes state load/store and excludes
                    // 1-3 token decodes as well as short final dispatches after 512-token chunks.
                    const bool use_4col =
                        warp_size == 32 && WARP_SIZE == 32 &&
                        chunk_tokens >= 4 &&
                        grid_1col > (int64_t) max_blocks_1col * nsm;
                    if (use_4col) {
                        constexpr int num_warps_4col = 2;
                        const dim3 grid4(H, n_seqs, 128 / (num_warps_4col * 4));
                        const dim3 block4(32, num_warps_4col, 1);
                        gated_delta_net_cuda_128_4col<<<grid4, block4, 0, stream>>>(
                            q_d, k_d, v_d, g_d, b_d, state_d, dst_d,
                            H, n_tokens, t0, t1, n_seqs,
                            sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                            neqk1_magic, rq3_magic, scale);
                        break;
                    }
                }
                gated_delta_net_cuda<128, KDA, planes_t><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                    n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2);
                break;
            }
            default:
                GGML_ABORT("fatal error");
                break;
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // the state after each token into the planes, if given (ggml_gated_delta_net_planes)
    ggml_tensor * planes   = dst->src[6];
    float *       planes_d = planes ? (float *) planes->data : nullptr;
    const int64_t sp1      = planes ? planes->nb[1] / sizeof(float) : 0;
    const int64_t sp2      = planes ? planes->nb[2] / sizeof(float) : 0;

    if (kda) {
        if (planes) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream);
        }
    } else {
        if (planes) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream);
        }
    }
}

extern "C" cudaError_t ggml_cuda_malloc_reclaiming(void ** ptr, size_t size, int device);

// Strict-F32 O(1)-VRAM speculative rollback replay for Gated Delta Net:
// Replays accepted prefix tokens [0, k_step) from pre-step F32 snapshots
// (S_prev, R_prev) using per-token F32 replay buffers (k, v, gate, beta, conv x)
// back into live state tensors, matching gated_delta_net_cuda arithmetic order
// for 0-ULP bitwise parity.
namespace {

struct gdn_replay_dev_args {
    int32_t       cell_ids[GGML_GDN_REPLAY_MAX_SEQS];
    int32_t       k_steps[GGML_GDN_REPLAY_MAX_SEQS];
    uint32_t      tiny_planes[GGML_GDN_REPLAY_MAX_SEQS];
    float *       s_live[GGML_GDN_REPLAY_MAX_LAYERS];
    const float * s_prev[GGML_GDN_REPLAY_MAX_LAYERS];
    const float * kv_buf[GGML_GDN_REPLAY_MAX_LAYERS];
    const float * gb_buf[GGML_GDN_REPLAY_MAX_LAYERS];
    float *       r_live[GGML_GDN_REPLAY_MAX_LAYERS];
    const float * r_prev[GGML_GDN_REPLAY_MAX_LAYERS];
    const float * rx_buf[GGML_GDN_REPLAY_MAX_LAYERS];
    void *        tiny_ptrs[GGML_GDN_REPLAY_MAX_TINY];
    size_t        tiny_row_bytes[GGML_GDN_REPLAY_MAX_TINY];
};

template <int S_v>
static __global__ void gdn_replay_s_kernel(
        const gdn_replay_dev_args * __restrict__ args,
        int32_t n_rs_seq, int32_t H_v, int32_t H_k) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane   = S_v / warp_size;
    constexpr int COLS            = 4;
    constexpr int warps_per_block = (warp_size <= 32) ? 4 : 2;
    constexpr int cols_per_block  = warps_per_block * COLS;
    static_assert(S_v % cols_per_block == 0, "S_v must be a multiple of cols_per_block");
    constexpr int blocks_per_head = S_v / cols_per_block;

    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int h_idx   = blockIdx.x / blocks_per_head;
    const int col_grp = blockIdx.x % blocks_per_head;
    const int col0    = col_grp * cols_per_block + warp_id * COLS;
    const int s_idx   = blockIdx.y;
    const int l_idx   = blockIdx.z;

    if (h_idx >= H_v || col0 >= S_v) { return; }

    const int cell   = args->cell_ids[s_idx];
    const int k_step = args->k_steps[s_idx];
    if (k_step < 0) { return; }

    const int64_t state_stride = (int64_t) S_v * S_v * H_v;
    const int64_t head_base    = (int64_t) cell * state_stride + (int64_t) h_idx * S_v * S_v;
    const float * sp_head      = args->s_prev[l_idx] + head_base;

    float s_shard[COLS][rows_per_lane];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float * sp_col = sp_head + (int64_t) (col0 + c) * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[c][r] = sp_col[r * warp_size + lane];
        }
    }

    if (k_step > 0) {
        const int k_dim  = H_k * S_v;
        const int v_dim  = H_v * S_v;
        const int kv_dim = k_dim + v_dim;
        const int gb_dim = 2 * H_v;
        const int h_k    = h_idx % H_k;

        const float * kv_seq = args->kv_buf[l_idx] + (int64_t) cell * n_rs_seq * kv_dim;
        const float * gb_seq = args->gb_buf[l_idx] + (int64_t) cell * n_rs_seq * gb_dim;

        for (int t = 0; t < k_step; ++t) {
            const float * kv_t = kv_seq + (int64_t) t * kv_dim;
            const float * k_t  = kv_t + (int64_t) h_k * S_v;
            const float * v_t  = kv_t + k_dim + (int64_t) h_idx * S_v;
            const float * gb_t = gb_seq + (int64_t) t * gb_dim;

            const float g_val    = expf(gb_t[h_idx]);
            const float beta_val = gb_t[H_v + h_idx];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                k_reg[r] = k_t[r * warp_size + lane];
            }

            float kv[COLS];
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    kv_shard += s_shard[c][r] * k_reg[r];
                }
                kv[c] = warp_reduce_sum<warp_size>(kv_shard);
            }

#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float delta_col = (v_t[col0 + c] - g_val * kv[c]) * beta_val;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    s_shard[c][r] = fmaf(g_val, s_shard[c][r], k_reg[r] * delta_col);
                }
            }
        }
    }

    float * s_out_head = args->s_live[l_idx] + head_base;
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        float * s_out_col = s_out_head + (int64_t) (col0 + c) * S_v;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_out_col[r * warp_size + lane] = s_shard[c][r];
        }
    }
}

static __global__ void gdn_replay_r_kernel(
        const gdn_replay_dev_args * __restrict__ args,
        int32_t n_rs_seq, int32_t conv_cols, int32_t conv_channels) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_channels) { return; }
    const int s_idx = blockIdx.y;
    const int l_idx = blockIdx.z;

    const int cell   = args->cell_ids[s_idx];
    const int k_step = args->k_steps[s_idx];
    if (k_step < 0) { return; }

    const int64_t r_stride = (int64_t) conv_cols * conv_channels;
    float *       r_out    = args->r_live[l_idx] + (int64_t) cell * r_stride + (int64_t) ch * conv_cols;
    const float * r_in     = args->r_prev[l_idx] + (int64_t) cell * r_stride + (int64_t) ch * conv_cols;
    const float * rx_seq   = args->rx_buf[l_idx] ? (args->rx_buf[l_idx] + (int64_t) cell * n_rs_seq * conv_channels) : nullptr;

    for (int j = 0; j < conv_cols; ++j) {
        const int pos = k_step + j;
        if (pos < conv_cols) {
            r_out[j] = r_in[pos];
        } else {
            const int t = pos - conv_cols;
            r_out[j] = rx_seq[(int64_t) t * conv_channels + ch];
        }
    }
}

static __global__ void gdn_replay_tiny_planes_kernel(
        const gdn_replay_dev_args * __restrict__ args,
        int32_t plane_stride) {
    const int s_idx = blockIdx.y;
    const int t_idx = blockIdx.z;

    const int      cell_id   = args->cell_ids[s_idx];
    const uint32_t plane     = args->tiny_planes[s_idx];
    const size_t   row_bytes = args->tiny_row_bytes[t_idx];
    if (plane == 0 || row_bytes == 0) { return; }

    uint8_t *       base = (uint8_t *) args->tiny_ptrs[t_idx];
    const uint8_t * src  = base + (size_t(cell_id) + size_t(plane) * size_t(plane_stride)) * row_bytes;
    uint8_t *       dst  = base + size_t(cell_id) * row_bytes;

    const size_t tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;

    if (((uintptr_t) src & 15u) == 0 && ((uintptr_t) dst & 15u) == 0 && (row_bytes & 15u) == 0) {
        const size_t  n_vec = row_bytes >> 4;
        const uint4 * src4  = (const uint4 *) src;
        uint4 *       dst4  = (uint4 *) dst;
        for (size_t i = tid; i < n_vec; i += stride) {
            dst4[i] = src4[i];
        }
    } else {
        for (size_t i = tid; i < row_bytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

struct gdn_replay_pending_entry {
    ggml_backend_cuda_context * owner;
    cudaStream_t                stream;
    cudaEvent_t                 ev;
    uintptr_t                   lo;
    uintptr_t                   hi;
};

struct gdn_replay_device_tracker {
    std::mutex                           mtx;
    std::atomic<uint32_t>                pending_count{0};
    std::vector<gdn_replay_pending_entry> pending;
};

static std::array<gdn_replay_device_tracker, GGML_CUDA_MAX_DEVICES> g_gdn_replay_trackers;

static void gdn_replay_prune_locked(gdn_replay_device_tracker & tr) {
    size_t write = 0;
    for (size_t i = 0; i < tr.pending.size(); ++i) {
        const cudaError_t q = cudaEventQuery(tr.pending[i].ev);
        if (q == cudaSuccess) {
            continue;
        }
        if (q != cudaErrorNotReady) {
            CUDA_CHECK(q);
        }
        tr.pending[write++] = tr.pending[i];
    }
    tr.pending.resize(write);
    tr.pending_count.store((uint32_t) tr.pending.size(), std::memory_order_release);
}

} // namespace

// Owned per ggml_backend_cuda_context; lazily allocated via ggml_cuda_malloc_reclaiming
// and released by ggml_cuda_gdn_replay_free_ctx() before context destruction.
struct ggml_cuda_gdn_replay_ctx_state {
    std::mutex            mtx;
    int                   device            = -1;
    gdn_replay_dev_args * d_args[2]         = { nullptr, nullptr };
    gdn_replay_dev_args * h_args[2]         = { nullptr, nullptr };
    cudaEvent_t           done_ev[2]        = { nullptr, nullptr };
    bool                  slot_in_flight[2] = { false, false };
    int                   ring_idx          = 0;
};

static bool gdn_replay_ensure_ctx_state(ggml_backend_cuda_context & ctx) {
    if (ctx.gdn_replay_state) {
        return true;
    }
    if (ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    auto * st = new ggml_cuda_gdn_replay_ctx_state();
    st->device = ctx.device;
    for (int i = 0; i < 2; ++i) {
        void * d_ptr = nullptr;
        if (ggml_cuda_malloc_reclaiming(&d_ptr, sizeof(gdn_replay_dev_args), ctx.device) != cudaSuccess) {
            (void) cudaGetLastError();
            ctx.gdn_replay_state = st;
            ggml_cuda_gdn_replay_free_ctx(ctx);
            return false;
        }
        st->d_args[i] = (gdn_replay_dev_args *) d_ptr;
        if (cudaMallocHost(&st->h_args[i], sizeof(gdn_replay_dev_args)) != cudaSuccess) {
            (void) cudaGetLastError();
            ctx.gdn_replay_state = st;
            ggml_cuda_gdn_replay_free_ctx(ctx);
            return false;
        }
        if (cudaEventCreateWithFlags(&st->done_ev[i], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            ctx.gdn_replay_state = st;
            ggml_cuda_gdn_replay_free_ctx(ctx);
            return false;
        }
    }
    ctx.gdn_replay_state = st;
    return true;
}

bool ggml_cuda_gdn_replay_prepare(ggml_backend_cuda_context & ctx) {
    return gdn_replay_ensure_ctx_state(ctx);
}

void ggml_cuda_gdn_replay_free_ctx(ggml_backend_cuda_context & ctx) {
    auto * st = ctx.gdn_replay_state;
    if (!st) {
        return;
    }
    ctx.gdn_replay_state = nullptr;

    const int device = st->device;
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        ggml_cuda_set_device(device);
        {
            std::lock_guard<std::mutex> lock(st->mtx);
            for (int i = 0; i < 2; ++i) {
                if (st->slot_in_flight[i] && st->done_ev[i]) {
                    CUDA_CHECK(cudaEventSynchronize(st->done_ev[i]));
                    st->slot_in_flight[i] = false;
                }
            }
        }
        auto & tr = g_gdn_replay_trackers[device];
        {
            std::lock_guard<std::mutex> tlock(tr.mtx);
            size_t write = 0;
            for (size_t i = 0; i < tr.pending.size(); ++i) {
                if (tr.pending[i].owner != &ctx) {
                    tr.pending[write++] = tr.pending[i];
                }
            }
            tr.pending.resize(write);
            tr.pending_count.store((uint32_t) tr.pending.size(), std::memory_order_release);
        }
        for (int i = 0; i < 2; ++i) {
            if (st->done_ev[i]) { CUDA_CHECK(cudaEventDestroy(st->done_ev[i])); }
            if (st->h_args[i])  { CUDA_CHECK(cudaFreeHost(st->h_args[i])); }
            if (st->d_args[i])  { CUDA_CHECK(cudaFree(st->d_args[i])); }
        }
    }
    delete st;
}

void ggml_cuda_gdn_replay_wait_stream(int device, cudaStream_t stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) { return; }
    auto & tr = g_gdn_replay_trackers[device];
    if (tr.pending_count.load(std::memory_order_acquire) == 0) { return; }
    std::lock_guard<std::mutex> lock(tr.mtx);
    gdn_replay_prune_locked(tr);
    for (const auto & e : tr.pending) {
        if (e.stream != stream) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, e.ev, 0));
        }
    }
}

void ggml_cuda_gdn_replay_sync_if_overlaps(int device, const void * ptr, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !ptr || size == 0) { return; }
    auto & tr = g_gdn_replay_trackers[device];
    if (tr.pending_count.load(std::memory_order_acquire) == 0) { return; }
    const uintptr_t a = (uintptr_t) ptr;
    const uintptr_t b = a + size;
    std::lock_guard<std::mutex> lock(tr.mtx);
    gdn_replay_prune_locked(tr);
    size_t write = 0;
    for (size_t i = 0; i < tr.pending.size(); ++i) {
        const auto & e = tr.pending[i];
        if (b > e.lo && a < e.hi) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaEventSynchronize(e.ev));
            continue;
        }
        tr.pending[write++] = e;
    }
    tr.pending.resize(write);
    tr.pending_count.store((uint32_t) tr.pending.size(), std::memory_order_release);
}

void ggml_cuda_gdn_replay_sync_stream(int device, cudaStream_t stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) { return; }
    auto & tr = g_gdn_replay_trackers[device];
    if (tr.pending_count.load(std::memory_order_acquire) == 0) { return; }
    std::lock_guard<std::mutex> lock(tr.mtx);
    size_t write = 0;
    for (size_t i = 0; i < tr.pending.size(); ++i) {
        if (tr.pending[i].stream != stream) {
            tr.pending[write++] = tr.pending[i];
        }
    }
    tr.pending.resize(write);
    tr.pending_count.store((uint32_t) tr.pending.size(), std::memory_order_release);
}

bool ggml_cuda_gdn_replay_layers(ggml_backend_cuda_context & ctx, const ggml_gdn_replay_params * p) {
    const int device = ctx.device;
    if (!p || device < 0 || device >= GGML_CUDA_MAX_DEVICES) { return false; }
    if (p->n_layers <= 0 || p->n_layers > GGML_GDN_REPLAY_MAX_LAYERS) { return false; }
    if (p->n_seqs_replay <= 0 || p->n_seqs_replay > GGML_GDN_REPLAY_MAX_SEQS) { return false; }
    if (p->n_tiny_tensors < 0 || p->n_tiny_tensors > GGML_GDN_REPLAY_MAX_TINY) { return false; }
    if (p->S_v != 64 && p->S_v != 128) { return false; }
    if (p->H_v <= 0 || p->H_k <= 0 || (p->H_v % p->H_k) != 0) { return false; }
    if (p->n_rs_seq < 0 || p->conv_cols < 0 || p->conv_channels < 0) { return false; }
    if (!p->h_cell_ids || !p->h_k_steps || !p->h_s_live || !p->h_s_prev) { return false; }

    int32_t  max_cell       = 0;
    int32_t  max_k_step     = 0;
    uint32_t max_tiny_plane = 0;
    for (int i = 0; i < p->n_seqs_replay; ++i) {
        const int32_t cid = p->h_cell_ids[i];
        if (cid < 0) { return false; }
        // Reject duplicate destination cells that would race concurrently on the same live state.
        for (int j = 0; j < i; ++j) {
            if (p->h_cell_ids[j] == cid) { return false; }
        }
        if (p->h_k_steps[i] < 0 || p->h_k_steps[i] > p->n_rs_seq) { return false; }
        if (p->n_tiny_tensors > 0 && cid >= p->tiny_plane_stride) { return false; }
        if (cid > max_cell) { max_cell = cid; }
        if (p->h_k_steps[i] > max_k_step) { max_k_step = p->h_k_steps[i]; }
        if (p->h_tiny_planes && p->h_tiny_planes[i] > max_tiny_plane) {
            max_tiny_plane = p->h_tiny_planes[i];
        }
    }

    const bool do_conv = (p->conv_cols > 0 && p->conv_channels > 0);
    if (max_k_step > 0 && (!p->h_kv_buf || !p->h_gb_buf)) { return false; }
    if (do_conv) {
        if (!p->h_r_live || !p->h_r_prev) { return false; }
        if (max_k_step > 0 && !p->h_rx_buf) { return false; }
    }
    if (p->n_tiny_tensors > 0) {
        if (p->tiny_plane_stride <= 0 || !p->h_tiny_planes || !p->h_tiny_ptrs || !p->h_tiny_row_bytes) {
            return false;
        }
    }

    for (int l = 0; l < p->n_layers; ++l) {
        if (!p->h_s_live[l] || !p->h_s_prev[l]) { return false; }
        if (max_k_step > 0 && (!p->h_kv_buf[l] || !p->h_gb_buf[l])) { return false; }
        if (do_conv) {
            if (!p->h_r_live[l] || !p->h_r_prev[l]) { return false; }
            if (max_k_step > 0 && !p->h_rx_buf[l]) { return false; }
        }
    }
    for (int t = 0; t < p->n_tiny_tensors; ++t) {
        if (p->h_tiny_row_bytes[t] > 0 && !p->h_tiny_ptrs[t]) { return false; }
    }

    if (!gdn_replay_ensure_ctx_state(ctx)) {
        return false;
    }
    auto & st = *ctx.gdn_replay_state;
    std::lock_guard<std::mutex> lock(st.mtx);
    ggml_cuda_set_device(device);

    // Launch directly on this backend context's compute stream so producer GDN writes
    // (including cached CUDA graph launches) are strictly ordered before replay reads.
    cudaStream_t stream = ctx.stream();

    const int slot = st.ring_idx;
    st.ring_idx ^= 1;
    // Fence descriptor reuse through the completion of the last kernel reading d_args[slot].
    if (st.slot_in_flight[slot]) {
        CUDA_CHECK(cudaEventSynchronize(st.done_ev[slot]));
        st.slot_in_flight[slot] = false;
    }

    // Prune the completed slot before re-recording its event, so a new submission
    // cannot keep the old range alive. Order against other streams at the same time.
    ggml_cuda_gdn_replay_wait_stream(device, stream);

    gdn_replay_dev_args & h_args = *st.h_args[slot];
    for (int i = 0; i < p->n_seqs_replay; ++i) {
        h_args.cell_ids[i]    = p->h_cell_ids[i];
        h_args.k_steps[i]     = p->h_k_steps[i];
        h_args.tiny_planes[i] = p->h_tiny_planes ? p->h_tiny_planes[i] : 0u;
    }
    for (int l = 0; l < p->n_layers; ++l) {
        h_args.s_live[l] = p->h_s_live[l];
        h_args.s_prev[l] = p->h_s_prev[l];
        h_args.kv_buf[l] = p->h_kv_buf ? p->h_kv_buf[l] : nullptr;
        h_args.gb_buf[l] = p->h_gb_buf ? p->h_gb_buf[l] : nullptr;
        h_args.r_live[l] = do_conv ? p->h_r_live[l] : nullptr;
        h_args.r_prev[l] = do_conv ? p->h_r_prev[l] : nullptr;
        h_args.rx_buf[l] = (do_conv && p->h_rx_buf) ? p->h_rx_buf[l] : nullptr;
    }
    size_t max_tiny_bytes = 0;
    for (int t = 0; t < p->n_tiny_tensors; ++t) {
        h_args.tiny_ptrs[t]      = p->h_tiny_ptrs[t];
        h_args.tiny_row_bytes[t] = p->h_tiny_row_bytes[t];
        if (p->h_tiny_row_bytes[t] > max_tiny_bytes) {
            max_tiny_bytes = p->h_tiny_row_bytes[t];
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(st.d_args[slot], &h_args, sizeof(h_args), cudaMemcpyHostToDevice, stream));

    const int warp_size       = ggml_cuda_info().devices[device].warp_size;
    const int eff_warp        = warp_size < p->S_v ? warp_size : p->S_v;
    const int warps_per_block = (eff_warp <= 32) ? 4 : 2;
    const int cols_per_block  = warps_per_block * 4;
    const dim3 s_block((unsigned) eff_warp, (unsigned) warps_per_block, 1);
    const dim3 s_grid((unsigned) (p->H_v * (p->S_v / cols_per_block)), (unsigned) p->n_seqs_replay, (unsigned) p->n_layers);

    if (p->S_v == 128) {
        gdn_replay_s_kernel<128><<<s_grid, s_block, 0, stream>>>(
            st.d_args[slot], p->n_rs_seq, p->H_v, p->H_k);
    } else {
        gdn_replay_s_kernel<64><<<s_grid, s_block, 0, stream>>>(
            st.d_args[slot], p->n_rs_seq, p->H_v, p->H_k);
    }
    CUDA_CHECK(cudaGetLastError());

    if (do_conv) {
        const dim3 r_block(256, 1, 1);
        const dim3 r_grid((unsigned) ((p->conv_channels + 255) / 256), (unsigned) p->n_seqs_replay, (unsigned) p->n_layers);
        gdn_replay_r_kernel<<<r_grid, r_block, 0, stream>>>(
            st.d_args[slot], p->n_rs_seq, p->conv_cols, p->conv_channels);
        CUDA_CHECK(cudaGetLastError());
    }

    if (p->n_tiny_tensors > 0 && max_tiny_bytes > 0) {
        const size_t   n_vec    = (max_tiny_bytes + 15u) >> 4;
        const unsigned blocks_x = (unsigned) std::min<size_t>(std::max<size_t>((n_vec + 255u) / 256u, 1u), 64u);
        const dim3 t_block(256, 1, 1);
        const dim3 t_grid(blocks_x, (unsigned) p->n_seqs_replay, (unsigned) p->n_tiny_tensors);
        gdn_replay_tiny_planes_kernel<<<t_grid, t_block, 0, stream>>>(
            st.d_args[slot], p->tiny_plane_stride);
        CUDA_CHECK(cudaGetLastError());
    }

    // Record completion event AFTER the last kernel reading d_args[slot].
    CUDA_CHECK(cudaEventRecord(st.done_ev[slot], stream));
    st.slot_in_flight[slot] = true;

    if (p->sync) {
        CUDA_CHECK(cudaEventSynchronize(st.done_ev[slot]));
        st.slot_in_flight[slot] = false;
        return true;
    }

    uintptr_t lo = UINTPTR_MAX;
    uintptr_t hi = 0;
    const size_t n_cells = (size_t) max_cell + 1u;
    const size_t s_bytes = n_cells * (size_t) p->S_v * (size_t) p->S_v * (size_t) p->H_v * sizeof(float);
    const size_t r_bytes = do_conv
        ? (n_cells * (size_t) p->conv_cols * (size_t) p->conv_channels * sizeof(float))
        : 0u;
    auto track = [&](const void * ptr, size_t nb) {
        if (!ptr || nb == 0) { return; }
        const uintptr_t a = (uintptr_t) ptr;
        if (a < lo) { lo = a; }
        if (a + nb > hi) { hi = a + nb; }
    };
    // Buffer writes and clears on the per-thread stream must also wait for replay
    // reads, even when the snapshots and token buffers are separate from live state.
    const size_t token_bytes = n_cells * (size_t) p->n_rs_seq * sizeof(float);
    for (int l = 0; l < p->n_layers; ++l) {
        track(p->h_s_live[l], s_bytes);
        track(p->h_s_prev[l], s_bytes);
        if (max_k_step > 0) {
            track(p->h_kv_buf[l], token_bytes * ((size_t) p->H_k + p->H_v) * p->S_v);
            track(p->h_gb_buf[l], token_bytes * 2 * p->H_v);
        }
        if (do_conv) {
            track(p->h_r_live[l], r_bytes);
            track(p->h_r_prev[l], r_bytes);
            if (max_k_step > 0) {
                track(p->h_rx_buf[l], token_bytes * p->conv_channels);
            }
        }
    }
    for (int t = 0; t < p->n_tiny_tensors; ++t) {
        const size_t rows = n_cells + (size_t) max_tiny_plane * (size_t) p->tiny_plane_stride;
        track(p->h_tiny_ptrs[t], p->h_tiny_row_bytes[t] * rows);
    }

    auto & tr = g_gdn_replay_trackers[device];
    {
        std::lock_guard<std::mutex> tlock(tr.mtx);
        gdn_replay_prune_locked(tr);
        tr.pending.push_back({ &ctx, stream, st.done_ev[slot], lo, hi });
        tr.pending_count.store((uint32_t) tr.pending.size(), std::memory_order_release);
    }
    return true;
}
