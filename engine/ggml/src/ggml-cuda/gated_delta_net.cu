#include "gated_delta_net.cuh"
#include <algorithm>
#include <atomic>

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
                                     int64_t       sp2,
                                     block_q8_0 *  s_prev_q8 = nullptr,
                                     float *       state_dst = nullptr) {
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

    // Fast vectorized float4 (LDG.128/STG.128) + sub-warp-8 Q8_0 snapshot path for S_v == 128 on 32-lane warps.
    // Enabled identically for both planes_t=false and planes_t=true so chained plane comparisons match bit-for-bit.
    if constexpr (!KDA && S_v == 128 && warp_size == 32) {
        float * state_out_v = (!planes_t && state_dst != nullptr && t_end == n_tokens) ? (state_dst + state_offset) : state;
        const bool aligned16 =
            ((((uintptr_t) curr_state | (uintptr_t) q | (uintptr_t) k | (uintptr_t) (planes_t ? planes : state_out_v)) & 15u) == 0u) &&
            (((sq1 | sq2 | sq3 | (planes_t ? (sp1 | sp2) : 0)) & 3) == 0);
        if (aligned16) {
        float4 s4 = reinterpret_cast<const float4 *>(curr_state)[lane];

        if (!planes_t && s_prev_q8 != nullptr && t_begin == 0) {
            // 8 consecutive lanes own 32 contiguous floats = 1 exact block_q8_0.
            float amax = fmaxf(fmaxf(fabsf(s4.x), fabsf(s4.y)), fmaxf(fabsf(s4.z), fabsf(s4.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            const float d     = amax / 127.0f;
            const float inv_d = d != 0.0f ? (127.0f / amax) : 0.0f;
            const int blk = lane >> 3;
            const int sub = lane & 7;
            block_q8_0 * dst_q8 = s_prev_q8 + ((state_offset + col * S_v) >> 5) + blk;
            if (sub == 0) {
                dst_q8->d = __float2half(d);
            }
            const int8_t q0 = (int8_t) lrintf(s4.x * inv_d);
            const int8_t q1 = (int8_t) lrintf(s4.y * inv_d);
            const int8_t q2 = (int8_t) lrintf(s4.z * inv_d);
            const int8_t q3 = (int8_t) lrintf(s4.w * inv_d);
            const int base = sub << 2;
            dst_q8->qs[base + 0] = q0;
            dst_q8->qs[base + 1] = q1;
            dst_q8->qs[base + 2] = q2;
            dst_q8->qs[base + 3] = q3;
        }

        for (int t = (int) t_begin; t < (int) t_end; t++) {
            const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
            const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
            const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

            const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
            const float beta_val = beta[gb_offset];
            const float g_val    = expf(g[gb_offset]);

            const float4 k4 = reinterpret_cast<const float4 *>(k_t)[lane];
            const float4 q4 = reinterpret_cast<const float4 *>(q_t)[lane];

            const float kv_shard = fmaf(s4.x, k4.x, fmaf(s4.y, k4.y, fmaf(s4.z, k4.z, s4.w * k4.w)));
            const float kv_col   = warp_reduce_sum<32>(kv_shard);
            const float delta    = (v_t[col] - g_val * kv_col) * beta_val;

            s4.x = fmaf(g_val, s4.x, k4.x * delta);
            s4.y = fmaf(g_val, s4.y, k4.y * delta);
            s4.z = fmaf(g_val, s4.z, k4.z * delta);
            s4.w = fmaf(g_val, s4.w, k4.w * delta);

            const float attn_partial = fmaf(s4.x, q4.x, fmaf(s4.y, q4.y, fmaf(s4.z, q4.z, s4.w * q4.w)));
            const float attn_col     = warp_reduce_sum<32>(attn_partial);
            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
            attn_data += S_v * H;

            if constexpr (planes_t) {
                float * plane = planes + (n_tokens - 1 - t) * sp1 + sequence * sp2 + h_idx * S_v * S_v + col * S_v;
                reinterpret_cast<float4 *>(plane)[lane] = s4;
            }
        }

        if constexpr (!planes_t) {
            reinterpret_cast<float4 *>(state_out_v + col * S_v)[lane] = s4;
        }
        return;
        }
    }

    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (!planes_t && S_v >= QK8_0 && (S_v % QK8_0) == 0) {
        if (s_prev_q8 != nullptr && t_begin == 0 && warp_size == QK8_0) {
            block_q8_0 * dst_q8 = s_prev_q8 + ((state_offset + col * S_v) >> 5);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const float v = s_shard[r];
                float amax = fabsf(v);
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
                }
                const float d     = amax / 127.0f;
                const float inv_d = d != 0.0f ? (127.0f / amax) : 0.0f;
                if (lane == 0) {
                    dst_q8[r].d = __float2half(d);
                }
                dst_q8[r].qs[lane] = (int8_t) lrintf(v * inv_d);
            }
        }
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
        // Write state back to global memory (transposed layout), or directly to final state_dst on last chunk
        float * state_out = (state_dst != nullptr && t_end == n_tokens) ? (state_dst + state_offset) : state;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i              = r * warp_size + lane;
            state_out[col * S_v + i] = s_shard[r];
        }
    }
}

// High-MLP 4-column-per-warp Gated Delta Net kernel for S_v == 128, !KDA, !planes_t.
// Processes 4 state columns per warp (16 cols/CTA), cutting q/k/g/beta global reads & expf 4x,
// and stages s_prev_q8 into shared memory to emit 100% coalesced 32-bit streaming stores (zero byte stores).
static __global__ void __launch_bounds__(128, 4)
gated_delta_net_cuda_128_4col(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float *       __restrict__ dst,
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
        block_q8_0 *  __restrict__ s_prev_q8,
        float *       __restrict__ state_dst) {
    constexpr int S_v = 128;
    constexpr int COLS = 4;
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      warp_id  = threadIdx.y;
    const int      col0     = (blockIdx.z * blockDim.y + warp_id) * COLS;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    float *       attn_data        = dst + (sequence * n_tokens * H + h_idx) * S_v + t_begin * S_v * H;
    const int64_t state_offset     = (sequence * H + h_idx) * S_v * S_v;
    float *       state_out_v      = (state_dst != nullptr && t_end == n_tokens)
                                         ? (state_dst + state_offset)
                                         : (dst + attn_score_elems + state_offset);
    const float * state_in_v       = curr_state + state_offset;

    float4 s4[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        s4[c] = __ldcs(reinterpret_cast<const float4 *>(state_in_v + (col0 + c) * S_v) + lane);
    }

    if (s_prev_q8 != nullptr && t_begin == 0) {
        // 4 columns * 4 blocks/col * 34 bytes/block = 544 bytes = 136 uint32_t per warp (16B aligned).
        __shared__ uint32_t smem_q8[4][136];
        uint8_t * warp_bytes = reinterpret_cast<uint8_t *>(smem_q8[warp_id]);
        const int blk = lane >> 3;
        const int sub = lane & 7;
        const int base = sub << 2;

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            float amax = fmaxf(fmaxf(fabsf(s4[c].x), fabsf(s4[c].y)), fmaxf(fabsf(s4[c].z), fabsf(s4[c].w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            const float d     = amax / 127.0f;
            const float inv_d = d != 0.0f ? (127.0f / amax) : 0.0f;
            uint8_t * blk_ptr = warp_bytes + (c * 4 + blk) * 34;
            if (sub == 0) {
                const half dh = __float2half(d);
                uint16_t dbits;
                memcpy(&dbits, &dh, sizeof(uint16_t));
                blk_ptr[0] = (uint8_t) (dbits & 0xffu);
                blk_ptr[1] = (uint8_t) (dbits >> 8);
            }
            blk_ptr[2 + base + 0] = (uint8_t) (int8_t) lrintf(s4[c].x * inv_d);
            blk_ptr[2 + base + 1] = (uint8_t) (int8_t) lrintf(s4[c].y * inv_d);
            blk_ptr[2 + base + 2] = (uint8_t) (int8_t) lrintf(s4[c].z * inv_d);
            blk_ptr[2 + base + 3] = (uint8_t) (int8_t) lrintf(s4[c].w * inv_d);
        }
#ifndef GGML_USE_HIP
        __syncwarp();
#endif
        uint32_t * dst_u32 = reinterpret_cast<uint32_t *>(s_prev_q8 + ((state_offset + col0 * S_v) >> 5));
#pragma unroll
        for (int w = lane; w < 136; w += 32) {
            __stcs(dst_u32 + w, smem_q8[warp_id][w]);
        }
    }

    for (int t = (int) t_begin; t < (int) t_end; ++t) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float beta_val = beta[gb_offset];
        const float g_val    = expf(g[gb_offset]);

        const float4 k4 = reinterpret_cast<const float4 *>(k_t)[lane];
        const float4 q4 = reinterpret_cast<const float4 *>(q_t)[lane];

        const float4 v4 = reinterpret_cast<const float4 *>(v_t + col0)[0];
        const float v_vals[4] = { v4.x, v4.y, v4.z, v4.w };

        float kv[4];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            kv[c] = fmaf(s4[c].x, k4.x, fmaf(s4[c].y, k4.y, fmaf(s4[c].z, k4.z, s4[c].w * k4.w)));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kv[0] += __shfl_xor_sync(0xffffffffu, kv[0], off, 32);
            kv[1] += __shfl_xor_sync(0xffffffffu, kv[1], off, 32);
            kv[2] += __shfl_xor_sync(0xffffffffu, kv[2], off, 32);
            kv[3] += __shfl_xor_sync(0xffffffffu, kv[3], off, 32);
        }

        float ap[4];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float delta = (v_vals[c] - g_val * kv[c]) * beta_val;
            s4[c].x = fmaf(g_val, s4[c].x, k4.x * delta);
            s4[c].y = fmaf(g_val, s4[c].y, k4.y * delta);
            s4[c].z = fmaf(g_val, s4[c].z, k4.z * delta);
            s4[c].w = fmaf(g_val, s4[c].w, k4.w * delta);
            ap[c] = fmaf(s4[c].x, q4.x, fmaf(s4[c].y, q4.y, fmaf(s4[c].z, q4.z, s4[c].w * q4.w)));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ap[0] += __shfl_xor_sync(0xffffffffu, ap[0], off, 32);
            ap[1] += __shfl_xor_sync(0xffffffffu, ap[1], off, 32);
            ap[2] += __shfl_xor_sync(0xffffffffu, ap[2], off, 32);
            ap[3] += __shfl_xor_sync(0xffffffffu, ap[3], off, 32);
        }
        if (lane == 0) {
            reinterpret_cast<float4 *>(attn_data + col0)[0] =
                make_float4(ap[0] * scale, ap[1] * scale, ap[2] * scale, ap[3] * scale);
        }
        attn_data += S_v * H;
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        __stcs(reinterpret_cast<float4 *>(state_out_v + (col0 + c) * S_v) + lane, s4[c]);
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
        float scale, float * planes_d, int64_t sp1, int64_t sp2, cudaStream_t stream,
        block_q8_0 * s_prev_q8_d = nullptr, float * state_dst_d = nullptr) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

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
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2,
                    s_prev_q8_d, state_dst_d);
                break;
            case 32:
                gated_delta_net_cuda<32, KDA, planes_t><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                    n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2,
                    s_prev_q8_d, state_dst_d);
                break;
            case 64: {
                gated_delta_net_cuda<64, KDA, planes_t><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                    n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2,
                    s_prev_q8_d, state_dst_d);
                break;
            }
            case 128: {
                if constexpr (!KDA && !planes_t) {
                    const float * state_out_check = (state_dst_d != nullptr && t1 == n_tokens)
                        ? state_dst_d
                        : (dst_d + 128 * H * n_tokens * n_seqs);
                    const bool fast_aligned = (warp_size == 32) &&
                        ((((uintptr_t) state_d | (uintptr_t) q_d | (uintptr_t) k_d |
                           (uintptr_t) dst_d | (uintptr_t) state_out_check) & 15u) == 0u) &&
                        (s_prev_q8_d == nullptr || (((uintptr_t) s_prev_q8_d) & 3u) == 0u) &&
                        (((sq1 | sq2 | sq3) & 3) == 0);
                    if (fast_aligned) {
                        const dim3 grid4(H, n_seqs, 128 / (num_warps * 4));
                        gated_delta_net_cuda_128_4col<<<grid4, block_dims, 0, stream>>>(
                            q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                            n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1_magic, rq3_magic, scale,
                            s_prev_q8_d, state_dst_d);
                        break;
                    }
                }
                gated_delta_net_cuda<128, KDA, planes_t><<<grid_dims, block_dims, 0, stream>>>(
                    q_d, k_d, v_d, g_d, b_d, state_d, dst_d, H,
                    n_tokens, t0, t1, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, planes_d, sp1, sp2,
                    s_prev_q8_d, state_dst_d);
                break;
            }
            default:
                GGML_ABORT("fatal error");
                break;
        }
    }
}

void ggml_cuda_op_gated_delta_net_fused(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_tensor * s_prev_q8,
        ggml_tensor * state_dst) {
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
    ggml_cuda_gdn_replay_register_stream(ctx.device, stream);

    // the state after each token into the planes, if given (ggml_gated_delta_net_planes)
    ggml_tensor * planes   = dst->src[6];
    float *       planes_d = planes ? (float *) planes->data : nullptr;
    const int64_t sp1      = planes ? planes->nb[1] / sizeof(float) : 0;
    const int64_t sp2      = planes ? planes->nb[2] / sizeof(float) : 0;

    block_q8_0 * s_prev_q8_d = (!planes && s_prev_q8) ? (block_q8_0 *) s_prev_q8->data : nullptr;
    float *      state_dst_d = (!planes && state_dst) ? (float *) state_dst->data : nullptr;

    if (kda) {
        if (planes) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream,
                s_prev_q8_d, state_dst_d);
        }
    } else {
        if (planes) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, planes_d, sp1, sp2, stream,
                s_prev_q8_d, state_dst_d);
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_fused(ctx, dst, nullptr, nullptr);
}


// O(1)-VRAM speculative rollback replay: replays accepted prefix tokens [0, k_step)
// from pre-step snapshot S_prev / R_prev using cached (k, v, gate, beta) and raw conv inputs.
namespace {

constexpr int GDN_REPLAY_MAX_LAYERS = 128;
constexpr int GDN_REPLAY_MAX_SEQS   = 128;
constexpr int GDN_REPLAY_MAX_TINY   = 16;

struct gdn_replay_dev_args {
    int32_t  cell_ids[GDN_REPLAY_MAX_SEQS];
    int32_t  k_steps[GDN_REPLAY_MAX_SEQS];
    uint32_t tiny_planes[GDN_REPLAY_MAX_SEQS];
    float * s_live[GDN_REPLAY_MAX_LAYERS];
    const void * s_prev[GDN_REPLAY_MAX_LAYERS];
    const half * kv_buf[GDN_REPLAY_MAX_LAYERS];
    const float * gb_buf[GDN_REPLAY_MAX_LAYERS];
    float * r_live[GDN_REPLAY_MAX_LAYERS];
    const float * r_prev[GDN_REPLAY_MAX_LAYERS];
    const half * rx_buf[GDN_REPLAY_MAX_LAYERS];
    void * tiny_ptrs[GDN_REPLAY_MAX_TINY];
    size_t tiny_row_bytes[GDN_REPLAY_MAX_TINY];
};

template <int S_v, int S_PREV_MODE>
static __global__ void gdn_replay_s_kernel(
        const gdn_replay_dev_args * __restrict__ args,
        int32_t n_rs_seq, int32_t H_v, int32_t H_k) {
    constexpr int warp_size = 32;
    constexpr int rows_per_lane = S_v / warp_size;

    const int lane   = threadIdx.x;
    const int s_idx  = blockIdx.y;
    const int l_idx  = blockIdx.z;

    if constexpr (S_v == 128 && S_PREV_MODE == 2) {
        // 4 columns per warp (16 cols per 4-warp CTA): 4x fewer CTAs, 4x fewer k/g/beta/expf loads!
        constexpr int COLS = 4;
        const int col_grp = blockIdx.x & 7; // S_v / 16 = 8 groups per head
        const int h_idx   = blockIdx.x >> 3;
        const int col0    = col_grp * 16 + threadIdx.y * COLS;
        if (h_idx >= H_v || col0 >= S_v) { return; }

        const int cell   = args->cell_ids[s_idx];
        const int k_step = args->k_steps[s_idx];
        if (k_step <= 0) { return; }

        const int64_t state_stride = (int64_t) S_v * S_v * H_v;
        const int64_t head_base    = (int64_t) cell * state_stride + (int64_t) h_idx * S_v * S_v;
        const int blk  = lane >> 3;
        const int sub  = lane & 7;
        const int base = sub << 2;

        float4 s4[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int64_t col_off = head_base + (int64_t) (col0 + c) * S_v;
            const block_q8_0 * sp = (const block_q8_0 *) args->s_prev[l_idx] + (col_off >> 5) + blk;
            const float d = __half2float(sp->d);
            s4[c] = make_float4(
                d * float(sp->qs[base + 0]),
                d * float(sp->qs[base + 1]),
                d * float(sp->qs[base + 2]),
                d * float(sp->qs[base + 3]));
        }

        const int k_dim  = H_k * S_v;
        const int v_dim  = H_v * S_v;
        const int kv_dim = k_dim + v_dim;
        const int gb_dim = 2 * H_v;
        const int h_k    = h_idx % H_k;

        const half  * kv_seq = args->kv_buf[l_idx] + (int64_t) cell * n_rs_seq * kv_dim;
        const float * gb_seq = args->gb_buf[l_idx] + (int64_t) cell * n_rs_seq * gb_dim;

        for (int t = 0; t < k_step; ++t) {
            const half  * kv_t = kv_seq + (int64_t) t * kv_dim;
            const half  * k_t  = kv_t + (int64_t) h_k * S_v;
            const half  * v_t  = kv_t + k_dim + (int64_t) h_idx * S_v;
            const float * gb_t = gb_seq + (int64_t) t * gb_dim;

            const float g_val    = expf(gb_t[h_idx]);
            const float beta_val = gb_t[H_v + h_idx];
            const half2 * v2p    = reinterpret_cast<const half2 *>(v_t + col0);
            const float2 va      = __half22float2(v2p[0]);
            const float2 vb      = __half22float2(v2p[1]);
            const float v_vals[4] = { va.x, va.y, vb.x, vb.y };

            const half2 * k2p = reinterpret_cast<const half2 *>(k_t) + (lane << 1);
            const float2 ka   = __half22float2(k2p[0]);
            const float2 kb   = __half22float2(k2p[1]);

            float kv[4];
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                kv[c] = fmaf(s4[c].x, ka.x, fmaf(s4[c].y, ka.y, fmaf(s4[c].z, kb.x, s4[c].w * kb.y)));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                kv[0] += __shfl_xor_sync(0xffffffffu, kv[0], off, 32);
                kv[1] += __shfl_xor_sync(0xffffffffu, kv[1], off, 32);
                kv[2] += __shfl_xor_sync(0xffffffffu, kv[2], off, 32);
                kv[3] += __shfl_xor_sync(0xffffffffu, kv[3], off, 32);
            }
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float delta = (v_vals[c] - g_val * kv[c]) * beta_val;
                s4[c].x = fmaf(g_val, s4[c].x, ka.x * delta);
                s4[c].y = fmaf(g_val, s4[c].y, ka.y * delta);
                s4[c].z = fmaf(g_val, s4[c].z, kb.x * delta);
                s4[c].w = fmaf(g_val, s4[c].w, kb.y * delta);
            }
        }
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int64_t col_off = head_base + (int64_t) (col0 + c) * S_v;
            __stcs(reinterpret_cast<float4 *>(args->s_live[l_idx] + col_off) + lane, s4[c]);
        }
        return;
    }

    const int col    = (blockIdx.x % (S_v / 4)) * 4 + threadIdx.y;
    const int h_idx  = blockIdx.x / (S_v / 4);
    if (h_idx >= H_v || col >= S_v) { return; }

    const int cell   = args->cell_ids[s_idx];
    const int k_step = args->k_steps[s_idx];
    if (k_step <= 0) { return; }

    const int64_t state_stride = (int64_t) S_v * S_v * H_v;
    const int64_t head_off     = (int64_t) cell * state_stride + (int64_t) h_idx * S_v * S_v + (int64_t) col * S_v;

    float s_shard[rows_per_lane];
    if constexpr (S_PREV_MODE == 2) {
        const block_q8_0 * sp = (const block_q8_0 *) args->s_prev[l_idx] + (head_off / QK8_0);
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const float d = __half2float(sp[r].d);
            s_shard[r] = d * float(sp[r].qs[lane]);
        }
    } else if constexpr (S_PREV_MODE == 1) {
        const half * sp = (const half *) args->s_prev[l_idx] + head_off;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = __half2float(sp[r * warp_size + lane]);
        }
    } else {
        const float * sp = (const float *) args->s_prev[l_idx] + head_off;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = sp[r * warp_size + lane];
        }
    }

    const int k_dim  = H_k * S_v;
    const int v_dim  = H_v * S_v;
    const int kv_dim = k_dim + v_dim;
    const int gb_dim = 2 * H_v;
    const int h_k    = h_idx % H_k;

    const half * kv_seq = args->kv_buf[l_idx] + (int64_t) cell * n_rs_seq * kv_dim;
    const float * gb_seq = args->gb_buf[l_idx] + (int64_t) cell * n_rs_seq * gb_dim;

    for (int t = 0; t < k_step; ++t) {
        const half * kv_t = kv_seq + (int64_t) t * kv_dim;
        const half * k_t  = kv_t + (int64_t) h_k * S_v;
        const half * v_t  = kv_t + k_dim + (int64_t) h_idx * S_v;
        const float * gb_t = gb_seq + (int64_t) t * gb_dim;

        const float g_val    = expf(gb_t[h_idx]);
        const float beta_val = gb_t[H_v + h_idx];
        const float v_col    = __half2float(v_t[col]);

        float k_reg[rows_per_lane];
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            k_reg[r] = __half2float(k_t[r * warp_size + lane]);
            kv_shard += s_shard[r] * k_reg[r];
        }
        const float kv_col = warp_reduce_sum<warp_size>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        }
    }

    float * s_out = args->s_live[l_idx] + head_off;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_out[r * warp_size + lane] = s_shard[r];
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
    if (k_step <= 0) { return; }

    const int64_t r_stride = (int64_t) conv_cols * conv_channels;
    float * r_out          = args->r_live[l_idx] + (int64_t) cell * r_stride + (int64_t) ch * conv_cols;
    const float * r_in     = args->r_prev[l_idx] + (int64_t) cell * r_stride + (int64_t) ch * conv_cols;
    const half * rx_seq    = args->rx_buf[l_idx] + (int64_t) cell * n_rs_seq * conv_channels;

    for (int j = 0; j < conv_cols; ++j) {
        const int pos = k_step + j;
        if (pos < conv_cols) {
            r_out[j] = r_in[pos];
        } else {
            const int t = pos - conv_cols;
            r_out[j] = __half2float(rx_seq[(int64_t) t * conv_channels + ch]);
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

    uint8_t * base = (uint8_t *) args->tiny_ptrs[t_idx];
    const uint8_t * src = base + (size_t(cell_id) + size_t(plane) * size_t(plane_stride)) * row_bytes;
    uint8_t *       dst = base + size_t(cell_id) * row_bytes;

    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;

    if (((uintptr_t) src & 15u) == 0 && ((uintptr_t) dst & 15u) == 0 && (row_bytes & 15u) == 0) {
        const size_t n_vec = row_bytes >> 4;
        const uint4 * src4 = (const uint4 *) src;
        uint4 *       dst4 = (uint4 *) dst;
        for (size_t i = tid; i < n_vec; i += stride) {
            dst4[i] = src4[i];
        }
    } else {
        for (size_t i = tid; i < row_bytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

struct gdn_replay_dev_state {
    bool                  initialized = false;
    cudaStream_t          registered_stream = nullptr;
    cudaStream_t          last_launch_stream = nullptr;
    cudaEvent_t           done_ev = nullptr;
    gdn_replay_dev_args * d_args[2] = { nullptr, nullptr };
    gdn_replay_dev_args * h_args[2] = { nullptr, nullptr };
    cudaEvent_t           args_ev[2] = { nullptr, nullptr };
    bool                  args_in_flight[2] = { false, false };
    int                   ring_idx = 0;
    std::atomic<bool>     done_pending{false};
    std::atomic<uintptr_t> min_state_addr{UINTPTR_MAX};
    std::atomic<uintptr_t> max_state_addr{0};
};

static gdn_replay_dev_state g_gdn_replay_state[GGML_CUDA_MAX_DEVICES];

static void gdn_replay_ensure_init(int device) {
    auto & st = g_gdn_replay_state[device];
    if (st.initialized) { return; }
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaEventCreateWithFlags(&st.done_ev, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaMalloc(&st.d_args[i], sizeof(gdn_replay_dev_args)));
        CUDA_CHECK(cudaMallocHost(&st.h_args[i], sizeof(gdn_replay_dev_args)));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.args_ev[i], cudaEventDisableTiming));
    }
    st.initialized = true;
}

} // namespace

void ggml_cuda_gdn_replay_register_stream(int device, cudaStream_t stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || stream == nullptr) { return; }
    g_gdn_replay_state[device].registered_stream = stream;
}

void ggml_cuda_gdn_replay_unregister_stream(int device, cudaStream_t stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || stream == nullptr) { return; }
    auto & st = g_gdn_replay_state[device];
    if (st.registered_stream == stream) {
        if (st.done_pending.load(std::memory_order_acquire)) {
            CUDA_CHECK(cudaEventSynchronize(st.done_ev));
            st.done_pending.store(false, std::memory_order_release);
        }
        st.registered_stream = nullptr;
    }
}

void ggml_cuda_gdn_replay_wait_stream(int device, cudaStream_t stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) { return; }
    auto & st = g_gdn_replay_state[device];
    if (!st.done_pending.load(std::memory_order_acquire)) { return; }
    if (stream == st.last_launch_stream) {
        // Same FIFO stream: strictly ordered already with zero synchronization overhead.
        if (cudaEventQuery(st.done_ev) == cudaSuccess) {
            st.done_pending.store(false, std::memory_order_release);
        }
        return;
    }
    if (cudaEventQuery(st.done_ev) == cudaSuccess) {
        st.done_pending.store(false, std::memory_order_release);
        return;
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, st.done_ev, 0));
}

void ggml_cuda_gdn_replay_sync_host(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) { return; }
    auto & st = g_gdn_replay_state[device];
    if (!st.done_pending.load(std::memory_order_acquire)) { return; }
    CUDA_CHECK(cudaEventSynchronize(st.done_ev));
    st.done_pending.store(false, std::memory_order_release);
}

void ggml_cuda_gdn_replay_sync_if_overlaps(int device, const void * ptr, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !ptr || size == 0) { return; }
    auto & st = g_gdn_replay_state[device];
    if (!st.done_pending.load(std::memory_order_acquire)) { return; }
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + size;
    const uintptr_t s_lo = st.min_state_addr.load(std::memory_order_acquire);
    const uintptr_t s_hi = st.max_state_addr.load(std::memory_order_acquire);
    if (hi <= s_lo || lo >= s_hi) { return; }
    CUDA_CHECK(cudaEventSynchronize(st.done_ev));
    st.done_pending.store(false, std::memory_order_release);
}

void ggml_cuda_gdn_replay_sync_stream(int device, cudaStream_t stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) { return; }
    auto & st = g_gdn_replay_state[device];
    if (!st.done_pending.load(std::memory_order_acquire)) { return; }
    if (stream != nullptr && st.last_launch_stream != nullptr && stream != st.last_launch_stream) {
        return;
    }
    CUDA_CHECK(cudaEventSynchronize(st.done_ev));
    st.done_pending.store(false, std::memory_order_release);
}

bool ggml_cuda_gdn_replay_layers(int device, const ggml_cuda_gdn_replay_params * p) {
    if (!p || p->n_layers <= 0 || p->n_seqs_replay <= 0 ||
            p->n_layers > GDN_REPLAY_MAX_LAYERS || p->n_seqs_replay > GDN_REPLAY_MAX_SEQS ||
            p->n_tiny_tensors < 0 || p->n_tiny_tensors > GDN_REPLAY_MAX_TINY ||
            p->S_v != 128 || p->H_v <= 0 || p->H_k <= 0 || (p->H_v % p->H_k) != 0) {
        return false;
    }
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) { return false; }

    gdn_replay_ensure_init(device);
    auto & st = g_gdn_replay_state[device];
    CUDA_CHECK(cudaSetDevice(device));

    cudaStream_t stream = st.registered_stream; // nullptr -> default stream 0 if no backend stream registered yet
    st.last_launch_stream = stream;

    const int slot = st.ring_idx;
    st.ring_idx ^= 1;
    if (st.args_in_flight[slot]) {
        CUDA_CHECK(cudaEventSynchronize(st.args_ev[slot]));
        st.args_in_flight[slot] = false;
    }

    gdn_replay_dev_args & h_args = *st.h_args[slot];
    for (int i = 0; i < p->n_seqs_replay; ++i) {
        h_args.cell_ids[i]    = p->h_cell_ids[i];
        h_args.k_steps[i]     = p->h_k_steps[i];
        h_args.tiny_planes[i] = p->h_tiny_planes ? p->h_tiny_planes[i] : 0u;
    }
    for (int l = 0; l < p->n_layers; ++l) {
        h_args.s_live[l] = p->h_s_live[l];
        h_args.s_prev[l] = p->h_s_prev[l];
        h_args.kv_buf[l] = (const half *) p->h_kv_buf[l];
        h_args.gb_buf[l] = p->h_gb_buf[l];
        h_args.r_live[l] = p->h_r_live[l];
        h_args.r_prev[l] = p->h_r_prev[l];
        h_args.rx_buf[l] = (const half *) p->h_rx_buf[l];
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
    CUDA_CHECK(cudaEventRecord(st.args_ev[slot], stream));
    st.args_in_flight[slot] = true;

    const dim3 s_block(32, 4, 1);
    const dim3 s_grid((unsigned) (p->H_v * (p->S_v / 4)), (unsigned) p->n_seqs_replay, (unsigned) p->n_layers);
    if (p->s_prev_f16 == 2) {
        const dim3 s_grid_4col((unsigned) (p->H_v * (p->S_v / 16)), (unsigned) p->n_seqs_replay, (unsigned) p->n_layers);
        gdn_replay_s_kernel<128, 2><<<s_grid_4col, s_block, 0, stream>>>(
            st.d_args[slot], p->n_rs_seq, p->H_v, p->H_k);
    } else if (p->s_prev_f16 == 1) {
        gdn_replay_s_kernel<128, 1><<<s_grid, s_block, 0, stream>>>(
            st.d_args[slot], p->n_rs_seq, p->H_v, p->H_k);
    } else {
        gdn_replay_s_kernel<128, 0><<<s_grid, s_block, 0, stream>>>(
            st.d_args[slot], p->n_rs_seq, p->H_v, p->H_k);
    }

    if (p->conv_cols > 0 && p->conv_channels > 0) {
        const dim3 r_block(256, 1, 1);
        const dim3 r_grid((unsigned) ((p->conv_channels + 255) / 256), (unsigned) p->n_seqs_replay, (unsigned) p->n_layers);
        gdn_replay_r_kernel<<<r_grid, r_block, 0, stream>>>(
            st.d_args[slot], p->n_rs_seq, p->conv_cols, p->conv_channels);
    }

    if (p->n_tiny_tensors > 0 && max_tiny_bytes > 0) {
        const size_t n_vec = (max_tiny_bytes + 15u) >> 4;
        const unsigned blocks_x = (unsigned) std::min<size_t>(std::max<size_t>((n_vec + 255u) / 256u, 1u), 64u);
        const dim3 t_block(256, 1, 1);
        const dim3 t_grid(blocks_x, (unsigned) p->n_seqs_replay, (unsigned) p->n_tiny_tensors);
        gdn_replay_tiny_planes_kernel<<<t_grid, t_block, 0, stream>>>(
            st.d_args[slot], p->tiny_plane_stride);
    }

    {
        uintptr_t lo = UINTPTR_MAX;
        uintptr_t hi = 0;
        const size_t s_bytes = (size_t) p->S_v * (size_t) p->S_v * (size_t) p->H_v * sizeof(float) * (size_t) std::max(1, p->tiny_plane_stride);
        const size_t r_bytes = (size_t) std::max(1, p->conv_cols * p->conv_channels) * sizeof(float) * (size_t) std::max(1, p->tiny_plane_stride);
        auto track = [&](const void * ptr, size_t nb) {
            if (!ptr || nb == 0) { return; }
            const uintptr_t a = (uintptr_t) ptr;
            if (a < lo) { lo = a; }
            if (a + nb > hi) { hi = a + nb; }
        };
        for (int l = 0; l < p->n_layers; ++l) {
            track(p->h_s_live[l], s_bytes);
            track(p->h_r_live[l], r_bytes);
        }
        for (int t = 0; t < p->n_tiny_tensors; ++t) {
            track(p->h_tiny_ptrs[t], p->h_tiny_row_bytes[t] * (size_t) std::max(1, p->tiny_plane_stride));
        }
        st.min_state_addr.store(lo, std::memory_order_release);
        st.max_state_addr.store(hi, std::memory_order_release);
    }
    CUDA_CHECK(cudaEventRecord(st.done_ev, stream));
    st.done_pending.store(true, std::memory_order_release);

    if (p->sync || stream == nullptr) {
        CUDA_CHECK(cudaEventSynchronize(st.done_ev));
        st.done_pending.store(false, std::memory_order_release);
    }
    return true;
}
