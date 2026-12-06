// SPDX-License-Identifier: Apache-2.0
// Tests Host-RAM Spilled KV 1-Token Decode CPU-Native FlashAttention:
// 1. GQA-tiled CPU GGML_OP_FLASH_ATTN_EXT numerical parity across KV types (F32, F16, BF16,
//    Q8_0, Q4_0, mixed), GQA ratios (1, 4, 8, 12), head dims (64, 128, 256, MLA DV!=DK),
//    masks (none, dense shared F16, dense per-head F16, range I32, sparse I32), sinks,
//    logit softcapping, ALiBi, and multi-threading (1 vs 8 threads).
// 2. Host-RAM spilled KV CPU-native routing policy (discrete GPU vs unified-memory GPU,
//    1-token decode vs prefill, VRAM-resident vs SSD_KV, active-bytes threshold, MLA guard,
//    v_trans guard, sparse mask guards).
// 3. End-to-end ggml_backend_sched placement & execution verifying zero PCIe KV staging,
//    zero kq_mask copy, and exact numerical output on fake discrete GPU, fake unified GPU,
//    and real hardware GPU when available.

#include "llama-attn-spill.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

bool require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return ok;
}

// Fill tensor with deterministic random floats quantized to tensor->type.
std::vector<float> fill_tensor_quantized(ggml_tensor * t, std::mt19937 & rng, float scale = 0.5f) {
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> src(static_cast<size_t>(ne0 * nrows));
    for (float & v : src) {
        v = dist(rng);
    }

    const size_t row_bytes = ggml_row_size(t->type, ne0);
    std::vector<uint8_t> raw(static_cast<size_t>(nrows) * row_bytes);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(raw.data(), src.data(), raw.size());
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t *>(raw.data()), ne0 * nrows);
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src.data(), reinterpret_cast<ggml_bf16_t *>(raw.data()), ne0 * nrows);
    } else {
        ggml_quantize_chunk(t->type, src.data(), raw.data(), 0, nrows, ne0, nullptr);
    }
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());

    // Return the dequantized float values actually stored in t for exact reference comparison.
    std::vector<float> deq(static_cast<size_t>(ne0 * nrows));
    if (t->type == GGML_TYPE_F32) {
        deq = src;
    } else {
        const ggml_to_float_t to_f32 = ggml_get_type_traits(t->type)->to_float;
        for (int64_t r = 0; r < nrows; ++r) {
            to_f32(raw.data() + static_cast<size_t>(r) * row_bytes,
                   deq.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0), ne0);
        }
    }
    return deq;
}

struct fa_case {
    const char * name;
    ggml_type    type_k;
    ggml_type    type_v;
    int64_t      dk;
    int64_t      dv;
    int64_t      n_head;
    int64_t      n_head_kv;
    int64_t      n_kv;
    int          mask_kind; // 0=none, 1=dense_shared, 2=dense_per_head, 3=range, 4=range_empty, 5=sparse_idx
    bool         use_sinks;
    float        max_bias;
    float        softcap;
    int          n_threads;
    float        tol_vs_f64;
};

// Independent double-precision CPU reference for 1-token decode FlashAttention.
std::vector<float> compute_fa_reference_f64(
        const fa_case & tc,
        const std::vector<float> & q_f32,
        const std::vector<float> & k_f32,
        const std::vector<float> & v_f32,
        const std::vector<ggml_fp16_t> & dense_mask,
        int64_t dense_mask_heads,
        const int32_t * range_mask,
        const std::vector<int32_t> & sparse_idx,
        const std::vector<float> & sinks_f32,
        float scale) {
    const int64_t dk = tc.dk;
    const int64_t dv = tc.dv;
    const int64_t n_head = tc.n_head;
    const int64_t n_head_kv = tc.n_head_kv;
    const int64_t rk2 = n_head / n_head_kv;
    const int64_t n_kv = tc.n_kv;

    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(double(n_head))));
    const double m0 = std::pow(2.0, -double(tc.max_bias) / double(n_head_log2));
    const double m1 = std::pow(2.0, -double(tc.max_bias * 0.5f) / double(n_head_log2));

    // Pre-permute layout for K/V in our test buffers is [D, n_head_kv, n_kv] -> row = ic * n_head_kv + ik2.
    std::vector<float> out(static_cast<size_t>(dv * n_head), 0.0f);

    for (int64_t h = 0; h < n_head; ++h) {
        const int64_t ik2 = h / rk2;
        const double slope = (tc.max_bias > 0.0f)
            ? (uint32_t(h) < n_head_log2
                ? std::pow(m0, double(h + 1))
                : std::pow(m1, double(2 * (uint32_t(h) - n_head_log2) + 1)))
            : 1.0;

        std::vector<int64_t> idxs;
        std::vector<double> biases;
        if (tc.mask_kind == 0) {
            for (int64_t ic = 0; ic < n_kv; ++ic) {
                idxs.push_back(ic);
                biases.push_back(0.0);
            }
        } else if (tc.mask_kind == 1 || tc.mask_kind == 2) {
            const int64_t mh = h % dense_mask_heads;
            for (int64_t ic = 0; ic < n_kv; ++ic) {
                const float mv = ggml_fp16_to_fp32(dense_mask[static_cast<size_t>(mh * n_kv + ic)]);
                if (mv == -INFINITY) {
                    continue;
                }
                idxs.push_back(ic);
                biases.push_back(slope * double(mv));
            }
        } else if (tc.mask_kind == 3 || tc.mask_kind == 4) {
            const int64_t lo = std::max<int64_t>(0, std::min<int64_t>(n_kv, range_mask[0]));
            const int64_t hi = std::max<int64_t>(lo, std::min<int64_t>(n_kv, range_mask[1]));
            for (int64_t ic = lo; ic < hi; ++ic) {
                idxs.push_back(ic);
                biases.push_back(0.0);
            }
        } else if (tc.mask_kind == 5) {
            for (int32_t idx : sparse_idx) {
                if (idx >= 0 && idx < n_kv) {
                    idxs.push_back(idx);
                    biases.push_back(0.0);
                }
            }
        }

        double max_s = -std::numeric_limits<double>::infinity();
        std::vector<double> logits(idxs.size());
        for (size_t i = 0; i < idxs.size(); ++i) {
            const int64_t ic = idxs[i];
            const float * qp = q_f32.data() + static_cast<size_t>(h * dk);
            const float * kp = k_f32.data() + static_cast<size_t>((ic * n_head_kv + ik2) * dk);
            double dot = 0.0;
            for (int64_t d = 0; d < dk; ++d) {
                dot += double(qp[d]) * double(kp[d]);
            }
            double s = dot * double(scale);
            if (tc.softcap != 0.0f) {
                s = double(tc.softcap) * std::tanh(s / double(tc.softcap));
            }
            s += biases[i];
            logits[i] = s;
            if (s > max_s) {
                max_s = s;
            }
        }

        if (tc.use_sinks) {
            const double sk = double(sinks_f32[static_cast<size_t>(h)]);
            if (sk > max_s) {
                max_s = sk;
            }
        }

        double sum_w = 0.0;
        std::vector<double> acc(static_cast<size_t>(dv), 0.0);
        if (std::isfinite(max_s)) {
            for (size_t i = 0; i < idxs.size(); ++i) {
                const double w = std::exp(logits[i] - max_s);
                sum_w += w;
                const int64_t ic = idxs[i];
                const float * vp = v_f32.data() + static_cast<size_t>((ic * n_head_kv + ik2) * dv);
                for (int64_t d = 0; d < dv; ++d) {
                    acc[static_cast<size_t>(d)] += w * double(vp[d]);
                }
            }
            if (tc.use_sinks) {
                sum_w += std::exp(double(sinks_f32[static_cast<size_t>(h)]) - max_s);
            }
        }

        if (sum_w != 0.0) {
            for (int64_t d = 0; d < dv; ++d) {
                out[static_cast<size_t>(h * dv + d)] = static_cast<float>(acc[static_cast<size_t>(d)] / sum_w);
            }
        }
    }
    return out;
}

bool run_cpu_fa_case(ggml_backend_t cpu, const fa_case & tc, uint32_t seed) {
    std::mt19937 rng(seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(tc.dk));

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true });
    // Build pre-permute tensors matching llama-graph.cpp layout:
    // Q: [DK, n_head, 1, 1], K: [DK, n_head_kv, n_kv, 1], V: [DV, n_head_kv, n_kv, 1]
    ggml_tensor * q_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.dk, tc.n_head,    1,       1);
    ggml_tensor * k_raw = ggml_new_tensor_4d(ctx, tc.type_k,     tc.dk, tc.n_head_kv, tc.n_kv, 1);
    ggml_tensor * v_raw = ggml_new_tensor_4d(ctx, tc.type_v,     tc.dv, tc.n_head_kv, tc.n_kv, 1);

    ggml_tensor * mask  = nullptr;
    int64_t dense_mask_heads = 1;
    std::vector<ggml_fp16_t> dense_mask_data;
    int32_t range_data[2] = { 0, 0 };
    std::vector<int32_t> sparse_data;

    if (tc.mask_kind == 1 || tc.mask_kind == 2) {
        dense_mask_heads = (tc.mask_kind == 2) ? tc.n_head : 1;
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.n_kv, 1, dense_mask_heads, 1);
    } else if (tc.mask_kind == 3 || tc.mask_kind == 4) {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1);
    } else if (tc.mask_kind == 5) {
        const int64_t n_idx = std::min<int64_t>(tc.n_kv, 192);
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_idx, 1, 1, 1);
    }

    ggml_tensor * sinks = tc.use_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n_head) : nullptr;

    ggml_tensor * q = ggml_permute(ctx, q_raw, 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx, k_raw, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, v_raw, 0, 2, 1, 3);

    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, tc.max_bias, tc.softcap);
    if (sinks) {
        ggml_flash_attn_ext_add_sinks(fa, sinks);
    }
    if (tc.mask_kind == 3 || tc.mask_kind == 4) {
        ggml_flash_attn_ext_set_mask_mode(fa, GGML_FLASH_ATTN_MASK_RANGE);
    } else if (tc.mask_kind == 5) {
        ggml_flash_attn_ext_set_mask_mode(fa, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
        ggml_flash_attn_ext_set_n_kv_max(fa, static_cast<int32_t>(mask->ne[0]));
    }
    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buf) {
        ggml_free(ctx);
        return require(false, "alloc cpu test tensors");
    }

    const std::vector<float> q_f32 = fill_tensor_quantized(q_raw, rng, 0.75f);
    const std::vector<float> k_f32 = fill_tensor_quantized(k_raw, rng, 0.75f);
    const std::vector<float> v_f32 = fill_tensor_quantized(v_raw, rng, 0.75f);

    if (tc.mask_kind == 1 || tc.mask_kind == 2) {
        dense_mask_data.resize(static_cast<size_t>(dense_mask_heads * tc.n_kv));
        std::uniform_real_distribution<float> bdist(-0.5f, 0.25f);
        for (int64_t mh = 0; mh < dense_mask_heads; ++mh) {
            for (int64_t ic = 0; ic < tc.n_kv; ++ic) {
                // Mask out ~20% of tokens (with different positions per head when per-head)
                const bool masked = ((ic + mh * 7) % 5 == 0) || (ic >= tc.n_kv - 13);
                float mv = masked ? -INFINITY : ((tc.max_bias > 0.0f) ? -0.02f * float(tc.n_kv - 1 - ic) : (ic % 3 == 0 ? bdist(rng) : 0.0f));
                dense_mask_data[static_cast<size_t>(mh * tc.n_kv + ic)] = ggml_fp32_to_fp16(mv);
            }
        }
        ggml_backend_tensor_set(mask, dense_mask_data.data(), 0, dense_mask_data.size() * sizeof(ggml_fp16_t));
    } else if (tc.mask_kind == 3) {
        range_data[0] = 17;
        range_data[1] = static_cast<int32_t>(tc.n_kv - 23);
        ggml_backend_tensor_set(mask, range_data, 0, sizeof(range_data));
    } else if (tc.mask_kind == 4) {
        range_data[0] = 42;
        range_data[1] = 42;
        ggml_backend_tensor_set(mask, range_data, 0, sizeof(range_data));
    } else if (tc.mask_kind == 5) {
        const int64_t n_idx = mask->ne[0];
        sparse_data.resize(static_cast<size_t>(n_idx));
        std::vector<int32_t> perm(static_cast<size_t>(tc.n_kv));
        for (int64_t i = 0; i < tc.n_kv; ++i) {
            perm[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t i = 0; i < n_idx; ++i) {
            // Mix valid unique indices with occasional out-of-range -1 sentinels.
            sparse_data[static_cast<size_t>(i)] = (i % 19 == 0) ? -1 : perm[static_cast<size_t>(i)];
        }
        ggml_backend_tensor_set(mask, sparse_data.data(), 0, sparse_data.size() * sizeof(int32_t));
    }

    std::vector<float> sinks_f32;
    if (sinks) {
        sinks_f32.resize(static_cast<size_t>(tc.n_head));
        std::uniform_real_distribution<float> sdist(-1.0f, 3.0f);
        for (float & s : sinks_f32) {
            s = sdist(rng);
        }
        ggml_backend_tensor_set(sinks, sinks_f32.data(), 0, sinks_f32.size() * sizeof(float));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fa);

    ggml_backend_cpu_set_n_threads(cpu, tc.n_threads);
    ggml_backend_cpu_set_use_ref(cpu, false);
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return require(false, tc.name);
    }

    std::vector<float> got(static_cast<size_t>(tc.dv * tc.n_head));
    ggml_backend_tensor_get(fa, got.data(), 0, got.size() * sizeof(float));

    // Also run ggml's built-in reference path (use_ref=true) for cross-check.
    ggml_backend_cpu_set_use_ref(cpu, true);
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return require(false, "use_ref compute");
    }
    std::vector<float> got_ref(static_cast<size_t>(tc.dv * tc.n_head));
    ggml_backend_tensor_get(fa, got_ref.data(), 0, got_ref.size() * sizeof(float));
    ggml_backend_cpu_set_use_ref(cpu, false);

    const std::vector<float> ref_f64 = compute_fa_reference_f64(
        tc, q_f32, k_f32, v_f32, dense_mask_data, dense_mask_heads, range_data, sparse_data, sinks_f32, scale);

    float max_diff_f64 = 0.0f;
    float max_diff_ref = 0.0f;
    bool finite_ok = true;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            finite_ok = false;
            break;
        }
        max_diff_f64 = std::max(max_diff_f64, std::fabs(got[i] - ref_f64[i]));
        max_diff_ref = std::max(max_diff_ref, std::fabs(got[i] - got_ref[i]));
    }

    // For F16 V, legacy use_ref accumulates in FP16 so allow a looser ref tolerance while
    // keeping a strict check against the exact f64 ground truth!
    const float tol_vs_ref = (tc.type_v == GGML_TYPE_F16) ? 1.5e-2f : tc.tol_vs_f64;

    bool ok = finite_ok && max_diff_f64 <= tc.tol_vs_f64 && max_diff_ref <= tol_vs_ref;
    if (!ok) {
        std::fprintf(stderr, "FAIL: [%s] finite=%d max_diff_f64=%.6g (tol=%.6g) max_diff_ref=%.6g (tol=%.6g)\n",
            tc.name, int(finite_ok), double(max_diff_f64), double(tc.tol_vs_f64),
            double(max_diff_ref), double(tol_vs_ref));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

bool test_cpu_fa_numerical_parity(ggml_backend_t cpu) {
    const std::vector<fa_case> cases = {
        // { name, type_k, type_v, dk, dv, n_head, n_head_kv, n_kv, mask_kind, sinks, max_bias, softcap, n_threads, tol_f64 }
        { "f16_gqa8_d256_n512_t8",     GGML_TYPE_F16,  GGML_TYPE_F16,  256, 256, 16, 2,  512, 0, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "f16_gqa8_d256_n130_t1",     GGML_TYPE_F16,  GGML_TYPE_F16,  256, 256, 16, 2,  130, 1, false, 0.0f,  0.0f, 1, 2.0e-3f },
        { "f16_gqa8_d256_n130_t8",     GGML_TYPE_F16,  GGML_TYPE_F16,  256, 256, 16, 2,  130, 1, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "f32_mha_d64_n256_t4",       GGML_TYPE_F32,  GGML_TYPE_F32,   64,  64,  8, 8,  256, 0, false, 0.0f,  0.0f, 4, 1.0e-4f },
        { "bf16_gqa4_d128_n300_t8",    GGML_TYPE_BF16, GGML_TYPE_BF16, 128, 128, 16, 4,  300, 1, false, 0.0f,  0.0f, 8, 5.0e-3f },
        { "bf16_gqa8_d256_n512_t8",    GGML_TYPE_BF16, GGML_TYPE_BF16, 256, 256, 16, 2,  512, 3, false, 0.0f,  0.0f, 8, 5.0e-3f },
        { "q8_0_gqa8_d256_n512_t8",    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, 16, 2,  512, 0, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "q8_0_gqa4_d128_n192_t4",    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 128, 128, 16, 4,  192, 1, false, 0.0f,  0.0f, 4, 1.5e-2f },
        { "q8_0_nheadkv1_d256_t8",     GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256,  8, 1,  320, 0, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "q4_0_gqa8_d128_n256_t8",    GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 128, 128, 16, 2,  256, 0, false, 0.0f,  0.0f, 8, 2.0e-2f },
        { "mixed_q8_k_f16_v_t8",       GGML_TYPE_Q8_0, GGML_TYPE_F16,  128, 128, 16, 2,  256, 1, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "mixed_f16_k_q8_v_t8",       GGML_TYPE_F16,  GGML_TYPE_Q8_0, 128, 128, 16, 2,  256, 1, false, 0.0f,  0.0f, 8, 3.0e-3f },
        { "gqa12_partial_tile_t8",     GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 24, 2,  320, 1, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "mla_dv_ne_dk_t8",           GGML_TYPE_F16,  GGML_TYPE_F16,  192, 128, 16, 1,  300, 0, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "per_head_mask_t8",          GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 16, 4,  256, 2, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "range_mask_t8",             GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 128, 128, 16, 2,  400, 3, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "range_mask_empty_sinks_t4", GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128,  8, 2,  256, 4, true,  0.0f,  0.0f, 4, 1.0e-5f },
        { "sparse_idx_f16_t8",         GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 16, 2,  512, 5, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "sparse_idx_q8_0_t8",        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 128, 128, 16, 2,  512, 5, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "sinks_softcap_t8",          GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 16, 2,  384, 1, true,  0.0f, 30.0f, 8, 2.0e-3f },
        { "alibi_shared_mask_t8",      GGML_TYPE_F16,  GGML_TYPE_F16,   64,  64, 12, 4,  300, 1, false, 8.0f,  0.0f, 8, 2.0e-3f },
        { "alibi_per_head_mask_t8",    GGML_TYPE_F16,  GGML_TYPE_F16,   64,  64, 12, 4,  300, 2, false, 8.0f,  0.0f, 8, 2.0e-3f },
    };

    bool ok = true;
    for (size_t i = 0; i < cases.size(); ++i) {
        ok = run_cpu_fa_case(cpu, cases[i], 1000u + static_cast<uint32_t>(i)) && ok;
    }
    return ok;
}

// Minimal fake GPU backend (either discrete or unified memory) backed by CPU execution,
// enabling deterministic scheduler placement & execution tests on any CI machine.
struct fake_gpu {
    ggml_backend_buffer_type buft;
    ggml_backend_reg reg;
    ggml_backend_device device;
    ggml_backend backend;
    bool unified;
    enum ggml_backend_dev_type dtype;

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t dev) {
        return &static_cast<fake_gpu *>(dev->context)->buft;
    }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t dev) {
        return static_cast<fake_gpu *>(dev->context)->dtype;
    }
    static const char * dev_name(ggml_backend_dev_t dev) {
        return static_cast<fake_gpu *>(dev->context)->unified ? "FakeUnifiedGPU" : "FakeDiscreteGPU";
    }
    static bool supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        return b == &static_cast<fake_gpu *>(dev->context)->buft;
    }
    static bool supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
        return op->op != GGML_OP_CUSTOM;
    }
    static bool shares_host_memory(ggml_backend_dev_t dev) {
        return static_cast<fake_gpu *>(dev->context)->unified;
    }
    static void * get_proc_address(ggml_backend_reg_t, const char * name) {
        if (std::strcmp(name, "ggml_backend_ssd_dev_shares_host_memory") == 0) {
            return reinterpret_cast<void *>(&shares_host_memory);
        }
        return nullptr;
    }
    static const char * backend_name(ggml_backend_t b) {
        return dev_name(b->device);
    }

    void init(ggml_backend_t cpu, bool is_unified, enum ggml_backend_dev_type dev_t = GGML_BACKEND_DEVICE_TYPE_GPU) {
        unified = is_unified;
        dtype   = dev_t;

        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        buft = *cpu_buft;
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        reg = *ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        reg.iface.get_proc_address = get_proc_address;

        device = *ggml_backend_get_device(cpu);
        device.reg = &reg;
        device.context = this;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_buffer_type = get_buft;
        device.iface.supports_buft = supports_buft;
        device.iface.supports_op = supports_op;

        backend = *cpu;
        backend.device = &device;
        backend.iface.get_name = backend_name;
    }
};

bool test_routing_policy(ggml_backend_t cpu) {
    fake_gpu discrete_gpu;
    discrete_gpu.init(cpu, /*is_unified=*/ false, GGML_BACKEND_DEVICE_TYPE_GPU);
    fake_gpu unified_gpu;
    unified_gpu.init(cpu, /*is_unified=*/ true, GGML_BACKEND_DEVICE_TYPE_GPU);
    fake_gpu igpu;
    igpu.init(cpu, /*is_unified=*/ true, GGML_BACKEND_DEVICE_TYPE_IGPU);

    ggml_backend_t d_backends[2] = { &discrete_gpu.backend, cpu };
    ggml_backend_t u_backends[2] = { &unified_gpu.backend,  cpu };
    ggml_backend_t i_backends[2] = { &igpu.backend,         cpu };
    ggml_backend_sched_t d_sched = ggml_backend_sched_new(d_backends, nullptr, 2, 128, false, false);
    ggml_backend_sched_t u_sched = ggml_backend_sched_new(u_backends, nullptr, 2, 128, false, false);
    ggml_backend_sched_t i_sched = ggml_backend_sched_new(i_backends, nullptr, 2, 128, false, false);

    // Allocate spilled (SSD_KV) and resident K/V backing buffers.
    // Shape: DK=256, n_head=16, n_head_kv=2, n_kv=2048 -> K+V = 2048 * (1024 + 1024) = 4 MiB (>= 2 MiB threshold).
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
    const int64_t DK = 256, DV = 256, n_head = 16, n_head_kv = 2, n_kv = 2048;

    ggml_tensor * q_dec  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, n_head, 1, 1);
    ggml_tensor * q_pre  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, n_head, 16, 1);
    ggml_tensor * q_mla  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, 128, 1, 1);
    ggml_tensor * k_sp   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_sp   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_tensor * k_sm   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, 256,  1); // 512 KiB < 2 MiB
    ggml_tensor * v_sm   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, 256,  1);
    ggml_tensor * k_vram = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_vram = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_tensor * m_sp   = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1536, 1, 1, 1); // 3 MiB active sparse
    ggml_tensor * v_mla  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, DV, DV);

    ggml_backend_buffer_t host_buf = ggml_backend_alloc_buffer(cpu, 16ULL * 1024 * 1024);
    ggml_backend_buffer_set_usage(host_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    k_sp->buffer = host_buf;
    v_sp->buffer = host_buf;
    k_sm->buffer = host_buf;
    v_sm->buffer = host_buf;

    ggml_backend_buffer_t vram_buf = ggml_backend_alloc_buffer(&discrete_gpu.backend, 16ULL * 1024 * 1024);
    k_vram->buffer = vram_buf;
    v_vram->buffer = vram_buf;

    bool ok = true;
    ok = require(llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, false),
        "discrete GPU + spilled KV + 1-token decode routes to CPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_pre, k_sp, v_sp, nullptr, nullptr, 0, false),
        "prefill (n_tokens=16) stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_vram, v_vram, nullptr, nullptr, 0, false),
        "VRAM-resident KV stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(u_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, false),
        "unified-memory GPU stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(i_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, false),
        "IGPU stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sm, v_sm, nullptr, nullptr, 0, false),
        "spilled KV below threshold stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, nullptr, v_mla, 0, false),
        "absorbed MLA (v_mla != nullptr) stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_mla, k_sp, v_sp, nullptr, nullptr, 0, false),
        "high GQA ratio (rk2=64 > 16) stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, true),
        "transposed V stays on GPU") && ok;
    ok = require(llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, m_sp, nullptr, 1536, false),
        "sparse I32 mask above threshold with n_kv_max >= ne[0] routes to CPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, m_sp, nullptr, 1024, false),
        "sparse I32 mask with n_kv_max < ne[0] stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, m_sp, nullptr, 256, false),
        "sparse mask below active-bytes threshold stays on GPU") && ok;

    ggml_backend_buffer_free(vram_buf);
    ggml_backend_buffer_free(host_buf);
    ggml_free(ctx);
    ggml_backend_sched_free(i_sched);
    ggml_backend_sched_free(u_sched);
    ggml_backend_sched_free(d_sched);
    return ok;
}

bool test_scheduler_end_to_end(ggml_backend_t cpu, ggml_backend_t gpu, bool expect_cpu_fa, const char * label) {
    std::mt19937 rng(777);
    const int64_t DK = 256, DV = 256, n_head = 16, n_head_kv = 2, n_kv = 2048; // 4 MiB F16 KV
    const float scale = 1.0f / std::sqrt(static_cast<float>(DK));

    // Allocate spilled K, V in SSD_KV host buffer and GPU weights (wo) in GPU buffer.
    ggml_context * wctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    ggml_tensor * k_buf_t = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_buf_t = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_backend_buffer_t kv_buf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    ggml_backend_buffer_set_usage(kv_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);

    ggml_context * gwctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    ggml_tensor * wq = ggml_new_tensor_2d(gwctx, GGML_TYPE_F32, DK, DK * n_head);
    ggml_tensor * wo = ggml_new_tensor_2d(gwctx, GGML_TYPE_F32, DV * n_head, DK);
    ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(gwctx, gpu);
    ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const std::vector<float> k_f32 = fill_tensor_quantized(k_buf_t, rng, 0.5f);
    const std::vector<float> v_f32 = fill_tensor_quantized(v_buf_t, rng, 0.5f);
    fill_tensor_quantized(wq, rng, 0.1f);
    fill_tensor_quantized(wo, rng, 0.1f);

    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);

    ggml_context * gctx = ggml_init({ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * x_inp   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, DK, 1);
    ggml_tensor * kq_mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
    ggml_set_input(x_inp);
    ggml_set_input(kq_mask);

    ggml_tensor * q_proj = ggml_mul_mat(gctx, wq, x_inp);
    ggml_set_output(q_proj);
    ggml_tensor * q_pre  = ggml_reshape_4d(gctx, q_proj, DK, n_head, 1, 1);
    ggml_tensor * k_pre  = ggml_view_4d(gctx, k_buf_t, DK, n_head_kv, n_kv, 1, k_buf_t->nb[1], k_buf_t->nb[2], k_buf_t->nb[3], 0);
    ggml_tensor * v_pre  = ggml_view_4d(gctx, v_buf_t, DV, n_head_kv, n_kv, 1, v_buf_t->nb[1], v_buf_t->nb[2], v_buf_t->nb[3], 0);

    const bool route_cpu = llm_spilled_kv_should_use_cpu_decode(
        sched, cpu, q_pre, k_pre, v_pre, kq_mask, nullptr, 0, false);

    ggml_tensor * q_p = ggml_permute(gctx, q_pre, 0, 2, 1, 3);
    ggml_tensor * k_p = ggml_permute(gctx, k_pre, 0, 2, 1, 3);
    ggml_tensor * v_p = ggml_permute(gctx, v_pre, 0, 2, 1, 3);

    ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_p, k_p, v_p, kq_mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
    ggml_set_output(fa);
    const bool gpu_supports_fa = ggml_backend_supports_op(gpu, fa);
    if (route_cpu && ggml_backend_supports_op(cpu, fa)) {
        ggml_backend_sched_set_tensor_backend(sched, fa, cpu);
    } else if (gpu_supports_fa) {
        ggml_backend_sched_set_tensor_backend(sched, fa, gpu);
    }

    ggml_tensor * fa_2d = ggml_reshape_2d(gctx, fa, DV * n_head, 1);
    ggml_tensor * out   = ggml_mul_mat(gctx, wo, fa_2d);
    const bool gpu_supports_out = ggml_backend_supports_op(gpu, out);

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);

    bool ok = require(route_cpu == expect_cpu_fa, label);
    ok = require(ggml_backend_sched_alloc_graph(sched, gf), "sched alloc_graph") && ok;
    if (ok) {
        ggml_backend_t fa_backend   = ggml_backend_sched_get_tensor_backend(sched, fa);
        ggml_backend_t mask_backend = ggml_backend_sched_get_tensor_backend(sched, kq_mask);
        ggml_backend_t out_backend  = ggml_backend_sched_get_tensor_backend(sched, out);
        // Paravirtual GPUs (e.g., virtualized Metal CI runners without simdgroup_mm) may report
        // supports_op == false for FLASH_ATTN_EXT or MUL_MAT and legitimately fall back to CPU.
        const bool effective_cpu_fa = expect_cpu_fa || !gpu_supports_fa;
        ok = require(fa_backend == (effective_cpu_fa ? cpu : gpu), "fa backend placement") && ok;
        ok = require(mask_backend == cpu, "kq_mask stays on CPU") && ok;
        ok = require(out_backend == (gpu_supports_out ? gpu : cpu), "downstream wo backend placement") && ok;
        if (expect_cpu_fa) {
            // Confirm fa directly reads the original SSD_KV tensors without GPU copy substitution.
            ok = require(ggml_backend_tensor_is_ssd_kv(fa->src[1]) && ggml_backend_tensor_is_ssd_kv(fa->src[2]),
                "CPU fa reads SSD_KV directly with zero PCIe H2D copy") && ok;
            ok = require(fa->src[3] == kq_mask, "CPU fa reads kq_mask directly with zero copy") && ok;
            ok = require(llm_spilled_kv_active_bytes_fa(fa) == static_cast<size_t>(n_kv * (k_pre->nb[2] + v_pre->nb[2])),
                "active bytes helper matches exact K+V footprint") && ok;
        }

        std::vector<float> x_vals(DK);
        std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
        for (float & xv : x_vals) {
            xv = xdist(rng);
        }
        ggml_backend_tensor_set(x_inp, x_vals.data(), 0, x_vals.size() * sizeof(float));

        std::vector<ggml_fp16_t> mask_vals(n_kv);
        for (int64_t ic = 0; ic < n_kv; ++ic) {
            mask_vals[static_cast<size_t>(ic)] = ggml_fp32_to_fp16(ic < n_kv - 64 ? 0.0f : -INFINITY);
        }
        ggml_backend_tensor_set(kq_mask, mask_vals.data(), 0, mask_vals.size() * sizeof(ggml_fp16_t));

        ggml_backend_cpu_set_n_threads(cpu, 4);
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
            "sched graph_compute succeeded") && ok;

        if (ok) {
            // Verify numerical parity of `fa` output against independent double-precision reference!
            std::vector<float> q_got(static_cast<size_t>(DK * n_head));
            std::vector<float> fa_got(static_cast<size_t>(DV * n_head));
            ggml_backend_tensor_get(q_proj, q_got.data(), 0, q_got.size() * sizeof(float));
            ggml_backend_tensor_get(fa, fa_got.data(), 0, fa_got.size() * sizeof(float));

            fa_case ref_tc = { label, GGML_TYPE_F16, GGML_TYPE_F16, DK, DV, n_head, n_head_kv, n_kv, 1, false, 0.0f, 0.0f, 4, 3.0e-3f };
            const std::vector<float> fa_ref = compute_fa_reference_f64(
                ref_tc, q_got, k_f32, v_f32, mask_vals, 1, nullptr, {}, {}, scale);

            float max_diff = 0.0f;
            for (size_t i = 0; i < fa_got.size(); ++i) {
                if (!std::isfinite(fa_got[i])) {
                    ok = false;
                    break;
                }
                max_diff = std::max(max_diff, std::fabs(fa_got[i] - fa_ref[i]));
            }
            if (!ok || max_diff > 3.0e-3f) {
                std::fprintf(stderr, "FAIL: [%s] sched fa max_diff=%.6g\n", label, double(max_diff));
                ok = false;
            }
        }
    }

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(w_buf);
    ggml_free(gwctx);
    ggml_backend_buffer_free(kv_buf);
    ggml_free(wctx);
    return ok;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!require(cpu != nullptr, "cpu backend init")) {
        return 1;
    }

    bool ok = true;
    ok = test_cpu_fa_numerical_parity(cpu) && ok;
    ok = test_routing_policy(cpu) && ok;

    {
        fake_gpu discrete_gpu;
        discrete_gpu.init(cpu, /*is_unified=*/ false, GGML_BACKEND_DEVICE_TYPE_GPU);
        ok = test_scheduler_end_to_end(cpu, &discrete_gpu.backend, /*expect_cpu_fa=*/ true,
            "fake_discrete_gpu_spilled_decode_cpu") && ok;

        fake_gpu unified_gpu;
        unified_gpu.init(cpu, /*is_unified=*/ true, GGML_BACKEND_DEVICE_TYPE_GPU);
        ok = test_scheduler_end_to_end(cpu, &unified_gpu.backend, /*expect_cpu_fa=*/ false,
            "fake_unified_gpu_spilled_decode_gpu") && ok;
    }

    // Exercise real hardware GPU backend when present (discrete -> CPU FA; unified -> GPU FA).
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        if (!gpu) {
            continue;
        }
        const bool is_unified = ssd::gpu::shares_host_memory(dev);
        std::string label = std::string("real_gpu_") + ggml_backend_dev_name(dev) + (is_unified ? "_unified" : "_discrete");
        ok = test_scheduler_end_to_end(cpu, gpu, /*expect_cpu_fa=*/ !is_unified, label.c_str()) && ok;
        ggml_backend_free(gpu);
        break;
    }

    ggml_backend_free(cpu);
    if (!ok) {
        std::fprintf(stderr, "test-spilled-kv-cpu-attn FAILED\n");
        return 1;
    }
    std::printf("test-spilled-kv-cpu-attn PASSED\n");
    return 0;
}
