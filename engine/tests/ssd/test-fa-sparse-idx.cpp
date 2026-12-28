// Verify GGML_FLASH_ATTN_MASK_SPARSE_IDX + ggml_top_k_idx end-to-end on CPU:
// 1) CPU ggml_flash_attn_ext output with GGML_FLASH_ATTN_MASK_SPARSE_IDX (I32 [n_idx, nb, 1, ne3])
//    matches dense GGML_TYPE_F16 [kv, nb, 1, ne3] mask across n_idx == 2 (disambiguation from RANGE),
//    decode split-KV (n_idx >= 512 with nth = 4), multi-stream (per-stream & broadcast), empty rows
//    (with & without sinks), unordered indices, out-of-range sentinels, n_kv_max < n_idx, softcap,
//    quantized KV, and DeepSeek-V4.1 MLA 576/512.
// 2) ggml_top_k_idx matches dense ggml_top_k_mask cell-for-cell across both Qwen4 QSA (blocks + score
//    + tail extra, mask=nullptr) and DeepSeek-V4.1 (F16/F32 mask + idx_offset=n_raw + raw_idxs extra).
// 3) llm_pack_spilled_kv (llama-attn-spill.h) packs identical sorted physical K/V rows and compact
//    masks from GGML_TYPE_I32 sparse index selections vs equivalent dense GGML_TYPE_F16 masks.
// 4) llama_kv_cache::set_input_kq_mask_sparse_idx matches dense set_input_kq_mask cell-for-cell
//    across contiguous SWA (fast O(1) range path), wrapped SWA ring buffers (general scan path),
//    multi-sequence unified and per-stream caches, and padded row counts.
#include "llama-attn-spill.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

namespace {

float det_val(int64_t idx) {
    uint64_t x = static_cast<uint64_t>(idx) * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33;
    return (static_cast<float>(x & 0xFFFFu) / 65535.0f) - 0.5f;
}

enum class sparse_schedule { any, split_kv, rows };

void run_cpu_fa_sparse_idx_case(
        int64_t hsk, int64_t hsv, int64_t nh, int64_t nr2, int64_t nr3,
        int64_t kv, int64_t nb, int64_t mask_ne3, int64_t n_idx, int32_t n_kv_max,
        ggml_type type_kv, bool use_sinks, float softcap, int n_threads, sparse_schedule schedule = sparse_schedule::any) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "ggml_backend_cpu_init failed");
    ggml_backend_cpu_set_n_threads(cpu, n_threads);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hsk));

    std::vector<float> q_data(size_t(hsk * nb * nh * nr2 * nr3));
    std::vector<float> k_f32(size_t(hsk * kv * nh * nr3));
    std::vector<float> v_f32(size_t(hsv * kv * nh * nr3));
    for (size_t i = 0; i < q_data.size(); ++i) { q_data[i] = det_val(int64_t(i) + 17); }
    for (size_t i = 0; i < k_f32.size();  ++i) { k_f32[i]  = det_val(int64_t(i) + 1031); }
    for (size_t i = 0; i < v_f32.size();  ++i) { v_f32[i]  = det_val(int64_t(i) + 2053); }

    std::vector<float> s_data(size_t(nh * nr2));
    for (size_t i = 0; i < s_data.size(); ++i) { s_data[i] = det_val(int64_t(i) + 3061) * 4.0f; }

    const int64_t cap = (n_kv_max > 0 && n_kv_max < n_idx) ? n_kv_max : n_idx;
    std::mt19937 gen(0x5B1D + uint32_t(kv * 13 + nb * 7 + n_idx));
    std::vector<int32_t> idx_data(size_t(n_idx * nb * mask_ne3), -1);
    std::vector<ggml_fp16_t> dense_data(size_t(kv * nb * mask_ne3), ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t> perm(static_cast<size_t>(kv));
    for (int64_t i = 0; i < kv; ++i) { perm[size_t(i)] = int32_t(i); }

    for (int64_t s = 0; s < mask_ne3; ++s) {
        for (int64_t r = 0; r < nb; ++r) {
            int32_t * row = idx_data.data() + (s * nb + r) * n_idx;
            ggml_fp16_t * drow = dense_data.data() + (s * nb + r) * kv;
            if (nb >= 4 && r == 0 && schedule != sparse_schedule::split_kv) {
                continue; // empty row (all -1)
            }
            const int64_t max_valid = std::min<int64_t>(kv, cap);
            int64_t keep = max_valid;
            if (max_valid > 1 && r > 1 && schedule != sparse_schedule::split_kv) {
                keep = 1 + ((r * 23 + s * 11) % max_valid);
            }
            for (int64_t k = 0; k < keep; ++k) {
                std::uniform_int_distribution<int64_t> d(k, kv - 1);
                std::swap(perm[size_t(k)], perm[size_t(d(gen))]);
            }
            const int64_t stride = schedule == sparse_schedule::rows ? 1 :
                std::max<int64_t>(1, n_idx / std::max<int64_t>(keep, 1));
            int64_t placed = 0;
            for (int64_t j = 0; j < n_idx && placed < keep; ++j) {
                if ((j % stride) == 0 || (n_idx - j) <= (keep - placed)) {
                    const int32_t cell = perm[size_t(placed++)];
                    row[j] = cell;
                    drow[cell] = ggml_fp32_to_fp16(0.0f);
                } else if ((j + r) % 5 == 0) {
                    row[j] = int32_t(kv + (j % 3)); // out-of-range sentinel
                }
            }
        }
    }

    auto eval_graph = [&](bool use_sparse_idx, int64_t row = -1) -> std::vector<float> {
        const int64_t nq = row < 0 ? nb : 1;
        const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
        ggml_init_params params = { ctx_size, nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));

        ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, hsk, nq, nh * nr2, nr3);
        ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), type_kv,       hsk, kv, nh,       nr3);
        ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), type_kv,       hsv, kv, nh,       nr3);
        ggml_tensor * m = use_sparse_idx
            ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, n_idx, nq, 1, mask_ne3)
            : ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, kv,    nb, 1, mask_ne3);
        ggml_tensor * s = use_sinks ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, nh * nr2) : nullptr;

        ggml_tensor * out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, scale, 0.0f, softcap);
        ggml_flash_attn_ext_add_sinks(out, s);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        if (use_sparse_idx) {
            ggml_flash_attn_ext_set_mask_mode(out, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
            if (n_kv_max > 0) {
                ggml_flash_attn_ext_set_n_kv_max(out, n_kv_max);
            }
            require(ggml_flash_attn_ext_get_mask_mode(out) == GGML_FLASH_ATTN_MASK_SPARSE_IDX,
                    "expected SPARSE_IDX mask mode");
        } else {
            require(ggml_flash_attn_ext_get_mask_mode(out) == GGML_FLASH_ATTN_MASK_DENSE,
                    "expected DENSE mask mode");
        }

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
        require(buf != nullptr, "alloc ctx tensors failed");

        if (row < 0) {
            ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
        } else {
            require(use_sparse_idx && nr3 == 1, "individual decode needs a single sparse sequence");
            for (int64_t h = 0; h < nh * nr2; ++h) {
                ggml_backend_tensor_set(q, q_data.data() + (h * nb + row) * hsk, h * q->nb[2], hsk * sizeof(float));
            }
        }
        if (type_kv == GGML_TYPE_F32) {
            ggml_backend_tensor_set(k, k_f32.data(), 0, ggml_nbytes(k));
            ggml_backend_tensor_set(v, v_f32.data(), 0, ggml_nbytes(v));
        } else {
            std::vector<uint8_t> k_q(ggml_nbytes(k));
            std::vector<uint8_t> v_q(ggml_nbytes(v));
            ggml_quantize_chunk(type_kv, k_f32.data(), k_q.data(), 0, kv * nh * nr3, hsk, nullptr);
            ggml_quantize_chunk(type_kv, v_f32.data(), v_q.data(), 0, kv * nh * nr3, hsv, nullptr);
            ggml_backend_tensor_set(k, k_q.data(), 0, k_q.size());
            ggml_backend_tensor_set(v, v_q.data(), 0, v_q.size());
        }
        if (use_sparse_idx) {
            ggml_backend_tensor_set(m, idx_data.data() + (row < 0 ? 0 : row * n_idx), 0, ggml_nbytes(m));
        } else {
            ggml_backend_tensor_set(m, dense_data.data(), 0, ggml_nbytes(m));
        }
        if (s != nullptr) {
            ggml_backend_tensor_set(s, s_data.data(), 0, ggml_nbytes(s));
        }

        require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "cpu graph compute failed");

        std::vector<float> res(size_t(ggml_nelements(out)));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        return res;
    };

    const auto ref = eval_graph(false);
    const auto got = eval_graph(true);
    require(ref.size() == got.size(), "output size mismatch");
    if (schedule == sparse_schedule::rows) {
        ggml_backend_cpu_set_use_ref(cpu, true);
        require(got == eval_graph(true), "sparse row scheduling must agree with the reference path");
    } else if (schedule == sparse_schedule::split_kv) {
        for (int64_t row = 0; row < nb; ++row) {
            ggml_backend_cpu_set_n_threads(cpu, int((n_threads - 1 - row) / nb + 1));
            const auto single = eval_graph(true, row);
            require(std::equal(single.begin(), single.end(), got.begin() + row * single.size()),
                    "sparse verification must agree with single-token decode");
        }
    }

    float max_diff = 0.0f;
    double mse_ab = 0.0;
    double mse_a0 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        require(!std::isnan(got[i]) && !std::isinf(got[i]), "non-finite sparse_idx output");
        const float d = std::fabs(ref[i] - got[i]);
        max_diff = std::max(max_diff, d);
        mse_ab += double(d) * double(d);
        mse_a0 += double(ref[i]) * double(ref[i]);
    }
    // Unordered sparse indices change the FP16 VKQ16 accumulation order on CPU when V is F16;
    // allow FP16 accumulation rounding (~1e-3 max abs, 1e-5 NMSE) while keeping FP32 V tight (1e-4).
    const float tol = (type_kv == GGML_TYPE_F16) ? 2e-3f : 1e-4f;
    const double nmse_err = mse_a0 > 0.0 ? (mse_ab / mse_a0) : mse_ab;
    require(max_diff < tol && nmse_err < 1e-4,
            "CPU sparse_idx vs dense mismatch: max_diff=" + std::to_string(max_diff) +
            " nmse=" + std::to_string(nmse_err) +
            " hsk=" + std::to_string(hsk) + " kv=" + std::to_string(kv) +
            " nb=" + std::to_string(nb) + " n_idx=" + std::to_string(n_idx));

    ggml_backend_free(cpu);
}

void test_sparse_head_independence(int entries) {
    // Low but nonzero weights in head zero must not disappear when head one also has low weights.
    constexpr int width = 256, rows = 2, heads = 2;
    ggml_context_ptr ctx(ggml_init({ 8 * 1024 * 1024, nullptr, false }));
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, rows, heads);
    auto * k = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, entries);
    auto * v = ggml_dup_tensor(ctx.get(), k);
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, entries, rows);
    ggml_set_f32(q, 1.0f);
    for (int i = 0; i < entries; ++i) {
        const float value = i % 32 < 16 ? 0.0f : 1.0f;
        std::fill_n((ggml_fp16_t *) k->data + i * width, width, ggml_fp32_to_fp16(-value));
        std::fill_n((ggml_fp16_t *) v->data + i * width, width, ggml_fp32_to_fp16(value));
        for (int row = 0; row < rows; ++row) {
            ((int32_t *) mask->data)[row * entries + i] = i;
        }
    }
    auto * out = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, 1.0f / 16, 0, 0);
    ggml_flash_attn_ext_set_mask_mode(out, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, out);
    require(ggml_graph_compute_with_ctx(ctx.get(), graph, 8) == GGML_STATUS_SUCCESS, "first sparse graph");
    const auto * data = (const float *) out->data;
    const std::vector<float> before(data, data + ggml_nelements(out));
    std::fill_n((float *) q->data + width * rows, width * rows, 0.0f);
    require(ggml_graph_compute_with_ctx(ctx.get(), graph, 8) == GGML_STATUS_SUCCESS, "second sparse graph");
    for (int row = 0; row < rows; ++row) {
        const int offset = row * heads * width;
        require(before[offset] > 0 && std::equal(data + offset, data + offset + width, before.begin() + offset),
                "changing another query head must preserve each nonzero contribution");
    }
}

void test_cpu_fa_sparse_idx_vs_dense() {
    test_sparse_head_independence(256);
    test_sparse_head_independence(2048);
    // Explicit n_idx == 2 disambiguation from RANGE
    run_cpu_fa_sparse_idx_case( 64,  64, 2, 1, 1,   13,  1, 1,    2,   0, GGML_TYPE_F16,  false,  0.0f, 2);
    run_cpu_fa_sparse_idx_case( 64,  64, 2, 2, 1,   77,  7, 1,    2,   0, GGML_TYPE_F16,  true,   0.0f, 2);

    // Multi-stream (per-stream & broadcast), empty rows with & without sinks, quantized KV, softcap
    run_cpu_fa_sparse_idx_case( 64,  64, 2, 2, 3,  113,  8, 3,   32,   0, GGML_TYPE_F16,  false,  0.0f, 2);
    run_cpu_fa_sparse_idx_case( 64,  64, 2, 2, 3,  113,  8, 1,   32,   0, GGML_TYPE_F16,  false,  0.0f, 2);
    run_cpu_fa_sparse_idx_case(128, 128, 2, 2, 1,  128,  6, 1,   48,  32, GGML_TYPE_Q8_0, true,  30.0f, 2);
    run_cpu_fa_sparse_idx_case(128, 128, 2, 2, 1,  128,  6, 1,   48,   0, GGML_TYPE_Q4_0, false,  0.0f, 2);
    run_cpu_fa_sparse_idx_case(128, 128, 2, 1, 1,   96, 12, 1,   40,   0, GGML_TYPE_F32,  false,  0.0f, 2);

    // Full sparse GQA rows use independent groups, including an uneven worker split.
    run_cpu_fa_sparse_idx_case(128,  64, 1, 2, 1, 2048, 4, 1, 1024, 0, GGML_TYPE_F16, false, 0.0f, 16, sparse_schedule::split_kv);
    run_cpu_fa_sparse_idx_case(256, 256, 1, 2, 1, 1024, 2, 1,  512, 0, GGML_TYPE_F16, false, 0.0f,  8, sparse_schedule::rows);
    run_cpu_fa_sparse_idx_case(256, 256, 1, 2, 1, 2048, 2, 1, 1024, 0, GGML_TYPE_F16, false, 0.0f,  8, sparse_schedule::split_kv);
    run_cpu_fa_sparse_idx_case(256, 256, 1, 2, 1, 4096, 2, 1, 2048, 0, GGML_TYPE_F16, false, 0.0f,  8, sparse_schedule::split_kv);
    run_cpu_fa_sparse_idx_case(128, 128, 1, 2, 1, 2048, 2, 1, 1280, 0, GGML_TYPE_F16, true,  0.0f,  9, sparse_schedule::split_kv);
    // The same eight independent query-head rows, but twice as many workers
    // per row and larger partials make the cross-worker reduction too costly.
    run_cpu_fa_sparse_idx_case(256, 256, 1, 4, 1, 4096, 2, 1, 2048, 0, GGML_TYPE_F16, false, 0.0f, 16, sparse_schedule::rows);
    // With enough capacity to split, the trailing -1 slots must still keep the row scheduler.
    run_cpu_fa_sparse_idx_case(128, 128, 1, 2, 1,   64, 2, 1, 1024, 0, GGML_TYPE_F16, false, 0.0f, 8, sparse_schedule::rows);
    // One fewer KV entry or one fewer worker leaves too little parallelism to justify a split.
    run_cpu_fa_sparse_idx_case(256, 256, 1, 2, 1, 2048, 2, 1, 1023, 0, GGML_TYPE_F16, false, 0.0f,  8, sparse_schedule::rows);
    run_cpu_fa_sparse_idx_case(256, 256, 1, 2, 1, 2048, 2, 1, 1024, 0, GGML_TYPE_F16, false, 0.0f,  7, sparse_schedule::rows);
    run_cpu_fa_sparse_idx_case(256, 256, 1, 2, 1, 1024, 2, 1, 512, 0, GGML_TYPE_F16, false, 0.0f,  1, sparse_schedule::rows);
    run_cpu_fa_sparse_idx_case(256, 256, 2, 8, 1,  512, 2, 1, 128, 0, GGML_TYPE_F16, false, 0.0f, 12, sparse_schedule::rows);

    // Decode split-KV path (neq1 == 1, n_idx >= 512, nth = 4) and MLA 576/512
    run_cpu_fa_sparse_idx_case(256, 256, 2, 4, 1, 1024,  1, 1,  600,   0, GGML_TYPE_F16,  false,  0.0f, 4);
    run_cpu_fa_sparse_idx_case(576, 512, 1, 4, 1, 1024,  1, 1,  600,   0, GGML_TYPE_F16,  true,   0.0f, 4);
    run_cpu_fa_sparse_idx_case(576, 512, 1, 4, 1,  256,  5, 1,   64,   0, GGML_TYPE_F16,  true,   0.0f, 2);
}

void test_top_k_idx_vs_top_k_mask() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "ggml_backend_cpu_init failed");
    ggml_backend_cpu_set_n_threads(cpu, 2);

    // Pattern A: Qwen4 QSA (blocks + score + tail extra, mask = nullptr, idx_offset = 0)
    {
        const int64_t n_kv = 259, n_blk = 4, n_pick = 64, n_top = 16, n_extra = 3, nb = 9, ns = 2;
        const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
        ggml_init_params p = { ctx_size, nullptr, true };
        ggml_context_ptr ctx(ggml_init(p));

        ggml_tensor * keep   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, n_kv);
        ggml_tensor * top_k  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, n_top, nb, 1, ns);
        ggml_tensor * score  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, n_pick, nb, 1, ns);
        ggml_tensor * blocks = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_blk, n_pick);
        ggml_tensor * extra  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, n_extra, nb, 1, ns);

        ggml_tensor * out_mask = ggml_top_k_mask(ctx.get(), keep, top_k, score, blocks, extra);
        ggml_tensor * out_idx  = ggml_top_k_idx(ctx.get(), top_k, nullptr, score, blocks, extra, int32_t(n_kv), 0);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out_mask);
        ggml_build_forward_expand(gf, out_idx);

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
        require(buf != nullptr, "alloc failed");

        std::vector<ggml_fp16_t> keep_d(size_t(n_kv), ggml_fp32_to_fp16(0.0f));
        std::vector<int32_t> blocks_d(size_t(n_blk * n_pick));
        for (int64_t i = 0; i < n_blk * n_pick; ++i) {
            blocks_d[size_t(i)] = int32_t(i); // distinct cells [0..255]
        }
        std::mt19937 gen(0xA401);
        std::vector<int32_t> top_k_d(size_t(n_top * nb * ns));
        std::vector<float>   score_d(size_t(n_pick * nb * ns));
        std::vector<int32_t> extra_d(size_t(n_extra * nb * ns));
        std::vector<int32_t> order(static_cast<size_t>(n_pick));
        for (int64_t i = 0; i < n_pick; ++i) { order[size_t(i)] = int32_t(i); }
        for (int64_t r = 0; r < nb * ns; ++r) {
            std::shuffle(order.begin(), order.end(), gen);
            for (int64_t j = 0; j < n_top; ++j) {
                top_k_d[size_t(r * n_top + j)] = (j == 0 && r % 3 == 0) ? -1 : order[size_t(j)];
            }
            for (int64_t j = 0; j < n_pick; ++j) {
                score_d[size_t(r * n_pick + j)] = (gen() % 4 == 0) ? -INFINITY : 1.0f;
            }
            for (int64_t j = 0; j < n_extra; ++j) {
                extra_d[size_t(r * n_extra + j)] = (r % 2 == 0 && j == 2) ? -1 : int32_t(256 + j);
            }
        }

        ggml_backend_tensor_set(keep,   keep_d.data(),   0, ggml_nbytes(keep));
        ggml_backend_tensor_set(top_k,  top_k_d.data(),  0, ggml_nbytes(top_k));
        ggml_backend_tensor_set(score,  score_d.data(),  0, ggml_nbytes(score));
        ggml_backend_tensor_set(blocks, blocks_d.data(), 0, ggml_nbytes(blocks));
        ggml_backend_tensor_set(extra,  extra_d.data(),  0, ggml_nbytes(extra));

        require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "qwen4 top_k_idx compute failed");

        std::vector<ggml_fp16_t> dense_out(size_t(ggml_nelements(out_mask)));
        std::vector<int32_t>     idx_out(size_t(ggml_nelements(out_idx)));
        ggml_backend_tensor_get(out_mask, dense_out.data(), 0, ggml_nbytes(out_mask));
        ggml_backend_tensor_get(out_idx,  idx_out.data(),   0, ggml_nbytes(out_idx));

        const int64_t n_out = out_idx->ne[0];
        for (int64_t r = 0; r < nb * ns; ++r) {
            std::vector<int32_t> expected;
            for (int64_t c = 0; c < n_kv; ++c) {
                if (ggml_fp16_to_fp32(dense_out[size_t(r * n_kv + c)]) == 0.0f) {
                    expected.push_back(int32_t(c));
                }
            }
            std::vector<int32_t> actual;
            for (int64_t j = 0; j < n_out; ++j) {
                const int32_t c = idx_out[size_t(r * n_out + j)];
                if (c >= 0) {
                    require(c < n_kv, "qwen4 top_k_idx cell out of range");
                    actual.push_back(c);
                }
            }
            std::sort(actual.begin(), actual.end());
            require(actual == expected, "qwen4 top_k_idx vs top_k_mask mismatch on row " + std::to_string(r));
        }
    }

    // Pattern B: DeepSeek-V4.1 (mask F16 & F32 + idx_offset=n_raw + extra=raw_idxs)
    for (ggml_type mtype : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        const int64_t n_raw = 48, n_raw_max = 16, n_comp = 120, n_top = 24, nb = 11, ns = 2;
        const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
        ggml_init_params p = { ctx_size, nullptr, true };
        ggml_context_ptr ctx(ggml_init(p));

        ggml_tensor * comp_mask = ggml_new_tensor_4d(ctx.get(), mtype,         n_comp,    nb, 1, ns);
        ggml_tensor * top_k     = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, n_top,     nb, 1, ns);
        ggml_tensor * raw_idxs  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, n_raw_max, nb, 1, ns);

        ggml_tensor * out_mask = ggml_top_k_mask(ctx.get(), comp_mask, top_k, nullptr, nullptr, nullptr);
        ggml_tensor * out_idx  = ggml_top_k_idx(ctx.get(), top_k, comp_mask, nullptr, nullptr, raw_idxs, int32_t(n_comp), int32_t(n_raw));

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out_mask);
        ggml_build_forward_expand(gf, out_idx);

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
        require(buf != nullptr, "alloc failed");

        std::mt19937 gen(0xD541 + int(mtype));
        std::vector<float> cm_f32(size_t(n_comp * nb * ns));
        for (auto & v : cm_f32) { v = (gen() % 3 == 0) ? -INFINITY : 0.0f; }
        if (mtype == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> cm_f16(cm_f32.size());
            for (size_t i = 0; i < cm_f32.size(); ++i) { cm_f16[i] = ggml_fp32_to_fp16(cm_f32[i]); }
            ggml_backend_tensor_set(comp_mask, cm_f16.data(), 0, ggml_nbytes(comp_mask));
        } else {
            ggml_backend_tensor_set(comp_mask, cm_f32.data(), 0, ggml_nbytes(comp_mask));
        }

        std::vector<int32_t> top_k_d(size_t(n_top * nb * ns));
        std::vector<int32_t> raw_d(size_t(n_raw_max * nb * ns), -1);
        std::vector<int32_t> order(static_cast<size_t>(n_comp));
        for (int64_t i = 0; i < n_comp; ++i) { order[size_t(i)] = int32_t(i); }
        for (int64_t r = 0; r < nb * ns; ++r) {
            std::shuffle(order.begin(), order.end(), gen);
            for (int64_t j = 0; j < n_top; ++j) {
                top_k_d[size_t(r * n_top + j)] = (j == 0 && r % 4 == 0) ? int32_t(n_comp) : order[size_t(j)];
            }
            const int64_t raw_keep = (r % n_raw_max);
            for (int64_t j = 0; j < raw_keep; ++j) {
                raw_d[size_t(r * n_raw_max + j)] = int32_t((r * 3 + j) % n_raw);
            }
        }
        ggml_backend_tensor_set(top_k,    top_k_d.data(), 0, ggml_nbytes(top_k));
        ggml_backend_tensor_set(raw_idxs, raw_d.data(),   0, ggml_nbytes(raw_idxs));

        require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "dsv41 top_k_idx compute failed");

        std::vector<int32_t> idx_out(size_t(ggml_nelements(out_idx)));
        ggml_backend_tensor_get(out_idx, idx_out.data(), 0, ggml_nbytes(out_idx));

        std::vector<float> mask_out(size_t(ggml_nelements(out_mask)));
        if (mtype == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(mask_out.size());
            ggml_backend_tensor_get(out_mask, tmp.data(), 0, ggml_nbytes(out_mask));
            for (size_t i = 0; i < tmp.size(); ++i) { mask_out[i] = ggml_fp16_to_fp32(tmp[i]); }
        } else {
            ggml_backend_tensor_get(out_mask, mask_out.data(), 0, ggml_nbytes(out_mask));
        }

        const int64_t n_out = out_idx->ne[0];
        require(n_out == n_top + n_raw_max, "unexpected dsv41 top_k_idx width");
        for (int64_t r = 0; r < nb * ns; ++r) {
            std::vector<int32_t> expected_comp;
            for (int64_t c = 0; c < n_comp; ++c) {
                if (std::isfinite(mask_out[size_t(r * n_comp + c)])) {
                    expected_comp.push_back(int32_t(n_raw + c));
                }
            }
            std::vector<int32_t> actual_comp;
            for (int64_t j = 0; j < n_top; ++j) {
                const int32_t v = idx_out[size_t(r * n_out + j)];
                if (v >= 0) {
                    require(v >= n_raw && v < n_raw + n_comp, "dsv41 comp index out of range");
                    actual_comp.push_back(v);
                }
            }
            std::sort(actual_comp.begin(), actual_comp.end());
            require(actual_comp == expected_comp, "dsv41 comp indices mismatch");

            for (int64_t j = 0; j < n_raw_max; ++j) {
                const int32_t got_raw = idx_out[size_t(r * n_out + n_top + j)];
                const int32_t exp_raw = raw_d[size_t(r * n_raw_max + j)];
                require(got_raw == exp_raw, "dsv41 raw extra pass-through mismatch");
            }
        }
    }

    ggml_backend_free(cpu);
}

void test_spilled_kv_pack_i32_vs_f16() {
    // Directly invoke llm_pack_spilled_kv on matching F16 dense mask and I32 unordered sparse indices
    // (including -1 and >= n_kv sentinels, and an empty-row case) across F16, Q8_0, and Q4_0 KV types
    // and both nth=1 and nth=4 (multi-threaded) and assert byte-identical packed K/V/mask.
    const int64_t dk = 64, dv = 64, nh = 2, n_kv = 128, n_sel = 20, capacity = 32;
    void * const cap_ud = reinterpret_cast<void *>(static_cast<uintptr_t>(capacity));

    for (ggml_type type_kv : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        const size_t ctx_size = 32 * ggml_tensor_overhead();
        ggml_init_params p = { ctx_size, nullptr, true };
        ggml_context_ptr ctx(ggml_init(p));

        ggml_tensor * k     = ggml_new_tensor_4d(ctx.get(), type_kv,       dk, nh, n_kv, 1);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx.get(), type_kv,       dv, nh, n_kv, 1);
        ggml_tensor * sel_f = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, n_kv);
        ggml_tensor * sel_i = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_sel);

        llm_spilled_kv_layout layout{};
        require(llm_spilled_kv_compute_layout(k, v, capacity, layout), "spilled kv layout failed");
        ggml_tensor * dst_f  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, static_cast<int64_t>(layout.total_bytes));
        ggml_tensor * dst_i  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, static_cast<int64_t>(layout.total_bytes));
        ggml_tensor * dst_mt = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, static_cast<int64_t>(layout.total_bytes));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        require(buf != nullptr, "spill test alloc failed");

        std::vector<float> k_f32(size_t(dk * nh * n_kv));
        std::vector<float> v_f32(size_t(dv * nh * n_kv));
        for (size_t i = 0; i < k_f32.size(); ++i) { k_f32[i] = det_val(int64_t(i) + 7); }
        for (size_t i = 0; i < v_f32.size(); ++i) { v_f32[i] = det_val(int64_t(i) + 999); }
        ggml_quantize_chunk(type_kv, k_f32.data(), k->data, 0, nh * n_kv, dk, nullptr);
        ggml_quantize_chunk(type_kv, v_f32.data(), v->data, 0, nh * n_kv, dv, nullptr);

        dst_f->src[0]  = k; dst_f->src[1]  = v; dst_f->src[2]  = sel_f;
        dst_i->src[0]  = k; dst_i->src[1]  = v; dst_i->src[2]  = sel_i;
        dst_mt->src[0] = k; dst_mt->src[1] = v; dst_mt->src[2] = sel_i;

        for (int mode = 0; mode < 2; ++mode) {
            auto * mf = static_cast<ggml_fp16_t *>(sel_f->data);
            auto * mi = static_cast<int32_t *>(sel_i->data);
            std::fill(mf, mf + n_kv, ggml_fp32_to_fp16(-INFINITY));
            std::fill(mi, mi + n_sel, -1);

            if (mode == 0) {
                // Unordered distinct valid indices + OOB sentinels
                const int32_t picks[] = { 97, -1, 3, 128, 42, 0, 127, 15, 200, 64, 19, -5 };
                for (size_t j = 0; j < sizeof(picks) / sizeof(picks[0]); ++j) {
                    mi[j] = picks[j];
                    if (picks[j] >= 0 && picks[j] < n_kv) {
                        mf[picks[j]] = ggml_fp32_to_fp16(0.0f);
                    }
                }
            }
            // mode == 1: empty selection (all -1 / all -INF)

            std::memset(dst_f->data,  0xA5, ggml_nbytes(dst_f));
            std::memset(dst_i->data,  0x5A, ggml_nbytes(dst_i));
            std::memset(dst_mt->data, 0x3C, ggml_nbytes(dst_mt));

            llm_pack_spilled_kv(dst_f, 0, 1, cap_ud);
            llm_pack_spilled_kv(dst_i, 0, 1, cap_ud);

            require(std::memcmp(dst_f->data, dst_i->data, ggml_nbytes(dst_f)) == 0,
                    "llm_pack_spilled_kv I32 vs F16 byte mismatch in mode " + std::to_string(mode));

            // Run 4 concurrent threads on dst_mt and verify exact byte identity against nth=1.
            std::vector<std::thread> workers;
            workers.reserve(4);
            for (int ith = 0; ith < 4; ++ith) {
                workers.emplace_back([&, ith]() {
                    llm_pack_spilled_kv(dst_mt, ith, 4, cap_ud);
                });
            }
            for (auto & t : workers) { t.join(); }

            require(std::memcmp(dst_i->data, dst_mt->data, ggml_nbytes(dst_i)) == 0,
                    "llm_pack_spilled_kv nth=4 vs nth=1 byte mismatch in mode " + std::to_string(mode));
        }
    }
}

struct kv_swa_fixture {
    llama_model model{llama_model_default_params()};
    llama_vocab vocab;
    llama_cparams cparams{};
    std::unique_ptr<llama_kv_cache> kv;

    kv_swa_fixture(uint32_t n_swa, uint32_t kv_size, bool unified, uint32_t n_seq_max) {
        auto & hp = model.hparams;
        hp.n_layer = 1;
        hp.n_embd = 4;
        hp.n_ctx_train = 256;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = 4;
        hp.n_embd_head_k_swa  = hp.n_embd_head_v_swa  = 4;
        hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hp.n_swa = n_swa;

        cparams.n_ctx       = 256;
        cparams.n_batch     = 32;
        cparams.n_ubatch    = 32;
        cparams.n_seq_max   = n_seq_max;
        cparams.kv_unified  = unified;
        cparams.flash_attn  = true;
        cparams.causal_attn = true;

        kv = std::make_unique<llama_kv_cache>(
            model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            unified, kv_size, n_seq_max, /*n_pad*/ 1, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr);
    }

    void decode_and_verify(const std::vector<llama_pos> & pos, const std::vector<llama_seq_id> & seqs, int64_t row_pad = 0) {
        const int32_t n = int32_t(pos.size());
        std::vector<float> embd(size_t(n) * 4, 0.0f);
        std::vector<int32_t> n_seq_id(static_cast<size_t>(n), 1);
        std::vector<llama_seq_id> seq_storage = seqs;
        std::vector<llama_seq_id *> seq_ptrs(size_t(n) + 1, nullptr);
        for (int32_t i = 0; i < n; ++i) { seq_ptrs[size_t(i)] = &seq_storage[size_t(i)]; }
        std::vector<int8_t> output(static_cast<size_t>(n), 0);

        llama_batch batch = { n, nullptr, embd.data(), const_cast<llama_pos *>(pos.data()),
                              n_seq_id.data(), seq_ptrs.data(), output.data() };
        llama_batch_allocr balloc(1);
        require(balloc.init(batch, vocab, kv.get(), 4, cparams.n_seq_max, false), "balloc.init failed");
        auto mctx = kv->init_batch(balloc, 32, !cparams.kv_unified);
        require(mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "init_batch failed");

        do {
            require(mctx->apply(), "apply failed");
            const auto * kctx = static_cast<const llama_kv_cache_context *>(mctx.get());
            const auto & ub   = mctx->get_ubatch();

            const int64_t n_kv      = kctx->get_n_kv();
            const int64_t n_stream  = cparams.kv_unified ? 1 : ub.n_seqs_unq;
            const int64_t n_tps     = ub.n_tokens / n_stream;
            const int64_t n_idx_max = std::min<int64_t>(n_kv, model.hparams.n_swa);

            ggml_init_params params = { 8 * ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            ggml_tensor * dense = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv,      n_tps,           1, n_stream);
            ggml_tensor * idxs  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, n_idx_max, n_tps + row_pad, 1, n_stream);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));

            kctx->set_input_kq_mask(dense, &ub, true);
            kv->set_input_kq_mask_sparse_idx(idxs, &ub, true, n_kv);

            const auto * d = static_cast<const ggml_fp16_t *>(dense->data);
            const auto * x = static_cast<const int32_t *>(idxs->data);

            for (int64_t s = 0; s < n_stream; ++s) {
                for (int64_t ii = 0; ii < n_tps; ++ii) {
                    const int64_t drow = s * n_tps + ii;
                    const int64_t xrow = s * (n_tps + row_pad) + ii;

                    std::vector<int32_t> expected;
                    for (int64_t j = 0; j < n_kv; ++j) {
                        if (ggml_fp16_to_fp32(d[drow * n_kv + j]) == 0.0f) {
                            expected.push_back(int32_t(j));
                        }
                    }

                    std::vector<int32_t> actual;
                    bool seen_neg1 = false;
                    for (int64_t j = 0; j < n_idx_max; ++j) {
                        const int32_t c = x[xrow * n_idx_max + j];
                        if (c == -1) {
                            seen_neg1 = true;
                        } else {
                            require(!seen_neg1, "non-trailing -1 in sparse_idx row");
                            require(c >= 0 && c < n_kv, "sparse_idx cell out of range");
                            actual.push_back(c);
                        }
                    }
                    std::sort(actual.begin(), actual.end());
                    require(std::adjacent_find(actual.begin(), actual.end()) == actual.end(),
                            "duplicate cell in set_input_kq_mask_sparse_idx");
                    require(actual == expected, "set_input_kq_mask_sparse_idx vs dense mismatch");
                }
                for (int64_t ii = n_tps; ii < n_tps + row_pad; ++ii) {
                    const int64_t xrow = s * (n_tps + row_pad) + ii;
                    for (int64_t j = 0; j < n_idx_max; ++j) {
                        require(x[xrow * n_idx_max + j] == -1, "expected -1 in padded sparse_idx row");
                    }
                }
            }
        } while (mctx->next());
    }
};

void test_kv_cache_sparse_idx() {
    // 1) Single-sequence SWA ring buffer: contiguous prefill -> wraparound -> decode past wraparound
    {
        kv_swa_fixture f(/*n_swa*/ 8, /*kv_size*/ 24, /*unified*/ true, /*n_seq_max*/ 1);
        std::vector<llama_pos> p0(12);
        for (int i = 0; i < 12; ++i) { p0[size_t(i)] = i; }
        f.decode_and_verify(p0, std::vector<llama_seq_id>(12, 0), /*row_pad*/ 2);

        // Push past kv_size=24 so the ring wraps around (exercises non-contiguous general scan path!)
        for (int step = 0; step < 30; ++step) {
            f.decode_and_verify({ 12 + step }, { 0 });
        }
        // Multi-token chunk after wraparound
        f.decode_and_verify({ 42, 43, 44, 45, 46 }, { 0, 0, 0, 0, 0 });
    }

    // 2) Multi-sequence unified SWA cache (interleaved non-contiguous cells)
    {
        kv_swa_fixture f(/*n_swa*/ 6, /*kv_size*/ 32, /*unified*/ true, /*n_seq_max*/ 2);
        f.decode_and_verify({ 0, 1, 2, 0, 1, 2 }, { 0, 0, 0, 1, 1, 1 });
        for (int step = 0; step < 12; ++step) {
            f.decode_and_verify({ 3 + step, 3 + step }, { 0, 1 });
        }
    }

    // 3) Multi-sequence per-stream (non-unified) SWA cache with wraparound
    {
        kv_swa_fixture f(/*n_swa*/ 6, /*kv_size*/ 16, /*unified*/ false, /*n_seq_max*/ 2);
        f.decode_and_verify({ 0, 1, 2, 3, 0, 1, 2, 3 }, { 0, 0, 0, 0, 1, 1, 1, 1 });
        for (int step = 0; step < 18; ++step) {
            f.decode_and_verify({ 4 + step, 4 + step }, { 0, 1 }, /*row_pad*/ 1);
        }
    }
}

struct mock_rot_gpu {
    ggml_backend_reg         reg{};
    ggml_backend_device      device{};
    ggml_backend             backend{};
    ggml_backend_buffer_type buft{};
    ggml_backend_t           cpu = nullptr;

    static const char * reg_name(ggml_backend_reg_t) { return "mock_rot_gpu_reg"; }
    static size_t reg_dev_count(ggml_backend_reg_t) { return 1; }
    static ggml_backend_dev_t reg_dev_get(ggml_backend_reg_t r, size_t) {
        return &static_cast<mock_rot_gpu *>(r->context)->device;
    }
    static void * reg_proc_addr(ggml_backend_reg_t, const char *) { return nullptr; }

    static const char * buft_name(ggml_backend_buffer_type_t) { return "MockRotGPU0"; }
    static bool buft_is_host(ggml_backend_buffer_type_t) { return false; }
    static size_t buft_alignment(ggml_backend_buffer_type_t) { return 64; }

    static void buf_free(ggml_backend_buffer_t b) {
        ::operator delete(b->context, std::align_val_t(64));
    }
    static void * buf_get_base(ggml_backend_buffer_t b) { return b->context; }
    static void buf_memset(ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t offs, size_t sz) {
        std::memset(static_cast<char *>(t->data) + offs, v, sz);
    }
    static void buf_set(ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t offs, size_t sz) {
        std::memcpy(static_cast<char *>(t->data) + offs, d, sz);
    }
    static void buf_get(ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t offs, size_t sz) {
        std::memcpy(d, static_cast<const char *>(t->data) + offs, sz);
    }
    static bool buf_cpy(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
        std::memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    static void buf_clear(ggml_backend_buffer_t b, uint8_t v) {
        if (b->size > 0) {
            std::memset(b->context, v, b->size);
        }
    }
    static ggml_backend_buffer_t buft_alloc(ggml_backend_buffer_type_t bt, size_t sz) {
        const size_t alloc_sz = std::max<size_t>(sz, 64);
        void * mem = ::operator new(alloc_sz, std::align_val_t(64));
        static const ggml_backend_buffer_i iface = {
            /* .free_buffer   = */ buf_free,
            /* .get_base      = */ buf_get_base,
            /* .init_tensor   = */ nullptr,
            /* .memset_tensor = */ buf_memset,
            /* .set_tensor    = */ buf_set,
            /* .get_tensor    = */ buf_get,
            /* .set_tensor_2d = */ nullptr,
            /* .get_tensor_2d = */ nullptr,
            /* .cpy_tensor    = */ buf_cpy,
            /* .clear         = */ buf_clear,
            /* .reset         = */ nullptr,
            /* .set_usage     = */ nullptr,
        };
        return ggml_backend_buffer_init(bt, iface, mem, sz);
    }

    static const char * dev_name(ggml_backend_dev_t) { return "MockRotGPU0"; }
    static const char * dev_desc(ggml_backend_dev_t) { return "MockRotGPU0"; }
    static void dev_memory(ggml_backend_dev_t, size_t * f, size_t * t) { *f = *t = size_t(1) << 30; }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static void dev_props(ggml_backend_dev_t d, ggml_backend_dev_props * p) {
        *p = {};
        p->name = dev_name(d);
        p->description = dev_desc(d);
        p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
        p->memory_free = p->memory_total = size_t(1) << 30;
    }
    static ggml_backend_t dev_init(ggml_backend_dev_t d, const char *) {
        return &static_cast<mock_rot_gpu *>(d->context)->backend;
    }
    static ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t d) {
        return &static_cast<mock_rot_gpu *>(d->context)->buft;
    }
    static bool dev_supports_op(ggml_backend_dev_t d, const ggml_tensor * op) {
        return ggml_backend_supports_op(static_cast<mock_rot_gpu *>(d->context)->cpu, op);
    }
    static bool dev_supports_buft(ggml_backend_dev_t d, ggml_backend_buffer_type_t b) {
        return b == &static_cast<mock_rot_gpu *>(d->context)->buft;
    }
    static const char * be_name(ggml_backend_t) { return "MockRotGPU0"; }
    static void be_free(ggml_backend_t) {}
    static enum ggml_status be_graph_compute(ggml_backend_t b, ggml_cgraph * g) {
        return ggml_backend_graph_compute(static_cast<mock_rot_gpu *>(b->context)->cpu, g);
    }

    explicit mock_rot_gpu(ggml_backend_t cpu_be) : cpu(cpu_be) {
        static const ggml_backend_reg_i reg_iface = {
            reg_name, reg_dev_count, reg_dev_get, reg_proc_addr,
        };
        static const ggml_backend_buffer_type_i buft_iface = {
            buft_name, buft_alloc, buft_alignment, nullptr, nullptr, buft_is_host,
        };
        static const ggml_backend_device_i dev_iface = {
            dev_name, dev_desc, dev_memory, dev_type, dev_props, dev_init,
            dev_buft, nullptr, nullptr, dev_supports_op, dev_supports_buft,
            nullptr, nullptr, nullptr, nullptr,
        };
        static const ggml_backend_i be_iface = {
            be_name, be_free, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, be_graph_compute,
            nullptr, nullptr, nullptr, nullptr,
        };
        reg.api_version = GGML_BACKEND_API_VERSION;
        reg.iface       = reg_iface;
        reg.context     = this;
        device.iface    = dev_iface;
        device.reg      = &reg;
        device.context  = this;
        buft.iface      = buft_iface;
        buft.device     = &device;
        buft.context    = this;
        backend.iface   = be_iface;
        backend.device  = &device;
        backend.context = this;
    }
};

void verify_hadamard_orthonormal(const ggml_tensor * t, int64_t expected_n) {
    require(t != nullptr, "rotation tensor must be non-null");
    require(t->type == GGML_TYPE_F32 && t->ne[0] == expected_n && t->ne[1] == expected_n,
            "unexpected rotation tensor shape/type");
    std::vector<float> h(size_t(expected_n * expected_n));
    ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(expected_n));
    require(std::fabs(h[0] - inv_sqrt_n) < 1e-5f, "H[0,0] != 1/sqrt(n)");
    // Spot-check H * H^T == I on a subset of rows/cols (symmetric orthonormal involution).
    const int64_t step = std::max<int64_t>(1, expected_n / 8);
    for (int64_t i = 0; i < expected_n; i += step) {
        for (int64_t j = 0; j < expected_n; j += step) {
            float dot = 0.0f;
            for (int64_t k = 0; k < expected_n; ++k) {
                dot += h[size_t(i * expected_n + k)] * h[size_t(j * expected_n + k)];
            }
            const float want = (i == j) ? 1.0f : 0.0f;
            require(std::fabs(dot - want) < 1e-4f, "Hadamard matrix is not orthonormal");
        }
    }
}

void test_device_side_attn_rot_hadamard() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "ggml_backend_cpu_init failed");
    mock_rot_gpu gpu(cpu);

    // 1) Discrete GPU quantized KV cache (head_k=128 -> nrot_k=128, head_v=128 -> nrot_v=64):
    //    k_rot/v_rot must reside in persistent non-host GPU buffers (no GGML_TENSOR_FLAG_INPUT),
    //    set_input_*_rot must be a safe no-op, and ggml_mul_mat runs in 1 GPU split with 0 H2D copy.
    {
        llama_model model{llama_model_default_params()};
        model.arch = LLM_ARCH_LLAMA;
        auto & hp = model.hparams;
        hp.n_layer = 2;
        hp.n_embd = 128;
        hp.n_ctx_train = 64;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = 128;
        hp.n_embd_head_v_full = 128;

        llama_kv_cache kv(
            model, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, /*v_trans*/ false, /*offload*/ true,
            /*unified*/ true, /*kv_size*/ 32, /*n_seq_max*/ 1, /*n_pad*/ 1,
            /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", /*n_grow*/ 0, &gpu.device);

        ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(p));

        ggml_tensor * k_rot = kv.build_input_k_rot(ctx.get());
        ggml_tensor * v_rot = kv.build_input_v_rot(ctx.get());
        require(k_rot != nullptr && v_rot != nullptr && k_rot != v_rot, "expected distinct k_rot(128) and v_rot(64)");
        require((k_rot->flags & GGML_TENSOR_FLAG_INPUT) == 0 && (v_rot->flags & GGML_TENSOR_FLAG_INPUT) == 0,
                "device-side rotation tensors must not be marked GGML_TENSOR_FLAG_INPUT");
        require(k_rot->buffer != nullptr && v_rot->buffer != nullptr, "rotation tensors must be pre-allocated");
        require(!ggml_backend_buffer_is_host(k_rot->buffer) && !ggml_backend_buffer_is_host(v_rot->buffer),
                "rotation tensors must reside in non-host GPU buffer");
        require(ggml_backend_buffer_get_type(k_rot->buffer) == &gpu.buft &&
                ggml_backend_buffer_get_type(v_rot->buffer) == &gpu.buft,
                "rotation tensors must use the layer device's buffer type");
        require(kv.get_k_rot(0) == k_rot && kv.get_k_rot(1) == k_rot, "get_k_rot mismatch");
        require(kv.get_v_rot(0) == v_rot && kv.get_v_rot(1) == v_rot, "get_v_rot mismatch");

        // Must not assert is_host_accessible on device-resident buffers.
        kv.set_input_k_rot(k_rot);
        kv.set_input_v_rot(v_rot);

        verify_hadamard_orthonormal(k_rot, 128);
        verify_hadamard_orthonormal(v_rot, 64);

        // Executing H*(H*x) on GPU must stay in 1 split (no CPU->GPU split for k_rot) and recover x.
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_buffer_type_t bufts[2] = { &gpu.buft, ggml_backend_cpu_buffer_type() };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 128, false, true);

        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, 2);
        ggml_set_input(x);
        ggml_tensor * y1 = ggml_mul_mat(ctx.get(), k_rot, x);
        ggml_tensor * y2 = ggml_mul_mat(ctx.get(), k_rot, y1);
        ggml_set_output(y2);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, y2);
        ggml_backend_sched_set_tensor_backend(sched, x, &gpu.backend);

        require(ggml_backend_sched_alloc_graph(sched, gf), "sched alloc for device k_rot failed");
        require(ggml_backend_sched_get_n_splits(sched) == 1,
                "device-side k_rot must execute in a single GPU split without H2D input copy");
        require(ggml_backend_sched_get_tensor_backend(sched, k_rot) == &gpu.backend,
                "device-side k_rot must remain resident on GPU backend");
        require(ggml_backend_sched_get_tensor_backend(sched, y1) == &gpu.backend &&
                ggml_backend_sched_get_tensor_backend(sched, y2) == &gpu.backend,
                "mul_mat with device-side k_rot must execute on GPU");

        std::vector<float> x_in(256);
        for (size_t i = 0; i < x_in.size(); ++i) { x_in[i] = det_val(int64_t(i) + 41); }
        ggml_backend_tensor_set(x, x_in.data(), 0, ggml_nbytes(x));
        require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "k_rot graph compute failed");

        std::vector<float> y2_out(256);
        ggml_backend_tensor_get(y2, y2_out.data(), 0, ggml_nbytes(y2));
        for (size_t i = 0; i < x_in.size(); ++i) {
            require(std::fabs(y2_out[i] - x_in[i]) < 1e-4f, "H*(H*x) did not recover x");
        }
        ggml_backend_sched_free(sched);
    }

    // 2) offload=false with head_k=64, head_v=64: shared persistent CPU tensor (k_rot == v_rot).
    {
        llama_model model{llama_model_default_params()};
        model.arch = LLM_ARCH_LLAMA;
        auto & hp = model.hparams;
        hp.n_layer = 1;
        hp.n_embd = 64;
        hp.n_ctx_train = 64;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = 64;
        hp.n_embd_head_v_full = 64;

        llama_kv_cache kv(
            model, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, /*kv_size*/ 32, /*n_seq_max*/ 1, /*n_pad*/ 1,
            /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", /*n_grow*/ 0);

        ggml_tensor * k_rot = kv.build_input_k_rot(nullptr);
        ggml_tensor * v_rot = kv.build_input_v_rot(nullptr);
        require(k_rot != nullptr && k_rot == v_rot, "equal-sized k_rot and v_rot should share one tensor");
        require((k_rot->flags & GGML_TENSOR_FLAG_INPUT) == 0, "persistent host rot must not have INPUT flag");
        require(k_rot->buffer != nullptr && ggml_backend_buffer_is_host(k_rot->buffer),
                "offload=false rot tensor must live in host buffer");
        verify_hadamard_orthonormal(k_rot, 64);
    }

    // 3) hparams.no_alloc=true with discrete GPU device: dummy buffer attached, no crash on set_input.
    {
        llama_model model{llama_model_default_params()};
        model.arch = LLM_ARCH_LLAMA;
        auto & hp = model.hparams;
        hp.no_alloc = true;
        hp.n_layer = 1;
        hp.n_embd = 128;
        hp.n_ctx_train = 64;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = 128;
        hp.n_embd_head_v_full = 128;

        llama_kv_cache kv(
            model, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, /*v_trans*/ false, /*offload*/ true,
            /*unified*/ true, /*kv_size*/ 32, /*n_seq_max*/ 1, /*n_pad*/ 1,
            /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", /*n_grow*/ 0, &gpu.device);

        ggml_tensor * k_rot = kv.build_input_k_rot(nullptr);
        ggml_tensor * v_rot = kv.build_input_v_rot(nullptr);
        require(k_rot != nullptr && v_rot != nullptr, "no_alloc must still create rot metadata tensors");
        require(k_rot->buffer != nullptr && ggml_backend_buffer_get_type(k_rot->buffer) == &gpu.buft,
                "no_alloc rot must carry dummy buffer of target device buft");
        kv.set_input_k_rot(k_rot);
        kv.set_input_v_rot(v_rot);
    }

    ggml_backend_free(cpu);
}

static void test_cpu_fa_sparse_prefix_vs_dense() {
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(cpu != nullptr, "CPU backend init failed");

    struct prefix_case {
        int64_t   hsk, hsv, nh, nr2, nr3, kv, nb, n_idx, prefix_max;
        int32_t   n_kv_max;
        bool      use_sinks;
        bool      broadcast_prefix;
        ggml_type type_kv;
    };

    const prefix_case cases[] = {
        { 128, 128, 2, 4, 1, 320, 12, 32,  96,  0, false, false, GGML_TYPE_F16  },
        { 128, 128, 2, 4, 1, 320,  1, 48, 160,  0, true,  false, GGML_TYPE_F16  },
        {  64,  64, 2, 4, 2, 256,  8, 24,  64,  0, true,  false, GGML_TYPE_F16  },
        {  64,  64, 2, 4, 2, 256,  8, 24,  64,  0, false, true,  GGML_TYPE_F16  },
        { 128, 128, 2, 2, 1, 256, 10, 32,  64, 48, true,  false, GGML_TYPE_Q8_0 },
        { 128, 128, 2, 4, 1, 256,  1, 32, 128,  0, false, false, GGML_TYPE_F32  },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto & c = cases[ci];
        const int64_t raw_kv     = c.kv - c.prefix_max;
        const int32_t prefix_off = (int32_t) raw_kv;
        const int64_t p_ne3      = c.broadcast_prefix ? 1 : c.nr3;

        std::mt19937 gen(0x7100u + (uint32_t) ci);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        auto make_vec = [&](int64_t n) {
            std::vector<float> v((size_t) n);
            for (auto & x : v) x = dist(gen);
            return v;
        };

        const std::vector<float> q_data = make_vec(c.hsk * c.nb * c.nh * c.nr2 * c.nr3);
        const std::vector<float> k_f32  = make_vec(c.hsk * c.kv * c.nh * c.nr3);
        const std::vector<float> v_f32  = make_vec(c.hsv * c.kv * c.nh * c.nr3);
        const std::vector<float> s_data = make_vec(c.nh * c.nr2);

        std::vector<int32_t>     idx_data((size_t) (c.n_idx * c.nb * c.nr3), -1);
        std::vector<int32_t>     pfx_data((size_t) (c.nb * p_ne3), 0);
        std::vector<ggml_fp16_t> dense_data((size_t) (c.kv * c.nb * c.nr3), ggml_fp32_to_fp16(-INFINITY));

        for (int64_t s = 0; s < p_ne3; ++s) {
            for (int64_t r = 0; r < c.nb; ++r) {
                int32_t vis = (c.nb == 1) ? (int32_t) (c.prefix_max - 3)
                            : (r == 0)    ? (int32_t) (c.prefix_max / 2)
                            : (r == 1)    ? 0
                            : (r == 2)    ? -4
                            : (r == 3)    ? (int32_t) (c.prefix_max + 5)
                            : (int32_t) ((r * 11 + s * 5 + 3) % (c.prefix_max + 1));
                pfx_data[(size_t) (s * c.nb + r)] = vis;
            }
        }

        const int64_t eff_cap = c.n_kv_max > 0 ? c.n_kv_max : (c.n_idx + c.prefix_max);
        std::vector<int32_t> perm((size_t) raw_kv);
        for (int64_t i = 0; i < raw_kv; ++i) perm[(size_t) i] = (int32_t) i;
        for (int64_t s = 0; s < c.nr3; ++s) {
            for (int64_t r = 0; r < c.nb; ++r) {
                int32_t *     row  = idx_data.data()   + (s * c.nb + r) * c.n_idx;
                ggml_fp16_t * drow = dense_data.data() + (s * c.nb + r) * c.kv;
                int64_t valid_seen = 0;
                if (!(c.nb >= 4 && r == 0)) {
                    const int64_t keep = std::min<int64_t>(raw_kv, 1 + ((r * 13 + s * 7 + 5) % c.n_idx));
                    for (int64_t k = 0; k < keep; ++k) {
                        std::uniform_int_distribution<int64_t> d(k, raw_kv - 1);
                        std::swap(perm[(size_t) k], perm[(size_t) d(gen)]);
                    }
                    for (int64_t j = 0; j < keep; ++j) {
                        const int32_t cell = perm[(size_t) j];
                        row[j] = cell;
                        if (valid_seen < eff_cap) {
                            drow[cell] = ggml_fp32_to_fp16(0.0f);
                            ++valid_seen;
                        }
                    }
                }
                const int64_t ps  = p_ne3 > 1 ? s : 0;
                const int32_t raw_vis = pfx_data[(size_t) (ps * c.nb + r)];
                const int64_t vis = std::max<int64_t>(0, std::min<int64_t>(raw_vis, c.prefix_max));
                for (int64_t j = 0; j < vis && valid_seen < eff_cap; ++j) {
                    drow[prefix_off + j] = ggml_fp32_to_fp16(0.0f);
                    ++valid_seen;
                }
            }
        }

        auto eval = [&](bool sparse_prefix) -> std::vector<float> {
            const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
            ggml_init_params params = { ctx_size, nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));

            ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.hsk, c.nb, c.nh * c.nr2, c.nr3);
            ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), c.type_kv,     c.hsk, c.kv, c.nh,         c.nr3);
            ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), c.type_kv,     c.hsv, c.kv, c.nh,         c.nr3);
            ggml_tensor * m = sparse_prefix
                ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, c.n_idx, c.nb, 1, c.nr3)
                : ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.kv,    c.nb, 1, c.nr3);
            ggml_tensor * s = c.use_sinks ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, c.nh * c.nr2) : nullptr;
            ggml_tensor * p = sparse_prefix ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, 1, c.nb, 1, p_ne3) : nullptr;

            ggml_tensor * out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, 1.0f / std::sqrt((float) c.hsk), 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(out, s);
            ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
            if (sparse_prefix) {
                ggml_flash_attn_ext_set_mask_mode(out, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
                ggml_flash_attn_ext_set_sparse_prefix(out, p, prefix_off, (int32_t) c.prefix_max);
                if (c.n_kv_max > 0) {
                    ggml_flash_attn_ext_set_n_kv_max(out, c.n_kv_max);
                }
            }

            ggml_cgraph * gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
            require(buf != nullptr, "alloc ctx tensors failed");

            ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
            if (c.type_kv == GGML_TYPE_F32) {
                ggml_backend_tensor_set(k, k_f32.data(), 0, ggml_nbytes(k));
                ggml_backend_tensor_set(v, v_f32.data(), 0, ggml_nbytes(v));
            } else {
                std::vector<uint8_t> k_q(ggml_nbytes(k));
                std::vector<uint8_t> v_q(ggml_nbytes(v));
                ggml_quantize_chunk(c.type_kv, k_f32.data(), k_q.data(), 0, c.kv * c.nh * c.nr3, c.hsk, nullptr);
                ggml_quantize_chunk(c.type_kv, v_f32.data(), v_q.data(), 0, c.kv * c.nh * c.nr3, c.hsv, nullptr);
                ggml_backend_tensor_set(k, k_q.data(), 0, k_q.size());
                ggml_backend_tensor_set(v, v_q.data(), 0, v_q.size());
            }
            if (sparse_prefix) {
                ggml_backend_tensor_set(m, idx_data.data(), 0, ggml_nbytes(m));
                ggml_backend_tensor_set(p, pfx_data.data(), 0, ggml_nbytes(p));
            } else {
                ggml_backend_tensor_set(m, dense_data.data(), 0, ggml_nbytes(m));
            }
            if (s != nullptr) {
                ggml_backend_tensor_set(s, s_data.data(), 0, ggml_nbytes(s));
            }

            require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "cpu prefix graph compute failed");
            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            return res;
        };

        const std::vector<float> ref = eval(false);
        const std::vector<float> got = eval(true);
        require(ref.size() == got.size(), "prefix size mismatch");
        double max_abs = 0.0;
        double mse_ab = 0.0;
        double mse_a0 = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            require(std::isfinite(got[i]), "non-finite sparse_prefix output");
            const double d = std::fabs((double) got[i] - (double) ref[i]);
            max_abs = std::max(max_abs, d);
            mse_ab += d * d;
            mse_a0 += (double) ref[i] * (double) ref[i];
        }
        const double tol = (c.type_kv == GGML_TYPE_F16) ? 2e-3 : 1e-4;
        const double nmse = mse_a0 > 0.0 ? (mse_ab / mse_a0) : mse_ab;
        require(max_abs < tol && nmse < 1e-4,
                "CPU SPARSE_IDX + sparse_prefix diverged from dense F16 FA reference: ci=" +
                std::to_string(ci) + " max_abs=" + std::to_string(max_abs) + " nmse=" + std::to_string(nmse));
    }

    ggml_backend_free(cpu);
}

static void test_gpu_fa_sparse_and_wide() {
    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (name && (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "ROCm", 4) == 0)) {
            gpu_dev = dev;
            break;
        }
    }
    if (gpu_dev == nullptr) {
        return; // No CUDA/ROCm GPU available on this host
    }

    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    require(gpu != nullptr, "GPU backend init failed");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "CPU backend init failed");
    ggml_backend_cpu_set_n_threads(cpu, std::max(1u, std::min(8u, std::thread::hardware_concurrency())));

    enum class mode_kind { dense, sparse_idx, sparse_dense_mask };
    struct gpu_fa_case {
        const char * name;
        int64_t      hsk, hsv, nh, gqa, kv, nb, n_idx;
        bool         v_is_k_view;
        mode_kind    mode;
    };

    const gpu_fa_case cases[] = {
        // 128/128: RDNA4 gqa>=4 sparse MMA + DKQ=128 Q_in_reg=false configs
        { "128_gqa4_sp_n1",       128, 128, 4,   4, 256,  1, 128, false, mode_kind::sparse_idx },
        { "128_gqa4_sp_n16",      128, 128, 4,   4, 256, 16, 128, false, mode_kind::sparse_idx },
        { "128_gqa8_dense_n32",   128, 128, 4,   8, 256, 32,   0, false, mode_kind::dense },
        // 256/256: CUDA ncols=8 nbatch_fa=32 occupancy fix + RDNA4 gqa>=4 sparse MMA
        { "256_gqa8_dense_n1",    256, 256, 2,   8, 512,  1,   0, false, mode_kind::dense },
        { "256_gqa8_dense_n4",    256, 256, 2,   8, 512,  4,   0, false, mode_kind::dense },
        { "256_gqa8_sp_n1",       256, 256, 2,   8, 512,  1, 128, false, mode_kind::sparse_idx },
        { "256_gqa8_sp_n32",      256, 256, 2,   8, 512, 32, 128, false, mode_kind::sparse_idx },
        { "256_gqa4_sp_n1",       256, 256, 2,   4, 256,  1, 128, false, mode_kind::sparse_idx },
        { "256_gqa4_sp_n16",      256, 256, 2,   4, 256, 16, 128, false, mode_kind::sparse_idx },
        // 512/512: 2-stage V_is_K_view, ncols1=16 SMEM fallback, wide sparse ncols2=32,
        // and SPARSE_IDX (50176 B) -> sparse_dense_mask (50256 B) dynamic SMEM limit raise
        { "512_gqa64_dense_vk_n2", 512, 512, 1,  64, 256,  2,   0, true,  mode_kind::dense },
        { "512_gqa64_dense_vk_n4", 512, 512, 1,  64, 256,  4,   0, true,  mode_kind::dense },
        { "512_gqa4_dense_vk_n16", 512, 512, 1,   4, 256, 16,   0, true,  mode_kind::dense },
        { "512_gqa4_sp_vk_n4",     512, 512, 1,   4, 256,  4, 128, true,  mode_kind::sparse_idx },
        { "512_gqa64_sp_vk_n1",    512, 512, 1,  64, 256,  1, 128, true,  mode_kind::sparse_idx },
        { "512_gqa64_sp_vk_n16",   512, 512, 1,  64, 512, 16, 256, true,  mode_kind::sparse_idx },
        { "512_gqa64_sp_sep_n16",  512, 512, 1,  64, 256, 16, 128, false, mode_kind::sparse_idx },
        { "512_gqa64_sdm_sep_n16", 512, 512, 1,  64, 256, 16, 128, false, mode_kind::sparse_dense_mask },
        { "512_gqa128_sp_vk_n8",   512, 512, 1, 128, 256,  8, 128, true,  mode_kind::sparse_idx },
        // 576/512: 2-stage V_is_K_view dense + wide sparse MLA ncols2=32
        { "576_gqa64_dense_vk_n2", 576, 512, 1,  64, 256,  2,   0, true,  mode_kind::dense },
        { "576_gqa64_sp_vk_n1",    576, 512, 1,  64, 256,  1, 128, true,  mode_kind::sparse_idx },
        { "576_gqa64_sp_vk_n16",   576, 512, 1,  64, 512, 16, 256, true,  mode_kind::sparse_idx },
        { "576_gqa128_sp_vk_n8",   576, 512, 1, 128, 256,  8, 128, true,  mode_kind::sparse_idx },
        // 32 output tiles x 8 KV tiles exercises next-iteration mask and K prefetch even on 170 SMs.
        { "576_gqa64_sdm_vk_n16",  576, 512, 1,  64, 512, 16, 256, true,  mode_kind::sparse_dense_mask },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto & c = cases[ci];
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.hsk));

        std::vector<float> q_data(size_t(c.hsk * c.nb * c.nh * c.gqa));
        std::vector<ggml_fp16_t> k_data(size_t(c.hsk * c.kv * c.nh));
        std::vector<ggml_fp16_t> v_data(size_t(c.hsv * c.kv * c.nh));
        for (size_t i = 0; i < q_data.size(); ++i) { q_data[i] = det_val(int64_t(i) + int64_t(ci) * 131 + 17); }
        for (size_t i = 0; i < k_data.size(); ++i) { k_data[i] = ggml_fp32_to_fp16(det_val(int64_t(i) + int64_t(ci) * 257 + 1031)); }
        for (size_t i = 0; i < v_data.size(); ++i) { v_data[i] = ggml_fp32_to_fp16(det_val(int64_t(i) + int64_t(ci) * 389 + 2053)); }

        std::vector<int32_t> idx_data;
        std::vector<ggml_fp16_t> mask_data(size_t(c.kv * c.nb), ggml_fp32_to_fp16(-INFINITY));
        if (c.mode == mode_kind::dense) {
            for (int64_t r = 0; r < c.nb; ++r) {
                const int64_t valid = std::min<int64_t>(c.kv, c.kv - c.nb + r + 1);
                for (int64_t j = 0; j < valid; ++j) {
                    mask_data[size_t(r * c.kv + j)] = ggml_fp32_to_fp16(0.0f);
                }
            }
        } else {
            idx_data.assign(size_t(c.n_idx * c.nb), -1);
            std::mt19937 gen(0x9A10u + uint32_t(ci));
            std::vector<int32_t> perm(size_t(c.kv));
            for (int64_t i = 0; i < c.kv; ++i) { perm[size_t(i)] = int32_t(i); }
            for (int64_t r = 0; r < c.nb; ++r) {
                const int64_t keep = std::min<int64_t>(c.kv, c.n_idx - (r % 5));
                for (int64_t k = 0; k < keep; ++k) {
                    std::uniform_int_distribution<int64_t> d(k, c.kv - 1);
                    std::swap(perm[size_t(k)], perm[size_t(d(gen))]);
                }
                for (int64_t j = 0; j < keep; ++j) {
                    const int32_t cell = perm[size_t(j)];
                    idx_data[size_t(r * c.n_idx + j)] = cell;
                    mask_data[size_t(r * c.kv + cell)] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        auto run_on = [&](ggml_backend_t be, bool check_support) -> std::vector<float> {
            const size_t ctx_size = 32 * ggml_tensor_overhead() + ggml_graph_overhead();
            ggml_init_params params = { ctx_size, nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));

            ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.hsk, c.nb, c.nh * c.gqa, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.hsk, c.kv, c.nh, 1);
            ggml_tensor * v = c.v_is_k_view
                ? ggml_view_4d(ctx.get(), k, c.hsv, c.kv, c.nh, 1, k->nb[1], k->nb[2], k->nb[3], 0)
                : ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.hsv, c.kv, c.nh, 1);
            ggml_tensor * m = (c.mode == mode_kind::sparse_idx)
                ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, c.n_idx, c.nb, 1, 1)
                : ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.kv,    c.nb, 1, 1);

            ggml_tensor * out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
            if (c.mode == mode_kind::sparse_idx) {
                ggml_flash_attn_ext_set_mask_mode(out, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
                ggml_flash_attn_ext_set_n_kv_max(out, int32_t(c.n_idx));
            } else if (c.mode == mode_kind::sparse_dense_mask) {
                ggml_flash_attn_ext_set_n_kv_max(out, int32_t(c.n_idx));
            }

            if (check_support && !ggml_backend_dev_supports_op(gpu_dev, out)) {
                return {};
            }

            ggml_cgraph * gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
            require(buf != nullptr, std::string("alloc failed for ") + c.name);

            ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
            ggml_backend_tensor_set(k, k_data.data(), 0, ggml_nbytes(k));
            if (!c.v_is_k_view) {
                ggml_backend_tensor_set(v, v_data.data(), 0, ggml_nbytes(v));
            }
            if (c.mode == mode_kind::sparse_idx) {
                ggml_backend_tensor_set(m, idx_data.data(), 0, ggml_nbytes(m));
            } else {
                ggml_backend_tensor_set(m, mask_data.data(), 0, ggml_nbytes(m));
            }

            require(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS,
                    std::string("graph compute failed for ") + c.name);
            std::vector<float> res(size_t(ggml_nelements(out)));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            return res;
        };

        const auto got = run_on(gpu, true);
        if (got.empty()) {
            continue;
        }
        const auto ref = run_on(cpu, false);
        require(got.size() == ref.size(), std::string("GPU output size mismatch for ") + c.name);

        double max_abs = 0.0;
        double mse_ab  = 0.0;
        double mse_a0  = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            require(std::isfinite(got[i]), std::string("non-finite GPU output for ") + c.name);
            const double d = std::fabs(double(got[i]) - double(ref[i]));
            max_abs = std::max(max_abs, d);
            mse_ab += d * d;
            mse_a0 += double(ref[i]) * double(ref[i]);
        }
        const double nmse = mse_a0 > 0.0 ? (mse_ab / mse_a0) : mse_ab;
        require(max_abs < 5e-3 && nmse < 1e-4,
                std::string("GPU FA mismatch for ") + c.name +
                ": max_abs=" + std::to_string(max_abs) + " nmse=" + std::to_string(nmse));
    }

    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
}

} // namespace

int main() {
    test_cpu_fa_sparse_idx_vs_dense();
    test_cpu_fa_sparse_prefix_vs_dense();
    test_top_k_idx_vs_top_k_mask();
    test_spilled_kv_pack_i32_vs_f16();
    test_kv_cache_sparse_idx();
    test_device_side_attn_rot_hadamard();
    test_gpu_fa_sparse_and_wide();
    std::printf("test-fa-sparse-idx: PASS\n");
    return 0;
}
