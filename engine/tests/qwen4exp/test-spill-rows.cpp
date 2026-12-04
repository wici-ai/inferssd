// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "llama-attn-spill.h"

#include <cmath>
#include <cstdio>
#include <vector>

// A hole in the cache and an incomplete final pool must preserve row order, both heads,
// asymmetric K/V head widths, and exact mask values while skipping both -inf and NaN entries
// to match sparse Flash Attention backends. Every unused output position is masked even on reuse.
static bool check_rows(int dim_k, int dim_v) {
    constexpr int heads = 2, cells = 513, max_visible = 4;
    ggml_context * ctx = ggml_init({2*1024*1024, nullptr, false});
    ggml_context * storage = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
    auto * k = ggml_new_tensor_3d(storage, GGML_TYPE_F16, dim_k, heads, cells);
    auto * v = ggml_new_tensor_3d(storage, GGML_TYPE_F16, dim_v, heads, cells);
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(storage, ggml_backend_cpu_buffer_type());
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cells);
    auto * source_mask = static_cast<ggml_fp16_t *>(mask->data);
    for (int i = 0; i < cells*dim_k*heads; ++i) {
        static_cast<ggml_fp16_t *>(k->data)[i] = ggml_fp32_to_fp16(float(10 + i));
    }
    for (int i = 0; i < cells*dim_v*heads; ++i) {
        static_cast<ggml_fp16_t *>(v->data)[i] = ggml_fp32_to_fp16(float(-10 - i));
    }
    bool ok = !llm_build_spilled_kv_rows(ctx, max_visible, k, v, mask); // resident
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    ok &= !llm_build_spilled_kv_rows(ctx, 0, k, v, mask);              // dense attention
    ok &= !llm_build_spilled_kv_rows(ctx, cells, k, v, mask);          // no transfer savings
    auto * multi_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cells, 2);
    ok &= !llm_build_spilled_kv_rows(ctx, max_visible, k, v, multi_mask);
    auto * packed = llm_build_spilled_kv_rows(ctx, max_visible, k, v, mask);
    GGML_ASSERT(packed);
    const int64_t capacity = k->ne[2];
    ok &= capacity >= ggml_flash_attn_sparse_min_kv(max_visible) && capacity < cells &&
          capacity % GGML_FLASH_ATTN_KQ_STRIDE == 0;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, packed);
    const auto hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    const auto nan_h  = ggml_fp32_to_fp16(std::numeric_limits<float>::quiet_NaN());
    for (const std::vector<int> & visible : std::vector<std::vector<int>>{{0, 3, 4, cells - 1}, {4, cells - 1}, {}}) {
        std::fill_n(source_mask, cells, hidden);
        source_mask[1] = nan_h;
        source_mask[6] = nan_h;
        for (int i : visible) {
            source_mask[i] = ggml_fp32_to_fp16(-0.25f*i);
        }
        if (ggml_graph_compute_with_ctx(ctx, graph, 2) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        for (int64_t i = 0; i < capacity; ++i) {
            const bool live = size_t(i) < visible.size();
            ok &= static_cast<ggml_fp16_t *>(mask->data)[i] == (live ? source_mask[visible[i]] : hidden);
            for (int j = 0; j < dim_k*heads; ++j) {
                const float key = live ? float(10 + visible[i]*dim_k*heads + j) : 0.0f;
                ok &= static_cast<ggml_fp16_t *>(k->data)[i*dim_k*heads + j] == ggml_fp32_to_fp16(key);
            }
            for (int j = 0; j < dim_v*heads; ++j) {
                const float val = live ? float(-10 - (visible[i]*dim_v*heads + j)) : 0.0f;
                ok &= static_cast<ggml_fp16_t *>(v->data)[i*dim_v*heads + j] == ggml_fp32_to_fp16(val);
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(storage);
    ggml_free(ctx);
    return ok;
}

// Packing spilled sparse K/V/mask before permute + ggml_flash_attn_ext must produce
// bitwise identical output to unpacked ggml_flash_attn_ext under identical reduction order.
static bool check_flash_attn_parity() {
    constexpr int dim = 16, n_head = 4, n_head_kv = 2, cells = 512, n_kv_max = 16;
    ggml_context * ctx = ggml_init({16*1024*1024, nullptr, false});
    ggml_context * storage = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
    auto * k = ggml_new_tensor_3d(storage, GGML_TYPE_F16, dim, n_head_kv, cells);
    auto * v = ggml_new_tensor_3d(storage, GGML_TYPE_F16, dim, n_head_kv, cells);
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(storage, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);

    auto * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, n_head, 1);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 1, 1, 1);

    for (int i = 0; i < dim*n_head; ++i) {
        static_cast<float *>(q->data)[i] = 0.05f*float((i % 7) - 3);
    }
    for (int i = 0; i < cells*dim*n_head_kv; ++i) {
        static_cast<ggml_fp16_t *>(k->data)[i] = ggml_fp32_to_fp16(0.03f*float((i % 11) - 5));
        static_cast<ggml_fp16_t *>(v->data)[i] = ggml_fp32_to_fp16(0.04f*float((i % 13) - 6));
    }
    const auto hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    auto * mdata = static_cast<ggml_fp16_t *>(mask->data);
    std::fill_n(mdata, cells, hidden);
    for (int idx : { 0, 7, 33, 64, 129, 255, 256, 399, 511 }) {
        mdata[idx] = ggml_fp32_to_fp16(0.0f);
    }

    const float scale = 1.0f / std::sqrt(float(dim));
    auto * q_perm = ggml_permute(ctx, q, 0, 2, 1, 3);
    auto * fa_ref = ggml_flash_attn_ext(ctx, q_perm,
            ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(fa_ref, n_kv_max);
    ggml_flash_attn_ext_set_prec(fa_ref, GGML_PREC_F32);

    ggml_tensor * kp = k, * vp = v, * mp = mask;
    auto * packed = llm_build_spilled_kv_rows(ctx, n_kv_max, kp, vp, mp);
    bool ok = packed != nullptr;
    if (ok) {
        auto * fa_pack = ggml_flash_attn_ext(ctx, q_perm,
                ggml_permute(ctx, kp, 0, 2, 1, 3), ggml_permute(ctx, vp, 0, 2, 1, 3), mp, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(fa_pack, n_kv_max);
        ggml_flash_attn_ext_set_prec(fa_pack, GGML_PREC_F32);

        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, fa_ref);
        ggml_build_forward_expand(graph, fa_pack);
        ok = ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS;
        if (ok) {
            const auto * ref  = static_cast<const float *>(fa_ref->data);
            const auto * pack = static_cast<const float *>(fa_pack->data);
            for (int64_t i = 0; i < ggml_nelements(fa_ref); ++i) {
                if (ref[i] != pack[i]) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok && ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS) {
            const auto * ref  = static_cast<const float *>(fa_ref->data);
            const auto * pack = static_cast<const float *>(fa_pack->data);
            for (int64_t i = 0; i < ggml_nelements(fa_ref); ++i) {
                if (!(std::fabs(ref[i] - pack[i]) <= 1e-3f)) {
                    ok = false;
                    break;
                }
            }
        } else {
            ok = false;
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(storage);
    ggml_free(ctx);
    return ok;
}

int main() {
    if (!check_rows(3, 3) || !check_rows(4, 2)) {
        std::fprintf(stderr, "Qwen4 compact K/V or mask differs from the selected source rows\n");
        return 1;
    }
    if (!check_flash_attn_parity()) {
        std::fprintf(stderr, "Packed sparse Flash Attention output differs from unpacked reference\n");
        return 1;
    }
    return 0;
}
