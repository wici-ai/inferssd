// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-attn-sparse.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

// Pack the visible rows in physical cell order, retaining their original mask values.
// Lay out K, V and mask consecutively so each view can be staged independently.
static inline void llm_pack_spilled_kv(ggml_tensor * dst, int, int, void *) {
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * v = dst->src[1];
    const ggml_tensor * sel = dst->src[2];
    const int64_t k_width = k->ne[0]*k->ne[1];
    const int64_t v_width = v->ne[0]*v->ne[1];
    const int64_t capacity = dst->ne[0]/(k_width + v_width + 1);
    auto * keys = static_cast<ggml_fp16_t *>(dst->data);
    auto * values = keys + capacity*k_width;
    auto * compact_mask = values + capacity*v_width;
    const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    // Match sparse Flash Attention visibility (> -FLT_MAX / 2, skipping both -inf and NaN).
    constexpr float neg_limit = -std::numeric_limits<float>::max() * 0.5f;

    int64_t count = 0;
    if (sel->type == GGML_TYPE_I32) {
        const auto * idxs = static_cast<const int32_t *>(sel->data);
        const int64_t n_idx = sel->ne[0];
        std::vector<int32_t> valid;
        valid.reserve(std::min<int64_t>(n_idx, capacity));
        for (int64_t j = 0; j < n_idx; ++j) {
            const int32_t idx = idxs[j];
            if (idx >= 0 && idx < k->ne[2]) {
                valid.push_back(idx);
            }
        }
        std::sort(valid.begin(), valid.end());
        GGML_ASSERT((int64_t) valid.size() <= capacity);
        const auto keep = ggml_fp32_to_fp16(0.0f);
        for (const int32_t idx : valid) {
            std::memcpy(keys + count*k_width, static_cast<const char *>(k->data) + idx*k->nb[2], size_t(k_width)*sizeof(*keys));
            std::memcpy(values + count*v_width, static_cast<const char *>(v->data) + idx*v->nb[2], size_t(v_width)*sizeof(*values));
            compact_mask[count++] = keep;
        }
    } else {
        const auto * mask = static_cast<const ggml_fp16_t *>(sel->data);
        for (int64_t i = 0; i < k->ne[2]; ++i) {
            if (!(ggml_fp16_to_fp32(mask[i]) > neg_limit)) {
                continue;
            }
            GGML_ASSERT(count < capacity);
            std::memcpy(keys + count*k_width, static_cast<const char *>(k->data) + i*k->nb[2], size_t(k_width)*sizeof(*keys));
            std::memcpy(values + count*v_width, static_cast<const char *>(v->data) + i*v->nb[2], size_t(v_width)*sizeof(*values));
            compact_mask[count++] = mask[i];
        }
    }
    std::fill(keys + count*k_width, values, 0);
    std::fill(values + count*v_width, compact_mask, 0);
    std::fill(compact_mask + count, compact_mask + capacity, masked);
}

// Single-query sparse Flash Attention. Leave incompatible layouts and resident caches
// untouched. Padding preserves sparse dispatch and its floating-point reduction order.
static inline ggml_tensor * llm_build_spilled_kv_rows(ggml_context * ctx0, int32_t n_kv_max,
        ggml_tensor * & k, ggml_tensor * & v, ggml_tensor * & sel) {
    GGML_ASSERT(&k != &v && &k != &sel && &v != &sel);
    const int64_t capacity = GGML_PAD(ggml_flash_attn_sparse_min_kv(n_kv_max), GGML_FLASH_ATTN_KQ_STRIDE);
    const bool sel_ok = sel && ggml_is_vector(sel) && ggml_is_contiguous(sel) &&
        ((sel->type == GGML_TYPE_F16 && sel->ne[0] == k->ne[2]) ||
         (sel->type == GGML_TYPE_I32 && sel->ne[0] >= 1));
    if (n_kv_max <= 0 || capacity >= k->ne[2] || k->ne[2] != v->ne[2] || k->ne[3] != 1 || v->ne[3] != 1 ||
            !sel_ok ||
            k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
            !ggml_is_contiguous(k) || !ggml_is_contiguous(v) ||
            !ggml_backend_tensor_is_ssd_kv(k) || !ggml_backend_tensor_is_ssd_kv(v)) {
        return nullptr;
    }
    const int64_t k_width = k->ne[0]*k->ne[1];
    const int64_t v_width = v->ne[0]*v->ne[1];
    ggml_tensor * inputs[] = { k, v, sel };
    auto * packed = ggml_custom_4d(ctx0, GGML_TYPE_F16, (k_width + v_width + 1)*capacity, 1, 1, 1,
            inputs, 3, llm_pack_spilled_kv, 1, nullptr);
    ggml_set_name(packed, "spilled_kv_rows");
    const size_t k_nb1 = size_t(k->ne[0])*sizeof(ggml_fp16_t);
    const size_t k_nb2 = size_t(k_width)*sizeof(ggml_fp16_t);
    const size_t v_nb1 = size_t(v->ne[0])*sizeof(ggml_fp16_t);
    const size_t v_nb2 = size_t(v_width)*sizeof(ggml_fp16_t);
    const size_t k_bytes = size_t(capacity)*k_nb2;
    const size_t v_bytes = size_t(capacity)*v_nb2;
    k = ggml_view_3d(ctx0, packed, k->ne[0], k->ne[1], capacity, k_nb1, k_nb2, 0);
    v = ggml_view_3d(ctx0, packed, v->ne[0], v->ne[1], capacity, v_nb1, v_nb2, k_bytes);
    sel = ggml_view_1d(ctx0, packed, capacity, k_bytes + v_bytes);
    return packed;
}
