// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-attn-sparse.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <limits>

// Pack the visible rows in physical cell order, retaining their original mask values.
// Lay out K, V and mask consecutively so each view can be staged independently.
static inline void llm_pack_spilled_kv(ggml_tensor * dst, int, int, void *) {
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * v = dst->src[1];
    const auto * mask = static_cast<const ggml_fp16_t *>(dst->src[2]->data);
    const int64_t width = k->ne[0]*k->ne[1];
    const int64_t capacity = dst->ne[0]/(2*width + 1);
    auto * keys = static_cast<ggml_fp16_t *>(dst->data);
    auto * values = keys + capacity*width;
    auto * compact_mask = values + capacity*width;
    const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());

    int64_t count = 0;
    for (int64_t i = 0; i < k->ne[2]; ++i) {
        if (mask[i] == masked) {
            continue;
        }
        GGML_ASSERT(count < capacity);
        std::memcpy(keys + count*width, static_cast<const char *>(k->data) + i*k->nb[2], width*sizeof(*keys));
        std::memcpy(values + count*width, static_cast<const char *>(v->data) + i*v->nb[2], width*sizeof(*values));
        compact_mask[count++] = mask[i];
    }
    std::fill(keys + count*width, values, 0);
    std::fill(values + count*width, compact_mask, 0);
    std::fill(compact_mask + count, compact_mask + capacity, masked);
}

// Single-query sparse Flash Attention. Leave incompatible layouts and resident caches
// untouched. Padding preserves sparse dispatch and its floating-point reduction order.
static inline ggml_tensor * llm_build_spilled_kv_rows(ggml_context * ctx0, int32_t n_kv_max,
        ggml_tensor * & k, ggml_tensor * & v, ggml_tensor * & sel) {
    const int64_t capacity = GGML_PAD(ggml_flash_attn_sparse_min_kv(n_kv_max), GGML_FLASH_ATTN_KQ_STRIDE);
    if (n_kv_max <= 0 || capacity >= k->ne[2] || k->ne[3] != 1 || !ggml_are_same_shape(k, v) ||
            !sel || !ggml_is_vector(sel) || sel->ne[0] != k->ne[2] ||
            k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || sel->type != GGML_TYPE_F16 ||
            !ggml_is_contiguous(k) || !ggml_is_contiguous(v) || !ggml_is_contiguous(sel) ||
            !ggml_backend_tensor_is_ssd_kv(k) || !ggml_backend_tensor_is_ssd_kv(v)) {
        return nullptr;
    }
    const int64_t width = k->ne[0]*k->ne[1];
    ggml_tensor * inputs[] = { k, v, sel };
    auto * packed = ggml_custom_4d(ctx0, GGML_TYPE_F16, (2*width + 1)*capacity, 1, 1, 1,
            inputs, 3, llm_pack_spilled_kv, 1, nullptr);
    ggml_set_name(packed, "spilled_kv_rows");
    const size_t bytes = capacity*width*sizeof(ggml_fp16_t);
    k = ggml_view_3d(ctx0, packed, k->ne[0], k->ne[1], capacity, k->nb[1], k->nb[2], 0);
    v = ggml_view_3d(ctx0, packed, v->ne[0], v->ne[1], capacity, v->nb[1], v->nb[2], bytes);
    sel = ggml_view_1d(ctx0, packed, capacity, 2*bytes);
    return packed;
}
