// SPDX-License-Identifier: Apache-2.0
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "llama-attn-spill.h"

#include <cstdio>
#include <vector>

// A hole in the cache and an incomplete final pool must preserve row order, both heads,
// and the exact mask value. Every unused output position is masked even on graph reuse.
static bool check_rows() {
    constexpr int dim = 3, heads = 2, cells = 513, max_visible = 4;
    ggml_context * ctx = ggml_init({1024*1024, nullptr, false});
    ggml_context * storage = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
    auto * k = ggml_new_tensor_3d(storage, GGML_TYPE_F16, dim, heads, cells);
    auto * v = ggml_dup_tensor(storage, k);
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(storage, ggml_backend_cpu_buffer_type());
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cells);
    auto * source_mask = static_cast<ggml_fp16_t *>(mask->data);
    for (int i = 0; i < cells*dim*heads; ++i) {
        static_cast<ggml_fp16_t *>(k->data)[i] = ggml_fp32_to_fp16(float(10 + i));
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
    for (const std::vector<int> & visible : std::vector<std::vector<int>>{{0, 3, 4, cells - 1}, {4, cells - 1}, {}}) {
        std::fill_n(source_mask, cells, hidden);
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
            for (int j = 0; j < dim*heads; ++j) {
                const float key = live ? float(10 + visible[i]*dim*heads + j) : 0.0f;
                ok &= static_cast<ggml_fp16_t *>(k->data)[i*dim*heads + j] == ggml_fp32_to_fp16(key);
                ok &= static_cast<ggml_fp16_t *>(v->data)[i*dim*heads + j] == ggml_fp32_to_fp16(live ? -key : 0.0f);
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(storage);
    ggml_free(ctx);
    return ok;
}

int main() {
    if (!check_rows()) {
        std::fprintf(stderr, "Qwen4 compact K/V or mask differs from the selected source rows\n");
        return 1;
    }
    return 0;
}
