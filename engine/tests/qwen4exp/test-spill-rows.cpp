// SPDX-License-Identifier: Apache-2.0
#include "ggml-cpu.h"
#include "qwen4exp-spill.h"

#include <cstdio>
#include <vector>

// A hole in the cache and an incomplete final pool must preserve row order, both heads,
// and the exact mask value. Every unused output position is masked even on graph reuse.
static bool check_rows() {
    constexpr int dim = 3, heads = 2, cells = 11, capacity = 4;
    ggml_context * ctx = ggml_init({1024*1024, nullptr, false});
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, heads, cells);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cells);
    auto * source_mask = static_cast<ggml_fp16_t *>(mask->data);
    for (int i = 0; i < cells*dim*heads; ++i) {
        static_cast<ggml_fp16_t *>(k->data)[i] = ggml_fp32_to_fp16(float(10 + i));
        static_cast<ggml_fp16_t *>(v->data)[i] = ggml_fp32_to_fp16(float(-10 - i));
    }
    auto * packed = qwen4_build_spilled_kv_rows(ctx, capacity, k, v, mask);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, packed);
    const auto hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    bool ok = true;
    for (const std::vector<int> & visible : std::vector<std::vector<int>>{{0, 3, 4, 10}, {4, 10}, {}}) {
        std::fill_n(source_mask, cells, hidden);
        for (int i : visible) {
            source_mask[i] = ggml_fp32_to_fp16(-0.25f*i);
        }
        if (ggml_graph_compute_with_ctx(ctx, graph, 2) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        for (size_t i = 0; i < capacity; ++i) {
            const bool live = i < visible.size();
            ok &= static_cast<ggml_fp16_t *>(mask->data)[i] == (live ? source_mask[visible[i]] : hidden);
            for (int j = 0; j < dim*heads; ++j) {
                const float key = live ? float(10 + visible[i]*dim*heads + j) : 0.0f;
                ok &= static_cast<ggml_fp16_t *>(k->data)[i*dim*heads + j] == ggml_fp32_to_fp16(key);
                ok &= static_cast<ggml_fp16_t *>(v->data)[i*dim*heads + j] == ggml_fp32_to_fp16(live ? -key : 0.0f);
            }
        }
    }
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
