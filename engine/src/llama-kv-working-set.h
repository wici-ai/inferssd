#pragma once

#include "ggml-cpp.h"
#include "ggml-kv-gather.h"
#include "llama-kv-clock.h"

#include <limits>

// One mirror per spilled layer. The CPU operator consumes the native selector
// after the cache writes. Its F16 mask is the scheduler dependency between
// updating the device rows and the existing compact FlashAttention operation.
struct llama_kv_working_set {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_backend_t backend;
    ggml_kv_gather_fn gather;
    ggml_tensor * hot_k;
    ggml_tensor * hot_v;
    ggml_tensor * out_k;
    ggml_tensor * out_v;
    ggml_tensor * indices;
    llama_kv_clock clock;
    std::vector<int32_t> rows;
    std::vector<int32_t> plan;
    uint64_t hits = 0, misses = 0;

    llama_kv_working_set(ggml_backend_t be, ggml_kv_gather_fn fn, const ggml_tensor * k,
                         int64_t capacity, int64_t packed) :
            ctx(ggml_init({5*ggml_tensor_overhead(), nullptr, true})),
            backend(be), gather(fn), clock(capacity), plan(2*packed) {
        rows.reserve(packed);
        auto make = [&](int64_t n) {
            return ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, k->ne[0], k->ne[1], n);
        };
        hot_k = make(capacity);
        hot_v = make(capacity);
        out_k = make(packed);
        out_v = make(packed);
        indices = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, packed, 2);
    }

    static void pack(ggml_tensor * dst, int ith, int, void * userdata) {
        GGML_ASSERT(ith == 0);
        auto & ws = *static_cast<llama_kv_working_set *>(userdata);
        const auto * k = dst->src[0];
        const auto * v = dst->src[1];
        const auto * sel = dst->src[2];
        const auto * idx = static_cast<const int32_t *>(sel->data);
        const int64_t padded = ws.out_k->ne[2];
        auto * mask = static_cast<ggml_fp16_t *>(dst->data);
        ws.rows.clear();
        for (int64_t i = 0; i < sel->ne[0]; ++i) {
            if (idx[i] >= 0 && idx[i] < k->ne[2]) {
                ws.rows.push_back(idx[i]);
            }
        }
        // Match llm_pack_spilled_kv exactly, including duplicate indices, holes and padding.
        std::sort(ws.rows.begin(), ws.rows.end());
        const size_t count = ws.rows.size();
        const size_t misses = ws.clock.plan(ws.rows.data(), count, ws.plan.data(), ws.plan.data() + padded);
        ws.hits += count - misses;
        ws.misses += misses;
        // Duplicate occurrences must not race a fill by a different CUDA block.
        for (size_t i = 1; i < count; ++i) {
            if (ws.rows[i] == ws.rows[i - 1]) {
                ws.plan[i] = ws.plan[i - 1];
            }
        }
        GGML_ASSERT(ws.gather(ws.backend, k, v, ws.hot_k, ws.hot_v, ws.out_k, ws.out_v,
                              ws.indices, ws.plan.data(), int32_t(count)));
        std::fill_n(mask, count, ggml_fp32_to_fp16(0.0f));
        std::fill(mask + count, mask + padded, ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
    }
};
