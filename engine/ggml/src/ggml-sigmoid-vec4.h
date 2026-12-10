// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal hint and diagnostic ABI; no change to public ops or tensor layout.
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
#include <cstring>
#include <limits>

enum class ggml_sigmoid_hint : int32_t { none = 0, qwen4_scatter_vec4 = 1 };

inline void ggml_set_sigmoid_hint(ggml_tensor * node, ggml_sigmoid_hint hint) {
    GGML_ASSERT(node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID);
    // Slot zero remains the unary operation code. Sigmoid uses no other parameters.
    const int32_t value = static_cast<int32_t>(hint);
    std::memcpy(&node->op_params[1], &value, sizeof(value));
}

inline bool ggml_sigmoid_vec4_marked(const ggml_tensor * node) {
    if (!node || node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    int32_t value;
    std::memcpy(&value, &node->op_params[1], sizeof(value));
    return value == static_cast<int32_t>(ggml_sigmoid_hint::qwen4_scatter_vec4);
}

enum class ggml_sigmoid_vec4_gate { eligible, post_scale, layout, size, alignment, overlap, counter, count };

inline ggml_sigmoid_vec4_gate ggml_sigmoid_vec4_check(
        const ggml_tensor * src, const ggml_tensor * dst, bool has_post) {
    if (!has_post) {
        return ggml_sigmoid_vec4_gate::post_scale;
    }
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || !ggml_are_same_shape(src, dst)) {
        return ggml_sigmoid_vec4_gate::layout;
    }
    const int64_t k = ggml_nelements(src);
    if (k < 256 || k % 4 || uint64_t(k) > std::numeric_limits<uintptr_t>::max() / sizeof(float)) {
        return ggml_sigmoid_vec4_gate::size;
    }
    const uintptr_t x = reinterpret_cast<uintptr_t>(src->data);
    const uintptr_t y = reinterpret_cast<uintptr_t>(dst->data);
    if (!x || !y || x % 16 || y % 16) {
        return ggml_sigmoid_vec4_gate::alignment;
    }
    const uintptr_t bytes = uintptr_t(k) * sizeof(float);
    // Compare differences, avoiding overflowing end addresses. Exact aliasing is safe.
    if (x != y && (x < y ? y - x : x - y) < bytes) {
        return ggml_sigmoid_vec4_gate::overlap;
    }
    return ggml_sigmoid_vec4_gate::eligible;
}

struct ggml_sigmoid_vec4_counts {
    unsigned long long executions = 0;
    unsigned long long elements = 0;
    unsigned long long min_k = 0; // zero until the first execution
    unsigned long long max_k = 0;
};

struct ggml_sigmoid_vec4_snapshot {
    ggml_sigmoid_vec4_counts device;
    // Host dispatch rejections, not device executions (capture can repeat or omit these).
    unsigned long long rejected[static_cast<int>(ggml_sigmoid_vec4_gate::count)] = {};
};

constexpr const char * GGML_SIGMOID_VEC4_SNAPSHOT = "ggml_cuda_sigmoid_vec4_snapshot";
// Returns false on synchronization/copy failure; callers must not report a positive then.
using ggml_sigmoid_vec4_snapshot_fn = bool (*)(ggml_backend_t, ggml_sigmoid_vec4_snapshot *);
