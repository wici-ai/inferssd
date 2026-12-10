// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included by the existing registered test-backend-ops correctness runner.
#include "../ggml/src/ggml-sigmoid-vec4.h"
#include <cstdio>
#include <limits>
#include <vector>

static void test_sigmoid_vec4_gates() {
    ggml_init_params params = { 16 * ggml_tensor_overhead(), nullptr, true };
    auto * ctx = ggml_init(params);
    GGML_ASSERT(ctx);
    auto * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    auto * dst = ggml_dup_tensor(ctx, src);
    auto * node = ggml_sigmoid(ctx, src);
    GGML_ASSERT(!ggml_sigmoid_vec4_marked(node));
    ggml_set_sigmoid_hint(node, ggml_sigmoid_hint::qwen4_scatter_vec4);
    GGML_ASSERT(ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID);
    GGML_ASSERT(ggml_sigmoid_vec4_marked(node));
    ggml_set_sigmoid_hint(node, ggml_sigmoid_hint::none);
    GGML_ASSERT(!ggml_sigmoid_vec4_marked(node));
    alignas(16) float storage[1024] = {};
    src->data = storage;
    dst->data = storage + 256;
    using gate = ggml_sigmoid_vec4_gate;
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::eligible);
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, false) == gate::post_scale);
    dst->data = src->data;
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::eligible);
    dst->data = storage + 4;
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::overlap);
    src->data = storage + 4;
    dst->data = storage;
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::overlap);
    src->data = storage;
    dst->data = storage + 257;
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::alignment);
    dst->data = storage + 256;
    src->nb[0] = 8;
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::layout);
    src->nb[0] = 4;
    src->type = GGML_TYPE_F16;
    GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::layout);
    src->type = GGML_TYPE_F32;
    for (int64_t k : {0, 252, 255, 257, 511}) {
        src->ne[0] = dst->ne[0] = k;
        src->nb[1] = dst->nb[1] = k * sizeof(float);
        src->nb[2] = dst->nb[2] = src->nb[1];
        src->nb[3] = dst->nb[3] = src->nb[1];
        GGML_ASSERT(ggml_sigmoid_vec4_check(src, dst, true) == gate::size);
    }
    ggml_free(ctx);
}

static std::vector<float> run_sigmoid_vec4_case(
        ggml_backend_t backend, ggml_sigmoid_vec4_snapshot_fn snapshot, int64_t k,
        bool marked, bool alias, int offset_mask, bool has_post, float pre, float post) {
    ggml_init_params params = { 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
    auto * ctx = ggml_init(params);
    GGML_ASSERT(ctx);
    const size_t src_offset = offset_mask & 1;
    const size_t dst_offset = alias ? src_offset : ((offset_mask >> 1) & 1);
    auto * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k + 4);
    auto * dst_storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k + 4);
    auto * src = ggml_view_1d(ctx, storage, k, src_offset * sizeof(float));
    auto * scaled = ggml_scale(ctx, src, pre);
    auto * unary = ggml_sigmoid(ctx, scaled);
    if (marked) {
        ggml_set_sigmoid_hint(unary, ggml_sigmoid_hint::qwen4_scatter_vec4);
    }
    auto * out = has_post ? ggml_scale(ctx, unary, post) : unary;
    ggml_set_output(out);
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, out);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    // Exercise exact aliasing without turning intermediate ops into views (which
    // the existing fusion rules correctly reject). All ranges belong to buffer.
    out->data = alias ? src->data : (float *) dst_storage->data + dst_offset;
    const bool eligible = marked && has_post && k >= 256 && k % 4 == 0 &&
        src_offset == 0 && dst_offset == 0;
    const float sentinel = 1234567.0f;
    std::vector<float> input(k + 4, sentinel), cleared(k + 4, sentinel);
    const float special[] = { 0.0f, -0.0f, 1.0f, -1.0f, 88.0f, -88.0f, 1000.0f, -1000.0f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::quiet_NaN() };
    for (int64_t i = 0; i < k; ++i) {
        input[src_offset + i] = i < int64_t(sizeof(special) / sizeof(special[0])) ? special[i] : float((i * 97) % 2049 - 1024) / 32.0f;
    }
    std::vector<float> output(k);
    // Same graph and pointers: eager warmup, capture, then replay when enabled.
    // No launch/capture count can satisfy the per-compute device-delta checks.
    for (int repeat = 0; repeat < 4; ++repeat) {
        ggml_backend_tensor_set(storage, input.data(), 0, input.size() * sizeof(float));
        ggml_backend_tensor_set(dst_storage, cleared.data(), 0, cleared.size() * sizeof(float));
        ggml_sigmoid_vec4_snapshot before, after;
        GGML_ASSERT(snapshot(backend, &before));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(snapshot(backend, &after));
        GGML_ASSERT(after.device.executions - before.device.executions == (eligible ? 1ULL : 0ULL));
        GGML_ASSERT(after.device.elements - before.device.elements == (eligible ? (unsigned long long) k : 0ULL));
        if (eligible) {
            GGML_ASSERT(after.device.min_k >= 256 && after.device.min_k % 4 == 0);
            GGML_ASSERT(after.device.max_k >= (unsigned long long) k && after.device.max_k % 4 == 0);
        }
        std::vector<float> current(k), guard(k + 4);
        ggml_backend_tensor_get(out, current.data(), 0, k * sizeof(float));
        if (repeat) {
            GGML_ASSERT(std::memcmp(output.data(), current.data(), k * sizeof(float)) == 0);
        }
        output = current;
        ggml_backend_tensor_get(alias ? storage : dst_storage, guard.data(), 0, guard.size() * sizeof(float));
        if (dst_offset) {
            GGML_ASSERT(guard[0] == sentinel);
        }
        for (size_t i = dst_offset + k; i < guard.size(); ++i) {
            GGML_ASSERT(guard[i] == sentinel);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return output;
}

static bool test_scale_sigmoid_vec4(ggml_backend_t backend) {
    auto dev = ggml_backend_get_device(backend);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto snapshot = reinterpret_cast<ggml_sigmoid_vec4_snapshot_fn>(
        ggml_backend_reg_get_proc_address(reg, GGML_SIGMOID_VEC4_SNAPSHOT));
    if (!snapshot) {
        std::fprintf(stderr, "SCALE_SIGMOID_POST_VEC4: SKIP %s; no CUDA execution proof\n", ggml_backend_name(backend));
        return false;
    }
    for (int64_t k : {252, 255, 256, 260, 511, 512, 1024, 16384}) {
        for (bool alias : {false, true}) {
            for (int offsets : {0, 1, 2, 3}) {
                for (bool has_post : {false, true}) {
                    for (float pre : {0.25f, -0.375f}) {
                        for (float post : {2.0f, -0.75f}) {
                            auto scalar = run_sigmoid_vec4_case(backend, snapshot, k, false, alias, offsets, has_post, pre, post);
                            auto vector = run_sigmoid_vec4_case(backend, snapshot, k, true, alias, offsets, has_post, pre, post);
                            GGML_ASSERT(std::memcmp(scalar.data(), vector.data(), k * sizeof(float)) == 0);
                        }
                    }
                }
            }
        }
    }
    std::fprintf(stderr, "SCALE_SIGMOID_POST_VEC4: %s bitwise outputs and synchronized device deltas passed\n",
        ggml_backend_name(backend));
    return true;
}
