#pragma once

#include "ggml-impl.h"
#include <climits>
#include <cstdint>

struct ggml_cuda_dflash2_conv2_match {
    const ggml_tensor * hidden;
    const ggml_tensor * dyn0;
    const ggml_tensor * dyn1;
    const ggml_tensor * base0;
    const ggml_tensor * base1;
    ggml_tensor *       result;
    int64_t             hidden_size;
    int64_t             block_size;
    int64_t             n_blocks;
    int64_t             group_size;
    int64_t             dyn_tok_stride;
    int                 end_idx;
};

static inline bool ggml_cuda_match_dflash2_conv2(
        const ggml_cgraph * cgraph,
        int i,
        ggml_cuda_dflash2_conv2_match & match) {
    // Pattern starts at coeff_t0 = CONT(cv0) and ends at result = ADD(term0, term1),
    // matching build_dflash2_conv() with n_taps == 2 for both side 0 and side 1.
    const ggml_tensor * n0 = cgraph->nodes[i];
    if (n0->op != GGML_OP_CONT || n0->type != GGML_TYPE_F32 ||
        !n0->src[0] || n0->src[0]->type != GGML_TYPE_F32) {
        return false;
    }

    // Collect the next 11 non-view compute ops in order:
    //  0: coeff_t0   (CONT)
    //  1: mul_dyn0   (MUL)
    //  2: term_base0 (MUL)
    //  3: term0      (ADD)
    //  4: zeros      (FILL == 0.0f)
    //  5: values1    (CONCAT dim=1)
    //  6: coeff_t1   (CONT)
    //  7: mul_dyn1   (MUL)
    //  8: term_base1 (MUL)
    //  9: term1      (ADD)
    // 10: result     (ADD)
    static constexpr ggml_op kOps[11] = {
        GGML_OP_CONT, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_ADD,
        GGML_OP_FILL, GGML_OP_CONCAT,
        GGML_OP_CONT, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_ADD,
        GGML_OP_ADD
    };
    static constexpr int kMaxWindow = 32;
    ggml_tensor * ops[11] = {};
    int op_idx = 0;
    int j = i;
    for (; j < cgraph->n_nodes && j < i + kMaxWindow && op_idx < 11; ++j) {
        ggml_tensor * cur = cgraph->nodes[j];
        if (cur->op == GGML_OP_VIEW || cur->op == GGML_OP_RESHAPE) {
            continue;
        }
        if (cur->op != kOps[op_idx]) {
            return false;
        }
        ops[op_idx++] = cur;
        if (op_idx == 11) {
            break;
        }
    }
    if (op_idx != 11) {
        return false;
    }
    const int end_idx = j;

    auto unwrap_reshape = [](const ggml_tensor * t) -> const ggml_tensor * {
        while (t && t->op == GGML_OP_RESHAPE) {
            t = t->src[0];
        }
        return t;
    };

    const ggml_tensor * coeff_t0   = ops[0];
    const ggml_tensor * mul_dyn0   = ops[1];
    const ggml_tensor * term_base0 = ops[2];
    const ggml_tensor * term0      = ops[3];
    const ggml_tensor * zeros      = ops[4];
    const ggml_tensor * values1    = ops[5];
    const ggml_tensor * coeff_t1   = ops[6];
    const ggml_tensor * mul_dyn1   = ops[7];
    const ggml_tensor * term_base1 = ops[8];
    const ggml_tensor * term1      = ops[9];
    ggml_tensor *       result     = ops[10];

    // Verify term_base0 geometry & types
    if (term_base0->type != GGML_TYPE_F32 || !term_base0->src[0] || !term_base0->src[1] ||
        term_base0->src[0]->type != GGML_TYPE_F32 || term_base0->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t hidden_size = term_base0->ne[0];
    const int64_t n_tokens    = term_base0->ne[1];
    if (hidden_size <= 0 || n_tokens <= 1 || term_base0->ne[2] != 1 || term_base0->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(term_base0) ||
        !ggml_is_contiguous(term_base0->src[0]) ||
        !ggml_is_contiguous(term_base0->src[1])) {
        return false;
    }
    if (term_base0->src[0]->ne[0] != hidden_size || term_base0->src[0]->ne[1] != n_tokens ||
        term_base0->src[0]->ne[2] != 1 || term_base0->src[0]->ne[3] != 1) {
        return false;
    }
    if (term_base0->src[1]->ne[0] != hidden_size || term_base0->src[1]->ne[1] != 1 ||
        term_base0->src[1]->ne[2] != 1 || term_base0->src[1]->ne[3] != 1) {
        return false;
    }

    // Verify ADD chain: term0 = ADD(term_dyn0, term_base0), term1 = ADD(term_dyn1, term_base1),
    // result = ADD(term0, term1).
    if (!term0->src[0] || !term0->src[1] || !term1->src[0] || !term1->src[1]) { return false; }
    if (unwrap_reshape(term0->src[0]) != mul_dyn0 || term0->src[1] != term_base0) { return false; }
    if (unwrap_reshape(term1->src[0]) != mul_dyn1 || term1->src[1] != term_base1) { return false; }
    if (!ggml_is_contiguous(term0->src[0]) || term0->src[0]->type != GGML_TYPE_F32 ||
        term0->src[0]->ne[0] != hidden_size || term0->src[0]->ne[1] != n_tokens ||
        term0->src[0]->ne[2] != 1 || term0->src[0]->ne[3] != 1) { return false; }
    if (!ggml_is_contiguous(term1->src[0]) || term1->src[0]->type != GGML_TYPE_F32 ||
        term1->src[0]->ne[0] != hidden_size || term1->src[0]->ne[1] != n_tokens ||
        term1->src[0]->ne[2] != 1 || term1->src[0]->ne[3] != 1) { return false; }
    if (term0->type != GGML_TYPE_F32 || term1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(term0) || !ggml_is_contiguous(term1)) { return false; }
    if (result->src[0] != term0 || result->src[1] != term1) { return false; }
    if (!ggml_is_contiguous(result) || result->type != GGML_TYPE_F32 ||
        result->ne[0] != hidden_size || result->ne[1] != n_tokens ||
        result->ne[2] != 1 || result->ne[3] != 1) { return false; }

    // Verify FILL(0.0f) and CONCAT(zeros, previous, dim=1)
    // The kernel starts with positive zero. Negative zero can change the sign of a zero sum.
    if (ggml_get_op_params_i32(zeros, 0) != 0 || zeros->type != GGML_TYPE_F32 || !ggml_is_contiguous(zeros)) {
        return false;
    }
    if (ggml_get_op_params_i32(values1, 0) != 1 || values1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(values1)) { return false; }
    if (values1->src[0] != zeros || !values1->src[1]) { return false; }
    const ggml_tensor * previous = values1->src[1];
    if (previous->op != GGML_OP_VIEW || previous->type != GGML_TYPE_F32 ||
        zeros->ne[0] != hidden_size || zeros->ne[1] != 1 || zeros->ne[3] != 1 ||
        previous->ne[0] != hidden_size || previous->ne[3] != 1 ||
        values1->ne[3] != 1) { return false; }
    const int64_t block_size = previous->ne[1] + 1;
    const int64_t n_blocks   = previous->ne[2];
    if (block_size <= 1 || n_blocks <= 0 || zeros->ne[2] != n_blocks ||
        block_size * n_blocks != n_tokens) { return false; }

    // Verify hidden buffer matches between tap 0 (term_base0->src[0]) and tap 1 (previous)
    const ggml_tensor * hidden0 = term_base0->src[0];
    if (previous->data != hidden0->data) { return false; }
    if (previous->nb[0] != sizeof(float) ||
        previous->nb[1] != (size_t) hidden_size * sizeof(float) ||
        previous->nb[2] != (size_t) hidden_size * (size_t) block_size * sizeof(float)) { return false; }

    // Verify tap 1 MUL inputs come from values1
    // An explicit in-place dynamic MUL would overwrite values1 before the base MUL reads it.
    if (mul_dyn1->view_src) { return false; }
    if (!term_base1->src[0] || !term_base1->src[1] ||
        term_base1->type != GGML_TYPE_F32 || !ggml_is_contiguous(term_base1)) { return false; }
    if (unwrap_reshape(term_base1->src[0]) != values1 ||
        !ggml_is_contiguous(term_base1->src[0]) || term_base1->src[0]->type != GGML_TYPE_F32 ||
        term_base1->src[0]->ne[0] != hidden_size || term_base1->src[0]->ne[1] != n_tokens ||
        term_base1->src[0]->ne[2] != 1 || term_base1->src[0]->ne[3] != 1) { return false; }
    if (term_base1->src[1]->ne[0] != hidden_size || term_base1->src[1]->ne[1] != 1 ||
        term_base1->src[1]->ne[2] != 1 || term_base1->src[1]->ne[3] != 1 ||
        !ggml_is_contiguous(term_base1->src[1]) || term_base1->src[1]->type != GGML_TYPE_F32) { return false; }

    // Verify grouped dynamic MULs: check exact broadcast shape [1, n_groups, n_tokens]
    // and layout at both MUL operands BEFORE unwrapping reshapes.
    if (!mul_dyn0->src[0] || !mul_dyn0->src[1] || !mul_dyn1->src[0] || !mul_dyn1->src[1]) { return false; }
    const int64_t group_size = mul_dyn0->ne[0];
    const int64_t n_groups   = mul_dyn0->ne[1];
    if (group_size <= 0 || n_groups <= 0 || group_size * n_groups != hidden_size ||
        mul_dyn0->ne[2] != n_tokens || mul_dyn0->ne[3] != 1 ||
        mul_dyn0->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_dyn0)) {
        return false;
    }
    if (mul_dyn1->ne[0] != group_size || mul_dyn1->ne[1] != n_groups ||
        mul_dyn1->ne[2] != n_tokens || mul_dyn1->ne[3] != 1 ||
        mul_dyn1->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_dyn1)) {
        return false;
    }
    auto is_values_3d = [&](const ggml_tensor * t) -> bool {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            t->ne[0] == group_size && t->ne[1] == n_groups &&
            t->ne[2] == n_tokens && t->ne[3] == 1;
    };
    auto is_coeff_bcast_3d = [&](const ggml_tensor * t) -> bool {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            t->ne[0] == 1 && t->ne[1] == n_groups &&
            t->ne[2] == n_tokens && t->ne[3] == 1;
    };
    if (!is_values_3d(mul_dyn0->src[0]) || !is_coeff_bcast_3d(mul_dyn0->src[1]) ||
        !is_values_3d(mul_dyn1->src[0]) || !is_coeff_bcast_3d(mul_dyn1->src[1])) {
        return false;
    }
    if (unwrap_reshape(mul_dyn0->src[0]) != unwrap_reshape(term_base0->src[0])) { return false; }
    if (unwrap_reshape(mul_dyn0->src[1]) != coeff_t0) { return false; }
    if (unwrap_reshape(mul_dyn1->src[0]) != values1) { return false; }
    if (unwrap_reshape(mul_dyn1->src[1]) != coeff_t1) { return false; }

    // Verify coeff_t0 / coeff_t1 are CONT(VIEW(n_groups, 1, n_tokens)) with contiguous group dim and uniform token stride
    if (!coeff_t0->src[0] || !coeff_t1->src[0] ||
        coeff_t0->type != GGML_TYPE_F32 || coeff_t1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(coeff_t0) || !ggml_is_contiguous(coeff_t1)) { return false; }
    const ggml_tensor * cv0 = coeff_t0->src[0];
    const ggml_tensor * cv1 = coeff_t1->src[0];
    if (cv0->type != GGML_TYPE_F32 || cv1->type != GGML_TYPE_F32 ||
        cv0->ne[0] != n_groups || cv0->ne[1] != 1 || cv0->ne[2] != n_tokens || cv0->ne[3] != 1 ||
        cv1->ne[0] != n_groups || cv1->ne[1] != 1 || cv1->ne[2] != n_tokens || cv1->ne[3] != 1) {
        return false;
    }
    if (cv0->nb[0] != sizeof(float) || cv1->nb[0] != sizeof(float) ||
        cv0->nb[2] != cv1->nb[2] || (cv0->nb[2] % sizeof(float)) != 0 ||
        cv0->nb[2] < (size_t) n_groups * sizeof(float)) {
        return false;
    }
    const int64_t dyn_tok_stride = (int64_t) (cv0->nb[2] / sizeof(float));

    // Guard kernel 32-bit index and CUDA gridDim.y limits
    if (hidden_size > INT_MAX || block_size > INT_MAX || group_size > INT_MAX ||
        n_blocks > INT_MAX || n_tokens > INT_MAX || dyn_tok_stride > INT_MAX ||
        (hidden_size + 255) / 256 > 65535) {
        return false;
    }

    // Graph-wide subgraph eligibility check matching ggml_can_fuse_subgraph_ext():
    // Partition [i, end_idx] into elided internal nodes (all 11 compute ops plus any
    // VIEW/RESHAPE whose view_src chain reaches an elided node) vs external input views
    // (VIEW/RESHAPE whose view_src chain stays strictly outside [i, end_idx]).
    int     elided_idxs[kMaxWindow];
    ggml_op elided_ops[kMaxWindow];
    int     n_elided = 0;

    auto is_elided = [&](const ggml_tensor * t) -> bool {
        for (int k = 0; k < n_elided; ++k) {
            if (cgraph->nodes[elided_idxs[k]] == t) {
                return true;
            }
        }
        return false;
    };
    auto depends_on_elided_view = [&](const ggml_tensor * t) -> bool {
        for (const ggml_tensor * p = t; p != nullptr; p = p->view_src) {
            if (is_elided(p)) {
                return true;
            }
        }
        return false;
    };

    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * cur = cgraph->nodes[m];
        if ((cur->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (cur->op == GGML_OP_VIEW || cur->op == GGML_OP_RESHAPE) {
            if (cur->view_src && depends_on_elided_view(cur->view_src)) {
                elided_idxs[n_elided] = m;
                elided_ops[n_elided]  = cur->op;
                n_elided++;
            } else {
                // External input view: must not read any elided node via src[] either.
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (cur->src[s] && is_elided(cur->src[s])) {
                        return false;
                    }
                }
            }
        } else {
            elided_idxs[n_elided] = m;
            elided_ops[n_elided]  = cur->op;
            n_elided++;
        }
    }

    const int outputs[1] = { end_idx };
    if (!ggml_can_fuse_subgraph_ext(cgraph, elided_idxs, n_elided, elided_ops, outputs, 1)) {
        return false;
    }

    // Ensure no fused-kernel input (or any ancestor in its view_src chain) is an elided node
    // (e.g. rejects base1 = ggml_view_1d(ctx, term0, ...)).
    const ggml_tensor * kernel_inputs[6] = {
        hidden0, previous, cv0, cv1, term_base0->src[1], term_base1->src[1]
    };
    for (const ggml_tensor * inp : kernel_inputs) {
        if (depends_on_elided_view(inp)) {
            return false;
        }
    }

    // Verify aliasing safety: dst == hidden0 is safe, partial overlap or overlap with dyn/base is rejected.
    auto overlaps_range = [](const void * a, size_t sa, const void * b, size_t sb) -> bool {
        const uintptr_t a0 = (uintptr_t) a, a1 = a0 + sa;
        const uintptr_t b0 = (uintptr_t) b, b1 = b0 + sb;
        return a0 < b1 && b0 < a1;
    };
    const size_t res_bytes  = (size_t) hidden_size * (size_t) n_tokens * sizeof(float);
    const size_t dyn_span   = (size_t) (n_tokens - 1) * cv0->nb[2] + (size_t) n_groups * sizeof(float);
    const size_t base_bytes = (size_t) hidden_size * sizeof(float);
    if (overlaps_range(result->data, res_bytes, cv0->data, dyn_span) ||
        overlaps_range(result->data, res_bytes, cv1->data, dyn_span) ||
        overlaps_range(result->data, res_bytes, term_base0->src[1]->data, base_bytes) ||
        overlaps_range(result->data, res_bytes, term_base1->src[1]->data, base_bytes)) {
        return false;
    }
    if (result->data != hidden0->data && overlaps_range(result->data, res_bytes, hidden0->data, res_bytes)) {
        return false;
    }

    match.hidden         = hidden0;
    match.dyn0           = cv0;
    match.dyn1           = cv1;
    match.base0          = term_base0->src[1];
    match.base1          = term_base1->src[1];
    match.result         = result;
    match.hidden_size    = hidden_size;
    match.block_size     = block_size;
    match.n_blocks       = n_blocks;
    match.group_size     = group_size;
    match.dyn_tok_stride = dyn_tok_stride;
    match.end_idx        = end_idx;
    return true;
}
