#include "ggml-metal-common.h"

#include "ggml-metal-impl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <cmath>
#include <cstring>
#include <vector>

//
// few-row MMA mat-mul
//
// Ported from llama.cpp a3a1c4747 (ggml-org/llama.cpp#29869) and 988190680 (ggml-org/llama.cpp#30065).
// Q2_0, TQ2_0 and NVFP4 are left out: this backend has no Metal dequantizer for them.
//

// the most src1 rows of the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_ROWS_MAX = 16;

// src1 rows per 8x8 simdgroup matrix tile of the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_TILE_ROWS = 8;

// weights per K step of the q5_K and generic few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_K_CHUNK = 64;

enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt) {
    if (type == GGML_TYPE_Q4_0 || (type == GGML_TYPE_Q8_0 && rt == 1)) {
        return GGML_METAL_MMA_KIND_BLK;
    }
    return type == GGML_TYPE_Q5_K ? GGML_METAL_MMA_KIND_Q5_K : GGML_METAL_MMA_KIND_GEN;
}

int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op) {
    return op->src[1]->ne[1] > GGML_METAL_MMA_TILE_ROWS ? 2 : 1;
}

static bool ggml_metal_mul_mv_mma_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt) {
    if (!ggml_metal_mul_mv_mma_type_supported(type)) {
        return 0;
    }
    return ggml_metal_mul_mv_mma_kind(type, rt) == GGML_METAL_MMA_KIND_BLK ? ggml_blck_size(type) : GGML_METAL_MMA_K_CHUNK;
}

static bool ggml_metal_mul_mat_mma_type_ok(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const int64_t step = ggml_metal_mul_mv_mma_k_step(src0->type, ggml_metal_mul_mv_mma_rt(op));

    return step > 0 && src0->ne[0] % step == 0 && src0->nb[0] == ggml_type_size(src0->type);
}

// the fewest src1 rows at which the few-row MMA kernels beat the mat-vec kernels: upstream's, from an M3 Ultra, raised
// where an M5 Max was slower with them (m=4096, k=14336: Q8_0 1.20x the mat-vec time at 2 rows and 1.00x at 4, Q5_K
// 1.08x at 2 rows, BF16 1.08x at 4 rows)
static int64_t ggml_metal_mul_mv_mma_rows_min(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return 6;
        case GGML_TYPE_BF16:
            return 5;
        case GGML_TYPE_Q8_0:
            return 3;
        case GGML_TYPE_Q5_K:
            return 3;
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
            return 3;
        default:
            return 2;
    }
}

bool ggml_metal_op_mul_mat_use_mma(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // the batch shape goes into int16 function constants
    const bool batch_ok = src1->ne[2] <= INT16_MAX && src1->ne[2]/src0->ne[2] <= INT16_MAX && src1->ne[3]/src0->ne[3] <= INT16_MAX;

    return ggml_metal_mul_mat_mma_type_ok(op) && batch_ok &&
        src1->type == GGML_TYPE_F32 && src1->ne[1] >= ggml_metal_mul_mv_mma_rows_min(src0->type) && src1->ne[1] <= GGML_METAL_MMA_ROWS_MAX &&
        !ggml_is_transposed(src0) && !ggml_is_transposed(src1) &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->nb[3] % 16 == 0;
}

// represents a memory range (i.e. an interval from a starting address p0 to an ending address p1 in a given buffer pb)
// the type indicates whether it is a source range (i.e. ops read data from it) or a destination range (i.e. ops write data to it)
struct ggml_mem_range {
    uint64_t pb; // buffer id

    uint64_t p0; // begin
    uint64_t p1; // end

    ggml_mem_range_type pt;
};

struct ggml_mem_ranges {
    std::vector<ggml_mem_range> ranges;

    int debug = 0;
};

ggml_mem_ranges_t ggml_mem_ranges_init(int debug) {
    auto * res = new ggml_mem_ranges;

    res->ranges.reserve(256);
    res->debug = debug;

    return res;
}

void ggml_mem_ranges_free(ggml_mem_ranges_t mrs) {
    delete mrs;
}

void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs) {
    mrs->ranges.clear();
}

static bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    mrs->ranges.push_back(mr);

    return true;
}

static ggml_mem_range ggml_mem_range_from_tensor(const ggml_tensor * tensor, ggml_mem_range_type pt) {
    // always use the base tensor
    tensor = tensor->view_src ? tensor->view_src : tensor;

    GGML_ASSERT(!tensor->view_src);

    ggml_mem_range mr;

    if (tensor->buffer) {
        // when the tensor is allocated, use the actual memory address range in the buffer
        //
        // take the actual allocated size with ggml_backend_buft_get_alloc_size()
        // this can be larger than the tensor size if the buffer type allocates extra memory
        // ref: https://github.com/ggml-org/llama.cpp/pull/15966
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        // otherwise, the pointer address is used as an unique id of the memory ranges
        //   that the tensor will be using when it is allocated
        mr = {
            /*.pb =*/ (uint64_t) tensor,
            /*.p0 =*/ 0,    //
            /*.p1 =*/ 1024, // [0, 1024) is a dummy range, not used
            /*.pt =*/ pt,
        };
    };

    return mr;
}

static ggml_mem_range ggml_mem_range_from_tensor_src(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_SRC);
}

static ggml_mem_range ggml_mem_range_from_tensor_dst(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_DST);
}

static bool ggml_mem_ranges_add_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add src range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

static bool ggml_mem_ranges_add_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add dst range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

// a source the op writes in place: the planes of ggml_gated_delta_net_planes
static bool ggml_mem_ranges_src_written(const ggml_tensor * tensor, int i) {
    return tensor->op == GGML_OP_GATED_DELTA_NET && i == 6;
}

bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (ggml_mem_ranges_src_written(tensor, i)) {
                ggml_mem_ranges_add_dst(mrs, tensor->src[i]);
            } else {
                ggml_mem_ranges_add_src(mrs, tensor->src[i]);
            }
        }
    }

    return ggml_mem_ranges_add_dst(mrs, tensor);
}

bool ggml_mem_ranges_add_src_range(ggml_mem_ranges_t mrs, uint64_t pb, uint64_t p0, uint64_t p1) {
    if (!mrs || p1 <= p0) {
        return true;
    }
    ggml_mem_range mr = { pb, p0, p1, MEM_RANGE_TYPE_SRC };
    return ggml_mem_ranges_add(mrs, mr);
}

static bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    if (mr.p1 <= mr.p0) {
        return true;
    }

    for (size_t i = 0; i < mrs->ranges.size(); i++) {
        const auto & cmp = mrs->ranges[i];

        // two memory ranges cannot intersect if they are in different buffers
        if (mr.pb != cmp.pb) {
            continue;
        }

        // intersecting source ranges are allowed
        if (mr.pt == MEM_RANGE_TYPE_SRC && cmp.pt == MEM_RANGE_TYPE_SRC) {
            continue;
        }

        if (cmp.p1 <= cmp.p0) {
            continue;
        }

        if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
            if (mrs->debug > 2) {
                GGML_LOG_DEBUG("%s: the %s range buf=%lld, [%lld, %lld) overlaps with a previous %s range buf=%lld, [%lld, %lld)\n",
                        __func__,
                        mr.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        mr.pb, mr.p0, mr.p1,
                        cmp.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        cmp.pb, cmp.p0, cmp.p1);
            }

            return false;
        }
    }

    return true;
}

static bool ggml_mem_ranges_check_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

static bool ggml_mem_ranges_check_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            const bool ok = ggml_mem_ranges_src_written(tensor, i) ?
                ggml_mem_ranges_check_dst(mrs, tensor->src[i]) : ggml_mem_ranges_check_src(mrs, tensor->src[i]);
            if (!ok) {
                return false;
            }
        }
    }

    return ggml_mem_ranges_check_dst(mrs, tensor);
}

bool ggml_mem_ranges_check_src_range(ggml_mem_ranges_t mrs, uint64_t pb, uint64_t p0, uint64_t p1) {
    if (!mrs || p1 <= p0) {
        return true;
    }
    ggml_mem_range mr = { pb, p0, p1, MEM_RANGE_TYPE_SRC };
    return ggml_mem_ranges_check(mrs, mr);
}

struct node_info {
    ggml_tensor * node;

    std::vector<ggml_tensor *> fused;
    std::vector<const ggml_tensor *> extra_dsts;

    ggml_op op() const {
        return node->op;
    }

    const ggml_tensor * dst() const {
        return fused.empty() ? node : fused.back();
    }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }

    void add_extra_dst(const ggml_tensor * t) {
        extra_dsts.push_back(t);
    }
};

static bool ggml_metal_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }

    a = a->view_src ? a->view_src : a;
    b = b->view_src ? b->view_src : b;

    if (!a->buffer || !b->buffer || a->buffer != b->buffer) {
        return false;
    }

    const uint64_t a0 = (uint64_t) a->data;
    const uint64_t a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const uint64_t b0 = (uint64_t) b->data;
    const uint64_t b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

    return a0 < b1 && b0 < a1;
}

bool ggml_metal_match_rope_set_rows(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_rope_set_rows_match * match) {
    if (!gf || raw_idx < 0 || raw_idx >= gf->n_nodes) {
        return false;
    }

    ggml_tensor * rope = gf->nodes[raw_idx];
    if (rope->op != GGML_OP_ROPE || rope->view_src != nullptr) {
        return false;
    }

    if (rope->src[0]->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0]->ne[3] != 1 || rope->ne[0] % 2 != 0) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_dims % 2 != 0 || n_offs < 0 || n_offs % 2 != 0) {
        return false;
    }

    // find the next non-empty node, skipping intermediate VIEW/RESHAPE no-ops
    int raw_set = raw_idx + 1;
    while (raw_set < gf->n_nodes && raw_set <= raw_idx + 4 &&
           (ggml_op_is_empty(gf->nodes[raw_set]->op) || ggml_is_empty(gf->nodes[raw_set]))) {
        raw_set++;
    }

    if (raw_set >= gf->n_nodes || gf->nodes[raw_set]->op != GGML_OP_SET_ROWS) {
        return false;
    }

    ggml_tensor * set_rows = gf->nodes[raw_set];
    ggml_tensor * view     = set_rows->src[0];
    if (!view || (view->op != GGML_OP_VIEW && view->op != GGML_OP_RESHAPE)) {
        return false;
    }

    int raw_view = -1;
    for (int k = raw_idx + 1; k < raw_set; ++k) {
        if (gf->nodes[k] == view) {
            raw_view = k;
            break;
        }
    }
    if (raw_view < 0) {
        return false;
    }

    if (view->src[0] != rope || view->view_src != rope || view->view_offs != 0) {
        return false;
    }

    if (!ggml_is_contiguous(view) ||
        view->ne[0] != rope->ne[0] * rope->ne[1] ||
        view->ne[1] != rope->ne[2] ||
        view->ne[2] != 1 ||
        view->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->nb[0] != ggml_type_size(set_rows->type)) {
        return false;
    }

    const ggml_tensor * row_idxs = set_rows->src[1];
    if (!row_idxs || (row_idxs->type != GGML_TYPE_I64 && row_idxs->type != GGML_TYPE_I32)) {
        return false;
    }

    if (row_idxs->ne[0] != rope->ne[2] ||
        row_idxs->ne[1] != 1 ||
        row_idxs->ne[2] != 1 ||
        row_idxs->ne[3] != 1) {
        return false;
    }

    const int     node_idxs[3] = { raw_idx, raw_view, raw_set };
    const ggml_op node_ops[3]  = { GGML_OP_ROPE, view->op, GGML_OP_SET_ROWS };
    const int     out_idxs[1]  = { raw_set };

    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs, 3, node_ops, out_idxs, 1)) {
        return false;
    }

    // when allocated, ensure the scattered destination does not alias any source
    if (ggml_metal_tensors_overlap(set_rows, rope->src[0]) ||
        ggml_metal_tensors_overlap(set_rows, rope->src[1]) ||
        ggml_metal_tensors_overlap(set_rows, rope->src[2]) ||
        ggml_metal_tensors_overlap(set_rows, row_idxs)) {
        return false;
    }

    if (match) {
        match->raw_start   = raw_idx;
        match->raw_end     = raw_set;
        match->n_non_empty = 2;
        match->set_rows    = set_rows;
    }

    return true;
}

static bool ggml_metal_is_plain_softmax(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_SOFT_MAX || op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[1] != nullptr || op->src[2] != nullptr) {
        return false;
    }
    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(float));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(float));
    return scale == 1.0f && max_bias == 0.0f;
}

bool ggml_metal_match_topk_moe(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_topk_moe_match * match) {
    if (!gf || raw_idx < 0 || raw_idx >= gf->n_nodes) {
        return false;
    }

    const int      n_nodes = gf->n_nodes;
    ggml_tensor ** nodes   = gf->nodes;
    ggml_tensor *  first   = nodes[raw_idx];

    int           gate_mode = -1;
    int           cur       = raw_idx;
    ggml_tensor * logits    = nullptr;
    ggml_tensor * probs     = nullptr;
    ggml_tensor * probs_3d  = nullptr;
    ggml_tensor * bias      = nullptr;
    ggml_tensor * sel_probs = nullptr;

    if (first->op == GGML_OP_SOFT_MAX) {
        if (!ggml_metal_is_plain_softmax(first)) {
            return false;
        }
        gate_mode = OP_TOPK_MOE_GATE_SOFTMAX;
        logits    = first->src[0];
        probs     = first;
        cur       = raw_idx + 1;
    } else if (first->op == GGML_OP_UNARY) {
        const ggml_unary_op uop = ggml_get_unary_op(first);
        if (uop == GGML_UNARY_OP_SIGMOID) {
            if (first->type != GGML_TYPE_F32 || first->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
            gate_mode = OP_TOPK_MOE_GATE_SIGMOID;
            logits    = first->src[0];
            probs     = first;
            cur       = raw_idx + 1;
        } else if (uop == GGML_UNARY_OP_SOFTPLUS) {
            if (raw_idx + 1 >= n_nodes ||
                nodes[raw_idx + 1]->op != GGML_OP_SQRT ||
                nodes[raw_idx + 1]->src[0] != first ||
                first->type != GGML_TYPE_F32 ||
                first->src[0]->type != GGML_TYPE_F32 ||
                nodes[raw_idx + 1]->type != GGML_TYPE_F32) {
                return false;
            }
            gate_mode = OP_TOPK_MOE_GATE_SQRT_SOFTPLUS;
            logits    = first->src[0];
            probs     = nodes[raw_idx + 1];
            cur       = raw_idx + 2;
        } else {
            return false;
        }
    } else if (first->op == GGML_OP_ARGSORT) {
        gate_mode = OP_TOPK_MOE_GATE_DELAYED_SOFTMAX;
        logits    = first->src[0];
        probs     = logits;
        sel_probs = logits;
        cur       = raw_idx;
    } else if (first->op == GGML_OP_ADD) {
        if (raw_idx + 1 >= n_nodes || nodes[raw_idx + 1]->op != GGML_OP_ARGSORT) {
            return false;
        }
        gate_mode = OP_TOPK_MOE_GATE_DELAYED_SOFTMAX;
        logits    = first->src[0];
        bias      = first->src[1];
        probs     = logits;
        sel_probs = first;
        cur       = raw_idx + 1;
    } else {
        return false;
    }

    if (!logits || logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) ||
        logits->ne[2] != 1 || logits->ne[3] != 1) {
        return false;
    }

    const int64_t n_experts = logits->ne[0];
    const int64_t n_rows    = logits->ne[1];
    if (n_experts < 1 || n_experts > 1024 || n_rows < 1) {
        return false;
    }

    if (gate_mode != OP_TOPK_MOE_GATE_DELAYED_SOFTMAX) {
        // probs -> RESHAPE([1, n_experts, n_rows])
        if (cur >= n_nodes || nodes[cur]->op != GGML_OP_RESHAPE || nodes[cur]->src[0] != probs) {
            return false;
        }
        probs_3d = nodes[cur];
        if (probs_3d->ne[0] != 1 || probs_3d->ne[1] != n_experts ||
            probs_3d->ne[2] != n_rows || probs_3d->ne[3] != 1) {
            return false;
        }
        cur++;

        // optional ADD(probs, exp_probs_b)
        sel_probs = probs;
        if (cur < n_nodes && nodes[cur]->op == GGML_OP_ADD &&
            (nodes[cur]->src[0] == probs || nodes[cur]->src[1] == probs)) {
            bias      = (nodes[cur]->src[0] == probs) ? nodes[cur]->src[1] : nodes[cur]->src[0];
            sel_probs = nodes[cur];
            cur++;
        }
    }

    if (bias != nullptr) {
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != n_experts || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    }

    // ARGSORT(DESC) -> VIEW(ids) -> GET_ROWS
    if (cur + 2 >= n_nodes) {
        return false;
    }

    ggml_tensor * argsort = nodes[cur];
    if (argsort->op != GGML_OP_ARGSORT || argsort->src[0] != sel_probs ||
        ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }
    cur++;

    const int     ids_raw_idx = cur;
    ggml_tensor * ids         = nodes[cur];
    if (ids->op != GGML_OP_VIEW || ids->src[0] != argsort || ids->view_src != argsort ||
        ids->view_offs != 0 || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        ids->ne[1] != n_rows || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    const int64_t n_expert_used = ids->ne[0];
    if (n_expert_used < 1 || n_expert_used > n_experts) {
        return false;
    }
    cur++;

    ggml_tensor * get_rows = nodes[cur];
    if (get_rows->op != GGML_OP_GET_ROWS || get_rows->src[1] != ids) {
        return false;
    }
    if (probs_3d != nullptr) {
        if (get_rows->src[0] != probs_3d) {
            return false;
        }
    } else {
        const ggml_tensor * gr_src0 = get_rows->src[0];
        if (!gr_src0 || gr_src0->op != GGML_OP_RESHAPE || gr_src0->src[0] != logits ||
            gr_src0->ne[0] != 1 || gr_src0->ne[1] != n_experts ||
            gr_src0->ne[2] != n_rows || gr_src0->ne[3] != 1) {
            return false;
        }
    }

    int           weights_raw_idx = cur;
    ggml_tensor * weights         = get_rows;
    cur++;

    // DELAYED_SOFTMAX: RESHAPE(2D) -> SOFT_MAX -> RESHAPE(3D)
    if (gate_mode == OP_TOPK_MOE_GATE_DELAYED_SOFTMAX) {
        if (cur + 2 >= n_nodes) {
            return false;
        }
        ggml_tensor * r1 = nodes[cur + 0];
        ggml_tensor * sm = nodes[cur + 1];
        ggml_tensor * r2 = nodes[cur + 2];
        if (r1->op != GGML_OP_RESHAPE || r1->src[0] != weights ||
            r1->ne[0] != n_expert_used || r1->ne[1] != n_rows || r1->ne[2] != 1 || r1->ne[3] != 1) {
            return false;
        }
        if (!ggml_metal_is_plain_softmax(sm) || sm->src[0] != r1) {
            return false;
        }
        if (r2->op != GGML_OP_RESHAPE || r2->src[0] != sm ||
            r2->ne[0] != 1 || r2->ne[1] != n_expert_used || r2->ne[2] != n_rows || r2->ne[3] != 1) {
            return false;
        }
        weights_raw_idx = cur + 2;
        weights         = r2;
        cur            += 3;
    }

    // optional normalization: RESHAPE(2D) -> SUM_ROWS -> (CLAMP | SCALE) -> DIV -> RESHAPE(3D)
    int   norm_mode  = OP_TOPK_MOE_NORM_NONE;
    float norm_scale = 1.0f;
    float norm_param = 0.0f;

    if (cur + 4 < n_nodes && nodes[cur]->op == GGML_OP_RESHAPE && nodes[cur]->src[0] == weights) {
        ggml_tensor * n0 = nodes[cur + 0];
        ggml_tensor * n1 = nodes[cur + 1];
        ggml_tensor * n2 = nodes[cur + 2];
        ggml_tensor * n3 = nodes[cur + 3];
        ggml_tensor * n4 = nodes[cur + 4];

        bool norm_denom_ok = false;
        int   cand_norm_mode  = OP_TOPK_MOE_NORM_NONE;
        float cand_norm_scale = 1.0f;
        float cand_norm_param = 0.0f;

        if (n2->op == GGML_OP_CLAMP && n2->src[0] == n1) {
            const float cmin = ggml_get_op_params_f32(n2, 0);
            const float cmax = ggml_get_op_params_f32(n2, 1);
            if (std::isinf(cmax) && cmax > 0.0f) {
                cand_norm_mode  = OP_TOPK_MOE_NORM_CLAMP;
                cand_norm_param = cmin;
                norm_denom_ok   = true;
            }
        } else if (n2->op == GGML_OP_SCALE && n2->src[0] == n1) {
            cand_norm_mode  = OP_TOPK_MOE_NORM_SCALE_BIAS;
            cand_norm_scale = ggml_get_op_params_f32(n2, 0);
            cand_norm_param = ggml_get_op_params_f32(n2, 1);
            norm_denom_ok   = true;
        }

        if (norm_denom_ok &&
            n0->ne[0] == n_expert_used && n0->ne[1] == n_rows && n0->ne[2] == 1 && n0->ne[3] == 1 &&
            n1->op == GGML_OP_SUM_ROWS && n1->src[0] == n0 &&
            n3->op == GGML_OP_DIV && n3->src[0] == n0 && n3->src[1] == n2 &&
            n4->op == GGML_OP_RESHAPE && n4->src[0] == n3 &&
            n4->ne[0] == 1 && n4->ne[1] == n_expert_used && n4->ne[2] == n_rows && n4->ne[3] == 1) {
            norm_mode       = cand_norm_mode;
            norm_scale      = cand_norm_scale;
            norm_param      = cand_norm_param;
            weights_raw_idx = cur + 4;
            weights         = n4;
            cur            += 5;
        }
    }

    // optional final SCALE (pure scaling, zero bias)
    float scale_val = 1.0f;
    if (cur < n_nodes && nodes[cur]->op == GGML_OP_SCALE && nodes[cur]->src[0] == weights &&
        ggml_get_op_params_f32(nodes[cur], 1) == 0.0f) {
        scale_val       = ggml_get_op_params_f32(nodes[cur], 0);
        weights_raw_idx = cur;
        weights         = nodes[cur];
        cur++;
    }

    if (weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights)) {
        return false;
    }

    const int raw_count = cur - raw_idx;
    if (raw_count < 3 || raw_count >= 32) {
        return false;
    }

    ggml_op ops[32];
    int     n_non_empty = 0;
    int     last_non_empty_raw_idx = -1;
    for (int k = 0; k < raw_count; ++k) {
        ggml_tensor * t = nodes[raw_idx + k];
        ops[k] = t->op;
        if (!ggml_op_is_empty(t->op) && !ggml_is_empty(t)) {
            n_non_empty++;
            last_non_empty_raw_idx = raw_idx + k;
        }
    }

    const int out_nodes[2] = { ids_raw_idx, weights_raw_idx };
    if (!ggml_can_fuse_subgraph(gf, raw_idx, raw_count, ops, out_nodes, 2)) {
        return false;
    }

    // when allocated, verify outputs do not hazardously alias inputs or each other
    if (ggml_metal_tensors_overlap(ids, weights) ||
        ggml_metal_tensors_overlap(ids, bias) ||
        ggml_metal_tensors_overlap(weights, bias)) {
        return false;
    }

    if (n_rows > 1) {
        if (ggml_metal_tensors_overlap(weights, logits)) {
            return false;
        }
        if (ggml_metal_tensors_overlap(ids, logits)) {
            const ggml_tensor * ids_base    = ids->view_src ? ids->view_src : ids;
            const ggml_tensor * logits_base = logits->view_src ? logits->view_src : logits;
            const bool same_row_inplace =
                ids_base->buffer == logits_base->buffer &&
                ids->data == logits->data &&
                ids->nb[1] == logits->nb[1];
            if (!same_row_inplace) {
                return false;
            }
        }
    }

    if (match) {
        match->raw_start              = raw_idx;
        match->raw_count              = raw_count;
        match->last_non_empty_raw_idx = last_non_empty_raw_idx;
        match->n_non_empty            = n_non_empty;
        match->ids_raw_idx            = ids_raw_idx;
        match->weights_raw_idx        = weights_raw_idx;
        match->gate_mode              = gate_mode;
        match->norm_mode              = norm_mode;
        match->norm_scale             = norm_scale;
        match->norm_param             = norm_param;
        match->scale_val              = scale_val;
        match->logits                 = logits;
        match->bias                   = bias;
        match->ids                    = ids;
        match->weights                = weights;
    }

    return true;
}

static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    // helper to add node src and dst ranges
    const auto & h_add = [](ggml_mem_ranges_t mrs, const node_info & node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node.node->src[i]) {
                const bool ok = ggml_mem_ranges_src_written(node.node, i) ?
                    ggml_mem_ranges_add_dst(mrs, node.node->src[i]) : ggml_mem_ranges_add_src(mrs, node.node->src[i]);
                if (!ok) {
                    return false;
                }
            }
        }

        // keep track of the sources of the fused nodes as well
        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (fused->src[i]) {
                    if (!ggml_mem_ranges_add_src(mrs, fused->src[i])) {
                        return false;
                    }
                }
            }
        }

        if (!ggml_mem_ranges_add_dst(mrs, node.dst())) {
            return false;
        }

        for (const auto * d : node.extra_dsts) {
            if (!ggml_mem_ranges_add_dst(mrs, d)) {
                return false;
            }
        }

        return true;
    };

    // helper to check if a node can run concurrently with the existing set of nodes
    const auto & h_check = [](ggml_mem_ranges_t mrs, const node_info & node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node.node->src[i]) {
                const bool ok = ggml_mem_ranges_src_written(node.node, i) ?
                    ggml_mem_ranges_check_dst(mrs, node.node->src[i]) : ggml_mem_ranges_check_src(mrs, node.node->src[i]);
                if (!ok) {
                    return false;
                }
            }
        }

        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (fused->src[i]) {
                    if (!ggml_mem_ranges_check_src(mrs, fused->src[i])) {
                        return false;
                    }
                }
            }
        }

        if (!ggml_mem_ranges_check_dst(mrs, node.dst())) {
            return false;
        }

        for (const auto * d : node.extra_dsts) {
            if (!ggml_mem_ranges_check_dst(mrs, d)) {
                return false;
            }
        }

        return true;
    };

    // perform reorders only across these types of ops
    // can be expanded when needed
    const auto & h_safe = [](ggml_op op) {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ROPE:
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_SUM:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_MEAN:
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SSM_CONV:
            case GGML_OP_SSM_SCAN:
            case GGML_OP_GATED_DELTA_NET:
            case GGML_OP_FLASH_ATTN_EXT:
            case GGML_OP_CLAMP:
            case GGML_OP_TRI:
            case GGML_OP_DIAG:
            case GGML_OP_CONCAT:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID:
            case GGML_OP_SUB:
            case GGML_OP_DIV:
            case GGML_OP_GLU:
            case GGML_OP_SCALE:
            case GGML_OP_FILL:
            case GGML_OP_LEAKY_RELU:
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_SIN:
            case GGML_OP_COS:
            case GGML_OP_LOG:
            case GGML_OP_UNARY:
            case GGML_OP_GET_ROWS:
            case GGML_OP_SET_ROWS:
            case GGML_OP_SET:
            case GGML_OP_DUP:
            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_REPEAT:
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K:
            case GGML_OP_ROW_MASK:
            case GGML_OP_TOP_K_MASK:
            case GGML_OP_LIGHTNING_INDEXER:
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
                return true;
            default:
                return ggml_op_is_empty(op);
        }
    };

    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    // the memory ranges for the set of currently concurrent nodes
    ggml_mem_ranges_t mrs0 = ggml_mem_ranges_init(0);

    // the memory ranges for the set of nodes that haven't been processed yet, when looking forward for a node to reorder
    ggml_mem_ranges_t mrs1 = ggml_mem_ranges_init(0);

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        // the node is not concurrent with the existing concurrent set, so we have to "put a barrier" (i.e reset mrs0)
        // but before we do that, look forward for some other nodes that can be added to the concurrent set mrs0
        //
        // note: we can always add empty nodes to the concurrent set as they don't read nor write anything
        if (!node0.is_empty() && !h_check(mrs0, node0)) {
            // this will hold the set of memory ranges from the nodes that haven't been processed yet
            // if a node is not concurrent with this set, we cannot reorder it
            ggml_mem_ranges_reset(mrs1);

            // initialize it with the current node
            h_add(mrs1, node0);

            // that many nodes forward to search for a concurrent node
            constexpr int N_FORWARD = 64;

            for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
                if (used[i1]) {
                    continue;
                }

                const auto & node1 = nodes[i1];

                // disallow reordering of certain ops
                if (!h_safe(node1.op())) {
                    break;
                }

                const bool is_empty = node1.is_empty();

                // to reorder a node and add it to the concurrent set, it has to be:
                //   + empty or concurrent with all nodes in the existing concurrent set (mrs0)
                //   + concurrent with all nodes prior to it that haven't been processed yet (mrs1)
                if ((is_empty || h_check(mrs0, node1)) && h_check(mrs1, node1)) {
                    // add the node to the existing concurrent set (i.e. reorder it for early execution)
                    h_add(mrs0, node1);
                    res.push_back(i1);

                    // mark as used, so we skip re-processing it later
                    used[i1] = true;
                } else {
                    // expand the set of nodes that haven't been processed yet
                    h_add(mrs1, node1);
                }
            }

            // finalize the concurrent set and begin a new one
            ggml_mem_ranges_reset(mrs0);
        }

        // expand the concurrent set with the current node
        {
            h_add(mrs0, node0);
            res.push_back(i0);
        }
    }

    ggml_mem_ranges_free(mrs0);
    ggml_mem_ranges_free(mrs1);

    return res;
}

void ggml_graph_optimize(ggml_cgraph * gf) {
    constexpr int MAX_FUSE = 16;

    const int n = gf->n_nodes;

    enum ggml_op ops[MAX_FUSE];

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // fuse nodes:
    // we don't want to make reorders that break fusing, so we first pack all fusable tensors
    //   and perform the reorder over the fused nodes. after the reorder is done, we unfuse
    for (int i = 0; i < n; i++) {
        node_info node = {
            /*.node =*/ gf->nodes[i],
            /*.fused =*/ {},
        };

        // fuse only ops that start with these operations
        // can be expanded when needed
        ggml_metal_topk_moe_match tm;
        ggml_metal_rope_set_rows_match rm;

        if ((node.op() == GGML_OP_SOFT_MAX ||
             node.op() == GGML_OP_UNARY ||
             node.op() == GGML_OP_ARGSORT ||
             node.op() == GGML_OP_ADD) &&
            ggml_metal_match_topk_moe(gf, i, &tm)) {
            for (int k = 1; k < tm.raw_count; k++) {
                node.add_fused(gf->nodes[++i]);
            }
            node.add_extra_dst(tm.ids);
        } else if (node.op() == GGML_OP_ROPE &&
                   ggml_metal_match_rope_set_rows(gf, i, &rm)) {
            while (i < rm.raw_end) {
                node.add_fused(gf->nodes[++i]);
            }
        } else if (node.op() == GGML_OP_ADD ||
            node.op() == GGML_OP_NORM ||
            node.op() == GGML_OP_RMS_NORM) {
            ops[0] = node.op();

            int f = i + 1;
            while (f < n && f < i + MAX_FUSE) {
                // conservatively allow fusing only these ops
                // can be expanded when needed
                if (gf->nodes[f]->op != GGML_OP_ADD &&
                    gf->nodes[f]->op != GGML_OP_MUL &&
                    gf->nodes[f]->op != GGML_OP_NORM &&
                    gf->nodes[f]->op != GGML_OP_RMS_NORM) {
                    break;
                }
                ops[f - i] = gf->nodes[f]->op;
                f++;
            }

            f -= i;
            for (; f > 1; f--) {
                if (ggml_can_fuse(gf, i, ops, f)) {
                    break;
                }
            }

            // add the fused tensors into the node info so we can unfuse them later
            for (int k = 1; k < f; k++) {
                ++i;

                // the .dst() becomes the last fused tensor
                node.add_fused(gf->nodes[i]);
            }
        } else if (node.op() == GGML_OP_SSM_CONV && i + 1 < n &&
                   gf->nodes[i + 1]->op == GGML_OP_UNARY &&
                   ggml_get_unary_op(gf->nodes[i + 1]) == GGML_UNARY_OP_SILU) {
            ops[0] = GGML_OP_SSM_CONV;
            ops[1] = GGML_OP_UNARY;
            if (ggml_can_fuse(gf, i, ops, 2)) {
                node.add_fused(gf->nodes[++i]);
            }
        } else if (node.op() == GGML_OP_CONT &&
                   (node.node->type == GGML_TYPE_F32 || node.node->type == GGML_TYPE_F16) &&
                   node.node->src[0]->type == node.node->type &&
                   ggml_is_contiguous_rows(node.node->src[0]) &&
                   ggml_are_same_shape(node.node->src[0], node.node)) {
            auto valid_act = [&](ggml_tensor * act, ggml_tensor * prev) {
                return act->src[0] == prev &&
                    act->type == node.node->type &&
                    act->view_src == nullptr &&
                    ggml_are_same_shape(prev, act) &&
                    ggml_is_contiguous_rows(act) &&
                    ggml_get_unary_op(act) != GGML_UNARY_OP_XIELU;
            };
            const ggml_op f_csus[4] = { GGML_OP_CONT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE };
            const ggml_op f_csu[3]  = { GGML_OP_CONT, GGML_OP_SCALE, GGML_OP_UNARY };
            const ggml_op f_cu[2]   = { GGML_OP_CONT, GGML_OP_UNARY };
            const ggml_op f_cs[2]   = { GGML_OP_CONT, GGML_OP_SCALE };

            if (i + 3 < n && ggml_can_fuse(gf, i, f_csus, 4)) {
                ggml_tensor * f1 = gf->nodes[i + 1];
                ggml_tensor * f2 = gf->nodes[i + 2];
                ggml_tensor * f3 = gf->nodes[i + 3];
                if (f1->src[0] == node.node && f1->type == node.node->type && f1->view_src == nullptr &&
                    ggml_are_same_shape(node.node, f1) && ggml_get_op_params_f32(f1, 1) == 0.0f &&
                    valid_act(f2, f1) &&
                    f3->src[0] == f2 && f3->type == node.node->type && f3->view_src == nullptr &&
                    ggml_are_same_shape(f2, f3) && ggml_is_contiguous_rows(f3) &&
                    ggml_get_op_params_f32(f3, 1) == 0.0f) {
                    node.add_fused(gf->nodes[++i]);
                    node.add_fused(gf->nodes[++i]);
                    node.add_fused(gf->nodes[++i]);
                }
            }
            if (node.fused.empty() && i + 2 < n && ggml_can_fuse(gf, i, f_csu, 3)) {
                ggml_tensor * f1 = gf->nodes[i + 1];
                ggml_tensor * f2 = gf->nodes[i + 2];
                if (f1->src[0] == node.node && f1->type == node.node->type && f1->view_src == nullptr &&
                    ggml_are_same_shape(node.node, f1) && ggml_get_op_params_f32(f1, 1) == 0.0f &&
                    valid_act(f2, f1)) {
                    node.add_fused(gf->nodes[++i]);
                    node.add_fused(gf->nodes[++i]);
                }
            }
            if (node.fused.empty() && i + 1 < n && ggml_can_fuse(gf, i, f_cu, 2)) {
                ggml_tensor * f1 = gf->nodes[i + 1];
                const ggml_unary_op uop = ggml_get_unary_op(f1);
                const bool maybe_topk = (uop == GGML_UNARY_OP_SIGMOID || uop == GGML_UNARY_OP_SOFTPLUS) &&
                    (i + 2 < n) &&
                    (gf->nodes[i + 2]->op == GGML_OP_ARGSORT || gf->nodes[i + 2]->op == GGML_OP_TOP_K || gf->nodes[i + 2]->op == GGML_OP_ADD);
                if (!maybe_topk && valid_act(f1, node.node)) {
                    node.add_fused(gf->nodes[++i]);
                }
            }
            if (node.fused.empty() && i + 1 < n && ggml_can_fuse(gf, i, f_cs, 2)) {
                ggml_tensor * f1 = gf->nodes[i + 1];
                if (f1->src[0] == node.node && f1->type == node.node->type && f1->view_src == nullptr &&
                    ggml_are_same_shape(node.node, f1) && ggml_is_contiguous_rows(f1)) {
                    node.add_fused(gf->nodes[++i]);
                }
            }
        } else if (node.op() == GGML_OP_SCALE &&
                   ggml_get_op_params_f32(node.node, 1) == 0.0f &&
                   (node.node->type == GGML_TYPE_F32 || node.node->type == GGML_TYPE_F16) &&
                   node.node->src[0]->type == node.node->type &&
                   node.node->view_src == nullptr &&
                   i + 1 < n && gf->nodes[i + 1]->op == GGML_OP_UNARY) {
            auto valid_act = [&](ggml_tensor * f1) {
                return f1->src[0] == node.node &&
                    f1->type == node.node->type &&
                    f1->view_src == nullptr &&
                    ggml_are_same_shape(node.node, f1) &&
                    ggml_is_contiguous_rows(f1) &&
                    ggml_get_unary_op(f1) != GGML_UNARY_OP_XIELU;
            };
            const ggml_op fops3[3] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE };
            const ggml_op fops2[2] = { GGML_OP_SCALE, GGML_OP_UNARY };

            if (i + 2 < n && ggml_can_fuse(gf, i, fops3, 3)) {
                ggml_tensor * f1 = gf->nodes[i + 1];
                ggml_tensor * f2 = gf->nodes[i + 2];
                if (valid_act(f1) &&
                    f2->src[0] == f1 &&
                    f2->type == node.node->type &&
                    f2->view_src == nullptr &&
                    ggml_are_same_shape(f1, f2) &&
                    ggml_is_contiguous_rows(f2) &&
                    ggml_get_op_params_f32(f2, 1) == 0.0f) {
                    node.add_fused(gf->nodes[++i]);
                    node.add_fused(gf->nodes[++i]);
                }
            }
            if (node.fused.empty() && ggml_can_fuse(gf, i, fops2, 2)) {
                ggml_tensor * f1 = gf->nodes[i + 1];
                if (valid_act(f1)) {
                    node.add_fused(gf->nodes[++i]);
                }
            }
        } else if ((node.op() == GGML_OP_UNARY ||
                    node.op() == GGML_OP_SCALE ||
                    node.op() == GGML_OP_CLAMP ||
                    node.op() == GGML_OP_LEAKY_RELU ||
                    node.op() == GGML_OP_SQR ||
                    node.op() == GGML_OP_SQRT ||
                    node.op() == GGML_OP_SIN ||
                    node.op() == GGML_OP_COS ||
                    node.op() == GGML_OP_LOG) &&
                   i + 1 < n && gf->nodes[i + 1]->op == GGML_OP_MUL) {
            ops[0] = node.op();
            ops[1] = GGML_OP_MUL;
            if (ggml_can_fuse(gf, i, ops, 2)) {
                node.add_fused(gf->nodes[++i]);
            }
        }

        nodes.push_back(std::move(node));
    }

#if 1
    // reorder to improve concurrency
    const auto order = ggml_metal_graph_optimize_reorder(nodes);
#else
    std::vector<int> order(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        order[i] = i;
    }
#endif

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }
}
