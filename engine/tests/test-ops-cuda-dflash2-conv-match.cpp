#include "dflash2-conv-match.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct BuildOpts {
    int   side          = 0;
    float fill_val      = 0.0f;
    bool  bad_bcast_t0  = false;
    bool  bad_bcast_t1  = false;
    bool  base1_from_t0 = false;
    bool  inplace_dyn1  = false;
};

static ggml_tensor * build_dflash2_conv2_graph(
        ggml_context * ctx,
        ggml_tensor *  hidden,
        ggml_tensor *  dynamic,
        ggml_tensor *  base,
        int64_t        block_size,
        int64_t        group_size,
        BuildOpts      opts,
        ggml_tensor ** out_term0    = nullptr,
        ggml_tensor ** out_mul_dyn0 = nullptr) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = n_tokens / block_size;
    const int64_t n_groups    = hidden_size / group_size;

    ggml_tensor * blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, 2, 2, n_tokens);

    ggml_tensor * result = nullptr;
    ggml_tensor * term0  = nullptr;
    for (int64_t tap = 0; tap < 2; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            ggml_tensor * zeros = ggml_fill(ctx,
                    ggml_new_tensor_3d(ctx, hidden->type, hidden_size, tap, n_blocks), opts.fill_val);
            values = ggml_concat(ctx, zeros, previous, 1);
        }
        values = ggml_reshape_2d(ctx, values, hidden_size, n_tokens);

        ggml_tensor * base_t = (tap == 1 && opts.base1_from_t0 && term0)
            ? ggml_view_1d(ctx, term0, hidden_size, 0)
            : ggml_view_1d(ctx, base, hidden_size,
                (size_t) opts.side * base->nb[2] + (size_t) tap * base->nb[1]);
        ggml_tensor * term_base = ggml_mul(ctx, values, base_t);

        ggml_tensor * coeff_t = ggml_cont(ctx, ggml_view_3d(ctx, coeffs,
                n_groups, 1, n_tokens,
                coeffs->nb[1], coeffs->nb[3],
                (size_t) opts.side * coeffs->nb[2] + (size_t) tap * coeffs->nb[1]));
        const bool skip_bcast_reshape = (tap == 0 && opts.bad_bcast_t0) || (tap == 1 && opts.bad_bcast_t1);
        if (!skip_bcast_reshape) {
            coeff_t = ggml_reshape_3d(ctx, coeff_t, 1, n_groups, n_tokens);
        }
        ggml_tensor * grouped = ggml_reshape_3d(ctx, values, group_size, n_groups, n_tokens);
        ggml_tensor * mul_dyn = tap == 1 && opts.inplace_dyn1
            ? ggml_mul_inplace(ctx, grouped, coeff_t)
            : ggml_mul(ctx, grouped, coeff_t);
        ggml_tensor * term_dyn = ggml_reshape_2d(ctx, mul_dyn, hidden_size, n_tokens);

        ggml_tensor * term = ggml_add(ctx, term_dyn, term_base);
        if (tap == 0) {
            term0 = term;
            if (out_term0)    { *out_term0    = term;    }
            if (out_mul_dyn0) { *out_mul_dyn0 = mul_dyn; }
        }
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return result;
}

static int find_first_cont(const ggml_cgraph * gf, int start = 0) {
    for (int i = start; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op == GGML_OP_CONT) {
            return i;
        }
    }
    return -1;
}

static int find_node_idx(const ggml_cgraph * gf, const ggml_tensor * t) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    const int64_t hidden_size = 256;
    const int64_t block_size  = 8;
    const int64_t n_blocks    = 4;
    const int64_t n_tokens    = block_size * n_blocks;
    const int64_t group_size  = 16;
    const int64_t n_groups    = hidden_size / group_size;

    // 1. Valid real-producer order: dynamic = MUL_MAT(proj_w, hidden), both side=0 and side=1 in the same graph
    {
        std::vector<uint8_t> mem(8 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * proj_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_groups * 4);
        ggml_tensor * base   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);

        ggml_tensor * dynamic = ggml_mul_mat(ctx, proj_w, hidden);
        ggml_tensor * res0 = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, BuildOpts{ 0 });
        ggml_tensor * res1 = build_dflash2_conv2_graph(ctx, res0,   dynamic, base, block_size, group_size, BuildOpts{ 1 });

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res1);

        int n_matched = 0;
        ggml_tensor * matched_results[2] = {};
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_CONT) {
                ggml_cuda_dflash2_conv2_match m{};
                if (ggml_cuda_match_dflash2_conv2(gf, i, m)) {
                    CHECK(n_matched < 2);
                    CHECK(m.hidden_size == hidden_size);
                    CHECK(m.block_size  == block_size);
                    CHECK(m.n_blocks    == n_blocks);
                    CHECK(m.group_size  == group_size);
                    CHECK(m.dyn_tok_stride == n_groups * 4);
                    matched_results[n_matched++] = m.result;
                    i = m.end_idx;
                }
            }
        }
        CHECK(n_matched == 2);
        CHECK(matched_results[0] == res0);
        CHECK(matched_results[1] == res1);
        ggml_free(ctx);
    }

    // 2. Valid in-place aliasing (result->data == hidden->data)
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, BuildOpts{ 0 });
        res->data = hidden->data;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        int idx = find_first_cont(gf);
        CHECK(idx >= 0);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    // 3. Reject partial overlap with hidden
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, BuildOpts{ 0 });
        res->data = (char *) hidden->data + 64;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        int idx = find_first_cont(gf);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    // 4. Reject overlap with dynamic / base
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, BuildOpts{ 0 });
        res->data = dynamic->data;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        int idx = find_first_cont(gf);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        res->data = base->data;
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    // 5. Reject padding other than positive zero and a destructive tap-1 MUL.
    BuildOpts nonzero{}, negative_zero{}, inplace{};
    nonzero.fill_val = 1.0f;
    negative_zero.fill_val = -0.0f;
    inplace.inplace_dyn1 = true;
    for (const BuildOpts & opts : { nonzero, negative_zero, inplace }) {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, opts);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        int idx = find_first_cont(gf);
        CHECK(idx >= 0);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    // 6. Reject external consumer of intermediate term0
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        ggml_tensor * term0   = nullptr;
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, BuildOpts{ 0 }, &term0);
        ggml_tensor * extra = ggml_add(ctx, res, term0);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, extra);
        int idx = find_first_cont(gf);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    // 7. Reject GGML_TENSOR_FLAG_OUTPUT on elided intermediates (term0 and mul_dyn0) without external consumer
    for (int which = 0; which < 2; ++which) {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        ggml_tensor * term0    = nullptr;
        ggml_tensor * mul_dyn0 = nullptr;
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, BuildOpts{ 0 }, &term0, &mul_dyn0);
        ggml_set_output(which == 0 ? term0 : mul_dyn0);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        int idx = find_first_cont(gf);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    // 8. Reject consumer in a later scheduler split (invisible in the local ggml_graph_view slice)
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        ggml_tensor * term0   = nullptr;
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, BuildOpts{ 0 }, &term0);
        ggml_tensor * later_split_use = ggml_add(ctx, res, term0);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, later_split_use);

        const int res_idx = find_node_idx(gf, res);
        CHECK(res_idx > 0 && res_idx < gf->n_nodes - 1);
        ggml_cgraph split0 = ggml_graph_view(gf, 0, res_idx + 1);
        int idx = find_first_cont(&split0);
        CHECK(idx >= 0);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(&split0, idx, m));
        ggml_free(ctx);
    }

    // 9. Reject kernel input depending on an elided intermediate (base1 = view_1d(term0))
    {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        BuildOpts opts{};
        opts.base1_from_t0 = true;
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, opts);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        int idx = find_first_cont(gf);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    // 10. Reject wrong broadcast axis [n_groups, 1, n_tokens] (hidden_size=256, group_size=16, n_groups=16) on tap 0 and tap 1
    for (int tap = 0; tap < 2; ++tap) {
        std::vector<uint8_t> mem(4 * 1024 * 1024);
        ggml_init_params p{ mem.size(), mem.data(), false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, n_tokens);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, 2, 2);
        BuildOpts opts{};
        opts.bad_bcast_t0 = (tap == 0);
        opts.bad_bcast_t1 = (tap == 1);
        ggml_tensor * res = build_dflash2_conv2_graph(ctx, hidden, dynamic, base, block_size, group_size, opts);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, res);
        int idx = find_first_cont(gf);
        ggml_cuda_dflash2_conv2_match m{};
        CHECK(!ggml_cuda_match_dflash2_conv2(gf, idx, m));
        ggml_free(ctx);
    }

    printf("test-ops-cuda-dflash2-conv-match: all checks passed\n");
    return 0;
}
