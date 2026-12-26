#include "models.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-mmap.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// Ported from ggml-org/llama.cpp src/models/hy-v4-flash.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).
// hy_v4 iHC, gated MLA and sinks, plus sparse (pooled indexer) and sliding-window layers over one MLA geometry,
// sandwich norms, optional Engram n-gram tables, and routed experts at n_expert_latent instead of n_embd.

// a token that cannot be hashed: outside the map, or an embedding (image) position
static constexpr int64_t HY_V4_FLASH_ENGRAM_DEAD = -1;

// the reference Engram norms leave eps unset, so they use the fp32 machine epsilon, not rms_norm_eps
static constexpr float HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-07f;

// the weights keep the reference's interleaved rope pairs, the M-RoPE kernels need NeoX halves
// q and k get the same reorder, so their dot product does not change
static ggml_tensor * hy_v4_flash_rope_to_neox(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_rot = x->ne[0];
    x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot/2, x->ne[1], x->ne[2]);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, x, n_rot, x->ne[2], x->ne[3]);
}

// IMROPE rotates the last pairs with the 4th position, the reference uses t there
static ggml_tensor * hy_v4_flash_pos(ggml_context * ctx, ggml_tensor * pos, int64_t n_tokens) {
    return ggml_concat(ctx, ggml_view_1d(ctx, pos, 3*n_tokens, 0), ggml_view_1d(ctx, pos, n_tokens, 0), 0);
}

static size_t hy_v4_flash_elem_offset(const ggml_tensor * t, int64_t i) {
    return ggml_row_size(t->type, i);
}

static ggml_tensor * hy_v4_flash_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, hy_v4_flash_elem_offset(t, i0));
}

static ggml_tensor * hy_v4_flash_view_2d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], hy_v4_flash_elem_offset(t, i0));
}

static void hy_v4_flash_engram_hash(
        const llama_model & model,
        int e,
        const llama_ubatch & ubatch,
        const std::vector<llama_token> & prev,
        std::vector<int32_t> & ids,
        std::vector<float> & valid) {
    const auto & hparams = model.hparams;
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = model.engram_multipliers.data()      + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;
    const int64_t    pad    = model.engram_token_map[model.engram_pad_id];

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) model.engram_token_map.size()
            ? HY_V4_FLASH_ENGRAM_DEAD
            : model.engram_token_map[t];
    };

    ids.resize(ubatch.n_tokens*n_cols);
    valid.resize(ubatch.n_tokens*n_cols);

    std::vector<uint64_t> toks(n_gram);

    for (int64_t i = 0; i < ubatch.n_tokens; ++i) {
        // a short history is padded with the pad id, only an embedding position is invalid
        const bool is_embd = !ubatch.token;
        int64_t c = is_embd ? HY_V4_FLASH_ENGRAM_DEAD : cid(ubatch.token[i]);
        const bool dead = c == HY_V4_FLASH_ENGRAM_DEAD;
        toks[0] = dead ? pad : c;
        for (int64_t s = 1; s < n_gram; ++s) {
            c = ubatch.pos[i] - s < 0 ? HY_V4_FLASH_ENGRAM_DEAD : cid(prev[i*n_prev + (n_prev - s)]);
            toks[s] = c == HY_V4_FLASH_ENGRAM_DEAD ? pad : c;
        }

        uint64_t rolling = toks[0]*mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o]*mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1)*n_head + h;
                ids  [i*n_cols + col] = (int32_t) (rolling % primes[col] + offs[col]);
                valid[i*n_cols + col] = dead ? 0.0f : 1.0f;
            }
        }
    }
}

// the row ids and their validity are host-side, so they are graph inputs rather than computed
class llm_graph_input_hy_v4_flash : public llm_graph_input_i {
public:
    llm_graph_input_hy_v4_flash(const llama_model & model,
            const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::vector<ggml_tensor *> engram_ids;
    std::vector<ggml_tensor *> engram_valid;

    const llama_model & model;
    const llama_kv_cache_context * mctx;
};

void llm_graph_input_hy_v4_flash::set_input(const llama_ubatch * ubatch) {
    if (engram_ids.empty()) {
        return;
    }

    // a token shared by several sequences has the same history in each, so its first one resolves it
    std::vector<llama_token> prev;
    mctx->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev);

    // hash every module before the first gather, so a lazily mapped table gets one batched readahead
    std::vector<std::vector<int32_t>> ids(engram_ids.size());
    std::vector<std::vector<float>>   valid(engram_ids.size());
    std::vector<int32_t> all;
    for (size_t e = 0; e < engram_ids.size(); ++e) {
        hy_v4_flash_engram_hash(model, (int) e, *ubatch, prev, ids[e], valid[e]);
        all.insert(all.end(), ids[e].begin(), ids[e].end());
    }
    const ggml_tensor * table = model.per_layer_tok_embd;
    if (table && table->data && table->buffer && ggml_backend_buffer_is_host(table->buffer) && !all.empty()) {
        (void) llama_prefetch_rows(table->data, table->nb[1], table->ne[1], all.data(), all.size());
    }
    for (size_t e = 0; e < engram_ids.size(); ++e) {
        if (engram_ids[e]->buffer) {
            ggml_backend_tensor_set(engram_ids[e], ids[e].data(), 0, ids[e].size()*sizeof(int32_t));
        }
        if (engram_valid[e]->buffer) {
            ggml_backend_tensor_set(engram_valid[e], valid[e].data(), 0, valid[e].size()*sizeof(float));
        }
    }
}

bool llm_graph_input_hy_v4_flash::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_mla();

    const bool want_engram = params.ubatch.token != nullptr && model.hparams.ple_n_heads > 0;
    if (want_engram == engram_ids.empty()) {
        return false;
    }

    bool res = true;
    for (auto * t : engram_ids) {
        res &= t->ne[0] == (int64_t) (model.hparams.ple_n_heads*params.ubatch.n_tokens);
    }
    return res;
}

// the pools of the indexer, rebuilt from the cells of the indexer cache for every ubatch
class llm_build_hy_v4_flash::llm_graph_input_pool : public llm_graph_input_i {
public:
    llm_graph_input_pool(const llama_kv_cache_context * mctx, uint32_t kpool, bool is_mtp = false) :
        self_generation(mctx->get_generation()),
        self_n_kv(mctx->get_n_kv()),
        is_mtp(is_mtp),
        mctx(mctx),
        kpool(kpool) {}
    ~llm_graph_input_pool() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->set_input_kpool(pool_idxs, pool_pos, pool_mask, pool_visible, tail_idxs, tail_sentinel, ubatch, kpool);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = is_mtp
            ? static_cast<const llama_kv_cache_dsa_context *>(params.mctx)->get_lid()
            : static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_lid();

        const bool want_visible = use_tiled_select && mctx->can_use_kpool_prefix_mask(params.ubatch);
        if (want_visible != (pool_visible != nullptr)) {
            return false;
        }

        bool res = true;
        res &= self_generation == mctx->get_generation();
        res &= self_n_kv == mctx->get_n_kv();
        res &= pool_idxs->ne[1] == n_pool(mctx, params.cparams.n_seq_max, kpool);
        res &= (pool_visible ? pool_visible->ne[0] : pool_mask->ne[1]) == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1] == params.ubatch.n_tokens;
        return res;
    }

    // every cell can start a pool, plus one misaligned pool per sequence
    static int64_t n_pool(const llama_kv_cache_context * mctx, uint32_t n_seq_max, uint32_t kpool) {
        return mctx->get_n_kv()/kpool + n_seq_max;
    }

    ggml_tensor * pool_idxs    = nullptr; // I32 [kpool, n_pool]
    ggml_tensor * pool_pos     = nullptr; // I32 [n_pool*n_pos_per_embd]
    ggml_tensor * pool_mask    = nullptr; // F16 [n_pool, n_tokens] (multi-seq or fallback)
    ggml_tensor * pool_visible = nullptr; // I32 [n_tokens] (compact prefix pool count)
    ggml_tensor * tail_idxs    = nullptr; // I32 [kpool, n_tokens]
    uint32_t      self_generation  = 0;
    uint32_t      self_n_kv        = 0;
    int64_t       n_tile           = 0;
    bool          use_tiled_select = false;
    bool          tail_sentinel    = false;
    bool          is_mtp           = false;

    const llama_kv_cache_context * mctx;
    const uint32_t kpool;
};

ggml_tensor * llm_build_hy_v4_flash::build_engram(
        ggml_tensor * x,
        ggml_tensor * rows,
        ggml_tensor * valid,
        int il) const {
    const auto & layer = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    const int64_t n_cols   = hparams.ple_n_heads;
    const int64_t head_dim = hparams.ple_head_dim;

    GGML_ASSERT(rows->ne[0] == head_dim && rows->ne[1] == n_cols && rows->ne[2] == nt);

    // unlike deepseek41, each looked-up row is RMS-normed and scaled by its head weight
    ggml_tensor * r = ggml_rms_norm(ctx0, rows, HY_V4_FLASH_ENGRAM_EPS);
    r = ggml_mul(ctx0, r, layer.engram_lookup_norm);
    r = ggml_mul(ctx0, r, ggml_reshape_3d(ctx0, valid, 1, n_cols, nt));
    r = ggml_reshape_2d(ctx0, r, head_dim*n_cols, nt);
    cb(r, "engram_rows_normed", il);

    // the fused key/value projection has a bias
    ggml_tensor * kv = build_lora_mm(layer.engram_wkv, r);
    kv = ggml_add(ctx0, ggml_reshape_3d(ctx0, kv, n_embd, hc + 1, nt), layer.engram_kv_b);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, kv->nb[1], kv->nb[2], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1,  nt, kv->nb[1], kv->nb[2], hc*kv->nb[1]));

    // the gate is deepseek41's: engram_gate folds norm_key.w * norm_query.w
    ggml_tensor * egate = ggml_is_quantized(layer.engram_gate->type) ? ggml_cast(ctx0, layer.engram_gate, GGML_TYPE_F32) : layer.engram_gate;
    ggml_tensor * dot = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, x, HY_V4_FLASH_ENGRAM_EPS), ggml_rms_norm(ctx0, key, HY_V4_FLASH_ENGRAM_EPS)), egate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f/sqrtf((float) n_embd));
    cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1 as in copysign
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    cb(gate, "engram_gate", il);

    // the delta is the normed value scaled by a learned gamma
    ggml_tensor * signal = ggml_mul(ctx0, ggml_rms_norm(ctx0, value, HY_V4_FLASH_ENGRAM_EPS), layer.engram_pre_gamma);
    // the per-hc offset is additive and per channel
    ggml_tensor * scale = ggml_add(ctx0, ggml_repeat_4d(ctx0, gate, n_embd, hc, nt, 1), layer.engram_hc_scale);
    cb(scale, "engram_scale", il);

    ggml_tensor * delta = ggml_mul(ctx0, ggml_repeat_4d(ctx0, signal, n_embd, hc, nt, 1), scale);

    // mask the whole delta of a token without a valid n-gram, as the bias still reaches the value path
    ggml_tensor * any = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, valid, n_cols, nt));
    any = ggml_step(ctx0, any);
    delta = ggml_mul(ctx0, delta, ggml_reshape_3d(ctx0, any, 1, 1, nt));
    cb(delta, "engram_delta", il);

    return ggml_add(ctx0, x, delta);
}

// reduce hc streams x[:,i,:] weighted by w[i,:] -> [n_embd, n_tokens]
ggml_tensor * llm_build_hy_v4_flash::build_hc_reduce(
        ggml_tensor * x,
        ggml_tensor * weights,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(x->ne[1] == hc);

    if (cparams.ssd_hc_fused && il >= 0) {
        ggml_tensor * result = ggml_dsv4_hc_pre(ctx0, x, weights);
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev != nullptr && ggml_backend_dev_supports_op(dev, result)) {
            return result;
        }
    }

    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], ih * x->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, weights, 1, nt, weights->nb[1], ih * weights->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }
    return result;
}

llm_build_hy_v4_flash::hc_pre
llm_build_hy_v4_flash::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd && x->ne[1] == hc);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_mixes", il);

    ggml_tensor * scale_pre  = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 1);
    ggml_tensor * base_pre   = hy_v4_flash_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post  = hy_v4_flash_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = hy_v4_flash_view_2d(ctx0, mixes, hc, nt, 0);
    pre = ggml_mul(ctx0, pre, scale_pre);
    pre = ggml_add(ctx0, pre, base_pre);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_pre", il);

    ggml_tensor * post = hy_v4_flash_view_2d(ctx0, mixes, hc, nt, hc);
    post = ggml_mul(ctx0, post, scale_post);
    post = ggml_add(ctx0, post, base_post);
    post = ggml_sigmoid(ctx0, post);
    post = ggml_scale(ctx0, post, hparams.hc_magnitude);
    post = ggml_scale_bias(ctx0, post, 1.0f, hparams.dsv4_hc_eps);
    cb(post, "hc_post_gate", il);

    return { build_hc_reduce(x, pre, il), post };
}

ggml_tensor * llm_build_hy_v4_flash::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hc);

    // comb is the identity here: each stream keeps its own residual, hy_v4 has no cross-stream mix
    if (cparams.ssd_hc_fused) {
        ggml_tensor * result = ggml_dsv4_hc_post(ctx0, x, residual, post, nullptr);
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev != nullptr && ggml_backend_dev_supports_op(dev, result)) {
            return result;
        }
    }

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * res_i  = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], i * residual->nb[1]);
        ggml_tensor * post_i = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], i * post->nb[0]);
        ggml_tensor * cur = ggml_add(ctx0, res_i, ggml_mul(ctx0, x, post_i));
        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    return out;
}

ggml_tensor * llm_build_hy_v4_flash::build_hc_head(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm);
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = ggml_mul(ctx0, mixes, hc_scale);
    pre = ggml_add(ctx0, pre, hc_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return build_hc_reduce(x, pre, -1);
}

llm_build_hy_v4_flash::llm_graph_input_pool * llm_build_hy_v4_flash::build_inp_pool(
        llm_graph_input_attn_k_dsa * inp_dsa,
        bool is_mtp) {
    const auto * mctx_mla = inp_dsa->mctx->get_mla();
    const auto * mctx_lid = inp_dsa->mctx->get_lid();

    const uint32_t kpool      = hparams.indexer_kpool;
    const int64_t  n_kv       = mctx_lid->get_n_kv();
    const int64_t  n_pool     = llm_graph_input_pool::n_pool(mctx_lid, cparams.n_seq_max, kpool);
    const int64_t  n_top_pool = std::min<int64_t>(n_pool, (int64_t) hparams.indexer_top_k / kpool - hparams.indexer_kpool_select_tail);
    const int64_t  n_tail     = hparams.indexer_kpool_select_tail ? (int64_t) kpool : 0;
    const int64_t  n_sel      = (int64_t) kpool * n_top_pool + n_tail;
    const int64_t  n_tile     = indexer_tile_tokens(std::max<int64_t>(n_pool, n_kv / kpool), n_tokens);
    const bool     want_vis   = mctx_lid->can_use_kpool_prefix_mask(ubatch);

    // Pool ranks break temporal ties by cell id. For causal image inputs only the range
    // mask guarantees that this order also respects (y, x). Otherwise keep the per-cell mask.
    const bool needs_spatial_mask = cparams.causal_attn && ubatch.embd && ubatch.is_pos_2d() &&
                                    inp_dsa->self_kq_mask_mla->type != GGML_TYPE_I32;
    bool tiled_ok = !needs_spatial_mask && n_kv == mctx_mla->get_n_kv() && n_top_pool > 0 && n_sel > 0;
    const int64_t dk = hparams.n_lora_kv + hparams.n_rot();
    const int64_t dv = hparams.n_lora_kv;
    const int il_begin = is_mtp ? n_layer : 0;
    const int il_end   = is_mtp ? n_layer + 1 : n_layer;
    for (int il = il_begin; tiled_ok && il < il_end; ++il) {
        if (hparams.is_swa(il)) {
            continue;
        }
        ggml_backend_dev_t dev = model.dev_layer(il);
        ggml_tensor * k_attn   = mctx_mla->get_k(ctx0, il);
        if (!dev || !k_attn || k_attn->ne[3] != 1) {
            tiled_ok = false;
            break;
        }
        if (!can_use_fa_sparse_idx(dev, dk, dv, n_tokens, n_kv,
                hparams.n_head(il), 1, 1, n_sel, k_attn->type, k_attn->type,
                model.layers[il].attn_sinks != nullptr)) {
            tiled_ok = false;
            break;
        }
        if (!can_use_lightning_indexer_select(dev,
                hparams.indexer_head_size, hparams.indexer_n_head, n_tokens, n_pool,
                GGML_TYPE_F32, kpool, n_top_pool, n_tail, n_kv, 0,
                GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE, n_tile, want_vis,
                /*per_token_weights=*/true)) {
            tiled_ok = false;
            break;
        }
    }

    auto inp = std::make_unique<llm_graph_input_pool>(mctx_lid, kpool, is_mtp);
    inp->n_tile           = n_tile;
    inp->use_tiled_select = tiled_ok;
    inp->tail_sentinel    = tiled_ok;

    inp->pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool*hparams.n_pos_per_embd());
    if (tiled_ok && want_vis) {
        inp->pool_visible = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp->pool_visible, "hy_v4_flash_kpool_visible");
        ggml_set_input(inp->pool_visible);
    } else {
        inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        ggml_set_name(inp->pool_mask, "hy_v4_flash_kpool_mask");
        ggml_set_input(inp->pool_mask);
    }
    inp->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_tokens);

    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_pos);
    ggml_set_input(inp->tail_idxs);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_pos);
    ggml_build_forward_expand(gf, inp->pool_visible ? inp->pool_visible : inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    return (llm_graph_input_pool *) res->add_input(std::move(inp));
}

// rotate only the trailing n_rot of each indexer head, leaving the head's front half untouched
ggml_tensor * llm_build_hy_v4_flash::build_indexer_rope(
        ggml_tensor * x, ggml_tensor * pos, int64_t n_idx, float freq_base_l, int il) const {
    const int64_t n_nope = n_idx - n_rot;
    GGML_ASSERT(n_nope > 0);

    ggml_tensor * front = ggml_view_3d(ctx0, x, n_nope, x->ne[1], x->ne[2],
            x->nb[1], x->nb[2], 0);
    ggml_tensor * back  = ggml_view_3d(ctx0, x, n_rot, x->ne[1], x->ne[2],
            x->nb[1], x->nb[2], ggml_row_size(x->type, n_nope));

    // the same base the layer's own attention uses, so a cparams override reaches the indexer too
    if (hparams.use_mrope()) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        back = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, back), pos, nullptr, n_rot, sections, rope_type, n_ctx_orig,
                freq_base_l, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    } else {
        back = ggml_rope_ext(ctx0, ggml_cont(ctx0, back), pos, nullptr, n_rot, rope_type, n_ctx_orig,
                freq_base_l, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    }
    cb(back, "indexer_rope", il);

    return ggml_concat(ctx0, ggml_cont(ctx0, front), back, 0);
}

// the cells a token attends to: the best scored pools of its sequence plus its own pool
ggml_tensor * llm_build_hy_v4_flash::build_pool_select(
        ggml_tensor * cur, ggml_tensor * qr, ggml_tensor * inp_pos, float freq_base_l,
        const llama_layer & layer,
        llm_graph_input_attn_k_dsa * inp_dsa, llm_graph_input_pool * inp_pool,
        ggml_tensor * kq_mask, int il) {
    const auto * mctx_lid = inp_dsa->mctx->get_lid();

    const int64_t n_idx_head = hparams.indexer_n_head;
    const int64_t n_idx      = hparams.indexer_head_size;
    const int64_t kpool      = hparams.indexer_kpool;
    const int64_t n_pool     = inp_pool->pool_idxs->ne[1];
    const int64_t n_kv       = mctx_lid->get_n_kv();

    // the query comes from the q lora residual of the main attention
    ggml_tensor * iq = build_lora_mm(layer.indexer_attn_q_b, qr);
    iq = ggml_reshape_3d(ctx0, iq, n_idx, n_idx_head, n_tokens);
    iq = build_indexer_rope(iq, inp_pos, n_idx, freq_base_l, il);
    cb(iq, "indexer_q", il);

    // key side: weight-only RMSNorm, unlike glm5-next's LayerNorm with a bias this model lacks
    ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, cur);
    ik = build_norm(ik, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(ik, "indexer_k", il);

    // the value and the gate are linear in the token's key, so the cache holds them and the pools are built from them
    ggml_tensor * iv = build_lora_mm(layer.indexer_kpool_value, ik);
    ggml_tensor * ig = build_lora_mm(layer.indexer_kpool_gate, ik);
    cb(ig, "indexer_gate", il);

    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, iv, ig, 0), 2*n_idx, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, packed, inp_dsa->get_k_idxs_lid(), il));

    // the members of every pool, from the cache this ubatch just wrote to
    ggml_tensor * k_lid = mctx_lid->get_k(ctx0, il);
    GGML_ASSERT(k_lid->ne[0] == 2*n_idx && k_lid->ne[1] == 1 && k_lid->ne[2] == n_kv && k_lid->ne[3] == 1);
    k_lid = ggml_view_2d(ctx0, k_lid, 2*n_idx, n_kv, k_lid->nb[2], 0);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_lid, ggml_reshape_1d(ctx0, inp_pool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, 2*n_idx, kpool, n_pool);

    ggml_tensor * pv = ggml_view_3d(ctx0, rows, n_idx, kpool, n_pool, rows->nb[1], rows->nb[2], 0);
    ggml_tensor * pg = ggml_view_3d(ctx0, rows, n_idx, kpool, n_pool, rows->nb[1], rows->nb[2],
            ggml_row_size(rows->type, n_idx));

    // per channel softmax over the members of the gate plus the member's position bias, then the weighted sum of the values
    ggml_tensor * logits = ggml_add(ctx0, pg, layer.indexer_kpool_ape);
    logits = ggml_cont(ctx0, ggml_permute(ctx0, logits, 1, 0, 2, 3)); // [kpool, n_idx, n_pool]
    // fold the pool axis into rows: soft_max maps ne[2] to a CUDA gridDim.y that caps at 65535
    ggml_tensor * probs = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, logits, kpool, n_idx*n_pool));
    probs = ggml_reshape_3d(ctx0, probs, kpool, n_idx, n_pool);

    pv = ggml_cont(ctx0, ggml_permute(ctx0, pv, 1, 0, 2, 3));
    ggml_tensor * pooled = ggml_sum_rows(ctx0, ggml_mul(ctx0, probs, pv)); // [1, n_idx, n_pool]
    pooled = ggml_reshape_2d(ctx0, pooled, n_idx, n_pool);

    // the pooled key is normed, then rotated at the position of its first member
    pooled = build_norm(pooled, layer.indexer_compress_norm, nullptr, LLM_NORM_RMS, il);
    pooled = build_indexer_rope(ggml_reshape_3d(ctx0, pooled, n_idx, 1, n_pool), inp_pool->pool_pos, n_idx, freq_base_l, il);
    cb(pooled, "indexer_pool_k", il);

    ggml_tensor * weights = build_lora_mm(layer.indexer_proj, cur);
    weights = ggml_scale(ctx0, weights, 1.0f / sqrtf(float(n_idx * n_idx_head)));
    cb(weights, "indexer_weights", il);

    // When enabled, the token's own pool is kept separately from history picks.
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool - hparams.indexer_kpool_select_tail);
    ggml_tensor * tail = hparams.indexer_kpool_select_tail ? inp_pool->tail_idxs : nullptr;

    if (inp_pool->use_tiled_select) {
        ggml_tensor * mask_or_vis = inp_pool->pool_visible ? inp_pool->pool_visible : inp_pool->pool_mask;
        ggml_tensor * sel = ggml_lightning_indexer_select(
                ctx0, iq, pooled, weights, mask_or_vis, inp_pool->pool_idxs, tail,
                (int32_t) n_top_pool, (int32_t) n_kv, 0,
                GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE, (int32_t) inp_pool->n_tile);
        cb(sel, "indexer_sel", il);
        ggml_build_forward_expand(gf, sel);
        return sel;
    }

    ggml_tensor * dense_mask = (kq_mask->type == GGML_TYPE_I32) ? inp_dsa->self_kq_mask_lid : kq_mask;
    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, pooled, weights, inp_pool->pool_mask);
    cb(score, "indexer_score", il);

    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered

    ggml_backend_dev_t dev = model.dev_layer(il);

    ggml_tensor * fused = ggml_top_k_mask(ctx0, dense_mask, top_k, score, inp_pool->pool_idxs, tail);
    if (dev != nullptr && ggml_backend_dev_supports_op(dev, fused)) {
        // a pick scored -inf (another sequence, a later or unused pool) is dropped
        cb(fused, "indexer_sel", il);
        return fused;
    }

    // without the fused op, the picks are expanded to their cells
    // a pick scored -inf is only taken once every visible pool is, so its cells are either hidden by the kq_mask or already kept
    ggml_tensor * cells = ggml_get_rows(ctx0, inp_pool->pool_idxs,
            ggml_reshape_1d(ctx0, ggml_cont(ctx0, top_k), n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    cells = ggml_reshape_2d(ctx0, cells, kpool*n_top_pool, n_tokens);
    if (tail) {
        cells = ggml_concat(ctx0, cells, tail, 0);
    }

    ggml_tensor * sel = build_top_k_mask(dense_mask, cells, dev, il);
    cb(sel, "indexer_sel", il);

    return sel;
}

ggml_tensor * llm_build_hy_v4_flash::build_attention(
        llm_graph_input_attn_k_dsa * inp_dsa,
        llm_graph_input_attn_k * inp_swa,
        llm_graph_input_pool * inp_pool,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) {
    const auto & layer = model.layers[il];

    const int64_t  n_head_l            = hparams.n_head(il);
    const int64_t  n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t  n_embd_head_qk_rope = hparams.n_rot();
    const int64_t  n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank        = hparams.n_lora_kv;

    const float kq_scale     = 1.0f / sqrtf(float(n_embd_head_k));
    const float freq_base_l  = model.get_rope_freq_base(cparams, il);
    const float freq_scale_l = model.get_rope_freq_scale(cparams, il);
    ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "q_resid", il);

    ggml_tensor * q = build_lora_mm(layer.wq_b, qr);

    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head_l, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head_l,
            ggml_row_size(q->type, n_embd_head_qk_nope));

    ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    if (hparams.use_mrope()) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        q_pe = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, q_pe), inp_pos, rope_factors,
                n_embd_head_qk_rope, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
        k_pe = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, k_pe), inp_pos, rope_factors,
                n_embd_head_qk_rope, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
    } else {
        q_pe = ggml_rope_ext(ctx0, q_pe, inp_pos, rope_factors,
                n_embd_head_qk_rope, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
        k_pe = ggml_rope_ext(ctx0, k_pe, inp_pos, rope_factors,
                n_embd_head_qk_rope, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
    }
    cb(q_pe, "q_pe", il);
    cb(k_pe, "k_pe", il);

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr", il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    ggml_tensor * Vcur = kv_cmpr;

    ggml_tensor * attn;

    if (hparams.is_swa(il)) {
        GGML_ASSERT(inp_swa != nullptr);
        attn = build_attn(inp_swa,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, layer.wv_b, kq_scale, il);
    } else {
        // as build_attn of the DSA input, with the cells of the picked pools instead of a top-k of cells
        const auto * mctx_mla = inp_dsa->mctx->get_mla();

        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, mctx_mla->cpy_k(ctx0, Kcur, inp_dsa->get_k_idxs_mla(), il));

        ggml_tensor * sel = build_pool_select(cur, qr, inp_pos, freq_base_l, layer,
                inp_dsa, inp_pool, inp_dsa->self_kq_mask_mla, il);

        const int64_t n_sel = sel->type == GGML_TYPE_I32 ? sel->ne[0] : (int64_t) hparams.indexer_top_k;

        ggml_tensor * k = mctx_mla->get_k(ctx0, il);
        ggml_tensor * v = ggml_view_4d(ctx0, k, kv_lora_rank, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

        attn = build_attn_mha(Qcur, k, v, nullptr, sel, layer.attn_sinks, layer.wv_b, n_sel, kq_scale, il);
    }
    cb(attn, "attn_kqv", il);

    ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, cur);
    gate = ggml_sigmoid(ctx0, gate);
    attn = ggml_mul(ctx0, attn, gate);
    cb(attn, "attn_gated", il);

    ggml_tensor * out = build_lora_mm(layer.wo, attn);
    out = build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(out, "attn_out", il);

    return out;
}

ggml_tensor * llm_build_hy_v4_flash::build_latent_moe(
        ggml_tensor * cur,
        int il) const {
    const auto & layer = model.layers[il];

    // the router scores the full-width input, the experts take the latent one
    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * routed_in = layer.ffn_routed_down
        ? build_lora_mm(layer.ffn_routed_down, cur)
        : cur;

    ggml_tensor * moe_out = build_moe_ffn(routed_in,
            nullptr,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il,
            logits);
    cb(moe_out, "ffn_moe_out", il);

    if (layer.ffn_routed_up) {
        moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);
        cb(moe_out, "ffn_moe_up", il);
    }

    ggml_tensor * shexp = build_ffn(cur,
            layer.ffn_up_shexp,   nullptr, nullptr,
            layer.ffn_gate_shexp, nullptr, nullptr,
            layer.ffn_down_shexp, nullptr, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(shexp, "ffn_shexp", il);

    return ggml_add(ctx0, moe_out, shexp);
}

bool llm_build_hy_v4_flash::keeps_planes() const {
    return cparams.n_rs_seq > 0 && ubatch.n_seq_tokens >= 2 && ubatch.n_seq_tokens <= 1 + cparams.n_rs_seq;
}

ggml_tensor * llm_build_hy_v4_flash::build_mtp_h_prev(
        llm_graph_input_rs * inp,
        ggml_tensor * h_all,
        int il) {
    const int64_t n_h          = hparams.n_embd_h();
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;
    GGML_ASSERT(inp != nullptr && n_h == n_embd && ubatch.equal_seqs() && n_seq_tokens * n_seqs == n_tokens);

    ggml_tensor * states_all = inp->mctx->get_h_l(il);
    ggml_tensor * prev       = build_rs(inp, states_all, n_h, n_seqs);

    ggml_tensor * rows = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, prev,  n_h, 1,            n_seqs),
            ggml_reshape_3d(ctx0, h_all, n_h, n_seq_tokens, n_seqs), 1);
    cb(rows, "mtp_h_rows", il);

    const auto   head     = inp->mctx->get_head();
    const auto   size     = inp->mctx->get_size();
    const size_t row_size = states_all->nb[1];

    const int64_t n_planes = (keeps_planes() && inp->keep < 0) ? n_seq_tokens : 1;
    for (int64_t j = 0; j < n_planes; ++j) {
        ggml_tensor * src = ggml_view_2d(ctx0, rows, n_h, n_seqs, rows->nb[2], (n_seq_tokens - j) * rows->nb[1]);
        ggml_tensor * dst = ggml_view_2d(ctx0, states_all, n_h, n_seqs, row_size, (size_t(j) * size + head) * row_size);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
    }

    if (inp->keep >= 0) {
        const int64_t n_keep = inp->keep;
        GGML_ASSERT(n_seqs == 1 && n_keep > 0 && n_keep <= n_seq_tokens);
        ggml_tensor * kept = inp->mctx->get_h_keep(il);
        GGML_ASSERT(kept != nullptr);
        ggml_tensor * src = ggml_view_2d(ctx0, rows, n_h, 1, rows->nb[2], n_keep * rows->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, kept));
    }

    ggml_tensor * h_prev = ggml_view_3d(ctx0, rows, n_h, n_seq_tokens, n_seqs, rows->nb[1], rows->nb[2], 0);
    return ggml_reshape_2d(ctx0, ggml_is_contiguous(h_prev) ? h_prev : ggml_cont(ctx0, h_prev), n_h, n_tokens);
}

// A draft step attends to the MTP block's KV and pooled-indexer cache rows of earlier tokens, so every token
// the trunk decodes writes those rows from its embedding and the previous token's collapsed hidden state.
// Nothing consumes the MTP block's output during trunk decode, so Q projection, attention, and MoE are skipped.
void llm_build_hy_v4_flash::build_mtp_cache(
        llm_graph_input_attn_k_dsa_iswa * inp_attn,
        ggml_tensor * embd,
        ggml_tensor * h_all,
        ggml_tensor * inp_pos) {
    const int    il    = n_layer;
    const auto & layer = model.layers[il];

    ggml_tensor * h_prev = build_mtp_h_prev(inp_attn->get_mtp_h(), h_all, il);

    ggml_tensor * e   = build_norm(embd,   layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * h   = build_norm(h_prev, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x   = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    ggml_tensor * cur = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

    const uint32_t kv_lora_rank        = hparams.n_lora_kv;
    const int64_t  n_embd_head_qk_rope = hparams.n_rot();
    const float    freq_base_l         = model.get_rope_freq_base(cparams, il);
    const float    freq_scale_l        = model.get_rope_freq_scale(cparams, il);
    ggml_tensor *  rope_factors        = model.get_rope_factors(cparams, il);

    ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    if (hparams.use_mrope()) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        k_pe = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, k_pe), inp_pos, rope_factors,
                n_embd_head_qk_rope, sections, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
    } else {
        k_pe = ggml_rope_ext(ctx0, k_pe, inp_pos, rope_factors,
                n_embd_head_qk_rope, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
    }
    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);

    auto       * inp_dsa  = inp_attn->get_dsa();
    const auto * mctx_mla = inp_dsa->mctx->get_mla();
    const auto * mctx_lid = inp_dsa->mctx->get_lid();

    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, mctx_mla->cpy_k(ctx0, Kcur, inp_dsa->get_k_idxs_mla(), il));

    const int64_t n_idx = hparams.indexer_head_size;
    ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, cur);
    ik = build_norm(ik, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * iv = build_lora_mm(layer.indexer_kpool_value, ik);
    ggml_tensor * ig = build_lora_mm(layer.indexer_kpool_gate, ik);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, iv, ig, 0), 2 * n_idx, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, packed, inp_dsa->get_k_idxs_lid(), il));
}

void llm_build_hy_v4_flash::build_mtp_draft() {
    const int    il    = n_layer;
    const auto & layer = model.layers[il];

    GGML_ASSERT(hparams.n_mtp == 1 && layer.nextn.eh_proj && "the model has no MTP head");

    ggml_tensor * inp_pos = build_inp_pos();
    if (hparams.use_mrope()) {
        inp_pos = hy_v4_flash_pos(ctx0, inp_pos, n_tokens);
    }

    llm_graph_input_attn_k_dsa * inp_dsa  = build_attn_inp_k_dsa();
    llm_graph_input_pool       * inp_pool = build_inp_pool(inp_dsa, /*is_mtp=*/true);
    ggml_tensor                * inp_out_ids = build_inp_out_ids();

    ggml_tensor * e = build_inp_embd(model.tok_embd);
    ggml_tensor * h = build_inp_mtp_h();

    e = build_norm(e, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    cb(cur, "mtp_eh_proj", il);

    // Single-stream sparse block (no hyper-connections or Engram on the MTP layer).
    ggml_tensor * residual = cur;
    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "attn_norm", il);
    cur = build_attention(inp_dsa, nullptr, inp_pool, cur, inp_pos, il);
    cur = ggml_add(ctx0, cur, residual);

    const bool unmasked_nextn = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    if (inp_out_ids && !unmasked_nextn) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    if (cur->ne[1] > 0) {
        residual = cur;
        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);
        cur = build_latent_moe(cur, il);
        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_out", il);
        cur = ggml_add(ctx0, cur, residual);
    }

    cur = build_norm(cur, layer.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
    res->t_h_nextn = cur;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (unmasked_nextn && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    if (mtp_argmax) {
        ggml_tensor * argmax = ggml_argmax(ctx0, cur);
        cb(argmax, "result_argmax", -1);
        res->t_argmax = argmax;
        ggml_build_forward_expand(gf, argmax);
    } else {
        res->t_logits = cur;
        ggml_build_forward_expand(gf, cur);
    }
}

llm_build_hy_v4_flash::llm_build_hy_v4_flash(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params),
    model(model) {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        build_mtp_draft();
        return;
    }

    const int64_t hc = hparams.dsv4_hc_mult;

    ggml_tensor * cur;

    ggml_tensor * inp_pos = build_inp_pos();
    if (hparams.use_mrope()) {
        inp_pos = hy_v4_flash_pos(ctx0, inp_pos, n_tokens);
    }

    // the sparse layers are in the DSA cache with their indexer, the sliding-window layers in the SWA cache
    llm_graph_input_attn_k_dsa_iswa * inp_attn = build_attn_inp_k_dsa_iswa();

    llm_graph_input_pool * inp_pool = build_inp_pool(inp_attn->get_dsa());

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Engram gathers go before the token embeddings so host splits stay small single-threaded lookups
    auto inp_eng = std::make_unique<llm_graph_input_hy_v4_flash>(
            model, inp_attn->get_dsa()->mctx->get_mla());
    std::vector<ggml_tensor *> engram_rows;
    std::vector<ggml_tensor *> engram_valid;
    for (int il = 0; ubatch.token && hparams.ple_n_heads > 0 && il < n_layer; ++il) {
        if (!hparams.is_ple(il)) {
            continue;
        }
        const int64_t n_cols = hparams.ple_n_heads;

        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols*n_tokens);
        ggml_set_input(ids);
        ggml_set_name(ids, ("engram_ids-" + std::to_string(il)).c_str());
        inp_eng->engram_ids.push_back(ids);

        ggml_tensor * valid = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_cols*n_tokens);
        ggml_set_input(valid);
        ggml_set_name(valid, ("engram_valid-" + std::to_string(il)).c_str());
        inp_eng->engram_valid.push_back(valid);
        engram_valid.push_back(valid);

        ggml_tensor * rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, ids);
        rows = ggml_reshape_3d(ctx0, rows, hparams.ple_head_dim, n_cols, n_tokens);
        cb(rows, "engram_rows", il);
        ggml_build_forward_expand(gf, rows);
        engram_rows.push_back(rows);
    }
    res->add_input(std::move(inp_eng));

    ggml_tensor * inp = build_inp_embd(model.tok_embd);

    // one embedding feeds hc parallel residual streams
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // Engram writes into the streams before the attention pre-mix reads them
        const int e = model.engram_index(il);
        if (e >= 0 && !engram_rows.empty()) {
            inpL = build_engram(inpL, engram_rows[e], engram_valid[e], il);
            cb(inpL, "engram_out", il);
        }

        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        cur = build_norm(attn_hc.cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(inp_attn->get_dsa(), inp_attn->get_swa(), inp_pool, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, attn_hc.post, il);
        cb(inpL, "hc_attn_out", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up,   nullptr, nullptr,
                    layer.ffn_gate, nullptr, nullptr,
                    layer.ffn_down, nullptr, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            cur = build_latent_moe(cur, il);
        }

        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_out", il);
    }

    const bool unmasked_nextn = cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    if (hparams.n_mtp > 0) {
        ggml_tensor * h_all = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
        cb(h_all, "hc_head", -1);

        h_all = build_norm(h_all, model.output_norm, nullptr, LLM_NORM_RMS, -1);

        build_mtp_cache(inp_attn, inp, h_all, inp_pos);

        cur = inp_out_ids ? ggml_get_rows(ctx0, h_all, inp_out_ids) : h_all;
        res->t_h_nextn = unmasked_nextn ? h_all : cur;
        cb(res->t_h_nextn, "h_nextn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
    } else {
        if (inp_out_ids && !unmasked_nextn) {
            ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd * hc, n_tokens);
            flat = ggml_get_rows(ctx0, flat, inp_out_ids);
            inpL = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
        }

        cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
        cb(cur, "hc_head", -1);

        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

        if (cparams.embeddings_nextn) {
            res->t_h_nextn = cur;
            cb(res->t_h_nextn, "h_nextn", -1);
            ggml_build_forward_expand(gf, res->t_h_nextn);
            if (unmasked_nextn && inp_out_ids) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            }
        }
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
