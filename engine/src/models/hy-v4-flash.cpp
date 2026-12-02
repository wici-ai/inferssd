// SPDX-License-Identifier: MIT
#include "models.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"

#include <cmath>

// hy_v4 iHC, gated MLA and sinks, plus: sparse and sliding-window layers over one MLA geometry,
// sandwich norms, and routed experts at n_expert_latent instead of n_embd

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

static int engram_index(const llama_hparams & hparams, int il) {
    if (hparams.ple_n_heads == 0 || !hparams.is_ple(il)) {
        return -1;
    }
    int e = 0;
    for (int j = 0; j < il; ++j) {
        e += hparams.is_ple(j);
    }
    return e;
}

static void engram_hash(const llama_model & model, int e, const llama_ubatch & ubatch,
        const std::vector<llama_token> & prev,
        std::vector<int32_t> & ids, std::vector<float> & valid) {
    const auto & hparams = model.hparams;
    const auto & engram_token_map = model.engram_token_map;
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = model.engram_multipliers.data()           + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;
    const int64_t    pad    = engram_token_map[model.engram_pad_id];

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? HY_V4_FLASH_ENGRAM_DEAD : engram_token_map[t];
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

    // Compute row indices once per batch before the SSD row gathers.
    std::vector<std::vector<int32_t>> ids(engram_ids.size());
    std::vector<std::vector<float>>   valid(engram_ids.size());
    for (size_t e = 0; e < engram_ids.size(); ++e) {
        engram_hash(model, (int) e, *ubatch, prev, ids[e], valid[e]);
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
    // the memory context is rebuilt for every batch, re-fetch it as deepseek41 does
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx)->get_mla();

    bool res = true;
    for (auto * t : engram_ids) {
        res &= t->ne[0] == (int64_t) (model.hparams.ple_n_heads*params.ubatch.n_tokens);
    }
    return res;
}

ggml_tensor * llm_build_hy_v4_flash::build_engram(
        const llama_model & model,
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
    ggml_tensor * kv = build_lora_mm(layer.engram_kv, r);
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

// the pools of the indexer, rebuilt from the cells of the indexer cache for every ubatch
class llm_build_hy_v4_flash::llm_graph_input_pool : public llm_graph_input_i {
public:
    llm_graph_input_pool(const llama_kv_cache_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_pool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, kpool);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx)->get_indexer();

        bool res = true;
        res &= pool_idxs->ne[1] == n_pool(mctx, params.cparams.n_seq_max, kpool);
        res &= tail_idxs->ne[1] == params.ubatch.n_tokens;
        return res;
    }

    // every cell can start a pool, plus one misaligned pool per sequence
    static int64_t n_pool(const llama_kv_cache_context * mctx, uint32_t n_seq_max, uint32_t kpool) {
        return mctx->get_n_kv()/kpool + n_seq_max;
    }

    ggml_tensor * pool_idxs = nullptr; // I32 [kpool, n_pool]
    ggml_tensor * pool_pos  = nullptr; // I32 [n_pool*n_pos_per_embd]
    ggml_tensor * pool_mask = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs = nullptr; // I32 [kpool, n_tokens]

    const llama_kv_cache_context * mctx;
    const uint32_t kpool;
};

llm_build_hy_v4_flash::llm_graph_input_pool * llm_build_hy_v4_flash::build_inp_pool(
        llm_graph_input_attn_k_dsa * inp_attn) {
    const auto * mctx_lid = inp_attn->indexer->mctx;

    const uint32_t kpool  = hparams.indexer_kpool;
    const int64_t  n_pool = llm_graph_input_pool::n_pool(mctx_lid, cparams.n_seq_max, kpool);

    auto inp = std::make_unique<llm_graph_input_pool>(mctx_lid, kpool);

    inp->pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool*hparams.n_pos_per_embd());
    inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_tokens);

    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_pos);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    return (llm_graph_input_pool *) res->add_input(std::move(inp));
}

// rotate only the trailing n_rot of each indexer head, leaving the head's front half untouched
ggml_tensor * llm_build_hy_v4_flash::build_indexer_rope(
        ggml_tensor * x, ggml_tensor * pos, int64_t n_idx, float freq_base, int il) const {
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
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    } else {
        back = ggml_rope_ext(ctx0, ggml_cont(ctx0, back), pos, nullptr, n_rot, rope_type, n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    }
    cb(back, "indexer_rope", il);

    return ggml_concat(ctx0, ggml_cont(ctx0, front), back, 0);
}

// the cells a token attends to: the best scored pools of its sequence plus its own pool
ggml_tensor * llm_build_hy_v4_flash::build_pool_select(
        ggml_tensor * cur, ggml_tensor * qr, ggml_tensor * inp_pos, float freq_base,
        const llama_layer & layer,
        llm_graph_input_attn_k_dsa * inp_attn, llm_graph_input_pool * inp_pool,
        ggml_tensor * kq_mask, int il) {
    const auto * mctx_lid = inp_attn->indexer->mctx;

    const int64_t n_idx_head = hparams.indexer_n_head;
    const int64_t n_idx      = hparams.indexer_head_size;
    const int64_t kpool      = hparams.indexer_kpool;
    const int64_t n_pool     = inp_pool->pool_idxs->ne[1];
    const int64_t n_kv       = mctx_lid->get_n_kv();

    // the query comes from the q lora residual of the main attention
    ggml_tensor * iq = build_lora_mm(layer.indexer_attn_q_b, qr);
    iq = ggml_reshape_3d(ctx0, iq, n_idx, n_idx_head, n_tokens);
    iq = build_indexer_rope(iq, inp_pos, n_idx, freq_base, il);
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
    ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, packed, inp_attn->indexer->get_k_idxs(), il));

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
    pooled = build_norm(pooled, layer.indexer_comp_norm, nullptr, LLM_NORM_RMS, il);
    pooled = build_indexer_rope(ggml_reshape_3d(ctx0, pooled, n_idx, 1, n_pool), inp_pool->pool_pos, n_idx, freq_base, il);
    cb(pooled, "indexer_pool_k", il);

    ggml_tensor * weights = build_lora_mm(layer.indexer_proj, cur);
    weights = ggml_scale(ctx0, weights, 1.0f / sqrtf(float(n_idx * n_idx_head)));
    cb(weights, "indexer_weights", il);

    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, pooled, weights, inp_pool->pool_mask);
    cb(score, "indexer_score", il);

    // the token's own pool is always kept, so it does not take a pick
    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool - hparams.indexer_kpool_select_tail);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered

    ggml_tensor * tail = hparams.indexer_kpool_select_tail ? inp_pool->tail_idxs : nullptr;

    // The fused mask drops picks whose pool score is -inf and preserves the causal mask.
    ggml_tensor * sel = ggml_top_k_mask(ctx0, kq_mask, top_k, score, inp_pool->pool_idxs, tail);
    cb(sel, "indexer_sel", il);
    return sel;
}

ggml_tensor * llm_build_hy_v4_flash::build_attention(
        const llama_model & model,
        llm_graph_input_attn_k_dsa * inp_attn,
        llm_graph_input_pool * inp_pool,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) {
    const auto & layer = model.layers[il];

    const int64_t n_head_l            = hparams.n_head(il);
    const int64_t n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank       = hparams.n_lora_kv;

    const float kq_scale    = 1.0f / sqrtf(float(n_embd_head_k));
    const float freq_base_l = model.get_rope_freq_base(cparams, il);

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
        q_pe = hy_v4_flash_rope_to_neox(ctx0, q_pe);
        k_pe = hy_v4_flash_rope_to_neox(ctx0, k_pe);
    }
    const auto rotate = [&](ggml_tensor * x) {
        const float scale = model.get_rope_freq_scale(cparams, il);
        if (hparams.use_mrope()) {
            auto sections = hparams.rope_sections;
            return ggml_rope_multi(ctx0, x, inp_pos, nullptr, n_rot, sections.data(), rope_type, n_ctx_orig,
                    freq_base_l, scale, ext_factor, attn_factor, beta_fast, beta_slow);
        }
        return ggml_rope_ext(ctx0, x, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig,
                freq_base_l, scale, ext_factor, attn_factor, beta_fast, beta_slow);
    };
    q_pe = rotate(q_pe);
    cb(q_pe, "q_pe", il);
    k_pe = rotate(k_pe);
    cb(k_pe, "k_pe", il);

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr", il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    // rope goes last so build_rope_shift() can shift the cache in place
    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    ggml_tensor * Vcur = kv_cmpr;

    ggml_tensor * attn;

    if (hparams.is_swa(il)) {
        attn = build_attn(inp_attn->swa.get(),
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, layer.wv_b, kq_scale, il);
    } else {
        // as build_attn of the DSA input, with the cells of the picked pools instead of a top-k of cells
        const auto * mctx_mla = inp_attn->mla->mctx;

        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, mctx_mla->cpy_k(ctx0, Kcur, inp_attn->mla->get_k_idxs(), il));

        ggml_tensor * sel = build_pool_select(cur, qr, inp_pos, freq_base_l, layer,
                inp_attn, inp_pool, inp_attn->mla->get_kq_mask(), il);

        const int64_t n_sel = hparams.indexer_top_k;

        ggml_tensor * k = mctx_mla->get_k(ctx0, il);
        ggml_tensor * v = ggml_view_4d(ctx0, k, kv_lora_rank, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

        attn = build_attn_mha(Qcur, k, v, nullptr, sel, layer.attn_sinks, layer.wv_b, n_sel, kq_scale, il);
    }
    cb(attn, "attn_kqv", il);

    ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, cur, layer.wqkv_gate_s);
    gate = ggml_sigmoid(ctx0, gate);
    attn = ggml_mul(ctx0, attn, gate);
    cb(attn, "attn_gated", il);

    ggml_tensor * out = build_lora_mm(layer.wo, attn, layer.wo_s);
    out = build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(out, "attn_out", il);

    return out;
}

ggml_tensor * llm_build_hy_v4_flash::build_latent_moe(
        const llama_model & model,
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
            logits, layer.ffn_gate_up_exps, layer.ffn_up_exps_s, layer.ffn_gate_exps_s, layer.ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);

    if (layer.ffn_routed_up) {
        moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);
        cb(moe_out, "ffn_moe_up", il);
    }

    ggml_tensor * shexp = build_ffn(cur,
            layer.ffn_up_shexp, nullptr, layer.ffn_up_shexp_s,
            layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
            layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
            NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(shexp, "ffn_shexp", il);

    return ggml_add(ctx0, moe_out, shexp);
}

llm_build_hy_v4_flash::llm_build_hy_v4_flash(const llama_model & model, const llm_graph_params & params) :
    llm_build_hy_v4_hc(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    ggml_tensor * cur;

    ggml_tensor * inp_pos = build_inp_pos();
    if (hparams.use_mrope()) {
        inp_pos = hy_v4_flash_pos(ctx0, inp_pos, n_tokens);
    }

    // the sparse layers are in the DSA cache with their indexer, the sliding-window layers in the SWA cache
    llm_graph_input_attn_k_dsa * inp_attn = build_attn_inp_k_dsa();

    llm_graph_input_pool * inp_pool = build_inp_pool(inp_attn);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Engram gathers go before the token embeddings, so the mixed embd copies after them land on the GPU
    // and the host split keeps only small single threaded lookups
    auto inp_eng = std::make_unique<llm_graph_input_hy_v4_flash>(
            model, inp_attn->mla->mctx);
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
        const int e = engram_index(hparams, il);
        if (e >= 0 && !engram_rows.empty()) {
            inpL = build_engram(model, inpL, engram_rows[e], engram_valid[e], il);
            cb(inpL, "engram_out", il);
        }

        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        cur = build_norm(attn_hc.cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(model, inp_attn, inp_pool, cur, inp_pos, il);

        inpL = ggml_dsv4_hc_post(ctx0, cur, residual, attn_hc.post, nullptr);
        cb(inpL, "hc_attn_out", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up, nullptr, layer.ffn_up_s,
                    layer.ffn_gate, nullptr, layer.ffn_gate_s,
                    layer.ffn_down, nullptr, layer.ffn_down_s,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            cur = build_latent_moe(model, cur, il);
        }

        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_out", il);

        inpL = ggml_dsv4_hc_post(ctx0, cur, residual, ffn_hc.post, nullptr);
        cb(inpL, "l_out", il);
    }

    // The target graph emits only requested token rows.
    if (inp_out_ids) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd * hc, n_tokens);
        flat = ggml_get_rows(ctx0, flat, inp_out_ids);
        inpL = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
    }

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
