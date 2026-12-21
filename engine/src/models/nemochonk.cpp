#include "models.h"

#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>

static ggml_tensor * nemochonk_mul_mat_rot(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];

    ggml_tensor * res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur) / n);
    res = ggml_mul_mat(ctx, rot, res);
    return ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

llm_build_nemochonk::llm_build_nemochonk(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params),
    model(model) {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        build_mtp_draft();
        return;
    }

    auto * inp         = build_inp_mem_hybrid();
    auto * inp_out_ids = build_inp_out_ids();

    ggml_tensor * x = build_trunk(inp);

    if (inp_out_ids) {
        x = ggml_get_rows(ctx0, x, inp_out_ids);
    }

    if (hparams.n_mtp > 0) {
        res->t_h_nextn = x;
        cb(res->t_h_nextn, "h_nextn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
    }

    cb(x, "result_norm", -1);
    res->t_embd = x;

    ggml_tensor * logits = build_lora_mm(model.output, x, nullptr, GGML_PREC_F32);
    cb(logits, "result_output", -1);
    res->t_logits = logits;

    ggml_build_forward_expand(gf, logits);
}

ggml_tensor * llm_build_nemochonk::build_trunk(llm_graph_input_mem_hybrid * inp) {
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "inp_embd", -1);

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const auto * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->get_attn()->mctx->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto hc_weight_supported = [&](ggml_tensor * t) {
        if (!t) {
            return true;
        }
        // The fused ops read the base weights directly. Keep build_lora_mm for adapted weights.
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(t)) {
                return false;
            }
        }
        return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16;
    };
    bool use_hc_fused = cparams.ssd_hc_fused && hc_weight_supported(model.hc_head_read);
    for (int il = 0; il < n_layer && use_hc_fused; ++il) {
        const auto & l = model.layers[il];
        use_hc_fused =
                hc_weight_supported(l.hc_attn_read)  &&
                hc_weight_supported(l.hc_moe_read)   &&
                hc_weight_supported(l.hc_attn_mix)   &&
                hc_weight_supported(l.hc_attn_write) &&
                hc_weight_supported(l.hc_ffn_read)   &&
                hc_weight_supported(l.hc_ffn_mix)    &&
                hc_weight_supported(l.hc_ffn_write);
    }

    ggml_tensor * streams = use_hc_fused
            ? ggml_repeat_4d(
                    ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, n_stream, n_tokens, 1)
            : ggml_repeat_4d(
                    ctx0, ggml_reshape_2d(ctx0, inpL, 1, n_embd * n_tokens), n_stream, n_embd * n_tokens, 1, 1);

    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        ggml_tensor * sum = use_hc_fused
                ? ggml_dsv4_hc_pre(ctx0, streams, weights)
                : ggml_reshape_2d(ctx0, build_lora_mm(weights, streams, nullptr, GGML_PREC_F32), n_embd, n_tokens);
        return build_norm(sum, norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        if (use_hc_fused) {
            // mix is stored as [src_stream, dst_stream] for mul_mat(mix, streams);
            // ggml_dsv4_hc_post indexes comb as [dst_stream, src_stream, tok].
            streams = ggml_dsv4_hc_post(ctx0, update, streams, weights, ggml_transpose(ctx0, mix));
            return;
        }
        ggml_tensor * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        ggml_tensor * u = ggml_reshape_2d(ctx0, update, 1, n_embd * n_tokens);
        streams = ggml_add(ctx0,
                build_lora_mm(mix, streams, nullptr, GGML_PREC_F32),
                build_lora_mm(w, u, nullptr, GGML_PREC_F32));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];

        ggml_tensor * cur      = read(l.hc_attn_read, l.attn_norm, il);
        ggml_tensor * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp->get_attn(), mctx_idx, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);

        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }

        cb(streams, "l_out", il);
    }

    ggml_tensor * h_all = read(model.hc_head_read, model.output_norm, -1);

    if (hparams.n_mtp > 0) {
        build_mtp_cache(inp, inpL, h_all);
    }

    return h_all;
}

ggml_tensor * llm_build_nemochonk::build_mtp_h_prev(
        llm_graph_input_rs * inp,
        ggml_tensor *        h_all,
        int                  il) {
    const int64_t n_h          = hparams.n_embd_h();
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;
    GGML_ASSERT(n_h == n_embd && ubatch.equal_seqs() && n_seq_tokens * n_seqs == n_tokens);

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

void llm_build_nemochonk::build_mtp_cache(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor *                embd,
        ggml_tensor *                h_all) {
    const int    il = n_layer;
    const auto & l  = model.layers[il];

    ggml_tensor * h_prev = build_mtp_h_prev(inp->get_recr(), h_all, il);

    ggml_tensor * e = build_norm(embd,   l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * h = build_norm(h_prev, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    ggml_tensor * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);

    auto * inp_attn       = inp->get_attn();
    const auto * mctx_attn = inp_attn->mctx;
    const auto * mctx_hyb  = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const auto * mctx_idx  = mctx_hyb->get_idx();

    ggml_tensor * k_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * v_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);

    ggml_tensor * k_rot = mctx_attn->get_k_rot(il);
    ggml_tensor * v_rot = mctx_attn->get_v_rot(il);
    if (k_rot) {
        k_cur = nemochonk_mul_mat_rot(ctx0, k_cur, k_rot);
    }
    if (v_rot) {
        v_cur = nemochonk_mul_mat_rot(ctx0, v_cur, v_rot);
    }

    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, mctx_attn->cpy_k(ctx0, k_cur, inp_attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_attn->cpy_v(ctx0, v_cur, inp_attn->get_v_idxs(), il));

    if (mctx_idx) {
        const int64_t dim = hparams.indexer_head_size;
        ggml_tensor * ik = build_lora_mm(l.indexer_attn_k, cur);
        ik = build_norm(ik, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
        ik = ggml_reshape_3d(ctx0, ik, dim, 1, n_tokens);
        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, ik, inp_attn->get_k_idxs(), il));
    }
}

void llm_build_nemochonk::build_mtp_draft() {
    const int    il = n_layer;
    const auto & l  = model.layers[il];

    GGML_ASSERT(hparams.n_mtp == 1 && l.nextn.eh_proj && "the model has no MTP head");

    const auto * mctx_mtp = static_cast<const llama_memory_hybrid_idx_mtp_context *>(mctx);
    const auto * mctx_idx = mctx_mtp->get_idx();
    auto * inp_attn       = build_attn_inp_kv_from(mctx_mtp->get_attn(), mctx_idx ? mctx_idx->get_generation() : 0u);
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp_attn->mctx->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * e           = build_inp_embd(model.tok_embd);
    ggml_tensor * h           = build_inp_mtp_h();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x   = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    ggml_tensor * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * attn_out = build_mqa(inp_attn, mctx_idx, cur, il);

    if (inp_out_ids) {
        x        = ggml_get_rows(ctx0, x,        inp_out_ids);
        attn_out = ggml_get_rows(ctx0, attn_out, inp_out_ids);
    }

    ggml_tensor * residual = ggml_add(ctx0, x, attn_out);
    if (residual->ne[1] > 0) {
        cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * routed = l.ffn_pre_exp_norm
                ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il)
                : cur;
        residual = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    }

    ggml_tensor * out = build_norm(residual, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
    res->t_h_nextn = out;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    cb(out, "result_norm", -1);
    res->t_embd = out;

    ggml_tensor * logits = build_lora_mm(model.output, out, nullptr, GGML_PREC_F32);
    cb(logits, "result_output", -1);
    if (mtp_argmax) {
        ggml_tensor * argmax = ggml_argmax(ctx0, logits);
        cb(argmax, "result_argmax", -1);
        res->t_argmax = argmax;
        ggml_build_forward_expand(gf, argmax);
    } else {
        res->t_logits = logits;
        ggml_build_forward_expand(gf, logits);
    }
}

ggml_tensor * llm_build_nemochonk::build_mqa(
        llm_graph_input_attn_kv *      inp_attn,
        const llama_kv_cache_context * mctx_idx,
        ggml_tensor *                  x,
        int                            il) {
    const auto & l = model.layers[il];

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);

    ggml_tensor * mask = build_indexer_mask(inp_attn, mctx_idx, x, il);
    const int64_t n_kv_max = mask ? std::min<int64_t>(mctx_idx->get_n_kv(), (int64_t) hparams.indexer_top_k) : 0;

    return build_attn(inp_attn, l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr,
            1.0f / sqrtf(float(n_embd_head_k)), il, mask, n_kv_max);
}

ggml_tensor * llm_build_nemochonk::build_indexer_mask(
        llm_graph_input_attn_kv *      inp_attn,
        const llama_kv_cache_context * mctx_idx,
        ggml_tensor *                  x,
        int                            il) {
    GGML_ASSERT(mctx_idx != nullptr);

    const auto & l     = model.layers[il];
    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    ggml_tensor * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    cb(k, "indexer_k", il);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k, inp_attn->get_k_idxs(), il));

    if (mctx_idx->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    ggml_tensor * keys     = mctx_idx->get_k(ctx0, il);
    const int64_t streams  = keys->ne[3];
    const int64_t tokens   = n_tokens / streams;

    ggml_tensor * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);

    ggml_tensor * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f / sqrtf(float(dim * heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    const int64_t n_kv_lid = keys->ne[2];
    const int64_t n_top_k  = std::min<int64_t>(n_kv_lid, (int64_t) hparams.indexer_top_k);
    const auto *  mctx_attn = inp_attn->mctx;
    ggml_tensor * k_attn    = mctx_attn->get_k(ctx0, il);
    ggml_tensor * v_attn    = mctx_attn->get_v(ctx0, il);

    const bool fa_sparse_ok =
            streams == 1 &&
            n_kv_lid == mctx_attn->get_n_kv() &&
            k_attn != nullptr && v_attn != nullptr &&
            k_attn->ne[3] == 1 && v_attn->ne[3] == 1 &&
            can_use_fa_sparse_idx(model.dev_layer(il),
                    n_embd_head_k, n_embd_head_v,
                    n_tokens, n_kv_lid, n_head, hparams.n_head_kv(il), 1, n_top_k,
                    k_attn->type, v_attn->type, false);

    const int64_t n_tile = indexer_tile_tokens(n_kv_lid, n_tokens);
    ggml_tensor * mask_or_vis = inp_attn->self_kq_visible ? inp_attn->self_kq_visible : inp_attn->self_kq_mask;
    if (fa_sparse_ok && mask_or_vis &&
            (mask_or_vis->type == GGML_TYPE_I32 || mask_or_vis->type == GGML_TYPE_F16) &&
            can_use_lightning_indexer_select(model.dev_layer(il),
                    dim, heads, n_tokens, n_kv_lid, keys->type,
                    0, n_top_k, 0, n_kv_lid, 0, 0, n_tile,
                    mask_or_vis->type == GGML_TYPE_I32, /*per_token_weights=*/true)) {
        ggml_tensor * sel = ggml_lightning_indexer_select(
                ctx0, q, keys, weights, mask_or_vis, nullptr, nullptr,
                (int32_t) n_top_k, (int32_t) n_kv_lid, 0, 0, (int32_t) n_tile);
        cb(sel, "kq_mask_dsa", il);
        ggml_build_forward_expand(gf, sel);
        return sel;
    }

    ggml_tensor * mask = inp_attn->self_kq_mask;
    ggml_tensor * kq_mask_lid = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);
    ggml_tensor * scores = ggml_lightning_indexer(ctx0, q, keys, weights, kq_mask_lid);
    cb(scores, "indexer_score", il);

    ggml_tensor * indices = ggml_cont(ctx0, ggml_top_k(ctx0, scores, n_top_k));
    cb(indices, "indexer_top_k", il);

    ggml_tensor * top_k_mask = build_top_k_mask(mask, indices, model.dev_layer(il), il);
    cb(top_k_mask, "kq_mask_dsa", il);
    return top_k_mask;
}

ggml_tensor * llm_build_nemochonk::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];

    ggml_tensor * logits = build_lora_mm(l.ffn_gate_inp, routed);
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            nullptr,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used,
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);

    ggml_tensor * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);

    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llm_build_nemochonk::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l        = model.layers[il];
    const int64_t h       = hparams.ssm_n_group;
    const int64_t d       = hparams.ssm_d_state;
    const int64_t v       = hparams.ssm_d_inner / h;
    const int64_t r       = hparams.ssm_householder_count;
    const int64_t d_conv  = hparams.ssm_d_conv;
    const int64_t t       = ubatch.n_seq_tokens;
    const int64_t s       = ubatch.n_seqs;
    const int64_t channels = h * (d + r * (d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t * s == n_tokens);

    ggml_tensor * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);

    const auto * mctx_cur = inp->mctx;
    const auto   kv_head  = mctx_cur->get_head();
    const int64_t state_cols = d_conv - 1;

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * conv_state = build_rs(inp, conv_states_all, hparams.n_embd_r(), s);
    conv_state = ggml_reshape_3d(ctx0, conv_state, state_cols, channels, s);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_state, ggml_transpose(ctx0, qkv), 0);

    ggml_tensor * last_conv = ggml_view_3d(ctx0, conv_input, state_cols, channels, s,
            conv_input->nb[1], conv_input->nb[2],
            ggml_row_size(conv_input->type, conv_input->ne[0] - state_cols));
    ggml_tensor * conv_dst = ggml_view_3d(ctx0, conv_states_all, state_cols, channels, s,
            ggml_row_size(conv_states_all->type, state_cols),
            conv_states_all->nb[1],
            kv_head * conv_states_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, last_conv, conv_dst));
    build_conv_keep(inp, conv_input, state_cols, channels, il);
    build_conv_planes(inp, conv_states_all, conv_input, state_cols, channels);

    ggml_tensor * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width * mixed->nb[0], width * h * mixed->nb[0], mixed->nb[1], offset * mixed->nb[0]);
    };

    ggml_tensor * q     = build_gdn_l2_norm(ctx0, part(0,                d, 1), 1e-6f);
    ggml_tensor * k     = build_gdn_l2_norm(ctx0, part(h * d,            d, r), 1e-6f);
    ggml_tensor * value = ggml_cont(ctx0,         part(h * d * (1 + r),  v, r));

    ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    ggml_tensor * g    = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);

    ggml_tensor * states_all = mctx_cur->get_s_l(il);
    ggml_tensor * state = ggml_reshape_4d(ctx0, build_rs(inp, states_all, hparams.n_embd_s(), s), d, d, h, s);

    ggml_tensor * q_in = ggml_reshape_4d(ctx0, q,     d, h, t * r, s);
    ggml_tensor * k_in = ggml_reshape_4d(ctx0, k,     d, h, t * r, s);
    ggml_tensor * v_in = ggml_reshape_4d(ctx0, value, d, h, t * r, s);
    ggml_tensor * g_in = ggml_reshape_4d(ctx0, g,     1, h, t * r, s);
    ggml_tensor * b_in = ggml_reshape_4d(ctx0, beta,  1, h, t * r, s);

    std::pair<ggml_tensor *, ggml_tensor *> attn_out;
    if (keeps_planes() && inp->keep < 0) {
        attn_out = build_delta_net_planes(inp, states_all, q_in, k_in, v_in, g_in, b_in, state, il, r);
    } else {
        attn_out = build_delta_net_keep(inp, q_in, k_in, v_in, g_in, b_in, state, il, r);
    }

    ggml_tensor * out       = attn_out.first;
    ggml_tensor * new_state = attn_out.second;
    if (new_state) {
        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                        ggml_view_1d(ctx0, states_all, hparams.n_embd_s() * s,
                                kv_head * hparams.n_embd_s() * ggml_element_size(states_all))));
    }

    if (!ggml_is_contiguous(out)) {
        out = ggml_cont(ctx0, out);
    }
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r * out->nb[2], (r - 1) * out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v * h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wqkv_gate, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v * h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
