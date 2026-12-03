#include "models.h"

#include <cmath>

// streams are kept stream-innermost: [n_stream, n_embd, n_tokens]
ggml_tensor * llm_build_metis16::stream_mean(ggml_tensor * x) const {
    ggml_tensor * mean = ggml_mean(ctx0, ggml_reshape_2d(ctx0, x, x->ne[0], x->ne[1]*x->ne[2]));
    return ggml_reshape_2d(ctx0, mean, x->ne[1], x->ne[2]);
}

// returns the normalized sublayer input
ggml_tensor * llm_build_metis16::hc_read(ggml_tensor * x, ggml_tensor * mix, ggml_tensor * read, ggml_tensor * norm,
        int p, ggml_tensor ** mixed, int il) const {
    const int64_t n_s = x->ne[0];
    ggml_tensor * x2 = ggml_reshape_2d(ctx0, x, n_s, x->ne[1]*x->ne[2]);

    ggml_tensor * m = ggml_view_2d(ctx0, mix, n_s, n_s, mix->nb[1], p*mix->nb[2]);
    *mixed = build_lora_mm(m, x2);

    ggml_tensor * r   = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, read, n_s, p*read->nb[1]), n_s, 1);
    ggml_tensor * src = ggml_reshape_2d(ctx0, build_lora_mm(r, x2), x->ne[1], x->ne[2]);
    return build_norm(src, norm, NULL, LLM_NORM_RMS, il);
}

ggml_tensor * llm_build_metis16::hc_write(ggml_tensor * mixed, ggml_tensor * write, ggml_tensor * update, int p) const {
    const int64_t n_s = mixed->ne[0];
    ggml_tensor * w   = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, write, n_s, p*write->nb[1]), 1, n_s);
    ggml_tensor * u   = ggml_reshape_2d(ctx0, update, 1, update->ne[0]*update->ne[1]);
    ggml_tensor * out = ggml_add(ctx0, mixed, build_lora_mm(w, u));
    return ggml_reshape_3d(ctx0, out, n_s, update->ne[0], update->ne[1]);
}

// blends the retrieved entries into the streams; returns their summary
ggml_tensor * llm_build_metis16::mem_read(const llama_metis16_weights & weights, ggml_tensor ** x) const {
    const int64_t n_s = (*x)->ne[0];
    const int64_t n_m = hparams.metis_n_mem;

    ggml_tensor * x_e = ggml_cont(ctx0, ggml_permute(ctx0, *x, 1, 0, 2, 3));

    ggml_tensor * q = build_lora_mm(weights.depth_mem_query, ggml_reshape_2d(ctx0, x_e, n_embd, n_s*n_tokens));
    q = ggml_reshape_3d(ctx0, ggml_add(ctx0, q, weights.depth_mem_query_b), n_m, n_s, n_tokens);

    ggml_tensor * kq = ggml_mul_mat(ctx0, bank_k, q);
    kq = ggml_soft_max_ext(ctx0, kq, nullptr, 1.0f/sqrtf(float(n_m)), 0.0f);

    ggml_tensor * ret  = ggml_mul_mat(ctx0, bank_vt, kq);
    ggml_tensor * proj = build_lora_mm(weights.depth_mem_out, ggml_reshape_2d(ctx0, ret, n_m, n_s*n_tokens));
    proj = ggml_reshape_3d(ctx0, ggml_add(ctx0, proj, weights.depth_mem_out_b), n_embd, n_s, n_tokens);

    ggml_tensor * gate = ggml_sum_rows(ctx0, ggml_mul(ctx0, x_e, weights.depth_mem_stream_gate));
    gate = ggml_sigmoid(ctx0, ggml_add(ctx0, gate, ggml_reshape_2d(ctx0, weights.depth_mem_stream_gate_b, 1, n_s)));

    ggml_tensor * proj_s = ggml_cont(ctx0, ggml_permute(ctx0, proj, 1, 0, 2, 3));
    *x = ggml_add(ctx0, *x, ggml_mul(ctx0, proj_s, ggml_reshape_3d(ctx0, gate, n_s, 1, n_tokens)));

    return stream_mean(proj_s);
}

void llm_build_metis16::mem_write(const llama_metis16_weights & weights, ggml_tensor * x, ggml_tensor * summary,
        ggml_tensor * entropy, ggml_tensor * confidence, ggml_tensor * cont, int entry) {
    const int64_t n_m = hparams.metis_n_mem;

    if (cont == nullptr) {
        cont = ggml_scale(ctx0, confidence, 0.0f);
    }
    ggml_tensor * meta = ggml_concat(ctx0, ggml_concat(ctx0, summary, entropy, 0), ggml_concat(ctx0, confidence, cont, 0), 0);

    ggml_tensor * e = ggml_add(ctx0, build_lora_mm(weights.depth_mem_state_write, stream_mean(x)), build_lora_mm(weights.depth_mem_meta_write, meta));
    e = ggml_add(ctx0, e, ggml_view_1d(ctx0, weights.depth_mem_entry_bias, n_m, entry*weights.depth_mem_entry_bias->nb[1]));

    ggml_tensor * k = ggml_add(ctx0, build_lora_mm(weights.depth_mem_key, e), weights.depth_mem_key_b);
    ggml_tensor * v = ggml_add(ctx0, build_lora_mm(weights.depth_mem_value, e), weights.depth_mem_value_b);
    k = ggml_reshape_3d(ctx0, k, n_m, 1, n_tokens);
    v = ggml_reshape_3d(ctx0, v, 1, n_m, n_tokens);
    bank_k  = bank_k  ? ggml_concat(ctx0, bank_k,  k, 1) : k;
    bank_vt = bank_vt ? ggml_concat(ctx0, bank_vt, v, 0) : v;
}

ggml_tensor * llm_build_metis16::route_features(const llama_metis16_weights & weights, ggml_tensor * state,
        ggml_tensor * summary, ggml_tensor * diff, ggml_tensor * history) const {
    ggml_tensor * f = build_lora_mm(weights.depth_mem_route_state, state);
    if (summary) {
        f = ggml_add(ctx0, f, build_lora_mm(weights.depth_mem_route_retr, summary));
    }
    if (diff) {
        f = ggml_add(ctx0, f, build_lora_mm(weights.depth_mem_route_diff, diff));
    }
    if (history) {
        f = ggml_add(ctx0, f, build_lora_mm(weights.depth_mem_route_hist, history));
    }
    return ggml_tanh(ctx0, ggml_add(ctx0, f, weights.depth_mem_route_b));
}

llm_build_metis16::llm_build_metis16(const llama_model & model, const llm_graph_params & params) :
    llm_build_mamba_base(params) {
    const auto & weights = model.metis16;

    const int64_t n_s      = hparams.dsv4_hc_mult;
    const int     n_p      = hparams.metis_n_pass;
    const int     n_phys   = hparams.n_weight_layers();
    const int64_t n_r      = hparams.metis_n_route;
    const int64_t n_hd     = hparams.n_embd_head_k();
    const int64_t n_exp    = hparams.n_expert;
    const int64_t n_used   = hparams.n_expert_used;

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, 1, n_embd, n_tokens), n_s, n_embd, n_tokens, 1);
    // The raw converter writes the stream embedding in the output precision.
    auto * stream_embd = weights.stream_embd;
    if (stream_embd->type != x->type) {
        stream_embd = ggml_cast(ctx0, stream_embd, x->type);
    }
    x = ggml_add(ctx0, x, stream_embd);
    cb(x, "streams_in", -1);

    ggml_tensor * prev_state = stream_mean(x);
    ggml_tensor * history    = nullptr; // routing history, [n_route, n_tokens]
    ggml_tensor * cont       = nullptr; // depth head reading of the last pass, [1, n_tokens]
    int n_entry = 0;

    for (int p = 0; p < n_p; ++p) {
        ggml_tensor * summ = nullptr;
        ggml_tensor * ent  = nullptr;
        ggml_tensor * conf = nullptr;

        for (int il_p = 0; il_p < n_phys; ++il_p) {
            const int il = p*n_phys + il_p;
            const auto & layer = model.layers[il];
            const bool is_attn  = !hparams.is_recurrent(il);
            const bool writes   = is_attn || il_p == n_phys - 1;

            ggml_tensor * retrieved = bank_k ? mem_read(weights, &x) : nullptr;
            ggml_tensor * feats = route_features(weights, stream_mean(x), retrieved, nullptr, history);

            ggml_tensor * mixed = nullptr;
            ggml_tensor * cur = hc_read(x, layer.hc_attn_mix, layer.hc_attn_read, layer.attn_norm, p, &mixed, il);
            if (is_attn) {
                ggml_tensor * qkv  = build_lora_mm(layer.wqkv, cur, layer.wqkv_s);
                ggml_tensor * lora = build_lora_mm(layer.attn_pass_lora_up, build_lora_mm(layer.attn_pass_lora_down, cur));
                qkv = ggml_add(ctx0, qkv, ggml_mul(ctx0, lora, ggml_view_1d(ctx0, layer.attn_pass_gate, 1, p*layer.attn_pass_gate->nb[0])));

                const int64_t n_head    = hparams.n_head(il);
                const int64_t n_head_kv = hparams.n_head_kv(il);
                const size_t  es        = ggml_element_size(qkv);
                ggml_tensor * Q = ggml_cont(ctx0, ggml_view_3d(ctx0, qkv, n_hd, n_head,    n_tokens, n_hd*es, qkv->nb[1], 0));
                ggml_tensor * K = ggml_cont(ctx0, ggml_view_3d(ctx0, qkv, n_hd, n_head_kv, n_tokens, n_hd*es, qkv->nb[1], n_hd*n_head*es));
                ggml_tensor * V = ggml_cont(ctx0, ggml_view_3d(ctx0, qkv, n_hd, n_head_kv, n_tokens, n_hd*es, qkv->nb[1], n_hd*(n_head + n_head_kv)*es));

                cur = build_attn(inp->get_attn(), layer.wo, nullptr, layer.wo_s, Q, K, V, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_hd)), il);
            } else {
                cur = build_mamba2_layer(inp->get_recr(), cur, model, ubatch, il);
            }
            cb(cur, "mixer_out", il);
            x = hc_write(mixed, layer.hc_attn_write, cur, p);

            cur = hc_read(x, layer.hc_ffn_mix, layer.hc_ffn_read, layer.ffn_norm, p, &mixed, il);
            {
                ggml_tensor * latent = build_lora_mm(layer.ffn_latent_down, cur);
                ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, ggml_concat(ctx0, latent, feats, 0));
                logits = ggml_add(ctx0, logits, layer.ffn_gate_inp_b);

                // the balance bias picks the experts; the weights come from the unbiased logits
                ggml_tensor * selected = ggml_argsort_top_k(ctx0, ggml_add(ctx0, logits, layer.ffn_exp_probs_b), n_used);

                ggml_tensor * moe_out = build_moe_ffn(latent, nullptr, nullptr, nullptr, layer.ffn_down_exps, nullptr,
                        n_exp, n_used, LLM_FFN_SILU, false, 0.0f, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT, il,
                        logits, layer.ffn_gate_up_exps,
                        layer.ffn_up_exps_s, nullptr, layer.ffn_down_exps_s,
                        0, 0.0f, 0, nullptr, 1e-5f, selected);
                ggml_tensor * shexp = build_ffn(latent,
                        layer.ffn_up_shexp,   nullptr, layer.ffn_up_shexp_s,
                        layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                        layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cur = build_lora_mm(layer.ffn_latent_up, ggml_add(ctx0, moe_out, shexp));
                cb(cur, "ffn_out", il);

                // routing summary: the chosen experts' identity vectors blended by their weights
                ggml_tensor * logits3 = ggml_reshape_3d(ctx0, logits, 1, n_exp, n_tokens);
                ggml_tensor * expert_weights = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits3, selected), n_used, n_tokens));
                ggml_tensor * rows    = ggml_get_rows(ctx0, layer.ffn_exp_embd, ggml_reshape_1d(ctx0, ggml_cont(ctx0, selected), n_used*n_tokens));
                rows = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, rows, n_r, n_used, n_tokens), 1, 0, 2, 3));
                summ = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, rows, ggml_reshape_3d(ctx0, expert_weights, n_used, 1, n_tokens)), n_r, n_tokens);

                if (writes) {
                    ggml_tensor * probs = ggml_soft_max(ctx0, logits);
                    ent  = ggml_sum_rows(ctx0, ggml_mul(ctx0, probs, ggml_log(ctx0, ggml_clamp(ctx0, probs, 1.0e-9f, 1.0f))));
                    ent  = ggml_scale(ctx0, ent, -1.0f);
                    conf = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_exp, n_tokens),
                            ggml_reshape_2d(ctx0, ggml_argmax(ctx0, probs), 1, n_tokens));
                    conf = ggml_reshape_2d(ctx0, conf, 1, n_tokens);
                }
            }
            x = hc_write(mixed, layer.hc_ffn_write, cur, p);
            cb(x, "streams", il);

            history = history ? ggml_add(ctx0, ggml_scale(ctx0, history, 0.5f), ggml_scale(ctx0, summ, 0.5f)) : ggml_scale(ctx0, summ, 0.5f);

            if (is_attn) {
                mem_write(weights, x, summ, ent, conf, cont, n_entry++);
            }
        }

        // end of the pass: one more memory read, the depth head, and an entry recording where the pass left the token
        ggml_tensor * retrieved = mem_read(weights, &x);
        ggml_tensor * state = stream_mean(x);
        ggml_tensor * diff  = ggml_sub(ctx0, state, prev_state);
        ggml_tensor * feats = route_features(weights, state, retrieved, diff, history);

        ggml_tensor * h = build_lora_mm(weights.cont_hidden_state, state);
        h = ggml_add(ctx0, h, build_lora_mm(weights.cont_hidden_retr,  retrieved));
        h = ggml_add(ctx0, h, build_lora_mm(weights.cont_hidden_diff,  diff));
        h = ggml_add(ctx0, h, build_lora_mm(weights.cont_hidden_route, feats));
        h = ggml_silu(ctx0, ggml_add(ctx0, h, weights.cont_hidden_b));

        ggml_tensor * logit = ggml_add(ctx0, build_lora_mm(weights.cont_output, h), weights.cont_output_b);
        ggml_tensor * scale = ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, state))), 1.0e-6f, INFINITY);
        ggml_tensor * innov = ggml_sqrt(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, diff)));
        logit = ggml_add(ctx0, logit, ggml_scale_bias(ctx0, ggml_tanh(ctx0, ggml_div(ctx0, innov, scale)), 1.0f, -0.5f));
        cont  = ggml_sigmoid(ctx0, ggml_clamp(ctx0, logit, -hparams.metis_cont_limit, hparams.metis_cont_limit));
        cb(cont, "continuation", p);

        mem_write(weights, x, summ, ent, conf, cont, n_entry++);
        prev_state = state;
    }

    ggml_tensor * cur = stream_mean(x);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
