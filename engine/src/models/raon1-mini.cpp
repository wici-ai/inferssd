#include "models.h"
#include "llama-memory-recurrent.h"

#include <cmath>

// Adapted from ggml-org/llama.cpp src/models/raon1-mini.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).

ggml_tensor * llm_build_raon1_mini::build_kda_conv1d(
        llm_graph_input_rs * inp_rs,
        ggml_tensor * conv_states_all,
        ggml_tensor * conv_state_all,
        int64_t       qkv,
        ggml_tensor * projected,
        ggml_tensor * conv_w,
        int64_t       d_conv,
        int64_t       head_dim,
        int64_t       n_heads,
        int64_t       n_seq_tokens,
        int64_t       n_seqs) {
    const int64_t d_inner         = head_dim * n_heads;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;
    const auto    kv_head         = inp_rs->mctx->get_head();

    ggml_tensor * conv_state_x = ggml_view_3d(ctx0, conv_state_all, d_conv - 1, d_inner, n_seqs,
            (d_conv - 1)   * ggml_element_size(conv_state_all),
            n_embd_r_total * ggml_element_size(conv_state_all),
            qkv * conv_state_size * ggml_element_size(conv_state_all));

    ggml_tensor * x_3d = ggml_is_contiguous(projected)
            ? ggml_reshape_3d(ctx0, projected, d_inner, n_seq_tokens, n_seqs)
            : ggml_cont_3d(ctx0, projected, d_inner, n_seq_tokens, n_seqs);

    ggml_tensor * conv_x = ggml_concat(ctx0, conv_state_x, ggml_transpose(ctx0, x_3d), 0);

    ggml_tensor * last_conv_x = ggml_view_3d(ctx0, conv_x, d_conv - 1, d_inner, n_seqs,
            conv_x->nb[1], conv_x->nb[2], n_seq_tokens * conv_x->nb[0]);
    ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, last_conv_x,
                ggml_view_3d(ctx0, conv_states_all, d_conv - 1, d_inner, n_seqs,
                    (d_conv - 1)   * ggml_element_size(conv_states_all),
                    conv_states_all->nb[1],
                    kv_head * conv_states_all->nb[1] + qkv * conv_state_size * ggml_element_size(conv_states_all))));

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * Xcur = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    Xcur = ggml_reshape_2d(ctx0, Xcur, d_inner, n_tokens);
    Xcur = ggml_silu(ctx0, Xcur);

    return ggml_reshape_4d(ctx0, Xcur, head_dim, n_heads, n_seq_tokens, n_seqs);
}

// decay gate from x = f_b(f_a(cur)) + dt_bias; ssm_a holds -exp(A_log)
// with gate_lower_bound: g = lower_bound * sigmoid(exp(A_log) * x), else g = -softplus(exp(A_log) * x)
ggml_tensor * llm_build_raon1_mini::build_rda_gate(ggml_tensor * x, ggml_tensor * ssm_a) {
    const int64_t head_dim = hparams.n_embd_head_kda;

    ggml_tensor * A = ggml_reshape_3d(ctx0, ssm_a, 1, n_head, 1);

    x = ggml_reshape_3d(ctx0, x, head_dim, n_head, n_tokens);
    x = ggml_mul(ctx0, x, A);

    // gate_lower_bound is not a clamp - when set, it swaps the decay gate activation
    if (hparams.kda_gate_lower_bound > -INFINITY) {
        x = ggml_sigmoid(ctx0, ggml_scale(ctx0, x, -1.0f));
        return ggml_scale(ctx0, x, hparams.kda_gate_lower_bound);
    }

    return ggml_neg(ctx0, ggml_softplus(ctx0, ggml_neg(ctx0, x)));
}

// Raon delta attention: a gated delta-rule layer whose write gate differs from its erase gate
ggml_tensor * llm_build_raon1_mini::build_rda_layer(
        ggml_tensor * cur, const llama_layer & layer, llm_graph_input_rs * inp_rs, int il) {
    const int64_t head_dim     = hparams.n_embd_head_kda;
    const int64_t d_conv       = hparams.ssm_d_conv;
    const int64_t d_inner      = head_dim * n_head;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;
    const auto    kv_head      = inp_rs->mctx->get_head();

    ggml_tensor * conv_states_all = inp_rs->mctx->get_r_l(il);
    ggml_tensor * conv_states_seq = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], n_seqs);

    const auto qkv = build_qkv(layer, cur, head_dim, n_head, n_head, il);
    ggml_tensor * Qcur = build_kda_conv1d(inp_rs, conv_states_all, conv_states_seq, 0, qkv.q,
            layer.ssm_q_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs);
    ggml_tensor * Kcur = build_kda_conv1d(inp_rs, conv_states_all, conv_states_seq, 1, qkv.k,
            layer.ssm_k_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs);
    ggml_tensor * Vcur = build_kda_conv1d(inp_rs, conv_states_all, conv_states_seq, 2, qkv.v,
            layer.ssm_v_conv, d_conv, head_dim, n_head, n_seq_tokens, n_seqs);
    cb(Qcur, "rda_q_conv", il);
    cb(Kcur, "rda_k_conv", il);
    cb(Vcur, "rda_v_conv", il);

    ggml_tensor * f_a = build_lora_mm(layer.ssm_f_a, cur);
    ggml_tensor * g1  = build_lora_mm(layer.ssm_f_b, f_a);
    g1 = ggml_add(ctx0, g1, layer.ssm_dt_b);
    g1 = build_rda_gate(g1, layer.ssm_a);
    cb(g1, "rda_g1", il);

    g1 = ggml_reshape_4d(ctx0, g1, head_dim, n_head, n_seq_tokens, n_seqs);

    // erase gate sigmoid(beta), write gate sigmoid(beta + delta); the write/erase ratio is folded into V
    ggml_tensor * beta = build_lora_mm(layer.ssm_beta, cur);
    beta = ggml_reshape_4d(ctx0, beta, 1, n_head, n_seq_tokens, n_seqs);
    ggml_tensor * delta = build_lora_mm(layer.ssm_rda, cur);
    delta = ggml_reshape_4d(ctx0, delta, 1, n_head, n_seq_tokens, n_seqs);
    ggml_tensor * erase = ggml_softplus(ctx0, ggml_neg(ctx0, beta));
    ggml_tensor * write = ggml_softplus(ctx0, ggml_neg(ctx0, ggml_add(ctx0, beta, delta)));
    Vcur = ggml_mul(ctx0, Vcur, ggml_exp(ctx0, ggml_sub(ctx0, erase, write)));
    cb(Vcur, "rda_v_scaled", il);
    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "rda_beta", il);

    // matches F.normalize(eps=1e-6): x / max(||x||, eps)
    const float eps_norm = 1e-6f;
    Qcur = ggml_l2_norm(ctx0, Qcur, eps_norm);
    Kcur = ggml_l2_norm(ctx0, Kcur, eps_norm);

    ggml_tensor * g2 = build_lora_mm(layer.ssm_g, cur);

    ggml_tensor * ssm_states_all = inp_rs->mctx->get_s_l(il);
    ggml_tensor * state = build_rs(inp_rs, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head, n_seqs);

    auto attn_out = build_delta_net(Qcur, Kcur, Vcur, g1, beta, state, il);
    ggml_tensor * output    = ggml_cont(ctx0, attn_out.first);
    ggml_tensor * new_state = attn_out.second;
    cb(output, "rda_scan_out", il);

    ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, new_state,
                ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                    kv_head * ssm_states_all->nb[1])));

    g2 = ggml_reshape_3d(ctx0, g2, head_dim, n_head, n_tokens);

    ggml_tensor * o      = ggml_reshape_3d(ctx0, output, head_dim, n_head, n_tokens);
    ggml_tensor * normed = build_norm(o, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
    cb(g2, "rda_g2", il);
    cb(normed, "rda_normed", il);
    ggml_tensor * gated = ggml_mul(ctx0, normed, ggml_sigmoid(ctx0, g2));

    gated = ggml_cont_2d(ctx0, gated, d_inner, n_tokens);
    cur   = build_lora_mm(layer.wo, gated);
    cb(cur, "rda_out", il);

    return cur;
}

ggml_tensor * llm_build_raon1_mini::build_hc_pre(
        ggml_tensor * x, ggml_tensor * fn, ggml_tensor * scale, ggml_tensor * base,
        ggml_tensor ** post, ggml_tensor ** comb, int il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nm = hc - 1;
    const int64_t nt = x->ne[2];
    ggml_tensor * flat  = ggml_reshape_2d(ctx0, x, n_embd * hc, nt);
    ggml_tensor * rms   = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, flat)), 1.0f, hparams.dsv4_hc_eps));
    ggml_tensor * mixes = ggml_div(ctx0, build_lora_mm(fn, flat), rms);
    cb(mixes, "hc_mixes", il);

    auto affine = [&](int64_t offset, int64_t width, int64_t si) {
        ggml_tensor * z = ggml_view_2d(ctx0, mixes, width, nt, mixes->nb[1], offset * mixes->nb[0]);
        ggml_tensor * a = ggml_view_1d(ctx0, scale, 1, si * scale->nb[0]);
        ggml_tensor * b = ggml_view_1d(ctx0, base, width, offset * base->nb[0]);
        return ggml_add(ctx0, ggml_mul(ctx0, z, a), b);
    };
    ggml_tensor * pre = ggml_sigmoid(ctx0, affine(0, hc, 0));
    *post = ggml_scale(ctx0, ggml_sigmoid(ctx0, affine(hc, hc, 1)), hparams.hc_magnitude);
    // combination: z ((hc-1)^2 Helmert coordinates) -> e = H z H^T, rho = 1 + max(0, max(-e / chart_base)),
    // phi = chart_base + e / rho (doubly stochastic), comb = I + sigmoid(eta) * (phi - I)
    ggml_tensor * z = ggml_cont_3d(ctx0, affine(2 * hc, nm * nm, 2), nm, nm, nt);
    ggml_tensor * e = ggml_mul_mat(ctx0, helmert, z);
    e = ggml_mul_mat(ctx0, helmert, ggml_cont(ctx0, ggml_transpose(ctx0, e)));
    ggml_tensor * ratio = ggml_neg(ctx0, ggml_div(ctx0, e, chart_base));
    ratio = ggml_reshape_2d(ctx0, ratio, hc * hc, nt);
    ggml_tensor * rho = ggml_pool_1d(ctx0, ratio, GGML_OP_POOL_MAX, (int) (hc * hc), (int) (hc * hc), 0);
    rho = ggml_scale_bias(ctx0, ggml_clamp(ctx0, rho, 0.0f, INFINITY), 1.0f, 1.0f);
    rho = ggml_reshape_3d(ctx0, rho, 1, 1, nt);
    ggml_tensor * phi   = ggml_add(ctx0, ggml_div(ctx0, e, rho), chart_base);
    ggml_tensor * gamma = ggml_sigmoid(ctx0, ggml_view_1d(ctx0, scale, 1, 3 * scale->nb[0]));
    *comb = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, phi, identity), gamma), identity);
    cb(*comb, "hc_comb", il);
    cb(pre, "hc_pre", il);
    cb(*post, "hc_post", il);

    if (cparams.ssd_hc_fused && hc == 4) {
        return ggml_dsv4_hc_pre(ctx0, x, pre);
    }

    ggml_tensor * result = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * xi   = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], i * x->nb[1]);
        ggml_tensor * wi   = ggml_view_2d(ctx0, pre, 1, nt, pre->nb[1], i * pre->nb[0]);
        ggml_tensor * term = ggml_mul(ctx0, xi, wi);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

ggml_tensor * llm_build_raon1_mini::build_hc_post(
        ggml_tensor * x, ggml_tensor * branch, ggml_tensor * post, ggml_tensor * comb, int il) {
    GGML_UNUSED(il);
    const int64_t hc = hparams.dsv4_hc_mult;

    if (cparams.ssd_hc_fused && hc == 4) {
        return ggml_dsv4_hc_post(ctx0, branch, x, post, comb);
    }

    const int64_t nt = x->ne[2];
    ggml_tensor * result = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        ggml_tensor * sum = nullptr;
        for (int64_t src = 0; src < hc; ++src) {
            ggml_tensor * xi   = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], src * x->nb[1]);
            ggml_tensor * wi   = ggml_view_2d(ctx0, comb, 1, nt, comb->nb[2], dst * comb->nb[0] + src * comb->nb[1]);
            ggml_tensor * term = ggml_mul(ctx0, xi, wi);
            sum = sum ? ggml_add(ctx0, sum, term) : term;
        }
        ggml_tensor * wi = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], dst * post->nb[0]);
        sum = ggml_add(ctx0, sum, ggml_mul(ctx0, branch, wi));
        sum = ggml_reshape_3d(ctx0, sum, n_embd, 1, nt);
        result = result ? ggml_concat(ctx0, result, sum, 1) : sum;
    }
    return result;
}

ggml_tensor * llm_build_raon1_mini::build_mla_layer(
        ggml_tensor * cur, const llama_layer & layer, llm_graph_input_attn_k * inp_attn_k, int il) {
    const int64_t nr   = hparams.n_rot();
    const int64_t nk   = hparams.n_embd_head_k_mla();
    const int64_t nn   = nk - nr;
    const int64_t rank = hparams.n_lora_kv;
    const float   eps  = hparams.f_norm_rms_eps_latent;

    ggml_tensor * q = build_lora_mm(layer.wq_a, cur);
    q = ggml_mul(ctx0, ggml_rms_norm(ctx0, q, eps), layer.attn_q_a_norm);
    cb(q, "mla_q_norm", il);
    q = build_lora_mm(layer.wq_b, q);

    ggml_tensor * kv     = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * latent = ggml_view_2d(ctx0, kv, rank, n_tokens, kv->nb[1], 0);
    latent = ggml_mul(ctx0, ggml_rms_norm(ctx0, latent, eps), layer.attn_kv_a_norm);
    cb(latent, "mla_kv_norm", il);

    // NoPE: the extra dims of q and k are concatenated without rotation
    ggml_tensor * extra   = ggml_view_3d(ctx0, kv, nr, 1, n_tokens, kv->nb[1], kv->nb[1], rank * kv->nb[0]);
    ggml_tensor * q_nope  = ggml_view_3d(ctx0, q, nn, n_head, n_tokens, nk * q->nb[0], q->nb[1], 0);
    ggml_tensor * q_extra = ggml_view_3d(ctx0, q, nr, n_head, n_tokens, nk * q->nb[0], q->nb[1], nn * q->nb[0]);
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    q_nope = build_lora_mm(layer.wk_b, q_nope);
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    q = ggml_concat(ctx0, q_nope, q_extra, 0);
    latent = ggml_reshape_3d(ctx0, latent, rank, 1, n_tokens);
    ggml_tensor * k = ggml_concat(ctx0, latent, extra, 0);

    ggml_tensor * out = build_attn(inp_attn_k, nullptr, nullptr, nullptr, q, k, latent,
            nullptr, nullptr, layer.wv_b, 1.0f / sqrtf(float(nk)), il);
    out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, cur)));
    cb(out, "mla_gated", il);
    return build_lora_mm(layer.wo, out);
}

// dense SiTU-GLU feed-forward for lead layers and the shared expert:
//   situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
ggml_tensor * llm_build_raon1_mini::build_situ_ffn(
        ggml_tensor * cur, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down, int il) {
    const float beta = hparams.situ_beta;
    const float lb   = hparams.situ_linear_beta;

    ggml_tensor * u = build_lora_mm(up, cur);
    cb(u, "ffn_up", il);
    ggml_tensor * g = build_lora_mm(gate, cur);
    cb(g, "ffn_gate", il);

    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, g, 1.0f / beta)), beta);
    act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, g));
    u   = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, u, 1.0f / lb)), lb);
    cur = ggml_mul(ctx0, act, u);
    cb(cur, "ffn_situ", il);

    cur = build_lora_mm(down, cur);
    cb(cur, "ffn_out", il);
    return cur;
}

llm_build_raon1_mini::llm_build_raon1_mini(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nm = hc - 1;
    helmert = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * row = nullptr;
        for (int64_t j = 0; j < nm; ++j) {
            const float v = (i <= j ? 1.0f : i == j + 1 ? -float(j + 1) : 0.0f) / sqrtf(float((j + 1) * (j + 2)));
            ggml_tensor * c = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), v);
            row = row ? ggml_concat(ctx0, row, c, 0) : c;
        }
        row = ggml_reshape_2d(ctx0, row, nm, 1);
        helmert = helmert ? ggml_concat(ctx0, helmert, row, 1) : row;
    }
    identity   = ggml_diag(ctx0, ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hc), 1.0f));
    chart_base = ggml_scale_bias(ctx0, identity, 0.5f, 0.5f / float(hc));

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    inp = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inp = ggml_repeat_4d(ctx0, inp, n_embd, hc, n_tokens, 1);
    auto * inputs   = build_inp_mem_hybrid_k();
    auto * inp_rs   = inputs->get_recr();
    auto * inp_attn = inputs->get_attn();
    auto * out_ids  = build_inp_out_ids();
    GGML_ASSERT(ubatch.n_seqs != 0 && ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens * ubatch.n_seqs);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;
        ggml_tensor * cur = build_hc_pre(inp, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &post, &comb, il);
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        if (hparams.is_recurrent(il)) {
            cur = build_rda_layer(cur, layer, inp_rs, il);
        } else {
            cur = build_mla_layer(cur, layer, inp_attn, il);
        }
        inp = build_hc_post(inp, cur, post, comb, il);
        cb(inp, "hc_attn_out", il);

        cur = build_hc_pre(inp, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post, &comb, il);
        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);
        if (il < (int) hparams.n_layer_dense_lead) {
            cur = build_situ_ffn(cur, layer.ffn_up, layer.ffn_gate, layer.ffn_down, il);
        } else {
            ggml_tensor * moe = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    hparams.n_expert, hparams.n_expert_used,
                    LLM_FFN_SITU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);
            if (layer.ffn_gate_shexp) {
                ggml_tensor * shared = build_situ_ffn(cur, layer.ffn_up_shexp, layer.ffn_gate_shexp,
                        layer.ffn_down_shexp, il);
                moe = ggml_add(ctx0, moe, shared);
            }
            cur = moe;
        }
        inp = build_hc_post(inp, cur, post, comb, il);
        inp = build_cvec(inp, il);
        cb(inp, "l_out", il);
    }

    ggml_tensor * cur = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * x = ggml_view_2d(ctx0, inp, n_embd, n_tokens, inp->nb[2], i * inp->nb[1]);
        cur = cur ? ggml_add(ctx0, cur, x) : x;
    }
    cur = ggml_scale(ctx0, cur, 1.0f / float(hc));
    if (out_ids) {
        cur = ggml_get_rows(ctx0, cur, out_ids);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
