#include "models.h"

llm_build_zonos3::llm_build_zonos3(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const float eps = hparams.f_norm_rms_eps;

    ggml_tensor * cur;

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the summed row embedding goes through a weightless norm
    inpL = ggml_rms_norm(ctx0, inpL, eps);
    cb(inpL, "emb_norm", -1);
    attn_res_push(inpL);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        cur = attn_res_route(layer.attn_res_score, il);
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recurrent(il)) {
            cur = build_gdn_layer(layer, inp->get_recr(), cur, il, 1e-6f);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
        }
        cb(cur, "attn_out", il);
        attn_res_push(cur);

        cur = attn_res_route(layer.ffn_res_score, il);
        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_layer_ffn(cur, il);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
        attn_res_push(cur);
    }

    cur = attn_res_route(model.output_res_score, -1);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}

void llm_build_zonos3::attn_res_push(ggml_tensor * cur) {
    ggml_tensor * src = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);
    bank = bank ? ggml_concat(ctx0, bank, src, 1) : src;
}

// softmax over the bank sources, scored by query . rms_norm(source); the sum uses the raw sources
ggml_tensor * llm_build_zonos3::attn_res_route(ggml_tensor * query, int il) {
    const int64_t n_src = bank->ne[1];

    ggml_tensor * scores = ggml_rms_norm(ctx0, bank, hparams.f_norm_rms_eps);
    scores = ggml_mul(ctx0, scores, query);
    scores = ggml_sum_rows(ctx0, scores);                  // [1, n_src, n_tokens]
    scores = ggml_reshape_2d(ctx0, scores, n_src, n_tokens);

    ggml_tensor * probs = ggml_soft_max(ctx0, scores);
    cb(probs, "attn_res_probs", il);

    return ggml_dsv4_hc_pre(ctx0, bank, probs);
}

ggml_tensor * llm_build_zonos3::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // the reference QK norm has no weight and a fixed eps
    const float qk_norm_eps = 1e-6f;

    auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

    ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, cur);
    gate = ggml_sigmoid(ctx0, ggml_reshape_3d(ctx0, gate, 1, n_head, n_tokens));
    cb(gate, "attn_gate", il);

    Qcur = ggml_rms_norm(ctx0, Qcur, qk_norm_eps);
    Qcur = ggml_mul(ctx0, Qcur, layer.attn_q_norm);
    Kcur = ggml_rms_norm(ctx0, Kcur, qk_norm_eps);
    cb(Qcur, "Qcur_normed", il);
    cb(Kcur, "Kcur_normed", il);

    Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    cur = build_attn(inp,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
    cb(cur, "attn_pregate", il);

    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);
    cur = ggml_mul(ctx0, cur, gate);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    return build_lora_mm(layer.wo, cur);
}

ggml_tensor * llm_build_zonos3::build_layer_ffn(ggml_tensor * cur, int il) {
    const auto & layer = model.layers[il];

    if (layer.ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // the router reads the full-width input, the experts the latent one
    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps));
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * latent = build_lora_mm(layer.ffn_latent_down, cur);
    cb(latent, "ffn_latent_in", il);

    cur = build_moe_ffn(latent,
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
    cb(cur, "ffn_moe_out", il);

    cur = build_lora_mm(layer.ffn_latent_up, cur);
    cb(cur, "ffn_out", il);
    return cur;
}
