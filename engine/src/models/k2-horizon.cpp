#include "models.h"

#include <cmath>

// RMS norm over n_groups equal slices of ne[0], then one full-width weight
static ggml_tensor * k2_horizon_group_rms_norm(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * weight, int64_t n_groups, float eps) {
    GGML_ASSERT(n_groups > 0 && cur->ne[0] % n_groups == 0);

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];

    cur = ggml_reshape_3d(ctx, cur, n_embd / n_groups, n_groups, n_tokens);
    cur = ggml_rms_norm(ctx, cur, eps);
    cur = ggml_reshape_2d(ctx, cur, n_embd, n_tokens);

    return weight ? ggml_mul(ctx, cur, weight) : cur;
}

// MoVA: route each token to n_value_expert_used value experts, V = sum_k w_k * silu(W_k x)
ggml_tensor * llm_build_k2_horizon::build_routed_value(const llama_layer & layer, ggml_tensor * cur, int il) const {
    const int64_t n_embd_in  = cur->ne[0];
    const int64_t n_tok      = cur->ne[1];
    const int64_t n_embd_gqa = hparams.n_embd_v_gqa(il);
    const int64_t n_values   = hparams.n_value_expert;
    const int64_t n_used     = hparams.n_value_expert_used;

    ggml_tensor * logits = build_lora_mm(layer.attn_v_gate, cur);
    ggml_tensor * probs  = nullptr;

    switch ((llama_expert_gating_func_type) hparams.expert_gating_func) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: probs = ggml_soft_max(ctx0, logits); break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: probs = ggml_sigmoid(ctx0, logits);  break;
        default: GGML_ABORT("unsupported K2 Horizon value-router gating function");
    }

    // the bias only affects which experts are selected, not their weights
    ggml_tensor * selection_probs = probs;
    if (layer.attn_v_gate_b) {
        selection_probs = ggml_add(ctx0, probs, layer.attn_v_gate_b);
        cb(selection_probs, "v_moe_probs_biased", il);
    }

    ggml_tensor * selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_used);

    probs = ggml_reshape_3d(ctx0, probs, 1, n_values, n_tok);
    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts);

    if (hparams.expert_weights_norm) {
        weights = ggml_reshape_2d(ctx0, weights, n_used, n_tok);
        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights);
        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5f, INFINITY);
        weights = ggml_div(ctx0, weights, weights_sum);
        weights = ggml_reshape_3d(ctx0, weights, 1, n_used, n_tok);
        cb(weights, "v_moe_weights_norm", il);
    }

    if (hparams.expert_weights_scale != 0.0f && hparams.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, hparams.expert_weights_scale);
        cb(weights, "v_moe_weights_scaled", il);
    }

    cb(logits, "v_moe_logits", il);
    cb(probs,  "v_moe_probs",  il);
    cb(selected_experts->src[0], "v_moe_argsort", il);
    cb(selected_experts,         "v_moe_topk",    il);
    cb(weights, "v_moe_weights", il);

    ggml_tensor * values = build_lora_mm_id(layer.attn_v_exps, ggml_reshape_3d(ctx0, cur, n_embd_in, 1, n_tok), selected_experts);
    values = ggml_silu(ctx0, values);
    values = ggml_mul(ctx0, values, weights);
    cb(values, "v_moe_weighted", il);

    // sum the selected experts; 3D views of {n_embd_gqa, 1, n_tok} keep the strides of values,
    // which lets the tensor-parallel backend follow its split through the views
    ggml_tensor * value_views[LLAMA_MAX_EXPERTS] = { nullptr };
    for (int64_t i = 0; i < n_used; ++i) {
        value_views[i] = ggml_view_3d(ctx0, values, n_embd_gqa, 1, n_tok, values->nb[1], values->nb[2], i * values->nb[1]);
        ggml_build_forward_expand(gf, value_views[i]);
    }

    ggml_tensor * value_out = value_views[0];
    for (int64_t i = 1; i < n_used; ++i) {
        value_out = ggml_add(ctx0, value_out, value_views[i]);
        ggml_build_forward_expand(gf, value_out);
    }
    if (n_used == 1) {
        value_out = ggml_cont(ctx0, value_out);
    }
    cb(value_out, "Vcur_routed", il);

    return value_out;
}

llm_build_k2_horizon::llm_build_k2_horizon(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        const bool is_moe_layer  = n_expert > 0 && (uint32_t) il >= hparams.n_layer_dense_lead;
        const bool is_mova_layer = is_moe_layer && hparams.n_value_expert > 0;

        cur = k2_horizon_group_rms_norm(ctx0, inpL, layer.attn_norm, hparams.n_norm_groups, hparams.f_norm_rms_eps);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            ggml_tensor * attn_inp = cur; // saved for the output gate

            ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
            ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
            ggml_tensor * Vcur = is_mova_layer ? build_routed_value(layer, cur, il) : build_lora_mm(layer.wv, cur);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            // per-head RMS norm with a separate weight for every head
            if (layer.attn_q_norm) {
                Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            }
            if (layer.attn_k_norm) {
                Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            }

            const int64_t n_rot_l = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
            if (n_rot_l > 0) {
                const float   freq_base_l  = model.get_rope_freq_base (cparams, il);
                const float   freq_scale_l = model.get_rope_freq_scale(cparams, il);
                ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);
                Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors,
                        n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_factors,
                        n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            // with an output gate, o_proj is applied after gating
            const bool gated = layer.wqkv_gate != nullptr;

            cur = build_attn(inp_attn,
                    gated ? nullptr : layer.wo, gated ? nullptr : layer.wo_b, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
                if (gated) {
                    attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                }
            }

            if (gated) {
                // softplus with beta = ln(2): log2(1 + 2^x)
                constexpr float ln2 = 0.6931471805599453f;
                ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, attn_inp);
                gate = ggml_scale(ctx0, gate, ln2);
                gate = ggml_softplus(ctx0, gate);
                gate = ggml_scale(ctx0, gate, 1.4426950408889634f); // 1 / ln(2)

                cur = ggml_mul(ctx0, cur, gate);
                cur = build_lora_mm(layer.wo, cur);
                if (layer.wo_b) {
                    cur = ggml_add(ctx0, cur, layer.wo_b);
                }
            }
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = k2_horizon_group_rms_norm(ctx0, ffn_inp, layer.ffn_norm, hparams.n_norm_groups, hparams.f_norm_rms_eps);
        cb(cur, "ffn_norm", il);

        if (is_moe_layer) {
            ggml_tensor * moe_out = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU,
                    hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il);

            if (layer.ffn_gate_shexp) {
                ggml_tensor * ffn_shexp = build_ffn(cur,
                        layer.ffn_up_shexp,   NULL, NULL,
                        layer.ffn_gate_shexp, NULL, NULL,
                        layer.ffn_down_shexp, NULL, NULL,
                        NULL,
                        LLM_FFN_SILU, LLM_FFN_PAR, il);
                cur = ggml_add(ctx0, moe_out, ffn_shexp);
            } else {
                cur = moe_out;
            }
        } else {
            cur = build_ffn(cur,
                    layer.ffn_up,   NULL, NULL,
                    layer.ffn_gate, NULL, NULL,
                    layer.ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    cur = k2_horizon_group_rms_norm(ctx0, inpL, model.output_norm, hparams.n_norm_groups, hparams.f_norm_rms_eps);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
