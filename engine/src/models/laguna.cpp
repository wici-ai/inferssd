// SPDX-License-Identifier: MIT
#include "models.h"

llm_build_laguna::llm_build_laguna(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    // No MuP embedding scale (laguna omits this; afmoe scales by sqrt(hidden)).

    ggml_tensor * inp_pos = build_inp_pos();
    // XS.2 is hybrid SWA -> interleaved-SWA KV input; M.1 is all-full -> plain
    // KV input. Pick the matching input (and build_attn overload) per swa_type.
    const bool has_swa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;
    llm_graph_input_attn_kv      * inp_attn_kv   = has_swa ? nullptr : build_attn_inp_kv();
    llm_graph_input_attn_kv_iswa * inp_attn_iswa = has_swa ? build_attn_inp_kv_iswa() : nullptr;
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        const float kq_scale = 1.0f / sqrtf(float(n_embd_head));
        const int64_t n_head_il   = hparams.n_head(il);
        const int64_t n_head_kv_il = hparams.n_head_kv(il);

        // Per-layer-type RoPE config. SWA layers run plain rope (no YaRN),
        // achieved by zeroing the YaRN ext/beta params for those layers.
        ggml_tensor * inpSA = inpL;

        // Pre-norm
        cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // Self-attention
        {
            ggml_tensor * attn_inp = cur;  // saved for the gate projection

            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur,
                    n_embd_head, n_head_il, n_head_kv_il, il);

            // g_proj on the *pre-attention* hidden state (matches HF
            // reference: gate is computed from the same `hidden_states`
            // input as q/k/v, not from the attn output).
            ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, attn_inp, layer.wqkv_gate_s);
            cb(gate, "attn_gate_proj", il);

            // QK RMSNorm at head_dim level (Qwen3 style)
            Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            const bool swa = hparams.is_swa(il);
            const float base = model.get_rope_freq_base(cparams, il);
            const float scale = model.get_rope_freq_scale(cparams, il);
            auto * factors = model.get_rope_factors(cparams, il);
            const auto rotate = [&](ggml_tensor * t) {
                return ggml_rope_ext(ctx0, t, inp_pos, factors, hparams.n_rot(il), rope_type,
                        swa ? hparams.n_ctx_train : n_ctx_orig, base, scale, swa ? 0.0f : ext_factor,
                        swa ? 1.0f : attn_factor, swa ? 0.0f : beta_fast, swa ? 0.0f : beta_slow);
            };
            Qcur = rotate(Qcur);
            Kcur = rotate(Kcur);
            cb(Qcur, "Qcur_rope", il);
            cb(Kcur, "Kcur_rope", il);

            cur = has_swa
                ? build_attn(inp_attn_iswa,
                        nullptr, nullptr, nullptr,  // o_proj deferred until after gating
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il)
                : build_attn(inp_attn_kv,
                        nullptr, nullptr, nullptr,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            // Softplus output gate (the unary kernel computes softplus in fp32
            // and casts back). Two shapes, distinguished by the g_proj output
            // dim (matching the load-time detection):
            //   XS.2 per-head     : gate [n_head_il, n_tokens] -> reshape to
            //                       [1, n_head_il, n_tokens] and broadcast over
            //                       head_dim against cur [head_dim, n_head, T].
            //   M.1  per-element  : gate [n_head_il*head_dim, n_tokens] spans the
            //                       full attention output -> direct ggml_mul.
            gate = ggml_softplus(ctx0, gate);
            cb(gate, "attn_gate_softplus", il);

            const int64_t n_tokens = cur->ne[1];
            if (layer.wqkv_gate->ne[1] == n_head_il) {
                cur  = ggml_reshape_3d(ctx0, cur,  n_embd_head, n_head_il, n_tokens);
                gate = ggml_reshape_3d(ctx0, gate, 1,           n_head_il, n_tokens);
                cur  = ggml_mul(ctx0, cur, gate);
                cur  = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head_il, n_tokens);
            } else {
                cur = ggml_mul(ctx0, cur, gate);
            }
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(layer.wo, cur, layer.wo_s);
            cb(cur, "attn_o_proj", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // Pre-norm only (no post-attn norm)
        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t)il >= hparams.n_layer_dense_lead) {
            // MoE: sigmoid routing + score-correction bias + sum-norm +
            // routed_scaling_factor (all handled by build_moe_ffn).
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
                    il, nullptr, nullptr,
                    layer.ffn_up_exps_s, layer.ffn_gate_exps_s, layer.ffn_down_exps_s);
            cb(moe_out, "ffn_moe_out", il);

            // Always-on shared expert, summed in parallel.
            ggml_tensor * ffn_shexp = build_ffn(cur,
                    layer.ffn_up_shexp, nullptr, layer.ffn_up_shexp_s,
                    layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                    layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);

            cur = ggml_add(ctx0, moe_out, ffn_shexp);
            cb(cur, "ffn_out", il);
        } else {
            // Dense FFN for the leading n_layer_dense_lead layers (XS.2: 1, M.1: 3)
            cur = build_ffn(cur,
                    layer.ffn_up, nullptr, layer.ffn_up_s,
                    layer.ffn_gate, nullptr, layer.ffn_gate_s,
                    layer.ffn_down, nullptr, layer.ffn_down_s,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }

        // No post-ffn norm
        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
