#include "models.h"

llm_build_hy_v3::llm_build_hy_v3(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    auto * inp = build_inp_embd(model.tok_embd);
    auto * positions = build_inp_pos();
    auto * attn = build_attn_inp_kv();
    auto * output_rows = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        auto * residual = inp;
        auto * cur = build_norm(inp, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        const auto head_width = hparams.n_embd_head_k(il);
        auto [query, key, value] = build_qkv(layer, cur, head_width, hparams.n_head(il), hparams.n_head_kv(il), il);
        query = build_norm(query, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        key = build_norm(key, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

        auto * factors = model.get_rope_factors(cparams, il);
        const auto base = model.get_rope_freq_base(cparams, il);
        const auto scale = model.get_rope_freq_scale(cparams, il);
        query = ggml_rope_ext(ctx0, query, positions, factors, hparams.n_rot(il), rope_type, n_ctx_orig,
                base, scale, ext_factor, attn_factor, beta_fast, beta_slow);
        key = ggml_rope_ext(ctx0, key, positions, factors, hparams.n_rot(il), rope_type, n_ctx_orig,
                base, scale, ext_factor, attn_factor, beta_fast, beta_slow);
        cur = build_attn(attn, layer.wo, layer.wo_b, layer.wo_s, query, key, value,
                nullptr, nullptr, nullptr, 1.0f / sqrtf(float(head_width)), il);
        cb(cur, "attn_out", il);

        if (il == n_layer - 1 && output_rows) {
            cur = ggml_get_rows(ctx0, cur, output_rows);
            residual = ggml_get_rows(ctx0, residual, output_rows);
        }

        auto * ffn_input = ggml_add(ctx0, cur, residual);
        cur = build_norm(ffn_input, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (layer.ffn_gate_inp) {
            auto * routed = build_moe_ffn(cur, layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps,
                    layer.ffn_down_exps, layer.ffn_exp_probs_b, n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func, il, nullptr, layer.ffn_gate_up_exps,
                    layer.ffn_up_exps_s, layer.ffn_gate_exps_s, layer.ffn_down_exps_s);
            auto * shared = build_ffn(cur, layer.ffn_up_shexp, nullptr, layer.ffn_up_shexp_s,
                    layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                    layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cur = ggml_add(ctx0, routed, shared);
        } else {
            cur = build_ffn(cur, layer.ffn_up, layer.ffn_up_b, layer.ffn_up_s,
                    layer.ffn_gate, layer.ffn_gate_b, layer.ffn_gate_s,
                    layer.ffn_down, layer.ffn_down_b, layer.ffn_down_s,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        inp = build_cvec(ggml_add(ctx0, cur, ffn_input), il);
        cb(inp, "l_out", il);
    }

    auto * cur = build_norm(inp, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
