#include "models.h"

#include <cmath>

llm_build_cohere2moe::llm_build_cohere2moe(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const llm_norm_type norm_type = hparams.f_norm_rms_eps == 0.0f ? LLM_NORM : LLM_NORM_RMS;
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const int64_t n_embd_head = hparams.n_embd_head_v(il);
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_k(il));

        ggml_tensor * ffn_inp = build_norm(inpL, layer.attn_norm, nullptr, norm_type, il);
        cb(ffn_inp, "attn_norm", il);

        auto [Qcur, Kcur, Vcur] = build_qkv(layer, ffn_inp,
                n_embd_head, hparams.n_head(il), hparams.n_head_kv(il), il);
        // The dense prefix and sliding-window layers use the global RoPE parameters.
        if (hparams.is_swa(il) || static_cast<uint32_t>(il) < hparams.n_layer_dense_lead) {
            const int n_rot_layer = hparams.n_rot(il);
            GGML_ASSERT(n_embd_head == n_rot_layer);
            auto * rope_factors = model.get_rope_factors(cparams, il);
            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors, n_rot_layer, rope_type, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_factors, n_rot_layer, rope_type, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        }
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        ggml_tensor * attn_out = build_attn(inp_attn, layer.wo, layer.wo_b, layer.wo_s,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / std::sqrt(float(n_embd_head)), il);

        if (il == n_layer - 1 && inp_out_ids) {
            attn_out = ggml_get_rows(ctx0, attn_out, inp_out_ids);
            inpL     = ggml_get_rows(ctx0, inpL, inp_out_ids);
            ffn_inp  = ggml_get_rows(ctx0, ffn_inp, inp_out_ids);
        }

        ggml_tensor * ffn_out;
        if (layer.ffn_gate_inp == nullptr) {
            ffn_out = build_ffn(ffn_inp,
                    layer.ffn_up,   nullptr, layer.ffn_up_s,
                    layer.ffn_gate, nullptr, layer.ffn_gate_s,
                    layer.ffn_down, nullptr, layer.ffn_down_s,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            ffn_out = build_moe_ffn(ffn_inp,
                    layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps, nullptr,
                    n_expert, n_expert_used, LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func, il, nullptr, layer.ffn_gate_up_exps,
                    layer.ffn_up_exps_s, layer.ffn_gate_exps_s, layer.ffn_down_exps_s);
            cb(ffn_out, "ffn_moe_out", il);

            if (layer.ffn_up_shexp) {
                ggml_tensor * shared = build_ffn(ffn_inp,
                        layer.ffn_up_shexp,   nullptr, layer.ffn_up_shexp_s,
                        layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                        layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                        nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cb(shared, "ffn_shexp", il);
                ffn_out = ggml_scale(ctx0, ggml_add(ctx0, ffn_out, shared), 0.5f);
            }
        }
        cb(ffn_out, "ffn_out", il);

        ggml_tensor * cur = ggml_add(ctx0, ffn_out, inpL);
        cur = ggml_add(ctx0, cur, attn_out);
        inpL = build_cvec(cur, il);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, norm_type, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    if (hparams.f_logit_scale) {
        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
