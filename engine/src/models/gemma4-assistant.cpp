#include "models.h"

#include "llama-ext.h"

llm_build_gemma4_assistant::llm_build_gemma4_assistant(const llama_model & model, const llm_graph_params & params) :
        llm_graph_context(params) {
    const auto * target = llama_get_model(cparams.ctx_other);
    const int64_t width = hparams.n_embd_inp();
    auto input = std::make_unique<llm_graph_input_embd>(width);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    auto * x = ggml_scale(ctx0, ggml_get_rows(ctx0, target->tok_embd, input->tokens), sqrtf(float(width)));
    auto * cur = build_lora_mm(model.nextn_proj_pre, ggml_concat(ctx0, x, input->embd, 0));
    res->add_input(std::move(input));

    auto * attn = build_attn_inp_kv_iswa();
    auto * pos = build_inp_pos();
    auto * rows = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const int64_t head = hparams.n_embd_head_k(il);
        auto * norm = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        auto * q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, norm, layer.wq_s), head, hparams.n_head(il), n_tokens);
        q = build_norm(q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);

        const bool swa = hparams.is_swa(il);
        q = ggml_rope_ext(ctx0, q, pos, swa ? nullptr : layer.rope_freqs, hparams.n_rot(il),
                rope_type, n_ctx_orig, model.get_rope_freq_base(cparams, il),
                model.get_rope_freq_scale(cparams, il), ext_factor, attn_factor, beta_fast, beta_slow);
        auto * out = build_attn(attn, layer.wo, nullptr, layer.wo_s, q, nullptr, nullptr,
                nullptr, nullptr, nullptr, hparams.f_attention_scale, il,
                swa ? cparams.assistant_kv_swa : cparams.assistant_kv_full);
        if (il == n_layer - 1 && rows) {
            out = ggml_get_rows(ctx0, out, rows);
            cur = ggml_get_rows(ctx0, cur, rows);
        }
        out = ggml_add(ctx0, cur, build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il));
        auto * mlp = build_norm(out, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        mlp = build_ffn(mlp, layer.ffn_up, nullptr, layer.ffn_up_s,
                layer.ffn_gate, nullptr, layer.ffn_gate_s,
                layer.ffn_down, nullptr, layer.ffn_down_s, nullptr, LLM_FFN_GELU, LLM_FFN_PAR, il);
        mlp = build_norm(mlp, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cur = ggml_mul(ctx0, ggml_add(ctx0, out, mlp), layer.out_scale);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_logits = build_lora_mm(model.output, cur);
    res->t_h_nextn = build_lora_mm(model.nextn_proj_post, cur);
    cb(res->t_logits, "result_output", -1);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_logits);
    ggml_build_forward_expand(gf, res->t_h_nextn);
}
