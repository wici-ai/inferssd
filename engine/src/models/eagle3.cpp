#include "models.h"

#include "llama-ext.h"

llm_build_eagle3::llm_build_eagle3(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    if (params.gtype == LLM_GRAPH_TYPE_ENCODER) {
        const int64_t width = hparams.n_embd_inp_enc();
        auto input = std::make_unique<llm_graph_input_embd>(width);
        input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        ggml_set_input(input->embd);

        auto * features = input->embd;
        res->add_input(std::move(input));
        if (hparams.eagle3_norm_before_fc) {
            features = build_norm(features, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        }
        res->t_h_nextn = build_lora_mm(model.fc, features);
        cb(res->t_h_nextn, "eagle3_features", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
        return;
    }

    const auto * target = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    auto * tok_embd = model.tok_embd ? model.tok_embd : target->tok_embd;
    auto * output = model.output ? model.output : target->output;
    auto input = std::make_unique<llm_graph_input_embd>(n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);

    auto * x = ggml_get_rows(ctx0, tok_embd, input->tokens);
    auto * g = input->embd;
    res->add_input(std::move(input));

    const auto & layer = model.layers[0];
    auto * pos = build_inp_pos();
    auto * attn = build_attn_inp_kv();
    x = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, 0);
    auto * g_norm = build_norm(g, layer.attn_norm_2, nullptr, LLM_NORM_RMS, 0);
    auto * cur = ggml_concat(ctx0, x, g_norm, 0);
    const int64_t head = hparams.n_embd_head_v();
    auto * Q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), head, n_head, n_tokens);
    auto * K = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), head, n_head_kv, n_tokens);
    auto * V = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), head, n_head_kv, n_tokens);
    const auto rope = [&](ggml_tensor * t) {
        return ggml_rope_ext(ctx0, t, pos, model.get_rope_factors(cparams, 0), n_rot, rope_type,
                n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    };
    cur = build_attn(attn, layer.wo, nullptr, nullptr, rope(Q), rope(K), V, nullptr, nullptr, nullptr,
            1.0f/sqrtf(float(head)), 0);
    auto * residual = ggml_add(ctx0, cur, hparams.eagle3_norm_before_residual ? g_norm : g);
    cur = build_norm(residual, layer.ffn_norm, nullptr, LLM_NORM_RMS, 0);
    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, nullptr,
            layer.ffn_gate, nullptr, nullptr,
            layer.ffn_down, nullptr, nullptr,
            nullptr, LLM_FFN_SILU, LLM_FFN_PAR, 0);
    cur = ggml_add(ctx0, residual, cur);
    res->t_h_nextn = cur;
    cb(cur, "eagle3_prenorm", 0);
    ggml_build_forward_expand(gf, cur);
    if (n_outputs == 0) {
        return;
    }

    if (auto * rows = build_inp_out_ids()) {
        cur = ggml_get_rows(ctx0, cur, rows);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cur = build_lora_mm(output, cur);
    if (model.d2t) {
        const int64_t draft_vocab = model.d2t->ne[0];
        const int64_t target_vocab = model.vocab.n_tokens();
        const int64_t rows = cur->ne[1];
        auto * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, target_vocab, rows), -INFINITY);
        cur = ggml_set_rows(ctx0, logits, ggml_reshape_3d(ctx0, cur, 1, draft_vocab, rows),
                ggml_reshape_3d(ctx0, model.d2t, draft_vocab, 1, 1));
        cur = ggml_reshape_2d(ctx0, cur, target_vocab, rows);
    }
    res->t_logits = cur;
    cb(cur, "result_output", -1);
    ggml_build_forward_expand(gf, cur);
}
