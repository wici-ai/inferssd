#include "models.h"

#include <cmath>
#include <memory>

// EAGLE-3 feature-fusion encoder: projects concatenated hidden states from 3 target layers
// ([n_embd_inp_enc, n_tokens]) into the draft decoder's hidden width ([n_embd, n_tokens]).
template <>
llm_build_eagle3<true>::llm_build_eagle3(const llama_model & model, const llm_graph_params & params) :
        llm_graph_context(params) {
    auto inp_target = std::make_unique<llm_graph_input_embd>(hparams.n_embd_inp_enc());
    inp_target->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp_enc(), n_tokens);
    ggml_set_input(inp_target->embd);

    ggml_tensor * cur = inp_target->embd;
    cb(cur, "inp_embd", -1);
    res->add_input(std::move(inp_target));

    if (hparams.norm_before_fc) {
        cur = build_norm(cur, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        cb(cur, "enc_input_norm", -1);
    }

    cur = build_lora_mm(model.fc, cur);
    cb(cur, "fc_out", -1);

    // Store fused g_embeddings in t_h_nextn so callers read them via llama_get_embeddings_nextn().
    ggml_set_output(cur);
    res->t_h_nextn = cur;

    ggml_build_forward_expand(gf, cur);
}

// EAGLE-3 single-layer autoregressive draft decoder: pairs shifted token embeddings with
// either fused target features from the encoder or the previous draft step's pre-norm state
// (supplied via llama_decode_mtp() / build_inp_mtp_h()).
template <>
llm_build_eagle3<false>::llm_build_eagle3(const llama_model & model, const llm_graph_params & params) :
        llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_layer == 1);

    ggml_tensor * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->tok_embd != nullptr &&
                "EAGLE3 decoder requires token embeddings (own or from target model)");
        tok_embd = model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    ggml_tensor * inp_embd = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inp_embd, "inp_embd", -1);
    res->add_input(std::move(inp));

    ggml_tensor * inp_g = build_inp_mtp_h();
    cb(inp_g, "inp_g_embeddings", -1);

    ggml_tensor * inp_pos     = build_inp_pos();
    auto *        inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    ggml_tensor * cur = inp_g;
    const int il = 0;
    {
        ggml_tensor * embd_norm = build_norm(inp_embd, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(embd_norm, "embd_norm", il);

        ggml_tensor * g_norm = build_norm(inp_g, model.layers[il].attn_norm_2, nullptr, LLM_NORM_RMS, -1);
        cb(g_norm, "g_norm", il);

        ggml_tensor * inpSA = hparams.norm_before_residual ? g_norm : inp_g;

        cur = ggml_concat(ctx0, embd_norm, g_norm, 0);
        cb(cur, "concat_embd", il);

        ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, cur);
        cb(Qcur, "Qcur", il);

        ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
        cb(Kcur, "Kcur", il);

        ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
        cb(Vcur, "Vcur", il);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);
        Qcur = ggml_rope_ext(
                ctx0, Qcur, inp_pos, rope_factors,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        Kcur = ggml_rope_ext(
                ctx0, Kcur, inp_pos, rope_factors,
                n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(Qcur, "Qcur_rope", il);
        cb(Kcur, "Kcur_rope", il);

        cur = build_attn(inp_attn,
                model.layers[il].wo, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "post_attn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   nullptr, nullptr,
                model.layers[il].ffn_gate, nullptr, nullptr,
                model.layers[il].ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "eagle3_prenorm", il);
    }

    ggml_tensor * h_out = (cparams.embeddings_nextn && cparams.embeddings_nextn_masked && inp_out_ids)
        ? ggml_get_rows(ctx0, cur, inp_out_ids)
        : cur;
    ggml_set_output(h_out);
    res->t_h_nextn = h_out;
    ggml_build_forward_expand(gf, h_out);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    ggml_tensor * output = model.output;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr &&
                "EAGLE3 decoder requires an output projection (own or from target model)");
        output = model_other->output;
    }
    cur = build_lora_mm(output, cur);

    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_out_rows    = cur->ne[1];
        const int64_t n_vocab_tgt   = (int64_t) model.vocab.n_tokens();

        GGML_ASSERT(model.d2t->type == GGML_TYPE_I64);
        GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

        ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab_tgt, n_out_rows), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_out_rows),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab_tgt, n_out_rows);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
