#include "models.h"

llm_build_modern_bert::llm_build_modern_bert(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;
    ggml_tensor * inp_pos = build_inp_pos();

    // construct input embeddings (token, type, position)
    inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "inp_embd", -1);

    // embed layer norm
    inpL = build_norm(inpL, model.tok_norm, nullptr, LLM_NORM, 0);
    cb(inpL, "inp_norm", 0);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_no_cache();
    const int n_encoder = n_layer - hparams.n_layer_decision;
    auto ffn_activation = model.is_modern_bert_decision() ? LLM_FFN_GEGLU_ERF : LLM_FFN_GEGLU;
    if (const auto it = model.gguf_kv.find("modern-bert.hidden_activation"); it != model.gguf_kv.end()) {
        const auto & name = it->second;
        if (name == "silu" || name == "swish" || name == "swiglu") {
            ffn_activation = LLM_FFN_SWIGLU;
        } else if (name == "gelu" || name == "gelu_python") {
            ffn_activation = LLM_FFN_GEGLU_ERF;
        } else if (name == "relu") {
            ffn_activation = LLM_FFN_RELU;
        } else if (name == "reglu") {
            ffn_activation = LLM_FFN_REGLU;
        } else {
            ffn_activation = LLM_FFN_GEGLU;
        }
    }

    for (int il = 0; il < n_encoder; ++il) {
        const float freq_base_l  = model.get_rope_freq_base(cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        cur = inpL;

        // attention layer norm
        if (model.layers[il].attn_norm) {
            cur = build_norm(inpL,
                    model.layers[il].attn_norm, NULL,
                    LLM_NORM, il);
            cb(cur, "attn_norm", il);
        }

        // self attention
        auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                n_embd_head, n_head, n_head_kv, il);

        // RoPE
        Qcur = ggml_rope_ext(
                ctx0, Qcur, inp_pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow
                );

        Kcur = ggml_rope_ext(
                ctx0, Kcur, inp_pos, nullptr,
                n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow
                );

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        cur = build_attn(inp_attn,
                    model.layers[il].wo, nullptr, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        cb(cur, "kqv_out", il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        // re-add the layer input
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        // attention layer norm
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   nullptr, nullptr,
                nullptr,                   nullptr, nullptr,
                model.layers[il].ffn_down, nullptr, nullptr,
                nullptr, ffn_activation, LLM_FFN_SEQ, il);

        // attentions bypass the intermediate layer
        cur = ggml_add(ctx0, cur, ffn_inp);

        // input for next layer
        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM, -1);
    cb(cur, "final_norm_out", -1);

    // The Laya/Julia decision head follows llama.cpp b12900 (441d04598).
    if (model.is_modern_bert_decision()) {
        ggml_tensor * scores = nullptr;
        for (size_t type = 0; type < 3; ++type) {
            auto * type_row = ggml_view_1d(ctx0, model.type_embd, n_embd, type * model.type_embd->nb[1]);
            auto * hidden = ggml_add(ctx0, cur, type_row);
            for (int il = n_encoder; il < n_layer; ++il) {
                const auto & layer = model.layers[il];
                auto * attn_in = build_norm(hidden, layer.attn_norm, layer.attn_norm_b, LLM_NORM, il);
                auto [query, key, value] = build_qkv(layer, attn_in, n_embd_head, n_head, n_head_kv, il);
                auto * attn = build_attn(inp_attn, layer.wo, layer.wo_b, nullptr, query, key, value,
                        nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
                if (il == n_layer - 1 && inp_out_ids) {
                    attn = ggml_get_rows(ctx0, attn, inp_out_ids);
                    hidden = ggml_get_rows(ctx0, hidden, inp_out_ids);
                }
                auto * skip = ggml_add(ctx0, hidden, attn);
                auto * ff = build_norm(skip, layer.ffn_norm, layer.ffn_norm_b, LLM_NORM, il);
                ff = build_ffn(ff,
                        layer.ffn_up,   layer.ffn_up_b,   nullptr,
                        nullptr,        nullptr,          nullptr,
                        layer.ffn_down, layer.ffn_down_b, nullptr,
                        nullptr, LLM_FFN_RELU, LLM_FFN_SEQ, il);
                hidden = ggml_add(ctx0, skip, ff);
            }
            auto * score = build_norm(hidden, model.cls_norm, model.cls_norm_b, LLM_NORM, -1);
            score = ggml_gelu_erf(ctx0, ggml_add(ctx0, build_lora_mm(model.cls, score), model.cls_b));
            score = ggml_add(ctx0, build_lora_mm(model.cls_out, score), model.cls_out_b);
            scores = scores ? ggml_concat(ctx0, scores, score, 0) : score;
        }
        cur = scores;
        cb(cur, "decision_scores", -1);
    }

    res->t_embd = cur;
    ggml_build_forward_expand(gf, cur);
}
