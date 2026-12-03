#include "models.h"

// backbone of the Kokoro TTS pipeline: the PL-BERT phoneme encoder (an ALBERT model)
// - token and position embeddings have a small width, a projection brings them to n_embd
// - one layer is stored and applied n_layer times
// it has no lm_head, the rest of the model is inside the mmproj

llm_build_kokoro::llm_build_kokoro(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int64_t n_embd_tok  = model.pos_embd->ne[0];

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    ggml_tensor * inp_pos  = build_inp_pos();
    ggml_tensor * embd_pos = ggml_get_rows(ctx0, model.pos_embd, inp_pos);
    ggml_build_forward_expand(gf, embd_pos);

    // token + position (+ type) embeddings, in the small width
    inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd_tok, n_tokens, inpL->nb[1], 0));
    inpL = ggml_add(ctx0, inpL, embd_pos);
    cb(inpL, "inp_embd", -1);

    inpL = build_norm(inpL, model.tok_norm, model.tok_norm_b, LLM_NORM, 0);
    cb(inpL, "inp_norm", 0);

    inpL = ggml_add(ctx0, build_lora_mm(model.tok_embd_proj, inpL), model.tok_embd_proj_b);
    cb(inpL, "inp_proj", 0);

    auto * inp_attn = build_attn_inp_no_cache();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const auto & layer = model.layers[0];

    for (int il = 0; il < n_layer; ++il) {
        cur = inpL;

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur,
                    n_embd_head, n_head, n_head_kv, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    layer.wo, layer.wo_b, layer.wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
            cb(cur, "kqv_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, inpL);
        cur = build_norm(cur, layer.attn_out_norm, layer.attn_out_norm_b, LLM_NORM, il);

        ggml_tensor * ffn_inp = cur;
        cb(ffn_inp, "ffn_inp", il);

        cur = build_ffn(cur,
                layer.ffn_up,   layer.ffn_up_b,   layer.ffn_up_s,
                nullptr,        nullptr,          nullptr,
                layer.ffn_down, layer.ffn_down_b, layer.ffn_down_s,
                nullptr,
                LLM_FFN_GELU, LLM_FFN_SEQ, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_norm(cur, layer.layer_out_norm, layer.layer_out_norm_b, LLM_NORM, il);

        inpL = cur;
    }

    cur = inpL;

    cb(cur, "result_embd", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
