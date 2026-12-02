#include "models.h"

#include "llama-ext.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

llm_build_dflash::llm_build_dflash(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    auto * inp_pos = build_inp_pos();
    const bool swa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;
    auto * attn = swa ? nullptr : build_attn_inp_kv();
    auto * attn_swa = swa ? build_attn_inp_kv_iswa() : nullptr;
    auto rope = [&](ggml_tensor * cur, int il) {
        if (hparams.rope_disabled_layers[il]) {
            return cur;
        }
        if (rope_type == GGML_ROPE_TYPE_MROPE) {
            const auto & s = hparams.rope_sections;
            int sections[4] = {s[0], s[1], s[2], s[3]};
            return ggml_rope_multi(ctx0, cur, inp_pos, nullptr, n_rot, sections,
                    rope_type, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        }
        return ggml_rope_ext(ctx0, cur, inp_pos, model.layers[0].rope_freqs, n_rot,
                rope_type, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    };

    if (ubatch.embd) {
        // Fuse the target's captured inputs; only the draft's own cache is updated.
        const int64_t width = hparams.n_embd_inp_enc();
        auto features = std::make_unique<llm_graph_input_embd>(width);
        features->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        ggml_set_input(features->embd);
        auto * fused = build_norm(build_lora_mm(model.fc, features->embd), model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        res->add_input(std::move(features));

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];
            const int64_t dim = hparams.n_embd_head_k(il);
            const int64_t heads = hparams.n_head_kv(il);
            auto * K = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, fused, layer.wk_s), dim, heads, n_tokens);
            auto * V = layer.wv ? ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, fused, layer.wv_s), dim, heads, n_tokens)
                                : ggml_rms_norm(ctx0, K, hparams.f_norm_rms_eps);
            K = rope(build_norm(K, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il), il);

            const bool sliding = swa && hparams.is_swa(il);
            const auto * cache = attn ? attn->mctx : (sliding ? attn_swa->mctx->get_swa() : attn_swa->mctx->get_base());
            auto * rows_k = attn ? attn->get_k_idxs() : (sliding ? attn_swa->get_k_idxs_swa() : attn_swa->get_k_idxs());
            auto * rows_v = attn ? attn->get_v_idxs() : (sliding ? attn_swa->get_v_idxs_swa() : attn_swa->get_v_idxs());
            auto * rot_k = attn ? attn->self_k_rot : (sliding ? attn_swa->self_k_rot_swa : attn_swa->self_k_rot);
            auto * rot_v = attn ? attn->self_v_rot : (sliding ? attn_swa->self_v_rot_swa : attn_swa->self_v_rot);
            if (rot_k) {
                K = ggml_mul_mat_aux(ctx0, K, rot_k);
            }
            if (rot_v) {
                V = ggml_mul_mat_aux(ctx0, V, rot_v);
            }
            ggml_build_forward_expand(gf, cache->cpy_k(ctx0, K, rows_k, il));
            ggml_build_forward_expand(gf, cache->cpy_v(ctx0, V, rows_v, il));
        }
        return;
    }

    const auto * target = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    auto * embeddings = model.tok_embd ? model.tok_embd : target->tok_embd;
    auto * output = model.output ? model.output : target->output;
    auto tokens = std::make_unique<llm_graph_input_embd>(n_embd);
    tokens->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(tokens->tokens);
    res->t_inp_tokens = tokens->tokens;
    auto * x = ggml_get_rows(ctx0, embeddings, tokens->tokens);
    res->add_input(std::move(tokens));
    if (model.tok_norm) {
        x = build_norm(x, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }
    if (hparams.f_embedding_scale != 0.0f) {
        x = ggml_scale(ctx0, x, hparams.f_embedding_scale);
    }
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const int64_t dim = hparams.n_embd_head_k(il);
        const int64_t heads = hparams.n_head(il);
        const int64_t kv_heads = hparams.n_head_kv(il);
        const float scale = hparams.f_attention_scale != 0.0f ? hparams.f_attention_scale : 1.0f/sqrtf(float(dim));
        auto * norm = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        auto * Q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, norm, layer.wq_s), dim, heads, n_tokens);
        auto * K = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, norm, layer.wk_s), dim, kv_heads, n_tokens);
        auto * V = layer.wv ? ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, norm, layer.wv_s), dim, kv_heads, n_tokens)
                            : ggml_rms_norm(ctx0, K, hparams.f_norm_rms_eps);
        Q = rope(build_norm(Q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il), il);
        K = rope(build_norm(K, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il), il);
        auto * out = attn_swa
            ? build_attn(attn_swa, layer.wo, nullptr, layer.wo_s, Q, K, V, nullptr, layer.attn_sinks, nullptr, scale, il)
            : build_attn(attn, layer.wo, nullptr, layer.wo_s, Q, K, V, nullptr, layer.attn_sinks, nullptr, scale, il);
        if (hparams.f_attn_out_scale != 0.0f) {
            out = ggml_scale(ctx0, out, hparams.f_attn_out_scale);
        }
        if (layer.attn_post_norm) {
            out = build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        }
        auto * residual = ggml_add(ctx0, out, x);
        out = build_norm(residual, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        out = build_ffn(out,
                layer.ffn_up,   nullptr, layer.ffn_up_s,
                layer.ffn_gate, nullptr, layer.ffn_gate_s,
                layer.ffn_down, nullptr, layer.ffn_down_s,
                nullptr, (llm_ffn_op_type) hparams.dflash_ffn_op, LLM_FFN_PAR, il);
        if (layer.ffn_post_norm) {
            out = build_norm(out, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        }
        x = ggml_add(ctx0, residual, out);
        if (layer.out_scale) {
            x = ggml_mul(ctx0, x, layer.out_scale);
        }
    }
    if (auto * out_ids = build_inp_out_ids()) {
        x = ggml_get_rows(ctx0, x, out_ids);
    }
    x = build_norm(x, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_embd = x;
    x = build_lora_mm(output, x);
    if (x->ne[0] > model.vocab.n_tokens()) {
        x = ggml_cont(ctx0, ggml_view_2d(ctx0, x, model.vocab.n_tokens(), x->ne[1], x->nb[1], 0));
    }
    cb(x, "result_output", -1);
    res->t_logits = x;
    ggml_build_forward_expand(gf, x);
}
