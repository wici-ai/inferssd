// SPDX-License-Identifier: MIT
#include "models.h"

// Mistral Large 4 text graph, adapted from llama.cpp b12900.
llm_build_mistral_large4::llm_build_mistral_large4(const llama_model & model, const llm_graph_params & params) :
        llm_graph_context(params) {
    const int64_t head_k = hparams.n_embd_head_k_mla();
    const int64_t latent = hparams.n_lora_kv;
    const int64_t indexer_width = hparams.indexer_head_size;
    const int64_t indexer_heads = hparams.indexer_n_head;
    const float attention_scale = 1.0f / sqrtf(float(head_k));

    auto * cur = build_inp_embd(model.tok_embd);
    auto * positions = build_inp_pos();
    auto * position_scale = ggml_scale_bias(ctx0, build_inp_attn_scale(), 1.0f, -1.0f);
    auto * attention = build_attn_inp_k_dsa();
    auto * output_ids = build_inp_out_ids();
    const bool extract_last = (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];
    ggml_tensor * top_k = nullptr;

    // SSMax multiplies each query head by s * log(pos + 1) + b.
    const auto ssmax = [&](ggml_tensor * s, ggml_tensor * b, int64_t heads) {
        auto * pos = ggml_repeat_4d(ctx0, position_scale, 1, heads, n_tokens, 1);
        auto * scale = ggml_mul(ctx0, pos, ggml_reshape_3d(ctx0, s, 1, heads, 1));
        return ggml_add(ctx0, scale, ggml_reshape_3d(ctx0, b, 1, heads, 1));
    };
    const auto pad_rope = [&](ggml_tensor * value) {
        auto * pad = ggml_new_tensor_3d(ctx0, value->type, n_rot, value->ne[1], value->ne[2]);
        return ggml_concat(ctx0, value, ggml_fill(ctx0, pad, 0.0f), 0);
    };

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = cur;
        const auto & layer = model.layers[il];
        const auto & extra = model.get_mistral_large4_layer(il);
        const auto rope = [&](ggml_tensor * value) {
            return ggml_rope_ext(ctx0, value, positions, layer.rope_freqs, n_rot, rope_type,
                n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        };
        const auto rotary_width = extra.use_rope ? n_rot : 0;
        const auto plain_width = head_k - rotary_width;

        auto * residual = cur;
        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        if (hparams.indexer_full[il]) {
            auto * iq = build_norm(cur, extra.indexer_q_norm, extra.indexer_q_norm_b, LLM_NORM, il);
            iq = build_lora_mm(layer.indexer_attn_q_b, iq);
            iq = ggml_reshape_3d(ctx0, iq, indexer_width, indexer_heads, n_tokens);
            iq = ggml_mul(ctx0, iq, ssmax(extra.indexer_ssmax_s, extra.indexer_ssmax_b, indexer_heads));

            auto * ik = build_lora_mm(layer.indexer_attn_k, cur);
            ik = build_norm(ik, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, il);
            ik = ggml_reshape_3d(ctx0, ik, indexer_width, 1, n_tokens);
            if (extra.use_rope) {
                iq = rope(iq);
                ik = rope(ik);
            }
            top_k = build_dsa_top_k(attention, iq, ik, build_lora_mm(layer.indexer_proj, cur), il);
        }
        GGML_ASSERT(top_k); // shared-indexer layers use the previous full layer's scores

        auto * query = build_lora_mm(layer.wq, cur);
        const auto query_stride = ggml_row_size(query->type, head_k);
        auto * q_plain = ggml_view_3d(ctx0, query, plain_width, n_head, n_tokens,
            query_stride, query_stride * n_head, 0);
        q_plain = ggml_permute(ctx0, q_plain, 0, 2, 1, 3);
        q_plain = build_lora_mm(layer.wk_b, q_plain);
        q_plain = ggml_permute(ctx0, q_plain, 0, 2, 1, 3);
        if (extra.use_rope) {
            auto * q_rope = ggml_view_3d(ctx0, query, rotary_width, n_head, n_tokens,
                query_stride, query_stride * n_head, ggml_row_size(query->type, plain_width));
            query = ggml_concat(ctx0, q_plain, rope(q_rope), 0);
        } else {
            query = pad_rope(q_plain);
        }
        query = ggml_mul(ctx0, query, ssmax(extra.attn_ssmax_s, extra.attn_ssmax_b, n_head));

        ggml_tensor * key = nullptr;
        ggml_tensor * value = nullptr;
        if (extra.kv_source == uint32_t(il)) {
            auto * compressed = build_lora_mm(layer.wkv_a_mqa, cur);
            const auto kv_stride = ggml_row_size(compressed->type, latent + rotary_width);
            value = ggml_view_2d(ctx0, compressed, latent, n_tokens, kv_stride, 0);
            value = build_norm(value, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
            value = ggml_reshape_3d(ctx0, value, latent, 1, n_tokens);
            if (extra.use_rope) {
                auto * k_rope = ggml_view_3d(ctx0, compressed, rotary_width, 1, n_tokens,
                    kv_stride, kv_stride, ggml_row_size(compressed->type, latent));
                key = ggml_concat(ctx0, value, rope(k_rope), 0);
            } else {
                key = pad_rope(value);
            }
        }
        cur = build_attn(attention->mla.get(), layer.wo, nullptr, layer.wo_s,
            query, key, value, nullptr, nullptr, layer.wv_b, top_k, attention_scale, il);
        if (il == n_layer - 1 && output_ids && !extract_last) {
            cur = ggml_get_rows(ctx0, cur, output_ids);
            residual = ggml_get_rows(ctx0, residual, output_ids);
        }

        residual = ggml_add(ctx0, cur, residual);
        cur = build_norm(residual, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        if (uint32_t(il) < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur, layer.ffn_up, nullptr, nullptr, layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            auto * input = cur;
            cur = build_moe_ffn(cur, layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
                nullptr, n_expert, n_expert_used, LLM_FFN_SILU, hparams.expert_weights_norm, hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func, il, nullptr, layer.ffn_gate_up_exps);
            if (layer.ffn_up_shexp) {
                auto * shared = build_ffn(input,
                    layer.ffn_up_shexp, nullptr, nullptr, layer.ffn_gate_shexp, nullptr, nullptr,
                    layer.ffn_down_shexp, nullptr, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cur = ggml_add(ctx0, cur, shared);
            }
        }
        cur = build_cvec(ggml_add(ctx0, cur, residual), il);
        cb(cur, "l_out", il);
    }

    if (extract_last) {
        res->t_layer_inp[n_layer] = cur;
        if (output_ids) {
            cur = ggml_get_rows(ctx0, cur, output_ids);
        }
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;
    cur = build_lora_mm(model.output, cur);
    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;
        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f / cap)), cap);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
