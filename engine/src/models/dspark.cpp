#include "models.h"

#include "llama-kv-cache.h"

#include <cmath>

ggml_tensor * llm_build_dflash::build_dspark_input(
        const llama_model & model, ggml_tensor * tokens, ggml_tensor * embeddings) {
    const int64_t blocks = ubatch.n_seqs_unq;
    const int64_t block_size = blocks > 0 ? n_tokens / blocks : 0;
    if (block_size == 0 || n_tokens % blocks != 0 || block_size > hparams.dflash_block_size) {
        // Graph reservation can present a full ubatch outside the trained block.
        return ggml_get_rows(ctx0, embeddings, tokens);
    }

    auto * anchors = ggml_view_2d(ctx0, tokens, 1, blocks, tokens->nb[0] * block_size, 0);
    anchors = ggml_get_rows(ctx0, embeddings, ggml_cont_1d(ctx0, anchors, blocks));
    if (model.tok_norm) {
        anchors = build_norm(anchors, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }
    auto * input = ggml_reshape_3d(ctx0, anchors, n_embd, 1, blocks);
    if (block_size > 1) {
        auto * learned = model.dspark_mask_embd;
        learned = ggml_view_3d(ctx0, learned, n_embd, block_size - 1, 1, learned->nb[1], learned->nb[2], 0);
        learned = ggml_repeat_4d(ctx0, ggml_cast(ctx0, learned, GGML_TYPE_F32), n_embd, block_size - 1, blocks, 1);
        input = ggml_concat(ctx0, input, learned, 1);
    }
    return ggml_reshape_2d(ctx0, input, n_embd, n_tokens);
}

void llm_build_dflash::build_dspark_mla(const llama_model & model) {
    const int64_t latent = hparams.n_lora_kv;
    const int64_t key = hparams.n_embd_head_k_mla();
    const int64_t value = hparams.n_embd_head_v_mla();
    const int64_t key_nope = key - n_rot;
    const float scale = 1.0f/std::sqrt((float) key);

    auto * input_pos = build_inp_pos();
    auto * attention = build_attn_inp_k_swa();
    const auto rope = [&](ggml_tensor * tensor) {
        return ggml_rope_ext(ctx0, tensor, input_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
    };
    const auto build_kv = [&](ggml_tensor * features, int il) {
        const auto & layer = model.layers[il];
        auto * projected = build_lora_mm(layer.wkv_a_mqa, features);
        auto * kv = ggml_view_2d(ctx0, projected, latent, n_tokens, projected->nb[1], 0);
        kv = ggml_reshape_3d(ctx0, build_norm(kv, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il), latent, 1, n_tokens);
        auto * k_rope = ggml_view_3d(ctx0, projected, n_rot, 1, n_tokens, projected->nb[1], projected->nb[1],
                ggml_row_size(projected->type, latent));
        return std::make_pair(ggml_concat(ctx0, kv, rope(k_rope), 0), kv);
    };

    if (ubatch.embd && !ubatch.token) {
        const int64_t width = hparams.n_embd_inp_enc();
        auto features = std::make_unique<llm_graph_input_embd>(width);
        features->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        ggml_set_input(features->embd);
        auto * fused = build_norm(build_lora_mm(model.fc, features->embd), model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        res->add_input(std::move(features));

        for (int il = 0; il < n_layer; ++il) {
            auto * cached = build_kv(fused, il).first;
            if (attention->self_k_rot) {
                cached = ggml_mul_mat_aux(ctx0, cached, attention->self_k_rot);
            }
            ggml_build_forward_expand(gf, attention->mctx->cpy_k(ctx0, cached, attention->get_k_idxs(), il));
        }
        res->t_embd = fused;
        return;
    }

    const auto * target = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    auto * embeddings = model.tok_embd ? model.tok_embd : target->tok_embd;
    auto * output = model.output ? model.output : target->output;
    auto input = std::make_unique<llm_graph_input_embd>(n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(input->tokens);
    res->t_inp_tokens = input->tokens;
    auto * x = build_dspark_input(model, input->tokens, embeddings);
    res->add_input(std::move(input));
    attention->block_uniform = true;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const int64_t heads = hparams.n_head(il);
        auto * normalized = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        auto * q = build_lora_mm(layer.wq, normalized);
        const size_t q_head_stride = ggml_row_size(q->type, key);
        auto * q_nope = ggml_view_3d(ctx0, q, key_nope, heads, n_tokens, q_head_stride, q->nb[1], 0);
        q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
        q_nope = ggml_permute(ctx0, build_lora_mm(layer.wk_b, q_nope), 0, 2, 1, 3);
        auto * q_rope = ggml_view_3d(ctx0, q, n_rot, heads, n_tokens, q_head_stride, q->nb[1],
                ggml_row_size(q->type, key_nope));
        auto * q_cur = ggml_concat(ctx0, q_nope, rope(q_rope), 0);
        auto [k_cur, v_cur] = build_kv(normalized, il);
        auto * attended = build_attn(attention, nullptr, nullptr, nullptr, q_cur, k_cur, v_cur,
                nullptr, nullptr, nullptr, scale, il);
        attended = ggml_reshape_3d(ctx0, attended, latent, heads, n_tokens);
        attended = build_lora_mm(layer.wv_b, ggml_permute(ctx0, attended, 0, 2, 1, 3));
        attended = ggml_cont_2d(ctx0, ggml_permute(ctx0, attended, 0, 2, 1, 3), value * heads, n_tokens);
        attended = build_lora_mm(layer.wo, attended);

        auto * residual = ggml_add(ctx0, x, attended);
        normalized = build_norm(residual, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        auto * ffn = build_ffn(normalized, layer.ffn_up, nullptr, nullptr, layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        x = ggml_add(ctx0, residual, ffn);
    }

    x = build_norm(x, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(x, "result_norm", -1);
    res->t_embd = x;
    auto * hidden = draft_output_rows(x);
    auto * logits = build_lora_mm(output, hidden);
    if (hparams.f_final_logit_softcapping > 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;
        logits = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f/cap)), cap);
    }
    cb(logits, "result_output", -1);
    build_dspark_output(model, res->t_inp_tokens, hidden, logits);
}

void llm_graph_context::build_dspark_output(
        const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden, ggml_tensor * base,
        ggml_tensor * confidence_hidden, ggml_tensor * recurrent_input) {
    const int64_t blocks = ubatch.n_seqs_unq;
    GGML_ASSERT(blocks > 0 && base->ne[1] % blocks == 0 && n_tokens % blocks == 0);
    const int64_t block_size = base->ne[1] / blocks;
    const int64_t input_block_size = n_tokens / blocks;
    const int64_t first = hparams.dspark_sample_from_anchor ? 0 : 1;

    auto block_rows = [&](ggml_tensor * x, int64_t pos) {
        return ggml_view_2d(ctx0, x, x->ne[0], blocks, x->nb[1] * block_size, x->nb[1] * pos);
    };
    auto * anchors = ggml_view_2d(ctx0, tokens, 1, blocks, tokens->nb[0] * input_block_size, 0);
    auto * prev = ggml_cont_1d(ctx0, anchors, blocks);
    const auto recurrent_row = [&](int64_t width, int64_t pos, int64_t offset) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, recurrent_input, width, blocks, recurrent_input->nb[1] * input_block_size,
                pos * recurrent_input->nb[1] + offset * recurrent_input->nb[0]));
    };
    auto * markov_context = recurrent_input ? recurrent_row(n_embd, 0, 0) : nullptr;
    auto * inv_temp = recurrent_input && first < block_size ? recurrent_row(1, first, 1) : nullptr;
    auto * greedy = inv_temp ? ggml_scale_bias(ctx0, ggml_step(ctx0, inv_temp), -1.0f, 1.0f) : nullptr;
    ggml_tensor * packed = nullptr;
    if (first) {
        packed = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, blocks), 0.0f);
    }

    ggml_tensor * state = nullptr;
    for (int64_t pos = first; pos < block_size; ++pos) {
        auto * markov = ggml_get_rows(ctx0, model.dspark_markov_w1, prev);
        if (model.dspark_joint_proj) {
            const int64_t rank = markov->ne[0];
            if (!state) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, blocks), 0.0f);
            }
            auto * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, markov, 0),
                    ggml_cont(ctx0, block_rows(hidden, pos)), 0);
            if (markov_context) {
                joint = ggml_concat(ctx0, joint, markov_context, 0);
            }
            joint = ggml_add(ctx0, build_lora_mm(model.dspark_joint_proj, joint), model.dspark_joint_proj_b);
            const auto chunk = [&](int64_t step) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, blocks, joint->nb[1], step*rank*joint->nb[0]));
            };
            auto * gate = ggml_sigmoid(ctx0, chunk(0));
            auto * candidate = ggml_tanh(ctx0, chunk(1));
            state = ggml_add(ctx0, candidate, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, candidate)));
            markov = ggml_tanh(ctx0, chunk(2));
        }
        auto * bias = build_lora_mm(model.dspark_markov_w2, markov);
        if (model.dspark_markov_w2_b) {
            bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
        }
        auto * logits = ggml_add(ctx0, block_rows(base, pos), bias);
        if (model.d2t) {
            // Choose the next predecessor in target vocabulary order, including tie handling.
            const int64_t draft_vocab = logits->ne[0];
            const int64_t target_vocab = model.vocab.n_tokens();
            auto * expanded = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, target_vocab, blocks), -INFINITY);
            logits = ggml_set_rows(ctx0, expanded, ggml_reshape_3d(ctx0, logits, 1, draft_vocab, blocks),
                    ggml_reshape_3d(ctx0, model.d2t, draft_vocab, 1, 1));
            logits = ggml_reshape_2d(ctx0, logits, target_vocab, blocks);
        }
        if (markov_context && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            logits = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f/cap)), cap);
        }
        cb(logits, "dspark_markov_logits", -1);
        prev = ggml_argmax(ctx0, logits);
        auto * id = ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, blocks);

        if (recurrent_input) {
            const int64_t vocab = logits->ne[0];
            const int64_t count = std::min<int64_t>(64, vocab);
            auto * ids = ggml_top_k(ctx0, logits, count);
            const auto select = [&](ggml_tensor * data, ggml_tensor * rows, int64_t width) {
                return ggml_reshape_2d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, data, 1, width, blocks), rows), rows->ne[0], blocks);
            };
            auto * scores = select(logits, ids, vocab);
            auto * order = ggml_argsort(ctx0, scores, GGML_SORT_ORDER_DESC);
            ids = select(ids, order, count);
            scores = select(scores, order, count);
            auto * probabilities = ggml_soft_max(ctx0, ggml_mul(ctx0, scores, inv_temp));
            auto * above = ggml_step(ctx0, ggml_sub(ctx0, ggml_cumsum(ctx0, probabilities), recurrent_row(1, pos, 0)));
            auto * index = ggml_scale_bias(ctx0, ggml_clamp(ctx0, ggml_sum_rows(ctx0, above), 1.0f, (float) count), -1.0f, (float) count);
            index = ggml_cast(ctx0, index, GGML_TYPE_I32);
            auto * ids_f = ggml_cast(ctx0, ids, GGML_TYPE_F32);
            auto * drawn = select(ids_f, index, count);
            auto * chosen = ggml_add(ctx0, drawn, ggml_mul(ctx0, greedy, ggml_sub(ctx0, id, drawn)));
            prev = ggml_cast(ctx0, ggml_reshape_1d(ctx0, chosen, blocks), GGML_TYPE_I32);
            auto * num = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, blocks), (float) count);
            auto * row = ggml_concat(ctx0, ggml_concat(ctx0, chosen, num, 0), ggml_concat(ctx0, ids_f, probabilities, 0), 0);
            row = ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
            packed = packed ? ggml_concat(ctx0, packed, row, 1) : row;
            continue;
        }

        ggml_tensor * confidence = nullptr;
        if (model.dspark_conf_proj) {
            auto * features = ggml_concat(ctx0, ggml_cont(ctx0, block_rows(confidence_hidden ? confidence_hidden : hidden, pos)),
                    markov, 0);
            confidence = build_lora_mm(model.dspark_conf_proj, features);
            if (model.dspark_conf_proj_b) {
                confidence = ggml_add(ctx0, confidence, model.dspark_conf_proj_b);
            }
            confidence = ggml_sigmoid(ctx0, confidence);
        } else {
            confidence = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, blocks), 1.0f);
        }

        auto * row = ggml_pad(ctx0, ggml_concat(ctx0, id, confidence, 0), n_embd - 2, 0, 0, 0);
        packed = packed ? ggml_concat(ctx0, packed, row, 1) : row;
    }

    // Return the selected token and confidence for each position. Consume the full
    // model logits on the backend and keep only the selected rows for the driver.
    packed = ggml_reshape_3d(ctx0, packed, n_embd, blocks, block_size);
    packed = ggml_cont(ctx0, ggml_permute(ctx0, packed, 0, 2, 1, 3));
    if (input_block_size > block_size) {
        packed = ggml_pad(ctx0, packed, 0, input_block_size - block_size, 0, 0);
    }
    res->t_h_nextn = ggml_reshape_2d(ctx0, packed, n_embd, n_tokens);
    cb(res->t_h_nextn, "dspark_block_ids_confidence", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);
}
