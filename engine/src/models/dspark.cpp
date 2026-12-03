#include "models.h"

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

void llm_build_dflash::build_dspark_output(
        const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden, ggml_tensor * base) {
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
    ggml_tensor * packed = nullptr;
    if (first) {
        packed = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, blocks), 0.0f);
    }

    for (int64_t pos = first; pos < block_size; ++pos) {
        auto * markov = ggml_get_rows(ctx0, model.dspark_markov_w1, prev);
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
        prev = ggml_argmax(ctx0, logits);
        auto * id = ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, blocks);

        ggml_tensor * confidence = nullptr;
        if (model.dspark_conf_proj) {
            auto * features = ggml_concat(ctx0, ggml_cont(ctx0, block_rows(hidden, pos)), markov, 0);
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
