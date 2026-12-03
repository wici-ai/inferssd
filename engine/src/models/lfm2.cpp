#include "models.h"

#include "../llama-memory-hybrid-iswa.h"
#include "../llama-memory-hybrid.h"

template <bool iswa>
llm_build_lfm2<iswa>::llm_build_lfm2(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    using inp_hybrid_type = std::conditional_t<iswa, llm_graph_input_mem_hybrid_iswa,  llm_graph_input_mem_hybrid>;
    using mem_hybrid_ctx  = std::conditional_t<iswa, llama_memory_hybrid_iswa_context, llama_memory_hybrid_context>;

    // lambda helpers for readability
    auto build_dense_feed_forward = [&model, this](ggml_tensor * cur, int il) -> ggml_tensor * {
        GGML_ASSERT(!model.layers[il].ffn_up_b);
        GGML_ASSERT(!model.layers[il].ffn_gate_b);
        GGML_ASSERT(!model.layers[il].ffn_down_b);
        return build_ffn(cur,
            model.layers[il].ffn_up, NULL, NULL,
            model.layers[il].ffn_gate, NULL, NULL,
            model.layers[il].ffn_down, NULL, NULL,
            NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    };
    auto build_moe_feed_forward = [&model, this](ggml_tensor * cur, int il) -> ggml_tensor * {
        return build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                model.layers[il].ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                static_cast<llama_expert_gating_func_type>(hparams.expert_gating_func),
                il);
    };
    auto build_attn_block = [&model, this](ggml_tensor * cur, ggml_tensor * inp_pos,
                                           auto * inp_attn, int il) -> ggml_tensor * {
        GGML_ASSERT(hparams.n_embd_v_gqa(il) == hparams.n_embd_k_gqa(il));
        const auto & layer = model.layers[il];
        const bool lfm3 = model.arch == LLM_ARCH_LFM3;
        const auto n_embd_head = lfm3 ? hparams.n_embd_head_k(il) : hparams.n_embd_head_v();
        const auto n_head_q    = lfm3 ? hparams.n_head(il) : n_head;
        const auto n_head_kv   = hparams.n_head_kv(il);

        auto [q, k, v] = build_qkv(layer, cur, n_embd_head, n_head_q, n_head_kv, il);

        // qk norm
        q = build_norm(q, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
        cb(q, "model.layers.{}.self_attn.q_layernorm", il);
        k = build_norm(k, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
        cb(k, "model.layers.{}.self_attn.k_layernorm", il);

        // RoPE
        ggml_tensor * rope_factors = lfm3 && !hparams.is_swa(il) ? layer.rope_freqs : nullptr;
        const auto rotations = lfm3 ? hparams.n_rot(il) : n_rot;
        const auto base = lfm3 ? model.get_rope_freq_base(cparams, il) : freq_base;
        const auto scale = lfm3 ? model.get_rope_freq_scale(cparams, il) : freq_scale;
        q = ggml_rope_ext(ctx0, q, inp_pos, rope_factors, rotations, rope_type, n_ctx_orig, base, scale, ext_factor,
                          attn_factor, beta_fast, beta_slow);
        k = ggml_rope_ext(ctx0, k, inp_pos, rope_factors, rotations, rope_type, n_ctx_orig, base, scale, ext_factor,
                          attn_factor, beta_fast, beta_slow);

        ggml_tensor * out = build_attn(inp_attn,
                lfm3 ? nullptr : layer.wo, nullptr, lfm3 ? nullptr : layer.wo_s,
                q, k, v, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
        if (lfm3) {
            cb(out, "attn_out", il);
            ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, cur, layer.wqkv_gate_s));
            cb(gate, "model.layers.{}.self_attn.gate", il);
            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head_q, n_tokens);
            gate = ggml_reshape_3d(ctx0, gate, 1, n_head_q, n_tokens);
            out = ggml_mul(ctx0, out, gate);
            out = ggml_reshape_2d(ctx0, out, n_embd_head * n_head_q, n_tokens);
            out = build_lora_mm(layer.wo, out, layer.wo_s);
        }

        cb(out, "model.layers.{}.self_attn.out_proj", il);

        return out;
    };
    auto build_shortconv_block = [&model, this](ggml_tensor *        cur,
                                                llm_graph_input_rs * inp_recr,
                                                int                  il) -> ggml_tensor * {
        const auto * mctx_cur = static_cast<const mem_hybrid_ctx *>(mctx)->get_recr();
        const uint32_t kv_head      = mctx_cur->get_head();
        const int64_t  n_seq_tokens = ubatch.n_seq_tokens;
        const int64_t  n_seqs       = ubatch.n_seqs;
        GGML_ASSERT(n_seqs != 0);
        GGML_ASSERT(ubatch.equal_seqs());
        GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

        GGML_ASSERT(hparams.n_shortconv_l_cache > 1);
        const uint32_t d_conv = hparams.n_shortconv_l_cache - 1;

        // {n_embd, n_tokens} => {n_embd, n_seq_tokens, n_seqs}
        cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], n_seq_tokens, n_seqs);

        auto * bcx = build_lora_mm(model.layers[il].shortconv.in_proj, cur);
        cb(bcx, "model.layers.{}.conv.in_proj", il);

        constexpr auto n_chunks = 3;
        GGML_ASSERT(bcx->ne[0] % n_chunks == 0);
        const auto chunk_size = bcx->ne[0] / n_chunks;
        auto *     b          = ggml_view_3d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->ne[2], bcx->nb[1], bcx->nb[2],
                                             0 * chunk_size * ggml_element_size(bcx));
        auto *     c          = ggml_view_3d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->ne[2], bcx->nb[1], bcx->nb[2],
                                             1 * chunk_size * ggml_element_size(bcx));
        auto *     x          = ggml_view_3d(ctx0, bcx, chunk_size, bcx->ne[1], bcx->ne[2], bcx->nb[1], bcx->nb[2],
                                             2 * chunk_size * ggml_element_size(bcx));

        auto * bx = ggml_transpose(ctx0, ggml_mul(ctx0, b, x));

        // read conv state
        auto * conv_state = mctx_cur->get_r_l(il);
        auto * conv_rs    = build_rs(inp_recr, conv_state, hparams.n_embd_r(), n_seqs);
        auto * conv       = ggml_reshape_3d(ctx0, conv_rs, d_conv, hparams.n_embd, n_seqs);

        bx = ggml_concat(ctx0, conv, bx, 0);
        GGML_ASSERT(bx->ne[0] > conv->ne[0]);

        // last d_conv columns is a new conv state
        auto * new_conv = ggml_view_3d(ctx0, bx, conv->ne[0], bx->ne[1], bx->ne[2], bx->nb[1], bx->nb[2],
                                       (bx->ne[0] - conv->ne[0]) * ggml_element_size(bx));
        GGML_ASSERT(ggml_are_same_shape(conv, new_conv));

        // write new conv conv state
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_conv,
                                               ggml_view_1d(ctx0, conv_state, ggml_nelements(new_conv),
                                                            kv_head * d_conv * n_embd * ggml_element_size(new_conv))));

        auto * conv_kernel = model.layers[il].shortconv.conv;
        auto * conv_out    = ggml_ssm_conv(ctx0, bx, conv_kernel);
        cb(conv_out, "model.layers.{}.conv.conv", il);

        auto * y = ggml_mul(ctx0, c, conv_out);
        y        = build_lora_mm(model.layers[il].shortconv.out_proj, y);
        cb(y, "model.layers.{}.conv.out_proj", il);
        // {n_embd, n_seq_tokens, n_seqs} => {n_embd, n_tokens}
        y = ggml_reshape_2d(ctx0, y, y->ne[0], n_seq_tokens * n_seqs);

        return y;
    };
    const auto build_prompt_shortconv = [&model, this](ggml_tensor * cur, int il) {
        const auto & weights = model.layers[il].shortconv;
        auto * bcx = build_lora_mm(weights.in_proj, cur);
        cb(bcx, "model.layers.{}.conv.in_proj", il);
        GGML_ASSERT(bcx->ne[0] % 3 == 0 && hparams.n_shortconv_l_cache > 1);
        const int64_t chunk = bcx->ne[0] / 3;
        const auto chunk_bytes = chunk * ggml_element_size(bcx);
        auto * b = ggml_view_2d(ctx0, bcx, chunk, bcx->ne[1], bcx->nb[1], 0);
        auto * c = ggml_view_2d(ctx0, bcx, chunk, bcx->ne[1], bcx->nb[1], chunk_bytes);
        auto * x = ggml_view_2d(ctx0, bcx, chunk, bcx->ne[1], bcx->nb[1], 2 * chunk_bytes);

        auto * bx = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul(ctx0, b, x)));
        bx = ggml_pad_ext(ctx0, bx, hparams.n_shortconv_l_cache - 1, 0, 0, 0, 0, 0, 0, 0);
        auto * conv = ggml_ssm_conv(ctx0, bx, weights.conv);
        cb(conv, "model.layers.{}.conv.conv", il);
        auto * out = build_lora_mm(weights.out_proj, ggml_mul(ctx0, c, ggml_reshape_2d(ctx0, conv, chunk, n_tokens)));
        cb(out, "model.layers.{}.conv.out_proj", il);
        return out;
    };

    // actual graph construction starts here
    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    cb(cur, "model.embed_tokens", -1);

    ggml_build_forward_expand(gf, cur);

    const bool decision = model.is_lfm3_decision();
    auto * prompt_attn = decision ? build_attn_inp_no_cache(true) : nullptr;
    inp_hybrid_type * inp_hybrid = nullptr;
    if (!decision) {
        if constexpr (iswa) {
            inp_hybrid = build_inp_mem_hybrid_iswa();
        } else {
            inp_hybrid = build_inp_mem_hybrid();
        }
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = cur;
            cb(cur, "layer_inp", il);
            ggml_build_forward_expand(gf, cur);
        }

        const bool is_moe_layer = il >= static_cast<int>(hparams.n_layer_dense_lead);

        auto * prev_cur = cur;
        cur             = build_norm(cur, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "model.layers.{}.operator_norm", il);

        if (hparams.is_recurrent(il)) {
            cur = decision ? build_prompt_shortconv(cur, il) : build_shortconv_block(cur, inp_hybrid->get_recr(), il);
        } else {
            cur = decision ? build_attn_block(cur, inp_pos, prompt_attn, il) :
                             build_attn_block(cur, inp_pos, inp_hybrid->get_attn(), il);
        }
        if (model.layers[il].attn_post_norm) {
            cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "model.layers.{}.post_operator_norm", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
            prev_cur = ggml_get_rows(ctx0, prev_cur, inp_out_ids);
        }

        cur = ggml_add(ctx0, prev_cur, cur);

        auto * ffn_norm_out = build_norm(cur, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(ffn_norm_out, "model.layers.{}.ffn_norm", il);

        ggml_tensor * ffn_out =
            is_moe_layer ? build_moe_feed_forward(ffn_norm_out, il) : build_dense_feed_forward(ffn_norm_out, il);
        if (model.layers[il].ffn_post_norm) {
            ffn_out = build_norm(ffn_out, model.layers[il].ffn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(ffn_out, "model.layers.{}.post_ffn_norm", il);
        }
        cb(ffn_norm_out, "model.layers.{}.ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_out);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);

    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// Explicit template instantiations
template struct llm_build_lfm2<true>;
template struct llm_build_lfm2<false>;

// media entries (an image or audio prefix) are embeddings, text entries are tokens
static bool lfm2_is_media(const llama_ubatch & ubatch, int64_t i) {
    return !ubatch.token || ubatch.token[i] == LLAMA_TOKEN_NULL;
}

// non-causal within a sequence, the media never reads the text, so it is a function of the media alone
// in the head, the text and the media only read their own kind
class llm_graph_input_attn_media : public llm_graph_input_attn_no_cache {
public:
    llm_graph_input_attn_media(const llama_hparams & hparams, const llama_cparams & cparams, bool is_head) :
        llm_graph_input_attn_no_cache(hparams, cparams), is_head(is_head) {}

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<bool> is_media(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            is_media[i] = lfm2_is_media(*ubatch, i);
        }

        const auto fill_mask = [&](auto * data, auto zero, auto ninf) {
            for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
                for (int64_t i0 = 0; i0 < n_tokens; ++i0) {
                    bool visible = ubatch->seq_id[i0][0] == ubatch->seq_id[i1][0];
                    if (is_head) {
                        visible = visible && is_media[i0] == is_media[i1];
                    } else {
                        visible = visible && !(is_media[i1] && !is_media[i0]);
                    }
                    data[i1 * n_tokens + i0] = visible ? zero : ninf;
                }
            }
        };

        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));
        if (self_kq_mask->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_kq_mask->data, ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY));
        } else {
            fill_mask((float *) self_kq_mask->data, 0.0f, -INFINITY);
        }
    }

    const bool is_head;
};

// 1 where the previous (next) token is the left (right) neighbor in the same sequence
// the last media entry does not read the text on its right
class llm_graph_input_conv_mask : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data_left(n_tokens, 0.0f);
        std::vector<float> data_right(n_tokens, 0.0f);
        for (int64_t i = 0; i + 1 < n_tokens; ++i) {
            const bool is_next = ubatch->seq_id[i][0] == ubatch->seq_id[i + 1][0] && ubatch->pos[i] + 1 == ubatch->pos[i + 1];
            data_right[i]    = is_next && !(lfm2_is_media(*ubatch, i) && !lfm2_is_media(*ubatch, i + 1));
            data_left[i + 1] = is_next;
        }
        ggml_backend_tensor_set(left,  data_left.data(),  0, ggml_nbytes(left));
        ggml_backend_tensor_set(right, data_right.data(), 0, ggml_nbytes(right));
    }

    ggml_tensor * left  = nullptr; // F32 [1, n_tokens]
    ggml_tensor * right = nullptr; // F32 [1, n_tokens]
};

llm_build_lfm2_d1_omni::llm_build_lfm2_d1_omni(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int     n_layer_enc = n_layer - hparams.n_layer_decision;

    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    cb(cur, "model.embed_tokens", -1);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    llm_graph_input_attn_no_cache * inp_attn[2];
    for (bool is_head : {false, true}) {
        auto inp = std::make_unique<llm_graph_input_attn_media>(hparams, cparams, is_head);
        inp->self_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
        ggml_set_input(inp->self_kq_mask);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
        inp_attn[is_head] = (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
    }

    auto inp_conv = std::make_unique<llm_graph_input_conv_mask>();
    inp_conv->left  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
    inp_conv->right = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
    ggml_set_input(inp_conv->left);
    ggml_set_input(inp_conv->right);
    ggml_tensor * conv_left  = inp_conv->left;
    ggml_tensor * conv_right = inp_conv->right;
    res->add_input(std::move(inp_conv));

    for (int il = 0; il < n_layer_enc; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * inpL = cur;
        cur = build_norm(cur, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "model.layers.{}.operator_norm", il);

        if (hparams.is_recurrent(il)) {
            ggml_tensor * bcx = build_lora_mm(layer.shortconv.in_proj, cur);
            cb(bcx, "model.layers.{}.conv.in_proj", il);

            ggml_tensor * b = ggml_view_2d(ctx0, bcx, n_embd, n_tokens, bcx->nb[1], 0 * n_embd * ggml_element_size(bcx));
            ggml_tensor * c = ggml_view_2d(ctx0, bcx, n_embd, n_tokens, bcx->nb[1], 1 * n_embd * ggml_element_size(bcx));
            ggml_tensor * x = ggml_view_2d(ctx0, bcx, n_embd, n_tokens, bcx->nb[1], 2 * n_embd * ggml_element_size(bcx));

            // centred 3-tap conv, a tap outside the sequence reads 0
            ggml_tensor * bx  = ggml_mul(ctx0, b, x);
            ggml_tensor * bxp = ggml_pad_ext(ctx0, bx, 0, 0, 1, 1, 0, 0, 0, 0);
            ggml_tensor * prv = ggml_view_2d(ctx0, bxp, n_embd, n_tokens, bxp->nb[1], 0);
            ggml_tensor * nxt = ggml_view_2d(ctx0, bxp, n_embd, n_tokens, bxp->nb[1], 2 * bxp->nb[1]);

            GGML_ASSERT(hparams.n_shortconv_l_cache == 3);
            ggml_tensor * taps = ggml_cont(ctx0, ggml_transpose(ctx0, layer.shortconv.conv));
            ggml_tensor * tap0 = ggml_view_1d(ctx0, taps, n_embd, 0 * taps->nb[1]);
            ggml_tensor * tap1 = ggml_view_1d(ctx0, taps, n_embd, 1 * taps->nb[1]);
            ggml_tensor * tap2 = ggml_view_1d(ctx0, taps, n_embd, 2 * taps->nb[1]);

            ggml_tensor * y = ggml_mul(ctx0, bx, tap1);
            y = ggml_add(ctx0, y, ggml_mul(ctx0, ggml_mul(ctx0, prv, tap0), conv_left));
            y = ggml_add(ctx0, y, ggml_mul(ctx0, ggml_mul(ctx0, nxt, tap2), conv_right));
            cb(y, "model.layers.{}.conv.conv", il);

            cur = build_lora_mm(layer.shortconv.out_proj, ggml_mul(ctx0, c, y));
            cb(cur, "model.layers.{}.conv.out_proj", il);
        } else {
            auto [q, k, v] = build_qkv(layer, cur, n_embd_head, n_head, hparams.n_head_kv(il), il);

            q = build_norm(q, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            k = build_norm(k, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);

            q = ggml_rope_ext(ctx0, q, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                              ext_factor, attn_factor, beta_fast, beta_slow);
            k = ggml_rope_ext(ctx0, k, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                              ext_factor, attn_factor, beta_fast, beta_slow);

            cur = build_attn(inp_attn[0],
                    layer.wo, nullptr, layer.wo_s,
                    q, k, v, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
            cb(cur, "model.layers.{}.self_attn.out_proj", il);
        }

        cur = ggml_add(ctx0, cur, inpL);

        ggml_tensor * ffn_out = build_norm(cur, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        ffn_out = build_ffn(ffn_out,
                layer.ffn_up,   nullptr, layer.ffn_up_s,
                layer.ffn_gate, nullptr, layer.ffn_gate_s,
                layer.ffn_down, nullptr, layer.ffn_down_s,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);

        cur = ggml_add(ctx0, cur, ffn_out);
        cb(cur, "l_out", il);
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    cur = build_decision_head(model, cur, inp_attn[1], inp_out_ids);

    res->t_embd = cur;
    ggml_build_forward_expand(gf, cur);
}

// same as llama_model_modern_bert::graph::build_decision_head(), with the head counts of the head layers
ggml_tensor * llm_build_lfm2_d1_omni::build_decision_head(
        const llama_model & model, ggml_tensor * inp,
        llm_graph_input_attn_no_cache * inp_attn,
        ggml_tensor * inp_out_ids) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int     n_layer_enc = n_layer - hparams.n_layer_decision;

    ggml_tensor * scores = nullptr;

    // the question type is not a graph input, so the head is evaluated for each of them
    for (uint32_t it = 0; it < 3; ++it) {
        ggml_tensor * type_row = ggml_view_1d(ctx0, model.type_embd, n_embd, it * model.type_embd->nb[1]);
        ggml_tensor * inpL = ggml_add(ctx0, inp, type_row);

        for (int il = n_layer_enc; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * cur = build_norm(inpL, layer.attn_norm, layer.attn_norm_b, LLM_NORM, il);
            cb(cur, "attn_norm", il);

            // no positional encoding in the head
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, hparams.n_head(il), hparams.n_head_kv(il), il);

            cur = build_attn(inp_attn,
                        layer.wo, layer.wo_b, layer.wo_s,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
            cb(cur, "kqv_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
                inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
            }

            ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
            cb(ffn_inp, "ffn_inp", il);

            cur = build_norm(ffn_inp, layer.ffn_norm, layer.ffn_norm_b, LLM_NORM, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    layer.ffn_up,   layer.ffn_up_b, layer.ffn_up_s,
                    nullptr,        nullptr,        nullptr,
                    layer.ffn_down, layer.ffn_down_b, layer.ffn_down_s,
                    NULL,
                    LLM_FFN_RELU,
                    LLM_FFN_SEQ, il);

            inpL = ggml_add(ctx0, cur, ffn_inp);
        }

        // scorer
        ggml_tensor * cur = build_norm(inpL, model.cls_norm, model.cls_norm_b, LLM_NORM, -1);
        cur = ggml_add(ctx0, build_lora_mm(model.cls, cur), model.cls_b);
        cur = ggml_gelu_erf(ctx0, cur);
        cur = ggml_add(ctx0, build_lora_mm(model.cls_out, cur), model.cls_out_b);

        scores = scores ? ggml_concat(ctx0, scores, cur, 0) : cur;
    }
    cb(scores, "decision_scores", -1);

    return scores;
}
