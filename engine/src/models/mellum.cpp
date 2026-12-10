#include "models.h"

#include <cmath>
#include <type_traits>

// Adapted from ggml-org/llama.cpp src/models/mellum.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).
// Fork note: optional multi-context MTP draft head (graph_mtp) is omitted because this tree does not wire
// LLAMA_CONTEXT_TYPE_MTP / build_inp_embd_state; trailing NextN blocks are dropped at load time via
// drop_nextn_blocks(), while the trunk graph still exports post-norm res->t_h_nextn.

template <bool iswa>
llm_build_mellum<iswa>::llm_build_mellum(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    using inp_attn_type = std::conditional_t<iswa, llm_graph_input_attn_kv_iswa, llm_graph_input_attn_kv>;
    inp_attn_type * inp_attn = nullptr;

    if constexpr (iswa) {
        inp_attn = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, nullptr,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            // Plain RoPE on SWA layers (matches upstream llama_model_mellum::get_rope_params)
            const int64_t n_rot_l = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
            if (n_rot_l > 0) {
                const bool    is_swa_l      = hparams.is_swa(il);
                const float   freq_base_l   = model.get_rope_freq_base (cparams, il);
                const float   freq_scale_l  = model.get_rope_freq_scale(cparams, il);
                const float   ext_factor_l  = is_swa_l ? 0.0f  : ext_factor;
                const float   attn_factor_l = is_swa_l ? 1.0f  : attn_factor;
                const float   beta_fast_l   = is_swa_l ? 32.0f : beta_fast;
                const float   beta_slow_l   = is_swa_l ? 1.0f  : beta_slow;
                ggml_tensor * rope_factors  = model.get_rope_factors(cparams, il);
                Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors,
                        n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
                Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_factors,
                        n_rot_l, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids && !cparams.embeddings_nextn) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // MoE
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, nullptr,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);
        cur = moe_out;

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "ffn_out", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur,
            model.output_norm, nullptr,
            LLM_NORM_RMS, -1);

    // post-norm hidden state feeds both the LM head and optional NextN consumers
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (cparams.embeddings_nextn) {
        ggml_build_forward_expand(gf, res->t_h_nextn);
        if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

template struct llm_build_mellum<false>;
template struct llm_build_mellum<true>;
