#include "models.h"

// Text graph ported from llama.cpp 62bf73d25c + 3bf411934c.
llm_build_muse_glimmer::llm_build_muse_glimmer(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Post-attention and post-FFN RMSNorm use a tighter epsilon than pre-norms.
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        // Expose per-layer residual for DFlash2 speculative drafts (LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * inpSA = inpL;

        // RoPE runs on SWA layers; global layers are NoPE.
        const bool use_rope = hparams.is_swa(il);

        // Pre-attention norm (weight+1 folded at conversion time).
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // Self-attention with sigmoid output gate before o_proj.
        {
            ggml_tensor * attn_inp = cur;
            const bool crop_last_layer = (il == n_layer - 1 && inp_out_ids != nullptr);

            // Emit Q, K, V (and gate when not cropped on the final layer) consecutively so backends
            // can fuse all projections sharing attn_inp into a single GEMM launch.
            ggml_tensor * Qproj = build_lora_mm(model.layers[il].wq, attn_inp, model.layers[il].wq_s);
            cb(Qproj, "Qcur", il);
            ggml_tensor * Kproj = build_lora_mm(model.layers[il].wk, attn_inp, model.layers[il].wk_s);
            cb(Kproj, "Kcur", il);
            ggml_tensor * Vproj = build_lora_mm(model.layers[il].wv, attn_inp, model.layers[il].wv_s);
            cb(Vproj, "Vcur", il);
            ggml_tensor * gate = nullptr;
            if (!crop_last_layer) {
                gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp, model.layers[il].wqkv_gate_s);
                cb(gate, "attn_gate_proj", il);
            }

            ggml_build_forward_expand(gf, Qproj);
            ggml_build_forward_expand(gf, Kproj);
            ggml_build_forward_expand(gf, Vproj);
            if (gate) {
                ggml_build_forward_expand(gf, gate);
            }

            ggml_tensor * Qcur = ggml_reshape_3d(ctx0, Qproj, n_embd_head, n_head,    n_tokens);
            ggml_tensor * Kcur = ggml_reshape_3d(ctx0, Kproj, n_embd_head, n_head_kv, n_tokens);
            ggml_tensor * Vcur = ggml_reshape_3d(ctx0, Vproj, n_embd_head, n_head_kv, n_tokens);

            // QK-norm: attn_q_norm absorbs qk_scale_factor; attn_k_norm is identity.
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            if (use_rope) {
                Qcur = ggml_rope_ext(
                        ctx0, Qcur, inp_pos, nullptr,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                cb(Qcur, "Qcur_rope", il);

                Kcur = ggml_rope_ext(
                        ctx0, Kcur, inp_pos, nullptr,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                cb(Kcur, "Kcur_rope", il);
            }

            // SDPA; wo is deferred until after attention output gating.
            cur = build_attn(inp_attn,
                    NULL, NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (crop_last_layer) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
                gate     = build_lora_mm(model.layers[il].wqkv_gate, attn_inp, model.layers[il].wqkv_gate_s);
                cb(gate, "attn_gate_proj", il);
            }

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // Pre-FFN norm.
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // Dense SwiGLU FFN.
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // Final norm.
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head + logit scale + optional tanh softcap (merged scale so softcap fuses into one pass).
    cur = build_lora_mm(model.output, cur, model.output_s);
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    } else {
        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
