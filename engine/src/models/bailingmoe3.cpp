// SPDX-License-Identifier: MIT
#include "models.h"
#include "llama-memory-recurrent.h"

llm_build_bailingmoe3::llm_build_bailingmoe3(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid_k();
    auto * inp_rs = inp->get_recr();
    auto * inp_attn = inp->get_attn();

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t n_head = hparams.n_head();
    const int64_t head_dim = hparams.n_embd_head_kda;
    const int64_t d_inner = n_head * head_dim;
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t qk_head_dim = hparams.n_embd_head_k_mla();
    const int64_t v_head_dim = hparams.n_embd_head_v_mla();
    const int64_t qk_rope_head_dim = hparams.n_rot_full;
    const int64_t qk_nope_head_dim = qk_head_dim - qk_rope_head_dim;
    const int64_t kv_lora_rank = hparams.n_lora_kv;
    auto rope_sections = hparams.rope_sections;
    const float kq_scale = 1.0f / sqrtf((float) qk_head_dim);

    GGML_ASSERT(n_seqs > 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        const auto & layer = model.layers[il];
        ggml_tensor * inpSA = inpL;
        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recurrent(il)) {
            const auto * mctx_cur = inp_rs->mctx;
            ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
            ggml_tensor * conv_state_all = build_rs(inp_rs, conv_states_all, conv_states_all->ne[0], n_seqs);

            const int64_t d_state = (d_conv - 1) * d_inner;
            const int64_t total_state = 3 * d_state;
            const size_t state_elt = ggml_element_size(conv_state_all);
            const int64_t slot = mctx_cur->get_head();
            const auto convolve = [&](ggml_tensor * proj, ggml_tensor * bias, ggml_tensor * scale,
                    ggml_tensor * weight, int index) {
                ggml_tensor * projected = build_lora_mm(proj, cur, scale);
                if (bias) {
                    projected = ggml_add(ctx0, projected, bias);
                }
                projected = ggml_reshape_3d(ctx0, projected, d_inner, n_seq_tokens, n_seqs);
                ggml_tensor * old = ggml_view_3d(ctx0, conv_state_all, d_conv - 1, d_inner, n_seqs,
                        (d_conv - 1) * state_elt, total_state * state_elt, index * d_state * state_elt);
                ggml_tensor * joined = ggml_concat(ctx0, old, ggml_transpose(ctx0, projected), 0);
                ggml_tensor * tail = ggml_view_3d(ctx0, joined, d_conv - 1, d_inner, n_seqs,
                        joined->nb[1], joined->nb[2], n_seq_tokens * joined->nb[0]);
                ggml_tensor * dst = ggml_view_3d(ctx0, conv_states_all, d_conv - 1, d_inner, n_seqs,
                        (d_conv - 1) * state_elt, total_state * state_elt, (slot * total_state + index * d_state) * state_elt);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));

                weight = ggml_reshape_2d(ctx0, weight, d_conv, d_inner);
                ggml_tensor * value = ggml_silu(ctx0, ggml_ssm_conv(ctx0, joined, weight));
                return ggml_reshape_4d(ctx0, value, head_dim, n_head, n_seq_tokens, n_seqs);
            };
            ggml_tensor * q = convolve(layer.wq, layer.wq_b, layer.wq_s, layer.ssm_q_conv, 0);
            ggml_tensor * k = convolve(layer.wk, layer.wk_b, layer.wk_s, layer.ssm_k_conv, 1);
            ggml_tensor * v = convolve(layer.wv, layer.wv_b, layer.wv_s, layer.ssm_v_conv, 2);

            ggml_tensor * gate = build_lora_mm(layer.ssm_f_a, cur);
            gate = ggml_add(ctx0, gate, layer.ssm_dt_b);
            gate = ggml_reshape_3d(ctx0, gate, head_dim, n_head, n_tokens);
            ggml_tensor * a = ggml_reshape_3d(ctx0, layer.ssm_a, 1, n_head, 1);
            gate = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_mul(ctx0, gate, a)), hparams.kda_gate_lower_bound);
            gate = ggml_reshape_4d(ctx0, gate, head_dim, n_head, n_seq_tokens, n_seqs);
            cb(gate, "kda_gate", il);

            ggml_tensor * beta = build_lora_mm(layer.ssm_beta, cur);
            beta = ggml_sigmoid(ctx0, ggml_reshape_4d(ctx0, beta, 1, n_head, n_seq_tokens, n_seqs));

            q = build_gdn_l2_norm(ctx0, q, hparams.f_norm_rms_eps);
            k = build_gdn_l2_norm(ctx0, k, hparams.f_norm_rms_eps);

            ggml_tensor * states_all = mctx_cur->get_s_l(il);
            ggml_tensor * state = build_rs(inp_rs, states_all, hparams.n_embd_s(), n_seqs);
            state = ggml_reshape_4d(ctx0, state, head_dim, head_dim, n_head, n_seqs);

            auto [out, new_state] = build_delta_net(q, k, v, gate, beta, state, il);
            ggml_tensor * dst = ggml_view_1d(ctx0, states_all, hparams.n_embd_s() * n_seqs,
                    slot * hparams.n_embd_s() * ggml_element_size(states_all));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, dst));

            ggml_tensor * out_gate = build_lora_mm(layer.ssm_g_a, cur);
            out_gate = ggml_reshape_3d(ctx0, out_gate, head_dim, n_head, n_tokens);
            out = ggml_cont_3d(ctx0, out, head_dim, n_head, n_tokens);
            out = build_norm(out, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il);
            out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, out_gate));
            cur = build_lora_mm(layer.wo, ggml_reshape_2d(ctx0, out, d_inner, n_tokens), layer.wo_s);
            cb(cur, "kda_out", il);
        } else {
            ggml_tensor * attn_input = cur;
            ggml_tensor * q_all;
            if (layer.wq_a) {
                q_all = build_lora_mm(layer.wq_a, cur);
                cb(q_all, "q_a", il);
                q_all = build_norm(q_all, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
                cb(q_all, "q_a_norm", il);
                q_all = build_lora_mm(layer.wq_b, q_all);
                cb(q_all, "q_b", il);
            } else {
                q_all = build_lora_mm(layer.wq, cur, layer.wq_s);
            }
            ggml_tensor * q_nope = ggml_view_3d(ctx0, q_all, qk_nope_head_dim, n_head, n_tokens,
                    ggml_row_size(q_all->type, qk_head_dim),
                    ggml_row_size(q_all->type, qk_head_dim) * n_head, 0);
            ggml_tensor * q_pe = ggml_view_3d(ctx0, q_all, qk_rope_head_dim, n_head, n_tokens,
                    ggml_row_size(q_all->type, qk_head_dim),
                    ggml_row_size(q_all->type, qk_head_dim) * n_head,
                    ggml_row_size(q_all->type, qk_nope_head_dim));

            ggml_tensor * kv_all = build_lora_mm(layer.wkv_a_mqa, cur);
            ggml_tensor * kv = ggml_view_2d(ctx0, kv_all, kv_lora_rank, n_tokens,
                    ggml_row_size(kv_all->type, kv_lora_rank + qk_rope_head_dim), 0);
            ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_all, qk_rope_head_dim, 1, n_tokens,
                    ggml_row_size(kv_all->type, kv_lora_rank + qk_rope_head_dim),
                    ggml_row_size(kv_all->type, kv_lora_rank + qk_rope_head_dim),
                    ggml_row_size(kv_all->type, kv_lora_rank));

            auto * factors = model.get_rope_factors(cparams, il);
            const auto rotate = [&](ggml_tensor * t) {
                if (rope_type == LLAMA_ROPE_TYPE_MROPE) {
                    return ggml_rope_multi(ctx0, t, inp_pos, factors, qk_rope_head_dim, rope_sections.data(),
                            rope_type, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                }
                return ggml_rope_ext(ctx0, t, inp_pos, factors, qk_rope_head_dim, rope_type, n_ctx_orig,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            };
            q_pe = rotate(q_pe);
            k_pe = rotate(k_pe);
            kv = build_norm(kv, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

            q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
            q_nope = build_lora_mm(layer.wk_b, q_nope);
            q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);

            ggml_tensor * q = ggml_concat(ctx0, q_nope, q_pe, 0);
            kv = ggml_reshape_3d(ctx0, kv, kv_lora_rank, 1, n_tokens);
            ggml_tensor * k = ggml_concat(ctx0, kv, k_pe, 0);

            cur = build_attn(inp_attn, nullptr, nullptr, nullptr,
                    q, k, kv, nullptr, nullptr, layer.wv_b, kq_scale, il);

            ggml_tensor * attn_gate = build_lora_mm(layer.wqkv_gate, attn_input, layer.wqkv_gate_s);
            attn_gate = ggml_sigmoid(ctx0, ggml_reshape_3d(ctx0, attn_gate, 1, n_head, n_tokens));
            cur = ggml_reshape_3d(ctx0, cur, v_head_dim, n_head, n_tokens);
            cur = ggml_mul(ctx0, cur, attn_gate);
            cur = build_lora_mm(layer.wo, ggml_reshape_2d(ctx0, cur, v_head_dim * n_head, n_tokens), layer.wo_s);
            cb(cur, "mla_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up, nullptr, layer.ffn_up_s,
                    layer.ffn_gate, nullptr, layer.ffn_gate_s,
                    layer.ffn_down, nullptr, layer.ffn_down_s,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            ggml_tensor * moe = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU,
                    hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il, nullptr, nullptr,
                    layer.ffn_up_exps_s, layer.ffn_gate_exps_s, layer.ffn_down_exps_s);
            ggml_tensor * shared = build_ffn(cur,
                    layer.ffn_up_shexp, nullptr, layer.ffn_up_shexp_s,
                    layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                    layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cur = ggml_add(ctx0, moe, shared);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);
        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
