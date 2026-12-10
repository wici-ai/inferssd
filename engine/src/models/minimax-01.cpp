#include "models.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// Adapted from ggml-org/llama.cpp src/models/minimax-01.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).

namespace {

class llm_graph_input_la : public llm_graph_input_i {
public:
    explicit llm_graph_input_la(const llama_hparams & hparams) : hparams(hparams) {}

    void set_input(const llama_ubatch * ubatch) override {
        // assumes an equal ubatch split across sequences
        const int64_t n_head       = hparams.n_head();
        const int32_t n_seqs       = ubatch->n_seqs;
        const int32_t n_seqs_unq   = ubatch->n_seqs_unq;
        const int32_t n_tokens     = ubatch->n_tokens;
        const int32_t n_seq_tokens = ubatch->n_seq_tokens;

        std::vector<llama_pos> p0(n_seqs_unq, std::numeric_limits<llama_pos>::max());

        // lowest token position in the ubatch for each stream
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id seq_id  = ubatch->seq_id[i][0];
            const int32_t      seq_idx = ubatch->seq_idx[seq_id];
            const llama_pos    pos     = ubatch->pos[i];
            if (p0[seq_idx] > pos) {
                p0[seq_idx] = pos;
            }
        }

        std::vector<float> slopes_buf(n_head);
        const float start = powf(2.0f, -powf(2.0f, -(log2f(float(n_head)) - 3.0f)));
        const float ratio = start;
        for (int64_t h = 0; h < n_head; ++h) {
            slopes_buf[h] = start * powf(ratio, float(h));
        }

        auto write_f32 = [](ggml_tensor * t, const std::vector<float> & src) {
            if (ggml_backend_buffer_is_host(t->buffer)) {
                std::copy(src.begin(), src.end(), (float *) t->data);
            } else {
                ggml_backend_tensor_set(t, src.data(), 0, src.size() * sizeof(float));
            }
        };

        if (inp_slopes) {
            write_f32(inp_slopes, slopes_buf);
        }

        if (inp_q_decay) {
            std::vector<float> buf((size_t) n_seqs * n_head * n_seq_tokens, 0.0f);
            for (int32_t s = 0; s < n_seqs; ++s) {
                for (int32_t i = 0; i < n_seq_tokens; ++i) {
                    const llama_seq_id seq_id  = ubatch->seq_id[s * n_seq_tokens + i][0];
                    const int32_t      seq_idx = ubatch->seq_idx[seq_id];
                    const llama_pos    pos     = ubatch->pos[s * n_seq_tokens + i];
                    const int32_t      pos_rel = pos - p0[seq_idx];

                    for (int64_t h = 0; h < n_head; ++h) {
                        buf[(size_t) seq_idx * n_head * n_seq_tokens + (size_t) i * n_head + h] = -slopes_buf[h] * float(pos_rel + 1);
                    }
                }
            }
            write_f32(inp_q_decay, buf);
        }

        if (inp_k_decay) {
            std::vector<float> buf((size_t) n_seqs * n_head * n_seq_tokens, 0.0f);
            for (int32_t s = 0; s < n_seqs; ++s) {
                for (int32_t i = 0; i < n_seq_tokens; ++i) {
                    const llama_seq_id seq_id  = ubatch->seq_id[s * n_seq_tokens + i][0];
                    const int32_t      seq_idx = ubatch->seq_idx[seq_id];
                    const llama_pos    pos     = ubatch->pos[s * n_seq_tokens + i];
                    const int32_t      pos_rel = pos - p0[seq_idx];

                    for (int64_t h = 0; h < n_head; ++h) {
                        buf[(size_t) seq_idx * n_head * n_seq_tokens + (size_t) i * n_head + h] = -slopes_buf[h] * float(n_seq_tokens - pos_rel - 1);
                    }
                }
            }
            write_f32(inp_k_decay, buf);
        }

        if (inp_diag_decay) {
            std::vector<float> buf((size_t) n_seqs * n_head * n_seq_tokens * n_seq_tokens, 0.0f);
            for (int32_t s = 0; s < n_seqs; ++s) {
                for (int64_t h = 0; h < n_head; ++h) {
                    for (int32_t j = 0; j < n_seq_tokens; ++j) {
                        const llama_seq_id seq_id    = ubatch->seq_id[s * n_seq_tokens + j][0];
                        const int32_t      seq_idx   = ubatch->seq_idx[seq_id];
                        const llama_pos    pos_j     = ubatch->pos[s * n_seq_tokens + j];
                        const int32_t      pos_rel_j = pos_j - p0[seq_idx];

                        for (int32_t i = 0; i < n_seq_tokens; ++i) {
                            const llama_pos pos_i     = ubatch->pos[s * n_seq_tokens + i];
                            const int32_t   pos_rel_i = pos_i - p0[seq_idx];

                            const int32_t index   = pos_rel_j - pos_rel_i;
                            const float   s_index = index >= 0 ? -slopes_buf[h] * float(index) : -INFINITY;
                            buf[(size_t) seq_idx * n_head * n_seq_tokens * n_seq_tokens + (size_t) h * n_seq_tokens * n_seq_tokens + (size_t) j * n_seq_tokens + i] = s_index;
                        }
                    }
                }
            }
            write_f32(inp_diag_decay, buf);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        bool res = true;

        res &= (   inp_q_decay &&    inp_q_decay->ne[2] == params.ubatch.n_seq_tokens &&    inp_q_decay->ne[3] == params.ubatch.n_seqs);
        res &= (   inp_k_decay &&    inp_k_decay->ne[2] == params.ubatch.n_seq_tokens &&    inp_k_decay->ne[3] == params.ubatch.n_seqs);
        res &= (inp_diag_decay && inp_diag_decay->ne[1] == params.ubatch.n_seq_tokens && inp_diag_decay->ne[3] == params.ubatch.n_seqs);

        return res;
    }

    const llama_hparams hparams;

    ggml_tensor * inp_slopes     = nullptr; // F32 [n_head]
    ggml_tensor * inp_q_decay    = nullptr; // F32 [1, n_head, n_seq_tokens, n_seqs]
    ggml_tensor * inp_k_decay    = nullptr; // F32 [1, n_head, n_seq_tokens, n_seqs]
    ggml_tensor * inp_diag_decay = nullptr; // F32 [n_seq_tokens, n_seq_tokens, n_head, n_seqs]
};

} // namespace

llm_build_minimax_01::llm_build_minimax_01(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    // head_dim can exceed n_rot in MiniMax-01 (e.g. head_dim = 128, n_rot = 64)

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    auto * inp_hybrid = build_inp_mem_hybrid();
    auto * inp_rs     = inp_hybrid->get_recr();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto inp = std::make_unique<llm_graph_input_la>(hparams);

    inp->inp_slopes = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head);
    ggml_set_input(inp->inp_slopes);
    cb(inp->inp_slopes, "slopes", -1);

    inp->inp_q_decay = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_head, n_seq_tokens, n_seqs);
    ggml_set_input(inp->inp_q_decay);
    cb(inp->inp_q_decay, "q_decay_exp", -1);

    inp->inp_k_decay = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_head, n_seq_tokens, n_seqs);
    ggml_set_input(inp->inp_k_decay);
    cb(inp->inp_k_decay, "k_decay_exp", -1);

    // [TAG_RESERVE_DIAG_DECAY]
    inp->inp_diag_decay = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_seq_tokens, n_seq_tokens, n_head, n_seqs);
    ggml_set_input(inp->inp_diag_decay);
    cb(inp->inp_diag_decay, "diag_decay_exp", -1);

    auto * la = static_cast<llm_graph_input_la *>(res->add_input(std::move(inp)));

    ggml_tensor * slopes = la->inp_slopes;
    const double layer_denom = double(std::max<int64_t>(1, n_layer - 1));

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < res->t_layer_inp.size()) {
            res->t_layer_inp[il] = inpL;
        }

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * residual = cur;

        if (!hparams.is_recurrent(il)) {
            // softmax attention layer
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);
            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_factors,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_hybrid->get_attn(),
                    model.layers[il].wo, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
        } else {
            // lightning attention layer
            const auto * mctx_cur = inp_rs->mctx;
            const auto   kv_head  = mctx_cur->get_head();

            if (hparams.n_embd_r() > 0) {
                ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
                ggml_tensor * conv_state_all  = build_rs(inp_rs, conv_states_all, hparams.n_embd_r(), n_seqs);
                ggml_build_forward_expand(gf, conv_state_all);
            }

            const float slope_scale = float(1.0 - 1.0 * il / layer_denom + 1e-5);
            ggml_tensor * slope_rate = ggml_scale(ctx0, slopes, slope_scale);
            cb(slope_rate, "slope_rate", il);

            cur = ggml_reshape_4d(ctx0, cur, cur->ne[0], n_seq_tokens, 1, n_seqs);

            ggml_tensor * QKVcur = build_lora_mm(model.layers[il].wqkv, cur);
            cb(QKVcur, "QKVcur", il);

            QKVcur = ggml_silu(ctx0, QKVcur);
            cb(QKVcur, "QKVcur_silu", il);

            QKVcur = ggml_reshape_4d(ctx0, QKVcur, n_embd_head * 3, n_head, n_seq_tokens, n_seqs);

            const size_t es = ggml_element_size(QKVcur);
            ggml_tensor * Qcur = ggml_view_4d(ctx0, QKVcur, n_embd_head, n_head, n_seq_tokens, n_seqs, QKVcur->nb[1], QKVcur->nb[2], QKVcur->nb[3], 0 * es * n_embd_head);
            ggml_tensor * Kcur = ggml_view_4d(ctx0, QKVcur, n_embd_head, n_head, n_seq_tokens, n_seqs, QKVcur->nb[1], QKVcur->nb[2], QKVcur->nb[3], 1 * es * n_embd_head);
            ggml_tensor * Vcur = ggml_view_4d(ctx0, QKVcur, n_embd_head, n_head, n_seq_tokens, n_seqs, QKVcur->nb[1], QKVcur->nb[2], QKVcur->nb[3], 2 * es * n_embd_head);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            ggml_tensor * la_states_all = mctx_cur->get_s_l(il);
            ggml_tensor * state = build_rs(inp_rs, la_states_all, hparams.n_embd_s(), n_seqs);

            ggml_tensor * kv_old = ggml_reshape_4d(ctx0, state, n_embd_head, n_embd_head, n_head, n_seqs);
            cb(kv_old, "kv_old", il);

            ggml_tensor * qkv    = nullptr;
            ggml_tensor * kv_new = nullptr;
            {
                ggml_tensor * q_decay = ggml_exp(ctx0, ggml_scale(ctx0, la->inp_q_decay, slope_scale));
                cb(q_decay, "q_decay", il);
                ggml_tensor * k_decay = ggml_exp(ctx0, ggml_scale(ctx0, la->inp_k_decay, slope_scale));
                cb(k_decay, "k_decay", il);
                ggml_tensor * diag_decay = ggml_exp(ctx0, ggml_scale(ctx0, la->inp_diag_decay, slope_scale));
                cb(diag_decay, "diag_decay", il);

                ggml_tensor * q_s = ggml_mul(ctx0, Qcur, q_decay);
                cb(q_s, "q_s", il);

                ggml_tensor * q_s_trans = ggml_permute(ctx0, q_s, 0, 2, 1, 3);
                cb(q_s_trans, "q_s_trans", il);

                ggml_tensor * qkv_none_diag = ggml_mul_mat(ctx0, kv_old, q_s_trans);
                cb(qkv_none_diag, "qkv_none_diag", il);

                ggml_tensor * q_trans = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
                cb(q_trans, "q_trans", il);

                ggml_tensor * k_trans = ggml_permute(ctx0, Kcur, 0, 2, 1, 3);
                cb(k_trans, "k_trans", il);

                ggml_tensor * qk = ggml_mul_mat(ctx0, k_trans, q_trans);
                cb(qk, "qk", il);

                qk = ggml_mul(ctx0, qk, diag_decay);
                cb(qk, "qk_s", il);

                ggml_tensor * v_trans = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 1, 2, 0, 3));
                cb(v_trans, "v_trans", il);

                ggml_tensor * qkv_diag = ggml_mul_mat(ctx0, v_trans, qk);
                cb(qkv_diag, "qkv_diag", il);

                qkv = ggml_add(ctx0, qkv_none_diag, qkv_diag);
                cb(qkv, "qkv", il);

                ggml_build_forward_expand(gf, qkv);

                ggml_tensor * slopes_neg = ggml_scale(ctx0, slope_rate, -float(n_seq_tokens));
                cb(slopes_neg, "slopes_neg", il);

                ggml_tensor * block_decay = ggml_exp(ctx0, slopes_neg);
                cb(block_decay, "block_decay", il);

                ggml_tensor * block_decay_3d = ggml_reshape_3d(ctx0, block_decay, 1, 1, n_head);
                cb(block_decay_3d, "block_decay_3d", il);

                ggml_tensor * kv_old_s = ggml_mul(ctx0, kv_old, block_decay_3d);
                cb(kv_old_s, "kv_old_s", il);

                ggml_tensor * k_after_decay = ggml_mul(ctx0, Kcur, k_decay);
                cb(k_after_decay, "k_after_decay", il);

                ggml_tensor * k_after_decay_trans = ggml_cont(ctx0, ggml_permute(ctx0, k_after_decay, 1, 2, 0, 3));
                cb(k_after_decay_trans, "k_after_decay_trans", il);

                ggml_tensor * kv_cur = ggml_mul_mat(ctx0, k_after_decay_trans, v_trans);
                cb(kv_cur, "kv_cur", il);

                kv_new = ggml_add(ctx0, kv_old_s, kv_cur);
                cb(kv_new, "kv_new", il);
            }

            // store new KV
            ggml_build_forward_expand(gf,
                    ggml_cpy(ctx0, kv_new,
                        ggml_view_2d(ctx0, la_states_all, hparams.n_embd_s(), n_seqs, la_states_all->nb[1],
                            kv_head * la_states_all->nb[1])));

            qkv = ggml_cont(ctx0, ggml_permute(ctx0, qkv, 0, 2, 1, 3));
            cb(qkv, "qkv_permuted", il);

            qkv = ggml_reshape_4d(ctx0, qkv, qkv->ne[0] * qkv->ne[1], qkv->ne[2], 1, qkv->ne[3]);

            ggml_tensor * qkv_norm = build_norm(qkv, model.layers[il].attn_norm_2, nullptr, LLM_NORM_RMS, il);
            cb(qkv_norm, "qkv_norm", il);

            ggml_tensor * g = build_lora_mm(model.layers[il].wqkv_gate, cur);
            cb(g, "g", il);

            g = ggml_sigmoid(ctx0, g);
            cb(g, "g_sigm", il);

            cur = ggml_mul(ctx0, g, qkv_norm);

            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_out", il);

            cur = ggml_reshape_2d(ctx0, cur, cur->ne[0], n_seq_tokens * n_seqs);
            cb(cur, "attn_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
            residual = ggml_get_rows(ctx0, residual, inp_out_ids);
        }

        residual = ggml_scale(ctx0, residual, hparams.f_residual_scale);
        cb(residual, "residual_scaled_attn", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, residual);
        cb(ffn_inp, "ffn_inp", il);

        // MoE branch
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        residual = cur;

        cur = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                model.layers[il].ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                il);
        cb(cur, "ffn_moe_out", il);

        residual = ggml_scale(ctx0, residual, hparams.f_residual_scale);
        cb(residual, "residual_scaled_ffn", il);

        cur = ggml_add(ctx0, cur, residual);
        cb(cur, "ffn_out", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
