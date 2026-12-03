#include "../voxcpm2-graph.h"

#include <cmath>
#include <stdexcept>

// linspace(1, 0) with sway sampling (coef 1), see UnifiedCFM.forward()
std::vector<float> voxcpm2_graph::t_span(int n_steps) {
    std::vector<float> t(n_steps + 1);
    for (int i = 0; i <= n_steps; i++) {
        const double x = 1.0 - (double) i / n_steps;
        t[i] = (float) (x + std::cos(std::acos(-1.0) / 2 * x) - 1.0 + x);
    }
    return t;
}

// SinusoidalPosEmb with scale 1000: [sin, cos], the frequency step divides by half - 1
std::vector<float> voxcpm2_graph::time_embd(int n_steps, int n_embd) {
    const std::vector<float> t = t_span(n_steps);
    const int half = n_embd / 2;
    std::vector<float> out((size_t) n_embd * n_steps);
    for (int s = 0; s < n_steps; s++) {
        for (int j = 0; j < half; j++) {
            const double a = 1000.0 * t[s] * std::exp(-std::log(10000.0) * j / (half - 1));
            out[(size_t) s * n_embd + j]        = (float) std::sin(a);
            out[(size_t) s * n_embd + half + j] = (float) std::cos(a);
        }
    }
    return out;
}

ggml_tensor * voxcpm2_graph::inp_pos(const char * name, int n) const {
    ggml_tensor * pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
    ggml_set_name(pos, name);
    ggml_set_input(pos);
    return pos;
}

ggml_tensor * voxcpm2_graph::tfm(ggml_tensor * x, const std::vector<clip_layer> & layers, ggml_tensor * norm_w, ggml_tensor * pos) const {
    const int64_t n_tok     = x->ne[1];
    const int64_t n_seq     = x->ne[2];
    const int     n_head    = hparams.n_head;
    const int     n_head_kv = hparams.n_head_kv;
    const float   kq_scale  = 1.0f / sqrtf((float) head_dim);
    ggml_tensor * factors   = weights.rope_factors;

    for (size_t il = 0; il < layers.size(); il++) {
        const auto & layer = layers[il];
        ggml_tensor * cur = build_norm(x, layer.ln_1_w, nullptr, NORM_TYPE_RMS, hparams.eps, (int) il);

        ggml_tensor * q = ggml_reshape_4d(ctx0, build_mm(layer.q_w, cur), head_dim, n_head,    n_tok, n_seq);
        ggml_tensor * k = ggml_reshape_4d(ctx0, build_mm(layer.k_w, cur), head_dim, n_head_kv, n_tok, n_seq);
        ggml_tensor * v = ggml_reshape_4d(ctx0, build_mm(layer.v_w, cur), head_dim, n_head_kv, n_tok, n_seq);
        q = ggml_rope_ext(ctx0, q, pos, factors, head_dim, GGML_ROPE_TYPE_NEOX, rope_n_ctx_orig, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx0, k, pos, factors, head_dim, GGML_ROPE_TYPE_NEOX, rope_n_ctx_orig, rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        cur = build_attn(layer.o_w, nullptr, q, k, v, nullptr, kq_scale, (int) il);
        x = ggml_add(ctx0, x, ggml_reshape_3d(ctx0, cur, cur->ne[0], n_tok, n_seq));

        cur = build_norm(x, layer.ln_2_w, nullptr, NORM_TYPE_RMS, hparams.eps, (int) il);
        cur = build_ffn(cur, layer.ff_up_w, nullptr, layer.ff_gate_w, nullptr, layer.ff_down_w, nullptr, FFN_SILU, (int) il);
        x = ggml_add(ctx0, x, cur);
    }
    return build_norm(x, norm_w, nullptr, NORM_TYPE_RMS, hparams.eps, -1);
}

// each patch gets the special token in front, its output is the summary of the patch
ggml_tensor * voxcpm2_graph::loc_enc(ggml_tensor * latents, int n) const {
    const auto &  m      = weights;
    const int64_t n_embd = hparams.n_embd;

    ggml_tensor * x = ggml_add(ctx0, build_mm(m.enc_in.w, latents), m.enc_in.b);
    x = ggml_reshape_3d(ctx0, x, n_embd, n_patch, n);
    ggml_tensor * special = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, m.enc_special, n_embd, 1, 1),
                                        ggml_view_3d(ctx0, x, n_embd, 1, n, x->nb[1], x->nb[2], 0));
    x = ggml_concat(ctx0, special, x, 1); // [n_embd, 1 + n_patch, n]
    x = tfm(x, m.enc_layers, m.enc_norm, inp_pos("inp_pos_enc", 1 + n_patch));
    x = ggml_cont(ctx0, ggml_view_2d(ctx0, x, n_embd, n, x->nb[2], 0));
    cb(x, "loc_enc_out", -1);
    return ggml_add(ctx0, build_mm(m.enc_to_lm.w, x), m.enc_to_lm.b);
}

void voxcpm2_graph::build_res_inp() {
    const auto &  m      = weights;
    const int64_t n_text = m.fusion.b->ne[0];

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_text, n_rows);
    ggml_set_name(h, "inp_raw");
    ggml_set_input(h);
    ggml_tensor * x = nullptr;
    if (audio_row) {
        x = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_text, n_rows);
        ggml_set_name(x, "inp_feats");
        ggml_set_input(x);
        // FSQ: tanh, then round to the grid of 1/9
        ggml_tensor * q = ggml_tanh(ctx0, ggml_add(ctx0, build_mm(m.fsq_in.w, h), m.fsq_in.b));
        q = ggml_scale(ctx0, ggml_round(ctx0, ggml_scale(ctx0, q, fsq_scale)), 1.0f / fsq_scale);
        h = ggml_add(ctx0, build_mm(m.fsq_out.w, q), m.fsq_out.b);
    } else {
        x = ggml_scale(ctx0, h, 0.0f); // a text row has no input row
    }

    // logit(stop) - logit(continue), only the row of the next frame needs it
    if (n_rows == 1) {
        ggml_tensor * s = ggml_silu(ctx0, ggml_add(ctx0, build_mm(m.stop_proj.w, h), m.stop_proj.b));
        s = build_mm(m.stop_head, s);
        s = ggml_sub(ctx0, ggml_view_1d(ctx0, s, 1, ggml_element_size(s)), ggml_view_1d(ctx0, s, 1, 0));
        ggml_set_name(s, "out_eos_score");
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
    }

    // residual LM input rows, then the (FSQ'd) hidden states
    ggml_tensor * r = ggml_add(ctx0, build_mm(m.fusion.w, ggml_concat(ctx0, h, x, 0)), m.fusion.b);
    ggml_tensor * out = ggml_concat(ctx0, r, h, 1);
    ggml_set_name(out, "out_feats");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
}

// Euler solver from noise (t = 1) to the patch (t = 0), see UnifiedCFM.solve_euler()
void voxcpm2_graph::build_flow() {
    const auto &  m      = weights;
    const int64_t n_text = m.fusion.b->ne[0];
    const int64_t n_embd = hparams.n_embd;

    // FSQ'd hidden state, then the residual LM output
    ggml_tensor * inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_text, 2);
    ggml_set_name(inp, "inp_raw");
    ggml_set_input(inp);
    ggml_tensor * cond = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_latent, n_patch);
    ggml_set_name(cond, "inp_cond");
    ggml_set_input(cond);
    ggml_tensor * noise = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_latent, n_patch);
    ggml_set_name(noise, "inp_noise");
    ggml_set_input(noise);
    ggml_tensor * temb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_steps);
    ggml_set_name(temb, "inp_temb");
    ggml_set_input(temb);
    ggml_tensor * pos = inp_pos("inp_pos_dit", n_dit_tok);

    ggml_tensor * mu_lm  = ggml_add(ctx0, build_mm(m.lm_to_dit.w,  ggml_view_1d(ctx0, inp, n_text, 0)),          m.lm_to_dit.b);
    ggml_tensor * mu_res = ggml_add(ctx0, build_mm(m.res_to_dit.w, ggml_view_1d(ctx0, inp, n_text, inp->nb[1])), m.res_to_dit.b);
    ggml_tensor * mu   = ggml_concat(ctx0, ggml_reshape_2d(ctx0, mu_lm, n_embd, 1), ggml_reshape_2d(ctx0, mu_res, n_embd, 1), 1);
    ggml_tensor * mu_0 = ggml_scale(ctx0, mu, 0.0f); // the unconditional branch has mu = 0

    temb = ggml_silu(ctx0, ggml_add(ctx0, build_mm(m.time0.w, temb), m.time0.b));
    temb = ggml_add(ctx0, build_mm(m.time1.w, temb), m.time1.b);
    ggml_tensor * cond_tok = ggml_add(ctx0, build_mm(m.dit_cond.w, cond), m.dit_cond.b);

    const std::vector<float> t = t_span(n_steps);
    // CFG-Zero*: the first steps keep x as is
    const int n_zero = std::max(1, (int) ((n_steps + 1) * 0.04));

    ggml_tensor * x = noise;
    for (int s = n_zero; s < n_steps; s++) {
        ggml_tensor * t_tok = ggml_view_2d(ctx0, temb, n_embd, 1, temb->nb[1], (size_t) s * temb->nb[1]);
        ggml_tensor * x_tok = ggml_add(ctx0, build_mm(m.dit_in.w, x), m.dit_in.b);
        ggml_tensor * tail  = ggml_concat(ctx0, ggml_concat(ctx0, t_tok, cond_tok, 1), x_tok, 1);
        ggml_tensor * h = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, ggml_concat(ctx0, mu,   tail, 1), n_embd, n_dit_tok, 1),
            ggml_reshape_3d(ctx0, ggml_concat(ctx0, mu_0, tail, 1), n_embd, n_dit_tok, 1), 2);
        h = tfm(h, m.dit_layers, m.dit_norm, pos);
        h = ggml_cont(ctx0, ggml_view_3d(ctx0, h, n_embd, n_patch, 2, h->nb[1], h->nb[2], (size_t) (n_dit_tok - n_patch) * h->nb[1]));
        h = ggml_add(ctx0, build_mm(m.dit_out.w, h), m.dit_out.b); // [n_latent, n_patch, 2]

        // guided velocity, the unconditional one is scaled by its projection on the conditional one
        ggml_tensor * v_c = ggml_view_2d(ctx0, h, n_latent, n_patch, h->nb[1], 0);
        ggml_tensor * v_u = ggml_view_2d(ctx0, h, n_latent, n_patch, h->nb[1], h->nb[2]);
        ggml_tensor * st  = ggml_div(ctx0, ggml_sum(ctx0, ggml_mul(ctx0, v_c, v_u)),
                                           ggml_scale_bias(ctx0, ggml_sum(ctx0, ggml_sqr(ctx0, v_u)), 1.0f, 1e-8f));
        ggml_tensor * v_s = ggml_mul(ctx0, v_u, st);
        ggml_tensor * v   = ggml_add(ctx0, v_s, ggml_scale(ctx0, ggml_sub(ctx0, v_c, v_s), cfg_scale));
        x = ggml_add(ctx0, x, ggml_scale(ctx0, v, t[s + 1] - t[s]));
    }
    GGML_ASSERT(x != noise && "voxcpm2: not enough flow steps");
    ggml_set_name(x, "out_feats");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    // next backbone input row, the last node
    ggml_tensor * row = loc_enc(x, 1);
    ggml_set_name(row, "out_embedding");
    ggml_set_output(row);
    ggml_build_forward_expand(gf, row);
}

void voxcpm2_graph::build_latent_in() {
    ggml_tensor * inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_latent, n_patch * n_rows);
    ggml_set_name(inp, "inp_feats");
    ggml_set_input(inp);
    ggml_tensor * out = loc_enc(inp, n_rows);
    ggml_set_name(out, "out_feats");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
}

std::vector<qwen3tts_state_slot> voxcpm2_graph::state_slots(const voxcpm2_weights & m) {
    std::vector<qwen3tts_state_slot> slots;
    slots.push_back({"in_dw", m.dec_in_dw.w->ne[0] - 1, m.dec_in_dw.w->ne[2]});
    for (size_t ib = 0; ib < m.dec.size(); ib++) {
        const auto & blk = m.dec[ib];
        const std::string name = "up" + std::to_string(ib);
        slots.push_back({name, blk.conv_w->ne[0] / 2, blk.conv_w->ne[1]});
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru = blk.res[ir];
            slots.push_back({name + "_res" + std::to_string(ir),
                             (ru.conv1_w->ne[0] - 1) * voxcpm2_graph::res_dilations[ir], ru.conv1_w->ne[2]});
        }
    }
    slots.push_back({"out", m.dec_out.w->ne[0] - 1, m.dec_out.w->ne[1]});
    return slots;
}

// causal AudioVAE decoder, the conv states carry the left context between calls
void voxcpm2_graph::build_dec() {
    const auto & m = weights;

    ggml_tensor * inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_latent, n_patch * n_rows);
    ggml_set_name(inp, "inp_feats");
    ggml_set_input(inp);

    for (const auto & slot : state_slots(weights)) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, slot.ne0, slot.ne1);
        ggml_set_name(t, ("state_in_" + slot.name).c_str());
        ggml_set_input(t);
        state_in[slot.name] = t;
    }

    ggml_tensor * x = ggml_cont(ctx0, ggml_transpose(ctx0, inp)); // [T, n_latent]
    x = causal_conv1d_dw(x, m.dec_in_dw.w, m.dec_in_dw.b, "in_dw");
    x = causal_conv1d(x, m.dec_in.w, m.dec_in.b, 1, "");
    for (size_t ib = 0; ib < m.dec.size(); ib++) {
        const auto & blk  = m.dec[ib];
        const std::string name = "up" + std::to_string(ib);
        const int64_t n_ch = m.dec_sr_scale[ib]->ne[0];

        // sample-rate conditioning, the row of the output rate is picked at conversion
        x = ggml_add(ctx0, ggml_mul(ctx0, x, ggml_reshape_2d(ctx0, m.dec_sr_scale[ib], 1, n_ch)),
                           ggml_reshape_2d(ctx0, m.dec_sr_bias[ib], 1, n_ch));
        x = snake(x, blk.snake_alpha, blk.snake_beta);
        x = causal_conv_transpose1d(x, blk.conv_w, blk.conv_b, (int) (blk.conv_w->ne[0] / 2), name);
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru = blk.res[ir];
            ggml_tensor * h = snake(x, ru.act1_alpha, ru.act1_beta);
            h = causal_conv1d_dw(h, ru.conv1_w, ru.conv1_b, name + "_res" + std::to_string(ir), res_dilations[ir]);
            h = snake(h, ru.act2_alpha, ru.act2_beta);
            h = causal_conv1d(h, ru.conv2_w, ru.conv2_b, 1, "");
            x = ggml_add(ctx0, x, h);
        }
        cb(x, "vae_block", (int) ib);
    }
    x = snake(x, m.dec_post_alpha, m.dec_post_beta);
    x = causal_conv1d(x, m.dec_out.w, m.dec_out.b, 1, "out");
    x = ggml_tanh(ctx0, ggml_reshape_1d(ctx0, x, x->ne[0]));
    ggml_set_name(x, "out_audio");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    for (auto & slot : state_out) {
        ggml_set_name(slot.second, ("state_out_" + slot.first).c_str());
        ggml_set_output(slot.second);
        ggml_build_forward_expand(gf, slot.second);
    }
}

ggml_cgraph * voxcpm2_graph::build() {
    switch (process) {
        case stage::residual_input:   build_res_inp();   break;
        case stage::flow:  build_flow();      break;
        case stage::latent_in: build_latent_in(); break;
        case stage::waveform:   build_dec();       break;
        case stage::speaker:        build_speaker(); break;
    }
    return gf;
}

ggml_tensor * voxcpm2_graph::conv(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int dilation, int pad, bool depthwise) const {
    if (pad > 0) {
        x = ggml_pad_ext(ctx0, x, pad, 0, 0, 0, 0, 0, 0, 0);
    }
    // im2col in F32: the reference AudioVAE runs in FP32
    ggml_tensor * y = nullptr;
    if (depthwise) {
        ggml_tensor * col = ggml_im2col(ctx0, w, ggml_reshape_4d(ctx0, x, x->ne[0], 1, x->ne[1], 1), stride, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32);
        y = ggml_mul_mat(ctx0, col, w); // [T, 1, C]
        y = ggml_reshape_2d(ctx0, y, y->ne[0], y->ne[2]);
    } else {
        ggml_tensor * col = ggml_im2col(ctx0, w, x, stride, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32); // [IC * K, T]
        y = ggml_mul_mat(ctx0,
                ggml_reshape_2d(ctx0, col, col->ne[0], col->ne[1] * col->ne[2]),
                ggml_reshape_2d(ctx0, w, w->ne[0] * w->ne[1], w->ne[2])); // [T, OC]
    }
    if (b) {
        y = ggml_add(ctx0, y, ggml_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    return y;
}

// causal AudioVAE encoder: waveform -> mu of the latents, 4 latents per output row
void voxcpm2_graph::build_speaker() {
    const auto & m = weights;

    ggml_tensor * x = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, enc_hop * n_patch * n_rows, 1);
    ggml_set_name(x, "inp_pcm");
    ggml_set_input(x);

    x = conv(x, m.enc_conv_in.w, m.enc_conv_in.b, 1, 1, (int) m.enc_conv_in.w->ne[0] - 1, false);
    for (size_t ib = 0; ib < m.enc.size(); ib++) {
        const auto & blk = m.enc[ib];
        for (size_t ir = 0; ir < blk.res.size(); ir++) {
            const auto & ru  = blk.res[ir];
            const int    dil = res_dilations[ir];
            ggml_tensor * h = snake(x, ru.act1_alpha, ru.act1_beta);
            h = conv(h, ru.conv1_w, ru.conv1_b, 1, dil, (int) (ru.conv1_w->ne[0] - 1) * dil, true);
            h = snake(h, ru.act2_alpha, ru.act2_beta);
            h = conv(h, ru.conv2_w, ru.conv2_b, 1, 1, 0, false);
            x = ggml_add(ctx0, x, h);
        }
        x = snake(x, blk.snake_alpha, blk.snake_beta);
        // kernel 2 * stride, the causal padding is one stride
        const int stride = (int) (blk.conv_w->ne[0] / 2);
        x = conv(x, blk.conv_w, blk.conv_b, stride, 1, stride, false);
        cb(x, "vae_enc_block", (int) ib);
    }
    x = conv(x, m.enc_mu.w, m.enc_mu.b, 1, 1, (int) m.enc_mu.w->ne[0] - 1, false); // [T / hop, n_latent]

    x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
    x = ggml_reshape_2d(ctx0, x, n_latent * n_patch, x->ne[1] / n_patch);
    ggml_set_name(x, "out_feats");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
}

voxcpm2_weights::voxcpm2_weights(clip_ctx * ctx, int layers, bool speaker) {
    const auto get = [ctx](const std::string & name) {
        auto * tensor = clip_audio_generator_tensor(ctx, name.c_str());
        if (!tensor) {
            throw std::runtime_error("missing VoxCPM2 projector tensor " + name);
        }
        return tensor;
    };
    const auto weight = [&](const std::string & name) {
        return linear{get(name + ".weight"), get(name + ".bias")};
    };
    const auto tower = [&](const std::string & prefix, std::vector<clip_layer> & dst) {
        dst.resize(layers);
        for (int il = 0; il < layers; ++il) {
            const std::string stem = prefix + ".blk." + std::to_string(il);
            auto & layer = dst[il];
            layer.ln_1_w = get(stem + ".ln1.weight");
            layer.ln_2_w = get(stem + ".ln2.weight");
            layer.q_w = get(stem + ".attn_q.weight");
            layer.k_w = get(stem + ".attn_k.weight");
            layer.v_w = get(stem + ".attn_v.weight");
            layer.o_w = get(stem + ".attn_out.weight");
            layer.ff_up_w = get(stem + ".ffn_up.weight");
            layer.ff_gate_w = get(stem + ".ffn_gate.weight");
            layer.ff_down_w = get(stem + ".ffn_down.weight");
        }
    };
    const auto vae_block = [&](const std::string & stem, const std::string & conv) {
        qwen3tts_codec_weights::dac_block block;
        block.snake_alpha = get(stem + ".snake.alpha");
        block.snake_beta = get(stem + ".snake.beta");
        auto projection = weight(stem + conv);
        block.conv_w = projection.w;
        block.conv_b = projection.b;
        for (int ir = 0; ir < 3; ++ir) {
            const std::string res = stem + ".res." + std::to_string(ir);
            auto one = weight(res + ".conv1");
            auto two = weight(res + ".conv2");
            block.res.push_back({get(res + ".snake1.alpha"), get(res + ".snake1.beta"), one.w, one.b,
                                 get(res + ".snake2.alpha"), get(res + ".snake2.beta"), two.w, two.b});
        }
        return block;
    };

    tower("a.gen.enc", enc_layers);
    tower("a.gen.code", dit_layers);
    rope_factors = get("a.gen.rope_factors");
    enc_special = get("a.gen.enc.special_token");
    enc_in = weight("a.gen.enc.in_proj");
    enc_norm = get("a.gen.enc.post_ln.weight");
    dit_norm = get("a.gen.code.post_ln.weight");
    enc_to_lm = weight("a.gen.enc_to_lm");
    dit_in = weight("a.gen.dit.in_proj");
    dit_cond = weight("a.gen.dit.cond_proj");
    dit_out = weight("a.gen.dit.out_proj");
    time0 = weight("a.gen.dit.time_mlp.0");
    time1 = weight("a.gen.dit.time_mlp.1");
    lm_to_dit = weight("a.gen.lm_to_dit");
    res_to_dit = weight("a.gen.res_to_dit");
    fsq_in = weight("a.gen.fsq.in");
    fsq_out = weight("a.gen.fsq.out");
    fusion = weight("a.gen.fusion");
    stop_proj = weight("a.gen.stop_proj");
    stop_head = get("a.gen.stop_head.weight");

    dec_in_dw = weight("a.gen.vae.conv_in_dw");
    dec_in = weight("a.gen.vae.conv_in");
    dec_post_alpha = get("a.gen.vae.post_snake.alpha");
    dec_post_beta = get("a.gen.vae.post_snake.beta");
    dec_out = weight("a.gen.vae.conv_out");
    int64_t ratio = 1;
    for (int stride : {8, 6, 5, 2, 2, 2}) {
        const std::string stem = "a.gen.vae.blk." + std::to_string(dec.size());
        auto block = vae_block(stem, ".up");
        if (block.conv_w->ne[0] != 2 * stride) {
            throw std::runtime_error("invalid VoxCPM2 AudioVAE decoder stride");
        }
        dec_sr_scale.push_back(get(stem + ".sr_scale"));
        dec_sr_bias.push_back(get(stem + ".sr_bias"));
        dec.push_back(std::move(block));
        ratio *= stride;
    }
    if (rope_factors->ne[0] != voxcpm2_graph::head_dim / 2 || dit_in.w->ne[0] != voxcpm2_graph::n_latent ||
            dec_in_dw.w->ne[2] != voxcpm2_graph::n_latent || ratio != voxcpm2_graph::dec_ratio || dec_out.w->ne[2] != 1) {
        throw std::runtime_error("invalid VoxCPM2 generator dimensions");
    }
    if (!speaker) {
        return;
    }
    enc_conv_in = weight("a.vae.enc.conv_in");
    enc_mu = weight("a.vae.enc.fc_mu");
    int64_t hop = 1;
    for (int stride : {2, 5, 8, 8}) {
        const std::string stem = "a.vae.enc.blk." + std::to_string(enc.size());
        auto block = vae_block(stem, ".down");
        if (block.conv_w->ne[0] != 2 * stride) {
            throw std::runtime_error("invalid VoxCPM2 AudioVAE encoder stride");
        }
        enc.push_back(std::move(block));
        hop *= stride;
    }
    if (hop != voxcpm2_graph::enc_hop || enc_mu.w->ne[2] != voxcpm2_graph::n_latent) {
        throw std::runtime_error("invalid VoxCPM2 AudioVAE reference dimensions");
    }
}
