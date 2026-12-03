#include "../moshi-graph.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Moshi family (e.g. Hibiki), see conversion/moshi.py
//
// encoder (audio stream): streaming mimi encoder -> RVQ -> backbone embeddings of the input codes
// GEN_CODE: depformer, the codes of one frame from the backbone hidden state and the text token, then their embedding
// GEN_WAV : RVQ decode -> streaming mimi decoder

// 2D slice i of a tensor stacked on dim 2
static ggml_tensor * moshi_slice(ggml_context * ctx0, ggml_tensor * w, int64_t i) {
    return ggml_view_2d(ctx0, w, w->ne[0], w->ne[1], w->nb[1], (size_t) i * w->nb[2]);
}

std::vector<pockettts_state_slot> moshi_graph::encoder_slots(const pockettts_codec & codec) {
    std::vector<pockettts_state_slot> slots;
    const auto & seanet = codec.seanet;

    slots.push_back({"pos", 1, 1});

    const int64_t n_embd_a = codec.layers[0].q_w->ne[1];
    const int64_t prefix   = pockettts_codec_context - 1;
    for (size_t il = 0; il < codec.layers.size(); il++) {
        slots.push_back({"tfm_k_" + std::to_string(il), n_embd_a, prefix});
        slots.push_back({"tfm_v_" + std::to_string(il), n_embd_a, prefix});
    }

    // left context of the causal convs, [kernel - stride, in channels]
    slots.push_back({"enc_in", seanet.conv_in_w->ne[0] - 1, seanet.conv_in_w->ne[1]});
    for (int i = 0; i < (int) strides.size(); i++) {
        const auto & stage = seanet.stages[i];
        slots.push_back({"enc_res_" + std::to_string(i), stage.res_conv1_w->ne[0] - 1, stage.res_conv1_w->ne[1]});
        slots.push_back({"enc_down_" + std::to_string(i), stage.scale_conv_w->ne[0] - strides[i], stage.scale_conv_w->ne[1]});
    }
    slots.push_back({"enc_out", seanet.conv_out_w->ne[0] - 1, seanet.conv_out_w->ne[1]});
    slots.push_back({"down", codec.resample->ne[0] - resample_stride, codec.resample->ne[1]});

    return slots;
}

// waveform of whole frames -> [n_embd, n_q, n_frames + 1]: the embedding of each input code, then of the initial codes
ggml_cgraph * moshi_graph::build_encoder() {
    // the waveform comes in as a single-row "mel", [n_samples, 1]
    ggml_tensor * inp_raw = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, frames * frame_samples, 1);
    ggml_set_name(inp_raw, "inp_pcm");
    ggml_set_input(inp_raw);
    ggml_tensor * cur = ggml_reshape_2d(ctx0, inp_raw, inp_raw->ne[0], inp_raw->ne[1]);
    GGML_ASSERT(cur->ne[0] % frame_samples == 0);

    // the graph always streams, a zero state encodes a clip from its start
    state_inputs(encoder_slots(weights.encoder));
    ggml_tensor * pos_in = state_in.at("pos");

    cur = seanet_encode(cur, weights.encoder.seanet, strides.data(), strides.size());
    cb(cur, "mimi_enc", -1);

    cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
    cur = transformer(cur, weights.encoder, 8, 1e-5f);
    cb(cur, "mimi_enc_tfm", -1);

    // the downsample conv repeats the first frame on its left at the stream start, the state is zero then
    cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
    {
        const int64_t n_left = state_in.at("down")->ne[0];
        ggml_tensor * first    = ggml_repeat_4d(ctx0, ggml_view_2d(ctx0, cur, 1, cur->ne[1], cur->nb[1], 0), n_left, cur->ne[1], 1, 1);
        ggml_tensor * is_first = ggml_step(ctx0, ggml_scale_bias(ctx0, pos_in, -1.0f, 0.5f));
        state_in["down"] = ggml_add(ctx0, state_in.at("down"), ggml_mul(ctx0, first, is_first));
    }
    cur = conv1d(cur, weights.encoder.resample, nullptr, resample_stride, 1, false, "down");
    cb(cur, "mimi_downsample", -1);

    state_outputs(gf);

    // split RVQ: the semantic codebook, then the residual acoustic ones, all from the same latent
    cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur)); // [512, n_frames]
    const auto & quant = weights.input;
    const int64_t n_frames = cur->ne[1];
    const int64_t n_q      = weights.input_embeddings->ne[2];
    const int64_t n_embd   = weights.input_embeddings->ne[0];

    std::vector<ggml_tensor *> codes;
    codes.push_back(nearest_audio_code(build_mm(quant.first_projection, cur), quant.first_book));
    auto * residual = build_mm(quant.rest_projection, cur);
    for (int64_t k = 0; k < n_q - 1; ++k) {
        auto * book = moshi_slice(ctx0, quant.rest_book, k);
        auto * code = nearest_audio_code(residual, book);
        codes.push_back(code);
        if (k + 2 < n_q) {
            residual = ggml_sub(ctx0, residual, ggml_get_rows(ctx0, book, code));
        }
    }
    GGML_ASSERT((int64_t) codes.size() == n_q);

    // [n_embd, n_frames, n_q] -> [n_embd, n_q, n_frames]
    ggml_tensor * embd = nullptr;
    for (int64_t k = 0; k < n_q; k++) {
        cb(codes[k], "in_code", (int) k);
        ggml_tensor * e = ggml_get_rows(ctx0, moshi_slice(ctx0, weights.input_embeddings, k), codes[k]);
        e = ggml_reshape_3d(ctx0, e, n_embd, n_frames, 1);
        embd = embd ? ggml_concat(ctx0, embd, e, 2) : e;
    }
    embd = ggml_cont(ctx0, ggml_permute(ctx0, embd, 0, 2, 1, 3));

    // the initial code is the last entry of every table
    const float   code_initial = (float) (weights.input_embeddings->ne[1] - 1);
    ggml_tensor * idx_initial  = ggml_cast(ctx0, ggml_arange(ctx0, code_initial, code_initial + 1.0f, 1.0f), GGML_TYPE_I32);
    ggml_tensor * init = nullptr;
    for (int64_t k = 0; k < n_q; k++) {
        ggml_tensor * e = ggml_get_rows(ctx0, moshi_slice(ctx0, weights.input_embeddings, k), idx_initial);
        init = init ? ggml_concat(ctx0, init, e, 1) : e;
    }
    embd = ggml_concat(ctx0, embd, ggml_reshape_3d(ctx0, init, n_embd, n_q, 1), 2);

    embd = ggml_reshape_2d(ctx0, embd, n_embd, n_q * (n_frames + 1));
    ggml_set_name(embd, "moshi_in_embd");
    ggml_set_output(embd);
    ggml_build_forward_expand(gf, embd);

    return gf;
}

// one depformer step: input row x [n_dep, 1], the K/V of the steps so far grow by one row per layer
ggml_tensor * moshi_graph::dep_step(ggml_tensor * x, int64_t iw, std::vector<ggml_tensor *> & k_all, std::vector<ggml_tensor *> & v_all) {
    const int64_t n_dep  = x->ne[0];
    const int64_t d_head = n_dep / n_head;

    for (size_t il = 0; il < weights.depformer.size(); il++) {
        const auto & layer = weights.depformer[il];
        ggml_tensor * inp = x;

        ggml_tensor * cur = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), layer.ln_1_w);
        ggml_tensor * q = ggml_mul_mat(ctx0, moshi_slice(ctx0, layer.q_w, iw), cur);
        ggml_tensor * k = ggml_mul_mat(ctx0, moshi_slice(ctx0, layer.k_w, iw), cur);
        ggml_tensor * v = ggml_mul_mat(ctx0, moshi_slice(ctx0, layer.v_w, iw), cur);

        // no positional embedding, causal over the steps of this frame
        k_all[il] = k_all[il] ? ggml_concat(ctx0, k_all[il], k, 1) : k;
        v_all[il] = v_all[il] ? ggml_concat(ctx0, v_all[il], v, 1) : v;
        const int64_t n_kv = k_all[il]->ne[1];

        cur = build_attn(nullptr, nullptr,
                         ggml_reshape_4d(ctx0, q,         d_head, n_head, 1,    1),
                         ggml_reshape_4d(ctx0, k_all[il], d_head, n_head, n_kv, 1),
                         ggml_reshape_4d(ctx0, v_all[il], d_head, n_head, n_kv, 1),
                         nullptr, 1.0f / sqrtf((float) d_head), (int) il);
        x = ggml_add(ctx0, inp, ggml_mul_mat(ctx0, moshi_slice(ctx0, layer.o_w, iw), cur));

        cur = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), layer.ln_2_w);
        cur = ggml_swiglu_split(ctx0, ggml_mul_mat(ctx0, moshi_slice(ctx0, layer.ff_gate_w, iw), cur),
                                      ggml_mul_mat(ctx0, moshi_slice(ctx0, layer.ff_up_w,   iw), cur));
        x = ggml_add(ctx0, x, ggml_mul_mat(ctx0, moshi_slice(ctx0, layer.ff_down_w, iw), cur));
    }
    return x;
}

// backbone input of the next frame: sum of the embeddings of the generated codes
ggml_tensor * moshi_graph::feedback(const std::vector<ggml_tensor *> & codes) {
    ggml_tensor * fb = nullptr;
    for (size_t k = 0; k < codes.size(); k++) {
        ggml_tensor * e = ggml_get_rows(ctx0, moshi_slice(ctx0, weights.feedback_embeddings, (int64_t) k), codes[k]);
        fb = fb ? ggml_add(ctx0, fb, e) : e;
    }
    return fb;
}

ggml_cgraph * moshi_graph::build() {
    if (part == encode) {
        return build_encoder();
    }
    const int64_t n_q = weights.code_head->ne[2];

    if (part == waveform) {
        // codebook-major: row k holds codebook k of every frame
        ggml_tensor * inp_codes = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, frames, n_q);
        ggml_set_name(inp_codes, "inp_codes");
        ggml_set_input(inp_codes);

        auto codes_of = [&](int64_t k) {
            return ggml_view_1d(ctx0, inp_codes, frames, (size_t) k * inp_codes->nb[1]);
        };

        // RVQ decode: output_proj(sum of the codebook entries) of the semantic and acoustic parts
        const auto & quant = weights.output;
        ggml_tensor * rest = nullptr;
        for (int64_t k = 1; k < n_q; k++) {
            ggml_tensor * e = ggml_get_rows(ctx0, moshi_slice(ctx0, quant.rest_book, k - 1), codes_of(k));
            rest = rest ? ggml_add(ctx0, rest, e) : e;
        }
        ggml_tensor * cur = build_mm(quant.first_projection, ggml_get_rows(ctx0, quant.first_book, codes_of(0)));
        cur = ggml_add(ctx0, cur, build_mm(quant.rest_projection, rest));
        cb(cur, "rvq_decode", -1);

        state_inputs(state_slots(weights.decoder, resample_stride, strides.data(), strides.size()));
        cur = mimi_decode(cur, weights.decoder, 8, 1e-5f, resample_stride, strides.data(), strides.size());

        state_outputs(gf);

        cur = ggml_reshape_1d(ctx0, cur, cur->ne[0]);
        ggml_set_name(cur, "out_audio");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        return gf;
    }

    // GEN_CODE with all codes known: only their embedding
    if (part == embed_codes) {
        ggml_tensor * inp_codes = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_q);
        ggml_set_name(inp_codes, "inp_codes");
        ggml_set_input(inp_codes);

        std::vector<ggml_tensor *> codes;
        for (int64_t k = 0; k < n_q; k++) {
            codes.push_back(ggml_view_1d(ctx0, inp_codes, 1, (size_t) k * sizeof(int32_t)));
        }
        ggml_tensor * fb = feedback(codes);
        ggml_set_name(fb, "gen_audio_out");
        ggml_set_output(fb);
        ggml_build_forward_expand(gf, fb);
        return gf;
    }

    // the backbone hidden state arrives as the single batch entry
    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_mmproj_embd, 1);
    ggml_set_name(h, "inp_hidden");
    ggml_set_input(h);

    ggml_tensor * inp_code0 = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1); // the sampled text token
    ggml_set_name(inp_code0, "inp_code0");
    ggml_set_input(inp_code0);

    ggml_tensor * inp_rand = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_q);
    ggml_set_name(inp_rand, "inp_rand");
    ggml_set_input(inp_rand);


    // steps past the last weight set reuse it
    const int64_t n_w = weights.hidden_projection->ne[2];

    std::vector<ggml_tensor *> k_all(weights.depformer.size(), nullptr);
    std::vector<ggml_tensor *> v_all(weights.depformer.size(), nullptr);
    std::vector<ggml_tensor *> codes;
    ggml_tensor * out_codes = nullptr;

    for (int64_t k = 0; k < n_q; k++) {
        const int64_t iw = std::min(k, n_w - 1);

        // the previous token: the text token, then the codes of this frame
        ggml_tensor * prev = k == 0 ? ggml_get_rows(ctx0, weights.text_embeddings, inp_code0)
                                    : ggml_get_rows(ctx0, moshi_slice(ctx0, weights.code_embeddings, k - 1), codes.back());
        ggml_tensor * x = ggml_add(ctx0, ggml_mul_mat(ctx0, moshi_slice(ctx0, weights.hidden_projection, iw), h), prev);

        x = dep_step(x, iw, k_all, v_all);

        ggml_tensor * logits = ggml_mul_mat(ctx0, moshi_slice(ctx0, weights.code_head, k), x);
        cb(logits, "dep_logits", (int) k);

        ggml_tensor * code;
        if (temp <= 0.0f) {
            code = ggml_argmax(ctx0, logits);
        } else {
            if (temp != 1.0f) {
                logits = ggml_scale(ctx0, logits, 1.0f / temp);
            }
            code = sample_audio_code(logits, ggml_view_1d(ctx0, inp_rand, 1, (size_t) k * sizeof(float)), top_k, 1.0f);
        }
        codes.push_back(code);
        out_codes = out_codes ? ggml_concat(ctx0, out_codes, code, 0) : code;
    }

    out_codes = ggml_cast(ctx0, out_codes, GGML_TYPE_F32);
    ggml_set_name(out_codes, "out_codes");
    ggml_set_output(out_codes);
    ggml_build_forward_expand(gf, out_codes);

    ggml_tensor * fb = feedback(codes);
    ggml_set_name(fb, "gen_audio_out");
    ggml_set_output(fb);
    ggml_build_forward_expand(gf, fb);

    return gf;
}
