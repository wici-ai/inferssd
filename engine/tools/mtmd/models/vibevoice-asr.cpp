#include "models.h"
#include "../clip-impl.h"

// VibeVoice-ASR audio tower: two causal ConvNeXt pyramids (acoustic and semantic) over the raw 24 kHz waveform
// each one is a VAE tokenizer encoder, its latents go through their own connector and the two are summed
// see modeling_vibevoice_acoustic_tokenizer.py and modeling_vibevoice_asr.py in transformers
//
// tensors are T-first [T, C] around the convs and C-first [C, T] in the blocks

// x: [T, IC], w: [K, IC, OC] -> [T / stride, OC]
ggml_tensor * clip_graph_vibevoice_asr::causal_conv(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride) const {
    const int kernel_left = w->ne[0] - stride;
    x = ggml_pad_ext(ctx0, x, kernel_left, 0, 0, 0, 0, 0, 0, 0);
    ggml_tensor * y = ggml_conv_1d(ctx0, w, x, stride, 0, 1);
    y = ggml_reshape_2d(ctx0, y, y->ne[0], y->ne[1]);
    return ggml_add(ctx0, y, ggml_reshape_2d(ctx0, b, 1, b->ne[0]));
}

// x: [T, 1] -> [C_latent, T / hop]
ggml_tensor * clip_graph_vibevoice_asr::encode(int e, ggml_tensor * x) const {
    const auto & enc     = model.cnx_enc[e];
    const int    n_stage = (int) hparams.audio_patch_sizes.size();

    ggml_tensor * cur = x;
    int bid = 0;
    for (int stage = 0; stage < n_stage; ++stage) {
        cur = causal_conv(cur, enc.conv_w[stage], enc.conv_b[stage], hparams.audio_patch_sizes[stage]);
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cb(cur, "stage_in", stage);

        const int64_t n_pos = cur->ne[1];
        for (int i = 0; i < hparams.audio_depths[stage]; ++i, ++bid) {
            const auto & layer = enc.blocks[bid];

            // causal depthwise conv mixer
            ggml_tensor * h = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, hparams.eps, bid);
            h = ggml_cont(ctx0, ggml_transpose(ctx0, h));
            h = ggml_pad_ext(ctx0, h, layer.conv_w->ne[0] - 1, 0, 0, 0, 0, 0, 0, 0);
            h = ggml_reshape_3d(ctx0, h, h->ne[0], h->ne[1], 1);
            h = ggml_ssm_conv(ctx0, h, layer.conv_w);
            h = ggml_reshape_2d(ctx0, h, h->ne[0], n_pos);
            h = ggml_add(ctx0, h, layer.conv_b);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, h, layer.ls_1_w));

            h = build_norm(cur, layer.ln_2_w, nullptr, NORM_TYPE_RMS, hparams.eps, bid);
            h = build_ffn(h,
                layer.ff_up_w, layer.ff_up_b,
                nullptr, nullptr,
                layer.ff_down_w, layer.ff_down_b,
                FFN_GELU_ERF, bid);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, h, layer.ls_2_w));
            cb(cur, "block_out", bid);
        }

        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
    }

    cur = causal_conv(cur, enc.conv_w[n_stage], enc.conv_b[n_stage], 1);
    return ggml_cont(ctx0, ggml_transpose(ctx0, cur));
}

ggml_cgraph * clip_graph_vibevoice_asr::build() {
    const int64_t hop      = hparams.audio_samples_per_token;
    const int64_t n_frames = img.nx / hop;
    const int64_t n_ctx    = img.audio_n_ctx / hop;
    GGML_ASSERT(img.nx % hop == 0 && img.audio_n_ctx % hop == 0 && n_ctx < n_frames);

    ggml_tensor * inp = build_inp_raw(1);
    inp = ggml_reshape_2d(ctx0, inp, img.nx, 1);

    // the leading context frames only warm up the causal convs
    auto drop_ctx = [&](ggml_tensor * t) {
        return ggml_view_2d(ctx0, t, t->ne[0], n_frames - n_ctx, t->nb[1], n_ctx * t->nb[1]);
    };

    // the reference adds VAE noise to the acoustic latents, skipped here to keep the output deterministic
    ggml_tensor * acoustic = drop_ctx(encode(0, inp));
    ggml_tensor * semantic = drop_ctx(encode(1, inp));
    cb(acoustic, "acoustic_latents", -1);
    cb(semantic, "semantic_latents", -1);

    acoustic = ggml_add(ctx0, build_mm(model.mm_0_w, acoustic), model.mm_0_b);
    acoustic = build_norm(acoustic, model.mm_norm_pre_w, nullptr, NORM_TYPE_RMS, 1e-6f, -1);
    acoustic = ggml_add(ctx0, build_mm(model.mm_1_w, acoustic), model.mm_1_b);

    semantic = ggml_add(ctx0, build_mm(model.mm_2_w, semantic), model.mm_2_b);
    semantic = build_norm(semantic, model.mm_norm_mid_w, nullptr, NORM_TYPE_RMS, 1e-6f, -1);
    semantic = ggml_add(ctx0, build_mm(model.mm_3_w, semantic), model.mm_3_b);

    ggml_tensor * cur = ggml_add(ctx0, acoustic, semantic);
    cb(cur, "projected", -1);

    ggml_build_forward_expand(gf, cur);
    return gf;
}

ggml_tensor * clip_graph_vibevoice_asr::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    auto * result = clip_graph::build_mm(w, x);
    if (w->type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32) {
        ggml_mul_mat_set_hint(result, GGML_HINT_KEEP_SRC1_F32);
    }
    return result;
}
