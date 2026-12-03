#pragma once

#include "mtmd-audio-causal-graph.h"
#include "qwen3tts-graph.h"

struct voxcpm2_weights {
    struct linear {
        ggml_tensor * w = nullptr;
        ggml_tensor * b = nullptr;
    };

    std::vector<clip_layer> enc_layers;
    std::vector<clip_layer> dit_layers;
    ggml_tensor * rope_factors = nullptr;
    ggml_tensor * enc_special = nullptr;
    ggml_tensor * enc_norm = nullptr;
    ggml_tensor * dit_norm = nullptr;
    linear enc_in, enc_to_lm, dit_in, dit_cond, dit_out, time0, time1, lm_to_dit, res_to_dit;
    linear fsq_in, fsq_out, fusion, stop_proj;
    ggml_tensor * stop_head = nullptr;
    linear dec_in_dw, dec_in, dec_out;
    std::vector<qwen3tts_codec_weights::dac_block> dec;
    std::vector<ggml_tensor *> dec_sr_scale, dec_sr_bias;
    ggml_tensor * dec_post_alpha = nullptr;
    ggml_tensor * dec_post_beta = nullptr;
    linear enc_conv_in, enc_mu;
    std::vector<qwen3tts_codec_weights::dac_block> enc;

    explicit voxcpm2_weights(clip_ctx * ctx, int layers, bool speaker);
};

struct voxcpm2_graph : mtmd_audio_causal_graph {
    static constexpr int n_latent = 64;
    static constexpr int n_patch = 4;
    static constexpr int n_dit_tok = 3 + 2 * n_patch;
    static constexpr int head_dim = 128;
    static constexpr float rope_theta = 10000.0f;
    static constexpr int rope_n_ctx_orig = 32768;
    static constexpr float fsq_scale = 9.0f;
    static constexpr int n_steps_default = 10;
    static constexpr int n_steps_max = 32;
    static constexpr float cfg_default = 2.0f;
    static constexpr int dec_ratio = 1920;
    static constexpr int enc_hop = 640;
    static constexpr int res_dilations[3] = {1, 3, 9};

    enum class stage { residual_input, flow, latent_in, waveform, speaker };
    voxcpm2_graph(clip_ctx * ctx, const clip_image_f32 & shape, const voxcpm2_weights & weights,
            stage process, int n_rows, bool audio_row = false, int n_steps = n_steps_default, float cfg_scale = cfg_default)
        : mtmd_audio_causal_graph(ctx, shape), weights(weights), process(process), n_rows(n_rows),
          audio_row(audio_row), n_steps(n_steps), cfg_scale(cfg_scale) {}

    ggml_cgraph * build() override;
    static std::vector<float> time_embd(int n_steps, int n_embd);
    static std::vector<qwen3tts_state_slot> state_slots(const voxcpm2_weights & weights);

private:
    const voxcpm2_weights & weights;
    const stage process;
    const int n_rows;
    const bool audio_row;
    const int n_steps;
    const float cfg_scale;

    static std::vector<float> t_span(int n_steps);
    ggml_tensor * inp_pos(const char * name, int n) const;
    ggml_tensor * tfm(ggml_tensor * x, const std::vector<clip_layer> & layers, ggml_tensor * norm_w, ggml_tensor * pos) const;
    ggml_tensor * loc_enc(ggml_tensor * latents, int n) const;
    ggml_tensor * conv(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int dilation, int pad, bool depthwise) const;
    void build_res_inp();
    void build_flow();
    void build_latent_in();
    void build_dec();
    void build_speaker();
};
