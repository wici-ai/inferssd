#pragma once

#include "clip-graph.h"
#include "llama.h"

#include <map>

struct qwen3tts_codec_weights {
    // "upsample" stage: one ConvNeXt block plus the causal ConvTranspose1d before it
    struct upsample_block {
        ggml_tensor * conv_w   = nullptr; // causal ConvTranspose1d, 2x
        ggml_tensor * conv_b   = nullptr;
        ggml_tensor * dwconv_w = nullptr; // depthwise causal conv, k=7
        ggml_tensor * dwconv_b = nullptr;
        ggml_tensor * norm_w   = nullptr; // LayerNorm
        ggml_tensor * norm_b   = nullptr;
        ggml_tensor * pw1_w    = nullptr; // pointwise expand
        ggml_tensor * pw1_b    = nullptr;
        ggml_tensor * pw2_w    = nullptr; // pointwise project
        ggml_tensor * pw2_b    = nullptr;
        ggml_tensor * gamma    = nullptr; // layer scale
    };

    // one DAC residual unit: SnakeBeta -> dilated causal conv -> SnakeBeta -> pointwise causal conv
    struct dac_res {
        ggml_tensor * act1_alpha = nullptr;
        ggml_tensor * act1_beta  = nullptr;
        ggml_tensor * conv1_w    = nullptr;
        ggml_tensor * conv1_b    = nullptr;
        ggml_tensor * act2_alpha = nullptr;
        ggml_tensor * act2_beta  = nullptr;
        ggml_tensor * conv2_w    = nullptr;
        ggml_tensor * conv2_b    = nullptr;
    };

    // one DAC upsample block (SnakeBeta -> causal ConvTranspose1d -> 3 residual units)
    struct dac_block {
        ggml_tensor * snake_alpha = nullptr;
        ggml_tensor * snake_beta  = nullptr;
        ggml_tensor * conv_w      = nullptr; // causal ConvTranspose1d
        ggml_tensor * conv_b      = nullptr;
        std::vector<dac_res> res;
    };

    // quantizer: RVQ codebook decode
    ggml_tensor * quant_first_out_w = nullptr;
    ggml_tensor * quant_first_cb_w  = nullptr; // codebook (1 layer)
    ggml_tensor * quant_rest_out_w  = nullptr;
    ggml_tensor * quant_rest_cb_w   = nullptr; // codebooks, merged 3D [15, vocab, dim]

    ggml_tensor * pre_conv_w = nullptr;
    ggml_tensor * pre_conv_b = nullptr;

    ggml_tensor * tfm_in_proj_w     = nullptr;
    ggml_tensor * tfm_in_proj_b     = nullptr;
    ggml_tensor * tfm_out_proj_w    = nullptr;
    ggml_tensor * tfm_out_proj_b    = nullptr;
    ggml_tensor * tfm_output_norm_w = nullptr;
    std::vector<clip_layer> tfm_layers; // reuses the generic block fields (ln_1/attn/ln_2/ffn/ls_1/ls_2)

    std::vector<upsample_block> upsample;

    ggml_tensor * dac_entry_w = nullptr;
    ggml_tensor * dac_entry_b = nullptr;
    std::vector<dac_block> dac;
    ggml_tensor * dac_post_snake_alpha = nullptr;
    ggml_tensor * dac_post_snake_beta  = nullptr;
    ggml_tensor * dac_post_conv_w      = nullptr;
    ggml_tensor * dac_post_conv_b      = nullptr;

    enum class variant { qwen3tts, fish };
    variant family = variant::qwen3tts;
    int attention_window() const { return family == variant::fish ? 128 : 72; }
};

struct qwen3tts_weights {
    enum class variant { qwen3tts, fish_s2, drama3 };
    const variant family;
    qwen3tts_codec_weights c2w;
    std::vector<clip_layer> layers;
    ggml_tensor * gen_code_proj_in_w = nullptr;
    ggml_tensor * gen_code_proj_in_b = nullptr;
    ggml_tensor * gen_code_embd_w = nullptr;
    ggml_tensor * gen_code_head_w = nullptr;
    ggml_tensor * gen_code_out_embd_w = nullptr;
    ggml_tensor * gen_code_norm_w = nullptr;
    ggml_tensor * gen_code_tok_embd_w = nullptr;

    struct reference_codec {
        qwen3tts_codec_weights weights;
        ggml_tensor * encoder_norm = nullptr;
        ggml_tensor * first_in_w = nullptr;
        ggml_tensor * first_in_b = nullptr;
        ggml_tensor * first_cb_norm = nullptr;
        ggml_tensor * rest_in_w = nullptr;
        ggml_tensor * rest_in_b = nullptr;
        ggml_tensor * rest_cb_norm = nullptr;
    };
    std::unique_ptr<reference_codec> reference;

    struct drama_layer {
        ggml_tensor * enorm = nullptr;
        ggml_tensor * hnorm = nullptr;
        ggml_tensor * mix = nullptr;
        ggml_tensor * embedding = nullptr;
        ggml_tensor * output_norm = nullptr;
        ggml_tensor * attn_gate = nullptr;
    };
    std::vector<drama_layer> drama_layers;

    explicit qwen3tts_weights(clip_ctx * clip, variant family = variant::qwen3tts, bool speaker = false);
    int n_codebooks() const { return c2w.quant_rest_cb_w->ne[2] + 1; }
};

struct qwen3tts_state_slot {
    std::string name;
    int64_t ne0;
    int64_t ne1;
};

struct drama_tower_cache {
    std::vector<ggml_tensor *> k, v;
    int position = 0;
};

struct qwen3tts_graph : clip_graph {
    static constexpr int codebooks = 16;
    static constexpr int frame_samples = 1920;
    static constexpr int wav_layers = 8;
    static constexpr int wav_heads = 16;
    static constexpr float wav_eps = 1e-5f;
    static constexpr float wav_theta = 10000.0f;

    enum class stage { predict, waveform, reference, drama_prompt };
    qwen3tts_graph(clip_ctx * clip, const clip_image_f32 & shape, const qwen3tts_weights & weights,
            stage part, int top_k = 0, float top_p = 1.0f, int waveform_frames = 0)
        : clip_graph(clip, shape), weights(weights), part(part), top_k(top_k), top_p(top_p),
          waveform_frames(waveform_frames ? waveform_frames : weights.c2w.attention_window()) {}
    void set_drama_tower(const drama_tower_cache & cache, float temperature) {
        drama_cache = &cache;
        drama_temperature = temperature;
    }

    ggml_cgraph * build() override;
    static std::vector<qwen3tts_state_slot> state_slots(const qwen3tts_weights & weights);

private:
    const qwen3tts_weights & weights;
    const stage part;
    int top_k;
    float top_p;
    int waveform_frames;
    const drama_tower_cache * drama_cache = nullptr;
    float drama_temperature = 1.0f;

    ggml_cgraph * build_predictor();
    ggml_cgraph * build_fish_predictor();
    ggml_cgraph * build_fish_reference();
    ggml_cgraph * build_drama_tower();
    ggml_cgraph * build_waveform();

    ggml_tensor * cache_set(ggml_tensor * cache, int row_idx, ggml_tensor * value) const;

    ggml_tensor * const_i32(ggml_tensor * anchor, float value) const;
    ggml_tensor * causal_mask_row(int64_t n_kv_pad, int pos) const;
    ggml_tensor * project_in(ggml_tensor * cur) const;

    ggml_tensor * layer_forward(
            ggml_tensor * cur,
            const clip_layer & layer,
            ggml_tensor * inp_pos,
            ggml_tensor * kq_mask,
            ggml_tensor *& k_cache_layer,
            ggml_tensor *& v_cache_layer,
            int64_t n_kv_pad,
            int pos,
            int il) const;

    void prefill(
            std::vector<ggml_tensor *> & k_cache,
            std::vector<ggml_tensor *> & v_cache,
            ggml_tensor *& out_code_cache,
            ggml_tensor * h_state,
            ggml_tensor * code0_embd,
            ggml_tensor * inp_rand) const;

    ggml_tensor * step(
            std::vector<ggml_tensor *> & k_cache,
            std::vector<ggml_tensor *> & v_cache,
            ggml_tensor * out_code_cache,
            ggml_tensor * inp_rand,
            int step_idx) const;

    // state_in holds the previous waveform window, keyed by state slot name.
    std::map<std::string, ggml_tensor *> state_in;
    // state_out: this call's state to persist, added to the graph outputs by build()
    mutable std::vector<std::pair<std::string, ggml_tensor *>> state_out;

    // stateful conv ops: read/update their state via state_in/state_out[state_name]
    ggml_tensor * causal_conv1d(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int dilation, const std::string & state_name) const;
    ggml_tensor * causal_conv1d_dw(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, const std::string & state_name, int dilation = 1) const;
    ggml_tensor * causal_conv_transpose1d(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, const std::string & state_name) const;
    ggml_tensor * snake(ggml_tensor * x, ggml_tensor * alpha, ggml_tensor * beta) const;

    ggml_tensor * quant_decode(ggml_tensor * inp_codes) const;
    ggml_tensor * tfm_layer_forward(ggml_tensor * cur, const clip_layer & layer, int il, int window = 0) const;
    ggml_tensor * convnext_block(ggml_tensor * x, const qwen3tts_codec_weights::upsample_block & blk, const std::string & state_prefix) const;
    ggml_tensor * dac_res_unit(ggml_tensor * x, const qwen3tts_codec_weights::dac_res & res, int dilation, const std::string & state_name) const;

    // Decode codebook-major frames to clamped mono PCM.
    ggml_tensor * decode(ggml_tensor * inp_codes) const;

    ggml_tensor * reference_conv(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride = 1, int dilation = 1) const;
    ggml_tensor * reference_convnext(ggml_tensor * x, const qwen3tts_codec_weights::upsample_block & blk) const;
    ggml_tensor * fish_backbone_rows(const std::vector<ggml_tensor *> & codes) const;
};
