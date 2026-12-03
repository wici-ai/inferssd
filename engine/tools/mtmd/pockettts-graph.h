#pragma once

#include "clip-graph.h"

#include <array>
#include <map>

struct pockettts_seanet {
    // one residual unit: ELU -> dilated conv -> ELU -> pointwise conv, added to the input
    struct stage {
        ggml_tensor * res_conv1_w = nullptr;
        ggml_tensor * res_conv1_b = nullptr;
        ggml_tensor * res_conv2_w = nullptr;
        ggml_tensor * res_conv2_b = nullptr;
        ggml_tensor * scale_conv_w = nullptr; // strided conv (encoder) or convtr (decoder)
        ggml_tensor * scale_conv_b = nullptr;
    };

    ggml_tensor * conv_in_w  = nullptr;
    ggml_tensor * conv_in_b  = nullptr;
    ggml_tensor * conv_out_w = nullptr;
    ggml_tensor * conv_out_b = nullptr;
    std::array<stage, 4> stages;
};

struct pockettts_flow_net {
    // AdaLN res block: in_ln -> modulate -> Linear -> SiLU -> Linear, gated residual
    struct block {
        ggml_tensor * norm_w = nullptr;
        ggml_tensor * norm_b = nullptr;
        ggml_tensor * up_w   = nullptr;
        ggml_tensor * up_b   = nullptr;
        ggml_tensor * down_w = nullptr;
        ggml_tensor * down_b = nullptr;
        ggml_tensor * ada_w  = nullptr; // -> shift, scale, gate
        ggml_tensor * ada_b  = nullptr;
    };

    // timestep embedder: cos/sin(t * freqs) -> Linear -> SiLU -> Linear -> RMSNorm
    struct time_embd {
        ggml_tensor * freqs  = nullptr;
        ggml_tensor * up_w   = nullptr;
        ggml_tensor * up_b   = nullptr;
        ggml_tensor * down_w = nullptr;
        ggml_tensor * down_b = nullptr;
        ggml_tensor * norm   = nullptr; // RMSNorm alpha
    };

    ggml_tensor * input_proj_w = nullptr;
    ggml_tensor * input_proj_b = nullptr;
    ggml_tensor * cond_embd_w  = nullptr;
    ggml_tensor * cond_embd_b  = nullptr;
    ggml_tensor * final_ada_w  = nullptr; // -> shift, scale
    ggml_tensor * final_ada_b  = nullptr;
    ggml_tensor * final_proj_w = nullptr;
    ggml_tensor * final_proj_b = nullptr;
    std::array<time_embd, 2> time;
    std::vector<block> blocks;
};


inline constexpr std::array<int, 3> pockettts_ratios = {4, 5, 6};
inline constexpr int pockettts_codec_ratio = 16;
inline constexpr int pockettts_codec_context = 250;
inline constexpr int pockettts_samples_per_frame = 1920;

struct pockettts_codec {
    pockettts_seanet seanet;
    std::vector<clip_layer> layers;
    ggml_tensor * resample = nullptr;
    ggml_tensor * projection = nullptr;
};

void load_mimi_codec(clip_ctx * ctx, pockettts_codec & codec, const std::string & seanet_prefix,
        const std::string & transformer_prefix, int layers, size_t stages);

struct pockettts_weights {
    pockettts_flow_net flow;
    pockettts_codec decoder;
    pockettts_codec speaker;
    ggml_tensor * eos_w = nullptr;
    ggml_tensor * eos_b = nullptr;
    ggml_tensor * input_proj_w = nullptr;
    ggml_tensor * mean = nullptr;
    ggml_tensor * stddev = nullptr;

    pockettts_weights(clip_ctx * ctx, const clip_pockettts_info & info);
};

struct pockettts_state_slot {
    std::string name;
    int64_t ne0;
    int64_t ne1;
};

struct pockettts_codec_graph : clip_graph {
    using clip_graph::clip_graph;
    static std::vector<pockettts_state_slot> state_slots(const pockettts_codec & codec,
            int resample_stride = pockettts_codec_ratio, const int * strides = pockettts_ratios.data(),
            size_t n_stages = pockettts_ratios.size());

protected:
    std::map<std::string, ggml_tensor *> state_in;
    mutable std::vector<std::pair<std::string, ggml_tensor *>> state_out;
    void state_inputs(const std::vector<pockettts_state_slot> & slots);
    void state_outputs(ggml_cgraph * graph) const;
    ggml_tensor * mimi_decode(ggml_tensor * x, const pockettts_codec & codec, int heads, float norm_eps,
            int resample_stride = pockettts_codec_ratio, const int * strides = pockettts_ratios.data(),
            size_t n_stages = pockettts_ratios.size()) const;
    bool f32_im2col = false;
    bool pad_replicate_end = false;

    ggml_tensor * conv1d(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int dilation,
            bool pad_replicate = false, const std::string & state_name = "") const;
    ggml_tensor * conv_transpose1d(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride,
            const std::string & state_name = "") const;
    ggml_tensor * res_unit(ggml_tensor * x, const pockettts_seanet::stage & stage, int dilation,
            const std::string & state_prefix = "") const;
    ggml_tensor * seanet_encode(ggml_tensor * x, const pockettts_seanet & seanet,
            const int * strides = pockettts_ratios.data(), size_t n_stages = pockettts_ratios.size()) const;
    ggml_tensor * seanet_decode(ggml_tensor * x, const pockettts_seanet & seanet, const int * strides, size_t n_stages) const;
    ggml_tensor * transformer(ggml_tensor * x, const pockettts_codec & codec, int heads, float norm_eps,
            int rope_type = GGML_ROPE_TYPE_NORMAL, ffn_op_type ffn_type = FFN_GELU) const;
};

struct pockettts_graph : pockettts_codec_graph {
    enum stage_type { STAGE_FLOW, STAGE_WAVEFORM, STAGE_SPEAKER };

    pockettts_graph(clip_ctx * ctx, const clip_image_f32 & shape, const pockettts_weights & weights,
            stage_type stage, int n_frames, int speaker_heads = 0, float speaker_eps = 0.0f)
        : pockettts_codec_graph(ctx, shape), weights(weights), stage(stage), n_frames(n_frames),
          speaker_heads(speaker_heads), speaker_eps(speaker_eps) {}

    ggml_cgraph * build() override;


private:
    const pockettts_weights & weights;
    const stage_type stage;
    const int n_frames;
    const int speaker_heads;
    const float speaker_eps;

    ggml_tensor * modulate(ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) const;
    ggml_tensor * time_embed(const pockettts_flow_net::time_embd & te, float t) const;
    ggml_tensor * flow_forward(ggml_tensor * cond, ggml_tensor * x, float s, float t) const;

    ggml_tensor * speak_encode();

};
