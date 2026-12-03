#pragma once

#include "pockettts-graph.h"

struct moshi_weights {
    struct quantizer {
        ggml_tensor * first_projection;
        ggml_tensor * first_book;
        ggml_tensor * rest_projection;
        ggml_tensor * rest_book;
    };
    quantizer input, output;
    pockettts_codec encoder, decoder;
    std::vector<clip_layer> depformer;
    ggml_tensor * input_embeddings;
    ggml_tensor * feedback_embeddings;
    ggml_tensor * text_embeddings;
    ggml_tensor * code_embeddings;
    ggml_tensor * code_head;
    ggml_tensor * hidden_projection;
    explicit moshi_weights(clip_ctx * ctx);
};

struct moshi_graph : pockettts_codec_graph {
    enum stage { encode, predict, embed_codes, waveform };
    static constexpr int frame_samples = 1920;
    static constexpr std::array<int, 4> strides = {4, 5, 6, 8};
    static constexpr int resample_stride = 2;
    static std::vector<pockettts_state_slot> encoder_slots(const pockettts_codec & codec);

    moshi_graph(clip_ctx * clip, const clip_image_f32 & shape, const moshi_weights & weights, stage part,
            int frames = 1, int top_k = 250, float temp = 0.8f) :
        pockettts_codec_graph(clip, shape), weights(weights), part(part), frames(frames), top_k(top_k), temp(temp) {}
    ggml_cgraph * build() override;

private:
    const moshi_weights & weights;
    stage part;
    int frames, top_k;
    float temp;
    ggml_cgraph * build_encoder();
    ggml_tensor * feedback(const std::vector<ggml_tensor *> & codes);
    ggml_tensor * dep_step(ggml_tensor * x, int64_t step, std::vector<ggml_tensor *> & keys,
            std::vector<ggml_tensor *> & values);
};
