#include "../qwen3tts-speaker.h"

#include "../clip.h"
#include "../mtmd-audio.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

constexpr int res2_scale = 8;
constexpr std::array<int, 3> res2_dilations = {2, 3, 4};
constexpr char mel_input[] = "qwen3tts_speaker_mel";
constexpr char speaker_output[] = "qwen3tts_speaker_embedding";

struct speaker_graph {
    clip_ctx * clip;
    ggml_context * ctx;

    // The encoder stores every temporal activation as [channels, frames].
    ggml_tensor * tdnn(ggml_tensor * x, const std::string & name, int dilation = 1) const {
        auto * w = clip_audio_generator_tensor(clip, (name + ".weight").c_str());
        auto * b = clip_audio_generator_tensor(clip, (name + ".bias").c_str());
        if (!w || !b || w->ne[1] != x->ne[0] || w->ne[3] != 1 || w->ne[0] % 2 != 1 ||
                ggml_n_dims(b) != 1 || b->ne[0] != w->ne[2] || b->type != GGML_TYPE_F32) {
            throw std::runtime_error("invalid Qwen3-TTS speaker tensors for " + name);
        }

        const int64_t kernel = w->ne[0];
        const int64_t in_channels = w->ne[1];
        const int64_t out_channels = w->ne[2];
        const int64_t pad = (kernel - 1) * dilation / 2;
        if (pad >= x->ne[1]) {
            throw std::runtime_error("Qwen3-TTS speaker reference has too few mel frames");
        }
        auto * frames = ggml_cont(ctx, ggml_transpose(ctx, x));
        if (pad > 0) {
            frames = ggml_pad_reflect_1d(ctx, frames, int(pad), int(pad));
        }

        // im2col needs only the kernel shape. Its matrix product uses the disk-backed weights.
        auto * shape = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kernel, in_channels, 1, 1);
        auto * cols = ggml_im2col(ctx, shape, frames, 1, 1, 0, 0, dilation, 1, false, GGML_TYPE_F32);
        cols = ggml_reshape_2d(ctx, cols, kernel * in_channels, cols->ne[1]);
        auto * weight = ggml_reshape_2d(ctx, w, kernel * in_channels, out_channels);
        auto * result = ggml_mul_mat(ctx, weight, cols);
        return ggml_add(ctx, result, ggml_reshape_2d(ctx, b, out_channels, 1));
    }

    ggml_tensor * temporal_mean(ggml_tensor * x) const {
        auto * frames = ggml_cont(ctx, ggml_transpose(ctx, x));
        return ggml_cont(ctx, ggml_transpose(ctx, ggml_mean(ctx, frames)));
    }

    ggml_tensor * res2net(ggml_tensor * x, const std::string & block, int dilation) const {
        if (x->ne[0] % res2_scale != 0) {
            throw std::runtime_error("invalid Qwen3-TTS Res2Net channel count");
        }
        const int64_t channels = x->ne[0] / res2_scale;
        const auto chunk = [&](int branch) {
            return ggml_cont(ctx, ggml_view_2d(ctx, x, channels, x->ne[1], x->nb[1], branch * channels * x->nb[0]));
        };
        auto * result = chunk(0);
        ggml_tensor * previous = nullptr;
        for (int branch = 1; branch < res2_scale; ++branch) {
            auto * input = chunk(branch);
            if (previous) {
                input = ggml_add(ctx, input, previous);
            }
            previous = ggml_relu(ctx, tdnn(input, block + ".res2." + std::to_string(branch - 1), dilation));
            if (previous->ne[0] != channels) {
                throw std::runtime_error("invalid Qwen3-TTS Res2Net branch width");
            }
            result = ggml_concat(ctx, result, previous, 0);
        }
        return result;
    }

    ggml_tensor * se_res2net(ggml_tensor * x, size_t stage) const {
        const auto block = "a.blk." + std::to_string(stage + 1);
        auto * h = ggml_relu(ctx, tdnn(x, block + ".conv_pw1"));
        h = res2net(h, block, res2_dilations[stage]);
        h = ggml_relu(ctx, tdnn(h, block + ".conv_pw2"));

        auto * gate = ggml_relu(ctx, tdnn(temporal_mean(h), block + ".se_conv1"));
        gate = ggml_sigmoid(ctx, tdnn(gate, block + ".se_conv2"));
        if (gate->ne[0] != h->ne[0] || h->ne[0] != x->ne[0]) {
            throw std::runtime_error("invalid Qwen3-TTS squeeze-and-excitation width");
        }
        return ggml_add(ctx, x, ggml_mul(ctx, h, gate));
    }

    ggml_tensor * statistics_pool(ggml_tensor * x) const {
        auto * mean = ggml_repeat(ctx, temporal_mean(x), x);
        auto * centered = ggml_sub(ctx, x, mean);
        auto * var = temporal_mean(ggml_sqr(ctx, centered));
        auto * std = ggml_sqrt(ctx, ggml_scale_bias(ctx, var, 1.0f, 1e-12f));

        auto * stacked = ggml_concat(ctx, x, mean, 0);
        stacked = ggml_concat(ctx, stacked, ggml_repeat(ctx, std, x), 0);
        auto * attention = ggml_relu(ctx, tdnn(stacked, "a.asp_tdnn"));
        attention = tdnn(ggml_tanh(ctx, attention), "a.asp_attn");
        if (attention->ne[0] != x->ne[0]) {
            throw std::runtime_error("invalid Qwen3-TTS attentive pooling width");
        }
        attention = ggml_soft_max(ctx, ggml_cont(ctx, ggml_transpose(ctx, attention)));
        auto * weights = ggml_cont(ctx, ggml_transpose(ctx, attention));

        const float frames = float(x->ne[1]);
        auto * weighted_mean = ggml_scale(ctx, temporal_mean(ggml_mul(ctx, weights, x)), frames);
        auto * deviation = ggml_sub(ctx, x, ggml_repeat(ctx, weighted_mean, x));
        auto * weighted_var = temporal_mean(ggml_mul(ctx, weights, ggml_sqr(ctx, deviation)));
        auto * weighted_std = ggml_sqrt(ctx, ggml_scale_bias(ctx, weighted_var, frames, 1e-12f));
        return ggml_concat(ctx, weighted_mean, weighted_std, 0);
    }

    ggml_tensor * build(ggml_tensor * mel) const {
        auto * cur = ggml_cont(ctx, ggml_transpose(ctx, mel));
        cur = ggml_relu(ctx, tdnn(cur, "a.conv1d.0"));
        std::array<ggml_tensor *, res2_dilations.size()> features;
        for (size_t stage = 0; stage < features.size(); ++stage) {
            cur = se_res2net(cur, stage);
            features[stage] = cur;
        }
        auto * combined = ggml_concat(ctx, features[0], features[1], 0);
        combined = ggml_concat(ctx, combined, features[2], 0);
        auto * aggregated = ggml_relu(ctx, tdnn(combined, "a.conv_out"));
        auto * embedding = tdnn(statistics_pool(aggregated), "mm.a.fc");
        return ggml_reshape_1d(ctx, embedding, embedding->ne[0]);
    }
};

} // namespace

std::vector<float> qwen3tts_encode_speaker(clip_ctx * clip, int n_threads, const std::vector<float> & pcm) {
    mtmd_audio_mel mel;
    if (!mtmd_audio_qwen3tts_log_mel(pcm, n_threads, mel) || mel.n_len <= res2_dilations.back()) {
        throw std::runtime_error("Qwen3-TTS requires at least five finite reference mel frames");
    }

    constexpr int max_nodes = 1024;
    ggml_context_ptr graph_ctx(ggml_init({ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
        nullptr, true}));
    if (!graph_ctx) {
        throw std::runtime_error("could not initialize the Qwen3-TTS speaker graph");
    }
    auto * ctx = graph_ctx.get();
    auto * graph = ggml_new_graph_custom(ctx, max_nodes, false);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mel.n_len, mel.n_mel);
    ggml_set_name(input, mel_input);
    ggml_set_input(input);

    auto * output = speaker_graph{clip, ctx}.build(input);
    ggml_set_name(output, speaker_output);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    std::vector<float> speaker;
    clip_audio_generator_eval(clip, n_threads, graph,
        {{mel_input, mel.data.data(), mel.data.size() * sizeof(float)}}, {{speaker_output, speaker}});
    if (!std::all_of(speaker.begin(), speaker.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Qwen3-TTS speaker embedding is nonfinite");
    }
    return speaker;
}
