// SPDX-License-Identifier: Apache-2.0
#include "music-vae.h"

#include "ggml-cpp.h"

#include <stdexcept>

std::vector<float> mtmd_music_vae_decode(clip_ctx * clip, int threads, int channels,
        const std::vector<float> & latents) {
    constexpr size_t nodes = 2048;
    constexpr int n_latent = 64;
    if (latents.empty() || latents.size() % n_latent || (channels != 1 && channels != 2)) {
        throw std::runtime_error("invalid music VAE input dimensions");
    }
    ggml_context_ptr owner(ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false),
            nullptr, true}));
    auto * ctx = owner.get();
    auto * graph = ggml_new_graph_custom(ctx, nodes, false);
    auto tensor = [&](const std::string & name, bool required = true) {
        const std::string key = "a.gen.vae." + name;
        auto * t = clip_audio_generator_tensor(clip, key.c_str());
        if (!t && required) {
            throw std::runtime_error("missing music VAE tensor " + key);
        }
        return t;
    };
    auto bias = [&](ggml_tensor * x, ggml_tensor * b) {
        if (!b) {
            return x;
        }
        if (!ggml_is_vector(b) || b->ne[0] != x->ne[1]) {
            throw std::runtime_error("invalid music VAE bias shape");
        }
        return ggml_add(ctx, x, ggml_reshape_2d(ctx, b, 1, b->ne[0]));
    };
    auto snake = [&](ggml_tensor * x, const std::string & prefix) {
        auto * a = tensor(prefix + ".alpha");
        auto * b = tensor(prefix + ".beta");
        if (a->ne[0] != x->ne[1] || b->ne[0] != x->ne[1] || !ggml_is_vector(a) || !ggml_is_vector(b)) {
            throw std::runtime_error("invalid music VAE Snake channels in " + prefix);
        }
        a = ggml_reshape_2d(ctx, a, 1, a->ne[0]);
        b = ggml_reshape_2d(ctx, b, 1, b->ne[0]);
        auto * y = ggml_sqr(ctx, ggml_sin(ctx, ggml_mul(ctx, x, a)));
        return ggml_add(ctx, x, ggml_mul(ctx, y, b));
    };
    auto conv = [&](ggml_tensor * x, const std::string & prefix, int dilation) {
        auto * w = tensor(prefix + ".weight");
        if (w->ne[1] != x->ne[1] || w->ne[0] % 2 != 1 || w->ne[3] != 1) {
            throw std::runtime_error("invalid music VAE convolution in " + prefix);
        }
        const int pad = int(w->ne[0] / 2) * dilation;
        auto * patches = ggml_im2col(ctx, w, x, 1, 0, pad, 0, dilation, 0, false, GGML_TYPE_F32);
        auto * weights = ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]);
        auto * rows = ggml_reshape_2d(ctx, patches, patches->ne[0], x->ne[0]);
        auto * y = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul_mat(ctx, weights, rows)));
        return bias(y, tensor(prefix + ".bias", false));
    };

    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_latent, latents.size() / n_latent);
    ggml_set_input(input);
    ggml_set_name(input, "music_latents");
    auto * x = ggml_cont(ctx, ggml_transpose(ctx, input));
    if (tensor("in_proj.weight", false)) {
        x = conv(x, "in_proj", 1);
    }
    x = conv(x, "conv_in", 1);
    const int expected_blocks = channels == 2 ? 6 : 4;
    for (int i = 0; i < expected_blocks; ++i) {
        const auto prefix = "blk." + std::to_string(i);
        x = snake(x, prefix + ".snake");
        auto * up = tensor(prefix + ".up.weight");
        if (up->ne[0] < 2 || up->ne[0] > 64 || up->ne[0] % 2 || up->ne[2] != x->ne[1] || up->ne[3] != 1) {
            throw std::runtime_error("invalid music VAE upsampling kernel in " + prefix);
        }
        const int stride = int(up->ne[0] / 2);
        const int edge = (stride + 1) / 2;
        auto * full = ggml_conv_transpose_1d(ctx, up, x, stride, 0, 1);
        if (full->ne[0] <= 2 * edge) {
            throw std::runtime_error("music VAE clip is too short for the upsampling kernel");
        }
        x = ggml_cont(ctx, ggml_view_2d(ctx, full, full->ne[0] - 2 * edge, full->ne[1], full->nb[1], edge * full->nb[0]));
        x = bias(x, tensor(prefix + ".up.bias"));
        for (int j = 0, dilation = 1; j < 3; ++j, dilation *= 3) {
            const auto res = prefix + ".res." + std::to_string(j);
            auto * y = conv(snake(x, res + ".snake1"), res + ".conv1", dilation);
            y = conv(snake(y, res + ".snake2"), res + ".conv2", 1);
            x = ggml_add(ctx, x, y);
        }
    }
    x = conv(snake(x, "post_snake"), "conv_out", 1);
    if (x->ne[1] != channels) {
        throw std::runtime_error("unexpected channel count from music VAE");
    }
    x = ggml_cont(ctx, ggml_transpose(ctx, x));
    ggml_set_name(x, "music_pcm");
    ggml_set_output(x);
    ggml_build_forward_expand(graph, x);
    std::vector<float> result;
    clip_audio_generator_eval(clip, threads, graph,
            {{"music_latents", latents.data(), latents.size() * sizeof(float)}}, {{"music_pcm", result}});
    return result;
}
