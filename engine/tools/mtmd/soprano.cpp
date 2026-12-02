// SPDX-License-Identifier: Apache-2.0
#include "soprano.h"

#include "clip.h"
#include "mtmd-audio.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace {

constexpr int upsample = 4;
constexpr int hop_length = 512;

std::vector<float> render_speech(clip_ctx * clip, int threads, int layers, float eps,
        int width, const std::vector<float> & features) {
    const auto tensor = [&](const std::string & name) {
        auto * weight = clip_audio_generator_tensor(clip, ("a.gen.wav." + name).c_str());
        if (!weight) {
            throw std::runtime_error("missing Soprano tensor: " + name);
        }
        return weight;
    };
    const auto * output = tensor("output.weight");
    const int64_t n_fft = output->ne[1] - 2;
    if (!ggml_is_matrix(output) || n_fft < hop_length || n_fft > 8192 || (n_fft & (n_fft - 1))) {
        throw std::runtime_error("invalid Soprano spectral head");
    }

    const int64_t frames = features.size() / width;
    const int64_t n_up = upsample * (frames - 1) + 1;
    const size_t nodes = 128 + 64 * layers;
    ggml_context_ptr graph_ctx(ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true}));
    if (!graph_ctx) {
        throw std::runtime_error("could not allocate the Soprano graph");
    }
    auto * gc = graph_ctx.get();
    auto * graph = ggml_new_graph_custom(gc, nodes, false);
    auto * cur = ggml_new_tensor_2d(gc, GGML_TYPE_F32, width, frames);
    ggml_set_name(cur, "inp_feats");
    ggml_set_input(cur);
    const auto norm = [&](ggml_tensor * input, const std::string & name) {
        auto * value = ggml_norm(gc, input, eps);
        return ggml_add(gc, ggml_mul(gc, value, tensor(name + ".weight")), tensor(name + ".bias"));
    };
    const auto linear = [&](ggml_tensor * input, const std::string & name) {
        auto * weight = tensor(name + ".weight");
        auto * result = ggml_mul_mat(gc, weight, input);
        if (weight->type == GGML_TYPE_F16 && input->type == GGML_TYPE_F32) {
            ggml_mul_mat_set_hint(result, GGML_HINT_KEEP_SRC1_F32);
        }
        return ggml_add(gc, result, tensor(name + ".bias"));
    };
    const auto transpose = [&](ggml_tensor * value) { return ggml_cont(gc, ggml_transpose(gc, value)); };

    cur = ggml_interpolate(gc, transpose(cur), n_up, width, 1, 1, GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
    auto * input_weight = tensor("input.weight");
    if (ggml_n_dims(input_weight) == 3) {
        cur = ggml_conv_1d(gc, input_weight, cur, 1, input_weight->ne[0]/2, 1);
        cur = ggml_add(gc, transpose(cur), tensor("input.bias"));
    } else {
        cur = linear(transpose(cur), "input");
    }
    cur = norm(cur, "norm");
    for (int i = 0; i < layers; ++i) {
        const auto prefix = "up.blk." + std::to_string(i) + ".";
        auto * last = cur;
        auto * weight = tensor(prefix + "dwconv.weight");
        cur = ggml_conv_1d_dw(gc, weight, transpose(cur), 1, weight->ne[0]/2, 1);
        cur = ggml_add(gc, transpose(cur), tensor(prefix + "dwconv.bias"));
        cur = norm(cur, prefix + "norm");
        cur = ggml_gelu_erf(gc, linear(cur, prefix + "pw1"));
        cur = ggml_add(gc, last, ggml_mul(gc, linear(cur, prefix + "pw2"), tensor(prefix + "gamma")));
    }
    cur = linear(norm(cur, "output_norm"), "output");

    const int64_t bins = output->ne[1]/2;
    auto * magnitude = ggml_cont(gc, ggml_view_2d(gc, cur, bins, n_up, cur->nb[1], 0));
    auto * phase = ggml_cont(gc, ggml_view_2d(gc, cur, bins, n_up, cur->nb[1], bins*sizeof(float)));
    magnitude = ggml_clamp(gc, ggml_exp(gc, magnitude), 0.0f, 100.0f);
    auto * re = ggml_reshape_3d(gc, ggml_mul(gc, magnitude, ggml_cos(gc, phase)), 1, bins, n_up);
    auto * im = ggml_reshape_3d(gc, ggml_mul(gc, magnitude, ggml_sin(gc, phase)), 1, bins, n_up);
    cur = ggml_concat(gc, re, im, 0);
    ggml_set_name(cur, "out_audio");
    ggml_set_output(cur);
    ggml_build_forward_expand(graph, cur);
    std::vector<float> spectrum;
    clip_audio_generator_eval(clip, threads, graph,
            {{"inp_feats", features.data(), features.size()*sizeof(float)}}, {{"out_audio", spectrum}});

    mtmd_audio_streaming_istft istft(n_fft, hop_length);
    std::vector<float> pcm;
    for (int64_t i = 0; i < n_up; ++i) {
        const auto frame = istft.process_frame(spectrum.data() + i*2*bins);
        pcm.insert(pcm.end(), frame.begin(), frame.end());
    }
    const auto tail = istft.flush();
    pcm.insert(pcm.end(), tail.begin(), tail.end());
    // Torch's centered ISTFT trims fft/2 instead of (fft - hop)/2.
    if (pcm.size() < size_t(n_up - 1)*hop_length + hop_length/2) {
        throw std::runtime_error("Soprano produced incomplete audio");
    }
    pcm.erase(pcm.begin(), pcm.begin() + hop_length/2);
    pcm.resize(size_t(n_up - 1)*hop_length);
    return pcm;
}

} // namespace

std::vector<float> mtmd_soprano_speak(const char * path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu, const std::string & text,
        int limit, const std::function<llama_token()> & sample) {
    const auto * vocab = llama_model_get_vocab(model);
    const int width = llama_model_n_embd(model);
    if (text.empty() || text.size() > INT32_MAX) {
        throw std::runtime_error("invalid Soprano prompt length");
    }
    const auto special = [&](const char * marker, int length) {
        llama_token id;
        if (llama_tokenize(vocab, marker, length, &id, 1, false, true) != 1) {
            throw std::runtime_error("incompatible Soprano tokenizer");
        }
        return id;
    };
    const int count = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, false);
    const int64_t capacity = llama_n_ctx_seq(ctx);
    if (count >= 0 || -int64_t(count) + 3 >= capacity) {
        throw std::runtime_error("Soprano prompt does not fit in the context");
    }
    std::vector<llama_token> tokens(-count + 3);
    tokens[0] = special("[STOP]", 6);
    tokens[1] = special("[TEXT]", 6);
    tokens.back() = special("[START]", 7);
    if (llama_tokenize(vocab, text.data(), text.size(), tokens.data() + 2, -count, false, false) != -count) {
        throw std::runtime_error("could not tokenize the Soprano prompt");
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, -1)) {
        throw std::runtime_error("could not reset the Soprano sequence");
    }

    clip_context_params params {};
    params.ssd_services = llama_ssd_context_services(ctx);
    params.use_gpu = use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (params.use_gpu) {
        params.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(params.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    int layers;
    float eps;
    std::unique_ptr<clip_ctx, decltype(&clip_free)> projector(
        clip_init_soprano(path, params, llama_model_ssd_weights(model), width, layers, eps), clip_free);

    llama_pos position = 0;
    const auto decode = [&](llama_token * input, int count) {
        auto batch = llama_batch_init(count, 0, 1);
        batch.n_tokens = count;
        for (int i = 0; i < count; ++i) {
            batch.token[i] = input[i];
            batch.pos[i] = position++;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = i + 1 == count;
        }
        const int status = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (status != 0) {
            throw std::runtime_error("Soprano backbone decode failed");
        }
    };
    for (size_t i = 0; i < tokens.size();) {
        const size_t batch = std::min<size_t>(llama_n_batch(ctx), tokens.size() - i);
        decode(tokens.data() + i, batch);
        i += batch;
    }
    std::vector<float> features;
    for (int i = 0; position < capacity && (limit < 0 || i < limit); ++i) {
        auto id = sample();
        if (llama_vocab_is_eog(vocab, id)) {
            break;
        }
        const auto * hidden = llama_get_embeddings_ith(ctx, -1);
        if (!hidden) {
            throw std::runtime_error("Soprano backbone did not return hidden states");
        }
        features.insert(features.end(), hidden, hidden + width);
        decode(&id, 1);
    }
    if (features.size() < 2*size_t(width)) {
        throw std::runtime_error("Soprano needs at least two generated frames");
    }
    return render_speech(projector.get(), llama_n_threads(ctx), layers, eps, width, features);
}
