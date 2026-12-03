// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 The ggml authors
#include "voxcpm2.h"
#include "voxcpm2-graph.h"
#include "voxcpm2-residual.h"
#include "mtmd-audio-file.h"
#include "llama-cpp.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace {

constexpr int context_limit = 8192;
constexpr int patch_size = voxcpm2_graph::n_patch * voxcpm2_graph::n_latent;
constexpr size_t wave_chunk = 16;
using stage = voxcpm2_graph::stage;

llama_token marker(const llama_vocab * vocab, const std::string & text) {
    llama_token id;
    if (llama_tokenize(vocab, text.data(), text.size(), &id, 1, false, true) != 1) {
        throw std::runtime_error("missing VoxCPM2 token " + text);
    }
    return id;
}

bool cjk(const std::string & text) {
    if (text.size() % 3 != 0) {
        return false;
    }
    for (size_t i = 0; i < text.size(); i += 3) {
        const unsigned a = (unsigned char) text[i];
        const unsigned b = (unsigned char) text[i + 1];
        const unsigned c = (unsigned char) text[i + 2];
        if ((a & 0xf0) != 0xe0 || (b & 0xc0) != 0x80 || (c & 0xc0) != 0x80) {
            return false;
        }
        const auto codepoint = ((a & 0x0f) << 12) | ((b & 0x3f) << 6) | (c & 0x3f);
        if (codepoint < 0x4e00 || codepoint > 0x9fff) {
            return false;
        }
    }
    return true;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & prompt) {
    if (prompt.empty() || prompt.size() > size_t(std::numeric_limits<int32_t>::max() - 16)) {
        throw std::runtime_error("invalid VoxCPM2 prompt size");
    }
    std::string text;
    bool space = false;
    for (unsigned char c : prompt) {
        const bool next_space = std::isspace(c);
        if (!next_space || !space) {
            text += next_space ? ' ' : c;
        }
        space = next_space;
    }
    std::vector<llama_token> tokens(text.size() + 16);
    const int count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), false, false);
    if (count <= 0) {
        throw std::runtime_error("could not tokenize the VoxCPM2 prompt");
    }
    std::unordered_map<std::string, llama_token> pieces;
    for (int id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        pieces.emplace(llama_vocab_get_text(vocab, id), id);
    }
    std::vector<llama_token> result;
    for (int i = 0; i < count; ++i) {
        const auto id = tokens[i];
        std::string clean = llama_vocab_get_text(vocab, id);
        const std::string spm_space = "\xe2\x96\x81";
        for (size_t j; (j = clean.find(spm_space)) != std::string::npos;) {
            clean.erase(j, spm_space.size());
        }
        const auto start = result.size();
        if (clean.size() >= 6 && cjk(clean) && pieces.count(clean)) {
            for (size_t j = 0; j < clean.size(); j += 3) {
                const auto it = pieces.find(clean.substr(j, 3));
                if (it == pieces.end()) {
                    break;
                }
                result.push_back(it->second);
            }
        }
        if (result.size() == start || (result.size() - start) * 3 != clean.size()) {
            result.resize(start);
            result.push_back(id);
        }
    }
    return result;
}

void decode(llama_context * ctx, int pos, int count, const llama_token * tokens, const float * rows) {
    std::vector<int8_t> output(count, 1);
    std::vector<llama_pos> positions(count);
    std::iota(positions.begin(), positions.end(), pos);
    llama_batch batch{count, const_cast<llama_token *>(tokens), const_cast<float *>(rows),
        positions.data(), nullptr, nullptr, output.data()};
    if (llama_decode(ctx, batch) != 0) {
        throw std::runtime_error("VoxCPM2 hidden-state decode failed");
    }
}

std::vector<float> hidden_rows(llama_context * ctx, int width, int count) {
    std::vector<float> rows(size_t(width) * count);
    for (int i = 0; i < count; ++i) {
        const auto * hidden = llama_get_embeddings_ith(ctx, i);
        if (!hidden) {
            throw std::runtime_error("VoxCPM2 model returned no hidden state");
        }
        std::copy_n(hidden, width, rows.data() + size_t(i) * width);
    }
    return rows;
}

struct speech_graphs {
    clip_ctx * clip;
    const voxcpm2_weights & weights;
    const int threads;
    const int width;
    clip_image_f32 shape = {};
    std::vector<float> condition = std::vector<float>(patch_size, 0.0f);
    std::vector<int32_t> enc_pos{0, 1, 2, 3, 4};
    std::array<int32_t, voxcpm2_graph::n_dit_tok> dit_pos;
    std::vector<float> time;

    speech_graphs(clip_ctx * clip, const voxcpm2_weights & weights, int threads, int width)
        : clip(clip), weights(weights), threads(threads), width(width),
          time(voxcpm2_graph::time_embd(voxcpm2_graph::n_steps_default, clip_get_hidden_size(clip))) {
        shape.nx = shape.ny = 1;
        std::iota(dit_pos.begin(), dit_pos.end(), 0);
    }

    std::vector<float> encode_reference(const std::string & path) {
        auto pcm = mtmd_read_audio_file(path, 16000, 30 * 16000);
        if (pcm.empty()) {
            throw std::runtime_error("VoxCPM2 reference audio is empty");
        }
        constexpr int frame = voxcpm2_graph::enc_hop * voxcpm2_graph::n_patch;
        const int count = (pcm.size() + frame - 1) / frame;
        pcm.resize(size_t(count) * frame, 0.0f);
        std::vector<float> latent;
        {
            voxcpm2_graph g(clip, shape, weights, stage::speaker, count);
            clip_audio_generator_eval(clip, threads, g.build(), {{"inp_pcm", pcm.data(), pcm.size() * sizeof(float)}},
                    {{"out_feats", latent}});
        }
        std::vector<float> encoded;
        voxcpm2_graph g(clip, shape, weights, stage::latent_in, count);
        clip_audio_generator_eval(clip, threads, g.build(),
                {{"inp_feats", latent.data(), latent.size() * sizeof(float)}, {"inp_pos_enc", enc_pos.data(), enc_pos.size() * sizeof(int32_t)}},
                {{"out_feats", encoded}});
        return encoded;
    }

    std::vector<float> run_residual(llama_context * residual, int & pos, const std::vector<float> & hidden, const float * feats,
            std::vector<float> * score) {
        const int count = hidden.size() / width;
        voxcpm2_graph g(clip, shape, weights, stage::residual_input, count, feats != nullptr);
        std::vector<clip_audio_input> ins{{"inp_raw", hidden.data(), hidden.size() * sizeof(float)}};
        if (feats) {
            ins.push_back({"inp_feats", feats, hidden.size() * sizeof(float)});
        }
        std::vector<float> fused;
        std::vector<clip_audio_output> outs{{"out_feats", fused}};
        if (score) {
            outs.push_back({"out_eos_score", *score});
        }
        clip_audio_generator_eval(clip, threads, g.build(), ins, outs);
        decode(residual, pos, count, nullptr, fused.data());
        pos += count;
        return fused;
    }

    std::vector<float> flow(const std::vector<float> & hidden, float temp, std::mt19937 & rng) {
        std::vector<float> noise(patch_size, 0.0f);
        if (temp > 0.0f) {
            std::normal_distribution<float> normal(0.0f, temp);
            for (auto & x : noise) {
                x = normal(rng);
            }
        }
        std::vector<float> next;
        voxcpm2_graph g(clip, shape, weights, stage::flow, 1);
        clip_audio_generator_eval(clip, threads, g.build(), {
                {"inp_raw", hidden.data(), hidden.size() * sizeof(float)},
                {"inp_cond", condition.data(), condition.size() * sizeof(float)},
                {"inp_noise", noise.data(), noise.size() * sizeof(float)},
                {"inp_temb", time.data(), time.size() * sizeof(float)},
                {"inp_pos_dit", dit_pos.data(), dit_pos.size() * sizeof(int32_t)},
                {"inp_pos_enc", enc_pos.data(), enc_pos.size() * sizeof(int32_t)},
            }, {{"out_feats", condition}, {"out_embedding", next}});
        return next;
    }

    std::vector<float> waveform(const std::vector<float> & latents) {
        auto slots = voxcpm2_graph::state_slots(weights);
        std::vector<std::vector<float>> state(slots.size());
        std::vector<std::string> in_names, out_names;
        for (size_t i = 0; i < slots.size(); ++i) {
            in_names.push_back("state_in_" + slots[i].name);
            out_names.push_back("state_out_" + slots[i].name);
            state[i].assign(slots[i].ne0 * slots[i].ne1, 0.0f);
        }
        std::vector<float> result;
        const size_t rows = latents.size() / patch_size;
        result.reserve(rows * voxcpm2_graph::n_patch * voxcpm2_graph::dec_ratio);
        for (size_t first = 0; first < rows; first += wave_chunk) {
            const size_t n = std::min(wave_chunk, rows - first);
            std::vector<float> wave;
            voxcpm2_graph g(clip, shape, weights, stage::waveform, n);
            std::vector<clip_audio_input> ins{{"inp_feats", latents.data() + first * patch_size, n * patch_size * sizeof(float)}};
            std::vector<clip_audio_output> outs{{"out_audio", wave}};
            for (size_t i = 0; i < slots.size(); ++i) {
                ins.push_back({in_names[i].c_str(), state[i].data(), state[i].size() * sizeof(float)});
                outs.push_back({out_names[i].c_str(), state[i]});
            }
            clip_audio_generator_eval(clip, threads, g.build(), ins, outs);
            result.insert(result.end(), wave.begin(), wave.end());
        }
        return result;
    }
};

} // namespace

std::vector<float> mtmd_voxcpm2_speak(const char * path, const llama_model * model, llama_context * ctx,
        llama_model_params placement, bool use_gpu, llama_flash_attn_type flash_attn, const std::string & prompt,
        const std::string & reference, int max_frames, float temperature, uint32_t seed) {
    if (!std::isfinite(temperature)) {
        throw std::runtime_error("invalid VoxCPM2 temperature");
    }
    auto * arena = llama_model_ssd_weights(model);
    clip_context_params clip_args{};
    clip_args.ssd_services = arena ? llama_ssd_context_services(ctx) : nullptr;
    clip_args.flash_attn_type = static_cast<clip_flash_attn_type>(flash_attn);
    clip_set_generator_device(clip_args, use_gpu && (!arena || clip_args.ssd_services), placement.n_gpu_layers,
        llama_model_n_devices(model) > 0 ? llama_model_get_device(model, 0) : nullptr, nullptr,
        mtmd_ssd_projector_mode::model_device_generator);
    const int width = llama_model_n_embd_inp(model);
    const int threads = llama_n_threads(ctx);
    const bool clone = !reference.empty();
    int layers = 0;
    std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(
            clip_init_voxcpm2(path, clip_args, arena, width, clone, layers), clip_free);
    const voxcpm2_weights weights(clip.get(), layers, clone);
    speech_graphs graphs(clip.get(), weights, threads, width);
    if (!use_gpu) {
        placement.n_gpu_layers = 0;
    }
    llama_model_ptr res_model(mtmd_voxcpm2_load_residual(path, placement, arena));
    if (llama_model_n_embd_inp(res_model.get()) != width || llama_model_n_embd_out(model) != width) {
        throw std::runtime_error("VoxCPM2 residual, backbone and projector widths do not match");
    }
    const int ctx_len = std::min(int(llama_n_ctx_seq(ctx)), context_limit);
    auto params = llama_context_default_params();
    params.n_ctx = ctx_len;
    params.n_batch = params.n_ubatch = std::min(ctx_len, 64);
    params.n_threads = params.n_threads_batch = threads;
    params.flash_attn_type = flash_attn;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.no_perf = true;
    llama_context_ptr residual(llama_init_from_model(res_model.get(), params));
    if (!residual) {
        throw std::runtime_error("could not initialize the VoxCPM2 residual context");
    }
    const auto * vocab = llama_model_get_vocab(model);
    auto tokens = tokenize(vocab, prompt);
    const int n_text = tokens.size();
    tokens.push_back(marker(vocab, "<|audio_start|>"));
    const auto voice = clone ? graphs.encode_reference(reference) : std::vector<float>{};
    const int n_voice = voice.size() / width;
    if (n_voice + 2 * clone + int(tokens.size()) >= ctx_len) {
        throw std::runtime_error("VoxCPM2 prompt and reference leave no room for generation");
    }
    int pos = 0, res_pos = 0;
    const auto prefill = [&](const llama_token * tok, const float * embd, int count, bool keep_last) {
        const int chunk = std::min(int(llama_n_batch(ctx)), 64);
        for (int offset = 0; offset < count; offset += chunk) {
            const int n = std::min(chunk, count - offset);
            decode(ctx, pos, n, tok ? tok + offset : nullptr, embd ? embd + size_t(offset) * width : nullptr);
            const int reserve = keep_last && offset + n == count ? 1 : 0;
            if (n > reserve) {
                graphs.run_residual(residual.get(), res_pos, hidden_rows(ctx, width, n - reserve),
                        embd ? embd + size_t(offset) * width : nullptr, nullptr);
            }
            pos += n;
        }
    };
    if (clone) {
        const auto first = marker(vocab, "<|audio_prompt_start|>");
        prefill(&first, nullptr, 1, false);
        prefill(nullptr, voice.data(), n_voice, false);
        tokens.insert(tokens.begin(), marker(vocab, "<|audio_prompt_end|>"));
    }
    prefill(tokens.data(), nullptr, tokens.size(), true);
    const auto * h = llama_get_embeddings_ith(ctx, -1);
    if (!h) {
        throw std::runtime_error("VoxCPM2 backbone did not return a prompt embedding");
    }
    std::vector<float> hidden(h, h + width), latents, feedback;
    std::mt19937 rng(seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : seed);
    int frames = std::min({std::min(n_text, 681) * 6 + 10, 4096, ctx_len - pos + 1});
    if (max_frames > 0) {
        frames = std::min(frames, max_frames);
    }
    for (int frame = 0; frame < frames; ++frame) {
        std::vector<float> eos;
        auto fused = graphs.run_residual(residual.get(), res_pos, hidden,
                feedback.empty() ? nullptr : feedback.data(), &eos);
        std::copy(fused.begin() + width, fused.end(), fused.begin());
        const auto * r = llama_get_embeddings_ith(residual.get(), -1);
        if (!r) {
            throw std::runtime_error("VoxCPM2 residual did not return an embedding");
        }
        std::copy_n(r, width, fused.begin() + width);
        feedback = graphs.flow(fused, temperature >= 0.0f ? temperature : 1.0f, rng);
        latents.insert(latents.end(), graphs.condition.begin(), graphs.condition.end());
        if ((frame >= 3 && eos[0] > 0.0f) || frame + 1 == frames) {
            break;
        }
        decode(ctx, pos++, 1, nullptr, feedback.data());
        hidden = hidden_rows(ctx, width, 1);
    }
    return graphs.waveform(latents);
}
