// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 The ggml authors
#include "lfm3a-codec.h"

#include "clip.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {

int32_t sample_code(float * logits, int vocab, int codebook, const std::vector<int32_t> & history,
        const clip_lfm3a_generation & cfg, std::mt19937 & rng) {
    const size_t frames = history.size() / lfm3a_codebooks;
    if (cfg.penalty_repeat > 1.0f && cfg.penalty_last_n > 0) {
        std::vector<bool> seen(vocab, false);
        for (size_t i = frames - std::min(frames, size_t(cfg.penalty_last_n)); i < frames; ++i) {
            const int32_t code = history[i * lfm3a_codebooks + codebook];
            if (!seen[code]) {
                seen[code] = true;
                logits[code] = logits[code] > 0.0f ? logits[code] / cfg.penalty_repeat : logits[code] * cfg.penalty_repeat;
            }
        }
    }
    const auto * best = std::max_element(logits, logits + vocab);
    if (!std::isfinite(*best)) {
        throw std::runtime_error("LFM3 Audio depthformer returned no finite scores");
    }
    if (cfg.temperature <= 0.0f) {
        return best - logits;
    }
    float cutoff = -INFINITY;
    if (cfg.top_k > 0 && cfg.top_k < vocab) {
        std::vector<float> sorted(logits, logits + vocab);
        std::nth_element(sorted.begin(), sorted.begin() + cfg.top_k - 1, sorted.end(), std::greater<float>());
        cutoff = sorted[cfg.top_k - 1];
    }
    std::vector<double> weights(vocab);
    double total = 0.0;
    for (int i = 0; i < vocab; ++i) {
        weights[i] = logits[i] < cutoff ? 0.0 : std::exp(double(logits[i] - *best) / cfg.temperature);
        total += weights[i];
    }
    double draw = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * total;
    for (int i = 0; i < vocab; ++i) {
        draw -= weights[i];
        if (draw <= 0.0 && weights[i] > 0.0) {
            return i;
        }
    }
    return best - logits;
}

} // namespace

std::vector<float> mtmd_lfm3a_speak(const char * path, const llama_model * model, llama_context * ctx,
        bool use_gpu, llama_flash_attn_type flash_attention, const std::string & prompt,
        int max_frames, float temperature, int top_k, float repetition, int repetition_window, uint32_t seed) {
    clip_context_params pp = {};
    pp.flash_attn_type = static_cast<clip_flash_attn_type>(flash_attention);
    auto * weights = llama_model_ssd_weights(model);
    pp.ssd_services = weights ? llama_ssd_context_services(ctx) : nullptr;
    clip_set_generator_device(pp, use_gpu && (!weights || pp.ssd_services), 0,
        llama_model_n_devices(model) > 0 ? llama_model_get_device(model, 0) : nullptr, nullptr,
        mtmd_ssd_projector_mode::independent_generator);
    clip_lfm3a_generation cfg;
    std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(
        clip_init_lfm3a_generator(path, pp, weights, llama_model_n_embd_inp(model), cfg), clip_free);
    std::unique_ptr<mtmd_lfm3a_codec, decltype(&mtmd_lfm3a_codec_free)> codec(
        mtmd_lfm3a_codec_create(clip.get()), mtmd_lfm3a_codec_free);
    if (temperature >= 0.0f) cfg.temperature = temperature;
    if (top_k >= 0) cfg.top_k = top_k;
    if (repetition > 0.0f) cfg.penalty_repeat = repetition;
    if (repetition_window >= 0) cfg.penalty_last_n = repetition_window;

    if (prompt.empty() || prompt.size() > size_t(std::numeric_limits<int32_t>::max() - 16)) {
        throw std::runtime_error("invalid LFM3 Audio speech prompt size");
    }
    const auto * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(prompt.size() + 16);
    const int n_prompt = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), false, true);
    const int context = llama_n_ctx_seq(ctx);
    if (n_prompt <= 0 || n_prompt >= context) {
        throw std::runtime_error("LFM3 Audio speech prompt does not fit the backbone context");
    }
    const int threads = llama_n_threads(ctx);
    for (int pos = 0; pos < n_prompt;) {
        const int count = std::min(n_prompt - pos, int(llama_n_batch(ctx)));
        std::vector<int8_t> output(count, 0);
        output.back() = pos + count == n_prompt;
        llama_batch batch{count, tokens.data() + pos, nullptr, nullptr, nullptr, nullptr, output.data()};
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("LFM3 Audio speech prompt decode failed");
        }
        pos += count;
    }

    std::mt19937 rng(seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : seed);
    const int limit = max_frames > 0 ? std::min(max_frames, context - n_prompt) : context - n_prompt;
    std::vector<float> audio, logits, feedback;
    std::vector<int32_t> codes(lfm3a_codebooks), history;
    for (int frame = 0; frame < limit; ++frame) {
        const auto * hidden = llama_get_embeddings_ith(ctx, -1);
        if (!hidden) {
            throw std::runtime_error("LFM3 Audio speech backbone returned no hidden state");
        }
        std::array<int, lfm3a_codebooks> order;
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::fill(codes.begin(), codes.end(), -1);
        int entries = 0;
        for (int start = 0; start < lfm3a_codebooks; start += 4) {
            mtmd_lfm3a_code_step(codec.get(), threads, hidden, codes, logits);
            entries = logits.size() / lfm3a_codebooks;
            for (int i = start; i < start + 4; ++i) {
                const int book = order[i];
                codes[book] = sample_code(logits.data() + size_t(book) * entries, entries, book, history, cfg, rng);
            }
        }
        if (std::find(codes.begin(), codes.end(), entries - 1) != codes.end()) {
            break;
        }
        history.insert(history.end(), codes.begin(), codes.end());
        auto pcm = mtmd_lfm3a_decode(codec.get(), threads, codes);
        audio.insert(audio.end(), pcm.begin(), pcm.end());
        if (frame + 1 < limit) {
            mtmd_lfm3a_code_step(codec.get(), threads, nullptr, codes, feedback);
            llama_pos pos = n_prompt + frame;
            int8_t output = 1;
            llama_batch batch{1, nullptr, feedback.data(), &pos, nullptr, nullptr, &output};
            if (llama_decode(ctx, batch) != 0) {
                throw std::runtime_error("LFM3 Audio speech backbone decode failed");
            }
        }
    }
    if (audio.empty()) {
        throw std::runtime_error("LFM3 Audio generated no speech frames");
    }
    auto tail = mtmd_lfm3a_decode(codec.get(), threads, {});
    audio.insert(audio.end(), tail.begin(), tail.end());
    return audio;
}
