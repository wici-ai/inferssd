// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 The ggml authors
#include "zonos3.h"

#include "mtmd-audio-file.h"
#include "mtmd-zonos3-codec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>

namespace {

constexpr int n_codebooks = zonos3_codebooks;
constexpr int codebook_vocab = zonos3_head_size;
constexpr int code_eoa = zonos3_codebook_size;
constexpr int code_pad = code_eoa + 1;
constexpr int prefill_frames = 3;
constexpr int samples_per_frame = zonos3_samples_per_frame;
constexpr int frame_limit = 2000;
constexpr std::array<int32_t, n_codebooks> silence = { 1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337 };

llama_token condition_token(const llama_vocab * vocab, const std::string & piece) {
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        if (piece == llama_vocab_get_text(vocab, id)) {
            return id;
        }
    }
    throw std::runtime_error("ZONOS3 vocabulary is missing " + piece);
}

void decode(llama_context * ctx, llama_pos & pos, int width, int count, llama_token * tokens, float * embeddings) {
    if (count <= 0 || uint64_t(pos) + count > llama_n_ctx_seq(ctx)) {
        throw std::runtime_error("ZONOS3 prompt exceeds the model context");
    }
    llama_seq_id seq = 0;
    for (int offset = 0; offset < count; ) {
        const int n = std::min<int>(count - offset, llama_n_batch(ctx));
        std::vector<llama_pos> positions(n);
        std::vector<int32_t> n_sequences(n, 1);
        std::vector<llama_seq_id *> sequences(n, &seq);
        std::vector<int8_t> outputs(n, 0);
        for (int j = 0; j < n; ++j) {
            positions[j] = pos + j;
        }
        outputs.back() = offset + n == count;
        llama_batch batch{n, tokens ? tokens + offset : nullptr,
            embeddings ? embeddings + size_t(offset) * width : nullptr,
            positions.data(), n_sequences.data(), sequences.data(), outputs.data()};
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("ZONOS3 backbone decode failed");
        }
        pos += n;
        offset += n;
    }
}

// The reference samples each delayed codebook independently.
int32_t sample(const float * input, const std::vector<int32_t> & rows, int codebook,
        float temperature, std::mt19937 & rng) {
    constexpr int rep_codebooks = 6;
    constexpr int repetition_window = 96;
    constexpr float repetition_penalty = 2.4f;
    constexpr int top_k = 80;
    constexpr float top_p = 0.69f;

    std::vector<float> logits(input, input + codebook_vocab);
    logits[code_pad] = -INFINITY;
    if (codebook < rep_codebooks) {
        const size_t row_count = rows.size() / n_codebooks;
        const size_t first = row_count - std::min<size_t>(row_count - prefill_frames, repetition_window);
        std::array<bool, code_eoa> seen{};
        for (size_t row = first; row < row_count; ++row) {
            const int32_t code = rows[row * n_codebooks + codebook];
            if (code >= 0 && code < code_eoa && !seen[code]) {
                seen[code] = true;
                logits[code] = logits[code] > 0.0f ? logits[code] / repetition_penalty : logits[code] * repetition_penalty;
            }
        }
    }
    if (temperature <= 0.0f) {
        return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    for (auto & logit : logits) {
        logit /= temperature;
    }
    auto sorted = logits;
    std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(), std::greater<float>());
    const float cutoff = sorted[top_k - 1];
    std::vector<int32_t> ids;
    float maximum = -INFINITY;
    for (int32_t i = 0; i < codebook_vocab; ++i) {
        if (logits[i] >= cutoff && std::isfinite(logits[i])) {
            ids.push_back(i);
            maximum = std::max(maximum, logits[i]);
        }
    }
    if (ids.empty()) {
        throw std::runtime_error("ZONOS3 codebook returned no finite candidates");
    }

    std::vector<double> weights(ids.size());
    std::vector<size_t> order(ids.size());
    double total = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
        weights[i] = std::exp(double(logits[ids[i]] - maximum));
        total += weights[i];
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return weights[a] > weights[b]; });
    double before = 0.0;
    for (size_t i : order) {
        const double weight = weights[i];
        if (before > top_p * total) {
            weights[i] = 0.0;
        }
        before += weight;
    }
    double kept = 0.0;
    for (const double weight : weights) {
        kept += weight;
    }
    double draw = std::uniform_real_distribution<double>(0.0, kept)(rng);
    for (size_t i = 0; i < weights.size(); ++i) {
        draw -= weights[i];
        if (draw <= 0.0 && weights[i] > 0.0) {
            return ids[i];
        }
    }
    return ids[order.front()];
}

} // namespace

std::vector<float> mtmd_zonos3_speak(const char * projector_path, const llama_model * model,
        llama_context * ctx, const llama_model_params & placement, bool use_gpu, bool flash_attention,
        const std::string & text, const std::string & voice, const std::string & speaker_file,
        int max_frames, float temperature, uint32_t seed) {
    std::unique_ptr<mtmd_zonos3_codec, decltype(&mtmd_zonos3_codec_free)> codec(
            mtmd_zonos3_codec_init(projector_path, model, ctx, placement, use_gpu, flash_attention), mtmd_zonos3_codec_free);
    const int width = llama_model_n_embd(model);
    const auto * vocab = llama_model_get_vocab(model);
    llama_pos pos = 0;

    std::vector<float> voice_rows;
    if (speaker_file.empty()) {
        voice_rows = mtmd_zonos3_codec_voice(codec.get(), voice);
    } else {
        if (!voice.empty()) {
            throw std::runtime_error("choose one of --tts-voice and --tts-speaker-file for ZONOS3");
        }
        if (!mtmd_zonos3_codec_has_speaker(codec.get())) {
            throw std::runtime_error("the ZONOS3 projector does not contain a speaker encoder");
        }
        constexpr int speaker_rate = 16000;
        voice_rows = mtmd_zonos3_codec_speaker(codec.get(), mtmd_read_audio_file(speaker_file, speaker_rate, 60 * speaker_rate));
    }
    if (voice_rows.size() % width != 0 || (!speaker_file.empty() && voice_rows.empty())) {
        throw std::runtime_error("ZONOS3 speaker conditioning has an invalid shape");
    }
    if (!voice_rows.empty()) {
        decode(ctx, pos, width, voice_rows.size() / width, nullptr, voice_rows.data());
    }

    if (text.size() > INT32_MAX - 16) {
        throw std::runtime_error("ZONOS3 speech prompt is too long");
    }
    std::vector<llama_token> tokens = {condition_token(vocab, "<|loudness_unk|>"),
        condition_token(vocab, "<|fmax_unk|>"), condition_token(vocab, "<|speaking_rate_unk|>")};
    const size_t first_text = tokens.size();
    tokens.resize(first_text + text.size() + 16);
    const int count = llama_tokenize(vocab, text.data(), text.size(), tokens.data() + first_text,
            tokens.size() - first_text, true, false);
    if (count <= 2) {
        throw std::runtime_error("ZONOS3 requires an utterance after tokenization");
    }
    tokens.resize(first_text + count);
    decode(ctx, pos, width, tokens.size(), tokens.data(), nullptr);

    std::vector<int32_t> delayed;
    std::vector<float> silence_rows;
    for (int row = 0; row < prefill_frames; ++row) {
        std::vector<int32_t> codes(n_codebooks, code_pad);
        std::copy_n(silence.begin(), row + 1, codes.begin());
        auto row_embd = mtmd_zonos3_codec_embed(codec.get(), codes);
        if (row_embd.size() != size_t(width)) {
            throw std::runtime_error("ZONOS3 codec returned an invalid input row");
        }
        silence_rows.insert(silence_rows.end(), row_embd.begin(), row_embd.end());
        delayed.insert(delayed.end(), codes.begin(), codes.end());
    }
    decode(ctx, pos, width, prefill_frames, nullptr, silence_rows.data());

    std::mt19937 rng(seed == UINT32_MAX ? std::random_device{}() : seed);
    const int limit = max_frames > 0 ? std::min(max_frames, frame_limit) : frame_limit;
    const float temp = temperature < 0.0f ? 0.75f : temperature;
    int eos_row = -1;
    int countdown = 0;
    bool ended = false;
    for (int step = 0; step < limit; ++step) {
        const float * hidden = llama_get_embeddings_ith(ctx, -1);
        if (!hidden) {
            throw std::runtime_error("ZONOS3 backbone returned no hidden row");
        }
        const auto logits = mtmd_zonos3_codec_logits(codec.get(), hidden);
        if (logits.size() != n_codebooks * codebook_vocab) {
            throw std::runtime_error("ZONOS3 codebook returned an invalid result shape");
        }
        std::vector<int32_t> next(n_codebooks);
        for (int g = 0; g < n_codebooks; ++g) {
            next[g] = sample(logits.data() + g * codebook_vocab, delayed, g, temp, rng);
        }
        const int row = prefill_frames + step;
        int eoa = -1;
        for (int g = 0; g < n_codebooks; ++g) {
            if (g > row) {
                next[g] = code_pad;
            }
            if (next[g] == code_eoa) {
                eoa = g;
            }
        }
        delayed.insert(delayed.end(), next.begin(), next.end());
        if (eos_row < 0 && eoa >= 0) {
            eos_row = std::max(0, row - eoa);
            countdown = n_codebooks + 1;
        }
        if ((countdown > 0 && --countdown == 0) || step + 1 >= frame_limit || uint32_t(pos) >= llama_n_ctx_seq(ctx)) {
            ended = true;
            break;
        }
        auto row_embd = mtmd_zonos3_codec_embed(codec.get(), next);
        if (row_embd.size() != size_t(width)) {
            throw std::runtime_error("ZONOS3 codec returned an invalid input row");
        }
        decode(ctx, pos, width, 1, nullptr, row_embd.data());
    }

    const int n_rows = delayed.size() / n_codebooks;
    const int known = std::max(0, n_rows - n_codebooks + 1);
    const int frames = eos_row >= 0 ? std::min(known, eos_row) : known;
    std::vector<float> audio;
    size_t samples = 0;
    const float gain = 0.70794578f; // -3 dB
    const float knee = std::pow(10.0f, -1.0f / 20.0f);
    auto append_audio = [&](const std::vector<float> & pcm) {
        for (float value : pcm) {
            if (samples++ >= prefill_frames * samples_per_frame) {
                const float x = value * gain;
                const float magnitude = std::fabs(x);
                audio.push_back(magnitude <= knee ? x : std::copysign(
                        knee + (1.0f - knee) * std::tanh((magnitude - knee) / (1.0f - knee)), x));
            }
        }
    };
    for (int at = 0; at < frames; ) {
        const int n = std::min(64, frames - at);
        std::vector<int32_t> codes(n * n_codebooks);
        for (int f = 0; f < n; ++f) {
            for (int g = 0; g < n_codebooks; ++g) {
                codes[f * n_codebooks + g] = std::clamp(delayed[(at + f + g) * n_codebooks + g], 0, code_eoa - 1);
            }
        }
        append_audio(mtmd_zonos3_codec_decode(codec.get(), codes));
        at += n;
    }
    if (ended && frames > 0) {
        append_audio(mtmd_zonos3_codec_flush(codec.get()));
    }
    if (audio.empty() || !std::all_of(audio.begin(), audio.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("ZONOS3 produced no usable PCM audio");
    }
    return audio;
}
