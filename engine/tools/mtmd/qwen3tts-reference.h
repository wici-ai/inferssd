#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct clip_ctx;

inline constexpr size_t qwen3tts_reference_max_samples = 30 * 24000;

struct qwen3tts_reference {
    std::vector<float> talker_rows;
    std::vector<int32_t> codes; // frame-major, with the semantic code first
};

bool qwen3tts_has_reference_encoder(const clip_ctx * clip);
qwen3tts_reference qwen3tts_encode_reference(clip_ctx * clip, int n_threads, const std::vector<float> & pcm);
