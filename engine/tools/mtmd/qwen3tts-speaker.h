#pragma once

#include <vector>

struct clip_ctx;

// Encodes a mono 24 kHz speaker reference as one row in the talker input space.
std::vector<float> qwen3tts_encode_speaker(clip_ctx * clip, int n_threads, const std::vector<float> & pcm);
