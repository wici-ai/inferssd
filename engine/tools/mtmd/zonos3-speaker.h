#pragma once

#include <vector>

struct clip_ctx;

std::vector<float> zonos3_encode_mect_speaker(clip_ctx * clip, int n_threads, int width, const std::vector<float> & pcm);
