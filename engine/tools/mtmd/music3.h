// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama.h"
#include "mtmd.h"

#include <cstdint>
#include <string>
#include <vector>

constexpr int mtmd_music3_sample_rate = 44100;
constexpr int mtmd_music3_channels = 2;

MTMD_API std::vector<float> mtmd_music3_generate(const char * path, const llama_model * model, llama_context * ctx,
        bool use_gpu, llama_flash_attn_type flash_attn, const std::string & prompt, int max_frames,
        float temperature, float cfg_scale, int flow_steps, uint32_t seed);
