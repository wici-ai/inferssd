// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mtmd.h"

#include <string>
#include <vector>

inline constexpr int voxcpm2_sample_rate = 48000;

MTMD_API std::vector<float> mtmd_voxcpm2_speak(const char * path, const llama_model * model, llama_context * ctx,
        llama_model_params placement, bool use_gpu, llama_flash_attn_type flash_attn, const std::string & prompt,
        const std::string & reference, int max_frames, float temperature, uint32_t seed);
