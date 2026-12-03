// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mtmd.h"

#include <functional>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_model_params;

constexpr int chatterbox_sample_rate = 24000;
MTMD_API std::vector<float> mtmd_chatterbox_speak(
        const char * path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu, bool flash_attn,
        const std::string & text, const std::string & voice, const std::string & language,
        const std::string & speaker_file, int max_tokens, uint32_t seed, const std::function<llama_token()> & sample);
