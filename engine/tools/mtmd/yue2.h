// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama.h"
#include "mtmd.h"
#include <string>
#include <vector>

// Prompt rendered with the checkpoint's tts chat template.
MTMD_API std::vector<float> mtmd_yue2_generate(const char * path, const llama_model * model, llama_context * ctx,
        llama_model_params placement, bool use_gpu, llama_flash_attn_type flash, const std::string & prompt,
        int max_tokens, float temperature, uint32_t seed, int flow_steps = 32, float cfg_scale = 0.0f);
