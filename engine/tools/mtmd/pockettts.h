// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mtmd.h"

#include <string>
#include <vector>

MTMD_API std::vector<float> mtmd_pockettts_speak(const char * projector_path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu, const std::string & text, const std::string & voice,
        const std::string & speaker_file, int max_frames, float temperature, uint32_t seed);
