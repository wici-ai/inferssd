// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mtmd.h"
#include "llama.h"

#include <functional>
#include <string>
#include <vector>

constexpr int soprano_sample_rate = 32000;

MTMD_API std::vector<float> mtmd_soprano_speak(const char * path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu, const std::string & text,
        int limit, const std::function<llama_token()> & sample);
