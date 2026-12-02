#pragma once

#include "mtmd.h"

#include <functional>
#include <string>
#include <vector>

struct moshi_translation {
    std::vector<llama_token> tokens;
    std::vector<float> pcm;
};

MTMD_API moshi_translation mtmd_moshi_translate(const char * projector_path,
        const llama_model * model, llama_context * ctx, const llama_model_params & placement,
        bool use_gpu, bool flash_attention, const std::string & input_file, int max_frames,
        uint32_t seed, const std::function<llama_token()> & sample);
