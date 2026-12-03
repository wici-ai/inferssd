#pragma once

#include "mtmd.h"
#include "llama.h"

#include <functional>
#include <string>
#include <vector>

MTMD_API std::vector<float> mtmd_qwen3tts_speak(const char * projector_path, const llama_model * model,
        llama_context * ctx, const llama_model_params & placement, bool use_gpu, bool flash_attention,
        const std::string & text, const std::string & language, const std::string & speaker_file,
        const std::string & speaker_text,
        int max_frames, int top_k, float top_p, uint32_t seed, const std::function<llama_token()> & sample);

MTMD_API std::vector<float> mtmd_fish_tts_speak(const char * projector_path, const llama_model * model,
        llama_context * ctx, const llama_model_params & placement, bool use_gpu, bool flash_attention,
        bool drama, const std::string & text, const std::string & speaker_file, const std::string & speaker_text,
        int max_frames, float temperature, uint32_t seed);
