#pragma once

#include "mtmd.h"

#include <cstdint>
#include <string>
#include <vector>

struct clip_ctx;
struct mtmd_lfm3a_codec;

constexpr int lfm3a_codebooks = 12;
constexpr int lfm3a_sample_rate = 24000;

MTMD_API mtmd_lfm3a_codec * mtmd_lfm3a_codec_create(clip_ctx * ctx);
MTMD_API void mtmd_lfm3a_codec_free(mtmd_lfm3a_codec * codec);
MTMD_API void mtmd_lfm3a_code_step(mtmd_lfm3a_codec * codec, int threads, const float * hidden,
        const std::vector<int32_t> & codes, std::vector<float> & output);
MTMD_API std::vector<float> mtmd_lfm3a_decode(mtmd_lfm3a_codec * codec, int threads, const std::vector<int32_t> & codes);

MTMD_API std::vector<float> mtmd_lfm3a_speak(const char * path, const llama_model * model, llama_context * ctx,
        bool use_gpu, llama_flash_attn_type flash_attention, const std::string & rendered_prompt,
        int max_frames, float temperature, int top_k, float repetition, int repetition_window, uint32_t seed);
