#pragma once

#include "mtmd.h"

#include <cstdint>
#include <string>
#include <vector>

struct mtmd_zonos3_codec;

inline constexpr int zonos3_codebooks = 10;
inline constexpr int zonos3_codebook_size = 4096;
inline constexpr int zonos3_head_size = zonos3_codebook_size + 2;
inline constexpr int zonos3_sample_rate = 44100;
inline constexpr int zonos3_samples_per_frame = 2940;

MTMD_API mtmd_zonos3_codec * mtmd_zonos3_codec_init(const char * path, const llama_model * model,
        llama_context * ctx, const llama_model_params & placement, bool use_gpu, bool flash_attention = false);
MTMD_API void mtmd_zonos3_codec_free(mtmd_zonos3_codec * codec);
MTMD_API const std::vector<std::string> & mtmd_zonos3_codec_voices(const mtmd_zonos3_codec * codec);
MTMD_API std::vector<float> mtmd_zonos3_codec_voice(const mtmd_zonos3_codec * codec, const std::string & name);
MTMD_API bool mtmd_zonos3_codec_has_speaker(const mtmd_zonos3_codec * codec);
// Accepts mono 16 kHz PCM, using up to the first 60 seconds.
MTMD_API std::vector<float> mtmd_zonos3_codec_speaker(const mtmd_zonos3_codec * codec, const std::vector<float> & pcm);
MTMD_API std::vector<float> mtmd_zonos3_codec_logits(const mtmd_zonos3_codec * codec, const float * hidden);
MTMD_API std::vector<float> mtmd_zonos3_codec_embed(const mtmd_zonos3_codec * codec, const std::vector<int32_t> & row);

// PCM is unscaled mono F32. Calls accept frame-major codes; -1 denotes an unknown residual code.
MTMD_API std::vector<float> mtmd_zonos3_codec_decode(mtmd_zonos3_codec * codec, const std::vector<int32_t> & frames);
MTMD_API std::vector<float> mtmd_zonos3_codec_flush(mtmd_zonos3_codec * codec);
