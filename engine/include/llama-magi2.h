// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "llama-ssd.h"

#ifdef __cplusplus
extern "C" {
#endif

// Native conditioned MAGI-2 Preview denoiser. This API does not encode text
// or convert latents into media. Use the original Preview safetensors index.
struct llama_magi2_preview_session;
#define LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS 5120

struct llama_magi2_const_f32 {
    const float * data;
    size_t count;
};

struct llama_magi2_f32 {
    float * data;
    size_t count;
};

struct llama_magi2_preview_request {
    int32_t width, height, steps;
    int32_t cond_rows, uncond_rows;
    struct llama_magi2_const_f32 initial_video, initial_audio;
    struct llama_magi2_const_f32 cond_text, uncond_text; // [5120, respective row count], no padding
    struct llama_magi2_f32 result_video, result_audio;   // [48, video rows], [64, audio rows]
};

struct llama_magi2_preview_stats {
    uint64_t expert_calls, expert_reads, expert_read_bytes; // runtime-accounted read bytes
    uint64_t preparation_us, denoise_us;
    size_t peak_device_workspace_bytes; // graph, request and active staged block buffers, not process peak
};

enum llama_magi2_preview_status {
    LLAMA_MAGI2_PREVIEW_OK = 0,
    LLAMA_MAGI2_PREVIEW_ERROR = 1,
    LLAMA_MAGI2_PREVIEW_CANCELLED = 2,
};

// Called synchronously after a completed block; false cancels without
// publishing output tensors. The callback may not call back into this session.
typedef bool (*llama_magi2_preview_progress)(size_t step, int32_t layer, uint64_t wall_us, void * userdata);

// Report the verified checkpoint's planning facts and eligible native devices as UTF-8 JSON.
// The callback borrows the JSON bytes only until it returns. Tensor payloads are never loaded.
typedef void (*llama_magi2_preview_facts_sink)(const char * data, size_t length, void * userdata);
LLAMA_API bool llama_magi2_preview_facts(const char * manifest, int32_t width, int32_t height, int32_t steps,
    llama_magi2_preview_facts_sink sink, void * userdata, char * error, size_t error_size);
LLAMA_API bool llama_magi2_preview_facts_for_request(const char * manifest, int32_t width, int32_t height, int32_t steps,
    int32_t cond_rows, int32_t uncond_rows, llama_magi2_preview_facts_sink sink, void * userdata,
    char * error, size_t error_size);

// Copy host memory limits for the separately fitted GGUF text encoder. Free
// the returned encoder options with llama_ssd_options_free.
LLAMA_API struct llama_ssd_options * llama_magi2_preview_encoder_options(
    const struct llama_ssd_options * denoiser, char * error, size_t error_size);

// The reserve in a native caller's settings file, or -1 when unspecified.
LLAMA_API int32_t llama_magi2_preview_encoder_explicit_vram_reserve(const struct llama_ssd_options * settings);

// Set the fitted reserve on a GPU text context that supports the SSD VRAM setting.
LLAMA_API struct llama_ssd_options * llama_magi2_preview_encoder_gpu_options(
    const struct llama_ssd_options * settings, int32_t reserve_mib, char * error, size_t error_size);

// Use one device identified by its exact GGML name. An unavailable device
// or incompatible SSD GPU provider is an error, not a silent CPU downgrade.
// SSD settings are copied; the caller keeps ownership of the options object.
LLAMA_API struct llama_magi2_preview_session * llama_magi2_preview_open(
    const char * manifest, const char * exact_device, int32_t cpu_threads,
    const struct llama_ssd_options * options, char * error, size_t error_size);

struct llama_magi2_preview_dense_budget {
    uint64_t bytes;
    int32_t width, height, steps, cond_rows, uncond_rows;
};
// Describe the request before computing native dense placement. A zero byte
// limit uses the current device room. The limit is separate from the expert cache.
LLAMA_API struct llama_magi2_preview_session * llama_magi2_preview_open_budgeted(
    const char * manifest, const char * exact_device, int32_t cpu_threads,
    const struct llama_ssd_options * options, const struct llama_magi2_preview_dense_budget * budget,
    char * error, size_t error_size);
LLAMA_API void llama_magi2_preview_close(struct llama_magi2_preview_session * session);
// The caller keeps the optional CPU pool alive until the session is closed.
LLAMA_API bool llama_magi2_preview_set_threadpool(struct llama_magi2_preview_session * session,
    ggml_threadpool_t threadpool, char * error, size_t error_size);

// Counts are float elements, not bytes. This API represents the official
// Preview 10-second T2V geometry with caller-selected compatible resolution.
LLAMA_API bool llama_magi2_preview_latent_sizes(
    int32_t width, int32_t height, size_t * video, size_t * audio, char * error, size_t error_size);
LLAMA_API bool llama_magi2_preview_initialize_noise(
    int32_t width, int32_t height, uint64_t seed, struct llama_magi2_f32 video, struct llama_magi2_f32 audio,
    char * error, size_t error_size);

// Inputs and outputs are contiguous, disjoint and caller-owned for the
// duration of this synchronous call. A session processes one request at a time.
LLAMA_API enum llama_magi2_preview_status llama_magi2_preview_denoise(
    struct llama_magi2_preview_session * session, const struct llama_magi2_preview_request * request,
    struct llama_magi2_preview_stats * stats, llama_magi2_preview_progress progress, void * userdata,
    char * error, size_t error_size);

// Release the denoiser's weights, expert cache and graph buffers before
// admitting the media decoders. Further denoising requires a new session.
LLAMA_API bool llama_magi2_preview_begin_media(struct llama_magi2_preview_session * session,
    char * error, size_t error_size);

// Decode the Preview video latent with verified Turbo decoder weights on the
// same native session/scheduler. For the 10s geometry, output is 125 packed
// RGB8 frames (12.5 fps), exactly width*height*125*3 caller-owned bytes.
// This does not decode audio or encode a media container.
struct llama_magi2_preview_video_stats {
    uint64_t graph_wall_us, readback_us, stages;
    size_t peak_persistent_bytes, peak_graph_bytes;
};
LLAMA_API bool llama_magi2_preview_decode_video_rgb8(
    struct llama_magi2_preview_session * session, const char * turbo_manifest, int32_t width, int32_t height,
    struct llama_magi2_const_f32 denoised_video, uint8_t * rgb, size_t rgb_bytes,
    struct llama_magi2_preview_video_stats * stats, char * error, size_t error_size);

// Decode the paired 250-row audio latent with the original Stable Audio
// output graph on the same session. The caller supplies exactly 882000
// interleaved float samples: 441000 stereo frames at 44100 Hz.
// This returns raw PCM, not a media container.
struct llama_magi2_preview_audio_stats {
    uint64_t resident_load_us, graph_wall_us, readback_us, resample_us, stages;
    size_t peak_persistent_bytes, peak_graph_bytes;
};
LLAMA_API bool llama_magi2_preview_decode_audio_pcm(
    struct llama_magi2_preview_session * session, const char * audio_manifest,
    struct llama_magi2_const_f32 denoised_audio, struct llama_magi2_f32 stereo,
    struct llama_magi2_preview_audio_stats * stats, char * error, size_t error_size);

#ifdef __cplusplus
}
#endif
