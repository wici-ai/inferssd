#pragma once

#include "ggml-backend.h"
#include "mtmd.h"
#include "../../src/llama-ext.h"

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

#define MTMD_INTERNAL_HEADER

struct clip_ctx;
struct clip_voxtral_rt_state;
struct ggml_ssd_weights;
namespace ssd { struct runtime_services; }

struct clip_image_size {
    int width;
    int height;
};

struct clip_image_f32;
struct clip_image_u8_batch;
struct clip_image_f32_batch;

enum clip_modality {
    CLIP_MODALITY_VISION,
    CLIP_MODALITY_AUDIO,
};

enum clip_flash_attn_type {
    CLIP_FLASH_ATTN_TYPE_AUTO     = -1,
    CLIP_FLASH_ATTN_TYPE_DISABLED = 0,
    CLIP_FLASH_ATTN_TYPE_ENABLED  = 1,
};

struct clip_context_params {
    bool use_gpu;
    enum clip_flash_attn_type flash_attn_type;
    int image_min_tokens;
    int image_max_tokens;
    bool warmup;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    const ssd::runtime_services * ssd_services = nullptr;
    ggml_backend_dev_t preferred_device = nullptr;
};

enum class mtmd_ssd_projector_mode {
    encoder,                    // Independent media encoder
    generator,                  // Requires backbone GPU layers
    independent_generator,      // Uses its own GPU even with a CPU backbone
    model_device_generator,     // Reuses a model device even with zero backbone GPU layers
};

inline void clip_set_generator_device(clip_context_params & params, bool gpu_requested,
        int32_t n_gpu_layers, ggml_backend_dev_t model_device, ggml_backend_dev_t meta_device,
        mtmd_ssd_projector_mode mode = mtmd_ssd_projector_mode::generator) {
    params.use_gpu = gpu_requested;
    params.preferred_device = model_device;
    if (mode == mtmd_ssd_projector_mode::generator) {
        params.use_gpu = gpu_requested && n_gpu_layers != 0 && model_device;
        if (params.use_gpu && ggml_backend_dev_type(model_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = meta_device;
        }
    } else if (mode == mtmd_ssd_projector_mode::model_device_generator) {
        params.use_gpu = gpu_requested && model_device;
    }
}

inline void clip_set_generator_device(clip_context_params & params, bool gpu_requested,
        const llama_model * model, const llama_model_params & placement) {
    clip_set_generator_device(params, gpu_requested, placement.n_gpu_layers,
        llama_model_n_devices(model) > 0 ? llama_model_get_device(model, 0) : nullptr,
        placement.devices ? placement.devices[0] : nullptr);
}

struct clip_init_result {
    struct clip_ctx * ctx_v; // vision context
    struct clip_ctx * ctx_a; // audio context
};

struct clip_init_result clip_init(const char * fname, struct clip_context_params ctx_params,
                                  struct ggml_ssd_weights * ssd_weights);

// Tiny-Voca audio generator, indexed in the same projection loader as input models.
struct clip_ctx * clip_init_tiny_voca(const char * fname, struct clip_context_params params,
                                    struct ggml_ssd_weights * weights);
struct clip_pockettts_info {
    std::string variant;
    std::string default_voice;
    bool has_speaker_encoder = false;
    int speaker_heads = 0;
    int speaker_layers = 0;
    float speaker_eps = 0.0f;
};
struct clip_ctx * clip_init_pockettts(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width, clip_pockettts_info & info);
struct clip_ctx * clip_init_moshi(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width);

struct clip_ctx * clip_init_qwen3tts(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width, bool & has_speaker);
struct clip_ctx * clip_init_fish_tts(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width, bool drama, bool speaker);
struct clip_ctx * clip_init_zonos3(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width, std::vector<std::string> & voices);
struct clip_ctx * clip_init_voxcpm2(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, bool speaker, int & layers);
struct clip_lfm3a_generation {
    float temperature = 0.4f;
    int top_k = 0;
    float penalty_repeat = 1.2f;
    int penalty_last_n = 64;
};
struct clip_ctx * clip_init_lfm3a_generator(const char * fname, clip_context_params params, ggml_ssd_weights * weights,
        int expected_width, clip_lfm3a_generation & sampling);
struct clip_ctx * clip_init_music_generator(const char * path, clip_context_params params, ggml_ssd_weights * weights,
        const std::string & generator, int expected_width);
struct clip_ctx * clip_init_kokoro(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width, std::string & default_voice);
struct clip_ctx * clip_init_chatterbox(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width);
struct clip_ctx * clip_init_soprano(const char * fname, struct clip_context_params params,
        struct ggml_ssd_weights * weights, int expected_width, int & layers, float & eps);
struct ggml_tensor * clip_audio_generator_tensor(const struct clip_ctx * ctx, const char * name);

struct clip_audio_input {
    const char * name;
    const void * data;
    size_t bytes;
};

struct clip_audio_output {
    const char * name;
    std::vector<float> & rows;
};

void clip_audio_generator_eval(struct clip_ctx * ctx, int n_threads, struct ggml_cgraph * graph,
        const std::vector<clip_audio_input> & inputs, const std::vector<clip_audio_output> & outputs);
ggml_backend_buffer_t clip_audio_generator_alloc_state(struct clip_ctx * ctx, struct ggml_context * tensors);
bool clip_tiny_voca_compute(struct clip_ctx * ctx, int n_threads, bool duration,
                           const std::vector<float> & rows, std::vector<float> & out);

void clip_free(struct clip_ctx * ctx);

size_t clip_embd_nbytes(const struct clip_ctx * ctx);
size_t clip_embd_nbytes_by_img(const struct clip_ctx * ctx, int img_w, int img_h);

int32_t clip_get_image_size (const struct clip_ctx * ctx);
int32_t clip_get_patch_size (const struct clip_ctx * ctx);
int32_t clip_get_hidden_size(const struct clip_ctx * ctx);

// TODO: should be enum, not string
const char * clip_patch_merge_type(const struct clip_ctx * ctx);

int clip_n_output_tokens(const struct clip_ctx * ctx, struct clip_image_f32 * img);

clip_voxtral_rt_state * clip_voxtral_rt_state_init(clip_ctx * ctx, int max_frames);
void clip_voxtral_rt_state_free(clip_voxtral_rt_state * state);
bool clip_voxtral_rt_encode(clip_ctx * ctx, int n_threads, const clip_image_f32_batch & batch,
                            clip_voxtral_rt_state & state, float * output);

// for M-RoPE, this will be the number of token positions in X and Y directions
// for other models, X will be the total number of tokens and Y will be 1
int clip_n_output_tokens_x(const struct clip_ctx * ctx, struct clip_image_f32 * img);
int clip_n_output_tokens_y(const struct clip_ctx * ctx, struct clip_image_f32 * img);

// this should be equal to the embedding dimension of the text model
int clip_n_mmproj_embd(const struct clip_ctx * ctx);

struct clip_image_size      * clip_image_size_init(void);
struct clip_image_u8        * clip_image_u8_init (void);
struct clip_image_f32       * clip_image_f32_init(void);
struct clip_image_f32_batch * clip_image_f32_batch_init(void); // only used by libllava

// nx, ny are the output image dimensions
unsigned char * clip_image_u8_get_data(struct clip_image_u8 * img, uint32_t * nx, uint32_t * ny);

void clip_image_size_free (struct clip_image_size * img_size);
void clip_image_u8_free (struct clip_image_u8  * img);
void clip_image_f32_free(struct clip_image_f32 * img);
void clip_image_u8_batch_free (struct clip_image_u8_batch  * batch);
void clip_image_f32_batch_free(struct clip_image_f32_batch * batch);

// use for accessing underlay data of clip_image_f32_batch
size_t clip_image_f32_batch_n_images(const struct clip_image_f32_batch * batch); // equivalent to batch->size()
size_t clip_image_f32_batch_nx(const struct clip_image_f32_batch * batch, int idx); // equivalent to batch[idx]->nx
size_t clip_image_f32_batch_ny(const struct clip_image_f32_batch * batch, int idx); // equivalent to batch[idx]->ny
struct clip_image_f32 * clip_image_f32_get_img(const struct clip_image_f32_batch * batch, int idx); // equivalent to batch[idx]->data

/**
 * Build image from pixels decoded by other libraries instead of stb_image.h for better performance.
 * The memory layout is RGBRGBRGB..., input buffer length must be 3*nx*ny bytes
 */
void clip_build_img_from_pixels(const unsigned char * rgb_pixels, int nx, int ny, struct clip_image_u8 * img);

struct ggml_tensor * clip_get_newline_tensor(const struct clip_ctx * ctx);

bool clip_image_encode      (struct clip_ctx * ctx, int n_threads, struct clip_image_f32 * img, float * vec);
bool clip_image_batch_encode(struct clip_ctx * ctx, int n_threads, const struct clip_image_f32_batch * imgs, float * vec);

int clip_is_minicpmv(const struct clip_ctx * ctx);
bool clip_is_glm(const struct clip_ctx * ctx);
bool clip_is_llava(const struct clip_ctx * ctx);
// note for contributor: this clip_is_(model) pattern is deprecated
//                       do NOT add new functions like this

bool clip_encode_float_image (struct clip_ctx * ctx, int n_threads, float * img, int h, int w, float * vec);

// use by audio input
void clip_image_f32_batch_add_mel(struct clip_image_f32_batch * batch, int n_mel, int n_frames, float * mel);

bool clip_has_vision_encoder(const struct clip_ctx * ctx);
bool clip_has_audio_encoder(const struct clip_ctx * ctx);
bool clip_has_whisper_encoder(const struct clip_ctx * ctx);
