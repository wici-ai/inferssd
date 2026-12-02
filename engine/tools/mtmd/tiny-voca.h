#pragma once

#include "ggml.h"
#include "mtmd.h"

#include <random>
#include <string>
#include <vector>

struct mtmd_tiny_voca {
    ggml_tensor * dur_conv1_w = nullptr; // [3, n_embd, n_pred]
    ggml_tensor * dur_conv1_b = nullptr;
    ggml_tensor * dur_norm1_w = nullptr;
    ggml_tensor * dur_norm1_b = nullptr;
    ggml_tensor * dur_conv2_w = nullptr; // [3, n_pred, n_pred]
    ggml_tensor * dur_conv2_b = nullptr;
    ggml_tensor * dur_norm2_w = nullptr;
    ggml_tensor * dur_norm2_b = nullptr;
    ggml_tensor * dur_out_w   = nullptr; // [n_pred, 2]: log(1 + frames), pause logit
    ggml_tensor * dur_out_b   = nullptr;
    ggml_tensor * harm_w      = nullptr; // [n_embd, n_cep_causal + n_cep_anti + harm_steps]
    ggml_tensor * harm_b      = nullptr;
    ggml_tensor * noise_w     = nullptr; // [n_embd, n_noise_cep + noise_steps]
    ggml_tensor * noise_b     = nullptr;

    // unknown-word model of the phonemizer, run on the host by mtmd_gen_audio_g2p(): letters -> CMUdict phonemes
    // embedding (each letter takes n_slot positions), bidirectional GRU layers, CTC output read greedily
    struct g2p_gru {
        std::vector<float> w_ih; // [3 * n_hidden, n_in]: reset, update, new
        std::vector<float> w_hh; // [3 * n_hidden, n_hidden]
        std::vector<float> b_ih;
        std::vector<float> b_hh;
    };
    std::vector<float> g2p_embd;     // [n_letter + 1, n_width], row 0 unused
    std::vector<float> g2p_slot;     // [n_slot, n_width]
    std::vector<g2p_gru> g2p_layers; // forward, reverse, for each layer
    std::vector<float> g2p_out_w;    // [n_symbol + 1, 2 * n_hidden], output 0 is the CTC blank
    std::vector<float> g2p_out_b;
    int64_t g2p_n_width  = 0;
    int64_t g2p_n_hidden = 0;
};

struct mtmd_tiny_voca_graph {
    static constexpr int   n_prosody_layer  = 2;
    static constexpr int   n_acoustic_layer = 5;
    static constexpr int   n_max_frames     = 3000;
    static constexpr int   hop              = 256;  // samples per frame
    static constexpr int   n_cep_causal     = 80;
    static constexpr int   n_cep_anti       = 16;
    static constexpr int   n_noise_cep      = 32;
    static constexpr int   harm_fft         = 512;
    static constexpr int   harm_hop         = 128;
    static constexpr int   harm_steps       = hop / harm_hop;
    static constexpr int   noise_fft        = 256;
    static constexpr int   noise_hop        = 64;
    static constexpr int   noise_steps      = hop / noise_hop;
    static constexpr int   n_voc            = n_cep_causal + n_cep_anti + harm_steps + n_noise_cep + noise_steps;
    static constexpr float rope_theta       = 10000.0f;
    static constexpr float sample_rate      = 24000.0f;
    static constexpr float harmonic_limit   = 0.47f;  // highest harmonic, relative to the sample rate
    static constexpr float f0_ref           = 200.0f; // Hz, log F0 is predicted relative to it
    static constexpr float f0_min           = 50.0f;
    static constexpr float f0_max           = 600.0f;
    static constexpr float max_dur          = 400.0f; // frames per token before the speed

    // host: frame params [n_frames, n_voc] and F0 [n_frames] in Hz -> waveform [n_frames * hop]
    static void synth(const std::vector<float> & voc, const std::vector<float> & f0, std::mt19937 & rng, std::vector<float> & audio);

    // unknown-word model: letters (a-z and ') -> CMUdict phonemes separated by spaces, other characters are skipped
    static constexpr int n_g2p_slot   = 2;  // positions per letter
    static constexpr int n_g2p_letter = 27;
    static constexpr int n_g2p_symbol = 69;
    static std::string g2p(const mtmd_tiny_voca & tv, const std::string & word);

    static ggml_tensor * run(ggml_context * ctx, const mtmd_tiny_voca & weights, ggml_tensor * input, bool duration, float eps);
};

struct mtmd_tiny_voca_context;
MTMD_API mtmd_tiny_voca_context * mtmd_tiny_voca_init(const char * projector_path, const llama_model * model,
        llama_context * ctx, size_t budget, int threads, const llama_model_params & placement,
        bool projector_use_gpu);
MTMD_API void mtmd_tiny_voca_free(mtmd_tiny_voca_context * ctx);
MTMD_API std::string mtmd_tiny_voca_phonemize_word(const mtmd_tiny_voca_context * ctx, const std::string & word);
MTMD_API std::vector<float> mtmd_tiny_voca_speak(const mtmd_tiny_voca_context * ctx, const std::string & phonemes,
        const std::string & voice, float speed, uint32_t seed);
