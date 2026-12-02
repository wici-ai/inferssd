#pragma once

#include "ggml.h"
#include "clip-model.h"

#include <cstdint>
#include <vector>
#include <string>

#define MTMD_INTERNAL_HEADER

struct mtmd_audio_mel {
    int n_len;
    int n_len_org;
    int n_mel;

    std::vector<float> data;
    int n_ctx = 0;
};

struct mtmd_audio_mel_filters {
    int32_t n_mel;
    int32_t n_fft;

    std::vector<float> data;
};

// cache for audio processing, each processor instance owns its own cache
struct mtmd_audio_cache;
void mtmd_audio_log_mel_frame(const mtmd_audio_cache & cache, const float * samples, int n_fft, int n_mel, float * out);

struct mtmd_audio_cache {
    std::vector<float> sin_vals;
    std::vector<float> cos_vals;

    std::vector<float> hann_window;

    mtmd_audio_mel_filters filters;

    void fill_sin_cos_table(uint32_t n);

    void fill_hann_window(uint32_t length, bool periodic);

    // Build mel filterbank matrix [n_mel × n_fft_bins] at runtime.
    // n_fft_bins must be (N_fft / 2 + 1). Example: if N_fft=512 -> n_fft_bins=257.
    void fill_mel_filterbank_matrix(int   n_mel,
                                    int   n_fft,
                                    int   sample_rate,               // e.g. 16000
                                    float fmin             = 0.0f,   // e.g. 0.0
                                    float fmax             = -1.0f,  // e.g. sr/2; pass -1 for auto
                                    bool  slaney_area_norm = true,
                                    float scale            = 1.0f,
                                    bool  use_htk          = false
    );
};

void mtmd_audio_fft(const mtmd_audio_cache & cache, float * in, int n, float * out);
void mtmd_audio_ifft(const mtmd_audio_cache & cache, float * in, int n, float * out);
void mtmd_audio_embd_pad_rows(std::vector<float> & embd, size_t n_tokens, size_t n_embd_row, size_t n_embd_out);
bool mtmd_audio_qwen3tts_log_mel(const std::vector<float> & pcm, int n_threads, mtmd_audio_mel & out);
bool mtmd_audio_chatterbox_reference(const std::vector<float> & pcm, bool multilingual, std::vector<mtmd_audio_mel> & output);
bool mtmd_audio_zonos3_fbank(const std::vector<float> & pcm, mtmd_audio_mel & out);

struct mtmd_audio_preprocessor {
    const clip_hparams & hparams;

    mtmd_audio_preprocessor(const clip_ctx * ctx): hparams(*clip_get_hparams(ctx)) {}

    virtual ~mtmd_audio_preprocessor() = default;
    virtual void initialize() = 0; // NOT thread-safe
    virtual bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) = 0;
};

struct mtmd_audio_preprocessor_whisper : mtmd_audio_preprocessor {
    mtmd_audio_preprocessor_whisper(const clip_ctx * ctx) : mtmd_audio_preprocessor(ctx) {}
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;

  private:
    mtmd_audio_cache cache;
};

struct mtmd_audio_preprocessor_dots3note : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;

private:
    mtmd_audio_cache cache;
};

struct mtmd_audio_preprocessor_mimo : mtmd_audio_preprocessor {
    explicit mtmd_audio_preprocessor_mimo(const clip_ctx * ctx, int n_threads = 4)
        : mtmd_audio_preprocessor(ctx), n_threads(n_threads) {}
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
private:
    int n_threads;
    mtmd_audio_cache cache;
    std::vector<float> windowed_dft;
};

struct mtmd_audio_preprocessor_higgs_audio : mtmd_audio_preprocessor_dots3note {
    using mtmd_audio_preprocessor_dots3note::mtmd_audio_preprocessor_dots3note;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
};

struct mtmd_audio_preprocessor_lfm3a : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;

private:
    mtmd_audio_cache cache;
};

struct mtmd_audio_preprocessor_qwen3a : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;

private:
    mtmd_audio_cache cache;
};

struct mtmd_audio_preprocessor_parakeet : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
protected:
    bool log_mel(const float * samples, size_t n_samples, mtmd_audio_mel & mel) const;
private:
    mtmd_audio_cache cache;
};

struct mtmd_audio_preprocessor_nemotron_transcribe : mtmd_audio_preprocessor_parakeet {
    using mtmd_audio_preprocessor_parakeet::mtmd_audio_preprocessor_parakeet;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
};

struct mtmd_audio_preprocessor_conformer : mtmd_audio_preprocessor {
    mtmd_audio_preprocessor_conformer(const clip_ctx * ctx) : mtmd_audio_preprocessor(ctx) {}
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;

  private:
    mtmd_audio_cache cache;
};

struct mtmd_audio_preprocessor_d1omni : mtmd_audio_preprocessor_conformer {
    using mtmd_audio_preprocessor_conformer::mtmd_audio_preprocessor_conformer;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
};

struct mtmd_audio_preprocessor_muse_spark : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override {}
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
};

struct mtmd_audio_preprocessor_vibevoice_asr : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override {}
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
};

struct mtmd_audio_preprocessor_granite_speech : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;

private:
    mtmd_audio_cache cache;
};

struct mtmd_audio_preprocessor_gemma4ua : mtmd_audio_preprocessor {
    using mtmd_audio_preprocessor::mtmd_audio_preprocessor;
    void initialize() override {}
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;
};

struct mtmd_audio_preprocessor_gemma4a : mtmd_audio_preprocessor {
    mtmd_audio_preprocessor_gemma4a(const clip_ctx * ctx) : mtmd_audio_preprocessor(ctx) {}
    void initialize() override;
    bool preprocess(const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) override;

  private:
    mtmd_audio_cache cache;
};

//
// zonos3 iSTFT head, streaming: 2 iSTFT branches, FIR mixer, 44160 -> 44100 Hz resampler
// ported from the reference ggml runtime (zac.cpp)
//
struct mtmd_audio_zonos3_synth {
    // mixer [2, fir_kernel], resample [rs_new, rs_orig + 2 * width]
    mtmd_audio_zonos3_synth(const std::vector<float> & mixer, const std::vector<float> & resample,
                            int n_fft0, int n_fft1, int hop, int rs_orig, int rs_new);

    // spec: n_cols frames of [log magnitude, phase] of each branch
    void push(const float * spec, int64_t n_cols, std::vector<float> & out);
    void flush(std::vector<float> & out);

  private:
    struct branch {
        int n_fft;
        mtmd_audio_cache   cache;
        std::vector<float> ola, env; // from ola_base on
        int64_t ola_base = 0;
        std::vector<float> mix_in;   // from mix_base on
        int64_t mix_avail = 0;
        std::vector<float> ifft_in, ifft_out;
    };

    void ola_finalize(branch & b, int64_t pf);
    void mix_emit(std::vector<float> & out);
    void resample(bool flush, std::vector<float> & out);

    branch br[2];
    std::vector<float> mixer;
    int     fir_kernel;
    int     hop;
    int64_t n_frames = 0;
    int64_t mix_base = 0;
    int64_t mix_next = 0;
    bool    done     = false;

    std::vector<float> rs_kernel;
    int     rs_orig, rs_new, rs_width;
    std::vector<float> rs_buf; // from rs_base on
    int64_t rs_base  = 0;
    int64_t rs_in    = 0;
    int64_t rs_block = 0;
};

//
// streaming ISTFT - converts spectrogram frames back to audio one frame at a time
//
struct mtmd_audio_streaming_istft {
    mtmd_audio_streaming_istft(int n_fft, int hop_length);

    // reset streaming state
    void reset();

    // process a single STFT frame (streaming)
    // frame_spectrum: [n_fft_bins x 2] interleaved real/imag
    // returns: up to hop_length samples
    std::vector<float> process_frame(const float * frame_spectrum);

    // flush remaining samples at end of stream
    std::vector<float> flush();

  private:
    int n_fft;
    int hop_length;
    int n_fft_bins;

    // Own cache for output processing
    mtmd_audio_cache cache;

    // Streaming state
    std::vector<float> overlap_buffer;
    std::vector<float> window_sum_buffer;
    int                padding_to_remove;

    // Working buffers for IFFT
    std::vector<float> ifft_in;
    std::vector<float> ifft_out;
};
