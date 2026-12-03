#include "mtmd-audio.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "models/models.h"

#define _USE_MATH_DEFINES // for M_PI
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include <fstream>
#include <algorithm>
#include <functional>
#include <limits>

// some of the code here is copied from whisper.cpp

constexpr bool DEBUG = false;

void mtmd_audio_embd_pad_rows(std::vector<float> & embd, size_t n_tokens, size_t n_embd_row, size_t n_embd_out) {
    GGML_ASSERT(n_embd_row > 0 && n_embd_out >= n_embd_row);
    GGML_ASSERT(embd.size() == n_tokens * n_embd_row);
    if (n_tokens == 0 || n_embd_out == n_embd_row) {
        return;
    }

    embd.resize(n_tokens * n_embd_out);
    // Move the later rows first so their source data is still available.
    for (size_t i = n_tokens; i-- > 1;) {
        auto row = embd.begin() + i * n_embd_out;
        std::copy_backward(embd.begin() + i * n_embd_row, embd.begin() + (i + 1) * n_embd_row, row + n_embd_row);
        std::fill(row + n_embd_row, row + n_embd_out, 0.0f);
    }
    std::fill(embd.begin() + n_embd_row, embd.begin() + n_embd_out, 0.0f);
}

void mtmd_audio_cache::fill_sin_cos_table(uint32_t n) {
    sin_vals.resize(n);
    cos_vals.resize(n);
    for (uint32_t i = 0; i < n; i++) {
        double theta = (2 * M_PI * i) / n;
        sin_vals[i]  = sinf(theta);
        cos_vals[i]  = cosf(theta);
    }
}

void mtmd_audio_cache::fill_hann_window(uint32_t length, bool periodic) {
    hann_window.resize(length);
    int offset = periodic ? 0 : -1;
    for (uint32_t i = 0; i < length; i++) {
        hann_window[i] = 0.5 * (1.0 - cosf((2.0 * M_PI * i) / (length + offset)));
    }
}

void mtmd_audio_cache::fill_mel_filterbank_matrix(int   n_mel,
                                                  int   n_fft,
                                                  int   sample_rate,
                                                  float fmin,
                                                  float fmax,
                                                  bool  slaney_area_norm,
                                                  float scale,
                                                  bool  use_htk) {
    GGML_ASSERT(n_mel > 0 && n_fft > 1);
    if (fmax <= 0.0f) {
        fmax = 0.5f * sample_rate;
    }

    std::function<double(double)> hz_to_mel;
    std::function<double(double)> mel_to_hz;

    if (use_htk) {
        hz_to_mel = [](const double f_hz) -> double {
            return 2595.0 * log10(1.0 + f_hz / 700.0);
        };
        mel_to_hz = [](const double m) -> double {
            return 700.0 * (pow(10.0, m / 2595.0) - 1.0);
        };
    } else {
        // Slaney scale (matches librosa default)
        const double min_log_hz  = 1000.0;
        const double lin_slope   = 3 / 200.;
        const double min_log_mel = min_log_hz * lin_slope;
        const double log_step    = log(6.4) / 27.0;
        hz_to_mel = [min_log_hz, lin_slope, log_step, min_log_mel](const double f_hz) -> double {
            return (f_hz < min_log_hz) ? f_hz * lin_slope : min_log_mel + log(f_hz / min_log_hz) / log_step;
        };
        mel_to_hz = [min_log_hz, lin_slope, log_step, min_log_mel](const double m) -> double {
            return (m < min_log_mel) ? m / lin_slope : min_log_hz * exp((m - min_log_mel) * log_step);
        };
    }

    // infer N_fft from n_fft_bins
    const double bin_hz_step = double(sample_rate) / double(n_fft);

    // mel grid: n_mel + 2 edges
    const double        m_lo = hz_to_mel(fmin);
    const double        m_hi = hz_to_mel(fmax);
    std::vector<double> mel_pts(n_mel + 2);
    for (int i = 0; i < n_mel + 2; ++i) {
        mel_pts[i] = m_lo + (m_hi - m_lo) * (double(i) / (n_mel + 1));
    }

    // convert to Hz
    std::vector<double> hz_pts(n_mel + 2);
    for (int i = 0; i < n_mel + 2; ++i) {
        hz_pts[i] = mel_to_hz(mel_pts[i]);
    }

    const int n_fft_bins = n_fft / 2 + 1;

    // filterbank
    std::vector<float> out(n_mel * n_fft_bins, 0);
    for (int m = 0; m < n_mel; ++m) {
        const double f_left   = hz_pts[m];
        const double f_center = hz_pts[m + 1];
        const double f_right  = hz_pts[m + 2];

        const double denom_l = std::max(1e-30, f_center - f_left);
        const double denom_r = std::max(1e-30, f_right - f_center);
        const double enorm   = slaney_area_norm ? (2.0 / std::max(1e-30, f_right - f_left)) : 1.0;

        for (int k = 0; k < n_fft_bins; ++k) {
            const double f = k * bin_hz_step;
            double       w = 0.0;
            if (f >= f_left && f <= f_center) {
                w = (f - f_left) / denom_l;
            } else if (f > f_center && f <= f_right) {
                w = (f_right - f) / denom_r;
            }
            out[size_t(m) * size_t(n_fft_bins) + size_t(k)] = float(w * enorm * scale);
        }
    }

    filters.n_mel = n_mel;
    filters.n_fft = n_fft;
    filters.data  = std::move(out);

    if (DEBUG) {  // debug
        for (size_t i = 0; i < filters.data.size(); ++i) {
            if (filters.data[i] != 0.0f) {
                printf("filters[%zu] = %f\n", i, filters.data[i] * 1000.0f);
            }
        }
    }
}

// Unified DFT implementation for both forward and inverse transforms
// Template parameters:
//   Inverse: false = DFT with exp(-2πi·k·n/N), no scaling
//            true  = IDFT with exp(+2πi·k·n/N), scales by 1/N
//   RealInput: true = input is real-valued (stride 1), avoids imaginary computations
//              false = input is complex-valued (interleaved real/imag, stride 2)
template <bool Inverse, bool RealInput>
static void dft_impl(const mtmd_audio_cache & cache, const float * in, int N, float * out) {
    const int n_sin_cos_vals = cache.sin_vals.size();
    const int sin_cos_step   = n_sin_cos_vals / N;

    constexpr float sign  = Inverse ? 1.0f : -1.0f;
    const float     scale = Inverse ? (1.0f / N) : 1.0f;

    for (int k = 0; k < N; k++) {
        float re = 0;
        float im = 0;

        for (int n = 0; n < N; n++) {
            int   idx     = (k * n * sin_cos_step) % n_sin_cos_vals;
            float cos_val = cache.cos_vals[idx];
            float sin_val = cache.sin_vals[idx];

            if constexpr (RealInput) {
                // Real input: in_im = 0, simplifies to:
                // re += in_re * cos_val
                // im += sign * in_re * sin_val
                float in_re = in[n];
                re += in_re * cos_val;
                im += sign * in_re * sin_val;
            } else {
                float in_re = in[n * 2 + 0];
                float in_im = in[n * 2 + 1];
                // (a + bi) * (cos + sign*i*sin) = (a*cos - sign*b*sin) + (sign*a*sin + b*cos)i
                re += in_re * cos_val - sign * in_im * sin_val;
                im += sign * in_re * sin_val + in_im * cos_val;
            }
        }

        out[k * 2 + 0] = re * scale;
        out[k * 2 + 1] = im * scale;
    }
}

// Cooley-Tukey FFT/IFFT unified implementation
// Template parameters:
//   Inverse: false = FFT with exp(-2πi·k/N), no scaling
//            true  = IFFT with exp(+2πi·k/N), scales by 0.5 at each level
//   RealInput: true = input is real-valued (stride 1)
//              false = input is complex-valued (interleaved real/imag, stride 2)
template <bool Inverse, bool RealInput>
static void fft_impl(const mtmd_audio_cache & cache, float * in, int N, float * out) {
    GGML_ASSERT(N > 0);
    const int n_sin_cos_vals = cache.sin_vals.size();

    if (N == 1) {
        out[0] = in[0];
        if constexpr (RealInput) {
            out[1] = 0.0f;
        } else {
            out[1] = in[1];
        }
        return;
    }

    const int half_N = N / 2;
    if (N - half_N * 2 == 1) {
        // Odd N: fall back to DFT
        dft_impl<Inverse, RealInput>(cache, in, N, out);
        return;
    }

    // Split into even and odd
    if constexpr (RealInput) {
        // Real input: stride is 1, copy only real values
        float * even = in + N;
        for (int i = 0; i < half_N; ++i) {
            even[i] = in[2 * i];
        }
        float * even_fft = out + 2 * N;
        fft_impl<Inverse, true>(cache, even, half_N, even_fft);

        float * odd = even;
        for (int i = 0; i < half_N; ++i) {
            odd[i] = in[2 * i + 1];
        }
        float * odd_fft = even_fft + N;
        fft_impl<Inverse, true>(cache, odd, half_N, odd_fft);
    } else {
        // Complex input: stride is 2, copy complex pairs
        float * even = in + N * 2;
        for (int i = 0; i < half_N; ++i) {
            even[i * 2 + 0] = in[2 * i * 2 + 0];
            even[i * 2 + 1] = in[2 * i * 2 + 1];
        }
        float * even_fft = out + 2 * N;
        fft_impl<Inverse, false>(cache, even, half_N, even_fft);

        float * odd = even;
        for (int i = 0; i < half_N; ++i) {
            odd[i * 2 + 0] = in[(2 * i + 1) * 2 + 0];
            odd[i * 2 + 1] = in[(2 * i + 1) * 2 + 1];
        }
        float * odd_fft = even_fft + N;
        fft_impl<Inverse, false>(cache, odd, half_N, odd_fft);
    }

    float * even_fft = out + 2 * N;
    float * odd_fft  = even_fft + N;

    const int sin_cos_step = n_sin_cos_vals / N;

    constexpr float sign  = Inverse ? 1.0f : -1.0f;
    constexpr float scale = Inverse ? 0.5f : 1.0f;

    for (int k = 0; k < half_N; k++) {
        int   idx = k * sin_cos_step;  // t = 2*M_PI*k/N
        float re  = cache.cos_vals[idx];
        float im  = sign * cache.sin_vals[idx];

        float re_odd = odd_fft[2 * k + 0];
        float im_odd = odd_fft[2 * k + 1];

        out[2 * k + 0] = scale * (even_fft[2 * k + 0] + re * re_odd - im * im_odd);
        out[2 * k + 1] = scale * (even_fft[2 * k + 1] + re * im_odd + im * re_odd);

        out[2 * (k + half_N) + 0] = scale * (even_fft[2 * k + 0] - re * re_odd + im * im_odd);
        out[2 * (k + half_N) + 1] = scale * (even_fft[2 * k + 1] - re * im_odd - im * re_odd);
    }
}

// Forward FFT for real input (used by mel spectrogram)
void mtmd_audio_fft(const mtmd_audio_cache & cache, float * in, int N, float * out) {
    fft_impl<false, true>(cache, in, N, out);
}

// Inverse FFT for complex input
void mtmd_audio_ifft(const mtmd_audio_cache & cache, float * in, int N, float * out) {
    fft_impl<true, false>(cache, in, N, out);
}

struct filter_params {
    int32_t n_mel;
    int32_t n_fft_bins;
    int32_t hann_window_size;
    int32_t hop_length;
    int32_t sample_rate;
    bool    no_padding      = false;
    bool    center_padding  = false;
    float   preemph         = 0.f;
    bool    use_natural_log = false;
    bool    norm_per_feature = false;
    bool    use_magnitude   = false;  // |X| instead of |X|^2
    bool    mel_add_floor   = false;
    float   mel_floor       = 5.960464477539063e-08f;
};

static void log_mel_spectrogram_worker_thread(int                        ith,
                                              const float *              hann,
                                              const std::vector<float> & samples,
                                              int                        n_samples,
                                              int                        frame_size,
                                              int                        frame_step,
                                              int                        n_threads,
                                              const filter_params &      params,
                                              const mtmd_audio_cache &   cache,
                                              mtmd_audio_mel &           out) {
    std::vector<float> fft_in(frame_size * 2, 0.0);
    std::vector<float> fft_out(frame_size * 2 * 2 * 2);

    int n_fft_bins = params.n_fft_bins;
    int i = ith;

    const auto & filters = cache.filters;

    // make sure n_fft == 1 + (WHISPER_N_FFT / 2), bin_0 to bin_nyquist
    GGML_ASSERT(n_fft_bins == 1 + (frame_size / 2));
    GGML_ASSERT(cache.sin_vals.size() == cache.cos_vals.size());
    // calculate FFT only when fft_in are not all zero
    for (; i < std::min(n_samples / frame_step + 1, out.n_len); i += n_threads) {
        const int offset = i * frame_step;

        // apply Hann window (~10% faster)
        for (int j = 0; j < std::min(frame_size, n_samples - offset); j++) {
            fft_in[j] = hann[j] * samples[offset + j];
        }

        // fill the rest with zeros
        if (n_samples - offset < frame_size) {
            std::fill(fft_in.begin() + (n_samples - offset), fft_in.end(), 0.0);
        }

        // FFT
        mtmd_audio_fft(cache, fft_in.data(), frame_size, fft_out.data());

        // Calculate modulus^2 (power) or modulus (magnitude)
        for (int j = 0; j < n_fft_bins; j++) {
            float power = (fft_out[2 * j + 0] * fft_out[2 * j + 0] + fft_out[2 * j + 1] * fft_out[2 * j + 1]);
            fft_out[j] = params.use_magnitude ? sqrtf(power) : power;
        }

        // mel spectrogram
        for (int j = 0; j < out.n_mel; j++) {
            double sum = 0.0;
            // unroll loop (suggested by GH user @lunixbochs)
            int k = 0;
            for (k = 0; k < n_fft_bins - 3; k += 4) {
                size_t idx = size_t(j) * size_t(n_fft_bins) + size_t(k);
                sum +=
                        fft_out[k + 0] * filters.data[idx + 0] +
                        fft_out[k + 1] * filters.data[idx + 1] +
                        fft_out[k + 2] * filters.data[idx + 2] +
                        fft_out[k + 3] * filters.data[idx + 3];
            }
            // handle n_fft remainder
            for (; k < n_fft_bins; k++) {
                sum += fft_out[k] * filters.data[j * n_fft_bins + k];
            }
            sum = params.mel_add_floor ? sum + params.mel_floor : std::max(sum, (double)params.mel_floor);
            sum = params.use_natural_log
                ? log(sum)
                : log10(sum);
            out.data[j * out.n_len + i] = sum;
        }
    }

    // Otherwise fft_out are all zero
    double sum = params.use_natural_log ? log(1e-10) : log10(1e-10);
    for (; i < out.n_len; i += n_threads) {
        for (int j = 0; j < out.n_mel; j++) {
            out.data[j * out.n_len + i] = sum;
        }
    }
}

// ref: https://github.com/openai/whisper/blob/main/whisper/audio.py#L110-L157
static bool log_mel_spectrogram(
        const float * samples,
        const int     n_samples_in,
        const int     n_threads,
        const filter_params & params,
        const mtmd_audio_cache & cache,
        mtmd_audio_mel & out) {
    //const int64_t t_start_us = ggml_time_us();

    out.n_len_org = n_samples_in;
    int n_samples = n_samples_in;

    // Hann window
    const float * hann       = cache.hann_window.data();
    const int     frame_size = (params.n_fft_bins - 1) * 2;
    const int     frame_step = params.hop_length;

    // Padding
    std::vector<float> samples_padded;
    if (params.no_padding) {
        // no padding, use samples as-is
        samples_padded = std::vector<float>(samples, samples + n_samples);
        samples = samples_padded.data();
        n_samples = samples_padded.size();
    } else if (params.center_padding) {
        const auto pad_amount = frame_size / 2;
        samples_padded = std::vector<float>(n_samples + 2 * pad_amount, 0);
        std::copy(samples, samples + n_samples, samples_padded.data() + pad_amount);
        samples = samples_padded.data();
        n_samples = samples_padded.size();
    } else {
        // existing padding logic
        int64_t stage_1_pad = params.sample_rate * 30;
        int64_t stage_2_pad = frame_size / 2;
        samples_padded.resize(n_samples + stage_1_pad + stage_2_pad * 2);
        std::copy(samples, samples + n_samples, samples_padded.begin() + stage_2_pad);
        // pad 30 seconds of zeros at the end of audio (480,000 samples) + reflective pad 200 samples at the end of audio
        std::fill(samples_padded.begin() + n_samples + stage_2_pad, samples_padded.begin() + n_samples + stage_1_pad + 2 * stage_2_pad, 0);
        // reflective pad 200 samples at the beginning of audio
        if (n_samples < stage_2_pad + 1) {
            // TODO: Handle short audio differently or return error
            return false;
        }
        std::reverse_copy(samples + 1, samples + 1 + stage_2_pad, samples_padded.begin());
    }

    // preemphasis
    if (params.preemph) {
        const int   pad_amount = frame_size / 2;
        const float preemph = 0.97f;
        float       prev = samples_padded[pad_amount];
        for (int i = pad_amount + 1; i + pad_amount < n_samples; ++i) {
            float cur = samples_padded[i];
            samples_padded[i] = cur - preemph * prev;
            prev = cur;
        }
    }

    // pad hann window if it's smaller than frame_size
    // TODO: probably unnecessary here? (or better doing it in g_cache?)
    std::vector<float> hann_window_padded;
    if (params.hann_window_size < frame_size) {
        hann_window_padded.resize(frame_size);
        const int padding = (frame_size - params.hann_window_size) / 2;
        std::copy(hann, hann + params.hann_window_size, &hann_window_padded[padding]);
        hann = hann_window_padded.data();
    }


    GGML_ASSERT(params.n_fft_bins > 0);
    GGML_ASSERT(params.hop_length > 0);
    out.n_mel = params.n_mel;
    out.n_len = (n_samples - frame_size) / frame_step + 1;
    // TODO: handle these checks better
    if (out.n_mel > 0 && (unsigned long)out.n_len > SIZE_MAX / out.n_mel) {
        LOG_ERR("%s: size overflow\n", __func__);
        return false;
    }
    if (n_samples < frame_size) {
        LOG_ERR("%s: not enough samples after padding\n", __func__);
        return false;
    }
    out.data.resize(size_t(out.n_mel) * out.n_len);

    {
        std::vector<std::thread> workers(n_threads - 1);
        for (int iw = 0; iw < n_threads - 1; ++iw) {
            workers[iw] =
                std::thread(log_mel_spectrogram_worker_thread, iw + 1, hann, std::cref(samples_padded), n_samples,
                            frame_size, frame_step, n_threads, std::cref(params), std::cref(cache), std::ref(out));
        }

        // main thread
        log_mel_spectrogram_worker_thread(0, hann, samples_padded, n_samples, frame_size, frame_step, n_threads, params,
                                          cache, out);
        for (int iw = 0; iw < n_threads - 1; ++iw) {
            workers[iw].join();
        }
    }

    const int effective_n_len = n_samples_in / frame_step;
    if (params.norm_per_feature) {
        GGML_ASSERT(effective_n_len > 1);
        for (int i = 0; i < out.n_mel; i++) {
            double mean = 0;
            for (int j = 0; j < effective_n_len; ++j) {
                mean += out.data[i * out.n_len + j];
            }
            mean /= effective_n_len;

            double var = 0.0;
            for (int j = 0; j < effective_n_len; ++j) {
                const double value = out.data[i * out.n_len + j] - mean;
                var += value * value;
            }
            var /= effective_n_len - 1;  // unbiased
            const double mstd = std::sqrt(var + 1e-5);

            for (int j = 0; j < effective_n_len; ++j) {
                auto &value = out.data[i * out.n_len + j];
                value        = (value - mean) / mstd;
            }

            // pad the rest with zeros
            for (int j = effective_n_len; j < out.n_len; ++j) {
                out.data[i * out.n_len + j] = 0.0;
            }
        }
    } else if (!params.no_padding) {
        // Whisper-style clamping and normalization (NOT used by Gemma4)
        double mmax = -1e20;
        for (int i = 0; i < out.n_mel*out.n_len; i++) {
            if (out.data[i] > mmax) {
                mmax = out.data[i];
            }
        }

        mmax -= 8.0;

        for (int i = 0; i < out.n_mel*out.n_len; i++) {
            if (out.data[i] < mmax) {
                out.data[i] = mmax;
            }
            out.data[i] = (out.data[i] + 4.0)/4.0;
        }
    }

    // Dump log_mel_spectrogram
    if (DEBUG) {
        std::ofstream outFile("log_mel_spectrogram.json");
        outFile << "[";
        for (uint64_t i = 0; i < out.data.size() - 1; i++) {
            outFile << out.data[i] << ", ";
        }
        outFile << out.data[out.data.size() - 1] << "]";
        outFile.close();
    }

    return true;
}

//
// mtmd_audio_preprocessor_whisper
//

bool mtmd_audio_qwen3tts_log_mel(const std::vector<float> & pcm, int n_threads, mtmd_audio_mel & out) {
    constexpr int sample_rate = 24000;
    constexpr int n_fft = 1024;
    constexpr int n_mel = 128;
    constexpr int hop = 256;
    constexpr int pad = (n_fft - hop) / 2;
    if (pcm.size() < n_fft || pcm.size() > std::numeric_limits<int>::max() - 2 * pad ||
            !std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::isfinite(value); })) {
        return false;
    }

    // Center-free STFT, with reflection padding outside the FFT.
    std::vector<float> padded(pcm.size() + 2 * pad);
    std::reverse_copy(pcm.begin() + 1, pcm.begin() + 1 + pad, padded.begin());
    std::copy(pcm.begin(), pcm.end(), padded.begin() + pad);
    std::reverse_copy(pcm.end() - 1 - pad, pcm.end() - 1, padded.begin() + pad + pcm.size());

    mtmd_audio_cache cache;
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
    cache.fill_mel_filterbank_matrix(n_mel, n_fft, sample_rate);
    filter_params filter = {n_mel, n_fft / 2 + 1, n_fft, hop, sample_rate};
    filter.no_padding = true;
    filter.use_natural_log = true;
    filter.use_magnitude = true;
    filter.mel_floor = 1e-5f;
    return log_mel_spectrogram(padded.data(), int(padded.size()), std::clamp(n_threads, 1, 4), filter, cache, out);
}

void mtmd_audio_preprocessor_whisper::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);
}

bool mtmd_audio_preprocessor_whisper::preprocess(const float *                 samples,
                                                 size_t                        n_samples,
                                                 std::vector<mtmd_audio_mel> & output) {
    if (n_samples == 0) {
        // empty audio
        return false;
    }

    std::vector<float> smpl;
    // if input is too short, pad with zeros
    // this is to avoid potential issues with stage1/2 padding in log_mel_spectrogram
    // TODO: maybe handle this better
    size_t min_samples = (size_t) hparams.audio_sample_rate * (hparams.audio_chunk_len + 1);  // +1 second margin
    if (n_samples < min_samples) {
        smpl.resize(min_samples, 0.0f);
        std::memcpy(smpl.data(), samples, n_samples * sizeof(float));
        samples   = smpl.data();
        n_samples = smpl.size();
    }

    filter_params params;
    params.n_mel            = hparams.n_mel_bins;
    params.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    params.hann_window_size = hparams.audio_window_len;
    params.hop_length       = hparams.audio_hop_len;
    params.sample_rate      = hparams.audio_sample_rate;
    params.center_padding   = false;
    params.preemph          = 0.0f;  // disabled
    params.use_natural_log  = false;
    params.norm_per_feature = false;

    // make sure the cache is initialized
    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    mtmd_audio_mel out_full;
    bool           ok = log_mel_spectrogram(samples, n_samples,
                                            4,  // n_threads
                                            params, cache, out_full);
    if (!ok) {
        return false;
    }

    // because the cgraph in clip.cpp only accepts 3000 frames each, we need to split the mel
    // we always expect the mel to have 3000 silent frames at the end
    if (DEBUG) {
        printf("output: n_mel = %d, n_len = %d\n", out_full.n_mel, out_full.n_len);
    }
    const size_t frames_per_chunk = 3000;
    GGML_ASSERT((size_t) out_full.n_len > frames_per_chunk);
    for (size_t off = 0; off < (size_t) out_full.n_len; off += frames_per_chunk) {
        int n_len = std::min(frames_per_chunk, (size_t) out_full.n_len - off);
        if ((size_t) n_len < frames_per_chunk) {
            break;  // last incomplete chunk will always be a padded chunk, safe to ignore
        }

        mtmd_audio_mel out_chunk;
        out_chunk.n_len     = n_len;
        out_chunk.n_mel     = out_full.n_mel;
        out_chunk.n_len_org = out_full.n_mel;  // unused
        out_chunk.data.reserve(out_chunk.n_mel * out_chunk.n_len);

        for (int i = 0; i < out_full.n_mel; i++) {
            auto src = out_full.data.begin() + i * out_full.n_len + off;
            out_chunk.data.insert(out_chunk.data.end(), src, src + frames_per_chunk);
        }

        output.push_back(std::move(out_chunk));
    }

    return true;
}

//
// mtmd_audio_preprocessor_conformer
//

// mtmd_audio_preprocessor_dots3note
//
// Matches Dots3NoteFeatureExtractor: the waveform is split into audio_chunk_len chunks and each chunk gets
// its own whisper-style log-mel (center=True, log10 + (max-8)/4). Only sample_length//hop frames
// per chunk are valid; the reference masks everything beyond them, so we emit exactly that many.
//

void mtmd_audio_preprocessor_dots3note::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);
}

bool mtmd_audio_preprocessor_dots3note::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    if (!samples || n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    const int    pad           = hparams.audio_n_fft / 2; // center=True padding
    const int    hop           = hparams.audio_hop_len;
    const size_t chunk_samples = (size_t) hparams.audio_chunk_len * hparams.audio_sample_rate;

    filter_params mel_config = {hparams.n_mel_bins, 1 + hparams.audio_n_fft / 2, hparams.audio_window_len,
                                hparams.audio_hop_len, hparams.audio_sample_rate};
    mel_config.no_padding = true;

    for (size_t start = 0; start < n_samples; start += chunk_samples) {
        const size_t n_chunk = std::min(chunk_samples, n_samples - start);
        const float * chunk  = samples + start;

        const int64_t n_valid = n_chunk / hop;
        if (n_valid == 0) {
            continue; // sub-hop tail, contributes no frames
        }

        // reflect-pad the start; the reference zero-pads partial chunks to the chunk length before the STFT,
        // so a partial chunk sees zeros past its end while a full chunk reflects its own tail
        std::vector<float> padded(n_chunk + 2 * pad, 0.0f);
        for (int i = 0; i < pad; i++) {
            int src = pad - i;
            padded[i] = (src < (int) n_chunk) ? chunk[src] : 0.0f;
        }
        std::copy(chunk, chunk + n_chunk, padded.begin() + pad);
        if (n_chunk == chunk_samples) {
            for (int i = 0; i < pad; i++) {
                int src = (int) n_chunk - 2 - i;
                padded[n_chunk + pad + i] = (src >= 0) ? chunk[src] : 0.0f;
            }
        }

        mtmd_audio_mel mel_full;
        if (!log_mel_spectrogram(padded.data(), (int) padded.size(), 4, mel_config, cache, mel_full)) {
            return false;
        }
        GGML_ASSERT(mel_full.n_len >= n_valid);

        // per-chunk whisper-style normalization, then keep only the valid frames
        mtmd_audio_mel out;
        out.n_mel     = mel_full.n_mel;
        out.n_len     = n_valid;
        out.n_len_org = n_valid;
        out.data.resize((size_t) out.n_mel * (size_t) out.n_len);

        double mmax = -1e20;
        for (int64_t m = 0; m < out.n_mel; m++) {
            for (int64_t t = 0; t < n_valid; t++) {
                mmax = std::max(mmax, (double) mel_full.data[(size_t) m * mel_full.n_len + t]);
            }
        }
        mmax -= 8.0;
        for (int64_t m = 0; m < out.n_mel; m++) {
            for (int64_t t = 0; t < n_valid; t++) {
                const double v = std::max((double) mel_full.data[(size_t) m * mel_full.n_len + t], mmax);
                out.data[(size_t) m * n_valid + t] = (float) ((v + 4.0) / 4.0);
            }
        }

        output.push_back(std::move(out));
    }
    return !output.empty();
}

bool mtmd_audio_preprocessor_higgs_audio::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    const size_t initial_size = output.size();
    if (!mtmd_audio_preprocessor_dots3note::preprocess(samples, n_samples, output)) {
        return false;
    }
    // The first 1–2 mel frames alone cannot yield a token after stride-2 convolution and pooling.
    if (output.size() > initial_size && output.back().n_len < 3) {
        output.pop_back();
    }
    return output.size() > initial_size;
}

void mtmd_audio_preprocessor_lfm3a::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);
}

bool mtmd_audio_preprocessor_lfm3a::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    if (!samples || n_samples == 0) {
        return false;
    }
    const size_t win = hparams.audio_window_len;
    const size_t hop = hparams.audio_hop_len;
    // Right-pad only to the final complete STFT frame.
    const size_t n_padded = n_samples <= win ? win : n_samples + (hop - (n_samples - win) % hop) % hop;
    if (n_padded > size_t(std::numeric_limits<int>::max())) {
        return false;
    }
    std::vector<float> padded(samples, samples + n_samples);
    padded.resize(n_padded, 0.0f);

    filter_params params = {hparams.n_mel_bins, 1 + hparams.audio_n_fft / 2, hparams.audio_window_len,
                            hparams.audio_hop_len, hparams.audio_sample_rate};
    params.no_padding = true;
    params.mel_floor = 1e-12f;
    mtmd_audio_mel mel;
    if (!log_mel_spectrogram(padded.data(), int(padded.size()), 4, params, cache, mel)) {
        return false;
    }
    for (float & value : mel.data) {
        value = (value + 4.0f) / 4.0f;
    }
    output.push_back(std::move(mel));
    return true;
}

void mtmd_audio_preprocessor_qwen3a::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);
}

bool mtmd_audio_preprocessor_qwen3a::preprocess(const float * samples, size_t n_samples,
                                               std::vector<mtmd_audio_mel> & output) {
    const int pad = hparams.audio_n_fft / 2;
    if (n_samples == 0 || n_samples > size_t(std::numeric_limits<int>::max() - 2 * pad)) {
        return false;
    }

    // The Qwen extractor centers the STFT with reflection and drops the last frame.
    std::vector<float> padded(n_samples + 2 * pad, 0.0f);
    const int count = int(n_samples);
    for (int i = 0; i < pad; ++i) {
        const int front = pad - i;
        const int back = count - 2 - i;
        padded[i] = front < count ? samples[front] : 0.0f;
        padded[n_samples + pad + i] = back >= 0 ? samples[back] : 0.0f;
    }
    std::copy_n(samples, n_samples, padded.begin() + pad);

    filter_params params = {hparams.n_mel_bins, 1 + hparams.audio_n_fft / 2, hparams.audio_window_len,
                            hparams.audio_hop_len, hparams.audio_sample_rate};
    params.no_padding = true;
    params.mel_floor = 1e-10f;

    mtmd_audio_mel mel;
    if (!log_mel_spectrogram(padded.data(), int(padded.size()), 4, params, cache, mel)) {
        return false;
    }
    const int n_frames = std::max(1, mel.n_len - 1);
    float max_value = -std::numeric_limits<float>::infinity();
    for (int bin = 0; bin < mel.n_mel; ++bin) {
        const float * row = mel.data.data() + size_t(bin) * mel.n_len;
        max_value = std::max(max_value, *std::max_element(row, row + n_frames));
    }
    const double floor_value = double(max_value) - 8.0;

    for (int off = 0; off < n_frames; off += clip_graph_qwen3a::inference_window) {
        mtmd_audio_mel chunk;
        chunk.n_len = std::min<int>(clip_graph_qwen3a::inference_window, n_frames - off);
        chunk.n_len_org = chunk.n_len;
        chunk.n_mel = mel.n_mel;
        chunk.data.resize(size_t(chunk.n_mel) * chunk.n_len);
        for (int bin = 0; bin < chunk.n_mel; ++bin) {
            const float * row = mel.data.data() + size_t(bin) * mel.n_len + off;
            std::transform(row, row + chunk.n_len, chunk.data.begin() + size_t(bin) * chunk.n_len,
                           [floor_value](float value) { return (std::max(double(value), floor_value) + 4.0) / 4.0; });
        }
        output.push_back(std::move(chunk));
    }
    return true;
}

void mtmd_audio_preprocessor_parakeet::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.filters.n_mel = hparams.n_mel_bins;
    cache.filters.n_fft = hparams.audio_n_fft / 2 + 1;
    cache.filters.data = hparams.audio_mel_filters;
    cache.hann_window = hparams.audio_window;
}

bool mtmd_audio_preprocessor_parakeet::log_mel(
        const float * samples, size_t n_samples, mtmd_audio_mel & mel) const {
    const size_t pad = hparams.audio_n_fft / 2;
    if (!samples || n_samples == 0 || n_samples > size_t(INT32_MAX) - 2 * pad) {
        return false;
    }

    // Preemphasize the recording before padding both ends with silence.
    std::vector<float> padded(n_samples + 2 * pad, 0.0f);
    padded[pad] = samples[0];
    for (size_t i = 1; i < n_samples; ++i) {
        padded[pad + i] = samples[i] - 0.97f * samples[i - 1];
    }

    filter_params params {};
    params.n_mel = hparams.n_mel_bins;
    params.n_fft_bins = cache.filters.n_fft;
    params.hann_window_size = hparams.audio_window_len;
    params.hop_length = hparams.audio_hop_len;
    params.sample_rate = hparams.audio_sample_rate;
    params.no_padding = true;
    params.use_natural_log = true;
    params.mel_add_floor = true;

    if (!log_mel_spectrogram(padded.data(), int(padded.size()), 2, params, cache, mel)) {
        return false;
    }
    mel.n_len_org = mel.n_len;

    return true;
}

bool mtmd_audio_preprocessor_parakeet::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    mtmd_audio_mel mel;
    if (!log_mel(samples, n_samples, mel)) {
        return false;
    }
    const int frames = std::clamp(int(n_samples / hparams.audio_hop_len), 1, mel.n_len);
    for (int bin = 0; bin < mel.n_mel; ++bin) {
        float * features = mel.data.data() + size_t(bin) * mel.n_len;
        double sum = 0.0;
        for (int i = 0; i < frames; ++i) {
            sum += features[i];
        }
        const double mean = sum / frames;
        double variance = 0.0;
        for (int i = 0; i < frames; ++i) {
            const double delta = features[i] - mean;
            variance += delta * delta;
        }
        const double denominator = std::sqrt(variance / std::max(1, frames - 1)) + 1e-5;
        for (int i = 0; i < mel.n_len; ++i) {
            features[i] = float((features[i] - mean) / denominator);
        }
    }

    output.clear();
    output.push_back(std::move(mel));
    return true;
}

bool mtmd_audio_preprocessor_nemotron_transcribe::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    mtmd_audio_mel mel;
    if (n_samples < size_t(hparams.audio_n_fft) || !log_mel(samples, n_samples, mel)) {
        return false;
    }
    const size_t frames = n_samples / hparams.audio_hop_len;
    for (int bin = 1; bin < mel.n_mel; ++bin) {
        const float * src = mel.data.data() + size_t(bin) * mel.n_len;
        // Compact away the centered-FFT padding before ASR normalization.
        std::memmove(mel.data.data() + bin * frames, src, frames * sizeof(float));
    }
    mel.n_len_org = mel.n_len = frames;
    mel.data.resize(mel.n_mel * frames);
    output.clear();
    output.emplace_back(std::move(mel));
    return true;
}

bool mtmd_audio_preprocessor_d1omni::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    if (!samples || n_samples == 0) {
        return false;
    }
    const size_t n_max = 30 * hparams.audio_sample_rate;
    const size_t n_min = hparams.audio_sample_rate / 2;

    std::vector<float> buf(samples, samples + std::min(n_samples, n_max));
    buf.resize(std::max(buf.size(), n_min), 0.0f);

    if (!mtmd_audio_preprocessor_conformer::preprocess(buf.data(), buf.size(), output)) {
        return false;
    }

    // the encoder reads one frame per hop, not the extra frame of the centre padding (NeMo: seq_len)
    const int64_t n_frames = buf.size() / hparams.audio_hop_len;
    for (auto & mel : output) {
        if (mel.n_len <= n_frames) {
            continue;
        }
        std::vector<float> data((size_t) mel.n_mel * n_frames);
        for (int64_t j = 0; j < mel.n_mel; ++j) {
            std::copy_n(mel.data.begin() + (size_t) j * mel.n_len, n_frames, data.begin() + (size_t) j * n_frames);
        }
        mel.n_len = n_frames;
        mel.data  = std::move(data);
    }
    return true;
}

void mtmd_audio_preprocessor_conformer::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate);
}

bool mtmd_audio_preprocessor_conformer::preprocess(const float *                 samples,
                                                   size_t                        n_samples,
                                                   std::vector<mtmd_audio_mel> & output) {
    // empty audio
    if (n_samples == 0) {
        return false;
    }

    filter_params params;
    params.n_mel            = hparams.n_mel_bins;
    params.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    params.hann_window_size = hparams.audio_window_len;
    params.hop_length       = hparams.audio_hop_len;
    params.sample_rate      = hparams.audio_sample_rate;
    params.center_padding   = true;
    params.preemph          = 0.97f;
    params.use_natural_log  = true;
    params.norm_per_feature = true;

    // make sure the cache is initialized
    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    mtmd_audio_mel out_full;
    bool           ok = log_mel_spectrogram(samples, n_samples,
                                            4,  // n_threads
                                            params, cache, out_full);
    if (!ok) {
        return false;
    }

    output.push_back(std::move(out_full));
    return true;
}

bool mtmd_audio_preprocessor_gemma4ua::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    const size_t frame_size = hparams.n_mel_bins;
    if (!samples || n_samples == 0 || n_samples > size_t(INT32_MAX)) {
        return false;
    }

    const size_t n_frames = (n_samples + frame_size - 1) / frame_size;
    mtmd_audio_mel mel;
    mel.n_len = n_frames;
    mel.n_len_org = n_frames;
    mel.n_mel = frame_size;
    // The graph transposes from frame index first to sample index first.
    mel.data.resize(n_frames * frame_size);
    for (size_t i = 0; i < n_samples; ++i) {
        mel.data[(i % frame_size) * n_frames + i / frame_size] = samples[i];
    }
    output.clear();
    output.push_back(std::move(mel));
    return true;
}

void mtmd_audio_preprocessor_mimo::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(
        hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate,
        0.0f, hparams.audio_sample_rate / 2.0f,
        /*slaney_area_norm=*/ false,
        /*scale=*/ 1.0f,
        /*use_htk=*/ true
    );
    const int width = hparams.audio_n_fft;
    const int bins = 1 + width / 2;
    windowed_dft.resize(size_t(2) * bins * width);
    for (int k = 0; k < bins; ++k) {
        for (int j = 0; j < width; ++j) {
            const size_t angle = (size_t(k) * j) % width;
            windowed_dft[size_t(k) * width + j] = cache.hann_window[j] * cache.cos_vals[angle];
            windowed_dft[size_t(k + bins) * width + j] = cache.hann_window[j] * cache.sin_vals[angle];
        }
    }
}

bool mtmd_audio_preprocessor_mimo::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    if (!samples || n_samples == 0 || n_samples > size_t(INT32_MAX - hparams.audio_n_fft)) {
        return false;
    }
    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    const int pad = hparams.audio_n_fft / 2;

    std::vector<float> padded(n_samples + 2 * pad, 0.0f);
    for (int i = 0; i < pad; i++) {
        int src = pad - i;
        padded[i] = (src < (int)n_samples) ? samples[src] : 0.0f;
    }
    std::copy(samples, samples + n_samples, padded.begin() + pad);
    for (int i = 0; i < pad; i++) {
        int src = (int)n_samples - 2 - i;
        padded[n_samples + pad + i] = (src >= 0) ? samples[src] : 0.0f;
    }

    const int width = hparams.audio_n_fft;
    const int bins = 1 + width / 2;
    const int hop = hparams.audio_hop_len;
    mtmd_audio_mel mel{};
    mel.n_len_org = int(padded.size());
    mel.n_len = 1 + int(n_samples) / hop;
    mel.n_mel = hparams.n_mel_bins;
    if (mel.n_len < 3) {
        return false;
    }
    mel.data.resize(size_t(mel.n_mel) * mel.n_len);

    // Tokenization permits concurrent calls on one projector. Each request owns
    // its CPU execution state while sharing the read-only filter and DFT weights.
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!backend) {
        return false;
    }
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (set_threads) {
        set_threads(backend.get(), std::max(1, n_threads));
    }
    constexpr int block_rows = 256;
    for (int off = 0; off < mel.n_len; off += block_rows) {
        const int rows = std::min(block_rows, mel.n_len - off);
        ggml_context_ptr meta(ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true}));
        auto * ctx = meta.get();
        std::vector<float> frames(size_t(rows) * width);
        for (int i = 0; i < rows; ++i) {
            std::copy_n(padded.data() + size_t(off + i) * hop, width, frames.data() + size_t(i) * width);
        }
        auto * windows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
        auto * dft = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 2 * bins);
        auto * filters = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bins, mel.n_mel);
        auto * spectrum = ggml_sqr(ctx, ggml_mul_mat(ctx, dft, windows));
        auto * real = ggml_view_2d(ctx, spectrum, bins, rows, spectrum->nb[1], 0);
        auto * imag = ggml_view_2d(ctx, spectrum, bins, rows, spectrum->nb[1], size_t(bins) * sizeof(float));
        auto * magnitude = ggml_sqrt(ctx, ggml_add(ctx, real, imag));
        auto * values = ggml_log(ctx, ggml_clamp(ctx, ggml_mul_mat(ctx, magnitude, filters), 1e-7f, std::numeric_limits<float>::max()));
        auto * graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, values);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
        if (!buffer) {
            return false;
        }
        ggml_backend_tensor_set(windows, frames.data(), 0, ggml_nbytes(windows));
        ggml_backend_tensor_set(dft, windowed_dft.data(), 0, ggml_nbytes(dft));
        ggml_backend_tensor_set(filters, cache.filters.data.data(), 0, ggml_nbytes(filters));
        if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        for (int m = 0; m < mel.n_mel; ++m) {
            ggml_backend_tensor_get(values, mel.data.data() + size_t(m) * mel.n_len + off, m * values->nb[1], size_t(rows) * sizeof(float));
        }
    }
    output.clear();
    output.push_back(std::move(mel));
    return true;
}

bool mtmd_audio_preprocessor_muse_spark::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    if (!samples || n_samples == 0 || n_samples > INT32_MAX) {
        return false;
    }
    const int64_t hop = hparams.audio_samples_per_token;
    const int64_t padded = (int64_t(n_samples) + hop - 1) / hop * hop;
    if (padded > INT32_MAX) {
        return false;
    }

    output.clear();
    auto & pcm = output.emplace_back();
    pcm.n_len = int(padded);
    pcm.n_len_org = int(n_samples);
    pcm.n_mel = 1;
    pcm.data.assign(samples, samples + n_samples);
    pcm.data.resize(padded, 0.0f);
    return true;
}

//
// mtmd_audio_preprocessor_vibevoice_asr
//
// VibeVoice operates on a normalized waveform with overlapped context for each independent encoder pass.
bool mtmd_audio_preprocessor_vibevoice_asr::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    if (!samples || n_samples == 0 || n_samples > size_t(INT32_MAX)) {
        return false;
    }
    const int64_t hop = hparams.audio_samples_per_token;
    const int64_t n_ctx = hparams.audio_n_ctx;
    const int64_t chunk = int64_t(hparams.audio_chunk_len) * hparams.audio_sample_rate / hop * hop;
    const int64_t padded = (int64_t(n_samples) + hop - 1) / hop * hop;
    GGML_ASSERT(chunk > 0 && n_ctx % hop == 0);

    double sum_sq = 0.0;
    double peak = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        const double sample = samples[i];
        sum_sq += sample * sample;
        peak = std::max(peak, std::abs(sample));
    }
    const double rms = std::max(std::sqrt(sum_sq / n_samples), std::pow(10.0, -50.0 / 20.0));
    double gain = std::pow(10.0, -25.0 / 20.0) / (rms + 1e-6);
    if (peak * gain > 1.0) {
        gain /= peak * gain + 1e-6;
    }

    output.clear();
    for (int64_t start = 0; start < padded; start += chunk) {
        const int64_t begin = std::max<int64_t>(0, start - n_ctx);
        const int64_t end = std::min(padded, start + chunk);
        mtmd_audio_mel mel;
        mel.n_len = end - begin;
        mel.n_len_org = mel.n_len;
        mel.n_mel = 1;
        mel.n_ctx = start - begin;
        mel.data.resize(mel.n_len);
        for (int64_t i = begin; i < std::min<int64_t>(n_samples, end); ++i) {
            mel.data[i - begin] = samples[i] * gain;
        }
        output.push_back(std::move(mel));
    }
    return true;
}

//
// mtmd_audio_preprocessor_granite_speech
//

void mtmd_audio_preprocessor_granite_speech::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);
    cache.fill_hann_window(hparams.audio_window_len, true);
    cache.fill_mel_filterbank_matrix(
        hparams.n_mel_bins / 2, hparams.audio_n_fft, hparams.audio_sample_rate,
        0.0f, -1.0f, false, 1.0f, true);
}

bool mtmd_audio_preprocessor_granite_speech::preprocess(
        const float * samples, size_t n_samples, std::vector<mtmd_audio_mel> & output) {
    filter_params mel_config;
    mel_config.n_mel            = hparams.n_mel_bins / 2;
    mel_config.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    mel_config.hann_window_size = hparams.audio_window_len;
    mel_config.hop_length       = hparams.audio_hop_len;
    mel_config.sample_rate      = hparams.audio_sample_rate;
    mel_config.no_padding       = true;
    mel_config.mel_floor        = 1e-10f;

    if (!samples || n_samples == 0 || n_samples > size_t(INT32_MAX - hparams.audio_n_fft)) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    const int n_fft = hparams.audio_n_fft;
    const int pad   = n_fft / 2;

    // reflect padding
    const int n_padded = (int)n_samples + 2 * pad;
    std::vector<float> padded(n_padded, 0.0f);
    std::copy(samples, samples + n_samples, padded.data() + pad);
    for (int i = 0; i < pad; i++) {
        int src = i + 1;
        if (src >= (int)n_samples) {
            src = (int)n_samples - 1;
        }
        padded[pad - 1 - i] = samples[src];
    }
    for (int i = 0; i < pad; i++) {
        int src = (int)n_samples - 2 - i;
        if (src < 0) {
            src = 0;
        }
        padded[pad + (int)n_samples + i] = samples[src];
    }

    mtmd_audio_mel mel;
    if (!log_mel_spectrogram(padded.data(), n_padded, 2, mel_config, cache, mel)) {
        return false;
    }

    double mmax = -1e20;
    const size_t mel_size = (size_t)mel.n_mel * (size_t)mel.n_len;
    for (size_t i = 0; i < mel_size; i++) {
        if (mel.data[i] > mmax) {
            mmax = mel.data[i];
        }
    }
    mmax -= 8.0;

    for (size_t i = 0; i < mel_size; i++) {
        if (mel.data[i] < mmax) {
            mel.data[i] = mmax;
        }
        mel.data[i] = (mel.data[i] + 4.0) / 4.0;
    }

    int64_t n_frames = mel.n_len;
    if (n_frames % 2 == 1) {
        n_frames--;
    }
    if (n_frames == 0) { return false; }
    const int64_t n_mel     = mel.n_mel;
    const int64_t n_stacked = n_frames / 2;

    mtmd_audio_mel stacked;
    stacked.n_mel     = 2 * n_mel;
    stacked.n_len     = n_stacked;
    stacked.n_len_org = (int64_t)n_samples;
    stacked.data.resize((size_t)2 * (size_t)n_mel * (size_t)n_stacked);

    for (int64_t t = 0; t < n_stacked; t++) {
        for (int64_t m = 0; m < n_mel; m++) {
            stacked.data[(size_t)m * n_stacked + t] = mel.data[(size_t)m * mel.n_len + 2 * t];
            stacked.data[(size_t)(m + n_mel) * n_stacked + t] = mel.data[(size_t)m * mel.n_len + 2 * t + 1];
        }
    }

    output.push_back(std::move(stacked));
    return true;
}

//
// mtmd_audio_preprocessor_gemma4a
//

void mtmd_audio_preprocessor_gemma4a::initialize() {
    cache.fill_sin_cos_table(hparams.audio_n_fft);

    // Standard periodic Hann window, zero-padded to FFT size
    cache.hann_window.assign(hparams.audio_n_fft, 0.0f);
    for (uint32_t i = 0; i < (uint32_t)hparams.audio_window_len; i++) {
        cache.hann_window[i] = 0.5f - 0.5f * cosf((2.0f * (float)M_PI * i) / hparams.audio_window_len);
    }

    // HTK mel scale, no Slaney area normalization
    cache.fill_mel_filterbank_matrix(
        hparams.n_mel_bins, hparams.audio_n_fft, hparams.audio_sample_rate,
        0.0f, hparams.audio_sample_rate / 2.0f,
        /*slaney_area_norm=*/ false,
        /*scale=*/ 1.0f,
        /*use_htk=*/ true
    );
}

bool mtmd_audio_preprocessor_gemma4a::preprocess(const float *                 samples,
                                                  size_t                        n_samples,
                                                  std::vector<mtmd_audio_mel> & output) {
    if (n_samples == 0) {
        return false;
    }

    GGML_ASSERT(!cache.sin_vals.empty());
    GGML_ASSERT(!cache.cos_vals.empty());
    GGML_ASSERT(!cache.filters.data.empty());

    filter_params params;
    params.n_mel            = hparams.n_mel_bins;
    params.n_fft_bins       = 1 + (hparams.audio_n_fft / 2);
    params.hann_window_size = hparams.audio_n_fft; // window is zero-padded to FFT size
    params.hop_length       = hparams.audio_hop_len;
    params.sample_rate      = hparams.audio_sample_rate;
    params.no_padding       = true;
    params.center_padding   = false;
    params.preemph          = 0.0f;
    params.use_natural_log  = true;
    params.use_magnitude    = true;
    params.mel_floor        = 0.001f;
    params.norm_per_feature = false;

    // Split into 30-second chunks (model context limit, ~750 tokens each)
    const size_t chunk_samples = 30 * hparams.audio_sample_rate;
    for (size_t off = 0; off < n_samples; off += chunk_samples) {
        const float * chunk_ptr = samples + off;
        size_t chunk_len = std::min(chunk_samples, n_samples - off);

        // Semicausal left-padding + right-padding to match PyTorch frame count
        const int pad_left = hparams.audio_window_len / 2;
        const int fft_size = hparams.audio_n_fft;
        const int hop = hparams.audio_hop_len;
        const int n_with_left = (int)chunk_len + pad_left;
        // PyTorch: unfold(size=frame_length+1, step=hop) on semicausal-padded waveform
        const int pt_frames = (n_with_left - (hparams.audio_window_len + 1)) / hop + 1;
        const int n_padded_needed = (pt_frames - 1) * hop + fft_size;
        const int total_pad = std::max((int)(n_padded_needed - (int)chunk_len), pad_left);
        std::vector<float> padded_samples(total_pad + chunk_len, 0.0f);
        std::copy(chunk_ptr, chunk_ptr + chunk_len, padded_samples.data() + pad_left);

        mtmd_audio_mel out_chunk;
        bool ok = log_mel_spectrogram(padded_samples.data(), padded_samples.size(), 4, params, cache, out_chunk);
        if (!ok) {
            return false;
        }

        // Trim to PyTorch frame count
        out_chunk.n_len = std::min(out_chunk.n_len, pt_frames);

        output.push_back(std::move(out_chunk));
    }

    return true;
}

// torchaudio kaldi.fbank at 16 kHz, the nyquist bin is left out of the mel banks
static constexpr int kaldi_frame_len = 400;
static constexpr int kaldi_hop       = 160;
static constexpr int kaldi_n_fft     = 512;

static void mtmd_audio_kaldi_fbank_init(mtmd_audio_cache & cache, int n_mel, double sr, bool povey = false) {
    const int n_bins = kaldi_n_fft / 2 + 1;

    cache.fill_sin_cos_table(kaldi_n_fft);
    cache.hann_window.resize(kaldi_frame_len);
    for (int i = 0; i < kaldi_frame_len; i++) {
        const double c = cos(2.0 * M_PI * i / (kaldi_frame_len - 1));
        cache.hann_window[(size_t) i] = (float) (povey ? pow(0.5 - 0.5 * c, 0.85) : 0.54 - 0.46 * c);
    }

    auto mel = [](double f) { return 1127.0 * log(1.0 + f / 700.0); };
    const double mel_lo = mel(20.0);
    const double mel_hi = mel(sr / 2.0);
    const double delta  = (mel_hi - mel_lo) / (n_mel + 1);
    const double bin_hz = sr / kaldi_n_fft;

    auto & filters = cache.filters;
    filters.n_mel = n_mel;
    filters.n_fft = kaldi_n_fft;
    filters.data.assign((size_t) n_mel * n_bins, 0.0f);
    for (int m = 0; m < n_mel; m++) {
        const double left   = mel_lo + m * delta;
        const double center = left + delta;
        const double right  = center + delta;
        for (int i = 0; i < n_bins - 1; i++) {
            const double f = mel(bin_hz * i);
            if (f > left && f < right) {
                const double w = f <= center ? (f - left) / (center - left)
                                             : (right - f) / (right - center);
                filters.data[(size_t) m * n_bins + i] = (float) w;
            }
        }
    }
}

// snip edges, dc removal, preemphasis 0.97, log mel energies mean subtracted over time; out is mel major
static bool mtmd_audio_kaldi_fbank(const mtmd_audio_cache & cache, const float * pcm, size_t n_samples, int n_mel, float scale,
                                   mtmd_audio_mel & out) {
    if ((int) n_samples < kaldi_frame_len) {
        return false;
    }
    const int n_frames = 1 + ((int) n_samples - kaldi_frame_len) / kaldi_hop;

    out.n_len     = n_frames;
    out.n_len_org = n_frames;
    out.n_mel     = n_mel;
    out.data.assign((size_t) n_mel * n_frames, 0.0f);

    const std::vector<float> & win = cache.hann_window;
    std::vector<float>  fft_in((size_t) kaldi_n_fft * 2), fft_out((size_t) kaldi_n_fft * 8);
    std::vector<float>  x(kaldi_frame_len);
    for (int fr = 0; fr < n_frames; fr++) {
        for (int i = 0; i < kaldi_frame_len; i++) {
            x[(size_t) i] = pcm[(size_t) fr * kaldi_hop + i] * scale;
        }

        double mean = 0.0;
        for (int i = 0; i < kaldi_frame_len; i++) {
            mean += x[i];
        }
        mean /= kaldi_frame_len;

        std::fill(fft_in.begin(), fft_in.end(), 0.0f);
        fft_in[0] = (float) ((x[0] - mean) * (1.0 - 0.97) * win[0]);
        for (int i = 1; i < kaldi_frame_len; i++) {
            fft_in[(size_t) i] = (float) (((x[i] - mean) - 0.97 * (x[i - 1] - mean)) * win[(size_t) i]);
        }
        mtmd_audio_fft(cache, fft_in.data(), kaldi_n_fft, fft_out.data());
        const int n_bins = kaldi_n_fft / 2 + 1;
        for (int k = 0; k < n_bins; ++k) {
            const float re = fft_out[2 * k];
            const float im = fft_out[2 * k + 1];
            fft_out[k] = re * re + im * im;
        }
        for (int m = 0; m < n_mel; ++m) {
            const float * w = cache.filters.data.data() + size_t(m) * n_bins;
            double energy = 0.0;
            for (int k = 0; k < n_bins; ++k) {
                energy += w[k] * fft_out[k];
            }
            out.data[size_t(m) * n_frames + fr] = float(log(std::max(energy, double(std::numeric_limits<float>::epsilon()))));
        }
    }

    for (int m = 0; m < n_mel; m++) {
        float * row = out.data.data() + (size_t) m * n_frames;
        double mean = 0.0;
        for (int fr = 0; fr < n_frames; fr++) {
            mean += row[fr];
        }
        mean /= n_frames;
        for (int fr = 0; fr < n_frames; fr++) {
            row[fr] -= (float) mean;
        }
    }
    return true;
}

bool mtmd_audio_zonos3_fbank(const std::vector<float> & pcm, mtmd_audio_mel & out) {
    constexpr int sample_rate = 16000;
    constexpr int n_mel = 80;
    const size_t n_samples = std::min(pcm.size(), size_t(sample_rate) * 60);
    if (!std::all_of(pcm.begin(), pcm.begin() + n_samples, [](float value) { return std::isfinite(value); })) {
        return false;
    }
    mtmd_audio_cache cache;
    mtmd_audio_kaldi_fbank_init(cache, n_mel, sample_rate);
    return mtmd_audio_kaldi_fbank(cache, pcm.data(), n_samples, n_mel, 32768.0f, out);
}

//
// mtmd_audio_zonos3_synth implementation
//

mtmd_audio_zonos3_synth::mtmd_audio_zonos3_synth(const std::vector<float> & mixer, const std::vector<float> & resample,
                                                 int n_fft0, int n_fft1, int hop, int rs_orig, int rs_new)
    : mixer(mixer), fir_kernel((int) (mixer.size() / 2)), hop(hop), rs_kernel(resample), rs_orig(rs_orig), rs_new(rs_new) {
    GGML_ASSERT(mixer.size() % 2 == 0 && fir_kernel % 2 == 1);
    GGML_ASSERT(resample.size() % (size_t) rs_new == 0);
    const int rs_len = (int) (resample.size() / rs_new);
    GGML_ASSERT(rs_len >= rs_orig && (rs_len - rs_orig) % 2 == 0);
    rs_width = (rs_len - rs_orig) / 2;

    const int n_fft[2] = { n_fft0, n_fft1 };
    const int h = (fir_kernel - 1) / 2;
    for (int i = 0; i < 2; i++) {
        branch & b = br[i];
        b.n_fft = n_fft[i];
        b.cache.fill_sin_cos_table(b.n_fft);
        b.cache.fill_hann_window(b.n_fft, true);
        // The native recursive IFFT uses the rest of this buffer for scratch.
        b.ifft_in.assign((size_t) b.n_fft * 2 * 4, 0.0f);
        b.ifft_out.assign((size_t) b.n_fft * 2 * 4, 0.0f);
        b.mix_in.assign((size_t) h, 0.0f);
        b.mix_avail = h;
    }
}

// the first n_fft / 2 samples are the centering pad
void mtmd_audio_zonos3_synth::ola_finalize(branch & b, int64_t pf) {
    const int64_t pad = b.n_fft / 2;
    const int64_t n   = std::min<int64_t>(pf - b.ola_base, (int64_t) b.ola.size());
    if (n <= 0) {
        return;
    }
    for (int64_t j = 0; j < n; j++) {
        if (b.ola_base + j < pad) {
            continue;
        }
        b.mix_in.push_back(b.env[(size_t) j] > 1e-11f ? b.ola[(size_t) j] / b.env[(size_t) j] : 0.0f);
        b.mix_avail++;
    }
    b.ola.erase(b.ola.begin(), b.ola.begin() + n);
    b.env.erase(b.env.begin(), b.env.begin() + n);
    b.ola_base += n;
}

void mtmd_audio_zonos3_synth::mix_emit(std::vector<float> & out) {
    const int64_t avail = std::min(br[0].mix_avail, br[1].mix_avail);
    const int64_t m1    = avail - fir_kernel + 1;
    if (m1 <= mix_next) {
        return;
    }
    const size_t n  = (size_t) (m1 - mix_next);
    std::vector<float> y(n, 0.0f);
    for (int c = 0; c < 2; c++) {
        const float * w = mixer.data() + (size_t) c * fir_kernel;
        const float * s = br[c].mix_in.data() + (mix_next - mix_base);
        for (int k = 0; k < fir_kernel; k++) {
            for (size_t i = 0; i < n; i++) {
                y[i] += w[k] * s[i + k];
            }
        }
    }
    mix_next = m1;
    for (int c = 0; c < 2; c++) {
        br[c].mix_in.erase(br[c].mix_in.begin(), br[c].mix_in.begin() + (mix_next - mix_base));
    }
    mix_base = mix_next;

    rs_buf.insert(rs_buf.end(), y.begin(), y.end());
    rs_in += (int64_t) n;
    resample(false, out);
}

// on flush, the input is zero-extended and the output is ceil(new * rs_in / orig) samples
void mtmd_audio_zonos3_synth::resample(bool flush, std::vector<float> & out) {
    const int     KL    = 2 * rs_width + rs_orig;
    const int64_t total = flush ? ((int64_t) rs_new * rs_in + rs_orig - 1) / rs_orig : -1;
    std::vector<float> xw(KL);
    for (;; rs_block++) {
        const int64_t x0 = rs_block * rs_orig - rs_width;
        if (flush ? rs_block * rs_new >= total : x0 + KL > rs_in) {
            break;
        }
        for (int k = 0; k < KL; k++) {
            const int64_t j = x0 + k;
            xw[k] = (j < 0 || j >= rs_in) ? 0.0f : rs_buf[(size_t) (j - rs_base)];
        }
        const int64_t n_emit = flush ? std::min<int64_t>(rs_new, total - rs_block * rs_new) : rs_new;
        for (int64_t i = 0; i < n_emit; i++) {
            const float * ki = rs_kernel.data() + (size_t) i * KL;
            float acc = 0.0f;
            for (int k = 0; k < KL; k++) {
                acc += ki[k] * xw[k];
            }
            out.push_back(acc);
        }
    }
    // drop the samples no later block reads
    const int64_t keep_from = std::min(rs_in, std::max<int64_t>(0, rs_block * rs_orig - rs_width));
    if (keep_from > rs_base) {
        rs_buf.erase(rs_buf.begin(), rs_buf.begin() + (keep_from - rs_base));
        rs_base = keep_from;
    }
}

void mtmd_audio_zonos3_synth::push(const float * spec, int64_t n_cols, std::vector<float> & out) {
    const int64_t n_rows = (br[0].n_fft + 2) + (br[1].n_fft + 2);
    const float max_log_mag = logf(100.0f);
    for (int i = 0; i < 2; i++) {
        branch & b = br[i];
        const int n    = b.n_fft;
        const int bins = n / 2 + 1;
        const int64_t row0 = i == 0 ? 0 : br[0].n_fft + 2;
        for (int64_t c = 0; c < n_cols; c++) {
            const float * logmag = spec + c * n_rows + row0;
            const float * phase  = logmag + bins;
            // irfft ignores the imaginary parts of DC and Nyquist
            for (int k = 0; k < bins; k++) {
                const float a = expf(std::min(logmag[k], max_log_mag));
                b.ifft_in[2 * k + 0] = a * cosf(phase[k]);
                b.ifft_in[2 * k + 1] = (k == 0 || k == n / 2) ? 0.0f : a * sinf(phase[k]);
            }
            for (int k = 1; k < n - bins + 1; k++) {
                b.ifft_in[2 * (n - k) + 0] =  b.ifft_in[2 * k + 0];
                b.ifft_in[2 * (n - k) + 1] = -b.ifft_in[2 * k + 1];
            }
            mtmd_audio_ifft(b.cache, b.ifft_in.data(), n, b.ifft_out.data());

            const int64_t t = n_frames + c;
            const size_t need = (size_t) (t * hop + n - b.ola_base);
            if (b.ola.size() < need) {
                b.ola.resize(need, 0.0f);
                b.env.resize(need, 0.0f);
            }
            float * ola = b.ola.data() + (t * hop - b.ola_base);
            float * env = b.env.data() + (t * hop - b.ola_base);
            const float * win = b.cache.hann_window.data();
            for (int j = 0; j < n; j++) {
                ola[j] += win[j] * b.ifft_out[2 * j];
                env[j] += win[j] * win[j];
            }
        }
    }
    n_frames += n_cols;
    for (auto & b : br) {
        ola_finalize(b, n_frames * hop);
    }
    mix_emit(out);
}

void mtmd_audio_zonos3_synth::flush(std::vector<float> & out) {
    if (done || n_frames == 0) {
        return;
    }
    done = true;
    // the mixer has h zeros of right padding
    const int h = (fir_kernel - 1) / 2;
    const int64_t L = n_frames * hop;
    for (auto & b : br) {
        ola_finalize(b, b.ola_base + (int64_t) b.ola.size());
        const int64_t keep = h + L - mix_base;
        b.mix_in.resize((size_t) keep, 0.0f);
        b.mix_in.resize((size_t) (keep + h), 0.0f);
        b.mix_avail = mix_base + keep + h;
    }
    mix_emit(out);
    resample(true, out);
}

//
// mtmd_audio_streaming_istft implementation
//

mtmd_audio_streaming_istft::mtmd_audio_streaming_istft(int n_fft, int hop_length) :
    n_fft(n_fft),
    hop_length(hop_length),
    n_fft_bins(n_fft / 2 + 1),
    overlap_buffer(n_fft, 0.0f),
    window_sum_buffer(n_fft, 0.0f),
    padding_to_remove((n_fft - hop_length) / 2),
    ifft_in(n_fft * 2 * 4, 0.0f),  // extra space for recursive IFFT
    ifft_out(n_fft * 2 * 4, 0.0f) {
    GGML_ASSERT(n_fft > 0 && hop_length > 0 && hop_length <= n_fft);
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
}

void mtmd_audio_streaming_istft::reset() {
    std::fill(overlap_buffer.begin(), overlap_buffer.end(), 0.0f);
    std::fill(window_sum_buffer.begin(), window_sum_buffer.end(), 0.0f);
    padding_to_remove = (n_fft - hop_length) / 2;
}

std::vector<float> mtmd_audio_streaming_istft::process_frame(const float * frame_spectrum) {
    std::vector<float> output(hop_length);

    // copy frequencies
    for (int j = 0; j < n_fft_bins; j++) {
        ifft_in[j * 2 + 0] = frame_spectrum[j * 2 + 0];
        ifft_in[j * 2 + 1] = frame_spectrum[j * 2 + 1];
    }

    // mirror negative frequencies
    for (int j = 1; j < n_fft_bins - 1; j++) {
        int mirror_idx              = n_fft - j;
        ifft_in[mirror_idx * 2 + 0] = ifft_in[j * 2 + 0];
        ifft_in[mirror_idx * 2 + 1] = -ifft_in[j * 2 + 1];  // conjugate
    }

    mtmd_audio_ifft(cache, ifft_in.data(), n_fft, ifft_out.data());

    // update window sum and overlap buffer
    for (int j = 0; j < n_fft; j++) {
        window_sum_buffer[j] += cache.hann_window[j] * cache.hann_window[j];
        overlap_buffer[j] += ifft_out[j * 2] * cache.hann_window[j];
    }

    // extract hop_length samples with normalization
    for (int i = 0; i < hop_length; i++) {
        if (window_sum_buffer[i] > 1e-8f) {
            output[i] = overlap_buffer[i] / window_sum_buffer[i];
        } else {
            output[i] = overlap_buffer[i];
        }
    }

    // shift buffers left by hop_length
    std::copy(overlap_buffer.begin() + hop_length, overlap_buffer.end(), overlap_buffer.begin());
    std::fill(overlap_buffer.end() - hop_length, overlap_buffer.end(), 0.0f);

    std::copy(window_sum_buffer.begin() + hop_length, window_sum_buffer.end(), window_sum_buffer.begin());
    std::fill(window_sum_buffer.end() - hop_length, window_sum_buffer.end(), 0.0f);

    // Remove padding if needed
    int to_remove = std::min(padding_to_remove, (int) output.size());
    padding_to_remove -= to_remove;
    output.erase(output.begin(), output.begin() + to_remove);

    return output;
}

std::vector<float> mtmd_audio_streaming_istft::flush() {
    std::vector<float> output;

    // Extract remaining samples from overlap buffer
    // Continue until we've extracted all meaningful samples
    int remaining = n_fft - hop_length;
    while (remaining > 0) {
        int chunk_size = std::min(remaining, hop_length);

        for (int i = 0; i < chunk_size; i++) {
            float sample;
            if (window_sum_buffer[i] > 1e-8f) {
                sample = overlap_buffer[i] / window_sum_buffer[i];
            } else {
                sample = overlap_buffer[i];
            }
            output.push_back(sample);
        }

        // Shift buffers
        std::copy(overlap_buffer.begin() + chunk_size, overlap_buffer.end(), overlap_buffer.begin());
        std::fill(overlap_buffer.end() - chunk_size, overlap_buffer.end(), 0.0f);

        std::copy(window_sum_buffer.begin() + chunk_size, window_sum_buffer.end(), window_sum_buffer.begin());
        std::fill(window_sum_buffer.end() - chunk_size, window_sum_buffer.end(), 0.0f);

        remaining -= chunk_size;
    }

    return output;
}

void mtmd_audio_log_mel_frame(const mtmd_audio_cache & cache, const float * samples, int n_fft, int n_mel, float * out) {
    const int n_fft_bins = n_fft / 2 + 1;
    GGML_ASSERT((int) cache.hann_window.size() == n_fft);
    GGML_ASSERT(cache.filters.n_mel == n_mel && cache.filters.n_fft == n_fft);

    std::vector<float> fft_in(n_fft * 2, 0.0f);
    std::vector<float> fft_out(n_fft * 2 * 2 * 2);
    for (int j = 0; j < n_fft; j++) {
        fft_in[j] = cache.hann_window[j] * samples[j];
    }
    mtmd_audio_fft(cache, fft_in.data(), n_fft, fft_out.data());

    for (int j = 0; j < n_fft_bins; j++) {
        fft_out[j] = fft_out[2 * j + 0] * fft_out[2 * j + 0] + fft_out[2 * j + 1] * fft_out[2 * j + 1];
    }

    for (int j = 0; j < n_mel; j++) {
        double sum = 0.0;
        for (int k = 0; k < n_fft_bins; k++) {
            sum += fft_out[k] * cache.filters.data[(size_t) j * n_fft_bins + k];
        }
        out[j] = log10(std::max(sum, 1e-10));
    }
}

// Chatterbox speaker conditioning front end
static void mtmd_audio_reflect_frame(const float * x, int n, int start, const std::vector<float> & win, std::vector<float> & dst) {
    std::fill(dst.begin(), dst.end(), 0.0f);
    for (int i = 0; i < (int) win.size(); i++) {
        int idx = start + i;
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= n) {
            idx = 2 * n - 2 - idx;
        }
        dst[(size_t) i] = x[idx] * win[(size_t) i];
    }
}

// mel energies of the frame in fft_in: power (or magnitude) spectrum through cache.filters
static void mtmd_audio_mel_energies(const mtmd_audio_cache & cache, std::vector<float> & fft_in, std::vector<float> & fft_out,
                                    bool magnitude, std::vector<double> & mel) {
    const int n_fft  = (int) cache.filters.n_fft;
    const int n_bins = n_fft / 2 + 1;
    mtmd_audio_fft(cache, fft_in.data(), n_fft, fft_out.data());
    for (int k = 0; k < n_bins; k++) {
        const float p = fft_out[2 * k + 0] * fft_out[2 * k + 0] + fft_out[2 * k + 1] * fft_out[2 * k + 1];
        fft_out[k] = magnitude ? sqrtf(p + 1e-9f) : p;
    }
    mel.assign(cache.filters.n_mel, 0.0);
    for (int64_t m = 0; m < cache.filters.n_mel; m++) {
        const float * w = cache.filters.data.data() + (size_t) m * n_bins;
        for (int k = 0; k < n_bins; k++) {
            mel[(size_t) m] += w[k] * fft_out[k];
        }
    }
}

// whisper style log-mel of the chatterbox s3 tokenizer (s3tokenizer.py), mel major
static bool mtmd_audio_s3tok_log_mel(const mtmd_audio_cache & cache, const float * samples, size_t n_samples,
                                     std::vector<float> & out, int & n_frames) {
    const int n_fft = 400;
    const int hop   = 160;
    const int n_mel = (int) cache.filters.n_mel;
    const int n     = (int) n_samples;

    n_frames = n / hop;
    if (n_frames <= 0) {
        return false;
    }

    std::vector<float>  fft_in((size_t) n_fft * 2), fft_out((size_t) n_fft * 8);
    std::vector<double> e;
    std::vector<double> mel((size_t) n_mel * n_frames);
    for (int fr = 0; fr < n_frames; fr++) {
        mtmd_audio_reflect_frame(samples, n, fr * hop - n_fft / 2, cache.hann_window, fft_in);
        mtmd_audio_mel_energies(cache, fft_in, fft_out, false, e);
        for (int m = 0; m < n_mel; m++) {
            mel[(size_t) m * n_frames + fr] = log10(std::max(e[(size_t) m], 1e-10));
        }
    }

    const double mx = *std::max_element(mel.begin(), mel.end());
    out.resize(mel.size());
    for (size_t i = 0; i < mel.size(); i++) {
        out[i] = (float) ((std::max(mel[i], mx - 8.0) + 4.0) / 4.0);
    }
    return true;
}

// 16 kHz -> 24 kHz upsampler: hann windowed sinc cut just under the source nyquist
static void mtmd_audio_upsample_3_2(const float * samples, size_t n_samples, std::vector<float> & out) {
    const int    W  = 16;    // sinc half width in source samples
    const double fc = 0.495; // cutoff, normalized to the source rate

    const size_t n_out = n_samples * 3 / 2;
    out.assign(n_out, 0.0f);
    for (size_t n = 0; n < n_out; n++) {
        const double t  = (double) (2 * n) / 3.0;
        const int    k0 = (int) floor(t) - W + 1;
        double acc = 0.0;
        for (int k = k0; k < k0 + 2 * W; k++) {
            if (k < 0 || k >= (int) n_samples) {
                continue;
            }
            const double x = t - k;
            const double s = x == 0.0 ? 1.0 : sin(2.0 * M_PI * fc * x) / (M_PI * x);
            acc += samples[k] * s * 0.5 * (1.0 + cos(M_PI * x / (W + 1)));
        }
        out[n] = (float) acc;
    }
}

// matcha style log-mel of the s3gen prompt features (s3gen/utils/mel.py), frame major
static bool mtmd_audio_matcha_log_mel(const mtmd_audio_cache & cache, const float * samples, size_t n_samples,
                                      std::vector<float> & out, int & n_frames) {
    const int n_fft = 1920;
    const int hop   = 480;
    const int pad   = (n_fft - hop) / 2;
    const int n_mel = 80;
    const int n     = (int) n_samples;

    n_frames = 1 + (n + 2 * pad - n_fft) / hop;
    if (n <= pad || n_frames <= 0) {
        return false;
    }

    std::vector<float>  fft_in((size_t) n_fft * 2), fft_out((size_t) n_fft * 8);
    std::vector<double> e;
    out.resize((size_t) n_mel * n_frames);
    for (int fr = 0; fr < n_frames; fr++) {
        mtmd_audio_reflect_frame(samples, n, fr * hop - pad, cache.hann_window, fft_in);
        mtmd_audio_mel_energies(cache, fft_in, fft_out, true, e);
        for (int m = 0; m < n_mel; m++) {
            out[(size_t) fr * n_mel + m] = logf(std::max((float) e[(size_t) m], 1e-5f));
        }
    }
    return true;
}

// librosa.effects.trim: non-silent where the rms window is within top_db of the peak
static void mtmd_audio_trim_silence(const float * samples, size_t n_samples, float top_db,
                             size_t & start, size_t & end) {
    const int win = 2048;
    const int hop = 512;
    const int n   = (int) n_samples;

    const int n_fr = 1 + n / hop;
    std::vector<double> rms((size_t) n_fr);
    double mx = 0.0;
    for (int fr = 0; fr < n_fr; fr++) {
        double acc = 0.0;
        for (int i = 0; i < win; i++) {
            const int idx = fr * hop - win / 2 + i;
            if (idx >= 0 && idx < n) {
                acc += (double) samples[idx] * samples[idx];
            }
        }
        rms[(size_t) fr] = sqrt(acc / win);
        mx = std::max(mx, rms[(size_t) fr]);
    }

    const double thr = mx * pow(10.0, -top_db / 20.0);
    int first = -1, last = -1;
    for (int fr = 0; fr < n_fr; fr++) {
        if (rms[(size_t) fr] > thr) {
            if (first < 0) {
                first = fr;
            }
            last = fr;
        }
    }
    if (first < 0) {
        start = end = 0;
        return;
    }
    start = (size_t) first * hop;
    end   = std::min((size_t) (last + 1) * hop, n_samples);
}

// power mel of the voice encoder front-end, frame major, no log
static bool mtmd_audio_ve_mel(const mtmd_audio_cache & cache, const float * samples, size_t n_samples,
                              std::vector<float> & out, int & n_frames) {
    const int n_fft = 400;
    const int hop   = 160;
    const int n_mel = 40;
    const int n     = (int) n_samples;

    n_frames = 1 + n / hop;
    if (n < 2) {
        return false;
    }

    std::vector<float>  fft_in((size_t) n_fft * 2), fft_out((size_t) n_fft * 8);
    std::vector<double> e;
    out.resize((size_t) n_mel * n_frames);
    for (int fr = 0; fr < n_frames; fr++) {
        mtmd_audio_reflect_frame(samples, n, fr * hop - n_fft / 2, cache.hann_window, fft_in);
        mtmd_audio_mel_energies(cache, fft_in, fft_out, false, e);
        for (int m = 0; m < n_mel; m++) {
            out[(size_t) fr * n_mel + m] = (float) e[(size_t) m];
        }
    }
    return true;
}

// ITU-R BS.1770 integrated loudness of a mono signal, matching pyloudnorm
static float mtmd_audio_lufs(const float * samples, size_t n_samples, int sample_rate) {
    std::vector<double> y(samples, samples + n_samples);

    auto biquad = [&](double b0, double b1, double b2, double a1, double a2) {
        double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
        for (double & v : y) {
            const double x0 = v;
            v = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = x0;
            y2 = y1; y1 = v;
        }
    };

    // stage 1: high shelf, f0 1681.9744509555319 Hz, +3.99984385397 dB, Q 0.7071752369554196
    {
        const double A     = pow(10.0, 3.99984385397 / 40.0);
        const double w0    = 2.0 * M_PI * 1681.9744509555319 / sample_rate;
        const double alpha = sin(w0) / (2.0 * 0.7071752369554196);
        const double c     = cos(w0);
        const double sq    = 2.0 * sqrt(A) * alpha;
        const double b0 =      A * ((A + 1.0) + (A - 1.0) * c + sq);
        const double b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * c);
        const double b2 =      A * ((A + 1.0) + (A - 1.0) * c - sq);
        const double a0 =           (A + 1.0) - (A - 1.0) * c + sq;
        const double a1 =  2.0 *    ((A - 1.0) - (A + 1.0) * c);
        const double a2 =           (A + 1.0) - (A - 1.0) * c - sq;
        biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }
    // stage 2: high pass, f0 38.13547087602444 Hz, Q 0.5003270373238773
    {
        const double w0    = 2.0 * M_PI * 38.13547087602444 / sample_rate;
        const double alpha = sin(w0) / (2.0 * 0.5003270373238773);
        const double c     = cos(w0);
        const double b0 =  (1.0 + c) / 2.0;
        const double b1 = -(1.0 + c);
        const double b2 =  (1.0 + c) / 2.0;
        const double a0 =   1.0 + alpha;
        const double a1 =  -2.0 * c;
        const double a2 =   1.0 - alpha;
        biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }

    const int win = (int) (0.4 * sample_rate);
    const int hop = win / 4;
    if ((int) n_samples < win) {
        return -HUGE_VALF;
    }
    const int n_blocks = 1 + ((int) n_samples - win) / hop;
    std::vector<double> z((size_t) n_blocks);
    for (int b = 0; b < n_blocks; b++) {
        double acc = 0.0;
        for (int i = 0; i < win; i++) {
            acc += y[(size_t) b * hop + i] * y[(size_t) b * hop + i];
        }
        z[(size_t) b] = acc / win;
    }

    auto gated_mean = [&](double thr_lufs) {
        double acc = 0.0;
        int    n   = 0;
        for (const double v : z) {
            if (-0.691 + 10.0 * log10(std::max(v, 1e-30)) > thr_lufs) {
                acc += v;
                n++;
            }
        }
        return n > 0 ? acc / n : 0.0;
    };

    const double z_abs = gated_mean(-70.0);
    if (z_abs <= 0.0) {
        return -HUGE_VALF;
    }
    const double thr_rel = -0.691 + 10.0 * log10(z_abs) - 10.0;
    const double z_rel   = gated_mean(thr_rel);
    if (z_rel <= 0.0) {
        return -HUGE_VALF;
    }
    return (float) (-0.691 + 10.0 * log10(z_rel));
}

//
// mtmd_audio_preprocessor_chatterbox_ref
//

// torchaudio kaldi.fbank at 16 kHz, the nyquist bin is left out of the mel banks
bool mtmd_audio_chatterbox_reference(const std::vector<float> & input, bool is_mtl,
        std::vector<mtmd_audio_mel> & output) {
    output.clear();
    constexpr int sr = 16000;
    constexpr int n_mel_bins = 80;
    mtmd_audio_cache fbank_cache, s3tok_cache, ve_cache, matcha_cache;
    mtmd_audio_kaldi_fbank_init(fbank_cache, n_mel_bins, sr, true);
    s3tok_cache.fill_sin_cos_table(400);
    s3tok_cache.fill_hann_window(400, true);
    s3tok_cache.fill_mel_filterbank_matrix(128, 400, sr);
    ve_cache.fill_sin_cos_table(400);
    ve_cache.fill_hann_window(400, true);
    ve_cache.fill_mel_filterbank_matrix(40, 400, sr, 0.0f, 8000.0f);
    matcha_cache.fill_sin_cos_table(1920);
    matcha_cache.fill_hann_window(1920, true);
    matcha_cache.fill_mel_filterbank_matrix(80, 1920, 24000, 0.0f, 8000.0f);

    // the turbo variant loudness-normalizes the whole clip before any feature
    auto pcm = input;
    if (!is_mtl) {
        const float lufs = mtmd_audio_lufs(pcm.data(), pcm.size(), sr);
        if (lufs != -HUGE_VALF) {
            const float gain = powf(10.0f, (-27.0f - lufs) / 20.0f);
            if (std::isfinite(gain) && gain > 0.0f) {
                for (float & v : pcm) {
                    v *= gain;
                }
            }
        }
    }

    // entry 0: torchaudio kaldi.fbank of CAMPPlus
    {
        mtmd_audio_mel out;
        if (!mtmd_audio_kaldi_fbank(fbank_cache, pcm.data(), pcm.size(), n_mel_bins, 1.0f, out)) {
            return false;
        }
        output.push_back(std::move(out));
    }

    // entries 1 and 2: s3 tokenizer log-mels at the flow and t3 caps, padded to whole 40 ms tokens
    auto s3tok_entry = [&](size_t cap) -> bool {
        std::vector<float> clip(pcm.begin(), pcm.begin() + std::min(pcm.size(), cap));
        clip.resize((clip.size() + 639) / 640 * 640, 0.0f);
        std::vector<float> mel;
        int n_frames = 0;
        if (!mtmd_audio_s3tok_log_mel(s3tok_cache, clip.data(), clip.size(), mel, n_frames)) {
            return false;
        }
        mtmd_audio_mel out;
        out.n_len     = n_frames;
        out.n_len_org = n_frames;
        out.n_mel     = s3tok_cache.filters.n_mel;
        out.data      = std::move(mel);
        output.push_back(std::move(out));
        return true;
    };
    const size_t gen_cap = (size_t) 10 * sr;
    const size_t t3_cap  = (size_t) (is_mtl ? 6 : 15) * sr;
    if (!s3tok_entry(gen_cap) || !s3tok_entry(t3_cap)) {
        return false;
    }

    // entry 3: s3gen prompt features of the flow-capped clip at 24 kHz
    {
        std::vector<float> clip(pcm.begin(), pcm.begin() + std::min(pcm.size(), gen_cap));
        clip.resize((clip.size() + 639) / 640 * 640, 0.0f);
        std::vector<float> pcm24;
        mtmd_audio_upsample_3_2(clip.data(), clip.size(), pcm24);
        std::vector<float> feat;
        int n_frames = 0;
        if (!mtmd_audio_matcha_log_mel(matcha_cache, pcm24.data(), pcm24.size(), feat, n_frames)) {
            return false;
        }
        mtmd_audio_mel out;
        out.n_len     = n_frames;
        out.n_len_org = n_frames;
        out.n_mel     = 80;
        out.data      = std::move(feat);
        output.push_back(std::move(out));
    }

    // entry 4: voice encoder mel of the silence-trimmed clip, padded to the 160-frame partial grid (rate 1.3)
    {
        size_t t0 = 0, t1 = 0;
        mtmd_audio_trim_silence(pcm.data(), pcm.size(), 20.0f, t0, t1);
        if (t1 <= t0) {
            return false;
        }
        std::vector<float> mel;
        int n_frames = 0;
        if (!mtmd_audio_ve_mel(ve_cache, pcm.data() + t0, t1 - t0, mel, n_frames)) {
            return false;
        }
        const int n_mel     = 40;
        const int n_partial = 160;
        const int step      = (int) lround((16000.0 / 1.3) / n_partial);
        int n_wins = std::max(n_frames - n_partial + step, 0) / step;
        const int rem = std::max(n_frames - n_partial + step, 0) % step;
        if (n_wins == 0 || (double) (rem + n_partial - step) / n_partial >= 0.8) {
            n_wins++;
        }
        const int target = n_partial + step * (n_wins - 1);
        mel.resize((size_t) target * n_mel, 0.0f);
        mtmd_audio_mel out;
        out.n_len     = target;
        out.n_len_org = target;
        out.n_mel     = n_mel;
        out.data      = std::move(mel);
        output.push_back(std::move(out));
    }
    return true;
}
