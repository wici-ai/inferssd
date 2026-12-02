#include "chatterbox.h"
#include "clip.h"
#include "src/llama-ext.h"
#include "mtmd-audio.h"
#include "mtmd-audio-file.h"
#include "models/chatterbox.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {

constexpr double pi = 3.14159265358979323846;
constexpr int mel_bins = 80;
constexpr int flow_width = 512;
constexpr int source_fft = 16;
constexpr int source_hop = 4;
constexpr int source_bins = source_fft / 2 + 1;
constexpr int samples_per_mel = 480;
constexpr int speech_code_count = 6561;

ggml_tensor * require_tensor(const clip_ctx * ctx, const std::string & name) {
    auto * tensor = clip_audio_generator_tensor(ctx, name.c_str());
    if (!tensor || (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16) || !ggml_is_contiguous(tensor)) {
        throw std::runtime_error("missing or invalid Chatterbox tensor: " + name);
    }
    return tensor;
}

void read_tensor_rows(const ggml_tensor * tensor, size_t offset, float * dst, size_t count) {
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, dst, offset * sizeof(float), count * sizeof(float));
    } else {
        std::vector<ggml_fp16_t> rows(count);
        ggml_backend_tensor_get(tensor, rows.data(), offset * sizeof(ggml_fp16_t), count * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(rows.data(), dst, count);
    }
}

std::vector<float> read_tensor(const clip_ctx * ctx, const std::string & name, int64_t width = 0) {
    const auto * tensor = require_tensor(ctx, name);
    if (width && tensor->ne[0] != width) {
        throw std::runtime_error("invalid Chatterbox tensor width: " + name);
    }
    std::vector<float> rows(ggml_nelements(tensor));
    read_tensor_rows(tensor, 0, rows.data(), rows.size());
    return rows;
}

std::vector<float> relative_positions(int frames) {
    std::vector<float> positions(size_t(2 * frames - 1) * flow_width);
    for (int i = 0; i < flow_width / 2; ++i) {
        const double divisor = std::exp(-double(2 * i) * std::log(10000.0) / flow_width);
        for (int k = 0; k < 2 * frames - 1; ++k) {
            const double angle = (frames - 1 - k) * divisor;
            positions[size_t(k) * flow_width + 2 * i] = std::sin(angle);
            positions[size_t(k) * flow_width + 2 * i + 1] = std::cos(angle);
        }
    }
    return positions;
}

std::vector<float> time_embedding(bool meanflow) {
    const int steps = meanflow ? 2 : 10;
    std::vector<float> embedding(size_t(steps + 1) * 320);
    for (int step = 0; step <= steps; ++step) {
        const double u = double(step) / steps;
        const double t = meanflow ? u : 1.0 - std::cos(u * pi / 2.0);
        for (int i = 0; i < 160; ++i) {
            const double angle = 1000.0 * t * std::exp(-double(i) * std::log(10000.0) / 159.0);
            embedding[size_t(step) * 320 + i] = std::sin(angle);
            embedding[size_t(step) * 320 + i + 160] = std::cos(angle);
        }
    }
    return embedding;
}

std::vector<float> harmonic_source(const std::vector<float> & f0,
        const std::vector<float> & weights, float bias, std::mt19937 & rng) {
    std::uniform_real_distribution<double> angle(-pi, pi);
    std::normal_distribution<float> noise;
    double phase[source_bins] = {};
    double cycles[source_bins] = {};
    for (int h = 1; h < source_bins; ++h) {
        phase[h] = angle(rng);
    }
    std::vector<float> pcm(f0.size() * samples_per_mel);
    for (size_t t = 0; t < pcm.size(); ++t) {
        const float frequency = f0[t / samples_per_mel];
        const float voiced = frequency > 10.0f ? 1.0f : 0.0f;
        const float amplitude = voiced * 0.003f + (1.0f - voiced) * 0.1f / 3.0f;
        float merged = bias;
        for (int h = 0; h < source_bins; ++h) {
            cycles[h] += double(frequency) * (h + 1) / chatterbox_sample_rate;
            cycles[h] -= std::floor(cycles[h]);
            const float sinusoid = 0.1f * float(std::sin(2.0 * pi * cycles[h] + phase[h]));
            merged += weights[h] * (sinusoid * voiced + amplitude * noise(rng));
        }
        pcm[t] = std::tanh(merged);
    }
    return pcm;
}

std::vector<float> hann_window() {
    std::vector<float> window(source_fft);
    for (int i = 0; i < source_fft; ++i) {
        window[i] = 0.5f - 0.5f * std::cos(2.0f * float(pi) * i / source_fft);
    }
    return window;
}

std::vector<float> source_stft(const std::vector<float> & src, const std::vector<float> & window) {
    const auto n_wav = int64_t(src.size());
    const int frames = n_wav / source_hop + 1;
    std::vector<float> spec(size_t(frames) * 2 * source_bins);
    for (int frame = 0; frame < frames; ++frame) {
        const int64_t center = int64_t(frame) * source_hop - source_fft / 2;
        for (int k = 0; k < source_bins; ++k) {
            double re = 0.0, im = 0.0;
            for (int i = 0; i < source_fft; ++i) {
                int64_t idx = std::abs(center + i);
                if (idx >= n_wav) {
                    idx = 2 * (n_wav - 1) - idx;
                }
                const double sample = double(src[idx]) * window[i];
                const double a = 2.0 * pi * k * i / source_fft;
                re += sample * std::cos(a);
                im -= sample * std::sin(a);
            }
            spec[size_t(frame) * 2 * source_bins + k] = re;
            spec[size_t(frame) * 2 * source_bins + source_bins + k] = im;
        }
    }
    return spec;
}

std::vector<float> inverse_stft(const std::vector<float> & spec, size_t n_wav, const std::vector<float> & window) {
    const size_t frames = spec.size() / (2 * source_bins);
    const size_t samples = frames > 0 ? (frames - 1) * source_hop : 0;
    std::vector<double> accum(samples + source_fft, 0.0);
    std::vector<double> sums(samples + source_fft, 0.0);
    for (size_t frame = 0; frame < frames; ++frame) {
        const float * coefficients = spec.data() + frame * 2 * source_bins;
        for (int i = 0; i < source_fft; ++i) {
            double value = 0.0;
            for (int k = 0; k < source_bins; ++k) {
                const double mag = std::fmin(std::exp(double(coefficients[k])), 1e2);
                const double phase = std::sin(double(coefficients[source_bins + k]));
                const double a = 2.0 * pi * k * i / source_fft;
                const double weight = k == 0 || k == source_fft / 2 ? 1.0 : 2.0;
                value += weight * mag * (std::cos(phase) * std::cos(a) - std::sin(phase) * std::sin(a));
            }
            const size_t j = frame * source_hop + i;
            accum[j] += value / source_fft * window[i];
            sums[j] += double(window[i]) * window[i];
        }
    }

    if (samples < source_fft / 2) {
        throw std::runtime_error("Chatterbox vocoder returned too few samples");
    }
    std::vector<float> pcm(std::min(samples - source_fft / 2, n_wav));
    constexpr size_t fade_samples = chatterbox_sample_rate / 50;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const size_t j = i + source_fft / 2;
        const double value = sums[j] > 1e-11 ? accum[j] / sums[j] : 0.0;
        pcm[i] = std::clamp(value, -0.99, 0.99);
        if (i < 2 * fade_samples) {
            const double gain = i < fade_samples ? 0.0 : (std::cos(pi * (1.0 - double(i - fade_samples) / fade_samples)) + 1.0) / 2.0;
            pcm[i] *= float(gain);
        }
    }
    return pcm;
}

struct chatterbox_reference {
    std::vector<float> conditioning;
    std::vector<float> features;
    std::vector<float> speaker;
    std::vector<int32_t> codes;
};

chatterbox_reference builtin_reference(clip_ctx * projector, const std::string & name, int width) {
    const std::string voice = "voice." + (name.empty() ? std::string("default") : name);
    chatterbox_reference ref;
    ref.conditioning = read_tensor(projector, voice, width);
    ref.features = read_tensor(projector, voice + ".ref_feat", mel_bins);
    ref.speaker = read_tensor(projector, voice + ".ref_spk", 192);
    const auto ids = read_tensor(projector, voice + ".ref_tokens");
    for (float id : ids) {
        if (!(id >= 0.0f && id < speech_code_count) || id != std::trunc(id)) {
            throw std::runtime_error("invalid Chatterbox reference speech code");
        }
        ref.codes.push_back(id);
    }
    return ref;
}

std::vector<int32_t> tokenize_reference(clip_ctx * projector, int threads, const mtmd_audio_mel & feature) {
    clip_image_f32 dims {};
    dims.nx = feature.n_len;
    dims.ny = feature.n_mel;
    std::vector<int32_t> positions((feature.n_len + 3) / 4);
    std::iota(positions.begin(), positions.end(), 0);
    std::vector<float> fsq;
    clip_graph_chatterbox graph(projector, dims, clip_graph_chatterbox::stage::tokenize, 0, 0, 0, 0);
    clip_audio_generator_eval(projector, threads, graph.build(),
            {{"inp_raw", feature.data.data(), feature.data.size() * sizeof(float)},
             {"inp_pos", positions.data(), positions.size() * sizeof(int32_t)}}, {{"out_fsq", fsq}});
    if (fsq.size() != positions.size() * 8) {
        throw std::runtime_error("invalid Chatterbox reference token dimensions");
    }
    std::vector<int32_t> codes(positions.size());
    for (size_t t = 0; t < codes.size(); ++t) {
        for (int k = 7; k >= 0; --k) {
            const float value = fsq[8 * t + k];
            if (!std::isfinite(value)) {
                throw std::runtime_error("nonfinite Chatterbox reference token");
            }
            codes[t] = codes[t] * 3 + int(std::round(value * 0.9990000128746033f)) + 1;
        }
    }
    return codes;
}

std::vector<float> reference_xvector(clip_ctx * projector, int threads, const mtmd_audio_mel & feature) {
    clip_image_f32 dims {};
    dims.nx = feature.n_len;
    dims.ny = feature.n_mel;
    const int frames = (dims.nx + 1) / 2;
    if (frames < 2) {
        throw std::runtime_error("Chatterbox speaker reference is too short");
    }
    std::vector<float> counts((frames + 99) / 100, 1.0f);
    counts.back() = 100.0f / float(frames - (counts.size() - 1) * 100);
    std::vector<float> speaker;
    clip_graph_chatterbox_spkenc graph(projector, dims);
    clip_audio_generator_eval(projector, threads, graph.build(),
            {{"inp_raw", feature.data.data(), feature.data.size() * sizeof(float)},
             {"inp_segfix", counts.data(), counts.size() * sizeof(float)}}, {{"out_xvec", speaker}});
    return speaker;
}

std::vector<float> voice_conditioning(clip_ctx * projector, const mtmd_audio_mel & ve_mel,
        const std::vector<float> & pse, int n_e, bool multilingual) {
    const auto read_t = [&](const std::string & name, size_t size) {
        auto values = read_tensor(projector, name);
        if (values.empty() || (size && values.size() != size)) {
            throw std::runtime_error("invalid Chatterbox conditioning tensor: " + name);
        }
        return values;
    };

    // voice encoder (embeds_from_wavs): 3-layer lstm per 160-frame partial, the normalized partial embeddings are averaged
    const auto & mel = ve_mel.data;
    const int n_mel     = 40;
    const int n_partial = 160;
    const int n_h       = 256;
    const int step      = (int) lround((16000.0 / 1.3) / n_partial); // reference rate 1.3
    if (ve_mel.n_len < n_partial || mel.size() < (size_t) ve_mel.n_len * n_mel) {
        throw std::runtime_error("Chatterbox: voice encoder mel too short");
    }
    const int n_wins = (ve_mel.n_len - n_partial) / step + 1;

    std::vector<float> w_ih[3], w_hh[3], b_ih[3], b_hh[3];
    for (int l = 0; l < 3; ++l) {
        const std::string suffix = std::to_string(l);
        const size_t n_in = l == 0 ? n_mel : n_h;
        w_ih[l] = read_t("a.ve.lstm.weight_ih_l" + suffix, 4 * n_h * n_in);
        w_hh[l] = read_t("a.ve.lstm.weight_hh_l" + suffix, 4 * n_h * n_h);
        b_ih[l] = read_t("a.ve.lstm.bias_ih_l" + suffix, 4 * n_h);
        b_hh[l] = read_t("a.ve.lstm.bias_hh_l" + suffix, 4 * n_h);
    }
    const auto w_proj = read_t("a.ve.proj.weight", n_h * n_h);
    const auto b_proj = read_t("a.ve.proj.bias", n_h);

    std::vector<float> ve(n_h, 0.0f);
    std::vector<float> h((size_t) 3 * n_h), c((size_t) 3 * n_h), x(n_h), g((size_t) 4 * n_h);
    for (int p = 0; p < n_wins; p++) {
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(c.begin(), c.end(), 0.0f);
        for (int t = 0; t < n_partial; t++) {
            const float * in = mel.data() + (size_t) (p * step + t) * n_mel;
            int n_in = n_mel;
            for (int l = 0; l < 3; l++) {
                float * hl = h.data() + (size_t) l * n_h;
                float * cl = c.data() + (size_t) l * n_h;
                for (int j = 0; j < 4 * n_h; j++) {
                    double acc = b_ih[l][(size_t) j] + b_hh[l][(size_t) j];
                    const float * wi = w_ih[l].data() + (size_t) j * n_in;
                    for (int i = 0; i < n_in; i++) {
                        acc += (double) wi[i] * in[i];
                    }
                    const float * wh = w_hh[l].data() + (size_t) j * n_h;
                    for (int i = 0; i < n_h; i++) {
                        acc += (double) wh[i] * hl[i];
                    }
                    g[(size_t) j] = (float) acc;
                }
                // torch gate order: input, forget, cell, output
                for (int i = 0; i < n_h; i++) {
                    const float gi = 1.0f / (1.0f + expf(-g[(size_t) i]));
                    const float gf = 1.0f / (1.0f + expf(-g[(size_t) i + n_h]));
                    const float gc = tanhf(g[(size_t) i + 2 * n_h]);
                    const float go = 1.0f / (1.0f + expf(-g[(size_t) i + 3 * n_h]));
                    cl[i] = gf * cl[i] + gi * gc;
                    x[(size_t) i] = go * tanhf(cl[i]);
                }
                memcpy(hl, x.data(), (size_t) n_h * sizeof(float));
                in   = hl;
                n_in = n_h;
            }
        }
        // projected, relu'd, normalized partial embedding
        std::vector<float> e(n_h);
        double norm = 0.0;
        for (int o = 0; o < n_h; o++) {
            double acc = b_proj[(size_t) o];
            const float * w = w_proj.data() + (size_t) o * n_h;
            const float * hl = h.data() + (size_t) 2 * n_h;
            for (int i = 0; i < n_h; i++) {
                acc += (double) w[i] * hl[i];
            }
            e[(size_t) o] = (float) std::max(acc, 0.0);
            norm += (double) e[(size_t) o] * e[(size_t) o];
        }
        norm = sqrt(norm);
        if (!std::isfinite(norm) || norm == 0.0) {
            throw std::runtime_error("invalid Chatterbox speaker projection");
        }
        for (int o = 0; o < n_h; o++) {
            ve[(size_t) o] += (float) (e[(size_t) o] / norm);
        }
    }
    double norm = 0.0;
    for (float v : ve) {
        norm += (double) v * v;
    }
    norm = sqrt(norm);
    if (!std::isfinite(norm) || norm == 0.0) {
        throw std::runtime_error("invalid Chatterbox voice embedding");
    }
    for (float & v : ve) {
        v = (float) (v / norm);
    }

    // speaker projection row
    const auto w_spkr = read_t("a.cenc.spkr_enc.weight", size_t(n_e) * n_h);
    const auto b_spkr = read_t("a.cenc.spkr_enc.bias", n_e);
    std::vector<float> rows((size_t) n_e);
    for (int o = 0; o < n_e; o++) {
        double acc = b_spkr[(size_t) o];
        const float * w = w_spkr.data() + (size_t) o * n_h;
        for (int i = 0; i < n_h; i++) {
            acc += (double) w[i] * ve[(size_t) i];
        }
        rows[(size_t) o] = (float) acc;
    }

    // the perceiver runs its shared attention block as cross then self attention
    if (multilingual) {
        const auto query = read_t("a.cenc.perceiver.pre_attention_query", 0);
        const int    n_head = 4;
        const size_t n_ee   = (size_t) n_e * n_e;
        if (pse.empty() || pse.size() % n_e != 0 || query.size() % n_e != 0 || n_e % n_head != 0) {
            throw std::runtime_error("Chatterbox: reference speech embeddings required for the perceiver");
        }
        const auto ln_w = read_t("a.cenc.perceiver.attn.norm.weight", n_e);
        const auto ln_b = read_t("a.cenc.perceiver.attn.norm.bias", n_e);
        const auto wq = read_t("a.cenc.perceiver.attn.to_q.weight", n_ee);
        const auto bq = read_t("a.cenc.perceiver.attn.to_q.bias", n_e);
        const auto wk = read_t("a.cenc.perceiver.attn.to_k.weight", n_ee);
        const auto bk = read_t("a.cenc.perceiver.attn.to_k.bias", n_e);
        const auto wv = read_t("a.cenc.perceiver.attn.to_v.weight", n_ee);
        const auto bv = read_t("a.cenc.perceiver.attn.to_v.bias", n_e);
        const auto wo = read_t("a.cenc.perceiver.attn.proj_out.weight", n_ee);
        const auto bo = read_t("a.cenc.perceiver.attn.proj_out.bias", n_e);
        const auto emo = read_t("a.cenc.emotion_adv_fc.weight", n_e);
        const int d_head = n_e / n_head;

        auto layer_norm = [&](const float * in, float * out) {
            double mean = 0.0, var = 0.0;
            for (int i = 0; i < n_e; i++) {
                mean += in[i];
            }
            mean /= n_e;
            for (int i = 0; i < n_e; i++) {
                var += (in[i] - mean) * (in[i] - mean);
            }
            const double sd = sqrt(var / n_e + 1e-5);
            for (int i = 0; i < n_e; i++) {
                out[i] = (float) ((in[i] - mean) / sd * ln_w[(size_t) i] + ln_b[(size_t) i]);
            }
        };
        auto linear = [&](const std::vector<float> & w, const std::vector<float> & b,
                          const std::vector<float> & in, int n_rows, std::vector<float> & out) {
            out.resize((size_t) n_rows * n_e);
            for (int r = 0; r < n_rows; r++) {
                for (int o = 0; o < n_e; o++) {
                    double acc = b[(size_t) o];
                    const float * wr = w.data() + (size_t) o * n_e;
                    const float * ir = in.data() + (size_t) r * n_e;
                    for (int i = 0; i < n_e; i++) {
                        acc += (double) wr[i] * ir[i];
                    }
                    out[(size_t) r * n_e + o] = (float) acc;
                }
            }
        };
        auto attn_block = [&](const std::vector<float> & x1, int n1,
                              const std::vector<float> & x2, int n2, std::vector<float> & out) {
            std::vector<float> nx1((size_t) n1 * n_e), nx2((size_t) n2 * n_e);
            for (int r = 0; r < n1; r++) {
                layer_norm(x1.data() + (size_t) r * n_e, nx1.data() + (size_t) r * n_e);
            }
            for (int r = 0; r < n2; r++) {
                layer_norm(x2.data() + (size_t) r * n_e, nx2.data() + (size_t) r * n_e);
            }
            std::vector<float> q, k, v;
            linear(wq, bq, nx1, n1, q);
            linear(wk, bk, nx2, n2, k);
            linear(wv, bv, nx2, n2, v);

            std::vector<float> ctxt((size_t) n1 * n_e);
            std::vector<double> sc((size_t) n2);
            for (int hd = 0; hd < n_head; hd++) {
                const int off = hd * d_head;
                for (int t = 0; t < n1; t++) {
                    double mx = -1e30;
                    for (int s = 0; s < n2; s++) {
                        double acc = 0.0;
                        for (int i = 0; i < d_head; i++) {
                            acc += (double) q[(size_t) t * n_e + off + i] * k[(size_t) s * n_e + off + i];
                        }
                        sc[(size_t) s] = acc / sqrt((double) d_head);
                        mx = std::max(mx, sc[(size_t) s]);
                    }
                    double sum = 0.0;
                    for (int s = 0; s < n2; s++) {
                        sc[(size_t) s] = exp(sc[(size_t) s] - mx);
                        sum += sc[(size_t) s];
                    }
                    for (int i = 0; i < d_head; i++) {
                        double acc = 0.0;
                        for (int s = 0; s < n2; s++) {
                            acc += sc[(size_t) s] * v[(size_t) s * n_e + off + i];
                        }
                        ctxt[(size_t) t * n_e + off + i] = (float) (acc / sum);
                    }
                }
            }
            linear(wo, bo, ctxt, n1, out);
            for (size_t i = 0; i < out.size(); i++) {
                out[i] += x1[i];
            }
        };

        const int n_q = (int) (query.size() / n_e);
        std::vector<float> pre, p32;
        attn_block(query, n_q, pse, (int) (pse.size() / (size_t) n_e), pre);
        attn_block(pre, n_q, pre, n_q, p32);

        rows.insert(rows.end(), p32.begin(), p32.end());
        const float exaggeration = 0.5f; // reference default
        for (int i = 0; i < n_e; i++) {
            rows.push_back(emo[(size_t) i] * exaggeration);
        }
    }

    return rows;
}


chatterbox_reference file_reference(clip_ctx * projector, int threads, int width,
        const std::string & file, bool multilingual) {
    constexpr int rate = 16000;
    const auto pcm = mtmd_read_audio_file(file, rate, std::numeric_limits<int>::max());
    std::vector<mtmd_audio_mel> features;
    if (pcm.empty() || !mtmd_audio_chatterbox_reference(pcm, multilingual, features) || features.size() != 5) {
        throw std::runtime_error("could not process the Chatterbox speaker reference");
    }
    chatterbox_reference ref;
    ref.speaker = reference_xvector(projector, threads, features[0]);
    ref.codes = tokenize_reference(projector, threads, features[1]);
    ref.features = std::move(features[3].data);
    const auto tokens = tokenize_reference(projector, threads, features[2]);
    const auto * table = require_tensor(projector, "a.gen.code.out_embd.weight");
    const auto * pos = multilingual ? require_tensor(projector, "a.gen.t3.speech_pos_emb") : nullptr;
    if (table->ne[0] != width || (pos && (pos->ne[0] != width || size_t(pos->ne[1]) < tokens.size()))) {
        throw std::runtime_error("invalid Chatterbox reference embedding tables");
    }
    std::vector<float> rows(tokens.size() * width);
    std::vector<float> positions(width);
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] < 0 || tokens[i] >= table->ne[1]) {
            throw std::runtime_error("Chatterbox speaker code outside the embedding table");
        }
        float * row = rows.data() + i * width;
        read_tensor_rows(table, size_t(tokens[i]) * width, row, width);
        if (pos) {
            read_tensor_rows(pos, i * width, positions.data(), width);
            for (int d = 0; d < width; ++d) {
                row[d] += positions[d];
            }
        }
    }
    ref.conditioning = voice_conditioning(projector, features[4], rows, width, multilingual);
    if (!multilingual) {
        ref.conditioning.insert(ref.conditioning.end(), rows.begin(), rows.end());
    }
    return ref;
}

std::vector<float> vocode(clip_ctx * projector, int threads, const std::vector<int32_t> & codes,
        const chatterbox_reference & ref, bool multilingual, std::mt19937 & rng) {
    const auto & features = ref.features;
    const auto & speaker = ref.speaker;
    if (ref.codes.empty() || ref.codes.size() > 4096 || speaker.size() != 192 ||
            features.empty() || features.size() > ref.codes.size() * 2 * mel_bins) {
        throw std::runtime_error("invalid Chatterbox reference voice");
    }
    auto input = ref.codes;
    input.reserve(input.size() + codes.size() + 3);
    input.insert(input.end(), codes.begin(), codes.end());
    if (!multilingual) {
        input.insert(input.end(), 3, 4299);
    }
    const auto window = hann_window();
    clip_image_f32 dimensions {};
    dimensions.nx = dimensions.ny = 1;
    std::vector<float> mel, f0;
    {
        const auto pos1 = relative_positions(input.size());
        const auto pos2 = relative_positions(2 * input.size());
        const auto time = time_embedding(!multilingual);
        std::vector<float> noise(2 * input.size() * mel_bins);
        std::normal_distribution<float> normal;
        for (float & value : noise) {
            value = normal(rng);
        }
        clip_graph_chatterbox graph(projector, dimensions, clip_graph_chatterbox::stage::flow,
                input.size(), features.size() / mel_bins, 0, 0);
        const std::vector<clip_audio_input> inputs = {
            {"inp_tokens", input.data(), input.size() * sizeof(int32_t)},
            {"inp_prompt_feat", features.data(), features.size() * sizeof(float)},
            {"inp_xvec", speaker.data(), speaker.size() * sizeof(float)},
            {"inp_pos1", pos1.data(), pos1.size() * sizeof(float)},
            {"inp_pos2", pos2.data(), pos2.size() * sizeof(float)},
            {"inp_noise", noise.data(), noise.size() * sizeof(float)},
            {"inp_temb", time.data(), time.size() * sizeof(float)},
        };
        clip_audio_generator_eval(projector, threads, graph.build(), inputs, {{"out_mel", mel}, {"out_f0", f0}});
    }

    const auto weights = read_tensor(projector, "a.gen.hift.m_source.l_linear.weight", source_bins);
    const auto bias = read_tensor(projector, "a.gen.hift.m_source.l_linear.bias", 1);
    if (weights.size() != source_bins || bias.size() != 1 || f0.empty() || f0.size() * mel_bins != mel.size()) {
        throw std::runtime_error("invalid Chatterbox vocoder inputs");
    }
    const auto source = harmonic_source(f0, weights, bias.front(), rng);
    const auto stft = source_stft(source, window);
    std::vector<float> spec;
    clip_graph_chatterbox graph(projector, dimensions, clip_graph_chatterbox::stage::vocoder,
            0, 0, f0.size(), stft.size() / (2 * source_bins));
    clip_audio_generator_eval(projector, threads, graph.build(),
            {{"inp_mel", mel.data(), mel.size() * sizeof(float)}, {"inp_sstft", stft.data(), stft.size() * sizeof(float)}},
            {{"out_spec", spec}});
    return inverse_stft(spec, source.size(), window);
}

void decode_rows(llama_context * ctx, int width, const float * rows, int n_rows, llama_pos position, llama_seq_id seq) {
    const int n_batch = std::min<int>(n_rows, llama_n_batch(ctx));
    auto batch = llama_batch_init(n_batch, width, 1);
    int status = 0;
    for (int begin = 0; begin < n_rows && status == 0; begin += n_batch) {
        batch.n_tokens = std::min(n_batch, n_rows - begin);
        std::memcpy(batch.embd, rows + size_t(begin) * width, size_t(batch.n_tokens) * width * sizeof(float));
        for (int i = 0; i < batch.n_tokens; ++i) {
            batch.pos[i] = position + begin + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq;
            batch.logits[i] = begin + i + 1 == n_rows;
        }
        status = llama_decode(ctx, batch);
    }
    llama_batch_free(batch);
    if (status != 0) {
        throw std::runtime_error("Chatterbox backbone decode failed");
    }
}

} // namespace

std::vector<float> mtmd_chatterbox_speak(
        const char * path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu, bool flash_attn,
        const std::string & text, const std::string & voice, const std::string & language,
        const std::string & speaker_file, int max_tokens, uint32_t seed, const std::function<llama_token()> & sample) {
    const auto * vocab = llama_model_get_vocab(model);
    const int width = llama_model_n_embd_inp(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_token first_code;
    constexpr char code_marker[] = "<|speech_0|>";
    if (llama_tokenize(vocab, code_marker, sizeof(code_marker) - 1, &first_code, 1, false, true) != 1 ||
            first_code < 0 || first_code > n_vocab - (speech_code_count + 2) ||
            llama_vocab_bos(vocab) != first_code + speech_code_count ||
            llama_vocab_eos(vocab) != first_code + speech_code_count + 1) {
        throw std::runtime_error("invalid Chatterbox backbone vocabulary");
    }

    clip_context_params params {};
    params.ssd_services = llama_ssd_context_services(ctx);
    params.flash_attn_type = flash_attn ? CLIP_FLASH_ATTN_TYPE_AUTO : CLIP_FLASH_ATTN_TYPE_DISABLED;
    params.use_gpu = use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (params.use_gpu) {
        params.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(params.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    std::unique_ptr<clip_ctx, decltype(&clip_free)> projector(
            clip_init_chatterbox(path, params, llama_model_ssd_weights(model), width), clip_free);
    const bool multilingual = clip_audio_generator_tensor(projector.get(), "a.gen.t3.text_pos_emb") != nullptr;
    char guidance[8] = {};
    const bool paired = llama_model_meta_val_str(model, "llama.classifier_free_guidance", guidance, sizeof(guidance)) >= 0 &&
            std::string_view(guidance) == "true";
    if (multilingual != paired || (multilingual && llama_n_seq_max(ctx) < 2)) {
        throw std::runtime_error("Chatterbox projector does not match the backbone guidance and sequences");
    }

    std::string prompt = text;
    if (multilingual && !language.empty()) {
        std::string lang = language;
        std::transform(lang.begin(), lang.end(), lang.begin(), [](unsigned char ch) { return std::tolower(ch); });
        prompt = "[" + lang + "]" + prompt;
    }
    const int count = llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, false, true);
    if (count >= 0 || -int64_t(count) > llama_n_ctx_seq(ctx)) {
        throw std::runtime_error("Chatterbox prompt is empty or too long");
    }
    std::vector<llama_token> tokens(-count);
    if (llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), false, true) != -count) {
        throw std::runtime_error("could not tokenize Chatterbox prompt");
    }
    if (multilingual) {
        tokens.insert(tokens.begin(), 255);
        tokens.push_back(0);
    }
    tokens.push_back(llama_vocab_bos(vocab));

    const int threads = llama_n_threads(ctx);
    auto ref = speaker_file.empty() ? builtin_reference(projector.get(), voice, width)
                                   : file_reference(projector.get(), threads, width, speaker_file, multilingual);
    auto rows = std::move(ref.conditioning);
    auto uncond_rows = multilingual ? rows : std::vector<float>();
    const auto * text_pos = multilingual ? require_tensor(projector.get(), "a.gen.t3.text_pos_emb") : nullptr;
    const auto * speech_pos = multilingual ? require_tensor(projector.get(), "a.gen.t3.speech_pos_emb") : nullptr;
    if (rows.empty() || rows.size() / width + tokens.size() >= llama_n_ctx_seq(ctx) ||
            (multilingual && (text_pos->ne[0] != width || speech_pos->ne[0] != width ||
                size_t(text_pos->ne[1]) < tokens.size() - 1 || speech_pos->ne[1] < 2))) {
        throw std::runtime_error("Chatterbox voice and text exceed the available context or positions");
    }

    const auto embedding = [&](llama_token token, const ggml_tensor * positions, size_t offset, float * position, float * row) {
        if (!llama_model_read_token_embedding(model, token, row)) {
            throw std::runtime_error("could not read Chatterbox token embedding");
        }
        if (positions) {
            read_tensor_rows(positions, offset * width, position, width);
            for (int i = 0; i < width; ++i) {
                row[i] += position[i];
            }
        }
    };
    std::vector<float> position_values(width);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const bool bos = i + 1 == tokens.size();
        const size_t at = rows.size();
        rows.resize(at + width);
        embedding(tokens[i], bos ? speech_pos : text_pos, bos ? 0 : i, position_values.data(), rows.data() + at);
        if (multilingual) {
            const float * uncond = bos ? rows.data() + at : position_values.data();
            uncond_rows.insert(uncond_rows.end(), uncond, uncond + width);
        }
    }

    auto memory = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(memory, 0, 0, -1) || (multilingual && !llama_memory_seq_rm(memory, 1, 0, -1))) {
        throw std::runtime_error("could not reset Chatterbox sequences");
    }
    std::vector<float> conditional(multilingual ? n_vocab : 0);
    const auto cfg = [&] {
        const auto * logits = llama_get_logits_ith(ctx, -1);
        std::copy(logits, logits + n_vocab, conditional.begin());
    };
    const auto cfg_mix = [&] {
        auto * logits = llama_get_logits_ith(ctx, -1);
        for (int i = 0; i < n_vocab; ++i) {
            logits[i] = conditional[i] + 0.5f * (conditional[i] - logits[i]);
        }
    };
    llama_pos current = rows.size() / width;
    decode_rows(ctx, width, rows.data(), current, 0, 0);
    if (multilingual) {
        cfg();
        decode_rows(ctx, width, uncond_rows.data(), current, 0, 1);
        cfg_mix();
    }
    int limit = int(llama_n_ctx_seq(ctx)) - current;
    if (max_tokens >= 0) {
        limit = std::min(limit, max_tokens);
    }
    if (multilingual) {
        limit = std::min<int64_t>(limit, speech_pos->ne[1] - 1);
    }
    std::vector<int32_t> codes;
    std::vector<float> row(width);
    for (int i = 0; i < limit; ++i) {
        const llama_token token = sample();
        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }
        if (token < 0 || token >= n_vocab) {
            throw std::runtime_error("Chatterbox sampler returned an invalid token");
        }
        if (token >= first_code && token < first_code + speech_code_count) {
            codes.push_back(token - first_code);
        }
        if (i + 1 == limit) {
            break;
        }
        embedding(token, speech_pos, i + 1, position_values.data(), row.data());
        decode_rows(ctx, width, row.data(), 1, current, 0);
        if (multilingual) {
            cfg();
            decode_rows(ctx, width, row.data(), 1, current, 1);
            cfg_mix();
        }
        ++current;
    }
    if (codes.empty()) {
        throw std::runtime_error("Chatterbox generated no audio codes");
    }
    std::mt19937 rng(seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : seed);
    return vocode(projector.get(), threads, codes, ref, multilingual, rng);
}
