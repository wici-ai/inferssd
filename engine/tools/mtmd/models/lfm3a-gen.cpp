#include "../clip-graph.h"
#include "../lfm3a-codec.h"
#include "../mtmd-audio.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace {

constexpr int wav_width = 512;
constexpr float wav_eps = 1e-5f;
constexpr int wav_window = 30;
constexpr int wav_prefix = wav_window - 1;
constexpr int stft_per_code = 6;
constexpr int n_fft = 1280;
constexpr int hop = 320;
constexpr int n_bins = n_fft / 2 + 1;
constexpr int max_codec_frames = 64;

struct lfm3a_layer {
    ggml_tensor * op_norm = nullptr;
    ggml_tensor * op_post_norm = nullptr;
    ggml_tensor * ff_norm = nullptr;
    ggml_tensor * ff_post_norm = nullptr;
    ggml_tensor * ff_gate = nullptr;
    ggml_tensor * ff_up = nullptr;
    ggml_tensor * ff_down = nullptr;
    ggml_tensor * q = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    ggml_tensor * o = nullptr;
    ggml_tensor * q_norm = nullptr;
    ggml_tensor * k_norm = nullptr;
    ggml_tensor * gate = nullptr;
    ggml_tensor * conv_in = nullptr;
    ggml_tensor * conv_kernel = nullptr;
    ggml_tensor * conv_out = nullptr;
    std::vector<float> state_a;
    std::vector<float> state_b;
};

ggml_tensor * require_tensor(clip_ctx * clip, const std::string & name) {
    auto * tensor = clip_audio_generator_tensor(clip, name.c_str());
    if (!tensor) {
        throw std::runtime_error("missing LFM3 Audio tensor " + name);
    }
    return tensor;
}

lfm3a_layer load_layer(clip_ctx * clip, const std::string & prefix, bool wav) {
    lfm3a_layer layer;
    const auto weight = [&](const char * stem) { return require_tensor(clip, prefix + stem + ".weight"); };
    layer.op_norm = weight("ln1");
    layer.ff_norm = weight("ln2");
    layer.ff_gate = weight("ffn_gate");
    layer.ff_up = weight("ffn_up");
    layer.ff_down = weight("ffn_down");
    if (wav) {
        layer.op_post_norm = weight("attn_post_norm");
        layer.ff_post_norm = weight("ffn_post_norm");
        layer.conv_kernel = clip_audio_generator_tensor(clip, (prefix + "conv_dw.weight").c_str());
    }
    if (layer.conv_kernel) {
        layer.conv_in = weight("conv_pw1");
        layer.conv_out = weight("conv_pw2");
        if (layer.conv_kernel->ne[0] < 2 || layer.conv_kernel->ne[1] != wav_width) {
            throw std::runtime_error("invalid LFM3 Audio codec convolution geometry");
        }
        layer.state_a.resize((layer.conv_kernel->ne[0] - 1) * wav_width);
    } else {
        layer.q = weight("attn_q");
        layer.k = weight("attn_k");
        layer.v = weight("attn_v");
        layer.o = weight("attn_out");
        layer.q_norm = weight("attn_q_norm");
        layer.k_norm = weight("attn_k_norm");
        layer.gate = weight("attn_gate");
        const auto head_dim = layer.q_norm->ne[0];
        if (head_dim < 1 || layer.k_norm->ne[0] != head_dim || layer.q->ne[1] % head_dim ||
                layer.k->ne[1] % head_dim || layer.v->ne[1] != layer.k->ne[1] ||
                layer.q->ne[1] % layer.k->ne[1] || layer.gate->ne[1] != layer.q->ne[1] / head_dim) {
            throw std::runtime_error("invalid LFM3 Audio grouped attention geometry");
        }
        if (wav) {
            layer.state_a.resize(wav_prefix * layer.k->ne[1]);
            layer.state_b.resize(wav_prefix * layer.v->ne[1]);
        }
    }
    return layer;
}

} // namespace

struct mtmd_lfm3a_codec {
    clip_ctx * clip;
    ggml_tensor * code_embd;
    ggml_tensor * feedback;
    ggml_tensor * code_proj;
    ggml_tensor * code_bias;
    ggml_tensor * code_norm;
    ggml_tensor * head_norm;
    ggml_tensor * mask_embd;
    ggml_tensor * levels;
    ggml_tensor * levels_proj;
    ggml_tensor * levels_bias;
    ggml_tensor * wav_in;
    ggml_tensor * wav_in_bias;
    ggml_tensor * wav_out;
    ggml_tensor * wav_out_bias;
    ggml_tensor * wav_norm;
    std::vector<lfm3a_layer> predictor;
    std::vector<lfm3a_layer> decoder;
    mtmd_audio_streaming_istft istft{n_fft, hop};
    int32_t pos = 0;

    explicit mtmd_lfm3a_codec(clip_ctx * ctx);
};

mtmd_lfm3a_codec::mtmd_lfm3a_codec(clip_ctx * ctx) : clip(ctx) {
    const auto weight = [&](const char * name) { return require_tensor(clip, name); };
    code_embd = weight("a.gen.code.embd.weight");
    feedback = weight("a.gen.code.out_embd.weight");
    code_proj = weight("a.gen.code.proj_in.weight");
    code_bias = weight("a.gen.code.proj_in.bias");
    code_norm = weight("a.gen.code.output_norm.weight");
    head_norm = weight("a.gen.code.head_norm.weight");
    mask_embd = weight("a.gen.code.mask_embd");
    levels = weight("a.gen.wav.quant.first.codebook.weight");
    levels_proj = weight("a.gen.wav.quant.first.out_proj.weight");
    levels_bias = weight("a.gen.wav.quant.first.out_proj.bias");
    wav_in = weight("a.gen.wav.tfm.in_proj.weight");
    wav_in_bias = weight("a.gen.wav.tfm.in_proj.bias");
    wav_out = weight("a.gen.wav.tfm.out_proj.weight");
    wav_out_bias = weight("a.gen.wav.tfm.out_proj.bias");
    wav_norm = weight("a.gen.wav.tfm.output_norm.weight");
    const auto & hp = *clip_get_hparams(clip);
    if (code_embd->ne[0] != hp.n_embd || code_embd->ne[2] != lfm3a_codebooks ||
            code_embd->ne[1] != levels->ne[1] + 1 || feedback->ne[0] != hp.projection_dim ||
            feedback->ne[1] != code_embd->ne[1] * lfm3a_codebooks || code_proj->ne[0] != hp.projection_dim ||
            code_proj->ne[1] != int64_t(hp.n_embd) * lfm3a_codebooks || levels_proj->ne[0] != levels->ne[0] * lfm3a_codebooks ||
            wav_in->ne[1] != wav_width || wav_out->ne[0] != wav_width || wav_out->ne[1] != 2 * n_bins) {
        throw std::runtime_error("incompatible LFM3 Audio codebook or codec dimensions");
    }
    for (int i = 0; i < hp.n_layer; ++i) {
        predictor.push_back(load_layer(clip, "a.gen.code.blk." + std::to_string(i) + ".", false));
    }
    for (int i = 0; i < 8; ++i) {
        decoder.push_back(load_layer(clip, "a.gen.wav.tfm.blk." + std::to_string(i) + ".", true));
    }
}

namespace {

struct codec_graph : clip_graph {
    mtmd_lfm3a_codec & codec;
    const float * hidden;
    const std::vector<int32_t> & codes;
    bool waveform;
    std::vector<int32_t> indices;
    std::vector<int32_t> positions;
    std::vector<float> known;
    std::vector<float> mask;
    std::vector<clip_audio_input> inputs;
    std::vector<clip_audio_output> outputs;

    codec_graph(mtmd_lfm3a_codec & codec, const clip_image_f32 & dummy, const float * hidden,
            const std::vector<int32_t> & codes, bool waveform)
        : clip_graph(codec.clip, dummy), codec(codec), hidden(hidden), codes(codes), waveform(waveform) {}

    ggml_cgraph * build() override;
    ggml_tensor * code_step();
    ggml_tensor * waveform_step();
    ggml_tensor * layer(ggml_tensor * cur, lfm3a_layer & weights, float layer_eps, int il, ggml_tensor * pos, ggml_tensor * mask);

    ggml_tensor * input(ggml_type type, int64_t width, int64_t height, const char * name, const void * data) {
        auto * t = ggml_new_tensor_2d(ctx0, type, width, height);
        ggml_set_name(t, name);
        ggml_set_input(t);
        inputs.push_back({t->name, data, ggml_nbytes(t)});
        return t;
    }

    void output(ggml_tensor * t, const char * name, std::vector<float> & values) {
        ggml_set_name(t, name);
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
        outputs.push_back({t->name, values});
    }
};

ggml_tensor * codec_graph::layer(ggml_tensor * cur, lfm3a_layer & w, float layer_eps, int il,
        ggml_tensor * pos, ggml_tensor * kq_mask) {
    auto * residual = cur;
    const int64_t steps = cur->ne[1];
    const int64_t width = cur->ne[0];
    const std::string suffix = "_" + std::to_string(il);
    cur = build_norm(cur, w.op_norm, nullptr, NORM_TYPE_RMS, layer_eps, il);
    if (w.conv_kernel) {
        auto * bcx = build_mm(w.conv_in, cur);
        auto * b = ggml_view_2d(ctx0, bcx, width, steps, bcx->nb[1], 0);
        auto * c = ggml_view_2d(ctx0, bcx, width, steps, bcx->nb[1], ggml_row_size(bcx->type, width));
        auto * x = ggml_view_2d(ctx0, bcx, width, steps, bcx->nb[1], ggml_row_size(bcx->type, 2 * width));
        auto * bx = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul(ctx0, b, x)));
        const auto taps = w.conv_kernel->ne[0] - 1;
        auto * prefix = input(GGML_TYPE_F32, taps, width, ("conv_in" + suffix).c_str(), w.state_a.data());
        bx = ggml_concat(ctx0, prefix, bx, 0);
        auto * tail = ggml_view_2d(ctx0, bx, taps, width, bx->nb[1], steps * bx->nb[0]);
        output(ggml_cont(ctx0, tail), ("conv_out" + suffix).c_str(), w.state_a);
        cur = ggml_ssm_conv(ctx0, ggml_reshape_3d(ctx0, bx, bx->ne[0], width, 1), w.conv_kernel);
        cur = ggml_mul(ctx0, c, ggml_reshape_2d(ctx0, cur, width, steps));
        cur = build_mm(w.conv_out, cur);
    } else {
        const auto head_dim = w.q_norm->ne[0];
        const auto heads = w.q->ne[1] / head_dim;
        const auto heads_kv = w.k->ne[1] / head_dim;
        auto * q = ggml_reshape_3d(ctx0, build_mm(w.q, cur), head_dim, heads, steps);
        auto * k = ggml_reshape_3d(ctx0, build_mm(w.k, cur), head_dim, heads_kv, steps);
        auto * v = build_mm(w.v, cur);
        q = build_norm(q, w.q_norm, nullptr, NORM_TYPE_RMS, layer_eps, il);
        k = build_norm(k, w.k_norm, nullptr, NORM_TYPE_RMS, layer_eps, il);
        q = ggml_rope_ext(ctx0, q, pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1, 0, 1, 0, 0);
        k = ggml_rope_ext(ctx0, k, pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0, 1000000.0f, 1, 0, 1, 0, 0);
        k = ggml_reshape_2d(ctx0, k, w.k->ne[1], steps);
        if (waveform) {
            auto * cached_k = input(GGML_TYPE_F32, k->ne[0], wav_prefix, ("k_in" + suffix).c_str(), w.state_a.data());
            auto * cached_v = input(GGML_TYPE_F32, v->ne[0], wav_prefix, ("v_in" + suffix).c_str(), w.state_b.data());
            k = ggml_concat(ctx0, cached_k, k, 1);
            v = ggml_concat(ctx0, cached_v, v, 1);
            auto * recent_k = ggml_view_2d(ctx0, k, k->ne[0], wav_prefix, k->nb[1], steps * k->nb[1]);
            auto * recent_v = ggml_view_2d(ctx0, v, v->ne[0], wav_prefix, v->nb[1], steps * v->nb[1]);
            output(ggml_cont(ctx0, recent_k), ("k_out" + suffix).c_str(), w.state_a);
            output(ggml_cont(ctx0, recent_v), ("v_out" + suffix).c_str(), w.state_b);
        }
        k = ggml_reshape_3d(ctx0, k, head_dim, heads_kv, k->ne[1]);
        v = ggml_reshape_3d(ctx0, v, head_dim, heads_kv, v->ne[1]);
        auto * attention = build_attn(nullptr, nullptr, q, k, v, kq_mask, 1.0f / std::sqrt(float(head_dim)), il);
        auto * gate = ggml_sigmoid(ctx0, build_mm(w.gate, cur));
        attention = ggml_mul(ctx0, ggml_reshape_3d(ctx0, attention, head_dim, heads, steps),
                             ggml_reshape_3d(ctx0, gate, 1, heads, steps));
        cur = build_mm(w.o, ggml_reshape_2d(ctx0, attention, head_dim * heads, steps));
    }
    if (w.op_post_norm) {
        cur = build_norm(cur, w.op_post_norm, nullptr, NORM_TYPE_RMS, layer_eps, il);
    }
    residual = ggml_add(ctx0, residual, cur);
    cur = build_norm(residual, w.ff_norm, nullptr, NORM_TYPE_RMS, layer_eps, il);
    cur = build_ffn(cur, w.ff_up, nullptr, w.ff_gate, nullptr, w.ff_down, nullptr, FFN_SILU, il);
    if (w.ff_post_norm) {
        cur = build_norm(cur, w.ff_post_norm, nullptr, NORM_TYPE_RMS, layer_eps, il);
    }
    return ggml_add(ctx0, residual, cur);
}

ggml_tensor * codec_graph::code_step() {
    const int64_t vocab = codec.code_embd->ne[1];
    indices.resize(lfm3a_codebooks);
    known.resize(lfm3a_codebooks);
    for (int i = 0; i < lfm3a_codebooks; ++i) {
        indices[i] = i * vocab + std::max<int32_t>(0, codes[i]);
        known[i] = codes[i] >= 0 ? 1.0f : 0.0f;
    }
    auto * id = input(GGML_TYPE_I32, lfm3a_codebooks, 1, "codes", indices.data());
    if (!hidden) {
        auto * fb = ggml_get_rows(ctx0, codec.feedback, id);
        fb = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, fb)));
        return ggml_reshape_2d(ctx0, fb, n_mmproj_embd, 1);
    }
    auto * h = input(GGML_TYPE_F32, n_mmproj_embd, 1, "hidden", hidden);
    auto * known_mask = input(GGML_TYPE_F32, 1, lfm3a_codebooks, "known", known.data());
    auto * cur = ggml_reshape_2d(ctx0, ggml_add(ctx0, build_mm(codec.code_proj, h), codec.code_bias), n_embd, lfm3a_codebooks);
    auto * tok = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, codec.code_embd, n_embd, vocab * lfm3a_codebooks), id);
    tok = ggml_mul(ctx0, tok, known_mask);
    auto * masked = ggml_mul(ctx0, ggml_repeat(ctx0, codec.mask_embd, cur), ggml_scale_bias(ctx0, known_mask, -1.0f, 1.0f));
    cur = ggml_add(ctx0, cur, ggml_add(ctx0, tok, masked));
    auto * pos = ggml_cast(ctx0, ggml_arange(ctx0, 0, lfm3a_codebooks, 1), GGML_TYPE_I32);
    for (int i = 0; i < n_layer; ++i) {
        cur = layer(cur, codec.predictor[i], eps, i, pos, nullptr);
    }
    cur = build_norm(cur, codec.code_norm, nullptr, NORM_TYPE_RMS, eps, -1);
    cur = build_norm(cur, codec.head_norm, nullptr, NORM_TYPE_RMS, eps, -1);
    cur = ggml_mul_mat(ctx0, codec.code_embd, ggml_reshape_3d(ctx0, cur, n_embd, 1, lfm3a_codebooks));
    return ggml_reshape_2d(ctx0, cur, vocab, lfm3a_codebooks);
}

ggml_tensor * codec_graph::waveform_step() {
    const int frames = codes.size() / lfm3a_codebooks;
    const int steps = frames * stft_per_code;
    auto * id = input(GGML_TYPE_I32, codes.size(), 1, "codes", codes.data());
    auto * q = ggml_get_rows(ctx0, codec.levels, id);
    q = ggml_reshape_2d(ctx0, q, q->ne[0] * lfm3a_codebooks, frames);
    auto * cur = ggml_add(ctx0, build_mm(codec.levels_proj, q), codec.levels_bias);
    cur = ggml_add(ctx0, build_mm(codec.wav_in, cur), codec.wav_in_bias);
    cur = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, cur, wav_width, 1, frames), wav_width, stft_per_code, frames, 1);
    cur = ggml_reshape_2d(ctx0, cur, wav_width, steps);
    positions.resize(steps);
    std::iota(positions.begin(), positions.end(), codec.pos);
    auto * pos = input(GGML_TYPE_I32, steps, 1, "positions", positions.data());
    const int kv_width = wav_prefix + steps;
    mask.assign(size_t(kv_width) * steps, -INFINITY);
    for (int i = 0; i < steps; ++i) {
        auto * row = mask.data() + size_t(i) * kv_width;
        std::fill(row + std::max(i, wav_prefix - codec.pos), row + i + wav_prefix + 1, 0.0f);
    }
    auto * kq_mask = input(GGML_TYPE_F32, kv_width, steps, "mask", mask.data());
    if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
        kq_mask = ggml_cast(ctx0, kq_mask, GGML_TYPE_F16);
    }
    for (size_t i = 0; i < codec.decoder.size(); ++i) {
        cur = layer(cur, codec.decoder[i], wav_eps, int(i), pos, kq_mask);
    }
    cur = build_norm(cur, codec.wav_norm, nullptr, NORM_TYPE_RMS, wav_eps, -1);
    return ggml_add(ctx0, build_mm(codec.wav_out, cur), codec.wav_out_bias);
}

ggml_cgraph * codec_graph::build() {
    auto * cur = waveform ? waveform_step() : code_step();
    ggml_set_name(cur, "result");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return gf;
}

} // namespace

mtmd_lfm3a_codec * mtmd_lfm3a_codec_create(clip_ctx * clip) {
    return new mtmd_lfm3a_codec(clip);
}

void mtmd_lfm3a_codec_free(mtmd_lfm3a_codec * codec) {
    delete codec;
}

void mtmd_lfm3a_code_step(mtmd_lfm3a_codec * codec, int threads, const float * hidden,
        const std::vector<int32_t> & codes, std::vector<float> & out) {
    const int min_code = hidden ? -1 : 0;
    if (codes.size() != lfm3a_codebooks || std::any_of(codes.begin(), codes.end(), [&](int32_t code) {
        return code < min_code || code >= codec->code_embd->ne[1];
    })) {
        throw std::runtime_error("invalid LFM3 Audio depthformer codes");
    }
    clip_image_f32 dummy;
    dummy.nx = 1;
    dummy.ny = 1;
    codec_graph graph(*codec, dummy, hidden, codes, false);
    auto * gf = graph.build();
    graph.outputs.push_back({"result", out});
    clip_audio_generator_eval(codec->clip, threads, gf, graph.inputs, graph.outputs);
}

std::vector<float> mtmd_lfm3a_decode(mtmd_lfm3a_codec * codec, int threads, const std::vector<int32_t> & codes) {
    if (codes.empty()) {
        auto tail = codec->istft.flush();
        constexpr size_t trim = (n_fft - hop) / 2;
        tail.resize(tail.size() - std::min(tail.size(), trim));
        codec->istft.reset();
        codec->pos = 0;
        for (auto & layer : codec->decoder) {
            std::fill(layer.state_a.begin(), layer.state_a.end(), 0.0f);
            std::fill(layer.state_b.begin(), layer.state_b.end(), 0.0f);
        }
        return tail;
    }
    if (codes.size() % lfm3a_codebooks || codes.size() / lfm3a_codebooks > max_codec_frames ||
            std::any_of(codes.begin(), codes.end(), [&](int32_t code) { return code < 0 || code >= codec->levels->ne[1]; })) {
        throw std::runtime_error("invalid LFM3 Audio codec frames");
    }
    clip_image_f32 dummy;
    dummy.nx = 1;
    dummy.ny = 1;
    codec_graph graph(*codec, dummy, nullptr, codes, true);
    auto * gf = graph.build();
    std::vector<float> features;
    graph.outputs.push_back({"result", features});
    clip_audio_generator_eval(codec->clip, threads, gf, graph.inputs, graph.outputs);
    const int frames = features.size() / (2 * n_bins);
    codec->pos += frames;
    std::vector<float> pcm, spectrum(2 * n_bins);
    for (int i = 0; i < frames; ++i) {
        const auto * row = features.data() + size_t(i) * 2 * n_bins;
        for (int j = 0; j < n_bins; ++j) {
            const float mag = std::exp(row[j]);
            spectrum[2 * j] = mag * std::cos(row[n_bins + j]);
            spectrum[2 * j + 1] = mag * std::sin(row[n_bins + j]);
        }
        auto audio = codec->istft.process_frame(spectrum.data());
        pcm.insert(pcm.end(), audio.begin(), audio.end());
    }
    return pcm;
}
