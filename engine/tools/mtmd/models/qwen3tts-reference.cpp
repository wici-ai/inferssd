#include "../qwen3tts-reference.h"

#include "../pockettts-graph.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

constexpr std::array<int, 4> seanet_ratios = {4, 5, 6, 8};
constexpr int mimi_heads = 8;
constexpr int downsample_stride = 2;
constexpr int code_groups = 16;
constexpr char ref_codebook[] = "a.gen.enc.quant.rest.codebook.weight";
constexpr char pcm_input[] = "qwen3tts_reference_pcm";
constexpr char rows_output[] = "qwen3tts_reference_rows";
constexpr char codes_output[] = "qwen3tts_reference_codes";

ggml_tensor * required(const clip_ctx * clip, const std::string & name) {
    auto * result = clip_audio_generator_tensor(clip, name.c_str());
    if (!result) {
        throw std::runtime_error("missing Qwen3-TTS reference tensor " + name);
    }
    return result;
}

pockettts_codec load_mimi(const clip_ctx * clip) {
    pockettts_codec codec;
    const auto pair = [&](const std::string & name, ggml_tensor * & w, ggml_tensor * & b) {
        w = required(clip, name + ".weight");
        b = required(clip, name + ".bias");
    };
    const auto conv = [&](const std::string & name, ggml_tensor * & w, ggml_tensor * & b, int64_t in_ch, int stride) {
        pair(name, w, b);
        if (w->type != GGML_TYPE_F32 || w->ne[0] < stride || w->ne[1] != in_ch || w->ne[3] != 1 ||
                b->type != GGML_TYPE_F32 || !ggml_is_vector(b) || b->ne[0] != w->ne[2]) {
            throw std::runtime_error("invalid Qwen3-TTS reference convolution " + name);
        }
        return w->ne[2];
    };

    auto & sea = codec.seanet;
    int64_t channels = conv("a.seanet.conv_in", sea.conv_in_w, sea.conv_in_b, 1, 1);
    for (size_t i = 0; i < seanet_ratios.size(); ++i) {
        const auto name = "a.seanet.blk." + std::to_string(i);
        auto & block = sea.stages[i];
        const auto hidden = conv(name + ".res_conv1", block.res_conv1_w, block.res_conv1_b, channels, 1);
        if (conv(name + ".res_conv2", block.res_conv2_w, block.res_conv2_b, hidden, 1) != channels) {
            throw std::runtime_error("invalid Qwen3-TTS reference convolution residual " + name);
        }
        channels = conv(name + ".scale_conv", block.scale_conv_w, block.scale_conv_b, channels, seanet_ratios[i]);
    }
    channels = conv("a.seanet.conv_out", sea.conv_out_w, sea.conv_out_b, channels, 1);

    codec.resample = required(clip, "a.downsample.conv.weight");
    if (channels % (2 * mimi_heads) != 0 || codec.resample->type != GGML_TYPE_F32 ||
            codec.resample->ne[0] < downsample_stride || codec.resample->ne[1] != channels ||
            codec.resample->ne[3] != 1) {
        throw std::runtime_error("invalid Qwen3-TTS reference transformer or downsampler width");
    }

    for (size_t i = 0; i < 64; ++i) {
        const auto name = "a.gen.enc.tfm.blk." + std::to_string(i);
        if (!clip_audio_generator_tensor(clip, (name + ".ln1.weight").c_str())) {
            break;
        }
        auto & layer = codec.layers.emplace_back();
        pair(name + ".ln1", layer.ln_1_w, layer.ln_1_b);
        pair(name + ".ln2", layer.ln_2_w, layer.ln_2_b);
        layer.q_w = required(clip, name + ".attn_q.weight");
        layer.k_w = required(clip, name + ".attn_k.weight");
        layer.v_w = required(clip, name + ".attn_v.weight");
        layer.o_w = required(clip, name + ".attn_out.weight");
        layer.ls_1_w = required(clip, name + ".ls1.weight");
        layer.ls_2_w = required(clip, name + ".ls2.weight");
        layer.ff_up_w = required(clip, name + ".ffn_up.weight");
        layer.ff_down_w = required(clip, name + ".ffn_down.weight");
        const auto matrix = [](const ggml_tensor * w, int64_t in, int64_t out) {
            return ggml_is_matrix(w) && w->ne[0] == in && w->ne[1] == out;
        };
        if (!matrix(layer.q_w, channels, channels) || !matrix(layer.k_w, channels, channels) ||
                !matrix(layer.v_w, channels, channels) || !matrix(layer.o_w, channels, channels) ||
                !matrix(layer.ff_up_w, channels, layer.ff_up_w->ne[1]) ||
                !matrix(layer.ff_down_w, layer.ff_up_w->ne[1], channels)) {
            throw std::runtime_error("invalid Qwen3-TTS reference transformer geometry " + name);
        }
        for (const auto * vec : {layer.ln_1_w, layer.ln_1_b, layer.ln_2_w, layer.ln_2_b, layer.ls_1_w, layer.ls_2_w}) {
            if (!ggml_is_vector(vec) || vec->ne[0] != channels || vec->type != GGML_TYPE_F32) {
                throw std::runtime_error("invalid Qwen3-TTS reference normalization " + name);
            }
        }
    }
    if (codec.layers.empty()) {
        throw std::runtime_error("missing Qwen3-TTS reference transformer");
    }
    return codec;
}

struct reference_graph final : pockettts_codec_graph {
    reference_graph(clip_ctx * clip, const clip_image_f32 & shape, size_t n_samples)
        : pockettts_codec_graph(clip, shape), clip(clip), pcm_size(n_samples) {
        f32_im2col = true;
        pad_replicate_end = true;
    }

    ggml_cgraph * build() override {
        const auto codec = load_mimi(clip);
        auto * first_proj = required(clip, "a.gen.enc.quant.first.in_proj.weight");
        auto * first_book = required(clip, "a.gen.enc.quant.first.codebook.weight");
        auto * rest_proj = required(clip, "a.gen.enc.quant.rest.in_proj.weight");
        auto * rest_book = required(clip, ref_codebook);
        auto * first_embd = required(clip, "a.gen.code.out_embd.weight");
        auto * rest_embd = required(clip, "a.gen.code.embd.weight");

        const auto valid_book = [&](const ggml_tensor * w, const ggml_tensor * book, const ggml_tensor * embd, int streams) {
            return ggml_is_matrix(w) && w->ne[0] == codec.resample->ne[2] && w->ne[1] == book->ne[0] &&
                book->ne[1] <= embd->ne[1] && book->ne[2] == streams && book->ne[3] == 1 &&
                embd->ne[0] == n_mmproj_embd && embd->ne[2] == streams && embd->ne[3] == 1 &&
                book->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32;
        };
        if (!valid_book(first_proj, first_book, first_embd, 1) ||
                !valid_book(rest_proj, rest_book, rest_embd, code_groups - 1)) {
            throw std::runtime_error("invalid Qwen3-TTS reference codebook geometry");
        }

        auto * waveform = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, pcm_size, 1);
        ggml_set_name(waveform, pcm_input);
        ggml_set_input(waveform);

        auto * cur = seanet_encode(waveform, codec.seanet, seanet_ratios.data(), seanet_ratios.size());
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cur = transformer(cur, codec, mimi_heads, 1e-5f, GGML_ROPE_TYPE_NEOX, FFN_GELU_ERF);
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
        cur = conv1d(cur, codec.resample, nullptr, downsample_stride, 1, true);
        cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));

        auto * semantic = nearest(build_mm(first_proj, cur), first_book);
        auto * rows = ggml_get_rows(ctx0, first_embd, semantic);
        auto * codes = ggml_reshape_2d(ctx0, semantic, semantic->ne[0], 1);
        auto * residual = build_mm(rest_proj, cur);
        for (int g = 0; g < code_groups - 1; ++g) {
            auto * book = group(rest_book, g);
            auto * code = nearest(residual, book);
            if (g < code_groups - 2) {
                residual = ggml_sub(ctx0, residual, ggml_get_rows(ctx0, book, code));
            }
            rows = ggml_add(ctx0, rows, ggml_get_rows(ctx0, group(rest_embd, g), code));
            codes = ggml_concat(ctx0, codes, ggml_reshape_2d(ctx0, code, code->ne[0], 1), 1);
        }

        // The shared audio evaluator reads F32 outputs. Codec indices are exactly
        // representable as floats, and transposing makes the result frame-major.
        codes = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_cast(ctx0, codes, GGML_TYPE_F32)));
        ggml_set_name(codes, codes_output);
        ggml_set_output(codes);
        ggml_build_forward_expand(gf, codes);
        ggml_set_name(rows, rows_output);
        ggml_set_output(rows);
        ggml_build_forward_expand(gf, rows);
        return gf;
    }

private:
    const clip_ctx * clip;
    const size_t pcm_size;

    ggml_tensor * group(ggml_tensor * weights, size_t index) const {
        return ggml_view_2d(ctx0, weights, weights->ne[0], weights->ne[1], weights->nb[1], index * weights->nb[2]);
    }

    ggml_tensor * nearest(ggml_tensor * rows, ggml_tensor * book) const {
        // The input norm is shared by all codebook entries and drops out of argmax.
        auto * dots = build_mm(book, rows);
        auto * norms = ggml_sum_rows(ctx0, ggml_sqr(ctx0, book));
        norms = ggml_reshape_2d(ctx0, norms, norms->ne[1], 1);
        return ggml_argmax(ctx0, ggml_sub(ctx0, ggml_scale(ctx0, dots, 2.0f), norms));
    }
};

} // namespace

bool qwen3tts_has_reference_encoder(const clip_ctx * clip) {
    return clip_audio_generator_tensor(clip, ref_codebook) != nullptr;
}

qwen3tts_reference qwen3tts_encode_reference(clip_ctx * clip, int n_threads, const std::vector<float> & pcm) {
    if (pcm.empty() || pcm.size() > qwen3tts_reference_max_samples ||
            !std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Qwen3-TTS reference codes require finite audio up to 30 seconds");
    }
    const clip_image_f32 shape{1, 1, {}};
    reference_graph graph(clip, shape, pcm.size());
    qwen3tts_reference result;
    std::vector<float> codes;
    clip_audio_generator_eval(clip, n_threads, graph.build(),
        {{pcm_input, pcm.data(), pcm.size() * sizeof(float)}}, {{rows_output, result.talker_rows}, {codes_output, codes}});
    result.codes.assign(codes.begin(), codes.end());
    return result;
}
