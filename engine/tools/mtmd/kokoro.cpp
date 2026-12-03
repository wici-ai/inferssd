#include "kokoro.h"
#include "clip.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

struct mtmd_kokoro_context {
    std::unique_ptr<clip_ctx, decltype(&clip_free)> projector{nullptr, clip_free};
    std::string default_voice;
    const llama_model * model;
    llama_context * encoder;
};

namespace {
constexpr size_t voice_width = 2 * mtmd_kokoro_graph::n_style;

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::unordered_map<std::string, llama_token> ids;
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
        if (llama_vocab_get_attr(vocab, i) & LLAMA_TOKEN_ATTR_NORMAL) {
            ids.emplace(llama_vocab_get_text(vocab, i), i);
        }
    }
    std::vector<llama_token> tokens;
    for (size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        const size_t length = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        const auto found = ids.find(text.substr(i, length));
        if (found != ids.end()) {
            tokens.push_back(found->second);
        }
        i += length;
    }
    return tokens;
}

size_t segment_end(const llama_vocab * vocab, const std::vector<llama_token> & tokens, size_t begin, size_t limit) {
    const size_t end = std::min(tokens.size(), begin + limit);
    if (end == tokens.size()) {
        return end;
    }
    for (const std::initializer_list<std::string_view> breaks :
            {std::initializer_list<std::string_view>{"!", ".", "?", "…"}, {":", ";"}, {",", "—"}, {" "}}) {
        for (size_t i = end; i > begin + 1; --i) {
            const std::string_view ch = llama_vocab_get_text(vocab, tokens[i - 1]);
            if (std::find(breaks.begin(), breaks.end(), ch) != breaks.end()) {
                return i;
            }
        }
    }
    return end;
}

std::vector<float> encode(llama_context * ctx, const std::vector<llama_token> & tokens, int width) {
    const auto n = int32_t(tokens.size());
    auto batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    std::copy(tokens.begin(), tokens.end(), batch.token);
    for (int32_t i = 0; i < n; ++i) {
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    const int32_t code = llama_encode(ctx, batch);
    llama_batch_free(batch);
    const float * rows = code == 0 ? llama_get_embeddings(ctx) : nullptr;
    if (!rows) {
        throw std::runtime_error("Kokoro phoneme encoder failed");
    }
    return {rows, rows + size_t(n) * width};
}

std::vector<float> synthesize(const mtmd_kokoro_context & ctx, const std::vector<llama_token> & tokens,
        const ggml_tensor * voice, float speed, std::mt19937 & rng) {
    auto * clip = ctx.projector.get();
    const int threads = llama_n_threads(ctx.encoder);
    const int width = llama_model_n_embd(ctx.model);
    const int n_tokens = int(tokens.size());
    const auto * embeddings = clip_audio_generator_tensor(clip, "a.gen.text.embedding.weight");
    if (!embeddings || std::any_of(tokens.begin(), tokens.end(), [&](llama_token id) {
        return id < 0 || id >= embeddings->ne[1];
    })) {
        throw std::runtime_error("Kokoro projector cannot embed a phoneme in the prompt");
    }

    float style[voice_width];
    const size_t voice_row = std::min(tokens.size() - 3, size_t(voice->ne[1] - 1));
    ggml_backend_tensor_get(voice, style, voice_row * sizeof(style), sizeof(style));
    const auto bert = encode(ctx.encoder, tokens, width);

    auto run = [&](mtmd_kokoro_graph::stage_type stage, int frames, int source_frames,
            std::initializer_list<clip_audio_input> inputs, std::initializer_list<clip_audio_output> outputs) {
        constexpr size_t max_nodes = 2048;
        ggml_context_ptr graph_context(ggml_init({
            max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true
        }));
        if (!graph_context) {
            throw std::runtime_error("could not initialize a Kokoro audio graph");
        }
        auto * graph = ggml_new_graph_custom(graph_context.get(), max_nodes, false);
        mtmd_kokoro_graph stage_graph(clip, graph_context.get(), graph, stage, n_tokens, frames, source_frames);
        clip_audio_generator_eval(clip, threads, stage_graph.build(), inputs, outputs);
    };

    std::vector<float> text, shared, asr, f0, energy, source, spectrum, audio;
    run(mtmd_kokoro_graph::STAGE_TEXT, 0, 0,
            {{"inp_tokens", tokens.data(), tokens.size() * sizeof(llama_token)}}, {{"out_text", text}});
    if (text.size() != tokens.size() * mtmd_kokoro_graph::n_hidden) {
        throw std::runtime_error("Kokoro text network returned an unexpected shape");
    }
    const float * pred_style = style + mtmd_kokoro_graph::n_style;
    const int n_frames = mtmd_kokoro_graph::prosody(
            clip, threads, bert.data(), width, text.data(), n_tokens, pred_style, speed, shared, asr);
    const size_t style_bytes = sizeof(style) / 2;
    run(mtmd_kokoro_graph::STAGE_F0N, n_frames, 0, {
            {"inp_x", shared.data(), shared.size() * sizeof(float)}, {"inp_style", pred_style, style_bytes},
            }, {{"out_f0", f0}, {"out_n", energy}});
    const int n_source_frames = mtmd_kokoro_graph::har_source(clip, f0, rng, source);
    run(mtmd_kokoro_graph::STAGE_DEC, n_frames, n_source_frames, {
            {"inp_asr", asr.data(), asr.size() * sizeof(float)},
            {"inp_style", style, style_bytes},
            {"inp_f0", f0.data(), f0.size() * sizeof(float)},
            {"inp_n", energy.data(), energy.size() * sizeof(float)},
            {"inp_har", source.data(), source.size() * sizeof(float)},
            }, {{"out_spec", spectrum}});
    mtmd_kokoro_graph::istft(spectrum, audio);
    if (audio.empty() || std::any_of(audio.begin(), audio.end(), [](float v) { return !std::isfinite(v); })) {
        throw std::runtime_error("Kokoro produced invalid audio samples");
    }
    return audio;
}
} // namespace

mtmd_kokoro_context * mtmd_kokoro_init(const char * path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu) {
    auto result = std::make_unique<mtmd_kokoro_context>();
    result->model = model;
    result->encoder = ctx;
    clip_context_params params{};
    params.ssd_services = llama_ssd_context_services(ctx);
    params.use_gpu = use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (params.use_gpu) {
        params.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(params.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    result->projector.reset(clip_init_kokoro(
            path, params, llama_model_ssd_weights(model), llama_model_n_embd(model), result->default_voice));
    return result.release();
}

void mtmd_kokoro_free(mtmd_kokoro_context * ctx) {
    delete ctx;
}

const std::string & mtmd_kokoro_default_voice(const mtmd_kokoro_context * ctx) {
    return ctx->default_voice;
}

std::vector<float> mtmd_kokoro_speak(const mtmd_kokoro_context * ctx,
        const std::string & phonemes, const std::string & voice, float speed, uint32_t seed) {
    if (!std::isfinite(speed) || speed <= 0.0f) {
        throw std::runtime_error("Kokoro speed must be positive");
    }
    const auto * table = clip_audio_generator_tensor(ctx->projector.get(), ("voice." + voice).c_str());
    if (!table || table->type != GGML_TYPE_F32 || table->ne[0] != int64_t(voice_width) ||
            table->ne[1] < 1 || table->ne[2] != 1 || table->ne[3] != 1) {
        throw std::runtime_error("unknown or invalid Kokoro voice " + voice);
    }

    const auto * vocab = llama_model_get_vocab(ctx->model);
    const auto tokens = tokenize(vocab, phonemes);
    if (tokens.empty()) {
        throw std::runtime_error("the prompt does not contain a phoneme Kokoro knows");
    }
    const size_t context = std::min({size_t(llama_n_ctx_seq(ctx->encoder)), size_t(llama_n_ubatch(ctx->encoder)),
            size_t(llama_model_n_ctx_train(ctx->model))});
    if (context < 3) {
        throw std::runtime_error("Kokoro context must contain at least three tokens");
    }

    const llama_token pad = llama_vocab_bos(vocab);
    std::vector<float> audio;
    std::mt19937 rng(seed);
    for (size_t pos = 0; pos < tokens.size();) {
        const size_t end = segment_end(vocab, tokens, pos, context - 2);
        std::vector<llama_token> segment{pad};
        segment.insert(segment.end(), tokens.begin() + pos, tokens.begin() + end);
        segment.push_back(pad);
        const auto wave = synthesize(*ctx, segment, table, speed, rng);
        audio.insert(audio.end(), wave.begin(), wave.end());
        pos = end;
        while (pos < tokens.size() && std::string_view(llama_vocab_get_text(vocab, tokens[pos])) == " ") {
            ++pos;
        }
    }
    return audio;
}
