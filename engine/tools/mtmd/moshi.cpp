#include "moshi.h"
#include "moshi-graph.h"
#include "mtmd-audio-file.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

moshi_weights::moshi_weights(clip_ctx * clip) {
    const auto tensor = [clip](const std::string & name) {
        auto * w = clip_audio_generator_tensor(clip, (name + ".weight").c_str());
        if (!w) {
            throw std::runtime_error("missing Hibiki weight " + name);
        }
        return w;
    };
    load_mimi_codec(clip, encoder, "a.seanet", "a", 8, moshi_graph::strides.size());
    load_mimi_codec(clip, decoder, "a.gen.wav.seanet", "a.gen.wav.tfm", 8, moshi_graph::strides.size());
    encoder.resample = tensor("a.downsample.conv");
    decoder.resample = tensor("a.gen.wav.upsample");
    input = {tensor("a.codec.vq.first.in_proj"), tensor("a.codec.vq.first.codebook"),
             tensor("a.codec.vq.rest.in_proj"), tensor("a.codec.vq.rest.codebook")};
    output = {tensor("a.gen.wav.quant.first.out_proj"), tensor("a.gen.wav.quant.first.codebook"),
              tensor("a.gen.wav.quant.rest.out_proj"), tensor("a.gen.wav.quant.rest.codebook")};
    input_embeddings = tensor("mm.a.code_embd");
    feedback_embeddings = tensor("a.gen.code.out_embd");
    text_embeddings = tensor("a.gen.code.tok_embd");
    code_embeddings = tensor("a.gen.code.embd");
    code_head = tensor("a.gen.code.head");
    hidden_projection = tensor("a.gen.code.proj_in");
    const int64_t n = code_head->ne[2];
    const auto * hp = clip_get_hparams(clip);
    if (n < 2 || n > 32 || code_head->ne[1] != 2048 || code_embeddings->ne[2] != n - 1 ||
            input_embeddings->ne[0] != hp->projection_dim || feedback_embeddings->ne[0] != hp->projection_dim ||
            input_embeddings->ne[1] != 2049 || feedback_embeddings->ne[1] != 2049 ||
            input_embeddings->ne[2] != n || feedback_embeddings->ne[2] != n ||
            input.rest_book->ne[2] != n - 1 || output.rest_book->ne[2] != n - 1 ||
            hidden_projection->ne[0] != hp->projection_dim || hidden_projection->ne[1] != hp->n_embd ||
            hidden_projection->ne[2] < 1 || hidden_projection->ne[2] > n ||
            text_embeddings->ne[0] != hp->n_embd || code_embeddings->ne[0] != hp->n_embd ||
            code_head->ne[0] != hp->n_embd) {
        throw std::runtime_error("incompatible Hibiki codebook dimensions");
    }
    for (int i = 0; i < hp->n_layer; ++i) {
        const auto prefix = "a.gen.code.blk." + std::to_string(i) + ".";
        auto & l = depformer.emplace_back();
        l.ln_1_w = tensor(prefix + "ln1");
        l.ln_2_w = tensor(prefix + "ln2");
        l.q_w = tensor(prefix + "attn_q");
        l.k_w = tensor(prefix + "attn_k");
        l.v_w = tensor(prefix + "attn_v");
        l.o_w = tensor(prefix + "attn_out");
        l.ff_gate_w = tensor(prefix + "ffn_gate");
        l.ff_up_w = tensor(prefix + "ffn_up");
        l.ff_down_w = tensor(prefix + "ffn_down");
        for (const auto * w : {l.q_w, l.k_w, l.v_w, l.o_w, l.ff_gate_w, l.ff_up_w, l.ff_down_w}) {
            if (w->ne[2] != hidden_projection->ne[2]) {
                throw std::runtime_error("inconsistent Hibiki depformer step schedule");
            }
        }
    }
}

namespace {
struct codec_state {
    struct slot {
        std::string in, out;
        std::vector<float> data;
    };
    std::vector<slot> slots;
    explicit codec_state(const std::vector<pockettts_state_slot> & layout) {
        for (const auto & s : layout) {
            if (s.ne0 <= 0 || s.ne1 <= 0) {
                throw std::runtime_error("invalid Hibiki codec state " + s.name);
            }
            slots.push_back({"state_in_" + s.name, "state_out_" + s.name, std::vector<float>(s.ne0 * s.ne1)});
        }
    }
    void run(clip_ctx * clip, int threads, moshi_graph & graph, std::vector<clip_audio_input> inputs,
            std::vector<clip_audio_output> outputs) {
        for (auto & s : slots) {
            inputs.push_back({s.in.c_str(), s.data.data(), s.data.size() * sizeof(float)});
            outputs.push_back({s.out.c_str(), s.data});
        }
        clip_audio_generator_eval(clip, threads, graph.build(), inputs, outputs);
    }
};
}

moshi_translation mtmd_moshi_translate(const char * path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu, bool flash_attention, const std::string & input_file,
        int max_frames, uint32_t seed, const std::function<llama_token()> & sample) {
    clip_context_params params{};
    params.ssd_services = llama_ssd_context_services(ctx);
    params.flash_attn_type = flash_attention ? CLIP_FLASH_ATTN_TYPE_ENABLED : CLIP_FLASH_ATTN_TYPE_DISABLED;
    params.use_gpu = use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (params.use_gpu) {
        params.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(params.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    const int width = llama_model_n_embd(model);
    const int threads = llama_n_threads(ctx);
    std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(
            clip_init_moshi(path, params, llama_model_ssd_weights(model), width), clip_free);
    moshi_weights weights(clip.get());
    const int groups = weights.code_head->ne[2];
    const auto * vocab = llama_model_get_vocab(model);
    const int initial_code = weights.code_head->ne[1];
    llama_token token;
    constexpr char start[] = "<|text_start|>";
    if (llama_tokenize(vocab, start, sizeof(start) - 1, &token, 1, false, true) != 1 ||
            token < 0 || token >= weights.text_embeddings->ne[1]) {
        throw std::runtime_error("Hibiki requires its matching text tokenizer");
    }
    constexpr int frame_samples = moshi_graph::frame_samples;
    constexpr int delay = 2;
    // Hibiki uses independent samplers for text and acoustic codes.
    constexpr float audio_temperature = 0.8f;
    constexpr int audio_top_k = 250;
    const clip_image_f32 shape{1, 1, {}};
    const auto & strides = moshi_graph::strides;
    codec_state enc(moshi_graph::encoder_slots(weights.encoder));
    codec_state dec(moshi_graph::state_slots(weights.decoder, moshi_graph::resample_stride, strides.data(), strides.size()));
    std::vector<float> feedback(width, 0.0f), uniforms(groups);
    std::deque<std::vector<float>> input_frames;
    std::deque<int32_t> semantic_history;
    std::mt19937 rng(seed == UINT32_MAX ? std::random_device{}() : seed);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const int window = std::min<int>(llama_model_n_swa(model), llama_n_ctx_seq(ctx));
    if (window < 6 || max_frames == 0) {
        throw std::invalid_argument("Hibiki needs a context of at least six audio frames");
    }
    llama_pos pos = 0;
    llama_seq_id seq = 0;
    int32_t seq_count = 1;
    auto * seq_ptr = &seq;
    int8_t logits = 1;
    moshi_translation result;
    // Each incoming row carries this frame's semantic code and acoustic codes delayed by two frames.
    const bool read_ok = mtmd_read_audio_chunks(input_file, 24000, 4 * frame_samples,
            [&](const float * pcm, size_t ns) {
        int frames = int((ns + frame_samples - 1) / frame_samples);
        if (max_frames > 0) {
            frames = std::min(frames, max_frames - int(result.tokens.size()));
        }
        if (frames <= 0) {
            return false;
        }
        std::vector<float> padded(size_t(frames) * frame_samples);
        std::copy_n(pcm, std::min(padded.size(), ns), padded.begin());
        moshi_graph encoder(clip.get(), shape, weights, moshi_graph::encode, frames);
        std::vector<float> inputs;
        enc.run(clip.get(), threads, encoder, {{"inp_pcm", padded.data(), padded.size() * sizeof(float)}},
                {{"moshi_in_embd", inputs}});
        const size_t row_width = size_t(width) * groups;
        if (inputs.size() != (frames + 1) * row_width) {
            throw std::runtime_error("unexpected Hibiki input embedding shape");
        }
        const float * initial = inputs.data() + frames * row_width;
        for (int f = 0; f < frames; ++f) {
            const size_t step = result.tokens.size();
            input_frames.emplace_back(inputs.begin() + f * row_width, inputs.begin() + (f + 1) * row_width);
            std::vector<float> row(width);
            if (!llama_model_read_token_embedding(model, token, row.data())) {
                throw std::runtime_error("could not read Hibiki text embedding");
            }
            for (int g = 0; g < groups; ++g) {
                const size_t lag = g == 0 ? 0 : delay;
                const float * code = (step <= lag ? initial : input_frames[input_frames.size() - 1 - lag].data()) + size_t(g) * width;
                for (int i = 0; i < width; ++i) { row[i] += code[i]; }
            }
            for (int i = 0; i < width; ++i) { row[i] += feedback[i]; }
            if (input_frames.size() > delay) { input_frames.pop_front(); }
            if (pos >= window) {
                const int keep = 3, drop = window / 6;
                auto mem = llama_get_memory(ctx);
                if (!llama_memory_can_shift(mem) || !llama_memory_seq_rm(mem, seq, keep, keep + drop)) {
                    throw std::runtime_error("could not shift the Hibiki stream context");
                }
                llama_memory_seq_add(mem, seq, keep + drop, -1, -drop);
                pos -= drop;
            }
            llama_batch batch{1, nullptr, row.data(), &pos, &seq_count, &seq_ptr, &logits};
            if (llama_decode(ctx, batch)) { throw std::runtime_error("Hibiki text decode failed"); }
            ++pos;
            token = sample();
            const float * hidden = llama_get_embeddings_ith(ctx, -1);
            if (!hidden || token < 0 || token >= weights.text_embeddings->ne[1]) {
                throw std::runtime_error("invalid Hibiki text prediction");
            }
            result.tokens.push_back(token);
            for (auto & u : uniforms) { u = uniform(rng); }
            std::vector<float> raw_codes;
            {
                moshi_graph predictor(clip.get(), shape, weights, moshi_graph::predict, 1, audio_top_k, audio_temperature);
                std::vector<clip_audio_input> args{{"inp_hidden", hidden, size_t(width) * sizeof(float)},
                                                  {"inp_code0", &token, sizeof(token)}};
                args.push_back({"inp_rand", uniforms.data(), uniforms.size() * sizeof(float)});
                clip_audio_generator_eval(clip.get(), threads, predictor.build(), args,
                        {{"out_codes", raw_codes}, {"gen_audio_out", feedback}});
            }
            if (raw_codes.size() != size_t(groups) || feedback.size() != size_t(width)) {
                throw std::runtime_error("unexpected Hibiki depformer output shape");
            }
            std::vector<int32_t> codes;
            for (float id : raw_codes) {
                if (!(id >= 0.0f && id < initial_code && std::floor(id) == id)) {
                    throw std::runtime_error("invalid Hibiki acoustic token");
                }
                codes.push_back(int32_t(id));
            }
            semantic_history.push_back(codes.front());
            if (step < delay) {
                std::fill(codes.begin() + 1, codes.end(), initial_code);
                moshi_graph embedder(clip.get(), shape, weights, moshi_graph::embed_codes);
                clip_audio_generator_eval(clip.get(), threads, embedder.build(),
                        {{"inp_codes", codes.data(), codes.size() * sizeof(int32_t)}}, {{"gen_audio_out", feedback}});
            } else {
                codes.front() = semantic_history.front();
                semantic_history.pop_front();
                moshi_graph decoder(clip.get(), shape, weights, moshi_graph::waveform);
                std::vector<float> wave;
                dec.run(clip.get(), threads, decoder, {{"inp_codes", codes.data(), codes.size() * sizeof(int32_t)}},
                        {{"out_audio", wave}});
                if (wave.size() != frame_samples ||
                        !std::all_of(wave.begin(), wave.end(), [](float value) { return std::isfinite(value); })) {
                    throw std::runtime_error("invalid Hibiki waveform");
                }
                result.pcm.insert(result.pcm.end(), wave.begin(), wave.end());
            }
        }
        return max_frames < 0 || result.tokens.size() < size_t(max_frames);
    });
    if (!read_ok || result.tokens.empty()) {
        throw std::runtime_error("could not read input audio for Hibiki");
    }
    return result;
}
