#include "qwen3tts.h"

#include "qwen3tts-graph.h"
#include "qwen3tts-speaker.h"
#include "qwen3tts-reference.h"
#include "mtmd-audio-file.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>

namespace {

const std::map<std::string, std::string> language_names = {
    {"zh", "chinese"}, {"en", "english"}, {"de", "german"}, {"it", "italian"},
    {"pt", "portuguese"}, {"es", "spanish"}, {"ja", "japanese"}, {"ko", "korean"},
    {"fr", "french"}, {"ru", "russian"},
};

llama_token token(const llama_vocab * vocab, const std::string & text) {
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        if (text == llama_vocab_get_text(vocab, id)) {
            return id;
        }
    }
    throw std::runtime_error("Qwen3-TTS vocabulary is missing " + text);
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    if (text.size() > INT32_MAX - 16) {
        throw std::runtime_error("Qwen3-TTS prompt is too long");
    }
    std::vector<llama_token> tokens(text.size() + 16);
    const int count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), false, true);
    if (count <= 0) {
        throw std::runtime_error("could not tokenize Qwen3-TTS prompt");
    }
    tokens.resize(count);
    return tokens;
}

void decode_rows(llama_context * ctx, int width, std::vector<float> & rows, llama_pos & pos) {
    const int n_rows = rows.size() / width;
    if (uint64_t(pos) + n_rows > llama_n_ctx(ctx)) {
        throw std::runtime_error("Qwen3-TTS input exceeds the model context");
    }
    llama_seq_id seq = 0;
    for (int offset = 0; offset < n_rows; ) {
        const int n = std::min<int>(n_rows - offset, llama_n_batch(ctx));
        std::vector<llama_pos> positions(4 * size_t(n));
        std::vector<int32_t> n_seq(n, 1);
        std::vector<llama_seq_id *> seqs(n, &seq);
        std::vector<int8_t> outputs(n, 0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < 4; ++j) {
                positions[j * n + i] = pos + i;
            }
        }
        outputs.back() = offset + n == n_rows;
        llama_batch batch{n, nullptr, rows.data() + size_t(offset) * width, positions.data(),
            n_seq.data(), seqs.data(), outputs.data()};
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("Qwen3-TTS talker decode failed");
        }
        pos += n;
        offset += n;
    }
}

std::vector<float> embedding(const llama_model * model, llama_token id, int width) {
    std::vector<float> row(width);
    if (!llama_model_read_token_embedding(model, id, row.data())) {
        throw std::runtime_error("could not read the Qwen3-TTS token embedding");
    }
    return row;
}

} // namespace

qwen3tts_weights::qwen3tts_weights(clip_ctx * clip) {
    const auto lookup = [&](const std::string & name, bool required = true) {
        auto * tensor = clip_audio_generator_tensor(clip, name.c_str());
        if (!tensor && required) {
            throw std::runtime_error("Qwen3-TTS sidecar is missing " + name);
        }
        return tensor;
    };
    const auto pair = [&](const std::string & name, ggml_tensor * & weight, ggml_tensor * & bias) {
        weight = lookup(name + ".weight");
        bias = lookup(name + ".bias");
    };
    const auto load_layer = [&](clip_layer & layer, const std::string & name, bool predictor) {
        const auto t = [&](const char * field) { return lookup(name + field + ".weight"); };
        layer.q_w = t(".attn_q");
        layer.k_w = t(".attn_k");
        layer.v_w = t(".attn_v");
        layer.o_w = t(".attn_out");
        layer.ln_1_w = t(".ln1");
        layer.ln_2_w = t(".ln2");
        layer.ff_gate_w = t(".ffn_gate");
        layer.ff_up_w = t(".ffn_up");
        layer.ff_down_w = t(".ffn_down");
        if (predictor) {
            layer.q_norm = t(".attn_q_norm");
            layer.k_norm = t(".attn_k_norm");
        } else {
            layer.ls_1_w = t(".ls1");
            layer.ls_2_w = t(".ls2");
        }
    };

    gen_code_proj_in_w = lookup("a.gen.code.proj_in.weight", false);
    gen_code_proj_in_b = lookup("a.gen.code.proj_in.bias", false);
    gen_code_embd_w = lookup("a.gen.code.embd.weight");
    gen_code_head_w = lookup("a.gen.code.head.weight");
    gen_code_out_embd_w = lookup("a.gen.code.out_embd.weight");
    gen_code_norm_w = lookup("a.gen.code.output_norm.weight");
    const auto & config = *clip_get_hparams(clip);
    layers.resize(config.n_layer);
    for (int i = 0; i < config.n_layer; ++i) {
        load_layer(layers[i], "a.gen.code.blk." + std::to_string(i), true);
    }

    const std::string wav = "a.gen.wav";
    c2w.quant_first_out_w = lookup(wav + ".quant.first.out_proj.weight");
    c2w.quant_first_cb_w = lookup(wav + ".quant.first.codebook.weight");
    c2w.quant_rest_out_w = lookup(wav + ".quant.rest.out_proj.weight");
    c2w.quant_rest_cb_w = lookup(wav + ".quant.rest.codebook.weight");
    constexpr int n_acoustic = qwen3tts_graph::codebooks - 1;
    if (gen_code_head_w->ne[0] != config.n_embd || gen_code_head_w->ne[2] != n_acoustic ||
            gen_code_embd_w->ne[0] != config.projection_dim || gen_code_out_embd_w->ne[0] != config.projection_dim ||
            gen_code_embd_w->ne[2] != n_acoustic || gen_code_head_w->ne[1] != gen_code_embd_w->ne[1] ||
            gen_code_out_embd_w->ne[1] < c2w.quant_first_cb_w->ne[1] ||
            gen_code_head_w->ne[1] != c2w.quant_rest_cb_w->ne[1] || c2w.quant_rest_cb_w->ne[2] != n_acoustic) {
        throw std::runtime_error("Qwen3-TTS sidecar has incompatible predictor and codec codebooks");
    }

    pair(wav + ".pre_conv", c2w.pre_conv_w, c2w.pre_conv_b);
    pair(wav + ".tfm.in_proj", c2w.tfm_in_proj_w, c2w.tfm_in_proj_b);
    pair(wav + ".tfm.out_proj", c2w.tfm_out_proj_w, c2w.tfm_out_proj_b);
    c2w.tfm_output_norm_w = lookup(wav + ".tfm.output_norm.weight");
    c2w.tfm_layers.resize(qwen3tts_graph::wav_layers);
    for (int i = 0; i < qwen3tts_graph::wav_layers; ++i) {
        load_layer(c2w.tfm_layers[i], wav + ".tfm.blk." + std::to_string(i), false);
    }
    c2w.upsample.resize(2);
    for (size_t i = 0; i < c2w.upsample.size(); ++i) {
        const std::string name = wav + ".up.blk." + std::to_string(i);
        auto & block = c2w.upsample[i];
        pair(name + ".conv", block.conv_w, block.conv_b);
        pair(name + ".dwconv", block.dwconv_w, block.dwconv_b);
        pair(name + ".norm", block.norm_w, block.norm_b);
        pair(name + ".pw1", block.pw1_w, block.pw1_b);
        pair(name + ".pw2", block.pw2_w, block.pw2_b);
        block.gamma = lookup(name + ".gamma");
    }
    pair(wav + ".dac.entry", c2w.dac_entry_w, c2w.dac_entry_b);
    c2w.dac.resize(4);
    for (size_t i = 0; i < c2w.dac.size(); ++i) {
        const std::string name = wav + ".dac.blk." + std::to_string(i);
        auto & block = c2w.dac[i];
        block.snake_alpha = lookup(name + ".snake.alpha");
        block.snake_beta = lookup(name + ".snake.beta");
        pair(name + ".conv", block.conv_w, block.conv_b);
        block.res.resize(3);
        for (size_t j = 0; j < block.res.size(); ++j) {
            const std::string res_name = name + ".res." + std::to_string(j);
            auto & res = block.res[j];
            res.act1_alpha = lookup(res_name + ".act1.alpha");
            res.act1_beta = lookup(res_name + ".act1.beta");
            res.act2_alpha = lookup(res_name + ".act2.alpha");
            res.act2_beta = lookup(res_name + ".act2.beta");
            pair(res_name + ".conv1", res.conv1_w, res.conv1_b);
            pair(res_name + ".conv2", res.conv2_w, res.conv2_b);
        }
    }
    c2w.dac_post_snake_alpha = lookup(wav + ".dac.post_snake.alpha");
    c2w.dac_post_snake_beta = lookup(wav + ".dac.post_snake.beta");
    pair(wav + ".dac.post_conv", c2w.dac_post_conv_w, c2w.dac_post_conv_b);
}

std::vector<float> mtmd_qwen3tts_speak(const char * projector_path, const llama_model * model,
        llama_context * ctx, const llama_model_params & placement, bool use_gpu, bool flash_attention,
        const std::string & text, const std::string & language, const std::string & speaker_file,
        const std::string & speaker_text,
        int max_frames, int top_k, float top_p, uint32_t seed, const std::function<llama_token()> & sample) {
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
    bool has_speaker = false;
    const int width = llama_model_n_embd(model);
    std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(
            clip_init_qwen3tts(projector_path, params, llama_model_ssd_weights(model), width, has_speaker), clip_free);
    const qwen3tts_weights weights(clip.get());
    const int threads = llama_n_threads(ctx);
    constexpr int groups = qwen3tts_graph::codebooks;
    qwen3tts_reference reference;
    std::vector<float> speaker;
    if (!speaker_file.empty()) {
        if (!has_speaker) {
            throw std::runtime_error("this Qwen3-TTS sidecar has no speaker encoder");
        }
        auto pcm = mtmd_read_audio_file(speaker_file, 24000, qwen3tts_reference_max_samples + 1);
        if (!speaker_text.empty()) {
            if (pcm.size() <= qwen3tts_reference_max_samples && qwen3tts_has_reference_encoder(clip.get())) {
                reference = qwen3tts_encode_reference(clip.get(), threads, pcm);
                if (reference.codes.size() % groups || reference.talker_rows.size() !=
                        (reference.codes.size() / groups) * size_t(width)) {
                    throw std::runtime_error("Qwen3-TTS reference encoder returned incompatible codec rows");
                }
            } else {
                LOG_WRN("Qwen3-TTS transcript conditioning requires a reference tokenizer and at most 30 seconds of audio; using the speaker embedding\n");
            }
        }
        if (pcm.size() > qwen3tts_reference_max_samples) {
            pcm.resize(qwen3tts_reference_max_samples);
        }
        speaker = qwen3tts_encode_speaker(clip.get(), threads, pcm);
        if (speaker.size() != size_t(width)) {
            throw std::runtime_error("Qwen3-TTS speaker encoder returned an incompatible embedding");
        }
    }
    const int ref_frames = reference.codes.size() / groups;

    const auto * vocab = llama_model_get_vocab(model);
    const llama_token codec_zero = token(vocab, "<|codec_0|>");
    const llama_token codec_eos = token(vocab, "<|codec_eos_token|>");
    const llama_token codec_pad = token(vocab, "<|codec_pad|>");
    const llama_token tts_pad = token(vocab, "<tts_pad>");
    const auto lang = language_names.find(language);
    const auto name = language.empty() ? "english" : lang != language_names.end() ? lang->second : language;
    const auto ids = tokenize(vocab, "<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n");
    if (ids.size() < 9) {
        throw std::runtime_error("Qwen3-TTS requires an utterance after tokenization");
    }
    std::vector<float> prompt;
    auto append = [&](llama_token id, llama_token paired = LLAMA_TOKEN_NULL) {
        auto row = embedding(model, id, width);
        if (paired != LLAMA_TOKEN_NULL) {
            const auto extra = embedding(model, paired, width);
            std::transform(row.begin(), row.end(), extra.begin(), row.begin(), std::plus<float>());
        }
        prompt.insert(prompt.end(), row.begin(), row.end());
    };
    for (int i = 0; i < 3; ++i) {
        append(ids[i]);
    }
    append(tts_pad, token(vocab, "<|codec_think|>"));
    append(tts_pad, token(vocab, "<|codec_think_bos|>"));
    append(tts_pad, token(vocab, "<|codec_language_" + name + "|>"));
    append(tts_pad, token(vocab, "<|codec_think_eos|>"));
    const auto overlay = embedding(model, tts_pad, width);
    auto append_conditioning = [&](const float * row) {
        const size_t offset = prompt.size();
        prompt.resize(offset + width);
        std::transform(row, row + width, overlay.begin(), prompt.begin() + offset, std::plus<float>());
    };
    if (!speaker.empty()) {
        append_conditioning(speaker.data());
    }
    append(token(vocab, "<tts_text_bos>"), codec_pad);
    if (ref_frames > 0) {
        const auto transcript = tokenize(vocab, "<|im_start|>assistant\n" + speaker_text + "<|im_end|>\n");
        if (transcript.size() < 6) {
            throw std::runtime_error("Qwen3-TTS could not tokenize the speaker transcript");
        }
        for (size_t i = 3; i < transcript.size() - 2; ++i) {
            append(transcript[i], codec_pad);
        }
    }
    for (size_t i = 3; i < ids.size() - 5; ++i) {
        append(ids[i], codec_pad);
    }
    append(token(vocab, "<tts_text_eod>"), codec_pad);
    append(tts_pad, token(vocab, "<|codec_bos|>"));
    for (int f = 0; f < ref_frames; ++f) {
        append_conditioning(reference.talker_rows.data() + size_t(f) * width);
    }

    llama_pos pos = 0;
    decode_rows(ctx, width, prompt, pos);
    const int available_frames = llama_n_ctx(ctx) - pos;
    const int limit = max_frames > 0 ? std::min(max_frames, available_frames) : available_frames;
    if (limit <= 0) {
        throw std::runtime_error("Qwen3-TTS context has no space to produce codec frames");
    }

    const clip_image_f32 shape{1, 1, {}};
    constexpr int window = qwen3tts_graph::wav_window;
    constexpr int samples_per_frame = qwen3tts_graph::frame_samples;
    std::map<std::string, std::vector<float>> state;
    for (const auto & slot : qwen3tts_graph::state_slots(weights)) {
        state.emplace(slot.name, std::vector<float>(slot.ne0 * slot.ne1));
    }
    std::vector<int32_t> codes;
    std::vector<float> audio;
    int next_window = window - std::min(ref_frames, window - 1);
    bool first_wave = true;
    auto flush = [&] {
        const int frames = codes.size() / groups;
        if (frames == 0) {
            return;
        }
        const int prefix = first_wave ? std::min(ref_frames, window - frames) : 0;
        std::vector<int32_t> group_major(window * groups);
        for (int g = 0; g < groups; ++g) {
            for (int f = 0; f < prefix; ++f) {
                group_major[g * window + f] = reference.codes[(ref_frames - prefix + f) * groups + g];
            }
            for (int f = 0; f < frames; ++f) {
                group_major[g * window + prefix + f] = codes[f * groups + g];
            }
        }
        qwen3tts_graph graph(clip.get(), shape, weights, qwen3tts_graph::stage::waveform);
        auto * built = graph.build();
        std::vector<float> wave;
        std::vector<std::string> in_names;
        std::vector<std::string> out_names;
        in_names.reserve(state.size());
        out_names.reserve(state.size());
        std::vector<clip_audio_input> inputs{{"inp_codes", group_major.data(), group_major.size() * sizeof(int32_t)}};
        std::vector<clip_audio_output> outputs{{"out_audio", wave}};
        for (auto & [name, row] : state) {
            in_names.push_back("state_in_" + name);
            out_names.push_back("state_out_" + name);
            inputs.push_back({in_names.back().c_str(), row.data(), row.size() * sizeof(float)});
            outputs.push_back({out_names.back().c_str(), row});
        }
        clip_audio_generator_eval(clip.get(), threads, built, inputs, outputs);
        if (wave.size() != window * samples_per_frame ||
                !std::all_of(wave.begin(), wave.end(), [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("Qwen3-TTS waveform decoder returned invalid audio");
        }
        audio.insert(audio.end(), wave.begin() + prefix * samples_per_frame,
                wave.begin() + (prefix + frames) * samples_per_frame);
        codes.clear();
        first_wave = false;
        next_window = window;
    };

    std::mt19937 rng(seed == UINT32_MAX ? std::random_device{}() : seed);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    top_k = top_k > 0 ? std::min<int64_t>(top_k, weights.gen_code_head_w->ne[1]) : 50;
    top_p = top_p > 0.0f ? top_p : 1.0f;
    std::array<std::string, groups - 1> random_names;
    for (size_t i = 0; i < random_names.size(); ++i) {
        random_names[i] = "inp_rand_" + std::to_string(i);
    }
    for (int f = 0; f < limit; ++f) {
        const auto sampled = sample();
        if (sampled == codec_eos || llama_vocab_is_eog(vocab, sampled)) {
            break;
        }
        const int32_t code_zero = sampled - codec_zero;
        auto * hidden = llama_get_embeddings_ith(ctx, -1);
        if (!hidden || code_zero < 0 || code_zero >= weights.c2w.quant_first_cb_w->ne[1]) {
            throw std::runtime_error("Qwen3-TTS talker returned an invalid codec token");
        }
        qwen3tts_graph graph(clip.get(), shape, weights, qwen3tts_graph::stage::predict, top_k, top_p);
        std::array<float, groups - 1> random;
        std::vector<clip_audio_input> inputs{{"inp_raw", hidden, size_t(width) * sizeof(float)},
            {"inp_code0", &code_zero, sizeof(code_zero)}};
        for (size_t i = 0; i < random.size(); ++i) {
            random[i] = uniform(rng);
            inputs.push_back({random_names[i].c_str(), &random[i], sizeof(float)});
        }
        std::vector<float> frame, next;
        clip_audio_generator_eval(clip.get(), threads, graph.build(), inputs, {{"out_codes", frame}, {"gen_audio_out", next}});
        if (frame.size() != groups || next.size() != size_t(width)) {
            throw std::runtime_error("Qwen3-TTS code predictor returned an unexpected shape");
        }
        for (size_t g = 0; g < frame.size(); ++g) {
            const auto bound = g == 0 ? weights.c2w.quant_first_cb_w->ne[1] : weights.c2w.quant_rest_cb_w->ne[1];
            if (!std::isfinite(frame[g]) || frame[g] < 0 || frame[g] >= bound) {
                throw std::runtime_error("Qwen3-TTS code predictor returned an invalid code");
            }
            codes.push_back(int32_t(frame[g]));
        }
        if (codes.size() == size_t(next_window) * groups) {
            flush();
        }
        std::transform(next.begin(), next.end(), overlay.begin(), next.begin(), std::plus<float>());
        decode_rows(ctx, width, next, pos);
    }
    flush();
    if (audio.empty()) {
        throw std::runtime_error("Qwen3-TTS returned no speech frames");
    }
    return audio;
}
