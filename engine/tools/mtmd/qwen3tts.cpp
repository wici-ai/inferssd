#include "qwen3tts.h"

#include "qwen3tts-graph.h"
#include "qwen3tts-speaker.h"
#include "qwen3tts-reference.h"
#include "mtmd-audio-file.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <memory>
#include <numeric>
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

qwen3tts_weights::qwen3tts_weights(clip_ctx * clip, variant family, bool speaker) : family(family) {
    const bool fish = family != variant::qwen3tts;
    c2w.family = fish ? qwen3tts_codec_weights::variant::fish : qwen3tts_codec_weights::variant::qwen3tts;
    const auto lookup = [&](const std::string & name, bool required = true) {
        auto * tensor = clip_audio_generator_tensor(clip, name.c_str());
        if (!tensor && required) {
            throw std::runtime_error("speech sidecar is missing " + name);
        }
        return tensor;
    };
    const auto pair = [&](const std::string & name, ggml_tensor * & weight, ggml_tensor * & bias, bool required = true) {
        weight = lookup(name + ".weight", required);
        bias = lookup(name + ".bias", required);
        if (bool(weight) != bool(bias)) {
            throw std::runtime_error("speech sidecar has incomplete weights for " + name);
        }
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
            if (family != variant::fish_s2) {
                layer.q_norm = t(".attn_q_norm");
                layer.k_norm = t(".attn_k_norm");
            }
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
    if (family != variant::drama3) {
        gen_code_norm_w = lookup("a.gen.code.output_norm.weight");
    }
    if (family == variant::fish_s2) {
        gen_code_tok_embd_w = lookup("a.gen.code.tok_embd.weight");
    }
    const auto & config = *clip_get_hparams(clip);
    layers.resize(config.n_layer);
    for (int i = 0; i < config.n_layer; ++i) {
        load_layer(layers[i], "a.gen.code.blk." + std::to_string(i), true);
    }
    if (family == variant::drama3) {
        drama_layers.resize(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto prefix = "a.gen.code.blk." + std::to_string(i);
            auto & layer = drama_layers[i];
            layer.enorm = lookup(prefix + ".enorm.weight");
            layer.hnorm = lookup(prefix + ".hnorm.weight");
            layer.mix = lookup(prefix + ".eh_proj.weight");
            layer.embedding = lookup(prefix + ".embd.weight");
            layer.output_norm = lookup(prefix + ".out_norm.weight");
            layer.attn_gate = lookup(prefix + ".attn_gate.weight");
        }
    }

    const std::string wav = "a.gen.wav";
    c2w.quant_first_out_w = lookup(wav + ".quant.first.out_proj.weight", !fish);
    c2w.quant_first_cb_w = lookup(wav + ".quant.first.codebook.weight");
    c2w.quant_rest_out_w = lookup(wav + ".quant.rest.out_proj.weight", !fish);
    c2w.quant_rest_cb_w = lookup(wav + ".quant.rest.codebook.weight");
    const int codebooks = fish ? 10 : qwen3tts_graph::codebooks;
    const int head_tables = family == variant::fish_s2 ? 1 : codebooks - 1;
    const int embd_tables = fish ? codebooks : codebooks - 1;
    const int64_t residual_vocab = c2w.quant_rest_cb_w->ne[1];
    const int64_t semantic_vocab = c2w.quant_first_cb_w->ne[1];
    if (gen_code_head_w->ne[0] != config.n_embd || gen_code_head_w->ne[2] != head_tables ||
            gen_code_embd_w->ne[0] != config.projection_dim || gen_code_out_embd_w->ne[0] != config.projection_dim ||
            gen_code_embd_w->ne[2] != embd_tables || gen_code_out_embd_w->ne[1] < semantic_vocab ||
            gen_code_embd_w->ne[1] < gen_code_head_w->ne[1] || c2w.quant_rest_cb_w->ne[2] != codebooks - 1 ||
            (!fish && (gen_code_head_w->ne[1] != gen_code_embd_w->ne[1] || gen_code_head_w->ne[1] != residual_vocab)) ||
            (fish && (gen_code_embd_w->ne[1] < semantic_vocab || c2w.quant_rest_cb_w->ne[0] != c2w.quant_first_cb_w->ne[0])) ||
            (family == variant::drama3 && (layers.size() < size_t(head_tables) || gen_code_head_w->ne[1] < residual_vocab)) ||
            (family == variant::fish_s2 && (gen_code_head_w->ne[1] != residual_vocab ||
            gen_code_tok_embd_w->ne[0] != config.n_embd || gen_code_tok_embd_w->ne[1] < semantic_vocab ||
            gen_code_tok_embd_w->ne[1] < residual_vocab))) {
        throw std::runtime_error("speech sidecar has incompatible predictor and codec codebooks");
    }

    pair(wav + ".pre_conv", c2w.pre_conv_w, c2w.pre_conv_b, !fish);
    pair(wav + ".tfm.in_proj", c2w.tfm_in_proj_w, c2w.tfm_in_proj_b, !fish);
    pair(wav + ".tfm.out_proj", c2w.tfm_out_proj_w, c2w.tfm_out_proj_b, !fish);
    c2w.tfm_output_norm_w = lookup(wav + ".tfm.output_norm.weight");
    c2w.tfm_layers.resize(qwen3tts_graph::wav_layers);
    for (int i = 0; i < qwen3tts_graph::wav_layers; ++i) {
        load_layer(c2w.tfm_layers[i], wav + ".tfm.blk." + std::to_string(i), false);
    }
    const auto load_convnext = [&](qwen3tts_codec_weights & codec, const std::string & prefix) {
        codec.upsample.resize(2);
        for (size_t i = 0; i < codec.upsample.size(); ++i) {
            const std::string name = prefix + ".blk." + std::to_string(i);
            auto & block = codec.upsample[i];
            pair(name + ".conv", block.conv_w, block.conv_b);
            pair(name + ".dwconv", block.dwconv_w, block.dwconv_b);
            pair(name + ".norm", block.norm_w, block.norm_b);
            pair(name + ".pw1", block.pw1_w, block.pw1_b);
            pair(name + ".pw2", block.pw2_w, block.pw2_b);
            block.gamma = lookup(name + ".gamma");
        }
    };
    const auto load_dac = [&](qwen3tts_codec_weights & codec, const std::string & prefix) {
        pair(prefix + ".entry", codec.dac_entry_w, codec.dac_entry_b);
        codec.dac.resize(4);
        for (size_t i = 0; i < codec.dac.size(); ++i) {
            const std::string name = prefix + ".blk." + std::to_string(i);
            auto & block = codec.dac[i];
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
        codec.dac_post_snake_alpha = lookup(prefix + ".post_snake.alpha");
        codec.dac_post_snake_beta = lookup(prefix + ".post_snake.beta");
        pair(prefix + ".post_conv", codec.dac_post_conv_w, codec.dac_post_conv_b);
    };
    load_convnext(c2w, wav + ".up");
    load_dac(c2w, wav + ".dac");
    if (speaker) {
        reference = std::make_unique<reference_codec>();
        auto & r = *reference;
        load_convnext(r.weights, "a.codec.down");
        load_dac(r.weights, "a.codec.enc");
        r.weights.tfm_layers.resize(12);
        for (int i = 0; i < 12; ++i) {
            load_layer(r.weights.tfm_layers[i], "a.blk." + std::to_string(i), false);
        }
        r.encoder_norm = lookup("a.post_ln.weight");
        r.weights.tfm_output_norm_w = lookup("a.codec.pre_norm.weight");
        pair("a.codec.vq.first.in_proj", r.first_in_w, r.first_in_b);
        pair("a.codec.vq.rest.in_proj", r.rest_in_w, r.rest_in_b);
        r.first_cb_norm = lookup("a.codec.vq.first.codebook.weight");
        r.rest_cb_norm = lookup("a.codec.vq.rest.codebook.weight");
    }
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
    const int window = weights.c2w.attention_window();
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
        if (wave.size() != size_t(window) * samples_per_frame ||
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

namespace {

constexpr int fish_frame_samples = 2048;
constexpr int fish_codec_batch = 32;

class fish_waveform {
public:
    fish_waveform(clip_ctx * clip, int threads, const qwen3tts_weights & weights)
        : clip(clip), threads(threads), weights(weights) {
        for (const auto & slot : qwen3tts_graph::state_slots(weights)) {
            state.push_back({"state_in_" + slot.name, "state_out_" + slot.name, std::vector<float>(slot.ne0 * slot.ne1)});
        }
    }

    void append(const std::vector<float> & frame) {
        const int groups = weights.n_codebooks();
        if (frame.size() != size_t(groups)) {
            throw std::runtime_error("Fish Audio predictor returned an unexpected codebook shape");
        }
        for (int group = 0; group < groups; ++group) {
            const auto bound = group ? weights.c2w.quant_rest_cb_w->ne[1] : weights.c2w.quant_first_cb_w->ne[1];
            if (!std::isfinite(frame[group]) || frame[group] < 0 || frame[group] >= bound) {
                throw std::runtime_error("Fish Audio predictor returned an invalid code");
            }
            codes.push_back(int32_t(frame[group]));
        }
        if (codes.size() == size_t(groups * fish_codec_batch)) {
            flush();
        }
    }

    std::vector<float> finish() {
        flush();
        return std::move(pcm);
    }

private:
    struct slot {
        std::string input, output;
        std::vector<float> values;
    };
    clip_ctx * clip;
    int threads;
    const qwen3tts_weights & weights;
    std::vector<slot> state;
    std::vector<int32_t> codes;
    std::vector<float> pcm;

    void flush() {
        if (codes.empty()) {
            return;
        }
        const int groups = weights.n_codebooks();
        const int frames = codes.size() / groups;
        std::vector<int32_t> group_major(codes.size());
        for (int group = 0; group < groups; ++group) {
            for (int frame = 0; frame < frames; ++frame) {
                group_major[group * frames + frame] = codes[frame * groups + group];
            }
        }
        std::vector<float> audio;
        std::vector<clip_audio_input> inputs{{"inp_codes", group_major.data(), group_major.size() * sizeof(int32_t)}};
        std::vector<clip_audio_output> outputs{{"out_audio", audio}};
        for (auto & slot : state) {
            inputs.push_back({slot.input.c_str(), slot.values.data(), slot.values.size() * sizeof(float)});
            outputs.push_back({slot.output.c_str(), slot.values});
        }
        const clip_image_f32 shape{1, 1, {}};
        qwen3tts_graph graph(clip, shape, weights, qwen3tts_graph::stage::waveform, 0, 1.0f, frames);
        clip_audio_generator_eval(clip, threads, graph.build(), inputs, outputs);
        if (audio.size() != size_t(frames) * fish_frame_samples ||
                !std::all_of(audio.begin(), audio.end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("Fish Audio waveform decoder returned invalid audio");
        }
        pcm.insert(pcm.end(), audio.begin(), audio.end());
        codes.clear();
    }
};

llama_token sample_fish_semantic(const float * logits, llama_token eos, llama_token semantic,
        int vocabulary, float temperature, const std::deque<llama_token> & history, std::mt19937 & rng) {
    std::vector<std::pair<float, llama_token>> candidates;
    candidates.reserve(vocabulary + 1);
    candidates.emplace_back(logits[eos], eos);
    for (int i = 0; i < vocabulary; ++i) {
        candidates.emplace_back(logits[semantic + i], semantic + i);
    }
    const auto higher_logit = [](const auto & a, const auto & b) { return a.first > b.first; };
    if (temperature == 0.0f) {
        const auto lower_logit = [&](const auto & a, const auto & b) { return higher_logit(b, a); };
        return std::max_element(candidates.begin(), candidates.end(), lower_logit)->second;
    }
    for (auto & [logit, id] : candidates) {
        if (std::find(history.begin(), history.end(), id) != history.end()) {
            logit = logit < 0.0f ? logit * 1.1f : logit / 1.1f;
        }
    }
    const size_t k = std::min<size_t>(30, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(), higher_logit);
    candidates.resize(k);
    bool repetition_aware = false;
    for (auto i = history.end() - std::min<size_t>(4, history.size()); i != history.end(); ++i) {
        if (std::find(std::next(i), history.end(), *i) != history.end()) {
            repetition_aware = true;
            break;
        }
    }
    const float top_p = repetition_aware ? 0.9f : 0.8f;
    const float temp = temperature > 0.0f ? temperature : repetition_aware ? 1.0f : 0.8f;
    const float best = candidates.front().first;
    std::vector<double> probabilities(k);
    double total = 0.0;
    for (size_t i = 0; i < k; ++i) {
        total += probabilities[i] = std::exp(double(candidates[i].first - best));
    }
    size_t kept = k;
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        sum += probabilities[i];
        if (i > 0 && sum > top_p * total) {
            kept = i;
            break;
        }
    }
    probabilities.resize(kept);
    for (size_t i = 0; i < kept; ++i) {
        probabilities[i] = std::exp(double(candidates[i].first - best) / temp);
    }
    return candidates[std::discrete_distribution<size_t>(probabilities.begin(), probabilities.end())(rng)].second;
}

llama_token sample_drama_semantic(const float * logits, llama_token eos, llama_token semantic,
        int vocabulary, float temperature, const std::deque<llama_token> & history, std::mt19937 & rng) {
    using candidate = std::pair<float, llama_token>;
    std::vector<candidate> candidates;
    candidates.reserve(vocabulary);
    candidates.emplace_back(logits[eos], eos);
    for (int i = 1; i < vocabulary; ++i) {
        candidates.emplace_back(logits[semantic + i], semantic + i);
    }
    const auto higher = [](const candidate & a, const candidate & b) { return a.first > b.first; };
    std::stable_sort(candidates.begin(), candidates.end(), higher);
    if (temperature == 0.0f) {
        return candidates.front().second;
    }
    std::vector<double> probabilities(candidates.size());
    const float best = candidates.front().first;
    for (size_t i = 0; i < candidates.size(); ++i) {
        probabilities[i] = std::exp(double(candidates[i].first - best) / temperature);
    }
    const double mass = std::accumulate(probabilities.begin(), probabilities.end(), 0.0);
    const auto draw = [&](size_t max_count, float top_p) {
        double sum = 0.0;
        size_t n = 0;
        do {
            sum += probabilities[n++];
        } while (n < max_count && sum <= top_p * mass);
        return candidates[std::discrete_distribution<size_t>(probabilities.begin(), probabilities.begin() + n)(rng)].second;
    };
    const auto first = draw(probabilities.size(), 0.9f);
    return first != eos && std::find(history.begin(), history.end(), first) != history.end() ?
            draw(std::min<size_t>(30, probabilities.size()), 0.95f) : first;
}

void decode_fish_tokens(llama_context * ctx, std::vector<llama_token> & tokens, llama_pos & pos,
        const std::function<void(const float *)> & prime = {}) {
    if (uint64_t(pos) + tokens.size() >= llama_n_ctx_seq(ctx)) {
        throw std::runtime_error("Fish Audio prompt does not leave context space for codec frames");
    }
    for (size_t offset = 0; offset < tokens.size();) {
        const int count = std::min<size_t>(tokens.size() - offset, llama_n_batch(ctx));
        llama_batch batch = llama_batch_get_one(tokens.data() + offset, count);
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("Fish Audio prompt decode failed");
        }
        if (prime) {
            for (int i = 0; i < count && offset + i + 1 < tokens.size(); ++i) {
                const auto * hidden = llama_get_embeddings_ith(ctx, i);
                if (!hidden) {
                    throw std::runtime_error("Drama 3 did not receive the prompt hidden state");
                }
                prime(hidden);
            }
        }
        pos += count;
        offset += count;
    }
}

std::vector<float> encode_fish_reference(clip_ctx * clip, const qwen3tts_weights & weights,
        int threads, int width, const std::string & file) {
    constexpr size_t max_samples = 44100 * 30;
    auto pcm = mtmd_read_audio_file(file, 44100, max_samples + 1);
    if (pcm.empty() || pcm.size() > max_samples) {
        throw std::runtime_error("Fish Audio requires a nonempty reference clip of at most 30 seconds");
    }
    const size_t frames = (pcm.size() + fish_frame_samples - 1) / fish_frame_samples;
    pcm.resize(frames * fish_frame_samples);
    const clip_image_f32 shape{int(pcm.size()), 1, {}};
    qwen3tts_graph graph(clip, shape, weights, qwen3tts_graph::stage::reference);
    std::vector<float> rows;
    clip_audio_generator_eval(clip, threads, graph.build(),
            {{"inp_raw", pcm.data(), pcm.size() * sizeof(float)}}, {{"spk_rows", rows}});
    if (rows.size() != frames * width ||
            !std::all_of(rows.begin(), rows.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("Fish Audio reference encoder returned invalid backbone rows");
    }
    return rows;
}

} // namespace

std::vector<float> mtmd_fish_tts_speak(const char * projector_path, const llama_model * model,
        llama_context * ctx, const llama_model_params & placement, bool use_gpu, bool flash_attention,
        bool drama, const std::string & text, const std::string & speaker_file, const std::string & speaker_text,
        int max_frames, float temperature, uint32_t seed) {
    if (drama && (!speaker_file.empty() || !speaker_text.empty())) {
        throw std::runtime_error("the Drama 3 speech GGUF does not contain a reference speaker encoder");
    }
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
    std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(
            clip_init_fish_tts(projector_path, params, llama_model_ssd_weights(model), width, drama, !speaker_file.empty()), clip_free);
    const qwen3tts_weights weights(clip.get(), drama ? qwen3tts_weights::variant::drama3 : qwen3tts_weights::variant::fish_s2,
            !speaker_file.empty());
    const auto * vocab = llama_model_get_vocab(model);
    const auto semantic = token(vocab, "<|semantic:0|>");
    const auto eos = token(vocab, "<|im_end|>");
    const int semantic_count = weights.c2w.quant_first_cb_w->ne[1];
    if (semantic + semantic_count > llama_vocab_n_tokens(vocab) ||
            token(vocab, "<|semantic:" + std::to_string(semantic_count - 1) + "|>") != semantic + semantic_count - 1) {
        throw std::runtime_error("Fish Audio backbone semantic token band does not match the codec");
    }
    const auto utterance = text.rfind("<|speaker:", 0) == 0 ? text : std::string("<|speaker:0|>") + (drama ? " " : "") + text;
    const auto threads = llama_n_threads(ctx);
    llama_pos pos = 0;
    if (!speaker_file.empty()) {
        auto rows = encode_fish_reference(clip.get(), weights, threads, width, speaker_file);
        const std::string transcript = speaker_text.empty() || speaker_text.rfind("<|speaker:", 0) == 0 ?
                speaker_text : "<|speaker:0|>" + speaker_text;
        std::vector<llama_token> intro;
        for (const auto & part : {std::string("<|im_start|>system\n"),
                std::string("convert the provided text to speech reference to the following:\n\nText:\n"),
                transcript, std::string("\n\nSpeech:\n")}) {
            if (!part.empty()) {
                auto ids = tokenize(vocab, part);
                intro.insert(intro.end(), ids.begin(), ids.end());
            }
        }
        decode_fish_tokens(ctx, intro, pos);
        decode_rows(ctx, width, rows, pos);
        auto tail = tokenize(vocab, "<|im_end|>\n");
        decode_fish_tokens(ctx, tail, pos);
    }
    std::vector<llama_token> prompt;
    std::vector<std::string> prompt_parts;
    if (drama) {
        prompt_parts = {"<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n"};
    }
    prompt_parts.insert(prompt_parts.end(), {"<|im_start|>user\n", utterance, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>"});
    for (const auto & part : prompt_parts) {
        auto ids = tokenize(vocab, part);
        prompt.insert(prompt.end(), ids.begin(), ids.end());
    }
    const int tower_rows = 4096;
    const int rows = prompt.size();
    int available = int(llama_n_ctx_seq(ctx)) - pos - rows;
    if (drama) {
        available = std::min(available, tower_rows - rows + 1);
    }
    const int limit = max_frames > 0 ? std::min(max_frames, available) : available;
    if (limit <= 0) {
        throw std::runtime_error("Fish Audio prompt leaves no context space for speech frames");
    }
    drama_tower_cache tower;
    ggml_context_ptr tower_meta;
    ggml_backend_buffer_ptr tower_buffer;
    const clip_image_f32 shape{1, 1, {}};
    std::function<void(const float *)> prime;
    if (drama) {
        tower_meta.reset(ggml_init({2 * weights.layers.size() * ggml_tensor_overhead(), nullptr, true}));
        if (!tower_meta) {
            throw std::runtime_error("could not initialize Drama 3 tower metadata");
        }
        const int capacity = rows - 1 + limit;
        for (const auto & layer : weights.layers) {
            tower.k.push_back(ggml_new_tensor_2d(tower_meta.get(), GGML_TYPE_F32, layer.k_w->ne[1], capacity));
            tower.v.push_back(ggml_new_tensor_2d(tower_meta.get(), GGML_TYPE_F32, layer.v_w->ne[1], capacity));
        }
        tower_buffer.reset(clip_audio_generator_alloc_state(clip.get(), tower_meta.get()));
        prime = [&](const float * hidden) {
            qwen3tts_graph graph(clip.get(), shape, weights, qwen3tts_graph::stage::drama_prompt);
            graph.set_drama_tower(tower, 0.0f);
            clip_audio_generator_eval(clip.get(), threads, graph.build(), {{"inp_raw", hidden, size_t(width) * sizeof(float)}}, {});
            ++tower.position;
        };
    }
    decode_fish_tokens(ctx, prompt, pos, prime);
    fish_waveform decoder(clip.get(), threads, weights);
    std::deque<llama_token> history;
    std::mt19937 rng(seed == UINT32_MAX ? std::random_device{}() : seed);
    std::vector<float> previous;
    for (int f = 0; f < limit; ++f) {
        const auto * hidden = llama_get_embeddings_ith(ctx, -1);
        const auto * logits = llama_get_logits_ith(ctx, -1);
        if (!hidden || !logits) {
            throw std::runtime_error("Fish Audio did not receive backbone logits and hidden state");
        }
        const auto sampled = drama ? sample_drama_semantic(logits, eos, semantic, semantic_count,
                temperature < 0.0f ? 1.0f : temperature, history, rng) :
                sample_fish_semantic(logits, eos, semantic, semantic_count, temperature, history, rng);
        if (sampled == eos) {
            break;
        }
        history.push_back(sampled);
        if (history.size() > 16) {
            history.pop_front();
        }
        const int32_t code = sampled - semantic;
        qwen3tts_graph graph(clip.get(), shape, weights, qwen3tts_graph::stage::predict);
        std::vector<float> codes, next;
        std::vector<clip_audio_input> inputs{{"inp_raw", hidden, size_t(width) * sizeof(float)}, {"inp_code0", &code, sizeof(code)}};
        std::vector<int32_t> extra;
        std::vector<float> random;
        const float prior_speech = previous.empty() ? 0.0f : 1.0f;
        if (drama) {
            graph.set_drama_tower(tower, temperature < 0.0f ? 1.0f : temperature);
            if (tower.position > 0) {
                for (int g = 2; g < weights.n_codebooks(); ++g) {
                    extra.push_back(g * weights.gen_code_embd_w->ne[1] + (previous.empty() ? 0 : int(previous[g])));
                }
                inputs.push_back({"inp_extra", extra.data(), extra.size() * sizeof(int32_t)});
                inputs.push_back({"inp_previous_speech", &prior_speech, sizeof(prior_speech)});
            }
            if (temperature != 0.0f) {
                random.resize(weights.n_codebooks() - 1);
                auto uniform = std::uniform_real_distribution<float>(0.0f, 1.0f);
                std::generate(random.begin(), random.end(), [&] { return uniform(rng); });
                inputs.push_back({"inp_rand", random.data(), random.size() * sizeof(float)});
            }
        }
        clip_audio_generator_eval(clip.get(), threads, graph.build(), inputs, {{"out_codes", codes}, {"gen_audio_out", next}});
        if (next.size() != size_t(width)) {
            throw std::runtime_error("Fish Audio predictor returned an invalid backbone row");
        }
        decoder.append(codes);
        previous = std::move(codes);
        ++tower.position;
        if (f + 1 < limit) {
            decode_rows(ctx, width, next, pos);
        }
    }
    auto audio = decoder.finish();
    if (audio.empty()) {
        throw std::runtime_error("Fish Audio returned no speech frames");
    }
    return audio;
}
