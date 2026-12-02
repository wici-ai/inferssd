#include "pockettts.h"

#include "src/llama-ext.h"
#include "pockettts-graph.h"
#include "mtmd-audio-file.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>

namespace {

using audio_clip_ptr = std::unique_ptr<clip_ctx, decltype(&clip_free)>;

ggml_tensor * required(clip_ctx * ctx, const std::string & name) {
    auto * t = clip_audio_generator_tensor(ctx, name.c_str());
    if (!t) {
        throw std::runtime_error("missing Pocket TTS tensor " + name);
    }
    return t;
}

std::vector<float> read_speaker_file(const std::string & path) {
    // Match the reference encoder and pad the last Mimi frame with silence.
    constexpr size_t max_samples = 30 * 24000;
    constexpr size_t hop = pockettts_samples_per_frame;
    auto pcm = mtmd_read_audio_file(path, 24000, max_samples);
    if (pcm.empty()) {
        throw std::runtime_error("could not read speaker audio");
    }
    pcm.resize(((pcm.size() + hop - 1) / hop) * hop, 0.0f);
    return pcm;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> ids(text.size() + 16);
    int count = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, false);
    if (count < 0) {
        ids.resize(-count);
        count = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, false);
    }
    if (count <= 0) {
        throw std::runtime_error("could not tokenize Pocket TTS prompt");
    }
    ids.resize(count);
    return ids;
}

std::vector<std::vector<llama_token>> split_on(const std::vector<llama_token> & ids,
        const std::vector<llama_token> & boundary) {
    std::vector<std::vector<llama_token>> chunks;
    size_t start = 0;
    bool previous = false;
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool matches = std::find(boundary.begin(), boundary.end(), ids[i]) != boundary.end();
        if (!matches && previous) {
            chunks.emplace_back(ids.begin() + start, ids.begin() + i);
            start = i;
        }
        previous = matches;
    }
    chunks.emplace_back(ids.begin() + start, ids.end());
    return chunks;
}

std::vector<std::vector<llama_token>> prompt_chunks(const llama_vocab * vocab, std::string text, bool pad_short) {
    for (char & ch : text) {
        if (ch == '\n' || ch == '\r') {
            ch = ' ';
        } else if (ch == ';') {
            ch = ',';
        }
    }
    const size_t start = text.find_first_not_of(' ');
    if (start == std::string::npos) {
        throw std::runtime_error("Pocket TTS requires text");
    }
    text = text.substr(start, text.find_last_not_of(' ') - start + 1);
    if (text.front() >= 'a' && text.front() <= 'z') {
        text.front() -= 'a' - 'A';
    }
    if (std::isalnum(static_cast<unsigned char>(text.back()))) {
        text += '.';
    }
    if (pad_short) {
        int words = 0;
        bool in_word = false;
        for (char ch : text) {
            words += !in_word && ch != ' ';
            in_word = ch != ' ';
        }
        if (words < 5) {
            text.insert(0, 8, ' ');
        }
    }
    constexpr size_t limit = 50;
    auto ids = tokenize(vocab, text);
    if (ids.size() <= limit) {
        return {std::move(ids)};
    }
    auto ending = tokenize(vocab, ".!...?");
    auto midway = tokenize(vocab, ",;:");
    ending.erase(ending.begin());
    midway.erase(midway.begin());
    std::vector<std::vector<llama_token>> chunks;
    for (auto & sentence : split_on(ids, ending)) {
        auto segments = sentence.size() > limit ? split_on(sentence, midway) :
            std::vector<std::vector<llama_token>>{std::move(sentence)};
        for (auto & segment : segments) {
            if (!chunks.empty() && chunks.back().size() + segment.size() <= limit) {
                chunks.back().insert(chunks.back().end(), segment.begin(), segment.end());
            } else {
                chunks.push_back(std::move(segment));
            }
        }
    }
    return chunks;
}

llama_token find_special(const llama_vocab * vocab, const std::string & name) {
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
        if (name == llama_vocab_get_text(vocab, i)) {
            return i;
        }
    }
    return LLAMA_TOKEN_NULL;
}

struct prompt_decoder {
    llama_context * ctx;
    int width;
    llama_pos pos = 0;

    void decode(llama_token * tokens, float * embeddings, int count) {
        for (int offset = 0; offset < count; ) {
            const int n = std::min<int>(count - offset, llama_n_batch(ctx));
            if (uint64_t(pos) + n > llama_n_ctx(ctx)) {
                throw std::runtime_error("Pocket TTS input exceeds the model context");
            }
            std::vector<llama_pos> positions(n);
            std::vector<int32_t> n_seq_id(n, 1);
            llama_seq_id seq_id = 0;
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            for (int i = 0; i < n; ++i) {
                positions[i] = pos++;
            }
            llama_batch batch{n, tokens ? tokens + offset : nullptr,
                embeddings ? embeddings + size_t(offset) * width : nullptr, positions.data(),
                n_seq_id.data(), seq_ids.data(), nullptr};
            if (llama_decode(ctx, batch) != 0) {
                throw std::runtime_error("Pocket TTS backbone decode failed");
            }
            offset += n;
        }
    }
};

} // namespace

void load_mimi_codec(clip_ctx * ctx, pockettts_codec & c, const std::string & sea_prefix,
        const std::string & tfm_prefix, int layers, size_t stages) {
    if (stages > c.seanet.stages.size() || layers <= 0) {
        throw std::runtime_error("invalid Mimi codec dimensions");
    }
    const auto lookup = [&](const std::string & name) { return required(ctx, name); };
    const auto pair = [&](const std::string & name, ggml_tensor * & w, ggml_tensor * & b) {
        w = lookup(name + ".weight");
        b = lookup(name + ".bias");
    };
    pair(sea_prefix + ".conv_in", c.seanet.conv_in_w, c.seanet.conv_in_b);
    pair(sea_prefix + ".conv_out", c.seanet.conv_out_w, c.seanet.conv_out_b);
    for (size_t i = 0; i < stages; ++i) {
        auto & s = c.seanet.stages[i];
        const auto prefix = sea_prefix + ".blk." + std::to_string(i);
        pair(prefix + ".res_conv1", s.res_conv1_w, s.res_conv1_b);
        pair(prefix + ".res_conv2", s.res_conv2_w, s.res_conv2_b);
        pair(prefix + ".scale_conv", s.scale_conv_w, s.scale_conv_b);
    }

    c.layers.resize(layers);
    for (int i = 0; i < layers; ++i) {
        auto & l = c.layers[i];
        const auto p = tfm_prefix + ".blk." + std::to_string(i);
        pair(p + ".ln1", l.ln_1_w, l.ln_1_b);
        pair(p + ".ln2", l.ln_2_w, l.ln_2_b);
        l.q_w       = lookup(p + ".attn_q.weight");
        l.k_w       = lookup(p + ".attn_k.weight");
        l.v_w       = lookup(p + ".attn_v.weight");
        l.o_w       = lookup(p + ".attn_out.weight");
        l.ls_1_w    = lookup(p + ".ls1.weight");
        l.ls_2_w    = lookup(p + ".ls2.weight");
        l.ff_up_w   = lookup(p + ".ffn_up.weight");
        l.ff_down_w = lookup(p + ".ffn_down.weight");
    }
}

pockettts_weights::pockettts_weights(clip_ctx * ctx, const clip_pockettts_info & info) {
    const auto lookup = [&](const std::string & name) { return required(ctx, name); };
    const auto pair = [&](const std::string & name, ggml_tensor * & w, ggml_tensor * & b) {
        w = lookup(name + ".weight");
        b = lookup(name + ".bias");
    };


    pair("a.gen.flow.input_proj", flow.input_proj_w, flow.input_proj_b);
    pair("a.gen.flow.cond_embd", flow.cond_embd_w, flow.cond_embd_b);
    pair("a.gen.flow.final.ada", flow.final_ada_w, flow.final_ada_b);
    pair("a.gen.flow.final.proj", flow.final_proj_w, flow.final_proj_b);
    for (size_t i = 0; i < flow.time.size(); ++i) {
        auto & t = flow.time[i];
        const auto p = "a.gen.flow.time." + std::to_string(i);
        t.freqs = lookup(p + ".freqs");
        t.norm = lookup(p + ".norm");
        pair(p + ".up", t.up_w, t.up_b);
        pair(p + ".down", t.down_w, t.down_b);
    }
    for (int i = 0; ; ++i) {
        const auto p = "a.gen.flow.blk." + std::to_string(i);
        auto * w = clip_audio_generator_tensor(ctx, (p + ".norm.weight").c_str());
        if (!w) {
            break;
        }
        auto & b = flow.blocks.emplace_back();
        pair(p + ".norm", b.norm_w, b.norm_b);
        pair(p + ".up", b.up_w, b.up_b);
        pair(p + ".down", b.down_w, b.down_b);
        pair(p + ".ada", b.ada_w, b.ada_b);
    }
    pair("a.gen.out_eos", eos_w, eos_b);
    input_proj_w       = lookup("a.gen.input_linear.weight");
    mean               = lookup("a.gen.emb_mean");
    stddev             = lookup("a.gen.emb_std");
    decoder.projection = lookup("a.gen.wav.quant_out.weight");
    decoder.resample   = lookup("a.gen.wav.upsample.weight");
    load_mimi_codec(ctx, decoder, "a.gen.wav.seanet", "a.gen.wav.tfm", clip_get_hparams(ctx)->n_layer, pockettts_ratios.size());
    if (info.has_speaker_encoder) {
        load_mimi_codec(ctx, speaker, "a.seanet", "a", info.speaker_layers, pockettts_ratios.size());
        speaker.projection = lookup("a.speaker_proj.weight");
        speaker.resample   = lookup("a.downsample.conv.weight");
    }
}

std::vector<float> mtmd_pockettts_speak(const char * projector_path, const llama_model * model, llama_context * ctx,
        const llama_model_params & placement, bool use_gpu, const std::string & text, const std::string & voice,
        const std::string & speaker_file, int max_frames, float temperature, uint32_t seed) {
    clip_pockettts_info info;
    clip_context_params params{};
    params.ssd_services = llama_ssd_context_services(ctx);
    params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
    params.use_gpu = use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (params.use_gpu) {
        params.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(params.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    const int width = llama_model_n_embd(model);
    audio_clip_ptr clip(clip_init_pockettts(projector_path, params, llama_model_ssd_weights(model), width, info), clip_free);
    pockettts_weights weights(clip.get(), info);
    const int threads = llama_n_threads(ctx);
    const clip_image_f32 shape{1, 1, {}};
    const auto * vocab = llama_model_get_vocab(model);
    const llama_token bos_before_voice = find_special(vocab, "<|bos_before_voice|>");
    const llama_token audio_bos = find_special(vocab, "<|audio_bos|>");
    if (audio_bos == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("Pocket TTS vocabulary has no <|audio_bos|>");
    }

    std::vector<float> voice_rows;
    const std::string chosen = voice.empty() ? info.default_voice : voice;
    if (!speaker_file.empty()) {
        if (!info.has_speaker_encoder) {
            throw std::runtime_error("this Pocket TTS projector has no speaker encoder");
        }
        auto pcm = read_speaker_file(speaker_file);
        pockettts_graph graph(clip.get(), shape, weights, pockettts_graph::STAGE_SPEAKER, pcm.size() / 120,
                info.speaker_heads, info.speaker_eps);
        clip_audio_generator_eval(clip.get(), threads, graph.build(),
                {{"inp_speaker", pcm.data(), pcm.size() * sizeof(float)}}, {{"out_voice", voice_rows}});
    } else if (!chosen.empty() && chosen != "none") {
        const auto * table = clip_audio_generator_tensor(clip.get(), ("voice." + chosen).c_str());
        if (!table || table->type != GGML_TYPE_F32 || table->ne[0] != width || ggml_n_dims(table) > 2 ||
                table->ne[1] >= llama_n_ctx(ctx)) {
            throw std::runtime_error("unknown or invalid Pocket TTS voice " + chosen);
        }
        voice_rows.resize(ggml_nelements(table));
        ggml_backend_tensor_get(table, voice_rows.data(), 0, ggml_nbytes(table));
    }

    prompt_decoder decoder{ctx, width};
    if (!voice_rows.empty()) {
        if (bos_before_voice != LLAMA_TOKEN_NULL) {
            llama_token bos = bos_before_voice;
            decoder.decode(&bos, nullptr, 1);
        }
        decoder.decode(nullptr, voice_rows.data(), voice_rows.size() / width);
    }
    const llama_pos voice_end = decoder.pos;
    auto chunks = prompt_chunks(vocab, text, info.variant == "english_2026-01");
    std::vector<float> audio;
    if (seed == LLAMA_DEFAULT_SEED) {
        seed = std::random_device{}();
    }
    const size_t n_latent = weights.input_proj_w->ne[0];
    std::vector<float> noise(n_latent, 0.0f);
    const bool use_noise = temperature > 0.0f;
    int remaining = max_frames < 0 ? int(llama_n_ctx(ctx)) : max_frames;

    std::mt19937 rng(seed);
    for (auto & chunk : chunks) {
        if (remaining <= 0) {
            break;
        }
        const int tokens = chunk.size();
        const int tail = info.variant == "french_24l" ? 8 : tokens <= 6 ? 5 : 3;
        const int count = std::min<int>(remaining, std::ceil((tokens / 3.0 + 2.0) * 12.5));
        chunk.push_back(audio_bos);
        decoder.decode(chunk.data(), nullptr, chunk.size());

        const auto slots = pockettts_graph::state_slots(weights.decoder);
        std::vector<std::string> in_names, out_names;
        std::vector<std::vector<float>> codec_state(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            in_names.push_back("state_in_" + slots[i].name);
            out_names.push_back("state_out_" + slots[i].name);
            codec_state[i].resize(slots[i].ne0 * slots[i].ne1);
        }
        std::vector<float> latents;
        const auto flush = [&] {
            if (latents.empty()) {
                return;
            }
            pockettts_graph graph(clip.get(), shape, weights, pockettts_graph::STAGE_WAVEFORM, latents.size() / n_latent);
            std::vector<float> pcm;
            std::vector<clip_audio_input> inputs{{"inp_feats", latents.data(), latents.size() * sizeof(float)}};
            std::vector<clip_audio_output> outputs{{"out_audio", pcm}};
            for (size_t i = 0; i < slots.size(); ++i) {
                auto & state = codec_state[i];
                inputs.push_back({in_names[i].c_str(), state.data(), state.size() * sizeof(float)});
                outputs.push_back({out_names[i].c_str(), state});
            }
            clip_audio_generator_eval(clip.get(), threads, graph.build(), inputs, outputs);
            audio.insert(audio.end(), pcm.begin(), pcm.end());
            latents.clear();
        };

        int eos_step = -1;
        for (int frame = 0; frame < count; ++frame) {
            const float * hidden = llama_get_embeddings_ith(ctx, -1);
            if (!hidden) {
                throw std::runtime_error("Pocket TTS backbone did not return a hidden state");
            }
            if (use_noise) {
                std::normal_distribution<float> normal(0.0f, std::sqrt(temperature));
                for (float & sample : noise) {
                    sample = normal(rng);
                }
            }
            std::vector<float> latent, embedding, eos;
            {
                pockettts_graph graph(clip.get(), shape, weights, pockettts_graph::STAGE_FLOW, 1);
                clip_audio_generator_eval(clip.get(), threads, graph.build(),
                        {{"inp_hidden", hidden, size_t(width) * sizeof(float)},
                         {"inp_noise", noise.data(), noise.size() * sizeof(float)}},
                        {{"out_feats", latent}, {"out_embedding", embedding}, {"out_eos_score", eos}});
            }
            if (eos.front() > -4.0f && eos_step < 0) {
                eos_step = frame;
            }
            if (eos_step >= 0 && frame >= eos_step + tail) {
                break;
            }
            latents.insert(latents.end(), latent.begin(), latent.end());
            --remaining;
            if (latents.size() >= n_latent * 8) {
                flush();
            }
            if (frame + 1 < count) {
                decoder.decode(nullptr, embedding.data(), 1);
            }
        }
        flush();
        if (&chunk != &chunks.back()) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, voice_end, -1)) {
                throw std::runtime_error("could not clear Pocket TTS chunk context");
            }
            decoder.pos = voice_end;
        }
    }
    if (audio.empty() || std::any_of(audio.begin(), audio.end(), [](float sample) { return !std::isfinite(sample); })) {
        throw std::runtime_error("Pocket TTS produced invalid audio");
    }
    return audio;
}
