#include "tiny-voca.h"
#include "clip.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml/src/ggml-ssd/platform/file.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "src/llama-ext.h"
#include "src/llama-gguf-shards.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

using tiny_voca = mtmd_tiny_voca_graph;

struct mtmd_tiny_voca_context {
    std::unique_ptr<clip_ctx, decltype(&clip_free)> projector{nullptr, clip_free};
    llama_model_ptr prosody;
    llama_model_ptr acoustic;
    const llama_model * encoder_model;
    llama_context * encoder;
    int threads;
};

namespace {

constexpr int n_embd = 192;

class projector_source {
public:
    explicit projector_source(const char * path)
        : shards(llama_gguf_open_shards(path, true)), metadata(shards.front().header.get()) {
        files.reserve(shards.size());
        for (const auto & shard : shards) {
            const int fd = ssd::platform::stream_fd(shard.file.get());
            uint64_t size;
            if (!ssd::platform::file_size(fd, size) || size > SIZE_MAX) {
                throw std::runtime_error("unable to determine Tiny-Voca projector length: " + shard.path);
            }
            files.push_back({shard.path.c_str(), size_t(size), fd});
        }
    }

    llama_model_ptr stack(const std::string & prefix, uint32_t layers, const llama_model * main, size_t budget,
            const llama_model_params & placement) {
        gguf_context_ptr out(gguf_init_empty());
        gguf_set_val_str(out.get(), "general.architecture", "tiny-voca");
        gguf_set_val_str(out.get(), "tokenizer.ggml.model", "none");
        gguf_set_val_u32(out.get(), "tiny-voca.vocab_size", 1);
        gguf_set_val_u32(out.get(), "tiny-voca.context_length", tiny_voca::n_max_frames);
        gguf_set_val_u32(out.get(), "tiny-voca.embedding_length", n_embd);
        gguf_set_val_u32(out.get(), "tiny-voca.feed_forward_length", u32("clip.gen.audio.feed_forward_length"));
        gguf_set_val_u32(out.get(), "tiny-voca.block_count", layers);
        const uint32_t heads = u32("clip.gen.audio.attention.head_count");
        gguf_set_val_u32(out.get(), "tiny-voca.attention.head_count", heads);
        gguf_set_val_u32(out.get(), "tiny-voca.attention.head_count_kv", heads);
        const int64_t eps_key = gguf_find_key(metadata, "clip.gen.audio.attention.layer_norm_epsilon");
        if (eps_key < 0) {
            throw std::runtime_error("Tiny-Voca projector is missing the attention epsilon");
        }
        gguf_set_val_f32(out.get(), "tiny-voca.attention.layer_norm_epsilon", gguf_get_val_f32(metadata, eps_key));
        gguf_set_val_f32(out.get(), "tiny-voca.rope.freq_base", tiny_voca::rope_theta);
        gguf_set_val_bool(out.get(), "tiny-voca.attention.causal", false);

        ranges.clear();
        for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
            const auto & shard = shards[shard_idx];
            const size_t size = files[shard_idx].bytes;
            const size_t base = gguf_get_data_offset(shard.header.get());
            for (int64_t i = 0; i < gguf_get_n_tensors(shard.header.get()); ++i) {
                const std::string name = gguf_get_tensor_name(shard.header.get(), i);
                if (name.rfind(prefix, 0) != 0) {
                    continue;
                }
                ggml_tensor tensor = *ggml_get_tensor(shard.tensors.get(), name.c_str());
                ggml_set_name(&tensor, name.substr(prefix.size()).c_str());
                const size_t off = gguf_get_tensor_offset(shard.header.get(), i);
                const size_t bytes = ggml_nbytes(&tensor);
                if (base > size || off > size - base || bytes > size - base - off) {
                    throw std::runtime_error("invalid Tiny-Voca frame stack tensor extent: " + shard.path + ": " + name);
                }
                if (!ranges.emplace(tensor.name, extent{shard_idx, base + off, bytes}).second) {
                    throw std::runtime_error("duplicate Tiny-Voca frame stack tensor: " + name);
                }
                gguf_add_tensor(out.get(), &tensor);
            }
        }
        if (ranges.size() != layers * 18 + 2) {
            throw std::runtime_error("unexpected Tiny-Voca frame stack tensor count");
        }

        auto params = llama_model_default_params();
        params.devices = placement.devices;
        params.n_gpu_layers = placement.n_gpu_layers;
        params.split_mode = placement.split_mode;
        params.main_gpu = placement.main_gpu;
        params.tensor_split = placement.tensor_split;
        params.tensor_buft_overrides = placement.tensor_buft_overrides;
        params.use_mmap = false;
        params.ssd_weight_budget = budget;
        auto * shared_weights = llama_model_ssd_weights(main);
        llama_model_ptr model;
        if (shared_weights) {
            const llama_model_ssd_index indexed{files.data(), files.size(), get_extent, this, shared_weights};
            model.reset(llama_model_init_from_user_ssd_index(out.get(), read_tensor, this, params, indexed));
        } else {
            model.reset(llama_model_init_from_user(out.get(), read_tensor, this, params));
        }
        if (!model) {
            throw std::runtime_error("unable to initialize Tiny-Voca frame stack");
        }
        return model;
    }

private:
    struct extent {
        size_t file;
        size_t offset;
        size_t bytes;
    };
    std::vector<llama_gguf_shard> shards;
    const gguf_context * metadata;
    std::vector<llama_model_ssd_index::file> files;
    std::map<std::string, extent> ranges;

    uint32_t u32(const char * key) const {
        const auto id = gguf_find_key(metadata, key);
        if (id < 0) {
            throw std::runtime_error(std::string("Tiny-Voca projector is missing ") + key);
        }
        return gguf_get_val_u32(metadata, id);
    }

    static bool get_extent(const ggml_tensor * tensor, void * userdata, size_t * file, size_t * offset) {
        const auto & self = *static_cast<projector_source *>(userdata);
        const auto it = self.ranges.find(tensor->name);
        if (it == self.ranges.end()) {
            return false;
        }
        if (it->second.bytes != ggml_nbytes(tensor)) {
            throw std::runtime_error(std::string("incorrect Tiny-Voca tensor size: ") + tensor->name);
        }
        *file = it->second.file;
        *offset = it->second.offset;
        return true;
    }

    static void read_tensor(ggml_tensor * tensor, void * userdata) {
        auto & self = *static_cast<projector_source *>(userdata);
        const size_t bytes = ggml_nbytes(tensor);
        size_t file = 0;
        size_t offset = 0;
        if (!get_extent(tensor, userdata, &file, &offset)) {
            // Frame stacks take input embeddings. The generated token table is unused.
            if (tensor->type == GGML_TYPE_F32 && std::string(tensor->name).find(".scale") != std::string::npos) {
                std::vector<float> ones(ggml_nelements(tensor), 1.0f);
                ggml_backend_tensor_set(tensor, ones.data(), 0, bytes);
            } else {
                ggml_backend_tensor_memset(tensor, 0, 0, bytes);
            }
            return;
        }
        std::vector<uint8_t> data(bytes);
        if (!ssd::platform::pread_exact(self.files[file].indexed_fd, data.data(), bytes, offset)) {
            throw std::runtime_error(std::string("unable to read Tiny-Voca tensor ") + tensor->name);
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, bytes);
    }
};

std::vector<float> read_f32(const clip_ctx * ctx, const std::string & name, int64_t cols, int64_t rows = 1) {
    const auto * tensor = clip_audio_generator_tensor(ctx, name.c_str());
    if (!tensor || tensor->type != GGML_TYPE_F32 || tensor->ne[0] != cols || tensor->ne[1] != rows ||
            ggml_n_dims(tensor) > 2) {
        throw std::runtime_error("invalid Tiny-Voca tensor " + name);
    }
    std::vector<float> data(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
    return data;
}

std::vector<float> encode(llama_context * ctx, const std::vector<float> & rows) {
    const auto n_rows = int32_t(rows.size() / n_embd);
    auto batch = llama_batch_init(n_rows, n_embd, 1);
    batch.n_tokens = n_rows;
    std::copy(rows.begin(), rows.end(), batch.embd);
    for (int32_t i = 0; i < n_rows; ++i) {
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    const int32_t code = llama_encode(ctx, batch);
    llama_batch_free(batch);
    const float * embeddings = code == 0 ? llama_get_embeddings(ctx) : nullptr;
    if (!embeddings) {
        throw std::runtime_error("Tiny-Voca encoder failed");
    }
    return std::vector<float>(embeddings, embeddings + rows.size());
}

std::vector<float> run_stack(llama_model * model, const std::vector<float> & rows, int threads) {
    const auto n = uint32_t(rows.size() / n_embd);
    auto params = llama_context_default_params();
    params.n_ctx = n;
    params.n_batch = n;
    params.n_ubatch = n;
    params.n_seq_max = 1;
    params.n_threads = params.n_threads_batch = threads;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    params.no_perf = true;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    if (!ctx) {
        throw std::runtime_error("unable to create Tiny-Voca frame stack context");
    }
    return encode(ctx.get(), rows);
}

void synthesize(const mtmd_tiny_voca_context & ctx, const std::vector<llama_token> & tokens,
        const std::vector<float> & hidden, const float * voice, float speed,
        std::mt19937 & rng, std::vector<float> & out) {
    auto * proj = ctx.projector.get();
    const auto c = read_f32(proj, "a.gen.token_class", llama_vocab_n_tokens(llama_model_get_vocab(ctx.encoder_model)));
    const auto frame_pos_w = read_f32(proj, "a.gen.frame_pos.weight", 3, n_embd);
    const auto frame_pos_b = read_f32(proj, "a.gen.frame_pos.bias", n_embd);
    const auto head_w = read_f32(proj, "a.gen.prosody_head.weight", n_embd, 3);
    const auto head_b = read_f32(proj, "a.gen.prosody_head.bias", 3);
    const auto prosody_w = read_f32(proj, "a.gen.prosody_proj.weight", 3, n_embd);
    const auto prosody_b = read_f32(proj, "a.gen.prosody_proj.bias", n_embd);

    std::vector<float> duration;
    if (!clip_tiny_voca_compute(proj, ctx.threads, true, hidden, duration) || duration.size() != 2 * tokens.size()) {
        throw std::runtime_error("Tiny-Voca duration prediction failed");
    }
    size_t frames = 0;
    std::vector<size_t> counts(tokens.size());
    for (size_t i = 0; i < counts.size(); ++i) {
        const float log_duration = std::clamp(duration[2*i], 0.0f, std::log1p(tiny_voca::max_dur));
        const auto count = size_t(std::max(1.0, std::nearbyint(double(std::expm1(log_duration)) / speed)));
        counts[i] = c.at(tokens[i]) > 0.0f || duration[2*i+1] > 0.0f ? count : 0;
        frames += counts[i];
    }
    if (frames == 0 || frames > tiny_voca::n_max_frames) {
        throw std::runtime_error("Tiny-Voca utterance exceeds its frame context");
    }

    std::vector<float> x(frames * n_embd);
    std::vector<size_t> owner(frames);
    size_t frame = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        for (size_t j = 0; j < counts[i]; ++j, ++frame) {
            const float rel = (float(j) + 0.5f) / float(counts[i]);
            const float pos[] = { rel, 1.0f - rel, std::log1p(float(counts[i])) / 4.0f };
            for (int k = 0; k < n_embd; ++k) {
                const float * w = frame_pos_w.data() + k * 3;
                x[frame*n_embd+k] = hidden[i*n_embd+k] + frame_pos_b[k] + w[0]*pos[0] + w[1]*pos[1] + w[2]*pos[2] + voice[k];
            }
            owner[frame] = i;
        }
    }

    const auto prosody = run_stack(ctx.prosody.get(), x, ctx.threads);
    std::vector<float> f0(frames);
    for (size_t f = 0; f < frames; ++f) {
        const float * h = prosody.data() + f*n_embd;
        float p[3];
        for (int k = 0; k < 3; ++k) {
            p[k] = head_b[k];
            const float * w = head_w.data() + k*n_embd;
            for (int j = 0; j < n_embd; ++j) {
                p[k] += w[j] * h[j];
            }
        }
        if (c.at(tokens[owner[f]]) == 2.0f) {
            p[1] = std::max(p[1], 2.0f);
        }
        f0[f] = std::clamp(tiny_voca::f0_ref * std::exp(p[0]), tiny_voca::f0_min, tiny_voca::f0_max);
        const float cond[] = { std::clamp(p[0], -2.0f, 1.5f), p[1] > 0.0f ? 1.0f : 0.0f, std::clamp(p[2], -4.5f, 3.0f) };
        for (int k = 0; k < n_embd; ++k) {
            const float * w = prosody_w.data() + k*3;
            x[f*n_embd+k] = h[k] + prosody_b[k] + w[0]*cond[0] + w[1]*cond[1] + w[2]*cond[2];
        }
    }

    const auto acoustic = run_stack(ctx.acoustic.get(), x, ctx.threads);
    std::vector<float> vocoder;
    if (!clip_tiny_voca_compute(proj, ctx.threads, false, acoustic, vocoder) ||
            vocoder.size() != frames * tiny_voca::n_voc) {
        throw std::runtime_error("Tiny-Voca vocoder prediction failed");
    }
    std::vector<float> pcm;
    tiny_voca::synth(vocoder, f0, rng, pcm);
    out.insert(out.end(), pcm.begin(), pcm.end());
}

} // namespace

mtmd_tiny_voca_context * mtmd_tiny_voca_init(const char * path, const llama_model * model, llama_context * ctx,
        size_t budget, int threads, const llama_model_params & placement, bool projector_use_gpu) {
    if (llama_model_n_embd(model) != n_embd) {
        throw std::runtime_error("unexpected Tiny-Voca encoder dimensions");
    }
    auto result = std::make_unique<mtmd_tiny_voca_context>();
    result->encoder_model = model;
    result->encoder = ctx;
    result->threads = threads;
    clip_context_params clip{};
    clip.ssd_services = llama_ssd_context_services(ctx);
    clip.use_gpu = projector_use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (clip.use_gpu) {
        clip.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(clip.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            clip.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    result->projector.reset(clip_init_tiny_voca(path, clip, llama_model_ssd_weights(model)));
    projector_source indexed(path);
    result->prosody = indexed.stack("a.gen.prosody.", tiny_voca::n_prosody_layer, model, budget, placement);
    result->acoustic = indexed.stack("a.gen.acoustic.", tiny_voca::n_acoustic_layer, model, budget, placement);
    return result.release();
}

void mtmd_tiny_voca_free(mtmd_tiny_voca_context * ctx) {
    delete ctx;
}

std::string mtmd_tiny_voca_phonemize_word(const mtmd_tiny_voca_context * ctx, const std::string & word) {
    const auto * proj = ctx->projector.get();
    const auto * embd = clip_audio_generator_tensor(proj, "a.gen.g2p.embed.weight");
    const auto * hidden = clip_audio_generator_tensor(proj, "a.gen.g2p.gru.weight_hh_l0");
    if (!embd || !hidden || embd->ne[0] < 1 || embd->ne[0] > 128 || hidden->ne[0] < 1 || hidden->ne[0] > 256) {
        return {};
    }
    mtmd_tiny_voca g;
    const int64_t w = g.g2p_n_width = embd->ne[0];
    const int64_t h = g.g2p_n_hidden = hidden->ne[0];
    g.g2p_embd = read_f32(proj, "a.gen.g2p.embed.weight", w, tiny_voca::n_g2p_letter + 1);
    g.g2p_slot = read_f32(proj, "a.gen.g2p.slot", w, tiny_voca::n_g2p_slot);
    for (int layer = 0; layer < 2; ++layer) {
        for (const char * direction : {"", "_reverse"}) {
            const std::string suffix = "_l" + std::to_string(layer) + direction;
            mtmd_tiny_voca::g2p_gru gru;
            gru.w_ih = read_f32(proj, "a.gen.g2p.gru.weight_ih" + suffix, layer == 0 ? w : 2*h, 3*h);
            gru.w_hh = read_f32(proj, "a.gen.g2p.gru.weight_hh" + suffix, h, 3*h);
            gru.b_ih = read_f32(proj, "a.gen.g2p.gru.bias_ih" + suffix, 3*h);
            gru.b_hh = read_f32(proj, "a.gen.g2p.gru.bias_hh" + suffix, 3*h);
            g.g2p_layers.push_back(std::move(gru));
        }
    }
    g.g2p_out_w = read_f32(proj, "a.gen.g2p.out.weight", 2*h, tiny_voca::n_g2p_symbol + 1);
    g.g2p_out_b = read_f32(proj, "a.gen.g2p.out.bias", tiny_voca::n_g2p_symbol + 1);
    return tiny_voca::g2p(g, word);
}

std::vector<float> mtmd_tiny_voca_speak(const mtmd_tiny_voca_context * ctx, const std::string & phonemes,
        const std::string & voice, float speed, uint32_t seed) {
    if (!std::isfinite(speed) || speed < 0.25f || speed > 4.0f) {
        throw std::runtime_error("Tiny-Voca speed must be between 0.25 and 4");
    }
    const auto * vocab = llama_model_get_vocab(ctx->encoder_model);
    const auto vocab_size = llama_vocab_n_tokens(vocab);
    const auto * proj = ctx->projector.get();
    const auto tokens = read_f32(proj, "a.gen.tok_embd.weight", n_embd, vocab_size);
    const auto stress = read_f32(proj, "a.gen.stress_embd.weight", n_embd, 3);
    const auto voices = read_f32(proj, "voice." + voice, 2*n_embd);
    std::map<std::string, llama_token> lookup;
    for (llama_token id = 0; id < vocab_size; ++id) {
        lookup.emplace(llama_vocab_get_text(vocab, id), id);
    }

    const auto bos = lookup.at("<bos>");
    const auto eos = lookup.at("<eos>");
    const auto sp = lookup.at("<sp>");
    const auto unk = lookup.at("<unk>");
    const size_t limit = std::min({llama_n_ctx_seq(ctx->encoder), llama_n_ubatch(ctx->encoder),
                                  uint32_t(llama_model_n_ctx_train(ctx->encoder_model))});
    if (limit < 8) {
        throw std::runtime_error("Tiny-Voca context must contain at least eight tokens");
    }

    std::vector<float> audio;
    std::vector<llama_token> ids{bos};
    std::vector<int> accents{0};
    std::mt19937 rng(seed);
    auto flush = [&] {
        while (ids.size() > 1 && ids.back() == sp) {
            ids.pop_back();
            accents.pop_back();
        }
        if (ids.size() == 1) {
            return;
        }
        ids.push_back(eos);
        accents.push_back(0);
        std::vector<float> rows(ids.size() * n_embd);
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto * t = tokens.data() + size_t(ids[i]) * n_embd;
            const auto * a = stress.data() + size_t(accents[i]) * n_embd;
            for (int k = 0; k < n_embd; ++k) {
                rows[i*n_embd+k] = t[k] + a[k] + voices[k];
            }
        }
        synthesize(*ctx, ids, encode(ctx->encoder, rows), voices.data()+n_embd, speed, rng, audio);
        ids.resize(1);
        accents.resize(1);
    };

    std::istringstream input(phonemes);
    for (std::string phoneme; input >> phoneme;) {
        if (phoneme == "<eos>") {
            flush();
            continue;
        }
        if (phoneme == "<bos>" || phoneme == "<pad>" || (phoneme == "<sp>" && ids.size() == 1)) {
            continue;
        }
        int accent = 0;
        if (phoneme.rfind("\xcb\x88", 0) == 0 || phoneme.rfind("\xcb\x8c", 0) == 0) {
            accent = phoneme[1] == char(0x88) ? 1 : 2;
            phoneme.erase(0, 2);
        }
        const auto entry = lookup.find(phoneme);
        ids.push_back(entry == lookup.end() ? unk : entry->second);
        accents.push_back(accent);
        if (ids.size() >= limit - 1) {
            flush();
        }
    }
    flush();
    if (audio.empty()) {
        throw std::runtime_error("Tiny-Voca prompt has no phonemes");
    }
    return audio;
}
