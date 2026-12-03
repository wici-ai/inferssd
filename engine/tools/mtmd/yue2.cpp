// SPDX-License-Identifier: Apache-2.0
#include "yue2.h"
#include "music-vae.h"
#include "mtmd-llama-weights.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace {
constexpr int n_latent = 64;
constexpr int n_freq = 256;
constexpr int n_ctx_max = 24576;
constexpr int vae_ratio = 1920;
constexpr int vae_trim = 64;

llama_model_ptr nar_model(mtmd_llama_weights & source, llama_model_params placement, ggml_ssd_weights * weights) {
    auto * meta = source.metadata();
    auto field = [&](const char * key, gguf_type type) {
        const auto id = gguf_find_key(meta, key);
        if (id < 0 || gguf_get_kv_type(meta, id) != type) {
            throw std::runtime_error(std::string("missing or invalid YuE2 projector field ") + key);
        }
        return id;
    };
    auto u32 = [&](const char * key) { return gguf_get_val_u32(meta, field(key, GGUF_TYPE_UINT32)); };
    const auto layers = u32("clip.gen.audio.block_count");
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_val_str(out.get(), "general.architecture", "qwen3");
    gguf_set_val_str(out.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(out.get(), "qwen3.vocab_size", 1);
    gguf_set_val_u32(out.get(), "qwen3.context_length", n_ctx_max);
    gguf_set_val_u32(out.get(), "qwen3.embedding_length", u32("clip.gen.audio.embedding_length"));
    gguf_set_val_u32(out.get(), "qwen3.feed_forward_length", u32("clip.gen.audio.feed_forward_length"));
    gguf_set_val_u32(out.get(), "qwen3.block_count", layers);
    gguf_set_val_u32(out.get(), "qwen3.attention.head_count", u32("clip.gen.audio.attention.head_count"));
    gguf_set_val_u32(out.get(), "qwen3.attention.head_count_kv", u32("clip.gen.audio.attention.head_count_kv"));
    gguf_set_val_f32(out.get(), "qwen3.attention.layer_norm_rms_epsilon",
            gguf_get_val_f32(meta, field("clip.gen.audio.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32)));
    gguf_set_val_f32(out.get(), "qwen3.rope.freq_base", 1000000.0f);
    return llama_model_ptr(source.load(out.get(), "a.gen.nar.", size_t(layers) * 11 + 1, placement, weights));
}

struct owned_batch {
    llama_batch b;
    owned_batch(int rows, int width) : b(llama_batch_init(rows, width, 1)) { b.n_tokens = rows; }
    ~owned_batch() { llama_batch_free(b); }
    owned_batch(const owned_batch &) = delete;
    void set(int i, llama_pos pos, llama_seq_id seq, bool output) {
        b.pos[i] = pos;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = seq;
        b.logits[i] = output;
    }
    void decode(llama_context * ctx) {
        if (llama_decode(ctx, b) != 0) {
            throw std::runtime_error("YuE2 transformer decode failed");
        }
    }
};

std::vector<float> project(clip_ctx * clip, int threads, const std::string & layer,
        const std::vector<float> & x, bool timestep = false) {
    ggml_context_ptr mem(ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true}));
    auto * c = mem.get();
    auto fetch = [&](const std::string & name) {
        auto * t = clip_audio_generator_tensor(clip, ("a.gen.nar." + name).c_str());
        if (!t) { throw std::runtime_error("missing YuE2 NAR projection " + name); }
        return t;
    };
    auto * w = fetch(layer + ".weight");
    if (x.empty() || x.size() % w->ne[0]) { throw std::runtime_error("invalid YuE2 projection width"); }
    auto * in = ggml_new_tensor_2d(c, GGML_TYPE_F32, w->ne[0], x.size() / w->ne[0]);
    ggml_set_input(in);
    ggml_set_name(in, "input");
    auto * result = ggml_add(c, ggml_mul_mat(c, w, in), fetch(layer + ".bias"));
    if (timestep) {
        result = ggml_add(c, ggml_mul_mat(c, fetch("time.2.weight"), ggml_silu(c, result)), fetch("time.2.bias"));
    }
    ggml_set_name(result, "rows");
    ggml_set_output(result);
    auto * graph = ggml_new_graph_custom(c, 32, false);
    ggml_build_forward_expand(graph, result);
    std::vector<float> out;
    clip_audio_generator_eval(clip, threads, graph, {{"input", x.data(), sizeof(float) * x.size()}}, {{"rows", out}});
    return out;
}

struct yue2_job {
    const llama_model * backbone;
    llama_context * lctx;
    llama_model * nar;
    clip_ctx * clip;
    const llama_vocab * vocab;
    int width;
    int threads;
    int flow_steps;
    llama_flash_attn_type flash;
    std::mt19937 noise;
    std::mt19937 rng;
    bool in_codes = false;
    bool mode_off = false;
    float cfg_scale = 1.0f;
    llama_pos pos = 0;
    llama_pos upos = 0;
    std::vector<llama_token> prefix, neg, history, codes;
    std::vector<float> logits;

    yue2_job(const llama_model * model, llama_context * ctx, llama_model * nar, clip_ctx * clip,
            int steps, llama_flash_attn_type flash, uint32_t seed)
        : backbone(model), lctx(ctx), nar(nar), clip(clip), vocab(llama_model_get_vocab(model)),
          width(llama_model_n_embd(model)), threads(llama_n_threads(ctx)), flow_steps(steps), flash(flash),
          noise(seed), rng(seed) {}

    std::vector<llama_token> tokenize(const std::string & text, bool special) {
        const int n = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, special);
        if (n <= 0) { throw std::runtime_error("empty YuE2 prompt"); }
        std::vector<llama_token> out(n);
        if (llama_tokenize(vocab, text.data(), text.size(), out.data(), n, false, special) != n) {
            throw std::runtime_error("YuE2 tokenization failed");
        }
        return out;
    }

    void decode(llama_context * ctx, const llama_token * tokens, size_t count, llama_seq_id seq, llama_pos & past) {
        for (size_t i = 0; i < count;) {
            int n = std::min<size_t>(llama_n_batch(ctx), count - i);
            owned_batch batch(n, 0);
            for (int j = 0; j < n; ++j) {
                batch.b.token[j] = tokens[i + j];
                batch.set(j, past + j, seq, j + 1 == n);
            }
            batch.decode(ctx);
            past += n;
            i += n;
        }
    }

    void save(const float * cond, const float * uncond = nullptr) {
        if (!cond) { throw std::runtime_error("missing YuE2 backbone logits"); }
        logits.resize(llama_vocab_n_tokens(vocab));
        for (int t = in_codes ? tok_music_end : 0; t < (in_codes ? tok_codec0 + n_codec : tok_abc_end + 1); ++t) {
            logits[t] = uncond ? uncond[t] + cfg_scale * (cond[t] - uncond[t]) : cond[t];
        }
    }

    void start_codes() {
        const auto * cond = llama_get_logits_ith(lctx, -1);
        save(cond);
        if (cfg_scale == 1.0f) { return; }
        const auto abc = std::find(prefix.begin(), prefix.end(), tok_abc_start);
        if (mode_off) { neg.push_back(tok_music_start); }
        else { neg.insert(neg.end(), abc, prefix.end()); }
        if (pos + neg.size() + 2 >= llama_n_ctx(lctx)) { throw std::runtime_error("YuE2 guidance prefix exceeds context"); }
        decode(lctx, neg.data(), neg.size(), 1, upos);
        save(logits.data(), llama_get_logits_ith(lctx, -1));
    }

    void advance(llama_token token) {
        if (in_codes && cfg_scale != 1.0f) {
            owned_batch batch(2, 0);
            batch.b.token[0] = batch.b.token[1] = token;
            batch.set(0, pos++, 0, true);
            batch.set(1, upos++, 1, true);
            batch.decode(lctx);
            save(llama_get_logits_ith(lctx, 0), llama_get_logits_ith(lctx, 1));
        } else {
            decode(lctx, &token, 1, 0, pos);
            save(llama_get_logits_ith(lctx, -1));
        }
    }
    // token ids of the yue2_infer protocol (protocol.py)
    static constexpr llama_token tok_eod         = 151643;
    static constexpr llama_token tok_abc_start   = 151847;
    static constexpr llama_token tok_abc_end     = 151848;
    static constexpr llama_token tok_music_start = 151851;
    static constexpr llama_token tok_music_end   = 151852;
    static constexpr llama_token tok_codec0      = 151853;
    static constexpr int32_t     n_codec         = 32768;

    struct sampling {
        float   temp;
        float   top_p;
        int32_t top_k;
        float   penalty;
        int32_t penalty_window;
        int32_t min_tokens;
        int32_t max_tokens;
    };
    sampling abc_cfg  = { 0.7f, 0.9f,  30,  1.005f, 100, 32,  4096 };
    sampling code_cfg = { 1.0f, 0.95f, 100, 1.2f,   50,  200, 9000 };

    // distribution() of the reference: allowed range, no end token before min_tokens, windowed penalty, top-k, top-p
    llama_token sample(const float * logits) {
        const sampling & c = in_codes ? code_cfg : abc_cfg;
        const llama_token end = in_codes ? tok_music_end : tok_abc_end;
        const llama_token lo  = in_codes ? tok_codec0 : 0;
        const llama_token hi  = in_codes ? tok_codec0 + n_codec : tok_eod;

        std::unordered_map<llama_token, int> freq;
        const size_t n_win = std::min(history.size(), (size_t) c.penalty_window);
        for (size_t i = history.size() - n_win; i < history.size(); i++) {
            freq[history[i]]++;
        }

        std::vector<std::pair<float, llama_token>> cand;
        cand.reserve((size_t) (hi - lo) + 1);
        auto push = [&](llama_token t) {
            float l = logits[t];
            auto it = freq.find(t);
            if (it != freq.end()) {
                const float alpha = std::pow(c.penalty, (float) it->second);
                l = l < 0.0f ? l * alpha : l / alpha;
            }
            cand.emplace_back(l, t);
        };
        for (llama_token t = lo; t < hi; t++) {
            push(t);
        }
        if ((int32_t) history.size() >= c.min_tokens) {
            push(end);
        }

        if (c.temp <= 0.0f) {
            return std::max_element(cand.begin(), cand.end())->second;
        }
        const size_t k = std::min(cand.size(), (size_t) std::max(c.top_k, 1));
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), std::greater<std::pair<float, llama_token>>());
        cand.resize(k);

        std::vector<double> p(k);
        double sum = 0.0;
        for (size_t i = 0; i < k; i++) {
            p[i] = std::exp((double) ((cand[i].first - cand[0].first) / c.temp));
            sum += p[i];
        }
        // keep the smallest prefix whose mass reaches top_p, the first token always stays (3 for the codes of cot=off)
        const size_t n_keep = in_codes && mode_off ? 3 : 1;
        double before = 0.0;
        for (size_t i = 0; i < k; i++) {
            const double pi = p[i];
            if (i >= n_keep && before > c.top_p * sum) {
                p[i] = 0.0;
            }
            before += pi;
        }
        double kept = 0.0;
        for (double v : p) {
            kept += v;
        }
        double u = std::uniform_real_distribution<double>(0.0, kept)(rng);
        for (size_t i = 0; i < k; i++) {
            u -= p[i];
            if (u <= 0.0 && p[i] > 0.0) {
                return cand[i].second;
            }
        }
        return cand[0].second;
    }

    std::vector<float> flow(llama_context * source, int past, size_t frames) {
        const int rows = int(frames) + 2;
        if (past + rows > n_ctx_max) { throw std::runtime_error("YuE2 NAR chunk exceeds the training context"); }
        std::vector<uint8_t> state(llama_state_seq_get_size(source, 0));
        if (state.empty() || llama_state_seq_get_data(source, state.data(), state.size(), 0) != state.size()) {
            throw std::runtime_error("cannot snapshot YuE2 backbone KV");
        }
        auto params = llama_context_default_params();
        params.n_ctx = past + rows;
        params.n_batch = params.n_ubatch = rows;
        params.n_seq_max = 1;
        params.n_threads = params.n_threads_batch = threads;
        params.embeddings = true;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        params.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
        params.no_perf = true;
        llama_context_ptr nctx;
        for (auto fa : {LLAMA_FLASH_ATTN_TYPE_ENABLED, LLAMA_FLASH_ATTN_TYPE_DISABLED}) {
            if (flash != LLAMA_FLASH_ATTN_TYPE_AUTO && flash != fa) { continue; }
            params.flash_attn_type = fa;
            nctx.reset(llama_init_from_model(nar, params));
            if (nctx && llama_state_seq_set_data(nctx.get(), state.data(), state.size(), 0) == state.size() &&
                    llama_memory_seq_pos_max(llama_get_memory(nctx.get()), 0) == past - 1) { break; }
            nctx.reset();
        }
        if (!nctx) { throw std::runtime_error("cannot restore YuE2 backbone state in the NAR context; use F16 KV"); }
        std::vector<float> positions(size_t(rows) * width);
        for (int row = 0; row < rows; ++row) {
            for (int j = 0; j < width / 2; ++j) {
                double angle = row * std::exp((2.0 * j) * -std::log(10000.0) / width);
                positions[row * width + 2*j] = std::sin(angle);
                positions[row * width + 2*j+1] = std::cos(angle);
            }
        }
        owned_batch batch(rows, width);
        for (int i = 0; i < rows; ++i) { batch.set(i, past+i, 0, true); }
        std::vector<float> input(size_t(rows) * n_latent, 0);
        auto velocity = [&](const std::vector<float> & x, double t) {
            std::copy(x.begin(), x.end(), input.begin() + n_latent);
            auto transformed = project(clip, threads, "inp", input);
            const double logit = std::clamp(std::log(t / (1.0 - t)), -20.0, 20.0);
            const double time = 1.0 / (1.0 + std::exp(-logit));
            std::vector<float> freq(n_freq);
            for (int j = 0; j < n_freq / 2; ++j) {
                const double a = time * std::exp(-std::log(10000.0) * j / (n_freq / 2));
                freq[j] = std::cos(a);
                freq[n_freq/2+j] = std::sin(a);
            }
            const auto temb = project(clip, threads, "time.0", freq, true);
            if (transformed.size() != positions.size() || temb.size() != size_t(width)) {
                throw std::runtime_error("YuE2 projected latent width differs from its backbone");
            }
            for (size_t i = 0; i < transformed.size(); ++i) {
                batch.b.embd[i] = transformed[i] + temb[i % width] + positions[i];
            }
            batch.decode(nctx.get());
            const float * embedding = llama_get_embeddings(nctx.get());
            if (!embedding) { throw std::runtime_error("missing YuE2 NAR hidden rows"); }
            auto v = project(clip, threads, "out", {embedding, embedding + transformed.size()});
            if (v.size() != input.size() || !llama_memory_seq_rm(llama_get_memory(nctx.get()), 0, past, -1)) {
                throw std::runtime_error("failed to finish the YuE2 NAR pass");
            }
            return std::vector<float>(v.begin() + n_latent, v.end() - n_latent);
        };
        std::normal_distribution<float> normal(0, 1);
        std::vector<float> x(frames * n_latent), mid(x.size());
        for (auto & v : x) { v = normal(noise); }
        const double dt = 1.0 / flow_steps;
        for (int step = 0; step < flow_steps; ++step) {
            const double t = 1.0 - step * dt;
            const auto v1 = velocity(x, t);
            for (size_t i = 0; i < x.size(); ++i) { mid[i] = x[i] - v1[i] * float(dt / 2); }
            const auto v2 = velocity(mid, t - dt / 2);
            for (size_t i = 0; i < x.size(); ++i) { x[i] -= v2[i] * float(dt); }
        }
        return x;
    }

    std::vector<float> generate(const std::string & text, int max_tokens, float temp, float guidance) {
        if (llama_vocab_n_tokens(vocab) < tok_codec0 + n_codec || width % 2 ||
                llama_model_n_embd(nar) != width || flow_steps < 1) {
            throw std::runtime_error("invalid YuE2 model dimensions or flow step count");
        }
        prefix = tokenize(text, true);
        if (prefix.front() != tok_eod || prefix.size() + 4 >= llama_n_ctx_seq(lctx)) {
            throw std::runtime_error("invalid YuE2 prompt or insufficient context");
        }
        auto abc = std::find(prefix.begin(), prefix.end(), tok_abc_start);
        if (prefix.back() == tok_music_start && abc != prefix.end()) {
            in_codes = true;
            mode_off = prefix.end() - abc == 3;
        } else if (prefix.back() != tok_abc_start) {
            throw std::runtime_error("YuE2 template must end with <abc> or <|music_start|>");
        }
        code_cfg.temp = temp >= 0.0f ? temp : 1.0f;
        cfg_scale = guidance > 0 ? guidance : mode_off ? 1.01f : 1.0f;
        if (cfg_scale != 1) {
            const auto newline = text.find('\n');
            if (llama_n_seq_max(lctx) < 2 || text.rfind("<|endoftext|>", 0) != 0 || newline <= 13 ||
                    newline == std::string::npos) { throw std::runtime_error("invalid YuE2 guidance prompt or sequence count"); }
            neg = tokenize(text.substr(13, newline - 13), false);
            neg.insert(neg.begin(), tok_eod);
        }
        decode(lctx, prefix.data(), prefix.size(), 0, pos);
        if (in_codes) { start_codes(); }
        else { save(llama_get_logits_ith(lctx, -1)); }
        for (int i = 0; max_tokens < 0 || i < max_tokens; ++i) {
            const llama_token t = sample(logits.data());
            if (!in_codes && (t == tok_abc_end || int(history.size()) + 1 >= abc_cfg.max_tokens)) {
                const llama_token next[] = {tok_abc_end, tok_music_start};
                decode(lctx, next, 2, 0, pos);
                prefix.insert(prefix.end(), next, next + 2);
                in_codes = true;
                history.clear();
                start_codes();
                continue;
            }
            if (in_codes && (t == tok_music_end || int(codes.size()) + 1 >= code_cfg.max_tokens ||
                    uint32_t(pos + 2) >= llama_n_ctx_seq(lctx) || uint32_t(pos + upos + 2) >= llama_n_ctx(lctx))) { break; }
            if (in_codes) { codes.push_back(t); } else { prefix.push_back(t); }
            history.push_back(t);
            advance(t);
        }
        if (codes.empty()) { throw std::runtime_error("YuE2 stopped before producing a codec token"); }
        decode(lctx, &tok_music_end, 1, 0, pos);
        const auto chunk = size_t(std::max<int64_t>(1, (n_ctx_max - int64_t(prefix.size()) - 3) / 2));
        std::vector<float> latents;
        llama_context_ptr scratch;
        for (size_t a = 0; a < codes.size(); a += chunk) {
            const size_t count = std::min(chunk, codes.size() - a);
            auto * source = lctx;
            int past = pos;
            if (count != codes.size()) {
                if (!scratch) {
                    auto cp = llama_context_default_params();
                    cp.n_ctx = prefix.size() + count + 1;
                    cp.n_threads = cp.n_threads_batch = threads;
                    cp.flash_attn_type = flash;
                    scratch.reset(llama_init_from_model(const_cast<llama_model *>(backbone), cp));
                    if (!scratch) { throw std::runtime_error("failed to initialize YuE2 chunk context"); }
                    past = 0;
                    decode(scratch.get(), prefix.data(), prefix.size(), 0, past);
                }
                source = scratch.get();
                past = int(prefix.size());
                if (!llama_memory_seq_rm(llama_get_memory(source), 0, past, -1)) {
                    throw std::runtime_error("failed to reset YuE2 chunk tail");
                }
                decode(source, codes.data() + a, count, 0, past);
                decode(source, &tok_music_end, 1, 0, past);
            }
            const auto x = flow(source, past, count);
            latents.insert(latents.end(), x.begin(), x.end());
        }
        std::vector<float> pcm;
        constexpr size_t core = 128, halo = 16;
        for (size_t a = 0; a < codes.size(); a += core) {
            const size_t end = std::min(a + core, codes.size());
            const size_t left = a >= halo ? a - halo : 0, right = std::min(end + halo, codes.size());
            const auto tile = mtmd_music_vae_decode(clip, threads, 2,
                    {latents.begin() + left * n_latent, latents.begin() + right * n_latent});
            const size_t off = (a - left) * vae_ratio * 2;
            const size_t n = ((end - a) * vae_ratio - (end == codes.size() ? vae_trim : 0)) * 2;
            if (off + n > tile.size()) { throw std::runtime_error("unexpected YuE2 VAE tile length"); }
            for (size_t i = off; i < off + n; ++i) { pcm.push_back(std::clamp(tile[i], -1.0f, 1.0f)); }
        }
        return pcm;
    }
};
} // namespace

std::vector<float> mtmd_yue2_generate(const char * path, const llama_model * model, llama_context * ctx,
        llama_model_params placement, bool use_gpu, llama_flash_attn_type flash, const std::string & prompt,
        int max_tokens, float temperature, uint32_t seed, int flow_steps, float cfg_scale) {
    mtmd_llama_weights source(path);
    auto * weights = llama_model_ssd_weights(model);
    auto nar = nar_model(source, placement, weights);
    clip_context_params params{};
    params.ssd_services = llama_ssd_context_services(ctx);
    params.use_gpu = use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (params.use_gpu) {
        params.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(params.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(
            clip_init_music_generator(path, params, weights, "yue2_gen", llama_model_n_embd(model)), clip_free);
    yue2_job job(model, ctx, nar.get(), clip.get(), flow_steps, flash,
            seed == UINT32_MAX ? std::random_device{}() : seed);
    return job.generate(prompt, max_tokens, temperature, cfg_scale);
}
