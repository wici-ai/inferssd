// End-to-end synthetic loader, mel preprocessor, chunked attention mask, and decoder tests
// for MiniCPM-o 5.5 audio projector (audio/MiniCPM-o-5_5-audio-F16.gguf) in mtmd.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kSampleRate = 16000;
constexpr int kNMels      = 80;
constexpr int kNFftBins   = 201;
constexpr int kDModel     = 16;
constexpr int kHeads      = 2;
constexpr int kFfnDim     = 32;
constexpr int kLayers     = 2;
constexpr int kMaxPos     = 1500;
constexpr int kPoolStep   = 5;
constexpr int kProjDim    = 32;

constexpr int kTokAudioStart = 3;
constexpr int kTokAudioEnd   = 4;

void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

struct temp_dir_guard {
    fs::path path;
    ~temp_dir_guard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_tiny_mrope_text_gguf(const fs::path & path) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 4u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "failed to allocate tiny text gguf context");

    const std::string arch = "qwen2vl";
    gguf_set_val_str(model.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), (arch + ".context_length").c_str(), 1024);
    gguf_set_val_u32(model.get(), (arch + ".embedding_length").c_str(), kProjDim);
    gguf_set_val_u32(model.get(), (arch + ".block_count").c_str(), 1);
    gguf_set_val_u32(model.get(), (arch + ".feed_forward_length").c_str(), kProjDim);
    gguf_set_val_u32(model.get(), (arch + ".attention.head_count").c_str(), 1);
    gguf_set_val_f32(model.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    const uint32_t sections[4] = { 6, 5, 5, 0 };
    gguf_set_arr_data(model.get(), (arch + ".rope.dimension_sections").c_str(), GGUF_TYPE_UINT32, sections, 4);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = {
        "<unk>",
        "<s>",
        "</s>",
        "<|audio_start|>",
        "<|audio_end|>",
    };
    for (unsigned i = 0; i < 256; ++i) {
        char text[8];
        std::snprintf(text, sizeof(text), "<0x%02X>", i);
        words.emplace_back(text);
    }
    std::vector<const char *> tokens;
    tokens.reserve(words.size());
    for (const auto & w : words) {
        tokens.push_back(w.c_str());
    }
    std::vector<int32_t> types(words.size(), 6);
    types[0] = 2; // UNK
    for (int i = 1; i <= 4; ++i) {
        types[i] = 3; // CONTROL
    }
    const std::vector<float> scores(words.size(), 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const int n_vocab = static_cast<int>(words.size());
    auto fill_pattern = [&](const char * name, int rows, float scale, float phase) {
        auto * t = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kProjDim, rows)
                        : ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kProjDim);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = scale * std::sin(phase + 0.13f * static_cast<float>(i + 1));
        }
        gguf_add_tensor(model.get(), t);
    };
    auto fill_ones = [&](const char * name) {
        auto * t = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kProjDim);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        for (int i = 0; i < kProjDim; ++i) {
            data[i] = 1.0f;
        }
        gguf_add_tensor(model.get(), t);
    };

    fill_pattern("token_embd.weight", n_vocab, 0.15f, 0.1f);
    fill_ones("output_norm.weight");
    fill_pattern("output.weight", n_vocab, 0.12f, 0.7f);
    fill_ones("blk.0.attn_norm.weight");
    fill_pattern("blk.0.attn_q.weight", kProjDim, 0.08f, 1.1f);
    fill_pattern("blk.0.attn_k.weight", kProjDim, 0.08f, 2.3f);
    fill_pattern("blk.0.attn_v.weight", kProjDim, 0.20f, 3.1f);
    fill_pattern("blk.0.attn_output.weight", kProjDim, 0.20f, 4.2f);
    fill_ones("blk.0.ffn_norm.weight");
    fill_pattern("blk.0.ffn_gate.weight", kProjDim, 0.10f, 5.0f);
    fill_pattern("blk.0.ffn_down.weight", kProjDim, 0.10f, 6.0f);
    fill_pattern("blk.0.ffn_up.weight", kProjDim, 0.10f, 7.0f);

    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "failed to write tiny text gguf");
}

struct audio_gguf_spec {
    bool with_projector = true;
    int  pool_step      = kPoolStep;
    int  out_dim        = kProjDim;
    bool with_filters   = true;
};

void write_tiny_minicpmo_audio_gguf(const fs::path & path, const audio_gguf_spec & spec) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 16u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(weights && gguf, "failed to allocate tiny audio gguf context");

    gguf_set_val_str(gguf.get(), "general.architecture", "whisper");
    gguf_set_val_str(gguf.get(), "general.description", "audio encoder for MiniCPM-omni");
    gguf_set_val_u32(gguf.get(), "encoder_attention_heads", kHeads);
    gguf_set_val_u32(gguf.get(), "encoder_ffn_dim", kFfnDim);
    gguf_set_val_u32(gguf.get(), "encoder_layers", kLayers);
    gguf_set_val_u32(gguf.get(), "num_hidden_layers", kLayers);
    gguf_set_val_u32(gguf.get(), "d_model", kDModel);
    gguf_set_val_u32(gguf.get(), "audio_pool_step", static_cast<uint32_t>(spec.pool_step));
    gguf_set_val_u32(gguf.get(), "n_mel", kNMels);
    gguf_set_val_u32(gguf.get(), "n_fft", kNFftBins);

    if (spec.with_filters) {
        // Simple triangular mel-like bank [kNMels, kNFftBins]
        std::vector<float> filters(static_cast<size_t>(kNMels) * kNFftBins, 0.0f);
        for (int m = 0; m < kNMels; ++m) {
            const int center = 1 + (m * (kNFftBins - 3)) / (kNMels - 1);
            filters[static_cast<size_t>(m) * kNFftBins + center - 1] = 0.25f;
            filters[static_cast<size_t>(m) * kNFftBins + center]     = 0.50f;
            filters[static_cast<size_t>(m) * kNFftBins + center + 1] = 0.25f;
        }
        gguf_set_arr_data(gguf.get(), "filters", GGUF_TYPE_FLOAT32, filters.data(), filters.size());
    }

    auto fill = [&](ggml_tensor * t, const std::string & name, float scale, float phase) {
        ggml_set_name(t, name.c_str());
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = scale * std::sin(phase + 0.19f * static_cast<float>(i + 1));
        }
        gguf_add_tensor(gguf.get(), t);
    };
    auto fill_const = [&](ggml_tensor * t, const std::string & name, float val) {
        ggml_set_name(t, name.c_str());
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = val;
        }
        gguf_add_tensor(gguf.get(), t);
    };

    auto fill_f16 = [&](ggml_tensor * t, const std::string & name, float scale, float phase) {
        ggml_set_name(t, name.c_str());
        ggml_fp16_t * data = static_cast<ggml_fp16_t *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = ggml_fp32_to_fp16(scale * std::sin(phase + 0.19f * static_cast<float>(i + 1)));
        }
        gguf_add_tensor(gguf.get(), t);
    };

    fill_f16(ggml_new_tensor_3d(weights.get(), GGML_TYPE_F16, 3, kNMels, kDModel), "encoder.conv1.weight", 0.05f, 0.1f);
    fill_const(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 1, kDModel), "encoder.conv1.bias", 0.01f);
    fill_f16(ggml_new_tensor_3d(weights.get(), GGML_TYPE_F16, 3, kDModel, kDModel), "encoder.conv2.weight", 0.06f, 0.2f);
    fill_const(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 1, kDModel), "encoder.conv2.bias", 0.01f);
    fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kDModel, kMaxPos), "encoder.positional_embedding", 0.04f, 0.3f);
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), "encoder.ln_post.weight", 1.0f);
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), "encoder.ln_post.bias", 0.0f);

    for (int il = 0; il < kLayers; ++il) {
        const std::string p = "encoder.blocks." + std::to_string(il) + ".";
        const float ph = 0.4f * static_cast<float>(il + 1);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "attn_ln.weight", 1.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "attn_ln.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kDModel, kDModel), p + "attn.query.weight", 0.20f, ph + 0.1f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "attn.query.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kDModel, kDModel), p + "attn.key.weight", 0.20f, ph + 0.2f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kDModel, kDModel), p + "attn.value.weight", 0.20f, ph + 0.3f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "attn.value.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kDModel, kDModel), p + "attn.out.weight", 0.20f, ph + 0.4f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "attn.out.bias", 0.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "mlp_ln.weight", 1.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "mlp_ln.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kDModel, kFfnDim), p + "mlp.0.weight", 0.15f, ph + 0.5f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kFfnDim), p + "mlp.0.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kFfnDim, kDModel), p + "mlp.2.weight", 0.15f, ph + 0.6f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kDModel), p + "mlp.2.bias", 0.0f);
    }

    if (spec.with_projector) {
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kDModel, spec.out_dim), "audio_projector.linear1.weight", 0.35f, 1.1f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, spec.out_dim), "audio_projector.linear1.bias", 0.05f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, spec.out_dim, spec.out_dim), "audio_projector.linear2.weight", 0.35f, 1.2f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, spec.out_dim), "audio_projector.linear2.bias", 0.0f);
    }

    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "failed to write tiny audio gguf");
}

std::vector<float> make_sine_wave(size_t n_samples, float freq_hz, float amp = 0.5f) {
    std::vector<float> pcm(n_samples);
    constexpr float kTwoPi = 6.2831853071795864769f;
    for (size_t i = 0; i < n_samples; ++i) {
        pcm[i] = amp * std::sin(kTwoPi * freq_hz * static_cast<float>(i) / static_cast<float>(kSampleRate));
    }
    return pcm;
}

std::vector<float> encode_audio_all_chunks(
        mtmd_context * mctx,
        const std::vector<float> & pcm,
        size_t * out_n_audio_chunks = nullptr,
        std::vector<size_t> * out_chunk_tokens = nullptr) {
    mtmd::bitmap bmp(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
    require(bmp.ptr != nullptr, "mtmd_bitmap_init_from_audio failed");
    const mtmd_bitmap * bmp_ptr = bmp.ptr.get();

    mtmd_input_text inp = { "hi <__media__> end", false, true };
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    require(mtmd_tokenize(mctx, chunks.ptr.get(), &inp, &bmp_ptr, 1) == 0, "mtmd_tokenize failed");

    bool saw_aud_start = false;
    bool saw_aud_end   = false;
    size_t n_audio_chunks = 0;
    std::vector<float> embd_all;
    if (out_chunk_tokens) {
        out_chunk_tokens->clear();
    }

    for (size_t i = 0; i < chunks.size(); ++i) {
        const mtmd_input_chunk * ch = chunks[i];
        const auto type = mtmd_input_chunk_get_type(ch);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_tok = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(ch, &n_tok);
            for (size_t k = 0; k < n_tok; ++k) {
                if (toks[k] == kTokAudioStart) saw_aud_start = true;
                if (toks[k] == kTokAudioEnd)   saw_aud_end   = true;
            }
        } else if (type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            ++n_audio_chunks;
            require(mtmd_encode_chunk(mctx, ch) == 0, "mtmd_encode_chunk failed for audio");
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(ch);
            if (out_chunk_tokens) {
                out_chunk_tokens->push_back(n_tok);
            }
            const float * embd = mtmd_get_output_embd(mctx);
            require(embd != nullptr, "null audio output embeddings");
            embd_all.insert(embd_all.end(), embd, embd + n_tok * kProjDim);
        }
    }

    require(saw_aud_start && saw_aud_end, "expected <|audio_start|> and <|audio_end|> boundary tokens");
    require(n_audio_chunks > 0, "expected at least one audio chunk");
    for (float v : embd_all) {
        require(std::isfinite(v), "non-finite audio embedding value");
    }
    if (out_n_audio_chunks) {
        *out_n_audio_chunks = n_audio_chunks;
    }
    return embd_all;
}

} // namespace

int main() {
    llama_backend_init();

    temp_dir_guard tmp{ fs::temp_directory_path() / "inferssd-test-minicpmo5-audio-mtmd" };
    fs::remove_all(tmp.path);
    fs::create_directories(tmp.path);

    const fs::path text_path       = tmp.path / "text-mrope.gguf";
    const fs::path audio_ok_path   = tmp.path / "minicpmo5-audio-ok.gguf";
    const fs::path audio_nofilt    = tmp.path / "minicpmo5-audio-nofilters.gguf";
    const fs::path audio_noproj    = tmp.path / "plain-whisper-noproj.gguf";
    const fs::path audio_bad_pool  = tmp.path / "minicpmo5-audio-bad-pool.gguf";
    const fs::path audio_bad_dim   = tmp.path / "minicpmo5-audio-bad-dim.gguf";

    write_tiny_mrope_text_gguf(text_path);

    write_tiny_minicpmo_audio_gguf(audio_ok_path, audio_gguf_spec{});

    audio_gguf_spec nofilt_spec;
    nofilt_spec.with_filters = false;
    write_tiny_minicpmo_audio_gguf(audio_nofilt, nofilt_spec);

    audio_gguf_spec noproj_spec;
    noproj_spec.with_projector = false;
    write_tiny_minicpmo_audio_gguf(audio_noproj, noproj_spec);

    audio_gguf_spec bad_pool_spec;
    bad_pool_spec.pool_step = 0;
    write_tiny_minicpmo_audio_gguf(audio_bad_pool, bad_pool_spec);

    audio_gguf_spec bad_dim_spec;
    bad_dim_spec.out_dim = kProjDim + 8;
    write_tiny_minicpmo_audio_gguf(audio_bad_dim, bad_dim_spec);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers       = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(text_path.string().c_str(), mparams), llama_model_free);
    require(model != nullptr, "failed to load tiny M-RoPE text model");

    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu             = false;
    mp.print_timings       = false;
    mp.n_threads           = 1;
    mp.warmup              = true;

    // 1. Negative checks: non-projector whisper, zero pool step, and dim mismatch must fail cleanly.
    require(mtmd_init_from_file(audio_noproj.string().c_str(), model.get(), mp) == nullptr,
            "plain whisper without audio_projector must fail load");
    require(mtmd_init_from_file(audio_bad_pool.string().c_str(), model.get(), mp) == nullptr,
            "zero audio_pool_step must fail load");
    require(mtmd_init_from_file(audio_bad_dim.string().c_str(), model.get(), mp) == nullptr,
            "mismatched audio projector output dim must fail load");

    // 2. Positive load & capability checks.
    mtmd::context_ptr mctx(mtmd_init_from_file(audio_ok_path.string().c_str(), model.get(), mp));
    require(mctx != nullptr, "failed to load valid MiniCPM-o audio projector");
    require(mtmd_support_audio(mctx.get()), "expected mtmd_support_audio == true");
    require(!mtmd_support_vision(mctx.get()), "expected mtmd_support_vision == false");
    require(mtmd_get_audio_sample_rate(mctx.get()) == kSampleRate, "expected 16000 Hz audio sample rate");
    require(mtmd_decode_use_mrope(mctx.get()), "expected M-RoPE enabled for qwen2vl/qwen35moe text model");

    // 3. Fallback Slaney filterbank when GGUF omits filters also loads & encodes cleanly.
    {
        mtmd::context_ptr mctx_nofilt(mtmd_init_from_file(audio_nofilt.string().c_str(), model.get(), mp));
        require(mctx_nofilt != nullptr, "failed to load MiniCPM-o audio projector without GGUF filters");
        auto emb = encode_audio_all_chunks(mctx_nofilt.get(), make_sine_wave(kSampleRate, 440.0f));
        require(emb.size() == 10 * kProjDim, "expected 10 tokens for 1.0s audio (100 mel -> 50 conv -> 10 pooled)");
    }

    // 4. Duration coverage: too-short clips rejected, partial hops preserved, short tails omitted.
    {
        size_t n_chunks = 0;
        std::vector<size_t> toks;

        // Standalone clips too short to produce a complete pool (800 -> 5 frames -> 3 pos < 5;
        // 1280 -> 8 frames -> 4 pos < 5) must fail cleanly without inventing a token.
        for (size_t too_short : { size_t(800), size_t(1280) }) {
            auto pcm = make_sine_wave(too_short, 440.0f);
            mtmd::bitmap bmp(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
            require(bmp.ptr != nullptr, "mtmd_bitmap_init_from_audio failed");
            const mtmd_bitmap * bmp_ptr = bmp.ptr.get();
            mtmd_input_text inp = { "hi <__media__> end", false, true };
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            require(mtmd_tokenize(mctx.get(), chunks.ptr.get(), &inp, &bmp_ptr, 1) != 0,
                    "standalone clip too short to pool must be rejected");
        }

        // Minimum poolable clip: 1281 samples -> ceil(1281/160)=9 frames -> 5 pos -> 1 token.
        auto emb_min = encode_audio_all_chunks(mctx.get(), make_sine_wave(1281, 440.0f), &n_chunks, &toks);
        require(n_chunks == 1 && toks.size() == 1 && toks[0] == 1, "expected 1 token for 1281 samples");
        require(emb_min.size() == 1 * kProjDim, "unexpected min-length audio embedding size");

        // Partial hop (OpenBMB reference): 17360 samples -> ceil(17360/160)=109 frames -> 55 pos -> 11 tokens.
        auto emb_partial = encode_audio_all_chunks(mctx.get(), make_sine_wave(17360, 440.0f), &n_chunks, &toks);
        require(n_chunks == 1 && toks.size() == 1 && toks[0] == 11, "expected 11 tokens for 17360 samples");
        require(emb_partial.size() == 11 * kProjDim, "unexpected partial-hop audio embedding size");

        // 1.5s (24000 samples -> 150 frames -> 75 post-conv -> 15 tokens)
        auto emb_med = encode_audio_all_chunks(mctx.get(), make_sine_wave(24000, 440.0f), &n_chunks, &toks);
        require(n_chunks == 1 && toks.size() == 1 && toks[0] == 15, "expected 15 tokens for 1.5s audio");
        require(emb_med.size() == 15 * kProjDim, "unexpected 1.5s audio embedding size");

        // 1.01s (16160 samples -> 101 odd frames -> (101+1)/2 = 51 post-conv -> (51-5)/5+1 = 10 tokens)
        auto emb_odd = encode_audio_all_chunks(mctx.get(), make_sine_wave(16160, 440.0f), &n_chunks, &toks);
        require(n_chunks == 1 && toks.size() == 1 && toks[0] == 10, "expected 10 tokens for 1.01s odd-frame audio");
        require(emb_odd.size() == 10 * kProjDim, "unexpected odd-frame audio embedding size");

        // 30.05s (480800 samples -> chunk 0: 3000 frames -> 300 tokens; 800-sample tail omitted -> no 301st token)
        auto emb_tail = encode_audio_all_chunks(mctx.get(), make_sine_wave(480800, 440.0f), &n_chunks, &toks);
        require(n_chunks == 1 && toks.size() == 1 && toks[0] == 300,
                "expected 300 tokens with short 800-sample tail omitted");
        require(emb_tail.size() == 300 * kProjDim, "unexpected 480800-sample audio embedding size");

        // 31.5s (504000 samples -> chunk 0: 3000 frames -> 300 tokens, chunk 1: 150 frames -> 15 tokens)
        auto emb_long = encode_audio_all_chunks(mctx.get(), make_sine_wave(504000, 440.0f), &n_chunks, &toks);
        require(n_chunks == 2 && toks.size() == 2 && toks[0] == 300 && toks[1] == 15,
                "expected 300 + 15 tokens across 2 chunks for 31.5s audio");
        require(emb_long.size() == 315 * kProjDim, "unexpected 31.5s audio embedding size");
    }

    // 4b. Mel-value regression: terminal STFT frame (index 3000) must be excluded before max-8dB
    //     normalization. With silence plus a unit impulse at sample 479999 and Slaney mel filters,
    //     normalized silent bins must stay at -1.5 (not shifted to ~-1.392 by the discarded frame),
    //     while frame 2999 still captures the impulse.
    {
        struct mel_capture {
            bool               captured = false;
            int64_t            n_frames = 0;
            int64_t            n_mel    = 0;
            std::vector<float> values;
        };
        auto capture_cb = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
            auto * cap = static_cast<mel_capture *>(user_data);
            if (cap->captured) {
                return false;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s] != nullptr && std::strcmp(t->src[s]->name, "inp_raw") == 0) {
                    if (ask) {
                        return true;
                    }
                    const ggml_tensor * inp = t->src[s];
                    cap->n_frames = inp->ne[0];
                    cap->n_mel    = inp->ne[1];
                    cap->values.resize(static_cast<size_t>(ggml_nelements(inp)));
                    std::memcpy(cap->values.data(), inp->data, ggml_nbytes(inp));
                    cap->captured = true;
                    return true;
                }
            }
            return false;
        };

        mel_capture cap;
        mtmd_context_params mp_mel = mp;
        mp_mel.warmup              = false;
        mp_mel.cb_eval             = capture_cb;
        mp_mel.cb_eval_user_data   = &cap;

        mtmd::context_ptr mctx_mel(mtmd_init_from_file(audio_nofilt.string().c_str(), model.get(), mp_mel));
        require(mctx_mel != nullptr, "failed to load MiniCPM-o audio projector for mel regression");

        std::vector<float> pcm_impulse(30 * kSampleRate, 0.0f);
        pcm_impulse.back() = 1.0f; // sample 479999
        auto emb_imp = encode_audio_all_chunks(mctx_mel.get(), pcm_impulse);
        require(emb_imp.size() == 300 * kProjDim, "expected 300 tokens for 30s impulse clip");
        require(cap.captured && cap.n_frames == 3000 && cap.n_mel == kNMels,
                "failed to capture [3000, 80] inp_raw mel tensor");

        float max_silent_err = 0.0f;
        for (int m = 0; m < kNMels; ++m) {
            for (int t = 0; t < 2990; ++t) {
                const float v = cap.values[static_cast<size_t>(m) * 3000 + t];
                max_silent_err = std::max(max_silent_err, std::fabs(v - (-1.5f)));
            }
        }
        require(max_silent_err < 1e-5f,
                "terminal STFT frame leaked into dynamic max-8dB norm (max_silent_err=" +
                std::to_string(max_silent_err) + ")");

        float max_last_frame = -10.0f;
        for (int m = 0; m < kNMels; ++m) {
            max_last_frame = std::max(max_last_frame, cap.values[static_cast<size_t>(m) * 3000 + 2999]);
        }
        require(max_last_frame > -1.4f,
                "frame 2999 did not capture sample-479999 impulse (max=" + std::to_string(max_last_frame) + ")");
    }

    // 5. Verify 1-second (50-frame) causal chunk attention mask:
    //    Modifying audio strictly inside second 2 (preserving the global peak in second 1)
    //    must NOT alter tokens in chunk 0 (tokens 0..8), while chunk 1 (tokens 10..19) must change.
    {
        auto pcm_a = make_sine_wave(2 * kSampleRate, 440.0f, 0.5f);
        auto pcm_b = pcm_a;
        constexpr float kTwoPi = 6.2831853071795864769f;
        // Start perturbation 1000 samples past the 1.0s mark so STFT/conv kernels of chunk 0 never touch it.
        for (size_t i = kSampleRate + 1000; i < pcm_b.size(); ++i) {
            pcm_b[i] = 0.45f * std::sin(kTwoPi * 2200.0f * static_cast<float>(i) / static_cast<float>(kSampleRate));
        }
        auto emb_a = encode_audio_all_chunks(mctx.get(), pcm_a);
        auto emb_b = encode_audio_all_chunks(mctx.get(), pcm_b);
        require(emb_a.size() == 20 * kProjDim && emb_b.size() == 20 * kProjDim,
                "expected 20 tokens for 2.0s audio");

        float max_diff_chunk0 = 0.0f;
        for (size_t t = 0; t < 9; ++t) {
            for (int c = 0; c < kProjDim; ++c) {
                max_diff_chunk0 = std::max(max_diff_chunk0,
                    std::fabs(emb_a[t * kProjDim + c] - emb_b[t * kProjDim + c]));
            }
        }
        float max_diff_chunk1 = 0.0f;
        for (size_t t = 11; t < 20; ++t) {
            for (int c = 0; c < kProjDim; ++c) {
                max_diff_chunk1 = std::max(max_diff_chunk1,
                    std::fabs(emb_a[t * kProjDim + c] - emb_b[t * kProjDim + c]));
            }
        }
        require(max_diff_chunk0 < 1e-5f,
                "causal chunk mask leak into chunk 0 (max_diff=" + std::to_string(max_diff_chunk0) + ")");
        require(max_diff_chunk1 > 1e-3f,
                "chunk 1 did not reflect second-half audio change (max_diff=" + std::to_string(max_diff_chunk1) + ")");
    }

    // 6. End-to-end decoder evaluation on M-RoPE text model.
    {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx                = 512;
        cparams.n_batch              = 128;
        cparams.n_ubatch             = 128;
        cparams.n_threads            = 1;
        cparams.n_threads_batch      = 1;
        std::unique_ptr<llama_context, decltype(&llama_free)> lctx(llama_init_from_model(model.get(), cparams), llama_free);
        require(lctx != nullptr, "llama_init_from_model failed");

        auto pcm = make_sine_wave(24000, 440.0f);
        mtmd::bitmap bmp(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
        const mtmd_bitmap * bmp_ptr = bmp.ptr.get();
        mtmd_input_text inp = { "listen: <__media__> done", false, true };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        require(mtmd_tokenize(mctx.get(), chunks.ptr.get(), &inp, &bmp_ptr, 1) == 0, "mtmd_tokenize failed");

        llama_pos n_past = 0;
        require(mtmd_helper_eval_chunks(mctx.get(), lctx.get(), chunks.ptr.get(), 0, 0, 128, true, &n_past) == 0,
                "mtmd_helper_eval_chunks failed for audio");
        require(n_past > 15, "expected n_past to advance past audio tokens");

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const float * logits = llama_get_logits_ith(lctx.get(), -1);
        require(logits != nullptr, "null logits after audio eval");
        for (int i = 0; i < n_vocab; ++i) {
            require(std::isfinite(logits[i]), "non-finite logit after audio eval");
        }
    }

    llama_backend_free();
    std::printf("test-minicpmo5-audio-mtmd: OK\n");
    return 0;
}
