// End-to-end synthetic loader, tokenizer, canvas M-RoPE, and vision encoder tests
// for MiniCPM-o 5.5 (minicpmo5 / minicpmo5_5) and MiniCPM-V 4.6/4.7 mtmd projectors.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kPatchSize = 4;
constexpr int kImageSize = 32; // align = patch_size * 4 = 16; 32x32 -> 8x8 patches -> 2x2 tokens (16x) or 4x4 (4x)
constexpr int kEmbd      = 8;
constexpr int kHead      = 2;
constexpr int kFf        = 16;
constexpr int kProjDim   = 32;

// Token indices in the tiny synthetic vocabulary
constexpr int kTokImageStart   = 3;
constexpr int kTokImageEnd     = 4;
constexpr int kTokSliceStart   = 5;
constexpr int kTokSliceEnd     = 6;
constexpr int kTokImageIdStart = 7;
constexpr int kTokImageIdEnd   = 8;
constexpr int kTokNewline      = 9;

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

float sep_row_value(int row, int col) {
    return 0.25f * static_cast<float>(row + 1) + 0.01f * static_cast<float>(col);
}

void write_tiny_text_gguf(const fs::path & path, bool with_mrope, const std::string & section_order) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 4u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "failed to allocate tiny text gguf context");

    const std::string arch = with_mrope ? "qwen2vl" : "llama";
    gguf_set_val_str(model.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), (arch + ".context_length").c_str(), 256);
    gguf_set_val_u32(model.get(), (arch + ".embedding_length").c_str(), kProjDim);
    gguf_set_val_u32(model.get(), (arch + ".block_count").c_str(), 1);
    gguf_set_val_u32(model.get(), (arch + ".feed_forward_length").c_str(), kProjDim);
    gguf_set_val_u32(model.get(), (arch + ".attention.head_count").c_str(), 1);
    gguf_set_val_f32(model.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (with_mrope) {
        const uint32_t sections[4] = { 6, 5, 5, 0 };
        gguf_set_arr_data(model.get(), (arch + ".rope.dimension_sections").c_str(), GGUF_TYPE_UINT32, sections, 4);
    }
    if (!section_order.empty()) {
        gguf_set_val_str(model.get(), (arch + ".rope.section_order").c_str(), section_order.c_str());
    }
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = {
        "<unk>",
        "<s>",
        "</s>",
        "<image>",
        "</image>",
        "<slice>",
        "</slice>",
        "<image_id>",
        "</image_id>",
        "\n",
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
    for (int i = 1; i <= 8; ++i) {
        types[i] = 3; // CONTROL
    }
    types[kTokNewline] = 1; // NORMAL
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
        return t;
    };

    ggml_tensor * tok_embd = fill_pattern("token_embd.weight", n_vocab, 0.15f, 0.1f);
    // Stamp deterministic, easily verified separator rows for </image>, <slice>, </slice>, \n.
    const int sep_toks[4] = { kTokImageEnd, kTokSliceStart, kTokSliceEnd, kTokNewline };
    float * emb_data = static_cast<float *>(tok_embd->data);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < kProjDim; ++c) {
            emb_data[sep_toks[r] * kProjDim + c] = sep_row_value(r, c);
        }
    }

    auto fill_ones = [&](const char * name) {
        auto * t = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kProjDim);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        for (int i = 0; i < kProjDim; ++i) {
            data[i] = 1.0f;
        }
        gguf_add_tensor(model.get(), t);
    };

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

struct minicpm_mmproj_spec {
    std::string proj_type   = "minicpmo5";
    int n_layer             = 3;
    int insert_layer_id     = 1;
    int scale_factor        = 4;
    bool with_tok_embd_sep  = false;
    bool swapped_vit_ffn    = true;
    int pos_grid_side       = 8; // 8x8 = 64 positions
};

void write_tiny_minicpm_mmproj_gguf(const fs::path & path, const minicpm_mmproj_spec & spec) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 16u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(weights && gguf, "failed to allocate tiny minicpm mmproj context");

    gguf_set_val_str(gguf.get(), "general.architecture", "clip");
    gguf_set_val_str(gguf.get(), "general.name", "tiny-minicpmo5-mmproj");
    gguf_set_val_bool(gguf.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str(gguf.get(), "clip.projector_type", spec.proj_type.c_str());
    gguf_set_val_i32(gguf.get(), "clip.minicpmv_version", 100046);
    gguf_set_val_bool(gguf.get(), "clip.use_gelu", true);
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", kEmbd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", kFf);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", spec.n_layer);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", 0);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", kHead);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", kImageSize);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", kPatchSize);
    gguf_set_val_u32(gguf.get(), "clip.vision.projector.scale_factor", spec.scale_factor);
    const int32_t wa_idx[1] = { spec.insert_layer_id };
    gguf_set_arr_data(gguf.get(), "clip.vision.wa_layer_indexes", GGUF_TYPE_INT32, wa_idx, 1);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);

    auto fill = [&](ggml_tensor * t, const std::string & name, float scale, float phase) {
        ggml_set_name(t, name.c_str());
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = scale * std::sin(phase + 0.17f * static_cast<float>(i + 1));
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

    fill(ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, kPatchSize, kPatchSize, 3, kEmbd), "v.patch_embd.weight", 0.05f, 0.2f);
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.patch_embd.bias", 0.01f);
    fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, spec.pos_grid_side * spec.pos_grid_side),
         "v.position_embd.weight", 0.03f, 0.5f);

    for (int il = 0; il < spec.n_layer; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        const float ph = 0.3f * static_cast<float>(il + 1);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln1.weight", 1.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln1.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_q.weight", 0.08f, ph + 0.1f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_q.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_k.weight", 0.08f, ph + 0.2f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_k.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_v.weight", 0.08f, ph + 0.3f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_v.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_out.weight", 0.08f, ph + 0.4f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_out.bias", 0.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln2.weight", 1.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln2.bias", 0.0f);
        if (spec.swapped_vit_ffn) {
            // Match OpenBMB's MiniCPM-o-5_5-vision-F16.gguf swapped ffn_up/ffn_down naming.
            fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kFf), p + "ffn_down.weight", 0.06f, ph + 0.5f);
            fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kFf), p + "ffn_down.bias", 0.0f);
            fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kFf, kEmbd), p + "ffn_up.weight", 0.06f, ph + 0.6f);
            fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ffn_up.bias", 0.0f);
        } else {
            fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kFf), p + "ffn_up.weight", 0.06f, ph + 0.5f);
            fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kFf), p + "ffn_up.bias", 0.0f);
            fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kFf, kEmbd), p + "ffn_down.weight", 0.06f, ph + 0.6f);
            fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ffn_down.bias", 0.0f);
        }
    }

    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.post_ln.weight", 1.0f);
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.post_ln.bias", 0.0f);

    if (spec.scale_factor == 4) {
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.vit_merger.ln1.weight", 1.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.vit_merger.ln1.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), "v.vit_merger.attn_q.weight", 0.07f, 1.1f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.vit_merger.attn_q.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), "v.vit_merger.attn_k.weight", 0.07f, 1.2f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.vit_merger.attn_k.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), "v.vit_merger.attn_v.weight", 0.07f, 1.3f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.vit_merger.attn_v.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), "v.vit_merger.attn_out.weight", 0.07f, 1.4f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.vit_merger.attn_out.bias", 0.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * kEmbd), "v.vit_merger.ds_ln.weight", 1.0f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * kEmbd), "v.vit_merger.ds_ln.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 4 * kEmbd, 4 * kFf), "v.vit_merger.ds_ffn_up.weight", 0.05f, 1.5f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * kFf), "v.vit_merger.ds_ffn_up.bias", 0.0f);
        fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 4 * kFf, kEmbd), "v.vit_merger.ds_ffn_down.weight", 0.05f, 1.6f);
        fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.vit_merger.ds_ffn_down.bias", 0.0f);
    }

    // Final DownsampleMLP merger (4 * kEmbd -> 4 * kEmbd -> kProjDim)
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * kEmbd), "mm.input_norm.weight", 1.0f);
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * kEmbd), "mm.input_norm.bias", 0.0f);
    fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 4 * kEmbd, 4 * kEmbd), "mm.up.weight", 0.5f, 2.1f);
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 4 * kEmbd), "mm.up.bias", 0.0f);
    fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 4 * kEmbd, kProjDim), "mm.down.weight", 0.5f, 2.2f);
    fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kProjDim), "mm.down.bias", 0.0f);

    if (spec.with_tok_embd_sep) {
        ggml_tensor * sep = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kProjDim, 4);
        ggml_set_name(sep, "v.tok_embd_sep");
        float * data = static_cast<float *>(sep->data);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < kProjDim; ++c) {
                data[r * kProjDim + c] = sep_row_value(r, c);
            }
        }
        gguf_add_tensor(gguf.get(), sep);
    }

    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "failed to write tiny minicpm mmproj gguf");
}

std::vector<unsigned char> make_rgb_image(int w, int h) {
    std::vector<unsigned char> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            rgb[idx + 0] = static_cast<unsigned char>((x * 13 + y * 5 + 17) & 0xFF);
            rgb[idx + 1] = static_cast<unsigned char>((x * 7 + y * 19 + 41) & 0xFF);
            rgb[idx + 2] = static_cast<unsigned char>((x * 3 + y * 11 + 83) & 0xFF);
        }
    }
    return rgb;
}

mtmd_context_params cpu_mtmd_params() {
    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu             = false;
    params.print_timings       = false;
    params.n_threads           = 1;
    params.warmup              = true;
    return params;
}

std::vector<float> encode_single_image(mtmd_context * mctx, int w, int h, const mtmd_image_tokens ** out_toks = nullptr,
                                       mtmd::input_chunks * keep_chunks = nullptr) {
    auto rgb = make_rgb_image(w, h);
    mtmd::bitmap bmp(mtmd_bitmap_init(w, h, rgb.data()));
    require(bmp.ptr != nullptr, "mtmd_bitmap_init failed");
    const mtmd_bitmap * bmp_ptr = bmp.ptr.get();

    mtmd_input_text inp = { "hi <__media__> end", false, true };
    mtmd::input_chunks local_chunks(mtmd_input_chunks_init());
    mtmd::input_chunks & chunks = keep_chunks ? *keep_chunks : local_chunks;
    const int32_t tok_rc = mtmd_tokenize(mctx, chunks.ptr.get(), &inp, &bmp_ptr, 1);
    require(tok_rc == 0, "mtmd_tokenize failed with rc=" + std::to_string(tok_rc));

    const mtmd_input_chunk * img_chunk = nullptr;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            require(img_chunk == nullptr, "expected single canvas image chunk");
            img_chunk = chunks[i];
        }
    }
    require(img_chunk != nullptr, "no image chunk produced");
    const mtmd_image_tokens * img_toks = mtmd_input_chunk_get_tokens_image(img_chunk);
    require(img_toks != nullptr, "null image tokens");
    if (out_toks) {
        *out_toks = img_toks;
    }

    const int32_t enc_rc = mtmd_encode_chunk(mctx, img_chunk);
    require(enc_rc == 0, "mtmd_encode_chunk failed with rc=" + std::to_string(enc_rc));

    const size_t n_tok = mtmd_image_tokens_get_n_tokens(img_toks);
    const float * embd = mtmd_get_output_embd(mctx);
    std::vector<float> out(embd, embd + n_tok * kProjDim);
    for (float v : out) {
        require(std::isfinite(v), "non-finite embedding value");
    }
    return out;
}

std::vector<float> eval_prompt_logits(
        llama_model * model,
        mtmd_context * mctx,
        int w,
        int h,
        bool force_tyxz = false) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx                = 256;
    cparams.n_batch              = 128;
    cparams.n_ubatch             = 128;
    cparams.n_threads            = 1;
    cparams.n_threads_batch      = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> lctx(llama_init_from_model(model, cparams), llama_free);
    require(lctx != nullptr, "llama_init_from_model failed");

    auto rgb = make_rgb_image(w, h);
    mtmd::bitmap bmp(mtmd_bitmap_init(w, h, rgb.data()));
    const mtmd_bitmap * bmp_ptr = bmp.ptr.get();
    mtmd_input_text inp = { "hi <__media__> end", false, true };
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    require(mtmd_tokenize(mctx, chunks.ptr.get(), &inp, &bmp_ptr, 1) == 0, "mtmd_tokenize failed");

    llama_pos n_past = 0;
    if (force_tyxz) {
        // Manually decode with TYXZ to verify ZYXT actually changes full-attention M-RoPE logits.
        const size_t n_chunks = chunks.size();
        for (size_t i = 0; i < n_chunks; ++i) {
            const mtmd_input_chunk * ch = chunks[i];
            const bool last = (i + 1 == n_chunks);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                require(mtmd_helper_eval_chunk_single(mctx, lctx.get(), ch, n_past, 0, 128, last, &n_past) == 0,
                        "text eval failed");
            } else {
                require(mtmd_encode_chunk(mctx, ch) == 0, "encode failed");
                const mtmd_image_tokens * img = mtmd_input_chunk_get_tokens_image(ch);
                const int32_t n_tok = static_cast<int32_t>(mtmd_image_tokens_get_n_tokens(img));
                std::vector<mtmd_decoder_pos> rel(n_tok);
                mtmd_helper_image_get_decoder_pos(img, n_past, rel.data());
                std::vector<llama_pos> pos(static_cast<size_t>(n_tok) * 4);
                std::vector<int32_t> n_seq_id(n_tok, 1);
                llama_seq_id seq0 = 0;
                std::vector<llama_seq_id *> seq_ids(n_tok, &seq0);
                std::vector<int8_t> logits(n_tok, 0);
                for (int32_t k = 0; k < n_tok; ++k) {
                    pos[k]               = rel[k].t;
                    pos[k + n_tok]       = rel[k].y;
                    pos[k + 2 * n_tok]   = rel[k].x;
                    pos[k + 3 * n_tok]   = rel[k].z;
                }
                llama_batch batch = { n_tok, nullptr, mtmd_get_output_embd(mctx), pos.data(),
                                      n_seq_id.data(), seq_ids.data(), logits.data() };
                llama_set_rope_section_order(lctx.get(), LLAMA_ROPE_SECTION_ORDER_TYXZ);
                require(llama_decode(lctx.get(), batch) == 0, "manual TYXZ decode failed");
                n_past += mtmd_image_tokens_get_n_pos(img);
            }
        }
    } else {
        const auto initial_order = llama_get_rope_section_order(lctx.get());
        require(mtmd_helper_eval_chunks(mctx, lctx.get(), chunks.ptr.get(), 0, 0, 128, true, &n_past) == 0,
                "mtmd_helper_eval_chunks failed");
        require(llama_get_rope_section_order(lctx.get()) == initial_order,
                "canvas decode did not restore the context's RoPE section order");
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits = llama_get_logits_ith(lctx.get(), -1);
    require(logits != nullptr, "null output logits");
    return std::vector<float>(logits, logits + n_vocab);
}

void verify_canvas_positions_overview_only(const mtmd_image_tokens * img_toks) {
    // 32x32 image with patch_size=4, scale_factor=4 -> 2x2 overview, no crops, 1 separator (</image>).
    // Total = 5 tokens. With pos_0 = 6 (origin = 5):
    //   (5,5,5), (5,5,6), (5,6,5), (5,6,6), </image>=(5,7,7), text starts at 6 + 2 = 8.
    require(mtmd_image_tokens_get_n_tokens(img_toks) == 5, "expected 5 overview-only canvas tokens");
    const llama_pos pos_0 = 6;
    const std::vector<std::array<uint32_t, 3>> want = {
        { 5, 5, 5 }, { 5, 5, 6 },
        { 5, 6, 5 }, { 5, 6, 6 },
        { 5, 7, 7 }, // </image>
    };
    mtmd_decoder_pos prev{};
    for (size_t i = 0; i < want.size(); ++i) {
        const mtmd_decoder_pos got = mtmd_image_tokens_get_decoder_pos(img_toks, pos_0, i);
        require(got.z == want[i][0] && got.y == want[i][1] && got.x == want[i][2],
                "overview-only canvas coord mismatch at token " + std::to_string(i));
        if (i > 0) {
            require(std::tie(prev.t, prev.y, prev.x) < std::tie(got.t, got.y, got.x),
                    "overview-only canvas KV order violation at token " + std::to_string(i));
        }
        prev = got;
    }
    require(mtmd_image_tokens_get_n_pos(img_toks) == 2, "expected n_pos == 2 for 2x2 overview");
}

void verify_canvas_positions_tiled_2x2(const mtmd_image_tokens * img_toks) {
    // 64x64 image with image_size=32, patch_size=4, scale_factor=4:
    //   overview 2x2 (4 tok) + </image><slice> (2)
    //   S00 2x2 (4) + </slice><slice> (2)
    //   S01 2x2 (4) + </slice>\n<slice> (3)
    //   S10 2x2 (4) + </slice><slice> (2)
    //   S11 2x2 (4) + </slice> (1)
    // Total = 30 tokens, canvas = 4x4, pos_0 = 6 (origin = 5), text starts at 6 + max(4, last_t).
    require(mtmd_image_tokens_get_n_tokens(img_toks) == 30, "expected 30 tiled 2x2 canvas tokens");
    const llama_pos pos_0 = 6;
    const std::vector<std::array<uint32_t, 3>> want = {
        { 5, 5, 5 }, { 5, 5, 8 }, { 5, 8, 5 }, { 5, 8, 8 }, // overview stretched to 4x4
        { 5, 9, 9 }, { 5, 5, 5 },                           // </image>, <slice>
        { 5, 5, 5 }, { 5, 5, 6 }, { 5, 6, 5 }, { 5, 6, 6 }, // S00
        { 5, 6, 6 }, { 5, 5, 7 },                           // </slice>, <slice>
        { 5, 5, 7 }, { 5, 5, 8 }, { 5, 6, 7 }, { 5, 6, 8 }, // S01
        { 5, 6, 8 }, { 5, 6, 9 }, { 5, 7, 5 },              // </slice>, \n, <slice>
        { 5, 7, 5 }, { 5, 7, 6 }, { 5, 8, 5 }, { 5, 8, 6 }, // S10
        { 5, 8, 6 }, { 5, 7, 7 },                           // </slice>, <slice>
        { 5, 7, 7 }, { 5, 7, 8 }, { 5, 8, 7 }, { 5, 8, 8 }, // S11
        { 5, 8, 8 },                                        // </slice>
    };
    mtmd_decoder_pos prev{};
    for (size_t i = 0; i < want.size(); ++i) {
        const mtmd_decoder_pos got = mtmd_image_tokens_get_decoder_pos(img_toks, pos_0, i);
        require(got.z == want[i][0] && got.y == want[i][1] && got.x == want[i][2],
                "tiled 2x2 canvas coord mismatch at token " + std::to_string(i));
        if (i > 0) {
            require(std::tie(prev.t, prev.y, prev.x) < std::tie(got.t, got.y, got.x),
                    "tiled 2x2 canvas KV order violation at token " + std::to_string(i));
        }
        prev = got;
    }
    const llama_pos n_pos = mtmd_image_tokens_get_n_pos(img_toks);
    require(n_pos >= 4 && pos_0 + n_pos > static_cast<llama_pos>(prev.t),
            "tiled 2x2 n_pos must advance past both canvas span and last KV t");
}

} // namespace

int main() {
    llama_backend_init();

    temp_dir_guard tmp{ fs::temp_directory_path() / "inferssd-test-minicpmo5-mtmd" };
    fs::remove_all(tmp.path);
    fs::create_directories(tmp.path);

    const fs::path text_tyxz_path     = tmp.path / "text-mrope-tyxz.gguf";
    const fs::path text_zyxt_path     = tmp.path / "text-mrope-zyxt.gguf";
    const fs::path text_bad_ord_path  = tmp.path / "text-bad-order.gguf";
    const fs::path text_nomrope_path  = tmp.path / "text-nomrope.gguf";
    const fs::path mmproj_o5_path     = tmp.path / "minicpmo5-16x.gguf";
    const fs::path mmproj_o55_path    = tmp.path / "minicpmo5_5-16x.gguf";
    const fs::path mmproj_o55_4x_path = tmp.path / "minicpmo5_5-4x.gguf";
    const fs::path mmproj_v46_path    = tmp.path / "minicpmv4_6-16x.gguf";
    const fs::path mmproj_v47_path    = tmp.path / "minicpmv4_7-16x.gguf";
    const fs::path mmproj_nosep_path  = tmp.path / "minicpmo5_5-missing-sep.gguf";
    const fs::path mmproj_bad_sf_path = tmp.path / "minicpmo5-bad-sf.gguf";
    const fs::path mmproj_bad_wa_path = tmp.path / "minicpmo5-bad-wa.gguf";

    write_tiny_text_gguf(text_tyxz_path, true, "");
    write_tiny_text_gguf(text_zyxt_path, true, "zyxt");
    write_tiny_text_gguf(text_bad_ord_path, true, "invalid_order");
    write_tiny_text_gguf(text_nomrope_path, false, "");

    minicpm_mmproj_spec o5_spec;
    o5_spec.proj_type         = "minicpmo5";
    o5_spec.with_tok_embd_sep = false;
    write_tiny_minicpm_mmproj_gguf(mmproj_o5_path, o5_spec);

    minicpm_mmproj_spec o55_spec = o5_spec;
    o55_spec.proj_type           = "minicpmo5_5";
    o55_spec.with_tok_embd_sep   = true;
    write_tiny_minicpm_mmproj_gguf(mmproj_o55_path, o55_spec);

    minicpm_mmproj_spec o55_4x_spec = o55_spec;
    o55_4x_spec.scale_factor        = 2;
    write_tiny_minicpm_mmproj_gguf(mmproj_o55_4x_path, o55_4x_spec);

    minicpm_mmproj_spec v46_spec = o5_spec;
    v46_spec.proj_type           = "minicpmv4_6";
    v46_spec.with_tok_embd_sep   = false;
    write_tiny_minicpm_mmproj_gguf(mmproj_v46_path, v46_spec);

    minicpm_mmproj_spec v47_spec = o55_spec;
    v47_spec.proj_type           = "minicpmv4_7";
    write_tiny_minicpm_mmproj_gguf(mmproj_v47_path, v47_spec);

    minicpm_mmproj_spec nosep_spec = o55_spec;
    nosep_spec.with_tok_embd_sep   = false;
    write_tiny_minicpm_mmproj_gguf(mmproj_nosep_path, nosep_spec);

    minicpm_mmproj_spec bad_sf_spec = o5_spec;
    bad_sf_spec.scale_factor        = 3;
    write_tiny_minicpm_mmproj_gguf(mmproj_bad_sf_path, bad_sf_spec);

    minicpm_mmproj_spec bad_wa_spec = o5_spec;
    bad_wa_spec.insert_layer_id     = 99;
    write_tiny_minicpm_mmproj_gguf(mmproj_bad_wa_path, bad_wa_spec);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers       = 0;

    // 1. Invalid rope.section_order in GGUF must fail model load cleanly.
    require(llama_model_load_from_file(text_bad_ord_path.string().c_str(), mparams) == nullptr,
            "unknown rope.section_order should fail model load");

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_tyxz(
        llama_model_load_from_file(text_tyxz_path.string().c_str(), mparams), llama_model_free);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_zyxt(
        llama_model_load_from_file(text_zyxt_path.string().c_str(), mparams), llama_model_free);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_nomrope(
        llama_model_load_from_file(text_nomrope_path.string().c_str(), mparams), llama_model_free);
    require(model_tyxz && model_zyxt && model_nomrope, "failed to load tiny text models");

    // 2. Verify llama_model_get_token_embd_row reads exact separator rows and rejects invalid args.
    std::vector<float> row(kProjDim, 0.0f);
    require(llama_model_get_token_embd_row(model_tyxz.get(), kTokImageEnd, row.data(), row.size()),
            "llama_model_get_token_embd_row failed for </image>");
    for (int c = 0; c < kProjDim; ++c) {
        require(std::fabs(row[c] - sep_row_value(0, c)) < 1e-6f, "separator row value mismatch");
    }
    require(!llama_model_get_token_embd_row(model_tyxz.get(), -1, row.data(), row.size()),
            "negative token id should be rejected");
    require(!llama_model_get_token_embd_row(model_tyxz.get(), kTokImageEnd, row.data(), kProjDim - 1),
            "mismatched n_embd should be rejected");

    // 3. Negative projector validation checks.
    const mtmd_context_params mp = cpu_mtmd_params();
    require(mtmd_init_from_file(mmproj_o5_path.string().c_str(), model_nomrope.get(), mp) == nullptr,
            "canvas minicpmo5 projector must reject non-M-RoPE text model");
    require(mtmd_init_from_file(mmproj_nosep_path.string().c_str(), model_tyxz.get(), mp) == nullptr,
            "minicpmo5_5 without v.tok_embd_sep must fail load");
    require(mtmd_init_from_file(mmproj_bad_sf_path.string().c_str(), model_tyxz.get(), mp) == nullptr,
            "invalid scale_factor must fail load");
    require(mtmd_init_from_file(mmproj_bad_wa_path.string().c_str(), model_tyxz.get(), mp) == nullptr,
            "out-of-range insert_layer_id must fail load");

    // 4. OpenBMB minicpmo5 (no v.tok_embd_sep) vs upstream minicpmo5_5 (embedded v.tok_embd_sep):
    //    both must produce bitwise-identical embeddings and exact canvas M-RoPE positions.
    mtmd::context_ptr mctx_o5(mtmd_init_from_file(mmproj_o5_path.string().c_str(), model_tyxz.get(), mp));
    mtmd::context_ptr mctx_o55(mtmd_init_from_file(mmproj_o55_path.string().c_str(), model_zyxt.get(), mp));
    require(mctx_o5 && mctx_o55, "failed to load minicpmo5 / minicpmo5_5 projectors");
    require(mtmd_decode_rope_section_order(mctx_o5.get(), nullptr) == LLAMA_ROPE_SECTION_ORDER_ZYXT,
            "minicpmo5 must request ZYXT section order");

    {
        mtmd::input_chunks chunks_o5(mtmd_input_chunks_init());
        mtmd::input_chunks chunks_o55(mtmd_input_chunks_init());
        const mtmd_image_tokens * toks_o5  = nullptr;
        const mtmd_image_tokens * toks_o55 = nullptr;
        auto emb_o5  = encode_single_image(mctx_o5.get(), 32, 32, &toks_o5, &chunks_o5);
        auto emb_o55 = encode_single_image(mctx_o55.get(), 32, 32, &toks_o55, &chunks_o55);
        verify_canvas_positions_overview_only(toks_o5);
        verify_canvas_positions_overview_only(toks_o55);
        require(emb_o5 == emb_o55, "minicpmo5 and minicpmo5_5 overview-only embeddings diverged");
        // Verify trailing </image> separator row matches text_model's token_embd row 0.
        for (int c = 0; c < kProjDim; ++c) {
            require(std::fabs(emb_o5[4 * kProjDim + c] - sep_row_value(0, c)) < 1e-6f,
                    "overview </image> separator embedding mismatch");
        }
    }

    {
        mtmd::input_chunks chunks_o5(mtmd_input_chunks_init());
        mtmd::input_chunks chunks_o55(mtmd_input_chunks_init());
        const mtmd_image_tokens * toks_o5  = nullptr;
        const mtmd_image_tokens * toks_o55 = nullptr;
        auto emb_o5  = encode_single_image(mctx_o5.get(), 64, 64, &toks_o5, &chunks_o5);
        auto emb_o55 = encode_single_image(mctx_o55.get(), 64, 64, &toks_o55, &chunks_o55);
        verify_canvas_positions_tiled_2x2(toks_o5);
        verify_canvas_positions_tiled_2x2(toks_o55);
        require(emb_o5 == emb_o55, "minicpmo5 and minicpmo5_5 tiled embeddings diverged");

        mtmd::context_ptr mctx_v47(mtmd_init_from_file(mmproj_v47_path.string().c_str(), model_zyxt.get(), mp));
        require(mctx_v47 != nullptr, "failed to load minicpmv4_7 projector");
        require(encode_single_image(mctx_v47.get(), 64, 64) == emb_o55,
                "minicpmv4_7 and minicpmo5_5 tiled embeddings diverged");
    }

    // 5. End-to-end decoder verification:
    //    model without rope.section_order + minicpmo5 must match model with rope.section_order="zyxt" + minicpmo5_5
    //    bitwise, and must differ from TYXZ (proving ZYXT permutation took effect in llm_graph_input_pos).
    {
        auto logits_o5   = eval_prompt_logits(model_tyxz.get(), mctx_o5.get(), 64, 64, false);
        auto logits_o55  = eval_prompt_logits(model_zyxt.get(), mctx_o55.get(), 64, 64, false);
        auto logits_tyxz = eval_prompt_logits(model_tyxz.get(), mctx_o5.get(), 64, 64, true);
        require(logits_o5 == logits_o55,
                "canvas decode logits with automatic ZYXT override must match explicit rope.section_order=zyxt bitwise");
        float max_diff_tyxz = 0.0f;
        for (size_t i = 0; i < logits_o5.size(); ++i) {
            max_diff_tyxz = std::max(max_diff_tyxz, std::fabs(logits_o5[i] - logits_tyxz[i]));
        }
        require(max_diff_tyxz > 1e-4f,
                "ZYXT canvas permutation did not affect logits (max_diff=" + std::to_string(max_diff_tyxz) + ")");
    }

    // 6. Thin-strip images must resize within uhd_max_pixels and encode cleanly without realloc failure.
    {
        auto emb_wide = encode_single_image(mctx_o5.get(), 1200, 16);
        auto emb_tall = encode_single_image(mctx_o5.get(), 16, 1200);
        require(!emb_wide.empty() && !emb_tall.empty(), "thin-strip images produced empty embeddings");
    }

    // 7. 4x mode (scale_factor = 2, no vit_merger): 32x32 -> 4x4 = 16 visual tokens + 1 separator = 17 tokens.
    {
        mtmd::context_ptr mctx_4x(mtmd_init_from_file(mmproj_o55_4x_path.string().c_str(), model_zyxt.get(), mp));
        require(mctx_4x != nullptr, "failed to load 4x minicpmo5_5 projector");
        mtmd::input_chunks chunks_4x(mtmd_input_chunks_init());
        const mtmd_image_tokens * toks_4x = nullptr;
        auto emb_4x = encode_single_image(mctx_4x.get(), 32, 32, &toks_4x, &chunks_4x);
        require(mtmd_image_tokens_get_n_tokens(toks_4x) == 17, "expected 17 tokens for 4x 32x32 image");
        require(emb_4x.size() == 17 * kProjDim, "unexpected 4x embedding length");
    }

    // 8. MiniCPM-V 4.6 (non-canvas, separate tile chunks with <image_id> / <image> / </image> / <slice> / </slice>).
    {
        mtmd::context_ptr mctx_v46(mtmd_init_from_file(mmproj_v46_path.string().c_str(), model_nomrope.get(), mp));
        require(mctx_v46 != nullptr, "failed to load minicpmv4_6 projector");
        auto rgb = make_rgb_image(64, 64);
        mtmd::bitmap bmp(mtmd_bitmap_init(64, 64, rgb.data()));
        const mtmd_bitmap * bmp_ptr = bmp.ptr.get();
        mtmd_input_text inp = { "<__media__> end", false, true };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        require(mtmd_tokenize(mctx_v46.get(), chunks.ptr.get(), &inp, &bmp_ptr, 1) == 0,
                "minicpmv4_6 tokenize failed");
        require(chunks.size() > 1, "missing minicpmv4_6 prompt chunks");
        size_t n_prefix = 0;
        const llama_token * prefix = mtmd_input_chunk_get_tokens_text(chunks[0], &n_prefix);
        require(prefix && n_prefix >= 4 && prefix[0] == kTokImageIdStart &&
                prefix[n_prefix - 2] == kTokImageIdEnd && prefix[n_prefix - 1] == kTokImageStart,
                "expected <image_id>N</image_id><image> before the overview");
        size_t n_img_chunks = 0;
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                require(mtmd_encode_chunk(mctx_v46.get(), chunks[i]) == 0, "minicpmv4_6 encode failed");
                ++n_img_chunks;
            }
        }
        require(n_img_chunks == 5, "expected 1 overview + 4 slice image chunks for minicpmv4_6");
    }

    llama_backend_free();
    std::printf("test-minicpmo5-mtmd: OK\n");
    return 0;
}
