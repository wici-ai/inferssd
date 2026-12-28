// End-to-end synthetic loader, tokenizer, and vision encoder tests for the
// muse-glimmer and muse-glimmer-1.5 mtmd vision projectors.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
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

constexpr int kPatchSize = 4;
constexpr int kEmbd      = 8;
constexpr int kHead      = 2;
constexpr int kFf        = 16;
constexpr int kMid       = 16;
constexpr int kProjDim   = 32;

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

struct muse_glimmer_mmproj_spec {
    std::string proj_type       = "muse-glimmer-1.5";
    bool use_vision_proj_key    = true;
    bool with_patch_embd_1      = true;
    float patch_embd_0_val      = 0.03f;
    float patch_embd_1_val      = 0.02f;
    int n_layer                 = 5;  // layers 0,1,2 sparse, layer 3 global, layer 4 global
    int n_merge                 = 2;
    int pos_grid_count          = 16; // 4x4 square grid
    int mm0_in_override         = 0;
    bool mismatched_patch_1     = false;
};

void write_tiny_text_gguf(const fs::path & path) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 2u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "failed to allocate tiny text gguf context");

    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", 128);
    gguf_set_val_u32(model.get(), "llama.embedding_length", kProjDim);
    gguf_set_val_u32(model.get(), "llama.block_count", 1);
    gguf_set_val_u32(model.get(), "llama.feed_forward_length", kProjDim);
    gguf_set_val_u32(model.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(model.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = { "<unk>", "<s>", "</s>", "<|image_start|>", "<|image_end|>" };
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
    types[0] = 2;
    types[1] = types[2] = types[3] = types[4] = 3;
    const std::vector<float> scores(words.size(), 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const auto add = [&](const char * name, int rows) {
        auto * t = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kProjDim, rows)
                        : ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kProjDim);
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(model.get(), t);
    };
    const int n_vocab = static_cast<int>(words.size());
    add("token_embd.weight", n_vocab);
    add("output_norm.weight", 0);
    add("output.weight", n_vocab);
    add("blk.0.attn_norm.weight", 0);
    add("blk.0.attn_q.weight", kProjDim);
    add("blk.0.attn_k.weight", kProjDim);
    add("blk.0.attn_v.weight", kProjDim);
    add("blk.0.attn_output.weight", kProjDim);
    add("blk.0.ffn_norm.weight", 0);
    add("blk.0.ffn_gate.weight", kProjDim);
    add("blk.0.ffn_down.weight", kProjDim);
    add("blk.0.ffn_up.weight", kProjDim);

    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "failed to write tiny text gguf");
}

void write_tiny_muse_glimmer_mmproj_gguf(const fs::path & path, const muse_glimmer_mmproj_spec & spec) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 8u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(weights && gguf, "failed to allocate tiny muse-glimmer mmproj context");

    gguf_set_val_str(gguf.get(), "general.architecture", "clip");
    gguf_set_val_str(gguf.get(), "general.type", "mmproj");
    gguf_set_val_str(gguf.get(), "general.name", "tiny-muse-glimmer-mmproj");
    gguf_set_val_bool(gguf.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str(
        gguf.get(),
        spec.use_vision_proj_key ? "clip.vision.projector_type" : "clip.projector_type",
        spec.proj_type.c_str());
    gguf_set_val_bool(gguf.get(), "clip.use_gelu", true);
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", kEmbd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", kFf);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", spec.n_layer);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", kProjDim);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", kHead);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", 32);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", kPatchSize);
    gguf_set_val_u32(gguf.get(), "clip.vision.spatial_merge_size", spec.n_merge);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);

    const auto fill_const = [](ggml_tensor * t, const std::string & name, float val) {
        ggml_set_name(t, name.c_str());
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = val;
        }
        return t;
    };
    const auto fill_pattern = [](ggml_tensor * t, const std::string & name, float base, float step) {
        ggml_set_name(t, name.c_str());
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = base + step * static_cast<float>((i % 7) - 3);
        }
        return t;
    };

    const auto fill_patch_kernel = [](ggml_tensor * t, const std::string & name, float scale) {
        ggml_set_name(t, name.c_str());
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = scale * (1.0f + 0.25f * static_cast<float>((i % 5) - 2));
        }
        return t;
    };

    gguf_add_tensor(gguf.get(), fill_patch_kernel(
        ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, kPatchSize, kPatchSize, 3, kEmbd),
        "v.patch_embd.weight", spec.patch_embd_0_val));
    if (spec.with_patch_embd_1) {
        const int p1 = spec.mismatched_patch_1 ? kPatchSize + 1 : kPatchSize;
        gguf_add_tensor(gguf.get(), fill_patch_kernel(
            ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, p1, kPatchSize, 3, kEmbd),
            "v.patch_embd.weight.1", spec.patch_embd_1_val));
    }

    // Asymmetric 2D position embedding grid so swapped (1.0) vs row-major ij (1.5)
    // interpolation produces distinct outputs on non-square images.
    ggml_tensor * pos = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, spec.pos_grid_count);
    ggml_set_name(pos, "v.position_embd.weight");
    {
        float * data = static_cast<float *>(pos->data);
        const int side = std::max(1, static_cast<int>(std::lround(std::sqrt(static_cast<double>(spec.pos_grid_count)))));
        for (int p = 0; p < spec.pos_grid_count; ++p) {
            const int x = p % side;
            const int y = p / side;
            for (int c = 0; c < kEmbd; ++c) {
                data[p * kEmbd + c] = ((c % 2 == 0) ? 0.08f * static_cast<float>(x) : -0.11f * static_cast<float>(y))
                                      + 0.02f * static_cast<float>(c);
            }
        }
    }
    gguf_add_tensor(gguf.get(), pos);

    gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.pre_ln.weight", 1.0f));
    gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.pre_ln.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.post_ln.weight", 1.0f));
    gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), "v.post_ln.bias", 0.0f));

    for (int il = 0; il < spec.n_layer; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        const float lscale = 0.04f + 0.005f * static_cast<float>(il);
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln1.weight", 1.0f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln1.bias", 0.0f));
        gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_q.weight", lscale, 0.01f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_q.bias", 0.01f));
        gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_k.weight", lscale, -0.01f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_k.bias", -0.01f));
        gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_v.weight", lscale, 0.015f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_v.bias", 0.0f));
        gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kEmbd), p + "attn_out.weight", lscale, 0.008f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "attn_out.bias", 0.0f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln2.weight", 1.0f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ln2.bias", 0.0f));
        gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, kFf), p + "ffn_up.weight", lscale, 0.012f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kFf), p + "ffn_up.bias", 0.0f));
        gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kFf, kEmbd), p + "ffn_down.weight", lscale, -0.009f));
        gguf_add_tensor(gguf.get(), fill_const(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, kEmbd), p + "ffn_down.bias", 0.0f));
    }

    const int eff_merge = spec.n_merge > 0 ? spec.n_merge : 2;
    const int mm0_in = spec.mm0_in_override > 0 ? spec.mm0_in_override : kEmbd * eff_merge * eff_merge;
    gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, mm0_in, kMid), "mm.0.weight", 0.05f, 0.011f));
    gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kMid, kMid), "mm.1.weight", 0.05f, -0.007f));
    gguf_add_tensor(gguf.get(), fill_pattern(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kMid, kProjDim), "mm.2.weight", 0.05f, 0.013f));

    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "failed to write tiny muse-glimmer mmproj gguf");
}

std::vector<float> encode_image(
        const fs::path & mmproj_path,
        const llama_model * model,
        int w,
        int h,
        int expected_tokens,
        bool warmup,
        int image_min_tokens = -1,
        int image_max_tokens = -1) {
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = 2;
    cp.warmup = warmup;
    cp.image_min_tokens = image_min_tokens;
    cp.image_max_tokens = image_max_tokens;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
        mtmd_init_from_file(mmproj_path.string().c_str(), model, cp), mtmd_free);
    require(mctx != nullptr, "mtmd_init_from_file failed for " + mmproj_path.string());
    require(mtmd_support_vision(mctx.get()), "expected vision support");
    require(!mtmd_decode_use_mrope(mctx.get()), "muse-glimmer must use 1D RoPE (not M-RoPE)");

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y * w + x) * 3;
            rgb[idx + 0] = static_cast<uint8_t>((x * 13 + y * 5 + 29) % 256);
            rgb[idx + 1] = static_cast<uint8_t>((x * 7 + y * 19 + 73) % 256);
            rgb[idx + 2] = static_cast<uint8_t>((x * 23 + y * 3 + 11) % 256);
        }
    }
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp(
        mtmd_bitmap_init(w, h, rgb.data()), mtmd_bitmap_free);
    require(bmp != nullptr, "bitmap init failed");

    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    const mtmd_input_text text = { mtmd_default_marker(), false, true };
    const mtmd_bitmap * bitmaps[] = { bmp.get() };
    require(mtmd_tokenize(mctx.get(), chunks.get(), &text, bitmaps, 1) == 0, "mtmd_tokenize failed");

    require(mtmd_input_chunks_size(chunks.get()) == 3, "expected 3 chunks (<|image_start|>, image, <|image_end|>)");
    const auto * c0 = mtmd_input_chunks_get(chunks.get(), 0);
    const auto * c1 = mtmd_input_chunks_get(chunks.get(), 1);
    const auto * c2 = mtmd_input_chunks_get(chunks.get(), 2);
    require(mtmd_input_chunk_get_type(c0) == MTMD_INPUT_CHUNK_TYPE_TEXT, "chunk 0 must be text");
    require(mtmd_input_chunk_get_type(c1) == MTMD_INPUT_CHUNK_TYPE_IMAGE, "chunk 1 must be image");
    require(mtmd_input_chunk_get_type(c2) == MTMD_INPUT_CHUNK_TYPE_TEXT, "chunk 2 must be text");

    size_t n0 = 0, n2 = 0;
    const llama_token * t0 = mtmd_input_chunk_get_tokens_text(c0, &n0);
    const llama_token * t2 = mtmd_input_chunk_get_tokens_text(c2, &n2);
    require(n0 == 1 && t0[0] == 3, "expected <|image_start|> token id 3");
    require(n2 == 1 && t2[0] == 4, "expected <|image_end|> token id 4");

    const size_t n_toks = mtmd_input_chunk_get_n_tokens(c1);
    if (expected_tokens > 0) {
        require(n_toks == static_cast<size_t>(expected_tokens),
                "expected " + std::to_string(expected_tokens) + " image tokens, got " + std::to_string(n_toks));
    }
    if (image_min_tokens > 0) {
        require(n_toks >= static_cast<size_t>(image_min_tokens),
                "token count below --image-min-tokens: " + std::to_string(n_toks));
    }
    if (image_max_tokens > 0) {
        require(n_toks <= static_cast<size_t>(image_max_tokens),
                "token count above --image-max-tokens: " + std::to_string(n_toks));
    }

    require(mtmd_encode_chunk(mctx.get(), c1) == 0, "mtmd_encode_chunk failed");
    const float * embd = mtmd_get_output_embd(mctx.get());
    require(embd != nullptr, "mtmd_get_output_embd returned null");

    std::vector<float> out(n_toks * kProjDim);
    bool has_nonzero = false;
    for (size_t i = 0; i < out.size(); ++i) {
        require(std::isfinite(embd[i]), "non-finite embedding output");
        if (std::fabs(embd[i]) > 1e-6f) {
            has_nonzero = true;
        }
        out[i] = embd[i];
    }
    require(has_nonzero, "expected non-zero finite vision embeddings");
    return out;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "embedding size mismatch");
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

} // namespace

int main() {
    try {
        llama_backend_init();
        temp_dir_guard guard{ fs::temp_directory_path() / "inferssd_test_muse_glimmer_mtmd" };
        fs::remove_all(guard.path);
        fs::create_directories(guard.path);

        const fs::path text_path = guard.path / "text.gguf";
        write_tiny_text_gguf(text_path);

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(text_path.string().c_str(), mparams), llama_model_free);
        require(model != nullptr, "failed to load tiny text model");

        // 1. muse-glimmer-1.5 with clip.vision.projector_type, split temporal Conv3d kernels
        //    (v.patch_embd.weight + v.patch_embd.weight.1), 5 layers (3 sparse + 2 global),
        //    multi-window 48x24 (12x6 patches over 4x4 windows -> 18 tokens) and non-aligned 42x21.
        const fs::path mmproj_15_split = guard.path / "mmproj-1.5-split.gguf";
        muse_glimmer_mmproj_spec spec_15_split;
        write_tiny_muse_glimmer_mmproj_gguf(mmproj_15_split, spec_15_split);

        const auto emb_15_split = encode_image(mmproj_15_split, model.get(), 48, 24, 18, /* warmup = */ true);
        // Non-aligned 42x21 exercises Lanczos resampling (42/8=5.25, 21/8=2.625 -> 6x3=18 tokens).
        (void) encode_image(mmproj_15_split, model.get(), 42, 21, 18, /* warmup = */ false);

        // 2. Verify v.patch_embd.weight.1 contributes: changing weight.1 changes output, while
        //    folding weight.0 + weight.1 into a single legacy v.patch_embd.weight matches split Conv3d.
        const fs::path mmproj_15_split_alt = guard.path / "mmproj-1.5-split-alt.gguf";
        muse_glimmer_mmproj_spec spec_15_alt = spec_15_split;
        spec_15_alt.patch_embd_1_val = -0.08f;
        write_tiny_muse_glimmer_mmproj_gguf(mmproj_15_split_alt, spec_15_alt);
        const auto emb_15_alt = encode_image(mmproj_15_split_alt, model.get(), 48, 24, 18, false);
        require(max_abs_diff(emb_15_split, emb_15_alt) > 1e-3f,
                "v.patch_embd.weight.1 must affect muse-glimmer-1.5 output embeddings");

        const fs::path mmproj_15_folded = guard.path / "mmproj-1.5-folded.gguf";
        muse_glimmer_mmproj_spec spec_15_folded = spec_15_split;
        spec_15_folded.with_patch_embd_1 = false;
        spec_15_folded.patch_embd_0_val = spec_15_split.patch_embd_0_val + spec_15_split.patch_embd_1_val;
        write_tiny_muse_glimmer_mmproj_gguf(mmproj_15_folded, spec_15_folded);
        const auto emb_15_folded = encode_image(mmproj_15_folded, model.get(), 48, 24, 18, false);
        require(max_abs_diff(emb_15_split, emb_15_folded) < 1e-4f,
                "still-image split temporal Conv3d must match folded sum of both kernels");

        // 3. muse-glimmer (1.0) vs muse-glimmer-1.5 position embedding orientation:
        //    distinct on non-square 48x24, identical on square 32x32 (4x4=16 tokens).
        const fs::path mmproj_10 = guard.path / "mmproj-1.0.gguf";
        muse_glimmer_mmproj_spec spec_10 = spec_15_folded;
        spec_10.proj_type = "muse-glimmer";
        spec_10.use_vision_proj_key = false;
        write_tiny_muse_glimmer_mmproj_gguf(mmproj_10, spec_10);

        const auto emb_10_rect = encode_image(mmproj_10, model.get(), 48, 24, 18, true);
        require(max_abs_diff(emb_10_rect, emb_15_folded) > 1e-3f,
                "muse-glimmer (1.0) and muse-glimmer-1.5 must differ on non-square asymmetric pos_embd");

        const auto emb_10_sq = encode_image(mmproj_10, model.get(), 32, 32, 16, false);
        const auto emb_15_sq = encode_image(mmproj_15_folded, model.get(), 32, 32, 16, false);
        require(max_abs_diff(emb_10_sq, emb_15_sq) < 1e-4f,
                "muse-glimmer (1.0) and muse-glimmer-1.5 must agree on square images");

        // 4. Single-layer global-only ViT (n_layer == 1 has no sparse mask graph input).
        const fs::path mmproj_1l = guard.path / "mmproj-1layer.gguf";
        muse_glimmer_mmproj_spec spec_1l = spec_15_split;
        spec_1l.n_layer = 1;
        write_tiny_muse_glimmer_mmproj_gguf(mmproj_1l, spec_1l);
        (void) encode_image(mmproj_1l, model.get(), 48, 24, 18, /* warmup = */ true);

        // 5. Explicit --image-max-tokens and --image-min-tokens overrides (including warmup cap).
        (void) encode_image(mmproj_15_split, model.get(), 48, 24, -1, /* warmup = */ true, -1, 8);
        (void) encode_image(mmproj_15_split, model.get(), 16, 16, -1, /* warmup = */ false, 9, -1);

        {
            mtmd_context_params cp_bad = mtmd_context_params_default();
            cp_bad.use_gpu = false;
            cp_bad.warmup = false;
            cp_bad.image_min_tokens = 16;
            cp_bad.image_max_tokens = 8;
            require(mtmd_init_from_file(mmproj_15_split.string().c_str(), model.get(), cp_bad) == nullptr,
                    "image_min_tokens > image_max_tokens must be rejected");
        }

        // 6. Malformed mmproj files must fail cleanly at load time.
        const auto expect_load_fail = [&](const std::string & name, const muse_glimmer_mmproj_spec & bad_spec) {
            const fs::path p = guard.path / name;
            write_tiny_muse_glimmer_mmproj_gguf(p, bad_spec);
            mtmd_context_params cp = mtmd_context_params_default();
            cp.use_gpu = false;
            cp.warmup = false;
            require(mtmd_init_from_file(p.string().c_str(), model.get(), cp) == nullptr,
                    "expected load rejection for " + name);
        };
        {
            muse_glimmer_mmproj_spec bad = spec_15_split;
            bad.pos_grid_count = 15; // non-square
            expect_load_fail("bad-nonsquare-pos.gguf", bad);
        }
        {
            muse_glimmer_mmproj_spec bad = spec_15_split;
            bad.n_merge = 0;
            expect_load_fail("bad-merge-zero.gguf", bad);
        }
        {
            muse_glimmer_mmproj_spec bad = spec_15_split;
            bad.mismatched_patch_1 = true;
            expect_load_fail("bad-patch1-shape.gguf", bad);
        }
        {
            muse_glimmer_mmproj_spec bad = spec_15_split;
            bad.mm0_in_override = kEmbd; // should be kEmbd * n_merge^2
            expect_load_fail("bad-mm0-dim.gguf", bad);
        }

        llama_backend_free();
        std::puts("test-muse-glimmer-mtmd: PASS");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-muse-glimmer-mtmd: FAIL: %s\n", e.what());
        return 1;
    }
}
