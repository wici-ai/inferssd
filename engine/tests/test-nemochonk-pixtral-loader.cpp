// Regression tests for Pixtral metadata loading safety and explicit image-token limits
// through the real mtmd / clip GGUF loader and tokenizer pipeline.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"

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

void write_tiny_text_gguf(const fs::path & path) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 1u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "failed to allocate tiny text gguf context");

    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", 128);
    gguf_set_val_u32(model.get(), "llama.embedding_length", 32);
    gguf_set_val_u32(model.get(), "llama.block_count", 1);
    gguf_set_val_u32(model.get(), "llama.feed_forward_length", 32);
    gguf_set_val_u32(model.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(model.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = { "<unk>", "<s>", "</s>", "[IMG_END]" };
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
    types[1] = types[2] = types[3] = 3;
    const std::vector<float> scores(words.size(), 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const auto add = [&](const char * name, int rows) {
        auto * t = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 32, rows)
                        : ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 32);
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(model.get(), t);
    };
    const int n_vocab = static_cast<int>(words.size());
    add("token_embd.weight", n_vocab);
    add("output_norm.weight", 0);
    add("output.weight", n_vocab);
    add("blk.0.attn_norm.weight", 0);
    add("blk.0.attn_q.weight", 32);
    add("blk.0.attn_k.weight", 32);
    add("blk.0.attn_v.weight", 32);
    add("blk.0.attn_output.weight", 32);
    add("blk.0.ffn_norm.weight", 0);
    add("blk.0.ffn_gate.weight", 32);
    add("blk.0.ffn_down.weight", 32);
    add("blk.0.ffn_up.weight", 32);

    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "failed to write tiny text gguf");
}

void write_tiny_pixtral_mmproj_gguf(
        const fs::path & path,
        uint32_t patch_size,
        uint32_t spatial_merge_size,
        uint32_t preproc_image_size,
        bool with_patch_merger) {
    constexpr int n_embd   = 8;
    constexpr int proj_dim = 32;
    const int tensor_patch = patch_size > 0 ? static_cast<int>(patch_size) : 2;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 4u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(weights && gguf, "failed to allocate tiny pixtral mmproj context");

    gguf_set_val_str(gguf.get(), "general.architecture", "clip");
    gguf_set_val_str(gguf.get(), "general.name", "tiny-pixtral-mmproj");
    gguf_set_val_bool(gguf.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str(gguf.get(), "clip.projector_type", "pixtral");
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", n_embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", n_embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", 0);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", proj_dim);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 1);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", 1540);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", patch_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.spatial_merge_size", spatial_merge_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.preproc_image_size", preproc_image_size);
    gguf_set_val_str(gguf.get(), "clip.vision.image_resize_algo", "bicubic_opencv");
    const float mean[3] = { 0.0f, 0.0f, 0.0f };
    const float stdv[3] = { 1.0f, 1.0f, 1.0f };
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);

    const auto zero_fill = [](ggml_tensor * t, const char * name) {
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        return t;
    };
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, tensor_patch, tensor_patch, 3, n_embd), "v.patch_embd.weight"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, proj_dim), "mm.1.weight"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, proj_dim, proj_dim), "mm.2.weight"));
    gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, proj_dim), "v.token_embd.img_break"));
    if (with_patch_merger && spatial_merge_size > 0) {
        const int merge_in = n_embd * static_cast<int>(spatial_merge_size * spatial_merge_size);
        gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "mm.input_norm.weight"));
        gguf_add_tensor(gguf.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, merge_in, n_embd), "mm.patch_merger.weight"));
    }

    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "failed to write tiny pixtral mmproj gguf");
}

size_t tokenize_image_tokens(mtmd_context * mctx, uint32_t w, uint32_t h) {
    std::vector<unsigned char> rgb(size_t(w) * size_t(h) * 3, 128);
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp(
        mtmd_bitmap_init(w, h, rgb.data()), mtmd_bitmap_free);
    require(bmp != nullptr, "mtmd_bitmap_init failed");

    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    const std::string prompt = std::string("img: ") + mtmd_default_marker();
    mtmd_input_text inp = { prompt.c_str(), false, true };
    const mtmd_bitmap * bmps[1] = { bmp.get() };
    const int32_t rc = mtmd_tokenize(mctx, chunks.get(), &inp, bmps, 1);
    require(rc == 0, "mtmd_tokenize failed");

    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return mtmd_input_chunk_get_n_tokens(chunk);
        }
    }
    throw std::runtime_error("no image chunk emitted by mtmd_tokenize");
}

} // namespace

int main() {
    llama_backend_init();

    temp_dir_guard tmp{ fs::temp_directory_path() / "test-nemochonk-pixtral-loader" };
    std::error_code ec;
    fs::remove_all(tmp.path, ec);
    fs::create_directories(tmp.path);

    const fs::path text_path = tmp.path / "text.gguf";
    write_tiny_text_gguf(text_path);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(text_path.string().c_str(), mparams), llama_model_free);
    require(model != nullptr, "failed to load tiny text model");

    auto make_params = [](int min_tok, int max_tok) {
        mtmd_context_params p = mtmd_context_params_default();
        p.use_gpu = false;
        p.warmup = false;
        p.image_min_tokens = min_tok;
        p.image_max_tokens = max_tok;
        return p;
    };

    // 1. Explicit spatial_merge_size = 0 with positive preproc_image_size loads cleanly (no divide-by-zero).
    {
        const fs::path p = tmp.path / "pixtral_zero_merge.gguf";
        write_tiny_pixtral_mmproj_gguf(p, /*patch_size=*/14, /*spatial_merge_size=*/0, /*preproc_image_size=*/1540, false);
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
            mtmd_init_from_file(p.string().c_str(), model.get(), make_params(-1, -1)), mtmd_free);
        require(mctx != nullptr, "Pixtral with spatial_merge_size=0 should load cleanly");
        // 28x28 with patch_size=14, effective merge=1 => 2x2 patches + 1 [IMG_BREAK] = 5 tokens.
        const size_t n_tok = tokenize_image_tokens(mctx.get(), 28, 28);
        require(n_tok == 5, "unexpected token count for spatial_merge_size=0: " + std::to_string(n_tok));
    }

    // 2. Invalid patch_size = 0 with positive preproc_image_size fails cleanly before division.
    {
        const fs::path p = tmp.path / "pixtral_zero_patch.gguf";
        write_tiny_pixtral_mmproj_gguf(p, /*patch_size=*/0, /*spatial_merge_size=*/2, /*preproc_image_size=*/1540, false);
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
            mtmd_init_from_file(p.string().c_str(), model.get(), make_params(-1, -1)), mtmd_free);
        require(mctx == nullptr, "Pixtral with patch_size=0 must fail cleanly");
    }

    // 3. Oversized preproc_image_size fails cleanly in checked wide arithmetic before narrowing.
    {
        const fs::path p = tmp.path / "pixtral_overflow_edge.gguf";
        write_tiny_pixtral_mmproj_gguf(p, /*patch_size=*/14, /*spatial_merge_size=*/2, /*preproc_image_size=*/100000, false);
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
            mtmd_init_from_file(p.string().c_str(), model.get(), make_params(-1, -1)), mtmd_free);
        require(mctx == nullptr, "Pixtral with overflowing preproc_image_size must fail cleanly");
    }

    // 4. End-to-end explicit --image-max-tokens and --image-min-tokens overrides on Pixtral (patch=14, merge=2, edge=1540).
    {
        const fs::path p = tmp.path / "pixtral_nemochonk.gguf";
        write_tiny_pixtral_mmproj_gguf(p, /*patch_size=*/14, /*spatial_merge_size=*/2, /*preproc_image_size=*/1540, true);

        // Default: 896x896 => 32x32 merged patches + 31 [IMG_BREAK] = 1055; 112x112 => 4x4 + 3 = 19.
        {
            std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
                mtmd_init_from_file(p.string().c_str(), model.get(), make_params(-1, -1)), mtmd_free);
            require(mctx != nullptr, "default Pixtral mmproj failed to load");
            require(tokenize_image_tokens(mctx.get(), 896, 896) == 32 * 32 + 31, "default 896x896 token count mismatch");
            require(tokenize_image_tokens(mctx.get(), 112, 112) == 4 * 4 + 3, "default 112x112 token count mismatch");
        }

        // Max tokens = 64: 896x896 => 224x224 => 8x8 merged patches + 7 [IMG_BREAK] = 71.
        {
            std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
                mtmd_init_from_file(p.string().c_str(), model.get(), make_params(-1, 64)), mtmd_free);
            require(mctx != nullptr, "Pixtral mmproj with image_max_tokens=64 failed to load");
            const size_t n_tok = tokenize_image_tokens(mctx.get(), 896, 896);
            require(n_tok == 8 * 8 + 7, "image_max_tokens=64 896x896 token count mismatch: " + std::to_string(n_tok));
        }

        // Min tokens = 64: 112x112 => 224x224 => 8x8 merged patches + 7 [IMG_BREAK] = 71.
        {
            std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
                mtmd_init_from_file(p.string().c_str(), model.get(), make_params(64, -1)), mtmd_free);
            require(mctx != nullptr, "Pixtral mmproj with image_min_tokens=64 failed to load");
            const size_t n_tok = tokenize_image_tokens(mctx.get(), 112, 112);
            require(n_tok == 8 * 8 + 7, "image_min_tokens=64 112x112 token count mismatch: " + std::to_string(n_tok));
        }

        // Simultaneous min=63 and max=64: both 225x224 and 197x196 resolve to 8x8 (64 merged patches + 7 [IMG_BREAK] = 71).
        {
            std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
                mtmd_init_from_file(p.string().c_str(), model.get(), make_params(63, 64)), mtmd_free);
            require(mctx != nullptr, "Pixtral mmproj with simultaneous min=63 max=64 failed to load");
            const size_t n_225 = tokenize_image_tokens(mctx.get(), 225, 224);
            require(n_225 == 8 * 8 + 7, "min=63 max=64 225x224 token count mismatch: " + std::to_string(n_225));
            const size_t n_197 = tokenize_image_tokens(mctx.get(), 197, 196);
            require(n_197 == 8 * 8 + 7, "min=63 max=64 197x196 token count mismatch: " + std::to_string(n_197));
        }
    }

    llama_backend_free();
    std::printf("NEMOCHONK_PIXTRAL_LOADER_PASS\n");
    return 0;
}
