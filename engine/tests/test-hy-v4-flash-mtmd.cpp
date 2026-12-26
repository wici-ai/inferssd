// End-to-end synthetic loader, tokenizer, and vision encoder tests for the hy_v4_flash mtmd projector.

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

void write_tiny_text_gguf(const fs::path & path, bool with_mrope, const std::string & hytk_suffix) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 2u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "failed to allocate tiny text gguf context");

    const std::string arch = with_mrope ? "qwen2vl" : "llama";
    gguf_set_val_str(model.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), (arch + ".context_length").c_str(), 128);
    gguf_set_val_u32(model.get(), (arch + ".embedding_length").c_str(), 32);
    gguf_set_val_u32(model.get(), (arch + ".block_count").c_str(), 1);
    gguf_set_val_u32(model.get(), (arch + ".feed_forward_length").c_str(), 32);
    gguf_set_val_u32(model.get(), (arch + ".attention.head_count").c_str(), 1);
    gguf_set_val_f32(model.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (with_mrope) {
        const uint32_t sections[4] = { 4, 6, 6, 0 };
        gguf_set_arr_data(model.get(), (arch + ".rope.dimension_sections").c_str(), GGUF_TYPE_UINT32, sections, 4);
    }
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    const std::string img_start = "<｜hy_image▁start" + hytk_suffix + "｜>";
    const std::string img_end   = "<｜hy_image▁end" + hytk_suffix + "｜>";
    std::vector<std::string> words = { "<unk>", "<s>", "</s>", img_start, img_end };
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

void write_tiny_hy_v4_flash_mmproj_gguf(const fs::path & path) {
    constexpr int patch_size = 4;
    constexpr int merge      = 2;
    constexpr int n_embd     = 8;
    constexpr int n_ff       = 16;
    constexpr int n_mid      = 16;
    constexpr int proj_dim   = 32;
    constexpr int n_grid     = 4; // 4x4 = 16 base positions, interpolated to pw*ph

    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 4u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(weights && gguf, "failed to allocate tiny hy_v4_flash mmproj context");

    gguf_set_val_str(gguf.get(), "general.architecture", "clip");
    gguf_set_val_str(gguf.get(), "general.name", "tiny-hy-v4-flash-mmproj");
    gguf_set_val_bool(gguf.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str(gguf.get(), "clip.projector_type", "hy_v4_flash");
    gguf_set_val_bool(gguf.get(), "clip.use_gelu", true);
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", n_embd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", n_ff);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", proj_dim);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", 32);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", patch_size);
    gguf_set_val_u32(gguf.get(), "clip.vision.spatial_merge_size", merge);
    gguf_set_val_u32(gguf.get(), "clip.vision.image_min_pixels", 4 * (patch_size * merge) * (patch_size * merge));
    gguf_set_val_u32(gguf.get(), "clip.vision.image_max_pixels", 64 * (patch_size * merge) * (patch_size * merge));
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);

    const auto fill = [](ggml_tensor * t, const char * name, float val) {
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = val;
        }
        return t;
    };

    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, patch_size, patch_size, 3, n_embd), "v.patch_embd.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.patch_embd.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_grid * n_grid), "v.position_embd.weight", 0.01f));

    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.ln1.weight", 1.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.ln1.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_embd), "v.blk.0.attn_q.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.attn_q.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_embd), "v.blk.0.attn_k.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.attn_k.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_embd), "v.blk.0.attn_v.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.attn_v.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_embd), "v.blk.0.attn_out.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.attn_out.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.ln2.weight", 1.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.ln2.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_ff), "v.blk.0.ffn_up.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_ff), "v.blk.0.ffn_up.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_ff, n_embd), "v.blk.0.ffn_down.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "v.blk.0.ffn_down.bias", 0.0f));

    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd), "mm.pre_norm.weight", 1.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, merge, merge, n_embd, n_mid), "mm.0.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_mid), "mm.0.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, 1, 1, n_mid, proj_dim), "mm.2.weight", 0.05f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, proj_dim), "mm.2.bias", 0.0f));
    gguf_add_tensor(gguf.get(), fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, proj_dim), "v.image_newline", 0.25f));

    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "failed to write tiny hy_v4_flash mmproj gguf");
}

void verify_variant(const fs::path & tmp, const fs::path & mmproj_path, const std::string & suffix) {
    const fs::path text_path = tmp / ("text_" + suffix.substr(1) + ".gguf");
    write_tiny_text_gguf(text_path, /* with_mrope = */ true, suffix);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(text_path.string().c_str(), mparams), llama_model_free);
    require(model != nullptr, "failed to load tiny text model for " + suffix);

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = 2;
    cp.warmup = false;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx(
        mtmd_init_from_file(mmproj_path.string().c_str(), model.get(), cp), mtmd_free);
    require(mctx != nullptr, "mtmd_init_from_file failed for " + suffix);
    require(mtmd_support_vision(mctx.get()), "expected vision support");
    require(mtmd_decode_use_mrope(mctx.get()), "expected M-RoPE enabled");

    // 24x16 RGB image (patch=4, merge=2 -> ow=3, oh=2 -> (ow+1)*oh = 8 tokens, nx=4, ny=2).
    // Also test non-aligned 20x15 to exercise Lanczos resampling.
    for (const auto & [w, h, expect_nx, expect_ny] : std::vector<std::tuple<int, int, int, int>>{
             { 24, 16, 4, 2 },
             { 20, 15, 4, 2 },
         }) {
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3, 128);
        for (size_t i = 0; i < rgb.size(); ++i) {
            rgb[i] = static_cast<uint8_t>((i * 37) % 256);
        }
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp(
            mtmd_bitmap_init(w, h, rgb.data()), mtmd_bitmap_free);
        require(bmp != nullptr, "bitmap init failed");

        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
            mtmd_input_chunks_init(), mtmd_input_chunks_free);
        const mtmd_input_text text = { mtmd_default_marker(), false, true };
        const mtmd_bitmap * bitmaps[] = { bmp.get() };
        require(mtmd_tokenize(mctx.get(), chunks.get(), &text, bitmaps, 1) == 0, "mtmd_tokenize failed for " + suffix);

        // Expect [text(img_start), image, text(img_end)] where img_start == token 3 and img_end == token 4.
        require(mtmd_input_chunks_size(chunks.get()) == 3, "expected 3 chunks (start, image, end)");
        const auto * c0 = mtmd_input_chunks_get(chunks.get(), 0);
        const auto * c1 = mtmd_input_chunks_get(chunks.get(), 1);
        const auto * c2 = mtmd_input_chunks_get(chunks.get(), 2);
        require(mtmd_input_chunk_get_type(c0) == MTMD_INPUT_CHUNK_TYPE_TEXT, "chunk 0 must be text");
        require(mtmd_input_chunk_get_type(c1) == MTMD_INPUT_CHUNK_TYPE_IMAGE, "chunk 1 must be image");
        require(mtmd_input_chunk_get_type(c2) == MTMD_INPUT_CHUNK_TYPE_TEXT, "chunk 2 must be text");

        size_t n0 = 0, n2 = 0;
        const llama_token * t0 = mtmd_input_chunk_get_tokens_text(c0, &n0);
        const llama_token * t2 = mtmd_input_chunk_get_tokens_text(c2, &n2);
        require(n0 == 1 && t0[0] == 3, "start marker must resolve to vocab token 3 for " + suffix);
        require(n2 == 1 && t2[0] == 4, "end marker must resolve to vocab token 4 for " + suffix);

        const auto * img_toks = mtmd_input_chunk_get_tokens_image(c1);
        const size_t n_toks = mtmd_input_chunk_get_n_tokens(c1);
        require(n_toks == static_cast<size_t>(expect_nx * expect_ny), "unexpected token count");
        require(mtmd_image_tokens_get_n_pos(img_toks) == std::max(expect_nx, expect_ny), "unexpected n_pos");
        const auto last_pos = mtmd_image_tokens_get_decoder_pos(img_toks, 0, n_toks - 1);
        require(last_pos.x == static_cast<uint32_t>(expect_nx - 1), "unexpected grid x extent");
        require(last_pos.y == static_cast<uint32_t>(expect_ny - 1), "unexpected grid y extent");

        require(mtmd_encode_chunk(mctx.get(), c1) == 0, "mtmd_encode_chunk failed");
        const float * embd = mtmd_get_output_embd(mctx.get());
        require(embd != nullptr, "mtmd_get_output_embd returned null");
        constexpr int proj_dim = 32;
        bool has_spatial_nonzero = false;
        bool has_spatial_distinct_from_newline = false;
        for (int row = 0; row < expect_ny; ++row) {
            for (int col = 0; col < expect_nx; ++col) {
                const float * vec = embd + static_cast<size_t>(row * expect_nx + col) * proj_dim;
                const bool is_newline = (col == expect_nx - 1);
                for (int d = 0; d < proj_dim; ++d) {
                    require(std::isfinite(vec[d]), "non-finite embedding output");
                    if (is_newline) {
                        require(std::fabs(vec[d] - 0.25f) < 1e-4f, "newline token must equal v.image_newline");
                    } else {
                        if (std::fabs(vec[d]) > 1e-6f) {
                            has_spatial_nonzero = true;
                        }
                        if (std::fabs(vec[d] - 0.25f) > 1e-3f) {
                            has_spatial_distinct_from_newline = true;
                        }
                    }
                }
            }
        }
        require(has_spatial_nonzero && has_spatial_distinct_from_newline,
                "expected finite non-zero spatial patch embeddings distinct from v.image_newline");
    }

    // Explicit --image-max-tokens must cap the full (ow + 1) * oh chunk including row newlines:
    // on 24x16 (patch=4, merge=2 -> 3x2 grid = 8 tokens), image_max_tokens=6 must yield <= 6 tokens.
    {
        mtmd_context_params cp_cap = mtmd_context_params_default();
        cp_cap.use_gpu = false;
        cp_cap.n_threads = 2;
        cp_cap.warmup = false;
        cp_cap.image_max_tokens = 6;
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mctx_cap(
            mtmd_init_from_file(mmproj_path.string().c_str(), model.get(), cp_cap), mtmd_free);
        require(mctx_cap != nullptr, "mtmd_init_from_file with image_max_tokens=6 failed");

        std::vector<uint8_t> rgb(24 * 16 * 3, 180);
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bmp(
            mtmd_bitmap_init(24, 16, rgb.data()), mtmd_bitmap_free);
        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
            mtmd_input_chunks_init(), mtmd_input_chunks_free);
        const mtmd_input_text text = { mtmd_default_marker(), false, true };
        const mtmd_bitmap * bitmaps[] = { bmp.get() };
        require(mtmd_tokenize(mctx_cap.get(), chunks.get(), &text, bitmaps, 1) == 0,
                "mtmd_tokenize with image_max_tokens=6 failed");
        const auto * c1 = mtmd_input_chunks_get(chunks.get(), 1);
        const size_t n_toks = mtmd_input_chunk_get_n_tokens(c1);
        require(n_toks == 6, "expected 6 tokens (2x2 grid + 2 newlines) under image_max_tokens=6, got " + std::to_string(n_toks));
        require(mtmd_encode_chunk(mctx_cap.get(), c1) == 0, "mtmd_encode_chunk with image_max_tokens=6 failed");
    }

    // Impossible token bounds must fail cleanly at load time.
    {
        mtmd_context_params cp_bad = mtmd_context_params_default();
        cp_bad.use_gpu = false;
        cp_bad.warmup = false;
        cp_bad.image_max_tokens = 1; // smallest 1x1 grid with newline takes 2 tokens
        require(mtmd_init_from_file(mmproj_path.string().c_str(), model.get(), cp_bad) == nullptr,
                "image_max_tokens=1 must be rejected for hy_v4_flash");

        cp_bad.image_min_tokens = 12;
        cp_bad.image_max_tokens = 8;
        require(mtmd_init_from_file(mmproj_path.string().c_str(), model.get(), cp_bad) == nullptr,
                "image_min_tokens > image_max_tokens must be rejected for hy_v4_flash");
    }
}

} // namespace

int main() {
    try {
        llama_backend_init();
        temp_dir_guard guard{ fs::temp_directory_path() / "inferssd_test_hy_v4_flash_mtmd" };
        fs::remove_all(guard.path);
        fs::create_directories(guard.path);

        const fs::path mmproj_path = guard.path / "mmproj-hy-v4-flash.gguf";
        write_tiny_hy_v4_flash_mmproj_gguf(mmproj_path);

        // Both tokenizer marker revisions (:6124c78e and :opensource) must resolve and encode cleanly.
        verify_variant(guard.path, mmproj_path, ":6124c78e");
        verify_variant(guard.path, mmproj_path, ":opensource");

        // A text model without M-RoPE rope sections must be rejected cleanly.
        const fs::path no_mrope_path = guard.path / "text_no_mrope.gguf";
        write_tiny_text_gguf(no_mrope_path, /* with_mrope = */ false, ":6124c78e");
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> plain_model(
            llama_model_load_from_file(no_mrope_path.string().c_str(), mparams), llama_model_free);
        require(plain_model != nullptr, "failed to load non-mrope text model");
        mtmd_context_params cp = mtmd_context_params_default();
        cp.use_gpu = false;
        cp.warmup = false;
        mtmd_context * rejected = mtmd_init_from_file(mmproj_path.string().c_str(), plain_model.get(), cp);
        require(rejected == nullptr, "hy_v4_flash mmproj must reject a text model without M-RoPE");

        llama_backend_free();
        std::puts("test-hy-v4-flash-mtmd: PASS");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-hy-v4-flash-mtmd: FAIL: %s\n", e.what());
        return 1;
    }
}
