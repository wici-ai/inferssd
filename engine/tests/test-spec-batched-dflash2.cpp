// Regression tests for shared multi-slot batched DFlash2 drafting:
// - common_speculative_process_batch + common_speculative_draft_batch vs single-seq parity
// - common_speculative_clear_seq isolation across concurrent sequences
// - per-request p_min / n_min isolation within one draft_batch call
// - duplicate and out-of-range seq_id handling

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr int32_t kVocab     = 64;
constexpr int32_t kMaskToken = 63;
constexpr int32_t kEosToken  = 62;
constexpr int32_t kEmbd      = 64;
constexpr int32_t kHead      = 2;
constexpr int32_t kHeadK     = 32;
constexpr int32_t kFf        = 128;
constexpr int32_t kTgtLayers = 2;
constexpr int32_t kDftLayers = 2;
constexpr int32_t kBlockSize = 4;

struct temp_dir_guard {
    std::filesystem::path dir;
    ~temp_dir_guard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

struct gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x517cc1b727220a95ULL;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = { 16 * 1024 * 1024, nullptr, true };
        gctx = ggml_init(gp);
    }

    ~gguf_builder() {
        if (ctx)  { gguf_free(ctx); }
        if (gctx) { ggml_free(gctx); }
    }

    float next_uniform() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t bits = (uint32_t) (rng >> 40);
        return (float) bits / (float) (1u << 24) * 2.0f - 1.0f;
    }

    void add_f32(const std::string & name, std::initializer_list<int64_t> dims, float scale, float offset = 0.0f) {
        int64_t ne[4] = { 1, 1, 1, 1 };
        int n_dims = 0;
        for (int64_t d : dims) { ne[n_dims++] = d; }
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, n_dims, ne);
        ggml_set_name(t, name.c_str());
        const size_t n = (size_t) ggml_nelements(t);
        storage.emplace_back(n * sizeof(float));
        auto * dst = reinterpret_cast<float *>(storage.back().data());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = offset + scale * next_uniform();
        }
        t->data = dst;
        gguf_add_tensor(ctx, t);
    }

    bool write(const std::filesystem::path & path) {
        return gguf_write_to_file(ctx, path.string().c_str(), false);
    }
};

void add_shared_vocab(gguf_context * ctx) {
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "default");
    std::vector<std::string> tok_strs;
    tok_strs.reserve(kVocab);
    std::vector<const char *> tok_ptrs;
    tok_ptrs.reserve(kVocab);
    std::vector<int32_t> tok_types(kVocab, 1);
    for (int32_t i = 0; i < kVocab; ++i) {
        if (i == kEosToken)       { tok_strs.push_back("<|eom|>"); tok_types[i] = 3; }
        else if (i == kMaskToken) { tok_strs.push_back("<|MASK|>"); tok_types[i] = 3; }
        else                      { tok_strs.push_back("tok_" + std::to_string(i)); }
        tok_ptrs.push_back(tok_strs.back().c_str());
    }
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tok_ptrs.data(), kVocab);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), kVocab);
    const char * merge = "t o";
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", &merge, 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", kEosToken);
    gguf_set_val_u32(ctx, "tokenizer.ggml.mask_token_id", kMaskToken);
}

void write_muse_glimmer_target(const std::filesystem::path & path) {
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "muse-glimmer");
    gguf_set_val_str(b.ctx, "general.name", "tiny-muse-glimmer-batched");
    gguf_set_val_u32(b.ctx, "muse-glimmer.context_length", 256);
    gguf_set_val_u32(b.ctx, "muse-glimmer.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "muse-glimmer.block_count", kTgtLayers);
    gguf_set_val_u32(b.ctx, "muse-glimmer.feed_forward_length", kFf);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.head_count_kv", kHead);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "muse-glimmer.rope.freq_base", 10000.0f);
    gguf_set_val_u32(b.ctx, "muse-glimmer.vocab_size", kVocab);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.sliding_window", 128);
    gguf_set_val_f32(b.ctx, "muse-glimmer.logit_scale", 1.0f);
    gguf_set_val_f32(b.ctx, "muse-glimmer.attention.scale", 0.125f);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.sliding_window_pattern", 2);
    add_shared_vocab(b.ctx);

    b.add_f32("token_embd.weight", { kEmbd, kVocab }, 0.25f);
    b.add_f32("output_norm.weight", { kEmbd }, 0.05f, 1.0f);
    b.add_f32("output.weight", { kEmbd, kVocab }, 0.25f);
    for (int32_t il = 0; il < kTgtLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight", { kEmbd }, 0.05f, 1.0f);
        b.add_f32(p + "post_attention_norm.weight", { kEmbd }, 0.05f, 1.0f);
        b.add_f32(p + "attn_q.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_k.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_v.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_output.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_q_norm.weight", { kHeadK }, 0.05f, 1.0f);
        b.add_f32(p + "attn_k_norm.weight", { kHeadK }, 0.05f, 1.0f);
        b.add_f32(p + "attn_gate.weight", { kEmbd, kHead * kHeadK }, 0.15f);
        b.add_f32(p + "ffn_norm.weight", { kEmbd }, 0.05f, 1.0f);
        b.add_f32(p + "post_ffw_norm.weight", { kEmbd }, 0.05f, 1.0f);
        b.add_f32(p + "ffn_gate.weight", { kEmbd, kFf }, 0.15f);
        b.add_f32(p + "ffn_up.weight", { kEmbd, kFf }, 0.15f);
        b.add_f32(p + "ffn_down.weight", { kFf, kEmbd }, 0.15f);
    }
    GGML_ASSERT(b.write(path));
}

void write_dflash2_draft(const std::filesystem::path & path) {
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "dflash");
    gguf_set_val_str(b.ctx, "general.name", "tiny-dflash2-batched");
    gguf_set_val_u32(b.ctx, "dflash.context_length", 256);
    gguf_set_val_u32(b.ctx, "dflash.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "dflash.block_count", kDftLayers);
    gguf_set_val_u32(b.ctx, "dflash.feed_forward_length", kFf);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count_kv", kHead);
    gguf_set_val_u32(b.ctx, "dflash.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "dflash.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "dflash.rope.freq_base", 10000.0f);
    gguf_set_val_u32(b.ctx, "dflash.vocab_size", kVocab);
    gguf_set_val_u32(b.ctx, "dflash.block_size", kBlockSize);
    gguf_set_val_u32(b.ctx, "dflash.attention.sliding_window", 128);
    const int32_t taps[2] = { 0, 1 };
    gguf_set_arr_data(b.ctx, "dflash.target_layers", GGUF_TYPE_INT32, taps, 2);
    add_shared_vocab(b.ctx);

    b.add_f32("fc.weight", { kEmbd * 2, kEmbd }, 0.15f);
    b.add_f32("enc.output_norm.weight", { kEmbd }, 0.05f, 1.0f);
    b.add_f32("output_norm.weight", { kEmbd }, 0.05f, 1.0f);
    for (int32_t il = 0; il < kDftLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight", { kEmbd }, 0.05f, 1.0f);
        b.add_f32(p + "attn_q.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_k.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_v.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_output.weight", { kEmbd, kEmbd }, 0.15f);
        b.add_f32(p + "attn_q_norm.weight", { kHeadK }, 0.05f, 1.0f);
        b.add_f32(p + "attn_k_norm.weight", { kHeadK }, 0.05f, 1.0f);
        b.add_f32(p + "ffn_norm.weight", { kEmbd }, 0.05f, 1.0f);
        b.add_f32(p + "ffn_gate.weight", { kEmbd, kFf }, 0.15f);
        b.add_f32(p + "ffn_up.weight", { kEmbd, kFf }, 0.15f);
        b.add_f32(p + "ffn_down.weight", { kFf, kEmbd }, 0.15f);
    }
    GGML_ASSERT(b.write(path));
}

void run_for_device(const std::filesystem::path & tgt_path, const std::filesystem::path & dft_path, int32_t ngl, const char * tag) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * tgt_model = llama_model_load_from_file(tgt_path.string().c_str(), mp);
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mp);
    GGML_ASSERT(tgt_model != nullptr && dft_model != nullptr);

    const std::vector<llama_tokens> prompts = {
        { 1, 5, 9, 13, 17 },
        { 2, 8, 14, 20, 26, 32 },
        { 3, 11, 19, 27 },
    };
    const llama_token last_toks[3] = { 21, 38, 35 };

    // Reference: independent single-sequence DFlash drafts.
    std::vector<llama_tokens> ref_drafts(3);
    for (int s = 0; s < 3; ++s) {
        llama_context_params tc = llama_context_default_params();
        tc.n_ctx = 128; tc.n_batch = 64; tc.n_ubatch = 64; tc.n_seq_max = 1;
        tc.n_threads = 2; tc.n_threads_batch = 2;
        llama_context * tgt_ctx = llama_init_from_model(tgt_model, tc);
        GGML_ASSERT(tgt_ctx != nullptr);

        common_params_speculative sp;
        sp.type             = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
        sp.draft.model      = dft_model;
        sp.draft.n_max      = kBlockSize - 1;
        sp.draft.n_min      = 1;
        sp.draft.p_min      = 0.0f;
        sp.draft.cparams    = llama_context_default_params();
        sp.draft.cparams.n_ctx     = 128;
        sp.draft.cparams.n_batch   = 64;
        sp.draft.cparams.n_ubatch  = 64;
        sp.draft.cparams.n_seq_max = 1;
        sp.draft.cparams.n_threads = 2;
        sp.draft.cparams.n_threads_batch = 2;
        sp.draft.cparams.ctx_other = tgt_ctx;

        common_speculative * spec = common_speculative_init(sp, tgt_ctx);
        GGML_ASSERT(spec != nullptr);

        llama_batch batch = llama_batch_init((int32_t) prompts[s].size(), 0, 1);
        for (size_t i = 0; i < prompts[s].size(); ++i) {
            common_batch_add(batch, prompts[s][i], (llama_pos) i, { 0 }, i + 1 == prompts[s].size());
        }
        GGML_ASSERT(llama_decode(tgt_ctx, batch) == 0);
        GGML_ASSERT(common_speculative_process(spec, batch, 0));

        ref_drafts[s] = common_speculative_draft(
            spec, sp, prompts[s], last_toks[s], nullptr, kBlockSize - 1, nullptr, (llama_pos) prompts[s].size());
        GGML_ASSERT(ref_drafts[s].size() == (size_t) (kBlockSize - 1));

        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
    }

    // Batched: one shared 3-slot target context + one shared 3-slot paired DFlash context.
    {
        llama_context_params tc = llama_context_default_params();
        tc.n_ctx = 384; tc.n_batch = 64; tc.n_ubatch = 64; tc.n_seq_max = 3;
        tc.n_threads = 2; tc.n_threads_batch = 2;
        llama_context * tgt_ctx = llama_init_from_model(tgt_model, tc);
        GGML_ASSERT(tgt_ctx != nullptr);

        common_params_speculative sp;
        sp.type             = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
        sp.draft.model      = dft_model;
        sp.draft.n_max      = kBlockSize - 1;
        sp.draft.n_min      = 1;
        sp.draft.p_min      = 0.0f;
        sp.draft.cparams    = llama_context_default_params();
        sp.draft.cparams.n_ctx     = 384;
        sp.draft.cparams.n_batch   = 64;
        sp.draft.cparams.n_ubatch  = 64;
        sp.draft.cparams.n_seq_max = 3;
        sp.draft.cparams.n_threads = 2;
        sp.draft.cparams.n_threads_batch = 2;
        sp.draft.cparams.ctx_other = tgt_ctx;

        common_speculative * spec = common_speculative_init(sp, tgt_ctx);
        GGML_ASSERT(spec != nullptr);

        int32_t total_toks = 0;
        for (const auto & pr : prompts) { total_toks += (int32_t) pr.size(); }
        llama_batch batch = llama_batch_init(total_toks, 0, 1);
        for (int s = 0; s < 3; ++s) {
            for (size_t i = 0; i < prompts[s].size(); ++i) {
                common_batch_add(batch, prompts[s][i], (llama_pos) i, { s }, i + 1 == prompts[s].size());
            }
        }
        GGML_ASSERT(llama_decode(tgt_ctx, batch) == 0);
        GGML_ASSERT(common_speculative_process_batch(spec, batch));

        // 1. Multi-slot parity against independent single-sequence drafts.
        std::vector<common_speculative_batch_req> reqs(3);
        for (int s = 0; s < 3; ++s) {
            reqs[s].seq_id  = s;
            reqs[s].id_last = last_toks[s];
            reqs[s].pos0    = (llama_pos) prompts[s].size();
            reqs[s].n_draft = kBlockSize - 1;
        }
        auto got = common_speculative_draft_batch(spec, sp, reqs);
        GGML_ASSERT(got.size() == 3);
        for (int s = 0; s < 3; ++s) {
            if (got[s] != ref_drafts[s]) {
                std::fprintf(stderr, "[%s] seq %d batched draft mismatch\n", tag, s);
                std::abort();
            }
        }

        // 2. Per-request p_min / n_min isolation + duplicate & out-of-range seq_id safety.
        std::vector<common_speculative_batch_req> mixed(5);
        mixed[0] = reqs[0]; mixed[0].has_p_min = true; mixed[0].p_min = 0.0f; mixed[0].n_min = 1;
        mixed[1] = reqs[1]; mixed[1].has_p_min = true; mixed[1].p_min = 1.0f; mixed[1].n_min = 1; // prunes to empty
        mixed[2] = reqs[0]; // duplicate seq_id 0 -> must be skipped safely
        mixed[3] = reqs[2]; mixed[3].seq_id = 99; // out-of-range -> must be skipped safely
        mixed[4] = reqs[2]; mixed[4].has_p_min = true; mixed[4].p_min = 0.0f; mixed[4].n_min = 1;
        auto got_mix = common_speculative_draft_batch(spec, sp, mixed);
        GGML_ASSERT(got_mix.size() == 5);
        GGML_ASSERT(got_mix[0] == ref_drafts[0]);
        GGML_ASSERT(got_mix[1].empty());
        GGML_ASSERT(got_mix[2].empty());
        GGML_ASSERT(got_mix[3].empty());
        GGML_ASSERT(got_mix[4] == ref_drafts[2]);

        // 3. clear_seq(1) removes only seq 1 while keeping seq 0 and seq 2 intact.
        common_speculative_clear_seq(spec, 1);
        auto got_after_clear = common_speculative_draft_batch(spec, sp, reqs);
        GGML_ASSERT(got_after_clear.size() == 3);
        GGML_ASSERT(got_after_clear[0] == ref_drafts[0]);
        GGML_ASSERT(got_after_clear[1].empty());
        GGML_ASSERT(got_after_clear[2] == ref_drafts[2]);

        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
    }

    llama_model_free(dft_model);
    llama_model_free(tgt_model);
    std::printf("[%s] PASS (batched-parity-3seq, per-req-pmin, dup/oob-seqid, clear-seq-isolation)\n", tag);
}

} // namespace

int main() {
    llama_backend_init();

    temp_dir_guard guard;
    guard.dir = std::filesystem::temp_directory_path() / "inferssd-test-spec-batched-dflash2";
    std::filesystem::create_directories(guard.dir);
    const auto tgt_path = guard.dir / "mg.gguf";
    const auto dft_path = guard.dir / "dflash2.gguf";
    write_muse_glimmer_target(tgt_path);
    write_dflash2_draft(dft_path);

    run_for_device(tgt_path, dft_path, 0, "cpu");

    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            has_gpu = true;
            break;
        }
    }
    if (has_gpu) {
        run_for_device(tgt_path, dft_path, 99, "gpu");
    }

    llama_backend_free();
    return 0;
}
