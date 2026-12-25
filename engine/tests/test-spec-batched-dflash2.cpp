// Regression tests for shared multi-slot batched DFlash2 drafting:
// - DFlash2 selector fixture with explicit common_speculative_paired_type == DFLASH2 assertion (N1)
// - common_speculative_process_batch + common_speculative_draft_batch vs single-seq parity
// - common_speculative_clear_seq isolation across concurrent sequences
// - per-request p_min (with p_min_explicit=true) & varied n_min / n_draft isolation in one draft_batch
// - duplicate and out-of-range seq_id handling

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr int32_t kVocab         = 64;
constexpr int32_t kMaskToken     = 63;
constexpr int32_t kEosToken      = 62;
constexpr int32_t kEmbd          = 64;
constexpr int32_t kHead          = 2;
constexpr int32_t kHeadK         = 32;
constexpr int32_t kFf            = 128;
constexpr int32_t kTgtLayers     = 2;
constexpr int32_t kDftLayers     = 2;
constexpr int32_t kBlockSize     = 4;
constexpr int32_t kSelectorRank  = 16;
constexpr int32_t kSelectorTopK  = 4;
constexpr int32_t kConvKernel    = 2;
constexpr int32_t kConvGroup     = 16;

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

void write_dflash2_drafter(const std::filesystem::path & path, bool all_swa = true) {
    gguf_builder b;
    b.rng = 0xfeedfacecafebeefULL;
    gguf_set_val_str(b.ctx, "general.architecture", "dflash");
    gguf_set_val_str(b.ctx, "general.name", all_swa ? "tiny-dflash2-batched" : "tiny-dflash2-mixed-swa");
    gguf_set_val_u32(b.ctx, "dflash.context_length", 256);
    gguf_set_val_u32(b.ctx, "dflash.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "dflash.block_count", kDftLayers);
    gguf_set_val_u32(b.ctx, "dflash.feed_forward_length", kFf);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count_kv", kHead);
    gguf_set_val_u32(b.ctx, "dflash.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "dflash.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "dflash.rope.freq_base", 1000000.0f);
    gguf_set_val_u32(b.ctx, "dflash.rope.dimension_count", kHeadK);
    gguf_set_val_u32(b.ctx, "dflash.block_size", kBlockSize);
    gguf_set_val_u32(b.ctx, "dflash.attention.sliding_window", 64);
    const int8_t swa_pat[kDftLayers] = { all_swa ? (int8_t) 1 : (int8_t) 0, 1 };
    gguf_set_arr_data(b.ctx, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, kDftLayers);
    const int32_t tgt_layers[2] = { 0, 1 };
    gguf_set_arr_data(b.ctx, "dflash.target_layers", GGUF_TYPE_INT32, tgt_layers, 2);

    // DFlash2 metadata (causal + grouped depthwise conv + selector head)
    gguf_set_val_bool(b.ctx, "dflash.attention.causal", true);
    gguf_set_val_u32(b.ctx, "dflash.conv_kernel_size", kConvKernel);
    gguf_set_val_u32(b.ctx, "dflash.conv_group_size", kConvGroup);
    gguf_set_val_u32(b.ctx, "dflash.selector_rank", kSelectorRank);
    gguf_set_val_u32(b.ctx, "dflash.selector_top_k", kSelectorTopK);
    gguf_set_val_f32(b.ctx, "dflash.logit_scale", 1.0f);
    add_shared_vocab(b.ctx);

    b.add_f32("selector_predecessor.weight", { kSelectorRank, kVocab }, 0.1f);
    b.add_f32("selector_successor.weight",   { kSelectorRank, kVocab }, 0.1f);
    b.add_f32("selector_hidden.weight",      { kEmbd, kSelectorRank },  0.1f);
    b.add_f32("fc.weight",                   { kEmbd * 2, kEmbd },      0.08f);
    b.add_f32("enc.output_norm.weight",      { kEmbd }, 0.02f, 1.0f);
    b.add_f32("output_norm.weight",          { kEmbd }, 0.02f, 1.0f);

    const int64_t groups = kEmbd / kConvGroup;
    const int64_t conv_proj_dim = 2 * kConvKernel * groups;
    for (int i = 0; i < kDftLayers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        b.add_f32(p + "attn_conv_base",        { kEmbd, kConvKernel, 2 }, 0.05f, 0.5f);
        b.add_f32(p + "attn_conv_proj.weight", { kEmbd, conv_proj_dim },  0.05f);
        b.add_f32(p + "ffn_conv_base",         { kEmbd, kConvKernel, 2 }, 0.05f, 0.5f);
        b.add_f32(p + "ffn_conv_proj.weight",  { kEmbd, conv_proj_dim },  0.05f);
        b.add_f32(p + "attn_norm.weight",      { kEmbd }, 0.02f, 1.0f);
        b.add_f32(p + "attn_q.weight",         { kEmbd, kHead * kHeadK }, 0.08f);
        b.add_f32(p + "attn_k.weight",         { kEmbd, kHead * kHeadK }, 0.08f);
        b.add_f32(p + "attn_v.weight",         { kEmbd, kHead * kHeadK }, 0.08f);
        b.add_f32(p + "attn_q_norm.weight",    { kHeadK }, 0.02f, 1.0f);
        b.add_f32(p + "attn_k_norm.weight",    { kHeadK }, 0.02f, 1.0f);
        b.add_f32(p + "attn_output.weight",    { kHead * kHeadK, kEmbd }, 0.08f);
        b.add_f32(p + "ffn_norm.weight",       { kEmbd }, 0.02f, 1.0f);
        b.add_f32(p + "ffn_gate.weight",       { kEmbd, kFf }, 0.08f);
        b.add_f32(p + "ffn_up.weight",         { kEmbd, kFf }, 0.08f);
        b.add_f32(p + "ffn_down.weight",       { kFf, kEmbd }, 0.08f);
    }
    GGML_ASSERT(b.write(path));
}

void run_for_device(const std::filesystem::path & tgt_path, const std::filesystem::path & dft_path, int32_t ngl, const char * label) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * tgt_model = llama_model_load_from_file(tgt_path.string().c_str(), mp);
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mp);
    GGML_ASSERT(tgt_model != nullptr && dft_model != nullptr);

    // N1: assert DFlash2 selector model is actually detected as DFLASH2 (not plain DFLASH).
    GGML_ASSERT(common_speculative_paired_type(dft_model) == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2);

    const std::vector<llama_tokens> prompts = {
        { 1, 5, 11, 17, 23, 29 },
        { 2, 7, 13, 19, 31, 37, 41 },
        { 3, 9, 15, 21, 27 },
    };
    const std::vector<llama_token> last_toks = { 33, 43, 29 };

    // Reference: single-sequence DFlash2 draft for each prompt independently.
    std::vector<llama_tokens> ref_drafts(prompts.size());
    for (size_t s = 0; s < prompts.size(); ++s) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
        cp.n_threads = 2; cp.n_threads_batch = 2;
        llama_context * ctx = llama_init_from_model(tgt_model, cp);
        GGML_ASSERT(ctx != nullptr);

        common_params_speculative sp;
        sp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.draft.model = dft_model;
        sp.draft.n_max = 3;
        sp.draft.n_min = 0;
        sp.draft.p_min = 0.0f;
        sp.draft.p_min_explicit = true;
        sp.draft.cparams = cp;
        common_speculative * spec = common_speculative_init(sp, ctx);
        GGML_ASSERT(spec != nullptr);

        llama_batch b = llama_batch_init((int32_t) prompts[s].size(), 0, 1);
        for (size_t i = 0; i < prompts[s].size(); ++i) {
            common_batch_add(b, prompts[s][i], (llama_pos) i, { 0 }, i + 1 == prompts[s].size());
        }
        GGML_ASSERT(llama_decode(ctx, b) == 0);
        GGML_ASSERT(common_speculative_process(spec, b, 0));
        ref_drafts[s] = common_speculative_draft(spec, sp, prompts[s], last_toks[s], nullptr, 3, nullptr, (llama_pos) prompts[s].size());
        GGML_ASSERT(ref_drafts[s].size() == 3);

        llama_batch_free(b);
        common_speculative_free(spec);
        llama_free(ctx);
    }

    // Batched multi-slot shared DFlash2 context (n_seq_max = 3).
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 768; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 3;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context * tgt_ctx = llama_init_from_model(tgt_model, cp);
    GGML_ASSERT(tgt_ctx != nullptr);

    common_params_speculative sp;
    sp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    sp.draft.model = dft_model;
    sp.draft.n_max = 3;
    sp.draft.n_min = 0;
    sp.draft.p_min = 0.0f;
    sp.draft.p_min_explicit = true;
    sp.draft.cparams = cp;
    common_speculative * spec = common_speculative_init(sp, tgt_ctx);
    GGML_ASSERT(spec != nullptr);

    // 1. Batched process + batched draft across 3 concurrent sequences matches single-seq parity.
    {
        llama_batch b = llama_batch_init(32, 0, 1);
        for (size_t s = 0; s < prompts.size(); ++s) {
            for (size_t i = 0; i < prompts[s].size(); ++i) {
                common_batch_add(b, prompts[s][i], (llama_pos) i, { (llama_seq_id) s }, i + 1 == prompts[s].size());
            }
        }
        GGML_ASSERT(llama_decode(tgt_ctx, b) == 0);
        GGML_ASSERT(common_speculative_process_batch(spec, b));
        llama_batch_free(b);

        std::vector<common_speculative_batch_req> reqs(3);
        for (size_t s = 0; s < 3; ++s) {
            reqs[s].seq_id         = (llama_seq_id) s;
            reqs[s].id_last        = last_toks[s];
            reqs[s].pos0           = (llama_pos) prompts[s].size();
            reqs[s].n_draft        = 3;
            reqs[s].n_min          = 0;
            reqs[s].p_min          = 0.0f;
            reqs[s].p_min_explicit = true;
            reqs[s].has_p_min      = true;
        }
        auto got = common_speculative_draft_batch(spec, sp, reqs);
        GGML_ASSERT(got.size() == 3);
        for (size_t s = 0; s < 3; ++s) {
            GGML_ASSERT(got[s] == ref_drafts[s]);
        }
    }

    // 2. Per-request p_min (with p_min_explicit=true), varied n_draft & varied n_min isolation in one batch:
    //    - seq 0: p_min=1.0 (explicit) -> pruned to empty
    //    - seq 1: n_draft=3, n_min=3, p_min=0.0 -> keeps all 3 tokens (must NOT be truncated by seq 2's n_draft=2!)
    //    - seq 2: n_draft=2, n_min=2, p_min=0.0 -> keeps exact 2-token prefix of ref_drafts[2]
    {
        std::vector<common_speculative_batch_req> reqs(3);
        reqs[0] = { 0, last_toks[0], (llama_pos) prompts[0].size(), 3, 0, 1.0f, true, true };
        reqs[1] = { 1, last_toks[1], (llama_pos) prompts[1].size(), 3, 3, 0.0f, true, true };
        reqs[2] = { 2, last_toks[2], (llama_pos) prompts[2].size(), 2, 2, 0.0f, true, true };
        auto got = common_speculative_draft_batch(spec, sp, reqs);
        GGML_ASSERT(got.size() == 3);
        GGML_ASSERT(got[0].empty());
        GGML_ASSERT(got[1] == ref_drafts[1]);
        GGML_ASSERT(got[2].size() == 2 && got[2][0] == ref_drafts[2][0] && got[2][1] == ref_drafts[2][1]);

        // Also verify n_min > n_draft drops ONLY that sequence while preserving peers.
        reqs[2].n_draft = 2;
        reqs[2].n_min   = 3;
        auto got2 = common_speculative_draft_batch(spec, sp, reqs);
        GGML_ASSERT(got2[0].empty());
        GGML_ASSERT(got2[1] == ref_drafts[1]);
        GGML_ASSERT(got2[2].empty());
    }

    // 3. Duplicate and out-of-range seq_id handling.
    {
        std::vector<common_speculative_batch_req> reqs = {
            { -1, last_toks[0], (llama_pos) prompts[0].size(), 3, 0, 0.0f, true, true },
            {  1, last_toks[1], (llama_pos) prompts[1].size(), 3, 0, 0.0f, true, true },
            {  1, last_toks[1], (llama_pos) prompts[1].size(), 3, 0, 0.0f, true, true },
            { 99, last_toks[2], (llama_pos) prompts[2].size(), 3, 0, 0.0f, true, true },
        };
        auto got = common_speculative_draft_batch(spec, sp, reqs);
        GGML_ASSERT(got.size() == 4);
        GGML_ASSERT(got[0].empty());
        GGML_ASSERT(got[1] == ref_drafts[1]);
        GGML_ASSERT(got[2].empty());
        GGML_ASSERT(got[3].empty());
    }

    // 4. common_speculative_clear_seq(spec, 1) clears ONLY seq 1 while preserving seq 0 & seq 2.
    {
        common_speculative_clear_seq(spec, 1);
        std::vector<common_speculative_batch_req> reqs(3);
        for (size_t s = 0; s < 3; ++s) {
            reqs[s] = { (llama_seq_id) s, last_toks[s], (llama_pos) prompts[s].size(), 3, 0, 0.0f, true, true };
        }
        auto got = common_speculative_draft_batch(spec, sp, reqs);
        GGML_ASSERT(got[0] == ref_drafts[0]);
        GGML_ASSERT(got[1].empty());
        GGML_ASSERT(got[2] == ref_drafts[2]);
    }

    common_speculative_free(spec);
    llama_free(tgt_ctx);
    // F8: Verify paired draft rebuild flag is captured independently of curr_impl and isolated
    // from subsequent drafts / ingests across deferred steps (both true->false and false->true).
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 2;
        cp.kv_unified = true;
        cp.n_threads = 2; cp.n_threads_batch = 2;
        llama_context * ctx = llama_init_from_model(tgt_model, cp);
        GGML_ASSERT(ctx != nullptr);

        common_params_speculative sp;
        sp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.draft.model = dft_model;
        sp.draft.n_max = 3;
        sp.draft.n_min = 0;
        sp.draft.p_min = 0.0f;
        sp.draft.cparams = cp;
        common_speculative * owner = common_speculative_init(sp, ctx);
        GGML_ASSERT(owner != nullptr);

        for (int32_t s = 0; s < 2; ++s) {
            const auto & pr = prompts[(size_t) s];
            llama_batch b = llama_batch_init((int32_t) pr.size(), 0, 1);
            for (size_t i = 0; i < pr.size(); ++i) {
                b.token[i] = pr[i]; b.pos[i] = (llama_pos) i;
                b.n_seq_id[i] = 1; b.seq_id[i][0] = s; b.logits[i] = (i + 1 == pr.size());
            }
            b.n_tokens = (int32_t) pr.size();
            GGML_ASSERT(llama_decode(ctx, b) == 0);
            GGML_ASSERT(common_speculative_process_batch(owner, b));
            llama_batch_free(b);
        }
        // Repeat a 1-token ingest on seq 0 four times so both ggml graph reuse and CUDA graph capture settle.
        for (int r = 0; r < 4; ++r) {
            llama_batch b = llama_batch_init(1, 0, 1);
            b.n_tokens = 1;
            b.token[0] = (llama_token) (10 + r);
            b.pos[0] = (llama_pos) (prompts[0].size() + r);
            b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
            GGML_ASSERT(llama_decode(ctx, b) == 0);
            GGML_ASSERT(common_speculative_process_batch(owner, b));
            llama_batch_free(b);
        }
        GGML_ASSERT(!common_speculative_last_process_graph_rebuilt(owner));

        // 1-slot draft (fresh shape, owner->curr_impl still null!) rebuilds -> true,
        // repeated 1-slot draft reuses -> false, then 2-slot draft (new shape) rebuilds -> true,
        // and repeated 2-slot draft reuses -> false.
        std::vector<common_speculative_batch_req> req1(1);
        req1[0] = { 0, last_toks[0], (llama_pos) (prompts[0].size() + 4), 3, 0, 0.0f, true, true };
        std::vector<common_speculative_batch_req> req2(2);
        req2[0] = { 0, last_toks[0], (llama_pos) (prompts[0].size() + 4), 2, 0, 0.0f, true, true };
        req2[1] = { 1, last_toks[1], (llama_pos) prompts[1].size(),       2, 0, 0.0f, true, true };

        auto d1_first = common_speculative_draft_batch(owner, sp, req1);
        GGML_ASSERT(d1_first.size() == 1 && d1_first[0].size() == 3);
        GGML_ASSERT(common_speculative_last_paired_draft_graph_rebuilt(owner));
        GGML_ASSERT(!common_speculative_last_process_graph_rebuilt(owner));

        bool saved_false = true;
        for (int r = 0; r < 3; ++r) {
            auto d1_reuse = common_speculative_draft_batch(owner, sp, req1);
            GGML_ASSERT(d1_reuse == d1_first);
            saved_false = common_speculative_last_paired_draft_graph_rebuilt(owner);
            if (!saved_false) { break; }
        }
        GGML_ASSERT(!saved_false);

        auto d2_first = common_speculative_draft_batch(owner, sp, req2);
        GGML_ASSERT(d2_first.size() == 2 && d2_first[0].size() == 2 && d2_first[1].size() == 2);
        const bool saved_true = common_speculative_last_paired_draft_graph_rebuilt(owner);
        GGML_ASSERT(saved_true);

        bool d2_settled = true;
        for (int r = 0; r < 3; ++r) {
            auto d2_reuse = common_speculative_draft_batch(owner, sp, req2);
            GGML_ASSERT(d2_reuse == d2_first);
            d2_settled = common_speculative_last_paired_draft_graph_rebuilt(owner);
            if (!d2_settled) { break; }
        }
        GGML_ASSERT(!d2_settled);

        // Verify adaptive timing filter respects each deferred slot's saved flag regardless of live flag flips.
        common_speculative_adapt a_saved_true, a_saved_false;
        a_saved_true.warm_high_first = false;
        a_saved_false.warm_high_first = false;
        a_saved_true.on_block(1, 1, 2.0, /*graph_rebuilt=*/false, 1.0);
        a_saved_false.on_block(1, 1, 2.0, /*graph_rebuilt=*/false, 1.0);
        a_saved_true.on_block(1, 1, 2.0, saved_true, 1.0);
        a_saved_false.on_block(1, 1, 2.0, saved_false, 1.0);
        GGML_ASSERT(a_saved_true.cn_len[1] == 2 && a_saved_true.c_len[1] == 0);
        GGML_ASSERT(a_saved_false.cn_len[1] == 2 && a_saved_false.c_len[1] == 1);
        std::printf("[PASS] %s F8 paired draft rebuild-flag isolation\n", label);

        common_speculative_free(owner);
        llama_free(ctx);
    }

    llama_model_free(dft_model);
    llama_model_free(tgt_model);

    std::printf("[%s] PASS (DFlash2-selector-detect, batched-parity-3seq, per-req-pmin-explicit, varied-nmin/ndraft, dup/oob-seqid, clear-seq-isolation)\n", label);
}

// Regression tests for device-tap API boundary (F4) and mixed-window horizon growth mid-ingest (F3):
// 1. Direct llama_decode_dflash_device_taps() must reject multi-sequence, null-token, and oversized
//    batches with -100 before mutating draft memory.
// 2. A mixed-window DFlash2 drafter (1 non-SWA + 1 SWA layer) crossing its reserve horizon during
//    llama_decode_dflash_device_taps() must still reserve BOTH its token draft graph and its ingest
//    graph, and match host-staged drafting after horizon growth.
void run_device_tap_contract_and_horizon_tests(
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_mixed_path,
        int32_t ngl,
        const char * label) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * tgt_model = llama_model_load_from_file(tgt_path.string().c_str(), mp);
    llama_model * dft_model = llama_model_load_from_file(dft_mixed_path.string().c_str(), mp);
    GGML_ASSERT(tgt_model != nullptr && dft_model != nullptr);

    const int32_t tap_lids[2] = { 0, 1 };

    // F4: Direct API boundary enforcement (multi-seq 0,1,0 on non-unified draft, null token, n_tokens > n_ubatch).
    {
        llama_context_params tcp = llama_context_default_params();
        tcp.n_ctx = 256; tcp.n_batch = 32; tcp.n_ubatch = 32;
        tcp.n_seq_max = 2; tcp.kv_unified = true; tcp.n_threads = 2; tcp.n_threads_batch = 2;
        llama_context * tgt = llama_init_from_model(tgt_model, tcp);
        GGML_ASSERT(tgt != nullptr);
        llama_set_embeddings_layer_inp(tgt, 0, true);
        llama_set_embeddings_layer_inp(tgt, 1, true);
        llama_set_embeddings_layer_inp_lazy(tgt, true);

        llama_context_params dcp = llama_context_default_params();
        dcp.n_ctx = 256; dcp.n_batch = 16; dcp.n_ubatch = 16;
        dcp.n_seq_max = 2; dcp.kv_unified = false; dcp.n_threads = 2; dcp.n_threads_batch = 2;
        dcp.ctx_other = tgt;
        llama_context * dft = llama_init_from_model(dft_model, dcp);
        GGML_ASSERT(dft != nullptr);
        llama_set_causal_attn(dft, true);
        llama_set_embeddings_nextn(dft, true, false);
        const bool can_dev = llama_dflash_can_use_device_taps(dft, tgt);
        if (can_dev) {
            llama_set_dflash_device_taps(dft, true);
        }
        GGML_ASSERT(llama_prepare_speculative(dft, 0));

        // Decode 3 rows (seqs 0, 1, 0) in one unified target batch.
        llama_batch tb = llama_batch_init(3, 0, 1);
        common_batch_add(tb, 1, 0, { 0 }, false);
        common_batch_add(tb, 2, 0, { 1 }, false);
        common_batch_add(tb, 3, 1, { 0 }, true);
        GGML_ASSERT(llama_decode(tgt, tb) == 0);

        // Multi-seq 0,1,0 must be rejected with -100 before touching draft KV.
        const int32_t rc_multi = llama_decode_dflash_device_taps(dft, tgt, tb, tap_lids, 2);
        GGML_ASSERT(rc_multi == -100);
        llama_memory_t dmem = llama_get_memory(dft);
        GGML_ASSERT(llama_memory_seq_pos_max(dmem, 0) == -1);
        GGML_ASSERT(llama_memory_seq_pos_max(dmem, 1) == -1);

        // Embedding batch (token == nullptr) must be rejected with -100.
        std::vector<float> dummy_embd((size_t) 3 * kEmbd, 0.0f);
        llama_batch eb = llama_batch_init(3, 0, 1);
        llama_token * saved_tok = eb.token;
        eb.token = nullptr;
        eb.embd = dummy_embd.data();
        eb.n_tokens = 3;
        for (int i = 0; i < 3; ++i) {
            eb.pos[i] = i; eb.n_seq_id[i] = 1; eb.seq_id[i][0] = 0; eb.logits[i] = 0;
        }
        GGML_ASSERT(llama_decode_dflash_device_taps(dft, tgt, eb, tap_lids, 2) == -100);
        eb.token = saved_tok;
        eb.embd = nullptr;
        llama_batch_free(eb);

        // Oversized n_tokens > draft n_ubatch must be rejected with -100.
        llama_batch big = llama_batch_init(17, 0, 1);
        for (int i = 0; i < 17; ++i) {
            common_batch_add(big, 1, i, { 0 }, false);
        }
        GGML_ASSERT(llama_decode_dflash_device_taps(dft, tgt, big, tap_lids, 2) == -100);
        llama_batch_free(big);
        llama_batch_free(tb);
        llama_free(dft);
        llama_free(tgt);
        std::printf("[PASS] %s F4 device-tap API boundary contract\n", label);
    }

    // F3: Mixed-window DFlash2 crossing its reserve horizon during llama_decode_dflash_device_taps().
    {
        auto run_mixed_horizon = [&](bool enable_dev_taps) -> std::vector<llama_token> {
            llama_context_params tcp = llama_context_default_params();
            tcp.n_ctx = 256; tcp.n_batch = 32; tcp.n_ubatch = 32;
            tcp.n_seq_max = 1; tcp.n_threads = 2; tcp.n_threads_batch = 2;
            llama_context * tgt = llama_init_from_model(tgt_model, tcp);
            GGML_ASSERT(tgt != nullptr);
            llama_set_embeddings_layer_inp(tgt, 0, true);
            llama_set_embeddings_layer_inp(tgt, 1, true);
            llama_set_embeddings_layer_inp_lazy(tgt, enable_dev_taps);

            llama_context_params dcp = llama_context_default_params();
            dcp.n_ctx = 256; dcp.n_batch = 32; dcp.n_ubatch = 32;
            dcp.n_seq_max = 1; dcp.n_threads = 2; dcp.n_threads_batch = 2;
            dcp.ctx_other = tgt;
            llama_context * dft = llama_init_from_model(dft_model, dcp);
            GGML_ASSERT(dft != nullptr);
            llama_set_causal_attn(dft, true);
            llama_set_embeddings_nextn(dft, true, false);
            const bool use_dev = enable_dev_taps && llama_dflash_can_use_device_taps(dft, tgt);
            if (use_dev) {
                llama_set_dflash_device_taps(dft, true);
            }
            GGML_ASSERT(llama_prepare_speculative(dft, 0));

            auto ingest_chunk = [&](int pos_start, int count) {
                llama_batch tb = llama_batch_init(count, 0, 1);
                for (int i = 0; i < count; ++i) {
                    common_batch_add(tb, (llama_token) ((pos_start + i) % 50 + 1), pos_start + i, { 0 }, i + 1 == count);
                }
                GGML_ASSERT(llama_decode(tgt, tb) == 0);
                if (use_dev) {
                    llama_batch db = llama_batch_init(count, 0, 1);
                    for (int i = 0; i < count; ++i) {
                        common_batch_add(db, 0, pos_start + i, { 0 }, false);
                    }
                    GGML_ASSERT(llama_decode_dflash_device_taps(dft, tgt, db, tap_lids, 2) == 0);
                    llama_batch_free(db);
                } else {
                    llama_synchronize(tgt);
                    const float * t0 = llama_get_embeddings_layer_inp(tgt, 0);
                    const float * t1 = llama_get_embeddings_layer_inp(tgt, 1);
                    GGML_ASSERT(t0 != nullptr && t1 != nullptr);
                    llama_batch eb = llama_batch_init(count, kEmbd * 2, 1);
                    eb.n_tokens = count;
                    for (int i = 0; i < count; ++i) {
                        eb.pos[i] = pos_start + i;
                        eb.n_seq_id[i] = 1;
                        eb.seq_id[i][0] = 0;
                        eb.logits[i] = 0;
                        float * dst = eb.embd + (size_t) i * (kEmbd * 2);
                        std::memcpy(dst,         t0 + (size_t) i * kEmbd, kEmbd * sizeof(float));
                        std::memcpy(dst + kEmbd, t1 + (size_t) i * kEmbd, kEmbd * sizeof(float));
                    }
                    GGML_ASSERT(llama_decode(dft, eb) == 0);
                    llama_batch_free(eb);
                }
                llama_batch_free(tb);
            };

            // Chunk 1 (pos 0..23): within initial reserve horizon 32.
            ingest_chunk(0, 24);
            // Chunk 2 (pos 24..47): crosses reserve horizon 32 -> 64 during active device-tap ingest!
            ingest_chunk(24, 24);

            // Draft a 4-token noise block immediately after horizon growth (exercises token draft graph).
            auto draft_block = [&](int pos_base, llama_token anchor) -> std::vector<llama_token> {
                llama_batch nb = llama_batch_init(kBlockSize, 0, 1);
                for (int i = 0; i < kBlockSize; ++i) {
                    common_batch_add(nb, i == 0 ? anchor : kMaskToken, pos_base + i, { 0 }, i > 0);
                }
                GGML_ASSERT(llama_decode(dft, nb) == 0);
                std::vector<llama_token> out;
                for (int i = 1; i < kBlockSize; ++i) {
                    const float * logits = llama_get_logits_ith(dft, i);
                    GGML_ASSERT(logits != nullptr);
                    llama_token best = 0;
                    for (int v = 1; v < kVocab; ++v) {
                        if (logits[v] > logits[best]) { best = v; }
                    }
                    out.push_back(best);
                }
                llama_batch_free(nb);
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(dft), 0, pos_base, -1));
                return out;
            };

            std::vector<llama_token> d1 = draft_block(48, 7);
            // Chunk 3 (pos 48..49): confirm device-tap ingest still works cleanly after token draft.
            ingest_chunk(48, 2);
            std::vector<llama_token> d2 = draft_block(50, 9);
            d1.insert(d1.end(), d2.begin(), d2.end());

            llama_free(dft);
            llama_free(tgt);
            return d1;
        };

        const auto host_drafts = run_mixed_horizon(false);
        const auto dev_drafts  = run_mixed_horizon(true);
        GGML_ASSERT(host_drafts == dev_drafts);
        std::printf("[PASS] %s F3 mixed-window horizon growth mid-ingest + draft parity\n", label);
    }

    llama_model_free(dft_model);
    llama_model_free(tgt_model);
}

} // namespace

int main() {
    ggml_backend_load_all();
    temp_dir_guard guard;
    guard.dir = std::filesystem::temp_directory_path() / "test-spec-batched-dflash2";
    std::error_code ec;
    std::filesystem::remove_all(guard.dir, ec);
    std::filesystem::create_directories(guard.dir, ec);

    const auto tgt_path       = guard.dir / "tiny-mg.gguf";
    const auto dft_path       = guard.dir / "tiny-dflash2.gguf";
    const auto dft_mixed_path = guard.dir / "tiny-dflash2-mixed.gguf";
    write_muse_glimmer_target(tgt_path);
    write_dflash2_drafter(dft_path, true);
    write_dflash2_drafter(dft_mixed_path, false);

    run_for_device(tgt_path, dft_path, 0, "cpu");
    run_device_tap_contract_and_horizon_tests(tgt_path, dft_mixed_path, 0, "cpu");

    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto t = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            has_gpu = true;
            break;
        }
    }
    if (has_gpu) {
        run_for_device(tgt_path, dft_path, 99, "gpu");
        run_device_tap_contract_and_horizon_tests(tgt_path, dft_mixed_path, 99, "gpu");
    }
    return 0;
}
