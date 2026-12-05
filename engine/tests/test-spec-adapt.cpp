// SPDX-License-Identifier: Apache-2.0
// The draft length common_speculative_adapt picks from the costs it measures,
// plus MTP draft p_min / fast-argmax / graph-rebuild tracking regressions.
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
#include <random>
#include <string>
#include <vector>

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

namespace {

constexpr int32_t kMtpVocab      = 64;
constexpr int32_t kMtpEosToken   = 62;
constexpr int32_t kMtpEmbd       = 64;
constexpr int32_t kMtpBaseLayers = 4; // 3 GDN recurrent + 1 QSA full-attention
constexpr int32_t kMtpHeadK      = 32;
constexpr int32_t kMtpHead       = 2;
constexpr int32_t kMtpHeadKv     = 2;
constexpr int32_t kMtpHcMult     = 4;
constexpr int32_t kMtpHcLowRank  = 16;
constexpr int32_t kMtpExperts    = 4;
constexpr int32_t kMtpExpertUsed = 2;
constexpr int32_t kMtpFfExp      = 32;
constexpr int32_t kMtpFfShexp    = 32;
constexpr int32_t kMtpSsmConv    = 4;
constexpr int32_t kMtpSsmState   = 16;
constexpr int32_t kMtpSsmGroups  = 2;
constexpr int32_t kMtpSsmDtRank  = 4;
constexpr int32_t kMtpIdxHead    = 2;
constexpr int32_t kMtpIdxDim     = 32;
constexpr int32_t kMtpIdxTopK    = 8;

struct mtp_gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x123456789abcdef0ULL;

    mtp_gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
        gctx = ggml_init(gp);
    }

    ~mtp_gguf_builder() {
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
        for (int64_t d : dims) {
            ne[n_dims++] = d;
        }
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

bool write_tiny_qwen4exp_mtp_gguf(const std::filesystem::path & path) {
    mtp_gguf_builder b;
    const uint32_t n_block = kMtpBaseLayers + 1; // 4 base + 1 NextN MTP layer

    gguf_set_val_str(b.ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.ctx, "general.name", "tiny-qwen4exp-mtp");
    gguf_set_val_u32(b.ctx, "qwen4exp.context_length", 128);
    gguf_set_val_u32(b.ctx, "qwen4exp.embedding_length", kMtpEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.block_count", n_block);
    gguf_set_val_u32(b.ctx, "qwen4exp.nextn_predict_layers", 1);
    gguf_set_val_u32(b.ctx, "qwen4exp.feed_forward_length", kMtpEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_count", kMtpExperts);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_used_count", kMtpExpertUsed);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_feed_forward_length", kMtpFfExp);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_shared_feed_forward_length", kMtpFfShexp);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count", kMtpHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count_kv", kMtpHeadKv);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.key_length", kMtpHeadK);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.value_length", kMtpHeadK);
    gguf_set_val_f32(b.ctx, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "qwen4exp.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "qwen4exp.rope.dimension_count", kMtpHeadK);
    const int32_t rope_sections[4] = { 8, 8, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.full_attention_interval", 4);
    const uint8_t recurrent_layers[5] = { 1, 1, 1, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent_layers, n_block);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.conv_kernel", kMtpSsmConv);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.inner_size", kMtpSsmState * kMtpSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.state_size", kMtpSsmState);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.time_step_rank", kMtpSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.group_count", kMtpSsmGroups);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.count", kMtpHcMult);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.low_rank", kMtpHcLowRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.head_count", kMtpIdxHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.key_length", kMtpIdxDim);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.top_k", kMtpIdxTopK);

    std::vector<std::string> token_storage;
    token_storage.reserve(kMtpVocab);
    std::vector<const char *> tokens;
    tokens.reserve(kMtpVocab);
    std::vector<int32_t> types;
    types.reserve(kMtpVocab);
    for (int i = 0; i < kMtpVocab; ++i) {
        if (i == kMtpEosToken) {
            token_storage.push_back("<|im_end|>");
            types.push_back(3);
        } else {
            token_storage.push_back("t" + std::to_string(i));
            types.push_back(1);
        }
    }
    for (const auto & s : token_storage) {
        tokens.push_back(s.c_str());
    }
    const char * merges[] = { "t 0" };
    gguf_set_val_str(b.ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(b.ctx, "tokenizer.ggml.pre", "qwen4");
    gguf_set_arr_str(b.ctx, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(b.ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(b.ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.eos_token_id", (uint32_t) kMtpEosToken);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.padding_token_id", (uint32_t) kMtpEosToken);
    gguf_set_val_bool(b.ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(b.ctx, "tokenizer.ggml.add_eos_token", false);

    const int64_t hc_dim = (int64_t) kMtpHcMult * kMtpEmbd;
    b.add_f32("token_embd.weight",     { kMtpEmbd, kMtpVocab }, 0.25f);
    b.add_f32("output.weight",         { kMtpEmbd, kMtpVocab }, 0.25f);
    b.add_f32("output_hc_norm.weight", { hc_dim },              0.02f, 1.0f);
    b.add_f32("output_hc_down.weight", { hc_dim, kMtpHcLowRank }, 0.08f);
    b.add_f32("output_hc_up.weight",   { kMtpHcLowRank, hc_dim }, 0.08f);

    const int64_t key_dim   = (int64_t) kMtpSsmState * kMtpSsmGroups;
    const int64_t value_dim = (int64_t) kMtpSsmState * kMtpSsmDtRank;
    const int64_t conv_dim  = key_dim * 2 + value_dim;

    for (uint32_t il = 0; il < n_block; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "hc_attn_norm.weight",   { hc_dim },                0.02f, 1.0f);
        b.add_f32(p + "hc_attn_down.weight",   { hc_dim, kMtpHcLowRank }, 0.08f);
        b.add_f32(p + "hc_attn_up.weight",     { kMtpHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_attn_inject.weight", { hc_dim, kMtpHcMult },    0.05f);
        b.add_f32(p + "hc_ffn_norm.weight",    { hc_dim },                0.02f, 1.0f);
        b.add_f32(p + "hc_ffn_down.weight",    { hc_dim, kMtpHcLowRank }, 0.08f);
        b.add_f32(p + "hc_ffn_up.weight",      { kMtpHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_ffn_inject.weight",  { hc_dim, kMtpHcMult },    0.05f);

        if (recurrent_layers[il]) {
            b.add_f32(p + "attn_qkv.weight",   { kMtpEmbd, conv_dim },     0.08f);
            b.add_f32(p + "attn_gate.weight",  { kMtpEmbd, value_dim },    0.08f);
            b.add_f32(p + "ssm_conv1d.weight", { kMtpSsmConv, conv_dim },  0.1f);
            b.add_f32(p + "ssm_dt.bias",       { kMtpSsmDtRank },          0.05f, -0.5f);
            b.add_f32(p + "ssm_a",             { kMtpSsmDtRank },          0.05f, -0.5f);
            b.add_f32(p + "ssm_beta.weight",   { kMtpEmbd, kMtpSsmDtRank }, 0.08f);
            b.add_f32(p + "ssm_alpha.weight",  { kMtpEmbd, kMtpSsmDtRank }, 0.08f);
            b.add_f32(p + "ssm_norm.weight",   { kMtpSsmState },           0.02f, 1.0f);
            b.add_f32(p + "ssm_out.weight",    { value_dim, kMtpEmbd },    0.08f);
        } else {
            b.add_f32(p + "attn_q.weight",         { kMtpEmbd, kMtpHeadK * kMtpHead * 2 }, 0.08f);
            b.add_f32(p + "attn_k.weight",         { kMtpEmbd, kMtpHeadK * kMtpHeadKv },   0.08f);
            b.add_f32(p + "attn_v.weight",         { kMtpEmbd, kMtpHeadK * kMtpHeadKv },   0.08f);
            b.add_f32(p + "attn_output.weight",    { kMtpHeadK * kMtpHead, kMtpEmbd },     0.08f);
            b.add_f32(p + "attn_q_norm.weight",    { kMtpHeadK },                          0.02f, 1.0f);
            b.add_f32(p + "attn_k_norm.weight",    { kMtpHeadK },                          0.02f, 1.0f);
            b.add_f32(p + "indexer.q_proj.weight", { kMtpEmbd, kMtpIdxHead * kMtpIdxDim }, 0.08f);
            b.add_f32(p + "indexer.k_proj.weight", { kMtpEmbd, kMtpIdxDim },               0.08f);
            b.add_f32(p + "indexer.q_norm.weight", { kMtpIdxDim },                         0.02f, 1.0f);
            b.add_f32(p + "indexer.k_norm.weight", { kMtpIdxDim },                         0.02f, 1.0f);
        }

        if (il >= kMtpBaseLayers) {
            b.add_f32(p + "nextn.eh_proj.weight",      { 2 * kMtpEmbd, kMtpEmbd },    0.08f);
            b.add_f32(p + "nextn.enorm.weight",        { kMtpEmbd },                  0.02f, 1.0f);
            b.add_f32(p + "nextn.hnorm.weight",        { hc_dim },                    0.02f, 1.0f);
            b.add_f32(p + "nextn.hc_head_norm.weight", { hc_dim },                    0.02f, 1.0f);
            b.add_f32(p + "nextn.hc_head_down.weight", { hc_dim, kMtpHcLowRank },     0.08f);
            b.add_f32(p + "nextn.hc_head_up.weight",   { kMtpHcLowRank, hc_dim },     0.08f);
        }

        b.add_f32(p + "ffn_gate_inp.weight",       { kMtpEmbd, kMtpExperts },           0.1f);
        b.add_f32(p + "ffn_gate_exps.weight",      { kMtpEmbd, kMtpFfExp, kMtpExperts }, 0.08f);
        b.add_f32(p + "ffn_up_exps.weight",        { kMtpEmbd, kMtpFfExp, kMtpExperts }, 0.08f);
        b.add_f32(p + "ffn_down_exps.weight",      { kMtpFfExp, kMtpEmbd, kMtpExperts }, 0.08f);
        b.add_f32(p + "ffn_gate_inp_shexp.weight", { kMtpEmbd },                        0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight",     { kMtpEmbd, kMtpFfShexp },           0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",       { kMtpEmbd, kMtpFfShexp },           0.08f);
        b.add_f32(p + "ffn_down_shexp.weight",     { kMtpFfShexp, kMtpEmbd },           0.08f);
    }

    return b.write(path);
}

void test_draft_mtp_p_min_and_fast_step() {
    const auto work = std::filesystem::temp_directory_path() /
            ("inferssd-test-mtp-spec-" + std::to_string(std::random_device{}()));
    require(std::filesystem::create_directories(work), "create temp dir for MTP test");
    struct cleanup {
        std::filesystem::path dir;
        ~cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } guard{work};

    const auto model_path = work / "tiny-qwen4exp-mtp.gguf";
    require(write_tiny_qwen4exp_mtp_gguf(model_path), "write synthetic qwen4exp MTP GGUF");

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.mtp = true;
    llama_model * model = llama_model_load_from_file(model_path.string().c_str(), mparams);
    require(model != nullptr, "load synthetic qwen4exp MTP model");
    require(llama_model_has_mtp(model), "synthetic model exposes MTP head");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 64;
    cparams.n_ubatch = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = 4;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    require(ctx != nullptr, "create MTP llama_context");

    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    sparams.draft.n_max = 3;
    sparams.draft.n_min = 0;
    sparams.draft.p_min = 0.75f;          // generic default
    sparams.draft.p_min_explicit = false; // NOT explicitly requested

    common_speculative * spec = common_speculative_init(sparams, ctx);
    require(spec != nullptr, "init draft_mtp speculative state");

    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29 };
    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    require(llama_decode(ctx, batch) == 0, "prompt decode");
    require(common_speculative_process(spec, batch, 0), "process target hidden states for MTP");

    const float * tgt_logits = llama_get_logits_ith(ctx, (int32_t) prompt.size() - 1);
    require(tgt_logits != nullptr, "target logits present");
    const llama_token id_last = (llama_token) (std::max_element(tgt_logits, tgt_logits + kMtpVocab) - tgt_logits);
    const float * h0_ptr = llama_get_embeddings_nextn_ith(ctx, (int32_t) prompt.size() - 1);
    require(h0_ptr != nullptr, "target nextn hidden state present");
    const int32_t n_embd_h = llama_model_n_embd_h(model);
    const std::vector<float> h0_saved(h0_ptr, h0_ptr + n_embd_h);

    // 1. Default p_min=0.75 with p_min_explicit=false must NOT prune MTP drafts (effective p_min=0.0).
    // Also verify first MTP draft reports graph_rebuilt=true, while a repeated draft at the same shape reuses it.
    const llama_tokens draft_default = common_speculative_draft(spec, sparams, prompt, id_last);
    require(draft_default.size() == 3, "draft_mtp default p_min_explicit=false drafts full n_max=3 tokens");
    require(common_speculative_last_graph_rebuilt(spec), "first MTP draft step builds graph");

    const llama_tokens draft_reused = common_speculative_draft(spec, sparams, prompt, id_last);
    require(draft_reused == draft_default, "repeated MTP draft produces identical tokens");
    require(!common_speculative_last_graph_rebuilt(spec), "repeated MTP draft reuses cached graph");

    // 2. Explicit p_min=0.0 drafts full n_max=3 tokens identically.
    auto p0 = sparams;
    p0.draft.p_min = 0.0f;
    p0.draft.p_min_explicit = true;
    const llama_tokens draft_p0 = common_speculative_draft(spec, p0, prompt, id_last);
    require(draft_p0 == draft_default, "explicit p_min=0.0 matches default draft");

    // 3. Explicit very high p_min=0.9999 uses stop-next semantics:
    // step 0 was already computed so draft[0] MUST be kept, and step 1+ is skipped.
    auto p_high = sparams;
    p_high.draft.p_min = 0.9999f;
    p_high.draft.p_min_explicit = true;
    const llama_tokens draft_high = common_speculative_draft(spec, p_high, prompt, id_last);
    require(draft_high.size() == 1, "explicit high p_min keeps step 0 token and stops before step 1");
    require(draft_high[0] == draft_default[0], "explicit high p_min keeps the exact step 0 argmax token");

    // 4. Explicit very low p_min=0.001 continues past step 0 and produces all 3 tokens.
    auto p_low = sparams;
    p_low.draft.p_min = 0.001f;
    p_low.draft.p_min_explicit = true;
    const llama_tokens draft_low = common_speculative_draft(spec, p_low, prompt, id_last);
    require(draft_low == draft_default, "explicit low p_min drafts all 3 tokens");

    // 5. Direct common_speculative_mtp_step check: need_prob=false skips softmax (p==1.0) and matches
    // need_prob=true on best token & hidden state; need_prob=true matches exact double softmax probability.
    std::vector<float> h_fast = h0_saved;
    std::vector<float> h_prob = h0_saved;

    llama_batch step_batch = llama_batch_init(1, 0, 1);
    llama_token best_fast = LLAMA_TOKEN_NULL;
    double p_fast = -1.0;
    require(common_speculative_mtp_step(ctx, step_batch, h_fast, id_last, (llama_pos) prompt.size(), 0,
            best_fast, p_fast, /*need_prob=*/false), "mtp step need_prob=false");
    require(p_fast == 1.0, "mtp step need_prob=false reports p=1.0");
    require(best_fast == draft_default[0], "mtp step need_prob=false matches draft[0]");
    llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) prompt.size(), -1);

    llama_token best_prob = LLAMA_TOKEN_NULL;
    double p_prob = -1.0;
    require(common_speculative_mtp_step(ctx, step_batch, h_prob, id_last, (llama_pos) prompt.size(), 0,
            best_prob, p_prob, /*need_prob=*/true), "mtp step need_prob=true");
    require(best_prob == best_fast, "mtp step need_prob=true matches need_prob=false argmax");
    require(p_prob > 0.0 && p_prob < 0.75, "synthetic model top-1 prob is well below legacy 0.75 threshold");

    const float * step_logits = llama_get_logits_ith(ctx, 0);
    require(step_logits != nullptr, "mtp step logits present");
    double ref_sum = 0.0;
    for (int32_t t = 0; t < kMtpVocab; ++t) {
        ref_sum += std::exp((double) step_logits[t] - (double) step_logits[best_prob]);
    }
    const double ref_p = 1.0 / ref_sum;
    require(std::fabs(p_prob - ref_p) < 1e-5, "mtp step need_prob=true matches double softmax");
    require(h_fast == h_prob, "mtp step hidden state matches between need_prob=false and true");

    llama_batch_free(step_batch);
    llama_batch_free(batch);
    common_speculative_free(spec);
    llama_free(ctx);
    llama_model_free(model);
}

} // namespace

// a machine: a decode of r rows takes t1 + (r - 1) * row_ms, a draft step step_ms, and a change of length switch_ms
// once; a block accepts its first `ok` draft tokens; a head that is never sure enough (`propose` false) drafts nothing.
// The length it settles on: the one it runs most in its last 200 steps.
static int settle(double t1, double row_ms, double step_ms, int ok, int n_max, bool propose = true,
        double switch_ms = 0.0, int n_min = 0, std::vector<int> * all = nullptr) {
    common_speculative_adapt a;
    std::vector<int> runs(n_max + 1, 0);
    int prev = -1;
    for (int i = 0; i < 600; ++i) {
        const int n = a.choose(n_min, n_max);
        if (all) {
            all->push_back(n);
        }
        const double extra = n != prev ? switch_ms : 0.0;
        prev = n;
        if (n == 0) {
            a.on_plain(t1 + extra);
        } else if (!propose) {
            a.on_empty(n, step_ms);
            a.on_plain(t1 + extra);
        } else {
            const int accepted = ok < n ? ok : n;
            a.on_block(n, accepted, t1 + n * row_ms + n * step_ms + extra);
        }
        if (i >= 400) {
            runs[n]++;
        }
    }
    return int(std::max_element(runs.begin(), runs.end()) - runs.begin());
}

int main() {
    // every length runs a burst first
    {
        common_speculative_adapt a;
        for (int i = 0; i < 4 * common_speculative_adapt::burst; ++i) {
            require(a.choose(0, 3) == i / common_speculative_adapt::burst, "warm-up order");
        }
    }
    // a change of length that costs a lot once does not make the length that keeps running look slow
    require(settle(100.0, 100.0, 5.0, 3, 3, true, 400.0) == 0, "switching cost, rows dear");
    require(settle(100.0, 10.0, 2.0, 3, 3, true, 400.0) == 3, "switching cost, rows cheap");
    // a row costs little and every draft is accepted: the longest draft
    require(settle(100.0, 10.0, 2.0, 3, 3) == 3, "cheap rows, all accepted");
    // a row costs as much as a token (a decode bound by the drive): no draft
    require(settle(100.0, 100.0, 5.0, 3, 3) == 0, "rows as dear as tokens");
    // rows are cheap but only the first draft token is ever accepted: one
    require(settle(100.0, 20.0, 2.0, 1, 3) == 1, "only the first accepted");
    // no draft is ever accepted: no draft
    require(settle(100.0, 10.0, 2.0, 0, 3) == 0, "nothing accepted");
    // the head never proposes: its steps only cost time
    require(settle(100.0, 10.0, 2.0, 3, 3, false) == 0, "never proposed");
    // a length slow in its first burst (a cold expert cache) and fast later: probed again, it is compared by that
    // burst, not by a mean that reaches back to the cold start, and wins. Length 0 takes 200 ms a token in its warm-up
    // and 60 ms after; length 1 gives 2 tokens in 130 ms, 65 ms a token.
    {
        common_speculative_adapt a;
        const int burst = common_speculative_adapt::burst;
        // both warm-up bursts, the best length until the probe, and the probe's burst of length 0
        for (int i = 0; i < 2 * burst + common_speculative_adapt::probe_every + burst; ++i) {
            if (a.choose(0, 1) == 0) {
                a.on_plain(i < burst ? 200.0 : 60.0);
            } else {
                a.on_block(1, 1, 130.0);
            }
        }
        require(a.choose(0, 1) == 0, "a length probed again after a cold start");
    }
    // nothing to draft
    {
        common_speculative_adapt a;
        require(a.choose(0, 0) == 0, "n_max 0");
    }
    // a minimum: the lengths below it never run; rows as dear as tokens settle on the shortest length allowed
    {
        std::vector<int> all;
        require(settle(100.0, 100.0, 5.0, 3, 3, true, 0.0, 1, &all) == 1, "the minimum, rows dear");
        require(*std::min_element(all.begin(), all.end()) == 1, "no length below the minimum");
        require(settle(100.0, 10.0, 2.0, 3, 3, true, 0.0, 2) == 3, "the minimum, rows cheap");
    }
    // a minimum equal to the maximum fixes the length, whatever the steps take
    {
        std::vector<int> all;
        settle(100.0, 100.0, 5.0, 0, 3, true, 0.0, 3, &all);
        require(std::all_of(all.begin(), all.end(), [](int n) { return n == 3; }), "a fixed length");
        common_speculative_adapt a;
        require(a.choose(5, 2) == 2, "a minimum above the maximum");
    }
    // a one-time graph rebuild mid-burst (e.g. kpool_pad growth or unseen verify row count while n == a.last)
    // must not poison draft_len=2/3 into locking onto draft_len=1
    {
        common_speculative_adapt a;
        int prev = -1;
        int streak = 0;
        std::vector<int> runs(4, 0);
        for (int i = 0; i < 400; ++i) {
            const int n = a.choose(0, 3);
            streak = (n == prev) ? streak + 1 : 0;
            prev = n;
            // Inject a +250 ms one-time graph rebuild on step 1 of draft_len 2 and 3 bursts
            // (and periodically every 20 steps in steady state).
            const bool rebuild = (n >= 2 && streak == 1) || (streak > 1 && streak % 20 == 0);
            const double extra = rebuild ? 250.0 : 0.0;
            if (n == 0) {
                a.on_plain(100.0 + extra, rebuild);
            } else {
                a.on_block(n, n, 100.0 + n * 10.0 + n * 2.0 + extra, rebuild);
            }
            if (i >= 200) {
                runs[n]++;
            }
        }
        const int best = int(std::max_element(runs.begin(), runs.end()) - runs.begin());
        require(best == 3, "one-time graph rebuild mid-burst does not poison draft_len=2/3");
        require(std::fabs(a.t_len[3] - 136.0) < 1e-6, "skipped graph rebuilds leave steady-state t_len[3] unpoisoned");
    }
    // graph rebuilds during on_empty + on_plain are also skipped without poisoning
    {
        common_speculative_adapt a;
        a.on_block(2, 2, 120.0, false); // establishes last=2 (not measured)
        a.on_block(2, 2, 120.0, false); // measured: t_len[2] = 120.0, c_len[2] = 1
        require(a.c_len[2] == 1 && std::fabs(a.t_len[2] - 120.0) < 1e-6, "baseline length 2 measured");
        a.on_empty(2, 500.0, true);     // draft step incurred graph rebuild
        a.on_plain(100.0, false);       // must skip because pending_rebuilt=true
        require(a.c_len[2] == 1 && std::fabs(a.t_len[2] - 120.0) < 1e-6, "on_empty graph rebuild skipped");
        a.on_empty(2, 4.0, false);
        a.on_plain(500.0, true);        // plain verify incurred graph rebuild
        require(a.c_len[2] == 1 && std::fabs(a.t_len[2] - 120.0) < 1e-6, "on_plain graph rebuild skipped");
        a.interrupt();
        require(a.rebuild_skips == 0 && !a.pending_rebuilt, "interrupt resets rebuild tracking");
    }
    // when every step rebuilds (no graph reuse at all), max_rebuild_skips cap still lets bursts measure and converge
    {
        common_speculative_adapt a;
        std::vector<int> runs(4, 0);
        for (int i = 0; i < 400; ++i) {
            const int n = a.choose(0, 3);
            if (n == 0) {
                a.on_plain(100.0, /*graph_rebuilt=*/true);
            } else {
                a.on_block(n, n, 100.0 + n * 10.0 + n * 2.0, /*graph_rebuilt=*/true);
            }
            if (i >= 200) {
                runs[n]++;
            }
        }
        require(a.c_len.size() == 4 && a.c_len[0] > 0 && a.c_len[1] > 0 && a.c_len[2] > 0 && a.c_len[3] > 0,
                "every length still measured when all steps report graph_rebuilt");
        const int best = int(std::max_element(runs.begin(), runs.end()) - runs.begin());
        require(best == 3, "non-reusing machine still settles on optimal length");
    }
    test_draft_mtp_p_min_and_fast_step();
    std::printf("ok\n");
    return 0;
}
