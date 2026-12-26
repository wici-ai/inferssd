// End-to-end tests for DSpark and DFlash2 speculative decoding on Qwen4 (qwen4exp).

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "speculative.h"
#ifdef INFERSD_TEST_WITH_SERVER
#include "inferssd/decode-probe.h"
#include "server-context.h"
#include <nlohmann/json.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kVocab       = 64;
constexpr int32_t kMaskToken   = 63;
constexpr int32_t kEosToken    = 62;
constexpr int32_t kEmbd        = 64;
constexpr int32_t kTargetLayer = 4;   // 3 GDN recurrent + 1 QSA full-attention
constexpr int32_t kHeadK       = 32;  // Metal FlashAttention supports head_k >= 32
constexpr int32_t kHead        = 2;
constexpr int32_t kHeadKv      = 2;
constexpr int32_t kHcMult      = 4;
constexpr int32_t kHcLowRank   = 16;
constexpr int32_t kExperts     = 4;
constexpr int32_t kExpertUsed  = 2;
constexpr int32_t kFfExp       = 32;
constexpr int32_t kFfShexp     = 32;
constexpr int32_t kSsmConv     = 4;
constexpr int32_t kSsmState    = 16;
constexpr int32_t kSsmGroups   = 2;
constexpr int32_t kSsmDtRank   = 4;
constexpr int32_t kIdxHead     = 2;
constexpr int32_t kIdxDim      = 32;
constexpr int32_t kIdxTopK     = 8;

struct gguf_builder {
    gguf_context * ctx = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = {
            /* .mem_size   = */ 32 * 1024 * 1024,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        gctx = ggml_init(gp);
    }

    ~gguf_builder() {
        if (ctx) {
            gguf_free(ctx);
        }
        if (gctx) {
            ggml_free(gctx);
        }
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

    void add_f32_const(const std::string & name, std::initializer_list<int64_t> dims, float value) {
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
            dst[i] = value;
        }
        t->data = dst;
        gguf_add_tensor(ctx, t);
    }

    void add_i64(const std::string & name, const std::vector<int64_t> & values) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, (int64_t) values.size());
        ggml_set_name(t, name.c_str());

        storage.emplace_back(values.size() * sizeof(int64_t));
        std::memcpy(storage.back().data(), values.data(), values.size() * sizeof(int64_t));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    bool write(const std::filesystem::path & path) {
        return gguf_write_to_file(ctx, path.string().c_str(), false);
    }
};

void add_shared_vocab(gguf_context * ctx, const char * pre) {
    std::vector<std::string> token_storage;
    std::vector<const char *> tokens;
    std::vector<int32_t> types;
    token_storage.reserve(kVocab);
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        if (i == kEosToken) {
            token_storage.push_back("<|im_end|>");
            types.push_back(3);
        } else if (i == kMaskToken) {
            token_storage.push_back("<|MASK|>");
            types.push_back(3);
        } else if (i < 26) {
            token_storage.push_back(std::string(1, (char) ('a' + i)));
            types.push_back(1);
        } else {
            token_storage.push_back("tok" + std::to_string(i));
            types.push_back(1);
        }
        tokens.push_back(token_storage.back().c_str());
    }
    const char * merges[] = { "t o" };

    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", pre);
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", (uint32_t) kEosToken);
    gguf_set_val_u32(ctx, "tokenizer.ggml.padding_token_id", (uint32_t) kEosToken);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_eos_token", false);
    gguf_set_val_u32(ctx, "tokenizer.ggml.mask_token_id", (uint32_t) kMaskToken);
}

bool write_qwen4exp_gguf(const std::filesystem::path & path) {
    gguf_builder b;
    b.rng = 0x123456789abcdef0ULL;

    gguf_set_val_str(b.ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.ctx, "general.name", "tiny-qwen4exp");
    gguf_set_val_u32(b.ctx, "qwen4exp.context_length", 256);
    gguf_set_val_u32(b.ctx, "qwen4exp.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.block_count", kTargetLayer);
    gguf_set_val_u32(b.ctx, "qwen4exp.feed_forward_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_count", kExperts);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_used_count", kExpertUsed);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_shared_feed_forward_length", kFfShexp);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "qwen4exp.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "qwen4exp.rope.dimension_count", kHeadK);
    const int32_t rope_sections[4] = { 8, 8, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.full_attention_interval", 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.conv_kernel", kSsmConv);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.inner_size", kSsmState * kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.state_size", kSsmState);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.time_step_rank", kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.group_count", kSsmGroups);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.count", kHcMult);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.low_rank", kHcLowRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.head_count", kIdxHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.key_length", kIdxDim);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.top_k", kIdxTopK);
    add_shared_vocab(b.ctx, "qwen4");

    const int64_t hc_dim = (int64_t) kHcMult * kEmbd;
    b.add_f32("token_embd.weight",     { kEmbd, kVocab }, 0.25f);
    b.add_f32("output.weight",         { kEmbd, kVocab }, 0.25f);
    b.add_f32("output_hc_norm.weight", { hc_dim },        0.02f, 1.0f);
    b.add_f32("output_hc_down.weight", { hc_dim, kHcLowRank }, 0.08f);
    b.add_f32("output_hc_up.weight",   { kHcLowRank, hc_dim }, 0.08f);

    const int64_t key_dim   = (int64_t) kSsmState * kSsmGroups;
    const int64_t value_dim = (int64_t) kSsmState * kSsmDtRank;
    const int64_t conv_dim  = key_dim * 2 + value_dim;

    for (int il = 0; il < kTargetLayer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "hc_attn_norm.weight",   { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_attn_down.weight",   { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_attn_up.weight",     { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_attn_inject.weight", { hc_dim, kHcMult },    0.05f);
        b.add_f32(p + "hc_ffn_norm.weight",    { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_ffn_down.weight",    { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_ffn_up.weight",      { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_ffn_inject.weight",  { hc_dim, kHcMult },    0.05f);

        if ((il + 1) % 4 != 0) {
            b.add_f32(p + "attn_qkv.weight",   { kEmbd, conv_dim },    0.08f);
            b.add_f32(p + "attn_gate.weight",  { kEmbd, value_dim },   0.08f);
            b.add_f32(p + "ssm_conv1d.weight", { kSsmConv, conv_dim }, 0.1f);
            b.add_f32(p + "ssm_dt.bias",       { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_a",             { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_beta.weight",   { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_alpha.weight",  { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_norm.weight",   { kSsmState },          0.02f, 1.0f);
            b.add_f32(p + "ssm_out.weight",    { value_dim, kEmbd },   0.08f);
        } else {
            b.add_f32(p + "attn_q.weight",        { kEmbd, kHeadK * kHead * 2 }, 0.08f);
            b.add_f32(p + "attn_k.weight",        { kEmbd, kHeadK * kHeadKv },   0.08f);
            b.add_f32(p + "attn_v.weight",        { kEmbd, kHeadK * kHeadKv },   0.08f);
            b.add_f32(p + "attn_output.weight",   { kHeadK * kHead, kEmbd },     0.08f);
            b.add_f32(p + "attn_q_norm.weight",   { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "attn_k_norm.weight",   { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "indexer.q_proj.weight", { kEmbd, kIdxHead * kIdxDim }, 0.08f);
            b.add_f32(p + "indexer.k_proj.weight", { kEmbd, kIdxDim },            0.08f);
            b.add_f32(p + "indexer.q_norm.weight", { kIdxDim },                   0.02f, 1.0f);
            b.add_f32(p + "indexer.k_norm.weight", { kIdxDim },                   0.02f, 1.0f);
        }

        b.add_f32(p + "ffn_gate_inp.weight",       { kEmbd, kExperts },           0.1f);
        b.add_f32(p + "ffn_gate_exps.weight",      { kEmbd, kFfExp, kExperts },   0.08f);
        b.add_f32(p + "ffn_up_exps.weight",        { kEmbd, kFfExp, kExperts },   0.08f);
        b.add_f32(p + "ffn_down_exps.weight",      { kFfExp, kEmbd, kExperts },   0.08f);
        b.add_f32(p + "ffn_gate_inp_shexp.weight", { kEmbd },                     0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight",     { kEmbd, kFfShexp },           0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",       { kEmbd, kFfShexp },           0.08f);
        b.add_f32(p + "ffn_down_shexp.weight",     { kFfShexp, kEmbd },           0.08f);
    }

    return b.write(path);
}

struct drafter_spec {
    bool dspark             = false;
    bool dflash2            = false;
    bool sample_from_anchor = true;
    bool has_confidence     = false;
    float conf_bias         = 0.0f;
    bool with_d2t           = false;
    bool with_own_output    = false;
    bool with_joint_rnn     = false;
    bool per_layer_ctx_mix  = false;
    float fc_weight_mul     = 1.0f;
    float fc_scale          = 0.0f;
    float output_weight_mul = 1.0f;
    float output_scale      = 0.0f;
    uint32_t block_size     = 4;
    std::vector<int32_t> target_layers = { 1, 2, 4 };
    const char * vocab_pre  = "qwen4";
};

bool write_drafter_gguf(const std::filesystem::path & path, const drafter_spec & spec) {
    gguf_builder b;
    b.rng = 0xfeedfacecafebeefULL;

    constexpr int32_t n_layer = 2;
    constexpr int32_t n_ff = 128;
    constexpr int32_t markov_rank = 16;
    constexpr int32_t selector_rank = 16;
    constexpr int32_t selector_top_k = 4;
    constexpr int32_t conv_kernel = 2;
    constexpr int32_t conv_group = 16;
    const int32_t n_vocab_draft = spec.with_d2t ? 32 : kVocab;

    gguf_set_val_str(b.ctx, "general.architecture", "dflash");
    gguf_set_val_str(b.ctx, "general.name", spec.dspark ? "tiny-dspark" : "tiny-dflash2");
    gguf_set_val_u32(b.ctx, "dflash.context_length", 256);
    gguf_set_val_u32(b.ctx, "dflash.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "dflash.block_count", n_layer);
    gguf_set_val_u32(b.ctx, "dflash.feed_forward_length", n_ff);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "dflash.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "dflash.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "dflash.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "dflash.rope.dimension_count", kHeadK);
    // Degenerate M-RoPE matching real Qwen4 DFlash2 / Qwen3.6 DSpark GGUFs.
    const int32_t rope_sections[4] = { kHeadK / 2, 0, 0, 0 };
    gguf_set_arr_data(b.ctx, "dflash.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "dflash.block_size", spec.block_size);
    gguf_set_arr_data(b.ctx, "dflash.target_layers", GGUF_TYPE_INT32,
            spec.target_layers.data(), spec.target_layers.size());
    gguf_set_val_u32(b.ctx, "dflash.attention.sliding_window", 64);
    const int8_t swa_pat[n_layer] = { 1, 1 };
    gguf_set_arr_data(b.ctx, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, n_layer);

    if (spec.dflash2) {
        gguf_set_val_bool(b.ctx, "dflash.attention.causal", true);
        gguf_set_val_u32(b.ctx, "dflash.conv_kernel_size", conv_kernel);
        gguf_set_val_u32(b.ctx, "dflash.conv_group_size", conv_group);
        gguf_set_val_u32(b.ctx, "dflash.selector_rank", selector_rank);
        gguf_set_val_u32(b.ctx, "dflash.selector_top_k", selector_top_k);
        gguf_set_val_f32(b.ctx, "dflash.logit_scale", 1.0f);
    }

    if (spec.dspark) {
        gguf_set_val_bool(b.ctx, "dflash.sample_from_anchor", spec.sample_from_anchor);
        gguf_set_val_bool(b.ctx, "dflash.has_confidence_head", spec.has_confidence);
    }

    add_shared_vocab(b.ctx, spec.vocab_pre);

    if (spec.with_d2t) {
        std::vector<int64_t> d2t(n_vocab_draft);
        for (int32_t i = 0; i < n_vocab_draft; ++i) {
            d2t[i] = (int64_t) (i * 2); // even token IDs in [0, 62]
        }
        b.add_i64("d2t", d2t);
        b.add_f32("output.weight", { kEmbd, n_vocab_draft }, 0.2f * spec.output_weight_mul);
        if (spec.output_scale != 0.0f) {
            b.add_f32_const("output.scale", { 1 }, spec.output_scale);
        }
    } else if (spec.with_own_output) {
        b.add_f32("output.weight", { kEmbd, n_vocab_draft }, 0.2f * spec.output_weight_mul);
        if (spec.output_scale != 0.0f) {
            b.add_f32_const("output.scale", { 1 }, spec.output_scale);
        }
    } else if (spec.output_scale != 0.0f) {
        b.add_f32_const("output.scale", { 1 }, spec.output_scale);
    }

    if (spec.dspark) {
        b.add_f32("markov_w1.weight", { markov_rank, kVocab }, 0.1f);
        b.add_f32("markov_w2.weight", { markov_rank, n_vocab_draft }, 0.1f);
        b.add_f32("markov_w2.bias",   { n_vocab_draft }, 0.05f);
        if (spec.has_confidence) {
            b.add_f32("conf_proj.weight", { kEmbd + markov_rank, 1 }, 0.01f);
            b.add_f32("conf_proj.bias",   { 1 }, 0.0f, spec.conf_bias);
        }
        if (spec.with_joint_rnn) {
            b.add_f32("joint_proj.weight", { kEmbd + 2 * markov_rank, 3 * markov_rank }, 0.05f);
            b.add_f32("joint_proj.bias",   { 3 * markov_rank }, 0.01f);
        }
    }

    if (spec.dflash2) {
        b.add_f32("selector_predecessor.weight", { selector_rank, kVocab }, 0.1f);
        b.add_f32("selector_successor.weight",   { selector_rank, kVocab }, 0.1f);
        b.add_f32("selector_hidden.weight",      { kEmbd, selector_rank },  0.1f);
    }

    if (!spec.per_layer_ctx_mix) {
        b.add_f32("fc.weight",              { (int64_t) spec.target_layers.size() * kEmbd, kEmbd }, 0.08f * spec.fc_weight_mul);
        if (spec.fc_scale != 0.0f) {
            b.add_f32_const("fc.scale", { 1 }, spec.fc_scale);
        }
        b.add_f32("enc.output_norm.weight", { kEmbd }, 0.02f, 1.0f);
    }
    b.add_f32("output_norm.weight", { kEmbd }, 0.02f, 1.0f);

    const int64_t groups = kEmbd / conv_group;
    const int64_t conv_proj_dim = 2 * conv_kernel * groups;
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (spec.dflash2) {
            b.add_f32(p + "attn_conv_base",        { kEmbd, conv_kernel, 2 }, 0.05f, 0.5f);
            b.add_f32(p + "attn_conv_proj.weight", { kEmbd, conv_proj_dim },  0.05f);
            b.add_f32(p + "ffn_conv_base",         { kEmbd, conv_kernel, 2 }, 0.05f, 0.5f);
            b.add_f32(p + "ffn_conv_proj.weight",  { kEmbd, conv_proj_dim },  0.05f);
        }
        b.add_f32(p + "attn_norm.weight",   { kEmbd },               0.02f, 1.0f);
        b.add_f32(p + "attn_q.weight",      { kEmbd, kHeadK * kHead },   0.08f);
        b.add_f32(p + "attn_k.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
        b.add_f32(p + "attn_v.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
        b.add_f32(p + "attn_output.weight", { kHeadK * kHead, kEmbd },   0.08f);
        b.add_f32(p + "attn_q_norm.weight", { kHeadK },              0.02f, 1.0f);
        b.add_f32(p + "attn_k_norm.weight", { kHeadK },              0.02f, 1.0f);
        b.add_f32(p + "ffn_norm.weight",    { kEmbd },               0.02f, 1.0f);
        b.add_f32(p + "ffn_gate.weight",    { kEmbd, n_ff },         0.08f);
        b.add_f32(p + "ffn_up.weight",      { kEmbd, n_ff },         0.08f);
        b.add_f32(p + "ffn_down.weight",    { n_ff, kEmbd },         0.08f);

        if (spec.per_layer_ctx_mix) {
            b.add_f32(p + "ctx_mix.weight",         { (int64_t) spec.target_layers.size() }, 0.1f, 0.3f);
            b.add_f32(p + "ctx_norm.weight",        { kEmbd },               0.02f, 1.0f);
            b.add_f32(p + "attn_k_ctx.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
            b.add_f32(p + "attn_v_ctx.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
            b.add_f32(p + "attn_k_ctx_norm.weight", { kHeadK },              0.02f, 1.0f);
        }
    }

    return b.write(path);
}

llama_token argmax_logits(llama_context * ctx, int32_t idx) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (!logits) {
        return LLAMA_TOKEN_NULL;
    }
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < kVocab; ++i) {
        if (!std::isfinite(logits[i])) {
            return LLAMA_TOKEN_NULL;
        }
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return (llama_token) best;
}

bool greedy_reference(
        llama_model * model,
        const llama_tokens & prompt,
        int n_gen,
        llama_tokens & out) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        return false;
    }

    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    if (llama_decode(ctx, batch) != 0) {
        llama_batch_free(batch);
        llama_free(ctx);
        return false;
    }

    out.clear();
    llama_token cur = argmax_logits(ctx, batch.n_tokens - 1);
    if (cur == LLAMA_TOKEN_NULL) {
        llama_batch_free(batch);
        llama_free(ctx);
        return false;
    }
    out.push_back(cur);

    llama_pos pos = (llama_pos) prompt.size();
    while ((int) out.size() < n_gen) {
        common_batch_clear(batch);
        common_batch_add(batch, cur, pos++, { 0 }, true);
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            llama_free(ctx);
            return false;
        }
        cur = argmax_logits(ctx, 0);
        if (cur == LLAMA_TOKEN_NULL) {
            llama_batch_free(batch);
            llama_free(ctx);
            return false;
        }
        out.push_back(cur);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    return true;
}

bool run_speculative_case(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t n_gpu_layers,
        const llama_tokens & prompt,
        const llama_tokens & expected,
        bool check_d2t_even,
        bool check_conf_pruning,
        bool check_reject_explicit_pmin,
        int32_t expected_draft_len) {
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = n_gpu_layers;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mparams_dft);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load draft model\n", label);
        return false;
    }

    // Verify draft-bound calculation keeps rollback planes active even when spec.type == NONE.
    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_NONE;
    sparams.draft.mparams.path = dft_path.string();
    sparams.draft.model = dft_model;
    sparams.draft.n_max = 8;
    sparams.draft.n_min = 0;
    if (common_speculative_draft_bound(sparams) < 8) {
        std::fprintf(stderr, "[%s] common_speculative_draft_bound failed for auto-detected draft\n", label);
        llama_model_free(dft_model);
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = (uint32_t) common_speculative_draft_bound(sparams);
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * tgt_ctx = llama_init_from_model(tgt_model, cparams);
    if (!tgt_ctx) {
        std::fprintf(stderr, "[%s] failed to create target context\n", label);
        llama_model_free(dft_model);
        return false;
    }

    sparams.draft.cparams = llama_context_default_params();
    sparams.draft.cparams.n_ctx = 128;
    sparams.draft.cparams.n_batch = 64;
    sparams.draft.cparams.n_ubatch = 64;
    sparams.draft.cparams.n_threads = 2;
    sparams.draft.cparams.n_threads_batch = 2;

    if (check_reject_explicit_pmin) {
        auto bad = sparams;
        bad.draft.p_min = 0.5f;
        bad.draft.p_min_explicit = true;
        if (common_speculative * rejected = common_speculative_init(bad, tgt_ctx)) {
            std::fprintf(stderr, "[%s] expected explicit p_min without confidence head to fail\n", label);
            common_speculative_free(rejected);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
    }

    common_speculative * spec = common_speculative_init(sparams, tgt_ctx);
    if (!spec) {
        std::fprintf(stderr, "[%s] common_speculative_init failed\n", label);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    if (llama_decode(tgt_ctx, batch) != 0 || !common_speculative_process(spec, batch, 0)) {
        std::fprintf(stderr, "[%s] prompt decode/process failed\n", label);
        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    llama_tokens hist = prompt;
    llama_tokens generated;
    llama_token last = argmax_logits(tgt_ctx, batch.n_tokens - 1);
    generated.push_back(last);

    if (check_conf_pruning) {
        auto high_p = sparams;
        high_p.draft.p_min = 0.9999f;
        high_p.draft.p_min_explicit = true;
        const llama_tokens pruned = common_speculative_draft(spec, high_p, hist, last);
        if (!pruned.empty()) {
            std::fprintf(stderr, "[%s] expected p_min=0.9999 to prune drafts, got %zu\n", label, pruned.size());
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
        sparams.draft.p_min = 0.01f;
        sparams.draft.p_min_explicit = true;
    }

    bool saw_expected_len = false;
    while (generated.size() < expected.size()) {
        const llama_tokens draft = common_speculative_draft(spec, sparams, hist, last);
        if ((int32_t) draft.size() == expected_draft_len) {
            saw_expected_len = true;
        }
        if (draft.empty()) {
            std::fprintf(stderr, "[%s] draft returned 0 tokens\n", label);
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
        if (check_d2t_even) {
            for (llama_token tok : draft) {
                if (tok < 0 || tok >= kVocab || (tok % 2) != 0) {
                    std::fprintf(stderr, "[%s] d2t token %d outside expected subset\n", label, (int) tok);
                    llama_batch_free(batch);
                    common_speculative_free(spec);
                    llama_free(tgt_ctx);
                    llama_model_free(dft_model);
                    return false;
                }
            }
        }

        // Simulate a target-only cache restore before the first verification. DFlash2 must
        // resume from these rows and still match the target's greedy output after rollback.
        if (generated.size() == 1 && common_speculative_paired_type(dft_model) == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
            common_speculative_clear(spec);
        }
        const llama_pos base_pos = (llama_pos) hist.size();
        common_batch_clear(batch);
        common_batch_add(batch, last, base_pos, { 0 }, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            common_batch_add(batch, draft[i], base_pos + 1 + (llama_pos) i, { 0 }, true);
        }
        if (llama_decode(tgt_ctx, batch) != 0 || !common_speculative_process(spec, batch, 0)) {
            std::fprintf(stderr, "[%s] verify decode/process failed\n", label);
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }

        // Greedy verification & rollback on Qwen4 recurrent planes.
        hist.push_back(last);
        llama_token next_last = LLAMA_TOKEN_NULL;
        size_t n_acc = 0;
        for (size_t i = 0; i <= draft.size(); ++i) {
            const llama_token tok = argmax_logits(tgt_ctx, (int32_t) i);
            if (tok == LLAMA_TOKEN_NULL) {
                std::fprintf(stderr, "[%s] non-finite logits during verify\n", label);
                llama_batch_free(batch);
                common_speculative_free(spec);
                llama_free(tgt_ctx);
                llama_model_free(dft_model);
                return false;
            }
            if (generated.size() < expected.size()) {
                generated.push_back(tok);
            }
            next_last = tok;
            if (i < draft.size() && draft[i] == tok) {
                hist.push_back(tok);
                ++n_acc;
            } else {
                break;
            }
        }
        if (!llama_memory_seq_rm(llama_get_memory(tgt_ctx), 0, (llama_pos) hist.size(), -1)) {
            std::fprintf(stderr, "[%s] target recurrent rollback failed\n", label);
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
        common_speculative_accept(spec, (uint16_t) n_acc);
        last = next_last;
    }

    llama_batch_free(batch);
    common_speculative_free(spec);
    llama_free(tgt_ctx);
    llama_model_free(dft_model);

    if (!saw_expected_len) {
        std::fprintf(stderr, "[%s] never observed expected draft length %d\n", label, expected_draft_len);
        return false;
    }
    if (generated != expected) {
        std::fprintf(stderr, "[%s] greedy parity mismatch!\n", label);
        for (size_t i = 0; i < expected.size(); ++i) {
            if (generated[i] != expected[i]) {
                std::fprintf(stderr, "  idx %zu: got %d expected %d\n", i, (int) generated[i], (int) expected[i]);
                break;
            }
        }
        return false;
    }

    std::printf("[PASS] %s (parity=%zu/%zu tokens, draft_len=%d)\n",
            label, generated.size(), expected.size(), expected_draft_len);
    return true;
}

bool test_ngram_and_paired_dispatch(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t n_gpu_layers) {
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = n_gpu_layers;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mparams_dft);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load draft model\n", label);
        return false;
    }

    if (common_speculative_paired_type(dft_model) != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
        std::fprintf(stderr, "[%s] expected resolved paired type draft-dflash2\n", label);
        llama_model_free(dft_model);
        return false;
    }

    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    sparams.ngram_simple.size_n = 2;
    sparams.ngram_simple.size_m = 4;
    sparams.draft.mparams.path = dft_path.string();
    sparams.draft.model = dft_model;
    sparams.draft.n_max = 8;
    sparams.draft.n_min = 0;

    if (common_speculative_draft_bound(sparams) < 8) {
        std::fprintf(stderr, "[%s] expected draft bound >= 8 for ngram+paired\n", label);
        llama_model_free(dft_model);
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = (uint32_t) common_speculative_draft_bound(sparams);
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * tgt_ctx = llama_init_from_model(tgt_model, cparams);
    if (!tgt_ctx) {
        std::fprintf(stderr, "[%s] failed to create target context\n", label);
        llama_model_free(dft_model);
        return false;
    }

    sparams.draft.cparams = llama_context_default_params();
    sparams.draft.cparams.n_ctx = 128;
    sparams.draft.cparams.n_batch = 64;
    sparams.draft.cparams.n_ubatch = 64;
    sparams.draft.cparams.n_threads = 2;
    sparams.draft.cparams.n_threads_batch = 2;

    common_speculative * spec = common_speculative_init(sparams, tgt_ctx);
    if (!spec || !common_speculative_has_paired(spec)) {
        std::fprintf(stderr, "[%s] failed to init combined ngram+paired speculative decoder\n", label);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    // Prompt has length > size_n + size_m + 1 and contains bigram (5, 11) followed by (17, 23, 29, 35),
    // then repeats 5 so last=11 hits ngram-simple first.
    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29, 35, 41, 5 };
    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    if (llama_decode(tgt_ctx, batch) != 0 || !common_speculative_process(spec, batch, 0)) {
        std::fprintf(stderr, "[%s] prompt decode/process failed\n", label);
        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    const llama_tokens from_ngram = common_speculative_draft(spec, sparams, prompt, 11);
    const llama_tokens expected_ngram = { 17, 23, 29, 35 };
    if (from_ngram != expected_ngram) {
        std::fprintf(stderr, "[%s] expected ngram-simple to draft before paired fallback (got %zu tokens)\n",
                label, from_ngram.size());
        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    // Unseen tail token 31 misses ngram-simple and falls back to DFlash2; also check adaptive n_max shortening.
    for (int32_t want_len : { 1, 2, 3 }) {
        auto limited = sparams;
        limited.draft.n_max = want_len;
        const llama_tokens from_paired = common_speculative_draft(spec, limited, prompt, 31);
        if ((int32_t) from_paired.size() != want_len) {
            std::fprintf(stderr, "[%s] expected paired fallback draft of length %d, got %zu\n",
                    label, want_len, from_paired.size());
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
    }

    llama_batch_free(batch);
    common_speculative_free(spec);
    llama_free(tgt_ctx);
    llama_model_free(dft_model);
    std::printf("[PASS] %s (ngram-first + paired fallback + adaptive n_max)\n", label);
    return true;
}

// These shared-head DFlash fixtures can stage contiguous token rows. A device
// may support GET_ROWS but leave the output projection on the CPU.
bool cpu_can_use_shared_output(const llama_model * target) {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto accessible = [cpu](const ggml_tensor * t) {
        return cpu && t && t->buffer && ggml_backend_dev_supports_buft(cpu, ggml_backend_buffer_get_type(t->buffer));
    };
    return accessible(target->output) && (!target->output_s || accessible(target->output_s));
}

bool test_draft_device_selection(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path) {
    // Emulate --spec-draft-device none: empty device list (null-terminated) with no GPU offload.
    ggml_backend_dev_t no_gpu[1] = { nullptr };
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.devices = no_gpu;
    mparams_dft.n_gpu_layers = 0;

    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mparams_dft);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load CPU-only draft model\n", label);
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = 4;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * tgt_ctx = llama_init_from_model(tgt_model, cparams);
    if (!tgt_ctx) {
        std::fprintf(stderr, "[%s] failed to create target context\n", label);
        llama_model_free(dft_model);
        return false;
    }

    const bool expect_accept = cpu_can_use_shared_output(tgt_model);

    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_NONE;
    sparams.draft.mparams.path = dft_path.string();
    sparams.draft.model = dft_model;
    sparams.draft.n_max = 4;
    sparams.draft.cparams = llama_context_default_params();
    sparams.draft.cparams.n_ctx = 128;
    sparams.draft.cparams.n_batch = 64;
    sparams.draft.cparams.n_ubatch = 64;
    sparams.draft.cparams.n_threads = 2;
    sparams.draft.cparams.n_threads_batch = 2;

    common_speculative * spec = common_speculative_init(sparams, tgt_ctx);
    const bool ok = (spec != nullptr) == expect_accept;
    if (!ok) {
        std::fprintf(stderr, "[%s] unexpected result for CPU-only draft with %s shared output\n",
                label, expect_accept ? "accessible" : "inaccessible");
    } else {
        std::printf("[PASS] %s (cpu-only draft %s)\n",
                label, expect_accept ? "accepted for accessible shared output" : "rejected for inaccessible shared output");
    }

    common_speculative_free(spec);
    llama_free(tgt_ctx);
    llama_model_free(dft_model);
    return ok;
}

#ifdef INFERSD_TEST_WITH_SERVER
struct server_runner {
    server_context server;
    std::thread    worker;
    bool           loaded = false;

    explicit server_runner(common_params & params) {
        loaded = server.load_model(params);
        if (loaded) {
            worker = std::thread([this] { server.start_loop(); });
        }
    }

    ~server_runner() {
        if (worker.joinable()) {
            server.terminate();
            worker.join();
        }
    }
};

struct server_completion {
    bool         ok = false;
    llama_tokens tokens;
    int32_t      draft_n = 0;
    int32_t      draft_n_accepted = 0;
};

server_completion run_server_completion(
        server_context & server,
        const common_params_speculative & spec_params,
        const llama_tokens & prompt,
        int n_predict) {
    server_completion out;
    auto reader = server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.tokens = server_tokens(prompt, false);
    task.params.n_predict = n_predict;
    task.params.stream = false;
    task.params.return_tokens = true;
    task.params.sampling.temp = 0.0f;
    task.params.sampling.ignore_eos = true;
    task.params.speculative = spec_params;
    reader.post_task(std::move(task));

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    const auto result = reader.next([&] { return std::chrono::steady_clock::now() >= deadline; });
    if (!result || result->is_error()) {
        return out;
    }
    const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(result.get());
    if (!done) {
        return out;
    }
    out.ok = true;
    out.tokens = done->tokens;
    out.draft_n = done->timings.draft_n;
    out.draft_n_accepted = done->timings.draft_n_accepted;
    return out;
}

common_params make_server_params(const std::filesystem::path & tgt_path, int32_t ngl) {
    common_params params;
    params.model.path = tgt_path.string();
    params.n_ctx = 256;
    params.n_batch = 64;
    params.n_ubatch = 64;
    params.n_parallel = 1;
    params.n_gpu_layers = ngl;
    params.cpuparams.n_threads = 2;
    params.cpuparams_batch.n_threads = 2;
    params.n_ctx_checkpoints = 0;
    params.cache_ram_mib = 0;
    params.warmup = false;
    params.fit_params = false;
    return params;
}

bool test_server_slot_ngram_paired_adapt(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl,
        int32_t n_parallel = 1) {
    const llama_tokens prompt_miss = { 1, 5, 11, 17, 23, 29 };
    const int n_predict_adapt = 48;

    // Plain server reference for greedy parity.
    common_params plain_params = make_server_params(tgt_path, ngl);
    plain_params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    server_runner plain(plain_params);
    if (!plain.loaded) {
        std::fprintf(stderr, "[%s] failed to load plain server\n", label);
        return false;
    }
    const server_completion base = run_server_completion(plain.server, plain_params.speculative, prompt_miss, n_predict_adapt);
    if (!base.ok || (int) base.tokens.size() != n_predict_adapt) {
        std::fprintf(stderr, "[%s] plain server completion failed (got %zu tokens)\n", label, base.tokens.size());
        return false;
    }

    // 1. Combined ngram-simple + DFlash2: n-gram misses on a large size_n, so paired fallback runs
    // through server_slot's adaptive policy (choose, on_plain, on_block across lengths 0..block_limit).
    common_params combined_params = make_server_params(tgt_path, ngl);
    combined_params.n_parallel = n_parallel;
    combined_params.n_ctx = 256 * n_parallel;
    combined_params.speculative.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    combined_params.speculative.ngram_simple.size_n = 16;
    combined_params.speculative.ngram_simple.size_m = 4;
    combined_params.speculative.draft.mparams.path = dft_path.string();
    combined_params.speculative.draft.n_gpu_layers = ngl;
    combined_params.speculative.draft.n_max = 8; // exceeds DFlash2 block_limit (3)
    combined_params.speculative.draft.n_min = 0;
    combined_params.speculative.draft.p_min = 0.0f;

    server_runner combined(combined_params);
    if (!combined.loaded) {
        std::fprintf(stderr, "[%s] failed to load combined ngram+paired server\n", label);
        return false;
    }
    const common_speculative_adapt * adapt = combined.server.get_speculative_adapt(0);
    if (!adapt || !common_speculative_has_paired(combined.server.get_speculative(0))) {
        std::fprintf(stderr, "[%s] server slot did not enable adaptive policy for ngram+paired\n", label);
        return false;
    }

    const server_completion got = run_server_completion(combined.server, combined_params.speculative, prompt_miss, n_predict_adapt);
    if (!got.ok || got.tokens != base.tokens) {
        std::fprintf(stderr, "[%s] ngram+paired adaptive completion mismatch (ok=%d got=%zu want=%zu)\n",
                label, got.ok ? 1 : 0, got.tokens.size(), base.tokens.size());
        return false;
    }
    // DFlash2 block_limit is 3 -> adaptive bursts cover lengths 0, 1, 2, 3 (4 buckets, bounded at 3)
    // on the slot that served the request.
    const common_speculative_adapt * used_adapt = nullptr;
    for (int sid = 0; sid < n_parallel; ++sid) {
        const auto * a = combined.server.get_speculative_adapt(sid);
        if (a && a->c_len.size() == 4 &&
                a->c_len[0] > 0 && a->c_len[1] > 0 && a->c_len[2] > 0 && a->c_len[3] > 0) {
            used_adapt = a;
            break;
        }
    }
    if (!used_adapt) {
        std::fprintf(stderr, "[%s] expected active server slot spec_adapt to measure lengths 0..3\n", label);
        return false;
    }

    // 2. N-gram priority preserved over paired fallback in server_slot, and n-gram hits do not record
    // into spec_adapt: a prompt containing every vocab token 0..63 at indices 1..64 guarantees a
    // size_n=1, size_m=4 ngram-simple hit (4 tokens > DFlash2 block_limit=3) on the first decode step
    // (n_predict=6 leaves n_remaining=5 -> n_draft_max=4 after prefill).
    // Trailing tokens {8, 9, 10, 11} avoid the ~3e-4 top-2 logit near-tie of {1, 2, 3, 4} on this
    // synthetic F32 model (below Ampere+ TF32 mmf vs FP32 mmvf rounding noise ~1.3e-3).
    llama_tokens prompt_hit;
    prompt_hit.reserve(69);
    prompt_hit.push_back(kMaskToken);
    for (int32_t tok = 0; tok < kVocab; ++tok) {
        prompt_hit.push_back(tok);
    }
    prompt_hit.push_back(8);
    prompt_hit.push_back(9);
    prompt_hit.push_back(10);
    prompt_hit.push_back(11);

    const server_completion base_hit = run_server_completion(plain.server, plain_params.speculative, prompt_hit, 6);
    if (!base_hit.ok || base_hit.tokens.size() != 6) {
        std::fprintf(stderr, "[%s] plain server hit-prompt completion failed\n", label);
        return false;
    }

    common_params prio_params = make_server_params(tgt_path, ngl);
    prio_params.n_parallel = n_parallel;
    prio_params.n_ctx = 256 * n_parallel;
    prio_params.speculative.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    prio_params.speculative.ngram_simple.size_n = 1;
    prio_params.speculative.ngram_simple.size_m = 4;
    prio_params.speculative.draft.mparams.path = dft_path.string();
    prio_params.speculative.draft.n_gpu_layers = ngl;
    prio_params.speculative.draft.n_max = 8;
    prio_params.speculative.draft.n_min = 0;

    server_runner prio(prio_params);
    if (!prio.loaded) {
        std::fprintf(stderr, "[%s] failed to load ngram-priority server\n", label);
        return false;
    }
    const common_speculative_adapt * prio_adapt = prio.server.get_speculative_adapt(0);
    if (!prio_adapt) {
        std::fprintf(stderr, "[%s] ngram-priority server slot missing spec_adapt\n", label);
        return false;
    }
    const server_completion got_hit = run_server_completion(prio.server, prio_params.speculative, prompt_hit, 6);
    if (!got_hit.ok || got_hit.tokens != base_hit.tokens) {
        std::fprintf(stderr, "[%s] ngram-priority completion mismatch\n", label);
        return false;
    }
    // On step 1 (n_remaining=5 -> cap=4), ngram-simple runs before spec_adapt (whose first warm-up
    // length is 0) and drafts 4 tokens (> DFlash2's block_limit=3). N-gram blocks must never populate
    // paired draft length buckets (c_len[1..]).
    if (got_hit.draft_n != 4) {
        std::fprintf(stderr, "[%s] expected ngram-simple priority to draft 4 tokens, got draft_n=%d\n",
                label, got_hit.draft_n);
        return false;
    }
    for (int sid = 0; sid < n_parallel; ++sid) {
        const auto * pa = prio.server.get_speculative_adapt(sid);
        if (!pa) { continue; }
        for (size_t i = 1; i < pa->c_len.size(); ++i) {
            if (pa->c_len[i] != 0) {
                std::fprintf(stderr, "[%s] n-gram hits unexpectedly recorded into slot %d spec_adapt[%zu]=%d\n",
                        label, sid, i, pa->c_len[i]);
                return false;
            }
        }
    }

    std::printf("[PASS] %s (server slot ngram priority + paired adaptive lengths 0..3: %d/%d/%d/%d)\n",
            label, used_adapt->c_len[0], used_adapt->c_len[1], used_adapt->c_len[2], used_adapt->c_len[3]);
    return true;
}


struct concurrent_stream_req {
    common_params_speculative spec;
    llama_tokens              prompt;
    int                       n_predict = 12;
    int                       id_slot   = -1;
};

struct concurrent_stream_res {
    bool                 ok = false;
    llama_tokens         tokens;
    std::vector<int64_t> emit_seq;
    int32_t              draft_n = 0;
    int32_t              draft_n_accepted = 0;
    bool                 truncated = false;
};

// Posts all requests through one server_response_reader so partial/final responses are observed
// on a single thread in exact server queue_results FIFO emission order (no client thread races).
std::vector<concurrent_stream_res> run_concurrent_streamed_tasks(
        server_context & server,
        const std::vector<concurrent_stream_req> & reqs) {
    std::vector<concurrent_stream_res> out(reqs.size());
    auto reader = server.get_response_reader();
    std::vector<server_task> tasks;
    tasks.reserve(reqs.size());
    std::unordered_map<int, size_t> id_to_idx;
    for (size_t i = 0; i < reqs.size(); ++i) {
        const auto & r = reqs[i];
        server_task t(SERVER_TASK_TYPE_COMPLETION);
        t.id = reader.get_new_id();
        t.id_slot = r.id_slot;
        id_to_idx[t.id] = i;
        t.tokens = server_tokens(r.prompt, false);
        t.params.n_predict = r.n_predict;
        t.params.stream = true;
        t.params.return_tokens = true;
        t.params.sampling.temp = 0.0f;
        t.params.sampling.ignore_eos = true;
        t.params.sampling.logit_bias.push_back({ kEosToken, -INFINITY });
        t.params.speculative = r.spec;
        tasks.push_back(std::move(t));
    }
    reader.post_tasks(std::move(tasks));

    int64_t seq = 0;
    size_t finished = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (finished < reqs.size()) {
        auto res = reader.next([&] { return std::chrono::steady_clock::now() >= deadline; });
        if (!res || res->is_error()) {
            return out;
        }
        const auto it = id_to_idx.find(res->id);
        if (it == id_to_idx.end()) {
            return out;
        }
        const size_t idx = it->second;
        if (const auto * partial = dynamic_cast<const server_task_result_cmpl_partial *>(res.get())) {
            for (llama_token tok : partial->tokens) {
                out[idx].tokens.push_back(tok);
                out[idx].emit_seq.push_back(seq++);
            }
            continue;
        }
        if (const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(res.get())) {
            if (out[idx].tokens.empty() && !done->tokens.empty()) {
                for (llama_token tok : done->tokens) {
                    out[idx].tokens.push_back(tok);
                    out[idx].emit_seq.push_back(seq++);
                }
            }
            out[idx].draft_n          = done->timings.draft_n;
            out[idx].draft_n_accepted = done->timings.draft_n_accepted;
            out[idx].truncated        = done->truncated;
            out[idx].ok               = true;
            ++finished;
        }
    }
    return out;
}

bool test_server_shared_paired_scheduling(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    const llama_tokens prompt_a = { 1, 5, 11, 17, 23, 29 };
    const llama_tokens prompt_b = { 2, 7, 13, 19, 31, 37 };
    const int n_predict = 12;

    // Plain single-slot reference outputs for greedy parity.
    common_params plain_params = make_server_params(tgt_path, ngl);
    plain_params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    server_runner plain(plain_params);
    if (!plain.loaded) {
        std::fprintf(stderr, "[%s] failed to load plain server\n", label);
        return false;
    }
    const server_completion ref_a = run_server_completion(plain.server, plain_params.speculative, prompt_a, n_predict);
    const server_completion ref_b = run_server_completion(plain.server, plain_params.speculative, prompt_b, n_predict);
    if (!ref_a.ok || !ref_b.ok || (int) ref_a.tokens.size() != n_predict || (int) ref_b.tokens.size() != n_predict) {
        std::fprintf(stderr, "[%s] plain reference completions failed\n", label);
        return false;
    }

    // F1: Mixed p_min (1.0 empty draft vs 0.0 full draft) and small target batch (n_batch=6, n_ubatch=6)
    // on recurrent Qwen4 (-np 2, DFlash2 n_max=3) through rejection and subsequent decodes.
    {
        common_params sp = make_server_params(tgt_path, ngl);
        sp.n_parallel = 2;
        sp.n_ctx      = 512;
        sp.n_batch    = 6;
        sp.n_ubatch   = 6;
        sp.speculative.type               = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.speculative.draft.mparams.path = dft_path.string();
        sp.speculative.draft.n_gpu_layers = ngl;
        sp.speculative.draft.n_max        = 3;
        sp.speculative.draft.n_min        = 0;
        sp.speculative.draft.p_min        = 0.0f;

        server_runner srv(sp);
        if (!srv.loaded) {
            std::fprintf(stderr, "[%s] F1 failed to load server\n", label);
            return false;
        }
        auto spec_empty = sp.speculative;
        spec_empty.draft.p_min          = 1.0f;
        spec_empty.draft.p_min_explicit = true;
        spec_empty.draft.n_max          = 3;
        spec_empty.draft.n_min          = 0;

        auto spec_full = sp.speculative;
        spec_full.draft.p_min          = 0.0f;
        spec_full.draft.p_min_explicit = true;
        spec_full.draft.n_max          = 3;
        spec_full.draft.n_min          = 2;

        server_completion got_a, got_b;
        std::thread ta([&] { got_a = run_server_completion(srv.server, spec_empty, prompt_a, n_predict); });
        std::thread tb([&] { got_b = run_server_completion(srv.server, spec_full,  prompt_b, n_predict); });
        ta.join();
        tb.join();

        if (!got_a.ok || !got_b.ok || got_a.tokens != ref_a.tokens || got_b.tokens != ref_b.tokens) {
            std::fprintf(stderr, "[%s] F1 mixed p_min/small-batch mismatch (a=%d/%zu b=%d/%zu)\n",
                    label, got_a.ok ? 1 : 0, got_a.tokens.size(), got_b.ok ? 1 : 0, got_b.tokens.size());
            return false;
        }
    }

    // F1b + F5: Simultaneous owner (slot 0) 4-token ngram-simple hit alongside peer (slot 1)
    // shorter 2-token DFlash2 fallback (-np 2, n_batch=16):
    // - F1: slot 0's selected ngram-simple n_min=4 must be preserved so slot 1's 2-token paired
    //       draft cannot shrink slot 0's 4-token hit to 2 tokens.
    // - F5: slot 1's shared paired draft_batch must not overwrite slot 0's curr_impl, so slot 0
    //       records zero paired adaptive samples while slot 1 records paired adaptive samples.
    {
        // Trailing tokens {8, 9, 10, 11} keep a >0.03 minimum top-2 logit margin across all 24
        // steps, avoiding the ~3e-4 step-3 near-tie of {1, 2, 3, 4} that flips under Ampere+ TF32
        // verify (N=5 mmf) vs FP32 decode (N=1 mmvf) rounding (~1.3e-3).
        llama_tokens prompt_hit;
        prompt_hit.reserve(69);
        prompt_hit.push_back(kMaskToken);
        for (int32_t tok = 0; tok < kVocab; ++tok) { prompt_hit.push_back(tok); }
        prompt_hit.push_back(8);
        prompt_hit.push_back(9);
        prompt_hit.push_back(10);
        prompt_hit.push_back(11);
        const int n_pred_f15 = 24;
        const auto ref_hit  = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_hit, n_pred_f15 } }).front();
        const auto ref_peer = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_b,   n_pred_f15 } }).front();
        if (!ref_hit.ok || !ref_peer.ok || (int) ref_hit.tokens.size() != n_pred_f15 || ref_peer.tokens.size() < 12) {
            std::fprintf(stderr, "[%s] F1b/F5 plain reference failed (hit=%d/%zu peer=%d/%zu)\n", label, ref_hit.ok ? 1 : 0, ref_hit.tokens.size(), ref_peer.ok ? 1 : 0, ref_peer.tokens.size());
            return false;
        }

        common_params sp = make_server_params(tgt_path, ngl);
        sp.n_parallel = 2;
        sp.n_ctx      = 512;
        sp.n_batch    = 16;
        sp.n_ubatch   = 16;
        sp.speculative.type                = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
        sp.speculative.ngram_simple.size_n = 1;
        sp.speculative.ngram_simple.size_m = 4;
        sp.speculative.draft.mparams.path  = dft_path.string();
        sp.speculative.draft.n_gpu_layers  = ngl;
        sp.speculative.draft.n_max         = 4;
        sp.speculative.draft.n_min         = 0;
        sp.speculative.draft.p_min         = 0.0f;

        server_runner srv(sp);
        if (!srv.loaded) {
            std::fprintf(stderr, "[%s] F1b/F5 failed to load server\n", label);
            return false;
        }

        auto spec_owner = sp.speculative;
        spec_owner.draft.n_max          = 4;
        spec_owner.draft.n_min          = 0;
        spec_owner.draft.p_min          = 1.0f; // prevent tail DFlash2 fallback while keeping chain n_min=0
        spec_owner.draft.p_min_explicit = true;

        auto spec_peer = sp.speculative;
        // prompt_b has distinct tokens so ngram-simple misses initially and falls back to paired DFlash2.
        spec_peer.draft.n_max          = 2;
        spec_peer.draft.n_min          = 0;
        spec_peer.draft.p_min          = 0.0f;
        spec_peer.draft.p_min_explicit = true;

        const auto res = run_concurrent_streamed_tasks(srv.server, {
            { spec_owner, prompt_hit, n_pred_f15, /*id_slot=*/0 },
            { spec_peer,  prompt_b,   n_pred_f15, /*id_slot=*/1 },
        });
        if (res.size() != 2 || !res[0].ok || !res[1].ok ||
                res[0].tokens != ref_hit.tokens || res[1].tokens != ref_peer.tokens) {
            std::fprintf(stderr, "[%s] F1b/F5 parity mismatch (s0=%d/%zu s1=%d/%zu)\n",
                    label, res[0].ok ? 1 : 0, res[0].tokens.size(), res[1].ok ? 1 : 0, res[1].tokens.size());
            return false;
        }
        // Verify slot 0 kept exact full 4-token ngram-simple drafts (never shrunk to peer width 2).
        const auto solo_hit = run_concurrent_streamed_tasks(srv.server, {
            { spec_owner, prompt_hit, n_pred_f15, /*id_slot=*/0 },
        }).front();
        if (!solo_hit.ok || solo_hit.draft_n < 40 || (res[0].draft_n % 4) != 0 || res[0].draft_n != solo_hit.draft_n) {
            std::fprintf(stderr, "[%s] F1b ngram-simple 4-token hits were shrunk or lost: concurrent draft_n=%d solo draft_n=%d\n",
                    label, res[0].draft_n, solo_hit.draft_n);
            return false;
        }
        if (res[1].draft_n <= 0) {
            std::fprintf(stderr, "[%s] F1b/F5 peer did not run paired fallback: draft_n=%d\n", label, res[1].draft_n);
            return false;
        }
        const auto * adapt0 = srv.server.get_speculative_adapt(0);
        const auto * adapt1 = srv.server.get_speculative_adapt(1);
        const int adapt0_cn4 = (adapt0 && adapt0->cn_len.size() > 4) ? adapt0->cn_len[4] : 0;
        int adapt1_paired_cn = 0;
        if (adapt1) {
            for (size_t i = 1; i < adapt1->cn_len.size(); ++i) {
                adapt1_paired_cn += adapt1->cn_len[i];
            }
        }
        if (adapt0_cn4 != 0 || adapt1_paired_cn <= 0) {
            std::fprintf(stderr, "[%s] F5 owner curr_impl clobbered or peer lacked paired samples: adapt0_cn4=%d adapt1_paired_cn=%d\n",
                    label, adapt0_cn4, adapt1_paired_cn);
            return false;
        }
    }

    // F2: Three concurrent slots (slot 0 plain n_max=0, slots 1 & 2 fixed n_min=n_max=3, p_min=0)
    // with n_batch=n_ubatch=6 (only one 4-row speculative block fits per batch). Independent plain
    // and spec round-robin cursors must advance all three streams beyond their prompts while all
    // three remain active, observed via one single-threaded server_response_reader (FIFO order).
    {
        const llama_tokens prompt_c = { 3, 9, 15, 21, 27, 33 };
        const int n_pred_f2 = 18;
        const auto ref_a2 = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_a, n_pred_f2 } }).front();
        const auto ref_b2 = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_b, n_pred_f2 } }).front();
        const auto ref_c2 = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_c, n_pred_f2 } }).front();
        if (!ref_a2.ok || !ref_b2.ok || !ref_c2.ok ||
                ref_a2.tokens.size() < 10 ||
                ref_b2.tokens.size() < 10 ||
                ref_c2.tokens.size() < 10) {
            std::fprintf(stderr, "[%s] F2 plain references failed\n", label);
            return false;
        }

        common_params sp = make_server_params(tgt_path, ngl);
        sp.n_parallel = 3;
        sp.n_ctx      = 768;
        sp.n_batch    = 6;
        sp.n_ubatch   = 6;
        sp.speculative.type               = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.speculative.draft.mparams.path = dft_path.string();
        sp.speculative.draft.n_gpu_layers = ngl;
        sp.speculative.draft.n_max        = 3;
        sp.speculative.draft.n_min        = 0;
        sp.speculative.draft.p_min        = 0.0f;

        server_runner srv(sp);
        if (!srv.loaded) {
            std::fprintf(stderr, "[%s] F2 failed to load 3-slot server\n", label);
            return false;
        }
        auto spec_plain = sp.speculative;
        spec_plain.draft.n_max = 0;

        auto spec_fixed = sp.speculative;
        spec_fixed.draft.n_max          = 3;
        spec_fixed.draft.n_min          = 3;
        spec_fixed.draft.p_min          = 0.0f;
        spec_fixed.draft.p_min_explicit = true;

        const auto res = run_concurrent_streamed_tasks(srv.server, {
            { spec_plain, prompt_a, n_pred_f2, /*id_slot=*/0 },
            { spec_fixed, prompt_b, n_pred_f2, /*id_slot=*/1 },
            { spec_fixed, prompt_c, n_pred_f2, /*id_slot=*/2 },
        });
        if (res.size() != 3 || !res[0].ok || !res[1].ok || !res[2].ok ||
                res[0].tokens != ref_a2.tokens || res[1].tokens != ref_b2.tokens || res[2].tokens != ref_c2.tokens) {
            std::fprintf(stderr, "[%s] F2 3-slot fairness parity mismatch\n", label);
            return false;
        }
        // Every stream must advance multiple tokens beyond its prompt before any stream completes.
        const int64_t earliest_finish = std::min({ res[0].emit_seq.back(), res[1].emit_seq.back(), res[2].emit_seq.back() });
        for (size_t i = 0; i < 3; ++i) {
            if (res[i].emit_seq.size() < 4 || res[i].emit_seq[3] >= earliest_finish) {
                std::fprintf(stderr, "[%s] F2 slot %zu starved: s0=[%lld..%lld] s1=[%lld..%lld] s2=[%lld..%lld] (tok3=%lld >= earliest_finish=%lld)\n",
                        label, i,
                        (long long) res[0].emit_seq.front(), (long long) res[0].emit_seq.back(),
                        (long long) res[1].emit_seq.front(), (long long) res[1].emit_seq.back(),
                        (long long) res[2].emit_seq.front(), (long long) res[2].emit_seq.back(),
                        (long long) (res[i].emit_seq.size() >= 4 ? res[i].emit_seq[3] : -1),
                        (long long) earliest_finish);
                return false;
            }
        }
    }

    // F3: Outside shared paired mode (ngram-simple only on a standard KV-cache model,
    // cont_batching=true, -np 2), a second prompt arriving mid-generation during sustained
    // ngram-simple hits must be admitted immediately rather than starved.
    // Task A runs with n_predict=-1 (ctx_shift=true) until Task B finishes on the same single
    // client thread, making mid-generation arrival and starvation detection 100% deterministic.
    {
        const auto kv_tgt_path = tgt_path.parent_path() / "tiny-llama-f3.gguf";
        {
            gguf_builder b;
            b.rng = 0x7777123456789abcULL;
            gguf_set_val_str(b.ctx, "general.architecture", "llama");
            gguf_set_val_str(b.ctx, "general.name", "tiny-llama-f3");
            gguf_set_val_u32(b.ctx, "llama.context_length", 512);
            gguf_set_val_u32(b.ctx, "llama.embedding_length", kEmbd);
            gguf_set_val_u32(b.ctx, "llama.block_count", 1);
            gguf_set_val_u32(b.ctx, "llama.feed_forward_length", 64);
            gguf_set_val_u32(b.ctx, "llama.attention.head_count", kHead);
            gguf_set_val_u32(b.ctx, "llama.attention.head_count_kv", kHeadKv);
            gguf_set_val_f32(b.ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
            gguf_set_val_u32(b.ctx, "llama.vocab_size", kVocab);
            add_shared_vocab(b.ctx, "qwen4");

            b.add_f32("token_embd.weight",     { kEmbd, kVocab }, 0.0f);
            {
                auto * embd = reinterpret_cast<float *>(b.storage.back().data());
                for (int32_t tok = 0; tok < kVocab; ++tok) {
                    const int32_t slot = tok > 0 ? ((tok - 1) & 7) : 0;
                    embd[(size_t) tok * kEmbd + slot] = 2.0f;
                }
            }
            b.add_f32("output.weight",         { kEmbd, kVocab }, 0.0f);
            {
                auto * outw = reinterpret_cast<float *>(b.storage.back().data());
                for (int32_t slot = 0; slot < 8; ++slot) {
                    const int32_t next_tok = 1 + ((slot + 1) & 7);
                    outw[(size_t) next_tok * kEmbd + slot] = 2.0f;
                }
            }
            b.add_f32("output_norm.weight",    { kEmbd }, 0.02f, 1.0f);
            b.add_f32("blk.0.attn_norm.weight",{ kEmbd }, 0.02f, 1.0f);
            b.add_f32("blk.0.attn_q.weight",   { kEmbd, kHead * kHeadK }, 0.02f);
            b.add_f32("blk.0.attn_k.weight",   { kEmbd, kHeadKv * kHeadK }, 0.02f);
            b.add_f32("blk.0.attn_v.weight",   { kEmbd, kHeadKv * kHeadK }, 0.02f);
            b.add_f32("blk.0.attn_output.weight", { kHead * kHeadK, kEmbd }, 0.02f);
            b.add_f32("blk.0.ffn_norm.weight", { kEmbd }, 0.02f, 1.0f);
            b.add_f32("blk.0.ffn_gate.weight", { kEmbd, 64 }, 0.02f);
            b.add_f32("blk.0.ffn_up.weight",   { kEmbd, 64 }, 0.02f);
            b.add_f32("blk.0.ffn_down.weight", { 64, kEmbd }, 0.02f);
            if (!b.write(kv_tgt_path)) {
                std::fprintf(stderr, "[%s] F3 failed to write tiny llama model\n", label);
                return false;
            }
        }

        common_params kv_plain = make_server_params(kv_tgt_path, ngl);
        kv_plain.n_ctx = 512;
        kv_plain.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
        server_runner kv_plain_srv(kv_plain);
        if (!kv_plain_srv.loaded) {
            std::fprintf(stderr, "[%s] F3 failed to load plain kv server\n", label);
            return false;
        }

        const llama_tokens prompt_ngram = { 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8 };
        const server_completion ref_ng   = run_server_completion(kv_plain_srv.server, kv_plain.speculative, prompt_ngram, 32);
        const server_completion ref_b_kv = run_server_completion(kv_plain_srv.server, kv_plain.speculative, prompt_b,     n_predict);
        if (!ref_ng.ok || !ref_b_kv.ok || ref_ng.tokens.size() != 32 || (int) ref_b_kv.tokens.size() != n_predict) {
            std::fprintf(stderr, "[%s] F3 plain kv reference failed\n", label);
            return false;
        }

        common_params ng = make_server_params(kv_tgt_path, ngl);
        ng.n_parallel    = 2;
        ng.n_ctx         = 1024;
        ng.ctx_shift     = true;
        ng.cont_batching = true;
        ng.speculative.type                = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
        ng.speculative.ngram_simple.size_n = 1;
        ng.speculative.ngram_simple.size_m = 4;
        ng.speculative.draft.n_max         = 4;
        ng.speculative.draft.n_min         = 0;

        server_runner srv(ng);
        if (!srv.loaded) {
            std::fprintf(stderr, "[%s] F3 failed to load ngram server\n", label);
            return false;
        }

        // Start Task A with unbounded generation so it is guaranteed to still be actively
        // drafting with ngram-simple when Task B arrives mid-generation.
        auto reader_a = srv.server.get_response_reader();
        server_task task_a(SERVER_TASK_TYPE_COMPLETION);
        task_a.id = reader_a.get_new_id();
        task_a.tokens = server_tokens(prompt_ngram, false);
        task_a.params.n_predict = -1;
        task_a.params.stream = true;
        task_a.params.return_tokens = true;
        task_a.params.sampling.temp = 0.0f;
        task_a.params.sampling.ignore_eos = true;
        task_a.params.speculative = ng.speculative;
        reader_a.post_task(std::move(task_a));

        llama_tokens sa_prefix;
        const auto deadline_a = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (sa_prefix.empty()) {
            auto res = reader_a.next([&] { return std::chrono::steady_clock::now() >= deadline_a; });
            if (!res || res->is_error()) {
                std::fprintf(stderr, "[%s] F3 task A failed before emitting first token\n", label);
                return false;
            }
            if (const auto * partial = dynamic_cast<const server_task_result_cmpl_partial *>(res.get())) {
                for (llama_token tok : partial->tokens) {
                    sa_prefix.push_back(tok);
                }
            }
        }

        // Now post Task B mid-generation on the same single thread and require it to complete
        // while Task A is still running unbounded ngram-simple drafting.
        auto reader_b = srv.server.get_response_reader();
        server_task task_b(SERVER_TASK_TYPE_COMPLETION);
        task_b.id = reader_b.get_new_id();
        task_b.tokens = server_tokens(prompt_b, false);
        task_b.params.n_predict = n_predict;
        task_b.params.stream = true;
        task_b.params.return_tokens = true;
        task_b.params.sampling.temp = 0.0f;
        task_b.params.sampling.ignore_eos = true;
        task_b.params.speculative = ng.speculative;
        reader_b.post_task(std::move(task_b));

        llama_tokens sb_tokens;
        bool sb_ok = false;
        const auto deadline_b = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (!sb_ok) {
            auto res = reader_b.next([&] { return std::chrono::steady_clock::now() >= deadline_b; });
            if (!res || res->is_error()) {
                reader_a.stop();
                std::fprintf(stderr, "[%s] F3 mid-generation prompt B starved behind unbounded ngram drafting\n", label);
                return false;
            }
            if (const auto * partial = dynamic_cast<const server_task_result_cmpl_partial *>(res.get())) {
                for (llama_token tok : partial->tokens) {
                    sb_tokens.push_back(tok);
                }
                continue;
            }
            if (const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(res.get())) {
                if (sb_tokens.empty() && !done->tokens.empty()) {
                    sb_tokens = done->tokens;
                }
                sb_ok = true;
            }
        }

        // Cancel unbounded Task A after Task B finished, and verify parity of Task B and Task A's prefix.
        reader_a.stop();
        const size_t check_n = std::min(sa_prefix.size(), ref_ng.tokens.size());
        bool prefix_ok = check_n > 0;
        for (size_t i = 0; i < check_n; ++i) {
            if (sa_prefix[i] != ref_ng.tokens[i]) {
                prefix_ok = false;
                break;
            }
        }
        if (!sb_ok || sb_tokens != ref_b_kv.tokens || !prefix_ok) {
            std::fprintf(stderr, "[%s] F3 mid-generation parity mismatch (sb=%d/%zu prefix_ok=%d)\n",
                    label, sb_ok ? 1 : 0, sb_tokens.size(), prefix_ok ? 1 : 0);
            return false;
        }
    }

    // F4: Recurrent Qwen4 started with --spec-draft-n-max 0 (no rollback planes -> COMMON_CONTEXT_SEQ_RM_TYPE_FULL)
    // and two concurrent requests overriding per-request speculative.n_max=3, p_min=0:
    // fresh shared drafts must create full checkpoints before appending rows, and sequential replay
    // on slot 0 must preserve slot 1's logits/tokens cleanly.
    {
        common_params sp = make_server_params(tgt_path, ngl);
        sp.n_parallel = 2;
        sp.n_ctx      = 512;
        sp.speculative.type               = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.speculative.draft.mparams.path = dft_path.string();
        sp.speculative.draft.n_gpu_layers = ngl;
        sp.speculative.draft.n_max        = 0; // forces COMMON_CONTEXT_SEQ_RM_TYPE_FULL (no rollback planes)
        sp.speculative.draft.n_min        = 0;
        sp.speculative.draft.p_min        = 0.0f;

        server_runner srv(sp);
        if (!srv.loaded) {
            std::fprintf(stderr, "[%s] F4 failed to load full-ckpt server\n", label);
            return false;
        }
        auto req_spec = sp.speculative;
        req_spec.draft.n_max          = 3;
        req_spec.draft.p_min          = 0.0f;
        req_spec.draft.p_min_explicit = true;

        server_completion got_a, got_b;
        std::thread ta([&] { got_a = run_server_completion(srv.server, req_spec, prompt_a, n_predict); });
        std::thread tb([&] { got_b = run_server_completion(srv.server, req_spec, prompt_b, n_predict); });
        ta.join();
        tb.join();

        if (!got_a.ok || !got_b.ok || got_a.tokens != ref_a.tokens || got_b.tokens != ref_b.tokens) {
            std::fprintf(stderr, "[%s] F4 full-ckpt per-request n_max=3 mismatch (a=%d/%zu b=%d/%zu)\n",
                    label, got_a.ok ? 1 : 0, got_a.tokens.size(), got_b.ok ? 1 : 0, got_b.tokens.size());
            return false;
        }
    }

    // F8: Preserving deferred predraft decisions across scheduling ticks so adaptive probing
    // measures every warm-up length (1, 2, 3) rather than re-calling choose() on deferred ticks.
    {
        const llama_tokens prompt_c = { 3, 9, 15, 21, 27, 33 };
        const int n_pred_f8 = 36;
        const auto ref_a8 = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_a, n_pred_f8 } }).front();
        const auto ref_b8 = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_b, n_pred_f8 } }).front();
        const auto ref_c8 = run_concurrent_streamed_tasks(plain.server, { { plain_params.speculative, prompt_c, n_pred_f8 } }).front();
        if (!ref_a8.ok || !ref_b8.ok || !ref_c8.ok ||
                (int) ref_a8.tokens.size() != n_pred_f8 ||
                (int) ref_b8.tokens.size() != n_pred_f8 ||
                (int) ref_c8.tokens.size() != n_pred_f8) {
            std::fprintf(stderr, "[%s] F8 plain references failed\n", label);
            return false;
        }

        common_params sp = make_server_params(tgt_path, ngl);
        sp.n_parallel = 3;
        sp.n_ctx      = 768;
        sp.n_batch    = 6;
        sp.n_ubatch   = 6;
        sp.speculative.type               = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.speculative.draft.mparams.path = dft_path.string();
        sp.speculative.draft.n_gpu_layers = ngl;
        sp.speculative.draft.n_max        = 3;
        sp.speculative.draft.n_min        = 0;
        sp.speculative.draft.p_min        = 0.0f;

        server_runner srv(sp);
        if (!srv.loaded) {
            std::fprintf(stderr, "[%s] F8 failed to load 3-slot server\n", label);
            return false;
        }

        auto spec_plain = sp.speculative;
        spec_plain.draft.n_max = 0;

        auto spec_fixed = sp.speculative;
        spec_fixed.draft.n_max          = 3;
        spec_fixed.draft.n_min          = 3;
        spec_fixed.draft.p_min          = 0.0f;
        spec_fixed.draft.p_min_explicit = true;

        auto spec_adapt = sp.speculative;
        spec_adapt.draft.n_max          = 3;
        spec_adapt.draft.n_min          = 0;
        spec_adapt.draft.p_min          = 0.0f;
        spec_adapt.draft.p_min_explicit = true;

        const auto res = run_concurrent_streamed_tasks(srv.server, {
            { spec_plain, prompt_a, n_pred_f8, /*id_slot=*/0 },
            { spec_fixed, prompt_b, n_pred_f8, /*id_slot=*/1 },
            { spec_adapt, prompt_c, n_pred_f8, /*id_slot=*/2 },
        });
        if (res.size() != 3 || !res[0].ok || !res[1].ok || !res[2].ok ||
                res[0].tokens != ref_a8.tokens || res[1].tokens != ref_b8.tokens || res[2].tokens != ref_c8.tokens) {
            std::fprintf(stderr, "[%s] F8 parity mismatch\n", label);
            return false;
        }
        const auto * adapt2 = srv.server.get_speculative_adapt(2);
        const int cn1 = (adapt2 && adapt2->cn_len.size() > 1) ? adapt2->cn_len[1] : 0;
        const int cn2 = (adapt2 && adapt2->cn_len.size() > 2) ? adapt2->cn_len[2] : 0;
        const int cn3 = (adapt2 && adapt2->cn_len.size() > 3) ? adapt2->cn_len[3] : 0;
        const int c1  = (adapt2 && adapt2->c_len.size()  > 1) ? adapt2->c_len[1]  : 0;
        const int c2  = (adapt2 && adapt2->c_len.size()  > 2) ? adapt2->c_len[2]  : 0;
        const int c3  = (adapt2 && adapt2->c_len.size()  > 3) ? adapt2->c_len[3]  : 0;
        if (cn1 <= 0 || cn2 <= 0 || cn3 <= 0 || c1 <= 0 || c2 <= 0 || c3 <= 0) {
            std::fprintf(stderr, "[%s] F8 deferred adaptive slot missed warm-up measurement: cn_len[1..3]=%d/%d/%d c_len[1..3]=%d/%d/%d\n",
                    label, cn1, cn2, cn3, c1, c2, c3);
            return false;
        }
    }

    // F9: Context shift on slot 0 must clear only slot 0's draft sequence (not global seq_id=-1),
    // so slot 1 continues drafting uninterrupted on the shared paired DFlash2 drafter.
    {
        const auto mg_tgt_path = tgt_path.parent_path() / "tiny-mg-f9.gguf";
        const auto mg_dft_path = tgt_path.parent_path() / "tiny-mg-dflash2-f9.gguf";
        {
            constexpr int32_t kMgLayers = 2;
            constexpr int32_t kMgFf     = 128;
            gguf_builder b;
            b.rng = 0x517cc1b727220a95ULL;
            gguf_set_val_str(b.ctx, "general.architecture", "muse-glimmer");
            gguf_set_val_str(b.ctx, "general.name", "tiny-mg-f9");
            gguf_set_val_u32(b.ctx, "muse-glimmer.context_length", 256);
            gguf_set_val_u32(b.ctx, "muse-glimmer.embedding_length", kEmbd);
            gguf_set_val_u32(b.ctx, "muse-glimmer.block_count", kMgLayers);
            gguf_set_val_u32(b.ctx, "muse-glimmer.feed_forward_length", kMgFf);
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
            add_shared_vocab(b.ctx, "qwen4");

            b.add_f32("token_embd.weight",  { kEmbd, kVocab }, 0.25f);
            b.add_f32("output_norm.weight", { kEmbd }, 0.05f, 1.0f);
            b.add_f32("output.weight",      { kEmbd, kVocab }, 0.25f);
            for (int32_t il = 0; il < kMgLayers; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                b.add_f32(p + "attn_norm.weight",           { kEmbd }, 0.05f, 1.0f);
                b.add_f32(p + "post_attention_norm.weight", { kEmbd }, 0.05f, 1.0f);
                b.add_f32(p + "attn_q.weight",              { kEmbd, kEmbd }, 0.15f);
                b.add_f32(p + "attn_k.weight",              { kEmbd, kEmbd }, 0.15f);
                b.add_f32(p + "attn_v.weight",              { kEmbd, kEmbd }, 0.15f);
                b.add_f32(p + "attn_output.weight",         { kEmbd, kEmbd }, 0.15f);
                b.add_f32(p + "attn_q_norm.weight",         { kHeadK }, 0.05f, 1.0f);
                b.add_f32(p + "attn_k_norm.weight",         { kHeadK }, 0.05f, 1.0f);
                b.add_f32(p + "attn_gate.weight",           { kEmbd, kHead * kHeadK }, 0.15f);
                b.add_f32(p + "ffn_norm.weight",            { kEmbd }, 0.05f, 1.0f);
                b.add_f32(p + "post_ffw_norm.weight",       { kEmbd }, 0.05f, 1.0f);
                b.add_f32(p + "ffn_gate.weight",            { kEmbd, kMgFf }, 0.15f);
                b.add_f32(p + "ffn_up.weight",              { kEmbd, kMgFf }, 0.15f);
                b.add_f32(p + "ffn_down.weight",            { kMgFf, kEmbd }, 0.15f);
            }
            if (!b.write(mg_tgt_path)) {
                std::fprintf(stderr, "[%s] F9 failed to write muse-glimmer fixture\n", label);
                return false;
            }
        }
        {
            constexpr int32_t kDftLayers    = 2;
            constexpr int32_t kDftFf        = 128;
            constexpr int32_t kBlockSize    = 4;
            constexpr int32_t kSelectorRank = 16;
            constexpr int32_t kSelectorTopK = 4;
            constexpr int32_t kConvKernel   = 2;
            constexpr int32_t kConvGroup    = 16;
            gguf_builder b;
            b.rng = 0xfeedfacecafebeefULL;
            gguf_set_val_str(b.ctx, "general.architecture", "dflash");
            gguf_set_val_str(b.ctx, "general.name", "tiny-mg-dflash2-f9");
            gguf_set_val_u32(b.ctx, "dflash.context_length", 256);
            gguf_set_val_u32(b.ctx, "dflash.embedding_length", kEmbd);
            gguf_set_val_u32(b.ctx, "dflash.block_count", kDftLayers);
            gguf_set_val_u32(b.ctx, "dflash.feed_forward_length", kDftFf);
            gguf_set_val_u32(b.ctx, "dflash.attention.head_count", kHead);
            gguf_set_val_u32(b.ctx, "dflash.attention.head_count_kv", kHead);
            gguf_set_val_u32(b.ctx, "dflash.attention.key_length", kHeadK);
            gguf_set_val_u32(b.ctx, "dflash.attention.value_length", kHeadK);
            gguf_set_val_f32(b.ctx, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
            gguf_set_val_f32(b.ctx, "dflash.rope.freq_base", 1000000.0f);
            gguf_set_val_u32(b.ctx, "dflash.rope.dimension_count", kHeadK);
            gguf_set_val_u32(b.ctx, "dflash.block_size", kBlockSize);
            gguf_set_val_u32(b.ctx, "dflash.attention.sliding_window", 64);
            const int8_t swa_pat[kDftLayers] = { 1, 1 };
            gguf_set_arr_data(b.ctx, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, kDftLayers);
            const int32_t tgt_layers[2] = { 0, 1 };
            gguf_set_arr_data(b.ctx, "dflash.target_layers", GGUF_TYPE_INT32, tgt_layers, 2);
            gguf_set_val_bool(b.ctx, "dflash.attention.causal", true);
            gguf_set_val_u32(b.ctx, "dflash.conv_kernel_size", kConvKernel);
            gguf_set_val_u32(b.ctx, "dflash.conv_group_size", kConvGroup);
            gguf_set_val_u32(b.ctx, "dflash.selector_rank", kSelectorRank);
            gguf_set_val_u32(b.ctx, "dflash.selector_top_k", kSelectorTopK);
            gguf_set_val_f32(b.ctx, "dflash.logit_scale", 1.0f);
            add_shared_vocab(b.ctx, "qwen4");

            b.add_f32("selector_predecessor.weight", { kSelectorRank, kVocab }, 0.1f);
            b.add_f32("selector_successor.weight",   { kSelectorRank, kVocab }, 0.1f);
            b.add_f32("selector_hidden.weight",      { kEmbd, kSelectorRank },  0.1f);
            b.add_f32("fc.weight",                   { kEmbd * 2, kEmbd },      0.08f);
            b.add_f32("enc.output_norm.weight",      { kEmbd }, 0.02f, 1.0f);
            b.add_f32("output_norm.weight",          { kEmbd }, 0.02f, 1.0f);

            const int64_t groups = kEmbd / kConvGroup;
            const int64_t conv_proj_dim = 2 * kConvKernel * groups;
            for (int32_t i = 0; i < kDftLayers; ++i) {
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
                b.add_f32(p + "ffn_gate.weight",       { kEmbd, kDftFf }, 0.08f);
                b.add_f32(p + "ffn_up.weight",         { kEmbd, kDftFf }, 0.08f);
                b.add_f32(p + "ffn_down.weight",       { kDftFf, kEmbd }, 0.08f);
            }
            if (!b.write(mg_dft_path)) {
                std::fprintf(stderr, "[%s] F9 failed to write dflash2 fixture\n", label);
                return false;
            }
        }

        common_params sp = make_server_params(mg_tgt_path, ngl);
        sp.n_parallel = 2;
        sp.n_ctx      = 512; // 256 per slot with kv_unified=false (matches minimum per-seq padding)
        sp.n_batch    = 512; // fit both prompts (255 + 8) in the first batch
        sp.n_ubatch   = 512;
        sp.n_keep     = 4;
        sp.kv_unified = false;
        sp.swa_full   = true;
        sp.ctx_shift  = true;
        sp.speculative.type               = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.speculative.draft.mparams.path = mg_dft_path.string();
        sp.speculative.draft.n_gpu_layers = ngl;
        sp.speculative.draft.n_max        = 2;
        sp.speculative.draft.n_min        = 0;
        sp.speculative.draft.p_min        = 0.0f;

        server_runner srv(sp);
        if (!srv.loaded) {
            std::fprintf(stderr, "[%s] F9 failed to load muse-glimmer server\n", label);
            return false;
        }

        llama_tokens prompt_shift;
        prompt_shift.reserve(255);
        for (int i = 0; i < 255; ++i) {
            prompt_shift.push_back((i * 5 + 1) % 60);
        }
        const llama_tokens prompt_peer = { 2, 7, 13, 19, 25, 31, 37, 43 };
        const int n_pred_f9 = 24;

        auto spec_fixed1 = sp.speculative;
        spec_fixed1.draft.n_max          = 1;
        spec_fixed1.draft.n_min          = 1;
        spec_fixed1.draft.p_min          = 0.0f;
        spec_fixed1.draft.p_min_explicit = true;

        // Run solo baseline in a separate server instance so slot 1 in srv starts with a cold prompt cache
        // and prefills in tick 1 in lockstep with slot 0 (no out-of-phase cached predraft masking shift).
        server_runner srv_solo(sp);
        if (!srv_solo.loaded) {
            std::fprintf(stderr, "[%s] F9 failed to load solo server\n", label);
            return false;
        }
        const auto solo_peer = run_concurrent_streamed_tasks(srv_solo.server, {
            { spec_fixed1, prompt_peer, n_pred_f9, /*id_slot=*/1 },
        }).front();
        if (!solo_peer.ok || (int) solo_peer.tokens.size() != n_pred_f9 || solo_peer.draft_n < 16) {
            std::fprintf(stderr, "[%s] F9 solo peer baseline failed (ok=%d tok=%zu draft_n=%d)\n",
                    label, solo_peer.ok ? 1 : 0, solo_peer.tokens.size(), solo_peer.draft_n);
            return false;
        }

        // With 255 prompt tokens, slot 0 reaches the 256-token shift threshold on its first
        // generation update after prefill, before slot 1 has cached a predraft.
        const auto res = run_concurrent_streamed_tasks(srv.server, {
            { spec_fixed1, prompt_shift, n_pred_f9, /*id_slot=*/0 },
            { spec_fixed1, prompt_peer,  n_pred_f9, /*id_slot=*/1 },
        });
        if (res.size() != 2 || !res[0].ok || !res[1].ok ||
                (int) res[0].tokens.size() != n_pred_f9 ||
                res[1].tokens != solo_peer.tokens) {
            std::fprintf(stderr, "[%s] F9 parity mismatch across peer shift (s0=%d/%zu s1=%d/%zu)\n",
                    label, res[0].ok ? 1 : 0, res[0].tokens.size(), res[1].ok ? 1 : 0, res[1].tokens.size());
            return false;
        }
        if (!res[0].truncated) {
            std::fprintf(stderr, "[%s] F9 slot 0 did not trigger context shift (truncated=0)\n", label);
            return false;
        }
        if (res[1].draft_n != solo_peer.draft_n) {
            std::fprintf(stderr, "[%s] F9 slot 0 context shift wiped slot 1 draft KV: concurrent draft_n=%d solo draft_n=%d\n",
                    label, res[1].draft_n, solo_peer.draft_n);
            return false;
        }
    }

    std::printf("PASS %s (F1 mixed-pmin/ngram-nmin, F2 3-slot independent-rr, F3 mid-gen ngram, F4 full-ckpt, F5 owner-impl, F8 deferred-adapt, F9 shift-isolation)\n", label);
    return true;
}

bool test_server_slot_draft_ngl(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path) {
    // Regression for F6: --gpu-layers 0 --spec-draft-ngl all (-2) must pass -2 to the draft loader
    // rather than substituting the target's n_gpu_layers (0).
    common_params params = make_server_params(tgt_path, /*ngl=*/0);
    params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    params.speculative.draft.mparams.path = dft_path.string();
    params.speculative.draft.n_gpu_layers = -2; // "all"
    params.speculative.draft.n_max = 3;

    server_runner run(params);
    if (!run.loaded) {
        std::fprintf(stderr, "[%s] failed to load server with target ngl=0 and draft ngl=all (-2)\n", label);
        return false;
    }
    const llama_model * dft = params.speculative.draft.model;
    if (!dft || dft->layers.empty()) {
        std::fprintf(stderr, "[%s] draft model missing layers after load\n", label);
        return false;
    }
    const bool has_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    bool dft_has_gpu_tensor = false;
    for (const auto & entry : dft->tensors_by_name) {
        const ggml_tensor * t = entry.second;
        if (!t || !t->buffer) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            dft_has_gpu_tensor = true;
            break;
        }
    }
    if (has_gpu && !dft_has_gpu_tensor) {
        std::fprintf(stderr, "[%s] expected draft ngl=all (-2) to place draft tensors on GPU even with target ngl=0\n",
                label);
        return false;
    }
    const server_completion got = run_server_completion(run.server, params.speculative, { 1, 5, 11, 17, 23, 29 }, 8);
    if (!got.ok || got.tokens.size() != 8) {
        std::fprintf(stderr, "[%s] completion failed with target ngl=0 and draft ngl=all (-2)\n", label);
        return false;
    }
    std::printf("[PASS] %s (target ngl=0, draft ngl=-2 -> dft_gpu_tensor=%d)\n",
            label, dft_has_gpu_tensor ? 1 : 0);
    return true;
}

bool test_server_completion_dflash2_p_min(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    // Regression for F8: request-level "speculative.p_min" on /completion must set p_min_explicit
    // so DFlash2 honors per-request confidence thresholds while default/null requests keep proposing.
    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29 };
    const int n_predict = 12;

    common_params plain_params = make_server_params(tgt_path, ngl);
    plain_params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    server_runner plain(plain_params);
    if (!plain.loaded) {
        std::fprintf(stderr, "[%s] failed to load plain server\n", label);
        return false;
    }
    const server_completion base = run_server_completion(plain.server, plain_params.speculative, prompt, n_predict);
    if (!base.ok || (int) base.tokens.size() != n_predict) {
        std::fprintf(stderr, "[%s] plain server baseline failed\n", label);
        return false;
    }

    common_params params = make_server_params(tgt_path, ngl);
    params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    params.speculative.draft.mparams.path = dft_path.string();
    params.speculative.draft.n_gpu_layers = ngl;
    params.speculative.draft.n_max = 3;
    params.speculative.draft.n_min = 3; // fix length so adaptive length-0 does not mask request p_min
    // Leave default p_min = 0.75f with p_min_explicit = false, matching CLI without --spec-draft-p-min.
    params.speculative.draft.p_min = 0.75f;
    params.speculative.draft.p_min_explicit = false;

    server_runner run(params);
    if (!run.loaded) {
        std::fprintf(stderr, "[%s] failed to load DFlash2 server\n", label);
        return false;
    }

    server_routes routes(params, run.server);
    routes.update_meta(run.server);

    const auto post_cmpl = [&](const nlohmann::json & extra, llama_tokens & out_tokens, int & out_draft_n) -> bool {
        nlohmann::json body = {
            { "prompt",        prompt },
            { "n_predict",     n_predict },
            { "temperature",   0.0 },
            { "ignore_eos",    true },
            { "stream",        false },
            { "return_tokens", true },
        };
        for (auto it = extra.begin(); it != extra.end(); ++it) {
            body[it.key()] = it.value();
        }
        const auto never_stop = []() { return false; };
        server_http_req req { {}, {}, "/completion", "", body.dump(), {}, never_stop };
        auto res = routes.post_completions(req);
        if (!res || res->status != 200 || res->is_stream()) {
            std::fprintf(stderr, "[%s] /completion failed (status=%d)\n", label, res ? res->status : -1);
            return false;
        }
        const auto parsed = nlohmann::json::parse(res->data);
        out_tokens = parsed.at("tokens").get<llama_tokens>();
        out_draft_n = parsed.at("timings").value("draft_n", 0);
        return true;
    };

    llama_tokens toks_default, toks_null, toks_high, toks_zero;
    int draft_default = -1, draft_null = -1, draft_high = -1, draft_zero = -1;
    if (!post_cmpl(nlohmann::json::object(), toks_default, draft_default) ||
            !post_cmpl(nlohmann::json{{"speculative.p_min", nullptr}}, toks_null, draft_null) ||
            !post_cmpl(nlohmann::json{{"speculative.p_min", 1.0}}, toks_high, draft_high) ||
            !post_cmpl(nlohmann::json{{"speculative.p_min", 0.0}}, toks_zero, draft_zero)) {
        return false;
    }

    if (toks_default != base.tokens || toks_null != base.tokens ||
            toks_high != base.tokens || toks_zero != base.tokens) {
        std::fprintf(stderr, "[%s] completion token mismatch against greedy baseline\n", label);
        return false;
    }
    if (draft_default <= 0 || draft_null <= 0 || draft_zero <= 0) {
        std::fprintf(stderr, "[%s] expected DFlash2 proposals for default/null/0.0 p_min (got %d/%d/%d)\n",
                label, draft_default, draft_null, draft_zero);
        return false;
    }
    if (draft_high != 0) {
        std::fprintf(stderr, "[%s] expected request speculative.p_min=1.0 to suppress DFlash2 proposals, got draft_n=%d\n",
                label, draft_high);
        return false;
    }

    std::printf("[PASS] %s (/completion DFlash2 draft_n: default=%d null=%d p_min=1.0->%d p_min=0.0->%d)\n",
            label, draft_default, draft_null, draft_high, draft_zero);
    return true;
}

bool test_server_paired_decode_probe(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    // Regression for F10: --ssd-decode-probe with a paired drafter must ingest features across all
    // verified batch widths (n_rows >= 2) while keeping n_rows=1 plain and maintaining draft cache continuity.
    common_params params = make_server_params(tgt_path, ngl);
    params.n_ctx = 256;
    params.n_batch = 64;
    params.n_ubatch = 64;
    params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    params.speculative.draft.mparams.path = dft_path.string();
    params.speculative.draft.n_gpu_layers = ngl;
    params.speculative.draft.n_max = 3;
    params.speculative.draft.n_min = 0;

    server_context ctx_server;
    std::string probe_json;
    const int rc = server_decode_probe(ctx_server, params, &probe_json);
    if (rc != 0) {
        std::fprintf(stderr, "[%s] server_decode_probe returned %d\n", label, rc);
        return false;
    }
    const auto parsed = nlohmann::json::parse(probe_json);
    if (parsed.value("version", 0) != 1 || parsed.value("steps", 0) != 8 ||
            !parsed.contains("rows") || parsed.at("rows").size() != 4 ||
            !parsed.contains("draft") || !parsed.at("draft").is_object()) {
        std::fprintf(stderr, "[%s] unexpected probe JSON shape: %s\n", label, probe_json.c_str());
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        const auto & row = parsed.at("rows").at(i);
        if (row.value("rows", 0) != i + 1 || row.value("dense_ms", -1.0) < 0.0) {
            std::fprintf(stderr, "[%s] invalid probe row %d: %s\n", label, i, row.dump().c_str());
            return false;
        }
    }

    // N_PROMPT (32) + N_DECODE_WARM_UP (6) + (N_WARM_UP + N_MEASURED) (10) * (1 + 2 + 3 + 4) = 138 ingested tokens total.
    const size_t expected_ingested = 32 + 6 + 10 * (1 + 2 + 3 + 4);
    const size_t got_ingested = common_speculative_paired_ingested_tokens(ctx_server.get_speculative(0));
    if (got_ingested != expected_ingested) {
        std::fprintf(stderr, "[%s] expected paired decode probe to ingest %zu tokens, got %zu\n",
                label, expected_ingested, got_ingested);
        return false;
    }

    std::printf("[PASS] %s (rows=1..4, ingested=%zu tokens, d1=%.3f d2=%.3f d3=%.3f d4=%.3f draft=%.3f ms)\n",
            label, got_ingested,
            parsed.at("rows").at(0).at("dense_ms").get<double>(),
            parsed.at("rows").at(1).at("dense_ms").get<double>(),
            parsed.at("rows").at(2).at("dense_ms").get<double>(),
            parsed.at("rows").at(3).at("dense_ms").get<double>(),
            parsed.at("draft").at("dense_ms").get<double>());
    return true;
}
#endif

bool test_multiseq_layer_inp_order(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    // Regression for F7: hybrid multi-sequence batches with unequal lengths (including rows without
    // logits) must preserve original batch row order in captured layer inputs before and after
    // output_reorder(), and feed identical features to paired drafters as single-sequence decodes.
    const std::vector<int32_t> taps = { 1, 3, 4 };
    const llama_tokens seq0 = { 1, 5, 11 };
    const llama_tokens seq1 = { 29 };

    auto make_ctx = [&](uint32_t n_seq_max) -> llama_context * {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = 32;
        cp.n_ubatch = 32;
        cp.n_seq_max = n_seq_max;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        llama_context * c = llama_init_from_model(tgt_model, cp);
        if (c) {
            for (int32_t il : taps) {
                llama_set_embeddings_layer_inp(c, (uint32_t) il, true);
            }
        }
        return c;
    };

    const auto capture_single = [&](const llama_tokens & toks, std::vector<std::vector<float>> & out_rows) -> bool {
        llama_context * c = make_ctx(1);
        if (!c) {
            return false;
        }
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            common_batch_add(b, toks[i], (llama_pos) i, { 0 }, i + 1 == toks.size());
        }
        const int rc = llama_decode(c, b);
        if (rc == 0) {
            llama_synchronize(c);
            out_rows.resize(taps.size());
            for (size_t t = 0; t < taps.size(); ++t) {
                const float * ptr = llama_get_embeddings_layer_inp(c, (uint32_t) taps[t]);
                if (!ptr) {
                    llama_batch_free(b);
                    llama_free(c);
                    return false;
                }
                out_rows[t].assign(ptr, ptr + toks.size() * (size_t) kEmbd);
            }
        }
        llama_batch_free(b);
        llama_free(c);
        return rc == 0;
    };

    std::vector<std::vector<float>> ref0, ref1;
    if (!capture_single(seq0, ref0) || !capture_single(seq1, ref1)) {
        std::fprintf(stderr, "[%s] failed single-sequence reference capture\n", label);
        return false;
    }

    auto check_rows = [&](llama_context * c, const char * phase, const std::vector<std::pair<int, int>> & mapping) -> bool {
        for (size_t t = 0; t < taps.size(); ++t) {
            const float * got = llama_get_embeddings_layer_inp(c, (uint32_t) taps[t]);
            if (!got) {
                std::fprintf(stderr, "[%s] %s missing layer_inp[%d]\n", label, phase, taps[t]);
                return false;
            }
            for (size_t row = 0; row < mapping.size(); ++row) {
                const int seq = mapping[row].first;
                const int pos = mapping[row].second;
                const float * want = (seq == 0 ? ref0[t].data() : ref1[t].data()) + (size_t) pos * kEmbd;
                float max_diff = 0.0f;
                for (int k = 0; k < kEmbd; ++k) {
                    max_diff = std::max(max_diff, std::fabs(got[row * (size_t) kEmbd + k] - want[k]));
                }
                if (max_diff > 1e-3f) {
                    std::fprintf(stderr, "[%s] %s layer %d row %zu (seq=%d pos=%d) max_diff=%g\n",
                            label, phase, taps[t], row, seq, pos, (double) max_diff);
                    return false;
                }
            }
        }
        return true;
    };

    llama_context * multi = make_ctx(2);
    if (!multi) {
        std::fprintf(stderr, "[%s] failed to init multi-seq context\n", label);
        return false;
    }

    // Case A: grouped unequal lengths [seq0@0 (no logit), seq0@1 (no logit), seq0@2 (logit), seq1@0 (logit)].
    // Hybrid split_equal executes ubatch0=[0,3] then ubatch1=[1,2], and out_ids=[3,2] triggers output_reorder().
    {
        llama_batch b = llama_batch_init(4, 0, 1);
        common_batch_add(b, seq0[0], 0, { 0 }, false);
        common_batch_add(b, seq0[1], 1, { 0 }, false);
        common_batch_add(b, seq0[2], 2, { 0 }, true);
        common_batch_add(b, seq1[0], 0, { 1 }, true);
        const std::vector<std::pair<int, int>> expected_map = { {0, 0}, {0, 1}, {0, 2}, {1, 0} };

        if (llama_decode(multi, b) != 0) {
            std::fprintf(stderr, "[%s] grouped multi-seq decode failed\n", label);
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        llama_synchronize(multi);
        if (!check_rows(multi, "grouped-before-reorder", expected_map)) {
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        // Trigger output_reorder() via logits lookup and ensure embd_layer_inp rows stay untouched.
        if (!llama_get_logits_ith(multi, 2) || !llama_get_logits_ith(multi, 3)) {
            std::fprintf(stderr, "[%s] missing logits for grouped multi-seq batch\n", label);
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        if (!check_rows(multi, "grouped-after-reorder", expected_map)) {
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        llama_batch_free(b);
    }

    // Case B: interleaved unequal lengths + end-to-end paired drafter parity for both sequences.
    llama_memory_clear(llama_get_memory(multi), true);

    llama_model_params dmparams = llama_model_default_params();
    dmparams.n_gpu_layers = ngl;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), dmparams);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load DFlash2 draft model\n", label);
        llama_free(multi);
        return false;
    }

    auto make_spec = [&](llama_context * tgt_c) -> common_speculative * {
        common_params_speculative sp;
        sp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.draft.model = dft_model;
        sp.draft.n_max = 3;
        sp.draft.n_min = 0;
        sp.draft.p_min = 0.0f;
        sp.draft.cparams = llama_context_default_params();
        sp.draft.cparams.n_ctx = 128;
        sp.draft.cparams.n_batch = 32;
        sp.draft.cparams.n_ubatch = 32;
        sp.draft.cparams.n_threads = 2;
        sp.draft.cparams.n_threads_batch = 2;
        return common_speculative_init(sp, tgt_c);
    };

    auto draft_single = [&](const llama_tokens & toks, llama_token anchor, llama_tokens & out) -> bool {
        llama_context * c = make_ctx(1);
        common_speculative * sp = c ? make_spec(c) : nullptr;
        if (!c || !sp) {
            common_speculative_free(sp);
            llama_free(c);
            return false;
        }
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            common_batch_add(b, toks[i], (llama_pos) i, { 0 }, i + 1 == toks.size());
        }
        bool good = llama_decode(c, b) == 0 && common_speculative_process(sp, b, 0);
        if (good) {
            common_params_speculative dp;
            dp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
            dp.draft.n_max = 3;
            dp.draft.n_min = 0;
            dp.draft.p_min = 0.0f;
            out = common_speculative_draft(sp, dp, toks, anchor);
        }
        llama_batch_free(b);
        common_speculative_free(sp);
        llama_free(c);
        return good && !out.empty();
    };

    llama_tokens want_draft0, want_draft1;
    if (!draft_single(seq0, 7, want_draft0) || !draft_single(seq1, 9, want_draft1)) {
        std::fprintf(stderr, "[%s] single-sequence paired draft baseline failed\n", label);
        llama_model_free(dft_model);
        llama_free(multi);
        return false;
    }

    common_speculative * spec0 = make_spec(multi);
    common_speculative * spec1 = make_spec(multi);
    bool ok = spec0 != nullptr && spec1 != nullptr;
    if (ok) {
        llama_batch b = llama_batch_init(4, 0, 1);
        common_batch_add(b, seq0[0], 0, { 0 }, false);
        common_batch_add(b, seq1[0], 0, { 1 }, true);
        common_batch_add(b, seq0[1], 1, { 0 }, false);
        common_batch_add(b, seq0[2], 2, { 0 }, true);
        const std::vector<std::pair<int, int>> interleaved_map = { {0, 0}, {1, 0}, {0, 1}, {0, 2} };

        ok = llama_decode(multi, b) == 0;
        if (ok) {
            llama_synchronize(multi);
            ok = check_rows(multi, "interleaved", interleaved_map)
              && common_speculative_process(spec0, b, 0)
              && common_speculative_process(spec1, b, 1);
        }
        if (ok) {
            common_params_speculative dp;
            dp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
            dp.draft.n_max = 3;
            dp.draft.n_min = 0;
            dp.draft.p_min = 0.0f;
            const llama_tokens got_draft0 = common_speculative_draft(spec0, dp, seq0, 7);
            const llama_tokens got_draft1 = common_speculative_draft(spec1, dp, seq1, 9);
            if (got_draft0 != want_draft0 || got_draft1 != want_draft1) {
                std::fprintf(stderr, "[%s] multi-seq paired drafts diverged from single-seq baselines\n", label);
                ok = false;
            }
        }
        llama_batch_free(b);
    }

    common_speculative_free(spec1);
    common_speculative_free(spec0);
    llama_model_free(dft_model);
    llama_free(multi);
    if (ok) {
        std::printf("[PASS] %s (grouped + interleaved multi-seq layer_inp & paired drafts match)\n", label);
    }
    return ok;
}

// Regression for F1:
// 1. A full-capacity (n_tokens == draft ubatch == 64) single-slot M-RoPE prompt through
//    common_speculative_process() must not write past the 1D inject_dev.pos allocation and must
//    match host-only drafting.
// 2. An explicit M-RoPE embedding batch (!batch.token && batch.embd) with distinct 4D spatial
//    coordinates (plane 1 != plane 0) must stay on the host inject path, preserving spatial coords
//    instead of broadcasting plane 0.
bool test_mrope_single_slot_full_cap_and_spatial(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    llama_model_params dmparams = llama_model_default_params();
    dmparams.n_gpu_layers = ngl;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), dmparams);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load DFlash2 draft model\n", label);
        return false;
    }

    constexpr int32_t kCap = 64;
    auto make_pair = [&](bool force_host_only, llama_context *& out_tgt, common_speculative *& out_spec) -> bool {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256; cp.n_batch = kCap; cp.n_ubatch = kCap;
        cp.n_seq_max = 1; cp.n_threads = 2; cp.n_threads_batch = 2;
        out_tgt = llama_init_from_model(tgt_model, cp);
        if (!out_tgt) { return false; }

        common_params_speculative sp;
        sp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.draft.model = dft_model;
        sp.draft.cparams = cp;
        sp.draft.n_max = 3;
        sp.draft.n_min = 0;
        sp.draft.p_min = 0.0f;
        out_spec = common_speculative_init(sp, out_tgt);
        if (!out_spec) {
            llama_free(out_tgt);
            out_tgt = nullptr;
            return false;
        }
        if (force_host_only) {
            llama_set_embeddings_layer_inp_lazy(out_tgt, false);
        }
        return true;
    };

    common_params_speculative dp;
    dp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    dp.draft.n_max = 3;
    dp.draft.n_min = 0;
    dp.draft.p_min = 0.0f;

    bool ok = true;

    // Part 1: Full-capacity (64-token == capacity) single-slot M-RoPE text prompt.
    {
        llama_tokens full_prompt;
        full_prompt.reserve(kCap);
        for (int32_t i = 0; i < kCap; ++i) {
            full_prompt.push_back((llama_token) ((i * 7 + 3) % 58 + 1));
        }
        auto run_full = [&](bool force_host, llama_tokens & out_draft) -> bool {
            llama_context * tgt = nullptr;
            common_speculative * spec = nullptr;
            if (!make_pair(force_host, tgt, spec)) { return false; }
            llama_batch b = llama_batch_init(kCap, 0, 1);
            for (int32_t i = 0; i < kCap; ++i) {
                common_batch_add(b, full_prompt[(size_t) i], i, { 0 }, i + 1 == kCap);
            }
            bool step_ok = llama_decode(tgt, b) == 0 && common_speculative_process(spec, b, 0);
            if (step_ok) {
                out_draft = common_speculative_draft(spec, dp, full_prompt, 11);
                step_ok = !out_draft.empty();
            }
            llama_batch_free(b);
            common_speculative_free(spec);
            llama_free(tgt);
            return step_ok;
        };
        llama_tokens ref_draft, dev_draft;
        if (!run_full(true, ref_draft) || !run_full(false, dev_draft) || ref_draft != dev_draft) {
            std::fprintf(stderr, "[%s] full-capacity single-slot M-RoPE draft mismatch or failure\n", label);
            ok = false;
        }
    }

    // Part 2: Explicit 4D M-RoPE embedding batch with distinct spatial coordinates (plane 1 != plane 0).
    if (ok) {
        constexpr int32_t kImgToks = 6;
        constexpr int32_t kPosDims = 4;
        std::vector<float> embd((size_t) kImgToks * kEmbd);
        for (size_t i = 0; i < embd.size(); ++i) {
            embd[i] = 0.05f * std::sin((float) (i + 1) * 0.37f);
        }
        std::vector<llama_pos> pos4d((size_t) kPosDims * kImgToks, 0);
        for (int32_t i = 0; i < kImgToks; ++i) {
            pos4d[0 * kImgToks + i] = i;          // temporal plane
            pos4d[1 * kImgToks + i] = 17 + i * 3; // distinct spatial Y plane (active in section 1)
            pos4d[2 * kImgToks + i] = 29 + i * 2; // spatial X plane
            pos4d[3 * kImgToks + i] = 0;
        }

        auto run_spatial = [&](bool force_host, llama_tokens & out_draft) -> bool {
            llama_context * tgt = nullptr;
            common_speculative * spec = nullptr;
            if (!make_pair(force_host, tgt, spec)) { return false; }

            llama_batch b = llama_batch_init(kImgToks, kEmbd, 1);
            llama_pos * orig_pos = b.pos;
            b.pos = pos4d.data();
            b.n_tokens = kImgToks;
            std::memcpy(b.embd, embd.data(), embd.size() * sizeof(float));
            for (int32_t i = 0; i < kImgToks; ++i) {
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = (i + 1 == kImgToks) ? 1 : 0;
            }
            bool step_ok = llama_decode(tgt, b) == 0 && common_speculative_process(spec, b, 0);
            if (step_ok) {
                llama_tokens hist(kImgToks, 1);
                out_draft = common_speculative_draft(spec, dp, hist, 13);
                step_ok = !out_draft.empty();
            }
            b.pos = orig_pos;
            llama_batch_free(b);
            common_speculative_free(spec);
            llama_free(tgt);
            return step_ok;
        };

        llama_tokens ref_draft, dev_draft;
        if (!run_spatial(true, ref_draft) || !run_spatial(false, dev_draft) || ref_draft != dev_draft) {
            std::fprintf(stderr, "[%s] explicit 4D M-RoPE spatial embedding draft mismatch or failure\n", label);
            ok = false;
        }
    }

    llama_model_free(dft_model);
    if (ok) {
        std::printf("[PASS] %s (full-capacity 64-tok M-RoPE + distinct 4D spatial embedding parity)\n", label);
    }
    return ok;
}

bool test_warmup_and_gf_cache_moe_parity(const char * label, llama_model * tgt_model, int32_t ngl) {
    auto make_ctx = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = 256;
        cp.n_batch   = 64;
        cp.n_ubatch  = 64;
        cp.n_seq_max = 1;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = ngl > 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        return std::unique_ptr<llama_context, decltype(&llama_free)>(
                llama_init_from_model(tgt_model, cp), llama_free);
    };

    auto decode_tokens = [](llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0) -> bool {
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            common_batch_add(b, toks[i], pos0 + (llama_pos) i, { 0 }, i + 1 == toks.size());
        }
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc == 0;
    };

    const std::vector<llama_token> prompt = { 1, 2, 3, 4, 5, 6 };

    // Reference context: never ran warmup.
    auto ctx_ref = make_ctx();
    if (!ctx_ref || !decode_tokens(ctx_ref.get(), prompt, 0) || !decode_tokens(ctx_ref.get(), { 7 }, (llama_pos) prompt.size())) {
        std::fprintf(stderr, "[%s] reference decode failed\n", label);
        return false;
    }
    const float * ref_logits_ptr = llama_get_logits_ith(ctx_ref.get(), 0);
    if (!ref_logits_ptr) {
        std::fprintf(stderr, "[%s] missing reference logits\n", label);
        return false;
    }
    std::vector<float> ref_logits(ref_logits_ptr, ref_logits_ptr + kVocab);

    // Warmup context: run 1-token warmup (routes all experts), clear memory, disable warmup,
    // decode the multi-token prompt (which would detach the 1-token warmup graph into gf_cache
    // if warmup weren't excluded/cleared), then decode the 1-token step and verify exact parity.
    auto ctx_warm = make_ctx();
    if (!ctx_warm) {
        std::fprintf(stderr, "[%s] warmup context init failed\n", label);
        return false;
    }
    llama_set_warmup(ctx_warm.get(), true);
    if (!decode_tokens(ctx_warm.get(), { kEosToken }, 0)) {
        std::fprintf(stderr, "[%s] warmup decode failed\n", label);
        return false;
    }
    llama_memory_clear(llama_get_memory(ctx_warm.get()), true);
    llama_synchronize(ctx_warm.get());
    llama_set_warmup(ctx_warm.get(), false);

    if (!decode_tokens(ctx_warm.get(), prompt, 0) || !decode_tokens(ctx_warm.get(), { 7 }, (llama_pos) prompt.size())) {
        std::fprintf(stderr, "[%s] post-warmup decode failed\n", label);
        return false;
    }
    const float * warm_logits = llama_get_logits_ith(ctx_warm.get(), 0);
    if (!warm_logits) {
        std::fprintf(stderr, "[%s] missing post-warmup logits\n", label);
        return false;
    }
    float max_diff = 0.0f;
    for (int32_t i = 0; i < kVocab; ++i) {
        max_diff = std::max(max_diff, std::fabs(ref_logits[i] - warm_logits[i]));
    }
    if (!(max_diff < 1e-4f)) {
        std::fprintf(stderr, "[%s] post-warmup 1-token decode diverged from reference (max_diff=%g)\n", label, max_diff);
        return false;
    }

    // Exercise multi-shape gf_cache alternating decode (n=1, 3, 2, 1) and compare to reference.
    const std::vector<llama_token> step_a = { 8, 9, 10 };
    const std::vector<llama_token> step_b = { 11, 12 };
    const std::vector<llama_token> step_c = { 13 };
    llama_pos pos = (llama_pos) prompt.size() + 1;
    if (!decode_tokens(ctx_ref.get(), step_a, pos) || !decode_tokens(ctx_warm.get(), step_a, pos)) {
        std::fprintf(stderr, "[%s] multi-shape step_a failed\n", label);
        return false;
    }
    pos += (llama_pos) step_a.size();
    if (!decode_tokens(ctx_ref.get(), step_b, pos) || !decode_tokens(ctx_warm.get(), step_b, pos)) {
        std::fprintf(stderr, "[%s] multi-shape step_b failed\n", label);
        return false;
    }
    pos += (llama_pos) step_b.size();
    if (!decode_tokens(ctx_ref.get(), step_c, pos) || !decode_tokens(ctx_warm.get(), step_c, pos)) {
        std::fprintf(stderr, "[%s] multi-shape step_c failed\n", label);
        return false;
    }
    const float * ref_final  = llama_get_logits_ith(ctx_ref.get(), 0);
    const float * warm_final = llama_get_logits_ith(ctx_warm.get(), 0);
    float final_diff = 0.0f;
    for (int32_t i = 0; i < kVocab; ++i) {
        final_diff = std::max(final_diff, std::fabs(ref_final[i] - warm_final[i]));
    }
    if (!(final_diff < 1e-4f)) {
        std::fprintf(stderr, "[%s] multi-shape gf_cache decode diverged (max_diff=%g)\n", label, final_diff);
        return false;
    }
    std::fprintf(stderr, "[%s] OK (warmup_diff=%g, gf_cache_diff=%g)\n", label, max_diff, final_diff);
    return true;
}

bool write_muse_glimmer_gguf(
        const std::filesystem::path & path,
        float output_weight_mul = 1.0f,
        float output_scale      = 0.0f) {
    gguf_builder b;
    b.rng = 0x13579bdf2468ace0ULL;

    constexpr int32_t n_layer = 2;
    constexpr int32_t n_ff    = 128;

    gguf_set_val_str(b.ctx, "general.architecture", "muse-glimmer");
    gguf_set_val_str(b.ctx, "general.name", "tiny-muse-glimmer");
    gguf_set_val_u32(b.ctx, "muse-glimmer.context_length", 256);
    gguf_set_val_u32(b.ctx, "muse-glimmer.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "muse-glimmer.block_count", n_layer);
    gguf_set_val_u32(b.ctx, "muse-glimmer.feed_forward_length", n_ff);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(b.ctx, "muse-glimmer.rope.freq_base", 500000.0f);
    gguf_set_val_u32(b.ctx, "muse-glimmer.rope.dimension_count", kHeadK);
    gguf_set_val_f32(b.ctx, "muse-glimmer.logit_scale", 1.0f);
    gguf_set_val_f32(b.ctx, "muse-glimmer.final_logit_softcapping", 0.0f);
    gguf_set_val_u32(b.ctx, "muse-glimmer.attention.sliding_window", 64);
    const uint32_t swa_pat[n_layer] = { 1, 0 };
    gguf_set_arr_data(b.ctx, "muse-glimmer.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_pat, n_layer);
    add_shared_vocab(b.ctx, "qwen4");

    b.add_f32("token_embd.weight",  { kEmbd, kVocab }, 0.25f);
    b.add_f32("output_norm.weight", { kEmbd },         0.02f, 1.0f);
    b.add_f32("output.weight",      { kEmbd, kVocab }, 0.25f * output_weight_mul);
    if (output_scale != 0.0f) {
        b.add_f32_const("output.scale", { 1 }, output_scale);
    }

    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight",      { kEmbd },                 0.02f, 1.0f);
        b.add_f32(p + "post_attention_norm.weight", { kEmbd },                 0.02f, 1.0f);
        b.add_f32(p + "attn_q.weight",         { kEmbd, kHeadK * kHead }, 0.08f);
        b.add_f32(p + "attn_k.weight",         { kEmbd, kHeadK * kHeadKv }, 0.08f);
        b.add_f32(p + "attn_v.weight",         { kEmbd, kHeadK * kHeadKv }, 0.08f);
        b.add_f32(p + "attn_gate.weight",      { kEmbd, kHeadK * kHead }, 0.08f);
        b.add_f32(p + "attn_output.weight",    { kHeadK * kHead, kEmbd }, 0.08f);
        b.add_f32(p + "attn_q_norm.weight",    { kHeadK },                0.02f, 1.0f);
        b.add_f32(p + "attn_k_norm.weight",    { kHeadK },                0.02f, 1.0f);
        b.add_f32(p + "ffn_norm.weight",       { kEmbd },                 0.02f, 1.0f);
        b.add_f32(p + "post_ffw_norm.weight",  { kEmbd },                 0.02f, 1.0f);
        b.add_f32(p + "ffn_gate.weight",       { kEmbd, n_ff },           0.08f);
        b.add_f32(p + "ffn_up.weight",         { kEmbd, n_ff },           0.08f);
        b.add_f32(p + "ffn_down.weight",       { n_ff, kEmbd },           0.08f);
    }

    return b.write(path);
}

bool eval_dflash_logits(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t ngl,
        bool expect_fc_scale,
        bool expect_out_scale,
        std::vector<float> & out_logits) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mparams);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load draft model\n", label);
        return false;
    }
    if ((dft_model->fc_s != nullptr) != expect_fc_scale) {
        std::fprintf(stderr, "[%s] unexpected fc_s presence: got %d expected %d\n",
                label, dft_model->fc_s != nullptr, expect_fc_scale);
        llama_model_free(dft_model);
        return false;
    }
    if ((dft_model->output_s != nullptr) != expect_out_scale) {
        std::fprintf(stderr, "[%s] unexpected output_s presence: got %d expected %d\n",
                label, dft_model->output_s != nullptr, expect_out_scale);
        llama_model_free(dft_model);
        return false;
    }

    llama_context_params tc = llama_context_default_params();
    tc.n_ctx     = 64;
    tc.n_batch   = 32;
    tc.n_ubatch  = 32;
    tc.n_seq_max = 1;
    tc.n_threads = 2;
    tc.n_threads_batch = 2;
    llama_context * tgt_ctx = llama_init_from_model(tgt_model, tc);
    if (!tgt_ctx) {
        std::fprintf(stderr, "[%s] failed to init target context\n", label);
        llama_model_free(dft_model);
        return false;
    }

    llama_context_params dc = llama_context_default_params();
    dc.n_ctx     = 64;
    dc.n_batch   = 32;
    dc.n_ubatch  = 32;
    dc.n_seq_max = 1;
    dc.ctx_other = tgt_ctx;
    dc.n_threads = 2;
    dc.n_threads_batch = 2;
    llama_context * dft_ctx = llama_init_from_model(dft_model, dc);
    if (!dft_ctx) {
        std::fprintf(stderr, "[%s] failed to init draft context\n", label);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    // 1) Feature-fusion pass (exercises fc.weight + fc.scale -> enc.output_norm -> draft KV).
    const int32_t n_ctx_tok = 2;
    const int32_t n_embd_inp = (int32_t) llama_model_target_layer_ids_n(dft_model) * llama_model_n_embd(dft_model);
    std::vector<float> feats((size_t) n_ctx_tok * (size_t) n_embd_inp);
    for (size_t i = 0; i < feats.size(); ++i) {
        feats[i] = 0.25f * std::sin(0.17f * (float) (i + 1));
    }
    const int32_t n_pos_e = 4;
    std::vector<llama_pos>    pos_embd((size_t) n_ctx_tok * (size_t) n_pos_e, 0);
    for (int32_t j = 0; j < n_pos_e; ++j) {
        pos_embd[j * n_ctx_tok + 0] = 0;
        pos_embd[j * n_ctx_tok + 1] = 1;
    }
    std::vector<int32_t>        n_seq_e  = { 1, 1 };
    llama_seq_id                seq0     = 0;
    std::vector<llama_seq_id *> seq_e    = { &seq0, &seq0 };
    std::vector<int8_t>         logits_e = { 0, 0 };

    llama_batch embd_batch = {};
    embd_batch.n_tokens     = n_ctx_tok;
    embd_batch.embd         = feats.data();
    embd_batch.pos          = pos_embd.data();
    embd_batch.n_seq_id     = n_seq_e.data();
    embd_batch.seq_id       = seq_e.data();
    embd_batch.logits       = logits_e.data();

    bool ok = (llama_decode(dft_ctx, embd_batch) == 0);

    // 2) Draft token pass (attends to fused KV, projects through own or shared output + output.scale).
    llama_batch tok_batch = llama_batch_init(4, 0, 1);
    common_batch_add(tok_batch, 3, 2, { 0 }, false);
    common_batch_add(tok_batch, 7, 3, { 0 }, true);
    if (ok) {
        ok = (llama_decode(dft_ctx, tok_batch) == 0);
    }
    if (ok) {
        const float * logits = llama_get_logits_ith(dft_ctx, tok_batch.n_tokens - 1);
        if (!logits) {
            ok = false;
        } else {
            out_logits.assign(logits, logits + kVocab);
        }
    } else {
        std::fprintf(stderr, "[%s] llama_decode failed\n", label);
    }

    llama_batch_free(tok_batch);
    llama_free(dft_ctx);
    llama_free(tgt_ctx);
    llama_model_free(dft_model);
    return ok;
}

bool test_dflash_tensor_scales(
        const char * label,
        const std::filesystem::path & tmp,
        llama_model * tgt_model,
        int32_t ngl) {
    auto max_abs_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return std::numeric_limits<float>::infinity();
            }
            m = std::max(m, std::fabs(a[i] - b[i]));
        }
        return m;
    };

    // Case 1: Own output.weight + fc.scale (-2.0 defeats RMSNorm positive-scale invariance) + output.scale (4.0).
    const auto own_base_path   = tmp / "dflash-scale-own-base.gguf";
    const auto own_scaled_path = tmp / "dflash-scale-own-scaled.gguf";
    const auto own_nofc_path   = tmp / "dflash-scale-own-nofc.gguf";
    const auto own_noout_path  = tmp / "dflash-scale-own-noout.gguf";

    drafter_spec s_base;
    s_base.with_own_output = true;
    s_base.target_layers   = { 1, 2, 4 };

    drafter_spec s_scaled = s_base;
    s_scaled.fc_weight_mul     = -0.5f;
    s_scaled.fc_scale          = -2.0f;
    s_scaled.output_weight_mul =  0.25f;
    s_scaled.output_scale      =  4.0f;

    drafter_spec s_nofc = s_base;
    s_nofc.fc_weight_mul = -0.5f;

    drafter_spec s_noout = s_base;
    s_noout.output_weight_mul = 0.25f;

    if (!write_drafter_gguf(own_base_path, s_base) ||
        !write_drafter_gguf(own_scaled_path, s_scaled) ||
        !write_drafter_gguf(own_nofc_path, s_nofc) ||
        !write_drafter_gguf(own_noout_path, s_noout)) {
        std::fprintf(stderr, "[%s] failed to write own-output scale fixtures\n", label);
        return false;
    }

    std::vector<float> logits_base, logits_scaled, logits_nofc, logits_noout;
    if (!eval_dflash_logits(label, tgt_model, own_base_path,   ngl, false, false, logits_base) ||
        !eval_dflash_logits(label, tgt_model, own_scaled_path, ngl, true,  true,  logits_scaled) ||
        !eval_dflash_logits(label, tgt_model, own_nofc_path,   ngl, false, false, logits_nofc) ||
        !eval_dflash_logits(label, tgt_model, own_noout_path,  ngl, false, false, logits_noout)) {
        return false;
    }

    const float diff_own   = max_abs_diff(logits_base, logits_scaled);
    const float diff_nofc  = max_abs_diff(logits_base, logits_nofc);
    const float diff_noout = max_abs_diff(logits_base, logits_noout);
    if (!(diff_own < 1e-4f) || !(diff_nofc > 1e-2f) || !(diff_noout > 1e-2f)) {
        std::fprintf(stderr, "[%s] own-output scale check failed: scaled=%.6g nofc=%.6g noout=%.6g\n",
                label, diff_own, diff_nofc, diff_noout);
        return false;
    }

    // Case 2: Target-shared output.weight + target->output_s (Muse Glimmer target) + draft fc.scale.
    const auto mg_base_path   = tmp / "mg-out-base.gguf";
    const auto mg_scaled_path = tmp / "mg-out-scaled.gguf";
    const auto mg_noout_path  = tmp / "mg-out-quarter.gguf";
    const auto sh_base_path   = tmp / "dflash-scale-shared-base.gguf";
    const auto sh_scaled_path = tmp / "dflash-scale-shared-scaled.gguf";
    const auto sh_stray_path  = tmp / "dflash-scale-shared-stray-out-scale.gguf";

    drafter_spec sh_base;
    sh_base.with_own_output = false;
    sh_base.target_layers   = { 0, 1 };

    drafter_spec sh_scaled = sh_base;
    sh_scaled.fc_weight_mul = -0.5f;
    sh_scaled.fc_scale      = -2.0f;

    drafter_spec sh_stray = sh_base;
    sh_stray.output_scale = 4.0f; // output.scale without output.weight must fail load

    if (!write_muse_glimmer_gguf(mg_base_path,   1.0f,  0.0f) ||
        !write_muse_glimmer_gguf(mg_scaled_path, 0.25f, 4.0f) ||
        !write_muse_glimmer_gguf(mg_noout_path,  0.25f, 0.0f) ||
        !write_drafter_gguf(sh_base_path,   sh_base) ||
        !write_drafter_gguf(sh_scaled_path, sh_scaled) ||
        !write_drafter_gguf(sh_stray_path,  sh_stray)) {
        std::fprintf(stderr, "[%s] failed to write shared-output scale fixtures\n", label);
        return false;
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * stray_dft = llama_model_load_from_file(sh_stray_path.string().c_str(), mp);
    if (stray_dft != nullptr) {
        std::fprintf(stderr, "[%s] expected draft with stray output.scale (no output.weight) to fail load\n", label);
        llama_model_free(stray_dft);
        return false;
    }

    llama_model * mg_base   = llama_model_load_from_file(mg_base_path.string().c_str(), mp);
    llama_model * mg_scaled = llama_model_load_from_file(mg_scaled_path.string().c_str(), mp);
    llama_model * mg_noout  = llama_model_load_from_file(mg_noout_path.string().c_str(), mp);
    if (!mg_base || !mg_scaled || !mg_noout ||
        mg_base->output_s != nullptr || mg_scaled->output_s == nullptr || mg_noout->output_s != nullptr) {
        std::fprintf(stderr, "[%s] target output_s loading check failed\n", label);
        if (mg_base)   llama_model_free(mg_base);
        if (mg_scaled) llama_model_free(mg_scaled);
        if (mg_noout)  llama_model_free(mg_noout);
        return false;
    }

    std::vector<float> logits_sh_base, logits_sh_scaled, logits_sh_noout;
    bool ok = eval_dflash_logits(label, mg_base,   sh_base_path,   ngl, false, false, logits_sh_base)
           && eval_dflash_logits(label, mg_scaled, sh_scaled_path, ngl, true,  false, logits_sh_scaled)
           && eval_dflash_logits(label, mg_noout,  sh_base_path,   ngl, false, false, logits_sh_noout);

    llama_model_free(mg_base);
    llama_model_free(mg_scaled);
    llama_model_free(mg_noout);
    if (!ok) {
        return false;
    }

    const float diff_sh       = max_abs_diff(logits_sh_base, logits_sh_scaled);
    const float diff_sh_noout = max_abs_diff(logits_sh_base, logits_sh_noout);
    if (!(diff_sh < 1e-4f) || !(diff_sh_noout > 1e-2f)) {
        std::fprintf(stderr, "[%s] shared-output scale check failed: scaled=%.6g noout=%.6g\n",
                label, diff_sh, diff_sh_noout);
        return false;
    }

    // Case 3 (F1): Split placement where target token_embd.weight and output.weight stay on CPU
    // while output.scale is placed on a non-CPU GPU buffer. A CPU-only shared-head draft must
    // fail context init cleanly (no GGML_ABORT), while a CPU-only own-output draft must succeed.
    if (ngl > 0) {
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (gpu_dev != nullptr) {
            ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
            if (gpu_buft && (!cpu_dev || !ggml_backend_dev_supports_buft(cpu_dev, gpu_buft))) {
                const llama_model_tensor_buft_override overrides[] = {
                    { "^output\\.scale$", gpu_buft },
                    { nullptr, nullptr },
                };
                llama_model_params mp_split = llama_model_default_params();
                mp_split.n_gpu_layers          = 0;
                mp_split.tensor_buft_overrides = overrides;
                llama_model * mg_split = llama_model_load_from_file(mg_scaled_path.string().c_str(), mp_split);
                // Metal mmap loads into MTL0_Mapped rather than the non-mmap MTL0 default buft,
                // so check non-CPU-accessibility rather than exact buft pointer equality.
                if (!mg_split || !mg_split->output_s || !mg_split->output_s->buffer ||
                    (cpu_dev && ggml_backend_dev_supports_buft(cpu_dev, ggml_backend_buffer_get_type(mg_split->output_s->buffer))) ||
                    !mg_split->tok_embd || !mg_split->tok_embd->buffer ||
                    !ggml_backend_dev_supports_buft(cpu_dev, ggml_backend_buffer_get_type(mg_split->tok_embd->buffer)) ||
                    !mg_split->output || !mg_split->output->buffer ||
                    !ggml_backend_dev_supports_buft(cpu_dev, ggml_backend_buffer_get_type(mg_split->output->buffer))) {
                    std::fprintf(stderr, "[%s] failed to set up split-placement output.scale fixture\n", label);
                    if (mg_split) llama_model_free(mg_split);
                    return false;
                }

                llama_context_params tc = llama_context_default_params();
                tc.n_ctx = 64; tc.n_batch = 32; tc.n_ubatch = 32;
                tc.n_seq_max = 1; tc.n_threads = 2; tc.n_threads_batch = 2;
                llama_context * split_tgt_ctx = llama_init_from_model(mg_split, tc);
                if (!split_tgt_ctx) {
                    std::fprintf(stderr, "[%s] failed to init split-placement target context\n", label);
                    llama_model_free(mg_split);
                    return false;
                }

                ggml_backend_dev_t no_gpu[1] = { nullptr };
                llama_model_params mp_cpu_dft = llama_model_default_params();
                mp_cpu_dft.devices      = no_gpu;
                mp_cpu_dft.n_gpu_layers = 0;

                llama_model * dft_shared_cpu = llama_model_load_from_file(sh_base_path.string().c_str(), mp_cpu_dft);
                llama_model * dft_own_cpu    = llama_model_load_from_file(own_base_path.string().c_str(), mp_cpu_dft);
                if (!dft_shared_cpu || !dft_own_cpu) {
                    std::fprintf(stderr, "[%s] failed to load CPU-only drafts for split-placement check\n", label);
                    if (dft_shared_cpu) llama_model_free(dft_shared_cpu);
                    if (dft_own_cpu)    llama_model_free(dft_own_cpu);
                    llama_free(split_tgt_ctx);
                    llama_model_free(mg_split);
                    return false;
                }

                llama_context_params dc = tc;
                dc.ctx_other = split_tgt_ctx;
                llama_context * shared_ctx = llama_init_from_model(dft_shared_cpu, dc);
                llama_context * own_ctx    = llama_init_from_model(dft_own_cpu, dc);
                const bool split_ok = (shared_ctx == nullptr) && (own_ctx != nullptr);
                if (shared_ctx) llama_free(shared_ctx);
                if (own_ctx)    llama_free(own_ctx);
                llama_model_free(dft_shared_cpu);
                llama_model_free(dft_own_cpu);
                llama_free(split_tgt_ctx);
                llama_model_free(mg_split);
                if (!split_ok) {
                    std::fprintf(stderr, "[%s] split-placement output.scale check failed (shared_rejected=%d own_accepted=%d)\n",
                            label, shared_ctx == nullptr, own_ctx != nullptr);
                    return false;
                }

                // Case 4 (F3): Homed GPU Muse Glimmer target (ample VRAM promotes tok_embd onto GPU)
                // paired with CPU-only (--spec-draft-device none) DFlash drafts. A CPU-only own-output
                // draft must initialize and decode numerically identical logits by staging borrowed
                // target->tok_embd rows on host. A CPU-only shared-head draft additionally needs
                // access to the actual output buffer selected for the target.
                const auto own_mg_path = tmp / "dflash-scale-own-mg.gguf";
                drafter_spec s_own_mg;
                s_own_mg.with_own_output = true;
                s_own_mg.target_layers   = { 0, 1 };
                if (!write_drafter_gguf(own_mg_path, s_own_mg)) {
                    std::fprintf(stderr, "[%s] failed to write own-output Muse Glimmer draft fixture\n", label);
                    return false;
                }

                llama_model_params mp_cpu_ref = llama_model_default_params();
                mp_cpu_ref.n_gpu_layers = 0;
                llama_model * mg_cpu_ref = llama_model_load_from_file(mg_base_path.string().c_str(), mp_cpu_ref);
                std::vector<float> logits_own_mg_ref;
                if (!mg_cpu_ref || !eval_dflash_logits(label, mg_cpu_ref, own_mg_path, /*ngl=*/0, false, false, logits_own_mg_ref)) {
                    std::fprintf(stderr, "[%s] failed to compute CPU reference logits for own-output Muse Glimmer draft\n", label);
                    if (mg_cpu_ref) llama_model_free(mg_cpu_ref);
                    return false;
                }
                llama_model_free(mg_cpu_ref);

                size_t gpu_free = 0, gpu_total = 0;
                ggml_backend_dev_memory(gpu_dev, &gpu_free, &gpu_total);

                llama_model_params mp_homed = llama_model_default_params();
                mp_homed.n_gpu_layers = ngl;
                mp_homed.ssd_homes    = true;
                llama_model * mg_homed = llama_model_load_from_file(mg_base_path.string().c_str(), mp_homed);
                if (!mg_homed || !mg_homed->tok_embd || !mg_homed->tok_embd->buffer) {
                    std::fprintf(stderr, "[%s] failed to load homed GPU Muse Glimmer target\n", label);
                    if (mg_homed) llama_model_free(mg_homed);
                    return false;
                }
                const bool tok_is_non_cpu =
                        !cpu_dev || !ggml_backend_dev_supports_buft(cpu_dev, ggml_backend_buffer_get_type(mg_homed->tok_embd->buffer));
                if (gpu_free >= (size_t(5) << 30) && !tok_is_non_cpu) {
                    std::fprintf(stderr, "[%s] expected homed GPU Muse Glimmer tok_embd to promote to non-CPU GPU buffer (free=%zu MiB)\n",
                            label, gpu_free >> 20);
                    llama_model_free(mg_homed);
                    return false;
                }

                llama_context_params tc4 = llama_context_default_params();
                tc4.n_ctx = 64; tc4.n_batch = 32; tc4.n_ubatch = 32;
                tc4.n_seq_max = 1; tc4.n_threads = 2; tc4.n_threads_batch = 2;
                llama_context * homed_tgt_ctx = llama_init_from_model(mg_homed, tc4);
                llama_model * dft_shared_cpu4 = llama_model_load_from_file(sh_base_path.string().c_str(), mp_cpu_dft);
                llama_model * dft_own_cpu4    = llama_model_load_from_file(own_mg_path.string().c_str(),  mp_cpu_dft);
                if (!homed_tgt_ctx || !dft_shared_cpu4 || !dft_own_cpu4) {
                    std::fprintf(stderr, "[%s] failed to set up homed GPU target / CPU-only drafts\n", label);
                    if (dft_shared_cpu4) llama_model_free(dft_shared_cpu4);
                    if (dft_own_cpu4)    llama_model_free(dft_own_cpu4);
                    if (homed_tgt_ctx)   llama_free(homed_tgt_ctx);
                    llama_model_free(mg_homed);
                    return false;
                }

                llama_context_params dc4 = tc4;
                dc4.ctx_other = homed_tgt_ctx;
                llama_context * shared_ctx4 = llama_init_from_model(dft_shared_cpu4, dc4);
                llama_context * own_ctx4    = llama_init_from_model(dft_own_cpu4,    dc4);
                const bool expect_shared = cpu_can_use_shared_output(mg_homed);
                bool f3_ok = ((shared_ctx4 != nullptr) == expect_shared) && (own_ctx4 != nullptr);
                if (f3_ok) {
                    // Run feature fusion + two token draft passes (verifying staged borrowed rows + graph reuse).
                    const int32_t n_ctx_tok = 2;
                    const int32_t n_embd_inp = (int32_t) llama_model_target_layer_ids_n(dft_own_cpu4) * llama_model_n_embd(dft_own_cpu4);
                    std::vector<float> feats((size_t) n_ctx_tok * (size_t) n_embd_inp);
                    for (size_t i = 0; i < feats.size(); ++i) {
                        feats[i] = 0.25f * std::sin(0.17f * (float) (i + 1));
                    }
                    const int32_t n_pos_e = 4;
                    std::vector<llama_pos> pos_embd((size_t) n_ctx_tok * (size_t) n_pos_e, 0);
                    for (int32_t j = 0; j < n_pos_e; ++j) {
                        pos_embd[j * n_ctx_tok + 0] = 0;
                        pos_embd[j * n_ctx_tok + 1] = 1;
                    }
                    std::vector<int32_t>        n_seq_e  = { 1, 1 };
                    llama_seq_id                seq0     = 0;
                    std::vector<llama_seq_id *> seq_e    = { &seq0, &seq0 };
                    std::vector<int8_t>         logits_e = { 0, 0 };

                    llama_batch embd_batch = {};
                    embd_batch.n_tokens = n_ctx_tok;
                    embd_batch.embd     = feats.data();
                    embd_batch.pos      = pos_embd.data();
                    embd_batch.n_seq_id = n_seq_e.data();
                    embd_batch.seq_id   = seq_e.data();
                    embd_batch.logits   = logits_e.data();

                    f3_ok = (llama_decode(own_ctx4, embd_batch) == 0);

                    llama_batch tok_batch = llama_batch_init(4, 0, 1);
                    common_batch_add(tok_batch, 3, 2, { 0 }, false);
                    common_batch_add(tok_batch, 7, 3, { 0 }, true);
                    if (f3_ok) {
                        f3_ok = (llama_decode(own_ctx4, tok_batch) == 0);
                    }
                    if (f3_ok) {
                        const float * got = llama_get_logits_ith(own_ctx4, tok_batch.n_tokens - 1);
                        std::vector<float> logits_got(got, got + kVocab);
                        const float diff_f3 = max_abs_diff(logits_own_mg_ref, logits_got);
                        if (!(diff_f3 < 1e-4f)) {
                            std::fprintf(stderr, "[%s] homed GPU target + CPU-only own-output DFlash logit mismatch: diff=%.6g\n",
                                    label, diff_f3);
                            f3_ok = false;
                        }
                    }
                    // Second token batch at same size exercises graph reuse with staged borrowed rows.
                    if (f3_ok) {
                        llama_batch tok_batch2 = llama_batch_init(4, 0, 1);
                        common_batch_add(tok_batch2, 5, 4, { 0 }, false);
                        common_batch_add(tok_batch2, 9, 5, { 0 }, true);
                        f3_ok = (llama_decode(own_ctx4, tok_batch2) == 0);
                        llama_batch_free(tok_batch2);
                    }
                    llama_batch_free(tok_batch);
                }

                if (shared_ctx4) llama_free(shared_ctx4);
                if (own_ctx4)    llama_free(own_ctx4);
                llama_model_free(dft_shared_cpu4);
                llama_model_free(dft_own_cpu4);
                llama_free(homed_tgt_ctx);
                llama_model_free(mg_homed);
                if (!f3_ok) {
                    std::fprintf(stderr, "[%s] homed GPU Muse Glimmer + CPU-only DFlash check failed (expected_shared=%d shared_accepted=%d own_accepted=%d)\n",
                            label, expect_shared, shared_ctx4 != nullptr, own_ctx4 != nullptr);
                    return false;
                }

                // Case 4b (F3 shared-head + CPU-overridden output): Homed GPU Muse Glimmer target
                // with `^output\.weight$=CPU` override promotes tok_embd onto GPU while keeping
                // output.weight CPU-accessible. A CPU-only shared-head draft (no output_s) must
                // initialize and match CPU reference logits by staging borrowed tok_embd rows,
                // while a target with GPU output.scale must still reject the CPU-only shared draft.
                if (cpu_dev) {
                    llama_model_params mp_cpu_sh_ref = llama_model_default_params();
                    mp_cpu_sh_ref.n_gpu_layers = 0;
                    llama_model * mg_cpu_sh_ref = llama_model_load_from_file(mg_base_path.string().c_str(), mp_cpu_sh_ref);
                    std::vector<float> logits_sh_mg_ref;
                    if (!mg_cpu_sh_ref || !eval_dflash_logits(label, mg_cpu_sh_ref, sh_base_path, /*ngl=*/0, false, false, logits_sh_mg_ref)) {
                        std::fprintf(stderr, "[%s] failed to compute CPU reference logits for shared-head Muse Glimmer draft\n", label);
                        if (mg_cpu_sh_ref) llama_model_free(mg_cpu_sh_ref);
                        return false;
                    }
                    llama_model_free(mg_cpu_sh_ref);

                    const llama_model_tensor_buft_override cpu_out_overrides[] = {
                        { "^output\\.weight$", ggml_backend_cpu_buffer_type() },
                        { nullptr, nullptr },
                    };
                    llama_model_params mp_homed_cpu_out = llama_model_default_params();
                    mp_homed_cpu_out.n_gpu_layers          = ngl;
                    mp_homed_cpu_out.ssd_homes             = true;
                    mp_homed_cpu_out.tensor_buft_overrides = cpu_out_overrides;

                    llama_model * mg_homed_cpu_out = llama_model_load_from_file(mg_base_path.string().c_str(), mp_homed_cpu_out);
                    llama_model * mg_homed_gpu_scl = llama_model_load_from_file(mg_scaled_path.string().c_str(), mp_homed_cpu_out);
                    if (!mg_homed_cpu_out || !mg_homed_cpu_out->tok_embd || !mg_homed_cpu_out->tok_embd->buffer ||
                        !mg_homed_cpu_out->output || !mg_homed_cpu_out->output->buffer ||
                        !ggml_backend_dev_supports_buft(cpu_dev, ggml_backend_buffer_get_type(mg_homed_cpu_out->output->buffer)) ||
                        !mg_homed_gpu_scl || !mg_homed_gpu_scl->output_s || !mg_homed_gpu_scl->output_s->buffer ||
                        ggml_backend_dev_supports_buft(cpu_dev, ggml_backend_buffer_get_type(mg_homed_gpu_scl->output_s->buffer))) {
                        std::fprintf(stderr, "[%s] failed to set up homed CPU-output Muse Glimmer fixtures\n", label);
                        if (mg_homed_cpu_out) llama_model_free(mg_homed_cpu_out);
                        if (mg_homed_gpu_scl) llama_model_free(mg_homed_gpu_scl);
                        return false;
                    }
                    const bool tok_non_cpu_4b =
                            !ggml_backend_dev_supports_buft(cpu_dev, ggml_backend_buffer_get_type(mg_homed_cpu_out->tok_embd->buffer));
                    if (gpu_free >= (size_t(5) << 30) && !tok_non_cpu_4b) {
                        std::fprintf(stderr, "[%s] expected homed CPU-output Muse Glimmer tok_embd on non-CPU GPU buffer\n", label);
                        llama_model_free(mg_homed_cpu_out);
                        llama_model_free(mg_homed_gpu_scl);
                        return false;
                    }

                    llama_context * tgt_cpu_out_ctx = llama_init_from_model(mg_homed_cpu_out, tc4);
                    llama_context * tgt_gpu_scl_ctx = llama_init_from_model(mg_homed_gpu_scl, tc4);
                    llama_model * dft_sh_cpu4b = llama_model_load_from_file(sh_base_path.string().c_str(), mp_cpu_dft);
                    if (!tgt_cpu_out_ctx || !tgt_gpu_scl_ctx || !dft_sh_cpu4b) {
                        std::fprintf(stderr, "[%s] failed to init homed CPU-output target / shared CPU draft\n", label);
                        if (dft_sh_cpu4b)    llama_model_free(dft_sh_cpu4b);
                        if (tgt_cpu_out_ctx) llama_free(tgt_cpu_out_ctx);
                        if (tgt_gpu_scl_ctx) llama_free(tgt_gpu_scl_ctx);
                        llama_model_free(mg_homed_cpu_out);
                        llama_model_free(mg_homed_gpu_scl);
                        return false;
                    }

                    llama_context_params dc4b_ok = tc4;
                    dc4b_ok.ctx_other = tgt_cpu_out_ctx;
                    llama_context * sh_ctx_ok = llama_init_from_model(dft_sh_cpu4b, dc4b_ok);

                    llama_context_params dc4b_rej = tc4;
                    dc4b_rej.ctx_other = tgt_gpu_scl_ctx;
                    llama_context * sh_ctx_rej = llama_init_from_model(dft_sh_cpu4b, dc4b_rej);

                    bool f3b_ok = (sh_ctx_ok != nullptr) && (sh_ctx_rej == nullptr);
                    if (f3b_ok) {
                        const int32_t n_ctx_tok = 2;
                        const int32_t n_embd_inp = (int32_t) llama_model_target_layer_ids_n(dft_sh_cpu4b) * llama_model_n_embd(dft_sh_cpu4b);
                        std::vector<float> feats((size_t) n_ctx_tok * (size_t) n_embd_inp);
                        for (size_t i = 0; i < feats.size(); ++i) {
                            feats[i] = 0.25f * std::sin(0.17f * (float) (i + 1));
                        }
                        const int32_t n_pos_e = 4;
                        std::vector<llama_pos> pos_embd((size_t) n_ctx_tok * (size_t) n_pos_e, 0);
                        for (int32_t j = 0; j < n_pos_e; ++j) {
                            pos_embd[j * n_ctx_tok + 0] = 0;
                            pos_embd[j * n_ctx_tok + 1] = 1;
                        }
                        std::vector<int32_t>        n_seq_e  = { 1, 1 };
                        llama_seq_id                seq0     = 0;
                        std::vector<llama_seq_id *> seq_e    = { &seq0, &seq0 };
                        std::vector<int8_t>         logits_e = { 0, 0 };

                        llama_batch embd_batch = {};
                        embd_batch.n_tokens = n_ctx_tok;
                        embd_batch.embd     = feats.data();
                        embd_batch.pos      = pos_embd.data();
                        embd_batch.n_seq_id = n_seq_e.data();
                        embd_batch.seq_id   = seq_e.data();
                        embd_batch.logits   = logits_e.data();

                        f3b_ok = (llama_decode(sh_ctx_ok, embd_batch) == 0);
                        llama_batch tok_batch = llama_batch_init(4, 0, 1);
                        common_batch_add(tok_batch, 3, 2, { 0 }, false);
                        common_batch_add(tok_batch, 7, 3, { 0 }, true);
                        if (f3b_ok) {
                            f3b_ok = (llama_decode(sh_ctx_ok, tok_batch) == 0);
                        }
                        if (f3b_ok) {
                            const float * got = llama_get_logits_ith(sh_ctx_ok, tok_batch.n_tokens - 1);
                            std::vector<float> logits_got(got, got + kVocab);
                            const float diff_4b = max_abs_diff(logits_sh_mg_ref, logits_got);
                            if (!(diff_4b < 1e-4f)) {
                                std::fprintf(stderr, "[%s] homed CPU-output Muse Glimmer + shared CPU draft logit mismatch: diff=%.6g\n",
                                        label, diff_4b);
                                f3b_ok = false;
                            }
                        }
                        llama_batch_free(tok_batch);
                    }

                    if (sh_ctx_ok)  llama_free(sh_ctx_ok);
                    if (sh_ctx_rej) llama_free(sh_ctx_rej);
                    llama_model_free(dft_sh_cpu4b);
                    llama_free(tgt_cpu_out_ctx);
                    llama_free(tgt_gpu_scl_ctx);
                    llama_model_free(mg_homed_cpu_out);
                    llama_model_free(mg_homed_gpu_scl);
                    if (!f3b_ok) {
                        std::fprintf(stderr, "[%s] homed CPU-output Muse Glimmer + shared CPU draft check failed (accepted=%d scale_rejected=%d)\n",
                                label, sh_ctx_ok != nullptr, sh_ctx_rej == nullptr);
                        return false;
                    }
                }
            }
        }
    }

    std::printf("[PASS] %s (own=%.2e shared=%.2e nofc=%.2e noout=%.2e sh_noout=%.2e)\n",
            label, diff_own, diff_sh, diff_nofc, diff_noout, diff_sh_noout);
    return true;
}

} // namespace

int main() {
    llama_backend_init();

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "inferssd-test-qwen4-dspark";
    std::filesystem::create_directories(tmp);
    const auto tgt_path          = tmp / "qwen4exp.gguf";
    const auto dspark_conf_path  = tmp / "dspark-conf.gguf";
    const auto dspark_d2t_path   = tmp / "dspark-d2t-rnn.gguf";
    const auto dflash2_path      = tmp / "dflash2.gguf";

    drafter_spec dspark_conf;
    dspark_conf.dspark             = true;
    dspark_conf.sample_from_anchor = true;
    dspark_conf.has_confidence     = true;
    dspark_conf.conf_bias          = 0.0f; // sigmoid(0) = 0.5 -> pruned at 0.9999, kept at 0.01
    dspark_conf.target_layers      = { 1, 2, 4 };

    drafter_spec dspark_d2t;
    dspark_d2t.dspark             = true;
    dspark_d2t.sample_from_anchor = false;
    dspark_d2t.has_confidence     = false;
    dspark_d2t.with_d2t           = true;
    dspark_d2t.with_joint_rnn     = true;
    dspark_d2t.per_layer_ctx_mix  = true;
    dspark_d2t.target_layers      = { 1, 3, 4 };

    drafter_spec dflash2;
    dflash2.dflash2       = true;
    dflash2.target_layers = { 1, 3, 4 };
    dflash2.vocab_pre     = "qwen35"; // mirrors real DFlash2 GGUF compatibility with Qwen4 target

    bool ok = write_qwen4exp_gguf(tgt_path)
           && write_drafter_gguf(dspark_conf_path, dspark_conf)
           && write_drafter_gguf(dspark_d2t_path, dspark_d2t)
           && write_drafter_gguf(dflash2_path, dflash2);

    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29 };
    const int n_gen = 12;

    std::vector<int32_t> gpu_modes = { 0 };
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr) {
        gpu_modes.push_back(99);
    }

    for (int32_t ngl : gpu_modes) {
        if (!ok) {
            break;
        }
        const std::string tag = ngl > 0 ? "gpu" : "cpu";
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = ngl;
        llama_model * tgt_model = llama_model_load_from_file(tgt_path.string().c_str(), mparams);
        if (!tgt_model) {
            std::fprintf(stderr, "failed to load synthetic qwen4exp (%s)\n", tag.c_str());
            ok = false;
            break;
        }

        llama_tokens expected;
        if (!greedy_reference(tgt_model, prompt, n_gen, expected)) {
            std::fprintf(stderr, "greedy_reference failed (%s)\n", tag.c_str());
            llama_model_free(tgt_model);
            ok = false;
            break;
        }

        ok = ok && run_speculative_case(
                ("dspark-anchor-conf-" + tag).c_str(),
                tgt_model, dspark_conf_path, ngl, prompt, expected,
                /*check_d2t_even=*/false, /*check_conf_pruning=*/true,
                /*check_reject_explicit_pmin=*/false, /*expected_draft_len=*/4);

        ok = ok && run_speculative_case(
                ("dspark-d2t-rnn-ctxmix-" + tag).c_str(),
                tgt_model, dspark_d2t_path, ngl, prompt, expected,
                /*check_d2t_even=*/true, /*check_conf_pruning=*/false,
                /*check_reject_explicit_pmin=*/true, /*expected_draft_len=*/3);

        ok = ok && run_speculative_case(
                ("dflash2-conv-selector-" + tag).c_str(),
                tgt_model, dflash2_path, ngl, prompt, expected,
                /*check_d2t_even=*/false, /*check_conf_pruning=*/false,
                /*check_reject_explicit_pmin=*/false, /*expected_draft_len=*/3);

        ok = ok && test_ngram_and_paired_dispatch(
                ("ngram-paired-dispatch-" + tag).c_str(),
                tgt_model, dflash2_path, ngl);

        ok = ok && test_draft_device_selection(
                ("draft-device-check-" + tag).c_str(),
                tgt_model, dflash2_path);

        ok = ok && test_multiseq_layer_inp_order(
                ("multiseq-layer-inp-order-" + tag).c_str(),
                tgt_model, dflash2_path, ngl);

        ok = ok && test_mrope_single_slot_full_cap_and_spatial(
                ("mrope-fullcap-spatial-" + tag).c_str(),
                tgt_model, dflash2_path, ngl);

        ok = ok && test_warmup_and_gf_cache_moe_parity(
                ("warmup-gf-cache-moe-parity-" + tag).c_str(),
                tgt_model, ngl);

        ok = ok && test_dflash_tensor_scales(
                ("dflash-tensor-scales-" + tag).c_str(),
                tmp, tgt_model, ngl);

        llama_model_free(tgt_model);

#ifdef INFERSD_TEST_WITH_SERVER
        ok = ok && test_server_slot_ngram_paired_adapt(
                ("server-slot-ngram-paired-adapt-" + tag).c_str(),
                tgt_path, dflash2_path, ngl, /*n_parallel=*/1);

        ok = ok && test_server_slot_ngram_paired_adapt(
                ("server-slot-ngram-paired-adapt-np2-" + tag).c_str(),
                tgt_path, dflash2_path, ngl, /*n_parallel=*/2);

        ok = ok && test_server_shared_paired_scheduling(
                ("server-shared-paired-scheduling-" + tag).c_str(),
                tgt_path, dflash2_path, ngl);

        ok = ok && test_server_completion_dflash2_p_min(
                ("server-completion-dflash2-pmin-" + tag).c_str(),
                tgt_path, dflash2_path, ngl);

        ok = ok && test_server_paired_decode_probe(
                ("server-paired-decode-probe-" + tag).c_str(),
                tgt_path, dflash2_path, ngl);
#endif
    }

#ifdef INFERSD_TEST_WITH_SERVER
    ok = ok && test_server_slot_draft_ngl("server-slot-draft-ngl", tgt_path, dflash2_path);
#endif

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    llama_backend_free();
    return ok ? 0 : 1;
}
