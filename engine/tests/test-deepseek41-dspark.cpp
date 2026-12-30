// End-to-end tests for DeepSeek-V4.1 DSpark paired speculative decoding,
// target layer-input taps, DSV4 KV-cache recurrent rollback, and model-facts accounting.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "llama-ssd.h"
#include "speculative.h"
#ifdef INFERSD_TEST_WITH_SERVER
#include "inferssd/decode-probe.h"
#include "server-context.h"
#include <nlohmann/json.hpp>
#endif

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

constexpr int32_t kVocab       = 64;
constexpr int32_t kMaskToken   = 63;
constexpr int32_t kEosToken    = 62;
constexpr int32_t kEmbd        = 64;
constexpr int32_t kTargetLayer = 4;  // 0: SWA+Engram, 1: ratio=2 src, 2: ratio=2 reader, 3: ratio=4 src
constexpr int32_t kDraftLayer  = 2;  // 2 DSV4.1 DSpark stages (ratio=0, single_pass=true)
constexpr int32_t kHead        = 4;
constexpr int32_t kHeadKv      = 1;
constexpr int32_t kHeadK       = 64; // >= 32 for Metal FA and divisible by rope dim
constexpr int32_t kRopeDim     = 16;
constexpr int32_t kQLora       = 32;
constexpr int32_t kOGroups     = 2;
constexpr int32_t kOLora       = 32;
constexpr int32_t kIdxHead     = 2;
constexpr int32_t kIdxDim      = 64; // Hadamard rotation uses 64-wide blocks (real DeepSeek-V4.1 uses 128)
constexpr int32_t kIdxTopK     = 8;
constexpr int32_t kTargetSwa   = 16;
constexpr int32_t kDraftSwa    = 8;  // small enough to exercise block_uniform past window wrap
constexpr int32_t kHcMult      = 4;
constexpr int32_t kHcSinkhorn  = 4;
constexpr int32_t kExperts     = 4;
constexpr int32_t kExpertUsed  = 2;
constexpr int32_t kFfExp       = 32;
constexpr int32_t kSharedExp   = 1;
constexpr int32_t kBlockSize   = 5;
constexpr int32_t kMarkovRank  = 16;

struct gguf_builder {
    gguf_context * ctx  = nullptr;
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

    bool write(const std::filesystem::path & path) {
        return gguf_write_to_file(ctx, path.string().c_str(), false);
    }
};

void add_shared_vocab(gguf_context * ctx) {
    std::vector<std::string> token_storage;
    std::vector<const char *> tokens;
    std::vector<int32_t> types;
    token_storage.reserve(kVocab);
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        if (i == kEosToken) {
            token_storage.push_back("<|eos|>");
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
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "deepseek-v3");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", (uint32_t) kEosToken);
    gguf_set_val_u32(ctx, "tokenizer.ggml.padding_token_id", (uint32_t) kEosToken);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_eos_token", false);
    gguf_set_val_u32(ctx, "tokenizer.ggml.mask_token_id", (uint32_t) kMaskToken);
}

bool write_deepseek41_gguf(const std::filesystem::path & path) {
    gguf_builder b;
    b.rng = 0x123456789abcdef0ULL;

    gguf_set_val_str(b.ctx, "general.architecture", "deepseek41");
    gguf_set_val_str(b.ctx, "general.name", "tiny-deepseek41");
    gguf_set_val_u32(b.ctx, "deepseek41.context_length", 512);
    gguf_set_val_u32(b.ctx, "deepseek41.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "deepseek41.block_count", kTargetLayer);
    gguf_set_val_u32(b.ctx, "deepseek41.feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.q_lora_rank", kQLora);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.sliding_window", kTargetSwa);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.output_group_count", kOGroups);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.output_lora_rank", kOLora);
    gguf_set_val_f32(b.ctx, "deepseek41.attention.compress_rope_freq_base", 10000.0f);
    const uint32_t compress_ratios[kTargetLayer] = { 0, 2, 2, 4 };
    gguf_set_arr_data(b.ctx, "deepseek41.attention.compress_ratios", GGUF_TYPE_UINT32, compress_ratios, kTargetLayer);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.indexer.head_count", kIdxHead);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.indexer.key_length", kIdxDim);
    gguf_set_val_u32(b.ctx, "deepseek41.attention.indexer.top_k", kIdxTopK);
    gguf_set_val_u32(b.ctx, "deepseek41.rope.dimension_count", kRopeDim);
    gguf_set_val_f32(b.ctx, "deepseek41.rope.freq_base", 10000.0f);
    gguf_set_val_u32(b.ctx, "deepseek41.expert_count", kExperts);
    gguf_set_val_u32(b.ctx, "deepseek41.expert_used_count", kExpertUsed);
    gguf_set_val_u32(b.ctx, "deepseek41.expert_feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "deepseek41.expert_shared_count", kSharedExp);
    gguf_set_val_f32(b.ctx, "deepseek41.expert_weights_scale", 1.5f);
    gguf_set_val_bool(b.ctx, "deepseek41.expert_weights_norm", true);
    gguf_set_val_u32(b.ctx, "deepseek41.expert_gating_func", (uint32_t) LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS);
    const float swiglu_clamp[kTargetLayer] = { 10.0f, 10.0f, 10.0f, 10.0f };
    gguf_set_arr_data(b.ctx, "deepseek41.swiglu_clamp_exp", GGUF_TYPE_FLOAT32, swiglu_clamp, kTargetLayer);
    gguf_set_arr_data(b.ctx, "deepseek41.swiglu_clamp_shexp", GGUF_TYPE_FLOAT32, swiglu_clamp, kTargetLayer);
    gguf_set_val_u32(b.ctx, "deepseek41.hyper_connection.count", kHcMult);
    gguf_set_val_u32(b.ctx, "deepseek41.hyper_connection.sinkhorn_iterations", kHcSinkhorn);
    gguf_set_val_f32(b.ctx, "deepseek41.hyper_connection.epsilon", 1e-6f);

    // PLE Engram metadata (layer 0), matching Unsloth DeepSeek-V4.1-Flash-1214 GGUF layout.
    const uint32_t engram_layers[1] = { 0 };
    const uint32_t engram_n_head = 2;
    const uint32_t engram_key_len = 16;
    const uint32_t engram_max_ngram = 3; // (3 - 1) * 2 = 4 cols
    const uint64_t engram_mult[3] = { 1315423911ULL, 2654435761ULL, 2246822519ULL };
    const uint64_t engram_primes[4] = { 17, 19, 23, 29 };
    const uint64_t engram_offsets[4] = { 0, 17, 36, 59 };
    const int64_t engram_rows = 88;
    std::vector<int32_t> token_map(kVocab);
    for (int32_t i = 0; i < kVocab; ++i) {
        token_map[i] = i;
    }
    gguf_set_arr_data(b.ctx, "deepseek41.ple.layers", GGUF_TYPE_UINT32, engram_layers, 1);
    gguf_set_val_u32(b.ctx, "deepseek41.ple.heads_per_ngram", engram_n_head);
    gguf_set_val_u32(b.ctx, "deepseek41.embedding_length_per_layer_input", engram_key_len);
    gguf_set_val_u32(b.ctx, "deepseek41.ple.ngram_size", engram_max_ngram);
    gguf_set_val_u32(b.ctx, "deepseek41.engram.pad_token_id", (uint32_t) kEosToken);
    gguf_set_arr_data(b.ctx, "deepseek41.ple.layer_multipliers", GGUF_TYPE_UINT64, engram_mult, 3);
    gguf_set_arr_data(b.ctx, "deepseek41.ple.head_vocab_sizes", GGUF_TYPE_UINT64, engram_primes, 4);
    gguf_set_arr_data(b.ctx, "deepseek41.ple.head_offsets", GGUF_TYPE_UINT64, engram_offsets, 4);
    gguf_set_arr_data(b.ctx, "deepseek41.engram.token_map", GGUF_TYPE_INT32, token_map.data(), token_map.size());

    add_shared_vocab(b.ctx);

    const int64_t hc_dim     = (int64_t) kHcMult * kEmbd;
    const int64_t hc_mix_dim = (2 + kHcMult) * kHcMult;
    const int64_t o_group_dim = (kHead / kOGroups) * kHeadK;

    b.add_f32("token_embd.weight",           { kEmbd, kVocab },          0.20f);
    b.add_f32("output_norm.weight",          { kEmbd },                  0.02f, 1.0f);
    b.add_f32("output.weight",               { kEmbd, kVocab },          0.20f);
    b.add_f32("per_layer_token_embd.weight", { engram_key_len, engram_rows }, 0.08f);

    for (int il = 0; il < kTargetLayer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";

        b.add_f32(p + "attn_norm.weight",      { kEmbd },                          0.02f, 1.0f);
        b.add_f32(p + "attn_sinks.weight",     { kHead },                          0.05f);
        b.add_f32(p + "attn_q_a.weight",       { kEmbd, kQLora },                  0.08f);
        b.add_f32(p + "attn_q_a_norm.weight",  { kQLora },                         0.02f, 1.0f);
        b.add_f32(p + "attn_q_b.weight",       { kQLora, kHead * kHeadK },         0.08f);
        b.add_f32(p + "attn_kv.weight",        { kEmbd, kHeadK },                  0.08f);
        b.add_f32(p + "attn_kv_a_norm.weight", { kHeadK },                         0.02f, 1.0f);
        // Stored 2D [o_group_dim, o_lora_rank * o_groups] like published GGUFs, reshaped to 3D on load.
        b.add_f32(p + "attn_output_a.weight",  { o_group_dim, kOLora * kOGroups }, 0.08f);
        b.add_f32(p + "attn_output_b.weight",  { kOGroups * kOLora, kEmbd },       0.08f);

        b.add_f32(p + "hc_attn_fn.weight",     { hc_dim, hc_mix_dim },             0.05f);
        b.add_f32(p + "hc_attn_base.weight",   { hc_mix_dim },                     0.05f);
        b.add_f32(p + "hc_attn_scale.weight",  { 3 },                              0.02f, 0.1f);
        b.add_f32(p + "hc_ffn_fn.weight",      { hc_dim, hc_mix_dim },             0.05f);
        b.add_f32(p + "hc_ffn_base.weight",    { hc_mix_dim },                     0.05f);
        b.add_f32(p + "hc_ffn_scale.weight",   { 3 },                              0.02f, 0.1f);

        if (il == 0) {
            b.add_f32(p + "engram_wkv.weight",  { (int64_t) (engram_max_ngram - 1) * engram_n_head * engram_key_len, kEmbd * (kHcMult + 1) }, 0.05f);
            b.add_f32(p + "engram_gate.weight", { kEmbd, kHcMult }, 0.02f, 1.0f);
        }

        // Layers 1 (ratio=2) and 3 (ratio=4) own compressors + indexers; layer 2 reads layer 1's streams.
        if (il == 1 || il == 3) {
            b.add_f32(p + "attn_compressor_kv.weight",    { kEmbd, kHeadK },           0.08f);
            b.add_f32(p + "attn_compressor_gate.weight",  { kEmbd, kHeadK },           0.08f);
            b.add_f32(p + "attn_compressor_norm.weight",  { kHeadK },                  0.02f, 1.0f);
            b.add_f32(p + "indexer.attn_q_b.weight",      { kQLora, kIdxHead * kIdxDim }, 0.08f);
            b.add_f32(p + "indexer.proj.weight",          { kEmbd, kIdxHead },         0.08f);
            b.add_f32(p + "indexer.attn_k.weight",        { kHeadK, kIdxDim },         0.08f);
            b.add_f32(p + "indexer.k_norm.weight",        { kIdxDim },                 0.02f, 1.0f);
        }

        b.add_f32(p + "ffn_norm.weight",       { kEmbd },                             0.02f, 1.0f);
        b.add_f32(p + "ffn_gate_inp.weight",   { kEmbd, kExperts },                   0.08f);
        b.add_f32(p + "exp_probs_b.bias",      { kExperts },                          0.02f);
        b.add_f32(p + "ffn_gate_exps.weight",  { kEmbd, kFfExp, kExperts },           0.08f);
        b.add_f32(p + "ffn_up_exps.weight",    { kEmbd, kFfExp, kExperts },           0.08f);
        b.add_f32(p + "ffn_down_exps.weight",  { kFfExp, kEmbd, kExperts },           0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight", { kEmbd, kFfExp * kSharedExp },        0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",   { kEmbd, kFfExp * kSharedExp },        0.08f);
        b.add_f32(p + "ffn_down_shexp.weight", { kFfExp * kSharedExp, kEmbd },        0.08f);
    }

    return b.write(path);
}

bool write_dsv41_dspark_gguf(const std::filesystem::path & path) {
    gguf_builder b;
    b.rng = 0xfeedfacecafebeefULL;

    gguf_set_val_str(b.ctx, "general.architecture", "dflash");
    gguf_set_val_str(b.ctx, "general.name", "tiny-dspark-deepseek41");
    gguf_set_val_u32(b.ctx, "dflash.context_length", 512);
    gguf_set_val_u32(b.ctx, "dflash.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "dflash.block_count", kDraftLayer);
    gguf_set_val_u32(b.ctx, "dflash.feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "dflash.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "dflash.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(b.ctx, "dflash.attention.q_lora_rank", kQLora);
    gguf_set_val_u32(b.ctx, "dflash.attention.sliding_window", kDraftSwa);
    gguf_set_val_u32(b.ctx, "dflash.attention.output_group_count", kOGroups);
    gguf_set_val_u32(b.ctx, "dflash.attention.output_lora_rank", kOLora);
    const uint32_t compress_ratios[kDraftLayer] = { 0, 0 };
    gguf_set_arr_data(b.ctx, "dflash.attention.compress_ratios", GGUF_TYPE_UINT32, compress_ratios, kDraftLayer);
    gguf_set_val_u32(b.ctx, "dflash.rope.dimension_count", kRopeDim);
    gguf_set_val_f32(b.ctx, "dflash.rope.freq_base", 10000.0f);
    gguf_set_val_u32(b.ctx, "dflash.expert_count", kExperts);
    gguf_set_val_u32(b.ctx, "dflash.expert_used_count", kExpertUsed);
    gguf_set_val_u32(b.ctx, "dflash.expert_feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "dflash.expert_shared_count", kSharedExp);
    gguf_set_val_f32(b.ctx, "dflash.expert_weights_scale", 1.5f);
    gguf_set_val_bool(b.ctx, "dflash.expert_weights_norm", true);
    gguf_set_val_u32(b.ctx, "dflash.expert_gating_func", (uint32_t) LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS);
    const float swiglu_clamp[kDraftLayer] = { 10.0f, 10.0f };
    gguf_set_arr_data(b.ctx, "dflash.swiglu_clamp_exp", GGUF_TYPE_FLOAT32, swiglu_clamp, kDraftLayer);
    gguf_set_arr_data(b.ctx, "dflash.swiglu_clamp_shexp", GGUF_TYPE_FLOAT32, swiglu_clamp, kDraftLayer);
    gguf_set_val_u32(b.ctx, "dflash.hyper_connection.count", kHcMult);
    gguf_set_val_u32(b.ctx, "dflash.hyper_connection.sinkhorn_iterations", kHcSinkhorn);
    gguf_set_val_f32(b.ctx, "dflash.hyper_connection.epsilon", 1e-6f);
    gguf_set_val_bool(b.ctx, "dflash.hyper_connection.single_pass", true);
    gguf_set_val_u32(b.ctx, "dflash.block_size", kBlockSize);
    const int32_t target_layers[3] = { 1, 2, 3 };
    gguf_set_arr_data(b.ctx, "dflash.target_layers", GGUF_TYPE_INT32, target_layers, 3);
    gguf_set_val_bool(b.ctx, "dflash.sample_from_anchor", true);
    gguf_set_val_bool(b.ctx, "dflash.has_confidence_head", true);

    add_shared_vocab(b.ctx);

    const int64_t hc_dim      = (int64_t) kHcMult * kEmbd;
    const int64_t hc_mix_dim  = (2 + kHcMult) * kHcMult;
    const int64_t o_group_dim = (kHead / kOGroups) * kHeadK;

    // Borrowed token_embd.weight and output.weight are omitted (matching published DSpark GGUFs).
    b.add_f32("fc.weight",              { 3 * kEmbd, kEmbd },          0.08f);
    b.add_f32("enc.output_norm.weight", { kEmbd },                     0.02f, 1.0f);
    b.add_f32("output_norm.weight",     { kEmbd },                     0.02f, 1.0f);
    b.add_f32("conf_proj.weight",       { kEmbd + kMarkovRank, 1 },    0.10f);
    b.add_f32("markov_w1.weight",       { kMarkovRank, kVocab },       0.10f);
    b.add_f32("markov_w2.weight",       { kMarkovRank, kVocab },       0.10f);

    for (int il = 0; il < kDraftLayer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";

        b.add_f32(p + "attn_norm.weight",      { kEmbd },                          0.02f, 1.0f);
        b.add_f32(p + "attn_sinks.weight",     { kHead },                          0.05f);
        b.add_f32(p + "attn_q_a.weight",       { kEmbd, kQLora },                  0.08f);
        b.add_f32(p + "attn_q_a_norm.weight",  { kQLora },                         0.02f, 1.0f);
        b.add_f32(p + "attn_q_b.weight",       { kQLora, kHead * kHeadK },         0.08f);
        b.add_f32(p + "attn_kv.weight",        { kEmbd, kHeadK },                  0.08f);
        b.add_f32(p + "attn_kv_a_norm.weight", { kHeadK },                         0.02f, 1.0f);
        b.add_f32(p + "attn_output_a.weight",  { o_group_dim, kOLora * kOGroups }, 0.08f);
        b.add_f32(p + "attn_output_b.weight",  { kOGroups * kOLora, kEmbd },       0.08f);

        b.add_f32(p + "hc_attn_fn.weight",     { hc_dim, hc_mix_dim },             0.05f);
        b.add_f32(p + "hc_attn_base.weight",   { hc_mix_dim },                     0.05f);
        b.add_f32(p + "hc_attn_scale.weight",  { 3 },                              0.02f, 0.1f);
        b.add_f32(p + "hc_ffn_fn.weight",      { hc_dim, hc_mix_dim },             0.05f);
        b.add_f32(p + "hc_ffn_base.weight",    { hc_mix_dim },                     0.05f);
        b.add_f32(p + "hc_ffn_scale.weight",   { 3 },                              0.02f, 0.1f);

        b.add_f32(p + "ffn_norm.weight",       { kEmbd },                          0.02f, 1.0f);
        b.add_f32(p + "ffn_gate_inp.weight",   { kEmbd, kExperts },                0.08f);
        b.add_f32(p + "exp_probs_b.bias",      { kExperts },                       0.02f);
        b.add_f32(p + "ffn_gate_exps.weight",  { kEmbd, kFfExp, kExperts },        0.08f);
        b.add_f32(p + "ffn_up_exps.weight",    { kEmbd, kFfExp, kExperts },        0.08f);
        b.add_f32(p + "ffn_down_exps.weight",  { kFfExp, kEmbd, kExperts },        0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight", { kEmbd, kFfExp * kSharedExp },     0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",   { kEmbd, kFfExp * kSharedExp },     0.08f);
        b.add_f32(p + "ffn_down_shexp.weight", { kFfExp * kSharedExp, kEmbd },     0.08f);
    }

    return b.write(path);
}

llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

bool decode_tokens(
        llama_context * ctx,
        const std::vector<llama_token> & toks,
        llama_pos pos0,
        bool all_logits,
        llama_seq_id seq_id = 0) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        common_batch_add(batch, toks[i], pos0 + (llama_pos) i, { seq_id }, all_logits || i + 1 == toks.size());
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc == 0;
}

bool test_dsv41_rollback_exactness(const llama_model * tgt_model, int32_t ngl) {
    const char * tag = ngl > 0 ? "gpu" : "cpu";

    auto make_ctx = [&](uint32_t n_rs_seq, uint32_t n_ubatch, uint32_t n_seq_max = 1) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx      = 128 * n_seq_max;
        cp.n_batch    = 64;
        cp.n_ubatch   = n_ubatch;
        cp.n_seq_max  = n_seq_max;
        cp.n_threads  = 2;
        cp.n_threads_batch = 2;
        cp.offload_kqv = ngl > 0;
        cp.op_offload  = ngl > 0;
        cp.n_rs_seq   = n_rs_seq;
        return llama_init_from_model(const_cast<llama_model *>(tgt_model), cp);
    };

    // Case 1: speculative verification batch crosses both ratio=2 and ratio=4 boundaries,
    // then rejects 3 tokens and decodes a different suffix. The clean reference decodes the
    // kept prefix and the same 3-token replacement batch to isolate rollback from batching.
    llama_context * ctx_rb  = make_ctx(/*n_rs_seq=*/5, /*n_ubatch=*/32);
    llama_context * ctx_ref = make_ctx(/*n_rs_seq=*/0, /*n_ubatch=*/32);
    if (!ctx_rb || !ctx_ref) {
        std::fprintf(stderr, "[rollback-%s] failed to create contexts\n", tag);
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        return false;
    }

    if (llama_n_rs_seq(ctx_rb) != 5 || common_context_can_seq_rm(ctx_rb) != COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
        std::fprintf(stderr, "[rollback-%s] expected n_rs_seq=5 and RS seq_rm, got n_rs_seq=%u can_seq_rm=%d\n",
                tag, llama_n_rs_seq(ctx_rb), (int) common_context_can_seq_rm(ctx_rb));
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        return false;
    }

    const std::vector<llama_token> prompt = { 1, 2, 3, 4, 5, 6 };           // pos 0..5
    const std::vector<llama_token> spec   = { 7, 8, 9, 10, 11 };            // pos 6..10 (crosses pos 7 ratio=4 & pos 9 ratio=2)
    const std::vector<llama_token> kept   = { 7, 8 };                       // pos 6..7 kept after rollback
    const std::vector<llama_token> alt    = { 15, 16, 17 };                 // pos 8..10 after rolling back pos 8..10

    bool ok = decode_tokens(ctx_rb, prompt, 0, false) && decode_tokens(ctx_rb, spec, 6, true);
    if (!ok) {
        std::fprintf(stderr, "[rollback-%s] decode before rollback failed\n", tag);
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        return false;
    }

    auto * mem_rb = llama_get_memory(ctx_rb);
    // Rollback beyond rs_max (6 > 5) must fail cleanly without mutating state.
    if (llama_memory_seq_rm(mem_rb, 0, 5, -1)) {
        std::fprintf(stderr, "[rollback-%s] expected rollback beyond rs_max to fail\n", tag);
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        return false;
    }
    // Rollback 3 tokens (pos 8..10) must succeed.
    if (!llama_memory_seq_rm(mem_rb, 0, 8, -1)) {
        std::fprintf(stderr, "[rollback-%s] seq_rm(0, 8, -1) failed\n", tag);
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        return false;
    }
    // Stacked partial rollback must fail cleanly.
    if (llama_memory_seq_rm(mem_rb, 0, 7, -1)) {
        std::fprintf(stderr, "[rollback-%s] expected stacked partial rollback to fail\n", tag);
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        return false;
    }

    ok = decode_tokens(ctx_rb, alt, 8, true);
    ok = ok && decode_tokens(ctx_ref, prompt, 0, false) &&
         decode_tokens(ctx_ref, kept, 6, false) &&
         decode_tokens(ctx_ref, alt, 8, true);
    if (!ok) {
        std::fprintf(stderr, "[rollback-%s] decode after rollback failed\n", tag);
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        return false;
    }

    const float * logits_rb  = llama_get_logits_ith(ctx_rb, (int32_t) alt.size() - 1);
    const float * logits_ref = llama_get_logits_ith(ctx_ref, (int32_t) alt.size() - 1);
    float max_diff = 0.0f;
    for (int i = 0; i < kVocab; ++i) {
        max_diff = std::max(max_diff, std::fabs(logits_rb[i] - logits_ref[i]));
    }
    llama_free(ctx_rb);
    llama_free(ctx_ref);

    const float tol = ngl > 0 ? 1e-2f : 1e-4f;
    if (max_diff > tol) {
        std::fprintf(stderr, "[rollback-%s] logits mismatch after rollback: max_diff=%g (tol=%g)\n", tag, max_diff, tol);
        return false;
    }

    // Case 2: multi-ubatch prompt with n_ubatch=8, n_rs_seq=4 -> n_keep_tail=5 keeps trailing tokens together
    // so rolling back 4 tokens from an 11-token prompt matches a clean 7-token prefix + same 2-token suffix.
    llama_context * ctx_split = make_ctx(/*n_rs_seq=*/4, /*n_ubatch=*/8);
    llama_context * ctx_clean = make_ctx(/*n_rs_seq=*/0, /*n_ubatch=*/8);
    if (!ctx_split || !ctx_clean) {
        llama_free(ctx_split);
        llama_free(ctx_clean);
        return false;
    }

    const std::vector<llama_token> long_prompt = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }; // 11 tokens across 2 ubatches
    const std::vector<llama_token> suffix      = { 20, 21 };
    ok = decode_tokens(ctx_split, long_prompt, 0, false) &&
         llama_memory_seq_rm(llama_get_memory(ctx_split), 0, 7, -1) &&
         decode_tokens(ctx_split, suffix, 7, true);
    ok = ok && decode_tokens(ctx_clean, prompt, 0, false) &&
         decode_tokens(ctx_clean, { 7 }, 6, false) &&
         decode_tokens(ctx_clean, suffix, 7, true);
    if (!ok) {
        std::fprintf(stderr, "[rollback-%s] multi-ubatch rollback failed\n", tag);
        llama_free(ctx_split);
        llama_free(ctx_clean);
        return false;
    }

    const float * ls = llama_get_logits_ith(ctx_split, 1);
    const float * lc = llama_get_logits_ith(ctx_clean, 1);
    float max_diff_split = 0.0f;
    for (int i = 0; i < kVocab; ++i) {
        max_diff_split = std::max(max_diff_split, std::fabs(ls[i] - lc[i]));
    }
    llama_free(ctx_split);
    llama_free(ctx_clean);

    if (max_diff_split > tol) {
        std::fprintf(stderr, "[rollback-%s] multi-ubatch rollback logits mismatch: max_diff=%g (tol=%g)\n", tag, max_diff_split, tol);
        return false;
    }

    // Case 3: copying a rolled-back sequence before its next decode must copy the selected
    // rollback snapshot plane (not plane 0 with rejected token state). Decode pos 6 in the
    // same 1-token batch in both contexts so kept-prefix math is identical across CPU kernels,
    // then decode 4 rejected tokens (crossing ratio=2 and ratio=4 boundaries) and roll back.
    llama_context * ctx_2seq   = make_ctx(/*n_rs_seq=*/5, /*n_ubatch=*/32, /*n_seq_max=*/2);
    llama_context * ctx_clean2 = make_ctx(/*n_rs_seq=*/0, /*n_ubatch=*/32, /*n_seq_max=*/1);
    if (!ctx_2seq || !ctx_clean2) {
        llama_free(ctx_2seq);
        llama_free(ctx_clean2);
        return false;
    }

    const std::vector<llama_token> rejected = { 8, 9, 10, 11 }; // pos 7..10 (crosses pos 7 ratio=4 & pos 9 ratio=2)
    const std::vector<llama_token> cont     = { 22, 23, 24 };
    auto * mem_2seq = llama_get_memory(ctx_2seq);
    ok = decode_tokens(ctx_2seq, prompt, 0, false, /*seq_id=*/0) &&
         decode_tokens(ctx_2seq, { 7 }, 6, false, /*seq_id=*/0) &&
         decode_tokens(ctx_2seq, rejected, 7, true, /*seq_id=*/0) &&
         llama_memory_seq_rm(mem_2seq, 0, 7, -1);
    if (!ok) {
        std::fprintf(stderr, "[rollback-%s] 2-seq setup/rollback failed\n", tag);
        llama_free(ctx_2seq);
        llama_free(ctx_clean2);
        return false;
    }
    llama_memory_seq_cp(mem_2seq, 0, 1, -1, -1);

    ok = decode_tokens(ctx_clean2, prompt, 0, false, 0) &&
         decode_tokens(ctx_clean2, { 7 }, 6, false, 0) &&
         decode_tokens(ctx_clean2, cont, 7, true, 0);
    ok = ok && decode_tokens(ctx_2seq, cont, 7, true, /*seq_id=*/1);
    if (!ok) {
        std::fprintf(stderr, "[rollback-%s] 2-seq continuation on copied seq 1 failed\n", tag);
        llama_free(ctx_2seq);
        llama_free(ctx_clean2);
        return false;
    }

    const float * l_ref2 = llama_get_logits_ith(ctx_clean2, (int32_t) cont.size() - 1);
    const float * l_seq1 = llama_get_logits_ith(ctx_2seq,   (int32_t) cont.size() - 1);
    float max_diff_seq1 = 0.0f;
    for (int i = 0; i < kVocab; ++i) {
        max_diff_seq1 = std::max(max_diff_seq1, std::fabs(l_seq1[i] - l_ref2[i]));
    }

    ok = decode_tokens(ctx_2seq, cont, 7, true, /*seq_id=*/0);
    if (!ok) {
        std::fprintf(stderr, "[rollback-%s] 2-seq continuation on source seq 0 failed\n", tag);
        llama_free(ctx_2seq);
        llama_free(ctx_clean2);
        return false;
    }
    const float * l_seq0 = llama_get_logits_ith(ctx_2seq, (int32_t) cont.size() - 1);
    float max_diff_seq0 = 0.0f;
    for (int i = 0; i < kVocab; ++i) {
        max_diff_seq0 = std::max(max_diff_seq0, std::fabs(l_seq0[i] - l_ref2[i]));
    }
    llama_free(ctx_2seq);
    llama_free(ctx_clean2);

    if (max_diff_seq1 > tol || max_diff_seq0 > tol) {
        std::fprintf(stderr, "[rollback-%s] 2-seq seq_cp after rollback mismatch: seq1=%g seq0=%g (tol=%g)\n",
                tag, max_diff_seq1, max_diff_seq0, tol);
        return false;
    }

    std::printf("[PASS] dsv41_rollback_%s (max_diff=%.2e, multi_ubatch_diff=%.2e, seq_cp_seq1=%.2e, seq_cp_seq0=%.2e)\n",
            tag, max_diff, max_diff_split, max_diff_seq1, max_diff_seq0);
    return true;
}

bool test_dspark_speculative_loop(
        const char * label,
        const llama_model * tgt_model,
        const llama_model * dft_model,
        common_speculative_type spec_type,
        int32_t ngl) {
    // 1. Greedy baseline without speculative decoding (24 generated tokens, well past kDraftSwa=8).
    const std::vector<llama_token> prompt = { 1, 2, 3, 4, 5, 6 };
    constexpr int kGenTokens = 24;

    llama_context_params tcp = llama_context_default_params();
    tcp.n_ctx           = 256;
    tcp.n_batch         = 64;
    tcp.n_ubatch        = 64;
    tcp.n_threads       = 2;
    tcp.n_threads_batch = 2;
    tcp.offload_kqv     = ngl > 0;
    tcp.op_offload      = ngl > 0;

    std::vector<llama_token> ref_tokens;
    {
        llama_context * ctx_ref = llama_init_from_model(const_cast<llama_model *>(tgt_model), tcp);
        if (!ctx_ref) {
            std::fprintf(stderr, "[%s] failed to init ref target context\n", label);
            return false;
        }
        if (!decode_tokens(ctx_ref, prompt, 0, false)) {
            llama_free(ctx_ref);
            return false;
        }
        llama_token last = argmax_logits(llama_get_logits_ith(ctx_ref, -1), kVocab);
        ref_tokens.push_back(last);
        llama_pos pos = (llama_pos) prompt.size();
        for (int i = 1; i < kGenTokens; ++i) {
            if (!decode_tokens(ctx_ref, { last }, pos++, false)) {
                llama_free(ctx_ref);
                return false;
            }
            last = argmax_logits(llama_get_logits_ith(ctx_ref, -1), kVocab);
            ref_tokens.push_back(last);
        }
        llama_free(ctx_ref);
    }

    // 2. Speculative decoding with DSV4.1 DSpark drafter.
    tcp.n_rs_seq = kBlockSize;
    llama_context * ctx_tgt = llama_init_from_model(const_cast<llama_model *>(tgt_model), tcp);
    if (!ctx_tgt) {
        std::fprintf(stderr, "[%s] failed to init target context\n", label);
        return false;
    }

    common_params_speculative sparams;
    sparams.type                 = spec_type;
    sparams.draft.model          = const_cast<llama_model *>(dft_model);
    sparams.draft.n_max          = kBlockSize;
    sparams.draft.n_min          = 0;
    sparams.draft.p_min          = 0.0f;
    sparams.draft.p_min_explicit = true;
    sparams.draft.cparams        = llama_context_default_params();
    sparams.draft.cparams.n_ctx           = 256;
    sparams.draft.cparams.n_batch         = 64;
    sparams.draft.cparams.n_ubatch        = 64;
    sparams.draft.cparams.n_threads       = 2;
    sparams.draft.cparams.n_threads_batch = 2;
    sparams.draft.cparams.offload_kqv     = ngl > 0;
    sparams.draft.cparams.op_offload      = ngl > 0;

    common_speculative * spec = common_speculative_init(sparams, ctx_tgt);
    if (!spec) {
        std::fprintf(stderr, "[%s] common_speculative_init failed\n", label);
        llama_free(ctx_tgt);
        return false;
    }

    // Prefill prompt + ingest target taps.
    llama_batch pbatch = llama_batch_init((int32_t) prompt.size(), 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(pbatch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    if (llama_decode(ctx_tgt, pbatch) != 0 || !common_speculative_process(spec, pbatch, 0)) {
        std::fprintf(stderr, "[%s] prompt decode/ingest failed\n", label);
        llama_batch_free(pbatch);
        common_speculative_free(spec);
        llama_free(ctx_tgt);
        return false;
    }
    llama_batch_free(pbatch);

    std::vector<llama_token> history = prompt;
    std::vector<llama_token> gen_tokens;
    llama_token last = argmax_logits(llama_get_logits_ith(ctx_tgt, -1), kVocab);
    gen_tokens.push_back(last);

    // Check confidence gating: p_min=1.0 -> 0 drafts, p_min=0.0 -> kBlockSize drafts.
    {
        auto sp_hi = sparams;
        sp_hi.draft.p_min = 1.0f;
        const auto d_hi = common_speculative_draft(spec, sp_hi, history, last);
        if (!d_hi.empty()) {
            std::fprintf(stderr, "[%s] expected 0 drafts at p_min=1.0, got %zu\n", label, d_hi.size());
            common_speculative_free(spec);
            llama_free(ctx_tgt);
            return false;
        }
        const auto d_lo = common_speculative_draft(spec, sparams, history, last);
        if ((int32_t) d_lo.size() != kBlockSize) {
            std::fprintf(stderr, "[%s] expected %d drafts at p_min=0.0, got %zu\n", label, kBlockSize, d_lo.size());
            common_speculative_free(spec);
            llama_free(ctx_tgt);
            return false;
        }
    }

    int n_rollbacks = 0;
    while ((int) gen_tokens.size() < kGenTokens) {
        const auto drafts = common_speculative_draft(spec, sparams, history, last);
        if (drafts.empty()) {
            std::fprintf(stderr, "[%s] unexpectedly got empty draft at pos=%zu\n", label, history.size());
            common_speculative_free(spec);
            llama_free(ctx_tgt);
            return false;
        }

        const llama_pos pos0 = (llama_pos) history.size();
        llama_batch vbatch = llama_batch_init((int32_t) (1 + drafts.size()), 0, 1);
        common_batch_add(vbatch, last, pos0, { 0 }, true);
        for (size_t i = 0; i < drafts.size(); ++i) {
            common_batch_add(vbatch, drafts[i], pos0 + 1 + (llama_pos) i, { 0 }, true);
        }
        if (llama_decode(ctx_tgt, vbatch) != 0) {
            std::fprintf(stderr, "[%s] verify decode failed at pos=%d\n", label, pos0);
            llama_batch_free(vbatch);
            common_speculative_free(spec);
            llama_free(ctx_tgt);
            return false;
        }

        size_t n_accept = 0;
        llama_token next_tok = argmax_logits(llama_get_logits_ith(ctx_tgt, 0), kVocab);
        while (n_accept < drafts.size() && next_tok == drafts[n_accept]) {
            ++n_accept;
            next_tok = argmax_logits(llama_get_logits_ith(ctx_tgt, (int32_t) n_accept), kVocab);
        }

        // Ingest only accepted positions (anchor + n_accept drafts) into draft cache.
        llama_batch ibatch = vbatch;
        ibatch.n_tokens = (int32_t) (1 + n_accept);
        if (!common_speculative_process(spec, ibatch, 0)) {
            std::fprintf(stderr, "[%s] draft ingest failed after verify at pos=%d\n", label, pos0);
            llama_batch_free(vbatch);
            common_speculative_free(spec);
            llama_free(ctx_tgt);
            return false;
        }

        if (n_accept < drafts.size()) {
            const llama_pos keep_end = pos0 + 1 + (llama_pos) n_accept;
            if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, keep_end, -1)) {
                std::fprintf(stderr, "[%s] target seq_rm(%d, -1) failed on rejection\n", label, keep_end);
                llama_batch_free(vbatch);
                common_speculative_free(spec);
                llama_free(ctx_tgt);
                return false;
            }
            ++n_rollbacks;
        }
        llama_batch_free(vbatch);

        history.push_back(last);
        for (size_t i = 0; i < n_accept; ++i) {
            history.push_back(drafts[i]);
            if ((int) gen_tokens.size() < kGenTokens) {
                gen_tokens.push_back(drafts[i]);
            }
        }
        last = next_tok;
        if ((int) gen_tokens.size() < kGenTokens) {
            gen_tokens.push_back(last);
        }
    }

    common_speculative_free(spec);
    llama_free(ctx_tgt);

    if (gen_tokens != ref_tokens) {
        std::fprintf(stderr, "[%s] speculative output diverged from greedy target baseline\n", label);
        for (size_t i = 0; i < ref_tokens.size(); ++i) {
            if (gen_tokens[i] != ref_tokens[i]) {
                std::fprintf(stderr, "  first diff at idx=%zu: got=%d expected=%d\n", i, gen_tokens[i], ref_tokens[i]);
                break;
            }
        }
        return false;
    }

    std::printf("[PASS] %s (tokens=%zu exact match, rollbacks=%d)\n", label, gen_tokens.size(), n_rollbacks);
    return true;
}

bool test_model_facts_dspark_experts_null(const std::filesystem::path & dft_path) {
    const std::string path_str = dft_path.string();
    const char * paths[1] = { path_str.c_str() };
    std::string out;
    char err[256] = {};
    auto write_cb = [](const char * text, size_t size, void * user) {
        static_cast<std::string *>(user)->append(text, size);
    };
    if (!llama_ssd_model_facts(paths, 1, false, write_cb, &out, err, sizeof(err))) {
        std::fprintf(stderr, "[model_facts] llama_ssd_model_facts failed: %s\n", err);
        return false;
    }
    if (out.find("\"architecture\":\"dflash\"") == std::string::npos ||
            out.find("\"experts\":null") == std::string::npos ||
            out.find("blk.0.ffn_gate_exps.weight") == std::string::npos) {
        std::fprintf(stderr, "[model_facts] unexpected JSON for DSV4.1 DSpark: %s\n", out.c_str());
        return false;
    }
    std::printf("[PASS] dspark_model_facts_experts_null\n");
    return true;
}

#ifdef INFERSD_TEST_WITH_SERVER
bool test_server_decode_probe_and_defer_experts(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    common_params params;
    params.model.path            = tgt_path.string();
    params.n_ctx                 = 512;
    params.n_batch               = 64;
    params.n_ubatch              = 64;
    params.n_parallel            = 1;
    params.n_gpu_layers          = ngl;
    params.cpuparams.n_threads   = 2;
    params.cpuparams_batch.n_threads = 2;
    params.warmup                = false;
    params.defer_experts         = true;
    params.speculative.type      = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    params.speculative.draft.mparams.path = dft_path.string();
    params.speculative.draft.n_gpu_layers = ngl;
    params.speculative.draft.n_max        = kBlockSize;
    params.speculative.draft.n_min        = 0;
    params.speculative.draft.p_min        = 0.0f;
    params.speculative.draft.p_min_explicit = true;

    server_context ctx_server;
    std::string probe_json;
    const int rc = server_decode_probe(ctx_server, params, &probe_json);
    if (rc != 0) {
        std::fprintf(stderr, "[%s] server_decode_probe returned %d\n", label, rc);
        return false;
    }
    const auto parsed = nlohmann::json::parse(probe_json);
    if (parsed.value("version", 0) != 1 || parsed.value("steps", 0) != 8 ||
            !parsed.contains("rows") || parsed.at("rows").size() != (size_t) (kBlockSize + 1) ||
            !parsed.contains("draft") || !parsed.at("draft").is_object() ||
            parsed.at("draft").value("ms", 0.0) <= 0.0) {
        std::fprintf(stderr, "[%s] unexpected decode probe output: %s\n", label, probe_json.c_str());
        return false;
    }

    // N_PROMPT(32) + N_DECODE_WARM_UP(6) + (2 + 8) * sum(1..6) = 38 + 210 = 248 tokens, far past kDraftSwa=8.
    const size_t expected_ingested = 32 + 6 + 10 * (1 + 2 + 3 + 4 + 5 + 6);
    const size_t got_ingested = common_speculative_paired_ingested_tokens(ctx_server.get_speculative(0));
    if (got_ingested != expected_ingested) {
        std::fprintf(stderr, "[%s] expected %zu ingested tokens, got %zu\n", label, expected_ingested, got_ingested);
        return false;
    }

    std::printf("[PASS] %s (ingested=%zu, draft=%.3f ms)\n",
            label, got_ingested, parsed.at("draft").at("ms").get<double>());
    return true;
}
#endif

} // namespace

int main() {
    llama_backend_init();

    const auto tmp_dir = std::filesystem::temp_directory_path() / "inferssd_test_deepseek41_dspark";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    const auto tgt_path = tmp_dir / "tiny-DeepSeek-V4.1-Flash.gguf";
    const auto dft_path = tmp_dir / "dspark-tiny-DeepSeek-V4.1-Flash-F32.gguf";

    if (!write_deepseek41_gguf(tgt_path) || !write_dsv41_dspark_gguf(dft_path)) {
        std::fprintf(stderr, "failed to write synthetic GGUFs\n");
        llama_backend_free();
        return 1;
    }

    bool ok = test_model_facts_dspark_experts_null(dft_path);

    std::vector<int32_t> ngl_modes = { 0 };
    if (llama_supports_gpu_offload()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            const auto t = ggml_backend_dev_type(ggml_backend_dev_get(i));
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                ngl_modes.push_back(99);
                break;
            }
        }
    }

    for (int32_t ngl : ngl_modes) {
        const char * tag = ngl > 0 ? "gpu" : "cpu";

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = ngl;
        llama_model * tgt = llama_model_load_from_file(tgt_path.string().c_str(), mp);
        llama_model * dft = llama_model_load_from_file(dft_path.string().c_str(), mp);
        if (!tgt || !dft) {
            std::fprintf(stderr, "[%s] failed to load models (tgt=%p dft=%p)\n", tag, (void *) tgt, (void *) dft);
            llama_model_free(dft);
            llama_model_free(tgt);
            ok = false;
            continue;
        }

        // Verify loaded draft model geometry & metadata.
        const bool meta_ok =
                llama_model_dflash_is_dspark(dft) &&
                llama_model_dspark_has_confidence(dft) &&
                llama_model_dspark_samples_anchor(dft) &&
                llama_model_dflash_block_size(dft) == kBlockSize &&
                llama_model_rope_type(dft) == LLAMA_ROPE_TYPE_NORM &&
                llama_model_n_swa(dft) == kDraftSwa + 1;
        if (!meta_ok) {
            std::fprintf(stderr, "[%s] unexpected DSV4.1 DSpark model metadata (dspark=%d conf=%d anchor=%d blk=%u rope=%d swa=%d)\n",
                    tag, llama_model_dflash_is_dspark(dft), llama_model_dspark_has_confidence(dft),
                    llama_model_dspark_samples_anchor(dft), llama_model_dflash_block_size(dft),
                    (int) llama_model_rope_type(dft), llama_model_n_swa(dft));
            ok = false;
        } else {
            std::printf("[PASS] load_dsv41_dspark_%s\n", tag);
        }

        ok = test_dsv41_rollback_exactness(tgt, ngl) && ok;
        ok = test_dspark_speculative_loop(
                ngl > 0 ? "dspark_explicit_gpu" : "dspark_explicit_cpu",
                tgt, dft, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, ngl) && ok;
        ok = test_dspark_speculative_loop(
                ngl > 0 ? "dflash_auto_promote_gpu" : "dflash_auto_promote_cpu",
                tgt, dft, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, ngl) && ok;
        ok = test_dspark_speculative_loop(
                ngl > 0 ? "spec_auto_gpu" : "spec_auto_cpu",
                tgt, dft, COMMON_SPECULATIVE_TYPE_NONE, ngl) && ok;

        // Variant mismatch (--spec-type draft-dflash2 with a DSpark GGUF) must fail cleanly
        // without creating a draft context or reclaiming target memory.
        {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx     = 64;
            cp.n_batch   = 32;
            cp.n_ubatch  = 32;
            cp.n_seq_max = 1;
            cp.n_rs_seq  = 1;
            llama_context * tgt_ctx = llama_init_from_model(tgt, cp);
            if (!tgt_ctx) {
                std::fprintf(stderr, "[%s] failed to create target context for mismatch test\n", tag);
                ok = false;
            } else {
                common_params_speculative sp;
                sp.type          = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
                sp.draft.model   = dft;
                sp.draft.cparams = llama_context_default_params();
                common_speculative * bad = common_speculative_init(sp, tgt_ctx);
                if (bad != nullptr) {
                    std::fprintf(stderr, "[%s] expected draft-dflash2 + DSpark GGUF to fail\n", tag);
                    common_speculative_free(bad);
                    ok = false;
                }
                llama_free(tgt_ctx);
            }
        }

        // Verify llama_ssd_options_set_draft_model handles loaded draft weights and NULL reset safely.
        {
            char err[256] = {};
            llama_ssd_options * opts = llama_ssd_options_create(nullptr, nullptr, 0, nullptr, err, sizeof(err));
            if (opts == nullptr) {
                std::fprintf(stderr, "[%s] llama_ssd_options_create failed: %s\n", tag, err);
                ok = false;
            } else {
                llama_ssd_options_set_draft_model(opts, dft);
                llama_ssd_options_set_draft_model(opts, nullptr);
                llama_ssd_options_set_draft_model(nullptr, dft);
                llama_ssd_options_free(opts);
            }
        }

        llama_model_free(dft);
        llama_model_free(tgt);

#ifdef INFERSD_TEST_WITH_SERVER
        ok = test_server_decode_probe_and_defer_experts(
                ngl > 0 ? "server_decode_probe_gpu" : "server_decode_probe_cpu",
                tgt_path, dft_path, ngl) && ok;
#endif
    }

    std::filesystem::remove_all(tmp_dir, ec);
    llama_backend_free();
    return ok ? 0 : 1;
}
