// SPDX-License-Identifier: Apache-2.0
// Synthetic regression test exercising DeepSeek-V4 hash-routed MoE layers (dsv4_hash_layer_count > 0).

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int32_t kVocab      = 16;
constexpr int32_t kEmbd       = 128;
constexpr int32_t kHead       = 2;
constexpr int32_t kHeadKv     = 1;
constexpr int32_t kHeadDim    = 64;
constexpr int32_t kQLora      = 16;
constexpr int32_t kOGroups    = 2;
constexpr int32_t kOLora      = 8;
constexpr int32_t kHcMult     = 4;
constexpr int32_t kHcDim      = kHcMult * kEmbd;
constexpr int32_t kHcMixDim   = (2 + kHcMult) * kHcMult;
constexpr int32_t kLayers     = 2;
constexpr int32_t kExperts    = 4;
constexpr int32_t kExpertUsed = 2;
constexpr int32_t kShared     = 1;
constexpr int32_t kFfExp      = 32;

void require(bool cond, const char * msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void write_deepseek4_hash_gguf(const std::filesystem::path & path, bool alt_table) {
    ggml_init_params params = { 64u * 1024u * 1024u, nullptr, false };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    require(bool(ctx), "ggml_init failed");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    require(bool(gguf), "gguf_init_empty failed");

    gguf_set_val_str(gguf.get(), "general.architecture", "deepseek4");
    gguf_set_val_u32(gguf.get(), "deepseek4.block_count", kLayers);
    gguf_set_val_u32(gguf.get(), "deepseek4.context_length", 64);
    gguf_set_val_u32(gguf.get(), "deepseek4.embedding_length", kEmbd);
    gguf_set_val_u32(gguf.get(), "deepseek4.feed_forward_length", kFfExp);
    gguf_set_val_u32(gguf.get(), "deepseek4.expert_feed_forward_length", kFfExp);
    gguf_set_val_u32(gguf.get(), "deepseek4.expert_count", kExperts);
    gguf_set_val_u32(gguf.get(), "deepseek4.expert_used_count", kExpertUsed);
    gguf_set_val_u32(gguf.get(), "deepseek4.expert_shared_count", kShared);
    gguf_set_val_f32(gguf.get(), "deepseek4.expert_weights_scale", 1.0f);
    gguf_set_val_bool(gguf.get(), "deepseek4.expert_weights_norm", true);
    gguf_set_val_u32(gguf.get(), "deepseek4.expert_gating_func", 4); // sqrtsoftplus
    gguf_set_val_f32(gguf.get(), "deepseek4.swiglu_clamp_exp", 10.0f);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.head_count", kHead);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.key_length", kHeadDim);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.value_length", kHeadDim);
    gguf_set_val_u32(gguf.get(), "deepseek4.rope.dimension_count", kHeadDim / 2);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.q_lora_rank", kQLora);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.sliding_window", 16);
    gguf_set_val_f32(gguf.get(), "deepseek4.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.indexer.head_count", 1);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.indexer.key_length", kHeadDim);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.indexer.top_k", 16);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.output_group_count", kOGroups);
    gguf_set_val_u32(gguf.get(), "deepseek4.attention.output_lora_rank", kOLora);
    const uint32_t ratios[kLayers] = { 0, 0 };
    gguf_set_arr_data(gguf.get(), "deepseek4.attention.compress_ratios", GGUF_TYPE_UINT32, ratios, kLayers);
    gguf_set_val_f32(gguf.get(), "deepseek4.attention.compress_rope_freq_base", 160000.0f);
    gguf_set_val_u32(gguf.get(), "deepseek4.hyper_connection.count", kHcMult);
    gguf_set_val_u32(gguf.get(), "deepseek4.hyper_connection.sinkhorn_iterations", 2);
    gguf_set_val_f32(gguf.get(), "deepseek4.hyper_connection.epsilon", 1e-6f);
    gguf_set_val_u32(gguf.get(), "deepseek4.hash_layer_count", 1);

    std::vector<std::string> vocab_strings(kVocab);
    std::vector<const char *> vocab_ptrs(kVocab);
    std::vector<float> scores(kVocab, 0.0f);
    std::vector<int32_t> token_types(kVocab, 1);
    for (int i = 0; i < kVocab; ++i) {
        vocab_strings[i] = "t" + std::to_string(i);
        vocab_ptrs[i] = vocab_strings[i].c_str();
    }
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", vocab_ptrs.data(), kVocab);
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), kVocab);
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), kVocab);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 1);

    std::mt19937 rng(20261210);
    std::normal_distribution<float> dist(0.0f, 0.15f);
    auto fill_f32 = [&](ggml_tensor * t, float bias = 0.0f) {
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            p[i] = dist(rng) + bias;
        }
    };
    auto add_1d = [&](const std::string & name, int64_t n0, float bias = 0.0f) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        fill_f32(t, bias);
        gguf_add_tensor(gguf.get(), t);
    };
    auto add_2d = [&](const std::string & name, int64_t n0, int64_t n1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        fill_f32(t);
        gguf_add_tensor(gguf.get(), t);
    };
    auto add_3d = [&](const std::string & name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        fill_f32(t);
        gguf_add_tensor(gguf.get(), t);
    };

    add_2d("token_embd.weight", kEmbd, kVocab);
    add_1d("output_norm.weight", kEmbd, 1.0f);
    add_2d("output.weight", kEmbd, kVocab);
    add_2d("output_hc_fn.weight", kHcDim, kHcMult);
    add_1d("output_hc_base.weight", kHcMult, 0.25f);
    add_1d("output_hc_scale.weight", 1, 0.1f);

    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add_1d(p + "attn_norm.weight", kEmbd, 1.0f);
        add_1d(p + "attn_sinks.weight", kHead);
        add_2d(p + "attn_q_a.weight", kEmbd, kQLora);
        add_1d(p + "attn_q_a_norm.weight", kQLora, 1.0f);
        add_2d(p + "attn_q_b.weight", kQLora, kHead * kHeadDim);
        add_2d(p + "attn_kv.weight", kEmbd, kHeadDim);
        add_1d(p + "attn_kv_a_norm.weight", kHeadDim, 1.0f);
        add_2d(p + "attn_output_a.weight", kHead * kHeadDim / kOGroups, kOLora * kOGroups);
        add_2d(p + "attn_output_b.weight", kOGroups * kOLora, kEmbd);
        add_2d(p + "hc_attn_fn.weight", kHcDim, kHcMixDim);
        add_1d(p + "hc_attn_base.weight", kHcMixDim, 0.1f);
        add_1d(p + "hc_attn_scale.weight", 3, 0.1f);
        add_2d(p + "hc_ffn_fn.weight", kHcDim, kHcMixDim);
        add_1d(p + "hc_ffn_base.weight", kHcMixDim, 0.1f);
        add_1d(p + "hc_ffn_scale.weight", 3, 0.1f);
        add_2d(p + "ffn_gate_inp.weight", kEmbd, kExperts);
        if (i == 0) {
            ggml_tensor * tid2eid = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, kExpertUsed, kVocab);
            ggml_set_name(tid2eid, (p + "ffn_gate_tid2eid.weight").c_str());
            int32_t * ids = static_cast<int32_t *>(tid2eid->data);
            for (int tok = 0; tok < kVocab; ++tok) {
                const int base = (tok + (alt_table ? 2 : 0)) % kExperts;
                ids[tok * kExpertUsed + 0] = base;
                ids[tok * kExpertUsed + 1] = (base + 1) % kExperts;
            }
            gguf_add_tensor(gguf.get(), tid2eid);
        } else {
            add_1d(p + "exp_probs_b.bias", kExperts);
        }
        add_1d(p + "ffn_norm.weight", kEmbd, 1.0f);
        add_3d(p + "ffn_gate_exps.weight", kEmbd, kFfExp, kExperts);
        add_3d(p + "ffn_down_exps.weight", kFfExp, kEmbd, kExperts);
        add_3d(p + "ffn_up_exps.weight", kEmbd, kFfExp, kExperts);
        add_2d(p + "ffn_gate_shexp.weight", kEmbd, kFfExp * kShared);
        add_2d(p + "ffn_down_shexp.weight", kFfExp * kShared, kEmbd);
        add_2d(p + "ffn_up_shexp.weight", kEmbd, kFfExp * kShared);
    }

    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "gguf_write_to_file failed");
}

std::vector<float> eval_tokens(const std::filesystem::path & path, bool repeat_check) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path.string().c_str(), mparams), llama_model_free);
    require(bool(model), "failed to load synthetic deepseek4 hash-routed model");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 32;
    cparams.n_batch = 8;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> lctx(
        llama_init_from_model(model.get(), cparams), llama_free);
    require(bool(lctx), "failed to create llama_context");

    llama_token tokens[3] = { 2, 5, 9 };
    auto run_once = [&]() {
        llama_memory_clear(llama_get_memory(lctx.get()), true);
        llama_batch batch = llama_batch_get_one(tokens, 3);
        require(llama_decode(lctx.get(), batch) == 0, "llama_decode failed on deepseek4 hash-routed model");
        const float * logits = llama_get_logits_ith(lctx.get(), 2);
        require(logits != nullptr, "null logits");
        std::vector<float> out(logits, logits + kVocab);
        bool any_nonzero = false;
        for (float v : out) {
            require(std::isfinite(v), "non-finite logit from deepseek4 hash-routed model");
            if (std::fabs(v) > 1e-6f) {
                any_nonzero = true;
            }
        }
        require(any_nonzero, "all-zero logits from deepseek4 hash-routed model");
        return out;
    };

    const auto first = run_once();
    if (repeat_check) {
        const auto second = run_once();
        require(first == second, "deepseek4 hash-routed logits were not deterministic");
    }
    return first;
}

} // namespace

int main() {
    ggml_backend_load_all();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() / ("inferssd-dsv4-hash-" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
    int status = 0;
    try {
        const auto path_a = dir / "dsv4-hash-a.gguf";
        const auto path_b = dir / "dsv4-hash-b.gguf";
        write_deepseek4_hash_gguf(path_a, false);
        write_deepseek4_hash_gguf(path_b, true);
        const auto logits_a = eval_tokens(path_a, true);
        const auto logits_b = eval_tokens(path_b, false);
        double max_diff = 0.0;
        for (size_t i = 0; i < logits_a.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(double(logits_a[i]) - double(logits_b[i])));
        }
        require(max_diff > 1e-4, "changing ffn_gate_tid2eid did not alter deepseek4 hash-routed logits");
        std::printf("deepseek4 hash-routed MoE: OK (max_tid2eid_diff=%.4g)\n", max_diff);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-deepseek4-hash-moe: %s\n", e.what());
        status = 1;
    }
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    return status;
}
