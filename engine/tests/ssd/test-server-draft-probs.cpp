// A completion that drafts reports what one that does not reports: as many tokens, whether it stops at its limit or at
// the end of the context, and for each token a verified draft keeps the probabilities of its own row, whether the draft
// token was accepted, rejected or followed the draft.
#include "server-context.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

static constexpr int vocab_size = 3 + 256;
static constexpr int width = 8;
static constexpr llama_token tok_a = 3 + 'A';
static constexpr llama_token tok_b = 3 + 'B';
static constexpr llama_token tok_c = 3 + 'C';
// a draft of two tokens verifies three rows: the last block of a completion of this many tokens ends at its limit
static constexpr int n_predict = 24;

static void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// A bigram model: the attention and the feed-forward block add nothing, so a token's logits depend on that token
// alone. A is followed by B, B by C and C by A, each with two runners-up of its own.
// A slot's context is no longer than the model's training context, which sets it here to fewer tokens than the 256 a
// context is padded to.
static void write_model(const fs::path & path, uint32_t n_ctx_train = 256) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({1u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "could not create the model fixture");
    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", n_ctx_train);
    gguf_set_val_u32(model.get(), "llama.embedding_length", width);
    gguf_set_val_u32(model.get(), "llama.block_count", 1);
    gguf_set_val_u32(model.get(), "llama.feed_forward_length", width);
    gguf_set_val_u32(model.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(model.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
    for (unsigned i = 0; i < 256; ++i) {
        char word[7];
        std::snprintf(word, sizeof(word), "<0x%02X>", i);
        words.emplace_back(word);
    }
    std::vector<const char *> tokens;
    for (const auto & word : words) {
        tokens.push_back(word.c_str());
    }
    std::vector<int32_t> types(vocab_size, 6);
    types[0] = 2;
    types[1] = types[2] = 3;
    const std::vector<float> scores(vocab_size, 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const auto add = [&](const char * name, int rows = 0, float value = 0.0f) {
        auto * tensor = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, rows) :
                               ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
        ggml_set_name(tensor, name);
        auto * values = static_cast<float *>(tensor->data);
        std::fill(values, values + ggml_nelements(tensor), value);
        gguf_add_tensor(model.get(), tensor);
        return values;
    };
    // A, B and C each have a component of their own; every other token shares the last one
    auto * embeddings = add("token_embd.weight", vocab_size);
    for (int i = 0; i < vocab_size; ++i) {
        embeddings[i * width + (i == tok_a ? 0 : i == tok_b ? 1 : i == tok_c ? 2 : width - 1)] = 1.0f;
    }
    add("output_norm.weight", 0, 1.0f);
    auto * output = add("output.weight", vocab_size);
    const auto next = [&](int component, llama_token first, llama_token second, llama_token third, float a, float b,
            float c) {
        output[first * width + component] = a;
        output[second * width + component] = b;
        output[third * width + component] = c;
    };
    next(0, tok_b, tok_c, tok_a, 3.0f, 1.5f, 0.5f);
    next(1, tok_c, tok_a, tok_b, 3.0f, 1.2f, 0.3f);
    next(2, tok_a, tok_b, tok_c, 3.0f, 1.0f, 0.7f);
    add("blk.0.attn_norm.weight", 0, 1.0f);
    add("blk.0.attn_q.weight", width);
    add("blk.0.attn_k.weight", width);
    add("blk.0.attn_v.weight", width);
    add("blk.0.attn_output.weight", width);
    add("blk.0.ffn_norm.weight", 0, 1.0f);
    add("blk.0.ffn_gate.weight", width);
    add("blk.0.ffn_down.weight", width);
    add("blk.0.ffn_up.weight", width);
    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "could not write the model fixture");
}

// Minimal 2-layer + 1-MTP-block hy_v4_flash fixture using plain GGUF names (safe on shared builds)
// so server tests can exercise resident embedded MTP under FULL checkpoint mode (n_ubatch=1).
static void write_hy_v4_flash_mtp_model(const fs::path & path) {
    constexpr uint32_t n_ctx        = 256;
    constexpr uint32_t n_embd       = 32;
    constexpr uint32_t n_layer      = 2;
    constexpr uint32_t n_nextn      = 1;
    constexpr uint32_t n_block      = n_layer + n_nextn;
    constexpr uint32_t n_ff         = 32;
    constexpr uint32_t n_ff_exp     = 16;
    constexpr uint32_t n_expert     = 2;
    constexpr uint32_t n_exp_used   = 1;
    constexpr uint32_t n_exp_shared = 1;
    constexpr uint32_t n_latent     = 16;
    constexpr uint32_t n_head       = 1;
    constexpr uint32_t n_lora_q     = 32;
    constexpr uint32_t n_lora_kv    = 512;
    constexpr uint32_t n_k_mla      = 192;
    constexpr uint32_t n_v_mla      = 128;
    constexpr uint32_t n_rot        = 64;
    constexpr uint32_t n_k_nope     = n_k_mla - n_rot;
    constexpr uint32_t hc           = 2;
    constexpr uint32_t n_idx        = 96;
    constexpr uint32_t n_idx_head   = 1;
    constexpr uint32_t kpool        = 4;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({24u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "could not create hy_v4_flash MTP model fixture");

    gguf_set_val_str(model.get(), "general.architecture", "hy_v4_flash");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "hy_v4_flash.vocab_size", vocab_size);
    gguf_set_val_u32(model.get(), "hy_v4_flash.context_length", n_ctx);
    gguf_set_val_u32(model.get(), "hy_v4_flash.embedding_length", n_embd);
    gguf_set_val_u32(model.get(), "hy_v4_flash.block_count", n_block);
    gguf_set_val_u32(model.get(), "hy_v4_flash.nextn_predict_layers", n_nextn);
    gguf_set_val_u32(model.get(), "hy_v4_flash.leading_dense_block_count", 1);
    gguf_set_val_u32(model.get(), "hy_v4_flash.feed_forward_length", n_ff);
    gguf_set_val_u32(model.get(), "hy_v4_flash.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(model.get(), "hy_v4_flash.expert_count", n_expert);
    gguf_set_val_u32(model.get(), "hy_v4_flash.expert_used_count", n_exp_used);
    gguf_set_val_u32(model.get(), "hy_v4_flash.expert_shared_count", n_exp_shared);
    gguf_set_val_u32(model.get(), "hy_v4_flash.expert_latent_length", n_latent);
    gguf_set_val_f32(model.get(), "hy_v4_flash.expert_weights_scale", 1.0f);
    gguf_set_val_bool(model.get(), "hy_v4_flash.expert_weights_norm", true);
    gguf_set_val_u32(model.get(), "hy_v4_flash.expert_gating_func", 2);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.head_count", n_head);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.head_count_kv", 1);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.key_length", n_lora_kv + n_rot);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.value_length", n_lora_kv);
    gguf_set_val_u32(model.get(), "hy_v4_flash.rope.dimension_count", n_rot);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.key_length_mla", n_k_mla);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.value_length_mla", n_v_mla);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.q_lora_rank", n_lora_q);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.kv_lora_rank", n_lora_kv);
    gguf_set_val_f32(model.get(), "hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(model.get(), "hy_v4_flash.hyper_connection.count", hc);
    gguf_set_val_f32(model.get(), "hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    gguf_set_val_f32(model.get(), "hy_v4_flash.hyper_connection.magnitude", 2.0f);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.sliding_window", 64);
    gguf_set_val_f32(model.get(), "hy_v4_flash.rope.freq_base_swa", 10000.0f);
    const uint32_t swa_pat[n_block]   = { 0, 1, 0 };
    const uint32_t idx_types[n_block] = { 1, 0, 1 };
    gguf_set_arr_data(model.get(), "hy_v4_flash.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_pat, n_block);
    gguf_set_arr_data(model.get(), "hy_v4_flash.attention.indexer.types", GGUF_TYPE_UINT32, idx_types, n_block);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.indexer.top_k", 8);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.indexer.head_count", n_idx_head);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.indexer.key_length", n_idx);
    gguf_set_val_u32(model.get(), "hy_v4_flash.attention.indexer.kpool", kpool);
    gguf_set_val_bool(model.get(), "hy_v4_flash.attention.indexer.kpool_select_tail", true);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
    for (unsigned i = 0; i < 256; ++i) {
        char word[7];
        std::snprintf(word, sizeof(word), "<0x%02X>", i);
        words.emplace_back(word);
    }
    std::vector<const char *> tok_ptrs;
    for (const auto & word : words) {
        tok_ptrs.push_back(word.c_str());
    }
    std::vector<int32_t> types(vocab_size, 6);
    types[0] = 2;
    types[1] = types[2] = 3;
    const std::vector<float> scores(vocab_size, 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const auto add_t = [&](const std::string & name, ggml_tensor * t, float val) {
        ggml_set_name(t, name.c_str());
        auto * data = static_cast<float *>(t->data);
        std::fill(data, data + ggml_nelements(t), val);
        gguf_add_tensor(model.get(), t);
        return data;
    };
    const auto add1 = [&](const std::string & name, int64_t n0, float val = 0.0f) {
        return add_t(name, ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n0), val);
    };
    const auto add2 = [&](const std::string & name, int64_t n0, int64_t n1, float val = 0.0f) {
        return add_t(name, ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n0, n1), val);
    };
    const auto add3 = [&](const std::string & name, int64_t n0, int64_t n1, int64_t n2, float val = 0.0f) {
        return add_t(name, ggml_new_tensor_3d(weights.get(), GGML_TYPE_F32, n0, n1, n2), val);
    };

    float * embd = add2("token_embd.weight", n_embd, vocab_size, 0.02f);
    for (int i = 0; i < vocab_size; ++i) {
        embd[i * n_embd + (i % n_embd)] = 0.35f;
    }
    add1("output_norm.weight", n_embd, 1.0f);
    float * out_w = add2("output.weight", n_embd, vocab_size, 0.0f);
    // Cycle A -> B -> C -> A deterministically with distinct margin over EOS.
    out_w[tok_b * n_embd + (tok_a % n_embd)] = 4.0f;
    out_w[tok_c * n_embd + (tok_b % n_embd)] = 4.0f;
    out_w[tok_a * n_embd + (tok_c % n_embd)] = 4.0f;
    add2("output_hc_fn.weight", hc * n_embd, hc, 0.01f);
    add1("output_hc_base.weight", hc, 0.5f);
    add1("output_hc_scale.weight", 1, 0.1f);

    for (uint32_t i = 0; i < n_block; ++i) {
        const auto block = "blk." + std::to_string(i) + ".";
        const bool is_nextn = i >= n_layer;
        add1(block + "attn_norm.weight", n_embd, 1.0f);
        add1(block + "attn_sinks.weight", n_head, 0.0f);
        add2(block + "attn_q_a.weight", n_embd, n_lora_q, 0.01f);
        add1(block + "attn_q_a_norm.weight", n_lora_q, 1.0f);
        add2(block + "attn_q_b.weight", n_lora_q, n_head * n_k_mla, 0.01f);
        add2(block + "attn_kv_a_mqa.weight", n_embd, n_lora_kv + n_rot, 0.01f);
        add1(block + "attn_kv_a_norm.weight", n_lora_kv, 1.0f);
        add3(block + "attn_k_b.weight", n_k_nope, n_lora_kv, n_head, 0.01f);
        add3(block + "attn_v_b.weight", n_lora_kv, n_v_mla, n_head, 0.01f);
        add2(block + "attn_output.weight", n_head * n_v_mla, n_embd, 0.01f);
        add2(block + "attn_gate.weight", n_embd, n_head * n_v_mla, 0.01f);
        add1(block + "post_attention_norm.weight", n_embd, 1.0f);

        if (!is_nextn) {
            add2(block + "hc_attn_fn.weight", hc * n_embd, 2 * hc, 0.01f);
            add1(block + "hc_attn_base.weight", 2 * hc, 0.25f);
            add1(block + "hc_attn_scale.weight", 2, 0.1f);
            add2(block + "hc_ffn_fn.weight", hc * n_embd, 2 * hc, 0.01f);
            add1(block + "hc_ffn_base.weight", 2 * hc, 0.25f);
            add1(block + "hc_ffn_scale.weight", 2, 0.1f);
        } else {
            add1(block + "nextn.enorm.weight", n_embd, 1.0f);
            add1(block + "nextn.hnorm.weight", n_embd, 1.0f);
            add2(block + "nextn.eh_proj.weight", 2 * n_embd, n_embd, 0.02f);
            add1(block + "nextn.shared_head_norm.weight", n_embd, 1.0f);
        }

        add1(block + "ffn_norm.weight", n_embd, 1.0f);
        add1(block + "post_ffw_norm.weight", n_embd, 1.0f);

        if (idx_types[i]) {
            add2(block + "indexer.attn_k.weight", n_embd, n_idx, 0.01f);
            add1(block + "indexer.k_norm.weight", n_idx, 1.0f);
            add2(block + "indexer_compressor_value.weight", n_idx, n_idx, 0.01f);
            add2(block + "indexer_compressor_gate.weight", n_idx, n_idx, 0.01f);
            add2(block + "indexer_compressor_ape.weight", n_idx, kpool, 0.01f);
            add1(block + "indexer_compressor_norm.weight", n_idx, 1.0f);
            add2(block + "indexer.attn_q_b.weight", n_lora_q, n_idx * n_idx_head, 0.01f);
            add2(block + "indexer.proj.weight", n_embd, n_idx_head, 0.01f);
        }

        if (!is_nextn && i == 0) {
            add2(block + "ffn_gate.weight", n_embd, n_ff, 0.01f);
            add2(block + "ffn_down.weight", n_ff, n_embd, 0.01f);
            add2(block + "ffn_up.weight", n_embd, n_ff, 0.01f);
        } else {
            add2(block + "ffn_gate_inp.weight", n_embd, n_expert, 0.01f);
            add2(block + "ffn_routed_down.weight", n_embd, n_latent, 0.01f);
            add2(block + "ffn_routed_up.weight", n_latent, n_embd, 0.01f);
            add3(block + "ffn_gate_exps.weight", n_latent, n_ff_exp, n_expert, 0.01f);
            add3(block + "ffn_up_exps.weight", n_latent, n_ff_exp, n_expert, 0.01f);
            add3(block + "ffn_down_exps.weight", n_ff_exp, n_latent, n_expert, 0.01f);
            add2(block + "ffn_gate_shexp.weight", n_embd, n_ff_exp * n_exp_shared, 0.01f);
            add2(block + "ffn_down_shexp.weight", n_ff_exp * n_exp_shared, n_embd, 0.01f);
            add2(block + "ffn_up_shexp.weight", n_embd, n_ff_exp * n_exp_shared, 0.01f);
        }
    }
    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "could not write hy_v4_flash MTP fixture");
}

struct server_run {
    server_context server;
    std::thread worker;

    explicit server_run(common_params params) {
        require(server.load_model(params), "could not load the model fixture");
        worker = std::thread([this] { server.start_loop(); });
    }

    ~server_run() {
        if (worker.joinable()) {
            server.terminate();
            worker.join();
        }
    }
};

struct generated {
    llama_tokens tokens;
    std::vector<completion_token_output> probs;
    int drafted = 0;
    int accepted = 0;
    bool truncated = false;
    stop_type stop = STOP_TYPE_NONE;
    json max_output_tokens;
};

// A greedy completion of C A B A A C A. Its tokens run B C A B ...; the first draft follows the prompt, where A B is
// followed by A A, and is rejected; the later ones follow the tokens the model wrote, and are accepted.
static generated complete(const common_params & params, bool post_sampling, int limit = n_predict) {
    server_run run(params);
    auto reader = run.server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.tokens = server_tokens({ tok_c, tok_a, tok_b, tok_a, tok_a, tok_c, tok_a }, false);
    task.params.n_predict = limit;
    task.params.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
    task.params.stream = false;
    task.params.return_tokens = true;
    task.params.sampling.temp = 0;
    task.params.sampling.n_probs = 3;
    task.params.post_sampling_probs = post_sampling;
    reader.post_task(std::move(task));
    const auto deadline = std::chrono::steady_clock::now() + 30s;
    const auto result = reader.next([&] { return std::chrono::steady_clock::now() >= deadline; });
    require(result && !result->is_error(), "the completion failed");
    const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(result.get());
    require(done != nullptr, "the completion did not finish");
    return { done->tokens, done->probs_output, done->timings.draft_n, done->timings.draft_n_accepted, done->truncated,
             done->stop, result->to_json().at("max_output_tokens") };
}

// A completion without a limit runs until the context is full. With drafts, it must stop at the same token: a draft
// is shortened to fit the context, and when its block fills the context, the block's tokens before the last still
// fit. Each of three context sizes in a row puts the end of the context at another place in the drafts' blocks.
static void compare_context_end(common_params params, const fs::path & work) {
    for (uint32_t n_ctx = 61; n_ctx <= 63; ++n_ctx) {
        const fs::path model = work / ("model-" + std::to_string(n_ctx) + ".gguf");
        write_model(model, n_ctx);
        params.model.path = model.string();
        common_params plain = params;
        plain.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
        const auto base = complete(plain, false, -1);
        const auto drafts = complete(params, false, -1);

        const std::string at = "context of " + std::to_string(n_ctx) + " tokens: ";
        require(base.truncated && drafts.truncated && base.stop == STOP_TYPE_LIMIT_CONTEXT &&
                    drafts.stop == STOP_TYPE_LIMIT_CONTEXT,
                at + "the completions must stop at the end of the context");
        require(drafts.accepted > 0, at + "the fixture must accept draft tokens");
        require(drafts.tokens.size() == base.tokens.size(),
                at + "the completion with drafts stopped at " + std::to_string(drafts.tokens.size()) +
                " tokens, the one without at " + std::to_string(base.tokens.size()));
        require(drafts.tokens == base.tokens, at + "drafts changed the greedy tokens");
    }
}

static void compare(const common_params & params, bool post_sampling) {
    const char * mode = post_sampling ? "post-sampling" : "pre-sampling";
    common_params plain = params;
    plain.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    // The same limit inherited from the server (-1 on the task) and set explicitly on the task.
    plain.n_predict = n_predict;
    const auto base = complete(plain, post_sampling, -1);
    const auto drafts = complete(params, post_sampling);

    require(drafts.drafted > drafts.accepted && drafts.accepted > 0,
            std::string(mode) + ": the fixture must both reject and accept draft tokens");
    require(base.tokens.size() == size_t(n_predict), std::string(mode) + ": the completion without drafts stopped early");
    require(drafts.tokens.size() == base.tokens.size(), std::string(mode) + ": the completion with drafts stopped early");
    require(base.stop == STOP_TYPE_LIMIT_TOKEN && drafts.stop == STOP_TYPE_LIMIT_TOKEN,
            std::string(mode) + ": the completions must stop at their limit");
    require(base.max_output_tokens == n_predict && drafts.max_output_tokens == n_predict,
            std::string(mode) + ": Responses must report the limit the slot enforced");
    require(drafts.tokens == base.tokens, std::string(mode) + ": drafts changed the greedy tokens");
    require(base.probs.size() == base.tokens.size() && drafts.probs.size() == drafts.tokens.size(),
            std::string(mode) + ": a token is missing from the probabilities");
    for (size_t i = 0; i < base.tokens.size(); ++i) {
        const auto & want = base.probs[i];
        const auto & got = drafts.probs[i];
        const std::string at = std::string(mode) + ", token " + std::to_string(i) + ": ";
        require(!want.probs.empty(), at + "the fixture must report probabilities without drafts");
        require(got.tok == want.tok, at + "another token");
        require(got.probs.size() == want.probs.size(), at + "a drafted token has other or no probabilities");
        require(std::fabs(got.prob - want.prob) <= 1e-5f, at + "another probability of the token");
        for (size_t k = 0; k < want.probs.size(); ++k) {
            require(got.probs[k].tok == want.probs[k].tok && std::fabs(got.probs[k].prob - want.probs[k].prob) <= 1e-5f,
                    at + "another probability of a candidate");
        }
    }
}

// F6: Complete verification blocks must be budgeted against remaining logical batch capacity (n_batch)
// across single and concurrent slots, including FULL checkpoint mode (n_ubatch=1 -> n_rs_seq=0).
static void test_batch_budget_full_and_concurrent(const fs::path & work, const fs::path & llama_model) {
    const fs::path mtp_model = work / "hy_v4_flash_mtp.gguf";
    write_hy_v4_flash_mtp_model(mtp_model);

    const llama_tokens prompt0 = { tok_c, tok_a, tok_b, tok_a };
    const llama_tokens prompt1 = { tok_b, tok_c, tok_a, tok_b };

    auto run_concurrent = [&](const common_params & params,
                              const std::vector<llama_tokens> & prompts,
                              int n_min, int n_max, int limit,
                              bool check_zero_rs = false) {
        server_run run(params);
        if (check_zero_rs) {
            require(llama_n_rs_seq(run.server.get_llama_context()) == 0,
                    "n_ubatch=1 must clamp llama_n_rs_seq to 0 (FULL checkpoint mode)");
        }
        std::vector<server_response_reader> readers;
        readers.reserve(prompts.size());
        for (size_t i = 0; i < prompts.size(); ++i) {
            readers.push_back(run.server.get_response_reader());
            server_task task(SERVER_TASK_TYPE_COMPLETION);
            task.id = readers.back().get_new_id();
            task.tokens = server_tokens(prompts[i], false);
            task.params.n_predict = limit;
            task.params.stream = false;
            task.params.return_tokens = true;
            task.params.sampling.temp = 0;
            task.params.speculative = params.speculative;
            task.params.speculative.draft.n_min = n_min;
            task.params.speculative.draft.n_max = n_max;
            task.params.speculative.draft.p_min = 0.0f;
            readers.back().post_task(std::move(task));
        }

        std::vector<generated> out(prompts.size());
        const auto deadline = std::chrono::steady_clock::now() + 30s;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const auto result = readers[i].next([&] { return std::chrono::steady_clock::now() >= deadline; });
            require(result && !result->is_error(), "batch-budgeted completion failed");
            const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(result.get());
            require(done != nullptr, "batch-budgeted completion did not finish");
            out[i] = { done->tokens, done->probs_output, done->timings.draft_n, done->timings.draft_n_accepted,
                       done->truncated, done->stop, json() };
        }
        return out;
    };

    // Non-speculative greedy baselines for hy_v4_flash_mtp.
    common_params mtp_base;
    mtp_base.model.path = mtp_model.string();
    mtp_base.n_ctx = 256;
    mtp_base.n_batch = 4;
    mtp_base.n_ubatch = 1;
    mtp_base.n_parallel = 1;
    mtp_base.n_gpu_layers = 0;
    mtp_base.devices = { nullptr };
    mtp_base.cpuparams.n_threads = mtp_base.cpuparams_batch.n_threads = 1;
    mtp_base.n_ctx_checkpoints = 0;
    mtp_base.warmup = false;
    mtp_base.fit_params = false;
    mtp_base.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;

    const auto ref0 = run_concurrent(mtp_base, { prompt0 }, 0, 0, 12)[0];
    const auto ref1 = run_concurrent(mtp_base, { prompt1 }, 0, 0, 12)[0];
    require(ref0.tokens.size() == 12 && ref1.tokens.size() == 12, "baseline hy_v4_flash completions stopped early");

    // 1. Single request in FULL checkpoint mode (-np 1 -b 4 -ub 1 --spec-draft-n-max 1) with per-request
    //    n_min = n_max = 4 (needs 5 rows > n_batch = 4): must skip drafting cleanly instead of overfilling batch.
    common_params mtp_single = mtp_base;
    mtp_single.speculative.type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    mtp_single.speculative.draft.n_max = 1;
    mtp_single.speculative.draft.p_min = 0.0f;
    {
        const auto got = run_concurrent(mtp_single, { prompt0 }, /*n_min=*/4, /*n_max=*/4, 12, /*check_zero_rs=*/true)[0];
        require(got.drafted == 0 && got.tokens == ref0.tokens,
                "single FULL-mode request exceeding n_batch must skip drafting and match greedy baseline");
    }
    // Same server with n_min = n_max = 2 (needs 3 rows <= n_batch = 4): must draft, match greedy baseline,
    // and track every sequential checkpoint replay llama_decode() inside recompute_speculative_prefix()
    // with loop_phase=decode and accurate decode_calls.
    {
        struct replay_diag_probe {
            server_context * ctx = nullptr;
            bool saw_non_decode_phase = false;
            bool saw_single_row_replay = false;
        } rprobe;
        common_params mtp_tracked = mtp_single;
        mtp_tracked.cb_eval = [](ggml_tensor * t, bool ask, void * user_data) -> bool {
            if (!t || !user_data) {
                return true;
            }
            const bool is_target = std::strcmp(t->name, "attn_norm-0") == 0;
            if (ask) {
                return is_target;
            }
            if (!is_target) {
                return true;
            }
            auto * p = static_cast<replay_diag_probe *>(user_data);
            if (!p->ctx) {
                return true;
            }
            const auto snap = p->ctx->get_loop_diag_snapshot();
            if (snap.phase != 2) {
                p->saw_non_decode_phase = true;
            }
            // SLOT_STATE_GENERATING == 5
            if (snap.active_slot_state == 5 && snap.batch_n_tokens == 1) {
                p->saw_single_row_replay = true;
            }
            return true;
        };
        mtp_tracked.cb_eval_user_data = &rprobe;

        server_run run(mtp_tracked);
        rprobe.ctx = &run.server;
        require(llama_n_rs_seq(run.server.get_llama_context()) == 0,
                "n_ubatch=1 must clamp llama_n_rs_seq to 0 (FULL checkpoint mode)");
        auto reader = run.server.get_response_reader();
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = reader.get_new_id();
        task.tokens = server_tokens(prompt0, false);
        task.params.n_predict = 12;
        task.params.stream = false;
        task.params.return_tokens = true;
        task.params.sampling.temp = 0;
        task.params.speculative = mtp_tracked.speculative;
        task.params.speculative.draft.n_min = 2;
        task.params.speculative.draft.n_max = 2;
        task.params.speculative.draft.p_min = 0.0f;
        reader.post_task(std::move(task));

        const auto deadline = std::chrono::steady_clock::now() + 30s;
        const auto result = reader.next([&] { return std::chrono::steady_clock::now() >= deadline; });
        require(result && !result->is_error(), "FULL-mode tracked speculative completion failed");
        const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(result.get());
        require(done != nullptr && done->timings.draft_n > 0 && done->tokens == ref0.tokens,
                "single FULL-mode request fitting n_batch must draft and match greedy baseline");
        const auto snap = run.server.get_loop_diag_snapshot();
        require(!rprobe.saw_non_decode_phase,
                "FULL-mode speculative replay llama_decode() ran outside SERVER_LOOP_PHASE_DECODE");
        require(rprobe.saw_single_row_replay,
                "expected single-row sequential replay decode inside recompute_speculative_prefix()");
        // The prompt produces the first token. Each later token needs a plain or replay decode,
        // and every speculative verifier block adds a call on top of those.
        require(snap.decode_calls > done->tokens.size(),
                "loop_diag.decode_calls must count sequential recompute_speculative_prefix() decodes");
    }

    // 2. Concurrent two-slot FULL checkpoint mode (-np 2 -b 4 -ub 1) with two proposals each (3 + 3 = 6 > 4):
    //    must budget complete verification blocks across slots without overfilling or starving either slot.
    common_params mtp_conc = mtp_single;
    mtp_conc.n_parallel = 2;
    mtp_conc.kv_unified = true;
    mtp_conc.speculative.draft.n_max = 2;
    {
        const auto got = run_concurrent(mtp_conc, { prompt0, prompt1 }, /*n_min=*/2, /*n_max=*/2, 12, /*check_zero_rs=*/true);
        require(got[0].drafted > 0 && got[1].drafted > 0,
                "both concurrent FULL-mode slots must get turns to draft under n_batch=4");
        require(got[0].tokens == ref0.tokens && got[1].tokens == ref1.tokens,
                "concurrent FULL-mode slots must match non-speculative greedy baselines");
    }

    // 3. Concurrent two-slot ngram (-np 2 -b 4 -ub 4) with two proposals each (3 + 3 = 6 > 4):
    //    exercises mixed accept/reject verification blocks across two concurrent slots on the bigram model.
    {
        common_params ng_base;
        ng_base.model.path = llama_model.string();
        ng_base.n_ctx = 256;
        ng_base.n_batch = 4;
        ng_base.n_ubatch = 4;
        ng_base.n_parallel = 2;
        ng_base.kv_unified = true;
        ng_base.n_gpu_layers = 0;
        ng_base.devices = { nullptr };
        ng_base.cpuparams.n_threads = ng_base.cpuparams_batch.n_threads = 1;
        ng_base.n_ctx_checkpoints = 0;
        ng_base.warmup = false;
        ng_base.fit_params = false;
        ng_base.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;

        const llama_tokens ng_prompt = { tok_c, tok_a, tok_b, tok_a, tok_a, tok_c, tok_a };
        const auto ng_ref = run_concurrent(ng_base, { ng_prompt }, 0, 0, n_predict)[0];

        common_params ng_spec = ng_base;
        ng_spec.speculative.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
        ng_spec.speculative.ngram_simple.size_n = 2;
        ng_spec.speculative.ngram_simple.size_m = 2;
        ng_spec.speculative.draft.n_min = 2;
        ng_spec.speculative.draft.n_max = 2;
        const auto ng_got = run_concurrent(ng_spec, { ng_prompt, ng_prompt }, /*n_min=*/2, /*n_max=*/2, n_predict);
        require(ng_got[0].drafted > 0 && ng_got[0].accepted > 0 &&
                ng_got[1].drafted > 0 && ng_got[1].accepted > 0,
                "both concurrent ngram slots must draft and accept under n_batch=4");
        require(ng_got[0].tokens == ng_ref.tokens && ng_got[1].tokens == ng_ref.tokens,
                "concurrent ngram slots under n_batch=4 must match greedy baseline");
    }
}

int main() {
    const auto work = fs::temp_directory_path() / ("inferssd-draft-probs-" + std::to_string(std::random_device{}()));
    try {
        require(fs::create_directory(work), "could not create the test directory");
        struct cleanup {
            const fs::path & path;
            ~cleanup() { std::error_code error; fs::remove_all(path, error); }
        } remove_fixture{work};
        ggml_backend_load_all();
        llama_backend_init();

        const fs::path model = work / "model.gguf";
        write_model(model);
        common_params params;
        params.model.path = model.string();
        params.n_ctx = 256;
        params.n_batch = params.n_ubatch = 64;
        params.n_parallel = 1;
        params.n_gpu_layers = 0;
        params.devices = { nullptr };
        params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
        params.n_ctx_checkpoints = 0;
        params.warmup = false;
        params.fit_params = false;
        // drafts of two tokens: the two that followed the last two tokens where they last occurred
        params.speculative.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
        params.speculative.ngram_simple.size_n = 2;
        params.speculative.ngram_simple.size_m = 2;

        compare(params, false);
        compare(params, true);
        compare_context_end(params, work);
        test_batch_budget_full_and_concurrent(work, model);
        std::printf("ok\n");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
