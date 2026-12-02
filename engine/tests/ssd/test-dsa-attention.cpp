// SPDX-License-Identifier: MIT
#include "ggml-cpp.h"
#include "llama-cpp.h"
#ifndef DEEPSEEK32_ORACLE
#include "llama-ssd.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int vocab_size = 32;
constexpr int top_k = 2;

void require(bool condition, const char * message) {
    if (!condition) { throw std::runtime_error(message); }
}

void write_model(const std::filesystem::path & file) {
    gguf_context_ptr gguf(gguf_init_empty());
    ggml_context_ptr ggml(ggml_init({4 * 1024 * 1024, nullptr, false}));
    require(gguf && ggml, "fixture allocation failed");
    gguf_set_val_str(gguf.get(), "general.architecture", "deepseek32");
    gguf_set_val_str(gguf.get(), "general.name", "DSA two-history fixture");
    for (const auto & [key, value] : std::initializer_list<std::pair<const char *, uint32_t>>{
            {"context_length", 256}, {"embedding_length", 64}, {"block_count", 2},
            {"feed_forward_length", 64}, {"leading_dense_block_count", 1}, {"expert_count", 4},
            {"expert_used_count", 2}, {"expert_shared_count", 1}, {"expert_gating_func", 2},
            {"attention.head_count", 2}, {"attention.head_count_kv", 1},
            {"attention.key_length", 96}, {"attention.value_length", 64},
            {"attention.key_length_mla", 64}, {"attention.value_length_mla", 32},
            {"attention.q_lora_rank", 32}, {"attention.kv_lora_rank", 64}, {"rope.dimension_count", 32},
            {"attention.indexer.head_count", 2}, {"attention.indexer.key_length", 64},
            {"attention.indexer.top_k", top_k}}) {
        gguf_set_val_u32(gguf.get(), ("deepseek32." + std::string(key)).c_str(), value);
    }
    const std::array<uint32_t, 2> expert_widths{64, 64};
    gguf_set_arr_data(gguf.get(), "deepseek32.expert_feed_forward_length",
        GGUF_TYPE_UINT32, expert_widths.data(), expert_widths.size());
    gguf_set_val_f32(gguf.get(), "deepseek32.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gguf.get(), "deepseek32.expert_weights_scale", 1.33f);
    gguf_set_val_bool(gguf.get(), "deepseek32.expert_weights_norm", true);
    gguf_set_val_str(gguf.get(), "deepseek32.rope.scaling.type", "yarn");
    gguf_set_val_f32(gguf.get(), "deepseek32.rope.scaling.factor", 4.0f);
    gguf_set_val_f32(gguf.get(), "deepseek32.rope.scaling.yarn_log_multiplier", 0.1f);
    gguf_set_val_u32(gguf.get(), "deepseek32.rope.scaling.original_context_length", 64);

    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(gguf.get(), "deepseek32.vocab_size", vocab_size);

    std::mt19937 prng(377u);
    const auto tensor = [&](const std::string & name, std::initializer_list<int64_t> shape,
                            ggml_type type = GGML_TYPE_F32, float offset = 0) {
        auto * t = ggml_new_tensor(ggml.get(), type, int(shape.size()), shape.begin());
        ggml_set_name(t, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            const float value = offset + (static_cast<int32_t>(prng() % 2001) - 1000) * 0.00005f;
            if (type == GGML_TYPE_BF16) {
                static_cast<ggml_bf16_t *>(t->data)[i] = ggml_fp32_to_bf16(value);
            } else {
                static_cast<float *>(t->data)[i] = value;
            }
        }
        gguf_add_tensor(gguf.get(), t);
    };
    tensor("token_embd.weight", {64, vocab_size}, GGML_TYPE_F32, 0.2f);
    tensor("output_norm.weight", {64}, GGML_TYPE_F32, 1);
    tensor("output.weight", {64, vocab_size});
    for (int il = 0; il < 2; ++il) {
        const auto prefix = "blk." + std::to_string(il) + ".";
        for (const auto * name : {"attn_norm", "attn_kv_a_norm", "ffn_norm", "indexer.k_norm"}) {
            tensor(prefix + name + ".weight", {64}, GGML_TYPE_F32, 1);
        }
        tensor(prefix + "attn_q_a_norm.weight", {32}, GGML_TYPE_F32, 1);
        tensor(prefix + "attn_q_a.weight", {64, 32}, GGML_TYPE_F32, 0.03f);
        tensor(prefix + "attn_q_b.weight", {32, 128});
        tensor(prefix + "attn_kv_a_mqa.weight", {64, 96});
        tensor(prefix + "attn_k_b.weight", {32, 64, 2});
        tensor(prefix + "attn_v_b.weight", {64, 32, 2});
        tensor(prefix + "attn_output.weight", {64, 64});
        tensor(prefix + "indexer.k_norm.bias", {64}, GGML_TYPE_F32, 0.5f);
        tensor(prefix + "indexer.proj.weight", {64, 2}, GGML_TYPE_F32, 0.06f);
        tensor(prefix + "indexer.attn_k.weight", {64, 64});
        tensor(prefix + "indexer.attn_q_b.weight", {32, 128}, GGML_TYPE_F32, 0.08f);
        if (il == 1) {
            tensor(prefix + "ffn_gate_inp.weight", {64, 4});
            tensor(prefix + "exp_probs_b.bias", {4});
        }
        for (const auto * name : {"gate", "up", "down"}) {
            if (il == 0) {
                tensor(prefix + "ffn_" + name + ".weight", {64, 64});
            } else {
                tensor(prefix + "ffn_" + name + "_exps.weight", {64, 64, 4}, GGML_TYPE_BF16);
                tensor(prefix + "ffn_" + name + "_shexp.weight", {64, 64});
            }
        }
    }
    require(gguf_write_to_file(gguf.get(), file.string().c_str(), false), "could not write model fixture");
}

struct evaluation {
    int indexer_rows = 0;
    std::vector<int> visible;

    static bool eval(ggml_tensor * tensor, bool ask, void * user) {
        const std::string name = ggml_get_name(tensor);
        const bool indexer = name == "top_k-0";
        const bool mask = name == "dsa_attn_mask-0";
        if (ask) { return indexer || mask; }
        auto & ev = *static_cast<evaluation *>(user);
        if (indexer) {
            require(tensor->ne[0] == top_k, "DSA selected the wrong number of keys");
            ev.indexer_rows += ggml_nrows(tensor);
        } else if (mask) {
            const auto rows = ggml_nrows(tensor);
            require(tensor->type == GGML_TYPE_F32, "test expects non-flash F32 attention mask");
            std::vector<float> data(ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
            for (int64_t row = 0; row < rows; ++row) {
                const auto * first = data.data() + row * tensor->ne[0];
                ev.visible.push_back(int(std::count(first, first + tensor->ne[0], 0.0f)));
            }
        }
        return true;
    }
};

struct input {
    llama_token token;
    llama_pos pos;
    llama_seq_id seq;
};

std::vector<float> run(const std::filesystem::path & file, bool unified, bool single, bool ssd = false) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 16;
    cp.n_seq_max = single ? 1 : 2;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.kv_unified = unified;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    evaluation ev;
    cp.cb_eval = evaluation::eval;
    cp.cb_eval_user_data = &ev;
#ifndef DEEPSEEK32_ORACLE
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(nullptr, llama_ssd_options_free);
    const auto telemetry = file.parent_path() / "ssd.jsonl";
    if (ssd) {
        const std::string source = "[\"" + file.generic_string() + "\"]";
        const llama_ssd_override overrides[] = {
            {"expert.source", source.c_str()}, {"vram.budget", "0"}, {"prefetch.depth", "0"},
            {"prefill.lookahead", "0"},
        };
        char error[256]{};
        options.reset(llama_ssd_options_create(nullptr, overrides, std::size(overrides),
            telemetry.string().c_str(), error, sizeof(error)));
        require(options && llama_ssd_options_has_experts(options.get()), error);
        cp.ssd_options = options.get();
        mp.defer_experts = true;
    }
#endif
    llama_model_ptr model(llama_model_load_from_file(file.string().c_str(), mp));
    require(model != nullptr, "DeepSeek32 GGUF failed to load");
    llama_context_ptr context(llama_init_from_model(model.get(), cp));
    require(context != nullptr, "no DeepSeek32 context");
    std::vector<float> logits;
    const auto decode = [&](std::initializer_list<input> tokens, std::vector<int> expected) {
        const auto first_row = ev.indexer_rows;
        ev.visible.clear();
        llama_batch batch = llama_batch_init(int(tokens.size()), 0, 1);
        for (const auto [tok, pos, seq] : tokens) {
            const int i = batch.n_tokens++;
            batch.token[i] = tok;
            batch.pos[i] = pos;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq;
            batch.logits[i] = true;
        }
        const int rc = llama_decode(context.get(), batch);
        llama_batch_free(batch);
        require(rc == 0, "DSA decode failed");
        require(ev.indexer_rows - first_row == int(tokens.size()), "the indexer did not run per query");
#ifndef DEEPSEEK32_ORACLE
        require(ev.visible == expected, "DSA mask leaked or dropped a causal/history entry");
#endif
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto * row = llama_get_logits_ith(context.get(), int(i));
            require(row && std::all_of(row, row + vocab_size, [](float v) { return std::isfinite(v); }),
                "invalid DeepSeek32 logits");
            logits.insert(logits.end(), row, row + vocab_size);
        }
    };
    const auto mem = llama_get_memory(context.get());
    if (single) {
#ifndef DEEPSEEK32_ORACLE
        require(llama_ssd_prefill_phase(context.get(), true, 4, 4), "SSD prefill admission failed");
#endif
        decode({{1, 0, 0}, {2, 1, 0}, {3, 2, 0}, {4, 3, 0}}, {1, 2, 2, 2});
#ifndef DEEPSEEK32_ORACLE
        require(llama_ssd_prefill_phase(context.get(), false, 4, 4), "SSD decode admission failed");
#endif
        decode({{16, 4, 0}}, {2});
    } else {
        decode({{1, 0, 0}, {2, 1, 0}, {3, 2, 0}, {4, 3, 0}, {7, 0, 1}, {8, 1, 1}, {9, 2, 1}, {10, 3, 1}},
               {1, 2, 2, 2, 1, 2, 2, 2});
        decode({{16, 4, 0}, {15, 4, 1}}, {2, 2});
    }
    require(llama_memory_seq_rm(mem, 0, 2, -1) && llama_memory_seq_pos_max(mem, 0) == 1,
        "DSA history rollback failed");
    if (single) {
        decode({{23, 2, 0}}, {2});
    } else {
        require(llama_memory_seq_pos_max(mem, 1) == 4, "DSA rollback touched a second history");
        decode({{23, 2, 0}, {24, 5, 1}}, {2, 2});
    }
#ifndef DEEPSEEK32_ORACLE
    if (ssd) {
        require(llama_ssd_sink_time_us(context.get()) > 0, "direct SSD routed experts were not used");
        context.reset();
        std::ifstream receipt(telemetry);
        std::string line;
        int64_t prefill_read_bytes = 0;
        while (std::getline(receipt, line)) {
            constexpr const char bytes_key[] = "\"read_bytes\":";
            const auto bytes = line.find(bytes_key);
            if (line.find("ssd.prefill.layer") != std::string::npos && bytes != std::string::npos) {
                prefill_read_bytes += std::strtoll(line.c_str() + bytes + sizeof(bytes_key) - 1, nullptr, 10);
            }
        }
        require(prefill_read_bytes > 0, "grouped prefill did not read expert data from SSD");
    }
#endif
    return logits;
}

void equivalent(const std::vector<float> & reference, const std::vector<float> & actual, float limit) {
    require(reference.size() == actual.size(), "logit receipt length differs");
    float max_diff = 0;
    size_t max_index = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const float diff = std::abs(reference[i] - actual[i]);
        if (diff > max_diff) {
            max_diff = diff;
            max_index = i;
        }
    }
    if (max_diff > limit) {
        std::fprintf(stderr, "maximum logit difference %.9g at query %zu/%zu (%.9g vs %.9g)\n",
            max_diff, max_index / vocab_size, max_index % vocab_size, reference[max_index], actual[max_index]);
        throw std::runtime_error("DSA history or SSD logits differ");
    }
}
} // namespace

int main(int argc, char ** argv) {
    const auto dir = std::filesystem::temp_directory_path() / ("inferssd-dsa-model-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(dir);
    try {
        ggml_backend_load_all();
        const auto path = dir / "deepseek32.gguf";
        write_model(path);
        const auto reference = run(path, true, false);
        equivalent(reference, run(path, false, false), 1e-5f);
#ifndef DEEPSEEK32_ORACLE
        // Fixed llama.cpp b12900 CPU samples exercise the two streams and the
        // re-decoded tail. Validate the independent attention implementation.
        constexpr std::pair<size_t, float> upstream[] = {
            {0, 0.0299727917f}, {62, 0.114330649f}, {103, 0.075379476f}, {186, 0.057974197f},
            {268, -0.27189213f}, {303, 0.0245952159f}, {351, -0.0180444568f}, {372, 0.444373846f},
        };
        for (const auto & [index, value] : upstream) {
            require(std::abs(reference[index] - value) < 3e-4f, "DSA logits differ from the upstream reference");
        }
        const auto single = run(path, true, true);
        equivalent(single, run(path, true, true, true), 3e-4f);
#endif
        if (argc > 1 && std::string(argv[1]) == "--dump") {
            for (const auto value : reference) { std::printf("%.9g\n", value); }
        }
        std::filesystem::remove_all(dir);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "DeepSeek32 DSA fixture: %s\n", error.what());
        std::filesystem::remove_all(dir);
        return 1;
    }
}
