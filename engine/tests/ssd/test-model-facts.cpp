// llama_ssd_model_facts: a model's facts as the engine would load it, from its headers alone.
// usage: test-ssd-model-facts FIXTURE   (FIXTURE: the split toy model's facts, which the framework's tests read too;
//        INFERSSD_UPDATE_FIXTURES=1 rewrites it)
#include "llama-ssd.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-ssd/store/expert-layout.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void require(bool condition, const std::string & message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct tensor { const char * name; ggml_type type; int64_t ne[3]; };

// One file of the toy model: KV (with the split's keys when SPLIT counts more than one file) and TENSORS.
static std::string write(const std::filesystem::path & path, const std::vector<tensor> & tensors, bool head,
        uint16_t split, uint16_t splits, int32_t total) {
    ggml_init_params params = { 1u << 20, nullptr, false };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    if (head) {
        gguf_set_val_str(gguf.get(), "general.architecture", "qwen3moe");
        gguf_set_val_str(gguf.get(), "general.name", "toy \"quoted\"");
        gguf_set_val_u32(gguf.get(), "qwen3moe.block_count", 3);
        gguf_set_val_u32(gguf.get(), "qwen3moe.nextn_predict_layers", 1);
        gguf_set_val_u32(gguf.get(), "qwen3moe.context_length", 64);
        gguf_set_val_u32(gguf.get(), "qwen3moe.embedding_length", 64);
        gguf_set_val_u32(gguf.get(), "qwen3moe.feed_forward_length", 32);
        gguf_set_val_u32(gguf.get(), "qwen3moe.expert_feed_forward_length", 32);
        gguf_set_val_u32(gguf.get(), "qwen3moe.attention.head_count", 2);
        gguf_set_val_u32(gguf.get(), "qwen3moe.attention.head_count_kv", 1);
        gguf_set_val_u32(gguf.get(), "qwen3moe.expert_count", 4);
        gguf_set_val_u32(gguf.get(), "qwen3moe.expert_used_count", 2);
        gguf_set_val_f32(gguf.get(), "qwen3moe.attention.layer_norm_rms_epsilon", 0.5f);
        const bool pattern[3] = { true, false, true };
        gguf_set_arr_data(gguf.get(), "qwen3moe.test_pattern", GGUF_TYPE_BOOL, pattern, 3);
        gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "gpt2");
    }
    if (splits > 1) {
        gguf_set_val_u16(gguf.get(), "split.no", split);
        gguf_set_val_u16(gguf.get(), "split.count", splits);
        gguf_set_val_i32(gguf.get(), "split.tensors.count", total);
    }
    for (const auto & in : tensors) {
        ggml_tensor * t = in.ne[2] > 1 ? ggml_new_tensor_3d(ctx.get(), in.type, in.ne[0], in.ne[1], in.ne[2])
                                       : ggml_new_tensor_2d(ctx.get(), in.type, in.ne[0], in.ne[1]);
        ggml_set_name(t, in.name);
        std::memset(t->data, 1, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
    }
    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());
    return path.string();
}

// Where each tensor of FILE starts in it.
static uint64_t offset_in(const std::string & file, const char * name) {
    gguf_init_params params = { true, nullptr };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_from_file(file.c_str(), params), gguf_free);
    require(bool(gguf), "GGUF read failed: " + file);
    const int64_t id = gguf_find_tensor(gguf.get(), name);
    require(id >= 0, std::string("no tensor ") + name);
    return gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id);
}

// The facts of the model PATH with its extra SHARDS (--shard/--ple).
static json facts(const std::string & path, std::string * error = nullptr,
        const std::vector<std::string> & shards = {}, bool mtp = false) {
    std::vector<const char *> paths = { path.c_str() };
    for (const auto & shard : shards) { paths.push_back(shard.c_str()); }
    std::string text;
    char message[1024];
    const auto append = [](const char * data, size_t size, void * user) { static_cast<std::string *>(user)->append(data, size); };
    if (!llama_ssd_model_facts(paths.data(), paths.size(), mtp, append, &text, message, sizeof message)) {
        require(error != nullptr, std::string("model facts failed: ") + message);
        *error = message;
        return nullptr;
    }
    return json::parse(text);
}

// The largest read of ROLE's experts (each read whole 4 KiB units) and the most one expert's three roles read.
static uint64_t read_of(uint64_t offset, uint64_t bytes) { return ssd_expert_read_of(offset, bytes).bytes; }

// MODEL with its files named in FIXTURE's directory, "<dir>", equals FIXTURE: the facts are one format for both sides.
static void contract(json model, const std::string & fixture) {
    for (auto & file : model["files"]) { file = "<dir>/" + std::filesystem::path(file.get<std::string>()).filename().string(); }
    const char * update = std::getenv("INFERSSD_UPDATE_FIXTURES");
    if (update && std::string(update) == "1") {
        std::ofstream(fixture, std::ios::binary) << model.dump(1) << "\n";
        return;
    }
    std::ifstream stream(fixture, std::ios::binary);
    require(bool(stream), "no fixture " + fixture);
    require(json::parse(stream) == model, "the toy model's facts differ from " + fixture + ": " + model.dump());
}

static void split_model(const std::filesystem::path & directory, const std::string & fixture) {
    const std::vector<tensor> first = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.attn_q.weight", GGML_TYPE_F32, { 64, 64, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::vector<tensor> second = {
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q4_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q4_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.nextn.eh_proj.weight", GGML_TYPE_F32, { 128, 64, 1 } },
    };
    const int32_t total = int32_t(first.size() + second.size());
    const std::string a = write(directory / "toy-00001-of-00002.gguf", first, true, 0, 2, total);
    const std::string b = write(directory / "toy-00002-of-00002.gguf", second, false, 1, 2, total);
    const json model = facts(a);

    require(model["version"] == 1 && model["architecture"] == "qwen3moe", "version or architecture");
    require(model["layers"] == 2 && model["draft_layers"] == 0, "the NextN block is part of the model");
    require(model["files"] == json::array({ a, b }), "files: " + model["files"].dump());
    const json & kv = model["metadata"];
    require(kv["general.name"] == "toy \"quoted\"" && kv["qwen3moe.block_count"] == 3 &&
            kv["qwen3moe.attention.layer_norm_rms_epsilon"] == 0.5 &&
            kv["qwen3moe.test_pattern"] == json::array({ true, false, true }), "metadata: " + kv.dump());
    require(!kv.contains("tokenizer.ggml.model") && !kv.contains("split.count"), "metadata outside the model's keys");

    std::vector<std::string> names;
    for (const auto & t : model["tensors"]) { names.push_back(t["name"]); }
    require(names.size() == 8, "tensors: " + std::to_string(names.size()));
    for (const auto & name : names) { require(name.rfind("blk.2.", 0) != 0, "a NextN tensor is listed: " + name); }
    for (const auto & t : model["tensors"]) {
        if (t["name"] == "blk.1.ffn_up_exps.weight") {
            require(t["type"] == "q4_0" && t["shape"] == json::array({ 64, 32, 4 }) && t["file"] == 1 &&
                    t["offset"] == offset_in(b, "blk.1.ffn_up_exps.weight") && t["bytes"] == 4 * 1152,
                "blk.1.ffn_up_exps.weight: " + t.dump());
        }
        if (t["name"] == "token_embd.weight") {
            require(t["shape"] == json::array({ 64, 16 }) && t["file"] == 0 && t["bytes"] == 64 * 16 * 4,
                "token_embd.weight: " + t.dump());
        }
    }

    const json & experts = model["experts"];
    require(experts["count"] == 4 && experts["used"] == 2 && experts["latent"] == 64 && experts["hidden"] == 32,
        "expert geometry: " + experts.dump());
    const json formats = json::parse(R"([
        {"up": {"type": "q8_0", "bytes": 2176}, "gate": {"type": "q8_0", "bytes": 2176}, "down": {"type": "q8_0", "bytes": 2176}},
        {"up": {"type": "q4_0", "bytes": 1152}, "gate": {"type": "q4_0", "bytes": 1152}, "down": {"type": "q8_0", "bytes": 2176}}
    ])");
    require(experts["formats"] == formats, "formats: " + experts["formats"].dump());
    require(experts["layers"] == json::parse("[[0, 0], [1, 1]]"), "layers: " + experts["layers"].dump());

    const struct { const std::string & file; const char * name; uint64_t bytes; } roles[2][3] = {
        { { a, "blk.0.ffn_up_exps.weight", 2176 }, { a, "blk.0.ffn_gate_exps.weight", 2176 },
          { a, "blk.0.ffn_down_exps.weight", 2176 } },
        { { b, "blk.1.ffn_up_exps.weight", 1152 }, { b, "blk.1.ffn_gate_exps.weight", 1152 },
          { b, "blk.1.ffn_down_exps.weight", 2176 } },
    };
    uint64_t largest[3] = {}, most = 0;
    for (const auto & layer : roles) {
        for (uint64_t e = 0; e < 4; ++e) {
            uint64_t read = 0;
            for (int r = 0; r < 3; ++r) {
                const uint64_t bytes = read_of(offset_in(layer[r].file, layer[r].name) + e * layer[r].bytes, layer[r].bytes);
                largest[r] = std::max(largest[r], bytes);
                read += bytes;
            }
            most = std::max(most, read);
        }
    }
    require(experts["read_bytes"] == json({ { "up", largest[0] }, { "gate", largest[1] }, { "down", largest[2] } }),
        "read_bytes: " + experts["read_bytes"].dump());
    require(experts["expert_bytes"] == 3 * 2176 && experts["expert_read_bytes"] == most,
        "largest expert: " + experts.dump());
    contract(model, fixture);
}

// A split model whose last shard holds only the per-layer embedding table, kept elsewhere under another name (as
// ISTA-DASLab's DeepSeek-V4.1 GGUFs keep their Engram table): with the table given as an extra shard the facts list it
// among the files the model loads from and its tensor in it; without it the missing shard is named.
static void ple_table_elsewhere(const std::filesystem::path & directory) {
    const std::vector<tensor> first = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::vector<tensor> second = {
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const int32_t total = int32_t(first.size() + second.size() + 1);
    std::filesystem::create_directories(directory / "model");
    std::filesystem::create_directories(directory / "tables");
    const std::string a = write(directory / "model" / "ple-00001-of-00003.gguf", first, true, 0, 3, total);
    const std::string b = write(directory / "model" / "ple-00002-of-00003.gguf", second, false, 1, 3, total);
    // the table keeps the numbering of the shard it stands for, which an extra shard's numbering does not need
    const std::string table = write(directory / "tables" / "engram-table.gguf",
        { { "per_layer_token_embd.weight", GGML_TYPE_Q8_0, { 64, 96, 1 } } }, false, 2, 3, total);

    const json model = facts(a, nullptr, { table });
    require(model["files"] == json::array({ a, b, table }), "files with the table: " + model["files"].dump());
    bool found = false;
    for (const auto & t : model["tensors"]) {
        if (t["name"] == "per_layer_token_embd.weight") {
            found = t["file"] == 2 && t["offset"] == offset_in(table, "per_layer_token_embd.weight");
        }
    }
    require(found && model["tensors"].size() == size_t(total), "the table's tensor: " + model["tensors"].dump());
    require(model["experts"]["layers"] == json::parse("[[0, 0], [1, 0]]"), "layers: " + model["experts"]["layers"].dump());

    std::string error;
    require(facts(a, &error).is_null() && error.find("ple-00003-of-00003.gguf") != std::string::npos,
        "the missing table shard without the table: " + error);
}

// Valid merged ffn_gate_up_exps.weight layers resolve into matching up/gate half-role entries, while layers combining
// merged and separate roles, odd merged row counts, mismatched shapes, or incomplete separate triples suppress the layout.
static void merged_and_partial_experts(const std::filesystem::path & directory) {
    const std::vector<tensor> all_merged = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::string merged_path = write(directory / "merged.gguf", all_merged, true, 0, 1, int32_t(all_merged.size()));
    const json merged_experts = facts(merged_path)["experts"];
    require(merged_experts.is_object() && merged_experts["count"] == 4 && merged_experts["latent"] == 64 &&
        merged_experts["hidden"] == 32 && merged_experts["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "all-merged gate_up_exps layout: " + merged_experts.dump());
    const json expected_fmt = json::parse(R"([
        {"up": {"type": "q8_0", "bytes": 2176}, "gate": {"type": "q8_0", "bytes": 2176}, "down": {"type": "q8_0", "bytes": 2176}}
    ])");
    require(merged_experts["formats"] == expected_fmt && merged_experts["expert_bytes"] == 3 * 2176,
        "all-merged gate_up_exps format: " + merged_experts.dump());

    const std::vector<tensor> mixed = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::string mixed_path = write(directory / "mixed.gguf", mixed, true, 0, 1, int32_t(mixed.size()));
    const json mixed_experts = facts(mixed_path)["experts"];
    require(mixed_experts.is_object() && mixed_experts["layers"] == json::parse("[[0, 0], [1, 0]]") &&
        mixed_experts["formats"] == expected_fmt,
        "mixed per-layer separate and gate_up_exps layout: " + mixed_experts.dump());

    const std::vector<tensor> odd_merged = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 63, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::string odd_path = write(directory / "odd-merged.gguf", odd_merged, true, 0, 1, int32_t(odd_merged.size()));
    require(facts(odd_path)["experts"].is_null(), "odd merged gate_up_exps reported a grouped layout");

    const std::vector<tensor> both_on_same_layer = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::string both_path = write(directory / "both.gguf", both_on_same_layer, true, 0, 1, int32_t(both_on_same_layer.size()));
    require(facts(both_path)["experts"].is_null(), "layer with separate roles and gate_up_exps reported a grouped layout");

    const std::vector<tensor> partial = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::string partial_path = write(directory / "partial.gguf", partial, true, 0, 1, int32_t(partial.size()));
    require(facts(partial_path)["experts"].is_null(), "incomplete gated routed layer reported a grouped layout");

    const std::vector<tensor> leading_dense = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.attn_q.weight", GGML_TYPE_F32, { 64, 64, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    const std::string dense_lead_path = write(directory / "dense-lead.gguf", leading_dense, true, 0, 1, int32_t(leading_dense.size()));
    require(facts(dense_lead_path)["experts"]["layers"] == json::parse("[[1, 0]]"),
        "leading dense layer alongside separate routed layer");
}

// Ungated nemotron_h_moe routed layers (up and down without gate) report a grouped layout with zero-byte gate role.
static void ungated_nemotron_h_moe(const std::filesystem::path & directory) {
    const std::filesystem::path path = directory / "nemotron-h-moe.gguf";
    ggml_init_params params = { 1u << 20, nullptr, false };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    gguf_set_val_str(gguf.get(), "general.architecture", "nemotron_h_moe");
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.block_count", 2);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.context_length", 64);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.embedding_length", 64);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.feed_forward_length", 32);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.expert_feed_forward_length", 32);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.attention.head_count", 2);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.attention.head_count_kv", 1);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.expert_count", 4);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.expert_used_count", 2);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.ssm.conv_kernel", 4);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.ssm.inner_size", 64);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.ssm.state_size", 16);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.ssm.time_step_rank", 4);
    gguf_set_val_u32(gguf.get(), "nemotron_h_moe.ssm.group_count", 1);
    gguf_set_val_f32(gguf.get(), "nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    const std::vector<tensor> tensors = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.attn_q.weight", GGML_TYPE_F32, { 64, 64, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    };
    for (const auto & in : tensors) {
        ggml_tensor * t = in.ne[2] > 1 ? ggml_new_tensor_3d(ctx.get(), in.type, in.ne[0], in.ne[1], in.ne[2])
                                       : ggml_new_tensor_2d(ctx.get(), in.type, in.ne[0], in.ne[1]);
        ggml_set_name(t, in.name);
        std::memset(t->data, 1, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
    }
    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());
    const json model = facts(path.string());
    require(model["architecture"] == "nemotron_h_moe", "nemotron_h_moe architecture");
    const json & experts = model["experts"];
    require(experts.is_object(), "nemotron_h_moe ungated layout was null");
    require(experts["count"] == 4 && experts["used"] == 2 && experts["latent"] == 64 && experts["hidden"] == 32,
        "nemotron_h_moe expert geometry: " + experts.dump());
    const json expected_formats = json::parse(R"([
        {"up": {"type": "q8_0", "bytes": 2176}, "gate": {"type": "none", "bytes": 0}, "down": {"type": "q8_0", "bytes": 2176}}
    ])");
    require(experts["formats"] == expected_formats, "nemotron_h_moe formats: " + experts["formats"].dump());
    require(experts["layers"] == json::parse("[[1, 0]]"), "nemotron_h_moe layers: " + experts["layers"].dump());
    require(experts["read_bytes"]["gate"] == 0 && experts["expert_bytes"] == 2 * 2176,
        "nemotron_h_moe expert bytes: " + experts.dump());
}

static void deepseek4_hash_layers_suppressed(const std::filesystem::path & directory) {
    auto write_dsv4 = [&](const char * filename, uint32_t hash_layers) {
        const std::filesystem::path path = directory / filename;
        ggml_init_params params = { 1u << 20, nullptr, false };
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
        gguf_set_val_str(gguf.get(), "general.architecture", "deepseek4");
        gguf_set_val_u32(gguf.get(), "deepseek4.block_count", 2);
        gguf_set_val_u32(gguf.get(), "deepseek4.context_length", 64);
        gguf_set_val_u32(gguf.get(), "deepseek4.embedding_length", 64);
        gguf_set_val_u32(gguf.get(), "deepseek4.feed_forward_length", 32);
        gguf_set_val_u32(gguf.get(), "deepseek4.expert_feed_forward_length", 32);
        gguf_set_val_u32(gguf.get(), "deepseek4.expert_count", 4);
        gguf_set_val_u32(gguf.get(), "deepseek4.expert_used_count", 2);
        gguf_set_val_u32(gguf.get(), "deepseek4.expert_shared_count", 1);
        gguf_set_val_f32(gguf.get(), "deepseek4.expert_weights_scale", 1.0f);
        gguf_set_val_bool(gguf.get(), "deepseek4.expert_weights_norm", true);
        gguf_set_val_u32(gguf.get(), "deepseek4.expert_gating_func", 4);
        gguf_set_val_f32(gguf.get(), "deepseek4.swiglu_clamp_exp", 0.0f);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.head_count", 4);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.head_count_kv", 1);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.key_length", 16);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.value_length", 16);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.q_lora_rank", 16);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.sliding_window", 16);
        gguf_set_val_f32(gguf.get(), "deepseek4.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.indexer.head_count", 1);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.indexer.key_length", 16);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.indexer.top_k", 8);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.output_group_count", 4);
        gguf_set_val_u32(gguf.get(), "deepseek4.attention.output_lora_rank", 8);
        const uint32_t ratios[2] = { 0, 0 };
        gguf_set_arr_data(gguf.get(), "deepseek4.attention.compress_ratios", GGUF_TYPE_UINT32, ratios, 2);
        gguf_set_val_f32(gguf.get(), "deepseek4.attention.compress_rope_freq_base", 160000.0f);
        gguf_set_val_u32(gguf.get(), "deepseek4.hyper_connection.count", 4);
        gguf_set_val_u32(gguf.get(), "deepseek4.hyper_connection.sinkhorn_iterations", 2);
        gguf_set_val_f32(gguf.get(), "deepseek4.hyper_connection.epsilon", 1e-6f);
        gguf_set_val_u32(gguf.get(), "deepseek4.hash_layer_count", hash_layers);
        const std::vector<tensor> tensors = {
            { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
            { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
            { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
            { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        };
        for (const auto & in : tensors) {
            ggml_tensor * t = in.ne[2] > 1 ? ggml_new_tensor_3d(ctx.get(), in.type, in.ne[0], in.ne[1], in.ne[2])
                                           : ggml_new_tensor_2d(ctx.get(), in.type, in.ne[0], in.ne[1]);
            ggml_set_name(t, in.name);
            std::memset(t->data, 1, ggml_nbytes(t));
            gguf_add_tensor(gguf.get(), t);
        }
        require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());
        return path.string();
    };
    require(facts(write_dsv4("dsv4-hashed.gguf", 1))["experts"].is_null(),
        "deepseek4 with hash_layer_count > 0 must report null experts");
    require(facts(write_dsv4("dsv4-routed.gguf", 0))["experts"].is_object(),
        "deepseek4 with hash_layer_count == 0 must report routed experts");
}

static void openai_moe_and_batch6_facts(const std::filesystem::path & directory) {
    auto add_tensors = [](ggml_context * ctx, gguf_context * gguf, const std::vector<tensor> & tensors) {
        for (const auto & in : tensors) {
            ggml_tensor * t = in.ne[2] > 1 ? ggml_new_tensor_3d(ctx, in.type, in.ne[0], in.ne[1], in.ne[2])
                                           : ggml_new_tensor_2d(ctx, in.type, in.ne[0], in.ne[1]);
            ggml_set_name(t, in.name);
            std::memset(t->data, 1, ggml_nbytes(t));
            gguf_add_tensor(gguf, t);
        }
    };
    auto write_gpt_oss = [&](const char * filename, const std::vector<tensor> & tensors) {
        const std::filesystem::path path = directory / filename;
        ggml_init_params params = { 2u << 20, nullptr, false };
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
        gguf_set_val_str(gguf.get(), "general.architecture", "gpt-oss");
        gguf_set_val_u32(gguf.get(), "gpt-oss.block_count", 1);
        gguf_set_val_u32(gguf.get(), "gpt-oss.context_length", 64);
        gguf_set_val_u32(gguf.get(), "gpt-oss.embedding_length", 64);
        gguf_set_val_u32(gguf.get(), "gpt-oss.feed_forward_length", 32);
        gguf_set_val_u32(gguf.get(), "gpt-oss.expert_feed_forward_length", 32);
        gguf_set_val_u32(gguf.get(), "gpt-oss.expert_count", 4);
        gguf_set_val_u32(gguf.get(), "gpt-oss.expert_used_count", 2);
        gguf_set_val_u32(gguf.get(), "gpt-oss.attention.head_count", 4);
        gguf_set_val_u32(gguf.get(), "gpt-oss.attention.head_count_kv", 2);
        gguf_set_val_u32(gguf.get(), "gpt-oss.attention.sliding_window", 16);
        gguf_set_val_f32(gguf.get(), "gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
        add_tensors(ctx.get(), gguf.get(), tensors);
        require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());
        return path.string();
    };
    const json gpt_ok = facts(write_gpt_oss("gpt-oss-ok.gguf", {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_up_exps.bias", GGML_TYPE_BF16, { 32, 4, 1 } },
        { "blk.0.ffn_gate_exps.bias", GGML_TYPE_F16, { 32, 4, 1 } },
        { "blk.0.ffn_down_exps.bias", GGML_TYPE_F32, { 64, 4, 1 } },
    }))["experts"];
    require(gpt_ok.is_object() && gpt_ok["count"] == 4 && gpt_ok["used"] == 2 &&
        gpt_ok["latent"] == 64 && gpt_ok["hidden"] == 32,
        "gpt-oss with separate weights and float biases must report routed experts: " + gpt_ok.dump());
    require(facts(write_gpt_oss("gpt-oss-missing-bias.gguf", {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_up_exps.bias", GGML_TYPE_F32, { 32, 4, 1 } },
        { "blk.0.ffn_gate_exps.bias", GGML_TYPE_F32, { 32, 4, 1 } },
    }))["experts"].is_null(), "gpt-oss missing down bias must report null experts");
    require(facts(write_gpt_oss("gpt-oss-q8-bias.gguf", {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_up_exps.bias", GGML_TYPE_Q8_0, { 32, 4, 1 } },
        { "blk.0.ffn_gate_exps.bias", GGML_TYPE_F32, { 32, 4, 1 } },
        { "blk.0.ffn_down_exps.bias", GGML_TYPE_F32, { 64, 4, 1 } },
    }))["experts"].is_null(), "gpt-oss with quantized bias must report null experts");
    require(facts(write_gpt_oss("gpt-oss-merged.gguf", {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"].is_null(), "gpt-oss with merged gate_up weights must report null experts");
    require(!facts(write_gpt_oss("gpt-oss-scaled.gguf", {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_up_exps.bias", GGML_TYPE_F32, { 32, 4, 1 } },
        { "blk.0.ffn_gate_exps.bias", GGML_TYPE_F32, { 32, 4, 1 } },
        { "blk.0.ffn_down_exps.bias", GGML_TYPE_F32, { 64, 4, 1 } },
        { "blk.0.ffn_down_exps.scale", GGML_TYPE_F32, { 4, 1, 1 } },
    }))["experts"].is_null(), "gpt-oss with valid 1D float expert scales must report experts");
    require(facts(write_gpt_oss("gpt-oss-bad-scale.gguf", {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_up_exps.bias", GGML_TYPE_F32, { 32, 4, 1 } },
        { "blk.0.ffn_gate_exps.bias", GGML_TYPE_F32, { 32, 4, 1 } },
        { "blk.0.ffn_down_exps.bias", GGML_TYPE_F32, { 64, 4, 1 } },
        { "blk.0.ffn_down_exps.scale", GGML_TYPE_Q8_0, { 32, 1, 1 } },
    }))["experts"].is_null(), "gpt-oss with invalid expert scales must report null experts");

    auto write_maion = [&](const char * filename, uint32_t ff3) {
        const std::filesystem::path path = directory / filename;
        ggml_init_params params = { 2u << 20, nullptr, false };
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
        gguf_set_val_str(gguf.get(), "general.architecture", "maion-coder");
        gguf_set_val_u32(gguf.get(), "maion-coder.block_count", 4);
        gguf_set_val_u32(gguf.get(), "maion-coder.context_length", 64);
        gguf_set_val_u32(gguf.get(), "maion-coder.embedding_length", 96);
        gguf_set_val_u32(gguf.get(), "maion-coder.feed_forward_length", 64);
        const uint32_t ff_arr[4] = { 16, 32, 24, ff3 };
        gguf_set_arr_data(gguf.get(), "maion-coder.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 4);
        gguf_set_val_u32(gguf.get(), "maion-coder.interleave_moe_layer_step", 2);
        gguf_set_val_u32(gguf.get(), "maion-coder.moe_latent_size", 64);
        gguf_set_val_u32(gguf.get(), "maion-coder.expert_count", 4);
        gguf_set_val_u32(gguf.get(), "maion-coder.expert_used_count", 2);
        gguf_set_val_u32(gguf.get(), "maion-coder.attention.head_count", 4);
        gguf_set_val_u32(gguf.get(), "maion-coder.attention.head_count_kv", 2);
        gguf_set_val_u32(gguf.get(), "maion-coder.attention.sliding_window", 16);
        const int8_t swa[4] = { 1, 0, 1, 0 };
        gguf_set_arr_data(gguf.get(), "maion-coder.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa, 4);
        gguf_set_val_f32(gguf.get(), "maion-coder.attention.layer_norm_rms_epsilon", 1e-5f);
        add_tensors(ctx.get(), gguf.get(), {
            { "token_embd.weight", GGML_TYPE_F32, { 96, 16, 1 } },
            { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
            { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
            { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
            { "blk.3.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, int64_t(ff3), 4 } },
            { "blk.3.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, int64_t(ff3), 4 } },
            { "blk.3.ffn_down_exps.weight", GGML_TYPE_Q8_0, { int64_t(ff3), 64, 4 } },
        });
        require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());
        return path.string();
    };
    const json maion_ok = facts(write_maion("maion-ok.gguf", 32))["experts"];
    require(maion_ok.is_object() && maion_ok["latent"] == 64 && maion_ok["hidden"] == 32 &&
        maion_ok["layers"] == json::parse("[[1, 0], [3, 0]]"),
        "uniform maion-coder routed layout mismatch: " + maion_ok.dump());
    require(facts(write_maion("maion-nonuniform.gguf", 64))["experts"].is_null(),
        "non-uniform maion-coder must report null experts");

    auto write_beam = [&](const char * filename, uint32_t ff2) {
        const std::filesystem::path path = directory / filename;
        ggml_init_params params = { 2u << 20, nullptr, false };
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
        gguf_set_val_str(gguf.get(), "general.architecture", "beam");
        gguf_set_val_u32(gguf.get(), "beam.block_count", 3);
        gguf_set_val_u32(gguf.get(), "beam.leading_dense_block_count", 1);
        gguf_set_val_u32(gguf.get(), "beam.context_length", 64);
        gguf_set_val_u32(gguf.get(), "beam.embedding_length", 64);
        gguf_set_val_u32(gguf.get(), "beam.feed_forward_length", 32);
        const uint32_t ff_arr[3] = { 16, 32, ff2 };
        gguf_set_arr_data(gguf.get(), "beam.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 3);
        gguf_set_val_u32(gguf.get(), "beam.expert_count", 4);
        gguf_set_val_u32(gguf.get(), "beam.expert_used_count", 2);
        gguf_set_val_f32(gguf.get(), "beam.expert_weights_scale", 1.0f);
        gguf_set_val_bool(gguf.get(), "beam.expert_weights_norm", true);
        gguf_set_val_u32(gguf.get(), "beam.attention.head_count", 4);
        gguf_set_val_u32(gguf.get(), "beam.attention.head_count_kv", 2);
        gguf_set_val_u32(gguf.get(), "beam.attention.sliding_window", 16);
        const int8_t swa[3] = { 1, 0, 1 };
        gguf_set_arr_data(gguf.get(), "beam.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa, 3);
        gguf_set_val_f32(gguf.get(), "beam.attention.layer_norm_rms_epsilon", 1e-5f);
        add_tensors(ctx.get(), gguf.get(), {
            { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
            { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
            { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
            { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
            { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, int64_t(ff2), 4 } },
            { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, int64_t(ff2), 4 } },
            { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { int64_t(ff2), 64, 4 } },
        });
        require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());
        return path.string();
    };
    const json beam_ok = facts(write_beam("beam-ok.gguf", 32))["experts"];
    require(beam_ok.is_object() && beam_ok["layers"] == json::parse("[[1, 0], [2, 0]]"),
        "uniform beam routed layout mismatch: " + beam_ok.dump());
    require(facts(write_beam("beam-nonuniform.gguf", 64))["experts"].is_null(),
        "non-uniform beam must report null experts");
}

static void round8_llama4_and_batch7_facts(const std::filesystem::path & directory) {
    auto write_arch = [&](const char * filename, const std::string & arch, uint32_t n_layer,
            const std::function<void(gguf_context *)> & configure, const std::vector<tensor> & tensors) {
        const std::filesystem::path path = directory / filename;
        ggml_init_params params = { 4u << 20, nullptr, false };
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
        gguf_set_val_str(gguf.get(), "general.architecture", arch.c_str());
        gguf_set_val_u32(gguf.get(), (arch + ".block_count").c_str(), n_layer);
        gguf_set_val_u32(gguf.get(), (arch + ".context_length").c_str(), 64);
        gguf_set_val_u32(gguf.get(), (arch + ".embedding_length").c_str(), 64);
        gguf_set_val_u32(gguf.get(), (arch + ".attention.head_count").c_str(), 4);
        gguf_set_val_u32(gguf.get(), (arch + ".attention.head_count_kv").c_str(), 2);
        gguf_set_val_f32(gguf.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
        configure(gguf.get());
        for (const auto & in : tensors) {
            ggml_tensor * t = in.ne[2] > 1 ? ggml_new_tensor_3d(ctx.get(), in.type, in.ne[0], in.ne[1], in.ne[2])
                                           : (in.ne[1] > 1 ? ggml_new_tensor_2d(ctx.get(), in.type, in.ne[0], in.ne[1])
                                                           : ggml_new_tensor_1d(ctx.get(), in.type, in.ne[0]));
            ggml_set_name(t, in.name);
            std::memset(t->data, 1, ggml_nbytes(t));
            gguf_add_tensor(gguf.get(), t);
        }
        require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());
        return path.string();
    };

    // llama4: interleaved routed layers matching (il + 1) % n_moe_layer_step == 0.
    auto llama4_cfg = [](uint32_t step) {
        return [step](gguf_context * g) {
            gguf_set_val_u32(g, "llama4.feed_forward_length", 64);
            gguf_set_val_u32(g, "llama4.expert_feed_forward_length", 32);
            gguf_set_val_u32(g, "llama4.interleave_moe_layer_step", step);
            gguf_set_val_u32(g, "llama4.expert_count", 4);
            gguf_set_val_u32(g, "llama4.expert_used_count", 1);
        };
    };
    const json llama4_ok = facts(write_arch("llama4-ok.gguf", "llama4", 4, llama4_cfg(2), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.3.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.3.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.3.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(llama4_ok.is_object() && llama4_ok["count"] == 4 && llama4_ok["used"] == 1 &&
        llama4_ok["layers"] == json::parse("[[1, 0], [3, 0]]"),
        "llama4 interleaved routed layout mismatch: " + llama4_ok.dump());
    require(facts(write_arch("llama4-wrong-layer.gguf", "llama4", 4, llama4_cfg(2), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"].is_null(), "llama4 mismatched dense/MoE layer placement must report null experts");
    require(facts(write_arch("llama4-step0.gguf", "llama4", 2, llama4_cfg(0), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"].is_null(), "llama4 with interleave_moe_layer_step == 0 must report null experts");

    // granite_swa: merged and separate experts sized by feed_forward_length; non-uniform feed_forward_length rejected.
    auto granite_cfg = [](uint32_t n_exp, uint32_t ff0, uint32_t ff1) {
        return [n_exp, ff0, ff1](gguf_context * g) {
            const uint32_t ff_arr[2] = { ff0, ff1 };
            gguf_set_arr_data(g, "granite_swa.feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 2);
            gguf_set_val_u32(g, "granite_swa.expert_count", n_exp);
            gguf_set_val_u32(g, "granite_swa.expert_used_count", n_exp ? 2 : 0);
            gguf_set_val_f32(g, "granite_swa.logit_scale", 1.0f);
            gguf_set_val_u32(g, "granite_swa.attention.sliding_window", 16);
            const int8_t swa[2] = { 1, 0 };
            gguf_set_arr_data(g, "granite_swa.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa, 2);
        };
    };
    const json gs_merged = facts(write_arch("granite-swa-merged.gguf", "granite_swa", 2, granite_cfg(4, 32, 32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(gs_merged.is_object() && gs_merged["hidden"] == 32 &&
        gs_merged["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "granite_swa merged layout mismatch: " + gs_merged.dump());
    const json gs_sep = facts(write_arch("granite-swa-sep.gguf", "granite_swa", 2, granite_cfg(4, 32, 32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(gs_sep.is_object() && gs_sep["hidden"] == 32, "granite_swa separate layout mismatch: " + gs_sep.dump());
    require(facts(write_arch("granite-swa-nonuniform.gguf", "granite_swa", 2, granite_cfg(4, 32, 64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 128, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "non-uniform granite_swa must report null experts");

    // laguna: dense leading block skipped, separate routed expert tensors on trailing blocks.
    const json laguna_ok = facts(write_arch("laguna-ok.gguf", "laguna", 3, [](gguf_context * g) {
        gguf_set_val_u32(g, "laguna.leading_dense_block_count", 1);
        gguf_set_val_u32(g, "laguna.feed_forward_length", 64);
        gguf_set_val_u32(g, "laguna.expert_feed_forward_length", 32);
        gguf_set_val_u32(g, "laguna.expert_count", 4);
        gguf_set_val_u32(g, "laguna.expert_used_count", 2);
    }, {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(laguna_ok.is_object() && laguna_ok["layers"] == json::parse("[[1, 0], [2, 0]]"),
        "laguna routed layout mismatch: " + laguna_ok.dump());

    // zaya1: merged split-half gate_up with physical expert count 4 alongside 5-slot virtual skip router bias.
    const json zaya_ok = facts(write_arch("zaya1-ok.gguf", "zaya1", 2, [](gguf_context * g) {
        gguf_set_val_u32(g, "zaya1.feed_forward_length", 64);
        gguf_set_val_u32(g, "zaya1.expert_feed_forward_length", 32);
        gguf_set_val_u32(g, "zaya1.expert_count", 4);
        gguf_set_val_u32(g, "zaya1.expert_used_count", 1);
        gguf_set_val_u32(g, "zaya1.ssm.conv_kernel", 2);
        gguf_set_val_u32(g, "zaya1.router_hidden_size", 16);
    }, {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_exp_probs_b.bias", GGML_TYPE_F32, { 5, 1, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_exp_probs_b.bias", GGML_TYPE_F32, { 5, 1, 1 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(zaya_ok.is_object() && zaya_ok["count"] == 4 && zaya_ok["used"] == 1 && zaya_ok["hidden"] == 32 &&
        zaya_ok["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "zaya1 merged layout mismatch: " + zaya_ok.dump());

    // k2-horizon: dense lead skipped, MoVA attn_v_exps ignored, non-uniform n_ff_exp_arr rejected.
    auto k2_cfg = [](uint32_t ff2) {
        return [ff2](gguf_context * g) {
            gguf_set_val_u32(g, "k2-horizon.leading_dense_block_count", 1);
            gguf_set_val_u32(g, "k2-horizon.feed_forward_length", 64);
            const uint32_t ff_arr[3] = { 16, 32, ff2 };
            gguf_set_arr_data(g, "k2-horizon.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 3);
            gguf_set_val_u32(g, "k2-horizon.expert_count", 4);
            gguf_set_val_u32(g, "k2-horizon.expert_used_count", 2);
            gguf_set_val_u32(g, "k2-horizon.attention.value_expert_count", 4);
            gguf_set_val_u32(g, "k2-horizon.attention.value_expert_used_count", 2);
        };
    };
    const json k2_ok = facts(write_arch("k2-horizon-ok.gguf", "k2-horizon", 3, k2_cfg(32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.attn_v_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.attn_v_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(k2_ok.is_object() && k2_ok["hidden"] == 32 &&
        k2_ok["layers"] == json::parse("[[1, 0], [2, 0]]"),
        "k2-horizon routed layout mismatch: " + k2_ok.dump());
    require(facts(write_arch("k2-horizon-nonuniform.gguf", "k2-horizon", 3, k2_cfg(64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "non-uniform k2-horizon must report null experts");

    // mellum: fallback n_ff / n_expert_used when expert_feed_forward_length == 0.
    auto mellum_cfg = [](uint32_t ff, uint32_t ff_exp, uint32_t used) {
        return [ff, ff_exp, used](gguf_context * g) {
            gguf_set_val_u32(g, "mellum.feed_forward_length", ff);
            gguf_set_val_u32(g, "mellum.expert_feed_forward_length", ff_exp);
            gguf_set_val_u32(g, "mellum.expert_count", 4);
            gguf_set_val_u32(g, "mellum.expert_used_count", used);
        };
    };
    const json mellum_ok = facts(write_arch("mellum-fallback.gguf", "mellum", 2, mellum_cfg(64, 0, 2), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(mellum_ok.is_object() && mellum_ok["hidden"] == 32 &&
        mellum_ok["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "mellum fallback layout mismatch: " + mellum_ok.dump());
    require(facts(write_arch("mellum-indivisible.gguf", "mellum", 2, mellum_cfg(63, 0, 2), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"].is_null(), "mellum with indivisible feed_forward_length / expert_used_count must report null experts");

    // metis16: counts only metis_n_layer_phys unique physical blocks, latent width moe_latent_size, router bias allowed.
    auto metis_cfg = [](uint32_t n_layer, uint32_t n_pass, uint32_t ff1, uint32_t latent = 32) {
        return [n_layer, n_pass, ff1, latent](gguf_context * g) {
            std::vector<uint32_t> kv_heads(n_layer, 0);
            for (uint32_t i = 0; i < n_layer; ++i) { kv_heads[i] = (i % 2 == 0) ? 2u : 0u; }
            gguf_set_arr_data(g, "metis16.attention.head_count_kv", GGUF_TYPE_UINT32, kv_heads.data(), kv_heads.size());
            gguf_set_val_u32(g, "metis16.feed_forward_length", 64);
            std::vector<uint32_t> ff_arr(n_layer, 32);
            if (n_layer > 1) { ff_arr[1] = ff1; }
            if (n_layer > 2) { ff_arr[2] = 96; } // virtual layer entry beyond metis_n_layer_phys
            if (n_layer > 3) { ff_arr[3] = 128; }
            gguf_set_arr_data(g, "metis16.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr.data(), ff_arr.size());
            gguf_set_val_u32(g, "metis16.expert_shared_feed_forward_length", 32);
            gguf_set_val_u32(g, "metis16.moe_latent_size", latent);
            gguf_set_val_u32(g, "metis16.expert_count", 4);
            gguf_set_val_u32(g, "metis16.expert_used_count", 2);
            gguf_set_val_u32(g, "metis16.ssm.conv_kernel", 4);
            gguf_set_val_u32(g, "metis16.ssm.inner_size", 64);
            gguf_set_val_u32(g, "metis16.ssm.state_size", 16);
            gguf_set_val_u32(g, "metis16.ssm.time_step_rank", 4);
            gguf_set_val_u32(g, "metis16.ssm.group_count", 2);
            gguf_set_val_f32(g, "metis16.ssm.norm_epsilon", 1e-5f);
            gguf_set_val_u32(g, "metis16.hyper_connection.count", 4);
            gguf_set_val_u32(g, "metis16.metis.pass_count", n_pass);
            gguf_set_val_u32(g, "metis16.metis.memory_length", 16);
            gguf_set_val_u32(g, "metis16.metis.route_length", 8);
            gguf_set_val_u32(g, "metis16.attention.pass_lora_rank", 8);
            gguf_set_val_f32(g, "metis16.metis.continuation_logit_limit", 5.0f);
        };
    };
    const json metis_ok = facts(write_arch("metis16-ok.gguf", "metis16", 4, metis_cfg(4, 2, 32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_inp.bias", GGML_TYPE_F32, { 4, 1, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.1.ffn_gate_inp.bias", GGML_TYPE_F32, { 4, 1, 1 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
    }))["experts"];
    require(metis_ok.is_object() && metis_ok["count"] == 4 && metis_ok["latent"] == 32 &&
        metis_ok["hidden"] == 32 && metis_ok["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "metis16 physical routed layout mismatch: " + metis_ok.dump());
    require(facts(write_arch("metis16-nonuniform.gguf", "metis16", 4, metis_cfg(4, 2, 64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 32, 128, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
    }))["experts"].is_null(), "non-uniform metis16 must report null experts");
    require(facts(write_arch("metis16-bad-latent.gguf", "metis16", 4, metis_cfg(4, 2, 32, 64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
    }))["experts"].is_null(), "metis16 with moe_latent_size mismatch must report null experts");
    std::string metis_err;
    require(facts(write_arch("metis16-bad-pass.gguf", "metis16", 3, metis_cfg(3, 2, 32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
    }), &metis_err).is_null() && !metis_err.empty(), "metis16 with n_layer % metis_n_pass != 0 must fail load");

    // clover_moe: split and merged gate_up SwiGLU; non-uniform n_ff_exp_arr rejected.
    auto clover_cfg = [](uint32_t ff1) {
        return [ff1](gguf_context * g) {
            gguf_set_val_u32(g, "clover_moe.attention.key_length", 16);
            gguf_set_val_u32(g, "clover_moe.attention.value_length", 16);
            gguf_set_val_u32(g, "clover_moe.feed_forward_length", 64);
            const uint32_t ff_arr[2] = { 32, ff1 };
            gguf_set_arr_data(g, "clover_moe.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 2);
            gguf_set_val_u32(g, "clover_moe.expert_count", 4);
            gguf_set_val_u32(g, "clover_moe.expert_used_count", 2);
            gguf_set_val_u32(g, "clover_moe.expert_shared_count", 0);
            gguf_set_val_u32(g, "clover_moe.ssm.conv_kernel", 4);
            gguf_set_val_u32(g, "clover_moe.ssm.state_size", 16);
            gguf_set_val_u32(g, "clover_moe.ssm.time_step_rank", 4);
            gguf_set_val_u32(g, "clover_moe.ssm.group_count", 2);
            gguf_set_val_u32(g, "clover_moe.ssm.inner_size", 64);
            gguf_set_val_u32(g, "clover_moe.full_attention_interval", 2);
        };
    };
    const json clover_merged = facts(write_arch("clover-merged.gguf", "clover_moe", 2, clover_cfg(32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(clover_merged.is_object() && clover_merged["hidden"] == 32 &&
        clover_merged["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "clover_moe merged layout mismatch: " + clover_merged.dump());
    const json clover_split = facts(write_arch("clover-split.gguf", "clover_moe", 2, clover_cfg(32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(clover_split.is_object() && clover_split["hidden"] == 32,
        "clover_moe split layout mismatch: " + clover_split.dump());
    require(facts(write_arch("clover-nonuniform.gguf", "clover_moe", 2, clover_cfg(64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 128, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "non-uniform clover_moe must report null experts");

    // minimax-01: separate gated SwiGLU sized by feed_forward_length; missing ffn_gate_exps and merged gate_up rejected.
    auto mm01_cfg = [](uint32_t ff1) {
        return [ff1](gguf_context * g) {
            gguf_set_val_u32(g, "minimax-01.attention.key_length", 16);
            gguf_set_val_u32(g, "minimax-01.attention.value_length", 16);
            const uint32_t ff_arr[2] = { 32, ff1 };
            gguf_set_arr_data(g, "minimax-01.feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 2);
            gguf_set_val_u32(g, "minimax-01.expert_count", 4);
            gguf_set_val_u32(g, "minimax-01.expert_used_count", 2);
            gguf_set_val_f32(g, "minimax-01.residual_scale", 1.0f);
        };
    };
    const json mm01_ok = facts(write_arch("minimax01-ok.gguf", "minimax-01", 2, mm01_cfg(32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(mm01_ok.is_object() && mm01_ok["hidden"] == 32 &&
        mm01_ok["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "minimax-01 layout mismatch: " + mm01_ok.dump());
    require(facts(write_arch("minimax01-ungated.gguf", "minimax-01", 2, mm01_cfg(32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"].is_null(), "ungated minimax-01 without ffn_gate_exps must report null experts");
    require(facts(write_arch("minimax01-merged.gguf", "minimax-01", 2, mm01_cfg(32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"].is_null(), "minimax-01 merged gate_up must report null experts");
    require(facts(write_arch("minimax01-nonuniform.gguf", "minimax-01", 2, mm01_cfg(64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "non-uniform minimax-01 must report null experts");

    // raon1: dense lead skipped, separate SiTU experts, finite positive betas, uniform routed n_ff_exp_arr.
    auto raon_cfg = [](uint32_t ff2, float beta = 4.0f, float linear_beta = 8.0f) {
        return [ff2, beta, linear_beta](gguf_context * g) {
            const uint32_t kv_heads[3] = { 0, 1, 1 };
            gguf_set_arr_data(g, "raon1.attention.head_count_kv", GGUF_TYPE_UINT32, kv_heads, 3);
            gguf_set_val_u32(g, "raon1.attention.key_length_mla", 32);
            gguf_set_val_u32(g, "raon1.attention.value_length_mla", 16);
            gguf_set_val_u32(g, "raon1.attention.value_length", 16);
            gguf_set_val_u32(g, "raon1.rope.dimension_count", 16);
            gguf_set_val_u32(g, "raon1.attention.q_lora_rank", 16);
            gguf_set_val_u32(g, "raon1.attention.kv_lora_rank", 16);
            gguf_set_val_u32(g, "raon1.ssm.conv_kernel", 4);
            gguf_set_val_u32(g, "raon1.kda.head_dim", 16);
            gguf_set_val_u32(g, "raon1.feed_forward_length", 64);
            const uint32_t ff_arr[3] = { 0, 32, ff2 };
            gguf_set_arr_data(g, "raon1.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 3);
            gguf_set_val_u32(g, "raon1.expert_count", 4);
            gguf_set_val_u32(g, "raon1.expert_used_count", 2);
            gguf_set_val_u32(g, "raon1.expert_shared_count", 1);
            gguf_set_val_u32(g, "raon1.leading_dense_block_count", 1);
            gguf_set_val_f32(g, "raon1.expert_weights_scale", 1.0f);
            gguf_set_val_bool(g, "raon1.expert_weights_norm", true);
            gguf_set_val_u32(g, "raon1.expert_gating_func", 2);
            gguf_set_val_f32(g, "raon1.attention.latent_norm_rms_epsilon", 1e-5f);
            gguf_set_val_u32(g, "raon1.ssm.time_step_rank", 4);
            gguf_set_val_u32(g, "raon1.hyper_connection.count", 4);
            gguf_set_val_f32(g, "raon1.hyper_connection.epsilon", 1e-5f);
            gguf_set_val_f32(g, "raon1.hyper_connection.magnitude", 2.0f);
            gguf_set_val_f32(g, "raon1.activation.situ_beta", beta);
            gguf_set_val_f32(g, "raon1.activation.situ_linear_beta", linear_beta);
        };
    };
    const json raon_ok = facts(write_arch("raon1-ok.gguf", "raon1", 3, raon_cfg(0), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(raon_ok.is_object() && raon_ok["hidden"] == 32 &&
        raon_ok["layers"] == json::parse("[[1, 0], [2, 0]]"),
        "raon1 layout mismatch: " + raon_ok.dump());
    require(facts(write_arch("raon1-nonuniform.gguf", "raon1", 3, raon_cfg(64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "non-uniform raon1 must report null experts");
    require(facts(write_arch("raon1-inf-beta.gguf", "raon1", 3, raon_cfg(32, INFINITY, 8.0f), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"].is_null(), "raon1 with non-finite situ_beta must report null experts");
    std::string raon_err;
    require(facts(write_arch("raon1-zero-beta.gguf", "raon1", 3, raon_cfg(32, 0.0f, 8.0f), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
    }), &raon_err).is_null() && !raon_err.empty(), "raon1 with situ_beta <= 0 must fail load");

    // xing4_0: dense lead skipped, split or merged gate_up SwiGLU, uniform routed n_ff_exp_arr.
    auto xing_cfg = [](uint32_t ff2) {
        return [ff2](gguf_context * g) {
            gguf_set_val_u32(g, "xing4_0.leading_dense_block_count", 1);
            gguf_set_val_u32(g, "xing4_0.attention.q_lora_rank", 16);
            gguf_set_val_u32(g, "xing4_0.attention.kv_lora_rank", 16);
            gguf_set_val_u32(g, "xing4_0.attention.key_length_mla", 32);
            gguf_set_val_u32(g, "xing4_0.attention.value_length_mla", 16);
            gguf_set_val_u32(g, "xing4_0.rope.dimension_count", 16);
            gguf_set_val_u32(g, "xing4_0.feed_forward_length", 64);
            const uint32_t ff_arr[3] = { 0, 32, ff2 };
            gguf_set_arr_data(g, "xing4_0.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_arr, 3);
            gguf_set_val_u32(g, "xing4_0.expert_count", 4);
            gguf_set_val_u32(g, "xing4_0.expert_used_count", 2);
            gguf_set_val_u32(g, "xing4_0.expert_shared_count", 1);
            gguf_set_val_u32(g, "xing4_0.hyper_connection.count", 4);
            gguf_set_val_u32(g, "xing4_0.hyper_connection.sinkhorn_iterations", 4);
            gguf_set_val_f32(g, "xing4_0.hyper_connection.epsilon", 1e-5f);
        };
    };
    const json xing_merged = facts(write_arch("xing4-merged.gguf", "xing4_0", 3, xing_cfg(0), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(xing_merged.is_object() && xing_merged["hidden"] == 32 &&
        xing_merged["layers"] == json::parse("[[1, 0], [2, 0]]"),
        "xing4_0 merged layout mismatch: " + xing_merged.dump());
    const json xing_split = facts(write_arch("xing4-split.gguf", "xing4_0", 3, xing_cfg(32), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
    }))["experts"];
    require(xing_split.is_object() && xing_split["hidden"] == 32,
        "xing4_0 split layout mismatch: " + xing_split.dump());
    require(facts(write_arch("xing4-nonuniform.gguf", "xing4_0", 3, xing_cfg(64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 4 } },
        { "blk.2.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 128, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "non-uniform xing4_0 must report null experts");

    // grovemoe: indexes primary ffn_{up,gate,down}_exps only while secondary ffn_*_chexps remain resident tensors.
    auto grove_cfg = [](uint32_t group, uint32_t ff_chexp = 32) {
        return [group, ff_chexp](gguf_context * g) {
            gguf_set_val_u32(g, "grovemoe.attention.key_length", 16);
            gguf_set_val_u32(g, "grovemoe.attention.value_length", 16);
            gguf_set_val_u32(g, "grovemoe.feed_forward_length", 128);
            gguf_set_val_u32(g, "grovemoe.expert_feed_forward_length", 64);
            gguf_set_val_u32(g, "grovemoe.expert_chunk_feed_forward_length", ff_chexp);
            gguf_set_val_f32(g, "grovemoe.expert_group_scale", 0.5f);
            gguf_set_val_u32(g, "grovemoe.experts_per_group", group);
            gguf_set_val_u32(g, "grovemoe.expert_count", 4);
            gguf_set_val_u32(g, "grovemoe.expert_used_count", 2);
        };
    };
    const json grove_doc = facts(write_arch("grovemoe-ok.gguf", "grovemoe", 2, grove_cfg(2), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_up_chexps.weight", GGML_TYPE_Q8_0, { 64, 32, 2 } },
        { "blk.0.ffn_gate_chexps.weight", GGML_TYPE_Q8_0, { 64, 32, 2 } },
        { "blk.0.ffn_down_chexps.weight", GGML_TYPE_Q8_0, { 32, 64, 2 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.1.ffn_up_chexps.weight", GGML_TYPE_Q8_0, { 64, 32, 2 } },
        { "blk.1.ffn_gate_chexps.weight", GGML_TYPE_Q8_0, { 64, 32, 2 } },
        { "blk.1.ffn_down_chexps.weight", GGML_TYPE_Q8_0, { 32, 64, 2 } },
    }));
    const json & grove_ok = grove_doc["experts"];
    require(grove_ok.is_object() && grove_ok["count"] == 4 && grove_ok["hidden"] == 64 &&
        grove_ok["layers"] == json::parse("[[0, 0], [1, 0]]"),
        "grovemoe primary routed layout mismatch: " + grove_ok.dump());
    const bool has_chexp_tensor = std::any_of(grove_doc["tensors"].begin(), grove_doc["tensors"].end(),
        [](const json & t) { return t["name"] == "blk.0.ffn_up_chexps.weight"; });
    require(has_chexp_tensor, "grovemoe secondary chexps weight missing from tensors list");
    const json grove_g1 = facts(write_arch("grovemoe-g1.gguf", "grovemoe", 1, grove_cfg(1, 64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_up_chexps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_gate_chexps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_chexps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"];
    require(grove_g1.is_object() && grove_g1["count"] == 4 && grove_g1["hidden"] == 64 &&
        grove_g1["layers"] == json::parse("[[0, 0]]"),
        "grovemoe n_group_experts == 1 layout mismatch: " + grove_g1.dump());
    require(facts(write_arch("grovemoe-g0.gguf", "grovemoe", 1, grove_cfg(0), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "grovemoe with experts_per_group == 0 must report null experts");
    require(facts(write_arch("grovemoe-bad-chexp.gguf", "grovemoe", 1, grove_cfg(2), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
        { "blk.0.ffn_up_chexps.weight", GGML_TYPE_Q8_0, { 64, 32, 3 } },
    }))["experts"].is_null(), "grovemoe with mismatched chexps expert count must report null experts");
    require(facts(write_arch("grovemoe-merged.gguf", "grovemoe", 1, grove_cfg(2), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.0.ffn_gate_up_exps.weight", GGML_TYPE_Q8_0, { 64, 128, 4 } },
        { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 4 } },
    }))["experts"].is_null(), "grovemoe merged gate_up must report null experts");

    // nemochonk: ungated MXFP4/Q8_0 latent MoE with dense/pure-mixer layers skipped and uniform expert width.
    auto nemo_cfg = [](const char * bias_space, uint32_t ff_exp1, uint32_t ff_exp2, uint32_t latent = 32) {
        return [bias_space, ff_exp1, ff_exp2, latent](gguf_context * g) {
            const uint32_t kv[3]     = { 0, 1, 1 };
            const uint32_t ff[3]     = { 64, 0, 0 };
            const uint32_t ff_exp[3] = { 0, ff_exp1, ff_exp2 };
            gguf_set_arr_data(g, "nemochonk.attention.head_count_kv", GGUF_TYPE_UINT32, kv, 3);
            gguf_set_arr_data(g, "nemochonk.feed_forward_length", GGUF_TYPE_UINT32, ff, 3);
            gguf_set_arr_data(g, "nemochonk.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_exp, 3);
            gguf_set_val_f32(g, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
            gguf_set_val_u32(g, "nemochonk.attention.indexer.head_count", 2);
            gguf_set_val_u32(g, "nemochonk.attention.indexer.key_length", 64);
            gguf_set_val_u32(g, "nemochonk.attention.indexer.top_k", 8);
            gguf_set_val_u32(g, "nemochonk.ssm.conv_kernel", 4);
            gguf_set_val_u32(g, "nemochonk.ssm.inner_size", 128);
            gguf_set_val_u32(g, "nemochonk.ssm.state_size", 128);
            gguf_set_val_u32(g, "nemochonk.ssm.time_step_rank", 2);
            gguf_set_val_u32(g, "nemochonk.ssm.group_count", 2);
            gguf_set_val_u32(g, "nemochonk.hyper_connection.count", 3);
            gguf_set_val_u32(g, "nemochonk.moe_latent_size", latent);
            gguf_set_val_u32(g, "nemochonk.expert_count", 8);
            gguf_set_val_u32(g, "nemochonk.expert_used_count", 2);
            gguf_set_val_u32(g, "nemochonk.expert_shared_count", 1);
            gguf_set_val_f32(g, "nemochonk.expert_weights_scale", 3.16f);
            gguf_set_val_bool(g, "nemochonk.expert_weights_norm", true);
            gguf_set_val_u32(g, "nemochonk.expert_gating_func", 2);
            gguf_set_val_str(g, "nemochonk.router_bias_space", bias_space);
        };
    };
    const json nemo_ok = facts(write_arch("nemochonk-ok.gguf", "nemochonk", 3, nemo_cfg("logit", 64, 64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 8 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 8 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 8 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 8 } },
    }))["experts"];
    require(nemo_ok.is_object() && nemo_ok["count"] == 8 && nemo_ok["used"] == 2 &&
        nemo_ok["latent"] == 32 && nemo_ok["hidden"] == 64 &&
        nemo_ok["read_bytes"]["gate"] == 0 &&
        nemo_ok["layers"] == json::parse("[[1, 0], [2, 0]]"),
        "nemochonk ungated routed layout mismatch: " + nemo_ok.dump());
    require(facts(write_arch("nemochonk-nonuniform.gguf", "nemochonk", 3, nemo_cfg("score", 64, 96), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 32, 64, 8 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 32, 8 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 32, 96, 8 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 96, 32, 8 } },
    }))["experts"].is_null(), "non-uniform nemochonk must report null experts");
    require(facts(write_arch("nemochonk-bad-latent.gguf", "nemochonk", 3, nemo_cfg("logit", 64, 64), {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 8 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 8 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 8 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 64, 64, 8 } },
    }))["experts"].is_null(), "nemochonk with mismatched latent width must report null experts");
}

// hy_v4_flash embedded MTP block (blk.N with its own indexer and mixed-precision routed experts, while
// indexer.types only lists the trunk layers): dropped when mtp=false and indexed as draft_layers=1 when mtp=true.
static void hy_v4_flash_mtp_facts(const std::filesystem::path & directory) {
    const std::filesystem::path path = directory / "hy-v4-flash-mtp.gguf";
    ggml_init_params params = { 4u << 20, nullptr, false };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);

    gguf_set_val_str(gguf.get(), "general.architecture", "hy_v4_flash");
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.block_count", 4);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.nextn_predict_layers", 1);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.leading_dense_block_count", 1);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.context_length", 128);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.embedding_length", 64);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.feed_forward_length", 64);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.expert_feed_forward_length", 32);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.expert_latent_length", 32);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.expert_count", 4);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.expert_used_count", 2);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.expert_shared_count", 1);
    gguf_set_val_f32(gguf.get(), "hy_v4_flash.swiglu_clamp_exp", 10.0f);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.hyper_connection.count", 4);
    gguf_set_val_f32(gguf.get(), "hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    gguf_set_val_f32(gguf.get(), "hy_v4_flash.hyper_connection.magnitude", 2.0f);

    const uint32_t heads[4] = { 2, 4, 2, 2 };
    gguf_set_arr_data(gguf.get(), "hy_v4_flash.attention.head_count", GGUF_TYPE_UINT32, heads, 4);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.head_count_kv", 1);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.key_length", 576);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.value_length", 512);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.key_length_mla", 192);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.value_length_mla", 128);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.q_lora_rank", 64);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.kv_lora_rank", 512);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.rope.dimension_count", 64);
    gguf_set_val_f32(gguf.get(), "hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.sliding_window", 32);
    gguf_set_val_f32(gguf.get(), "hy_v4_flash.rope.freq_base_swa", 10000.0f);
    const int8_t swa[4] = { 0, 1, 0, 0 };
    gguf_set_arr_data(gguf.get(), "hy_v4_flash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa, 4);

    // Trunk-only indexer.types (length 3, matching published Hy4.1-flash GGUFs); blk.3 carries indexer.attn_k.weight.
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.indexer.top_k", 16);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.indexer.head_count", 2);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.indexer.key_length", 96);
    gguf_set_val_u32(gguf.get(), "hy_v4_flash.attention.indexer.kpool", 4);
    const uint32_t idx_types[3] = { 1, 0, 1 };
    gguf_set_arr_data(gguf.get(), "hy_v4_flash.attention.indexer.types", GGUF_TYPE_UINT32, idx_types, 3);

    const std::vector<tensor> tensors = {
        { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } },
        { "blk.1.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.1.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.1.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.2.ffn_up_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.2.ffn_gate_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.2.ffn_down_exps.weight", GGML_TYPE_Q8_0, { 32, 32, 4 } },
        { "blk.3.indexer.attn_k.weight", GGML_TYPE_F32, { 64, 96, 1 } },
        { "blk.3.nextn.eh_proj.weight", GGML_TYPE_F32, { 128, 64, 1 } },
        { "blk.3.ffn_up_exps.weight", GGML_TYPE_BF16, { 32, 32, 4 } },
        { "blk.3.ffn_gate_exps.weight", GGML_TYPE_BF16, { 32, 32, 4 } },
        { "blk.3.ffn_down_exps.weight", GGML_TYPE_BF16, { 32, 32, 4 } },
    };
    for (const auto & in : tensors) {
        ggml_tensor * t = in.ne[2] > 1 ? ggml_new_tensor_3d(ctx.get(), in.type, in.ne[0], in.ne[1], in.ne[2])
                                       : ggml_new_tensor_2d(ctx.get(), in.type, in.ne[0], in.ne[1]);
        ggml_set_name(t, in.name);
        std::memset(t->data, 1, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
    }
    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "GGUF write failed: " + path.string());

    const json base = facts(path.string(), nullptr, {}, /* mtp */ false);
    require(base["architecture"] == "hy_v4_flash" && base["layers"] == 3 && base["draft_layers"] == 0,
        "hy_v4_flash base facts mismatch: " + base.dump());
    require(base["experts"].is_object() && base["experts"]["latent"] == 32 && base["experts"]["hidden"] == 32 &&
        base["experts"]["layers"] == json::parse("[[1, 0], [2, 0]]") &&
        base["experts"]["formats"].size() == 1 && base["experts"]["formats"][0]["up"]["type"] == "q8_0",
        "hy_v4_flash base experts mismatch: " + base["experts"].dump());

    const json mtp = facts(path.string(), nullptr, {}, /* mtp */ true);
    require(mtp["architecture"] == "hy_v4_flash" && mtp["layers"] == 3 && mtp["draft_layers"] == 1,
        "hy_v4_flash MTP facts mismatch: " + mtp.dump());
    require(mtp["experts"].is_object() && mtp["experts"]["latent"] == 32 && mtp["experts"]["hidden"] == 32 &&
        mtp["experts"]["layers"] == json::parse("[[1, 0], [2, 0], [3, 1]]") &&
        mtp["experts"]["formats"].size() == 2 &&
        mtp["experts"]["formats"][0]["up"]["type"] == "q8_0" &&
        mtp["experts"]["formats"][1]["up"]["type"] == "bf16",
        "hy_v4_flash MTP experts mismatch: " + mtp["experts"].dump());
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s FIXTURE\n", argv[0]);
        return 2;
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / ("inferssd-model-facts-" + std::to_string(stamp));
    std::filesystem::create_directories(directory);
    int status = 0;
    try {
        split_model(directory, argv[1]);
        ple_table_elsewhere(directory);
        merged_and_partial_experts(directory);
        ungated_nemotron_h_moe(directory);
        deepseek4_hash_layers_suppressed(directory);
        openai_moe_and_batch6_facts(directory);
        round8_llama4_and_batch7_facts(directory);
        hy_v4_flash_mtp_facts(directory);

        // Without routed experts the layout is null; a file that is not there says so.
        const std::string dense = write(directory / "dense.gguf", { { "token_embd.weight", GGML_TYPE_F32, { 64, 16, 1 } } },
            true, 0, 1, 1);
        require(facts(dense)["experts"].is_null(), "a model without routed experts has a layout");
        std::string error;
        require(facts((directory / "missing.gguf").string(), &error).is_null() && error.find("missing.gguf") != std::string::npos,
            "a missing model: " + error);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-model-facts: %s\n", e.what());
        status = 1;
    }
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    if (status == 0) { std::puts("model facts: ok"); }
    return status;
}
