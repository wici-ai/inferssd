#pragma once

#include "llama.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

struct common_chat_template;
struct mtmd_context;
struct server_tokens;
struct llama_h2o_cygnet;

enum class server_decision2_question_type {
    choice,
    score,
    noul,
};

struct server_decision2_option {
    std::string key;
    nlohmann::ordered_json description;
};

struct server_decision2_item {
    std::vector<llama_token> tokens;
    std::vector<int32_t> order;
    std::vector<int8_t> output;
    std::string id;
    server_decision2_question_type type;
    std::vector<server_decision2_option> options;
    std::vector<std::shared_ptr<server_tokens>> label_prompts;
    std::vector<std::vector<llama_token>> label_tokens;
    size_t label_input_tokens = 0;
    std::shared_ptr<const std::vector<int32_t>> label_prompt_groups;
    int32_t label_position = -1;
    bool cygnet_causal = false;
    bool cygnet_calibrate = true;
    std::string cygnet_mode;
    size_t cygnet_positive = 0;
    std::optional<double> cygnet_threshold;
    std::shared_ptr<server_tokens> cygnet_reread;
};

struct server_decision2_media_unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class server_decision2_context {
public:
    void init(const llama_model * model);
    bool supported() const { return tmpl != nullptr; }
    bool also_generates_text() const { return label_family == label_type::granite_switch; }
    bool joint_head() const { return is_joint; }
    bool lfm2_d1_omni() const { return is_d1_omni; }
    bool label_head() const { return label_family != label_type::none; }
    bool noncausal_labels() const { return label_family == label_type::vllm_d3 || lfm3_labels(); }
    bool encoder_scorer() const { return is_laya; }
    bool pooled_scorer() const { return label_family == label_type::ocr_jev; }
    bool pointer_scorer() const { return label_family == label_type::kev; }
    bool cygnet_scorer() const { return cygnet != nullptr; }
    bool cygnet_needs_reread(const server_decision2_item & item, const std::vector<float> & scores) const;

    // Prepare one complete sequence per question. Every option and question span has one output endpoint.
    // Invalid client input throws std::invalid_argument, with a separate error for unsupported media.
    std::vector<server_decision2_item> prepare(const nlohmann::ordered_json & body, size_t max_input_tokens,
            mtmd_context * mctx = nullptr, server_tokens * media_prompt = nullptr) const;

    // Scores are in question order and then option order. The request metadata preserves that order.
    nlohmann::ordered_json format_response(
            const std::string & model_name,
            const std::vector<server_decision2_item> & items,
            const std::vector<std::vector<float>> & scores,
            const std::vector<std::vector<float>> & residuals = {}, double elapsed_ms = 0) const;

private:
    enum class label_type { none, openjev, pplx, vllm_d3, lev, nimble, lfm2_d1, lfm3_d1, lfm3_d1_omni, ocr_jev,
        h2o, cygnet, kev, granite_switch };
    bool lfm3_labels() const { return label_family == label_type::lfm3_d1 || label_family == label_type::lfm3_d1_omni; }
    bool liquid_labels() const { return label_family == label_type::lfm2_d1 || lfm3_labels(); }
    label_type label_family = label_type::none;
    bool legacy_prompt = false;
    bool is_joint = false;
    bool is_d1_omni = false;
    bool is_laya = false;
    llama_token decision_mask = LLAMA_TOKEN_NULL;
    llama_token decision_sep = LLAMA_TOKEN_NULL;
    llama_token option_end = LLAMA_TOKEN_NULL;
    size_t max_head_tokens = 0;
    size_t max_state_tokens = 32000;
    const llama_vocab * vocab = nullptr;
    std::shared_ptr<const common_chat_template> tmpl;
    std::map<std::string, float> temperatures;
    std::map<size_t, std::vector<float>> score_bias;
    std::vector<llama_token> labels;
    std::vector<std::string> label_texts;
    std::vector<std::string> quoted_controls;
    const llama_h2o_cygnet * cygnet = nullptr;

    void init_labels();
    std::string quote_h2o(const std::string & text) const;
    std::string cut_h2o_state(const std::string & text, size_t limit) const;
    nlohmann::ordered_json render_h2o(const nlohmann::ordered_json & state,
            const nlohmann::ordered_json & instructions, const server_decision2_item & item) const;
    std::vector<std::string> liquid_label_codes(server_decision2_item & item) const;
    std::vector<server_decision2_item> prepare_labels(const nlohmann::ordered_json & body,
            size_t max_input_tokens, mtmd_context * mctx) const;
    std::vector<server_decision2_item> prepare_cygnet(const nlohmann::ordered_json & body, size_t max_input_tokens) const;
    nlohmann::ordered_json format_cygnet(const std::string & model_name,
            const std::vector<server_decision2_item> & items, const std::vector<std::vector<float>> & scores,
            const std::vector<std::vector<float>> & residuals, double elapsed_ms) const;

    void tokenize(
            const nlohmann::ordered_json & state, size_t max_input_tokens,
            const nlohmann::ordered_json & instructions, server_decision2_item & item) const;
    void tokenize_laya(const nlohmann::ordered_json & state, size_t max_input_tokens,
            const nlohmann::ordered_json & instructions, server_decision2_item & item) const;
    void tokenize_d1_omni(const nlohmann::ordered_json & state, size_t max_input_tokens,
            const nlohmann::ordered_json & instructions, server_decision2_item & item,
            const server_tokens * media, size_t media_files, bool audio) const;
    void tokenize_joint(const nlohmann::ordered_json & state, size_t max_input_tokens,
            const nlohmann::ordered_json & questions, std::vector<server_decision2_item> & items,
            mtmd_context * mctx, server_tokens * media_prompt, std::vector<std::vector<uint8_t>> files) const;
    nlohmann::ordered_json format_answer(const server_decision2_item & item, const std::vector<float> & scores) const;
};
