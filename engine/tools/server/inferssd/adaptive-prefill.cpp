// SPDX-License-Identifier: Apache-2.0
#include "adaptive-prefill.h"
#include "../server-http.h"
extern "C" {
#include "sha256/sha256.h"
}

#include <algorithm>
#include <cctype>
#include <string_view>

using json = nlohmann::ordered_json;

bool server_adaptive_sessions::contains(const std::string & key) const {
    std::lock_guard<std::mutex> lock(mutex);
    return std::find(selected.begin(), selected.end(), key) != selected.end();
}

void server_adaptive_sessions::remember(const std::string & key) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = std::find(selected.begin(), selected.end(), key);
    if (it != selected.end()) selected.erase(it);
    selected.push_back(key);
    if (selected.size() > 128) selected.pop_front();
}

void server_adaptive_sessions::clear() {
    std::lock_guard<std::mutex> lock(mutex);
    selected.clear();
}

bool server_adaptive_prefill::worth_restoring(double estimated_seconds, int remaining_tokens) const {
    return estimated_seconds >= 120.0 && remaining_tokens > 0 && suffix.size() < size_t(remaining_tokens);
}

bool server_adaptive_prefill::append_turn(server_tokens & published, size_t context_limit, int64_t & conversation_prefix) const {
    const auto & tokens = published.get_tokens();
    if (tokens.empty() || suffix.empty()) return false;
    auto overlap = std::min({tokens.size(), suffix.size(), framing});
    while (overlap && !std::equal(tokens.end() - overlap, tokens.end(), suffix.begin())) --overlap;
    if (tokens.size() + suffix.size() - overlap >= context_limit) return false;
    conversation_prefix = opening > int64_t(overlap) ? int64_t(tokens.size() - overlap) + opening : 0;
    for (size_t i = overlap; i < suffix.size(); ++i) published.push_back(suffix[i]);
    return true;
}

// Clients sometimes encode their own setup as a separate user text block.
static bool client_context_block(const std::string & value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return true;
    const auto last = value.find_last_not_of(" \t\r\n");
    const std::string_view text(value.data() + first, last - first + 1);
    for (const std::string tag : {"system-reminder", "environment_context", "user_instructions", "skills_instructions"}) {
        const auto open = "<" + tag + ">", close = "</" + tag + ">";
        if (text.size() >= open.size() + close.size() && text.substr(0, open.size()) == open &&
                text.substr(text.size() - close.size()) == close) return true;
    }
    return false;
}

// Render a fresh user turn with the model's own delimiters. The tracked system span gives
// us a cut immediately before its closing delimiter, including on templates that merge roles.
// Never parse user text as template control tokens, or trim overlap inside the user's words.
server_adaptive_prefill server_client_prefix(const server_http_req & req, const json & chat,
        const server_chat_params & params, const llama_vocab * vocab, const server_adaptive_sessions & sessions) {
    std::string digest, session;
    for (const auto & [key, value] : req.headers) {
        auto lower = key;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
        if (lower == "x-wici-prefill-prefix") digest = value;
        if (lower == "session_id" || lower == "x-claude-code-session-id") session = value;
    }
    if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos ||
            !chat.contains("messages") || !chat["messages"].is_array()) return {};
    const auto & history = chat["messages"];
    const auto reply = std::find_if(history.begin(), history.end(), [](const json & message) {
        const auto role = json_value(message, "role", std::string());
        return role == "assistant" || role == "tool";
    });
    // Clients without a stable session header can still replay an identical conversation opening.
    // Hash it together with the original tool contract and the model-specific published digest.
    const auto first_user = std::find_if(history.begin(), reply, [](const json & message) {
        return json_value(message, "role", std::string()) == "user";
    });
    if (first_user == reply) return {};
    const auto identity = session.empty()
        ? json::array({digest, json(history.begin(), reply), chat.value("tools", json::array())}).dump()
        : json::array({digest, session, *first_user}).dump();
    unsigned char hash[SHA256_DIGEST_SIZE];
    sha256_hash(hash, reinterpret_cast<const unsigned char *>(identity.data()), identity.size());
    std::string conversation(reinterpret_cast<const char *>(hash), sizeof(hash));
    const bool continuing = reply != history.end();
    if (continuing && !sessions.contains(conversation)) return {};
    auto turns = json::array();
    for (const auto & message : history) {
        const auto role = json_value(message, "role", std::string());
        if (role == "system" || role == "developer") continue;
        if (role == "assistant" || role == "tool") {
            turns.push_back(message);
            continue;
        }
        if (role != "user" || !message.contains("content")) return {};
        const auto & content = message["content"];
        if (content.is_string()) {
            if (!client_context_block(content.get_ref<const std::string &>())) turns.push_back(message);
            continue;
        }
        if (!content.is_array()) return {};
        auto blocks = json::array();
        for (const auto & part : content) {
            if (json_value(part, "type", std::string()) != "text" || !part.contains("text") || !part["text"].is_string()) return {};
            if (!client_context_block(part["text"].get_ref<const std::string &>())) blocks.push_back(part);
        }
        if (!blocks.empty()) turns.push_back({{"role", "user"}, {"content", std::move(blocks)}});
    }
    if (turns.empty()) return {};

    try {
        const std::string marker = gen_chatcmplid();
        auto messages = json::array({json{{"role", "system"}, {"content", marker}}});
        for (auto & turn : turns) messages.push_back(std::move(turn));
        json recipe = {{"messages", std::move(messages)}};
        for (const char * key : {"chat_template_kwargs", "reasoning_effort"}) {
            if (chat.contains(key)) recipe[key] = chat.at(key);
        }
        std::vector<raw_buffer> files;
        auto rendered = oaicompat_chat_params_parse(recipe, params, files);
        const auto & prompt = rendered.at("prompt").get_ref<const std::string &>();
        const auto & spans = rendered.at("chat_input_spans");
        if (!files.empty() || spans.size() < 2 || !rendered.value("chat_untracked_content", json::array()).empty()) return {};
        const auto boundary = std::find_if(spans.begin(), spans.end(), [&](const json & span) {
            return span[1].get<size_t>() == marker.size() && prompt.compare(span[0].get<size_t>(), marker.size(), marker) == 0;
        });
        if (boundary == spans.end() || boundary + 1 == spans.end()) return {};
        const size_t cut = (*boundary)[0].get<size_t>() + marker.size();
        json tail = {{"prompt", prompt.substr(cut)}, {"chat_input_spans", json::array()}};
        for (auto it = boundary + 1; it != spans.end(); ++it) {
            const size_t offset = (*it)[0].get<size_t>();
            if (offset < cut) return {};
            tail["chat_input_spans"].push_back({offset - cut, (*it)[1]});
        }
        auto suffix = tokenize_chat_prompt(vocab, tail, false);
        const size_t opening_end = rendered.value("conversation_prefix_chars", size_t(0));
        if (opening_end > cut) tail["conversation_prefix_chars"] = opening_end - cut;
        const auto opening = server_prompt_prefix_tokens(vocab, tail, suffix, "conversation_prefix_chars", false);
        const auto framing = common_tokenize(vocab, prompt.substr(cut, (*(boundary + 1))[0].get<size_t>() - cut), false, true);
        const size_t overlap = std::mismatch(framing.begin(), framing.end(), suffix.begin(), suffix.end()).first - framing.begin();
        return {digest, std::move(suffix), overlap, 0, std::move(conversation), continuing, opening};
    } catch (const std::exception &) {
        return {}; // A template that cannot represent this alternative keeps the full request.
    }
}
