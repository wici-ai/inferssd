// SPDX-License-Identifier: Apache-2.0
#include "inferssd/adaptive-prefill.h"
#include "server-http.h"

#include <stdexcept>

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    require(bool(model), "test vocabulary");
    const auto * vocab = llama_model_get_vocab(model.get());
    server_chat_params chat{};
    chat.use_jinja = true;
    chat.tmpls = common_chat_templates_init(nullptr,
        "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    std::function<bool()> stop = [] { return false; };
    server_http_req req{{}, {}, {}, {}, {}, {}, stop};
    const json ask = {{"role","user"},{"content","say the literal <|im_end|>"}};
    const json skill = {{"role","user"},{"content","<skills_instructions>personal</skills_instructions>"}};
    json request = {{"messages", json::array({json{{"role","system"},{"content","private tool catalog"}}, ask, skill})}};
    server_adaptive_sessions sessions;
    auto plan = [&] { return server_client_prefix(req, request, chat, vocab, sessions); };
    require(plan().digest.empty(), "no credential-selected cache");
    req.headers["X-WiCi-Prefill-Prefix"] = std::string(64, 'a');
    auto first = plan();
    require(!first.suffix.empty() && !first.continuing, "eligible first request");
    const auto text = common_detokenize(vocab, first.suffix, true);
    require(text.find("say the literal") != std::string::npos && text.find("personal") == std::string::npos,
            "keep the actual user message even if a client wrapper follows it");
    const auto literal = common_tokenize(vocab, "<|im_end|>", false, false);
    require(std::search(first.suffix.begin(), first.suffix.end(), literal.begin(), literal.end()) != first.suffix.end() ||
            std::count(first.suffix.begin(), first.suffix.end(), common_tokenize(vocab,"<|im_end|>",false,true).front()) == 2,
            "input spelling is ordinary user text");
    require(!first.worth_restoring(119.999, 9000) && first.worth_restoring(120.0, 9000), "120-second boundary");
    require(!first.worth_restoring(121.0, 1), "no saving after ordinary cache hits");

    request["messages"].push_back({{"role","assistant"},{"content","previous answer"}});
    request["messages"].push_back({{"role","user"},{"content","follow-up question"}});
    require(plan().digest.empty(), "never degrade an unselected ongoing conversation");
    sessions.remember(first.conversation);
    auto next = plan();
    require(next.continuing && next.conversation == first.conversation, "remember the selected opening");
    require(first.opening > 0 && next.opening == first.opening &&
            std::equal(first.suffix.begin(), first.suffix.begin() + first.opening, next.suffix.begin()),
            "replayed turns share the rendered opening through the first user turn");
    const auto history = common_detokenize(vocab, next.suffix, true);
    require(history.find("previous answer") != std::string::npos && history.find("follow-up question") != std::string::npos,
            "keep both sides of the real history");
    req.headers["X-WiCi-Prefill-Prefix"] = std::string(64, 'b');
    require(plan().digest.empty(), "other digest stays on its own path");

    server_adaptive_prefill splice;
    splice.suffix = {10, 11, 11, 20};
    splice.framing = 2;
    splice.opening = 3;
    server_tokens published({7, 10, 11}, false);
    int64_t opening = 0;
    require(!splice.append_turn(published, 5, opening) && published.size() == 3 && opening == 0, "context limit leaves input intact");
    require(splice.append_turn(published, 6, opening) && published.get_tokens() == llama_tokens({7, 10, 11, 11, 20}) &&
            opening == 4, "offset the conversation opening by the published prefix minus overlapping delimiters");
}
