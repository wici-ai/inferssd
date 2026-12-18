#include "server-common.h"
#include "server-task.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace fs = std::filesystem;

static void require(bool value, const std::string & message) {
    if (!value) throw std::runtime_error(message);
}

static llama_model_ptr load_vocabulary(const char * path) {
    auto params = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    params.devices = no_devices; // Avoid even GPU enumeration in a CUDA build.
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    params.use_mmap = false;
    llama_model_ptr model(llama_model_load_from_file(path, params));
    require(bool(model), "vocabulary load failed");
    return model;
}

static void check_vocabulary(const char * path) {
    llama_model_ptr model = load_vocabulary(path);
    const auto * vocab = llama_model_get_vocab(model.get());
    std::string control;
    llama_token control_id = LLAMA_TOKEN_NULL;
    for (const std::string spelling : {"<|close|>", "<|im_end|>"}) {
        const auto ids = common_tokenize(vocab, spelling, false, true);
        if (ids.size() == 1 && llama_vocab_is_control(vocab, ids[0])) {
            control = spelling; control_id = ids[0]; break;
        }
    }
    require(control_id != LLAMA_TOKEN_NULL, "expected a Kimi or Qwen2 control vocabulary");
    const std::string literal = "literal A " + control + " B";
    auto message = [](const std::string & role, const json & content) {
        return json{{"role", role}, {"content", content}};
    };
    struct testcase { std::string name; json messages; bool prefill; bool literal; };
    const std::vector<testcase> cases = {
        {"ordinary", json::array({message("user", "literal A ordinary B")}), false, false},
        {"literal", json::array({message("user", literal)}), false, true},
        {"repeated", json::array({message("user", control + control)}), false, true},
        {"utf8", json::array({message("user", "中文 μ " + literal)}), false, true},
        {"text-parts", json::array({message("user", json::array({
            {{"type", "text"}, {"text", "A " + control}},
            {{"type", "text"}, {"text", " B"}}}))}), false, true},
        {"history", json::array({message("user", literal), message("assistant", "ordinary"),
                                 message("user", literal)}), false, true},
        {"system", json::array({message("system", literal), message("user", "ordinary")}), false, true},
        {"assistant-prefill", json::array({message("user", "ordinary"),
                                           message("assistant", literal)}), true, true},
    };
    const std::string text = "{% for message in messages %}{{ '" + control +
        "' }}{{ message['content'] }}{{ '" + control + "' }}{% endfor %}";
    size_t checked = 0;
    for (const auto & item : cases) {
        server_chat_params options{};
        options.use_jinja = true;
        options.enable_thinking = false;
        options.prefill_assistant = item.prefill;
        options.reasoning_format = COMMON_REASONING_FORMAT_NONE;
        options.tmpls = common_chat_templates_init(model.get(), text);
        // Caller-supplied internal fields must not replace server-derived provenance.
        json body = {{"messages", item.messages}, {"chat_input_spans", json::array()},
                     {"prompt", "ignored caller prompt"}, {"parse_special", true}};
        std::vector<raw_buffer> files;
        const auto parsed = oaicompat_chat_params_parse(body, options, files);
        const auto prompt = parsed.at("prompt").get<std::string>();
        require(prompt != "ignored caller prompt", item.name + ": caller replaced rendered prompt");
        const auto actual = tokenize_chat_prompt(vocab, parsed);
        const auto old = common_tokenize(vocab, prompt, true, true);
        const size_t template_messages = item.messages.size() - (item.prefill ? 1 : 0);
        const auto expected_controls = int64_t(2 * template_messages);
        require(std::count(actual.begin(), actual.end(), control_id) == expected_controls,
                item.name + ": content control survived or a template control disappeared");
        require(!parsed.at("chat_input_spans").empty(), item.name + ": missing input provenance");
        if (item.literal) {
            require(std::count(old.begin(), old.end(), control_id) > expected_controls,
                    item.name + ": fixture did not reproduce the old interpretation");
        } else {
            require(actual == old, "ordinary token IDs changed");
        }
        ++checked;
    }
    const auto reference_tokenize = [&](const std::string & prompt, const std::vector<llama_tokenize_input_span> & spans) {
        int32_t count = llama_tokenize_with_input_spans(vocab, prompt.data(), int32_t(prompt.size()),
                nullptr, 0, true, spans.data(), int32_t(spans.size()));
        require(count != INT32_MIN && count <= 0, "reference size query failed");
        llama_tokens out(size_t(-count));
        if (!out.empty()) {
            count = llama_tokenize_with_input_spans(vocab, prompt.data(), int32_t(prompt.size()),
                    out.data(), int32_t(out.size()), true, spans.data(), int32_t(spans.size()));
            require(count == int32_t(out.size()), "reference tokenization failed");
        }
        return out;
    };
    {
        // Empty prompt fits inside the initial single-pass estimate.
        const json empty_data = {{"prompt", ""}, {"chat_input_spans", json::array()}};
        const auto empty_tokens = tokenize_chat_prompt(vocab, empty_data);
        require(empty_tokens == reference_tokenize("", {}), "empty prompt tokenization drifted");

        // Dense digits (one token per byte in Qwen2 BPE) exceed the initial text.size()/2 + 8 buffer,
        // exercising the resize-and-retry path both with and without literal control-token spans.
        std::string digits;
        for (int i = 0; i < 30; ++i) { digits += "0123456789"; }
        const json dense_data = {{"prompt", digits}, {"chat_input_spans", json::array()}};
        const auto dense_tokens = tokenize_chat_prompt(vocab, dense_data);
        require(dense_tokens.size() > digits.size() / 2 + 8,
                "dense prompt fixture did not exercise the resize-and-retry path");
        require(dense_tokens == reference_tokenize(digits, {}), "dense prompt tokenization drifted");

        const std::string wrapped = control + digits + control + digits + control;
        const int32_t span_off = int32_t(control.size());
        const int32_t span_len = int32_t(digits.size() + control.size() + digits.size());
        const json wrapped_data = {
            {"prompt", wrapped},
            {"chat_input_spans", json::array({json::array({span_off, span_len})})},
        };
        const auto wrapped_tokens = tokenize_chat_prompt(vocab, wrapped_data);
        const std::vector<llama_tokenize_input_span> wrapped_spans = {{span_off, span_len}};
        require(wrapped_tokens.size() > wrapped.size() / 2 + 8,
                "dense wrapped prompt fixture did not exercise the resize-and-retry path");
        require(wrapped_tokens == reference_tokenize(wrapped, wrapped_spans),
                "dense wrapped prompt tokenization drifted");
        require(std::count(wrapped_tokens.begin(), wrapped_tokens.end(), control_id) == 2,
                "dense wrapped retry lost control-token span protection");
    }
    const auto explicit_raw = tokenize_mixed(vocab, json(literal), false, true);
    require(explicit_raw == common_tokenize(vocab, literal, false, true), "raw tokenizer contract changed");
    require(std::count(explicit_raw.begin(), explicit_raw.end(), control_id) == 1,
            "explicit raw special parsing stopped working");
    std::cout << "SERVER_CONTROL_TOKEN_DELIVERY_PASS cases=" << checked
              << " raw_contract=1 vocab_only=1 model_evaluations=0\n";
}

// A Kimi K3 style vocabulary: byte-level BPE without merges (one token per byte) plus the
// protocol's CONTROL tokens, and a chat template with the K3 message, thinking, tool and
// tool_choice layout that common_chat_templates_init detects as K3.
static const char * KIMI_K3_TEMPLATE =
    "{%- set think = thinking if thinking is defined else enable_thinking -%}"
    "{%- if tools -%}"
        "<|open|>tool-declare<|sep|>{{ tools | tojson }}<|close|>tool-declare<|sep|>"
        "{%- if tool_choice is defined -%}<|open|>notice<|sep|>tool_choice={{ tool_choice }}<|close|>notice<|sep|>{%- endif -%}"
    "{%- endif -%}"
    "{%- for m in messages -%}"
        "<|open|>message role=\"{{ m['role'] }}\"<|sep|>"
        "{%- if m['role'] == 'assistant' -%}"
            "{%- if m['reasoning_content'] -%}<|open|>think<|sep|>{{ m['reasoning_content'] }}<|close|>think<|sep|>{%- endif -%}"
            "<|open|>response<|sep|>{{ m['content'] }}<|close|>response<|sep|>"
            "{%- if m['tool_calls'] -%}<|open|>tools<|sep|>"
                "{%- for c in m['tool_calls'] -%}"
                    "<|open|>call tool=\"{{ c['function']['name'] }}\" index=\"{{ loop.index }}\"<|sep|>"
                    "{%- if c['function']['arguments'] is mapping -%}"
                        "{%- for k, v in c['function']['arguments'].items() -%}"
                            "<|open|>argument key=\"{{ k }}\" type=\"string\"<|sep|>{{ v }}<|close|>argument<|sep|>"
                        "{%- endfor -%}"
                    "{%- else -%}"
                        "<|open|>json type=\"object\"<|sep|>{{ c['function']['arguments'] }}<|close|>json<|sep|>"
                    "{%- endif -%}"
                    "<|close|>call<|sep|>"
                "{%- endfor -%}"
            "<|close|>tools<|sep|>{%- endif -%}"
        "{%- else -%}{{ m['content'] }}{%- endif -%}"
        "<|close|>message<|sep|><|end_of_msg|>"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|open|>message role=\"assistant\"<|sep|>"
        "{%- if think -%}<|open|>think<|sep|>{%- else -%}<|open|>response<|sep|>{%- endif -%}"
    "{%- endif -%}";

static void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out += char(cp);
    } else if (cp < 0x800) {
        out += char(0xC0 | (cp >> 6));
        out += char(0x80 | (cp & 0x3F));
    } else {
        out += char(0xE0 | (cp >> 12));
        out += char(0x80 | ((cp >> 6) & 0x3F));
        out += char(0x80 | (cp & 0x3F));
    }
}

static void write_kimi_k3_vocabulary(const fs::path & path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(bool(model), "could not create the Kimi K3 vocabulary");
    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", 4096);
    gguf_set_val_u32(model.get(), "llama.embedding_length", 32);
    gguf_set_val_u32(model.get(), "llama.block_count", 1);
    gguf_set_val_u32(model.get(), "llama.feed_forward_length", 32);
    gguf_set_val_u32(model.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(model.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(model.get(), "tokenizer.ggml.pre", "default");

    // GPT-2 byte-to-unicode table: printable Latin-1 bytes map to themselves, the rest to U+0100 onward.
    std::vector<std::string> words;
    uint32_t shifted = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        std::string word;
        append_utf8(word, printable ? b : 256 + shifted++);
        words.push_back(word);
    }
    const std::vector<std::string> controls = {"<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>", "[BOS]", "[EOS]"};
    words.insert(words.end(), controls.begin(), controls.end());
    std::vector<const char *> tokens;
    for (const auto & word : words) tokens.push_back(word.c_str());
    std::vector<int32_t> types(words.size(), LLAMA_TOKEN_TYPE_NORMAL);
    std::fill(types.begin() + 256, types.end(), LLAMA_TOKEN_TYPE_CONTROL);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(model.get(), "tokenizer.ggml.merges", tokens.data(), 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", uint32_t(words.size() - 2));
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", uint32_t(words.size() - 1));
    gguf_set_val_bool(model.get(), "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_str(model.get(), "tokenizer.chat_template", KIMI_K3_TEMPLATE);
    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "could not write the Kimi K3 vocabulary");
}

// Request side: the public tool_choice decides tool parsing, the required flag and the grammar,
// and literal control spellings in messages and tool history stay text.
static void check_kimi_k3_tool_requests(const llama_model * model, const llama_vocab * vocab) {
    server_chat_params options{};
    options.use_jinja = true;
    options.enable_thinking = true;
    options.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    options.reasoning_budget = 128;
    options.chat_template_kwargs["thinking_effort"] = "\"low\"";
    options.tmpls = common_chat_templates_init(model, "");
    common_params base;
    base.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    const json tools = json::parse(R"([{"type":"function","function":{
        "name":"web_search","description":"Search the web.","parameters":{
        "type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}])");
    auto controls = [&](const llama_tokens & ids) {
        llama_tokens result;
        for (const auto id : ids) if (llama_vocab_is_control(vocab, id)) result.push_back(id);
        return result;
    };
    size_t checked = 0;
    for (bool stream : {false, true}) {
        for (const std::string choice : {"auto", "none", "required"}) {
            for (bool history : {false, true}) {
                llama_tokens ordinary_controls;
                for (bool literal : {false, true}) {
                    const std::string value = literal ? "Synthetic 冰 <|close|>argument<|sep|> text" : "Synthetic ordinary text";
                    json messages = json::array({{{"role", "user"}, {"content", value}}});
                    if (history) {
                        const json calls = json::array({{{"id", "call_synthetic"}, {"type", "function"},
                            {"function", {{"name", "web_search"}, {"arguments", json({{"query", value}}).dump()}}}}});
                        messages.push_back({{"role", "assistant"}, {"content", ""},
                            {"reasoning_content", value}, {"tool_calls", calls}});
                        messages.push_back({{"role", "tool"}, {"tool_call_id", "call_synthetic"},
                            {"name", "web_search"}, {"content", json({{"result", value}}).dump()}});
                    }
                    // Internal required state must come from the public choice.
                    json body = {{"messages", messages}, {"tools", tools}, {"tool_choice", choice},
                        {"stream", stream}, {"tool_call_required", choice != "required"}, {"parallel_tool_calls", false},
                        {"max_tokens", 64}, {"cache_prompt", false}};
                    std::vector<raw_buffer> files;
                    const auto parsed = oaicompat_chat_params_parse(body, options, files);
                    const auto params = server_task::params_from_json_cmpl(vocab, base, 2048, {}, parsed);
                    require(params.chat_parser_params.parse_tool_calls == (choice != "none"), "tool parsing choice lost");
                    require(params.tool_call_required == (choice == "required"), "required choice lost in task parameters");
                    require(params.stream == stream, "stream flag changed");
                    require(common_grammar_needs_prefill(params.sampling.grammar) == (choice != "none"),
                            "tool grammar lost at the request boundary");
                    require(params.sampling.grammar_lazy == (choice == "auto"), "wrong grammar activation mode");
                    require(!params.chat_parser_params.parser.empty(), "specialized output parser missing");
                    require(!params.chat_parser_params.control_token_pieces.empty(), "output token provenance missing");
                    const auto prompt = parsed.at("prompt").get<std::string>();
                    require(prompt.find("tool-declare") != std::string::npos, "tool declaration missing");
                    require((prompt.find("tool_choice=required") != std::string::npos) == (choice == "required"),
                            "required notice does not follow tool_choice");
                    const auto actual = controls(tokenize_chat_prompt(vocab, parsed));
                    if (!literal) {
                        ordinary_controls = actual;
                    } else {
                        require(actual == ordinary_controls, "message or tool history literal promoted to CONTROL");
                        require(controls(common_tokenize(vocab, prompt, true, true)).size() > actual.size(),
                                "fixture did not exercise literal input provenance");
                    }
                    ++checked;
                }
            }
        }
        json body = {{"messages", json::array({{{"role", "user"}, {"content", "Synthetic check."}}})},
            {"tool_choice", "required"}, {"stream", stream}};
        std::vector<raw_buffer> files;
        const auto parsed = oaicompat_chat_params_parse(body, options, files);
        const auto params = server_task::params_from_json_cmpl(vocab, base, 2048, {}, parsed);
        require(!params.chat_parser_params.parse_tool_calls && !params.tool_call_required,
                "required without declared tools changed ordinary requests");
        ++checked;
    }
    std::cout << "KIMI_K3_TOOL_REQUESTS_PASS cases=" << checked << '\n';
}

struct generated_text {
    std::string text;
    llama_tokens ids;
    std::vector<size_t> token_ends;
    common_chat_output_source source;
};

// Tokenize each segment as the sampler would produce it: CONTROL IDs only in structural segments.
static generated_text generate(const llama_vocab * vocab, const std::vector<std::pair<std::string, bool>> & segments) {
    generated_text out;
    out.source.valid = true;
    for (const auto & [value, structural] : segments) {
        std::string rebuilt;
        for (const auto id : common_tokenize(vocab, value, false, structural)) {
            const auto piece = common_token_to_piece(vocab, id, true);
            const bool control = llama_vocab_is_control(vocab, id);
            require(structural || !control, "literal region contains a CONTROL ID");
            if (control) out.source.controls.push_back({out.text.size(), out.text.size() + piece.size(), id});
            out.text += piece; rebuilt += piece;
            out.ids.push_back(id); out.token_ends.push_back(out.text.size());
        }
        require(rebuilt == value, "fixture text did not roundtrip");
    }
    return out;
}

static common_chat_output_source source_before(const generated_text & generated, size_t bytes) {
    common_chat_output_source result;
    result.valid = true;
    for (const auto & control : generated.source.controls) {
        if (control.begin < bytes) result.controls.push_back(control);
    }
    return result;
}

struct delivered {
    common_chat_msg final_msg;
    common_chat_msg wire;
    stop_type stop = STOP_TYPE_NONE;
};

// Deliver generated text as the server does: whole (mode 0), or streamed in cuts of one token,
// three tokens, or every byte (mode 1-3), holding back cuts inside a UTF-8 character.
static delivered deliver(const common_chat_parser_params & parser, const generated_text & generated, int mode,
                         bool return_tokens) {
    task_result_state state(parser);
    delivered out;
    auto collect = [&](const std::vector<common_chat_msg_diff> & diffs) {
        for (const auto & diff : diffs) {
            out.wire.content += diff.content_delta;
            out.wire.reasoning_content += diff.reasoning_content_delta;
            if (diff.tool_call_index == std::string::npos) continue;
            if (out.wire.tool_calls.size() <= diff.tool_call_index) out.wire.tool_calls.resize(diff.tool_call_index + 1);
            out.wire.tool_calls[diff.tool_call_index].name += diff.tool_call_delta.name;
            out.wire.tool_calls[diff.tool_call_index].arguments += diff.tool_call_delta.arguments;
        }
    };
    const auto & text = generated.text;
    if (mode != 0) {
        std::vector<size_t> cuts;
        if (mode == 3) {
            // Includes cuts inside a CONTROL spelling: its identity is known before its bytes are released.
            for (size_t i = 1; i <= text.size(); ++i) cuts.push_back(i);
        } else {
            const size_t group = mode == 1 ? 1 : 3;
            for (size_t i = group; i < generated.token_ends.size(); i += group) cuts.push_back(generated.token_ends[i - 1]);
            cuts.push_back(text.size());
        }
        size_t sent = 0;
        for (const auto end : cuts) {
            if (validate_utf8(text.substr(0, end)) != end) continue;
            server_task_result_cmpl_partial partial{};
            partial.content = text.substr(sent, end - sent);
            partial.output_source = source_before(generated, end);
            if (return_tokens) {
                for (size_t i = 0; i < generated.ids.size(); ++i) {
                    if (generated.token_ends[i] > sent && generated.token_ends[i] <= end) partial.tokens.push_back(generated.ids[i]);
                }
            }
            partial.update(state); collect(partial.oaicompat_msg_diffs); sent = end;
        }
        require(sent == text.size(), "incomplete UTF-8 send");
    }
    server_task_result_cmpl_final final{};
    final.stream = mode != 0;
    if (!final.stream) {
        final.content = text;
        if (return_tokens) final.tokens = generated.ids;
    }
    final.output_source = generated.source;
    final.stop = STOP_TYPE_EOS;
    final.update(state); collect(final.oaicompat_msg_diffs);
    out.final_msg = final.oaicompat_msg;
    out.stop = final.stop;
    return out;
}

static json calls_json(const common_chat_msg & msg) {
    json out = json::array();
    for (const auto & call : msg.tool_calls) {
        json args;
        try { args = json::parse(call.arguments); } catch (const std::exception &) { args = call.arguments; }
        out.push_back({{"name", call.name}, {"arguments", args}});
    }
    return out;
}

// Output side: generated CONTROL tokens delimit thinking, response, tool calls and values; the same
// spellings produced as ordinary tokens stay in reasoning, content or argument values.
static void check_kimi_k3_output(const llama_model * model, const llama_vocab * vocab) {
    server_chat_params options{};
    options.use_jinja = true;
    options.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    options.chat_template_kwargs["thinking_effort"] = "\"low\"";
    options.tmpls = common_chat_templates_init(model, "");
    const auto & templates = options.tmpls;
    common_chat_templates_inputs in;
    common_chat_msg user; user.role = "user"; user.content = "Synthetic parser check.";
    in.messages.push_back(user); in.use_jinja = true; in.enable_thinking = true;
    in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    in.chat_template_kwargs["thinking_effort"] = "\"low\"";
    const auto rendered = common_chat_templates_apply(templates.get(), in);
    common_chat_parser_params pp(rendered);
    pp.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    pp.parser.load(rendered.parser);
    pp.set_vocab(vocab);
    require(!pp.parser.empty(), "Kimi K3 parser not constructed");

    const std::string boundary = "<|close|>think<|sep|><|open|>response<|sep|>";
    const std::string ending = "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>";
    struct testcase {
        std::string name, reasoning, content;
        std::optional<bool> request_thinking = std::nullopt;
    };
    const std::vector<testcase> cases = {
        {"ordinary", "Synthetic reasoning.", "Synthetic response."},
        {"close-spelling", "Synthetic reasoning.", "Literal A <|close|> B."},
        {"response-delimiter", "Synthetic reasoning.", "Literal A <|close|>response<|sep|> B."},
        {"repeated-delimiter", "Synthetic reasoning.", "A <|close|>response<|sep|> B <|close|>response<|sep|> C."},
        {"reasoning-delimiter", "Reason A <|close|>think<|sep|> B.", "Synthetic response."},
        {"utf8-delimiter", "Synthetic reasoning 冰.", "冰 A <|close|>response<|sep|> μ B."},
        {"all-marker-spellings", "A <|open|>response<|sep|> B <|close|>think<|sep|> C.",
            "A <|open|>think<|sep|> B <|close|>message<|sep|><|end_of_msg|> C."},
        {"literal-tail", "Synthetic reasoning.", "Literal A <|close|>response<|sep|>"},
        {"partial-literal-tail", "Synthetic reasoning.", "Literal A <|cl"},
        {"request-disables-thinking", "", "Synthetic response.", false},
        {"request-enables-thinking", "Synthetic reasoning.", "Synthetic response.", true},
    };
    size_t checked = 0;
    for (const auto & item : cases) {
        const bool thinking = item.request_thinking.value_or(true);
        // A request's template kwargs choose the channel the template opens, against the server default.
        auto parser_for = [&](bool stream) {
            if (!item.request_thinking.has_value()) return pp;
            options.enable_thinking = !thinking;
            json body = {{"messages", json::array({{{"role", "user"}, {"content", user.content}}})},
                         {"stream", stream}, {"chat_template_kwargs", {{"thinking", thinking}}}};
            std::vector<raw_buffer> files;
            const auto request = oaicompat_chat_params_parse(body, options, files);
            common_params base;
            base.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
            auto task = server_task::params_from_json_cmpl(vocab, base, 2048, {}, request);
            require(task.stream == stream, "stream flag changed");
            require(string_ends_with(task.chat_parser_params.generation_prompt,
                                     thinking ? "<|open|>think<|sep|>" : "<|open|>response<|sep|>"),
                    "template ignored request thinking mode");
            return task.chat_parser_params;
        };
        std::vector<std::pair<std::string, bool>> segments;
        if (thinking) {
            segments = {{item.reasoning, false}, {boundary, true}};
        }
        segments.push_back({item.content, false});
        segments.push_back({ending, true});
        const auto generated = generate(vocab, segments);
        require(generated.source.controls.size() == (thinking ? 9u : 5u), item.name + ": expected Kimi K3 protocol CONTROL IDs");
        for (const bool return_tokens : {false, true}) {
            for (int mode = 0; mode < 4; ++mode) {
                const std::string label = item.name + "/mode=" + std::to_string(mode) + "/tokens=" + std::to_string(return_tokens);
                const auto result = deliver(parser_for(mode != 0), generated, mode, return_tokens);
                require(result.final_msg.content == item.content && result.final_msg.reasoning_content == item.reasoning,
                        label + ": incorrect final channels");
                require(result.wire.content == item.content && result.wire.reasoning_content == item.reasoning,
                        label + ": incorrect stream reconstruction");
                require(result.stop == STOP_TYPE_EOS, label + ": parser changed stop reason");
                ++checked;
            }
        }
        common_chat_parser_params raw;
        raw.set_vocab(vocab);
        const auto unparsed = common_chat_parse(generated.text, false, raw, &generated.source);
        require(unparsed.content == generated.text && unparsed.reasoning_content.empty(), "raw content contract changed");
    }

    common_chat_templates_inputs tool_in = in;
    tool_in.tools = {{"web_search", "Search the web.",
        R"({"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer"},"R&D":{"type":"string"}},"required":["query"]})"}};
    tool_in.parallel_tool_calls = true;
    const auto tool_rendered = common_chat_templates_apply(templates.get(), tool_in);
    require(tool_rendered.prompt.find("tool-declare") != std::string::npos, "tool declaration missing from prompt");
    common_chat_parser_params tool_pp(tool_rendered);
    tool_pp.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    tool_pp.parser.load(tool_rendered.parser);
    tool_pp.set_vocab(vocab);
    tool_pp.parse_tool_calls = true;

    const std::string reasoning = "Need a search.";
    const std::string opened = "<|close|>think<|sep|><|open|>response<|sep|>";
    const std::string tools_open = "<|close|>response<|sep|><|open|>tools<|sep|>";
    const std::string call1 = "<|open|>call tool=\"web_search\" index=\"1\"<|sep|>";
    const std::string call2 = "<|open|>call tool=\"web_search\" index=\"2\"<|sep|>";
    const std::string query = "<|open|>argument key=\"query\" type=\"string\"<|sep|>";
    const std::string arg_end = "<|close|>argument<|sep|>";
    const std::string call_end = "<|close|>call<|sep|>";
    const std::string tail = "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>";
    auto call = [](const std::string & query_text) {
        return json{{"name", "web_search"}, {"arguments", {{"query", query_text}}}};
    };
    const std::string literal_value = "A <|close|>argument<|sep|> B <|close|>call<|sep|> C";
    const std::string json_value = "{\"query\":\"a \\\"b\\\" <|close|>json<|sep|> c\"}";
    struct tool_case {
        std::string name;
        std::vector<std::pair<std::string, bool>> segments;
        std::string content;
        json calls;
        bool parallel = true;
    };
    const std::vector<tool_case> tool_cases = {
        {"tagged-string", {{opened + tools_open + call1 + query, true}, {"Kimi K3 发布", false},
            {arg_end + call_end + tail, true}}, "", json::array({call("Kimi K3 发布")})},
        {"escaped-key-raw-value", {{opened + tools_open + call1 +
            "<|open|>argument key=\"R&amp;D\" type=\"string\"<|sep|>", true}, {"  a &amp; b  ", false},
            {arg_end + call_end + tail, true}}, "",
            json::array({{{"name", "web_search"}, {"arguments", {{"R&D", "  a &amp; b  "}}}}})},
        {"tagged-literal-markers", {{opened + tools_open + call1 + query, true}, {literal_value, false},
            {arg_end + call_end + tail, true}}, "", json::array({call(literal_value)})},
        {"typed-number", {{opened + tools_open + call1 + query, true}, {"Kimi", false},
            {arg_end + "<|open|>argument key=\"max_results\" type=\"number\"<|sep|>", true}, {"3", false},
            {arg_end + call_end + tail, true}}, "",
            json::array({{{"name", "web_search"}, {"arguments", {{"query", "Kimi"}, {"max_results", 3}}}}})},
        {"json-block-literal", {{opened + tools_open + call1 + "<|open|>json type=\"object\"<|sep|>", true},
            {json_value, false}, {"<|close|>json<|sep|>" + call_end + tail, true}}, "",
            json::array({call("a \"b\" <|close|>json<|sep|> c")})},
        {"parallel-calls", {{opened + tools_open + call1 + query, true}, {"A", false},
            {arg_end + call_end + call2 + query, true}, {"B", false}, {arg_end + call_end + tail, true}}, "",
            json::array({call("A"), call("B")})},
        {"single-call-limit", {{opened + tools_open + call1 + query, true}, {"A", false},
            {arg_end + call_end + call2 + query, true}, {"B", false}, {arg_end + call_end + tail, true}}, "",
            json::array({call("A")}), false},
        {"content-then-call", {{opened, true}, {"我先搜索一下。", false}, {tools_open + call1 + query, true},
            {"天气", false}, {arg_end + call_end + tail, true}}, "我先搜索一下。", json::array({call("天气")})},
        {"content-literal-tools-marker", {{opened, true}, {"字面 <|open|>tools<|sep|> 标记", false},
            {"<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>", true}},
            "字面 <|open|>tools<|sep|> 标记", json::array()},
    };
    size_t tool_checked = 0;
    for (const auto & item : tool_cases) {
        auto params = tool_pp;
        if (!item.parallel) {
            auto single = tool_in;
            single.parallel_tool_calls = false;
            params.parser.load(common_chat_templates_apply(templates.get(), single).parser);
        }
        std::vector<std::pair<std::string, bool>> segments = {{reasoning, false}};
        segments.insert(segments.end(), item.segments.begin(), item.segments.end());
        const auto generated = generate(vocab, segments);
        for (int mode : {0, 1}) {
            const std::string label = item.name + "/mode=" + std::to_string(mode);
            const auto result = deliver(params, generated, mode, false);
            require(result.final_msg.content == item.content && result.final_msg.reasoning_content == reasoning &&
                    calls_json(result.final_msg) == item.calls, label + ": incorrect final tool section");
            if (mode != 0) {
                require(result.wire.content == item.content && calls_json(result.wire) == item.calls,
                        label + ": incorrect streamed tool section");
            }
            ++tool_checked;
        }
    }

    // Required calls: the grammar the sampler applies admits a call and no immediate stop, and
    // allows a second call only when parallel calls are on.
    for (bool parallel : {false, true}) {
        auto required_in = tool_in;
        required_in.parallel_tool_calls = parallel;
        required_in.tool_choice = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        const auto required = common_chat_templates_apply(templates.get(), required_in);
        require(!required.grammar.empty() && !required.grammar_lazy, "missing required grammar");
        llama_sampler_ptr grammar(llama_sampler_init_grammar(vocab, required.grammar.c_str(), "root"));
        require(bool(grammar), "required grammar did not compile");
        auto allowed = [&](llama_token id) {
            llama_token_data token = {id, 0, 0};
            llama_token_data_array data = {&token, 1, -1, false};
            llama_sampler_apply(grammar.get(), &data);
            return std::isfinite(token.logit);
        };
        auto feed = [&](const std::string & text) {
            for (auto id : common_tokenize(vocab, text, false, true)) {
                if (!allowed(id)) return false;
                llama_sampler_accept(grammar.get(), id);
            }
            return true;
        };
        require(feed(required.generation_prompt), "generation prompt rejected");
        require(!allowed(llama_vocab_eos(vocab)), "required request accepted immediate stop");
        require(feed(opened + tools_open + call1 + query + "abc" + arg_end + call_end), "required call rejected");
        llama_sampler_ptr after_one(llama_sampler_clone(grammar.get()));
        require(feed(call2 + query + "b" + arg_end + call_end) == parallel, "wrong call limit");
        grammar.swap(after_one);
        require(feed(tail.substr(0, tail.find("<|end_of_msg|>"))) && allowed(llama_vocab_eos(vocab)),
                "cannot stop after a completed call");
    }
    std::cout << "KIMI_K3_OUTPUT_PASS cases=" << checked << " tool_cases=" << tool_checked << '\n';
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const fs::path dir = fs::temp_directory_path() /
        ("inferssd-control-token-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    int status = 0;
    try {
        for (int i = 1; i < argc; ++i) check_vocabulary(argv[i]);
        fs::create_directories(dir);
        const fs::path kimi = dir / "kimi-k3-vocab.gguf";
        write_kimi_k3_vocabulary(kimi);
        check_vocabulary(kimi.string().c_str());
        llama_model_ptr model = load_vocabulary(kimi.string().c_str());
        const auto * vocab = llama_model_get_vocab(model.get());
        check_kimi_k3_tool_requests(model.get(), vocab);
        check_kimi_k3_output(model.get(), vocab);
    } catch (const std::exception & error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        status = 1;
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    return status;
}
