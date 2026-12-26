#include "chat-templates.h"
#include "../chat-peg-parser.h"
#include "../common.h"
#include "../json-schema-to-grammar.h"
#include "../log.h"
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace inferssd { namespace chat {
bool is_inkling_template(const std::string & src) {
    return src.find("<|message_user|>") != std::string::npos &&
           src.find("<|content_thinking|>") != std::string::npos;
}

bool is_hy_v4_template(const std::string & src) {
    return src.find("<｜hy_start") != std::string::npos &&
           src.find("reasoning_effort") != std::string::npos &&
           src.find("no_think") != std::string::npos;
}

void configure_muse_caps(common_chat_template * default_template, common_chat_template * tool_use_template) {
    for (auto * tmpl : { default_template, tool_use_template }) {
        if (!tmpl) {
            continue;
        }
        if (((tmpl->source().find("to=commentary") != std::string::npos ||
                tmpl->source().find("<atem:function_calls>") != std::string::npos) &&
                tmpl->source().find("<|eom|>") != std::string::npos) ||
            is_inkling_template(tmpl->source())) {
            // Macro-heavy Muse and Inkling templates defeat this fork's dynamic capability
            // probe. Both require parsed object tool-call arguments and preserve reasoning.
            auto & caps = tmpl->caps;
            caps.supports_string_content = caps.supports_typed_content = true;
            caps.supports_tools = caps.supports_tool_calls = caps.supports_parallel_tool_calls = true;
            caps.supports_system_role = caps.supports_preserve_reasoning = caps.supports_object_arguments = true;
        }
    }
}

void keep_history_stable(const std::string & source, json & extra_context) {
    // A template that takes preserve_thinking (Qwen3.6) or preserved_thinking (Hy4) and is not given it writes the
    // <think> block only of the assistant messages after the last user message, an empty one included. The next user
    // message then changes how every earlier assistant message of the turn renders, and the prompt cache, which
    // matches a token prefix, re-reads the whole turn. Given true, each assistant message renders the same wherever it
    // stands: its own reasoning_content in the block, an empty block for none. Qwen3.8 templates already default to this.
    if (source.find("preserve_thinking") != std::string::npos) {
        extra_context["preserve_thinking"] = true;
    }
    if (source.find("preserved_thinking") != std::string::npos) {
        extra_context["preserved_thinking"] = true;
    }
}

bool normalize_qwen4_reasoning_effort(std::string & source) {
    // Qwen4's embedded Jinja template emits "Reasoning effort is set to <effort>." at byte 0 of the first system
    // block, ahead of # Tools and all leading system/developer instructions. Changing effort (e.g. high -> low/off)
    // invalidates the entire 10k-50k token shared prefix. Moving the directive into its own system block right
    // before the first non-system message keeps tools and leading system/developer prompts in their original order
    // and identical across all reasoning_effort levels, while remaining byte-identical when no tools/system precede user.
    static constexpr std::string_view k_anchor_header =
        "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}\n"
        "{%- if tools -%}\n"
        "    {{- '\\n\\n' -}}\n"
        "    {{- render_tools(tools) -}}\n"
        "{%- endif -%}\n"
        "{{- '<|im_end|>\\n' -}}";
    static constexpr std::string_view k_replace_header =
        "{%- if tools -%}\n"
        "    {{- '<|im_start|>system\\n' -}}\n"
        "    {{- render_tools(tools) -}}\n"
        "    {{- '<|im_end|>\\n' -}}\n"
        "{%- endif -%}";

    static constexpr std::string_view k_anchor_loop =
        "{%- for message in messages -%}\n"
        "    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}";
    static constexpr std::string_view k_replace_loop =
        "{%- set effort_ns = namespace(emitted=false) -%}\n"
        "{%- for message in messages -%}\n"
        "    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}\n"
        "    {%- if role != 'system' and not effort_ns.emitted -%}\n"
        "        {{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}\n"
        "        {%- set effort_ns.emitted = true -%}\n"
        "    {%- endif -%}";

    static constexpr std::string_view k_anchor_gen =
        "{%- if add_generation_prompt -%}\n"
        "    {{- '<|im_start|>assistant\\n' -}}";
    static constexpr std::string_view k_replace_gen =
        "{%- if add_generation_prompt -%}\n"
        "    {%- if not effort_ns.emitted -%}\n"
        "        {{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}\n"
        "        {%- set effort_ns.emitted = true -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|im_start|>assistant\\n' -}}";

    const size_t p_header = source.find(k_anchor_header);
    if (p_header == std::string::npos || source.find(k_anchor_header, p_header + 1) != std::string::npos) {
        return false;
    }
    const size_t p_loop = source.find(k_anchor_loop);
    if (p_loop == std::string::npos || p_loop <= p_header || source.find(k_anchor_loop, p_loop + 1) != std::string::npos) {
        return false;
    }
    const size_t p_gen = source.find(k_anchor_gen);
    if (p_gen == std::string::npos || p_gen <= p_loop || source.find(k_anchor_gen, p_gen + 1) != std::string::npos) {
        return false;
    }

    // Apply from back to front so earlier offsets remain valid.
    source.replace(p_gen,    k_anchor_gen.size(),    k_replace_gen);
    source.replace(p_loop,   k_anchor_loop.size(),   k_replace_loop);
    source.replace(p_header, k_anchor_header.size(), k_replace_header);
    LOG_INF("%s: normalized Qwen4 reasoning_effort placement for cross-effort prefix reuse\n", __func__);
    return true;
}

bool is_deepseek_v41_template(const std::string & src) {
    return src.find("<｜DSML｜ calls>") != std::string::npos;
}

void deepseek_v41_media(const std::vector<common_chat_msg> & msgs, json & messages) {
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto & parts = msgs[i].content_parts;
        if (std::none_of(parts.begin(), parts.end(), [](const common_chat_msg_content_part & part) {
                return part.type == "media_marker";
            })) {
            continue;
        }
        json blocks = json::array();
        for (const auto & part : parts) {
            if (part.type == "text" || part.type == "media_marker") {
                blocks.push_back({ { "type", "text" }, { "text", part.text } });
            }
        }
        messages.at(i)["content"] = std::move(blocks);
    }
}

// DeepSeek DSML tool calls. V3.2 writes <｜DSML｜function_calls>, <｜DSML｜invoke and <｜DSML｜parameter; V4.1 (v41)
// names the block " calls" and puts a space before every tag name: <｜DSML｜ calls>, <｜DSML｜ invoke, <｜DSML｜ parameter.
common_chat_params deepseek(const common_chat_template &    tmpl,
                                                                 const autoparser::generation_params & inputs,
                                                                 bool                                  v41, services shared) {
    const auto common_chat_template_direct_apply_impl = shared.apply;
    const auto foreach_function = shared.functions;
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt, &data.prompt_input_spans);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;
    data.thinking_start_tag = "<think>";
    data.thinking_end_tag   = "</think>";
    data.preserved_tokens  = {
        "｜DSML｜",
        "<think>",
        "</think>",
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    const std::string DSML         = "｜DSML｜";
    const std::string THINK_START  = "<think>";
    const std::string THINK_END    = "</think>";
    const std::string CALLS_TAG    = v41 ? " calls" : "function_calls";
    const std::string INVOKE_TAG   = v41 ? " invoke" : "invoke";
    const std::string PARAM_TAG    = v41 ? " parameter" : "parameter";
    const std::string FC_START     = "<" + DSML + CALLS_TAG + ">";
    const std::string FC_END       = "</" + DSML + CALLS_TAG + ">";
    const std::string INVOKE_START = "<" + DSML + INVOKE_TAG;
    const std::string INVOKE_END   = "</" + DSML + INVOKE_TAG + ">";
    const std::string PARAM_START  = "<" + DSML + PARAM_TAG;
    const std::string PARAM_END    = "</" + DSML + PARAM_TAG + ">";

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.prefix(inputs.generation_prompt, THINK_START);
        auto end = p.end();

        auto reasoning = p.eps();
        if (extract_reasoning && inputs.enable_thinking) {
            reasoning = p.optional(THINK_START + p.reasoning(p.until(THINK_END)) + THINK_END);
        } else if (extract_reasoning) {
            // Thinking disabled but reasoning extraction requested: the generation prompt
            // contains an empty <think></think> pair that must still be consumed.
            reasoning = p.optional(p.literal(THINK_START) + p.until(THINK_END) + p.literal(THINK_END));
        }

        if (has_response_format) {
            auto response_format = p.rule("response-format",
                p.literal("```json") + p.space() +
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)) +
                p.space() + p.literal("```"));
            return generation_prompt + reasoning + response_format + end;
        }

        if (!has_tools || inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE) {
            return generation_prompt + reasoning + p.content(p.rest()) + end;
        }

        auto tool_choice = p.choice();
        foreach_function(inputs.tools, [&](const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            auto params   = function.contains("parameters") ? function.at("parameters") : json::object();
            const auto & props    = params.contains("properties") ? params.at("properties") : json::object();

            std::set<std::string> required;
            if (params.contains("required")) {
                params.at("required").get_to(required);
            }

            auto schema_info = common_schema_info();
            schema_info.resolve_refs(params);

            std::vector<common_peg_parser> required_parsers;
            std::vector<common_peg_parser> optional_parsers;
            for (const auto & [param_name, param_schema] : props.items()) {
                bool is_required = required.find(param_name) != required.end();
                bool is_string   = schema_info.resolves_to_string(param_schema);

                auto arg = p.tool_arg(
                    p.tool_arg_open(
                        p.literal(PARAM_START + " name=\"") +
                        p.tool_arg_name(p.literal(param_name)) +
                        p.literal("\" string=\"" + std::string(is_string ? "true" : "false") + "\">")) +
                    (is_string
                         ? (v41 ? p.tool_arg_raw_string_value(p.until(PARAM_END)) : p.tool_arg_string_value(p.until(PARAM_END)))
                         : p.tool_arg_json_value(p.schema(p.json(),
                                                          "tool-" + name + "-arg-" + param_name + "-schema",
                                                          param_schema, false))) +
                    p.tool_arg_close(p.literal(PARAM_END)));

                auto named_arg = p.rule("tool-" + name + "-arg-" + param_name, arg);
                if (is_required) {
                    required_parsers.push_back(named_arg);
                } else {
                    optional_parsers.push_back(named_arg);
                }
            }

            common_peg_parser args_seq = p.eps();
            for (size_t i = 0; i < required_parsers.size(); i++) {
                if (i > 0) {
                    args_seq = args_seq + p.space();
                }
                args_seq = args_seq + required_parsers[i];
            }

            if (!optional_parsers.empty()) {
                common_peg_parser any_opt = p.choice();
                for (const auto & opt : optional_parsers) {
                    any_opt |= opt;
                }
                args_seq = args_seq + p.repeat(p.space() + any_opt, 0, -1);
            }

            common_peg_parser invoke_body = args_seq;
            auto func_parser = p.tool(
                p.tool_open(p.literal(INVOKE_START + " name=\"") +
                            p.tool_name(p.literal(name)) + p.literal("\">\n")) +
                invoke_body + p.space() +
                p.tool_close(p.literal(INVOKE_END)));

            tool_choice |= p.rule("tool-" + name, func_parser);
        });

        auto require_tools = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;

        common_peg_parser tool_calls = p.eps();
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice +
                p.zero_or_more(p.space() + tool_choice) + p.space() + p.literal(FC_END));
        } else {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice + p.space() + p.literal(FC_END));
        }

        if (!require_tools) {
            tool_calls = p.optional(tool_calls);
        }

        // V4.1 writes the block after "\n\n", which its own parser counts as part of the start marker. Leaving it out
        // of the content keeps a re-rendered turn identical to the generated one, and holding it back while streaming
        // keeps streamed content from ending in newlines that turn out to precede a tool call.
        auto content_before_tools = v41
            ? p.content(p.until_one_of({ "\n\n" + FC_START, FC_START })) + p.optional(p.literal("\n\n"))
            : p.content(p.until(FC_START));
        return generation_prompt + reasoning + content_before_tools + tool_calls + end;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = !(has_response_format || (has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED));
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            foreach_function(inputs.tools, [&](const json & tool) {
                const auto & function = tool.at("function");
                auto         schema   = function.contains("parameters") ? function.at("parameters") : json::object();
                builder.resolve_refs(schema);
            });
            if (has_response_format) {
                auto schema = inputs.json_schema;
                builder.resolve_refs(schema);
            }
            parser.build_grammar(builder, data.grammar_lazy, inputs.control_tokens);
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, FC_START },
        };
    }

    return data;
}

// An assistant turn is rendered as one or more messages, each
// "<|start|>assistant to=<recipient><|message|>{content}{END}" where END is
// <|eom|> (more messages follow) or <|eot|> (end of turn):
//   - chain-of-thought:  to=self, terminated by <|eom|>
//   - user facing aside: to=commentary, terminated by <|eom|>
//   - final answer:      to=user, terminated by <|eot|>
// A commentary message carries content the user sees while the assistant keeps
// working, typically before or between tool calls.
// The generation prompt is just "<|start|>assistant"; the model emits its own
// " to=...<|message|>".
common_chat_params muse(const common_chat_template &          tmpl,
                                                               const autoparser::generation_params & inputs, services shared) {
    const auto common_chat_template_direct_apply_impl = shared.apply;
    const auto foreach_function = shared.functions;
    const auto foreach_parameter = shared.parameters;
    common_chat_params data;

    // Muse always thinks: its template has no switch to turn thinking off, only reasoning_effort.
    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt, &data.prompt_input_spans);
    data.generation_prompt = "<|start|>assistant";
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    data.preserved_tokens = {
        "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
        // ATEM tool-call markup emitted on " to=<tool>" turns.
        "<atem:function_calls>", "<atem:invoke", "<atem:parameter", "</atem:parameter>",
        "</atem:invoke>", "</atem:function_calls>",
    };

    auto extract_reasoning = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    auto has_tools = inputs.tools.is_array() && !inputs.tools.empty();
    // Constrained grammar whenever tools are offered.
    auto include_grammar = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start = p.rule("start", p.literal("<|start|>assistant"));

        if (extract_reasoning) {
            p.rule("analysis", p.literal(" to=self<|message|>") + p.reasoning(p.until("<|eom|>")) + p.literal("<|eom|>"));
        } else {
            p.rule("analysis", p.literal(" to=self<|message|>") + p.content(p.until("<|eom|>")) + p.literal("<|eom|>"));
        }
        auto analysis = p.ref("analysis");

        // Commentary is user facing content emitted mid turn, so it reads as
        // content and always ends on <|eom|>.
        auto preamble = p.rule("preamble", p.literal(" to=commentary<|message|>") +
                                               p.content(p.until("<|eom|>")) + p.literal("<|eom|>"));

        auto aside = p.rule("aside", analysis | preamble);

        auto recipient  = p.optional(p.literal(" to=user"));
        auto final_msg  = p.rule("final", recipient + p.literal("<|message|>") +
                                              p.content(p.until_one_of({ "<|eot|>", "<|eom|>" })));

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto string_value = p.tool_arg_string_value(p.until("</atem:parameter>")) +
                p.tool_arg_close(p.literal("</atem:parameter>"));

            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");

                common_schema_info schema_info;
                auto params = function.value("parameters", json::object());
                schema_info.resolve_refs(params);
                std::vector<common_peg_parser> arg_rules;
                foreach_parameter(function, [&](const std::string & param_name, const json & param_schema, bool) {
                    auto value_parser = p.eps();
                    if (schema_info.resolves_to_string(param_schema)) {
                        value_parser = string_value;
                    } else {
                        value_parser = p.tool_arg_json_value(
                                p.schema(p.json(), "tool-" + name + "-arg-" + param_name + "-schema", param_schema))
                            + p.tool_arg_close(p.literal("</atem:parameter>"));
                    }

                    arg_rules.push_back(p.tool_arg(
                        p.tool_arg_open(p.literal("<atem:parameter name=\"") + p.tool_arg_name(p.literal(param_name)) + p.literal("\">")) +
                        value_parser));
                });

                auto args = p.eps();
                if (!arg_rules.empty()) {
                    args = p.zero_or_more(p.choice(arg_rules) + p.space());
                }

                auto tool_parser = p.tool(
                    p.tool_open(p.literal(" to=") + p.until("<|message|>") +
                                p.literal("<|message|><atem:function_calls>") + p.space() +
                                p.literal("<atem:invoke name=\"") + p.tool_name(p.literal(name)) + p.literal("\">") + p.space())
                    << p.tool_args(args)
                    << p.tool_close(p.literal("</atem:invoke>") + p.space() + p.literal("</atem:function_calls>")));

                tool_choice |= p.rule("tool-" + name, tool_parser);
            });

            auto tool_calls = inputs.parallel_tool_calls
                ? p.trigger_rule("tool-call", tool_choice + p.zero_or_more(p.literal("<|eom|>") + start + tool_choice))
                : p.trigger_rule("tool-call", tool_choice);


            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                return p.zero_or_more(start + aside) + start + tool_calls;
            }
            auto trailing_calls = p.optional(p.literal("<|eom|>") + start + tool_calls);
            return p.zero_or_more(start + aside) + start + (tool_calls | (final_msg + trailing_calls));
        }

        return p.zero_or_more(start + aside) + start + final_msg;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            foreach_function(inputs.tools, [&](const json & tool) {
                auto schema = tool.at("function").value("parameters", json::object());
                builder.resolve_refs(schema);
            });
            parser.build_grammar(builder, data.grammar_lazy, inputs.control_tokens);
        });
        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN,
              "<\\|start\\|>assistant( to=(?!self<\\|message\\|>)(?!commentary<\\|message\\|>)(?!user<\\|message\\|>)[^<]*?<\\|message\\|>)" },
        };
    }

    return data;
}

// Inkling 1 and 2 - the assistant turn is a list of blocks, all closed by <|end_message|>:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
common_chat_params inkling(const common_chat_template &          tmpl,
                           const autoparser::generation_params & inputs,
                           services                              shared) {
    const auto common_chat_template_direct_apply_impl = shared.apply;
    const auto foreach_function = shared.functions;
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt, &data.prompt_input_spans);
    data.generation_prompt = inputs.generation_prompt;
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    const std::string HEADER    = "<|message_model|>";
    const std::string THINK     = "<|content_thinking|>";
    const std::string TEXT      = "<|content_text|>";
    const std::string TOOL_JSON = "<|content_invoke_tool_json|>";
    const std::string END       = "<|end_message|>";
    const std::string END_SAMP  = "<|content_model_end_sampling|>";

    data.preserved_tokens = { HEADER, THINK, TEXT, TOOL_JSON, END, END_SAMP };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto use_tools           = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto header   = p.literal(HEADER);
        auto end      = p.literal(END);
        auto end_samp = p.optional(p.literal(END_SAMP));

        auto think    = p.literal(THINK);
        auto thinking = p.rule("thinking", extract_reasoning ? think + p.reasoning(p.until(END)) + end :
                                                               p.atomic(p.content(think)) + p.content(p.until(END) + end));
        auto text     = p.rule("text", p.literal(TEXT) + p.content(p.until(END)) + end);

        if (has_response_format) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            return p.zero_or_more(header + thinking) + header + p.literal(TEXT) + response_format + end + end_samp;
        }

        auto blocks = p.zero_or_more(header + (thinking | text));

        if (!use_tools) {
            return blocks + end_samp;
        }

        auto tool_choice = p.choice();
        size_t tool_index = 0;
        foreach_function(inputs.tools, [&](const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            auto         schema   = function.value("parameters", json::object());

            auto open = p.tool_name(p.literal(name)) + p.literal(TOOL_JSON) + p.literal("{\"name\":" + json(name).dump() + ",\"args\":");
            auto args = p.tool_args(schema.empty() ? p.json() : p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema));

            tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(p.tool_open(open) + args + p.tool_close(p.literal("}")) + end));
            ++tool_index;
        });

        // tool calls are the last blocks of the turn
        auto calls      = inputs.parallel_tool_calls ? tool_choice + p.zero_or_more(header + tool_choice) : tool_choice;
        auto tool_calls = header + p.trigger_rule("tool-calls", calls);

        if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
            return blocks + tool_calls + end_samp;
        }

        return blocks + p.optional(tool_calls) + end_samp;
    });

    data.parser = parser.save();

    if (has_response_format || use_tools) {
        data.grammar_lazy = !has_response_format && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            foreach_function(inputs.tools, [&](const json & tool) {
                auto schema = tool.at("function").value("parameters", json::object());
                if (!schema.empty()) {
                    builder.resolve_refs(schema);
                }
            });
            if (has_response_format) {
                auto schema = inputs.json_schema;
                builder.resolve_refs(schema);
            }
            parser.build_grammar(builder, data.grammar_lazy, inputs.control_tokens);
        });

        if (data.grammar_lazy) {
            // a header followed by text and not by a content token is a tool call, the grammar starts at the name
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN, "<\\|message_model\\|>([^<])" },
            };
            // Inkling 1: the first header is in the generation prompt, and a lazy grammar does not get the prompt.
            if (!inputs.generation_prompt.empty()) {
                data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL, "[^<]+" });
            }
        }
    }

    return data;
}

std::optional<common_chat_params> inkling_media(const common_chat_templates_inputs & inputs,
        const std::function<common_chat_params(const common_chat_templates_inputs &)> & apply) {
    common_chat_templates_inputs text_inputs = inputs;
    std::vector<std::string> markers;
    for (auto & msg : text_inputs.messages) {
        for (auto & part : msg.content_parts) {
            if (part.type == "media_marker") {
                if (std::find(markers.begin(), markers.end(), part.text) == markers.end()) {
                    markers.push_back(part.text);
                }
                part.type = "text";
            }
        }
    }
    if (markers.empty()) {
        return std::nullopt;
    }

    common_chat_params data = apply(text_inputs);

    const std::string TEXT = "<|content_text|>";
    const std::string END  = "<|end_message|>";
    auto & prompt = data.prompt;
    auto & spans  = data.prompt_input_spans;
    const auto overlaps_input = [&](size_t begin, size_t end) {
        return std::any_of(spans.begin(), spans.end(), [&](const llama_tokenize_input_span & span) {
            return size_t(span.offset) < end && size_t(span.offset) + size_t(span.length) > begin;
        });
    };
    const auto inside_input = [&](size_t begin, size_t end) {
        return std::any_of(spans.begin(), spans.end(), [&](const llama_tokenize_input_span & span) {
            return size_t(span.offset) <= begin && size_t(span.offset) + size_t(span.length) >= end;
        });
    };
    // a block that holds only a marker: <|content_text|>, then the marker from a message, then <|end_message|>
    std::vector<size_t> removed;
    for (size_t pos = prompt.find(TEXT); pos != std::string::npos; pos = prompt.find(TEXT, pos + TEXT.size())) {
        const size_t begin = pos + TEXT.size();
        for (const auto & marker : markers) {
            const size_t end = begin + marker.size();
            if (prompt.compare(begin, marker.size(), marker) == 0 && prompt.compare(end, END.size(), END) == 0 &&
                    inside_input(begin, end) && !overlaps_input(pos, begin) && !overlaps_input(end, end + END.size())) {
                removed.push_back(pos);
                break;
            }
        }
    }
    if (removed.empty()) {
        return data;
    }
    std::string out;
    out.reserve(prompt.size() - removed.size() * TEXT.size());
    size_t copied = 0;
    for (size_t pos : removed) {
        out.append(prompt, copied, pos - copied);
        copied = pos + TEXT.size();
    }
    out.append(prompt, copied, std::string::npos);
    for (auto & span : spans) {
        const size_t n_before = std::upper_bound(removed.begin(), removed.end(), size_t(span.offset)) - removed.begin();
        span.offset -= int32_t(n_before * TEXT.size());
    }
    prompt = std::move(out);
    return data;
}

void cli_media_parts(const common_chat_templates * tmpls, std::vector<common_chat_msg> & msgs,
        const std::string & marker) {
    const std::string src = common_chat_templates_source(tmpls);
    if (marker.empty() || !(is_inkling_template(src) || is_deepseek_v41_template(src))) {
        return;
    }
    for (auto & msg : msgs) {
        if (msg.content.find(marker) == std::string::npos) {
            continue;
        }
        const std::string content = std::move(msg.content);
        msg.content.clear();
        size_t begin = 0;
        for (size_t pos = content.find(marker); pos != std::string::npos; pos = content.find(marker, begin)) {
            if (pos > begin) {
                msg.content_parts.push_back({ "text", content.substr(begin, pos - begin) });
            }
            msg.content_parts.push_back({ "media_marker", marker });
            begin = pos + marker.size();
        }
        if (begin < content.size()) {
            msg.content_parts.push_back({ "text", content.substr(begin) });
        }
    }
}

}} // namespace inferssd::chat
