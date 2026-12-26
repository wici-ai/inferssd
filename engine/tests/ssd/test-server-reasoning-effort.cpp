// Fit each client's effort to the template. Low and minimal turn thinking off on Qwen4 and switch-only models.
// Graded templates otherwise use the highest available effort at or below the request, or their least effort.
// These tests exercise all three request formats on template fixtures without loading a model.
#include "server-chat.h"
#include "server-common.h"
#include "chat.h"
#include "inferssd/chat-templates.h"

#include <cstdio>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & message) {
    if (!ok) { throw std::runtime_error(message); }
}

static std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    require(in.good(), "cannot read " + path + " (the test runs from the engine folder)");
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

struct fixture {
    server_chat_params opt{};

    explicit fixture(const std::string & source) {
        opt.use_jinja          = true;
        opt.prefill_assistant  = true;
        opt.reasoning_format   = COMMON_REASONING_FORMAT_DEEPSEEK;
        opt.force_pure_content = true; // the prompt alone is under test, not a parser for the model's output
        opt.tmpls              = common_chat_templates_init(/* model= */ nullptr, source);
        opt.reasoning          = common_chat_templates_reasoning(opt.tmpls.get());
    }

    std::string prompt_of(json body) const {
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(body, opt, files).at("prompt").get<std::string>();
    }

    // The prompt of a chat-completions request with this reasoning_effort; nullptr sends none.
    std::string prompt(const char * effort) const {
        json body = json::parse(R"({"messages": [{"role": "user", "content": "hi"}]})");
        if (effort) { body["reasoning_effort"] = effort; }
        return prompt_of(body);
    }

    // The prompt of a Responses request with this reasoning.effort; nullptr sends none.
    std::string responses_prompt(const char * effort) const {
        json request = json::parse(R"({"model": "local", "input": "hi", "stream": true})");
        if (effort) { request["reasoning"] = {{"effort", effort}}; }
        return prompt_of(server_chat_convert_responses_to_chatcmpl(request));
    }

    // The prompt of an Anthropic Messages request with this thinking type and output_config.effort; nullptr omits.
    std::string anthropic_prompt(const char * thinking_type, const char * effort) const {
        json request = json::parse(R"({"model": "local", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})");
        if (thinking_type) { request["thinking"] = {{"type", thinking_type}}; }
        if (effort) { request["output_config"] = {{"effort", effort}}; }
        return prompt_of(server_chat_convert_anthropic_to_oai(request));
    }
};

// What the template offers, as /props reports it, for a failure message.
static std::string offer(const fixture & f) {
    if (!f.opt.reasoning) { return " (it does not think)"; }
    return std::string(" (can_turn_off=") + (f.opt.reasoning->can_turn_off ? "true" : "false") + " efforts=[" +
           string_join(f.opt.reasoning->efforts, ",") + "] default=" + f.opt.reasoning->default_effort + ")";
}

static bool offers(const fixture & f, bool can_turn_off, std::vector<std::string> efforts, const std::string & def) {
    if (!f.opt.reasoning || f.opt.reasoning->can_turn_off != can_turn_off || f.opt.reasoning->default_effort != def) {
        return false;
    }
    std::vector<std::string> got = f.opt.reasoning->efforts;
    std::sort(got.begin(), got.end());
    std::sort(efforts.begin(), efforts.end());
    return got == efforts;
}

static const std::string turns =
    "{%- for m in messages -%}<|{{ m.role }}|>{{ m.content }}<|end|>{%- endfor -%}";
// The turns of a template that thinks: an earlier answer keeps its thinking, which is how the engine sees it thinks.
static const std::string thinking_turns =
    "{%- for m in messages -%}<|{{ m.role }}|>"
    "{%- if m.reasoning_content -%}<think>{{ m.reasoning_content }}</think>{%- endif -%}"
    "{{ m.content }}<|end|>{%- endfor -%}";

// Thinks unless enable_thinking turns it off, with no efforts, as Qwen3.6's and Gemma 4's templates do.
static const std::string switch_template = thinking_turns +
    "{%- if add_generation_prompt -%}<|assistant|>"
    "{%- if enable_thinking is defined and not enable_thinking -%}<think></think>{%- else -%}<think>{%- endif -%}"
    "{%- endif -%}";

// Turns thinking off, or thinks at low, medium, high or max, high by default, as DeepSeek-V4.1's template does.
static const std::string graded_template = thinking_turns +
    "{%- if add_generation_prompt -%}<|assistant|>"
    "{%- if enable_thinking is defined and not enable_thinking -%}chat"
    "{%- else -%}{%- set e = reasoning_effort if reasoning_effort is defined else 'high' -%}"
    "{%- if e == 'low' -%}low{%- elif e == 'medium' -%}medium{%- elif e == 'high' -%}high{%- elif e == 'max' -%}max"
    "{%- else -%}{{ raise_exception('bad effort') }}{%- endif -%}<think>"
    "{%- endif -%}"
    "{%- endif -%}";

// Always thinks and takes high or low, high when none is named.
static const std::string always_template = thinking_turns +
    "{%- if add_generation_prompt -%}<|assistant|>"
    "{%- if reasoning_effort is not defined or reasoning_effort == 'high' -%}high<think>"
    "{%- elif reasoning_effort == 'low' -%}low<think>{%- endif -%}"
    "{%- endif -%}";

static void test_switch() {
    const fixture f(switch_template);
    require(offers(f, true, {}, ""), "the switch fixture must offer a switch and no efforts" + offer(f));
    const std::string thinks = f.prompt(nullptr);
    require(string_ends_with(thinks, "<|assistant|><think>"), "no reasoning_effort must think");
    require(string_ends_with(f.prompt("none"), "<|assistant|><think></think>"), "\"none\" must turn thinking off");
    require(f.prompt("minimal") == f.prompt("none") && f.prompt("low") == f.prompt("none"),
            "minimal and low must turn off a switch-only template");
    for (const char * effort : {"on", "medium", "high", "xhigh", "max", "ultra", "persistent", "banana"}) {
        require(f.prompt(effort) == thinks, std::string("\"") + effort + "\" must think as the template does by default");
    }
}

static void test_graded() {
    const fixture f(graded_template);
    require(offers(f, true, {"low", "medium", "high", "max"}, "high"),
            "the graded fixture must turn off and take low, medium, high, max, high by default" + offer(f));
    const auto runs = [&](const char * effort, const std::string & tail) {
        require(string_ends_with(f.prompt(effort), "<|assistant|>" + tail),
                std::string("\"") + (effort ? effort : "(none sent)") + "\" must run as " + tail);
    };
    runs(nullptr, "high<think>");
    runs("on", "high<think>");
    runs("none", "chat");
    runs("minimal", "low<think>");
    runs("low", "low<think>");
    runs("medium", "medium<think>");
    runs("high", "high<think>");
    runs("xhigh", "high<think>");
    runs("max", "max<think>");
    runs("ultra", "max<think>");
    runs("persistent", "max<think>");
    runs("banana", "high<think>");
}

static void test_always() {
    const fixture f(always_template);
    require(offers(f, false, {"high", "low"}, "high"),
            "the always fixture must always think and take high and low, high by default" + offer(f));
    const auto runs = [&](const char * effort, const std::string & tail) {
        require(string_ends_with(f.prompt(effort), "<|assistant|>" + tail),
                std::string("\"") + effort + "\" must run as " + tail);
    };
    runs("on", "high<think>");
    runs("none", "low<think>");     // it cannot turn thinking off: its least
    runs("minimal", "low<think>");  // below its least: its least
    runs("medium", "low<think>");   // its highest not above medium
    runs("xhigh", "high<think>");
    runs("banana", "high<think>");
}

// A template that does not think runs without thinking whatever is asked.
static void test_no_thinking() {
    const fixture f(turns + "{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}");
    require(!f.opt.reasoning, "the plain fixture must not think");
    for (const char * effort : {"none", "on", "low", "xhigh"}) {
        require(f.prompt(effort) == f.prompt(nullptr), std::string("\"") + effort + "\" must run as no effort does");
    }
}

// A Responses request's reasoning.effort becomes the same field.
static void test_responses() {
    const fixture f(graded_template);
    require(f.responses_prompt("on") == f.responses_prompt(nullptr), "reasoning.effort \"on\" must run as no effort does");
    require(string_ends_with(f.responses_prompt("none"), "<|assistant|>chat"), "reasoning.effort \"none\" must turn thinking off");
    require(string_ends_with(f.responses_prompt("xhigh"), "<|assistant|>high<think>"), "reasoning.effort \"xhigh\" must run as high");
}

// Anthropic's thinking and output_config.effort reach the same field. As in Anthropic's API, a request thinks only
// when it asks to: no thinking is thinking off, whatever its output_config says, which is how Claude Code turns
// thinking off for a model it does not know.
static void test_anthropic() {
    const fixture f(graded_template);
    require(string_ends_with(f.anthropic_prompt(nullptr, nullptr), "<|assistant|>chat"), "no thinking must turn thinking off");
    require(string_ends_with(f.anthropic_prompt(nullptr, "high"), "<|assistant|>chat"), "no thinking at an effort must turn thinking off");
    require(string_ends_with(f.anthropic_prompt("disabled", "high"), "<|assistant|>chat"), "thinking disabled must turn thinking off");
    require(string_ends_with(f.anthropic_prompt("adaptive", nullptr), "<|assistant|>high<think>"), "adaptive thinking with no effort must run as the default");
    require(string_ends_with(f.anthropic_prompt("adaptive", "xhigh"), "<|assistant|>high<think>"), "adaptive at xhigh must run as high");
    require(string_ends_with(f.anthropic_prompt("enabled", "low"), "<|assistant|>low<think>"), "enabled at low must run as low");
    require(string_ends_with(f.anthropic_prompt("adaptive", "max"), "<|assistant|>max<think>"), "adaptive at max must run as max");
    // A template that cannot turn thinking off thinks at its least.
    const fixture always(always_template);
    require(string_ends_with(always.anthropic_prompt(nullptr, nullptr), "<|assistant|>low<think>"), "no thinking must take the least effort where thinking cannot be off");
}

// The repository's templates of the models InferSSD runs offer what the mapping assumes.
static void test_model_templates() {
    for (const char * path : {"models/templates/unsloth-Qwen3.6-35B-A3B.jinja", "models/templates/google-gemma-4-31B-it.jinja"}) {
        const fixture f(read_file(path));
        require(offers(f, true, {}, ""), std::string(path) + " must only turn thinking on and off" + offer(f));
        const std::string thinks = f.prompt(nullptr);
        require(f.prompt("none") != thinks, std::string(path) + ": \"none\" must turn thinking off");
        require(f.prompt("minimal") == f.prompt("none") && f.prompt("low") == f.prompt("none"),
                std::string(path) + ": minimal and low must turn thinking off");
        for (const char * effort : {"medium", "xhigh", "max"}) {
            require(f.prompt(effort) == thinks, std::string(path) + ": \"" + effort + "\" must think as by default");
        }
    }
    {
        const fixture f(read_file("models/templates/unsloth-Qwen3.8-Flash-Next.jinja"));
        require(f.prompt("low") != f.prompt("none") && f.prompt("low").find("Keep your thinking brief") != std::string::npos,
                "Qwen3.8 must retain its own low effort despite sharing Qwen4's model architecture");
    }
    // DeepSeek-V4.1 runs the template in its GGUF: unsloth's takes DeepSeek's own efforts, ISTA-DASLab's has no medium.
    for (const bool medium : {true, false}) {
        const std::string name = medium ? "unsloth-DeepSeek-V4.1-Flash-1017" : "ISTA-DASLab-DeepSeek-V4.1-Flash-1017";
        const fixture f(read_file("models/templates/" + name + ".jinja"));
        const std::vector<std::string> efforts =
            medium ? std::vector<std::string>{"low", "medium", "high", "max"} : std::vector<std::string>{"low", "high", "max"};
        require(offers(f, true, efforts, "high"), name + offer(f));
        require(f.prompt("none") != f.prompt(nullptr), name + ": \"none\" must turn thinking off");
        require(f.prompt("minimal") == f.prompt("low"), name + ": minimal must run as low");
        require(medium || f.prompt("medium") == f.prompt("low"), name + ": medium must run as low, the highest below it");
        require(f.prompt("xhigh") == f.prompt("high"), name + ": xhigh must run as high");
        require(f.prompt("ultra") == f.prompt("max"), name + ": ultra must run as max");
        require(f.prompt("on") == f.prompt(nullptr) && f.prompt("high") == f.prompt(nullptr), name + ": high is its default");
    }
    {
        const fixture f(read_file("models/templates/muse-spark.jinja"));
        require(offers(f, false, {"low", "medium", "high", "xhigh"}, "xhigh"), "Muse Spark" + offer(f));
        require(f.prompt("none") == f.prompt("low"), "Muse Spark: \"none\" must run as low, its least");
        require(f.prompt("minimal") == f.prompt("low"), "Muse Spark: minimal must run as low");
        require(f.prompt("max") == f.prompt("xhigh"), "Muse Spark: max must run as xhigh");
        require(f.prompt("on") == f.prompt(nullptr) && f.prompt("xhigh") == f.prompt(nullptr), "Muse Spark: xhigh is its default");
    }
    {
        const fixture f(read_file("models/templates/thinkingmachines-Inkling-2-Mini.jinja"));
        require(offers(f, true, {"minimal", "low", "medium", "high", "xhigh"}, "high"), "Inkling-2-Mini" + offer(f));
        require(f.prompt("none") != f.prompt(nullptr), "Inkling-2-Mini: \"none\" must turn thinking off");
        require(f.prompt("none").find("Thinking effort level: 0<|end_message|>") != std::string::npos, "Inkling-2-Mini: \"none\" must emit effort 0");
        require(f.prompt("low").find("Thinking effort level: 0.2<|end_message|>") != std::string::npos, "Inkling-2-Mini: \"low\" must emit effort 0.2");
        require(f.prompt("max") == f.prompt("xhigh"), "Inkling-2-Mini: max must run as xhigh");
        require(f.prompt("on") == f.prompt(nullptr) && f.prompt("high") == f.prompt(nullptr), "Inkling-2-Mini: high is its default");
    }
}

static const std::string qwen4_template = R"JINJA({%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n<tools>\n' -}}
    {%- for tool in tools -%}
        {{- tool | tojson -}}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>' -}}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n' -}}
    {{- render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<tool_response>' + render_content(message.get('content')) + '</tool_response>' -}}
    {%- elif role == 'assistant' -%}
        {%- set reasoning = message.get('reasoning_content', '') -%}
        {{- '<|im_start|>assistant\n<think>' + reasoning + '</think>' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%})JINJA";

static void test_qwen4_reasoning_effort_normalization() {
    // Non-Qwen4 and partial-anchor templates must be left completely untouched.
    for (const char * path : {"models/templates/unsloth-Qwen3.6-35B-A3B.jinja",
                              "models/templates/unsloth-DeepSeek-V4.1-Flash-1017.jinja",
                              "models/templates/muse-spark.jinja"}) {
        const std::string orig = read_file(path);
        std::string copy = orig;
        require(!inferssd::chat::normalize_qwen4_reasoning_effort(copy) && copy == orig,
                std::string(path) + " must not be modified by Qwen4 normalization");
    }
    {
        std::string partial = qwen4_template;
        const size_t pos = partial.find("{%- if add_generation_prompt -%}");
        require(pos != std::string::npos, "fixture must contain generation anchor");
        partial.erase(pos);
        const std::string before = partial;
        require(!inferssd::chat::normalize_qwen4_reasoning_effort(partial) && partial == before,
                "partial Qwen4 anchor match must leave source untouched");
    }

    std::string normalized = qwen4_template;
    require(inferssd::chat::normalize_qwen4_reasoning_effort(normalized),
            "Qwen4 template must be normalized");
    const std::string once = normalized;
    require(!inferssd::chat::normalize_qwen4_reasoning_effort(normalized) && normalized == once,
            "Qwen4 normalization must be idempotent");

    const fixture raw(qwen4_template);
    const fixture norm(normalized);

    // /props reasoning detection must remain identical.
    require(offers(raw,  true, {"xhigh", "high", "low"}, "high"), "raw Qwen4" + offer(raw));
    require(offers(norm, true, {"xhigh", "high", "low"}, "high"), "normalized Qwen4" + offer(norm));
    for (const char * effort : {"low", "minimal", "none"}) {
        require(norm.prompt(effort) == norm.prompt("none"), "Qwen4 chat completions must close reasoning at low effort");
        require(norm.responses_prompt(effort) == norm.responses_prompt("none"), "Qwen4 Responses must close reasoning at low effort");
        for (const char * mode : {"enabled", "adaptive"}) {
            require(norm.anthropic_prompt(mode, effort) == norm.anthropic_prompt("disabled", "high"),
                    "Qwen4 Messages must close reasoning at low effort");
        }
    }
    require(norm.anthropic_prompt("adaptive", nullptr) == norm.anthropic_prompt("adaptive", "high"),
            "Qwen4 adaptive without an effort must keep the model's default");
    require(string_ends_with(norm.responses_prompt("high"), "<|im_start|>assistant\n<think>"),
            "Qwen4 high effort must leave reasoning open");
    require(norm.prompt("medium").find("Reasoning effort is set to low.") != std::string::npos,
            "Qwen4 medium must keep its existing fallback to light thinking");
    json explicit_off = json::parse(R"({
        "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": false}
    })");
    require(norm.prompt_of(explicit_off) == norm.prompt("none"), "a request's explicit thinking switch must take precedence");
    fixture configured(normalized);
    configured.opt.chat_template_kwargs["reasoning_effort"] = "\"high\"";
    require(configured.prompt("low") == norm.prompt("none"), "server default effort must not conflict with low");
    configured.opt.chat_template_kwargs["enable_thinking"] = "false";
    json native = explicit_off;
    for (const char * effort : {"low", "minimal"}) {
        native["reasoning_effort"] = effort;
        native["chat_template_kwargs"] = {{"reasoning_effort", "high"}};
        require(configured.prompt_of(native) == norm.prompt("high"), "explicit native high must enable thinking");
        native["chat_template_kwargs"]["reasoning_effort"] = "low";
        require(configured.prompt_of(native) == norm.prompt("medium"), "explicit native low must keep light thinking");
    }
    native["reasoning_effort"] = "high";
    native["chat_template_kwargs"]["reasoning_effort"] = "off";
    require(norm.prompt_of(native) == norm.prompt("none"), "explicit native off must disable thinking");

    // User-only (no tools, no system) must be byte-for-byte identical across all efforts.
    for (const char * effort : {static_cast<const char *>(nullptr), "none", "low", "high", "xhigh"}) {
        require(norm.prompt(effort) == raw.prompt(effort),
                std::string("user-only Qwen4 prompt must match raw template for effort=") + (effort ? effort : "(default)"));
    }

    // With tools + developer/system prompts, all efforts must share the exact same prefix up to
    // right before "Reasoning effort is set to <effort>.", and shared_prefix_chars must land there.
    const json base_req = json::parse(R"({
        "tools": [{"type": "function", "function": {"name": "exec", "description": "run", "parameters": {"type": "object", "properties": {}}}}],
        "messages": [
            {"role": "developer", "content": "App instructions."},
            {"role": "system", "content": "Project environment."},
            {"role": "user", "content": "Hello"}
        ]
    })");
    const auto parse_effort = [&](const char * effort, bool pinned = false) {
        json req = base_req;
        if (effort) { req["reasoning_effort"] = effort; }
        if (pinned) { req[SERVER_PINNED_PREFIX] = true; }
        std::vector<raw_buffer> files;
        return oaicompat_chat_params_parse(req, norm.opt, files);
    };

    const json r_high  = parse_effort("high");
    const json r_low   = parse_effort("low");
    const json r_xhigh = parse_effort("xhigh");
    const json r_off   = parse_effort("none");

    const size_t shared_chars = r_high.at("shared_prefix_chars").get<size_t>();
    const std::string p_high  = r_high.at("prompt").get<std::string>();
    const std::string p_low   = r_low.at("prompt").get<std::string>();
    const std::string p_xhigh = r_xhigh.at("prompt").get<std::string>();
    const std::string p_off   = r_off.at("prompt").get<std::string>();

    require(shared_chars > 0, "normalized Qwen4 must report a non-empty shared_prefix_chars");
    require(r_low.at("shared_prefix_chars").get<size_t>() == shared_chars &&
            r_xhigh.at("shared_prefix_chars").get<size_t>() == shared_chars &&
            r_off.at("shared_prefix_chars").get<size_t>() == shared_chars,
            "shared_prefix_chars must be identical across all reasoning efforts");
    const std::string shared_prefix = p_high.substr(0, shared_chars);
    require(shared_prefix.find("# Tools") != std::string::npos &&
            shared_prefix.find("App instructions.") != std::string::npos &&
            shared_prefix.find("Project environment.") != std::string::npos &&
            shared_prefix.find("Reasoning effort is set to") == std::string::npos,
            "shared prefix must cover tools and leading system/developer blocks without reasoning effort");
    require(shared_prefix.find("# Tools") < shared_prefix.find("App instructions."),
            "tools must stay before leading developer/system instructions");
    require(p_low.substr(0, shared_chars) == shared_prefix &&
            p_xhigh.substr(0, shared_chars) == shared_prefix &&
            p_off.substr(0, shared_chars) == shared_prefix,
            "all efforts must share byte-identical prefix before reasoning effort directive");
    require(p_high.find("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n", shared_chars) == shared_chars,
            "reasoning effort directive must immediately precede the first user turn");
    require(p_low == p_off, "Qwen4 low must produce the exact off prompt with tools and a shared prefix");
    const json pinned = parse_effort("low", true);
    require(pinned.at("prompt") == p_off && pinned.at("prefix_splice").at("system_end_chars") == shared_chars,
            "requesting a pinned prefix must keep the off directive outside the shared system prefix");
    require(p_off.find("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", shared_chars) == shared_chars &&
            string_ends_with(p_off, "<|im_start|>assistant\n<think></think>"),
            "none effort must set effort=off and close think tag");

    // Multi-turn with mid-conversation system message must emit the directive exactly once.
    const json multi = json::parse(R"({
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": "Top system."},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Reply 1"},
            {"role": "system", "content": "Mid system."},
            {"role": "user", "content": "Turn 2"}
        ]
    })");
    const std::string p_multi = norm.prompt_of(multi);
    const std::string marker = "Reasoning effort is set to off.";
    const size_t first_marker = p_multi.find(marker);
    require(first_marker != std::string::npos && p_multi.find(marker, first_marker + 1) == std::string::npos,
            "reasoning effort directive must be emitted exactly once in multi-turn conversations");

    const json replay = json::parse(R"({
        "model": "inferssd", "max_tokens": 128, "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
        "messages": [
            {"role": "user", "content": "Check the result"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "earlier thinking"},
                {"type": "tool_use", "id": "call1", "name": "Read", "input": {}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call1", "content": "tool evidence"}]}
        ]
    })");
    const std::string p_replay = norm.prompt_of(server_chat_convert_anthropic_to_oai(replay));
    require(p_replay.find("<think>earlier thinking</think>") != std::string::npos &&
            p_replay.find("tool evidence") != std::string::npos &&
            string_ends_with(p_replay, "<|im_start|>assistant\n<think></think>"),
            "low must close the new generation while preserving replayed thinking and tool results");

    // System-only with add_generation_prompt=true must still emit the directive before assistant;
    // with add_generation_prompt=false (prefix probe) it must omit it.
    common_chat_templates_inputs sys_only;
    common_chat_msg sys_msg;
    sys_msg.role = "system";
    sys_msg.content = "Only system.";
    sys_only.messages = { sys_msg };
    sys_only.use_jinja = true;
    sys_only.add_generation_prompt = true;
    const std::string p_sys_gen = common_chat_templates_apply(norm.opt.tmpls.get(), sys_only).prompt;
    require(p_sys_gen.find("<|im_start|>system\nOnly system.<|im_end|>\n<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>assistant\n<think>") == 0,
            "system-only prompt with add_generation_prompt=true must emit directive before assistant");
    sys_only.add_generation_prompt = false;
    const std::string p_sys_probe = common_chat_templates_apply(norm.opt.tmpls.get(), sys_only).prompt;
    require(p_sys_probe == "<|im_start|>system\nOnly system.<|im_end|>\n",
            "system-only prompt with add_generation_prompt=false must omit directive for prefix probing");
}

static void test_hy_v4_flash_reasoning_effort() {
    const auto make_hy4_template = [](const std::string & allowed) {
        return std::string(R"JINJA({%- set HYTK = ':6124c78e' -%}
{%- if not reasoning_effort is defined -%}{%- set reasoning_effort = 'high' -%}
{%- elif reasoning_effort not in )JINJA") + allowed + R"JINJA( -%}{{- raise_exception('bad effort') -}}{%- endif -%}
{{- '<｜hy_start' ~ HYTK ~ '｜>system<｜hy_middle' ~ HYTK ~ '｜><｜reasoning_mode' ~ HYTK ~ '｜>reasoning_effort:' ~ reasoning_effort ~ '<｜hy_end' ~ HYTK ~ '｜>' -}}
{%- for m in messages -%}
    {{- '<｜hy_start' ~ HYTK ~ '｜>' ~ m.role ~ '<｜hy_middle' ~ HYTK ~ '｜>' -}}
    {%- if m.role == 'assistant' -%}
        {{- '<think' ~ HYTK ~ '>' ~ (m.reasoning_content if m.reasoning_content is defined and m.reasoning_content and reasoning_effort != 'no_think' else '') ~ '</think' ~ HYTK ~ '>' ~ m.content -}}
    {%- else -%}
        {{- m.content -}}
    {%- endif -%}
    {{- '<｜hy_end' ~ HYTK ~ '｜>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<｜hy_start' ~ HYTK ~ '｜>assistant<｜hy_middle' ~ HYTK ~ '｜><think' ~ HYTK ~ '>' -}}
    {%- if reasoning_effort == 'no_think' -%}{{- '</think' ~ HYTK ~ '>' -}}{%- endif -%}
{%- endif -%})JINJA";
    };

    // 4-effort GGUF template: max, high, low, no_think (default high).
    {
        fixture f(make_hy4_template("['max', 'high', 'low', 'no_think']"));
        require(offers(f, true, {"max", "high", "low"}, "high"), "Hy4.1-flash 4-effort" + offer(f));
        const auto check = [&](const std::string & p, const std::string & effort, bool closed) {
            require(p.find("reasoning_effort:" + effort) != std::string::npos,
                    "expected reasoning_effort:" + effort + " in:\n" + p);
            require(string_ends_with(p, closed ? "<think:6124c78e></think:6124c78e>" : "<think:6124c78e>"),
                    "unexpected think opener in:\n" + p);
        };
        check(f.prompt(nullptr), "high", false);
        check(f.prompt("on"), "high", false);
        check(f.prompt("none"), "no_think", true);
        check(f.prompt("no_think"), "no_think", true);
        check(f.prompt("minimal"), "low", false);
        check(f.prompt("low"), "low", false);
        check(f.prompt("medium"), "low", false);
        check(f.prompt("high"), "high", false);
        check(f.prompt("xhigh"), "high", false);
        check(f.prompt("max"), "max", false);
        check(f.responses_prompt("none"), "no_think", true);
        check(f.responses_prompt("no_think"), "no_think", true);
        check(f.responses_prompt("low"), "low", false);
        check(f.anthropic_prompt(nullptr, nullptr), "no_think", true);
        check(f.anthropic_prompt("disabled", "high"), "no_think", true);
        check(f.anthropic_prompt("adaptive", nullptr), "high", false);
        check(f.anthropic_prompt("adaptive", "low"), "low", false);
        check(f.anthropic_prompt("adaptive", "max"), "max", false);

        // THINKING_OFF via chat_template_kwargs (enable_thinking=false) and native reasoning_effort='no_think'.
        json kwarg_off = json::parse(R"({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false}
        })");
        check(f.prompt_of(kwarg_off), "no_think", true);

        json native_off = json::parse(R"({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "no_think"}
        })");
        check(f.prompt_of(native_off), "no_think", true);

        f.opt.chat_template_kwargs["reasoning_effort"] = "\"high\"";
        check(f.prompt_of(kwarg_off), "no_think", true);
        kwarg_off["chat_template_kwargs"]["reasoning_effort"] = "low";
        check(f.prompt_of(kwarg_off), "low", false);
    }

    // 2-effort upstream template: no_think, high (default high).
    {
        const fixture f(make_hy4_template("['no_think', 'high']"));
        require(offers(f, true, {"high"}, "high"), "Hy4.1-flash 2-effort" + offer(f));
        require(string_ends_with(f.prompt("none"), "<think:6124c78e></think:6124c78e>"),
                "Hy4.1-flash 2-effort: none must map to no_think");
        require(f.prompt("high") == f.prompt(nullptr) && string_ends_with(f.prompt("high"), "<think:6124c78e>"),
                "Hy4.1-flash 2-effort: high must open thinking");
    }

    // A custom template without Hy4's switch mapping still needs its native choice in /props.
    {
        const fixture f(thinking_turns +
            "{%- if add_generation_prompt -%}<|assistant|><think>"
            "{%- if reasoning_effort == 'no_think' -%}</think>{%- endif -%}{%- endif -%}");
        require(offers(f, false, {"no_think"}, ""), "native effort without a switch" + offer(f));
        require(string_ends_with(f.prompt("no_think"), "<think></think>"), "native effort must still reach the template");
    }
}

int main(int argc, char **) {
    try {
        require(argc == 1, "usage: test-server-reasoning-effort");
        test_switch();
        test_graded();
        test_always();
        test_no_thinking();
        test_responses();
        test_anthropic();
        test_model_templates();
        test_qwen4_reasoning_effort_normalization();
        test_hy_v4_flash_reasoning_effort();
        std::puts("reasoning effort: PASS (no model loaded)");
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
