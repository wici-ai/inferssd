// SPDX-License-Identifier: Apache-2.0
// Tests for immediate Responses API title synthesis (inferssd/fast-title.h), covering ChatGPT desktop app and Codex
// CLI schemas, streaming and non-streaming wire formats, UTF-8 / CJK / emoji truncation, multiline prompts, negative
// non-title requests, and the INFERSSD_DISABLE_FAST_TITLE escape hatch.
#include "inferssd/fast-title.h"
#include "server-common.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void set_env_var(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

static json chatgpt_title_request(const std::string & user_prompt, bool stream = true) {
    return json {
        {"model", "gpt-6-luna"},
        {"stream", stream},
        {"tool_choice", "auto"},
        {"text", {
            {"verbosity", "low"},
            {"format", {
                {"type", "json_schema"},
                {"strict", true},
                {"name", "codex_output_schema"},
                {"schema", {
                    {"$schema", "https://json-schema.org/draft/2020-12/schema"},
                    {"type", "object"},
                    {"properties", {
                        {"title", {{"type", "string"}, {"minLength", 1}, {"maxLength", 60}}},
                        {"description", {{"type", "string"}, {"minLength", 1}}},
                    }},
                    {"required", json::array({"title", "description"})},
                    {"additionalProperties", false},
                }},
            }},
        }},
        {"input", json::array({
            {{"type", "message"}, {"role", "developer"},
             {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
            {{"type", "message"}, {"role", "user"},
             {"content", json::array({{{"type", "input_text"},
               {"text", "You are a helpful assistant. You will be presented with a user prompt, and your job is to provide a short title and description.\n\nUser prompt:\n" + user_prompt}}})}},
        })},
    };
}

static json codex_title_request(const std::string & user_prompt, bool stream = true) {
    return json {
        {"model", "gpt-5.4"},
        {"stream", stream},
        {"text", {
            {"format", {
                {"type", "json_schema"},
                {"strict", true},
                {"name", "codex_output_schema"},
                {"schema", {
                    {"type", "object"},
                    {"properties", {
                        {"title", {{"type", "string"}, {"minLength", 1}, {"maxLength", 36}}},
                    }},
                    {"required", json::array({"title"})},
                    {"additionalProperties", false},
                }},
            }},
        }},
        {"input", json::array({
            {{"type", "message"}, {"role", "developer"},
             {"content", json::array({{{"type", "input_text"}, {"text", "You are Codex."}}})}},
            {{"type", "message"}, {"role", "user"},
             {"content", json::array({{{"type", "input_text"},
               {"text", "Generate a concise, single-line task title (up to 36 characters).\n\nUser prompt:\n" + user_prompt}}})}},
        })},
    };
}

static size_t utf16_length(const std::string & s) {
    size_t units = 0;
    for (size_t i = 0; i < s.size();) {
        const unsigned char b = (unsigned char) s[i];
        uint32_t cp = 0;
        if (b < 0x80) {
            cp = b;
            i += 1;
        } else if ((b & 0xE0) == 0xC0) {
            require(i + 1 < s.size() && ((unsigned char) s[i + 1] & 0xC0) == 0x80, "valid 2-byte UTF-8");
            cp = ((uint32_t) (b & 0x1F) << 6) | ((unsigned char) s[i + 1] & 0x3F);
            i += 2;
        } else if ((b & 0xF0) == 0xE0) {
            require(i + 2 < s.size() && ((unsigned char) s[i + 1] & 0xC0) == 0x80 && ((unsigned char) s[i + 2] & 0xC0) == 0x80,
                    "valid 3-byte UTF-8");
            cp = ((uint32_t) (b & 0x0F) << 12) | (((unsigned char) s[i + 1] & 0x3F) << 6) | ((unsigned char) s[i + 2] & 0x3F);
            i += 3;
        } else if ((b & 0xF8) == 0xF0) {
            require(i + 3 < s.size() && ((unsigned char) s[i + 1] & 0xC0) == 0x80 &&
                        ((unsigned char) s[i + 2] & 0xC0) == 0x80 && ((unsigned char) s[i + 3] & 0xC0) == 0x80,
                    "valid 4-byte UTF-8");
            cp = ((uint32_t) (b & 0x07) << 18) | (((unsigned char) s[i + 1] & 0x3F) << 12) |
                 (((unsigned char) s[i + 2] & 0x3F) << 6) | ((unsigned char) s[i + 3] & 0x3F);
            i += 4;
        } else {
            require(false, "invalid UTF-8 lead byte");
        }
        units += cp > 0xFFFF ? 2 : 1;
    }
    return units;
}

static void test_chatgpt_desktop_non_streaming_and_streaming() {
    // Non-streaming
    {
        const auto res = server_responses_fast_title(chatgpt_title_request("hello, who are you?", false), "fallback-model");
        require(res.has_value() && !res->stream, "matches non-streaming ChatGPT title job");
        require(res->payload.at("object") == "response" && res->payload.at("status") == "completed",
                "response envelope: " + res->payload.dump());
        require(res->payload.at("model") == "gpt-6-luna", "preserves requested model");
        const std::string text = res->payload.at("output").at(0).at("content").at(0).at("text").get<std::string>();
        const json obj = json::parse(text);
        require(obj.size() == 2 && obj.at("title") == "hello, who are you?" &&
                    obj.at("description") == "hello, who are you?",
                "schema object: " + obj.dump());
    }

    // Streaming SSE
    {
        const auto res = server_responses_fast_title(chatgpt_title_request("Fix login redirect\n\nTraceback:\nline 1", true));
        require(res.has_value() && res->stream, "matches streaming ChatGPT title job");
        require(res->payload.is_array() && res->payload.size() == 9, "9 Responses API SSE events");
        const std::vector<std::string> expected_events = {
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        };
        for (size_t i = 0; i < expected_events.size(); ++i) {
            require(res->payload.at(i).at("event") == expected_events[i],
                    "event " + std::to_string(i) + ": " + res->payload.at(i).dump());
        }
        const std::string delta = res->payload.at(4).at("data").at("delta").get<std::string>();
        const std::string done  = res->payload.at(5).at("data").at("text").get<std::string>();
        const std::string final = res->payload.at(8).at("data").at("response").at("output").at(0).at("content").at(0).at("text").get<std::string>();
        require(delta == done && done == final, "delta, done, and completed text match");
        const json obj = json::parse(final);
        require(obj.at("title") == "Fix login redirect", "first line becomes title: " + obj.dump());
        require(obj.at("description") == "Fix login redirect Traceback: line 1",
                "collapsed prompt becomes description: " + obj.dump());
        const std::string sse = format_oai_resp_sse(res->payload);
        require(sse.find("event: response.created\n") == 0 && sse.find("event: response.completed\n") != std::string::npos,
                "formats cleanly as SSE: " + sse);
    }
}

static void test_codex_cli_and_unicode_truncation() {
    // Chinese + English prompt exceeding Codex's 36-char maxLength
    const std::string zh = "帮我排查一下 Windows 和 macOS 上 prefill cache 为什么没有命中的问题，以及如何优化标题生成耗时";
    const auto res = server_responses_fast_title(codex_title_request(zh, false));
    require(res.has_value(), "matches Codex CLI title-only schema");
    const json obj = json::parse(res->payload.at("output").at(0).at("content").at(0).at("text").get<std::string>());
    require(obj.size() == 1 && obj.contains("title") && !obj.contains("description"),
            "title-only schema omits description: " + obj.dump());
    const std::string title = obj.at("title").get<std::string>();
    require(utf16_length(title) <= 36 && !title.empty(), "UTF-8 valid and within maxLength=36: " + title);
    require(title.size() >= 3 && title.compare(title.size() - 3, 3, "...") == 0,
            "truncated title ends with ellipsis: " + title);

    // Emoji (4-byte UTF-8 / 2 UTF-16 code units) boundary test
    const std::string emojis = "🚀🔥✨🚀🔥✨🚀🔥✨🚀🔥✨🚀🔥✨🚀🔥✨🚀🔥✨";
    const auto emoji_res = server_responses_fast_title(codex_title_request(emojis, false));
    require(emoji_res.has_value(), "matches emoji prompt");
    const json emoji_obj = json::parse(emoji_res->payload.at("output").at(0).at("content").at(0).at("text").get<std::string>());
    const std::string emoji_title = emoji_obj.at("title").get<std::string>();
    require(utf16_length(emoji_title) <= 36 && !emoji_title.empty(),
            "emoji title valid UTF-8 and within UTF-16 maxLength=36: " + emoji_title);

    // Markdown prefix cleanup and code fence skipping
    const auto md_res = server_responses_fast_title(codex_title_request("```python\n## \"Debug worker crash\"\nprint(1)", false));
    require(md_res.has_value() && md_res->title == "Debug worker crash",
            "strips markdown prefix and code fence: " + (md_res ? md_res->title : "<none>"));

    // Empty / whitespace prompt falls back to non-empty "New chat"
    const auto empty_res = server_responses_fast_title(chatgpt_title_request("   \n\t  ", false));
    require(empty_res.has_value(), "matches empty prompt title job");
    const json empty_obj = json::parse(empty_res->payload.at("output").at(0).at("content").at(0).at("text").get<std::string>());
    require(empty_obj.at("title") == "New chat" && empty_obj.at("description") == "New chat",
            "empty prompt fallback: " + empty_obj.dump());
}

static void test_negative_cases_and_disable_env() {
    // 1. Normal chat request without text.format
    json normal = chatgpt_title_request("hello", true);
    normal.erase("text");
    require(!server_responses_fast_title(normal).has_value(), "normal chat does not match");

    // 2. Schema with extra property does not match
    json extra_prop = chatgpt_title_request("hello", true);
    extra_prop["text"]["format"]["schema"]["properties"]["priority"] = {{"type", "string"}};
    require(!server_responses_fast_title(extra_prop).has_value(), "schema with extra property does not match");

    // 3. Matching schema but non-title user prompt (no "User prompt:" marker)
    json non_title = chatgpt_title_request("hello", true);
    non_title["input"][1]["content"][0]["text"] = "Return a JSON object with title and description for my blog post.";
    require(!server_responses_fast_title(non_title).has_value(), "user structured-output request does not match");

    // 4. Multi-turn request with assistant turn does not match
    json multi_turn = chatgpt_title_request("hello", true);
    multi_turn["input"].insert(multi_turn["input"].begin() + 1, json {
        {"type", "message"},
        {"role", "assistant"},
        {"content", json::array({{{"type", "output_text"}, {"text", "Prior reply."}}})},
    });
    require(!server_responses_fast_title(multi_turn).has_value(), "multi-turn request does not match");

    // 5. Escape hatch disables fast title synthesis
    set_env_var("INFERSSD_DISABLE_FAST_TITLE", "1");
    require(!server_responses_fast_title(chatgpt_title_request("hello", true)).has_value(),
            "INFERSSD_DISABLE_FAST_TITLE=1 disables fast title");
    set_env_var("INFERSSD_DISABLE_FAST_TITLE", "0");
    require(server_responses_fast_title(chatgpt_title_request("hello", true)).has_value(),
            "INFERSSD_DISABLE_FAST_TITLE=0 keeps fast title enabled");
    set_env_var("INFERSSD_DISABLE_FAST_TITLE", nullptr);
}

int main() {
    try {
        test_chatgpt_desktop_non_streaming_and_streaming();
        test_codex_cli_and_unicode_truncation();
        test_negative_cases_and_disable_env();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
