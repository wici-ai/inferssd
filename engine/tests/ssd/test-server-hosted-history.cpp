#include "server-chat.h"
#include "server-task.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

template<typename F>
static void require_invalid(F convert, const char * message) {
    try {
        convert();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error(message);
}

static void test_anthropic_hosted_tools_ignored() {
    json req = {
        {"model", "inferssd"},
        {"max_tokens", 128},
        {"tools", json::array({
            {{"type", "web_search_20250305"}, {"name", "web_search"}, {"max_uses", 8}},
            {{"type", "code_execution_20250825"}, {"name", "code_execution"}},
            {{"type", "advisor_20260301"}, {"name", "advisor"}},
            {{"type", "web_fetch_20250910"}, {"name", "web_fetch"}},
            {{"type", "tool_search_tool_bm25_20251119"}, {"name", "tool_search_tool_bm25"}},
            {{"type", "mcp_toolset"}, {"mcp_server_name", "docs"}},
            {{"type", "bash_20250124"}, {"name", "bash"}},
            {{"type", "text_editor_20250728"}, {"name", "str_replace_based_edit_tool"}},
            {
                {"name", "Read"},
                {"description", "Read a file"},
                {"input_schema", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}},
            },
        })},
        {"messages", json::array({{{"role", "user"}, {"content", "hello"}}})},
    };
    const auto convert = [&] { return server_chat_convert_anthropic_to_oai(req, "claude-cli/2.1.340"); };
    const auto tools = convert().at("tools");
    require(tools.size() == 3 && tools[0]["function"]["name"] == "bash" &&
            tools[1]["function"]["name"] == "str_replace_based_edit_tool" && tools[2]["function"]["name"] == "Read",
            "preserve client tools without schemas alongside custom tools");
    for (const char * name : {"web_search", "missing", ""}) {
        req["tool_choice"] = {{"type", "tool"}, {"name", name}};
        require_invalid(convert, "never force a different tool when the selected tool is unavailable");
    }
    req["tool_choice"] = {{"type", "tool"}, {"name", "bash"}};
    require(convert().at("tool_choice") == "required", "a client tool can still be required");

    // When only hosted tools are present, converted request must not carry an empty tools array
    json only_hosted = {
        {"model", "inferssd"},
        {"max_tokens", 128},
        {"tools", json::array({
            {{"type", "web_search_20250305"}, {"name", "web_search"}},
        })},
        {"messages", json::array({{{"role", "user"}, {"content", "search"}}})},
    };
    const json converted_only = server_chat_convert_anthropic_to_oai(only_hosted, "claude-cli/2.1.340");
    require(!converted_only.contains("tools"), "request with only hosted tools must omit empty tools array");
    only_hosted["tool_choice"] = {{"type", "any"}};
    require_invalid([&] { server_chat_convert_anthropic_to_oai(only_hosted, ""); }, "no callable tool remains");
}

static void test_unsupported_responses_inputs() {
    json req = {{"input", json::array({
        {{"role", "user"}, {"content", json::array({
            {{"type", "input_file"}, {"filename", "notes.txt"}, {"file_data", "port=8123"}},
            {{"type", "input_text"}, {"text", "Which port?"}},
        })}},
    })}};
    const auto convert = [&] { return server_chat_convert_responses_to_chatcmpl(req, ""); };
    require_invalid(convert, "live file data cannot be replaced by a filename");
    req["input"][0]["content"][0].erase("file_data");
    require_invalid(convert, "live filename alone cannot supply the requested file");
    req["input"][0]["content"][0] = {{"type", "input_file"}, {"file_id", "file_unresolved"}};
    require_invalid(convert, "live file references cannot be resolved");
    req["input"].push_back({{"role", "user"}, {"content", "Another question"}});
    require_invalid(convert, "another user message does not resolve a live file");
    req["input"][0] = {{"type", "item_reference"}, {"id", "unresolved"}};
    require_invalid(convert, "unresolved item references cannot be skipped");
    req["input"][0] = {{"type", "web_search_call"}, {"action", {{"type", "search"}, {"queries", json::array({"one", 2})}}}};
    require_invalid(convert, "reject malformed query arrays");
}

static void test_multiturn_hosted_history_preservation() {
    // Replay the complete text, including a multibyte character beyond the former limits.
    std::string mcp_text = "Issue 42 open";
    mcp_text.resize(1199, 'x');
    std::string file_text = "NVMe streaming";
    file_text.resize(299, 'y');
    const std::string cjk = "\xE4\xB8\xAD";

    // 1. Anthropic multi-turn with server_tool_use, web_search_tool_result, mcp_tool_use, mcp_tool_result,
    //    code_execution_tool_result, document, and tool_choice: none
    json anth_req = {
        {"model", "inferssd"},
        {"max_tokens", 128},
        {"tool_choice", {{"type", "none"}}},
        {"messages", json::array({
            {
                {"role", "user"},
                {"content", json::array({
                    {{"type", "document"}, {"title", "Spec"}, {"source", {{"type", "text"}, {"media_type", "text/plain"}, {"data", "NVMe streaming spec"}}}},
                    {{"type", "text"}, {"text", "Search and run code"}},
                })},
            },
            {
                {"role", "assistant"},
                {"content", json::array({
                    {{"type", "server_tool_use"}, {"id", "srv1"}, {"name", "web_search"}, {"input", {{"query", "InferSSD"}}}},
                    {{"type", "web_search_tool_result"}, {"tool_use_id", "srv1"}, {"content", json::array({
                        {{"type", "web_search_result"}, {"url", "https://wici.ai"}, {"title", "WiCi"}, {"encrypted_content", "opaque-search"}},
                    })}},
                    {{"type", "web_fetch_tool_result"}, {"content", {{"url", "https://example.org/a.pdf"}, {"content", {
                        {"title", "A PDF"}, {"source", {{"type", "base64"}, {"media_type", "application/pdf"}, {"data", "opaque-pdf"}}}}}}}},
                    {{"type", "web_fetch_tool_result"}, {"content", {{"url", "https://example.org/page"}, {"content", {
                        {"title", "A page"}, {"source", {{"type", "text"}, {"data", file_text + cjk}}}}}}}},
                    {{"type", "text_editor_code_execution_tool_result"},
                     {"content", {{"type", "text_editor_code_execution_view_result"}, {"content", "port=8123"}}}},
                    {{"type", "text_editor_code_execution_tool_result"},
                     {"content", {{"type", "text_editor_code_execution_str_replace_result"}, {"lines", json::array({"-old", "+new"})}}}},
                    {{"type", "bash_code_execution_tool_result"},
                     {"content", {{"type", "bash_code_execution_tool_result_error"}, {"error_code", "execution_time_exceeded"}}}},
                    {{"type", "mcp_tool_use"}, {"id", "m1"}, {"server_name", "linear"}, {"name", "get_issue"}, {"input", {{"id", "42"}}}},
                    {{"type", "mcp_tool_result"}, {"tool_use_id", "m1"}, {"is_error", false}, {"content", json::array({{{"type", "text"}, {"text", mcp_text + cjk}}})}},
                    {{"type", "code_execution_tool_result"}, {"tool_use_id", "c1"}, {"content", {{"return_code", 0}, {"stdout", "42\n"}, {"stderr", ""}}}},
                    {{"type", "text"}, {"text", "Done."}},
                })},
            },
            {{"role", "user"}, {"content", "What was the issue status?"}},
        })},
    };
    auto & results = anth_req["messages"][1]["content"][1]["content"];
    for (int i = 2; i <= 6; ++i) {
        results.push_back({{"type", "web_search_result"}, {"title", "Result " + std::to_string(i)},
                           {"snippet", "excerpt " + std::to_string(i)}});
    }
    const json anth_oai = server_chat_convert_anthropic_to_oai(anth_req, "claude-cli/2.1.340");
    require(anth_oai.value("tool_choice", "") == "none", "Anthropic tool_choice.type=none must map to 'none'");
    const std::string anth_dump = anth_oai.at("messages").dump();
    require(anth_dump.find("NVMe streaming spec") != std::string::npos, "Anthropic document text must be preserved");
    require(anth_dump.find("https://wici.ai") != std::string::npos, "Anthropic web_search_tool_result URL must be preserved");
    require(anth_dump.find("Result 6") != std::string::npos && anth_dump.find("excerpt 6") != std::string::npos &&
            anth_dump.find(file_text + cjk) != std::string::npos,
            "Messages must preserve every result and its complete text");
    require(anth_dump.find("A PDF") != std::string::npos && anth_dump.find("https://example.org/a.pdf") != std::string::npos &&
            anth_dump.find("opaque-") == std::string::npos, "retain metadata without encrypted search or encoded PDF bytes");
    require(anth_dump.find("port=8123") != std::string::npos && anth_dump.find("-old\\n+new") != std::string::npos &&
            anth_dump.find("execution_time_exceeded") != std::string::npos, "preserve editor contents, diffs and tool errors");
    require(anth_dump.find(mcp_text + cjk) != std::string::npos, "Messages must preserve complete MCP output");
    require(anth_dump.find("stdout:\\n42") != std::string::npos, "Anthropic code_execution_tool_result stdout must be preserved");

    // 2. OpenAI Responses multi-turn replaying hosted output items + input_file (must not throw 400)
    json resp_req = {
        {"model", "inferssd"},
        {"input", json::array({
            {
                {"role", "user"},
                {"content", json::array({
                    {{"type", "input_file"}, {"filename", "notes.txt"}},
                    {{"type", "input_text"}, {"text", "Find info and run python"}},
                })},
            },
            {{"id", "mcpl_1"}, {"type", "mcp_list_tools"}, {"server_label", "shop"}, {"tools", json::array()}},
            {{"id", "ws_1"}, {"type", "web_search_call"}, {"status", "completed"}, {"action", {{"type", "search"}, {"query", "InferSSD"}}}},
            {{"id", "ci_1"}, {"type", "code_interpreter_call"}, {"status", "completed"}, {"code", "print(6*7)"}, {"outputs", json::array({{{"type", "logs"}, {"logs", "42"}}})}},
            {{"id", "fs_1"}, {"type", "file_search_call"}, {"status", "completed"},
             {"queries", json::array({"NVMe", "second file query"})},
             {"results", json::array({{{"filename", "arch.md"}, {"text", file_text + cjk}}})}},
            {{"type", "web_search_call"}, {"status", "failed"}, {"action", {{"type", "open_page"}, {"url", "https://example.org/unavailable"}}}},
            {{"type", "web_search_call"}, {"status", "completed"},
             {"action", {{"type", "search"}, {"queries", json::array({"first query", "second query"})}}}},
            {{"id", "ig_1"}, {"type", "image_generation_call"}, {"status", "completed"}, {"revised_prompt", "blue robot"}},
            {{"id", "mcp_1"}, {"type", "mcp_call"}, {"server_label", "shop"}, {"name", "lookup"}, {"arguments", "{}"}, {"output", mcp_text + cjk}},
            {{"role", "assistant"}, {"type", "message"}, {"content", json::array({{{"type", "output_text"}, {"text", "All done"}}})}},
            {{"role", "user"}, {"content", "Summarize what you ran."}},
        })},
    };
    auto & files = resp_req["input"][4]["results"];
    for (int i = 2; i <= 4; ++i) {
        files.push_back({{"filename", "file" + std::to_string(i)}, {"text", "match"}});
    }
    const json resp_oai = server_chat_convert_responses_to_chatcmpl(resp_req, "codex_cli_rs/0.158.0");
    const std::string resp_dump = resp_oai.at("messages").dump();
    require(resp_dump.find("notes.txt") != std::string::npos, "Responses input_file filename must be preserved");
    require(resp_dump.find("InferSSD") != std::string::npos && resp_dump.find("open_page") != std::string::npos &&
            resp_dump.find("https://example.org/unavailable") != std::string::npos && resp_dump.find("failed") != std::string::npos,
            "preserve web search actions and failure status");
    require(resp_dump.find("first query") != std::string::npos && resp_dump.find("second query") != std::string::npos &&
            resp_dump.find("second file query") != std::string::npos, "preserve all web and file queries");
    require(resp_dump.find("print(6*7)") != std::string::npos, "Responses code_interpreter_call must be preserved");
    require(resp_dump.find("file4") != std::string::npos && resp_dump.find(file_text + cjk) != std::string::npos,
            "Responses must preserve every file and its complete text");
    require(resp_dump.find(mcp_text + cjk) != std::string::npos, "Responses must preserve complete MCP output");
}

int main() try {
    test_anthropic_hosted_tools_ignored();
    test_unsupported_responses_inputs();
    test_multiturn_hosted_history_preservation();
    std::printf("test-server-hosted-history: PASS\n");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "test-server-hosted-history: %s\n", e.what());
    return 1;
}
