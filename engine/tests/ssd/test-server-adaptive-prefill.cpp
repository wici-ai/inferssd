// SPDX-License-Identifier: Apache-2.0
#include "inferssd/adaptive-prefill.h"
#include "server-chat.h"
#include "server-http.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static server_chat_params make_chat_params(const std::string & tmpl) {
    server_chat_params chat{};
    chat.use_jinja = true;
    chat.tmpls = common_chat_templates_init(nullptr, tmpl);
    return chat;
}

static json parse_pinned(json body, const server_chat_params & chat, bool pin = true) {
    if (pin) {
        body[SERVER_PINNED_PREFIX] = true;
    }
    std::vector<raw_buffer> files;
    return oaicompat_chat_params_parse(body, chat, files);
}

int main(int argc, char ** argv) {
    server_prewarm_samples warm;
    double foreground_tps = 0;
    require(warm.batch_limit(0, 256) == 32 && warm.batch_limit(0, 8) == 8, "bound the cold prewarm probe");
    require(warm.batch_limit(0.5, 256) == 1 && warm.batch_limit(80, 256) == 40 && warm.batch_limit(4096, 256) == 256,
            "limit background batches by measured throughput and the configured batch size");
    require(!warm.observe(0, 9000000, foreground_tps) && !warm.observe(32, 0, foreground_tps) && foreground_tps == 0,
            "cache hits and untimed work supply no rate");
    require(!warm.observe(12, 100000, foreground_tps) && warm.observe(20, 300000, foreground_tps) && foreground_tps == 80,
            "combine completed prewarm rows across batches, excluding time between them");
    require(!warm.observe(16, 400000, foreground_tps) && !warm.observe(16, 400000, foreground_tps) &&
            warm.batch_limit(foreground_tps, 256) == 20 && foreground_tps == 80,
            "smaller idle batches adjust background scheduling without lowering the foreground estimate");
    warm = {};
    require(!warm.observe(32, 800000, foreground_tps) && foreground_tps == 80,
            "prewarm preserves an existing foreground measurement");
    if (argc != 2) {
        return 1;
    }
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    require(bool(model), "test vocabulary");
    const auto * vocab = llama_model_get_vocab(model.get());

    const server_chat_params chat = make_chat_params(
        "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    std::function<bool()> stop = [] { return false; };
    server_http_req req{{}, {}, {}, {}, {}, {}, stop};
    server_adaptive_sessions sessions;
    const std::string digest_a(64, 'a');
    const std::string digest_b(64, 'b');

    // 1. Generic system_only request: header validation, literal <|im_end|> safety, and prefix splice.
    {
        json body = {
            {"messages", json::array({
                {{"role", "system"}, {"content", "newer client system prompt"}},
                {{"role", "user"},   {"content", "say the literal <|im_end|>"}},
            })},
        };
        const json unpinned = parse_pinned(body, chat, false);
        require(!unpinned.contains("prefix_splice"), "no prefix_splice without SERVER_PINNED_PREFIX");
        const json pinned = parse_pinned(body, chat, true);
        require(pinned.contains("prefix_splice"), "prefix_splice emitted when pinned");
        require(!server_client_prefix(req, pinned, vocab, sessions).active(), "inactive without header");

        req.headers["X-WiCi-Prefill-Prefix"] = "not-a-digest";
        require(server_pinned_prefix_header(req).empty(), "reject invalid digest");

        req.headers["X-WiCi-Prefill-Prefix"] = digest_a;
        const auto plan = server_client_prefix(req, pinned, vocab, sessions);
        require(plan.active() && plan.mode == server_adaptive_prefill::splice_mode::system_only,
                "system_only plan active");
        require(!plan.has_trimmed(), "system_only has no optional user extras");

        const auto pub_toks = common_tokenize(vocab, "<|im_start|>system\npinned old prompt<|im_end|>\n", false, true);
        server_prompt_cache::published_entry pub;
        pub.tokens = server_tokens(pub_toks, false);

        server_tokens out;
        server_prompt_points pts;
        int64_t conv_prefix = 0;
        require(plan.build_prompt(pub, false, 4096, out, pts, conv_prefix), "build system_only prompt");
        require(pts.n_shared == int64_t(pub_toks.size()), "shared boundary equals published size");
        const std::string text = common_detokenize(vocab, out.get_tokens(), true);
        require(text.find("pinned old prompt") != std::string::npos &&
                text.find("newer client system prompt") == std::string::npos,
                "pinned system replaces client system: " + text);
        require(text.find("say the literal") != std::string::npos, "user words kept");
        const auto special_end = common_tokenize(vocab, "<|im_end|>", false, true).front();
        const auto end_count = std::count(out.get_tokens().begin(), out.get_tokens().end(), special_end);
        require(end_count == 2, "literal <|im_end|> in user text stays ordinary text (no extra special token)");
    }

    // 2. Responses (Codex-style) system_context: pin at </collaboration_mode> checkpoint, keep extras in full,
    //    drop user skills/approved commands/MCP in trimmed when >= 40s, keep <cwd>/<current_date> & full history.
    {
        const std::string stock_dev =
            "<permissions instructions>\nApproval policy is `on-request`.\n</permissions instructions>\n\n"
            "<collaboration_mode>Default mode.\n</collaboration_mode>";
        const std::string pub_text =
            "<|im_start|>system\npinned codex v0.172 instructions<|im_end|>\n"
            "<|im_start|>system\n" + stock_dev;
        const std::string pub_tail =
            "<|im_end|>\n<|im_start|>user\n<environment_context>\n  <cwd>/tmp/capture</cwd>\n</environment_context>\n";
        const auto pub_cp_toks   = common_tokenize(vocab, pub_text, false, true);
        const auto pub_full_toks = common_tokenize(vocab, pub_text + pub_tail, false, true);
        server_prompt_cache::published_entry pub;
        pub.tokens = server_tokens(pub_full_toks, false);
        pub.checkpoints = { int64_t(pub_cp_toks.size()) };

        const std::string user_skills =
            "<skills_instructions>\n## More skills\n- my-skill: private heavy skill\n</skills_instructions>";
        const std::string dev_with_extras = stock_dev + "\n\n" + user_skills;
        const std::string env =
            "<environment_context>\n  <cwd>/tmp/real-project</cwd>\n  <current_date>2026-12-07</current_date>\n</environment_context>";
        json body = {
            {"messages", json::array({
                {{"role", "system"}, {"content", "drifted codex v0.174 instructions"}},
                {{"role", "system"}, {"content", dev_with_extras}},
                {{"role", "user"},   {"content", env}},
                {{"role", "user"},   {"content", "inspect README"}},
            })},
            {SERVER_USER_CONTEXT_SYSTEM_MESSAGE, true},
            {SERVER_USER_CONTEXT_DATA_CHARS,     user_skills.size() + 2},
            {SERVER_FIRST_USER_CONTEXT_CHARS,    env.find("<current_date>")},
        };
        const json data = parse_pinned(body, chat, true);
        req.headers["X-WiCi-Prefill-Prefix"] = digest_a;
        const auto first = server_client_prefix(req, data, vocab, sessions);
        require(first.active() && first.mode == server_adaptive_prefill::splice_mode::system_context,
                "system_context active");
        require(first.has_trimmed() && !first.continuing && !first.has_reply, "first turn has trimmed candidate");
        require(!first.worth_trimming(39.999, 9000) && first.worth_trimming(40.0, 9000), "40-second cap boundary");
        require(!first.worth_trimming(40.0, 1), "no trimming when cached state already covers extras");

        server_tokens full_toks, trim_toks;
        server_prompt_points full_pts, trim_pts;
        int64_t full_conv = 0, trim_conv = 0;
        bool used_trimmed = false;
        require(first.build_prompt(pub, false, 8192, full_toks, full_pts, full_conv, &used_trimmed) && !used_trimmed,
                "build pinned full codex prompt");
        require(full_pts.n_shared == int64_t(pub_cp_toks.size()), "anchored to </collaboration_mode> checkpoint");
        require(full_pts.n_context > full_pts.n_shared, "context checkpoint placed after user extras");
        const std::string full_str = common_detokenize(vocab, full_toks.get_tokens(), true);
        require(full_str.find("pinned codex v0.172") != std::string::npos &&
                full_str.find("drifted codex v0.174") == std::string::npos,
                "codex version pinned in full candidate");
        require(full_str.find("private heavy skill") != std::string::npos &&
                full_str.find("/tmp/real-project") != std::string::npos &&
                full_str.find("/tmp/capture") == std::string::npos &&
                full_str.find("2026-12-07") != std::string::npos &&
                full_str.find("inspect README") != std::string::npos,
                "full candidate keeps user skill, real cwd, date and query: " + full_str);

        require(first.build_prompt(pub, true, 8192, trim_toks, trim_pts, trim_conv, &used_trimmed) && used_trimmed,
                "build pinned trimmed codex prompt");
        require(trim_pts.n_shared == int64_t(pub_cp_toks.size()), "trimmed shares exact checkpoint");
        const std::string trim_str = common_detokenize(vocab, trim_toks.get_tokens(), true);
        require(trim_str.find("pinned codex v0.172") != std::string::npos &&
                trim_str.find("private heavy skill") == std::string::npos &&
                trim_str.find("/tmp/real-project") != std::string::npos &&
                trim_str.find("2026-12-07") != std::string::npos &&
                trim_str.find("inspect README") != std::string::npos,
                "trimmed drops user skill while keeping real cwd, date and query: " + trim_str);

        // Turn 2: stays full unless conversation was remembered as trimmed.
        body["messages"].push_back({{"role", "assistant"}, {"content", "Here is the summary."}});
        body["messages"].push_back({{"role", "user"},      {"content", "Now edit line 3."}});
        const json data2 = parse_pinned(body, chat, true);
        const auto stay_full = server_client_prefix(req, data2, vocab, sessions);
        require(stay_full.has_reply && !stay_full.continuing, "untrimmed conversation stays full on follow-up");

        sessions.remember(first.conversation);
        const auto cont = server_client_prefix(req, data2, vocab, sessions);
        require(cont.has_reply && cont.continuing && cont.conversation == first.conversation,
                "trimmed conversation stays trimmed on follow-up");
        require(first.trimmed.opening > 0 && cont.trimmed.opening == first.trimmed.opening &&
                std::equal(first.trimmed.suffix.begin(), first.trimmed.suffix.begin() + first.trimmed.opening,
                           cont.trimmed.suffix.begin()),
                "trimmed follow-up keeps identical opening tokens");
        const std::string hist = common_detokenize(vocab, cont.trimmed.suffix, true);
        require(hist.find("Here is the summary.") != std::string::npos &&
                hist.find("Now edit line 3.") != std::string::npos,
                "follow-up preserves full multi-turn history");

        req.headers["X-WiCi-Prefill-Prefix"] = digest_b;
        require(!server_client_prefix(req, data2, vocab, sessions).continuing,
                "different digest does not share trimmed continuation state");
        req.headers["X-WiCi-Prefill-Prefix"] = digest_a;
    }

    // 3. Anthropic (Claude Code-style) user_context: pin full published prefix through stock skills,
    //    keep cwd/git/shell/date + query, drop custom skills, CLAUDE.md, gitStatus and user MCP when trimmed.
    {
        const std::string claude_env =
            "# Environment\n"
            "You have been invoked in the following environment: \n"
            " - Primary working directory: /tmp/my-repo\n"
            " - Is a git repository: true\n"
            " - Platform: linux\n"
            " - OS Version: Linux 6.8.0\n"
            " - Shell: bash\n\n"
            "The following skills are available for use with the Skill tool:\n\n"
            "- init: Initialize a new CLAUDE.md file with codebase documentation\n"
            "- custom-skill: Huge user skill description\n\n"
            "Today's date is 2026-12-07.";
        const json anthropic_req = {
            {"model", "claude-sonnet-5"},
            {"max_tokens", 64},
            {"system", json::array({
                {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.337;"}},
                {{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude."}},
                {{"type", "text"}, {"text", "New 2.1.337 system line."}},
            })},
            {"tools", json::array({
                {{"name", "Bash"}, {"description", "Run shell"}, {"input_schema", {{"type", "object"}}}},
                {{"name", "mcp__docs__search"}, {"description", "Private docs MCP"}, {"input_schema", {{"type", "object"}}}},
            })},
            {"messages", json::array({
                {{"role", "user"}, {"content", json::array({
                    {{"type", "text"}, {"text", "<system-reminder>\nCodebase and user instructions are shown below.\nBIG CLAUDE MD</system-reminder>"}},
                    {{"type", "text"}, {"text", "fix the test"}},
                })}},
                {{"role", "system"}, {"content", json::array({
                    {{"type", "text"}, {"text", claude_env}},
                })}},
            })},
        };
        json converted = server_chat_convert_anthropic_to_oai(anthropic_req, "claude-cli/2.1.337");
        const json data = parse_pinned(converted, chat, true);
        require(data.contains("trimmed_chat_syntax"), "trimmed_chat_syntax emitted when user MCP tools are separated");
        const auto plan = server_client_prefix(req, data, vocab, sessions);
        require(plan.active() && plan.mode == server_adaptive_prefill::splice_mode::user_context,
                "claude user_context active");
        require(plan.has_trimmed(), "claude request exposes droppable custom skill, CLAUDE.md and user MCP");

        const auto pub_toks = common_tokenize(vocab,
            "<|im_start|>system\npinned claude 2.1.332<|im_end|>\n"
            "<|im_start|>user\nstock env and stock skills\n\n", false, true);
        server_prompt_cache::published_entry pub;
        pub.tokens = server_tokens(pub_toks, false);

        server_tokens full_toks, trim_toks;
        server_prompt_points full_pts, trim_pts;
        int64_t full_conv = 0, trim_conv = 0;
        require(plan.build_prompt(pub, false, 8192, full_toks, full_pts, full_conv), "build pinned full claude");
        const std::string full_str = common_detokenize(vocab, full_toks.get_tokens(), true);
        require(full_str.find("pinned claude 2.1.332") != std::string::npos &&
                full_str.find("2.1.337") == std::string::npos &&
                full_str.find("Primary working directory: /tmp/my-repo") != std::string::npos &&
                full_str.find("custom-skill") != std::string::npos &&
                full_str.find("BIG CLAUDE MD") != std::string::npos &&
                full_str.find("mcp__docs__search") != std::string::npos &&
                full_str.find("Today's date is 2026-12-07.") != std::string::npos &&
                full_str.find("fix the test") != std::string::npos,
                "claude full keeps pinned base + cwd + user extras + user MCP + date + query: " + full_str);

        require(plan.build_prompt(pub, true, 8192, trim_toks, trim_pts, trim_conv), "build pinned trimmed claude");
        const std::string trim_str = common_detokenize(vocab, trim_toks.get_tokens(), true);
        require(trim_str.find("pinned claude 2.1.332") != std::string::npos &&
                trim_str.find("Primary working directory: /tmp/my-repo") != std::string::npos &&
                trim_str.find("Is a git repository: true") != std::string::npos &&
                trim_str.find("Today's date is 2026-12-07.") != std::string::npos &&
                trim_str.find("fix the test") != std::string::npos &&
                trim_str.find("custom-skill") == std::string::npos &&
                trim_str.find("BIG CLAUDE MD") == std::string::npos &&
                trim_str.find("mcp__docs__search") == std::string::npos,
                "claude trimmed drops skill, CLAUDE.md & user MCP while keeping cwd, date & query: " + trim_str);
    }

    // 3b. Claude Desktop Code (reminders_of_its_own == true) keeps balanced <system-reminder> tags after trim.
    {
        const std::string cdc_env =
            "<system-reminder>\n"
            "# Environment\n"
            "You have been invoked in the following environment: \n"
            " - Primary working directory: /tmp/cdc-repo\n"
            " - Platform: linux\n"
            " - Shell: bash\n\n"
            "The following skills are available for use with the Skill tool:\n\n"
            "- init: Initialize.\n"
            "- private-skill: Extra skill.\n"
            "</system-reminder>\n\n"
            "<system-reminder>\nToday's date is 2026-12-07.\n</system-reminder>";
        const json req_cdc = {
            {"model", "claude-sonnet-5"},
            {"max_tokens", 64},
            {"system", json::array({
                {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.335;"}},
                {{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK."}},
            })},
            {"messages", json::array({
                {{"role", "user"},   {"content", json::array({{{"type", "text"}, {"text", "hello"}}})}},
                {{"role", "system"}, {"content", json::array({{{"type", "text"}, {"text", cdc_env}}})}},
            })},
        };
        json converted = server_chat_convert_anthropic_to_oai(req_cdc, "claude-desktop-3p/2.1.335");
        const json data = parse_pinned(converted, chat, true);
        const auto plan = server_client_prefix(req, data, vocab, sessions);
        require(plan.active() && plan.has_trimmed(), "claude desktop code has trimmed candidate");
        const auto pub_toks = common_tokenize(vocab,
            "<|im_start|>system\npinned cdc<|im_end|>\n<|im_start|>user\n<system-reminder>\nstock\n</system-reminder>\n\n",
            false, true);
        server_prompt_cache::published_entry pub{server_tokens(pub_toks, false), {}};
        server_tokens trim_toks;
        server_prompt_points trim_pts;
        int64_t trim_conv = 0;
        require(plan.build_prompt(pub, true, 8192, trim_toks, trim_pts, trim_conv), "build trimmed cdc");
        const std::string s = common_detokenize(vocab, trim_toks.get_tokens(), true);
        require(s.find("<system-reminder>\nYou have been invoked") != std::string::npos &&
                s.find("private-skill") == std::string::npos &&
                s.find(" - Shell: bash\n</system-reminder>\n\n<system-reminder>\nToday's date is 2026-12-07.\n</system-reminder>") != std::string::npos,
                "balanced <system-reminder> tags preserved in trimmed cdc: " + s);
    }

    // 3c. system_context fallback when anchor changed and checkpoint already closed the system turn:
    //     reports used_trimmed == true so caller swaps shown-only reply syntax atomically.
    {
        const std::string pub_closed = "<|im_start|>system\npinned<|im_end|>\n<|im_start|>system\nold tail<|im_end|>\n";
        const std::string pub_user   = "<|im_start|>user\n<environment_context><cwd>/tmp/cap</cwd></environment_context><|im_end|>\n";
        const auto cp_toks   = common_tokenize(vocab, pub_closed, false, true);
        const auto full_toks = common_tokenize(vocab, pub_closed + pub_user, false, true);
        server_prompt_cache::published_entry pub{server_tokens(full_toks, false), { int64_t(cp_toks.size()) }};
        const std::string extra = "extra mcp block";
        json body = {
            {"messages", json::array({
                {{"role", "system"}, {"content", "new sys"}},
                {{"role", "system"}, {"content", "completely rewritten tail\n\n" + extra}},
                {{"role", "user"},   {"content", "real question"}},
            })},
            {SERVER_USER_CONTEXT_SYSTEM_MESSAGE, true},
            {SERVER_USER_CONTEXT_DATA_CHARS,     extra.size() + 2},
        };
        const json data = parse_pinned(body, chat, true);
        const auto plan = server_client_prefix(req, data, vocab, sessions);
        server_tokens out;
        server_prompt_points pts;
        int64_t conv = 0;
        bool used_trimmed = false;
        require(plan.build_prompt(pub, false, 4096, out, pts, conv, &used_trimmed) && used_trimmed,
                "closed fallback checkpoint switches cleanly to trimmed tail and reports used_trimmed");
        const std::string s = common_detokenize(vocab, out.get_tokens(), true);
        require(s.find("old tail<|im_end|>\n<|im_start|>user\nreal question") != std::string::npos &&
                s.find("extra mcp block") == std::string::npos,
                "no duplicated <|im_end|> on closed fallback checkpoint: " + s);
    }

    // 4. Context limit and framing overlap deduction.
    {
        server_prefix_tail tail;
        tail.suffix  = { 10, 11, 11, 20 };
        tail.framing = 2;
        tail.opening = 3;
        server_tokens published({ 7, 10, 11 }, false);
        int64_t opening = 0, ctx_end = 0;
        require(!server_adaptive_prefill::append_tail(published, tail, 5, opening, ctx_end) &&
                published.size() == 3 && opening == 0,
                "context limit leaves input intact");
        require(server_adaptive_prefill::append_tail(published, tail, 6, opening, ctx_end) &&
                published.get_tokens() == llama_tokens({ 7, 10, 11, 11, 20 }) && opening == 4,
                "deduplicate framing overlap and offset conversation opening");
    }

    return 0;
}
