#pragma once

#include "chat.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

using json = nlohmann::ordered_json;

// Parsed Anthropic Messages API `safeguards` configuration for Claude Code's
// server-side Auto Mode safety review (`dangerous_tool_use`).
struct server_anthropic_safeguard_config {
    bool enabled = false;

    std::string platform;
    std::string live_cwd;
    std::string home_dir;
    std::vector<std::string> trusted_dirs;
    bool block_reads_outside_working_directories = false;
    bool case_insensitive_paths = false;

    std::vector<std::string> allow_rules;
    std::vector<std::string> deny_rules;
    std::vector<std::string> ask_rules;

    json to_json() const;
    static server_anthropic_safeguard_config from_json(const json & j);
};

// Parse `safeguards` from an Anthropic `/v1/messages` request body.
// Returns a config with `enabled = true` when the request includes a
// `dangerous_tool_use` safeguard entry.
server_anthropic_safeguard_config server_anthropic_safeguard_parse(const json & raw_body);

// Evaluate all emitted tool calls against local rule-based safety checks and
// return the Anthropic `safeguard_results` JSON array.
json server_anthropic_safeguard_evaluate(
    const server_anthropic_safeguard_config & cfg,
    const std::vector<common_chat_tool_call> & tool_calls);
