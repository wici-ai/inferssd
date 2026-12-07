// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prompt-cache.h"
#include "../server-common.h"

#include <deque>
#include <mutex>

struct server_http_req;

// Only hashes of conversations that trimmed optional user context are retained in memory,
// scoped to one model load.
struct server_adaptive_sessions {
    bool contains(const std::string & key) const;
    void remember(const std::string & key);
    void clear();

private:
    mutable std::mutex mutex;
    std::deque<std::string> selected;
};

// A rendered suffix ready to attach onto a published prefix checkpoint.
struct server_prefix_tail {
    llama_tokens suffix;
    size_t       framing     = 0; // leading template delimiter tokens eligible for boundary overlap dedup
    int64_t      opening     = 0; // suffix tokens through the opening user messages
    int64_t      context_end = 0; // optional suffix checkpoint after user context (before runtime env)

    bool empty() const { return suffix.empty(); }
};

// Caller-selected published prefix plan built from the converter's already-classified prompt spans.
// Always pins the base prefix to the published cache when available; when optional user-owned context
// (custom skills, MCP tools, project reminders) pushes estimated first-turn prefill to or past
// max_prefill_seconds, trims down to `trimmed` while preserving runtime environment and full dialogue.
struct server_adaptive_prefill {
    static constexpr int    sample_tokens       = 32;
    static constexpr double max_prefill_seconds = 40.0;

    enum class splice_mode {
        none,
        system_context, // two leading system messages; user extras sit at end of messages[1]
        user_context,   // single system section; published cache ends inside first user message
        system_only,    // splice after last leading system message
    };

    std::string digest;
    splice_mode mode = splice_mode::none;

    server_prefix_tail full;            // published prefix + user extras + runtime env + dialogue
    server_prefix_tail trimmed;         // published prefix + runtime env + dialogue (user extras dropped)
    server_prefix_tail system_fallback; // user_context requests paired with a system-only published cache

    llama_tokens anchor;       // trailing tokens right before user extras (for checkpoint matching)
    llama_tokens system_close; // template delimiter closing the last leading system message
    llama_tokens user_open;    // template delimiter opening the first user message

    std::string conversation;
    bool        has_reply      = false; // true on turn 2+ (assistant or tool already present)
    bool        continuing     = false; // true when this conversation already trimmed user extras
    bool        pinned         = false; // true once `full` replaced the raw prompt on this task
    int64_t     probe_start_us = 0;     // worker thread, only while measuring the first prompt batch

    bool active() const { return !digest.empty() && mode != splice_mode::none && !full.empty(); }
    bool has_trimmed() const { return !trimmed.empty() && trimmed.suffix.size() < full.suffix.size(); }

    bool worth_trimming(double estimated_seconds, int remaining_tokens) const;

    // Build `tokens`, `points` and `conversation_prefix` by attaching `use_trimmed ? trimmed : full`
    // onto a validated restorable checkpoint of `published`. Returns false if no valid cut fits.
    bool build_prompt(const server_prompt_cache::published_entry & published,
                      bool use_trimmed,
                      size_t context_limit,
                      server_tokens & out_tokens,
                      server_prompt_points & out_points,
                      int64_t & out_conversation_prefix,
                      bool * out_used_trimmed = nullptr) const;

    static bool append_tail(server_tokens & prefix,
                            const server_prefix_tail & tail,
                            size_t context_limit,
                            int64_t & out_conversation_prefix,
                            int64_t & out_context_prefix);
};

// Measurements from successful idle decode batches on the current model and backend.
struct server_prewarm_samples {
    int64_t tokens = 0;
    int64_t decode_us = 0;
    double idle_tps = 0;

    // Return true when idle work supplies the missing foreground estimate.
    bool observe(int32_t n_tokens, int64_t elapsed_us, double & foreground_tps);
    int32_t batch_limit(double foreground_tps, int32_t max_batch) const;
};

// Returns the validated 64-char lowercase hex digest from X-WiCi-Prefill-Prefix, or empty.
std::string server_pinned_prefix_header(const server_http_req & req);

// Builds a prefix plan directly from `data` produced by oaicompat_chat_params_parse().
server_adaptive_prefill server_client_prefix(const server_http_req & req,
                                             const nlohmann::ordered_json & data,
                                             const llama_vocab * vocab,
                                             const server_adaptive_sessions & sessions);
