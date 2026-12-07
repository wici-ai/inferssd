// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../server-common.h"

#include <deque>
#include <mutex>

struct server_http_req;

// Only hashes of selected conversations are retained in memory, scoped to one model load.
struct server_adaptive_sessions {
    bool contains(const std::string & key) const;
    void remember(const std::string & key);
    void clear();

private:
    mutable std::mutex mutex;
    std::deque<std::string> selected;
};

// A first-turn alternative selected by the desktop for this model and client credential.
struct server_adaptive_prefill {
    static constexpr int sample_tokens = 32;
    std::string digest;
    llama_tokens suffix;          // closes the preceding turn, then opens the real user turn
    size_t framing = 0;           // only template tokens before user content can overlap the cache
    int64_t probe_start_us = 0;   // worker thread, only while measuring the first prompt batch

    std::string conversation;
    bool continuing = false;
    int64_t opening = 0;          // rendered suffix tokens through the opening user messages

    bool worth_restoring(double estimated_seconds, int remaining_tokens) const;
    bool append_turn(server_tokens & published, size_t context_limit, int64_t & conversation_prefix) const;
};

server_adaptive_prefill server_client_prefix(const server_http_req & req, const nlohmann::ordered_json & chat,
        const server_chat_params & params, const llama_vocab * vocab, const server_adaptive_sessions & sessions);
