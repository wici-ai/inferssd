// SPDX-License-Identifier: Apache-2.0
#include "adaptive-prefill.h"
#include "../server-http.h"
extern "C" {
#include "sha256/sha256.h"
}

#include <algorithm>
#include <cctype>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

bool server_prewarm_samples::observe(int32_t n_tokens, int64_t elapsed_us, double & foreground_tps) {
    if (n_tokens <= 0 || elapsed_us <= 0) return false;
    tokens += n_tokens;
    decode_us += elapsed_us;
    if (tokens < server_adaptive_prefill::sample_tokens) return false;
    idle_tps = 1e6 * tokens / decode_us;
    tokens = 0;
    decode_us = 0;
    // Smaller yield-friendly batches can be slower than ordinary foreground prefill.
    if (foreground_tps > 0) return false;
    foreground_tps = idle_tps;
    return true;
}

int32_t server_prewarm_samples::batch_limit(double foreground_tps, int32_t max_batch) const {
    // The worker services foreground requests between batches. Aim for half a second of
    // idle compute per dispatch, starting with the same sample used by a cold foreground turn.
    const double tps = idle_tps > 0 ? idle_tps : foreground_tps;
    const double target = tps > 0 ? tps * 0.5 : server_adaptive_prefill::sample_tokens;
    return int32_t(std::clamp(target, 1.0, double(max_batch)));
}

namespace {

bool is_valid_sha256(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

size_t find_tokens(const llama_tokens & haystack, const llama_tokens & needle) {
    if (needle.empty() || needle.size() > haystack.size()) {
        return std::string::npos;
    }
    const auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end());
    return it == haystack.end() ? std::string::npos : size_t(it - haystack.begin());
}

bool ends_with_tokens(const llama_tokens & tokens, size_t len, const llama_tokens & suffix) {
    return !suffix.empty() && len >= suffix.size() &&
           std::equal(suffix.begin(), suffix.end(), tokens.begin() + (len - suffix.size()));
}

// Slice `data["prompt"]` starting at `cut_chars`, omitting sorted non-overlapping `remove_ranges`
// inside [cut_chars, prompt.size()), while keeping every surviving input span tracked literally.
server_prefix_tail tokenize_slice(const llama_vocab * vocab,
                                  const json & data,
                                  size_t cut_chars,
                                  const std::vector<std::pair<size_t, size_t>> & remove_ranges,
                                  const llama_tokens & prepend,
                                  size_t context_end_chars = 0) {
    const std::string & prompt = data.at("prompt").get_ref<const std::string &>();
    const json & spans         = data.at("chat_input_spans");
    if (cut_chars > prompt.size() || !spans.is_array()) {
        return {};
    }
    std::string out_prompt;
    out_prompt.reserve(prompt.size() - cut_chars);
    size_t cursor = cut_chars;
    for (const auto & [off, len] : remove_ranges) {
        if (off < cursor || off + len > prompt.size()) {
            return {};
        }
        out_prompt.append(prompt, cursor, off - cursor);
        cursor = off + len;
    }
    out_prompt.append(prompt, cursor, prompt.size() - cursor);
    if (out_prompt.empty() && prepend.empty()) {
        return {};
    }

    const auto map_pos = [&](size_t pos) -> size_t {
        size_t removed = 0;
        for (const auto & [off, len] : remove_ranges) {
            if (pos <= off) {
                break;
            }
            removed += std::min(pos - off, len);
        }
        return pos - cut_chars - removed;
    };

    json tail = {
        { "prompt",           std::move(out_prompt) },
        { "chat_input_spans", json::array() },
    };
    for (const auto & span : spans) {
        const size_t s_off = span.at(0).get<size_t>();
        const size_t s_len = span.at(1).get<size_t>();
        const size_t a     = std::max(s_off, cut_chars);
        const size_t b     = s_off + s_len;
        if (b <= a || a >= prompt.size()) {
            continue;
        }
        size_t seg = a;
        for (const auto & [off, len] : remove_ranges) {
            if (off + len <= seg) {
                continue;
            }
            if (off >= b) {
                break;
            }
            if (off > seg) {
                tail["chat_input_spans"].push_back({ map_pos(seg), off - seg });
            }
            seg = std::min(b, off + len);
        }
        if (b > seg) {
            tail["chat_input_spans"].push_back({ map_pos(seg), b - seg });
        }
    }

    try {
        server_prefix_tail result;
        llama_tokens body = tokenize_chat_prompt(vocab, tail, false);
        const size_t opening_end = data.value("conversation_prefix_chars", size_t(0));
        if (opening_end > cut_chars) {
            tail["conversation_prefix_chars"] = map_pos(opening_end);
            result.opening = server_prompt_prefix_tokens(vocab, tail, body, "conversation_prefix_chars", false);
        }
        if (context_end_chars > cut_chars && context_end_chars < prompt.size()) {
            tail["context_end_chars"] = map_pos(context_end_chars);
            result.context_end = server_prompt_prefix_tokens(vocab, tail, body, "context_end_chars", false);
        }
        if (!prepend.empty()) {
            result.suffix.reserve(prepend.size() + body.size());
            result.suffix.insert(result.suffix.end(), prepend.begin(), prepend.end());
            result.suffix.insert(result.suffix.end(), body.begin(), body.end());
            result.framing = prepend.size();
            if (result.opening > 0) {
                result.opening += int64_t(prepend.size());
            }
            if (result.context_end > 0) {
                result.context_end += int64_t(prepend.size());
            }
        } else {
            result.suffix = std::move(body);
        }
        return result;
    } catch (const std::exception &) {
        return {};
    }
}

std::string hash_conversation(const std::string & digest,
                              const std::string & session,
                              const llama_tokens & opening_tokens,
                              int64_t opening_len) {
    std::string key = digest;
    key.push_back('\0');
    if (!session.empty()) {
        key += session;
        key.push_back('\0');
    }
    const size_t count = opening_len > 0 && size_t(opening_len) <= opening_tokens.size()
            ? size_t(opening_len)
            : opening_tokens.size();
    for (size_t i = 0; i < count; ++i) {
        const uint32_t tok = static_cast<uint32_t>(opening_tokens[i]);
        key.push_back(char(tok & 0xff));
        key.push_back(char((tok >> 8) & 0xff));
        key.push_back(char((tok >> 16) & 0xff));
        key.push_back(char((tok >> 24) & 0xff));
    }
    unsigned char hash[SHA256_DIGEST_SIZE];
    sha256_hash(hash, reinterpret_cast<const unsigned char *>(key.data()), key.size());
    return std::string(reinterpret_cast<const char *>(hash), sizeof(hash));
}

} // namespace

bool server_adaptive_sessions::contains(const std::string & key) const {
    std::lock_guard<std::mutex> lock(mutex);
    return std::find(selected.begin(), selected.end(), key) != selected.end();
}

void server_adaptive_sessions::remember(const std::string & key) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = std::find(selected.begin(), selected.end(), key);
    if (it != selected.end()) {
        selected.erase(it);
    }
    selected.push_back(key);
    if (selected.size() > 128) {
        selected.pop_front();
    }
}

void server_adaptive_sessions::clear() {
    std::lock_guard<std::mutex> lock(mutex);
    selected.clear();
}

std::string server_pinned_prefix_header(const server_http_req & req) {
    for (const auto & [key, value] : req.headers) {
        std::string lower = key;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == "x-wici-prefill-prefix") {
            return is_valid_sha256(value) ? value : std::string();
        }
    }
    return {};
}

bool server_adaptive_prefill::worth_trimming(double estimated_seconds, int remaining_tokens) const {
    return has_trimmed() && estimated_seconds >= max_prefill_seconds && remaining_tokens > 0 &&
           trimmed.suffix.size() < size_t(remaining_tokens);
}

bool server_adaptive_prefill::append_tail(server_tokens & prefix,
                                          const server_prefix_tail & tail,
                                          size_t context_limit,
                                          int64_t & out_conversation_prefix,
                                          int64_t & out_context_prefix) {
    const auto & tokens = prefix.get_tokens();
    if (tokens.empty() || tail.suffix.empty()) {
        return false;
    }
    size_t overlap = std::min({ tokens.size(), tail.suffix.size(), tail.framing });
    while (overlap > 0 && !std::equal(tokens.end() - overlap, tokens.end(), tail.suffix.begin())) {
        --overlap;
    }
    if (tokens.size() + tail.suffix.size() - overlap >= context_limit) {
        return false;
    }
    const int64_t base = int64_t(tokens.size() - overlap);
    out_conversation_prefix = tail.opening > int64_t(overlap) ? base + tail.opening : 0;
    out_context_prefix      = tail.context_end > int64_t(overlap) ? base + tail.context_end : 0;
    for (size_t i = overlap; i < tail.suffix.size(); ++i) {
        prefix.push_back(tail.suffix[i]);
    }
    return true;
}

bool server_adaptive_prefill::build_prompt(const server_prompt_cache::published_entry & published,
                                           bool use_trimmed,
                                           size_t context_limit,
                                           server_tokens & out_tokens,
                                           server_prompt_points & out_points,
                                           int64_t & out_conversation_prefix,
                                           bool * out_used_trimmed) const {
    if (!active() || published.tokens.empty() || published.tokens.has_mtmd) {
        return false;
    }
    if (use_trimmed && !has_trimmed()) {
        return false;
    }
    const llama_tokens & src = published.tokens.get_tokens();
    const auto checkpoint_before = [&](size_t limit) -> size_t {
        for (auto it = published.checkpoints.rbegin(); it != published.checkpoints.rend(); ++it) {
            if (size_t(*it) <= limit) {
                return size_t(*it);
            }
        }
        return 0;
    };

    size_t cut = 0;
    bool used_trimmed = use_trimmed;
    const server_prefix_tail * tail = use_trimmed ? &trimmed : &full;

    if (mode == splice_mode::system_context) {
        bool matched_anchor = false;
        if (anchor.size() >= 2) {
            if (ends_with_tokens(src, src.size(), anchor)) {
                cut = src.size();
                matched_anchor = true;
            } else {
                for (auto it = published.checkpoints.rbegin(); it != published.checkpoints.rend(); ++it) {
                    if (ends_with_tokens(src, size_t(*it), anchor)) {
                        cut = size_t(*it);
                        matched_anchor = true;
                        break;
                    }
                }
            }
        }
        if (!matched_anchor) {
            const size_t user_pos = find_tokens(src, user_open);
            cut = user_pos == std::string::npos ? src.size() : checkpoint_before(user_pos);
            if (cut == 0) {
                return false;
            }
            // If the fallback checkpoint already closed the system turn, inline user extras cannot
            // follow without reopening a turn; attach the clean post-system tail instead.
            if (!use_trimmed && ends_with_tokens(src, cut, system_close) && !trimmed.empty()) {
                tail = &trimmed;
                used_trimmed = true;
            }
        }
    } else if (mode == splice_mode::user_context) {
        const size_t user_pos = find_tokens(src, user_open);
        if (!user_open.empty() && user_pos == std::string::npos) {
            if (use_trimmed || system_fallback.empty()) {
                return false;
            }
            cut  = src.size();
            tail = &system_fallback;
        } else {
            cut = src.size();
        }
    } else { // system_only
        const size_t user_pos = find_tokens(src, user_open);
        cut = user_pos == std::string::npos ? src.size() : checkpoint_before(user_pos);
        if (cut == 0) {
            return false;
        }
    }

    if (cut == 0 || cut > src.size() || !tail || tail->empty()) {
        return false;
    }
    server_tokens prefix(llama_tokens(src.begin(), src.begin() + cut), false);
    int64_t conv_prefix = 0;
    int64_t ctx_prefix  = 0;
    if (!append_tail(prefix, *tail, context_limit, conv_prefix, ctx_prefix)) {
        return false;
    }
    out_tokens              = std::move(prefix);
    out_points              = {};
    out_points.n_shared     = int64_t(cut);
    out_points.n_context    = ctx_prefix > int64_t(cut) ? ctx_prefix : 0;
    out_conversation_prefix = conv_prefix;
    if (out_used_trimmed != nullptr) {
        *out_used_trimmed = used_trimmed;
    }
    return true;
}

server_adaptive_prefill server_client_prefix(const server_http_req & req,
                                             const json & data,
                                             const llama_vocab * vocab,
                                             const server_adaptive_sessions & sessions) {
    const std::string digest = server_pinned_prefix_header(req);
    if (digest.empty() || !vocab || !data.contains("prefix_splice") || !data.at("prefix_splice").is_object() ||
            !data.contains("prompt") || !data.at("prompt").is_string() ||
            !data.contains("chat_input_spans") || !data.at("chat_input_spans").is_array()) {
        return {};
    }
    std::string session;
    for (const auto & [key, value] : req.headers) {
        std::string lower = key;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == "session_id" || lower == "x-claude-code-session-id") {
            session = value;
        }
    }

    const json & splice          = data.at("prefix_splice");
    const std::string mode_str   = splice.value("mode", std::string());
    const size_t prefix_chars    = splice.value("prefix_chars", size_t(0));
    const size_t sys_end_chars   = splice.value("system_end_chars", size_t(0));
    const std::string sys_close  = splice.value("system_close", std::string());
    const std::string user_open  = splice.value("user_open", std::string());
    const bool has_user_extras   = splice.value("has_user_extras", false);
    const bool has_reply         = splice.value("has_reply", false);

    server_adaptive_prefill plan;
    plan.digest    = digest;
    plan.has_reply = has_reply;
    if (!sys_close.empty()) {
        plan.system_close = common_tokenize(vocab, sys_close, false, true);
    }
    if (!user_open.empty()) {
        plan.user_open = common_tokenize(vocab, user_open, false, true);
    }

    if (mode_str == "system_context") {
        plan.mode = server_adaptive_prefill::splice_mode::system_context;
        const llama_tokens head = server_prompt_head_tokens(vocab, data, prefix_chars);
        if (!head.empty()) {
            const size_t keep = std::min<size_t>(6, head.size());
            plan.anchor.assign(head.end() - keep, head.end());
        }
        if (has_user_extras) {
            plan.full    = tokenize_slice(vocab, data, prefix_chars, {}, {}, sys_end_chars);
            plan.trimmed = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close);
        } else {
            plan.full = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close);
        }
    } else if (mode_str == "user_context") {
        plan.mode            = server_adaptive_prefill::splice_mode::user_context;
        plan.full            = tokenize_slice(vocab, data, prefix_chars, {}, {});
        plan.system_fallback = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close);
        if (has_user_extras && splice.contains("trim_ranges") && splice.at("trim_ranges").is_array()) {
            std::vector<std::pair<size_t, size_t>> ranges;
            for (const auto & item : splice.at("trim_ranges")) {
                if (item.is_array() && item.size() == 2) {
                    ranges.emplace_back(item[0].get<size_t>(), item[1].get<size_t>());
                }
            }
            if (!ranges.empty()) {
                plan.trimmed = tokenize_slice(vocab, data, prefix_chars, ranges, {});
            }
        }
    } else if (mode_str == "system_only") {
        plan.mode = server_adaptive_prefill::splice_mode::system_only;
        plan.full = tokenize_slice(vocab, data, sys_end_chars, {}, plan.system_close);
    } else {
        return {};
    }

    if (!plan.active()) {
        return {};
    }
    if (plan.has_trimmed()) {
        plan.conversation = hash_conversation(digest, session, plan.trimmed.suffix, plan.trimmed.opening);
        plan.continuing   = has_reply && sessions.contains(plan.conversation);
    }
    return plan;
}
