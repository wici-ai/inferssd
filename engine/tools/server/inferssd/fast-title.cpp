// SPDX-License-Identifier: Apache-2.0
#include "fast-title.h"
#include "../server-common.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back((char) std::tolower(c));
    }
    return out;
}

bool contains_icase(const std::string & lower_haystack, std::string_view lower_needle) {
    return lower_haystack.find(lower_needle) != std::string::npos;
}

// Decode one UTF-8 codepoint starting at `i`, advancing `i` past the sequence.
// Returns true and sets `cp` on valid UTF-8; returns false and advances `i` by 1 on an invalid byte.
bool next_utf8_cp(std::string_view s, size_t & i, uint32_t & cp) {
    if (i >= s.size()) {
        return false;
    }
    const unsigned char b0 = (unsigned char) s[i];
    if (b0 < 0x80) {
        cp = b0;
        ++i;
        return true;
    }
    if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        const unsigned char b1 = (unsigned char) s[i + 1];
        if ((b1 & 0xC0) == 0x80) {
            const uint32_t v = ((uint32_t) (b0 & 0x1F) << 6) | (uint32_t) (b1 & 0x3F);
            if (v >= 0x80) {
                cp = v;
                i += 2;
                return true;
            }
        }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        const unsigned char b1 = (unsigned char) s[i + 1];
        const unsigned char b2 = (unsigned char) s[i + 2];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            const uint32_t v = ((uint32_t) (b0 & 0x0F) << 12) | ((uint32_t) (b1 & 0x3F) << 6) | (uint32_t) (b2 & 0x3F);
            if (v >= 0x800 && !(v >= 0xD800 && v <= 0xDFFF)) {
                cp = v;
                i += 3;
                return true;
            }
        }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        const unsigned char b1 = (unsigned char) s[i + 1];
        const unsigned char b2 = (unsigned char) s[i + 2];
        const unsigned char b3 = (unsigned char) s[i + 3];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            const uint32_t v = ((uint32_t) (b0 & 0x07) << 18) | ((uint32_t) (b1 & 0x3F) << 12) |
                               ((uint32_t) (b2 & 0x3F) << 6) | (uint32_t) (b3 & 0x3F);
            if (v >= 0x10000 && v <= 0x10FFFF) {
                cp = v;
                i += 4;
                return true;
            }
        }
    }
    ++i;
    return false;
}

size_t utf16_units_of(std::string_view s) {
    size_t units = 0;
    for (size_t i = 0; i < s.size();) {
        uint32_t cp = 0;
        if (next_utf8_cp(s, i, cp)) {
            units += cp > 0xFFFF ? 2 : 1;
        }
    }
    return units;
}

// Collapse ASCII whitespace/control bytes into single spaces, keeping valid UTF-8 sequences intact.
std::string normalize_single_line(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool in_space = true;
    for (size_t i = 0; i < s.size();) {
        const size_t start = i;
        uint32_t     cp    = 0;
        if (!next_utf8_cp(s, i, cp)) {
            continue;
        }
        if (cp <= 0x20 || cp == 0x7F) {
            if (!in_space) {
                out.push_back(' ');
                in_space = true;
            }
        } else {
            out.append(s.data() + start, i - start);
            in_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

// Strip common leading Markdown markers (# heading, list bullets, blockquote) and symmetric outer quotes.
std::string clean_line_for_title(std::string_view raw_line) {
    std::string s = normalize_single_line(raw_line);
    while (!s.empty()) {
        if (s[0] == '#') {
            size_t k = 0;
            while (k < s.size() && s[k] == '#') {
                ++k;
            }
            if (k < s.size() && s[k] == ' ') {
                s.erase(0, k + 1);
                continue;
            }
        } else if (s.size() >= 2 && (s[0] == '-' || s[0] == '*' || s[0] == '>') && s[1] == ' ') {
            s.erase(0, 2);
            continue;
        }
        break;
    }
    while (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        s = normalize_single_line(std::string_view(s).substr(1, s.size() - 2));
    }
    // Skip bare code fence lines like ``` or ```python
    if (s.compare(0, 3, "```") == 0) {
        return std::string();
    }
    return s;
}

// Truncate valid UTF-8 `s` so that its UTF-16 code-unit length (and therefore also its Unicode codepoint length)
// is at most `max_units`, never splitting a multi-byte UTF-8 sequence.
std::string truncate_utf8(const std::string & s, size_t max_units) {
    if (max_units == 0) {
        return std::string();
    }
    if (utf16_units_of(s) <= max_units) {
        return s;
    }

    const bool   use_ellipsis = max_units > 3;
    const size_t budget       = use_ellipsis ? max_units - 3 : max_units;
    size_t       cut          = 0;
    size_t       units        = 0;
    for (size_t i = 0; i < s.size();) {
        const size_t start = i;
        uint32_t     cp    = 0;
        if (!next_utf8_cp(s, i, cp)) {
            continue;
        }
        const size_t u = cp > 0xFFFF ? 2 : 1;
        if (units + u > budget) {
            break;
        }
        units += u;
        cut = i;
        (void) start;
    }

    if (!use_ellipsis) {
        return s.substr(0, cut);
    }

    size_t snapped = cut;
    // If cutting in the middle of an ASCII word, snap back to the preceding space when doing so keeps >= 60% of the
    // prefix so words aren't chopped awkwardly.
    if (snapped > 0 && snapped < s.size() &&
        std::isalnum((unsigned char) s[snapped - 1]) && std::isalnum((unsigned char) s[snapped])) {
        const size_t space = s.rfind(' ', snapped - 1);
        if (space != std::string::npos && space * 5 >= snapped * 3) {
            snapped = space;
        }
    }
    while (snapped > 0 && std::string_view(" ,;:-").find(s[snapped - 1]) != std::string_view::npos) {
        --snapped;
    }
    if (snapped == 0) {
        snapped = cut;
    }
    return s.substr(0, snapped) + "...";
}

std::string pick_title_source(std::string_view raw_prompt) {
    size_t pos = 0;
    while (pos < raw_prompt.size()) {
        size_t nl = raw_prompt.find('\n', pos);
        if (nl == std::string_view::npos) {
            nl = raw_prompt.size();
        }
        std::string cleaned = clean_line_for_title(raw_prompt.substr(pos, nl - pos));
        if (!cleaned.empty()) {
            return cleaned;
        }
        pos = nl + 1;
    }
    return normalize_single_line(raw_prompt);
}

bool extract_user_message_text(const json & item, std::string & out) {
    out.clear();
    if (!item.is_object() || !item.contains("content")) {
        return false;
    }
    const json & content = item.at("content");
    if (content.is_string()) {
        out = content.get<std::string>();
        return true;
    }
    if (!content.is_array()) {
        return false;
    }
    for (const auto & part : content) {
        if (!part.is_object()) {
            continue;
        }
        if (part.contains("type") && part.at("type").is_string()) {
            const std::string & type = part.at("type").get_ref<const std::string &>();
            if (type != "input_text" && type != "text") {
                return false;
            }
        }
        if (part.contains("text") && part.at("text").is_string()) {
            if (!out.empty()) {
                out.push_back('\n');
            }
            out += part.at("text").get_ref<const std::string &>();
        }
    }
    return !out.empty();
}

} // namespace

std::optional<server_fast_title_result> server_responses_fast_title(
        const json &        body,
        const std::string & default_model) {
    if (!body.is_object() || !body.contains("text") || !body.at("text").is_object()) {
        return std::nullopt;
    }
    const json & text = body.at("text");
    if (!text.contains("format") || !text.at("format").is_object()) {
        return std::nullopt;
    }
    const json & format = text.at("format");
    if (!format.contains("type") || !format.at("type").is_string() || format.at("type") != "json_schema") {
        return std::nullopt;
    }

    const char * disable = std::getenv("INFERSSD_DISABLE_FAST_TITLE");
    if (disable != nullptr && disable[0] != '\0' && std::string_view(disable) != "0") {
        return std::nullopt;
    }

    if (!format.contains("schema") || !format.at("schema").is_object()) {
        return std::nullopt;
    }
    const json & schema = format.at("schema");
    if (!schema.contains("type") || !schema.at("type").is_string() || schema.at("type") != "object") {
        return std::nullopt;
    }
    if (!schema.contains("properties") || !schema.at("properties").is_object() || schema.at("properties").empty()) {
        return std::nullopt;
    }

    bool   has_title       = false;
    bool   has_description = false;
    size_t title_max_units = 60;
    size_t desc_max_units  = 200;
    for (auto it = schema.at("properties").begin(); it != schema.at("properties").end(); ++it) {
        const std::string & key  = it.key();
        const json &        prop = it.value();
        if (!prop.is_object() || !prop.contains("type") || !prop.at("type").is_string() || prop.at("type") != "string") {
            return std::nullopt;
        }
        size_t max_len = 0;
        if (prop.contains("maxLength") && prop.at("maxLength").is_number_integer()) {
            const int64_t v = prop.at("maxLength").get<int64_t>();
            if (v > 0) {
                max_len = (size_t) v;
            }
        }
        if (key == "title") {
            has_title = true;
            if (max_len > 0) {
                title_max_units = max_len;
            }
        } else if (key == "description") {
            has_description = true;
            if (max_len > 0) {
                desc_max_units = max_len;
            }
        } else {
            return std::nullopt;
        }
    }
    if (!has_title) {
        return std::nullopt;
    }
    if (!schema.contains("required") || !schema.at("required").is_array()) {
        return std::nullopt;
    }
    bool title_required = false;
    for (const auto & req_key : schema.at("required")) {
        if (!req_key.is_string()) {
            return std::nullopt;
        }
        const std::string & k = req_key.get_ref<const std::string &>();
        if (k == "title") {
            title_required = true;
        } else if (k != "description") {
            return std::nullopt;
        }
    }
    if (!title_required) {
        return std::nullopt;
    }

    if (!body.contains("input") || !body.at("input").is_array()) {
        return std::nullopt;
    }
    const json * last_user = nullptr;
    for (const auto & item : body.at("input")) {
        if (!item.is_object()) {
            continue;
        }
        if (item.contains("type") && item.at("type").is_string()) {
            const std::string & type = item.at("type").get_ref<const std::string &>();
            if (type == "function_call" || type == "function_call_output" ||
                type == "custom_tool_call" || type == "custom_tool_call_output") {
                return std::nullopt;
            }
        }
        if (item.contains("role") && item.at("role").is_string()) {
            const std::string & role = item.at("role").get_ref<const std::string &>();
            if (role == "assistant") {
                return std::nullopt;
            }
            if (role == "user") {
                last_user = &item;
            }
        }
    }
    if (last_user == nullptr) {
        return std::nullopt;
    }

    std::string user_text;
    if (!extract_user_message_text(*last_user, user_text)) {
        return std::nullopt;
    }

    static const std::string_view marker_lf   = "\nUser prompt:\n";
    static const std::string_view marker_crlf = "\r\nUser prompt:\r\n";
    size_t                        marker_pos  = user_text.find(marker_lf);
    size_t                        marker_len  = marker_lf.size();
    if (marker_pos == std::string::npos) {
        marker_pos = user_text.find(marker_crlf);
        marker_len = marker_crlf.size();
    }
    if (marker_pos == std::string::npos || marker_pos > 4096) {
        return std::nullopt;
    }

    const std::string format_name  = format.contains("name") && format.at("name").is_string() ?
                                         format.at("name").get<std::string>() : std::string();
    const std::string lower_header = ascii_lower(std::string_view(user_text).substr(0, marker_pos));
    if (!contains_icase(lower_header, "title")) {
        return std::nullopt;
    }
    const bool known_app_title = format_name == "codex_output_schema" ||
                                 contains_icase(lower_header, "short title") ||
                                 contains_icase(lower_header, "task title") ||
                                 contains_icase(lower_header, "ui title") ||
                                 contains_icase(lower_header, "chat title") ||
                                 contains_icase(lower_header, "conversation title");
    if (!known_app_title) {
        return std::nullopt;
    }

    const std::string_view raw_prompt = std::string_view(user_text).substr(marker_pos + marker_len);
    std::string            title      = truncate_utf8(pick_title_source(raw_prompt), title_max_units);
    if (title.empty()) {
        title = truncate_utf8("New chat", title_max_units);
    }

    json content_obj = json::object();
    content_obj["title"] = title;
    if (has_description) {
        std::string description = truncate_utf8(normalize_single_line(raw_prompt), desc_max_units);
        if (description.empty()) {
            description = truncate_utf8(title, desc_max_units);
        }
        content_obj["description"] = description;
    }
    const std::string content_text = content_obj.dump();

    const bool        stream  = body.contains("stream") && body.at("stream").is_boolean() && body.at("stream").get<bool>();
    std::string       model   = body.contains("model") && body.at("model").is_string() ?
                                    body.at("model").get<std::string>() : std::string();
    if (model.empty()) {
        model = default_model;
    }
    const std::string resp_id = "resp_" + random_string();
    const std::string msg_id  = "msg_" + random_string();
    const std::time_t now     = std::time(nullptr);

    const json usage_json = {
        {"input_tokens",         0},
        {"output_tokens",        0},
        {"total_tokens",         0},
        {"input_tokens_details", json { {"cached_tokens", 0} }},
    };
    const json content_part = {
        {"type",        "output_text"},
        {"annotations", json::array()},
        {"logprobs",    json::array()},
        {"text",        content_text},
    };
    const json output_item = {
        {"content", json::array({ content_part })},
        {"id",      msg_id},
        {"role",    "assistant"},
        {"status",  "completed"},
        {"type",    "message"},
    };

    server_fast_title_result res;
    res.stream = stream;
    res.title  = std::move(title);

    if (!stream) {
        res.payload = {
            {"completed_at", now},
            {"created_at",   now},
            {"id",           resp_id},
            {"model",        model},
            {"object",       "response"},
            {"output",       json::array({ output_item })},
            {"status",       "completed"},
            {"usage",        usage_json},
        };
        return res;
    }

    res.payload = json::array({
        json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        },
        json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        },
        json {
            {"event", "response.output_item.added"},
            {"data", json {
                {"type", "response.output_item.added"},
                {"item", json {
                    {"content", json::array()},
                    {"id",      msg_id},
                    {"role",    "assistant"},
                    {"status",  "in_progress"},
                    {"type",    "message"},
                }},
            }},
        },
        json {
            {"event", "response.content_part.added"},
            {"data", json {
                {"type",    "response.content_part.added"},
                {"item_id", msg_id},
                {"part", json {
                    {"type", "output_text"},
                    {"text", ""},
                }},
            }},
        },
        json {
            {"event", "response.output_text.delta"},
            {"data", json {
                {"type",    "response.output_text.delta"},
                {"item_id", msg_id},
                {"delta",   content_text},
            }},
        },
        json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", msg_id},
                {"text",    content_text},
            }},
        },
        json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", msg_id},
                {"part",    content_part},
            }},
        },
        json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"item", output_item},
            }},
        },
        json {
            {"event", "response.completed"},
            {"data", json {
                {"type", "response.completed"},
                {"response", json {
                    {"id",         resp_id},
                    {"object",     "response"},
                    {"created_at", now},
                    {"status",     "completed"},
                    {"model",      model},
                    {"output",     json::array({ output_item })},
                    {"usage",      usage_json},
                }},
            }},
        },
    });
    return res;
}
