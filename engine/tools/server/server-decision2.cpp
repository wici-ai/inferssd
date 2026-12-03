#include "server-decision2.h"

#include "chat.h"
#include "chat-auto-parser.h"
#include "common.h"
#include "server-common.h"
#include "../../src/llama-ext.h"
#include "../../src/llama-h2o-cygnet.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string_view>
#include <utility>

namespace {

constexpr size_t max_options = 255;
constexpr int json_depth_limit = 128;
constexpr const char * decision_type = "vllm-decision2";
constexpr const char * marker_prefix = "<<clef:";
constexpr const char * separator = "<<clef:sep>>";
constexpr const char * question_marker = "<<clef:question>>";
constexpr const char * option_marker = "<<clef:option>>";
constexpr const char * d1_marker_prefix = "<<d1omni:";
constexpr const char * d1_separator = "<<d1omni:sep>>";
constexpr const char * d1_state = "<<d1omni:state>>";
constexpr const char * d1_question = "<<d1omni:question>>";
constexpr const char * d1_option = "<<d1omni:option>>";
constexpr size_t d1_context = 16384;
constexpr size_t d1_image_text = 896;
constexpr size_t d1_audio_text = 15360;

// The publisher's c9f59748 runtime tokenizes the whole <option> segment together.
constexpr const char * legacy_systemone_template =
    R"jinja({% for q in questions %}{{ "Context:\n" }}{{ state if state is string else state | tojson(separators=[',', ':']) }})jinja"
    R"jinja({{ "\n\nTask type: " }}{{ q.type }}{{ "\nQuestion:\n" }})jinja"
    R"jinja({{ q.instructions if q.instructions is string else q.instructions | tojson(separators=[',', ':']) }}{{ "\nOptions:" }})jinja"
    R"jinja({% for o in q.options %}{{ sep }}{{ mark_option }}{{ "\n<option>\n" }}{% set d = o.description %})jinja"
    R"jinja({% if q.type == 'noul' and d is none %}{% set d = 'Yes' if o.key == 'true' else 'No' %}{% endif %})jinja"
    R"jinja({{ {'description': d, 'key': o.key} | tojson(separators=[',', ':']) }}{{ "\n</option>" }}{% endfor %})jinja"
    R"jinja({{ sep }}{{ mark_question }}{{ "\n\nSelect the single option best supported by the context and instructions.\nDecision:" }}{% endfor %})jinja";

const char * question_type_name(server_decision2_question_type type) {
    switch (type) {
        case server_decision2_question_type::choice: return "choice";
        case server_decision2_question_type::score:  return "score";
        case server_decision2_question_type::noul:   return "noul";
    }
    throw std::runtime_error("invalid Decision 2.0 question type");
}

llama_decision_order question_order(server_decision2_question_type type) {
    switch (type) {
        case server_decision2_question_type::choice: return LLAMA_DECISION_ORDER_QUESTION_CHOICE;
        case server_decision2_question_type::score:  return LLAMA_DECISION_ORDER_QUESTION_SCORE;
        case server_decision2_question_type::noul:   return LLAMA_DECISION_ORDER_QUESTION_NOUL;
    }
    throw std::runtime_error("invalid Decision 2.0 question type");
}

std::string model_meta_string(const llama_model * model, const char * key) {
    char value[256];
    const int32_t length = llama_model_meta_val_str(model, key, value, sizeof(value));
    return length < 0 ? std::string() : std::string(value);
}

bool parse_index(std::string_view value, size_t & result) {
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    return parsed.ec == std::errc() && parsed.ptr == end;
}

float parse_finite_float(const char * value, const std::string & key) {
    char * end = nullptr;
    const float result = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(result)) {
        throw std::runtime_error("invalid Decision 2.0 metadata: " + key);
    }
    return result;
}

bool is_payload(const json & value) {
    return value.is_string() || value.is_object() || value.is_array();
}

bool is_type(const json & value, const char * type) {
    return value.is_object() && value.contains("type") && value.at("type") == type;
}

void require_data_url(const json & value) {
    if (!value.is_string() || !string_starts_with(value.get_ref<const std::string &>(), "data:")) {
        throw std::invalid_argument("media must be data URLs");
    }
}

void require_text_only(const json & body) {
    if (body.contains("videos") && !body.at("videos").is_null() && !body.at("videos").empty()) {
        throw std::invalid_argument("\"videos\" is not supported");
    }
    bool has_media = false;
    for (const char * key : {"files", "images"}) {
        if (!body.contains(key) || body.at(key).is_null()) {
            continue;
        }
        const auto & files = body.at(key);
        if (!files.is_array()) {
            throw std::invalid_argument(std::string("\"") + key + "\" must be an array");
        }
        for (const auto & file : files) {
            require_data_url(file);
            has_media = true;
        }
    }

    const auto & state = body.at("state");
    const auto & messages = state.is_object() && state.contains("messages") ? state.at("messages") : state;
    if (messages.is_array()) {
        for (const auto & message : messages) {
            if (!message.is_object() || !message.contains("content") || !message.at("content").is_array()) {
                continue;
            }
            for (const auto & part : message.at("content")) {
                if (is_type(part, "image_url") && part.contains("image_url")) {
                    const auto & image = part.at("image_url");
                    require_data_url(image.is_object() && image.contains("url") ? image.at("url") : image);
                    has_media = true;
                } else if (is_type(part, "input_audio") && part.contains("input_audio")) {
                    const auto & audio = part.at("input_audio");
                    const auto data = audio.is_object() ? audio.value("data", audio.value("url", json())) : json();
                    if (!data.is_string() || string_starts_with(data.get_ref<const std::string &>(), "http") ||
                            string_starts_with(data.get_ref<const std::string &>(), "file://")) {
                        throw std::invalid_argument("audio must be base64 data");
                    }
                    has_media = true;
                }
            }
        }
    }
    if (has_media) {
        throw server_decision2_media_unsupported("This server does not support media input for decisions");
    }
}

json joint_state_and_media(const json & body, std::vector<raw_buffer> & files) {
    constexpr size_t max_files = 8;
    std::vector<std::pair<bool, raw_buffer>> ordered;
    auto append = [&](const json & input, bool audio) {
        if (!input.is_string()) {
            throw std::invalid_argument("media must be a data URL or base64-encoded audio");
        }
        const auto & url = input.get_ref<const std::string &>();
        if (string_starts_with(url, "http") || string_starts_with(url, "file:") ||
                (!audio && !string_starts_with(url, "data:"))) {
            throw std::invalid_argument("media must be a data URL or base64-encoded audio");
        }
        if (string_starts_with(url, "data:video/")) {
            throw server_decision2_media_unsupported("video input is not supported by this decision model");
        }
        if (ordered.size() == max_files) {
            throw std::invalid_argument("too many media files, the maximum is 8");
        }
        auto decoded = server_decode_inline_media(url);
        if (decoded.empty()) {
            throw std::invalid_argument("media must contain base64 data");
        }
        ordered.emplace_back(audio || string_starts_with(url, "data:audio/"), std::move(decoded));
    };
    if (body.contains("videos") && !body.at("videos").is_null() && !body.at("videos").empty()) {
        throw server_decision2_media_unsupported("video input is not supported by this decision model");
    }
    for (const char * key : {"files", "images", "audio"}) {
        const auto input = body.value(key, json());
        if (input.is_null()) {
            continue;
        }
        if (!input.is_array()) {
            throw std::invalid_argument(std::string(key) + " must be an array");
        }
        for (const auto & file : input) {
            append(file, std::string_view(key) == "audio");
        }
    }
    json state = body.at("state");
    auto & messages = state.is_object() && state.contains("messages") ? state.at("messages") : state;
    if (messages.is_array()) {
        for (auto & message : messages) {
            if (!message.is_object() || !message.contains("content") || !message.at("content").is_array()) {
                continue;
            }
            auto content = json::array();
            for (const auto & part : message.at("content")) {
                if (is_type(part, "image_url") && part.contains("image_url")) {
                    const auto & image = part.at("image_url");
                    append(image.is_object() ? image.value("url", json()) : image, false);
                } else if (is_type(part, "input_audio") && part.contains("input_audio")) {
                    const auto & audio = part.at("input_audio");
                    append(audio.is_object() ? audio.value("data", audio.value("url", json())) : json(), true);
                } else {
                    content.push_back(part);
                }
            }
            message["content"] = std::move(content);
        }
    }
    std::stable_sort(ordered.begin(), ordered.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    for (auto & file : ordered) {
        files.push_back(std::move(file.second));
    }
    return state;
}

json canonical_json(const json & value, bool escape_markers, int depth = 0, bool escape_media = false) {
    if (depth >= json_depth_limit) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(json_depth_limit) + " levels deep");
    }
    if (value.is_array()) {
        auto result = json::array();
        for (const auto & item : value) {
            result.push_back(canonical_json(item, escape_markers, depth + 1, escape_media));
        }
        return result;
    }
    if (value.is_object()) {
        std::map<std::string, json> sorted;
        for (const auto & [key, item] : value.items()) {
            sorted.emplace(key, canonical_json(item, escape_markers, depth + 1, escape_media));
        }
        auto result = json::object();
        for (auto & [key, item] : sorted) {
            result[key] = std::move(item);
        }
        return result;
    }
    if (escape_markers && value.is_string()) {
        auto text = value.get<std::string>();
        string_replace_all(text, marker_prefix, "<<clef ");
        if (escape_media) {
            string_replace_all(text, get_media_marker(), " ");
        }
        return text;
    }
    return value;
}

std::string escape_d1_special_tokens(const std::string & text) {
    const auto is_name = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::string out;
    size_t n_done = 0; // the chars of text that are in out
    for (size_t i = text.find("<|"); i != std::string::npos; i = text.find("<|", std::max(i + 1, n_done))) {
        size_t j = i + 2;
        while (j < text.size() && is_name(text[j])) {
            j++;
        }
        if (j > i + 2 && text.compare(j, 2, "|>") == 0) {
            out.append(text, n_done, i - n_done);
            out += "<\xC2\xA6";
            out.append(text, i + 2, j - i - 2);
            out += "\xC2\xA6>";
            n_done = j + 2;
        }
    }
    if (n_done == 0) {
        return text;
    }
    out.append(text, n_done, std::string::npos);
    return out;
}

static std::string decision_kev_render(const json & val, int indent = 0, int depth = 0) {
    if (depth >= json_depth_limit) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(json_depth_limit) + " levels deep");
    }
    const std::string pad(2 * indent, ' ');
    if (val.is_null()) {
        return "";
    }
    if (val.is_string()) {
        return val.get<std::string>();
    }
    if (val.is_boolean()) {
        return val.get<bool>() ? "True" : "False";
    }
    if (val.is_array()) {
        std::string out;
        for (const auto & item : val) {
            const std::string text = decision_kev_render(item, indent + 1, depth + 1);
            out += (out.empty() ? "" : "\n") + pad + "- " + text.substr(std::min(text.size(), text.find_first_not_of(" \t\n\r")));
        }
        return out;
    }
    if (val.is_object()) {
        std::string out;
        for (const auto & [key, item] : val.items()) {
            const bool is_nested = item.is_object() || item.is_array();
            out += (out.empty() ? "" : "\n") + pad + key + (is_nested ? ":\n" : ": ") + decision_kev_render(item, is_nested ? indent + 1 : 0, depth + 1);
        }
        return out;
    }
    return val.dump();
}

// same result as std::regex_replace with <\|([A-Za-z0-9_]+)\|>
// std::regex is not used: libstdc++ recurses for each char, a long input overflows the stack
json escape_d1_prompt(const json & value, bool has_media, int depth = 0) {
    if (depth >= json_depth_limit) {
        throw std::invalid_argument("decision JSON exceeds the maximum nesting depth");
    }
    if (value.is_string()) {
        auto text = escape_d1_special_tokens(value.get<std::string>());
        string_replace_all(text, d1_marker_prefix, "<<d1omni ");
        if (has_media) {
            string_replace_all(text, get_media_marker(), " ");
        }
        return text;
    }
    if (value.is_array()) {
        auto result = json::array();
        for (const auto & item : value) {
            result.push_back(escape_d1_prompt(item, has_media, depth + 1));
        }
        return result;
    }
    if (value.is_object()) {
        auto result = json::object();
        for (const auto & [key, item] : value.items()) {
            result[escape_d1_special_tokens(key)] = escape_d1_prompt(item, has_media, depth + 1);
        }
        return result;
    }
    return value;
}

json escape_control_tokens(const json & value, const std::vector<std::string> & controls, bool has_media, int depth = 0) {
    if (depth >= json_depth_limit) {
        throw std::invalid_argument("decision JSON exceeds the maximum nesting depth");
    }
    if (value.is_string()) {
        auto text = value.get<std::string>();
        if (has_media) {
            string_replace_all(text, get_media_marker(), " ");
        }
        for (const auto & control : controls) {
            const unsigned char first = control.front();
            const size_t n = first < 0x80 ? 1 : first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
            string_replace_all(text, control, control.substr(0, n) + "\xe2\x80\x8b" + control.substr(n));
        }
        return text;
    }
    if (value.is_array()) {
        auto result = json::array();
        for (const auto & item : value) {
            result.push_back(escape_control_tokens(item, controls, has_media, depth + 1));
        }
        return result;
    }
    if (value.is_object()) {
        auto result = json::object();
        for (const auto & [key, item] : value.items()) {
            result[escape_control_tokens(key, controls, has_media, depth + 1).get<std::string>()] =
                escape_control_tokens(item, controls, has_media, depth + 1);
        }
        return result;
    }
    return value;
}

// H2O uses Python-compatible text serialization, ported from llama.cpp b12900 (441d04598).
// one code point of UTF-8 text at s[i], i moves past it; an invalid byte is read as is
static uint32_t decision_utf8_next(const std::string & s, size_t & i) {
    const unsigned char c = s[i];
    size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 1;
    if (i + n > s.size()) {
        n = 1;
    }
    uint32_t cp = n == 1 ? c : n == 2 ? (c & 0x1f) : n == 3 ? (c & 0x0f) : (c & 0x07);
    for (size_t k = 1; k < n; k++) {
        cp = (cp << 6) | (s[i + k] & 0x3f);
    }
    i += n;
    return cp;
}

// str.isspace() of Python
static bool decision_py_isspace(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

static std::string decision_py_rstrip(const std::string & s) {
    size_t end = 0;
    for (size_t i = 0; i < s.size();) {
        if (!decision_py_isspace(decision_utf8_next(s, i))) {
            end = i;
        }
    }
    return s.substr(0, end);
}

static std::string decision_py_lstrip(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t next = i;
        if (!decision_py_isspace(decision_utf8_next(s, next))) {
            break;
        }
        i = next;
    }
    return s.substr(i);
}

// a code point as JSON escapes, a surrogate pair above the BMP
static std::string decision_py_escape_cp(uint32_t cp) {
    if (cp < 0x10000) {
        return string_format("\\u%04x", cp);
    }
    cp -= 0x10000;
    return string_format("\\u%04x\\u%04x", 0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
}

// repr() of a Python float: the shortest digits that read back the same, in exponent form below 1e-4 and from 1e16
static std::string decision_py_float(double v) {
    char buf[64];
    // the fewest digits that read back the same
    for (int prec = 0; prec < 17; prec++) {
        snprintf(buf, sizeof(buf), "%.*e", prec, v);
        if (std::strtod(buf, nullptr) == v) {
            break;
        }
    }
    const std::string sci(buf); // for example "-1.25e+03"
    const size_t pos_e = sci.find('e');
    const int    exp   = std::atoi(sci.c_str() + pos_e + 1);
    std::string sign;
    std::string digits;
    for (size_t i = 0; i < pos_e; i++) {
        if (sci[i] == '-') {
            sign = "-";
        } else if (sci[i] != '.') {
            digits += sci[i];
        }
    }
    const int n = (int) digits.size();
    if (exp < -4 || exp >= 16) {
        return sign + digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + string_format("e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    }
    if (exp >= n - 1) {
        return sign + digits + std::string(exp - (n - 1), '0') + ".0";
    }
    if (exp >= 0) {
        return sign + digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
    }
    return sign + "0." + std::string(-exp - 1, '0') + digits;
}

static void decision_py_str(std::string & out, const std::string & s, bool ensure_ascii) {
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        switch (c) {
            case '"':  out += "\\\""; i++; continue;
            case '\\': out += "\\\\"; i++; continue;
            case '\b': out += "\\b";  i++; continue;
            case '\f': out += "\\f";  i++; continue;
            case '\n': out += "\\n";  i++; continue;
            case '\r': out += "\\r";  i++; continue;
            case '\t': out += "\\t";  i++; continue;
            default:   break;
        }
        if (c < 0x20 || (ensure_ascii && c == 0x7f)) {
            out += string_format("\\u%04x", c);
            i++;
        } else if (c < 0x80 || !ensure_ascii) {
            out += (char) c;
            i++;
        } else {
            out += decision_py_escape_cp(decision_utf8_next(s, i));
        }
    }
    out += '"';
}

// json.dumps() of Python: indent < 0 is no indent, keys stay in their order
static void decision_py_dump(std::string & out, const json & val, int indent, int level, const std::string & item_sep, const std::string & key_sep, bool ensure_ascii) {
    if (level >= json_depth_limit) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(json_depth_limit) + " levels deep");
    }
    const auto newline = [&](int lvl) {
        return indent < 0 ? std::string() : "\n" + std::string(indent * lvl, ' ');
    };
    if (val.is_null()) {
        out += "null";
    } else if (val.is_boolean()) {
        out += val.get<bool>() ? "true" : "false";
    } else if (val.is_number_float()) {
        out += decision_py_float(val.get<double>());
    } else if (val.is_number()) {
        out += val.dump();
    } else if (val.is_string()) {
        decision_py_str(out, val.get<std::string>(), ensure_ascii);
    } else if (val.is_array()) {
        if (val.empty()) {
            out += "[]";
            return;
        }
        out += "[" + newline(level + 1);
        for (size_t i = 0; i < val.size(); i++) {
            if (i > 0) {
                out += item_sep + newline(level + 1);
            }
            decision_py_dump(out, val.at(i), indent, level + 1, item_sep, key_sep, ensure_ascii);
        }
        out += newline(level) + "]";
    } else if (val.is_object()) {
        if (val.empty()) {
            out += "{}";
            return;
        }
        out += "{" + newline(level + 1);
        bool first = true;
        for (const auto & [key, item] : val.items()) {
            if (!first) {
                out += item_sep + newline(level + 1);
            }
            first = false;
            decision_py_str(out, key, ensure_ascii);
            out += key_sep;
            decision_py_dump(out, item, indent, level + 1, item_sep, key_sep, ensure_ascii);
        }
        out += newline(level) + "}";
    }
}

static std::string decision_py_dumps(const json & val, int indent, const std::string & item_sep, const std::string & key_sep, bool ensure_ascii) {
    std::string out;
    decision_py_dump(out, val, indent, 0, item_sep, key_sep, ensure_ascii);
    return out;
}

void parse_options(const json & question, server_decision2_item & item, bool d1_omni, bool label_head = false) {
    const auto error = [&item](const std::string & message) {
        return std::invalid_argument("questions." + item.id + ": " + message);
    };
    const auto type = question.value("type", json());
    const auto criteria = question.value("criteria", json());
    if (type == "choice") {
        item.type = server_decision2_question_type::choice;
        const bool allow_single = d1_omni || label_head;
        if (!criteria.is_object() || criteria.size() < (allow_single ? 1 : 2)) {
            throw error(allow_single ? "\"criteria\" must be a non-empty object" : "\"criteria\" must be an object with at least 2 options");
        }
        if (criteria.size() > max_options) {
            throw error("this model supports at most " + std::to_string(max_options) + " options");
        }
        for (const auto & [key, description] : criteria.items()) {
            if (!d1_omni && !label_head && (key.empty() || !(description.is_null() || is_payload(description)))) {
                throw error("option keys must be non-empty, descriptions must be null, text, an object or an array");
            }
            item.options.push_back({key, description});
        }
    } else if (type == "score") {
        item.type = server_decision2_question_type::score;
        if (!criteria.is_array() || criteria.size() < 2 || criteria.size() > 10) {
            throw error("\"criteria\" must be an array of 2 to 10 levels");
        }
        for (size_t i = 0; i < criteria.size(); ++i) {
            if (!d1_omni && !label_head && !is_payload(criteria[i])) {
                throw error("level descriptions must be text, an object or an array");
            }
            item.options.push_back({std::to_string(i), criteria[i]});
        }
    } else if (type == "noul") {
        item.type = server_decision2_question_type::noul;
        if (!criteria.is_null() && !criteria.is_object()) {
            throw error("\"criteria\" must be an object");
        }
        if (!d1_omni && !label_head && criteria.is_object()) {
            for (const auto & [key, description] : criteria.items()) {
                if ((key != "false" && key != "true") || !is_payload(description)) {
                    throw error("\"criteria\" may only describe \"false\" and \"true\" with text, an object or an array");
                }
            }
        }
        for (const char * key : {"false", "true"}) {
            const char * alias = std::string_view(key) == "true" ? "yes" : "no";
            json description = criteria.contains(key) ? criteria.at(key) : json();
            if (d1_omni && !criteria.contains(key) && criteria.contains(alias)) {
                description = criteria.at(alias);
            }
            item.options.push_back({key, std::move(description)});
        }
        if (!d1_omni && !label_head && criteria.size() == 2 && criteria.begin().key() == "true") {
            std::swap(item.options[0], item.options[1]);
        }
    } else {
        throw error("\"type\" must be one of: choice, score, noul");
    }
}

} // namespace

void server_decision2_context::init(const llama_model * model) {
    *this = server_decision2_context();
    if (!model) {
        return;
    }

    const std::string architecture = model_meta_string(model, "general.architecture");
    const std::string metadata_prefix = architecture + ".decision.";
    const std::string type = model_meta_string(model, (metadata_prefix + "type").c_str());
    const bool legacy = architecture == "qwen3" && type == "decision2";
    const bool omni = architecture == "clef-omni";
    is_joint = architecture == "clef" || omni;
    is_d1_omni = architecture == "lfm2" && type == "lfm2-d1-omni";
    is_laya = architecture == "modern-bert" && type == "laya";
    const std::map<std::string, label_type> label_types {
        {"openjev", label_type::openjev}, {"pplx-decider", label_type::pplx}, {"vllm-d3", label_type::vllm_d3},
        {"lev", label_type::lev}, {"nimble", label_type::nimble},
        {"lfm2-d1", label_type::lfm2_d1}, {"lfm3-d1", label_type::lfm3_d1}, {"lfm3-d1-omni", label_type::lfm3_d1_omni},
        {"openbmb-minicpm-ocr-jev", label_type::ocr_jev},
        {"h2o-lightning", label_type::h2o}, {"h2o-lightning-cygnet", label_type::cygnet}, {"kev", label_type::kev},
        {"granite-switch", label_type::granite_switch},
    };
    if (auto found = label_types.find(type); found != label_types.end()) {
        label_family = found->second;
    }
    if ((label_family == label_type::lfm2_d1 && architecture != "lfm2") ||
        (lfm3_labels() && architecture != "lfm3")) {
        throw std::runtime_error("Liquid D1 decision type does not match GGUF architecture");
    }
    if (pooled_scorer() && (architecture != "qwen35" || llama_model_n_cls_out(model) != 2 ||
                llama_model_n_embd_out(model) != 2)) {
        throw std::runtime_error("MiniCPM OCR JEV requires a Qwen3.5 model with two pooled scores");
    }
    if (label_family == label_type::h2o && architecture != "qwen35") {
        throw std::runtime_error("H2O Lightning requires a Qwen3.5 checkpoint");
    }
    if (also_generates_text() && architecture != "graniteswitch") {
        throw std::runtime_error("Granite Switch decision metadata requires a Granite Switch checkpoint");
    }
    if (pointer_scorer() && (architecture != "qwen35" || llama_model_n_embd_out(model) < 2 ||
                llama_model_n_embd_out(model) % 2 != 0)) {
        throw std::runtime_error("Kev requires equal query and key widths in a Qwen3.5 projection");
    }
    if (architecture != decision_type && !legacy && !is_joint && !is_d1_omni && !label_head() && !is_laya) {
        return;
    }
    const bool clef_type = type == "clef" || (omni && (type == "clef-omni" || type == "cloudflare-clef-omni"));
    if ((architecture == decision_type && type != decision_type) || (is_joint && !clef_type)) {
        throw std::runtime_error("missing or invalid decision model type metadata");
    }

    const char * source = llama_model_chat_template(model, "systemone");
    if (!source && legacy) {
        source = legacy_systemone_template;
        legacy_prompt = true;
    }
    if (!source) {
        throw std::runtime_error("decision model has no \"systemone\" template");
    }

    const std::string temperature_prefix = metadata_prefix + "temperature.";
    const std::string score_bias_prefix = metadata_prefix + "score_bias.";
    for (int32_t i = 0; i < llama_model_meta_count(model); ++i) {
        char key_buf[256];
        char value[64];
        if (llama_model_meta_key_by_index(model, i, key_buf, sizeof(key_buf)) < 0) {
            continue;
        }
        const std::string key(key_buf);
        if (!string_starts_with(key, temperature_prefix) && !string_starts_with(key, score_bias_prefix)) {
            continue;
        }
        if (llama_model_meta_val_str_by_index(model, i, value, sizeof(value)) < 0) {
            throw std::runtime_error("invalid Decision 2.0 metadata: " + key);
        }
        const float scalar = parse_finite_float(value, key);
        if (string_starts_with(key, temperature_prefix)) {
            if (scalar <= 0.0f) {
                throw std::runtime_error("invalid Decision 2.0 temperature: " + key);
            }
            temperatures[key.substr(temperature_prefix.size())] = scalar;
        } else {
            const auto suffix = std::string_view(key).substr(score_bias_prefix.size());
            const auto dot = suffix.find('.');
            size_t count = 0;
            size_t level = 0;
            if (dot == std::string_view::npos || !parse_index(suffix.substr(0, dot), count) ||
                    !parse_index(suffix.substr(dot + 1), level) || count < 2 || count > max_options || level >= count) {
                throw std::runtime_error("invalid Decision 2.0 score bias: " + key);
            }
            auto & bias = score_bias[count];
            bias.resize(count, 0.0f);
            bias[level] = scalar;
        }
    }
    vocab = llama_model_get_vocab(model);
    if (label_family == label_type::cygnet) {
        cygnet = llama_model_h2o_cygnet(model);
        if (!cygnet || llama_model_n_embd(model) != llama_h2o_cygnet::hidden ||
                llama_model_n_layer(model) <= int(llama_h2o_cygnet::residual_layers.back())) {
            throw std::runtime_error("H2O Cygnet requires the released Qwen3.5 residual geometry");
        }
        if (std::any_of(cygnet->token_ids.begin(), cygnet->token_ids.end(), [&](int32_t id) {
                return id >= llama_vocab_n_tokens(vocab);
            })) {
            throw std::runtime_error("H2O Cygnet label IDs exceed the model vocabulary");
        }
        max_state_tokens = 16000;
    } else if (label_family == label_type::h2o) {
        const auto limit = model_meta_string(model, (metadata_prefix + "max_state_tokens").c_str());
        if (!limit.empty() && (!parse_index(limit, max_state_tokens) || max_state_tokens < 2)) {
            throw std::runtime_error("invalid H2O Lightning state token limit");
        }
        for (size_t i = 0; i < max_options; ++i) {
            auto label = model_meta_string(model, (metadata_prefix + "labels." + std::to_string(i)).c_str());
            if (label.empty()) {
                break;
            }
            const auto ids = common_tokenize(vocab, label, false, false);
            if (ids.size() != 1 || std::find(labels.begin(), labels.end(), ids[0]) != labels.end()) {
                throw std::runtime_error("the H2O Lightning label must be a distinct single token");
            }
            labels.push_back(ids[0]);
            label_texts.push_back(std::move(label));
        }
        if (labels.size() < 2) {
            throw std::runtime_error("missing H2O Lightning label metadata");
        }
    } else if (pointer_scorer()) {
        const auto ids = common_tokenize(vocab, "<|box_end|>", false, true);
        if (ids.size() != 1 || common_token_to_piece(vocab, ids[0], true) != "<|box_end|>") {
            throw std::runtime_error("Kev requires a single <|box_end|> vocabulary token");
        }
        option_end = ids[0];
    } else if (label_head() && !liquid_labels() && !pooled_scorer()) {
        init_labels();
    }
    if (lfm3_labels() || label_family == label_type::h2o) {
        const uint32_t attr = LLAMA_TOKEN_ATTR_CONTROL |
            (label_family == label_type::h2o ? LLAMA_TOKEN_ATTR_USER_DEFINED : 0);
        for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
            if ((llama_vocab_get_attr(vocab, id) & attr) != 0) {
                const std::string spelling = llama_vocab_get_text(vocab, id);
                if (spelling.size() >= (label_family == label_type::h2o ? 1u : 2u)) {
                    quoted_controls.push_back(spelling);
                }
            }
        }
        std::stable_sort(quoted_controls.begin(), quoted_controls.end(), [](const auto & a, const auto & b) {
            return a.size() > b.size();
        });
    }
    if (is_d1_omni) {
        decision_mask = llama_vocab_mask(vocab);
        if (decision_mask == LLAMA_TOKEN_NULL || llama_model_n_embd_out(model) != 3) {
            throw std::runtime_error("LFM2 D1 Omni requires a mask token and a three-type decision head");
        }
    }
    if (is_laya) {
        decision_mask = llama_vocab_mask(vocab);
        decision_sep = llama_vocab_sep(vocab);
        const auto tokens = model_meta_string(model, (metadata_prefix + "max_head_tokens").c_str());
        if (decision_mask == LLAMA_TOKEN_NULL || decision_sep == LLAMA_TOKEN_NULL ||
                !parse_index(tokens, max_head_tokens) || max_head_tokens == 0 || llama_model_n_embd_out(model) != 3) {
            throw std::runtime_error("invalid Laya/Julia decision metadata or vocabulary");
        }
    }
    tmpl = std::make_shared<const common_chat_template>(source, "", "");
}

std::vector<std::string> server_decision2_context::liquid_label_codes(server_decision2_item & item) const {
    std::vector<std::string> codes;
    const auto one_token = [&](const std::string & spelling) {
        const auto ids = common_tokenize(vocab, spelling, false, false);
        return ids.size() == 1 ? ids[0] : LLAMA_TOKEN_NULL;
    };
    const auto add_form = [&](std::vector<llama_token> & group, const std::string & spelling) {
        const auto id = one_token(spelling);
        if (id != LLAMA_TOKEN_NULL && std::find(group.begin(), group.end(), id) == group.end()) {
            group.push_back(id);
        }
    };
    if (item.type != server_decision2_question_type::choice) {
        for (const auto & option : item.options) {
            auto & group = item.label_tokens.emplace_back();
            if (item.type == server_decision2_question_type::score) {
                add_form(group, option.key);
            } else {
                for (const auto * spelling : option.key == "true" ?
                        std::initializer_list<const char *>{"yes", "Yes", "YES"} :
                        std::initializer_list<const char *>{"no", "No", "NO"}) {
                    add_form(group, spelling);
                }
            }
            if (group.empty()) {
                throw std::runtime_error("decision label has no single-token spelling: " + option.key);
            }
            codes.push_back(option.key);
        }
        return codes;
    }
    const bool letters = std::all_of(item.options.begin(), item.options.end(), [](const auto & option) {
        return option.key.size() == 1 && std::isalpha(static_cast<unsigned char>(option.key[0]));
    });
    const auto double_letter = [](size_t index) {
        return std::string{char('A' + index / 26), char('A' + index % 26)};
    };
    const auto two_digits = [](size_t index) {
        return index < 10 ? "0" + std::to_string(index) : std::to_string(index);
    };
    std::vector<llama_token> used;
    const auto take = [&](const std::string & code) {
        const auto id = one_token(code);
        if (id == LLAMA_TOKEN_NULL || std::find(used.begin(), used.end(), id) != used.end()) {
            return false;
        }
        used.push_back(id);
        codes.push_back(code);
        auto & group = item.label_tokens.emplace_back();
        group.push_back(id);
        add_form(group, " " + code);
        return true;
    };
    std::vector<std::string> pool;
    for (char c = 'A'; c <= 'Z'; ++c) { pool.emplace_back(1, c); }
    for (size_t i = 0; i < 100; ++i) { pool.push_back(two_digits(i)); }
    for (char c = 'a'; c <= 'z'; ++c) { pool.emplace_back(1, c); }
    for (size_t i = 0; i < 200; ++i) { pool.push_back("#" + std::to_string(i)); }
    for (size_t i = 0; i < 26 * 26; ++i) { pool.push_back(double_letter(i)); }
    for (size_t i = 0; i < item.options.size(); ++i) {
        std::string code;
        if (letters) {
            code = item.options[i].key;
        } else if (item.options.size() <= 26 || (lfm3_labels() && i < 26)) {
            code = std::string(1, 'A' + i);
        } else if (lfm3_labels()) {
            code = double_letter(i - 26);
        } else {
            code = two_digits(i);
        }
        if (!take(code) && std::none_of(pool.begin(), pool.end(), take)) {
            throw std::invalid_argument("too many options for the Liquid D1 vocabulary");
        }
    }
    return codes;
}

// a state longer than max_state_tokens keeps its head and its tail around a "..." line
std::string server_decision2_context::cut_h2o_state(const std::string & text, size_t limit) const {
    // a byte-level BPE never has more tokens than bytes
    if (text.size() <= limit) {
        return text;
    }
    const llama_tokens tokens = common_tokenize(vocab, text, false, true);
    if (tokens.size() <= limit) {
        return text;
    }
    // each half is the text of its token pieces, a cut inside a character gives U+FFFD as in a JSON response of the server
    const size_t half = limit / 2;
    auto text_of = [&](llama_tokens::const_iterator begin, llama_tokens::const_iterator end) {
        std::string out;
        for (auto it = begin; it != end; ++it) {
            out += common_token_to_piece(vocab, *it, true);
        }
        return json::parse(json(out).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
    };
    return text_of(tokens.begin(), tokens.begin() + half) + "\n...\n" + text_of(tokens.end() - half, tokens.end());
}

// the special token texts written in the input are quoted with JSON escapes, so they stay text
std::string server_decision2_context::quote_h2o(const std::string & text) const {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        bool is_quoted = false;
        for (const auto & spelling : quoted_controls) {
            if (text.compare(i, spelling.size(), spelling) == 0) {
                std::string quoted = spelling;
                string_replace_all(quoted, "<", "\\u003c");
                string_replace_all(quoted, ">", "\\u003e");
                out += quoted;
                i += spelling.size();
                is_quoted = true;
                break;
            }
        }
        if (!is_quoted) {
            out += text[i++];
        }
    }
    return out;
}

json server_decision2_context::render_h2o(const json & state, const json & question_instructions,
        const server_decision2_item & question) const {
    // the instructions are JSON with an indent of 1, the descriptions are default JSON, the state is from prepare_state()
    const std::string instructions = decision_py_lstrip(question_instructions.is_string() ?
            question_instructions.get<std::string>() : decision_py_dumps(question_instructions, 1, ",", ": ", true));

    json options = json::array();
    for (size_t i = 0; i < question.options.size(); i++) {
        const auto & opt = question.options[i];
        json description; // null if not provided, the template has a default, except a score level that is shown as JSON null
        if (question.type == server_decision2_question_type::score && opt.description.is_null()) {
            description = "null";
        } else if (!opt.description.is_null()) {
            description = quote_h2o(opt.description.is_string() ? opt.description.get<std::string>() : decision_py_dumps(opt.description, -1, ", ", ": ", false));
        }
        const std::string key = quote_h2o(opt.key);

        // the user turn is stripped like Python's str.strip(), the template only trims ASCII whitespace
        // so the text that ends the turn is stripped here, a space keeps a description that is only whitespace
        if (i + 1 == question.options.size()) {
            const bool is_key = question.type == server_decision2_question_type::choice && description.is_null();
            if (is_key || description.is_string()) {
                const std::string text = is_key ? key : description.get<std::string>();
                const std::string stripped = decision_py_rstrip(text);
                if (stripped != text) {
                    description = stripped.empty() ? " " : stripped;
                }
            }
        }

        json option = json::object();
        option["label"]       = label_texts[i];
        option["key"]         = key;
        option["description"] = description;
        options.push_back(option);
    }

    json inp = json::object();
    inp["type"]         = question_type_name(question.type);
    inp["state"]        = state;
    inp["instructions"] = quote_h2o(instructions);
    inp["options"]      = options;
    return inp;
}

void server_decision2_context::init_labels() {
    const auto add = [&](std::string label) {
        const auto ids = common_tokenize(vocab, label, false, false);
        if (ids.size() != 1) {
            if (label_family == label_type::openjev) {
                throw std::runtime_error("the OpenJev label is not a single token: " + label);
            }
            return;
        }
        if (labels.size() < max_options) {
            labels.push_back(ids[0]);
            label_texts.push_back(std::move(label));
        }
    };
    for (char c = 'A'; c <= 'Z'; ++c) {
        add(std::string(1, c));
    }
    if (label_family == label_type::openjev) {
        for (char c = 'a'; c <= 'z'; ++c) {
            add(std::string(1, c));
        }
    } else {
        for (char a = 'A'; a <= 'Z' && labels.size() < max_options; ++a) {
            for (char b = 'A'; b <= 'Z' && labels.size() < max_options; ++b) {
                add(std::string{a, b});
            }
        }
    }
    if (labels.size() < (label_family == label_type::lev ? 9u : 2u)) {
        throw std::runtime_error("the decision model vocabulary has too few label tokens");
    }
}

std::vector<server_decision2_item> server_decision2_context::prepare_labels(const json & body,
        size_t max_input_tokens, mtmd_context * mctx) const {
    if (!body.is_object() || !body.contains("state") ||
            (body.at("state").is_null() && !liquid_labels() && label_family != label_type::vllm_d3)) {
        throw std::invalid_argument("\"state\" must be provided");
    }
    if (!body.contains("questions") || !body.at("questions").is_object() || body.at("questions").empty()) {
        throw std::invalid_argument("\"questions\" must be a non-empty object");
    }
    std::vector<raw_buffer> files;
    auto state = joint_state_and_media(body, files);
    if (pointer_scorer() && !files.empty()) {
        throw server_decision2_media_unsupported("Kev decision requests accept text and JSON state");
    }
    if (also_generates_text() && !files.empty()) {
        throw server_decision2_media_unsupported("Granite Switch decision requests accept text and JSON state");
    }
    if (!files.empty() && !mctx) {
        throw server_decision2_media_unsupported("decision media requires a matching --mmproj");
    }
    const auto & questions = body.at("questions");
    if (pooled_scorer() && (!state.is_string() || files.size() != 2 || questions.size() != 1)) {
        throw std::invalid_argument("MiniCPM OCR JEV requires OCR text, two images in original/rendered order and one question");
    }
    const bool h2o = label_family == label_type::h2o;
    if (h2o) {
        const auto text = state.is_string() ? state.get<std::string>() : decision_py_dumps(state, -1, ",", ":", false);
        state = quote_h2o(cut_h2o_state(text, max_state_tokens));
    }
    std::vector<server_decision2_item> items;
    std::map<std::string, std::vector<std::string>> liquid_codes;
    const auto question_json = [&](const server_decision2_item & item, bool reverse) {
        const auto & codes = liquid_labels() ? liquid_codes.at(item.id) : label_texts;
        auto options = json::array();
        for (size_t i = 0; i < item.options.size(); ++i) {
            const auto & option = item.options[reverse ? item.options.size() - i - 1 : i];
            auto entry = json{{"key", option.key}, {"description", option.description}};
            if (pointer_scorer()) {
                entry["key"] = escape_d1_special_tokens(decision_kev_render(option.key));
                if (!option.description.is_null()) {
                    entry["description"] = escape_d1_special_tokens(decision_kev_render(option.description));
                }
            } else if (!pooled_scorer()) {
                entry["label"] = codes[i];
            }
            options.push_back(std::move(entry));
        }
        return json{{"id", item.id}, {"type", question_type_name(item.type)},
            {"instructions", questions.at(item.id).value("instructions", json())}, {"options", options}};
    };
    for (const auto & [id, question] : questions.items()) {
        if (!question.is_object()) {
            throw std::invalid_argument("questions." + id + ": must be an object");
        }
        const auto instructions = question.value("instructions", json());
        if (instructions.is_null() && !pooled_scorer() && !h2o && label_family != label_type::vllm_d3) {
            throw std::invalid_argument("questions." + id + ": \"instructions\" must be provided");
        }
        if (is_type(instructions, "input_audio") && (label_family != label_type::lfm3_d1_omni || !mctx)) {
            throw std::invalid_argument("questions." + id + ": spoken instructions are not supported");
        }
        auto & item = items.emplace_back();
        item.id = id;
        if (h2o && !question.contains("type")) {
            auto with_default = question;
            with_default["type"] = "choice";
            parse_options(with_default, item, false, true);
        } else {
            parse_options(question, item, liquid_labels(), true);
        }
        if (pooled_scorer()) {
            const auto criteria = question.value("criteria", json());
            if (!instructions.is_null()) {
                throw std::invalid_argument("MiniCPM OCR JEV uses its fixed prompt and accepts no instructions");
            }
            if (item.type == server_decision2_question_type::choice &&
                    criteria == json{{"0", nullptr}, {"1", nullptr}}) {
                continue;
            }
            if (item.type == server_decision2_question_type::choice &&
                    criteria == json{{"1", nullptr}, {"0", nullptr}}) {
                std::swap(item.options[0], item.options[1]);
                continue;
            }
            if (item.type == server_decision2_question_type::noul && criteria.is_null()) {
                continue;
            }
            throw std::invalid_argument("MiniCPM OCR JEV accepts a noul question or choice with criteria {\"0\":null,\"1\":null}");
        }
        if (pointer_scorer()) {
            continue;
        }
        if (!liquid_labels() && item.options.size() > labels.size()) {
            throw std::invalid_argument("questions." + id + ": too many options for the decision model vocabulary");
        }
        if ((label_family == label_type::openjev || liquid_labels() || h2o || also_generates_text()) &&
                item.type == server_decision2_question_type::noul) {
            std::swap(item.options[0], item.options[1]);
        }
        if (liquid_labels()) {
            liquid_codes.emplace(id, liquid_label_codes(item));
            continue;
        }
        const size_t count = label_family == label_type::lev && item.type == server_decision2_question_type::noul
                ? 9 : item.options.size();
        for (size_t i = 0; i < count; ++i) {
            item.label_tokens.push_back({labels[i]});
        }
    }
    auto all_questions = json::array();
    if (label_family == label_type::nimble) {
        for (const auto & item : items) {
            all_questions.push_back(question_json(item, false));
        }
    }
    const auto render = [&](const server_decision2_item & item, bool reversed, const json & prompt_state, bool spoken) {
        auto instructions = questions.at(item.id).value("instructions", json());
        if (h2o && instructions.is_null()) {
            instructions = "";
        }
        auto env = h2o ? render_h2o(prompt_state, instructions, item) : question_json(item, reversed);
        env["state"] = pooled_scorer() ? json(escape_d1_special_tokens(prompt_state.get<std::string>())) : prompt_state;
        if (pointer_scorer()) {
            env["state"] = escape_d1_special_tokens(decision_kev_render(prompt_state));
            env["instructions"] = escape_d1_special_tokens(decision_kev_render(instructions));
        }
        if (label_family == label_type::nimble) {
            env["questions"] = all_questions;
        }
        if (label_family == label_type::lev) {
            env = canonical_json(env, false);
        }
        if (lfm3_labels() || !files.empty() || spoken) {
            env = escape_control_tokens(env, quoted_controls, !files.empty() || spoken);
        }
        env["images"] = std::vector<std::string>(files.size(), get_media_marker());
        if (spoken) {
            env["instructions"] = get_media_marker();
        }
        autoparser::generation_params params;
        params.mark_input = false;
        params.extra_context = std::move(env);
        return common_chat_template_direct_apply(*tmpl, params);
    };
    const auto validate_prompt = [&](const server_tokens & prompt) {
        if (prompt.empty() || prompt.size() > max_input_tokens || prompt.pos_next() > llama_pos(max_input_tokens)) {
            throw std::invalid_argument("decision prompt exceeds the context limit or is empty");
        }
    };
    for (auto & item : items) {
        const auto instructions = questions.at(item.id).value("instructions", json());
        const bool spoken = is_type(instructions, "input_audio");
        auto prompt_files = files;
        if (spoken) {
            const auto audio = instructions.value("input_audio", json());
            const auto input = audio.is_object() ? audio.value("data", audio.value("url", json())) : audio;
            if (!input.is_string()) {
                throw std::invalid_argument("a spoken question must contain base64 audio");
            }
            auto decoded = server_decode_inline_media(input.get<std::string>());
            if (decoded.empty()) {
                throw std::invalid_argument("a spoken question must contain base64 audio");
            }
            prompt_files.push_back(std::move(decoded));
        }
        const int variants = label_family == label_type::lev && item.type == server_decision2_question_type::choice &&
                item.options.size() > 1 ? 2 : 1;
        for (int v = 0; v < variants; ++v) {
            const auto text = render(item, v != 0, state, spoken);
            if (text.size() > size_t(INT32_MAX)) {
                throw std::invalid_argument("decision input exceeds the tokenizer byte limit");
            }
            auto prompt = !prompt_files.empty() ? process_mtmd_prompt(mctx, text, prompt_files) :
                    server_tokens(common_tokenize(vocab, text, false, true), false);
            if (pooled_scorer()) {
                for (size_t i = 0; i < prompt.size();) {
                    if (prompt[i] != LLAMA_TOKEN_NULL) {
                        ++i;
                        continue;
                    }
                    const auto & chunk = prompt.find_chunk(i);
                    if (!chunk || mtmd_input_chunk_get_type(chunk.get()) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                        throw std::invalid_argument("MiniCPM OCR JEV accepts exactly two images");
                    }
                    i += mtmd_input_chunk_get_n_tokens(chunk.get());
                }
            }
            validate_prompt(prompt);
            if (pointer_scorer()) {
                item.output.resize(prompt.size(), 0);
                size_t options = 0;
                for (size_t i = 0; i < prompt.size(); ++i) {
                    if (prompt[i] == option_end) {
                        item.output[i] = 1;
                        ++options;
                    }
                }
                if (options != item.options.size() || item.output.back()) {
                    throw std::invalid_argument("unexpected Kev decision prompt layout");
                }
            }
            item.label_input_tokens += prompt.size();
            item.label_prompts.push_back(std::make_shared<server_tokens>(std::move(prompt)));
        }
    }
    if (lfm3_labels() && items.size() > 1 && std::none_of(items.begin(), items.end(), [&](const auto & item) {
            return is_type(questions.at(item.id).value("instructions", json()), "input_audio");
        })) {
        constexpr size_t max_questions_per_prompt = 16;
        const std::string head = "<|startoftext|><|im_start|>user\n" + string_repeat(get_media_marker(), files.size());
        const auto suffix = [&](const auto & item) {
            const auto text = render(item, false, json(), false);
            if (!string_starts_with(text, head)) {
                throw std::runtime_error("unexpected layout of the Liquid D1 decision prompt");
            }
            return text.substr(head.size());
        };
        for (size_t first = 0; first < items.size(); first += max_questions_per_prompt) {
            const size_t end = std::min(items.size(), first + max_questions_per_prompt);
            if (end - first == 1) {
                break;
            }
            auto prompt = items[first].label_prompts.front();
            const auto n_first = common_tokenize(vocab, suffix(items[first]), false, true).size();
            if (n_first >= prompt->size()) {
                throw std::runtime_error("unexpected layout of the first Liquid D1 question");
            }
            auto groups = std::make_shared<std::vector<int32_t>>(prompt->size(), 0);
            std::fill(groups->end() - n_first, groups->end(), 1);
            items[first].label_prompt_groups = groups;
            items[first].label_position = prompt->size() - 1;
            for (size_t index = first + 1; index < end; ++index) {
                const auto text = (state.is_null() ? "" : "QUESTION:\n") + suffix(items[index]);
                const auto extra = common_tokenize(vocab, text, false, true);
                prompt->insert(extra);
                groups->resize(prompt->size(), index - first + 1);
                items[index].label_prompts.front() = prompt;
                items[index].label_prompt_groups = groups;
                items[index].label_position = prompt->size() - 1;
                items[index].label_input_tokens = 0;
            }
            validate_prompt(*prompt);
            items[first].label_input_tokens = prompt->size();
        }
    }
    return items;
}

static size_t cygnet_billed_tokens(const std::vector<server_decision2_item> & items) {
    const auto & first = *items.front().label_prompts.front();
    size_t input_tokens = 0, common = first.size();
    for (const auto & item : items) {
        const auto & prompt = *item.label_prompts.front();
        size_t matching = 0;
        while (matching < std::min(common, prompt.size()) && first[matching] == prompt[matching]) { ++matching; }
        common = matching;
        input_tokens += item.label_input_tokens;
    }
    return input_tokens - common * (items.size() - 1);
}

std::vector<server_decision2_item> server_decision2_context::prepare_cygnet(const json & body, size_t max_input_tokens) const {
    if (!body.is_object() || !body.contains("state") || !body.contains("questions") || !body.at("questions").is_object() ||
            body.at("questions").empty()) {
        throw std::invalid_argument("expected state and a non-empty questions object");
    }
    require_text_only(body);
    for (const char * name : {"assets", "image", "image_url", "image_urls", "image_data", "image_base64", "audio"}) {
        if (body.contains(name) && !body.at(name).is_null() && !body.at(name).empty()) {
            throw server_decision2_media_unsupported("This H2O Cygnet provider accepts text decisions");
        }
    }
    const auto kwargs = body.value("kwargs", json::object());
    if (!(kwargs.is_null() || kwargs.is_object())) {
        throw std::invalid_argument("kwargs must be an object");
    }
    const auto request_field = [](const json & object, const char * field) {
        return object.contains(field) ? object.at(field) : json();
    };
    const auto lower = [](std::string value) {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) { return std::tolower(ch); });
        return value;
    };
    const auto canonical = [&](const json & value) {
        if (!value.is_string()) { throw std::invalid_argument("H2O Cygnet mode names must be text"); }
        return lower(decision_py_lstrip(decision_py_rstrip(value.get<std::string>())));
    };
    const auto mode = [&](const json & value) -> std::optional<bool> {
        if (value.is_null()) { return {}; }
        const auto name = canonical(value);
        if (name == "bidirectional" || name == "two-way") { return false; }
        if (name == "causal" || name == "one-way") { return true; }
        throw std::invalid_argument("invalid H2O Cygnet attention_mode");
    };
    const auto top_mode = mode(request_field(body, "attention_mode"));
    const auto kwargs_mode = mode(request_field(kwargs, "attention_mode"));
    if (top_mode && kwargs_mode && top_mode != kwargs_mode) {
        throw std::invalid_argument("attention_mode and kwargs.attention_mode disagree");
    }
    const bool causal = top_mode.value_or(kwargs_mode.value_or(false));
    const auto explicit_mode = request_field(body, "mode");
    const auto kw_mode = request_field(kwargs, "mode");
    if (!explicit_mode.is_null() && !kw_mode.is_null() && explicit_mode != kw_mode) {
        throw std::invalid_argument("mode and kwargs.mode disagree");
    }
    const auto named = explicit_mode.is_null() ? kw_mode : explicit_mode;
    auto profile = named.is_null() ? "aa" : canonical(named);
    if (profile == "auto") { profile = "aa"; }
    if (profile != "aa" && profile != "jevbench" && profile != "decision_index") {
        throw std::invalid_argument("H2O Cygnet modes are aa, decision_index and jevbench");
    }
    const auto calibrator = request_field(kwargs, "calibrator");
    if (!calibrator.is_null() && calibrator != "residual" && calibrator != "temperature") {
        throw std::invalid_argument("H2O Cygnet supports residual and temperature calibrators");
    }
    const auto readout = request_field(kwargs, "readout");
    const auto orders = request_field(readout, "orders");
    if (!orders.is_null() && (!orders.is_number_integer() || orders != 1)) {
        throw std::invalid_argument("This H2O Cygnet provider supports one readout order");
    }
    const auto effort = request_field(body, "effort");
    const auto tier = effort.is_object() ? request_field(effort, "tier") : effort;
    if (!tier.is_null() && tier != "fast") {
        throw std::invalid_argument("This H2O Cygnet provider supports the fast text tier");
    }
    const auto & state = body.at("state");
    const auto state_text = state.is_string() ? state.get<std::string>() : decision_py_dumps(state, -1, ",", ":", false);
    const size_t state_cap = profile == "jevbench" ? max_state_tokens : 126976;
    const auto record = decision_py_lstrip(decision_py_rstrip(cut_h2o_state(state_text,
            std::min(state_cap, max_input_tokens > 4096 ? max_input_tokens - 4096 : max_input_tokens))));
    const auto description = [](const std::string & name, const json & text) {
        if (!text.is_null() && !text.is_string()) {
            throw std::invalid_argument("H2O Cygnet option descriptions must be text or null");
        }
        return text.is_null() || text == "" ? name : text.get<std::string>();
    };
    std::vector<server_decision2_item> items;
    for (const auto & [id, q] : body.at("questions").items()) {
        if (!q.is_object()) { throw std::invalid_argument("every H2O Cygnet question must be an object"); }
        auto & item = items.emplace_back();
        item.id = id;
        item.cygnet_causal = causal;
        item.cygnet_mode = profile;
        const auto type = q.value("type", json("choice"));
        auto criteria = request_field(q, "criteria");
        if (type == "noul") {
            using namespace std::string_view_literals;
            constexpr std::array positive = {"true"sv, "yes"sv, "valid"sv, "accept"sv, "correct"sv, "supported"sv,
                                             "entailed"sv, "positive"sv, "pass"sv};
            item.type = server_decision2_question_type::noul;
            if (criteria.is_null() || (criteria.is_object() && criteria.empty())) {
                criteria = {{"true", "the statement holds"}, {"false", "it does not"}};
            }
            if (!criteria.is_object() || criteria.size() != 2) {
                throw std::invalid_argument("a H2O Cygnet noul question needs exactly two criteria");
            }
            bool found_true = false, found_positive = false;
            for (const auto & [name, text] : criteria.items()) {
                const auto name_lower = lower(name);
                if (!found_true && (name_lower == "true" || (!found_positive &&
                        std::find(positive.begin(), positive.end(), name_lower) != positive.end()))) {
                    item.cygnet_positive = item.options.size();
                    found_positive = true;
                }
                found_true |= name_lower == "true";
                item.options.push_back({name, description(name, text)});
            }
            if (!found_true) {
                for (auto & option : item.options) {
                    if (option.description == option.key && criteria.at(option.key) != option.key) {
                        const auto alias = lower(option.key);
                        if (alias == "yes") { option.description = "the statement holds"; }
                        if (alias == "false" || alias == "no") { option.description = "it does not"; }
                    }
                }
            }
            const auto threshold = q.value("threshold", q.value("noul_threshold", json()));
            if (threshold.is_number() && threshold >= 0.0 && threshold <= 1.0) {
                item.cygnet_threshold = threshold.get<double>();
            }
        } else if (type == "choice" && criteria.is_object()) {
            item.type = server_decision2_question_type::choice;
            for (const auto & [name, text] : criteria.items()) { item.options.push_back({name, description(name, text)}); }
        } else if (type == "score" && criteria.is_array()) {
            item.type = server_decision2_question_type::score;
            for (size_t i = 0; i < criteria.size(); ++i) {
                const auto name = std::to_string(i);
                item.options.push_back({name, description(name, criteria[i])});
            }
        } else {
            throw std::invalid_argument("H2O Cygnet expects choice, noul or score criteria");
        }
        if (item.options.empty() || item.options.size() > cygnet->labels.size()) {
            throw std::invalid_argument("H2O Cygnet supports 1 to 255 options");
        }
        item.cygnet_calibrate = item.type != server_decision2_question_type::score && item.options.size() > 1 &&
            calibrator != "temperature" && request_field(kwargs, "calhead") != false;
        json options = json::array();
        for (size_t i = 0; i < item.options.size(); ++i) {
            options.push_back({{"label", cygnet->labels[i]}, {"description", item.options[i].description}});
            item.label_tokens.push_back({cygnet->token_ids[i]});
        }
        const auto instructions = request_field(q, "instructions");
        std::string text;
        if (instructions.is_string()) {
            text = instructions.get<std::string>();
        } else if (!instructions.is_null() && instructions != false && instructions != 0 && !instructions.empty()) {
            text = decision_py_dumps(instructions, -1, ", ", ": ", false);
        }
        text = decision_py_rstrip(text);
        if (record.empty()) { text = decision_py_lstrip(text); }
        autoparser::generation_params params;
        params.mark_input = false;
        params.extra_context = {{"state", record}, {"instructions", text}, {"options", options}, {"reread", false}};
        auto tokens = common_tokenize(vocab, common_chat_template_direct_apply(*tmpl, params), false, true);
        if (tokens.empty() || tokens.size() > max_input_tokens) {
            throw std::invalid_argument("H2O Cygnet prompt exceeds the context limit or is empty");
        }
        item.label_input_tokens = tokens.size();
        item.label_prompts.push_back(std::make_shared<server_tokens>(std::move(tokens), false));
        if (profile != "jevbench" && item.type != server_decision2_question_type::score && item.label_input_tokens <= 2000) {
            params.extra_context["reread"] = true;
            auto reread = common_tokenize(vocab, common_chat_template_direct_apply(*tmpl, params), false, true);
            if (reread.size() <= max_input_tokens) {
                item.cygnet_reread = std::make_shared<server_tokens>(std::move(reread), false);
            }
        }
    }
    if (cygnet_billed_tokens(items) > 2000) {
        for (auto & item : items) { item.cygnet_reread.reset(); }
    }
    return items;
}

std::vector<server_decision2_item> server_decision2_context::prepare(const json & body, size_t max_input_tokens,
        mtmd_context * mctx, server_tokens * media_prompt) const {
    if (!supported()) {
        throw std::runtime_error("Decision 2.0 model is unavailable");
    }
    if (cygnet_scorer()) {
        return prepare_cygnet(body, max_input_tokens);
    }
    if (label_head()) {
        return prepare_labels(body, max_input_tokens, mctx);
    }
    if (!body.is_object() || !body.contains("state") || (!is_d1_omni && body.at("state").is_null())) {
        throw std::invalid_argument("\"state\" must be provided");
    }
    auto state = body.at("state");
    if (!is_d1_omni && !is_payload(state)) {
        throw std::invalid_argument("\"state\" must be text, an object or an array");
    }
    if (!body.contains("questions") || !body.at("questions").is_object() || body.at("questions").empty()) {
        throw std::invalid_argument("\"questions\" must be a non-empty object");
    }
    std::vector<raw_buffer> files;
    if (is_joint || is_d1_omni) {
        state = joint_state_and_media(body, files);
        if (!files.empty() && (!mctx || !media_prompt)) {
            throw server_decision2_media_unsupported("decision media requires a matching --mmproj");
        }
    } else {
        require_text_only(body);
    }

    const size_t d1_media_files = is_d1_omni ? files.size() : 0;
    bool d1_audio = false;
    if (d1_media_files) {
        *media_prompt = process_mtmd_prompt(mctx, string_repeat(get_media_marker(), d1_media_files), std::move(files));
        for (size_t i = 0; i < media_prompt->size();) {
            if ((*media_prompt)[i] != LLAMA_TOKEN_NULL) {
                ++i;
                continue;
            }
            const auto * chunk = media_prompt->find_chunk(i).get();
            const size_t chunk_tokens = chunk ? mtmd_input_chunk_get_n_tokens(chunk) : 0;
            if (!chunk_tokens || chunk_tokens > media_prompt->size() - i) {
                throw std::invalid_argument("invalid media chunk in LFM2 D1 Omni prompt");
            }
            d1_audio = d1_audio || mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO;
            i += chunk_tokens;
        }
        if (d1_audio && d1_media_files != 1) {
            throw std::invalid_argument("a request has images or one audio clip, not both");
        }
    }

    std::vector<server_decision2_item> items;
    auto joint_questions = json::array();
    for (const auto & [id, question] : body.at("questions").items()) {
        if (!question.is_object()) {
            throw std::invalid_argument("questions." + id + ": must be an object");
        }
        const auto instructions = question.value("instructions", json());
        if (is_d1_omni && instructions.is_null()) {
            throw std::invalid_argument("questions." + id + ": \"instructions\" must be provided");
        }
        if (!is_d1_omni && (!is_payload(instructions) || instructions == "")) {
            throw std::invalid_argument("questions." + id + ": \"instructions\" must be non-empty text, an object or an array");
        }
        if (is_type(instructions, "input_audio")) {
            throw std::invalid_argument("questions." + id + ": spoken instructions are not supported");
        }
        server_decision2_item item;
        item.id = id;
        parse_options(question, item, is_d1_omni, is_laya);
        if (is_joint) {
            if (item.type == server_decision2_question_type::choice) {
                std::sort(item.options.begin(), item.options.end(), [](const auto & a, const auto & b) {
                    return a.key < b.key;
                });
            } else if (item.type == server_decision2_question_type::noul && item.options.front().key != "true") {
                std::swap(item.options[0], item.options[1]);
            }
            auto options = json::array();
            for (const auto & option : item.options) {
                options.push_back({{"key", option.key}, {"description", option.description}});
            }
            joint_questions.push_back({{"id", item.id}, {"type", question_type_name(item.type)},
                {"instructions", instructions}, {"options", options}});
        } else if (is_d1_omni) {
            tokenize_d1_omni(state, max_input_tokens, instructions, item, media_prompt, d1_media_files, d1_audio);
        } else if (is_laya) {
            tokenize_laya(state, max_input_tokens, instructions, item);
        } else {
            tokenize(state, max_input_tokens, instructions, item);
        }
        items.push_back(std::move(item));
    }
    if (is_joint) {
        tokenize_joint(state, max_input_tokens, joint_questions, items, mctx, media_prompt, std::move(files));
    }
    return items;
}

void server_decision2_context::tokenize_laya(const json & state, size_t max_input_tokens,
        const json & instructions, server_decision2_item & item) const {
    const std::string mask = common_token_to_piece(vocab, decision_mask, true);
    const auto clean = [&](const auto & self, json value, unsigned depth) -> json {
        if (depth >= json_depth_limit) {
            throw std::invalid_argument("decision payload is nested too deeply");
        }
        if (value.is_string()) {
            auto text = value.get<std::string>();
            string_replace_all(text, mask, " ");
            return text;
        }
        if (value.is_object() || value.is_array()) {
            for (auto & child : value) {
                child = self(self, std::move(child), depth + 1);
            }
        }
        return value;
    };
    auto options = json::array();
    for (const auto & option : item.options) {
        options.push_back({{"key", clean(clean, option.key, 0)}, {"description", clean(clean, option.description, 0)}});
    }
    autoparser::generation_params params;
    params.mark_input = false;
    params.extra_context = {{"type", question_type_name(item.type)}, {"options", options},
        {"state", clean(clean, state, 0)}, {"instructions", clean(clean, instructions, 0)}};
    const auto prompt = common_chat_template_direct_apply(*tmpl, params);
    if (prompt.size() > size_t(INT32_MAX)) {
        throw std::invalid_argument("decision input exceeds the tokenizer byte limit");
    }
    auto tokens = common_tokenize(vocab, prompt, false, true);
    std::vector<size_t> markers;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == decision_mask) {
            markers.push_back(i);
        }
    }
    const auto invalid = std::runtime_error("unexpected Laya/Julia decision prompt layout");
    if (markers.size() != item.options.size() || markers.front() < 2 ||
            tokens[markers.front() - 1] != decision_sep || tokens.back() != decision_sep) {
        throw invalid;
    }
    const size_t opts_end = std::find(tokens.begin() + markers.back(), tokens.end(), decision_sep) - tokens.begin();
    if (opts_end + 1 >= tokens.size()) {
        throw invalid;
    }
    std::vector<llama_tokens> spans;
    for (size_t i = 0; i < markers.size(); ++i) {
        const size_t end = i + 1 < markers.size() ? markers[i + 1] : opts_end;
        spans.emplace_back(tokens.begin() + markers[i], tokens.begin() + std::min(end, markers[i] + 49));
    }
    const auto count = [&] {
        size_t n = 0;
        for (const auto & span : spans) {
            n += span.size();
        }
        return n;
    };
    if (count() + 16 > max_head_tokens) {
        const size_t bound = std::max<size_t>(4, (max_head_tokens - std::min<size_t>(max_head_tokens, 16)) / spans.size());
        for (auto & span : spans) {
            span.resize(std::min(span.size(), bound));
        }
    }
    const size_t question_limit = std::max<size_t>(8, max_head_tokens - std::min(max_head_tokens, count()));
    item.tokens.assign(tokens.begin(), tokens.begin() + std::min(markers.front() - 1, 1 + question_limit));
    item.tokens.push_back(decision_sep);
    for (const auto & span : spans) {
        item.output.resize(item.tokens.size() + 1, 0);
        item.output.back() = 1;
        item.tokens.insert(item.tokens.end(), span.begin(), span.end());
    }
    item.tokens.insert(item.tokens.end(), tokens.begin() + opts_end, tokens.end());
    item.output.resize(item.tokens.size(), 0);
    if (item.tokens.size() > max_input_tokens) {
        throw std::invalid_argument("Laya/Julia decision prompt exceeds the context limit");
    }
}

void server_decision2_context::tokenize_d1_omni(const json & state, size_t max_input_tokens,
        const json & instructions, server_decision2_item & item, const server_tokens * media, size_t media_files, bool audio) const {
    auto options = json::array();
    for (const auto & option : item.options) {
        options.push_back({{"key", option.key}, {"description", option.description}});
    }
    autoparser::generation_params params;
    params.mark_input = false;
    params.extra_context = escape_d1_prompt(json{{"type", question_type_name(item.type)}, {"state", state},
        {"instructions", instructions}, {"options", options}}, media_files != 0);
    params.extra_context["images"] = std::vector<std::string>(media_files, get_media_marker());
    params.extra_context["audio"] = audio;
    params.extra_context["sep"] = d1_separator;
    params.extra_context["mark_state"] = d1_state;
    params.extra_context["mark_question"] = d1_question;
    params.extra_context["mark_option"] = d1_option;
    const auto pieces = string_split(common_chat_template_direct_apply(*tmpl, params), d1_separator);
    const std::runtime_error invalid("unexpected layout of the LFM2 D1 Omni decision prompt");
    if (pieces.empty() || pieces.front() != string_repeat(get_media_marker(), media_files)) {
        throw invalid;
    }

    const size_t n_media = media_files ? media->size() : 0;
    const size_t max_context = std::min(max_input_tokens, d1_context);
    const size_t n_max = std::min(media_files ? (audio ? d1_audio_text : d1_image_text) : d1_context,
            max_context - std::min(max_context, n_media));
    if (media_files && n_max < 64) {
        throw std::invalid_argument("the media leave fewer than 64 text positions in the decision context");
    }

    const int64_t n_options = item.options.size();
    const int64_t n_budget = std::max<int64_t>(96, std::min<int64_t>(24 * n_options + 32, n_max / 2));
    const int64_t n_option_max = std::max<int64_t>(2, (n_budget - 3 * n_options) / n_options);
    const int64_t n_question_max = std::max<int64_t>(16, n_budget);
    llama_tokens head, body, tail;
    bool has_state = false;
    for (size_t i = 1; i < pieces.size(); ++i) {
        std::string piece = pieces[i];
        size_t limit = std::numeric_limits<size_t>::max();
        const bool is_state = string_starts_with(piece, d1_state);
        if (is_state) {
            piece.erase(0, std::string_view(d1_state).size());
        } else if (string_starts_with(piece, d1_question)) {
            piece.erase(0, std::string_view(d1_question).size());
            limit = n_question_max;
        } else if (string_starts_with(piece, d1_option)) {
            piece.erase(0, std::string_view(d1_option).size());
            limit = n_option_max;
        }
        if (piece.size() > size_t(INT32_MAX)) {
            throw std::invalid_argument("decision input exceeds the tokenizer byte limit");
        }
        auto tokens = common_tokenize(vocab, piece, false, true);
        tokens.resize(std::min(tokens.size(), limit));
        if (is_state) {
            if (has_state) {
                throw invalid;
            }
            body = std::move(tokens);
            has_state = true;
        } else {
            auto & dst = has_state ? tail : head;
            dst.insert(dst.end(), tokens.begin(), tokens.end());
        }
    }
    if (!has_state) {
        throw invalid;
    }

    body.resize(std::min(body.size(), n_max - std::min(n_max, head.size() + tail.size())));
    item.tokens.reserve(n_media + head.size() + body.size() + tail.size());
    for (size_t i = 0; i < n_media; ++i) {
        item.tokens.push_back((*media)[i]);
    }
    item.tokens.insert(item.tokens.end(), head.begin(), head.end());
    item.tokens.insert(item.tokens.end(), body.begin(), body.end());
    item.tokens.insert(item.tokens.end(), tail.begin(), tail.end());
    item.tokens.resize(std::min(item.tokens.size(), n_media + n_max));
    item.order.resize(item.tokens.size(), LLAMA_DECISION_ORDER_NONE);
    item.output.resize(item.tokens.size(), 0);
    size_t masks = 0;
    for (size_t i = n_media; i < item.tokens.size(); ++i) {
        if (item.tokens[i] == decision_mask) {
            item.output[i] = 1;
            ++masks;
        }
    }
    if (masks != item.options.size()) {
        throw std::invalid_argument("the options do not fit in the context");
    }
}

void server_decision2_context::tokenize_joint(const json & state, size_t max_input_tokens,
        const json & questions, std::vector<server_decision2_item> & items, mtmd_context * mctx,
        server_tokens * media_prompt, std::vector<raw_buffer> files) const {
    autoparser::generation_params params;
    params.mark_input = false;
    params.extra_context = canonical_json(json{{"state", state}, {"questions", questions}}, true, 0, !files.empty());
    params.extra_context["images"] = std::vector<std::string>(files.size(), get_media_marker());
    params.extra_context["sep"] = separator;
    params.extra_context["mark_question"] = question_marker;
    params.extra_context["mark_option"] = option_marker;
    const auto prompt = common_chat_template_direct_apply(*tmpl, params);

    auto & batch = items.front();
    size_t n_questions = 0;
    size_t n_options = 0;
    int32_t span = 0;
    const std::runtime_error invalid("unexpected layout of the joint decision prompt");
    auto pieces = string_split(prompt, separator);
    size_t first_piece = 0;
    if (!files.empty()) {
        std::string media_text;
        while (first_piece < pieces.size() && media_text.find(get_media_marker()) == std::string::npos) {
            media_text += pieces[first_piece++];
        }
        if (media_text.find(get_media_marker()) == std::string::npos || media_text.find(marker_prefix) != std::string::npos) {
            throw invalid;
        }
        *media_prompt = process_mtmd_prompt(mctx, std::move(media_text), std::move(files));
        if (media_prompt->size() > max_input_tokens) {
            throw std::invalid_argument("decision media exceeds the context size");
        }
        batch.tokens.reserve(media_prompt->size());
        for (size_t i = 0; i < media_prompt->size(); ++i) {
            batch.tokens.push_back((*media_prompt)[i]);
        }
        batch.order.resize(batch.tokens.size());
    }
    for (; first_piece < pieces.size(); ++first_piece) {
        auto & piece = pieces[first_piece];
        auto type = LLAMA_DECISION_ORDER_NONE;
        if (string_starts_with(piece, question_marker)) {
            if (n_questions == items.size() || (n_questions && n_options != items[n_questions - 1].options.size())) {
                throw invalid;
            }
            type = question_order(items[n_questions++].type);
            n_options = 0;
            piece.erase(0, std::string_view(question_marker).size());
        } else if (string_starts_with(piece, option_marker)) {
            if (!n_questions || n_options == items[n_questions - 1].options.size()) {
                throw invalid;
            }
            ++n_options;
            type = LLAMA_DECISION_ORDER_OPTION;
            piece.erase(0, std::string_view(option_marker).size());
        }
        if (piece.size() > size_t(std::numeric_limits<int32_t>::max())) {
            throw std::invalid_argument("decision input exceeds the tokenizer byte limit");
        }
        const auto tokens = common_tokenize(vocab, piece, false, true);
        if (type != LLAMA_DECISION_ORDER_NONE && tokens.empty()) {
            throw std::invalid_argument("the instructions and the options of a question must not be empty");
        }
        if (tokens.size() > max_input_tokens - batch.tokens.size() ||
                span >= (INT32_MAX >> LLAMA_DECISION_CLEF_TAG_SHIFT)) {
            throw std::invalid_argument("the complete decision must fit in one microbatch");
        }
        const int32_t order = type == LLAMA_DECISION_ORDER_NONE ? 0 : (++span << LLAMA_DECISION_CLEF_TAG_SHIFT) | type;
        batch.tokens.insert(batch.tokens.end(), tokens.begin(), tokens.end());
        if (media_prompt && media_prompt->has_mtmd) {
            media_prompt->insert(tokens);
        }
        batch.order.resize(batch.tokens.size(), order);
    }
    if (n_questions != items.size() || n_options != items.back().options.size()) {
        throw invalid;
    }
}

void server_decision2_context::tokenize(
        const json & state, size_t max_input_tokens, const json & instructions, server_decision2_item & item) const {
    auto options = json::array();
    for (const auto & option : item.options) {
        options.push_back({{"key", option.key}, {"description", option.description}});
    }
    autoparser::generation_params params;
    params.mark_input = false;
    params.extra_context = canonical_json(json{
        {"state", state},
        {"questions", json::array({{
            {"id", item.id},
            {"type", question_type_name(item.type)},
            {"instructions", instructions},
            {"options", options},
        }})},
    }, true);
    params.extra_context["images"] = json::array();
    params.extra_context["sep"] = separator;
    params.extra_context["mark_question"] = question_marker;
    params.extra_context["mark_option"] = option_marker;
    const auto prompt = common_chat_template_direct_apply(*tmpl, params);

    size_t n_options = 0;
    bool has_question = false;
    const std::runtime_error invalid("unexpected layout of the decision prompt");
    for (auto piece : string_split(prompt, separator)) {
        auto order = LLAMA_DECISION_ORDER_NONE;
        if (string_starts_with(piece, question_marker)) {
            if (has_question || n_options != item.options.size()) {
                throw invalid;
            }
            has_question = true;
            order = question_order(item.type);
            piece.erase(0, std::string_view(question_marker).size());
        } else if (string_starts_with(piece, option_marker)) {
            if (has_question || n_options == item.options.size() ||
                    (!legacy_prompt && !item.order.empty() && item.order.back() == LLAMA_DECISION_ORDER_OPTION)) {
                throw invalid;
            }
            ++n_options;
            order = LLAMA_DECISION_ORDER_OPTION;
            piece.erase(0, std::string_view(option_marker).size());
        }
        if (piece.size() > size_t(std::numeric_limits<int32_t>::max())) {
            throw std::invalid_argument("Decision 2.0 input exceeds the tokenizer byte limit");
        }
        const auto tokens = common_tokenize(vocab, piece, false, true);
        if (order != LLAMA_DECISION_ORDER_NONE && tokens.empty()) {
            throw std::invalid_argument("the instructions and the options of a question must not be empty");
        }
        if (tokens.size() > max_input_tokens - item.tokens.size()) {
            throw std::invalid_argument("questions." + item.id + ": prompt exceeds the context or batch size");
        }
        item.tokens.insert(item.tokens.end(), tokens.begin(), tokens.end());
        item.order.resize(item.tokens.size(), legacy_prompt ? LLAMA_DECISION_ORDER_NONE : order);
        item.output.resize(item.tokens.size(), 0);
        if (order != LLAMA_DECISION_ORDER_NONE) {
            item.order.back() = order;
            item.output.back() = 1;
        }
    }
    if (!has_question || n_options != item.options.size()) {
        throw invalid;
    }
}

json server_decision2_context::format_answer(const server_decision2_item & item, const std::vector<float> & scores) const {
    const size_t count = label_head() && !pooled_scorer() && !pointer_scorer() ? item.label_tokens.size() : item.options.size();
    const size_t variants = label_head() ? item.label_prompts.size() : 1;
    if (count < (is_d1_omni || label_head() || is_laya ? 1 : 2) || variants == 0 || scores.size() != count * variants) {
        throw std::runtime_error("decision result does not match the number of options");
    }
    const std::string type = question_type_name(item.type);
    const char * bucket = label_family == label_type::lev ? (count <= 8 ? "small" : count <= 26 ? "mid" : "large") :
            count <= 2 ? "2" : count <= 5 ? "3_5" : count <= 10 ? "6_10" : "11";
    float temperature = 1.0f;
    for (const auto & name : {type + "." + bucket, type}) {
        const auto calibration = temperatures.find(name);
        if (calibration != temperatures.end()) {
            temperature = calibration->second;
            break;
        }
    }

    if (is_d1_omni && !item.tokens.empty() && item.tokens.front() == LLAMA_TOKEN_NULL) {
        const auto found = temperatures.find("image");
        temperature = found == temperatures.end() ? 1.0f : found->second;
    } else if (label_head() && item.label_prompts.front()->has_mtmd) {
        const auto found = temperatures.find("image");
        if (found != temperatures.end()) {
            temperature = found->second;
        }
    }
    std::vector<double> probabilities(count);
    const auto bias = score_bias.find(count);
    for (size_t v = 0; v < variants; ++v) {
        std::vector<double> logits(scores.begin() + v * count, scores.begin() + (v + 1) * count);
        if (item.type == server_decision2_question_type::score && bias != score_bias.end()) {
            for (size_t i = 0; i < count; ++i) {
                logits[i] += bias->second[i];
            }
        }
        if (std::any_of(logits.begin(), logits.end(), [](double value) {
                return std::isnan(value) || value == std::numeric_limits<double>::infinity();
            })) {
            throw std::runtime_error("the model could not evaluate the decision");
        }
        const double maximum = *std::max_element(logits.begin(), logits.end());
        if (!std::isfinite(maximum)) {
            throw std::runtime_error("the model could not evaluate the decision");
        }
        double sum = 0.0;
        for (double & logit : logits) {
            logit = std::exp((logit - maximum) / temperature);
            sum += logit;
        }
        for (size_t i = 0; i < count; ++i) {
            probabilities[v == 0 ? i : count - 1 - i] += (logits[i] / sum) / variants;
        }
    }

    json answer = {{"type", type}};
    if (item.type == server_decision2_question_type::noul) {
        if (label_family == label_type::lev) {
            double expected = 0.0;
            for (size_t i = 0; i < count; ++i) {
                expected += probabilities[i] * i / (count - 1);
            }
            answer["noul"] = expected;
            return answer;
        }
        const size_t true_index = item.options.front().key == "true" ? 0 : 1;
        answer["noul"] = probabilities[true_index];
        return answer;
    }

    auto distribution = json::object();
    double entropy = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const auto probability = probabilities[i];
        distribution[item.options[i].key] = probability;
        if (probability > 0.0) {
            entropy -= probability * std::log(probability);
        }
    }
    if (item.type == server_decision2_question_type::choice) {
        const auto best = std::max_element(probabilities.begin(), probabilities.end()) - probabilities.begin();
        answer["choice"] = item.options[best].key;
    } else {
        auto legend = json::object();
        double expected = 0.0;
        for (size_t i = 0; i < count; ++i) {
            expected += i * probabilities[i];
            const auto & description = item.options[i].description;
            const bool raw_legend = is_joint || is_d1_omni || is_laya || (label_head() && label_family != label_type::vllm_d3);
            legend[item.options[i].key] = raw_legend || description.is_string() ? description
                    : json(canonical_json(description, false).dump());
        }
        if (lfm3_labels()) {
            size_t level = 0;
            double cumulative = probabilities.front();
            while (cumulative < 0.5 && level + 1 < count) {
                cumulative += probabilities[++level];
            }
            answer["score"] = level;
        } else {
            answer["score"] = expected;
        }
        answer["legend"] = legend;
    }
    answer["probabilities"] = distribution;
    double confidence = count == 1 ? 1.0 : std::clamp(1.0 - entropy / std::log(double(count)), 0.0, 1.0);
    const bool calibrated_confidence = is_joint || is_d1_omni || is_laya || (label_head() && label_family != label_type::vllm_d3);
    if (lfm3_labels()) {
        confidence = *std::max_element(probabilities.begin(), probabilities.end());
    } else if (count > 1 && calibrated_confidence && item.type == server_decision2_question_type::choice) {
        const double uniform = 1.0 / count;
        confidence = std::max(0.0, (*std::max_element(probabilities.begin(), probabilities.end()) - uniform) / (1.0 - uniform));
    } else if (count > 1 && calibrated_confidence) {
        const double mode = std::max_element(probabilities.begin(), probabilities.end()) - probabilities.begin();
        double dist = 0.0;
        double dist_uniform = 0.0;
        for (size_t i = 0; i < count; ++i) {
            dist += probabilities[i] * std::fabs(double(i) - mode);
            dist_uniform += std::fabs(double(i) - (count - 1) / 2.0) / count;
        }
        confidence = std::max(0.0, 1.0 - dist / dist_uniform);
    }
    answer["confidence"] = confidence;
    return answer;
}

static std::vector<double> cygnet_power(std::vector<double> p, double exponent) {
    double sum = 0;
    for (auto & value : p) {
        value = std::pow(std::max(value, 1e-300), exponent);
        sum += value;
    }
    if (!std::isfinite(sum) || sum <= 0) {
        throw std::runtime_error("H2O Cygnet has no finite calibrated distribution");
    }
    for (auto & value : p) { value /= sum; }
    return p;
}

static double cygnet_temperature(const llama_h2o_cygnet & head, const server_decision2_item & item) {
    const size_t n = item.options.size();
    const size_t bucket = item.type == server_decision2_question_type::noul ? 3 :
        item.type == server_decision2_question_type::score ? 4 : n <= 2 ? 0 : n <= 5 ? 1 : 2;
    return head.temperatures[bucket];
}

static std::vector<double> cygnet_probabilities(const float * scores, size_t n, double temperature) {
    const double largest = *std::max_element(scores, scores + n);
    std::vector<double> values;
    values.reserve(n);
    for (size_t i = 0; i < n; ++i) { values.push_back(std::exp(double(scores[i]) - largest)); }
    auto p = cygnet_power(std::move(values), 1);
    for (double & value : p) { value = std::max(value, 1e-12); }
    return cygnet_power(std::move(p), 1 / temperature);
}

bool server_decision2_context::cygnet_needs_reread(const server_decision2_item & item,
        const std::vector<float> & scores) const {
    if (!item.cygnet_reread) { return false; }
    const auto p = cygnet_probabilities(scores.data(), scores.size(), cygnet_temperature(*cygnet, item));
    return *std::max_element(p.begin(), p.end()) < 0.9;
}

static double cygnet_exponent(const llama_h2o_cygnet & head, const std::vector<double> & p1,
        const std::vector<float> & residuals, bool noul, size_t prompt_tokens, std::array<double, 4> reread) {
    if (residuals.size() != head.residual_width) {
        throw std::runtime_error("H2O Cygnet did not capture all residual features");
    }
    std::vector<double> normalized(residuals.size());
    for (size_t i = 0; i < residuals.size(); ++i) {
        const float value = ggml_fp16_to_fp32(ggml_fp32_to_fp16(residuals[i]));
        if (!std::isfinite(value)) { throw std::runtime_error("H2O Cygnet residual is not finite"); }
        const float standardized = (value - head.pca_mu[i]) / head.pca_sd[i];
        normalized[i] = standardized - head.pca_mean[i];
    }
    auto sorted = p1;
    std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<double>());
    const double log_count = std::log(p1.size());
    double entropy = 0;
    for (const double value : p1) { entropy -= value * std::log(std::max(value, 1e-300)); }
    // The model's learned schema excludes the four unused two-way comparison features.
    const std::array<double, 16> all_features = {std::log(sorted[0]), sorted[0] - sorted[1], entropy,
        entropy / log_count, log_count, double(noul), 0, std::log1p(prompt_tokens), 0, 0, 1, 0,
        reread[0], reread[1], reread[2], reread[3]};
    std::vector<double> inputs;
    inputs.reserve(head.inputs);
    for (const size_t feature : head.features) { inputs.push_back(all_features[feature]); }
    for (size_t i = 0; i < head.components; ++i) {
        inputs.push_back(std::inner_product(normalized.begin(), normalized.end(),
                head.pca_comp.begin() + i * head.residual_width, 0.0));
    }
    double base = head.base_th[0];
    for (size_t i = 0; i < inputs.size(); ++i) {
        base += (inputs[i] - head.base_mu[i]) / head.base_sd[i] * head.base_th[i + 1];
    }
    return std::exp(std::clamp(base, head.zlo, head.zhi));
}

static std::optional<size_t> cygnet_idk_option(const std::vector<server_decision2_option> & options) {
    using namespace std::string_view_literals;
    constexpr std::array spellings = {"i don't know"sv, "i do not know"sv, "don't know"sv, "do not know"sv, "dont know"sv,
        "idk"sv, "not sure"sv, "i'm not sure"sv, "i am not sure"sv, "unsure"sv, "no idea"sv};
    const auto is_idk = [&](std::string text) {
        string_replace_all(text, "’", "'");
        std::string normalized;
        bool space = false;
        for (size_t i = 0; i < text.size();) {
            const size_t start = i;
            const auto cp = decision_utf8_next(text, i);
            if (decision_py_isspace(cp)) {
                space = !normalized.empty();
            } else {
                if (space) { normalized += ' '; space = false; }
                if (cp < 128) { normalized += char(std::tolower(int(cp))); }
                else { normalized.append(text, start, i - start); }
            }
        }
        constexpr auto endings = " .!?\"'()[]";
        const auto first = normalized.find_first_not_of(endings);
        if (first == std::string::npos) { return false; }
        const auto last = normalized.find_last_not_of(endings);
        return std::find(spellings.begin(), spellings.end(), std::string_view(normalized).substr(first, last - first + 1)) != spellings.end();
    };
    std::optional<size_t> result;
    for (size_t i = 0; i < options.size(); ++i) {
        if (is_idk(options[i].key) || is_idk(options[i].description.get<std::string>())) {
            if (result) { return std::nullopt; }
            result = i;
        }
    }
    return result;
}

json server_decision2_context::format_cygnet(const std::string & model_name, const std::vector<server_decision2_item> & items,
        const std::vector<std::vector<float>> & scores, const std::vector<std::vector<float>> & residuals, double elapsed_ms) const {
    if (items.empty() || residuals.size() != items.size()) {
        throw std::runtime_error("H2O Cygnet result does not match the number of questions");
    }
    const size_t input_tokens = cygnet_billed_tokens(items);
    size_t processed_tokens = input_tokens, n_calibrated = 0, n_reread = 0, n_offered = 0, n_abstained = 0;
    json answers = json::object();
    for (size_t i = 0; i < items.size(); ++i) {
        const auto & item = items[i];
        const bool noul = item.type == server_decision2_question_type::noul;
        const bool score = item.type == server_decision2_question_type::score;
        const size_t n = item.options.size();
        const bool reread = item.cygnet_reread && scores[i].size() == 2 * n;
        if ((!reread && scores[i].size() != n) || !std::all_of(scores[i].begin(), scores[i].end(), [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("H2O Cygnet needs a finite score for each option");
        }
        const double t = cygnet_temperature(*cygnet, item);
        auto p = cygnet_probabilities(scores[i].data(), n, t);
        std::array<double, 4> reread_features{};
        if (reread) {
            const auto again = cygnet_probabilities(scores[i].data() + n, n, t);
            const auto first1 = cygnet_power(p, t);
            const auto second1 = cygnet_power(again, t);
            const auto top = [&](const std::vector<double> & values) -> size_t {
                if (noul && values[0] == values[1]) { return item.cygnet_positive; }
                return std::distance(values.begin(), std::max_element(values.begin(), values.end()));
            };
            double variation = 0;
            for (size_t j = 0; j < n; ++j) {
                p[j] = (p[j] + again[j]) / 2;
                variation += std::abs(first1[j] - second1[j]);
            }
            const auto top_merged = top(p);
            reread_features = {std::abs(first1[top_merged] - second1[top_merged]), variation / 2,
                double(top(first1) != top(second1)), 1};
            processed_tokens += item.cygnet_reread->size();
            ++n_reread;
        }
        if (item.cygnet_calibrate) {
            auto p1 = cygnet_power(std::move(p), t);
            const double exponent = cygnet_exponent(*cygnet, p1, residuals[i], noul, input_tokens, reread_features);
            p = cygnet_power(std::move(p1), exponent);
            ++n_calibrated;
        }
        json answer = {{"type", question_type_name(item.type)}};
        if (reread) { answer["reread"] = 2; }
        if (noul) {
            double probability = p.at(item.cygnet_positive);
            if (std::max(probability, 1 - probability) < cygnet->noul_floor) {
                probability = probability >= 0.5 ? cygnet->noul_floor : 1 - cygnet->noul_floor;
            }
            answer["noul"] = probability;
            if (item.cygnet_threshold) {
                answer["threshold"] = *item.cygnet_threshold;
                answer["decision"] = probability >= *item.cygnet_threshold;
            }
        } else {
            if (!score && n > 1 && item.cygnet_mode == "aa") {
                if (const auto idk = cygnet_idk_option(item.options)) {
                    ++n_offered;
                    double real_sum = 0;
                    for (size_t j = 0; j < n; ++j) { if (j != *idk) { real_sum += p[j]; } }
                    double top_real = 0;
                    json real = json::object();
                    for (size_t j = 0; j < n; ++j) {
                        if (j == *idk) { continue; }
                        const double value = real_sum > 0 ? p[j] / real_sum : 1.0 / (n - 1);
                        top_real = std::max(top_real, value);
                        real[item.options[j].key] = value;
                    }
                    const bool abstained = top_real < cygnet->idk_cutoff;
                    answer["idk"] = {{"option", item.options[*idk].key}, {"below", cygnet->idk_cutoff}, {"top_real", top_real},
                        {"real", real}, {"abstained", abstained}};
                    if (abstained) {
                        ++n_abstained;
                        for (size_t j = 0; j < n; ++j) {
                            p[j] = j == *idk ? cygnet->idk_cutoff : (1 - cygnet->idk_cutoff) * real.at(item.options[j].key).get<double>();
                        }
                    }
                }
            }
            const auto top = std::max_element(p.begin(), p.end());
            json probabilities = json::object(), legend = json::object();
            double expected = 0;
            for (size_t j = 0; j < n; ++j) {
                const auto & option = item.options[j];
                probabilities[option.key] = p[j];
                if (score) { legend[option.key] = option.description; expected += j * p[j]; }
            }
            if (score) {
                answer["score"] = expected;
                answer["legend"] = std::move(legend);
            } else {
                answer["choice"] = item.options[std::distance(p.begin(), top)].key;
            }
            answer["probabilities"] = std::move(probabilities);
            answer["confidence"] = n == 1 ? 1.0 : (*top - 1.0 / n) / (1.0 - 1.0 / n);
        }
        answers[item.id] = std::move(answer);
    }
    const json used = n_calibrated ? json{{"calibrator", "Y_FR"}, {"md5", cygnet->manifest_md5}, {"questions", n_calibrated}} :
        json{{"calibrator", "temperature"}};
    json effort = {{"tier", "fast"}, {"passes_per_decision", n_reread ? 2 : 1}, {"calhead", used}};
    if (n_reread) {
        effort["reread"] = n_reread;
        effort["reread_layout"] = json::array({"trained"});
    }
    if (items.front().cygnet_mode == "aa") {
        effort["idk"] = {{"below", cygnet->idk_cutoff}, {"offered", n_offered}, {"questions", n_abstained}};
    }
    return {{"model", model_name}, {"answers", answers},
        {"attention_mode", items.front().cygnet_causal ? "causal" : "bidirectional"}, {"probability_source", "native"},
        {"mode", items.front().cygnet_mode}, {"effort_used", effort},
        {"usage", {{"input_tokens", input_tokens}, {"processed_input_tokens", processed_tokens}, {"output_tokens", 0},
        {"latency_ms", std::round(elapsed_ms * 10) / 10}}}};
}

json server_decision2_context::format_response(
        const std::string & model_name,
        const std::vector<server_decision2_item> & items,
        const std::vector<std::vector<float>> & scores, const std::vector<std::vector<float>> & residuals,
        double elapsed_ms) const {
    if (items.size() != scores.size()) {
        throw std::runtime_error("decision result does not match the number of questions");
    }
    if (cygnet_scorer()) {
        return format_cygnet(model_name, items, scores, residuals, elapsed_ms);
    }
    auto answers = json::object();
    size_t input_tokens = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        answers[items[i].id] = format_answer(items[i], scores[i]);
        input_tokens += label_head() ? items[i].label_input_tokens : items[i].tokens.size();
    }
    return {
        {"model", model_name},
        {"answers", answers},
        {"usage", {{"input_tokens", input_tokens}, {"output_tokens", 0}}},
    };
}
