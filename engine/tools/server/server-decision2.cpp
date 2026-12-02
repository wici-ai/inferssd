#include "server-decision2.h"

#include "chat.h"
#include "chat-auto-parser.h"
#include "common.h"
#include "server-common.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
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

void parse_options(const json & question, server_decision2_item & item, bool d1_omni) {
    const auto error = [&item](const std::string & message) {
        return std::invalid_argument("questions." + item.id + ": " + message);
    };
    const auto type = question.value("type", json());
    const auto criteria = question.value("criteria", json());
    if (type == "choice") {
        item.type = server_decision2_question_type::choice;
        if (!criteria.is_object() || criteria.size() < (d1_omni ? 1 : 2)) {
            throw error(d1_omni ? "\"criteria\" must be a non-empty object" : "\"criteria\" must be an object with at least 2 options");
        }
        if (criteria.size() > max_options) {
            throw error("this model supports at most " + std::to_string(max_options) + " options");
        }
        for (const auto & [key, description] : criteria.items()) {
            if (!d1_omni && (key.empty() || !(description.is_null() || is_payload(description)))) {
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
            if (!d1_omni && !is_payload(criteria[i])) {
                throw error("level descriptions must be text, an object or an array");
            }
            item.options.push_back({std::to_string(i), criteria[i]});
        }
    } else if (type == "noul") {
        item.type = server_decision2_question_type::noul;
        if (!criteria.is_null() && !criteria.is_object()) {
            throw error("\"criteria\" must be an object");
        }
        if (!d1_omni && criteria.is_object()) {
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
        if (!d1_omni && criteria.size() == 2 && criteria.begin().key() == "true") {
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
    if (architecture != decision_type && !legacy && !is_joint && !is_d1_omni) {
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
    if (is_d1_omni) {
        decision_mask = llama_vocab_mask(vocab);
        if (decision_mask == LLAMA_TOKEN_NULL || llama_model_n_embd_out(model) != 3) {
            throw std::runtime_error("LFM2 D1 Omni requires a mask token and a three-type decision head");
        }
    }
    tmpl = std::make_shared<const common_chat_template>(source, "", "");
}

std::vector<server_decision2_item> server_decision2_context::prepare(const json & body, size_t max_input_tokens,
        mtmd_context * mctx, server_tokens * media_prompt) const {
    if (!supported()) {
        throw std::runtime_error("Decision 2.0 model is unavailable");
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
        parse_options(question, item, is_d1_omni);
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
    const size_t count = item.options.size();
    if (count < (is_d1_omni ? 1 : 2) || scores.size() != count) {
        throw std::runtime_error("decision result does not match the number of options");
    }
    const std::string type = question_type_name(item.type);
    const char * bucket = count <= 2 ? "2" : count <= 5 ? "3_5" : count <= 10 ? "6_10" : "11";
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
    }
    std::vector<double> probabilities(scores.begin(), scores.end());
    const auto bias = score_bias.find(count);
    if (item.type == server_decision2_question_type::score && bias != score_bias.end()) {
        for (size_t i = 0; i < count; ++i) {
            probabilities[i] += bias->second[i];
        }
    }
    if (std::any_of(probabilities.begin(), probabilities.end(), [](double value) {
            return std::isnan(value) || value == std::numeric_limits<double>::infinity();
        })) {
        throw std::runtime_error("the model could not evaluate the decision");
    }
    const double maximum = *std::max_element(probabilities.begin(), probabilities.end());
    if (!std::isfinite(maximum)) {
        throw std::runtime_error("the model could not evaluate the decision");
    }
    double sum = 0.0;
    for (double & probability : probabilities) {
        probability = std::exp((probability - maximum) / temperature);
        sum += probability;
    }
    for (double & probability : probabilities) {
        probability /= sum;
    }

    json answer = {{"type", type}};
    if (item.type == server_decision2_question_type::noul) {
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
            legend[item.options[i].key] = is_joint || is_d1_omni || description.is_string() ? description
                    : json(canonical_json(description, false).dump());
        }
        answer["score"] = expected;
        answer["legend"] = legend;
    }
    answer["probabilities"] = distribution;
    double confidence = count == 1 ? 1.0 : std::clamp(1.0 - entropy / std::log(double(count)), 0.0, 1.0);
    if (count > 1 && (is_joint || is_d1_omni) && item.type == server_decision2_question_type::choice) {
        const double uniform = 1.0 / count;
        confidence = std::max(0.0, (*std::max_element(probabilities.begin(), probabilities.end()) - uniform) / (1.0 - uniform));
    } else if (count > 1 && (is_joint || is_d1_omni)) {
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

json server_decision2_context::format_response(
        const std::string & model_name,
        const std::vector<server_decision2_item> & items,
        const std::vector<std::vector<float>> & scores) const {
    if (items.size() != scores.size()) {
        throw std::runtime_error("decision result does not match the number of questions");
    }
    auto answers = json::object();
    size_t input_tokens = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        answers[items[i].id] = format_answer(items[i], scores[i]);
        input_tokens += items[i].tokens.size();
    }
    return {
        {"model", model_name},
        {"answers", answers},
        {"usage", {{"input_tokens", input_tokens}, {"output_tokens", 0}}},
    };
}
