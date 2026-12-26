#pragma once
#include "../chat.h"
#include "../chat-auto-parser.h"
#include <functional>
#include <optional>

namespace inferssd { namespace chat {
using json = nlohmann::ordered_json;
// Borrow the existing common helpers; no renderer/iterator copies or state.
using render = std::string (*)(const common_chat_template &, const autoparser::generation_params &,
    const std::optional<json> &, const std::optional<json> &, const std::optional<json> &,
    std::vector<llama_tokenize_input_span> *);
using for_each = void (*)(const json &, const std::function<void(const json &)> &);
using for_each_parameter = void (*)(const json &,
    const std::function<void(const std::string &, const json &, bool)> &);
struct services { render apply; for_each functions; for_each_parameter parameters; };
// Request normalization and rendering must consult the same GGUF template.
const common_chat_template & select_template(const common_chat_templates * tmpls, bool has_tools);
bool is_inkling_template(const std::string & src);
bool is_hy_v4_template(const std::string & src);
void configure_muse_caps(common_chat_template *, common_chat_template *);
// Template variables that keep a sent assistant message rendering the same whatever follows it; set before the
// launch's and the request's own kwargs, which override them.
void keep_history_stable(const std::string & source, json & extra_context);
// Move Qwen4's "Reasoning effort is set to <effort>." directive after the leading tools and system/developer
// blocks (right before the first non-system turn) so requests at different efforts reuse the same prefix cache.
// Returns true if the template matched the expected Qwen4 structure and was rewritten; leaves source untouched otherwise.
bool normalize_qwen4_reasoning_effort(std::string & source);
common_chat_params deepseek(const common_chat_template &, const autoparser::generation_params &,
    bool v41, services);
// DeepSeek V4.1 names its DSML tags with a leading space, as the tool instructions of its template show.
bool is_deepseek_v41_template(const std::string & src);
// DeepSeek V4.1 joins the content blocks of a message with two newlines, and an image is a block of its own. Its
// templates read typed blocks, but the capability probe finds only string content, so the parts of a message reach
// them as one string with the media markers run into the text. Give each message that holds a media marker part to
// the template as typed text blocks, with the marker as the block of its image. Messages without one keep their JSON.
void deepseek_v41_media(const std::vector<common_chat_msg> & msgs, json & messages);
common_chat_params muse(const common_chat_template &, const autoparser::generation_params &, services);
common_chat_params inkling(const common_chat_template &, const autoparser::generation_params &, services);
// Inkling gives an image its own message block, <|message_user|><|content_image|>...<|end_message|>, and its template
// raises on a media marker part. Render each media marker part as a text part, which makes it a block of its own, and
// drop the <|content_text|> that opens that block: mtmd puts <|content_image|> there. nullopt without media markers.
std::optional<common_chat_params> inkling_media(const common_chat_templates_inputs & inputs,
    const std::function<common_chat_params(const common_chat_templates_inputs &)> & apply);
// llama-cli writes its media markers into the string content of a message, and inkling_media and deepseek_v41_media
// lay out an image from its media marker part. For an Inkling or DeepSeek V4.1 template, split such content at each
// marker into text and media marker parts, the parts a server request gives. Other templates keep the string, and so
// does a message without the marker.
void cli_media_parts(const common_chat_templates * tmpls, std::vector<common_chat_msg> & msgs,
    const std::string & marker);
}} // namespace inferssd::chat
