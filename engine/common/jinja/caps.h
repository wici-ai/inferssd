#pragma once

#include "runtime.h"

#include <string>
#include <map>

namespace jinja {

struct caps {
    bool supports_tools = true;
    bool supports_tool_calls = true;
    bool supports_system_role = true;
    bool supports_parallel_tool_calls = true;
    bool supports_preserve_reasoning = false; // support assistant message with reasoning_content

    // one of the 2 content capabilities must be true
    bool supports_string_content = true;
    bool supports_typed_content = false;

    bool supports_object_arguments = false;

    // renders two user messages in a row without raising (Mistral's templates raise unless user and assistant alternate)
    bool supports_consecutive_user_messages = true;

    // renders a second system message after the first without raising (Qwen3.5, Apertus and Mistral's templates raise)
    bool supports_multiple_system_messages = true;

    // renders a tool call ID longer than 9 characters without raising (Mistral's templates raise unless it is 9)
    bool supports_long_tool_call_ids = true;

    // for reporting on server
    std::map<std::string, bool> to_map() const;

    // for debugging
    std::string to_string() const;
};

caps caps_get(jinja::program & prog);

} // namespace jinja
