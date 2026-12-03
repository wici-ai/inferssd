// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "transport.h"

#include <string_view>

namespace ssd::gpu {

struct stream_plan_key {
    size_t count;
    uint64_t ring_bytes;
    uint64_t pass_bytes;
    bool repeat;

    bool can_reuse(const stream_plan_key & next, bool started) const noexcept {
        return count == next.count && ring_bytes == next.ring_bytes && pass_bytes == next.pass_bytes &&
            repeat == next.repeat && (repeat || !started);
    }
};

inline bool same_stream_item(const stream_item & current, const stream_item & next) noexcept {
    const std::string_view name = current.name ? current.name : "";
    return name == (next.name ? next.name : "") && current.host == next.host && current.bytes == next.bytes &&
        current.device == next.device && current.start == next.start && current.pinned == next.pinned &&
        current.require_file == next.require_file;
}

} // namespace ssd::gpu
