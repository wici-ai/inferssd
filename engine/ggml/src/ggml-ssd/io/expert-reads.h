// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "read-ring.h"
#include "expert-read-range.h"

#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ssd::io {

// A logical portion of one verified extent and the aligned read that covers it.
struct expert_read {
    read_range range{};
    size_t data_offset = 0;
    size_t payload = 0;

    bool complete(int32_t bytes) const noexcept {
        return bytes >= 0 && size_t(bytes) >= (payload ? data_offset + payload : range.nbytes) &&
                size_t(bytes) <= range.nbytes;
    }
};

inline bool expert_subrange(int fd, uint64_t start, uint64_t extent, uint64_t skip, size_t bytes,
        expert_read & out, size_t alignment = SSD_EXPERT_READ_UNIT) noexcept {
    constexpr uint64_t max_offset = uint64_t(std::numeric_limits<int64_t>::max());
    constexpr uint64_t max_read = uint64_t(std::numeric_limits<int32_t>::max());
    if (fd < 0 || !bytes || bytes > max_read || skip > extent || bytes > extent - skip ||
            start > max_offset || extent > max_offset - start ||
            !alignment || alignment > max_read || (alignment & (alignment - 1))) {
        return false;
    }
    const auto read = ssd_expert_read_aligned(start + skip, bytes, alignment);
    if (read.bytes > max_read || read.bytes > max_offset - read.offset) { return false; }
    out = {{fd, read.offset, size_t(read.bytes)}, size_t(read.data_offset), bytes};
    return true;
}

// One producer owns the ring while reads are in flight. The ordinary GGML
// operation and the grouped scheduler use the same queue and completion
// credits. They decide when to submit and which requests to give those credits.
class expert_ring {
public:
    [[nodiscard]] result<void> init(unsigned depth, bool fixed) {
        if (native) { return {status::invalid, "expert read ring initialized twice"}; }
        native.emplace();
        auto initialized = native->init(depth, fixed);
        if (!initialized) {
            native.reset();
            return initialized;
        }
        capacity = depth;
        retired_completions = 0;
        return initialized;
    }

    bool initialized() const noexcept { return native.has_value(); }
    uint64_t pending() const noexcept { return native ? native->pending() : 0; }
    uint64_t completed() const noexcept { return native ? native->completed() : retired_completions; }
    unsigned available() const noexcept { return capacity - unsigned(pending()); }
    uint64_t in_flight() const noexcept { return pending() - queued; }
    bool read_fixed() const noexcept { return native && native->read_fixed(); }
    bool buffers_registered() const noexcept { return native && native->buffers_registered(); }

    [[nodiscard]] result<void> register_buffers(const std::vector<buffer_span> & buffers) {
        return native ? native->register_buffers(buffers) : result<void>{status::invalid, "expert ring is unavailable"};
    }

    [[nodiscard]] result<void> unregister_buffers() noexcept {
        return native ? native->unregister_buffers() : result<void>{};
    }

    void close_ring() noexcept {
        if (!native) { return; }
        retired_completions = native->completed();
        native->close_ring();
        native.reset(); // platform rings cannot be initialized a second time
        capacity = 0;
        queued = 0;
    }

    void enqueue(const expert_read & request, void * data, uint64_t tag, bool fixed = false) {
        if (!available()) { throw std::runtime_error("the expert read queue is full or unavailable"); }
        check(native->queue(request.range, data, tag, fixed));
        ++queued;
    }

    bool submit_queued() {
        if (!queued) { return false; }
        check(native->submit(queued));
        queued = 0;
        return true;
    }

    template<class Ready>
    bool reap(Ready ready) {
        bool found = false;
        while (in_flight()) {
            completion done{};
            auto next = native->pop(done);
            if (!next) { throw std::runtime_error(next.error); }
            if (!next.value) { break; }
            found = true;
            ready(done);
        }
        return found;
    }

    void wait_for_completion() {
        if (in_flight()) { check(native->wait()); }
    }

    [[nodiscard]] result<void> drain(void * userdata, void (*ready)(void *, const completion &)) noexcept {
        auto drained = native ? native->drain(userdata, ready) : result<void>{};
        if (drained) { queued = 0; }
        return drained;
    }

    template<class Request, class Ready>
    void read_batch(size_t count, Request request, Ready ready) {
        if (!initialized() || pending()) {
            throw std::runtime_error("a complete expert batch needs an idle initialized ring");
        }
        size_t next = 0;
        try {
            while (next != count || in_flight()) {
                while (next != count && available()) {
                    const auto item = request(next);
                    if (item.first.range.nbytes) { enqueue(item.first, item.second, next); }
                    ++next;
                }
                submit_queued();
                if (!reap([&](const completion & done) {
                    if (done.user_data >= next) { throw std::runtime_error("unknown expert read completion"); }
                    ready(size_t(done.user_data), done.res);
                })) {
                    wait_for_completion();
                }
            }
        } catch (...) {
            // Neither a CPU tile nor a cache entry may release its destination
            // while a read still owns it.
            if (!drain(nullptr, [](void *, const completion &) {})) { std::abort(); }
            close_ring();
            throw;
        }
    }

private:
    std::optional<read_ring> native;
    uint64_t retired_completions = 0;
    unsigned capacity = 0;
    unsigned queued = 0;

    static void check(const result<void> & operation) {
        if (!operation) { throw std::runtime_error(operation.error); }
    }
};

} // namespace ssd::io
