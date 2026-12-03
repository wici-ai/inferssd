// SPDX-License-Identifier: Apache-2.0
#include "ssd-transport.h"

#include "ggml-backend.h"
#include "ggml-ssd/gpu/stream-plan.h"
#include "ggml-ssd/io/pool-ring.h"
#include "ggml-ssd/platform/file.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ssd { namespace gpu {
namespace {

constexpr size_t chunk_bytes = size_t(16) << 20;
constexpr unsigned read_depth = 4;

using event_ptr = std::unique_ptr<ggml_backend_event, decltype(&ggml_backend_event_free)>;

struct placement {
    stream_item item;
    std::string name;
    event_ptr fence{nullptr, ggml_backend_event_free};
    int fd = -1;
    uint64_t file_offset = 0;
    stream_io io{};
    bool occupied = false; // the last copy still owns this range
    bool fenced = false;   // the queue has a completion event for that use
    bool ready = false;   // the current graph's copy has completed
};

bool overlaps(const placement & a, const placement & b) {
    const auto x = reinterpret_cast<uintptr_t>(a.item.device);
    const auto y = reinterpret_cast<uintptr_t>(b.item.device);
    return x < y ? y - x < a.item.bytes : x - y < b.item.bytes;
}

class shared_transport {
public:
    ~shared_transport() {
        reset();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            changed_.notify_all();
        }
        if (worker_.joinable()) { worker_.join(); }
        close_files(files_.data(), files_.size());
    }

    bool files(const stream_file * files, size_t count) {
        reset();
        for (size_t i = 0; i < count; ++i) {
            const auto & file = files[i];
            uint64_t length = 0;
            if (!file.base || !file.bytes || !platform::is_direct(file.fd) ||
                    !platform::file_size(file.fd, length) || file.bytes > length) {
                return false;
            }
        }
        std::vector<stream_file> next;
        if (count) { next.assign(files, files + count); }
        close_files(files_.data(), files_.size());
        files_.swap(next);
        return true;
    }

    bool plan(const stream_item * items, size_t count, uint64_t ring, uint64_t pass, bool repeat, ggml_backend_t backend) {
        const stream_plan_key next_key{count, ring, pass, repeat};
        if (count && items && backend) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (backend == backend_ && !paused_ && !failed_ && plan_key_.can_reuse(next_key, used_ != 0)) {
                size_t i = 0;
                for (; i < count; ++i) {
                    auto current = entries_[i].item;
                    current.name = entries_[i].name.c_str();
                    if (!same_stream_item(current, items[i])) { break; }
                }
                if (i == count) { return true; }
            }
        }
        reset();
        if (!count) { return true; }
        if (!items || !backend || !ring || !pass || pass % ring || ring > SIZE_MAX) { return false; }
        std::vector<placement> next;
        next.reserve(count);
        uint64_t end = 0;
        uintptr_t base = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto & item = items[i];
            const auto pointer = reinterpret_cast<uintptr_t>(item.device);
            const uint64_t position = item.start % ring;
            if (!item.host || !pointer || !item.bytes || pointer < position || item.bytes > ring - position ||
                    item.start < end || item.start >= pass || item.bytes > pass - item.start) {
                return false;
            }
            end = item.start + item.bytes;
            const uintptr_t origin = pointer - uintptr_t(position);
            if (i == 0) { base = origin; }
            if (base != origin) { return false; }

            placement next_item{item, item.name ? item.name : ""};
            next_item.item.name = nullptr;
            next_item.fence.reset(ggml_backend_event_new(ggml_backend_get_device(backend)));
            if (!next_item.fence) { return false; }
            next_item.io.source = item.pinned ? stream_source::pinned : stream_source::host;
            if (!item.pinned) {
                const auto host = reinterpret_cast<uintptr_t>(item.host);
                for (const auto & file : files_) {
                    const auto first = reinterpret_cast<uintptr_t>(file.base);
                    if (host < first || host - first >= file.bytes) { continue; }
                    if (item.bytes > file.bytes - (host - first)) { return false; }
                    next_item.fd = file.fd;
                    next_item.file_offset = host - first;
                    next_item.io.source = stream_source::direct;
                    break;
                }
            }
            if (item.require_file && next_item.fd < 0) { return false; }
            next.push_back(std::move(next_item));
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (!readers_ready_) {
            if (!reads_.init(read_depth, false)) { return false; }
            readers_ready_ = true;
        }
        if (!worker_.joinable()) { worker_ = std::thread([this] { work(); }); }
        backend_ = backend;
        entries_ = std::move(next);
        plan_key_ = next_key;
        paused_ = false;
        failed_ = false;
        staged_ = used_ = released_ = 0;
        changed_.notify_all();
        return true;
    }

    bool use(size_t index, ggml_backend_t backend, bool * ahead, stream_io * io) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (backend != backend_ || index >= entries_.size() || paused_ || failed_) { return false; }
        if (index == 0 && plan_key_.repeat && used_ != 0) {
            if (released_ != entries_.size()) {
                // A graph can stop early. Readers and queued consumers must finish before
                // the next graph may overwrite even a slot without a recorded release.
                pause(lock);
                ggml_backend_synchronize(backend_);
                for (auto & entry : entries_) { entry.occupied = entry.fenced = false; }
                paused_ = false;
            }
            staged_ = used_ = released_ = 0;
            for (auto & entry : entries_) { entry.ready = false; }
            changed_.notify_all();
        }
        if (index != used_) { return false; }
        const uint64_t generation = generation_;
        if (ahead) { *ahead = entries_[index].ready; }
        changed_.wait(lock, [&] { return generation != generation_ || paused_ || failed_ || entries_[index].ready; });
        if (generation != generation_ || paused_ || failed_) { return false; }
        ++used_;
        if (io) { *io = entries_[index].io; }
        return true;
    }

    bool release(size_t index, ggml_backend_t backend) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (backend != backend_ || paused_ || index >= used_) { return false; }
        auto & entry = entries_[index];
        if (!entry.occupied || entry.fenced) { return false; }
        ggml_backend_event_record(entry.fence.get(), backend);
        entry.fenced = true;
        ++released_;
        changed_.notify_all();
        return true;
    }

    void reset() noexcept {
        ggml_backend_t old = nullptr;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            pause(lock);
            old = backend_;
        }
        // A cancellation may have queued a consumer without its release event.
        if (old) { ggml_backend_synchronize(old); }
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        plan_key_ = {};
        backend_ = nullptr;
    }

    static void close_files(const stream_file * files, size_t count) noexcept {
        for (size_t i = 0; i < count; ++i) { platform::close_fd(files[i].fd); }
    }

private:
    void pause(std::unique_lock<std::mutex> & lock) {
        paused_ = true;
        ++generation_;
        changed_.notify_all();
        changed_.wait(lock, [&] { return !busy_; });
    }

    bool read(const placement & entry, stream_io & info) {
        if (entry.fd < 0) {
            std::memcpy(entry.item.device, entry.item.host, entry.item.bytes);
            return true;
        }
        const auto bytes = entry.item.bytes;
        const size_t chunks = 1 + (bytes - 1) / chunk_bytes;
        size_t next = 0, complete = 0;
        auto * target = static_cast<char *>(entry.item.device);
        while (complete < chunks) {
            unsigned pending = 0;
            while (next < chunks && next - complete < read_depth) {
                const size_t offset = next * chunk_bytes;
                if (!reads_.queue({entry.fd, entry.file_offset + offset, std::min(chunk_bytes, bytes - offset)},
                        target + offset, next, false)) { return false; }
                ++next;
                ++pending;
            }
            if ((pending && !reads_.submit(pending)) || !reads_.wait()) { return false; }
            for (;;) {
                io::completion done{};
                const auto popped = reads_.pop(done);
                if (!popped) { return false; }
                if (!popped.value) { break; }
                if (done.user_data >= chunks) { return false; }
                const size_t expected = std::min(chunk_bytes, bytes - size_t(done.user_data) * chunk_bytes);
                if (done.res < 0 || size_t(done.res) != expected) { return false; }
                ++complete;
                ++info.reads;
                info.read_bytes += expected;
            }
        }
        info.backend = reads_.backend_name();
        return true;
    }

    void work() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_) {
            if (paused_ || failed_ || staged_ >= entries_.size()) {
                changed_.wait(lock);
                continue;
            }
            auto & entry = entries_[staged_];
            const auto overlap = std::find_if(entries_.begin(), entries_.end(), [&](const placement & old) {
                return old.occupied && overlaps(old, entry);
            });
            if (overlap != entries_.end()) {
                if (!overlap->fenced) {
                    changed_.wait(lock);
                    continue;
                }
                busy_ = true;
                lock.unlock();
                ggml_backend_event_synchronize(overlap->fence.get());
                lock.lock();
                overlap->occupied = overlap->fenced = false;
                busy_ = false;
                changed_.notify_all();
                continue;
            }

            busy_ = true;
            lock.unlock();
            stream_io info{};
            info.source = entry.io.source;
            const bool copied = read(entry, info);
            bool readers_ready = true;
            if (!copied) {
                // Return every borrowed destination before a failed plan can free the ring.
                readers_ready = bool(reads_.drain(nullptr, [](void *, const io::completion &) {}));
                if (!readers_ready) { reads_.close_ring(); }
            }
            lock.lock();
            readers_ready_ = readers_ready;
            failed_ = !copied;
            if (copied) {
                entry.io = info;
                entry.occupied = entry.ready = true;
                ++staged_;
            }
            busy_ = false;
            changed_.notify_all();
        }
    }

    io::pool_ring reads_;
    std::vector<stream_file> files_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<placement> entries_;
    std::thread worker_;
    ggml_backend_t backend_ = nullptr;
    stream_plan_key plan_key_{};
    size_t staged_ = 0, used_ = 0, released_ = 0;
    uint64_t generation_ = 0;
    bool paused_ = true, busy_ = false, failed_ = false, stop_ = false, readers_ready_ = false;
};

void * create(const runtime_services *, int, char * error, size_t size) noexcept {
    try { return new shared_transport; }
    catch (...) {
        if (error && size) { std::snprintf(error, size, "cannot allocate the Metal dense SSD context"); }
        return nullptr;
    }
}
void quiesce(void * owner) noexcept { static_cast<shared_transport *>(owner)->reset(); }
void destroy(void * owner) noexcept { delete static_cast<shared_transport *>(owner); }

bool plan(void * owner, const stream_item * items, size_t n, uint64_t ring, uint64_t pass, bool repeat, void * stream) noexcept {
    try { return static_cast<shared_transport *>(owner)->plan(items, n, ring, pass, repeat, static_cast<ggml_backend_t>(stream)); }
    catch (...) { return false; }
}
bool use(void * owner, size_t index, void * stream, bool * ahead, stream_io * info) noexcept {
    return static_cast<shared_transport *>(owner)->use(index, static_cast<ggml_backend_t>(stream), ahead, info);
}
bool release(void * owner, size_t index, void * stream) noexcept {
    return static_cast<shared_transport *>(owner)->release(index, static_cast<ggml_backend_t>(stream));
}
bool files(void * owner, const stream_file * inputs, size_t n) noexcept {
    try {
        if (static_cast<shared_transport *>(owner)->files(inputs, n)) { return true; }
    } catch (...) {}
    shared_transport::close_files(inputs, n);
    return false;
}
}

const transport_v2 & metal_shared_transport() {
    static const transport_v2 table = {
        transport_version, sizeof(transport_v2), sizeof(runtime_services), create, quiesce, destroy,
        plan, use, release, files,
    };
    return table;
}
}}
