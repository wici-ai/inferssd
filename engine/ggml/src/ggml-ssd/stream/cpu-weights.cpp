// SPDX-License-Identifier: Apache-2.0
#include "cpu-weights.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/io/expert-reads.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/platform/memory.h"
#include "ggml-ssd/store/source.h"
#include "ggml-ssd/telemetry/telemetry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

namespace {

constexpr size_t io_block = 1 << 20;
constexpr size_t io_request_bytes = 16 * io_block;
constexpr size_t arena_alignment = 65536;
static_assert(io_block % arena_alignment == 0, "direct read chunks must be aligned");

struct weight_profile {
    std::atomic<uint64_t> reader_service_ns{0};
    std::atomic<uint64_t> reader_completion_wait_ns{0};
    std::atomic<uint64_t> reader_serialization_wait_ns{0};
    std::atomic<uint64_t> cache_fill_attempts{0};
    std::atomic<uint64_t> cache_fills{0};
    std::atomic<uint64_t> cache_host_admission_ns{0};
    std::atomic<uint64_t> cache_host_denials{0};
    std::atomic<uint64_t> cache_weight_budget_denials{0};
    std::atomic<uint64_t> cache_backing_reserve_failures{0};
    std::atomic<uint64_t> cache_backing_commit_failures{0};
    std::atomic<uint64_t> cache_metadata_failures{0};
    std::atomic<uint64_t> cache_bypassed_calls{0};
    std::atomic<uint64_t> cache_bypassed_bytes{0};
    std::atomic<uint64_t> cache_copy_ns{0};
    std::atomic<uint64_t> cache_copied_bytes{0};
};

class profile_timer {
public:
    explicit profile_timer(std::atomic<uint64_t> * total) :
        total(total), start(total ? clock::now() : clock::time_point{}) {}
    ~profile_timer() { stop(); }

    void stop() {
        if (total) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - start).count();
            total->fetch_add(uint64_t(ns), std::memory_order_relaxed);
            total = nullptr;
        }
    }

private:
    using clock = std::chrono::steady_clock;
    std::atomic<uint64_t> * total;
    const clock::time_point start;
};

struct weight_state {
    weight_state(size_t max_bytes, bool profile_enabled) : budget(max_bytes), profile_enabled(profile_enabled) {}
    const size_t budget;
    const bool profile_enabled;
    weight_profile profile;
    std::atomic<size_t> resident_weights{0};
    std::atomic<size_t> peak_weights{0};
    std::atomic<size_t> resident_staging_weights{0};
    std::atomic<size_t> peak_staging_weights{0};
    std::atomic<size_t> peak_cached_weights{0};
    std::atomic<uint64_t> read_bytes{0};
    std::atomic<uint64_t> read_calls{0};
    std::atomic<uint64_t> cache_hit_calls{0};
    std::atomic<uint64_t> cache_hit_bytes{0};
    std::atomic<uint64_t> indexed_expert_read_calls{0};
    std::atomic<uint64_t> indexed_expert_read_bytes{0};
};

struct weight_read {
    char * dest;
    uint64_t offset;
    size_t logical;
    size_t physical;
};

// The shared rings allow a single producer. Hold the lock only while a batch
// owns the ring; every batch has relinquished its destination before return.
class weight_reader {
public:
    bool read(weight_state & state, int fd, const weight_read * ranges, size_t count) {
        profile_timer serialization(state.profile_enabled ? &state.profile.reader_serialization_wait_ns : nullptr);
        std::lock_guard<std::mutex> lock(mutex);
        serialization.stop();
        if (!ring) {
            auto native = std::make_unique<ssd::io::read_ring>();
            const auto initialized = native->init(depth, false);
            if (!initialized) {
                GGML_LOG_ERROR("InferSSD could not initialize its SSD read ring: %s\n", initialized.error.c_str());
                return false;
            }
            ring = std::move(native);
        }
        if (!read_batches(*ring, state, fd, ranges, count)) {
            ring.reset();
            return false;
        }
        return true;
    }

private:
    static constexpr unsigned depth = 4;

    static bool read_batches(ssd::io::read_ring & ring, weight_state & state, int fd, const weight_read * ranges, size_t count) {
        // The lock serializes this interval across batches sharing the reader. It
        // includes queue, submission and reaping time, plus any completion waits.
        profile_timer service(state.profile_enabled ? &state.profile.reader_service_ns : nullptr);
        size_t range = 0, at = 0;
        while (range < count) {
            std::array<size_t, depth> expected{};
            std::array<uint64_t, depth> offsets{};
            unsigned requests = 0;
            while (requests < depth && range < count) {
                const auto & current = ranges[range];
                const size_t bytes = std::min(io_request_bytes, current.physical - at);
                expected[requests] = std::min(bytes, current.logical - at);
                offsets[requests] = current.offset + at;
                const auto queued = ring.queue({fd, offsets[requests], bytes}, current.dest + at, requests, false);
                if (!queued) {
                    return fail(ring, queued.error);
                }
                ++requests;
                at += bytes;
                if (at >= current.logical) {
                    ++range;
                    at = 0;
                }
            }
            const auto submitted = ring.submit(requests);
            if (!submitted) {
                return fail(ring, submitted.error);
            }
            for (unsigned completed = 0; completed < requests;) {
                ssd::io::completion completion{};
                const auto popped = ring.pop(completion);
                if (!popped) {
                    return fail(ring, popped.error);
                }
                if (!popped.value) {
                    profile_timer wait(state.profile_enabled ? &state.profile.reader_completion_wait_ns : nullptr);
                    const auto waited = ring.wait();
                    wait.stop();
                    if (!waited) {
                        return fail(ring, waited.error);
                    }
                    continue;
                }
                const auto request = completion.user_data;
                if (request >= requests) {
                    return fail(ring, "invalid read completion tag");
                }
                if (completion.res < 0 || size_t(completion.res) < expected[request]) {
                    GGML_LOG_ERROR("InferSSD direct read at %" PRIu64 " returned %d bytes, expected at least %zu\n",
                        offsets[request], completion.res, expected[request]);
                    return fail(ring, "incomplete GGUF read");
                }
                state.read_bytes.fetch_add(uint64_t(completion.res), std::memory_order_relaxed);
                state.read_calls.fetch_add(1, std::memory_order_relaxed);
                ++completed;
            }
        }
        return true;
    }

    static bool fail(ssd::io::read_ring & ring, const std::string & error) {
        GGML_LOG_ERROR("InferSSD SSD read ring: %s\n", error.c_str());
        const auto drained = ring.drain(nullptr, [](void *, const ssd::io::completion &) {});
        if (!drained) {
            GGML_LOG_ERROR("InferSSD SSD read ring drain: %s\n", drained.error.c_str());
        }
        return false;
    }

    std::mutex mutex;
    std::unique_ptr<ssd::io::read_ring> ring;
};

void record_peak(std::atomic<size_t> & peak, size_t value) {
    size_t previous = peak.load(std::memory_order_relaxed);
    while (previous < value && !peak.compare_exchange_weak(previous, value, std::memory_order_relaxed)) {}
}

bool reserve_weights(weight_state & state, size_t bytes, size_t & total) {
    size_t used = state.resident_weights.load(std::memory_order_relaxed);
    do {
        if (bytes > state.budget || used > state.budget - bytes) {
            return false;
        }
    } while (!state.resident_weights.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
    total = used + bytes;
    return true;
}

struct cache_key {
    const void * file;
    uint64_t offset;
    size_t length;
    bool operator==(const cache_key & other) const {
        return file == other.file && offset == other.offset && length == other.length;
    }
};

struct cache_key_hash {
    size_t operator()(const cache_key & key) const {
        const size_t first = std::hash<const void *>{}(key.file);
        const size_t second = std::hash<uint64_t>{}(key.offset);
        const size_t third = std::hash<size_t>{}(key.length);
        return first ^ (second + (first << 6) + (first >> 2)) ^ (third + (second << 6) + (second >> 2));
    }
};

struct cache_payload_release {
    size_t capacity;
    void operator()(char * data) const {
        ssd::platform::arena_release(data, capacity);
    }
};

using cache_payload = std::unique_ptr<char, cache_payload_release>;

cache_payload map_cache_payload(size_t capacity, weight_profile * profile) {
    void * data = ssd::platform::arena_reserve(capacity, nullptr, 0);
    if (!data) {
        if (profile) { profile->cache_backing_reserve_failures.fetch_add(1, std::memory_order_relaxed); }
    } else if (!ssd::platform::arena_commit(data, capacity)) {
        if (profile) { profile->cache_backing_commit_failures.fetch_add(1, std::memory_order_relaxed); }
        ssd::platform::arena_release(data, capacity);
        data = nullptr;
    }
    return cache_payload(static_cast<char *>(data), {capacity});
}

// Each GGUF handle belongs to the model and is immutable while it is loaded.
// Consumers always copy into their own arena, so the cache may evict a range
// as soon as the mutex is released without affecting an executing graph.
class weight_read_cache {
    struct entry {
        cache_key key;
        cache_payload data;
    };
    using entry_list = std::list<entry>;

public:
    explicit weight_read_cache(weight_state & state) : state(state) {}
    size_t limit() const { return state.budget >= size_t(64) * io_block ? state.budget / 2 : 0; }
    bool eligible(size_t length) const {
        // Very small ranges are cheaper to read directly than to retain as
        // individual entries. A single range must not dominate the cache.
        return length >= 16 * 1024 && length <= limit() / 4;
    }

    bool fetch(const cache_key & key, char * out) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = index.find(key);
        if (found == index.end()) {
            return false;
        }
        std::memcpy(out, found->second->data.get(), key.length);
        entries.splice(entries.begin(), entries, found->second);
        if (unused_large_evictions || scan_level) { reset_scan(); }
        state.cache_hit_calls.fetch_add(1, std::memory_order_relaxed);
        state.cache_hit_bytes.fetch_add(key.length, std::memory_order_relaxed);
        return true;
    }

    void store(const cache_key & key, const char * data, ssd::host::context_client * host) {
        // Host admission can reclaim this cache, so take the ticket before
        // holding its mutex.
        const size_t capacity = (key.length + arena_alignment - 1) & ~(arena_alignment - 1);
        auto * profile = state.profile_enabled ? &state.profile : nullptr;
        if (bypass_scan_fill(key)) {
            if (profile) {
                profile->cache_bypassed_calls.fetch_add(1, std::memory_order_relaxed);
                profile->cache_bypassed_bytes.fetch_add(key.length, std::memory_order_relaxed);
            }
            return;
        }
        if (profile) { profile->cache_fill_attempts.fetch_add(1, std::memory_order_relaxed); }
        profile_timer admission(profile && host ? &profile->cache_host_admission_ns : nullptr);
        auto admitted = host ? host->take(capacity, 0, ssd::host::requester::ram_cache) :
            ssd::result<ssd::host::allocation_ticket>{};
        admission.stop();
        if (!admitted) {
            if (profile) { profile->cache_host_denials.fetch_add(1, std::memory_order_relaxed); }
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (index.find(key) != index.end()) {
            return;
        }
        // Charge full aligned backing allocations. Unmapping on eviction
        // releases pages instead of relying on the process heap's trim policy.
        while (used > limit() - capacity) {
            erase(std::prev(entries.end()));
        }
        size_t total;
        if (!reserve_weights(state, capacity, total)) {
            if (profile) { profile->cache_weight_budget_denials.fetch_add(1, std::memory_order_relaxed); }
            return;
        }
        auto payload = map_cache_payload(capacity, profile);
        if (!payload) {
            state.resident_weights.fetch_sub(capacity, std::memory_order_relaxed);
            return;
        }
        {
            profile_timer copy(profile ? &profile->cache_copy_ns : nullptr);
            std::memcpy(payload.get(), data, key.length);
            if (profile) { profile->cache_copied_bytes.fetch_add(key.length, std::memory_order_relaxed); }
        }
        admitted.value.commit();
        try {
            entries.push_front({key, std::move(payload)});
            try {
                index.emplace(key, entries.begin());
            } catch (const std::bad_alloc &) {
                entries.pop_front();
                throw;
            }
        } catch (const std::bad_alloc &) {
            if (profile) { profile->cache_metadata_failures.fetch_add(1, std::memory_order_relaxed); }
            state.resident_weights.fetch_sub(capacity, std::memory_order_relaxed);
            return;
        }
        if (profile) { profile->cache_fills.fetch_add(1, std::memory_order_relaxed); }
        used += capacity;
        record_peak(state.peak_weights, total);
        record_peak(state.peak_cached_weights, used);
    }

    bool reserve_staging(size_t bytes, size_t & total) {
        if (bytes > state.budget) {
            return false;
        }
        if (!limit()) {
            return reserve_weights(state, bytes, total);
        }
        std::lock_guard<std::mutex> lock(mutex);
        while (!reserve_weights(state, bytes, total)) {
            if (entries.empty()) {
                return false;
            }
            erase(std::prev(entries.end()));
        }
        return true;
    }

    void reclaim(uint64_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        const uint64_t target = bytes < used ? used - bytes : 0;
        while (used > target) {
            erase(std::prev(entries.end()));
        }
    }

    void close_file(const void * file) {
        if (!limit()) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        auto it = entries.begin();
        while (it != entries.end()) {
            if (it->key.file == file) {
                it = erase(it);
            } else {
                ++it;
            }
        }
        reset_scan();
    }

private:
    // A cache volume of discarded large payloads without a hit starts a bypass window. If a subsequent trial
    // also discards a cache volume, defer fills for longer, up to four cache volumes. A real hit or a recently
    // skipped key resets the window, including when it recurs during the fill trial between windows.
    bool bypass_scan_fill(const cache_key & key) {
        if (key.length < io_block) { return false; }
        std::lock_guard<std::mutex> lock(mutex);
        if (scan_level && std::find(skipped.begin(), skipped.end(), key) != skipped.end()) {
            reset_scan();
            return false;
        }
        if (!scan_remaining && unused_large_evictions >= limit()) {
            constexpr size_t max_level = 3;
            scan_level = std::min(scan_level + 1, max_level);
            const size_t multiplier = size_t(1) << (scan_level - 1);
            scan_remaining = std::min(limit(), std::numeric_limits<size_t>::max() / multiplier) * multiplier;
            unused_large_evictions = 0;
        }
        if (scan_level) {
            skipped[next_skipped] = scan_remaining ? key : cache_key{};
            next_skipped = (next_skipped + 1) % skipped.size();
        }
        if (!scan_remaining) { return false; }
        scan_remaining -= std::min(scan_remaining, key.length);
        return true;
    }

    void reset_scan() {
        unused_large_evictions = scan_remaining = scan_level = next_skipped = 0;
        skipped.fill({});
    }

    entry_list::iterator erase(entry_list::iterator it) {
        const size_t capacity = it->data.get_deleter().capacity;
        if (!scan_remaining && it->key.length >= io_block) {
            const size_t room = limit() - unused_large_evictions;
            unused_large_evictions += std::min(room, capacity);
        }
        index.erase(it->key);
        const auto next = entries.erase(it);
        used -= capacity;
        state.resident_weights.fetch_sub(capacity, std::memory_order_relaxed);
        return next;
    }

    weight_state & state;
    std::mutex mutex;
    entry_list entries;
    std::unordered_map<cache_key, entry_list::iterator, cache_key_hash> index;
    size_t used = 0;
    size_t unused_large_evictions = 0, scan_remaining = 0, scan_level = 0, next_skipped = 0;
    std::array<cache_key, 64> skipped{};
};

struct owned_weights {
    owned_weights(size_t budget, bool profile) : state(budget, profile), cache(state) {}
    weight_state state;
    weight_read_cache cache;
    weight_reader reader;
    // The ordinary GGML routed op owns its verified expert reads through the
    // grouped expert I/O implementation. Dense operands keep their own cache.
    std::mutex expert_io_mutex;
    ssd::io::expert_ring expert_io;
};

class arena {
public:
    explicit arena(owned_weights & weights, ssd::host::context_client * host = nullptr) : host(host), weights(weights) {}
    arena(const arena &) = delete;
    arena & operator=(const arena &) = delete;
    ~arena() { release(); }

    bool ensure(size_t bytes, bool report_denial = true) {
        if (capacity >= bytes) {
            return true;
        }
        release();
        size_t total;
        if (!weights.cache.reserve_staging(bytes, total)) {
            return false;
        }
        auto admitted = host ? host->take(bytes) : ssd::result<ssd::host::allocation_ticket>{};
        if (!admitted) {
            weights.state.resident_weights.fetch_sub(bytes, std::memory_order_relaxed);
            if (report_denial) {
                GGML_LOG_ERROR("InferSSD CPU staging admission (%zu bytes): %s\n", bytes, admitted.error.c_str());
            }
            return false;
        }
        data = static_cast<char *>(ssd::platform::aligned_alloc_bytes(arena_alignment, bytes));
        if (!data) {
            weights.state.resident_weights.fetch_sub(bytes, std::memory_order_relaxed);
            return false;
        }
        if (host) {
            ssd::platform::arena_populate(data, bytes);
        }
        admitted.value.commit();
        capacity = bytes;
        record_peak(weights.state.peak_weights, total);
        const size_t staging = weights.state.resident_staging_weights.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        record_peak(weights.state.peak_staging_weights, staging);
        return true;
    }

    void release() {
        if (!data) {
            return;
        }
        ssd::platform::aligned_free(data);
        if (host) { (void) host->note_known_memory_change(); }
        weights.state.resident_staging_weights.fetch_sub(capacity, std::memory_order_relaxed);
        weights.state.resident_weights.fetch_sub(capacity, std::memory_order_relaxed);
        data = nullptr;
        capacity = 0;
    }

    void limit_size(size_t bytes) {
        if (capacity > bytes) {
            release();
        }
    }

    size_t size() const { return capacity; }
    char * data = nullptr;
    ssd::host::context_client * const host;
private:
    owned_weights & weights;
    size_t capacity = 0;
};

struct weight_file {
    std::shared_ptr<owned_weights> weights;
    int fd = -1;
    void * base = nullptr;
    uint64_t offset = 0;
    size_t bytes = 0;
    size_t reserved = 0;
    size_t alignment = 0;
    ssd::store::source_view expert_source;
    int expert_fd = -1;
    bool require_expert_source = false;

    ~weight_file() {
        weights->cache.close_file(this);
        if (base) {
            ssd::platform::arena_release(base, reserved);
        }
        if (fd >= 0) {
            ssd::platform::close_fd(fd);
        }
    }

    uint64_t file_offset(const ggml_tensor * tensor, size_t skip, size_t size) const {
        const auto address = reinterpret_cast<uintptr_t>(tensor->data);
        const auto start = reinterpret_cast<uintptr_t>(base);
        if (address < start || address - start > bytes || skip > bytes - (address - start) ||
                size > bytes - (address - start) - skip) {
            GGML_ABORT("InferSSD tensor %s is outside its GGUF shard", tensor->name);
        }
        return offset + (address - start) + skip;
    }

    bool read_ranges(const weight_read * ranges, size_t count, ssd::host::context_client * host) const {
        GGML_ASSERT(count <= GGML_SSD_EXPERT_BATCH_SIZE);
        std::array<weight_read, GGML_SSD_EXPERT_BATCH_SIZE> misses{};
        size_t n_misses = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto & range = ranges[i];
            if (!weights->cache.eligible(range.logical) ||
                    !weights->cache.fetch({this, range.offset, range.logical}, range.dest)) {
                misses[n_misses++] = range;
            }
        }
        if (n_misses && !weights->reader.read(weights->state, fd, misses.data(), n_misses)) {
            return false;
        }
        for (size_t i = 0; i < n_misses; ++i) {
            const auto & miss = misses[i];
            if (weights->cache.eligible(miss.logical)) {
                weights->cache.store({this, miss.offset, miss.logical}, miss.dest, host);
            }
        }
        return true;
    }

    bool read(char * data, uint64_t start, size_t logical, ssd::host::context_client * host) const {
        if (logical == 0) { return true; }
        // The allocation includes sector padding. A short read can still cover the logical range.
        const weight_read range{data, start, logical, GGML_PAD(logical, alignment)};
        return read_ranges(&range, 1, host);
    }

    bool copy(char * out, uint64_t start, size_t size, arena & bounce) const {
        if (!bounce.ensure(io_block)) {
            return false;
        }
        while (size) {
            const size_t prefix = size_t(start % alignment);
            const size_t count = std::min(size, io_block - prefix);
            if (!read(bounce.data, start - prefix, prefix + count, bounce.host)) {
                return false;
            }
            std::memcpy(out, bounce.data + prefix, count);
            out += count;
            start += count;
            size -= count;
        }
        return true;
    }
};

void free_file(ggml_backend_buffer_t buffer) {
    delete static_cast<weight_file *>(buffer->context);
}

void * file_base(ggml_backend_buffer_t buffer) {
    return static_cast<weight_file *>(buffer->context)->base;
}

void get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * dest, size_t skip, size_t size) {
    const auto & file = *static_cast<weight_file *>(buffer->context);
    const uint64_t offset = file.file_offset(tensor, skip, size);
    // Small scalar and metadata reads outside the graph also go through the
    // direct reader. This path never allocates a whole operand for a copy.
    arena bounce(*file.weights);
    if (!file.copy(static_cast<char *>(dest), offset, size, bounce)) {
        GGML_ABORT("InferSSD could not read tensor %s", tensor->name);
    }
}

void readonly_set(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) {
    GGML_ABORT("cannot write into InferSSD GGUF weights");
}

void readonly_clear(ggml_backend_buffer_t, uint8_t) {
    GGML_ABORT("cannot clear InferSSD GGUF weights");
}

ggml_backend_buffer_t source_buffer(const ggml_tensor * tensor) {
    while (tensor && tensor->view_src) {
        tensor = tensor->view_src;
    }
    return tensor ? tensor->buffer : nullptr;
}

struct operand {
    weight_file * file = nullptr;
    size_t position = 0;
    size_t prefix = 0;
    uint64_t offset = 0;
    size_t logical = 0;
};

} // namespace

struct ggml_ssd_weights { std::shared_ptr<owned_weights> value; };

ggml_ssd_weights * ggml_ssd_weights_create(size_t budget) {
    if (budget < 2 * io_block) { return nullptr; }
    try {
        const auto debug = ssd::telemetry::read_debug_environment();
        return new ggml_ssd_weights{std::make_shared<owned_weights>(budget, debug && debug.value.profile)};
    } catch (const std::bad_alloc &) { return nullptr; }
}

ggml_ssd_weights * ggml_ssd_weights_share(const ggml_ssd_weights * weights) {
    return weights ? new (std::nothrow) ggml_ssd_weights{weights->value} : nullptr;
}

size_t ggml_ssd_weights_budget(const ggml_ssd_weights * weights) {
    return weights ? weights->value->state.budget : 0;
}

size_t ggml_ssd_weights_unallocated_bytes(const ggml_ssd_weights * weights) {
    if (!weights) { return 0; }
    const auto & state = weights->value->state;
    return state.budget - std::min(state.budget, state.resident_weights.load(std::memory_order_relaxed));
}

void ggml_ssd_weights_free(ggml_ssd_weights * weights) { delete weights; }
void ggml_ssd_weights_reclaim(ggml_ssd_weights * weights, uint64_t bytes) {
    if (weights) { weights->value->cache.reclaim(bytes); }
}

bool ggml_ssd_buffer_is_weight(ggml_backend_buffer_t buffer) {
    return buffer && ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT;
}

bool ggml_ssd_tensor_is_weight(const ggml_tensor * tensor) {
    return ggml_ssd_buffer_is_weight(source_buffer(tensor));
}

int ggml_ssd_weight_fd(ggml_backend_buffer_t buffer) {
    return ggml_ssd_buffer_is_weight(buffer) ? static_cast<weight_file *>(buffer->context)->fd : -1;
}

bool ggml_ssd_tensor_upload(const ggml_tensor * src, ggml_tensor * dst, void * host) {
    const auto buffer = source_buffer(src);
    if (!ggml_ssd_buffer_is_weight(buffer) || !ggml_are_same_layout(src, dst)) {
        return false;
    }
    const auto & file = *static_cast<weight_file *>(buffer->context);
    const size_t bytes = ggml_nbytes(src);
    const uint64_t offset = file.file_offset(src, 0, bytes);
    arena bounce(*file.weights, static_cast<ssd::host::context_client *>(host));
    // The backend's tensor set consumes its host buffer synchronously. Use a
    // full direct request where the shared weight budget and host allow it,
    // reducing both ring submissions and synchronous device copies.
    const size_t preferred = std::min({ bytes, io_request_bytes, file.weights->state.budget / 2 }) &
            ~(arena_alignment - 1);
    const size_t upload = preferred > io_block && bounce.ensure(preferred, false) ? preferred : io_block;
    if (!bounce.ensure(upload)) {
        return false;
    }
    for (size_t at = 0; at < bytes;) {
        const uint64_t start = offset + at;
        const size_t prefix = start % file.alignment;
        const size_t count = std::min(bytes - at, upload - prefix);
        if (!file.read(bounce.data, start - prefix, prefix + count, bounce.host)) {
            return false;
        }
        ggml_backend_tensor_set(dst, bounce.data + prefix, at, count);
        at += count;
    }
    return true;
}

static owned_weights * weights_for(const ggml_tensor * operation) {
    for (auto * src : operation->src) {
        const auto buffer = source_buffer(src);
        if (ggml_ssd_buffer_is_weight(buffer)) {
            return static_cast<weight_file *>(buffer->context)->weights.get();
        }
    }
    return nullptr;
}

static owned_weights * graph_weights(const ggml_cgraph * graph) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (auto * weights = weights_for(graph->nodes[i])) { return weights; }
    }
    return nullptr;
}

bool ggml_ssd_graph_has_weights(const ggml_cgraph * graph) {
    return graph_weights(graph) != nullptr;
}

size_t ggml_ssd_payload_budget(const ggml_tensor * operation) {
    const auto * weights = weights_for(operation);
    if (!weights) { return 0; }
    return (weights->state.budget & ~(arena_alignment - 1)) - arena_alignment;
}

ggml_backend_buffer_t ggml_ssd_buffer_open(ggml_ssd_weights * weights, const char * path,
        int indexed_fd, uint64_t offset, size_t bytes) {
    std::unique_ptr<weight_file> file(new (std::nothrow) weight_file);
    if (!weights || !file || !bytes) { return nullptr; }
    file->weights = weights->value;
    std::string error;
    file->fd = ssd::platform::open_direct_matching(path, indexed_fd, &error);
    uint64_t size = 0;
    if (file->fd < 0 || !ssd::platform::file_size(file->fd, size) || offset > size || bytes > size - offset) {
        GGML_LOG_ERROR("InferSSD could not open a direct GGUF range in %s: %s\n", path, error.c_str());
        return nullptr;
    }
    file->offset = offset;
    file->bytes = bytes;
    file->alignment = ssd::platform::direct_alignment(file->fd);
    if (!file->alignment || (file->alignment & (file->alignment - 1)) != 0 || file->alignment > arena_alignment) {
        GGML_LOG_ERROR("InferSSD direct read alignment is unsupported for %s\n", path);
        return nullptr;
    }
    const auto page = ssd::platform::page_size();
    if (bytes > SIZE_MAX - page) { return nullptr; }
    file->reserved = GGML_PAD(bytes, page);
    file->base = ssd::platform::arena_reserve(file->reserved, nullptr, 0);
    if (!file->base) {
        GGML_LOG_ERROR("InferSSD could not reserve the GGUF address range for %s\n", path);
        return nullptr;
    }
    ggml_backend_buffer_i ops{};
    ops.free_buffer = free_file;
    ops.get_base = file_base;
    ops.set_tensor = readonly_set;
    ops.get_tensor = get_tensor;
    ops.clear = readonly_clear;
    auto * buffer = ggml_backend_buffer_init(ggml_backend_cpu_buffer_type(), ops, file.release(), bytes);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT);
    return buffer;
}

bool ggml_ssd_bind_expert_source(const ggml_tensor * tensor, const ssd::store::source_view & source) {
    auto * file = static_cast<weight_file *>(source_buffer(tensor)->context);
    const uint64_t start = file->file_offset(tensor, 0, ggml_nbytes(tensor));
    size_t block = 0;
    if (!source.resolve || !source.dense_blocks ||
            source.dense_blocks(source.userdata, tensor->name, ggml_nbytes(tensor), &block) != size_t(tensor->ne[2]) ||
            block != tensor->nb[2]) {
        return false;
    }
    uint64_t offset = 0;
    size_t bytes = 0;
    int fd = -1;
    if (!source.resolve(source.userdata, tensor->name, 0, block, tensor->ne[2], &fd, &offset, &bytes) ||
            offset != start || bytes != block) {
        return false;
    }
    ssd::platform::file_identity original, indexed;
    if (!ssd::platform::identity(file->fd, original) || !ssd::platform::identity(fd, indexed) ||
            original.device != indexed.device || original.id_lo != indexed.id_lo ||
            original.id_hi != indexed.id_hi || original.size != indexed.size ||
            file->alignment != ssd::platform::direct_alignment(fd) || (file->expert_fd >= 0 && file->expert_fd != fd)) {
        return false;
    }
    file->expert_source = source;
    file->expert_fd = fd;
    return true;
}

void ggml_ssd_require_expert_source(ggml_backend_buffer_t buffer) {
    static_cast<weight_file *>(buffer->context)->require_expert_source = true;
}

struct ggml_ssd_node {
    ggml_ssd_node(owned_weights & owner, ssd::host::context_client * host) : owner(owner), weights(owner, host), expert(owner, host) {}
    owned_weights & owner;
    arena weights;
    ggml_tensor node{};
    std::array<ggml_tensor, GGML_MAX_SRC> sources{};
    arena expert;
    std::array<const void *, GGML_SSD_EXPERT_BATCH_SIZE> expert_data{};
    bool failed = false;
    uint64_t batch_matmuls = 0;
    uint64_t batch_weight_bytes = 0;
    uint64_t initial_reads = owner.state.read_calls.load(std::memory_order_relaxed);
    uint64_t initial_hits = owner.state.cache_hit_calls.load(std::memory_order_relaxed);
};

struct ggml_ssd_node * ggml_ssd_node_create(const ggml_cgraph * graph, void * host) {
    auto * weights = graph_weights(graph);
    return weights ? new (std::nothrow) ggml_ssd_node(*weights, static_cast<ssd::host::context_client *>(host)) : nullptr;
}

void ggml_ssd_node_free(struct ggml_ssd_node * node) {
    if (node) {
        const auto & state = node->owner.state;
        const uint64_t calls = state.read_calls.load(std::memory_order_relaxed);
        const uint64_t hits = state.cache_hit_calls.load(std::memory_order_relaxed);
        if (calls != node->initial_reads || hits != node->initial_hits) {
            char profile_json[1024];
            profile_json[0] = '\0';
            if (state.profile_enabled) {
                const auto & profile = state.profile;
                std::snprintf(profile_json, sizeof(profile_json),
                    ",\"reader_service_ns\":%" PRIu64 ",\"reader_completion_wait_ns\":%" PRIu64
                    ",\"reader_serialization_wait_ns\":%" PRIu64 ",\"cache_fill_attempts\":%" PRIu64
                    ",\"cache_fills\":%" PRIu64 ",\"cache_host_admission_ns\":%" PRIu64
                    ",\"cache_host_denials\":%" PRIu64 ",\"cache_weight_budget_denials\":%" PRIu64
                    ",\"cache_backing_reserve_failures\":%" PRIu64 ",\"cache_backing_commit_failures\":%" PRIu64
                    ",\"cache_metadata_failures\":%" PRIu64
                    ",\"cache_bypassed_calls\":%" PRIu64 ",\"cache_bypassed_bytes\":%" PRIu64
                    ",\"cache_copy_ns\":%" PRIu64 ",\"cache_copied_bytes\":%" PRIu64,
                    profile.reader_service_ns.load(std::memory_order_relaxed),
                    profile.reader_completion_wait_ns.load(std::memory_order_relaxed),
                    profile.reader_serialization_wait_ns.load(std::memory_order_relaxed),
                    profile.cache_fill_attempts.load(std::memory_order_relaxed),
                    profile.cache_fills.load(std::memory_order_relaxed),
                    profile.cache_host_admission_ns.load(std::memory_order_relaxed),
                    profile.cache_host_denials.load(std::memory_order_relaxed),
                    profile.cache_weight_budget_denials.load(std::memory_order_relaxed),
                    profile.cache_backing_reserve_failures.load(std::memory_order_relaxed),
                    profile.cache_backing_commit_failures.load(std::memory_order_relaxed),
                    profile.cache_metadata_failures.load(std::memory_order_relaxed),
                    profile.cache_bypassed_calls.load(std::memory_order_relaxed),
                    profile.cache_bypassed_bytes.load(std::memory_order_relaxed),
                    profile.cache_copy_ns.load(std::memory_order_relaxed),
                    profile.cache_copied_bytes.load(std::memory_order_relaxed));
            }
            GGML_LOG_INFO("InferSSD SSD I/O {\"direct_read_calls\":%" PRIu64 ",\"direct_read_bytes\":%" PRIu64
                ",\"cache_hit_calls\":%" PRIu64 ",\"cache_hit_bytes\":%" PRIu64
                ",\"indexed_expert_read_calls\":%" PRIu64 ",\"indexed_expert_read_bytes\":%" PRIu64
                ",\"routed_weight_cache_calls\":0"
                ",\"peak_weight_bytes\":%zu,\"peak_staging_weight_bytes\":%zu,\"peak_cached_weight_bytes\":%zu"
                ",\"weight_budget_bytes\":%zu,\"staged_gpu_matmuls\":%" PRIu64 ",\"staged_gpu_weight_bytes\":%" PRIu64 "%s}\n", calls,
                state.read_bytes.load(std::memory_order_relaxed), hits, state.cache_hit_bytes.load(std::memory_order_relaxed),
                state.indexed_expert_read_calls.load(std::memory_order_relaxed),
                state.indexed_expert_read_bytes.load(std::memory_order_relaxed),
                state.peak_weights.load(std::memory_order_relaxed), state.peak_staging_weights.load(std::memory_order_relaxed),
                state.peak_cached_weights.load(std::memory_order_relaxed),
                state.budget, node->batch_matmuls, node->batch_weight_bytes, profile_json);
        }
    }
    delete node;
}

struct ggml_tensor * ggml_ssd_node_tensor(struct ggml_ssd_node * stage) {
    return &stage->node;
}

static bool prepare_channel_tile(ggml_ssd_node * stage, size_t bytes) {
    const size_t limit = ((stage->owner.state.budget & ~(arena_alignment - 1)) - arena_alignment) / 2;
    const size_t mask = arena_alignment - 1;
    stage->weights.limit_size((limit + mask) & ~mask);
    stage->expert.limit_size(io_block);
    return stage->weights.ensure((bytes + mask) & ~mask);
}

static bool pack_depthwise_channels(ggml_ssd_node * stage, const weight_file & file, const ggml_tensor * source,
        ggml_tensor * packed, int64_t first, int64_t count) {
    const size_t scalar = ggml_type_size(source->type);
    const size_t limit = ((stage->owner.state.budget & ~(arena_alignment - 1)) - arena_alignment) / 2;
    if (source->ne[2] != 1 || source->nb[3] != scalar || source->ne[0] <= 0 || source->ne[1] <= 0 ||
            size_t(count) > limit / scalar / source->ne[0] / source->ne[1]) {
        GGML_LOG_ERROR("InferSSD could not pack depthwise channels from %s\n", source->name);
        return false;
    }
    const size_t channel_bytes = count * scalar;
    if (!prepare_channel_tile(stage, channel_bytes * source->ne[0] * source->ne[1])) {
        return false;
    }
    auto * out = stage->weights.data;
    for (int64_t y = 0; y < source->ne[1]; y++) {
        for (int64_t x = 0; x < source->ne[0]; x++) {
            const size_t at = x*source->nb[0] + y*source->nb[1] + first*source->nb[3];
            if (!file.copy(out, file.file_offset(source, at, channel_bytes), channel_bytes, stage->expert)) {
                return false;
            }
            out += channel_bytes;
        }
    }
    *packed = *source;
    packed->ne[3] = count;
    packed->nb[0] = channel_bytes;
    packed->nb[1] = channel_bytes * source->ne[0];
    packed->nb[2] = scalar;
    packed->data = stage->weights.data;
    packed->buffer = nullptr;
    packed->view_src = nullptr;
    return true;
}

bool ggml_ssd_node_pack_channels(ggml_ssd_node * stage, const ggml_tensor * source,
        ggml_tensor * packed, int axis, int64_t first, int64_t count) {
    const auto buffer = source_buffer(source);
    if (!ggml_ssd_buffer_is_weight(buffer) || axis < 1 || axis > 3 ||
            first < 0 || count <= 0 || first > source->ne[axis] || count > source->ne[axis] - first) {
        return false;
    }
    const auto & file = *static_cast<weight_file *>(buffer->context);
    if (axis == 3) {
        return pack_depthwise_channels(stage, file, source, packed, first, count);
    }
    // Native transposed convolution supports channel strides but reads each
    // spatial row or plane contiguously.
    const size_t row = ggml_row_size(source->type, source->ne[0]);
    if (axis == 2 && source->nb[1] != row) {
        return false;
    }
    const size_t limit = ((stage->owner.state.budget & ~(arena_alignment - 1)) - arena_alignment) / 2;
    const size_t spatial_rows = axis == 1 ? 1 : source->ne[1];
    const int64_t groups = axis == 1 ? source->ne[2] : 1;
    if (!row || !spatial_rows || spatial_rows > limit / row || groups <= 0 || source->ne[3] <= 0) {
        return false;
    }
    const size_t channel = row * spatial_rows;
    if (size_t(groups) > limit / channel / source->ne[3] ||
            size_t(count) > limit / channel / groups / source->ne[3]) {
        GGML_LOG_ERROR("InferSSD transposed convolution tile for %s exceeds its staging budget\n", source->name);
        return false;
    }
    const size_t bytes = channel * count * groups * source->ne[3];
    if (!prepare_channel_tile(stage, bytes)) {
        return false;
    }

    auto * out = stage->weights.data;
    for (int64_t i3 = 0; i3 < source->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < groups; i2++) {
            const size_t begin = i3*source->nb[3] + i2*source->nb[2] + first*source->nb[axis];
            if (source->nb[axis] == channel) {
                const size_t size = channel * count;
                if (!file.copy(out, file.file_offset(source, begin, size), size, stage->expert)) {
                    return false;
                }
                out += size;
            } else {
                for (int64_t i = 0; i < count; i++) {
                    const size_t offset = begin + i*source->nb[axis];
                    if (!file.copy(out, file.file_offset(source, offset, channel), channel, stage->expert)) {
                        return false;
                    }
                    out += channel;
                }
            }
        }
    }

    *packed = *source;
    packed->ne[axis] = count;
    packed->nb[1] = row;
    packed->nb[2] = row * packed->ne[1];
    packed->nb[3] = packed->nb[2] * packed->ne[2];
    packed->data = stage->weights.data;
    packed->buffer = nullptr;
    packed->view_src = nullptr;
    return true;
}

namespace {

bool layout_operands(const ggml_tensor * original, std::array<operand, GGML_MAX_SRC> & operands,
        size_t & used, bool diagnose) {
    const auto * weights = weights_for(original);
    if (!weights) { return true; }
    const auto budget = weights->state.budget;
    for (size_t i = 0; i < operands.size(); ++i) {
        if (i == 0 && (original->op == GGML_OP_MUL_MAT_ID ||
                       original->op == GGML_OP_IM2COL || original->op == GGML_OP_IM2COL_3D)) {
            // The CPU MoE kernel reads only routed expert rows. IM2COL only
            // uses the kernel dimensions; the following matmul reads its bytes.
            continue;
        }
        if (i == 1 && original->op == GGML_OP_IM2COL_BACK) {
            continue;
        }
        const auto * src = original->src[i];
        const auto buffer = source_buffer(src);
        if (!ggml_ssd_buffer_is_weight(buffer)) {
            continue;
        }
        auto & item = operands[i];
        item.file = static_cast<weight_file *>(buffer->context);
        const auto bytes = ggml_nbytes(src);
        const auto offset = item.file->file_offset(src, 0, bytes);
        item.prefix = size_t(offset % item.file->alignment);
        item.offset = offset - item.prefix;
        if (bytes > budget || item.prefix > budget - bytes) {
            if (diagnose) {
                GGML_LOG_ERROR("InferSSD operand %s (%zu bytes) exceeds the weight budget (%zu bytes)\n", src->name, bytes, budget);
            }
            return false;
        }
        item.logical = bytes + item.prefix;
        const auto mask = arena_alignment - 1;
        if (item.logical > SIZE_MAX - mask) {
            return false;
        }
        const size_t rounded = (item.logical + mask) & ~mask;
        if (rounded > budget - used) {
            if (diagnose) {
                GGML_LOG_ERROR("InferSSD operands for %s exceed the weight budget (%zu bytes)\n", original->name, budget);
            }
            return false;
        }
        item.position = used;
        used += rounded;
    }
    return true;
}

} // namespace

bool ggml_ssd_node_staging_room(const ggml_tensor * original, size_t * workspace_room) {
    std::array<operand, GGML_MAX_SRC> operands{};
    size_t used = 0;
    if (!layout_operands(original, operands, used, false)) {
        return false;
    }
    if (workspace_room) {
        const auto * weights = weights_for(original);
        *workspace_room = weights ? (weights->state.budget - used) & ~(arena_alignment - 1) : 0;
    }
    return true;
}

bool ggml_ssd_node_fits(const ggml_tensor * original) {
    return ggml_ssd_node_staging_room(original, nullptr);
}

int ggml_ssd_expert_batch_limit(const ggml_tensor * operation) {
    const auto * tensor = operation->src[0];
    const size_t bytes = ggml_row_size(tensor->type, tensor->ne[0]) + size_t(tensor->ne[1] - 1) * tensor->nb[1];
    if (bytes > SIZE_MAX - 2 * arena_alignment) {
        return 1;
    }
    const size_t room = ggml_ssd_payload_budget(operation) / 2;
    return int(std::clamp(room / (bytes + 2 * arena_alignment), size_t(1), size_t(GGML_SSD_EXPERT_BATCH_SIZE)));
}

void ggml_ssd_experts_read(ggml_ssd_node * stage, const ggml_tensor * tensor,
        const int * experts, int count, int64_t first_row, int64_t rows) {
    GGML_ASSERT(count > 0 && count <= GGML_SSD_EXPERT_BATCH_SIZE);
    stage->expert_data.fill(nullptr);
    const auto * file = static_cast<weight_file *>(source_buffer(tensor)->context);
    const size_t bytes = size_t(rows - 1) * tensor->nb[1] + ggml_row_size(tensor->type, tensor->ne[0]);
    const auto * base = tensor;
    while (base->view_src) { base = base->view_src; }
    const auto & source = file->expert_source;
    if (!source.resolve && file->require_expert_source) {
        GGML_LOG_ERROR("InferSSD has no verified routed expert source for %s\n", base->name);
        stage->failed = true;
        return;
    }
    const auto base_offset = source.resolve ? file->file_offset(base, 0, ggml_nbytes(base)) : 0;
    std::array<ssd::io::expert_read, GGML_SSD_EXPERT_BATCH_SIZE> ranges{};
    std::array<size_t, GGML_SSD_EXPERT_BATCH_SIZE> positions{}, ends{};
    size_t total = 0;
    for (int i = 0; i < count; ++i) {
        const size_t begin = size_t(experts[i]) * tensor->nb[2] + size_t(first_row) * tensor->nb[1];
        const uint64_t offset = file->file_offset(tensor, begin, bytes);
        uint64_t resolved = offset, skip = 0;
        size_t block = bytes;
        int fd = file->fd;
        if (source.resolve) {
            // A GGML expert view can start partway through the indexed
            // matrix. Resolve the original expert, then bound the row tile.
            const uint64_t relative = offset >= base_offset ? offset - base_offset : UINT64_MAX;
            const uint64_t expert = relative / base->nb[2];
            skip = relative % base->nb[2];
            if (offset < base_offset || expert >= uint64_t(base->ne[2]) ||
                    !source.resolve(source.userdata, base->name, int(expert), base->nb[2], base->ne[2], &fd, &resolved, &block) ||
                    fd != file->expert_fd || block != base->nb[2] || resolved != offset - skip) {
                GGML_LOG_ERROR("InferSSD could not resolve the verified expert extent for %s\n", base->name);
                stage->failed = true;
                return;
            }
        }
        const size_t alignment = std::max(file->alignment, size_t(SSD_EXPERT_READ_UNIT));
        if (!ssd::io::expert_subrange(fd, resolved, block, skip, bytes, ranges[i], alignment)) {
            GGML_LOG_ERROR("InferSSD routed rows are outside the verified expert extent for %s\n", base->name);
            stage->failed = true;
            return;
        }
        positions[i] = total;
        total += GGML_PAD(ranges[i].range.nbytes, arena_alignment);
        ends[i] = total;
    }
    while (count > 0 && !stage->expert.ensure(ends[count - 1])) {
        --count;
    }
    if (count == 0) {
        GGML_LOG_ERROR("InferSSD could not stage rows %" PRId64 "+%" PRId64 " of expert %d in %s\n",
                first_row, rows, experts[0], tensor->name);
        stage->failed = true;
        return;
    }

    auto & owner = *file->weights;
    auto & state = owner.state;
    auto & ring = owner.expert_io;
    std::lock_guard<std::mutex> lock(owner.expert_io_mutex);
    try {
        if (!ring.initialized()) {
            const auto initialized = ring.init(ssd::io::expert_ring_depth, false);
            if (!initialized) { throw std::runtime_error(initialized.error); }
        }
        ring.read_batch(count, [&](size_t i) {
            return std::make_pair(ranges[i], stage->expert.data + positions[i]);
        }, [&](size_t i, int32_t completed) {
            if (!ranges[i].complete(completed)) {
                GGML_LOG_ERROR("InferSSD expert read at %" PRIu64 " was incomplete (%d bytes)\n",
                    ranges[i].range.offset, completed);
                stage->failed = true;
                return;
            }
            state.read_calls.fetch_add(1, std::memory_order_relaxed);
            state.read_bytes.fetch_add(uint64_t(completed), std::memory_order_relaxed);
            if (source.resolve) {
                state.indexed_expert_read_calls.fetch_add(1, std::memory_order_relaxed);
                state.indexed_expert_read_bytes.fetch_add(uint64_t(completed), std::memory_order_relaxed);
            }
        });
    } catch (const std::exception & error) {
        GGML_LOG_ERROR("InferSSD expert I/O: %s\n", error.what());
        stage->failed = true;
    }
    if (!stage->failed) {
        for (int i = 0; i < count; ++i) {
            stage->expert_data[i] = stage->expert.data + positions[i] + ranges[i].data_offset;
        }
    }
}

const void * ggml_ssd_expert_data(const ggml_ssd_node * stage, int index) {
    return stage->expert_data[index];
}

bool ggml_ssd_node_failed(ggml_ssd_node * stage) {
    return stage->failed;
}

ggml_ssd_node_status ggml_ssd_node_prepare(struct ggml_ssd_node * stage, struct ggml_tensor * original) {
    switch (original->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return GGML_SSD_NODE_UNCHANGED;
        default:
            break;
    }
    if (ggml_ssd_buffer_is_weight(source_buffer(original))) {
        GGML_LOG_ERROR("InferSSD graph would write to read-only GGUF tensor %s\n", original->name);
        return GGML_SSD_NODE_FAILED;
    }

    std::array<operand, GGML_MAX_SRC> operands{};
    size_t used = 0;
    stage->expert.release();
    const bool stream_moe = original->op == GGML_OP_MUL_MAT_ID && ggml_ssd_tensor_is_weight(original->src[0]);
    if (stream_moe) {
        // Do not retain the previous node's arena while a separate read arena
        // is active. This node may still have small staged scales.
        stage->weights.release();
    }
    if (!layout_operands(original, operands, used, true)) {
        return GGML_SSD_NODE_FAILED;
    }
    if (!used) {
        return GGML_SSD_NODE_UNCHANGED;
    }
    if (!stage) {
        return GGML_SSD_NODE_FAILED;
    }
    if (!stage->weights.ensure(used, false)) {
        GGML_LOG_DEBUG("InferSSD could not admit %zu bytes for %s under the weight budget (%zu bytes)\n",
                used, original->name, stage->owner.state.budget);
        return GGML_SSD_NODE_ADMISSION_DENIED;
    }

    stage->node = *original;
    for (size_t i = 0; i < operands.size(); ++i) {
        const auto & item = operands[i];
        if (!item.file) {
            continue;
        }
        char * dest = stage->weights.data + item.position;
        if (!item.file->read(dest, item.offset, item.logical, stage->weights.host)) {
            return GGML_SSD_NODE_FAILED;
        }
        auto & src = stage->sources[i];
        src = *original->src[i];
        src.data = dest + item.prefix;
        src.buffer = nullptr;
        src.view_src = nullptr;
        stage->node.src[i] = &src;
    }
    return GGML_SSD_NODE_READY;
}

ggml_ssd_matmul_result ggml_ssd_matmul_stream(ggml_backend_t backend, ggml_backend_t cpu,
        ggml_tensor * op, const ggml_ssd_matmul_backend * provider, size_t max_rows, void * host,
        uint64_t device_reserve) {
    const ggml_ssd_matmul_result refused{false, GGML_STATUS_SUCCESS};
    auto * owner = weights_for(op);
    if (!owner || !host || !max_rows || !provider || !provider->compute ||
            !op->src[0] || !op->src[1] || !op->src[1]->data || !op->data) {
        return refused;
    }
    using stage_ptr = std::unique_ptr<ggml_ssd_node, decltype(&ggml_ssd_node_free)>;
    stage_ptr stage(new (std::nothrow) ggml_ssd_node(*owner, static_cast<ssd::host::context_client *>(host)),
                    ggml_ssd_node_free);
    if (!stage) {
        return refused;
    }
    auto weight = *op->src[0];
    auto output = *op;
    output.src[0] = &weight;
    const size_t rows = op->ne[0];
    const size_t row_bytes = weight.nb[1];
    if (row_bytes == 0) {
        return refused;
    }
    max_rows = std::min(max_rows, ggml_ssd_payload_budget(op) / row_bytes);
    if (max_rows == 0) {
        return refused;
    }

    for (size_t first = 0; first < rows; ) {
        size_t count = std::min(max_rows, rows - first);
        weight.data = static_cast<char *>(op->src[0]->data) + first * row_bytes;
        output.data = static_cast<char *>(op->data) + first * op->nb[0];
        size_t workspace = 0;
        for (;;) {
            weight.ne[1] = output.ne[0] = count;
            const size_t needed = provider->workspace ? provider->workspace(&output) : 0;
            const size_t mask = arena_alignment - 1;
            size_t room = 0;
            if (needed <= SIZE_MAX - mask && ggml_ssd_node_staging_room(&output, &room)) {
                workspace = (needed + mask) & ~mask;
                if (workspace <= room) {
                    const auto bound = ggml_ssd_node_prepare(stage.get(), &output);
                    if (bound == GGML_SSD_NODE_FAILED) {
                        return {true, GGML_STATUS_FAILED};
                    }
                    if (bound == GGML_SSD_NODE_READY) {
                        break;
                    }
                }
            }
            if (count == 1) {
                return refused;
            }
            count /= 2;
            max_rows = count;
        }

        auto * ready = ggml_ssd_node_tensor(stage.get());
        const bool scratch_ready = workspace == 0 || stage->expert.ensure(workspace, false);
        const ggml_ssd_matmul_tile tile{stage->weights.data, stage->weights.size(),
            workspace && scratch_ready ? stage->expert.data : nullptr, host, device_reserve};
        if (!scratch_ready || !provider->compute(backend, ready, &tile)) {
            // A complete resident operand can be replayed without I/O. After
            // a partial accelerated multiply, replay the whole original op so
            // every output uses the same CPU arithmetic.
            if (first != 0 || count != rows) {
                return refused;
            }
            ggml_cgraph resident{};
            resident.size = resident.n_nodes = 1;
            resident.nodes = &ready;
            return {true, ggml_backend_graph_compute(cpu, &resident)};
        }
        first += count;
    }
    if (ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        ++stage->batch_matmuls;
        stage->batch_weight_bytes += rows * row_bytes;
    }
    return {true, GGML_STATUS_SUCCESS};
}
