// SPDX-License-Identifier: Apache-2.0
#include "runtime.h"
#include "../gpu/provider.h"
#include "../host/arbiter.h"
#include <optional>
#include "../platform/file.h"
#include <algorithm>

namespace ssd { namespace stream {

const ggml_backend_sched_ssd_hooks runtime::hooks_{
    3, sizeof(ggml_backend_sched_ssd_hooks),
    [](void * p, const ggml_tensor * t) { return static_cast<runtime *>(p)->stream_home(t); },
    [](void * p, ggml_backend_t b, const ggml_tensor * const * weights, ggml_tensor * const * copies,
            const ggml_backend_sched_ssd_stream_lifetime * lifetimes, int n) {
        return static_cast<runtime *>(p)->stream_place(b, weights, copies, lifetimes, n);
    },
    [](void * p, ggml_backend_t b, int item) { return static_cast<runtime *>(p)->stream_copy(b, item); },
    [](void * p, ggml_backend_t b, int item) { static_cast<runtime *>(p)->stream_release(b, item); },
    [](void * p, int phase) { auto & r = *static_cast<runtime *>(p);
        std::lock_guard<std::mutex> lock(r.mutex_); r.phase_ = phase >= 0 && phase <= 2 ? phase : 0; },
    [](void * p, ggml_backend_sched_ssd_copy_stats * out) { auto & r = *static_cast<runtime *>(p);
        std::lock_guard<std::mutex> lock(r.mutex_); *out = r.stats_; },
    [](void * p) { static_cast<runtime *>(p)->refresh_file_room(); }
};

runtime::~runtime() {
    // The shared Metal ring can have a CPU I/O producer as well as GPU consumers.
    release_ring();
}

void runtime::attach(ggml_backend_sched_t scheduler) {
    ggml_backend_sched_set_ssd_runtime(scheduler, &hooks_, this);
}

uint64_t runtime::ring_bytes() const {
    return ring_ ? ggml_backend_buffer_get_size(ring_) : 0;
}

void runtime::set_ring_weights(unsigned weights) noexcept {
    GGML_ASSERT(weights > 0 && weights <= default_ring_weights);
    if (weights != ring_weights_) {
        release_ring();
        ring_weights_ = weights;
        refresh_file_room();
    }
}

bool runtime::stream_files(const gpu::stream_file * files, size_t n) noexcept {
    if (!services_.gpu || !services_.gpu_transport) {
        for (size_t i = 0; i < n; ++i) { platform::close_fd(files[i].fd); }
        return false;
    }
    return services_.gpu->transport->stream_files(services_.gpu_transport, files, n);
}

void runtime::use_spilled_matrices(ggml_backend_dev_t device, const std::set<const ggml_tensor *> & matrices) noexcept {
    file_device_ = device;
    file_matrices_ = &matrices;
    refresh_file_room();
}

void runtime::refresh_file_room() noexcept {
    if (!file_device_) {
        return;
    }
    size_t available = 0, total = 0;
    ggml_backend_dev_memory(file_device_, &available, &total);
    // The device can reuse its existing ring, but new allocations also need the provider's workspace reserve.
    const uint64_t room = available + ring_bytes();
    file_room_ = room > services_.gpu_reserve_bytes ? room - services_.gpu_reserve_bytes : 0;
}

void runtime::release_ring() noexcept {
    if (!ring_) { return; }
    if (services_.gpu && services_.gpu_transport) {
        (void) services_.gpu->transport->stream_plan(services_.gpu_transport, nullptr, 0, 0, 0, false, nullptr);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    items_.clear();
    ggml_backend_buffer_free(ring_); // freeing device memory waits for the work that reads it
    ring_ = nullptr;
}

gpu::stream_totals runtime::copy_sources() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return copy_sources_;
}

bool runtime::stream_home(const ggml_tensor * tensor) const noexcept {
    if (!tensor || !services_.gpu || !services_.gpu_transport) {
        return false;
    }
    const auto usage = ggml_backend_buffer_get_usage(tensor->buffer);
    if (file_matrices_ && usage == GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT) {
        if (file_matrices_->count(tensor) == 0) {
            return false;
        }
        const auto buft = ggml_backend_dev_buffer_type(file_device_);
        const auto size = ggml_backend_buft_get_alloc_size(buft, tensor);
        const auto align = ggml_backend_buft_get_alignment(buft);
        const uint64_t aligned = (size + align - 1) / align * align;
        const uint64_t workspace = sizeof(uint16_t) * uint64_t(ggml_nelements(tensor));
        return workspace <= file_room_ && aligned <= (file_room_ - workspace) / ring_weights_;
    }
    return streaming_ && (usage != GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT || file_weights_);
}

// The copies in a ring of a few of the largest weights, each at the same place in every graph: a graph's copies follow
// each other, and one that would cross the ring's end starts the ring again. The transport copies each weight into
// its place, as far ahead of its use as the places the uses before it free allow.
bool runtime::stream_place(ggml_backend_t backend, const ggml_tensor * const * weights, ggml_tensor * const * copies,
        const ggml_backend_sched_ssd_stream_lifetime * lifetimes, int n) noexcept {
    const auto * gpu = services_.gpu;
    if (!gpu || !services_.gpu_transport || n <= 0 || gpu->device_ordinal(backend) != services_.gpu_device) {
        return false;
    }
    try {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        const uint64_t align = ggml_backend_buft_get_alignment(buft);
        std::vector<uint64_t> bytes(static_cast<size_t>(n));
        uint64_t largest = 0, total = 0;
        for (int k = 0; k < n; ++k) {
            const uint64_t size = ggml_backend_buft_get_alloc_size(buft, copies[k]);
            bytes[size_t(k)] = (size + align - 1) / align * align;
            largest = std::max(largest, bytes[size_t(k)]);
            total += bytes[size_t(k)];
        }
        const uint64_t ring = std::min(total, ring_bytes_for(largest, ring_weights_));
        // CUDA permits a write only after the overwritten prefix has finished,
        // and Metal fences overlapping live ranges. Reject a graph that would
        // need to schedule the old copy's last consumer after the new read.
        std::vector<uint64_t> starts(static_cast<size_t>(n));
        uint64_t at = 0;
        int overwritten = 0;
        int last_consumer = -1;
        for (int k = 0; k < n; ++k) {
            const uint64_t size = bytes[size_t(k)];
            if (size > ring - at % ring) { at += ring - at % ring; }
            starts[size_t(k)] = at;
            at += size;
            while (overwritten < k && at > ring && starts[size_t(overwritten)] < at - ring) {
                last_consumer = std::max(last_consumer, lifetimes[overwritten++].last_split);
            }
            if (last_consumer >= lifetimes[k].first_split) { return false; }
        }
        void * stream = gpu->stream(backend);
        if (!ring_ || ggml_backend_buffer_get_size(ring_) < ring) {
            // the work queued before may still read the ring and copy into it
            ggml_backend_synchronize(backend);
            if (!gpu->transport->stream_plan(services_.gpu_transport, nullptr, 0, 0, 0, false, stream)) { return false; }
            items_.clear();
            if (ring_) { ggml_backend_buffer_free(ring_); ring_ = nullptr; }
            std::optional<host::allocation_ticket> shared_room;
            if (services_.host && gpu->device_is_unified(services_.gpu_device)) {
                auto room = services_.host->take(ring, 0, host::requester::pass);
                if (!room) { return false; }
                shared_room.emplace(std::move(room.value));
            }
            ring_ = ggml_backend_buft_alloc_buffer(buft, size_t(ring));
            if (!ring_) { return false; }
            if (shared_room) {
                ggml_backend_buffer_clear(ring_, 0);
                shared_room->commit();
                (void) services_.host->note_known_memory_change();
            }
            // a place is shared by the weights copied there in turn: placing a copy must not write it (a weights
            // buffer zeroes a quantized tensor's pad when it is placed); the backend clears the pad of a quantized
            // matrix in compute memory where its products read it, as for any weight copied in for a split
            ggml_backend_buffer_set_usage(ring_, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        }
        if (reserve_only_ && !items_.empty()) {
            // A sizing graph cannot use or leave an earlier source plan live.
            if (!gpu->transport->stream_plan(services_.gpu_transport, nullptr, 0, 0, 0, false, stream)) { return false; }
            items_.clear();
        }
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(ring_));
        const auto pinned = reserve_only_ ? nullptr : ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        std::vector<gpu::stream_item> items(reserve_only_ ? 0 : static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            const uint64_t position = starts[size_t(k)];
            if (ggml_backend_tensor_alloc(ring_, copies[k], base + position % ring) != GGML_STATUS_SUCCESS) { return false; }
            if (!reserve_only_) {
                const auto * weight = weights[k];
                const auto * home = weight->view_src ? weight->view_src : weight;
                const auto * host = static_cast<const char *>(home->data) + weight->view_offs;
                const bool is_pinned = pinned && ggml_backend_buffer_get_type(home->buffer) == pinned;
                const bool require_file = ggml_backend_buffer_get_usage(home->buffer) == GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT;
                items[size_t(k)] = {weight->name, host, ggml_nbytes(weight),
                    base + position % ring, position, is_pinned, require_file};
            }
        }
        if (reserve_only_) { return true; }
        const uint64_t pass = (at + ring - 1) / ring * ring;
        if (!gpu->transport->stream_plan(services_.gpu_transport, items.data(), items.size(), ring, pass, repeat_graphs_, stream)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        items_ = std::move(items);
        return true;
    } catch (...) {
        return false;
    }
}

bool runtime::stream_copy(ggml_backend_t backend, int item) noexcept {
    const auto * gpu = services_.gpu;
    if (!gpu || !services_.gpu_transport || item < 0 || size_t(item) >= items_.size()) { return false; }
    bool ahead = false;
    gpu::stream_io io;
    const int64_t start = ggml_time_us();
    if (!gpu->transport->stream_use(services_.gpu_transport, size_t(item), gpu->stream(backend), &ahead, &io)) {
        return false;
    }
    const uint64_t elapsed = uint64_t(ggml_time_us() - start);
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.dense_tensors;
    const auto bytes = items_[size_t(item)].bytes;
    stats_.dense_bytes += bytes;
    stats_.dense_read_us += elapsed;
    stats_.dense_readahead += ahead ? 1 : 0;
    copy_sources_.copy_bytes[size_t(io.source)] += bytes;
    if (io.reads) {
        copy_sources_.direct.read_bytes += io.read_bytes;
        copy_sources_.direct.reads += io.reads;
        copy_sources_.direct.backend = io.backend;
    }
    return true;
}

void runtime::stream_release(ggml_backend_t backend, int item) noexcept {
    const auto * gpu = services_.gpu;
    if (!gpu || !services_.gpu_transport || item < 0) { return; }
    // A release that fails leaves the place unreleased: the copy that would overwrite it fails its graph.
    (void) gpu->transport->stream_release(services_.gpu_transport, size_t(item), gpu->stream(backend));
}
}}
