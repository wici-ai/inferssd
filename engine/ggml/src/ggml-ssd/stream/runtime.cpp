#include "runtime.h"
#include "../gpu/provider.h"
#include "../platform/file.h"
#include <algorithm>

namespace ssd { namespace stream {

const ggml_backend_sched_ssd_hooks runtime::hooks_{
    3, sizeof(ggml_backend_sched_ssd_hooks),
    [](void * p, const ggml_tensor * t) { return static_cast<runtime *>(p)->stream_home(t); },
    [](void * p, ggml_backend_t b, const ggml_tensor * const * weights, ggml_tensor * const * copies,
            const int * first_split, const int * last_split, int n, bool * selected) {
        return static_cast<runtime *>(p)->stream_place(b, weights, copies, first_split, last_split, n, selected);
    },
    [](void * p, ggml_backend_t b, int item) { return static_cast<runtime *>(p)->stream_copy(b, item); },
    [](void * p, ggml_backend_t b, int item) { static_cast<runtime *>(p)->stream_release(b, item); },
    [](void * p, int phase) { auto & r = *static_cast<runtime *>(p);
        std::lock_guard<std::mutex> lock(r.mutex_); r.phase_ = phase >= 0 && phase <= 2 ? phase : 0; },
    [](void * p, ggml_backend_sched_ssd_copy_stats * out) { auto & r = *static_cast<runtime *>(p);
        std::lock_guard<std::mutex> lock(r.mutex_); *out = r.stats_; },
    [](void *) {} // The placed copies stay valid across graph replacement; counters survive it.
};

runtime::~runtime() {
    release_ring();
}

void runtime::attach(ggml_backend_sched_t scheduler) {
    ggml_backend_sched_set_ssd_runtime(scheduler, &hooks_, this);
}

uint64_t runtime::ring_bytes() const {
    return ring_ ? ggml_backend_buffer_get_size(ring_) : 0;
}

bool runtime::stream_files(const gpu::stream_file * files, size_t n) noexcept {
    if (!services_.gpu || !services_.gpu_transport) {
        for (size_t i = 0; i < n; ++i) { platform::close_fd(files[i].fd); }
        return false;
    }
    return services_.gpu->transport->stream_files(services_.gpu_transport, files, n);
}

void runtime::release_ring() noexcept {
    if (!ring_) { return; }
    if (services_.gpu && services_.gpu_transport) {
        (void) services_.gpu->transport->stream_plan(services_.gpu_transport, nullptr, 0, 0, 0, nullptr);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    items_.clear();
    ggml_backend_buffer_free(ring_); // freeing device memory waits for the work that reads it
    ring_ = nullptr;
}

bool runtime::stream_home(const ggml_tensor * tensor) const noexcept {
    return streaming_ && tensor && services_.gpu && services_.gpu_transport;
}

// The copies in a ring of a few of the largest weights, each at the same place in every graph: a graph's copies follow
// each other, and one that would cross the ring's end starts the ring again. The transport copies each weight into
// its place, as far ahead of its use as the places the uses before it free allow.
bool runtime::stream_place(ggml_backend_t backend, const ggml_tensor * const * weights, ggml_tensor * const * copies,
        const int * first_split, const int * last_split, int n, bool * selected) noexcept {
    if (selected && n > 0) {
        std::fill(selected, selected + n, false);
    }
    const auto * gpu = services_.gpu;
    if (!gpu || !services_.gpu_transport || n <= 0 || gpu->device_ordinal(backend) != services_.gpu_device) {
        return false;
    }
    try {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        const uint64_t align = std::max<uint64_t>(1, ggml_backend_buft_get_alignment(buft));
        std::vector<uint64_t> all_bytes(static_cast<size_t>(n));
        std::vector<int> active(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            const uint64_t size = ggml_backend_buft_get_alloc_size(buft, copies[k]);
            all_bytes[size_t(k)] = (size + align - 1) / align * align;
            active[size_t(k)] = k;
        }

        // Compute the authoritative ring layout once and exclude only items whose lifetime
        // actually conflicts with a ring wraparound overwrite. Short reuse that fits without
        // wrapping (e.g. A, B, A) stays streamed so Direct I/O and zero-copy paths remain active.
        uint64_t ring = 0;
        uint64_t at_end = 0;
        std::vector<uint64_t> starts;
        while (!active.empty()) {
            uint64_t largest = 0, total = 0;
            for (int idx : active) {
                largest = std::max(largest, all_bytes[size_t(idx)]);
                total += all_bytes[size_t(idx)];
            }
            ring = std::min(total, ring_weights * largest);
            starts.resize(active.size());
            uint64_t at = 0;
            int drop_pos = -1;
            for (size_t pos = 0; pos < active.size(); ++pos) {
                const int idx = active[pos];
                const uint64_t size = all_bytes[size_t(idx)];
                if (ring > 0 && at % ring + size > ring) {
                    at = (at / ring + 1) * ring;
                }
                starts[pos] = at;
                const uint64_t end = at + size;
                if (first_split && last_split && end > ring) {
                    // Matches transport-core's overwritten() and monotonic released frontier:
                    // position `pos` overwrites through the last `before < pos` with starts[before] < end - ring,
                    // so every earlier position r <= before must finish before first_split[idx].
                    const uint64_t limit = end - ring;
                    int64_t before = -1;
                    for (int64_t r = int64_t(pos) - 1; r >= 0; --r) {
                        if (starts[size_t(r)] < limit) {
                            before = r;
                            break;
                        }
                    }
                    if (before >= 0) {
                        int worst_r = -1;
                        int worst_last = -1;
                        for (int64_t r = 0; r <= before; ++r) {
                            const int r_idx = active[size_t(r)];
                            if (last_split[r_idx] >= first_split[idx] && last_split[r_idx] > worst_last) {
                                worst_last = last_split[r_idx];
                                worst_r = int(r);
                            }
                        }
                        if (worst_r >= 0) {
                            const int r_idx = active[size_t(worst_r)];
                            drop_pos = (first_split[r_idx] == first_split[idx] && last_split[r_idx] == first_split[idx])
                                ? int(pos)
                                : worst_r;
                            break;
                        }
                    }
                }
                at = end;
            }
            if (drop_pos < 0) {
                at_end = at;
                break;
            }
            active.erase(active.begin() + drop_pos);
        }
        if (active.empty() || ring == 0) {
            return false;
        }

        void * stream = gpu->stream(backend);
        if (!ring_ || ggml_backend_buffer_get_size(ring_) < ring) {
            // the work queued before may still read the ring and copy into it
            ggml_backend_synchronize(backend);
            if (!gpu->transport->stream_plan(services_.gpu_transport, nullptr, 0, 0, 0, stream)) { return false; }
            items_.clear();
            if (ring_) { ggml_backend_buffer_free(ring_); ring_ = nullptr; }
            ring_ = gpu->transport->stream_alloc_ring
                ? static_cast<ggml_backend_buffer_t>(gpu->transport->stream_alloc_ring(stream, size_t(ring)))
                : ggml_backend_buft_alloc_buffer(buft, size_t(ring));
            if (!ring_) { return false; }
            // a place is shared by the weights copied there in turn: placing a copy must not write it (a weights
            // buffer zeroes a quantized tensor's pad when it is placed); the backend clears the pad of a quantized
            // matrix in compute memory where its products read it, as for any weight copied in for a split
            ggml_backend_buffer_set_usage(ring_, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        }
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(ring_));
        std::vector<gpu::stream_item> items(active.size());
        size_t placed_count = 0;
        auto rollback_placed = [&]() noexcept {
            for (size_t p = 0; p < placed_count; ++p) {
                copies[active[p]]->buffer = nullptr;
                copies[active[p]]->data = nullptr;
            }
        };
        for (size_t pos = 0; pos < active.size(); ++pos) {
            const int idx = active[pos];
            const uint64_t at = starts[pos];
            if (ggml_backend_tensor_alloc(ring_, copies[idx], base + at % ring) != GGML_STATUS_SUCCESS) {
                rollback_placed();
                return false;
            }
            ++placed_count;
            items[pos] = {
                weights[idx]->name, weights[idx]->data, ggml_nbytes(weights[idx]), base + at % ring, at,
                ring_, at % ring, size_t(all_bytes[size_t(idx)])};
        }
        const uint64_t pass = (at_end + ring - 1) / ring * ring;
        if (!gpu->transport->stream_plan(services_.gpu_transport, items.data(), items.size(), ring, pass, stream)) {
            rollback_placed();
            return false;
        }
        if (selected) {
            for (int idx : active) {
                selected[idx] = true;
            }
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
    const int64_t start = ggml_time_us();
    if (!gpu->transport->stream_use(services_.gpu_transport, size_t(item), gpu->stream(backend), &ahead)) {
        return false;
    }
    const uint64_t elapsed = uint64_t(ggml_time_us() - start);
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.dense_tensors;
    stats_.dense_bytes += items_[size_t(item)].bytes;
    stats_.dense_read_us += elapsed;
    stats_.dense_readahead += ahead ? 1 : 0;
    return true;
}

void runtime::stream_release(ggml_backend_t backend, int item) noexcept {
    const auto * gpu = services_.gpu;
    if (!gpu || !services_.gpu_transport || item < 0) { return; }
    // A release that fails leaves the place unreleased: the copy that would overwrite it fails its graph.
    (void) gpu->transport->stream_release(services_.gpu_transport, size_t(item), gpu->stream(backend));
}
}}
