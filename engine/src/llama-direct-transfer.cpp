#include "llama-direct-transfer.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {

constexpr size_t kMaxDirectThreads = 4;

struct aligned_scratch {
    void * ptr = nullptr;
    size_t cap = 0;

    aligned_scratch() = default;
    aligned_scratch(size_t align, size_t bytes) {
        if (align <= 1 || bytes == 0) {
            return;
        }
        const size_t alloc_align   = std::max(align, sizeof(void *));
        const size_t aligned_bytes = (bytes + alloc_align - 1) & ~(alloc_align - 1);
#if defined(_WIN32)
        ptr = _aligned_malloc(aligned_bytes, alloc_align);
        if (!ptr) {
            throw std::runtime_error("failed to allocate aligned direct I/O scratch buffer");
        }
#else
        const int rc = posix_memalign(&ptr, alloc_align, aligned_bytes);
        if (rc != 0) {
            throw std::runtime_error(format("posix_memalign failed with error %d", rc));
        }
#endif
        cap = aligned_bytes;
    }

    aligned_scratch(const aligned_scratch &) = delete;
    aligned_scratch & operator=(const aligned_scratch &) = delete;

    ~aligned_scratch() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    }
};

bool has_progress_callback(const llama_direct_progress * progress) {
    return progress && progress->callback != nullptr;
}

bool report_progress(const llama_direct_progress * progress, size_t delta) {
    if (!progress) {
        return true;
    }
    if (progress->size_done) {
        *progress->size_done += delta;
    }
    if (progress->callback) {
        const size_t done = progress->size_done ? *progress->size_done : 0;
        const float frac = progress->size_data > 0
            ? static_cast<float>(done) / static_cast<float>(progress->size_data)
            : 1.0f;
        return progress->callback(frac, progress->user_data);
    }
    return true;
}

bool valid_alignment(size_t align) {
    return align >= 1 && (align & (align - 1)) == 0;
}

} // namespace

bool llama_direct_upload_ring::init(
        ggml_backend_dev_t target_dev,
        size_t want_slots,
        size_t min_slots,
        size_t slot_bytes,
        ggml_backend_t borrowed_backend,
        const char * log_tag) {
    reset();
    const char * tag = log_tag ? log_tag : __func__;
    if (!target_dev || want_slots == 0 || min_slots == 0 || min_slots > want_slots || slot_bytes == 0) {
        return false;
    }

    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(target_dev, &props);
    if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
        LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n",
            tag, ggml_backend_dev_name(target_dev));
        return false;
    }

    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(target_dev);
    if (!host_buft) {
        LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n",
            tag, ggml_backend_dev_name(target_dev));
        return false;
    }

    host_buffers.reserve(want_slots);
    host_ptrs.reserve(want_slots);
    events.reserve(want_slots);
    event_recorded.reserve(want_slots);

    for (size_t idx = 0; idx < want_slots; ++idx) {
        ggml_backend_buffer_t hbuf = ggml_backend_buft_alloc_buffer(host_buft, slot_bytes);
        if (!hbuf) {
            LLAMA_LOG_DEBUG("%s: failed to allocate host buffer %zu/%zu for async uploads on %s\n",
                tag, idx + 1, want_slots, ggml_backend_dev_name(target_dev));
            break;
        }
        ggml_backend_event_t ev = ggml_backend_event_new(target_dev);
        if (!ev) {
            LLAMA_LOG_DEBUG("%s: failed to create event %zu/%zu for async uploads on %s\n",
                tag, idx + 1, want_slots, ggml_backend_dev_name(target_dev));
            ggml_backend_buffer_free(hbuf);
            break;
        }
        host_buffers.push_back(hbuf);
        host_ptrs.push_back(ggml_backend_buffer_get_base(hbuf));
        events.push_back(ev);
        event_recorded.push_back(false);
    }

    if (host_buffers.size() < min_slots) {
        reset();
        return false;
    }

    if (borrowed_backend && ggml_backend_get_device(borrowed_backend) == target_dev) {
        backend = borrowed_backend;
        owned_backend = false;
    } else {
        backend = ggml_backend_dev_init(target_dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n",
                tag, ggml_backend_dev_name(target_dev));
            reset();
            return false;
        }
        owned_backend = true;
    }

    dev = target_dev;
    slot_alloc_bytes = slot_bytes;
    return true;
}

void llama_direct_upload_ring::record_slot(size_t idx) {
    ggml_backend_event_record(events[idx], backend);
    event_recorded[idx] = true;
}

void llama_direct_upload_ring::sync_slot(size_t idx) {
    if (event_recorded[idx]) {
        ggml_backend_event_synchronize(events[idx]);
        event_recorded[idx] = false;
    }
}

void llama_direct_upload_ring::reset() {
    for (size_t i = 0; i < events.size(); ++i) {
        if (i < event_recorded.size() && event_recorded[i]) {
            ggml_backend_event_synchronize(events[i]);
            event_recorded[i] = false;
        }
        ggml_backend_event_free(events[i]);
    }
    events.clear();
    event_recorded.clear();
    for (auto * b : host_buffers) {
        ggml_backend_buffer_free(b);
    }
    host_buffers.clear();
    host_ptrs.clear();
    if (owned_backend && backend) {
        ggml_backend_free(backend);
    }
    backend = nullptr;
    owned_backend = false;
    dev = nullptr;
    slot_alloc_bytes = 0;
}

bool llama_direct_read_to_host(
        const std::vector<std::unique_ptr<llama_file>> & files,
        const std::vector<llama_direct_host_span> & raw_spans,
        size_t max_alignment,
        const char * log_tag,
        const llama_direct_progress * progress) {
    if (raw_spans.empty()) {
        return true;
    }
    const char * tag = log_tag ? log_tag : __func__;
    if (!valid_alignment(max_alignment)) {
        throw std::runtime_error("invalid direct I/O alignment");
    }
    if (!report_progress(progress, 0)) {
        return false;
    }

    const size_t chunk_cap = max_alignment == 1
        ? LLAMA_DIRECT_READ_CHUNK_UNALIGNED
        : LLAMA_DIRECT_READ_CHUNK_ALIGNED;

    std::vector<llama_direct_host_span> spans;
    spans.reserve(raw_spans.size());
    size_t total_bytes = 0;
    for (const auto & s : raw_spans) {
        if (s.len == 0) {
            continue;
        }
        const auto & file = files.at(s.file_idx);
        if (!file || !valid_alignment(file->read_alignment())) {
            throw std::runtime_error("invalid direct I/O file handle");
        }
        if (s.file_offs > file->size() || s.len > file->size() - s.file_offs) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        total_bytes += s.len;
        for (size_t off = 0; off < s.len; off += chunk_cap) {
            const size_t chunk = std::min(s.len - off, chunk_cap);
            spans.push_back({
                s.file_idx,
                s.file_offs + off,
                static_cast<uint8_t *>(s.dst) + off,
                chunk,
            });
        }
    }
    if (spans.empty()) {
        return true;
    }

    std::sort(spans.begin(), spans.end(), [](const llama_direct_host_span & a, const llama_direct_host_span & b) {
        if (a.file_idx != b.file_idx) {
            return a.file_idx < b.file_idx;
        }
        return a.file_offs < b.file_offs;
    });

    const auto t_start = std::chrono::steady_clock::now();
    const size_t hw_threads = std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));

    if (max_alignment == 1) {
        // Unaligned direct I/O (e.g., macOS F_NOCACHE): zero-copy concurrent pread straight into dst.
        const size_t n_workers = std::min({ kMaxDirectThreads, hw_threads, spans.size() });

        if (n_workers <= 1) {
            for (const auto & span : spans) {
                files.at(span.file_idx)->read_raw_at(span.dst, span.file_offs, span.len);
                if (!report_progress(progress, span.len)) {
                    return false;
                }
            }
        } else {
            std::atomic<size_t> next_span{ 0 };
            std::atomic<bool> stop{ false };
            std::mutex state_mutex;
            std::condition_variable state_cv;
            size_t bytes_completed = 0;
            size_t workers_active = 0;
            std::exception_ptr first_err;
            std::vector<std::thread> workers;
            workers.reserve(n_workers);

            struct worker_guard {
                std::atomic<bool> & stop_flag;
                std::vector<std::thread> & threads;
                ~worker_guard() {
                    stop_flag.store(true, std::memory_order_relaxed);
                    for (auto & t : threads) {
                        if (t.joinable()) {
                            t.join();
                        }
                    }
                }
            } guard{ stop, workers };

            auto run_worker = [&](bool notify_progress) {
                while (!stop.load(std::memory_order_relaxed)) {
                    const size_t idx = next_span.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= spans.size()) {
                        break;
                    }
                    const auto & span = spans[idx];
                    try {
                        files.at(span.file_idx)->read_raw_at(span.dst, span.file_offs, span.len);
                    } catch (...) {
                        {
                            std::lock_guard<std::mutex> lock(state_mutex);
                            if (!first_err) {
                                first_err = std::current_exception();
                            }
                            stop.store(true, std::memory_order_relaxed);
                        }
                        if (notify_progress) {
                            state_cv.notify_one();
                        }
                        break;
                    }
                    if (notify_progress) {
                        {
                            std::lock_guard<std::mutex> lock(state_mutex);
                            bytes_completed += span.len;
                        }
                        state_cv.notify_one();
                    }
                }
                if (notify_progress) {
                    {
                        std::lock_guard<std::mutex> lock(state_mutex);
                        --workers_active;
                    }
                    state_cv.notify_one();
                }
            };

            bool cancelled = false;
            if (has_progress_callback(progress)) {
                workers_active = n_workers;
                for (size_t i = 0; i < n_workers; ++i) {
                    workers.emplace_back(run_worker, true);
                }

                size_t reported_bytes = 0;
                while (true) {
                    size_t done_now = 0;
                    bool all_done = false;
                    bool has_err = false;
                    {
                        std::unique_lock<std::mutex> lock(state_mutex);
                        state_cv.wait(lock, [&] {
                            return bytes_completed > reported_bytes || workers_active == 0 || first_err != nullptr;
                        });
                        done_now = bytes_completed;
                        all_done = (workers_active == 0);
                        has_err  = (first_err != nullptr);
                    }
                    if (has_err) {
                        break;
                    }
                    if (done_now > reported_bytes) {
                        const size_t delta = done_now - reported_bytes;
                        reported_bytes = done_now;
                        if (!report_progress(progress, delta)) {
                            cancelled = true;
                            stop.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                    if (all_done) {
                        break;
                    }
                }
            } else {
                for (size_t i = 1; i < n_workers; ++i) {
                    workers.emplace_back(run_worker, false);
                }
                run_worker(false);
            }

            for (auto & t : workers) {
                if (t.joinable()) {
                    t.join();
                }
            }

            if (first_err) {
                std::rethrow_exception(first_err);
            }
            if (cancelled) {
                return false;
            }
            if (!has_progress_callback(progress) && progress && progress->size_done) {
                *progress->size_done += total_bytes;
            }
        }

        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        const double gb_per_s = elapsed_ms > 0.0 ? (total_bytes / 1e9) / (elapsed_ms / 1e3) : 0.0;
        LLAMA_LOG_INFO("%s: direct zero-copy read %.2f MiB in %.1f ms (%.2f GB/s, %zu threads)\n",
            tag, total_bytes / 1024.0 / 1024.0, elapsed_ms, gb_per_s, n_workers);
        return true;
    }

    // Aligned direct I/O into host-accessible memory (e.g., Linux O_DIRECT or Windows
    // FILE_FLAG_NO_BUFFERING): coalesce nearby spans into <= 8 MiB aligned batches per worker.
    struct read_batch {
        size_t file_idx;
        size_t aligned_start;
        size_t valid_end;
        size_t span_begin;
        size_t span_end;
        size_t tensor_bytes;
    };

    const size_t batch_scratch_cap = llama_direct_upload_slot_usable_bytes(
        LLAMA_DIRECT_READ_CHUNK_ALIGNED, max_alignment);
    std::vector<read_batch> batches;
    for (size_t i = 0; i < spans.size(); ) {
        const size_t f_idx   = spans[i].file_idx;
        const auto & file    = files.at(f_idx);
        const size_t f_align = file->read_alignment();
        const size_t mask    = f_align - 1;
        const size_t f_size  = file->size();

        const size_t batch_start = spans[i].file_offs & ~mask;
        size_t raw_end = spans[i].file_offs + spans[i].len;
        size_t aligned_end = (raw_end + mask) & ~mask;
        size_t tensor_bytes = spans[i].len;
        size_t j = i + 1;
        while (j < spans.size() && spans[j].file_idx == f_idx) {
            const auto & next = spans[j];
            if (next.file_offs > raw_end && next.file_offs - raw_end > LLAMA_DIRECT_COALESCE_MAX_GAP) {
                break;
            }
            const size_t cand_raw_end = std::max(raw_end, next.file_offs + next.len);
            const size_t cand_aligned_end = (cand_raw_end + mask) & ~mask;
            if (cand_aligned_end - batch_start > batch_scratch_cap) {
                break;
            }
            raw_end = cand_raw_end;
            aligned_end = cand_aligned_end;
            tensor_bytes += next.len;
            ++j;
        }
        batches.push_back({
            f_idx,
            batch_start,
            std::min(aligned_end, f_size),
            i,
            j,
            tensor_bytes,
        });
        i = j;
    }

    const size_t n_workers = std::min({ kMaxDirectThreads, hw_threads, batches.size() });

    auto exec_batch = [&](const read_batch & batch, aligned_scratch & scratch) {
        const auto & file = files.at(batch.file_idx);
        const size_t read_len = batch.valid_end - batch.aligned_start;
        file->read_raw_at(scratch.ptr, batch.aligned_start, read_len);
        const auto * base = static_cast<const uint8_t *>(scratch.ptr);
        for (size_t s = batch.span_begin; s < batch.span_end; ++s) {
            const auto & span = spans[s];
            std::memcpy(span.dst, base + (span.file_offs - batch.aligned_start), span.len);
        }
    };

    if (n_workers <= 1) {
        aligned_scratch scratch(max_alignment, batch_scratch_cap);
        for (const auto & batch : batches) {
            exec_batch(batch, scratch);
            if (!report_progress(progress, batch.tensor_bytes)) {
                return false;
            }
        }
    } else {
        std::atomic<size_t> next_batch{ 0 };
        std::atomic<bool> stop{ false };
        std::mutex state_mutex;
        std::condition_variable state_cv;
        size_t bytes_completed = 0;
        size_t workers_active = 0;
        std::exception_ptr first_err;
        std::vector<std::thread> workers;
        workers.reserve(n_workers);

        struct worker_guard {
            std::atomic<bool> & stop_flag;
            std::vector<std::thread> & threads;
            ~worker_guard() {
                stop_flag.store(true, std::memory_order_relaxed);
                for (auto & t : threads) {
                    if (t.joinable()) {
                        t.join();
                    }
                }
            }
        } guard{ stop, workers };

        auto run_worker = [&](bool notify_progress) {
            try {
                aligned_scratch scratch(max_alignment, batch_scratch_cap);
                while (!stop.load(std::memory_order_relaxed)) {
                    const size_t idx = next_batch.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= batches.size()) {
                        break;
                    }
                    const auto & batch = batches[idx];
                    exec_batch(batch, scratch);
                    if (notify_progress) {
                        {
                            std::lock_guard<std::mutex> lock(state_mutex);
                            bytes_completed += batch.tensor_bytes;
                        }
                        state_cv.notify_one();
                    }
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(state_mutex);
                    if (!first_err) {
                        first_err = std::current_exception();
                    }
                    stop.store(true, std::memory_order_relaxed);
                }
                if (notify_progress) {
                    state_cv.notify_one();
                }
            }
            if (notify_progress) {
                {
                    std::lock_guard<std::mutex> lock(state_mutex);
                    --workers_active;
                }
                state_cv.notify_one();
            }
        };

        bool cancelled = false;
        if (has_progress_callback(progress)) {
            workers_active = n_workers;
            for (size_t i = 0; i < n_workers; ++i) {
                workers.emplace_back(run_worker, true);
            }

            size_t reported_bytes = 0;
            while (true) {
                size_t done_now = 0;
                bool all_done = false;
                bool has_err = false;
                {
                    std::unique_lock<std::mutex> lock(state_mutex);
                    state_cv.wait(lock, [&] {
                        return bytes_completed > reported_bytes || workers_active == 0 || first_err != nullptr;
                    });
                    done_now = bytes_completed;
                    all_done = (workers_active == 0);
                    has_err  = (first_err != nullptr);
                }
                if (has_err) {
                    break;
                }
                if (done_now > reported_bytes) {
                    const size_t delta = done_now - reported_bytes;
                    reported_bytes = done_now;
                    if (!report_progress(progress, delta)) {
                        cancelled = true;
                        stop.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
                if (all_done) {
                    break;
                }
            }
        } else {
            for (size_t i = 1; i < n_workers; ++i) {
                workers.emplace_back(run_worker, false);
            }
            run_worker(false);
        }

        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }

        if (first_err) {
            std::rethrow_exception(first_err);
        }
        if (cancelled) {
            return false;
        }
        if (!has_progress_callback(progress) && progress && progress->size_done) {
            *progress->size_done += total_bytes;
        }
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    const double gb_per_s = elapsed_ms > 0.0 ? (total_bytes / 1e9) / (elapsed_ms / 1e3) : 0.0;
    LLAMA_LOG_INFO("%s: parallel direct read %.2f MiB in %.1f ms (%.2f GB/s, %zu threads, %zu batches)\n",
        tag, total_bytes / 1024.0 / 1024.0, elapsed_ms, gb_per_s, n_workers, batches.size());
    return true;
}

bool llama_direct_upload_to_device(
        llama_direct_upload_ring & ring,
        const std::vector<std::unique_ptr<llama_file>> & files,
        const std::vector<llama_direct_device_span> & raw_spans,
        size_t max_alignment,
        size_t slot_usable_bytes,
        const char * log_tag,
        const llama_direct_progress * progress) {
    if (raw_spans.empty()) {
        return true;
    }
    const char * tag = log_tag ? log_tag : __func__;
    if (!ring.ready() || ring.slot_count() < 2 || !valid_alignment(max_alignment) ||
            slot_usable_bytes + max_alignment > ring.slot_alloc_bytes) {
        throw std::runtime_error("invalid direct upload ring state");
    }
    if (!report_progress(progress, 0)) {
        return false;
    }

    const size_t min_usable = llama_direct_upload_slot_usable_bytes(1, max_alignment);
    if (slot_usable_bytes < min_usable) {
        throw std::runtime_error("direct upload slot is smaller than alignment overhead");
    }
    const size_t max_chunk_bytes = std::min<size_t>(
        LLAMA_DIRECT_UPLOAD_CHUNK_BYTES,
        slot_usable_bytes - 2 * max_alignment);

    std::vector<llama_direct_device_span> spans;
    spans.reserve(raw_spans.size());
    size_t total_bytes = 0;
    for (const auto & s : raw_spans) {
        if (s.len == 0) {
            continue;
        }
        const auto & file = files.at(s.file_idx);
        if (!file || !valid_alignment(file->read_alignment())) {
            throw std::runtime_error("invalid direct I/O file handle");
        }
        if (s.file_offs > file->size() || s.len > file->size() - s.file_offs) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        total_bytes += s.len;
        for (size_t off = 0; off < s.len; off += max_chunk_bytes) {
            const size_t chunk = std::min(s.len - off, max_chunk_bytes);
            spans.push_back({
                s.file_idx,
                s.file_offs + off,
                s.tensor,
                s.tensor_offs + off,
                chunk,
            });
        }
    }
    if (spans.empty()) {
        return true;
    }

    std::sort(spans.begin(), spans.end(), [](const llama_direct_device_span & a, const llama_direct_device_span & b) {
        if (a.file_idx != b.file_idx) {
            return a.file_idx < b.file_idx;
        }
        if (a.file_offs != b.file_offs) {
            return a.file_offs < b.file_offs;
        }
        return a.tensor_offs < b.tensor_offs;
    });

    struct upload_batch {
        size_t file_idx;
        size_t aligned_start;
        size_t valid_end;
        size_t span_begin;
        size_t span_end;
        size_t tensor_bytes;
    };

    std::vector<upload_batch> batches;
    for (size_t i = 0; i < spans.size(); ) {
        const size_t f_idx   = spans[i].file_idx;
        const auto & file    = files.at(f_idx);
        const size_t f_align = file->read_alignment();
        const size_t mask    = f_align - 1;
        const size_t f_size  = file->size();

        const size_t batch_start = spans[i].file_offs & ~mask;
        size_t raw_end = spans[i].file_offs + spans[i].len;
        size_t aligned_end = (raw_end + mask) & ~mask;
        size_t tensor_bytes = spans[i].len;
        size_t j = i + 1;
        while (j < spans.size() && spans[j].file_idx == f_idx) {
            const auto & next = spans[j];
            if (next.file_offs > raw_end && next.file_offs - raw_end > LLAMA_DIRECT_COALESCE_MAX_GAP) {
                break;
            }
            const size_t cand_raw_end = std::max(raw_end, next.file_offs + next.len);
            const size_t cand_aligned_end = (cand_raw_end + mask) & ~mask;
            if (cand_aligned_end - batch_start > slot_usable_bytes) {
                break;
            }
            raw_end = cand_raw_end;
            aligned_end = cand_aligned_end;
            tensor_bytes += next.len;
            ++j;
        }
        batches.push_back({
            f_idx,
            batch_start,
            std::min(aligned_end, f_size),
            i,
            j,
            tensor_bytes,
        });
        i = j;
    }

    // Drain any prior recorded work on ring slots before handing them to reader workers.
    for (size_t s = 0; s < ring.slot_count(); ++s) {
        ring.sync_slot(s);
    }

    const auto t_start = std::chrono::steady_clock::now();
    const size_t hw_threads = std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));
    const size_t n_slots = ring.slot_count();
    const size_t n_workers = std::min({ kMaxDirectThreads, hw_threads, batches.size(), n_slots });
    const size_t max_inflight = n_slots > n_workers ? (n_slots - n_workers) : std::max<size_t>(1, n_slots - 1);

    struct filled_slot {
        size_t slot_idx;
        size_t batch_idx;
    };

    std::mutex pipe_mutex;
    std::condition_variable free_cv;
    std::condition_variable ready_cv;
    std::deque<size_t> free_slots;
    for (size_t s = 0; s < n_slots; ++s) {
        free_slots.push_back(s);
    }
    std::deque<filled_slot> ready_slots;
    size_t next_batch = 0;
    size_t active_workers = n_workers;
    bool stop = false;
    std::exception_ptr first_err;
    std::vector<std::thread> workers;
    workers.reserve(n_workers);

    struct inflight_sync_guard {
        llama_direct_upload_ring & ring;
        std::deque<size_t> & inflight;
        ~inflight_sync_guard() {
            for (size_t slot_idx : inflight) {
                ring.sync_slot(slot_idx);
            }
            inflight.clear();
        }
    };

    std::deque<size_t> inflight_slots;
    inflight_sync_guard sync_guard{ ring, inflight_slots };

    struct upload_worker_guard {
        std::mutex & mu;
        std::condition_variable & cv;
        bool & stop_flag;
        std::vector<std::thread> & threads;
        ~upload_worker_guard() {
            {
                std::lock_guard<std::mutex> lock(mu);
                stop_flag = true;
            }
            cv.notify_all();
            for (auto & t : threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
        }
    } worker_guard{ pipe_mutex, free_cv, stop, workers };

    auto upload_worker = [&]() {
        try {
            // Allocate bounce scratch lazily only if a direct aligned read into pinned
            // host_ptrs must bounce (e.g., unaligned EOF tail or Linux Vulkan VM_PFNMAP).
            // Bound to a full aligned batch window derived from slot_usable_bytes and
            // max_alignment so any bounced batch still completes in a single direct read
            // while avoiding eager per-worker commit on Windows zero-copy uploads.
            const size_t worker_scratch_cap = slot_usable_bytes <= (std::numeric_limits<size_t>::max() - 2 * max_alignment)
                ? (slot_usable_bytes + 2 * max_alignment)
                : slot_usable_bytes;
            llama_direct_scratch scratch(worker_scratch_cap);
            while (true) {
                size_t slot_idx = 0;
                size_t batch_idx = 0;
                bool exhausted = false;
                {
                    std::unique_lock<std::mutex> lock(pipe_mutex);
                    free_cv.wait(lock, [&] {
                        return stop || next_batch >= batches.size() || !free_slots.empty();
                    });
                    if (stop || next_batch >= batches.size()) {
                        break;
                    }
                    slot_idx = free_slots.front();
                    free_slots.pop_front();
                    batch_idx = next_batch++;
                    exhausted = (next_batch >= batches.size());
                }
                if (exhausted) {
                    free_cv.notify_all();
                }

                const auto & batch = batches[batch_idx];
                const auto & file = files.at(batch.file_idx);
                const size_t f_align = file->read_alignment();
                const uintptr_t ptr_dest_aligned =
                    (reinterpret_cast<uintptr_t>(ring.host_ptrs[slot_idx]) + f_align - 1) & ~(f_align - 1);
                const size_t read_len = batch.valid_end - batch.aligned_start;

                file->read_raw_at(reinterpret_cast<void *>(ptr_dest_aligned), batch.aligned_start, read_len,
                                  scratch);

                {
                    std::lock_guard<std::mutex> lock(pipe_mutex);
                    ready_slots.push_back({ slot_idx, batch_idx });
                }
                ready_cv.notify_one();
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(pipe_mutex);
                if (!first_err) {
                    first_err = std::current_exception();
                }
                stop = true;
            }
            free_cv.notify_all();
            ready_cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lock(pipe_mutex);
            --active_workers;
        }
        ready_cv.notify_one();
    };

    for (size_t i = 0; i < n_workers; ++i) {
        workers.emplace_back(upload_worker);
    }

    bool cancelled = false;
    while (true) {
        filled_slot item{};
        bool got_item = false;
        bool has_err = false;
        {
            std::unique_lock<std::mutex> lock(pipe_mutex);
            ready_cv.wait(lock, [&] {
                return !ready_slots.empty() || active_workers == 0 || first_err != nullptr;
            });
            if (first_err != nullptr) {
                has_err = true;
            } else if (!ready_slots.empty()) {
                item = ready_slots.front();
                ready_slots.pop_front();
                got_item = true;
            }
        }
        if (has_err) {
            {
                std::lock_guard<std::mutex> lock(pipe_mutex);
                stop = true;
            }
            free_cv.notify_all();
            break;
        }
        if (!got_item) {
            break;
        }

        const auto & batch = batches[item.batch_idx];
        const size_t f_align = files.at(batch.file_idx)->read_alignment();
        const uintptr_t ptr_dest_aligned =
            (reinterpret_cast<uintptr_t>(ring.host_ptrs[item.slot_idx]) + f_align - 1) & ~(f_align - 1);

        for (size_t s = batch.span_begin; s < batch.span_end; ++s) {
            const auto & span = spans[s];
            const size_t off_in_slot = span.file_offs - batch.aligned_start;
            ggml_backend_tensor_set_async(
                ring.backend,
                span.tensor,
                reinterpret_cast<const uint8_t *>(ptr_dest_aligned) + off_in_slot,
                span.tensor_offs,
                span.len);
        }
        ring.record_slot(item.slot_idx);
        inflight_slots.push_back(item.slot_idx);

        while (inflight_slots.size() > max_inflight) {
            const size_t done_slot = inflight_slots.front();
            inflight_slots.pop_front();
            ring.sync_slot(done_slot);
            {
                std::lock_guard<std::mutex> lock(pipe_mutex);
                free_slots.push_back(done_slot);
            }
            free_cv.notify_one();
        }

        if (!report_progress(progress, batch.tensor_bytes)) {
            cancelled = true;
            {
                std::lock_guard<std::mutex> lock(pipe_mutex);
                stop = true;
            }
            free_cv.notify_all();
            break;
        }
    }

    for (auto & t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    for (size_t slot_idx : inflight_slots) {
        ring.sync_slot(slot_idx);
    }
    inflight_slots.clear();

    if (first_err) {
        std::rethrow_exception(first_err);
    }
    if (cancelled) {
        return false;
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    const double gb_per_s = elapsed_ms > 0.0 ? (total_bytes / 1e9) / (elapsed_ms / 1e3) : 0.0;
    LLAMA_LOG_INFO("%s: parallel direct upload %.2f MiB to %s in %.1f ms (%.2f GB/s, %zu threads, %zu batches)\n",
        tag, total_bytes / 1024.0 / 1024.0, ggml_backend_dev_name(ring.dev), elapsed_ms, gb_per_s, n_workers, batches.size());
    return true;
}
