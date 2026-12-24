#include "dense-homes.h"
#include "llama-impl.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/gpu/shared-memory.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

bool llama_ssd_device_streams(ggml_backend_dev_t dev) {
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    const auto registry = ggml_backend_dev_backend_reg(dev);
    const auto get_dev = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_dev_provider_v1"));
    const auto get = reinterpret_cast<ssd::gpu::get_provider_v1>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_provider_v1"));
    const auto * provider = get_dev ? get_dev(dev) : (get ? get() : nullptr);
    return provider && provider->version == 2 && provider->size == sizeof(*provider) && provider->transport;
}

llama_dense_homes::~llama_dense_homes() {
    for (auto & l : layers) {
        if (l.copy || l.pinned) {
            for (auto & m : l.matrices) {
                m.tensor->buffer = m.host_buffer;
                m.tensor->data = m.host_data;
            }
        }
        if (l.copy) {
            ggml_backend_buffer_free(l.copy);
        }
        if (l.pinned) {
            ggml_backend_buffer_free(l.pinned);
        }
    }
}

void llama_dense_homes::add(int il, ggml_backend_dev_t layer_dev, ggml_tensor * t) {
    if (il < 0 || !layer_dev || !t || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
        throw std::invalid_argument("a layer's matrix to home is not in host memory");
    }
    if (dev && dev != layer_dev) {
        throw std::invalid_argument("the layers' matrices are homed for one GPU");
    }
    dev = layer_dev;
    if (layers.size() <= size_t(il)) {
        layers.resize(size_t(il) + 1);
    }
    layer & l = layers[size_t(il)];
    l.il = il;
    l.matrices.push_back({t, t->buffer, t->data});
    l.host_bytes += ggml_nbytes(t);
}

void llama_dense_homes::note_unhomed_stream_matrix(const ggml_tensor * matrix) {
    if (!matrix) {
        return;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    unhomed_stream_largest_ = std::max(unhomed_stream_largest_, ggml_nbytes(matrix));
    unhomed_stream_largest_f16_ = std::max(unhomed_stream_largest_f16_, size_t(ggml_nelements(matrix)) * 2);
}

size_t llama_dense_homes::unhomed_stream_largest() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return unhomed_stream_largest_;
}

size_t llama_dense_homes::unhomed_stream_largest_f16() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return unhomed_stream_largest_f16_;
}

void llama_dense_homes::finish() {
    // the layers in bit-reversed index order: every prefix of it spreads over the model
    std::vector<size_t> present;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!layers[i].matrices.empty()) {
            present.push_back(i);
        }
    }
    unsigned bits = 0;
    while ((size_t(1) << bits) < present.size()) {
        ++bits;
    }
    const auto reversed = [bits](size_t v) {
        size_t r = 0;
        for (unsigned b = 0; b < bits; ++b) {
            r = (r << 1) | ((v >> b) & 1);
        }
        return r;
    };
    std::vector<size_t> rank(present.size());
    for (size_t i = 0; i < present.size(); ++i) {
        rank[i] = i;
    }
    std::stable_sort(rank.begin(), rank.end(), [&](size_t a, size_t b) { return reversed(a) < reversed(b); });
    order.clear();
    for (size_t r : rank) {
        order.push_back(present[r]);
    }
}

bool llama_dense_homes::empty() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return layers.empty();
}

ggml_backend_dev_t llama_dense_homes::device() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return dev;
}

size_t llama_dense_homes::largest() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (const auto & l : layers) {
        for (const auto & m : l.matrices) {
            bytes = std::max(bytes, ggml_nbytes(m.tensor));
        }
    }
    return bytes;
}

size_t llama_dense_homes::largest_f16() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (const auto & l : layers) {
        for (const auto & m : l.matrices) {
            bytes = std::max(bytes, size_t(ggml_nelements(m.tensor)) * 2);
        }
    }
    return bytes;
}

size_t llama_dense_homes::held_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (size_t i = 0; i < n_held; ++i) {
        bytes += layers[order[i]].host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::held_unified_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!dev || !ssd::gpu::shares_host_memory(dev)) {
        return 0;
    }
    size_t bytes = 0;
    for (size_t i = 0; i < n_held; ++i) {
        const layer & l = layers[order[i]];
        bytes += l.copy_bytes ? l.copy_bytes : l.host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::streamed_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (size_t i = n_held; i < order.size(); ++i) {
        bytes += layers[order[i]].host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::pinned_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    size_t bytes = 0;
    for (const auto & l : layers) {
        bytes += l.pinned_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::pin_bytes_locked(const layer & l) const {
    if (!dev || ssd::gpu::shares_host_memory(dev)) {
        return 0;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
    if (!buft) {
        return 0;
    }
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t bytes = 0;
    for (const auto & m : l.matrices) {
        bytes += GGML_PAD(ggml_nbytes(m.tensor), align);
    }
    return bytes;
}

size_t llama_dense_homes::next_to_pin_index_locked() const {
    if (!dev || ssd::gpu::shares_host_memory(dev)) {
        return SIZE_MAX;
    }
    for (size_t i = order.size(); i > n_held; --i) {
        const size_t idx = order[i - 1];
        if (!layers[idx].pinned) {
            return idx;
        }
    }
    return SIZE_MAX;
}

size_t llama_dense_homes::next_pin_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    const size_t idx = next_to_pin_index_locked();
    return idx != SIZE_MAX ? pin_bytes_locked(layers[idx]) : 0;
}

bool llama_dense_homes::pin_next() {
    size_t idx = SIZE_MAX;
    size_t bytes = 0;
    ggml_backend_buffer_type_t buft = nullptr;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        idx = next_to_pin_index_locked();
        if (idx == SIZE_MAX || !dev) {
            return false;
        }
        buft = ggml_backend_dev_host_buffer_type(dev);
        bytes = pin_bytes_locked(layers[idx]);
    }
    if (!bytes || !buft) {
        return false;
    }
    ggml_backend_buffer_t pinned = ggml_backend_buft_alloc_buffer(buft, bytes);
    if (!pinned) {
        return false;
    }
    ggml_backend_buffer_set_usage(pinned, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(pinned));
    const size_t pinned_sz = ggml_backend_buffer_get_size(pinned);
    layer & l = layers[idx];
    size_t offset = 0;
    for (auto & m : l.matrices) {
        std::memcpy(base + offset, m.tensor->data, ggml_nbytes(m.tensor));
        m.tensor->buffer = pinned;
        m.tensor->data = base + offset;
        offset += GGML_PAD(ggml_nbytes(m.tensor), align);
        if (drop_pages) {
            drop_pages(m.host_data, ggml_nbytes(m.tensor));
        }
    }
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        l.pinned = pinned;
        l.pinned_bytes = pinned_sz;
    }
    generation_.fetch_add(1, std::memory_order_release);
    return true;
}

size_t llama_dense_homes::unpin(size_t bytes) {
    size_t freed = 0;
    std::vector<ggml_backend_buffer_t> to_free;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        for (size_t i = n_held; i < order.size() && freed < bytes; ++i) {
            layer & l = layers[order[i]];
            if (!l.pinned) {
                continue;
            }
            freed += l.pinned_bytes;
            for (auto & m : l.matrices) {
                m.tensor->buffer = m.host_buffer;
                m.tensor->data = m.host_data;
            }
            to_free.push_back(l.pinned);
            l.pinned = nullptr;
            l.pinned_bytes = 0;
        }
    }
    for (ggml_backend_buffer_t b : to_free) {
        ggml_backend_buffer_free(b);
    }
    if (freed > 0) {
        generation_.fetch_add(1, std::memory_order_release);
    }
    return freed;
}

size_t llama_dense_homes::next_bytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return n_held < order.size() ? device_bytes_locked(layers[order[n_held]]) : 0;
}

size_t llama_dense_homes::device_bytes_locked(const layer & l) const {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t bytes = 0;
    for (const auto & m : l.matrices) {
        bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, m.tensor), align);
    }
    return bytes;
}

size_t llama_dense_homes::plan_hold(size_t budget) const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!dev) {
        return 0;
    }
    size_t planned = 0;
    for (size_t i = n_held; i < order.size(); ++i) {
        const size_t bytes = device_bytes_locked(layers[order[i]]);
        if (bytes > budget - planned) {
            break;
        }
        planned += bytes;
    }
    return planned;
}

size_t llama_dense_homes::hold(size_t budget) {
    ggml_backend_buffer_type_t buft = nullptr;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!dev) {
            return 0;
        }
        buft = ggml_backend_dev_buffer_type(dev);
    }
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t held = 0;
    for (;;) {
        size_t idx = SIZE_MAX;
        size_t bytes = 0;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (n_held >= order.size()) {
                break;
            }
            idx = order[n_held];
            bytes = device_bytes_locked(layers[idx]);
            if (bytes > budget - held) {
                break;
            }
        }
        layer & l = layers[idx];
        ggml_backend_buffer_t copy = ggml_backend_buft_alloc_buffer(buft, bytes);
        if (!copy) {
            break;
        }
        // a weights buffer: placing a quantized matrix zeroes its pad, as the model's own buffers do
        ggml_backend_buffer_set_usage(copy, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(copy));
        const size_t copy_sz = ggml_backend_buffer_get_size(copy);
        size_t offset = 0;
        bool placed = true;
        for (auto & m : l.matrices) {
            ggml_tensor * t = m.tensor;
            const void * from = t->data; // the pinned copy where there is one: it crosses the bus faster
            t->buffer = copy;
            t->data = base + offset;
            if (ggml_backend_buffer_init_tensor(copy, t) != GGML_STATUS_SUCCESS) {
                placed = false;
                break;
            }
            ggml_backend_tensor_set(t, from, 0, ggml_nbytes(t));
            offset += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }
        if (!placed) {
            // the matrices back where they stream from
            size_t pinned_offset = 0;
            const size_t pinned_align = l.pinned ? ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(l.pinned)) : 1;
            for (auto & m : l.matrices) {
                m.tensor->buffer = l.pinned ? l.pinned : m.host_buffer;
                m.tensor->data = l.pinned ? static_cast<char *>(ggml_backend_buffer_get_base(l.pinned)) + pinned_offset :
                    m.host_data;
                pinned_offset += GGML_PAD(ggml_nbytes(m.tensor), pinned_align);
            }
            ggml_backend_buffer_free(copy);
            break;
        }
        ggml_backend_buffer_t old_pinned = nullptr;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            old_pinned = l.pinned;
            l.pinned = nullptr;
            l.pinned_bytes = 0;
            l.copy = copy;
            l.copy_bytes = copy_sz;
            ++n_held;
        }
        if (old_pinned) {
            ggml_backend_buffer_free(old_pinned);
        }
        if (drop_pages) {
            for (const auto & m : l.matrices) {
                drop_pages(m.host_data, ggml_nbytes(m.tensor));
            }
        }
        held += bytes;
    }
    if (held > 0) {
        generation_.fetch_add(1, std::memory_order_release);
    }
    return held;
}

size_t llama_dense_homes::give_back(size_t bytes, bool unified_only) {
    size_t given = 0;
    std::vector<ggml_backend_buffer_t> to_free;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (unified_only && (!dev || !ssd::gpu::shares_host_memory(dev))) {
            return 0;
        }
        while (n_held > 0 && given < bytes) {
            layer & l = layers[order[n_held - 1]];
            given += l.copy_bytes;
            for (auto & m : l.matrices) {
                m.tensor->buffer = m.host_buffer;
                m.tensor->data = m.host_data;
            }
            to_free.push_back(l.copy);
            l.copy = nullptr;
            l.copy_bytes = 0;
            --n_held;
        }
    }
    for (ggml_backend_buffer_t b : to_free) {
        ggml_backend_buffer_free(b);
    }
    if (given > 0) {
        generation_.fetch_add(1, std::memory_order_release);
    }
    return given;
}

uint64_t llama_dense_homes::attach_consumer(consumer_callbacks cb) {
    uint64_t id = 0;
    uint64_t initial_unified = 0;
    std::function<void(uint64_t)> initial_publish_cb;
    std::lock_guard<std::mutex> pub_lock(publish_mutex_);
    {
        std::lock_guard<std::mutex> lock(coord_mutex_);
        id = next_consumer_id_++;
        const bool can_pub = cb.can_publish;
        consumers_.push_back({ id, can_pub, false, 0, std::move(cb) });
        if (publisher_id_ == 0 && can_pub) {
            publisher_id_ = id;
            auto & entry = consumers_.back();
            if (entry.cb.on_publish_change) {
                ++entry.inflight_cbs;
                initial_publish_cb = entry.cb.on_publish_change;
                initial_unified = uint64_t(held_unified_bytes());
            }
        }
    }
    if (initial_publish_cb) {
        try {
            initial_publish_cb(initial_unified);
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            for (auto & e : consumers_) {
                if (e.id == id && e.inflight_cbs > 0) {
                    --e.inflight_cbs;
                    break;
                }
            }
            coord_cv_.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        for (auto & e : consumers_) {
            if (e.id == id && e.inflight_cbs > 0) {
                --e.inflight_cbs;
                break;
            }
        }
        coord_cv_.notify_all();
    }
    return id;
}

size_t llama_dense_homes::detach_consumer(uint64_t id) {
    auto find_entry = [this](uint64_t target) -> consumer_entry * {
        for (auto & e : consumers_) {
            if (e.id == target) {
                return &e;
            }
        }
        return nullptr;
    };

    auto erase_self_locked = [this, id]() -> size_t {
        consumers_.erase(
            std::remove_if(consumers_.begin(), consumers_.end(),
                [id](const consumer_entry & c) { return c.id == id; }),
            consumers_.end());
        return consumers_.size();
    };

    // Acquire exclusive mutation rights only when this consumer is the publisher or appears to be
    // the last live consumer; RAII guarantees mutating_ is ALWAYS cleared on every exit path (F13).
    struct scoped_detach_mutating {
        llama_dense_homes * self = nullptr;
        void engage(llama_dense_homes * s) noexcept { self = s; }
        ~scoped_detach_mutating() {
            if (self) {
                std::lock_guard<std::mutex> lock(self->coord_mutex_);
                self->mutating_ = false;
                self->mutating_thread_ = {};
                self->coord_cv_.notify_all();
            }
        }
    } mut_guard;

    bool was_publisher = false;
    uint64_t promoted_id = 0;
    uint64_t promoted_unified = 0;
    std::function<void(uint64_t)> promote_cb;
    bool need_free_all = false;
    bool need_free_unified = false;
    std::vector<std::pair<uint64_t, std::function<void()>>> peer_cbs;

    {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        consumer_entry * self = find_entry(id);
        if (!self) {
            return consumers_.size();
        }
        // Mark detaching first so no new callbacks can target `id`, then drain any callbacks
        // already in flight before returning to the consumer's destructor.
        self->detaching = true;
        coord_cv_.wait(lock, [&]() {
            consumer_entry * cur = find_entry(id);
            return !cur || cur->inflight_cbs == 0;
        });

        was_publisher = (publisher_id_ == id);
        size_t other_live = 0;
        for (const auto & e : consumers_) {
            if (e.id != id && !e.detaching) {
                ++other_live;
            }
        }

        if (!was_publisher && other_live > 0) {
            const size_t remaining = erase_self_locked();
            coord_cv_.notify_all();
            return remaining;
        }

        // Either `id` is the publisher (handoff or last publisher free) or `id` appears to be the
        // last live consumer. Serialize with all mutations and active readers via mutating_ so:
        //  - publisher handoff cannot race with a promoted peer's hold()/notify_publisher() (F9)
        //  - freeing unified/all copies keeps `id` as publisher until the actual free finishes (F9)
        //  - concurrent attach while waiting never leaks mutating_ (F13 via mut_guard).
        coord_cv_.wait(lock, [this]() { return !mutating_ && active_uses_ == 0; });
        mutating_ = true;
        mutating_thread_ = std::this_thread::get_id();
        mut_guard.engage(this);

        // Re-check publisher role and surviving peers after waiting.
        was_publisher = (publisher_id_ == id);
        other_live = 0;
        consumer_entry * next_pub = nullptr;
        for (auto & e : consumers_) {
            if (e.id != id && !e.detaching) {
                ++other_live;
                if (!next_pub && e.can_publish) {
                    next_pub = &e;
                }
            }
        }

        if (was_publisher && next_pub != nullptr) {
            // Hand off publication under mutating_ + publish_mutex_ before `id` clears its debit.
            publisher_id_ = next_pub->id;
            promoted_id = next_pub->id;
            promoted_unified = uint64_t(held_unified_bytes());
            if (next_pub->cb.on_publish_change) {
                ++next_pub->inflight_cbs;
                promote_cb = next_pub->cb.on_publish_change;
            }
        } else if (other_live == 0 || was_publisher) {
            need_free_all = (other_live == 0);
            need_free_unified = (!need_free_all && was_publisher);
            for (auto & e : consumers_) {
                if (e.id != id && !e.detaching && e.cb.before_mutate) {
                    ++e.inflight_cbs;
                    peer_cbs.emplace_back(e.id, e.cb.before_mutate);
                }
            }
        } else {
            // Another consumer attached while we waited and we were not publisher: erase cleanly;
            // mut_guard clears mutating_ and notifies waiters on scope exit.
            const size_t remaining = erase_self_locked();
            coord_cv_.notify_all();
            return remaining;
        }
    }

    if (promote_cb) {
        std::lock_guard<std::mutex> pub_lock(publish_mutex_);
        try {
            promote_cb(promoted_unified);
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            if (auto * e = find_entry(promoted_id); e && e->inflight_cbs > 0) {
                --e->inflight_cbs;
            }
            (void) erase_self_locked();
            coord_cv_.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        if (auto * e = find_entry(promoted_id); e && e->inflight_cbs > 0) {
            --e->inflight_cbs;
        }
        const size_t remaining = erase_self_locked();
        coord_cv_.notify_all();
        return remaining;
    }

    if (need_free_all || need_free_unified) {
        for (auto & [pid, cb] : peer_cbs) {
            try {
                cb();
            } catch (...) {
            }
            std::lock_guard<std::mutex> lock(coord_mutex_);
            if (auto * e = find_entry(pid); e && e->inflight_cbs > 0) {
                --e->inflight_cbs;
            }
            coord_cv_.notify_all();
        }
        if (need_free_all) {
            (void) unpin(SIZE_MAX);
            (void) give_back(SIZE_MAX);
        } else if (need_free_unified) {
            (void) give_back(SIZE_MAX, /*unified_only=*/true);
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        if (publisher_id_ == id) {
            publisher_id_ = 0;
            // If another host-backed consumer attached while we were freeing under mutating_,
            // promote it to publisher now (held_unified_bytes is 0 until mutating_ clears).
            for (auto & e : consumers_) {
                if (e.id != id && !e.detaching && e.can_publish) {
                    publisher_id_ = e.id;
                    break;
                }
            }
        }
        const size_t remaining = erase_self_locked();
        coord_cv_.notify_all();
        return remaining;
    }

    std::lock_guard<std::mutex> lock(coord_mutex_);
    if (publisher_id_ == id) {
        publisher_id_ = 0;
    }
    const size_t remaining = erase_self_locked();
    coord_cv_.notify_all();
    return remaining;
}

size_t llama_dense_homes::consumer_count() const {
    std::lock_guard<std::mutex> lock(coord_mutex_);
    size_t live = 0;
    for (const auto & e : consumers_) {
        if (!e.detaching) {
            ++live;
        }
    }
    return live;
}

bool llama_dense_homes::is_publisher(uint64_t id) const {
    std::lock_guard<std::mutex> lock(coord_mutex_);
    return id != 0 && publisher_id_ == id;
}

bool llama_dense_homes::notify_publisher() {
    uint64_t pub_id = 0;
    uint64_t unified_bytes = 0;
    std::function<void(uint64_t)> cb;
    bool has_publisher = false;
    std::lock_guard<std::mutex> pub_lock(publish_mutex_);
    {
        std::lock_guard<std::mutex> lock(coord_mutex_);
        consumer_entry * target = nullptr;
        for (auto & e : consumers_) {
            if (e.id == publisher_id_ && !e.detaching) {
                target = &e;
                break;
            }
        }
        // If the current publisher already entered detach_consumer() while a peer holds mutating_
        // (or no publisher is set yet), immediately hand off publication to a live host-backed
        // consumer so callers never commit a tracked host ticket without an active publisher (F9).
        if (!target) {
            for (auto & e : consumers_) {
                if (!e.detaching && e.can_publish) {
                    publisher_id_ = e.id;
                    target = &e;
                    break;
                }
            }
        }
        if (target) {
            has_publisher = true;
            pub_id = target->id;
            unified_bytes = uint64_t(held_unified_bytes());
            if (target->cb.on_publish_change) {
                ++target->inflight_cbs;
                cb = target->cb.on_publish_change;
            }
        }
    }
    if (cb) {
        try {
            cb(unified_bytes);
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            for (auto & e : consumers_) {
                if (e.id == pub_id && e.inflight_cbs > 0) {
                    --e.inflight_cbs;
                    break;
                }
            }
            coord_cv_.notify_all();
            throw;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        for (auto & e : consumers_) {
            if (e.id == pub_id && e.inflight_cbs > 0) {
                --e.inflight_cbs;
                break;
            }
        }
        coord_cv_.notify_all();
    }
    return has_publisher;
}

void llama_dense_homes::begin_mutate(uint64_t caller_id) {
    const bool acquired = try_begin_mutate(caller_id);
    GGML_ASSERT(acquired);
}

bool llama_dense_homes::try_begin_mutate(uint64_t caller_id) {
    const auto self_tid = std::this_thread::get_id();
    std::vector<std::pair<uint64_t, std::function<void()>>> peer_cbs;
    {
        std::unique_lock<std::mutex> lock(coord_mutex_);
        const auto rit = reader_threads_.find(self_tid);
        const size_t self_uses = rit != reader_threads_.end() ? rit->second : 0;
        if (self_uses == 0) {
            coord_cv_.wait(lock, [this]() { return !mutating_ && active_uses_ == 0; });
        } else {
            // Same-thread read->write upgrade for synchronous reclaim during graph preparation or
            // CPU work allocation. Reject a second concurrent upgrader to prevent AB-BA deadlock.
            if (!upgrading_threads_.empty() && active_uses_ > self_uses) {
                return false;
            }
            upgrading_threads_.insert(self_tid);
            try {
                coord_cv_.wait(lock, [this, self_uses]() {
                    return !mutating_ && active_uses_ == self_uses;
                });
            } catch (...) {
                upgrading_threads_.erase(self_tid);
                coord_cv_.notify_all();
                throw;
            }
            upgrading_threads_.erase(self_tid);
        }
        mutating_ = true;
        mutating_thread_ = self_tid;
        for (auto & e : consumers_) {
            if (e.id != caller_id && !e.detaching && e.cb.before_mutate) {
                ++e.inflight_cbs;
                peer_cbs.emplace_back(e.id, e.cb.before_mutate);
            }
        }
    }
    for (auto & [pid, cb] : peer_cbs) {
        try {
            cb();
        } catch (...) {
            std::lock_guard<std::mutex> lock(coord_mutex_);
            for (auto & e : consumers_) {
                if (e.id == pid && e.inflight_cbs > 0) {
                    --e.inflight_cbs;
                    break;
                }
            }
            coord_cv_.notify_all();
            continue;
        }
        std::lock_guard<std::mutex> lock(coord_mutex_);
        for (auto & e : consumers_) {
            if (e.id == pid && e.inflight_cbs > 0) {
                --e.inflight_cbs;
                break;
            }
        }
        coord_cv_.notify_all();
    }
    return true;
}

void llama_dense_homes::end_mutate() {
    std::lock_guard<std::mutex> lock(coord_mutex_);
    mutating_ = false;
    mutating_thread_ = {};
    coord_cv_.notify_all();
}

void llama_dense_homes::begin_use() {
    const auto self_tid = std::this_thread::get_id();
    std::unique_lock<std::mutex> lock(coord_mutex_);
    const auto rit = reader_threads_.find(self_tid);
    const size_t self_uses = rit != reader_threads_.end() ? rit->second : 0;
    coord_cv_.wait(lock, [this, self_tid, self_uses]() {
        return (!mutating_ || mutating_thread_ == self_tid) &&
               (upgrading_threads_.empty() || self_uses > 0);
    });
    ++reader_threads_[self_tid];
    ++active_uses_;
}

void llama_dense_homes::end_use() {
    const auto self_tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(coord_mutex_);
    auto rit = reader_threads_.find(self_tid);
    if (rit != reader_threads_.end()) {
        if (--rit->second == 0) {
            reader_threads_.erase(rit);
        }
    }
    if (active_uses_ > 0) {
        --active_uses_;
    }
    coord_cv_.notify_all();
}
