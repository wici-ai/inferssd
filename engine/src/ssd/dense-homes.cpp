// SPDX-License-Identifier: Apache-2.0
#include "dense-homes.h"
#include "llama-impl.h"
#include "llama-ext.h"
#if defined(_WIN32)
#include "ggml-ssd/host/ledger-native.h"
#endif
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/stream/cpu-weights.h"

#include <algorithm>
#include <cstring>
#include <optional>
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

size_t llama_dense_homes::largest() const {
    size_t bytes = 0;
    for (const auto & l : layers) {
        for (const auto & m : l.matrices) {
            bytes = std::max(bytes, ggml_nbytes(m.tensor));
        }
    }
    return bytes;
}

size_t llama_dense_homes::largest_f16() const {
    size_t bytes = 0;
    for (const auto & l : layers) {
        for (const auto & m : l.matrices) {
            bytes = std::max(bytes, size_t(ggml_nelements(m.tensor)) * 2);
        }
    }
    return bytes;
}

size_t llama_dense_homes::held_bytes() const {
    size_t bytes = 0;
    for (size_t i = 0; i < n_held; ++i) {
        bytes += layers[order[i]].host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::streamed_bytes() const {
    size_t bytes = 0;
    for (size_t i = n_held; i < order.size(); ++i) {
        bytes += layers[order[i]].host_bytes;
    }
    return bytes;
}

size_t llama_dense_homes::pinned_bytes() const {
    size_t bytes = 0;
    for (const auto & l : layers) {
        bytes += l.pinned ? ggml_backend_buffer_get_size(l.pinned) : 0;
    }
    return bytes;
}

size_t llama_dense_homes::pin_bytes(const layer & l) const {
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

llama_dense_homes::layer * llama_dense_homes::next_to_pin() {
    for (size_t i = order.size(); i > n_held; --i) {
        layer & l = layers[order[i - 1]];
        if (!l.pinned) {
            return &l;
        }
    }
    return nullptr;
}

size_t llama_dense_homes::next_pin_bytes() const {
    const layer * l = const_cast<llama_dense_homes *>(this)->next_to_pin();
    return l ? pin_bytes(*l) : 0;
}

bool llama_dense_homes::pin_next() {
    layer * l = next_to_pin();
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    const size_t bytes = l ? pin_bytes(*l) : 0;
    if (!bytes || !buft) {
        return false;
    }
    ggml_backend_buffer_t pinned = ggml_backend_buft_alloc_buffer(buft, bytes);
    if (!pinned || ggml_backend_buffer_get_type(pinned) != buft) {
        if (pinned) { ggml_backend_buffer_free(pinned); }
        return false;
    }
    ggml_backend_buffer_set_usage(pinned, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(pinned));
    size_t offset = 0;
    for (auto & m : l->matrices) {
        if (ggml_ssd_tensor_is_weight(m.tensor)) {
            ggml_backend_tensor_get(m.tensor, base + offset, 0, ggml_nbytes(m.tensor));
        } else {
            std::memcpy(base + offset, m.tensor->data, ggml_nbytes(m.tensor));
        }
        m.tensor->buffer = pinned;
        m.tensor->data = base + offset;
        offset += GGML_PAD(ggml_nbytes(m.tensor), align);
        if (drop_pages) {
            drop_pages(m.host_data, ggml_nbytes(m.tensor));
        }
    }
    l->pinned = pinned;
    return true;
}

size_t llama_dense_homes::pin_available(ssd::host::context_client & host) {
    size_t pinned = 0;
    for (size_t bytes = next_pin_bytes(); bytes; bytes = next_pin_bytes()) {
        auto ticket = host.take(bytes, 0, ssd::host::requester::ram_cache);
        if (!ticket) { break; }
        if (!pin_next()) {
            ticket.value.cancel();
            break;
        }
        ticket.value.commit();
        pinned += bytes;
    }
    return pinned;
}

size_t llama_dense_homes::next_bytes() const {
    return n_held < order.size() ? device_bytes(layers[order[n_held]]) : 0;
}

size_t llama_dense_homes::device_bytes(const layer & l) const {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t bytes = 0;
    for (const auto & m : l.matrices) {
        bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, m.tensor), align);
    }
    return bytes;
}

llama_dense_commit_request llama_dense_homes::commit_request(ssd::host::context_client * host, uint64_t future_device,
        uint64_t required_ring, uint64_t allocated_ring) const {
    return {host && dev && llama_ssd_device_charges_host_commit(dev) ? host : nullptr,
        future_device, required_ring, allocated_ring};
}

std::optional<ssd::host::optional_device_commit> llama_dense_homes::commit_room(const llama_dense_commit_request & request) {
#if defined(_WIN32)
    if (request.host) {
        const auto host = request.host->state();
        uint64_t available = 0;
        if (!host || !ssd::host::native::commit_available(available)) {
            // Without a live reading, no optional layer has proven available commit.
            return ssd::host::optional_device_commit{0, 0};
        }
        const auto keep = ssd::host::add(host.value.floor, host.value.pending_bytes);
        return ssd::host::dense_device_commit_budget(available, keep, request.future_device,
            request.required_ring, request.allocated_ring);
    }
#else
    (void) request;
#endif
    return std::nullopt;
}

bool llama_dense_homes::commit_fits(const llama_dense_commit_request & request, size_t bytes) {
    const auto room = commit_room(request);
    if (!room || bytes <= room->spare) { return true; }
    LLAMA_LOG_INFO("dense SSD placement: WDDM shared commit keeps the next %.2f MiB layer on SSD "
            "(%.2f MiB available for optional residency)\n", bytes / 1048576.0, room->spare / 1048576.0);
    return false;
}

size_t llama_dense_homes::hold(size_t budget, void * host, ssd::host::context_client * shared_room,
        const llama_dense_commit_request & commit) {
    if (!dev) {
        return 0;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t held = 0;
    while (n_held < order.size()) {
        layer & l = layers[order[n_held]];
        const size_t bytes = device_bytes(l);
        if (bytes > budget - held || !commit_fits(commit, bytes)) {
            break;
        }
        std::optional<ssd::host::allocation_ticket> ticket;
        if (shared_room) {
            auto room = shared_room->take(bytes, 0, ssd::host::requester::ram_cache);
            if (!room) { break; }
            ticket.emplace(std::move(room.value));
        }
        ggml_backend_buffer_t copy = ggml_backend_buft_alloc_buffer(buft, bytes);
        if (!copy) {
            break;
        }
        // a weights buffer: placing a quantized matrix zeroes its pad, as the model's own buffers do
        ggml_backend_buffer_set_usage(copy, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(copy));
        size_t offset = 0;
        bool placed = true;
        for (auto & m : l.matrices) {
            ggml_tensor * t = m.tensor;
            const ggml_tensor from = *t; // the pinned copy where there is one
            t->buffer = copy;
            t->data = base + offset;
            if (ggml_backend_buffer_init_tensor(copy, t) != GGML_STATUS_SUCCESS) {
                placed = false;
                break;
            }
            if (load_resident) {
                if (!load_resident(t)) {
                    placed = false;
                    break;
                }
            } else if (ggml_ssd_tensor_is_weight(&from)) {
                if (!ggml_ssd_tensor_upload(&from, t, host)) {
                    placed = false;
                    break;
                }
            } else {
                ggml_backend_tensor_set(t, from.data, 0, ggml_nbytes(t));
            }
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
        if (l.pinned) {
            ggml_backend_buffer_free(l.pinned);
            l.pinned = nullptr;
        }
        if (drop_pages) {
            for (const auto & m : l.matrices) {
                drop_pages(m.host_data, ggml_nbytes(m.tensor));
            }
        }
        l.copy = copy;
        if (ticket) {
            ticket->commit();
            (void) shared_room->note_known_memory_change();
        }
        held += bytes;
        ++n_held;
    }
    return held;
}

size_t llama_dense_homes::give_back(size_t bytes) {
    size_t given = 0;
    while (n_held > 0 && given < bytes) {
        layer & l = layers[order[n_held - 1]];
        given += ggml_backend_buffer_get_size(l.copy);
        for (auto & m : l.matrices) {
            m.tensor->buffer = m.host_buffer;
            m.tensor->data = m.host_data;
        }
        ggml_backend_buffer_free(l.copy);
        l.copy = nullptr;
        --n_held;
    }
    return given;
}
