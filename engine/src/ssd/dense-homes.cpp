// SPDX-License-Identifier: Apache-2.0
#include "dense-homes.h"
#include "llama-impl.h"
#include "llama-ext.h"
#include "ggml-ssd/host/arbiter.h"
#if defined(_WIN32)
#include "ggml-ssd/host/ledger-native.h"
#endif
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/stream/cpu-weights.h"
#include "ggml-ssd/stream/runtime.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

bool llama_ssd_device_streams(ggml_backend_dev_t dev) {
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    return ssd::gpu::dense_transport(ssd::gpu::provider_for_device(dev)) != nullptr;
}

static size_t dense_tensor_bytes(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t bytes = ggml_backend_buft_get_alloc_size(buft, tensor);
    if (bytes > SIZE_MAX - (alignment - 1)) {
        throw std::overflow_error("dense tensor allocation exceeds the supported size");
    }
    return GGML_PAD(bytes, alignment);
}

llama_dense_stream_work llama_dense_homes::stream_work(uint64_t matrix_bytes, uint64_t workspace_bytes) {
    const uint64_t slots = ssd::stream::runtime::ring_bytes_for(1);
    const auto ring_bytes = matrix_bytes <= UINT64_MAX / slots ?
        ssd::stream::runtime::ring_bytes_for(matrix_bytes) : UINT64_MAX;
    return {ring_bytes, workspace_bytes};
}

llama_dense_packed_plan llama_dense_homes::fit_packed(const ggml_context * tensors,
        ggml_backend_buffer_type_t buft, size_t available, bool can_stream,
        const llama_dense_commit_request & commit, size_t resident_limit) {
    struct slot {
        ggml_tensor * tensor;
        size_t allocation;
        llama_dense_stream_work work;
    };
    if (const auto room = commit_room(commit)) {
        available = std::min<uint64_t>(available, room->spare);
    }
    const auto max_buffer = ggml_backend_buft_get_max_size(buft);
    std::vector<slot> slots;
    for (auto * tensor = ggml_get_first_tensor(tensors); tensor; tensor = ggml_get_next_tensor(tensors, tensor)) {
        const auto allocation = dense_tensor_bytes(buft, tensor);
        const auto work = can_stream && ggml_n_dims(tensor) == 2 ?
            stream_work(allocation, sizeof(uint16_t) * uint64_t(ggml_nelements(tensor))) : llama_dense_stream_work{};
        slots.push_back({tensor, allocation, work});
    }
    // Pack independent small allocations first. Each slot then has the same offset in the plan and in hold().
    std::stable_sort(slots.begin(), slots.end(), [](const slot & a, const slot & b) {
        return a.allocation < b.allocation;
    });
    llama_dense_packed_plan plan;
    plan.available_bytes = available;
    const auto limit = std::min({available, max_buffer, resident_limit});
    size_t resident = 0;
    while (resident < slots.size() && slots[resident].allocation <= limit - plan.allocation_bytes) {
        plan.allocation_bytes += slots[resident++].allocation;
    }

    // When some weights spill, keep room for the device to stream at least one
    // matrix if the budget permits. Reuse the ring and workspace across eligible matrices.
    if (can_stream && resident < slots.size()) {
        const auto can_use_ring = [max_buffer](const slot & item) {
            return item.work.ring_bytes != 0 && item.work.ring_bytes <= max_buffer;
        };
        uint64_t smallest = UINT64_MAX;
        for (size_t i = resident; i < slots.size(); ++i) {
            if (can_use_ring(slots[i])) {
                smallest = std::min(smallest, slots[i].work.bytes());
            }
        }
        size_t split = resident;
        size_t held = plan.allocation_bytes;
        while (smallest <= available && split > 0 && smallest > available - held) {
            const auto & item = slots[--split];
            held -= item.allocation;
            if (can_use_ring(item)) {
                smallest = std::min(smallest, item.work.bytes());
            }
        }
        if (smallest != UINT64_MAX && smallest <= available - held) {
            resident = split;
            plan.allocation_bytes = held;
        }
        for (size_t i = resident; i < slots.size(); ++i) {
            const auto & item = slots[i];
            const llama_dense_stream_work work{
                std::max(plan.work.ring_bytes, item.work.ring_bytes),
                std::max(plan.work.workspace_bytes, item.work.workspace_bytes),
            };
            if (can_use_ring(item) && work.bytes() <= available - plan.allocation_bytes) {
                plan.stream.push_back(item.tensor);
                plan.work = work;
            }
        }
    }
    plan.resident.reserve(resident);
    for (size_t i = 0; i < resident; ++i) {
        plan.resident.push_back(slots[i].tensor);
    }
    return plan;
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
    l.matrices.push_back({t, t->buffer, t->data, t->extra});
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
    if (!pinned) {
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

size_t llama_dense_homes::next_bytes() const {
    return n_held < order.size() ? device_bytes(layers[order[n_held]]) : 0;
}

size_t llama_dense_homes::device_bytes(const layer & l) const {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    size_t bytes = 0;
    for (const auto & m : l.matrices) {
        const size_t size = dense_tensor_bytes(buft, m.tensor);
        if (size > SIZE_MAX - bytes) {
            throw std::overflow_error("dense group allocation exceeds the supported size");
        }
        bytes += size;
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
        ssd::host::envelopes limits;
        // Each Job observation already includes resident device memory.
        if (!host || !ssd::host::native::commit_available(available) ||
                !ssd::host::native::job_limits(limits, host.value.gpus, false)) {
            // Without a live reading, no optional layer has proven available commit.
            return ssd::host::optional_device_commit{0, 0};
        }
        const auto extra_margin = request.host_margin > host.value.margin ? request.host_margin - host.value.margin : 0;
        const auto keep = ssd::host::add(ssd::host::add(host.value.floor, extra_margin), host.value.pending_bytes);
        const auto system = ssd::host::dense_device_commit_budget(available, keep, request.future_device,
            request.required_ring, request.allocated_ring);
        return limits.bound_device_commit(system, ssd::host::add(host.value.reserve, host.value.pending_bytes),
            request.future_device, request.required_ring, request.allocated_ring);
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

size_t llama_dense_homes::hold(size_t budget, void * host) {
    return hold(budget, host, nullptr, {});
}

size_t llama_dense_homes::hold(size_t budget, void * host, const llama_dense_commit_request & commit) {
    return hold(budget, host, nullptr, commit);
}

size_t llama_dense_homes::hold(size_t budget, void * host, ssd::host::context_client * shared_room,
        const llama_dense_commit_request & commit) {
    if (!dev) {
        return 0;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    size_t held = 0;
    while (n_held < order.size()) {
        layer & l = layers[order[n_held]];
        const size_t bytes = device_bytes(l);
        if (bytes > budget - held || !commit_fits(commit, bytes)) {
            break;
        }
        std::optional<ssd::host::allocation_ticket> ticket;
        if (shared_room) {
            auto room = shared_room->take(bytes, 0, ssd::host::requester::gpu_tier);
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
            if (ggml_ssd_tensor_is_weight(&from)) {
                if (!ggml_ssd_tensor_upload(&from, t, host)) {
                    placed = false;
                    break;
                }
            } else {
                ggml_backend_tensor_set(t, from.data, 0, ggml_nbytes(t));
            }
            offset += dense_tensor_bytes(buft, t);
        }
        if (!placed) {
            // the matrices back where they stream from
            size_t pinned_offset = 0;
            const size_t pinned_align = l.pinned ? ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(l.pinned)) : 1;
            for (auto & m : l.matrices) {
                m.tensor->buffer = l.pinned ? l.pinned : m.host_buffer;
                m.tensor->data = l.pinned ? static_cast<char *>(ggml_backend_buffer_get_base(l.pinned)) + pinned_offset :
                    m.host_data;
                m.tensor->extra = m.host_extra;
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
            m.tensor->extra = m.host_extra;
        }
        ggml_backend_buffer_free(l.copy);
        l.copy = nullptr;
        --n_held;
    }
    return given;
}
