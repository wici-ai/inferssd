// SPDX-License-Identifier: Apache-2.0
#include "dense-homes.h"
#include "llama-impl.h"
#include "llama-ext.h"
#include "ggml-ssd/host/arbiter.h"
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

std::vector<llama_dense_group> llama_dense_homes::size_ordered_groups(const ggml_context * tensors,
        ggml_backend_buffer_type_t buft, bool can_stream) {
    struct slot {
        ggml_tensor * tensor;
        size_t allocation;
    };
    std::vector<slot> slots;
    for (auto * tensor = ggml_get_first_tensor(tensors); tensor; tensor = ggml_get_next_tensor(tensors, tensor)) {
        slots.push_back({tensor, dense_tensor_bytes(buft, tensor)});
    }
    std::stable_sort(slots.begin(), slots.end(), [](const slot & a, const slot & b) {
        return a.allocation < b.allocation;
    });
    std::vector<llama_dense_group> groups;
    groups.reserve(slots.size());
    for (const auto & slot : slots) {
        const auto work = can_stream && ggml_n_dims(slot.tensor) == 2 ?
            stream_work(slot.allocation, sizeof(uint16_t) * uint64_t(ggml_nelements(slot.tensor))) : llama_dense_stream_work{};
        groups.push_back({{slot.tensor}, work});
    }
    return groups;
}

static llama_dense_stream_work max_stream_work(llama_dense_stream_work a, llama_dense_stream_work b) {
    return {std::max(a.ring_bytes, b.ring_bytes), std::max(a.workspace_bytes, b.workspace_bytes)};
}

static uint64_t pending_stream_work(llama_dense_stream_work work, uint64_t allocated_ring) {
    return ssd::host::add(work.workspace_bytes, work.ring_bytes - std::min(work.ring_bytes, allocated_ring));
}

llama_dense_residency_plan llama_dense_homes::admit(const std::vector<llama_dense_group> & groups,
        ggml_backend_buffer_type_t buft, const llama_dense_admission & request) {
    llama_dense_residency_plan plan;
    plan.work = max_stream_work(request.required, {request.commit.required_ring, 0});
    auto commit = request.commit;
    // Price the fixed commitments once. Ring and workspace are evaluated
    // together for each candidate against both capacity observations.
    commit.required_ring = 0;
    const auto measured_commit = commit_room(commit);
    const auto commit_available = measured_commit ? measured_commit->spare : UINT64_MAX;
    plan.available_bytes = std::min<uint64_t>(request.available, commit_available);
    const auto work_room = [&](llama_dense_stream_work work) -> std::optional<uint64_t> {
        const auto device_work = pending_stream_work(work, request.allocated_ring);
        const auto commit_work = measured_commit ? pending_stream_work(work, commit.allocated_ring) : 0;
        if (device_work > request.available || commit_work > commit_available) {
            return std::nullopt;
        }
        return std::min(request.available - device_work, commit_available - commit_work);
    };

    const auto max_buffer = ggml_backend_buft_get_max_size(buft);
    const auto required_room = work_room(plan.work);
    if (!required_room) {
        return plan;
    }
    const auto limit = std::min({*required_room, uint64_t(request.resident_limit),
            request.packed ? uint64_t(max_buffer) : UINT64_MAX});
    std::vector<uint64_t> allocation;
    allocation.reserve(groups.size());
    for (const auto & group : groups) {
        uint64_t bytes = 0;
        for (const auto * tensor : group.tensors) {
            bytes = ssd::host::add(bytes, dense_tensor_bytes(buft, tensor));
        }
        allocation.push_back(bytes);
    }
    size_t resident = 0;
    while (resident < groups.size() && allocation[resident] <= max_buffer &&
            allocation[resident] <= limit - plan.allocation_bytes) {
        plan.allocation_bytes += size_t(allocation[resident++]);
    }

    const auto can_stream = [&](const llama_dense_group & group) {
        return group.stream.ring_bytes != 0 && group.stream.ring_bytes <= max_buffer;
    };
    // Keep the caller's group order. Give back as few groups as possible to
    // make some spilled group stream, then share that work across more groups.
    std::optional<uint64_t> stream_room;
    const auto consider = [&](const llama_dense_group & group) {
        const auto room = can_stream(group) ? work_room(max_stream_work(plan.work, group.stream)) : std::nullopt;
        if (room) {
            stream_room = std::max(stream_room.value_or(0), *room);
        }
    };
    for (size_t i = resident; i < groups.size(); ++i) {
        consider(groups[i]);
    }
    while (stream_room && resident > 0 && plan.allocation_bytes > *stream_room) {
        plan.allocation_bytes -= size_t(allocation[--resident]);
        consider(groups[resident]);
    }
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto & group = groups[i];
        if (i < resident) {
            plan.resident.insert(plan.resident.end(), group.tensors.begin(), group.tensors.end());
        } else if (can_stream(group)) {
            const auto work = max_stream_work(plan.work, group.stream);
            const auto room = work_room(work);
            if (room && plan.allocation_bytes <= *room) {
                plan.stream.insert(plan.stream.end(), group.tensors.begin(), group.tensors.end());
                plan.work = work;
            }
        }
    }
    plan.device_work_bytes = pending_stream_work(plan.work, request.allocated_ring);
    plan.streaming_available_bytes = *work_room(plan.work);
    plan.commit = request.commit;
    plan.commit.future_device = ssd::host::add(plan.commit.future_device, plan.work.workspace_bytes);
    plan.commit.required_ring = plan.work.ring_bytes;
    return plan;
}

llama_dense_residency_plan llama_dense_homes::admit(const llama_dense_admission & request) const {
    std::vector<llama_dense_group> groups;
    groups.reserve(order.size() - n_held);
    for (size_t i = n_held; i < order.size(); ++i) {
        groups.emplace_back();
        for (const auto & matrix : layers[order[i]].matrices) {
            groups.back().tensors.push_back(matrix.tensor);
        }
    }
    return admit(groups, ggml_backend_dev_buffer_type(dev), request);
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
    return request.host ? request.host->device_commit_room(request.future_device, request.required_ring,
        request.allocated_ring, request.host_margin) : std::nullopt;
}

bool llama_dense_homes::commit_fits(const llama_dense_commit_request & request, size_t bytes) {
    const auto room = commit_room(request);
    if (!room || bytes <= room->spare) { return true; }
    LLAMA_LOG_INFO("dense SSD placement: WDDM shared commit keeps the next %.2f MiB layer on SSD "
            "(%.2f MiB available for optional residency)\n", bytes / 1048576.0, room->spare / 1048576.0);
    return false;
}

size_t llama_dense_homes::hold(const llama_dense_residency_plan & plan, void * host,
        ssd::host::context_client * shared_room) {
    if (!dev) {
        return 0;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    size_t held = 0;
    while (n_held < order.size()) {
        layer & l = layers[order[n_held]];
        const size_t bytes = device_bytes(l);
        if (bytes > plan.allocation_bytes - held || !commit_fits(plan.commit, bytes)) {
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
