#include "vulkan-dense-transport.h"

#include "gpu/graph-lane.h"
#include "stream/transport-core.h"

#include <cstdio>

namespace ssd { namespace gpu {
namespace {

bool vk_plan_begin(void * p, const stream_item * items, size_t n_items,
        void * compute_stream, uint64_t * out_plan_barrier) noexcept {
    auto * vk = static_cast<vk_dense_stream *>(p);
    for (size_t i = 0; i < n_items; ++i) {
        if (!items[i].device_buffer) {
            return false;
        }
    }
    const uint64_t barrier_val = vk_dense_stream_record_release(vk, static_cast<ggml_backend_t>(compute_stream));
    if (barrier_val == 0) {
        return false;
    }
    if (out_plan_barrier) {
        *out_plan_barrier = barrier_val;
    }
    return true;
}

bool vk_plan_drop(void * p) noexcept {
    return vk_dense_stream_wait_all(static_cast<vk_dense_stream *>(p));
}

bool vk_plan_resync(void * p, size_t, void * compute_stream, uint64_t * out_plan_barrier) noexcept {
    auto * vk = static_cast<vk_dense_stream *>(p);
    if (!vk_dense_stream_wait_all(vk)) {
        return false;
    }
    const uint64_t barrier_val = vk_dense_stream_record_release(vk, static_cast<ggml_backend_t>(compute_stream));
    if (barrier_val == 0) {
        return false;
    }
    if (out_plan_barrier) {
        *out_plan_barrier = barrier_val;
    }
    return true;
}

bool vk_is_pinned_host(void * p, const void * host, size_t bytes) noexcept {
    return vk_dense_stream_is_pinned_host(static_cast<vk_dense_stream *>(p), host, bytes);
}

bool vk_stage_alloc(void * p, ssd::host::context_client * host,
        size_t n_slots, size_t slot_bytes, size_t align, void ** out_slot_ptrs) noexcept {
    return vk_dense_stream_stage_alloc(static_cast<vk_dense_stream *>(p), host, n_slots, slot_bytes, align, out_slot_ptrs);
}

bool vk_stage_free(void * p) noexcept {
    vk_dense_stream_stage_free(static_cast<vk_dense_stream *>(p));
    return true;
}

bool vk_wait_stage_slot(void * p, size_t, uint64_t slot_token) noexcept {
    return vk_dense_stream_wait_ready_value(static_cast<vk_dense_stream *>(p), slot_token);
}

bool vk_copy_host_async(void * p, size_t, const stream_item & item,
        int64_t, uint64_t wait_release_token, uint64_t * out_ready_token) noexcept {
    return vk_dense_stream_copy_pinned_async(
        static_cast<vk_dense_stream *>(p),
        item.host,
        static_cast<ggml_backend_buffer_t>(item.device_buffer),
        item.device_offset,
        item.bytes,
        wait_release_token,
        out_ready_token);
}

bool vk_copy_stage_chunk(void * p, size_t, const stream_item & item,
        size_t slot_idx, size_t slot_offset, size_t dst_offset_in_item, size_t bytes,
        bool, int64_t, uint64_t wait_release_token,
        uint64_t * in_out_ready_token, uint64_t * out_slot_token) noexcept {
    uint64_t ready_val = in_out_ready_token ? *in_out_ready_token : 0;
    if (!vk_dense_stream_copy_stage_async(
            static_cast<vk_dense_stream *>(p),
            slot_idx,
            slot_offset,
            static_cast<ggml_backend_buffer_t>(item.device_buffer),
            item.device_offset + dst_offset_in_item,
            bytes,
            wait_release_token,
            &ready_val)) {
        return false;
    }
    if (in_out_ready_token) {
        *in_out_ready_token = ready_val;
    }
    if (out_slot_token) {
        *out_slot_token = ready_val;
    }
    return true;
}

bool vk_wait_ready(void * p, size_t, uint64_t ready_token, void * compute_stream) noexcept {
    return vk_dense_stream_wait_ready(
        static_cast<vk_dense_stream *>(p),
        static_cast<ggml_backend_t>(compute_stream),
        ready_token);
}

bool vk_record_release(void * p, size_t, void * compute_stream, uint64_t * out_release_token) noexcept {
    const uint64_t rel_val = vk_dense_stream_record_release(
        static_cast<vk_dense_stream *>(p),
        static_cast<ggml_backend_t>(compute_stream));
    if (rel_val == 0) {
        return false;
    }
    if (out_release_token) {
        *out_release_token = rel_val;
    }
    return true;
}

void vk_destroy_backend(void * p) noexcept {
    vk_dense_stream_destroy(static_cast<vk_dense_stream *>(p));
}

const stream_transport_ops vk_ops = {
    /* .log_prefix          = */ "[ssd.transport.vk]",
    /* .stage_unpinned_host = */ true,
    /* .bind_thread         = */ nullptr,
    /* .destroy_backend     = */ vk_destroy_backend,
    /* .plan_begin          = */ vk_plan_begin,
    /* .plan_drop           = */ vk_plan_drop,
    /* .plan_resync         = */ vk_plan_resync,
    /* .is_pinned_host      = */ vk_is_pinned_host,
    /* .stage_alloc         = */ vk_stage_alloc,
    /* .stage_free          = */ vk_stage_free,
    /* .wait_stage_slot     = */ vk_wait_stage_slot,
    /* .copy_host_async     = */ vk_copy_host_async,
    /* .copy_stage_chunk    = */ vk_copy_stage_chunk,
    /* .finish_staged_item  = */ nullptr,
    /* .wait_ready          = */ vk_wait_ready,
    /* .record_release      = */ vk_record_release,
};

void * create(const runtime_services * services, int device, char * error, size_t size) noexcept {
    if (!services || device < 0) {
        if (error && size) {
            std::snprintf(error, size, "invalid context transport services");
        }
        return nullptr;
    }
    vk_dense_stream * vk_stream = vk_dense_stream_create(device);
    if (!vk_stream) {
        if (error && size) {
            std::snprintf(error, size, "Vulkan dense stream creation failed");
        }
        return nullptr;
    }
    return stream_transport_create(services, &vk_ops, vk_stream, error, size);
}

void * alloc_ring(void * compute_stream, size_t bytes) noexcept {
    return vk_dense_stream_alloc_ring_buffer(static_cast<ggml_backend_t>(compute_stream), bytes);
}

bool vk_uma_plan_begin(void * p, const stream_item * items, size_t n_items,
        void * compute_stream, uint64_t * out_plan_barrier) noexcept {
    auto * vk = static_cast<vk_dense_stream *>(p);
    for (size_t i = 0; i < n_items; ++i) {
        if (!vk_dense_stream_buffer_is_host_direct(
                vk, static_cast<ggml_backend_buffer_t>(items[i].device_buffer),
                items[i].device_offset, items[i].bytes)) {
            return false;
        }
    }
    const uint64_t barrier_val = vk_dense_stream_record_release(vk, static_cast<ggml_backend_t>(compute_stream));
    if (barrier_val == 0) {
        return false;
    }
    if (out_plan_barrier) {
        *out_plan_barrier = barrier_val;
    }
    return true;
}

bool vk_uma_stage_alloc(void * p, ssd::host::context_client * host,
        size_t n_slots, size_t slot_bytes, size_t align, void ** out_slot_ptrs) noexcept {
    return vk_dense_stream_stage_alloc_uma(static_cast<vk_dense_stream *>(p), host, n_slots, slot_bytes, align, out_slot_ptrs);
}

bool vk_uma_wait_stage_slot(void *, size_t, uint64_t) noexcept {
    return true;
}

bool vk_uma_copy_host_direct(void * p, size_t, const stream_item & item,
        int64_t, uint64_t wait_release_token, uint64_t * out_ready_token) noexcept {
    if (!vk_dense_stream_copy_host_direct(
            static_cast<vk_dense_stream *>(p),
            item.host,
            static_cast<ggml_backend_buffer_t>(item.device_buffer),
            item.device_offset,
            item.bytes,
            wait_release_token)) {
        return false;
    }
    if (out_ready_token) {
        *out_ready_token = 1;
    }
    return true;
}

bool vk_uma_copy_stage_chunk(void * p, size_t, const stream_item & item,
        size_t slot_idx, size_t slot_offset, size_t dst_offset_in_item, size_t bytes,
        bool first_chunk, int64_t, uint64_t wait_release_token,
        uint64_t * in_out_ready_token, uint64_t * out_slot_token) noexcept {
    if (!vk_dense_stream_copy_stage_direct(
            static_cast<vk_dense_stream *>(p),
            slot_idx,
            slot_offset,
            static_cast<ggml_backend_buffer_t>(item.device_buffer),
            item.device_offset + dst_offset_in_item,
            bytes,
            first_chunk ? wait_release_token : 0)) {
        return false;
    }
    if (in_out_ready_token) {
        *in_out_ready_token = 1;
    }
    if (out_slot_token) {
        *out_slot_token = 0;
    }
    return true;
}

bool vk_uma_wait_ready(void *, size_t, uint64_t, void *) noexcept {
    // Host writes to HOST_COHERENT memory complete before stream_use returns, which happens-before
    // the subsequent vkQueueSubmit on compute_queue (Vulkan 1.2 section 7.9 host-write visibility).
    return true;
}

const stream_transport_ops vk_uma_ops = {
    /* .log_prefix          = */ "[ssd.transport.vk-uma]",
    /* .stage_unpinned_host = */ false,
    /* .bind_thread         = */ nullptr,
    /* .destroy_backend     = */ vk_destroy_backend,
    /* .plan_begin          = */ vk_uma_plan_begin,
    /* .plan_drop           = */ vk_plan_drop,
    /* .plan_resync         = */ vk_plan_resync,
    /* .is_pinned_host      = */ nullptr,
    /* .stage_alloc         = */ vk_uma_stage_alloc,
    /* .stage_free          = */ vk_stage_free,
    /* .wait_stage_slot     = */ vk_uma_wait_stage_slot,
    /* .copy_host_async     = */ vk_uma_copy_host_direct,
    /* .copy_stage_chunk    = */ vk_uma_copy_stage_chunk,
    /* .finish_staged_item  = */ nullptr,
    /* .wait_ready          = */ vk_uma_wait_ready,
    /* .record_release      = */ vk_record_release,
};

void * create_uma(const runtime_services * services, int ordinal, char * error, size_t size) noexcept {
    if (!services || ordinal < 0) {
        if (error && size) {
            std::snprintf(error, size, "invalid context transport services");
        }
        return nullptr;
    }
    ggml_backend_dev_t dev = graph_lane_device(ordinal);
    vk_dense_stream * vk_stream = vk_dense_stream_create_uma(dev);
    if (!vk_stream) {
        if (error && size) {
            std::snprintf(error, size, "Vulkan UMA dense stream creation failed");
        }
        return nullptr;
    }
    return stream_transport_create(services, &vk_uma_ops, vk_stream, error, size);
}

void * alloc_uma_ring(void * compute_stream, size_t bytes) noexcept {
    return vk_dense_stream_alloc_uma_ring_buffer(static_cast<ggml_backend_t>(compute_stream), bytes);
}

} // namespace

const transport_v2 * vulkan_dense_transport_v2() {
    static const transport_v2 api{
        3, sizeof(transport_v2), sizeof(runtime_services),
        create,
        stream_transport_quiesce,
        stream_transport_destroy,
        stream_transport_plan,
        stream_transport_use,
        stream_transport_release,
        stream_transport_files,
        alloc_ring,
    };
    return &api;
}

const transport_v2 * vulkan_uma_dense_transport_v2() {
    static const transport_v2 api{
        3, sizeof(transport_v2), sizeof(runtime_services),
        create_uma,
        stream_transport_quiesce,
        stream_transport_destroy,
        stream_transport_plan,
        stream_transport_use,
        stream_transport_release,
        stream_transport_files,
        alloc_uma_ring,
    };
    return &api;
}

}} // namespace ssd::gpu
