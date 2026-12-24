#include "metal-dense-transport.h"

#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal-context.h"
#include "host/arbiter.h"
#include "stream/transport-core.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

namespace ssd { namespace gpu {
namespace {

struct metal_transport_ctx {
    ggml_metal_device_t dev = nullptr;
    ggml_metal_event_t release_ev = nullptr;

    std::mutex release_mtx;
    uint64_t release_val = 0;

    void * stage_raw = nullptr;
    std::vector<char *> stage_ptrs;
    size_t stage_stride = 0;
};

bool metal_wait_release_locked_free(metal_transport_ctx & ctx, uint64_t token) noexcept {
    if (token == 0) {
        return true;
    }
    return ggml_metal_device_event_wait_value(ctx.dev, ctx.release_ev, token);
}

bool metal_record_release_impl(metal_transport_ctx & ctx, void * compute_stream, uint64_t * out_token) noexcept {
    auto * backend = static_cast<ggml_backend_t>(compute_stream);
    if (!backend || !ggml_backend_is_metal(backend)) {
        return false;
    }
    auto * mctx = static_cast<ggml_metal_t>(backend->context);
    if (!mctx) {
        return false;
    }
    std::lock_guard<std::mutex> lock(ctx.release_mtx);
    const uint64_t tok = ctx.release_val + 1;
    if (!ggml_metal_event_signal_value(mctx, ctx.release_ev, tok)) {
        return false;
    }
    ctx.release_val = tok;
    if (out_token) {
        *out_token = tok;
    }
    return true;
}

bool metal_wait_all(metal_transport_ctx & ctx) noexcept {
    uint64_t target = 0;
    {
        std::lock_guard<std::mutex> lock(ctx.release_mtx);
        target = ctx.release_val;
    }
    return metal_wait_release_locked_free(ctx, target);
}

bool metal_plan_begin(void * p, const stream_item * items, size_t n_items,
        void * compute_stream, uint64_t * out_plan_barrier) noexcept {
    auto & ctx = *static_cast<metal_transport_ctx *>(p);
    for (size_t i = 0; i < n_items; ++i) {
        if (!items[i].device || !items[i].device_buffer ||
                !metal_dense_stream_buffer_is_shared(static_cast<ggml_backend_buffer_t>(items[i].device_buffer))) {
            return false;
        }
    }
    return metal_record_release_impl(ctx, compute_stream, out_plan_barrier);
}

bool metal_plan_drop(void * p) noexcept {
    return metal_wait_all(*static_cast<metal_transport_ctx *>(p));
}

bool metal_plan_resync(void * p, size_t, void * compute_stream, uint64_t * out_plan_barrier) noexcept {
    auto & ctx = *static_cast<metal_transport_ctx *>(p);
    if (!metal_wait_all(ctx)) {
        return false;
    }
    return metal_record_release_impl(ctx, compute_stream, out_plan_barrier);
}

bool metal_stage_free(void * p) noexcept {
    auto & ctx = *static_cast<metal_transport_ctx *>(p);
    ctx.stage_ptrs.clear();
    if (ctx.stage_raw) {
        std::free(ctx.stage_raw);
        ctx.stage_raw = nullptr;
    }
    ctx.stage_stride = 0;
    return true;
}

bool metal_stage_alloc(void * p, ssd::host::context_client * host,
        size_t n_slots, size_t slot_bytes, size_t align, void ** out_slot_ptrs) noexcept {
    auto & ctx = *static_cast<metal_transport_ctx *>(p);
    if (!host || n_slots == 0 || slot_bytes == 0 || !out_slot_ptrs) {
        return false;
    }
    (void) metal_stage_free(p);
    const size_t eff_align = std::max<size_t>(align, 4096);
    const size_t stride = (slot_bytes + eff_align - 1) / eff_align * eff_align;
    if (stride > SIZE_MAX / n_slots) {
        return false;
    }
    const size_t total = stride * n_slots;
    auto ticket = ssd::gpu::stream_transport_admit_stage(host, total);
    if (!ticket) {
        return false;
    }
    void * raw = nullptr;
    if (posix_memalign(&raw, eff_align, total) != 0 || !raw) {
        return false;
    }
    std::memset(raw, 0, total);
    try {
        ctx.stage_ptrs.resize(n_slots);
    } catch (...) {
        std::free(raw);
        ticket.cancel();
        (void) host->note_known_memory_change();
        return false;
    }
    ticket.commit();
    ctx.stage_raw = raw;
    ctx.stage_stride = stride;
    for (size_t i = 0; i < n_slots; ++i) {
        ctx.stage_ptrs[i] = static_cast<char *>(raw) + i * stride;
        out_slot_ptrs[i] = ctx.stage_ptrs[i];
    }
    return true;
}

bool metal_wait_stage_slot(void *, size_t, uint64_t) noexcept {
    // Copies from staging slots into UMA shared memory finish synchronously in copy_stage_chunk.
    return true;
}

bool metal_copy_host_async(void * p, size_t, const stream_item & item,
        int64_t, uint64_t wait_release_token, uint64_t * out_ready_token) noexcept {
    auto & ctx = *static_cast<metal_transport_ctx *>(p);
    if (!item.device || (item.bytes > 0 && !item.host)) {
        return false;
    }
    if (!metal_wait_release_locked_free(ctx, wait_release_token)) {
        return false;
    }
    if (item.bytes > 0) {
        std::memcpy(item.device, item.host, item.bytes);
    }
    if (out_ready_token) {
        *out_ready_token = 1;
    }
    return true;
}

bool metal_copy_stage_chunk(void * p, size_t, const stream_item & item,
        size_t slot_idx, size_t slot_offset, size_t dst_offset_in_item, size_t bytes,
        bool first_chunk, int64_t, uint64_t wait_release_token,
        uint64_t * in_out_ready_token, uint64_t * out_slot_token) noexcept {
    auto & ctx = *static_cast<metal_transport_ctx *>(p);
    if (!item.device || slot_idx >= ctx.stage_ptrs.size() ||
            slot_offset + bytes > ctx.stage_stride ||
            dst_offset_in_item + bytes > item.bytes) {
        return false;
    }
    if (first_chunk && !metal_wait_release_locked_free(ctx, wait_release_token)) {
        return false;
    }
    if (bytes > 0) {
        std::memcpy(static_cast<char *>(item.device) + dst_offset_in_item,
                    ctx.stage_ptrs[slot_idx] + slot_offset,
                    bytes);
    }
    if (in_out_ready_token) {
        *in_out_ready_token = 1;
    }
    if (out_slot_token) {
        *out_slot_token = 0;
    }
    return true;
}

bool metal_wait_ready(void *, size_t, uint64_t, void *) noexcept {
    // Shared UMA CPU writes are complete before stream_use returns and before Metal commits compute.
    return true;
}

bool metal_record_release(void * p, size_t, void * compute_stream, uint64_t * out_release_token) noexcept {
    return metal_record_release_impl(*static_cast<metal_transport_ctx *>(p), compute_stream, out_release_token);
}

void metal_destroy_backend(void * p) noexcept {
    auto * ctx = static_cast<metal_transport_ctx *>(p);
    if (!ctx) {
        return;
    }
    (void) metal_wait_all(*ctx);
    (void) metal_stage_free(ctx);
    if (ctx->release_ev) {
        ggml_metal_device_event_free(ctx->dev, ctx->release_ev);
        ctx->release_ev = nullptr;
    }
    delete ctx;
}

const stream_transport_ops metal_ops = {
    /* .log_prefix          = */ "[ssd.transport.metal]",
    /* .stage_unpinned_host = */ false,
    /* .bind_thread         = */ nullptr,
    /* .destroy_backend     = */ metal_destroy_backend,
    /* .plan_begin          = */ metal_plan_begin,
    /* .plan_drop           = */ metal_plan_drop,
    /* .plan_resync         = */ metal_plan_resync,
    /* .is_pinned_host      = */ nullptr,
    /* .stage_alloc         = */ metal_stage_alloc,
    /* .stage_free          = */ metal_stage_free,
    /* .wait_stage_slot     = */ metal_wait_stage_slot,
    /* .copy_host_async     = */ metal_copy_host_async,
    /* .copy_stage_chunk    = */ metal_copy_stage_chunk,
    /* .finish_staged_item  = */ nullptr,
    /* .wait_ready          = */ metal_wait_ready,
    /* .record_release      = */ metal_record_release,
};

void * create(const runtime_services * services, int device, char * error, size_t size) noexcept {
    if (!services || device < 0) {
        if (error && size) {
            std::snprintf(error, size, "invalid context transport services");
        }
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_metal_reg();
    ggml_backend_dev_t dev = (reg && static_cast<size_t>(device) < ggml_backend_reg_dev_count(reg))
        ? ggml_backend_reg_dev_get(reg, static_cast<size_t>(device))
        : nullptr;
    ggml_metal_device_t mdev = dev ? static_cast<ggml_metal_device_t>(dev->context) : nullptr;
    const auto * props = mdev ? ggml_metal_device_get_props(mdev) : nullptr;
    if (!props || !props->has_unified_memory || !props->use_shared_buffers) {
        if (error && size) {
            std::snprintf(error, size, "Metal device does not support unified shared-memory dense streaming");
        }
        return nullptr;
    }
    auto * ctx = new (std::nothrow) metal_transport_ctx();
    if (!ctx) {
        if (error && size) {
            std::snprintf(error, size, "Metal transport allocation failed");
        }
        return nullptr;
    }
    ctx->dev = mdev;
    ctx->release_ev = ggml_metal_device_event_init(mdev);
    if (!ctx->release_ev) {
        delete ctx;
        if (error && size) {
            std::snprintf(error, size, "Metal shared event creation failed");
        }
        return nullptr;
    }
    return stream_transport_create(services, &metal_ops, ctx, error, size);
}

} // namespace

const transport_v2 * metal_dense_transport_v2() {
    static const transport_v2 api{
        3, sizeof(transport_v2), sizeof(runtime_services),
        create,
        stream_transport_quiesce,
        stream_transport_destroy,
        stream_transport_plan,
        stream_transport_use,
        stream_transport_release,
        stream_transport_files,
    };
    return &api;
}

}} // namespace ssd::gpu
