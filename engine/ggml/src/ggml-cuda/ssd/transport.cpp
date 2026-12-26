#include "ggml-ssd/gpu/transport.h"
#include "host/arbiter.h"
#include "stream/transport-core.h"
#include "backend-functions.h"
#include "ggml-cuda.h"
#include "gpu-runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

namespace {

struct cuda_transport_ctx {
    int device = 0;
    cudaStream_t copy = nullptr;
    struct item_events {
        cudaEvent_t ready = nullptr;
        cudaEvent_t released = nullptr;
    };
    std::vector<item_events> items;

    void * stage_block = nullptr;
    std::vector<char *> stage_ptrs;
    std::vector<cudaEvent_t> stage_events;
};

bool cuda_bind_thread(void * p) noexcept {
    return cudaSetDevice(static_cast<cuda_transport_ctx *>(p)->device) == cudaSuccess;
}

bool cuda_plan_drop(void * p) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    bool ok = true;
    if (ctx.copy && cudaStreamSynchronize(ctx.copy) != cudaSuccess) {
        ok = false;
    }
    for (auto & ev : ctx.items) {
        if (ev.ready && cudaEventDestroy(ev.ready) != cudaSuccess) {
            ok = false;
        }
        if (ev.released && cudaEventDestroy(ev.released) != cudaSuccess) {
            ok = false;
        }
    }
    ctx.items.clear();
    return ok;
}

bool cuda_plan_begin(void * p, const ssd::gpu::stream_item *, size_t n_items,
        void * compute_stream, uint64_t * out_plan_barrier) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    if (out_plan_barrier) {
        *out_plan_barrier = 0;
    }
    if (!ctx.copy && cudaStreamCreateWithFlags(&ctx.copy, cudaStreamNonBlocking) != cudaSuccess) {
        ctx.copy = nullptr;
        return false;
    }
    cudaEvent_t barrier = nullptr;
    if (cudaEventCreateWithFlags(&barrier, cudaEventDisableTiming) != cudaSuccess) {
        return false;
    }
    const bool waited = cudaEventRecord(barrier, reinterpret_cast<cudaStream_t>(compute_stream)) == cudaSuccess &&
        cudaStreamWaitEvent(ctx.copy, barrier, 0) == cudaSuccess;
    if (cudaEventDestroy(barrier) != cudaSuccess || !waited) {
        return false;
    }
    try {
        ctx.items.resize(n_items);
    } catch (...) {
        return false;
    }
    for (size_t i = 0; i < n_items; ++i) {
        if (cudaEventCreateWithFlags(&ctx.items[i].ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ctx.items[i].released, cudaEventDisableTiming) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool cuda_plan_resync(void * p, size_t item_index, void * compute_stream, uint64_t * out_plan_barrier) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    if (out_plan_barrier) {
        *out_plan_barrier = 0;
    }
    if (ctx.copy && cudaStreamSynchronize(ctx.copy) != cudaSuccess) {
        return false;
    }
    if (item_index >= ctx.items.size()) {
        return false;
    }
    cudaEvent_t barrier = ctx.items[item_index].released;
    return cudaEventRecord(barrier, reinterpret_cast<cudaStream_t>(compute_stream)) == cudaSuccess &&
        cudaStreamWaitEvent(ctx.copy, barrier, 0) == cudaSuccess;
}

bool cuda_stage_free(void * p) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    bool ok = true;
    for (cudaEvent_t ev : ctx.stage_events) {
        if (ev && cudaEventDestroy(ev) != cudaSuccess) {
            ok = false;
        }
    }
    ctx.stage_events.clear();
    ctx.stage_ptrs.clear();
    if (ctx.stage_block && cudaFreeHost(ctx.stage_block) != cudaSuccess) {
        ok = false;
    }
    ctx.stage_block = nullptr;
    return ok;
}

bool cuda_stage_alloc(void * p, ssd::host::context_client * host,
        size_t n_slots, size_t slot_bytes, size_t align, void ** out_slot_ptrs) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    if (!host || n_slots == 0 || slot_bytes == 0 || align == 0 || !out_slot_ptrs) {
        return false;
    }
    const size_t bytes = slot_bytes * n_slots + align;
    auto ticket = ssd::gpu::stream_transport_admit_stage(host, bytes);
    if (!ticket) {
        return false;
    }
    (void) ggml_cuda_admit_host_alloc(bytes); // unified memory: the reserve first, as for device memory
    if (cudaHostAlloc(&ctx.stage_block, bytes, cudaHostAllocDefault) != cudaSuccess) {
        ctx.stage_block = nullptr;
        return false;
    }
    char * first = static_cast<char *>(ctx.stage_block) +
        (align - reinterpret_cast<uintptr_t>(ctx.stage_block) % align) % align;
    try {
        ctx.stage_ptrs.resize(n_slots);
        ctx.stage_events.assign(n_slots, nullptr);
    } catch (...) {
        (void) cuda_stage_free(p);
        return false;
    }
    for (size_t i = 0; i < n_slots; ++i) {
        ctx.stage_ptrs[i] = first + i * slot_bytes;
        out_slot_ptrs[i] = ctx.stage_ptrs[i];
        if (cudaEventCreateWithFlags(&ctx.stage_events[i], cudaEventDisableTiming) != cudaSuccess) {
            (void) cuda_stage_free(p);
            return false;
        }
    }
    std::memset(first, 0, slot_bytes * n_slots);
    ticket.commit();
    return true;
}

bool cuda_wait_stage_slot(void * p, size_t slot_idx, uint64_t) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    return slot_idx < ctx.stage_events.size() && cudaEventSynchronize(ctx.stage_events[slot_idx]) == cudaSuccess;
}

bool cuda_copy_host_async(void * p, size_t item_index, const ssd::gpu::stream_item & item,
        int64_t wait_release_item, uint64_t, uint64_t * out_ready_token) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    if (wait_release_item >= 0 &&
            ggml_cuda_stream_wait_event_capture_safe(ctx.copy, ctx.items[size_t(wait_release_item)].released) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpyAsync(item.device, item.host, item.bytes, cudaMemcpyHostToDevice, ctx.copy) != cudaSuccess ||
            cudaEventRecord(ctx.items[item_index].ready, ctx.copy) != cudaSuccess) {
        return false;
    }
    if (out_ready_token) {
        *out_ready_token = 1;
    }
    return true;
}

bool cuda_copy_stage_chunk(void * p, size_t, const ssd::gpu::stream_item & item,
        size_t slot_idx, size_t slot_offset, size_t dst_offset_in_item, size_t bytes,
        bool first_chunk, int64_t wait_release_item, uint64_t,
        uint64_t *, uint64_t * out_slot_token) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    if (first_chunk && wait_release_item >= 0 &&
            ggml_cuda_stream_wait_event_capture_safe(ctx.copy, ctx.items[size_t(wait_release_item)].released) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpyAsync(static_cast<char *>(item.device) + dst_offset_in_item,
                        ctx.stage_ptrs[slot_idx] + slot_offset, bytes,
                        cudaMemcpyHostToDevice, ctx.copy) != cudaSuccess ||
            cudaEventRecord(ctx.stage_events[slot_idx], ctx.copy) != cudaSuccess) {
        return false;
    }
    if (out_slot_token) {
        *out_slot_token = 1;
    }
    return true;
}

bool cuda_finish_staged_item(void * p, size_t item_index, uint64_t * in_out_ready_token) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    if (cudaEventRecord(ctx.items[item_index].ready, ctx.copy) != cudaSuccess) {
        return false;
    }
    if (in_out_ready_token) {
        *in_out_ready_token = 1;
    }
    return true;
}

bool cuda_wait_ready(void * p, size_t item_index, uint64_t, void * compute_stream) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    return cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(compute_stream), ctx.items[item_index].ready, 0) == cudaSuccess;
}

bool cuda_record_release(void * p, size_t item_index, void * compute_stream, uint64_t * out_release_token) noexcept {
    auto & ctx = *static_cast<cuda_transport_ctx *>(p);
    if (cudaEventRecord(ctx.items[item_index].released, reinterpret_cast<cudaStream_t>(compute_stream)) != cudaSuccess) {
        return false;
    }
    if (out_release_token) {
        *out_release_token = 1;
    }
    return true;
}

void cuda_destroy_backend(void * p) noexcept {
    auto * ctx = static_cast<cuda_transport_ctx *>(p);
    if (!ctx) {
        return;
    }
    if (ctx->copy && cudaStreamDestroy(ctx->copy) != cudaSuccess) {
        std::fprintf(stderr, "[ssd.transport] cannot drain owned work: stream release\n");
        std::abort();
    }
    ctx->copy = nullptr;
    delete ctx;
}

const ssd::gpu::stream_transport_ops cuda_ops = {
    /* .log_prefix          = */ "[ssd.transport]",
    /* .stage_unpinned_host = */ false,
    /* .bind_thread         = */ cuda_bind_thread,
    /* .destroy_backend     = */ cuda_destroy_backend,
    /* .plan_begin          = */ cuda_plan_begin,
    /* .plan_drop           = */ cuda_plan_drop,
    /* .plan_resync         = */ cuda_plan_resync,
    /* .is_pinned_host      = */ nullptr,
    /* .stage_alloc         = */ cuda_stage_alloc,
    /* .stage_free          = */ cuda_stage_free,
    /* .wait_stage_slot     = */ cuda_wait_stage_slot,
    /* .copy_host_async     = */ cuda_copy_host_async,
    /* .copy_stage_chunk    = */ cuda_copy_stage_chunk,
    /* .finish_staged_item  = */ cuda_finish_staged_item,
    /* .wait_ready          = */ cuda_wait_ready,
    /* .record_release      = */ cuda_record_release,
};

void * create(const ssd::runtime_services * services, int device, char * error, size_t size) noexcept {
    if (!services || device < 0) {
        if (error && size) {
            std::snprintf(error, size, "invalid context transport services");
        }
        return nullptr;
    }
    auto * ctx = new (std::nothrow) cuda_transport_ctx();
    if (!ctx) {
        if (error && size) {
            std::snprintf(error, size, "CUDA transport allocation failed");
        }
        return nullptr;
    }
    ctx->device = device;
    return ssd::gpu::stream_transport_create(services, &cuda_ops, ctx, error, size);
}

} // namespace

extern "C" const ssd::gpu::transport_v2 * ggml_backend_cuda_ssd_transport_v2();
extern "C" const ssd::gpu::transport_v2 * ggml_backend_cuda_ssd_transport_v2() {
    static const ssd::gpu::transport_v2 api{
        3, sizeof(ssd::gpu::transport_v2), sizeof(ssd::runtime_services),
        create,
        ssd::gpu::stream_transport_quiesce,
        ssd::gpu::stream_transport_destroy,
        ssd::gpu::stream_transport_plan,
        ssd::gpu::stream_transport_use,
        ssd::gpu::stream_transport_release,
        ssd::gpu::stream_transport_files,
    };
    return &api;
}
