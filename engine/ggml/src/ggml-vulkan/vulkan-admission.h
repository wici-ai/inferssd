#pragma once

#include "ggml-backend.h"
#include "../ggml-ssd/gpu/vram-tier-api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ssd { namespace gpu {

// Full admission deficit on a Vulkan DEVICE_LOCAL heap under VK_EXT_memory_budget.
// Preserves any existing heap overage (`heap_usage > heap_budget`): releasing only the
// request size when usage already exceeds budget still leaves the heap over budget.
// Returns 0 iff `heap_usage <= heap_budget && need_bytes <= heap_budget - heap_usage`.
[[nodiscard]] inline size_t vk_heap_budget_deficit(
        uint64_t heap_budget,
        uint64_t heap_usage,
        size_t   need_bytes) noexcept {
    if (heap_usage <= heap_budget) {
        const uint64_t free_bytes = heap_budget - heap_usage;
        return uint64_t(need_bytes) > free_bytes
            ? static_cast<size_t>(std::min<uint64_t>(uint64_t(need_bytes) - free_bytes, SIZE_MAX))
            : 0;
    }
    const uint64_t overage = heap_usage - heap_budget;
    const uint64_t total = overage > UINT64_MAX - uint64_t(need_bytes)
        ? UINT64_MAX
        : overage + uint64_t(need_bytes);
    return static_cast<size_t>(std::min<uint64_t>(total, SIZE_MAX));
}

// Proactive reclaim deficit on a Vulkan DEVICE_LOCAL heap when an active elastic tier
// requests `headroom_bytes` left free after admitting `need_bytes`.
// Hard admission (`strict_budget`) still checks `vk_heap_budget_deficit(..., need_bytes)`
// without headroom so allocations that fit within `heap_budget` are never rejected once
// elastic blocks can no longer be reclaimed.
[[nodiscard]] inline size_t vk_heap_reclaim_deficit(
        uint64_t heap_budget,
        uint64_t heap_usage,
        size_t   need_bytes,
        size_t   headroom_bytes) noexcept {
    const size_t target = need_bytes > SIZE_MAX - headroom_bytes
        ? SIZE_MAX
        : need_bytes + headroom_bytes;
    return vk_heap_budget_deficit(heap_budget, heap_usage, target);
}

// Computes how many of `freed_bytes` just released by a reclaimer did NOT translate into
// increased primary-heap headroom because VK_EXT_memory_budget telemetry lagged vkFreeMemory:
// - Frozen telemetry: neither heapUsage nor heapBudget changed despite freeing bytes.
// - Budget-coupled lag (e.g. RADV BO cache): heapUsage dropped, but heapBudget dropped alongside
//   it because kernel VRAM usage still counts cached freed BOs, leaving (budget - usage) flat.
// Genuine concurrent allocations within the process raise or hold heapUsage while heapBudget
// stays unchanged, returning 0 so admission continues reclaiming for real new pressure.
[[nodiscard]] inline size_t vk_heap_uncredited_freed_bytes(
        uint64_t prev_budget,
        uint64_t prev_usage,
        uint64_t cur_budget,
        uint64_t cur_usage,
        size_t   freed_bytes) noexcept {
    if (freed_bytes == 0) {
        return 0;
    }
    if (cur_usage == prev_usage && cur_budget == prev_budget) {
        return freed_bytes;
    }
    if (cur_usage < prev_usage && cur_budget < prev_budget) {
        const uint64_t usage_drop  = prev_usage - cur_usage;
        const uint64_t budget_drop = prev_budget - cur_budget;
        const uint64_t coupled     = std::min<uint64_t>(usage_drop, budget_drop);
        return static_cast<size_t>(std::min<uint64_t>(coupled, uint64_t(freed_bytes)));
    }
    return 0;
}

// Effective heap budget after crediting `uncredited_freed` bytes already released on this heap
// that driver VK_EXT_memory_budget telemetry has not yet reflected in (heapBudget - heapUsage).
[[nodiscard]] inline uint64_t vk_heap_effective_budget(
        uint64_t heap_budget,
        size_t   uncredited_freed) noexcept {
    const uint64_t add = static_cast<uint64_t>(uncredited_freed);
    return heap_budget > UINT64_MAX - add ? UINT64_MAX : heap_budget + add;
}

// Reconciles previously uncredited freed bytes against fresh primary-heap (budget, usage)
// telemetry between calls:
// - Driver catch-up (cur_raw_free > prev_raw_free): retire the newly visible free bytes so
//   freed space is never double-counted.
// - Budget-coupled allocation consuming cached freed BOs (cur_usage > prev_usage and
//   cur_budget > prev_budget, e.g. RADV BO cache): retire min(usage_rise, budget_rise) so
//   genuine new allocations satisfied from cached BOs reduce effective free space accurately.
[[nodiscard]] inline size_t vk_heap_reconcile_uncredited_bytes(
        uint64_t prev_budget,
        uint64_t prev_usage,
        uint64_t cur_budget,
        uint64_t cur_usage,
        size_t   uncredited_bytes) noexcept {
    if (uncredited_bytes == 0) {
        return 0;
    }
    uint64_t retire = 0;
    const uint64_t prev_raw_free = prev_budget > prev_usage ? prev_budget - prev_usage : 0;
    const uint64_t cur_raw_free  = cur_budget > cur_usage ? cur_budget - cur_usage : 0;
    if (cur_raw_free > prev_raw_free) {
        retire += cur_raw_free - prev_raw_free;
    }
    if (cur_usage > prev_usage && cur_budget > prev_budget) {
        const uint64_t coupled_alloc = std::min<uint64_t>(
            cur_usage - prev_usage, cur_budget - prev_budget);
        retire = retire > UINT64_MAX - coupled_alloc ? UINT64_MAX : retire + coupled_alloc;
    }
    return retire >= uint64_t(uncredited_bytes)
        ? 0
        : uncredited_bytes - static_cast<size_t>(retire);
}

// Request size passed to the Vulkan OOM reclaimer callback.
// The callback deducts live free bytes (clamped at 0) and adds its low watermark:
// - when usage <= budget, pass need_bytes directly so live free space is not subtracted twice;
// - when usage > budget, live free is 0 so pass overage + need_bytes (= full deficit).
[[nodiscard]] inline size_t vk_reclaim_request_bytes(
        uint64_t heap_budget,
        uint64_t heap_usage,
        size_t   need_bytes) noexcept {
    if (heap_usage <= heap_budget) {
        return need_bytes;
    }
    return vk_heap_budget_deficit(heap_budget, heap_usage, need_bytes);
}

// Shortfall calculation inside the Vulkan OOM reclaimer callback for a given request size,
// live free bytes, low watermark reserve, and page alignment.
[[nodiscard]] inline size_t vk_reclaim_shortfall_bytes(
        size_t requested,
        size_t free_bytes,
        size_t reserve_bytes,
        size_t page_bytes = size_t(2) << 20) noexcept {
    size_t req_aligned = requested;
    if (page_bytes > 1) {
        if (requested > SIZE_MAX - (page_bytes - 1)) {
            req_aligned = SIZE_MAX;
        } else {
            req_aligned = ((requested + page_bytes - 1) / page_bytes) * page_bytes;
        }
    }
    const size_t need = req_aligned > SIZE_MAX - reserve_bytes ? SIZE_MAX : req_aligned + reserve_bytes;
    return need > free_bytes ? need - free_bytes : 0;
}

struct vk_prefill_input_requirement {
    bool   possible  = true; // false when neither GPU-gather nor CPU-input path fits buft_max_size
    size_t min_bytes = 0;    // minimum mandatory device bytes needed by the input path
};

// Minimum mandatory remaining device bytes for the Vulkan prefill pass's input path after
// work and output buffers succeed. Even when GPU gather is enabled (`need_cpu_in == false`),
// a successful pass still needs either `prefill_idx_buf + prefill_x_buf` or `prefill_in_buf`.
[[nodiscard]] inline vk_prefill_input_requirement vk_prefill_min_input_requirement(
        bool   gpu_gather_ok,
        int    ntokens,
        int    x_rows,
        size_t x_need,
        size_t idx_need,
        size_t in_need,
        size_t buft_max_size) noexcept {
    const bool can_use_x = gpu_gather_ok && ntokens <= x_rows &&
        (buft_max_size == 0 || (x_need <= buft_max_size && idx_need <= buft_max_size));
    const bool can_use_in = (buft_max_size == 0 || in_need <= buft_max_size);
    if (!can_use_x && !can_use_in) {
        return { false, 0 };
    }
    const size_t gather_need = idx_need > SIZE_MAX - x_need ? SIZE_MAX : idx_need + x_need;
    if (can_use_x && can_use_in) {
        return { true, std::min(gather_need, in_need) };
    }
    return { true, can_use_x ? gather_need : in_need };
}

// Combine a failed Vulkan device buffer allocation's structured failure with the minimum
// remaining mandatory pass bytes. Leaves unmeasured failures ineligible for KV conversion.
[[nodiscard]] inline ssd_reserve_failure vk_prefill_pass_failure(
        const ggml_backend_alloc_failure_info & alloc_fail,
        bool   have_alloc_fail,
        bool   remaining_possible,
        size_t remaining_mandatory_bytes) noexcept {
    if (!have_alloc_fail) {
        return { SSD_RESERVE_FAIL_RESOURCE, false, 0, false };
    }
    if (!alloc_fail.is_memory_pressure || !remaining_possible) {
        return { SSD_RESERVE_FAIL_OTHER, false, 0, alloc_fail.host_pool };
    }
    if (!alloc_fail.host_pool && alloc_fail.has_deficit && alloc_fail.deficit_bytes > 0) {
        const size_t full = alloc_fail.deficit_bytes > SIZE_MAX - remaining_mandatory_bytes
            ? SIZE_MAX
            : alloc_fail.deficit_bytes + remaining_mandatory_bytes;
        return { SSD_RESERVE_FAIL_RESOURCE, true, uint64_t(full), false };
    }
    return { SSD_RESERVE_FAIL_RESOURCE, false, 0, alloc_fail.host_pool };
}

struct vk_prefill_mandatory_spec {
    bool   gpu_gather_ok = false;
    int    ntokens       = 0;
    int    x_rows        = 0;
    size_t work_need     = 0;
    size_t out_need      = 0;
    size_t x_need        = 0;
    size_t idx_need      = 0;
    size_t in_need       = 0;
    size_t buft_max_size = 0;
};

template <typename BufT>
struct vk_prefill_mandatory_allocs {
    BufT work = {};
    BufT out  = {};
    BufT x    = {};
    BufT idx  = {};
    BufT in   = {};
};

// Allocate all mandatory Vulkan prefill pass buffers (`work`, `out`, and the complete input path
// `x + idx` or `in`) BEFORE any best-effort metadata buffers (`w`, `norm`, `acc`, `transient`).
// If GPU gather (`x + idx`) partially allocates `x` and then fails on `idx`, `x` is immediately
// freed before trying the CPU-gathered `in` buffer, guaranteeing the exact byte minimum reported
// by `vk_prefill_min_input_requirement` is attainable.
template <typename BufT, typename AllocFn, typename FreeFn, typename LastFailFn>
[[nodiscard]] inline bool vk_reserve_prefill_mandatory_buffers(
        const vk_prefill_mandatory_spec &   spec,
        AllocFn &&                          alloc_fn,
        FreeFn &&                           free_fn,
        LastFailFn &&                       last_fail_fn,
        vk_prefill_mandatory_allocs<BufT> & out_bufs,
        ssd_reserve_failure &               out_fail,
        bool *                              out_failed_input = nullptr) {
    out_bufs = {};
    out_fail = {};
    if (out_failed_input) {
        *out_failed_input = false;
    }

    const auto input_req = vk_prefill_min_input_requirement(
        spec.gpu_gather_ok, spec.ntokens, spec.x_rows,
        spec.x_need, spec.idx_need, spec.in_need, spec.buft_max_size);
    const bool out_possible = (spec.buft_max_size == 0 || spec.out_need <= spec.buft_max_size);

    auto capture_fail = [&](bool remaining_possible, size_t remaining_mandatory_bytes) -> ssd_reserve_failure {
        ggml_backend_alloc_failure_info info = {};
        const bool have_info = last_fail_fn(&info);
        return vk_prefill_pass_failure(info, have_info, remaining_possible, remaining_mandatory_bytes);
    };

    auto rollback_all = [&]() {
        if (out_bufs.in)   { free_fn(out_bufs.in);   out_bufs.in   = {}; }
        if (out_bufs.idx)  { free_fn(out_bufs.idx);  out_bufs.idx  = {}; }
        if (out_bufs.x)    { free_fn(out_bufs.x);    out_bufs.x    = {}; }
        if (out_bufs.out)  { free_fn(out_bufs.out);  out_bufs.out  = {}; }
        if (out_bufs.work) { free_fn(out_bufs.work); out_bufs.work = {}; }
    };

    out_bufs.work = alloc_fn(spec.work_need);
    if (!out_bufs.work) {
        const size_t rem = spec.out_need > SIZE_MAX - input_req.min_bytes
            ? SIZE_MAX
            : spec.out_need + input_req.min_bytes;
        out_fail = capture_fail(out_possible && input_req.possible, rem);
        rollback_all();
        return false;
    }

    out_bufs.out = alloc_fn(spec.out_need);
    if (!out_bufs.out) {
        out_fail = capture_fail(input_req.possible, input_req.min_bytes);
        rollback_all();
        return false;
    }

    const bool can_gather_only = spec.gpu_gather_ok && spec.ntokens <= spec.x_rows &&
        (spec.buft_max_size == 0 || (spec.x_need <= spec.buft_max_size && spec.idx_need <= spec.buft_max_size));

    bool has_gather_fail = false;
    ssd_reserve_failure gather_fail = {};
    if (can_gather_only) {
        out_bufs.x = alloc_fn(spec.x_need);
        if (out_bufs.x) {
            out_bufs.idx = alloc_fn(spec.idx_need);
            if (out_bufs.idx) {
                return true;
            }
            gather_fail = capture_fail(true, 0);
            has_gather_fail = true;
            // Release x before falling back to in_buf so gather never steals space from CPU input.
            free_fn(out_bufs.x);
            out_bufs.x = {};
        } else {
            gather_fail = capture_fail(true, spec.idx_need);
            has_gather_fail = true;
        }
    }

    out_bufs.in = alloc_fn(spec.in_need);
    if (out_bufs.in) {
        return true;
    }

    const bool in_possible = (spec.buft_max_size == 0 || spec.in_need <= spec.buft_max_size);
    const ssd_reserve_failure in_fail = capture_fail(in_possible, 0);
    const auto is_measured_dev = [](const ssd_reserve_failure & f) {
        return f.cause == SSD_RESERVE_FAIL_RESOURCE && !f.host_pool && f.has_deficit && f.deficit_bytes > 0;
    };
    if (has_gather_fail && is_measured_dev(gather_fail) && is_measured_dev(in_fail)) {
        out_fail = gather_fail.deficit_bytes <= in_fail.deficit_bytes ? gather_fail : in_fail;
    } else if (is_measured_dev(in_fail)) {
        out_fail = in_fail;
    } else if (has_gather_fail && is_measured_dev(gather_fail)) {
        out_fail = gather_fail;
    } else {
        out_fail = in_fail;
    }
    if (out_failed_input) {
        *out_failed_input = true;
    }
    rollback_all();
    return false;
}

// Bounded synchronous staging buffer cap (16 MiB, matching the engine's bounded staging chunk size
// so unpinned host<->device transfers saturate DMA without monolithic host-visible allocations)
// and OS page floor (4 KiB) for OOM step-down under tight shared/device memory pressure.
constexpr size_t kVkSyncStagingMaxBytes = size_t(16) << 20;
constexpr size_t kVkSyncStagingMinBytes = size_t(4) << 10;

// Ensures a synchronous staging buffer has capacity up to min(requested_size, kVkSyncStagingMaxBytes,
// max_alloc_size) without destroying any already-allocated staging buffer before a larger replacement
// succeeds. When growth OOMs (try_alloc returns false), halves the candidate size down to
// kVkSyncStagingMinBytes; if nothing larger than current_size fits, reuses current_size (> 0).
template <typename TryAllocFn>
[[nodiscard]] inline bool vk_ensure_sync_staging_capacity(
        size_t       current_size,
        size_t       requested_size,
        size_t       max_alloc_size,
        TryAllocFn && try_alloc) {
    if (requested_size == 0) {
        return true;
    }
    size_t cap = kVkSyncStagingMaxBytes;
    if (max_alloc_size > 0) {
        cap = std::min(cap, max_alloc_size);
    }
    const size_t target = std::min(requested_size, std::max<size_t>(cap, size_t(1)));
    if (current_size >= target) {
        return true;
    }
    const size_t floor = std::min(target, kVkSyncStagingMinBytes);
    size_t attempt = target;
    while (attempt > current_size) {
        if (try_alloc(attempt)) {
            return true;
        }
        if (attempt <= floor) {
            break;
        }
        const size_t next = std::max(floor, attempt / 2);
        if (next >= attempt) {
            break;
        }
        attempt = next;
    }
    return current_size > 0;
}

// Splits a 1D or 2D host<->device transfer into chunks bounded by `staging_size`.
// Invokes `fn(dst_off, src_off, chunk_width, chunk_rows)` where `dst_off` is dense packed byte
// offset (pitch == width), `src_off` is strided source byte offset (pitch == spitch), and
// `chunk_width * chunk_rows <= staging_size`.
template <typename ChunkFn>
inline void vk_for_each_2d_staging_chunk(
        size_t    width,
        size_t    height,
        size_t    spitch,
        size_t    staging_size,
        ChunkFn && fn) {
    if (width == 0 || height == 0 || staging_size == 0) {
        return;
    }
    if (height == 1 || width == spitch) {
        const size_t total = width * height;
        for (size_t off = 0; off < total; ) {
            const size_t chunk = std::min(total - off, staging_size);
            fn(off, off, chunk, size_t(1));
            off += chunk;
        }
        return;
    }
    if (staging_size >= width) {
        const size_t rows_per_chunk = std::max<size_t>(1, staging_size / width);
        for (size_t row = 0; row < height; ) {
            const size_t rows = std::min(height - row, rows_per_chunk);
            fn(row * width, row * spitch, width, rows);
            row += rows;
        }
        return;
    }
    for (size_t row = 0; row < height; ++row) {
        for (size_t col = 0; col < width; ) {
            const size_t chunk = std::min(width - col, staging_size);
            fn(row * width + col, row * spitch + col, chunk, size_t(1));
            col += chunk;
        }
    }
}

}} // namespace ssd::gpu
