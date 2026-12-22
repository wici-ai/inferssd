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

}} // namespace ssd::gpu
