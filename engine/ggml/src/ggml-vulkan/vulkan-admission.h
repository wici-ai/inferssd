#pragma once

#include "ggml-backend.h"
#include "../ggml-ssd/gpu/vram-tier-api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace ssd { namespace gpu {

struct vk_heap_memory {
    size_t free_bytes  = 0;
    size_t total_bytes = 0;
};

// Per VK_EXT_memory_budget, heapBudget must not exceed heap.size, but some drivers
// (e.g. Windows WDDM iGPUs with dynamic shared memory) report heapBudget > heap.size.
// Apply the same bound to device reporting and admission, leaving usage intact so
// admission can still account for any overage.
[[nodiscard]] inline uint64_t vk_clamp_heap_budget(uint64_t heap_size, uint64_t heap_budget) noexcept {
    return std::min(heap_size, heap_budget);
}

// Keep free <= total so callers that reject impossible readings retain usable memory.
[[nodiscard]] inline vk_heap_memory vk_heap_memory_from_budget(
        uint64_t heap_size,
        bool     membudget_supported,
        uint64_t heap_budget,
        uint64_t heap_usage) noexcept {
    uint64_t free_u64 = heap_size;
    if (membudget_supported) {
        const uint64_t effective_budget = vk_clamp_heap_budget(heap_size, heap_budget);
        free_u64 = effective_budget > heap_usage ? effective_budget - heap_usage : 0;
    }
    return {
        static_cast<size_t>(std::min<uint64_t>(free_u64, SIZE_MAX)),
        static_cast<size_t>(std::min<uint64_t>(heap_size, SIZE_MAX)),
    };
}

// Accumulates a single heap's (free, total) into running totals with saturation,
// preserving 0 <= total_free <= total_bytes across multi-heap sums.
inline void vk_accumulate_heap_memory(
        size_t &              total_free,
        size_t &              total_bytes,
        const vk_heap_memory & heap) noexcept {
    total_bytes = heap.total_bytes > SIZE_MAX - total_bytes ? SIZE_MAX : total_bytes + heap.total_bytes;
    total_free  = heap.free_bytes  > SIZE_MAX - total_free  ? SIZE_MAX : total_free  + heap.free_bytes;
    if (total_free > total_bytes) {
        total_free = total_bytes;
    }
}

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

// Waits for driver VK_EXT_memory_budget telemetry to reflect recently freed primary-heap VRAM
// before issuing vkAllocateMemory. Drivers such as Linux AMDGPU/RADV finish freeing reclaimed
// DEVICE_LOCAL allocations asynchronously (VM page-table unmap + TTM delayed delete, typically
// ~5-15 ms); allocating immediately while raw free is still below need + headroom causes the
// kernel to silently spill the new DEVICE_LOCAL buffer into host GTT over PCIe.
// Polls up to `max_polls` steps until either raw free covers `need_bytes + headroom_bytes` or
// all `uncredited_bytes` have been reconciled into live telemetry.
// The sleep callback returns false when the allocation's deadline has expired.
// Returns the remaining uncredited bytes after settling.
template <typename QueryBudgetFn, typename SleepStepFn>
[[nodiscard]] inline size_t vk_settle_uncredited_reclaim(
        uint64_t &       budget_bytes,
        uint64_t &       usage_bytes,
        size_t           need_bytes,
        size_t           headroom_bytes,
        size_t           uncredited_bytes,
        size_t           max_polls,
        QueryBudgetFn && query_budget_fn,
        SleepStepFn &&   sleep_step_fn,
        size_t *         out_polls = nullptr) {
    if (out_polls) {
        *out_polls = 0;
    }
    size_t remaining = uncredited_bytes;
    for (size_t step = 0; step < max_polls && remaining > 0; ++step) {
        if (vk_heap_reclaim_deficit(budget_bytes, usage_bytes, need_bytes, headroom_bytes) == 0) {
            break;
        }
        if (!sleep_step_fn()) {
            break;
        }
        if (out_polls) {
            ++(*out_polls);
        }
        const uint64_t prev_budget = budget_bytes;
        const uint64_t prev_usage  = usage_bytes;
        uint64_t next_budget = 0;
        uint64_t next_usage  = 0;
        if (!query_budget_fn(next_budget, next_usage)) {
            break;
        }
        budget_bytes = next_budget;
        usage_bytes  = next_usage;
        remaining = vk_heap_reconcile_uncredited_bytes(
            prev_budget, prev_usage, budget_bytes, usage_bytes, remaining);
    }
    return remaining;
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
        size_t remaining_mandatory_bytes,
        bool   remaining_exact = true) noexcept {
    if (!have_alloc_fail) {
        return { SSD_RESERVE_FAIL_RESOURCE, false, 0, false };
    }
    if (!alloc_fail.is_memory_pressure || !remaining_possible) {
        return { SSD_RESERVE_FAIL_OTHER, false, 0, alloc_fail.host_pool };
    }
    if (!alloc_fail.host_pool && remaining_exact && alloc_fail.has_deficit && alloc_fail.deficit_bytes > 0) {
        const size_t full = alloc_fail.deficit_bytes > SIZE_MAX - remaining_mandatory_bytes
            ? SIZE_MAX
            : alloc_fail.deficit_bytes + remaining_mandatory_bytes;
        return { SSD_RESERVE_FAIL_RESOURCE, true, uint64_t(full), false };
    }
    return { SSD_RESERVE_FAIL_RESOURCE, false, 0, alloc_fail.host_pool };
}

// Tracks per-heap admission rejections during a single Vulkan buffer allocation so the
// reported exact deficit always belongs to the primary DEVICE_LOCAL heap (the only heap
// where KV compression frees memory). Never substitutes a smaller secondary/BAR heap's
// deficit, which would understate the primary heap's true shortfall when primary is already
// over budget.
struct vk_single_alloc_deficit_tracker {
    uint32_t primary_heap_idx       = UINT32_MAX;
    bool     primary_rejected       = false;
    size_t   primary_deficit_bytes  = 0;
    bool     any_unmeasured_failure = false;

    void note_device_local_budget_reject(uint32_t heap_idx, size_t admit_deficit) noexcept {
        if (admit_deficit == 0) {
            any_unmeasured_failure = true;
            return;
        }
        if (primary_heap_idx != UINT32_MAX && heap_idx == primary_heap_idx) {
            if (!primary_rejected || admit_deficit < primary_deficit_bytes) {
                primary_rejected      = true;
                primary_deficit_bytes = admit_deficit;
            }
        }
    }

    void note_unmeasured_failure() noexcept {
        any_unmeasured_failure = true;
    }

    [[nodiscard]] bool has_exact_primary_deficit() const noexcept {
        return primary_rejected && !any_unmeasured_failure && primary_deficit_bytes > 0;
    }

    [[nodiscard]] size_t exact_primary_deficit_bytes() const noexcept {
        return has_exact_primary_deficit() ? primary_deficit_bytes : 0;
    }
};

struct vk_prefill_mandatory_spec {
    bool   gpu_gather_ok    = false;
    int    ntokens          = 0;
    int    x_rows           = 0;
    size_t work_need        = 0;
    size_t out_need         = 0;
    size_t x_need           = 0;
    size_t idx_need         = 0;
    size_t in_need          = 0;
    size_t buft_max_size    = 0;
    size_t scratch_need     = 0;
    bool   scratch_possible = true;
    bool   scratch_exact    = true;
};

template <typename BufT>
struct vk_prefill_mandatory_allocs {
    BufT work = {};
    BufT out  = {};
    BufT x    = {};
    BufT idx  = {};
    BufT in   = {};
};

// Allocate all mandatory Vulkan prefill pass buffers (`work`, `out`, optional backend graph
// `scratch`, and the complete input path `x + idx` or `in`) BEFORE any best-effort metadata
// buffers (`w`, `norm`, `acc`, `transient`).
// Reserving backend graph scratch before the input path guarantees that an optional GPU-gather
// attempt (`x + idx`) can never crowd out mandatory backend scratch when the CPU-gathered `in`
// buffer is smaller, and releasing `x` before falling back to `in` keeps the exact minimum
// `work + out + scratch + min(x + idx, in)` attainable to the byte.
template <typename BufT, typename AllocFn, typename FreeFn, typename LastFailFn,
          typename ReserveScratchFn, typename ReleaseScratchFn, typename LastScratchFailFn,
          typename BufOnPrimaryFn, typename ScratchOnPrimaryFn>
[[nodiscard]] inline bool vk_reserve_prefill_mandatory_buffers(
        const vk_prefill_mandatory_spec &   spec,
        AllocFn &&                          alloc_fn,
        FreeFn &&                           free_fn,
        LastFailFn &&                       last_fail_fn,
        ReserveScratchFn &&                 reserve_scratch_fn,
        ReleaseScratchFn &&                 release_scratch_fn,
        LastScratchFailFn &&                last_scratch_fail_fn,
        BufOnPrimaryFn &&                   buf_on_primary_fn,
        ScratchOnPrimaryFn &&               scratch_on_primary_fn,
        vk_prefill_mandatory_allocs<BufT> & out_bufs,
        ssd_reserve_failure &               out_fail,
        bool *                              out_failed_input = nullptr,
        bool *                              out_failed_scratch = nullptr) {
    out_bufs = {};
    out_fail = {};
    if (out_failed_input) {
        *out_failed_input = false;
    }
    if (out_failed_scratch) {
        *out_failed_scratch = false;
    }

    const auto input_req = vk_prefill_min_input_requirement(
        spec.gpu_gather_ok, spec.ntokens, spec.x_rows,
        spec.x_need, spec.idx_need, spec.in_need, spec.buft_max_size);
    const bool out_possible = (spec.buft_max_size == 0 || spec.out_need <= spec.buft_max_size);
    bool all_prior_on_primary = true;

    auto capture_fail_with_scratch = [&](bool remaining_possible, size_t remaining_mandatory_bytes) -> ssd_reserve_failure {
        ggml_backend_alloc_failure_info info = {};
        const bool have_info = last_fail_fn(&info);
        const size_t total_rem = remaining_mandatory_bytes > SIZE_MAX - spec.scratch_need
            ? SIZE_MAX
            : remaining_mandatory_bytes + spec.scratch_need;
        return vk_prefill_pass_failure(
            info, have_info,
            remaining_possible && spec.scratch_possible,
            total_rem,
            all_prior_on_primary && spec.scratch_exact);
    };

    auto capture_fail_post_scratch = [&](bool remaining_possible, size_t remaining_mandatory_bytes,
                                         bool prior_on_primary) -> ssd_reserve_failure {
        ggml_backend_alloc_failure_info info = {};
        const bool have_info = last_fail_fn(&info);
        return vk_prefill_pass_failure(info, have_info, remaining_possible, remaining_mandatory_bytes, prior_on_primary);
    };

    bool scratch_reserved = false;
    auto rollback_all = [&]() {
        if (out_bufs.in)   { free_fn(out_bufs.in);   out_bufs.in   = {}; }
        if (out_bufs.idx)  { free_fn(out_bufs.idx);  out_bufs.idx  = {}; }
        if (out_bufs.x)    { free_fn(out_bufs.x);    out_bufs.x    = {}; }
        if (scratch_reserved) {
            release_scratch_fn();
            scratch_reserved = false;
        }
        if (out_bufs.out)  { free_fn(out_bufs.out);  out_bufs.out  = {}; }
        if (out_bufs.work) { free_fn(out_bufs.work); out_bufs.work = {}; }
    };

    out_bufs.work = alloc_fn(spec.work_need);
    if (!out_bufs.work) {
        const size_t rem = spec.out_need > SIZE_MAX - input_req.min_bytes
            ? SIZE_MAX
            : spec.out_need + input_req.min_bytes;
        out_fail = capture_fail_with_scratch(out_possible && input_req.possible, rem);
        rollback_all();
        return false;
    }
    if (!buf_on_primary_fn(out_bufs.work)) {
        all_prior_on_primary = false;
    }

    out_bufs.out = alloc_fn(spec.out_need);
    if (!out_bufs.out) {
        out_fail = capture_fail_with_scratch(input_req.possible, input_req.min_bytes);
        rollback_all();
        return false;
    }
    if (!buf_on_primary_fn(out_bufs.out)) {
        all_prior_on_primary = false;
    }

    if (!reserve_scratch_fn()) {
        ggml_backend_alloc_failure_info res_info = {};
        const bool have_res_info = last_scratch_fail_fn(&res_info);
        out_fail = vk_prefill_pass_failure(
            res_info, have_res_info, input_req.possible, input_req.min_bytes, all_prior_on_primary);
        if (out_failed_scratch) {
            *out_failed_scratch = true;
        }
        rollback_all();
        return false;
    }
    scratch_reserved = true;
    if (!scratch_on_primary_fn()) {
        all_prior_on_primary = false;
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
            const bool gather_on_primary = all_prior_on_primary && buf_on_primary_fn(out_bufs.x);
            gather_fail = capture_fail_post_scratch(true, 0, gather_on_primary);
            has_gather_fail = true;
            // Release x before falling back to in_buf so gather never steals space from CPU input.
            free_fn(out_bufs.x);
            out_bufs.x = {};
        } else {
            gather_fail = capture_fail_post_scratch(true, spec.idx_need, all_prior_on_primary);
            has_gather_fail = true;
        }
    }

    out_bufs.in = alloc_fn(spec.in_need);
    if (out_bufs.in) {
        return true;
    }

    const bool in_possible = (spec.buft_max_size == 0 || spec.in_need <= spec.buft_max_size);
    const ssd_reserve_failure in_fail = capture_fail_post_scratch(in_possible, 0, all_prior_on_primary);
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

template <typename BufT, typename AllocFn, typename FreeFn, typename LastFailFn,
          typename ReserveScratchFn, typename ReleaseScratchFn, typename LastScratchFailFn>
[[nodiscard]] inline bool vk_reserve_prefill_mandatory_buffers(
        const vk_prefill_mandatory_spec &   spec,
        AllocFn &&                          alloc_fn,
        FreeFn &&                           free_fn,
        LastFailFn &&                       last_fail_fn,
        ReserveScratchFn &&                 reserve_scratch_fn,
        ReleaseScratchFn &&                 release_scratch_fn,
        LastScratchFailFn &&                last_scratch_fail_fn,
        vk_prefill_mandatory_allocs<BufT> & out_bufs,
        ssd_reserve_failure &               out_fail,
        bool *                              out_failed_input = nullptr,
        bool *                              out_failed_scratch = nullptr) {
    return vk_reserve_prefill_mandatory_buffers(
        spec,
        std::forward<AllocFn>(alloc_fn),
        std::forward<FreeFn>(free_fn),
        std::forward<LastFailFn>(last_fail_fn),
        std::forward<ReserveScratchFn>(reserve_scratch_fn),
        std::forward<ReleaseScratchFn>(release_scratch_fn),
        std::forward<LastScratchFailFn>(last_scratch_fail_fn),
        [](const BufT &) { return true; },
        []() { return true; },
        out_bufs,
        out_fail,
        out_failed_input,
        out_failed_scratch);
}

template <typename BufT, typename AllocFn, typename FreeFn, typename LastFailFn>
[[nodiscard]] inline bool vk_reserve_prefill_mandatory_buffers(
        const vk_prefill_mandatory_spec &   spec,
        AllocFn &&                          alloc_fn,
        FreeFn &&                           free_fn,
        LastFailFn &&                       last_fail_fn,
        vk_prefill_mandatory_allocs<BufT> & out_bufs,
        ssd_reserve_failure &               out_fail,
        bool *                              out_failed_input = nullptr) {
    return vk_reserve_prefill_mandatory_buffers(
        spec,
        std::forward<AllocFn>(alloc_fn),
        std::forward<FreeFn>(free_fn),
        std::forward<LastFailFn>(last_fail_fn),
        []() { return true; },
        []() {},
        [](ggml_backend_alloc_failure_info *) { return false; },
        out_bufs,
        out_fail,
        out_failed_input);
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

// Validate a Vulkan preallocated scratch buffer against separate per-binding
// (maxStorageBufferRange) and total buffer / memory allocation limits
// (min(max_buffer_size, max_memory_allocation_size)).
// Double-buffered users such as Top-K bind one half at a time (bind_bytes < alloc_bytes),
// so a combined buffer exceeding maxStorageBufferRange is still valid when each binding
// fits maxStorageBufferRange and the total allocation fits both buffer and memory limits.
[[nodiscard]] inline bool vk_prealloc_fits_limits(
        uint64_t alloc_bytes,
        uint64_t bind_bytes,
        uint64_t max_storage_buffer_range,
        uint64_t max_buffer_size,
        uint64_t max_memory_allocation_size) noexcept {
    if (bind_bytes > 0 && bind_bytes > max_storage_buffer_range) {
        return false;
    }
    const uint64_t max_total = std::min(max_buffer_size, max_memory_allocation_size);
    if (alloc_bytes > max_total || alloc_bytes > uint64_t(SIZE_MAX)) {
        return false;
    }
    return true;
}

constexpr size_t kVkMaxScratchBatch = 4;

// Pending scratch allocation requirement (alloc_bytes already includes VkMemoryRequirements::size
// driver allocation granularity) and candidate DEVICE_LOCAL heap bitmask.
struct vk_scratch_alloc_req {
    size_t   alloc_bytes       = 0;
    uint32_t device_heap_mask  = 0;
    bool     has_host_fallback = false;
};

struct vk_heap_budget_snapshot {
    bool     measured         = false;
    bool     is_primary       = false;
    uint64_t eff_budget_bytes = 0;
    uint64_t usage_bytes      = 0;
};

enum class vk_batch_admit_action {
    admit,              // batch fits as-is, or cannot be pre-rejected (host fallback / unmeasured)
    reclaim_and_check,  // check/reclaim primary_need_bytes on primary_heap_idx as one combined batch
    reject_unmeasured,  // known memory pressure, but full KV-reclaimable shortfall cannot be measured
    reject_no_mem_type, // at least one pending buffer has no matching memory type
};

struct vk_batch_admit_plan {
    vk_batch_admit_action action             = vk_batch_admit_action::admit;
    uint32_t              primary_heap_idx   = UINT32_MAX;
    size_t                primary_need_bytes = 0;
    bool                  deficit_exact      = false;
};

namespace detail {

[[nodiscard]] inline size_t vk_saturating_add(size_t a, size_t b) noexcept {
    return a > SIZE_MAX - b ? SIZE_MAX : a + b;
}

// Search assignments of pending requests across candidate DEVICE_LOCAL heaps (n_reqs <= 4).
// When check_all_heaps is true, returns true iff some assignment satisfies every heap's budget.
// When check_all_heaps is false, requires every non-primary heap to fit its own budget and
// writes the minimum total load placed on primary_heap_idx into out_min_primary.
inline bool vk_search_heap_assignments(
        const vk_scratch_alloc_req *    reqs,
        size_t                          n_reqs,
        size_t                          idx,
        const vk_heap_budget_snapshot * heaps,
        const uint32_t *                cand_heaps,
        size_t                          n_cand,
        uint32_t                        primary_heap_idx,
        bool                            check_all_heaps,
        size_t *                        loads,
        bool &                          found_any,
        size_t &                        min_primary) noexcept {
    if (idx == n_reqs) {
        if (check_all_heaps) {
            return true;
        }
        size_t primary_load = 0;
        for (size_t c = 0; c < n_cand; ++c) {
            if (cand_heaps[c] == primary_heap_idx) {
                primary_load = loads[c];
                break;
            }
        }
        if (!found_any || primary_load < min_primary) {
            found_any   = true;
            min_primary = primary_load;
        }
        return false;
    }

    const vk_scratch_alloc_req & r = reqs[idx];
    if (r.alloc_bytes == 0) {
        return vk_search_heap_assignments(
            reqs, n_reqs, idx + 1, heaps, cand_heaps, n_cand,
            primary_heap_idx, check_all_heaps, loads, found_any, min_primary);
    }

    for (size_t c = 0; c < n_cand; ++c) {
        const uint32_t h = cand_heaps[c];
        if ((r.device_heap_mask & (uint32_t(1) << h)) == 0) {
            continue;
        }
        const size_t prev_load = loads[c];
        const size_t next_load = vk_saturating_add(prev_load, r.alloc_bytes);
        if (check_all_heaps || h != primary_heap_idx) {
            if (vk_heap_budget_deficit(heaps[h].eff_budget_bytes, heaps[h].usage_bytes, next_load) > 0) {
                continue;
            }
        }
        loads[c] = next_load;
        const bool done = vk_search_heap_assignments(
            reqs, n_reqs, idx + 1, heaps, cand_heaps, n_cand,
            primary_heap_idx, check_all_heaps, loads, found_any, min_primary);
        loads[c] = prev_load;
        if (done) {
            return true;
        }
    }
    return false;
}

} // namespace detail

// Plan batch DEVICE_LOCAL admission for up to kVkMaxScratchBatch pending scratch allocations
// after releasing any replaced scratch buffers. Accounts for all pending allocations targeting
// the same heap exactly once (including each buffer's VkMemoryRequirements::size granularity),
// and marks deficit_exact = true ONLY when the primary heap shortfall is guaranteed to be the
// exact full shortfall for the entire pending batch.
[[nodiscard]] inline vk_batch_admit_plan vk_plan_scratch_batch_admission(
        const vk_scratch_alloc_req *    reqs,
        size_t                          n_reqs,
        const vk_heap_budget_snapshot * heaps,
        uint32_t                        n_heaps) noexcept {
    vk_batch_admit_plan plan {};
    if (n_reqs == 0 || !reqs) {
        return plan;
    }
    if (n_reqs > kVkMaxScratchBatch) {
        return plan;
    }

    size_t active_count = 0;
    uint32_t all_heaps = 0;
    for (size_t i = 0; i < n_reqs; ++i) {
        if (reqs[i].alloc_bytes == 0) {
            continue;
        }
        ++active_count;
        if (reqs[i].device_heap_mask == 0 && !reqs[i].has_host_fallback) {
            plan.action = vk_batch_admit_action::reject_no_mem_type;
            return plan;
        }
        all_heaps |= reqs[i].device_heap_mask;
    }
    if (active_count == 0) {
        return plan;
    }

    // If any pending allocation can fall back to non-DEVICE_LOCAL memory, do not reject
    // on DEVICE_LOCAL heap budget up front.
    for (size_t i = 0; i < n_reqs; ++i) {
        if (reqs[i].alloc_bytes > 0 && reqs[i].has_host_fallback) {
            return plan;
        }
    }

    uint32_t cand_heaps[32] = {};
    size_t n_cand = 0;
    uint32_t primary_h = UINT32_MAX;
    for (uint32_t h = 0; h < 32; ++h) {
        if ((all_heaps & (uint32_t(1) << h)) == 0) {
            continue;
        }
        if (h >= n_heaps || !heaps || !heaps[h].measured) {
            // An unmeasured candidate heap may satisfy the batch; fall through to real
            // allocation (which leaves has_deficit = false on failure).
            return plan;
        }
        cand_heaps[n_cand++] = h;
        if (heaps[h].is_primary && primary_h == UINT32_MAX) {
            primary_h = h;
        }
    }
    if (n_cand == 0) {
        plan.action = vk_batch_admit_action::reject_no_mem_type;
        return plan;
    }

    // Single candidate DEVICE_LOCAL heap: sum every pending buffer's aligned allocation size once.
    if (n_cand == 1) {
        const uint32_t h = cand_heaps[0];
        size_t total_need = 0;
        for (size_t i = 0; i < n_reqs; ++i) {
            total_need = detail::vk_saturating_add(total_need, reqs[i].alloc_bytes);
        }
        plan.action             = vk_batch_admit_action::reclaim_and_check;
        plan.primary_heap_idx   = h;
        plan.primary_need_bytes = total_need;
        // Only shortfalls on the primary heap can be satisfied by primary-heap KV compression.
        plan.deficit_exact      = heaps[h].is_primary;
        return plan;
    }

    // Multiple candidate DEVICE_LOCAL heaps (e.g. small host-visible BAR + primary VRAM):
    // First check whether the whole batch already fits across candidate heaps without reclaim.
    size_t loads[32] = {};
    bool dummy_found = false;
    size_t dummy_min = 0;
    if (detail::vk_search_heap_assignments(
            reqs, n_reqs, 0, heaps, cand_heaps, n_cand,
            primary_h, /*check_all_heaps=*/true, loads, dummy_found, dummy_min)) {
        return plan;
    }

    if (primary_h == UINT32_MAX) {
        plan.action = vk_batch_admit_action::reject_unmeasured;
        return plan;
    }

    // Check if any non-primary heap can hold at least one pending buffer and whether every
    // pending buffer can live on the primary heap.
    bool any_non_primary_usable = false;
    bool all_allow_primary      = true;
    size_t total_need           = 0;
    for (size_t i = 0; i < n_reqs; ++i) {
        if (reqs[i].alloc_bytes == 0) {
            continue;
        }
        total_need = detail::vk_saturating_add(total_need, reqs[i].alloc_bytes);
        if ((reqs[i].device_heap_mask & (uint32_t(1) << primary_h)) == 0) {
            all_allow_primary = false;
        }
        for (size_t c = 0; c < n_cand; ++c) {
            const uint32_t h = cand_heaps[c];
            if (h == primary_h) {
                continue;
            }
            if ((reqs[i].device_heap_mask & (uint32_t(1) << h)) != 0 &&
                vk_heap_budget_deficit(heaps[h].eff_budget_bytes, heaps[h].usage_bytes, reqs[i].alloc_bytes) == 0) {
                any_non_primary_usable = true;
            }
        }
    }

    // When no secondary heap can hold even a single pending buffer, the entire batch must
    // reside on the primary heap, giving an exact full shortfall.
    if (!any_non_primary_usable && all_allow_primary) {
        plan.action             = vk_batch_admit_action::reclaim_and_check;
        plan.primary_heap_idx   = primary_h;
        plan.primary_need_bytes = total_need;
        plan.deficit_exact      = true;
        return plan;
    }

    // Otherwise find the minimum load that must reside on the primary heap when secondary
    // heaps stay within their own budgets. Allow proactive elastic reclaim on primary_h,
    // but leave deficit_exact = false since greedy multi-heap placement cannot guarantee
    // that freeing only min_primary bytes suffices for KV compression.
    bool found_any = false;
    size_t min_primary = 0;
    (void) detail::vk_search_heap_assignments(
        reqs, n_reqs, 0, heaps, cand_heaps, n_cand,
        primary_h, /*check_all_heaps=*/false, loads, found_any, min_primary);
    if (!found_any) {
        plan.action = vk_batch_admit_action::reject_unmeasured;
        return plan;
    }

    plan.action             = vk_batch_admit_action::reclaim_and_check;
    plan.primary_heap_idx   = primary_h;
    plan.primary_need_bytes = min_primary;
    plan.deficit_exact      = false;
    return plan;
}

}} // namespace ssd::gpu
