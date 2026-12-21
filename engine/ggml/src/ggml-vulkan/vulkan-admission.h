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

}} // namespace ssd::gpu
