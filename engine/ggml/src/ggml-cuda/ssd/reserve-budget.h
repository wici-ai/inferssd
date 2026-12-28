#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ssd { namespace gpu {

// What an allocation takes from a discrete card: it is mapped in 2 MiB pages, so a tier block of 286.875 MiB takes 288.
[[nodiscard]] inline size_t device_pages(size_t bytes) noexcept {
    constexpr size_t page = size_t{2} << 20;
    return (bytes + page - 1) & ~(page - 1);
}

// Exact shortfall when admitting `size` bytes against `available` bytes while preserving `reserve`.
// Returns 0 iff `available >= reserve && size <= available - reserve`.
[[nodiscard]] inline size_t reserve_admission_deficit(size_t size, size_t available, size_t reserve) noexcept {
    const size_t target = size > SIZE_MAX - reserve ? SIZE_MAX : size + reserve;
    return target > available ? target - available : 0;
}

// Keeps a VRAM reserve on a discrete GPU against what this process holds. The card's free memory cannot say whose
// memory is whose: kept on that, a reserve would make this process give way to every other process's growth.
//
// `reachable` is the most the card has offered this process, what it held plus what was free. What this process has
// left is that less what it holds now, which another process taking memory does not change. One releasing memory
// raises `reachable`, so this process may use what came free above the reserve. Device memory nothing here counts
// (the driver's own, graph instantiation, kernels) comes out of the margin kept above the reserve.
//
// Without a reserve the answer is the card's free memory, and nothing here has any effect.
class reserve_budget {
  public:
    void hold(size_t bytes) noexcept { held_.fetch_add(bytes, std::memory_order_relaxed); }
    void release(size_t bytes) noexcept { held_.fetch_sub(bytes, std::memory_order_relaxed); }
    // Starts from what the card offers now.
    void anchor(size_t card_free) noexcept { reachable_.store(held() + card_free, std::memory_order_relaxed); }
    // Takes in what other processes released. Only where this process is not allocating or freeing: memory it is
    // halfway through either would count twice, and stay counted.
    void observe(size_t card_free) noexcept {
        const size_t now = held() + card_free;
        size_t seen = reachable_.load(std::memory_order_relaxed);
        while (seen < now && !reachable_.compare_exchange_weak(seen, now, std::memory_order_relaxed)) {}
    }
    // Free memory as this process should read it under `reserve`. Others may use up the reserve; past that the card
    // has nothing for this process to grow into, so the answer never exceeds what is really free plus the reserve.
    [[nodiscard]] size_t free_bytes(size_t card_free, size_t reserve) const noexcept {
        if (!reserve) { return card_free; }
        const size_t own = held();
        const size_t most = std::max(reachable(), own + card_free);
        return std::min(most - own, card_free + reserve);
    }
    [[nodiscard]] size_t held() const noexcept { return held_.load(std::memory_order_relaxed); }
    [[nodiscard]] size_t reachable() const noexcept { return reachable_.load(std::memory_order_relaxed); }

  private:
    std::atomic<size_t> held_{0}, reachable_{0};
};

// Compute live admission headroom (bytes allocatable above the effective reserve, or overage
// below it) matching ggml_cuda_reserve_memory on both discrete and unified-memory CUDA devices.
inline void cuda_admission_headroom(
        bool                   unified,
        const reserve_budget & budget,
        size_t                 raw_free,
        size_t                 dynamic_reserve,
        size_t                 context_reserve,
        size_t *               out_free,
        size_t *               out_overage) noexcept {
    const size_t reserve   = std::max(dynamic_reserve, context_reserve);
    const size_t available = unified ? raw_free : budget.free_bytes(raw_free, context_reserve);
    if (available >= reserve) {
        *out_free    = available - reserve;
        *out_overage = 0;
    } else {
        *out_free    = 0;
        *out_overage = reserve - available;
    }
}

// On a discrete GPU, an unarmed elastic tier defers decode allocations that only dip into the
// context reserve (leaving GGML_CUDA_RECLAIM_LATER to the next quiescent token boundary). Once
// raw physical free VRAM is below `requested`, ggml_cuda_reserve_memory() cannot accept
// RECLAIM_LATER (its guard requires `size <= free`), so deferring would fail immediately.
[[nodiscard]] inline bool cuda_unarmed_reclaim_can_defer(
        bool   unified,
        size_t requested,
        bool   have_raw,
        size_t raw_free) noexcept {
    if (unified) {
        return false;
    }
    return requested == 0 || !have_raw || requested <= raw_free;
}

// Required bytes to reclaim in a single pass so both the reserve-budget margin and raw card
// free memory cover `req_aligned` (rounded to 2 MiB device pages).
[[nodiscard]] inline size_t cuda_reclaim_shortfall(
        size_t req_aligned,
        size_t budget_free,
        bool   have_budget,
        size_t reserve,
        size_t raw_free,
        bool   raw_short) noexcept {
    size_t shortfall = 0;
    if (have_budget) {
        const size_t need = req_aligned > SIZE_MAX - reserve ? SIZE_MAX : req_aligned + reserve;
        shortfall = need > budget_free ? need - budget_free : 0;
    }
    if (raw_short) {
        const size_t raw_need = req_aligned > raw_free ? req_aligned - raw_free : 0;
        shortfall = std::max(shortfall, raw_need);
    }
    return shortfall;
}

// Admit a deferred reclaim (RECLAIM_LATER) against raw physical free memory.
// When the pre-reclaim reading was below `size`, refresh device memory once so a
// concurrent or just-completed free observed by the reclaimer does not spuriously
// reject the allocation on a stale pre-call reading.
template <typename RefreshMemory>
[[nodiscard]] inline bool cuda_admit_deferred_reclaim(
        size_t           size,
        size_t *         free_bytes,
        size_t *         total_bytes,
        RefreshMemory && refresh_memory) noexcept(noexcept(refresh_memory(free_bytes, total_bytes))) {
    if (size <= *free_bytes) {
        return true;
    }
    size_t refreshed_free = 0, refreshed_total = 0;
    if (!refresh_memory(&refreshed_free, &refreshed_total)) {
        return false;
    }
    *free_bytes  = refreshed_free;
    *total_bytes = refreshed_total;
    return size <= *free_bytes;
}

}} // namespace ssd::gpu
