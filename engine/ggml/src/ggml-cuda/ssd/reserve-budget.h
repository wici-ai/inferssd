// SPDX-License-Identifier: Apache-2.0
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

// Optional CUDA residency also consumes host commit on Windows. Look for two
// consecutive completed decode tokens with demand and no resident hit before
// yielding cache blocks. Regrowth must fit beyond the same host floor.
class decode_cache_activity {
  public:
    void observe(bool consecutive, uint64_t hits, uint64_t misses) noexcept {
        if (!consecutive || hits != hits_ || misses == misses_) {
            idle_tokens_ = 0;
        } else if (idle_tokens_ < 2) {
            ++idle_tokens_;
        }
        hits_ = hits;
        misses_ = misses;
    }

    [[nodiscard]] bool idle() const noexcept { return idle_tokens_ == 2; }
    [[nodiscard]] bool waiting() const noexcept { return released_bytes_ != 0; }
    void released(size_t bytes) noexcept { released_bytes_ = std::max(released_bytes_, bytes); }
    void restored() noexcept { released_bytes_ = 0; }

    [[nodiscard]] bool yield(uint64_t commit, uint64_t floor) const noexcept {
        return idle() && commit < floor;
    }
    [[nodiscard]] uint64_t growth_room(uint64_t commit, uint64_t floor) const noexcept {
        const uint64_t surplus = commit > floor ? commit - floor : 0;
        return surplus >= released_bytes_ ? surplus : 0;
    }

  private:
    uint64_t hits_ = 0, misses_ = 0;
    unsigned idle_tokens_ = 0;
    size_t released_bytes_ = 0;
};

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

}} // namespace ssd::gpu
