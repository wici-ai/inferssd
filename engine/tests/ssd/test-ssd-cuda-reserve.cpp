#include "ggml-cuda/ssd/reserve-budget.h"
#include "ggml-cuda/ssd/reserve-registry.h"
#include "ggml-ssd/runtime-services.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void require(bool condition) {
    if (!condition) { std::abort(); }
}

// A process on a 32 GiB card with 24 GiB free at its start, keeping 1 GiB and growing a cache until 1 GiB plus 64 MiB
// is left free, as the tier does.
static void reserve_is_kept_against_what_this_process_holds() {
    constexpr size_t mib = size_t{1} << 20;
    const size_t reserve = 1024 * mib, margin = 64 * mib, line = reserve + margin;
    ssd::gpu::reserve_budget budget;

    // Without a reserve the answer is the card's free memory, whatever is held or was seen.
    budget.hold(9000 * mib);
    budget.anchor(24000 * mib);
    require(budget.free_bytes(5 * mib, 0) == 5 * mib);
    require(budget.free_bytes(30000 * mib, 0) == 30000 * mib);

    // The start reads as the card.
    require(budget.free_bytes(24000 * mib, reserve) == 24000 * mib);
    const size_t cache = 24000 * mib - line;
    budget.hold(cache);
    require(budget.free_bytes(line, reserve) == line);

    // Another process takes the whole reserve: nothing changes for this one.
    budget.observe(margin);
    require(budget.free_bytes(margin, reserve) == line);
    // It also takes the margin: the answer is capped, and is still not below the reserve, so no block goes.
    budget.observe(0);
    require(budget.free_bytes(0, reserve) == reserve);
    // It releases all of that: the reserve is back, and nothing came free above it to grow into.
    budget.observe(line);
    require(budget.free_bytes(line, reserve) == line);

    // A compute buffer swaps with cache blocks: giving the blocks back makes the room, against this process only.
    budget.release(3000 * mib);
    budget.observe(margin + 3000 * mib);
    require(budget.free_bytes(margin + 3000 * mib, reserve) == line + 3000 * mib);
    budget.hold(3000 * mib);
    require(budget.free_bytes(margin, reserve) == line);

    // Memory this process takes beyond the margin reads below the reserve even with the card's free memory above it.
    budget.hold(100 * mib);
    require(budget.free_bytes(line - 100 * mib, reserve) == line - 100 * mib);
    budget.release(100 * mib);

    // A process that held memory at the start exits: what is above the line stays reachable after it is taken up.
    budget.observe(line + 4000 * mib);
    require(budget.free_bytes(line + 4000 * mib, reserve) == line + 4000 * mib);
    budget.hold(4000 * mib);
    require(budget.free_bytes(line, reserve) == line);
    budget.observe(margin);
    require(budget.free_bytes(margin, reserve) == line);

    // Allocations take whole device pages.
    require(ssd::gpu::device_pages(0) == 0 && ssd::gpu::device_pages(1) == 2 * mib);
    require(ssd::gpu::device_pages(2 * mib) == 2 * mib && ssd::gpu::device_pages(2 * mib + 1) == 4 * mib);
    require(ssd::gpu::device_pages(286 * mib + 7 * (mib / 8)) == 288 * mib);

    // anchor starts over from the card.
    budget.anchor(line);
    require(budget.reachable() == budget.held() + line);
}

// Two registered contexts (1024 and 2048 MiB) share one device admission floor (2048 MiB).
// Admission deficit must use the maximum registered/dynamic reserve rather than a single
// context's smaller reserve.
static void two_reserve_admission_deficit() {
    constexpr size_t mib = size_t{1} << 20;
    ssd::gpu::reserve_registry<2> registry;
    const int ctx1 = 1, ctx2 = 2;
    require(registry.add(&ctx1, 0, 1024 * mib) == ssd::status::ok);
    require(registry.add(&ctx2, 0, 2048 * mib) == ssd::status::ok);
    const size_t effective_reserve = registry.maximum(0);
    require(effective_reserve == 2048 * mib);

    ssd::gpu::reserve_budget budget;
    budget.anchor(2112 * mib);
    const size_t available = budget.free_bytes(2112 * mib, effective_reserve);
    require(available == 2112 * mib);

    // 128 MiB request with 2112 MiB available and 2048 MiB effective reserve is 64 MiB short,
    // even though ctx1's own 1024 MiB reserve would compute zero deficit.
    require(ssd::gpu::reserve_admission_deficit(128 * mib, available, effective_reserve) == 64 * mib);
    require(ssd::gpu::reserve_admission_deficit(128 * mib, available, 1024 * mib) == 0);

    // Exact fit yields zero deficit; available below reserve adds the missing reserve headroom.
    require(ssd::gpu::reserve_admission_deficit(128 * mib, 2176 * mib, effective_reserve) == 0);
    require(ssd::gpu::reserve_admission_deficit(128 * mib, 1000 * mib, effective_reserve) == 1176 * mib);

    // Dynamic reserve larger than context registrations binds admission as well.
    const size_t dynamic_reserve = std::max(size_t(2560) * mib, effective_reserve);
    require(ssd::gpu::reserve_admission_deficit(128 * mib, available, dynamic_reserve) == 576 * mib);

    // Overflowing size + reserve saturates cleanly instead of wrapping.
    require(ssd::gpu::reserve_admission_deficit(SIZE_MAX - 16, available, effective_reserve) == SIZE_MAX - available);

    require(registry.remove(&ctx1) == ssd::status::ok);
    require(registry.remove(&ctx2) == ssd::status::ok);
}

// Unified-memory CUDA enforces max(dynamic_reserve, context_reserve) against live free memory
// (MemAvailable), matching ggml_cuda_reserve_memory on VMM commits and regular allocations.
static void unified_and_discrete_admission_headroom() {
    constexpr size_t mib = size_t{1} << 20;
    ssd::gpu::reserve_budget budget;
    budget.anchor(2048 * mib);

    size_t free_h = 0, overage_h = 0;

    // Unified memory below 1024 MiB effective reserve (960 MiB free -> 0 allocatable, 64 MiB overage).
    ssd::gpu::cuda_admission_headroom(/*unified=*/true, budget, 960 * mib, 0, 1024 * mib, &free_h, &overage_h);
    require(free_h == 0 && overage_h == 64 * mib);

    // Unified memory with dynamic reserve > context reserve.
    ssd::gpu::cuda_admission_headroom(/*unified=*/true, budget, 960 * mib, 1280 * mib, 1024 * mib, &free_h, &overage_h);
    require(free_h == 0 && overage_h == 320 * mib);

    // Unified memory 1 MiB above 1024 MiB reserve (1025 MiB free -> 1 MiB allocatable, 0 overage).
    ssd::gpu::cuda_admission_headroom(/*unified=*/true, budget, 1025 * mib, 1024 * mib, 512 * mib, &free_h, &overage_h);
    require(free_h == 1 * mib && overage_h == 0);

    // Discrete GPU uses budget.free_bytes against context reserve while still respecting larger dynamic reserve.
    ssd::gpu::cuda_admission_headroom(/*unified=*/false, budget, 960 * mib, 1024 * mib, 1024 * mib, &free_h, &overage_h);
    require(free_h == 960 * mib && overage_h == 0);
    ssd::gpu::cuda_admission_headroom(/*unified=*/false, budget, 960 * mib, 2048 * mib, 1024 * mib, &free_h, &overage_h);
    require(free_h == 0 && overage_h == 64 * mib);
}

// Unarmed discrete-GPU reclaim defers only when raw physical free VRAM covers the request
// (matching ggml_cuda_reserve_memory's `size <= free` guard). Once raw free drops below the
// request (e.g. external GPU processes exhausted free VRAM), deferral is refused so a quiescent
// tier reclaims synchronously with shortfall covering both budget and raw physical deficit.
static void unarmed_discrete_raw_free_reclaim_policy() {
    constexpr size_t mib = size_t{1} << 20;

    // Unified memory never defers unarmed allocations.
    require(!ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/true, 4 * mib, true, 64 * mib));
    require(!ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/true, 0, true, 64 * mib));

    // Discrete GPU: zero/unknown size or raw_free >= requested may defer to next token boundary.
    require(ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/false, 0, true, 0));
    require(ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/false, 4 * mib, /*have_raw=*/false, 0));
    require(ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/false, 4 * mib, true, 4 * mib));
    require(ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/false, 4096, true, 2 * mib));

    // A quiescent discrete tier must reclaim when it sees a physical shortfall.
    require(!ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/false, 4 * mib + 327680, true, 0));
    require(!ssd::gpu::cuda_unarmed_reclaim_can_defer(/*unified=*/false, 4 * mib + 327680, true, 4 * mib));

    // Shortfall covers max(budget shortfall, raw physical shortfall), even when watermark=0
    // (reserve=0) causes reserve_budget's masked budget_free (1024 MiB) to hide raw_free == 0.
    const size_t req_aligned = ssd::gpu::device_pages(4 * mib + 327680); // 6 MiB
    require(req_aligned == 6 * mib);
    require(ssd::gpu::cuda_reclaim_shortfall(req_aligned, 1024 * mib, true, 1024 * mib, 0, true) == 6 * mib);
    require(ssd::gpu::cuda_reclaim_shortfall(req_aligned, 1024 * mib, true, 0, 0, true) == 6 * mib);
    require(ssd::gpu::cuda_reclaim_shortfall(40 * mib, 1024 * mib, true, 0, 4 * mib, true) == 36 * mib);
    require(ssd::gpu::cuda_reclaim_shortfall(40 * mib, 1024 * mib, true, 1024 * mib, 100 * mib, false) == 40 * mib);
    require(ssd::gpu::cuda_reclaim_shortfall(SIZE_MAX, 1024 * mib, true, 1024 * mib, 0, true) == SIZE_MAX);
}

// A deferred reclaim (RECLAIM_LATER) can fire right after a previous block free or concurrent
// release makes physical memory available between ggml_cuda_reserve_memory()'s pre-call query
// and tier::reclaim_one()'s own raw memory query. Refresh free memory once before rejecting on
// a stale pre-call reading, while still rejecting when refreshed free memory remains below size.
static void deferred_reclaim_refreshes_stale_free_memory() {
    constexpr size_t mib = size_t{1} << 20;
    const size_t request = 4 * mib + 216704;

    // Fast path: pre-call free already covers request -> admit without an extra memory query.
    {
        size_t free_b = 64 * mib, total_b = 16384 * mib;
        int refresh_calls = 0;
        const bool ok = ssd::gpu::cuda_admit_deferred_reclaim(request, &free_b, &total_b, [&](size_t *, size_t *) {
            ++refresh_calls;
            return true;
        });
        require(ok && refresh_calls == 0 && free_b == 64 * mib && total_b == 16384 * mib);
    }

    // The refresh sees enough released memory, including an exact fit.
    for (const size_t released : {request, 35 * mib}) {
        size_t free_b = 0, total_b = 16384 * mib;
        int refresh_calls = 0;
        const bool ok = ssd::gpu::cuda_admit_deferred_reclaim(request, &free_b, &total_b, [&](size_t * f, size_t * t) {
            ++refresh_calls;
            *f = released;
            *t = 16384 * mib;
            return true;
        });
        require(ok && refresh_calls == 1 && free_b == released && total_b == 16384 * mib);
    }

    // Live-layer refusal or persistently exhausted VRAM -> refresh remains below request -> reject.
    {
        size_t free_b = 0, total_b = 16384 * mib;
        int refresh_calls = 0;
        const bool ok = ssd::gpu::cuda_admit_deferred_reclaim(request, &free_b, &total_b, [&](size_t * f, size_t * t) {
            ++refresh_calls;
            *f = 2 * mib;
            *t = 16384 * mib;
            return true;
        });
        require(!ok && refresh_calls == 1 && free_b == 2 * mib && total_b == 16384 * mib);
    }

    // Failed refresh query leaves pre-call readings untouched and rejects safely.
    {
        size_t free_b = 1 * mib, total_b = 16384 * mib;
        int refresh_calls = 0;
        const bool ok = ssd::gpu::cuda_admit_deferred_reclaim(request, &free_b, &total_b, [&](size_t * f, size_t * t) {
            ++refresh_calls;
            *f = 512 * mib;
            *t = 0;
            return false;
        });
        require(!ok && refresh_calls == 1 && free_b == 1 * mib && total_b == 16384 * mib);
    }
}

int main() {
    reserve_is_kept_against_what_this_process_holds();
    two_reserve_admission_deficit();
    unified_and_discrete_admission_headroom();
    unarmed_discrete_raw_free_reclaim_policy();
    deferred_reclaim_refreshes_stale_free_memory();
    ssd::gpu::reserve_registry<2> registry;
    const int first = 1, second = 2, other = 3, zero = 4;
    constexpr size_t mib = size_t{1} << 20;
    require(registry.maximum(0) == 0 && registry.maximum(1) == 0);
    require(registry.add(&first, 0, 1024 * mib) == ssd::status::ok);
    require(registry.add(&second, 0, 2048 * mib) == ssd::status::ok);
    require(registry.maximum(0) == 2048 * mib);
    require(registry.add(&other, 1, 4096 * mib) == ssd::status::ok);
    require(registry.maximum(0) == 2048 * mib && registry.maximum(1) == 4096 * mib);
    // Idempotent attach must not replace an owner's immutable registration.
    require(registry.add(&first, 0, 1024 * mib) == ssd::status::ok);
    require(registry.add(&first, 0, 3072 * mib) == ssd::status::invalid);
    require(registry.add(&first, 1, 1024 * mib) == ssd::status::invalid);
    require(registry.maximum(0) == 2048 * mib && registry.maximum(1) == 4096 * mib);
    require(registry.remove(&second) == ssd::status::ok && registry.maximum(0) == 1024 * mib);
    require(registry.remove(&second) == ssd::status::ok && registry.maximum(0) == 1024 * mib);
    require(registry.add(&zero, 0, 0) == ssd::status::ok);
    require(registry.remove(&first) == ssd::status::ok && registry.maximum(0) == 0);
    require(registry.remove(&zero) == ssd::status::ok && registry.maximum(0) == 0);
    require(registry.remove(&other) == ssd::status::ok && registry.maximum(1) == 0);
    require(registry.add(nullptr, 0, 1) == ssd::status::invalid);
    require(registry.add(&first, -1, 1) == ssd::status::invalid);
    require(registry.add(&first, 2, 1) == ssd::status::invalid);
    require(registry.remove(nullptr) == ssd::status::invalid);
    require(registry.maximum(-1) == 0 && registry.maximum(2) == 0);
    const ssd::runtime_services services{};
    require(services.gpu_reserve_bytes == 0);
    std::puts("SSD_CUDA_CONTEXT_RESERVE_PASS");
}
