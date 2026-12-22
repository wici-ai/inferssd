#pragma once
// Numeric policy boundary. Observations are copied scalars or borrowed expert
// arrays; plans contain request/rank indices, never sink, cache, worker or device
// handles. The executor gathers observations and applies each action at its
// existing synchronization point. All learned state belongs to one executor.
#include "layer-plan.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

namespace ssd { namespace place {

// Scale-free, outlier-robust EMA for positive latency measurements (microseconds).
// - Ignores non-finite and non-positive samples without advancing cold-start state.
// - Seeds immediately on the first valid sample so single-sample callers observe a price at once.
// - Preserves exact 0.9 / 0.1 EMA for in-band samples within [value / 4, value * 4].
// - Holds `value` against isolated out-of-band spikes (cold-start paging, OS memory compression, or
//   preemption stalls), and re-anchors directly to the median of consecutive same-side out-of-band
//   samples once `shift_down` (below) or `shift_up` (above) arrive in a row — or after 2 consecutive
//   low samples right after a single high first sample (median-of-3 cold-start recovery).
struct cost_filter {
    static constexpr double clamp_ratio = 4.0;
    static constexpr uint8_t max_window = 16;

    double value = 0.0;
    std::array<double, max_window> pending = {};
    uint8_t seen = 0;
    uint8_t shift_up = 4;
    uint8_t shift_down = 3;
    uint8_t pending_count = 0;
    int8_t  pending_sign = 0;

    constexpr cost_filter() = default;
    constexpr cost_filter(uint8_t up, uint8_t down)
        : shift_up(up < 1 ? uint8_t(1) : (up > max_window ? max_window : up)),
          shift_down(down < 1 ? uint8_t(1) : (down > max_window ? max_window : down)) {}

    void reset(double initial = 0.0) {
        value = (std::isfinite(initial) && initial > 0.0) ? initial : 0.0;
        seen = value > 0.0 ? uint8_t(1) : uint8_t(0);
        pending_count = 0;
        pending_sign = 0;
    }

    double observe(double us) {
        if (!std::isfinite(us) || !(us > 0.0)) { return value; }
        if (seen < 4) { ++seen; }
        if (!(value > 0.0)) {
            value = us;
            pending_count = 0;
            pending_sign = 0;
            return value;
        }
        const double hi = value * clamp_ratio;
        const double lo = value / clamp_ratio;
        int8_t sign = 0;
        if (us > hi) { sign = 1; }
        else if (us < lo) { sign = -1; }
        else {
            pending_count = 0;
            pending_sign = 0;
            value = 0.9 * value + 0.1 * us;
            return value;
        }
        if (sign != pending_sign) {
            pending_sign = sign;
            pending_count = 0;
        }
        if (pending_count < max_window) {
            pending[size_t(pending_count++)] = us;
        }
        // Cold-start median-of-3 recovery: 1 spiked first sample + 2 consecutive normal low samples.
        if (sign < 0 && seen == 3 && pending_count == 2) {
            value = std::max(pending[0], pending[1]);
            pending_count = 0;
            pending_sign = 0;
            return value;
        }
        const uint8_t needed = sign > 0 ? shift_up : shift_down;
        if (pending_count >= needed) {
            std::sort(pending.data(), pending.data() + pending_count);
            const size_t mid = size_t(pending_count) / 2;
            value = (pending_count & 1u) != 0u
                ? pending[mid]
                : pending[mid - 1] + 0.5 * (pending[mid] - pending[mid - 1]);
            pending_count = 0;
            pending_sign = 0;
        }
        return value;
    }
};

struct decode_learning {
    double cpu_expert_us = 0, read_bytes_per_us = 0;
    std::deque<std::pair<double, double>> reads;
    double early = 0, fixed_us = 0, cpu_alone_us = 0, cpu_shared_us = 0;
    uint64_t shared_stale_layers = 0;
    // Per-expert observations can repeat across every expert of a single stalled batch (e.g. top-8),
    // so require > 8 consecutive upward outliers before re-anchoring while recovering downward in 3.
    cost_filter cpu_expert_filter{9, 3};
    cost_filter cpu_alone_filter{9, 3};
    double cpu_moved() const {
        return cpu_alone_us > 0 && cpu_shared_us > 0 ? std::clamp(cpu_shared_us / cpu_alone_us, 1.0, 3.0) : 1.0;
    }
};
struct expert_feedback { double expert_us, early_us; bool no_reads, moved; };
inline void observe_expert(decode_learning & s, const expert_feedback & f) {
    if (s.cpu_expert_us != s.cpu_expert_filter.value) { s.cpu_expert_filter.reset(s.cpu_expert_us); }
    s.cpu_expert_us = s.cpu_expert_filter.observe(f.expert_us);
    if (std::isfinite(f.expert_us) && f.expert_us > 0) {
        if (std::isfinite(f.early_us)) {
            const double early = f.early_us / f.expert_us;
            s.early = s.early > 0 ? 0.9 * s.early + 0.1 * early : early;
        }
        if (f.no_reads) {
            if (f.moved) {
                // Winsorize single-sample OS preemption spikes so one outlier cannot blow up cpu_shared_us.
                const double cap = s.cpu_alone_us > 0 ? 4.0 * std::max(s.cpu_alone_us, s.cpu_shared_us) : f.expert_us;
                const double sample = std::min(f.expert_us, cap);
                s.cpu_shared_us = s.cpu_shared_us > 0 ? 0.9 * s.cpu_shared_us + 0.1 * sample : sample;
                s.shared_stale_layers = 0;
            } else {
                if (s.cpu_alone_us != s.cpu_alone_filter.value) { s.cpu_alone_filter.reset(s.cpu_alone_us); }
                s.cpu_alone_us = s.cpu_alone_filter.observe(f.expert_us);
            }
        }
    }
}
inline void observe_read_rate(decode_learning & s, uint64_t read_bytes, double io_us) {
    if (read_bytes && io_us > 0) {
        const double rate = double(read_bytes) / io_us;
        s.read_bytes_per_us = s.read_bytes_per_us > 0 ? 0.9 * s.read_bytes_per_us + 0.1 * rate : rate;
    }
}
inline double observe_layer(decode_learning & s, uint64_t read_bytes, double io_us, double lanes_us, double total_us) {
    if (read_bytes && io_us > 0) {
        s.reads.emplace_back(double(read_bytes) / 1e6, io_us);
        if (s.reads.size() > 64) { s.reads.pop_front(); }
    }
    // If no moved-with-CPU expert was observed for 64 layers (e.g., an outlier pushed the planner
    // to k==0 or k==N), gently relax cpu_shared_us toward cpu_alone_us so it can re-observe cleanly.
    ++s.shared_stale_layers;
    if (s.cpu_alone_us > 0 && s.cpu_shared_us > s.cpu_alone_us && s.shared_stale_layers >= 64) {
        s.cpu_shared_us = 0.95 * s.cpu_shared_us + 0.05 * s.cpu_alone_us;
    }
    const double fixed = std::max(0.0, total_us - lanes_us);
    s.fixed_us = s.fixed_us > 0 ? 0.9 * s.fixed_us + 0.1 * fixed : fixed;
    return fixed;
}
// The CPUs a decode pool leaves to the machine's other work while decode runs (the GPU backend's threads, the reads,
// other processes): the work's measured CPUs, other_ns of busy time over wall_ns, rounded up. The counters put the
// sums within error_ns; while that band holds a whole number of CPUs the current choice stays, since the measurement
// cannot tell the two counts apart.
inline int decode_reserve(int current, double other_ns, double wall_ns, double error_ns) {
    if (!(wall_ns > 0)) { return current; }
    const int low = std::max(0, int(std::ceil((other_ns - error_ns) / wall_ns)));
    const int high = std::max(0, int(std::ceil((other_ns + error_ns) / wall_ns)));
    return low == high ? low : current;
}
// Decode's threads: its pool, within the CPUs the reserve leaves of `cpus`, at least one.
inline int decode_participants(int pool, int cpus, int reserve) { return std::max(1, std::min(pool, cpus - reserve)); }

struct cost_lines {
    double cpu_fixed_us = 204.0, cpu_route_us = 87.0;
    double gpu_fixed_us = 25.0, gpu_route_us = 8.2;
    double gpu_host_fixed_us = 0.0, gpu_host_route_us = 0.0;
    double link_gbps = 6.74, pageable_gbps = 0.0;
    double drive_gbps = 0.0, drive_fixed_us = 0.0;
    double gpu_overhead_fixed_us = 0.0, gpu_token_us = -1.0;
};
struct lane_measurement {
    double resident_call_us, resident_expert_us, host_call_us, host_expert_us;
    int vector_tokens;
    double copy_us_per_mb, pageable_us_per_mb, link_busy_us;
    bool in_place, in_place_only;
};
struct lane_geometry {
    uint64_t token_bytes, output_bytes;
    bool batched, in_place;
};
// One line's samples: the last `window` layers that measured it. A layer that did not (a pass whose experts all
// stayed on the CPU, a layer without reads) tells nothing about that line and leaves its samples as they are; counted
// as a sample, it would push out the layers that fix the line. A short pass that ends a request (a few tokens, every
// expert on the CPU) then left the GPU lane's line one sample of one route an expert, and the next prompt's first
// layers priced the lane at 101 us a route against the 0.94 it had measured, keeping their experts on the CPU.
template <class T> struct prefill_line_window {
    std::vector<T> items;
    size_t next = 0;
    void push(const T & item, size_t window) {
        window = std::max<size_t>(1, window);
        if (items.size() < window) { items.push_back(item); } else { items[next] = item; }
        next = (next + 1) % window;
    }
};
inline bool prefill_fit_has_spread(const ssd_prefill_fit & s) {
    if (s.n < 2.0) { return false; }
    const double mean = s.x / s.n;
    return s.xx / s.n - mean * mean >= 1.0;
}
inline void push_prefill_fit(prefill_line_window<ssd_prefill_fit> & w, const ssd_prefill_fit & item, size_t window) {
    if (item.n <= 0.0) { return; }
    const bool wide = prefill_fit_has_spread(item);
    bool has_wide = false;
    for (const auto & existing : w.items) {
        if (prefill_fit_has_spread(existing)) { has_wide = true; break; }
    }
    if (!wide && has_wide) { return; }
    if (wide && !has_wide && !w.items.empty()) {
        w.items.clear();
        w.next = 0;
    }
    w.push(item, window);
}
struct prefill_overhead_sample { double tokens, us; };
struct prefill_read_sample { double bytes = 0, us = 0; };
struct prefill_learning {
    ssd_prefill_fit cpu_fit;
    size_t window = 0;
    prefill_line_window<ssd_prefill_fit> cpu, gpu, gpu_host;
    prefill_line_window<prefill_overhead_sample> overhead;
    prefill_read_sample reads; // the newest layer with reads
    uint64_t calibrations = 0;
};
inline double overhead_row_prior(const cost_lines & prior, const lane_geometry & lane, double locked_us_per_mb) {
    if (prior.gpu_token_us >= 0.0) { return prior.gpu_token_us; }
    const double us_per_mb = locked_us_per_mb > 0.0 ? locked_us_per_mb : 1e3 / prior.link_gbps;
    return (double(lane.token_bytes) + double(lane.output_bytes)) / 1e6 * us_per_mb;
}
// What a row adds to the GPU work's overhead as far as layers of one row count can tell (ssd_prefill_overhead_fit): its
// transfer on a lane behind a link. A lane that reads in place moves none, and its overhead is the rows' own work, their
// gathering and their outputs' addition: all of it goes by the row until a second count tells the fixed part. Taken as
// fixed, the 14 ms of a 4,333-token prompt's layers priced an M3 Ultra's lane, 0.6 ms for 88 tokens, out of every short
// prompt after it.
inline double overhead_row_share(const cost_lines & prior, const lane_geometry & lane, double locked_us_per_mb) {
    if (prior.gpu_token_us < 0.0 && lane.in_place && !lane.token_bytes && !lane.output_bytes) {
        return std::numeric_limits<double>::infinity();
    }
    return overhead_row_prior(prior, lane, locked_us_per_mb);
}
// The drive's prefill sample: the newest layer with reads. A layer reads hundreds of experts, which fix the drive's
// rate to about 2%, and a drive changes speed at once (a throttled volume, a hot drive), so an older layer can only
// make the line late. On the RTX 5090 VM, replaying 40 servers' 1,754 layers, the newest layer alone predicted the next
// layer's reads within 4.0% on average at a steady rate, against 28% for the pass's 40 layers, and within 56% just
// after a slow span, against 113%. Layers without reads (every expert a cache hit) keep it.
inline void prefill_reads(const prefill_learning & s, ssd_prefill_fit & drive) {
    if (s.reads.bytes > 0.0 && s.reads.us > 0.0) { drive.add(s.reads.bytes / 1e6, s.reads.us); }
}
inline ssd_place_table make_table(const cost_lines & s, const cost_lines & prior,
        const decode_learning & decode, const prefill_learning & prefill,
        const lane_measurement & c, const lane_geometry & lane, int ntokens, double route_bytes) {
    ssd_place_table t;
    t.cpu_fixed_us = s.cpu_fixed_us; t.cpu_route_us = s.cpu_route_us;
    // Use uncontended cpu_alone_us when observed so ssd_place_layer never double-scales by blending
    // cpu_shared_us into cpu_one_us and then multiplying by cpu_moved = cpu_shared_us / cpu_alone_us.
    const double cpu_base_us = decode.cpu_alone_us > 0 ? decode.cpu_alone_us : decode.cpu_expert_us;
    t.cpu_one_us = cpu_base_us > 0 ? cpu_base_us : s.cpu_fixed_us + s.cpu_route_us;
    t.cpu_early = std::clamp(decode.early, 0.0, 1.0);
    t.cpu_moved = decode.cpu_moved();
    t.vector.device = { c.resident_call_us, c.resident_expert_us, 0.0 };
    const bool host_known = c.host_call_us > 0 || c.host_expert_us > 0;
    t.vector.moved = { host_known ? c.host_call_us : c.resident_call_us,
        c.host_expert_us > 0 ? c.host_expert_us : c.resident_expert_us, 0.0 };
    t.vector_tokens = c.vector_tokens > 0 ? c.vector_tokens : 1;
    t.batched.device = { 0.0, s.gpu_fixed_us, s.gpu_route_us };
    if (s.gpu_host_fixed_us > 0 || s.gpu_host_route_us > 0) { t.batched.moved = { 0.0, s.gpu_host_fixed_us, s.gpu_host_route_us }; }
    t.locked_us_per_mb = c.copy_us_per_mb;
    const double rows_us_per_mb = c.copy_us_per_mb > 0 ? c.copy_us_per_mb : 1e3 / s.link_gbps;
    t.pageable_us_per_mb = c.pageable_us_per_mb > 0 ? c.pageable_us_per_mb :
        1e3 / (s.pageable_gbps > 0 ? s.pageable_gbps : s.link_gbps);
    t.link_busy_us = c.link_busy_us;
    t.in_place = c.in_place && (t.one(ntokens) || (lane.batched && lane.in_place));
    t.in_place_only = c.in_place_only;
    t.route_us = t.one(ntokens) ? 0.0 : route_bytes / 1e6 * rows_us_per_mb;
    t.overhead_fixed_us = s.gpu_overhead_fixed_us;
    t.token_us = s.gpu_token_us >= 0 ? s.gpu_token_us : overhead_row_prior(prior, lane, c.copy_us_per_mb);
    ssd_prefill_fit drive;
    for (const auto & x : decode.reads) { drive.add(x.first, x.second); }
    prefill_reads(prefill, drive);
    double fixed = s.drive_fixed_us, slope = s.drive_gbps > 0 ? 1e3 / s.drive_gbps :
        decode.read_bytes_per_us > 0 ? 1e6 / decode.read_bytes_per_us : 0.0;
    if (drive.n > 0) { ssd_prefill_fit_line(drive, s.drive_fixed_us, slope > 0 ? slope : 1.0, fixed, slope); }
    t.drive_fixed_us = fixed; t.drive_us_per_mb = slope;
    return t;
}

struct decode_plan {
    bool valid = false;
    std::vector<uint8_t> gpu;
    double predicted_us = 0, cpu_only_us = 0;
    size_t residents = 0, ram = 0, misses = 0, candidates = 0, moves = 0, locked = 0;
    size_t pending = 0, pending_moves = 0;
};
inline void describe_decode(decode_plan & plan, std::vector<ssd_place_item> & items, const std::vector<double> & pending) {
    plan.residents = plan.ram = plan.misses = plan.locked = plan.pending = plan.pending_moves = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        auto & x = items[i];
        if (x.resident) { ++plan.residents; continue; }
        if (x.routes <= 0) { continue; }
        if (!x.read) {
            ++plan.ram; plan.locked += x.movable && x.locked;
            x.pending_mb = pending[i];
            plan.pending += pending[i] > 0.0;
        } else { ++plan.misses; }
    }
}
inline ssd_place_result plan_decode(decode_plan & plan, const ssd_place_table & table,
        size_t ring_slots, const std::vector<ssd_place_item> & items, const ssd_place_limits & limits) {
    auto placed = ssd_place_layer(table, 1, ring_slots, items.data(), items.size(), limits);
    plan.gpu = placed.gpu;
    for (size_t i : placed.moved) { plan.pending_moves += items[i].pending_mb > 0.0; }
    plan.cpu_only_us = placed.time_none; plan.predicted_us = placed.time;
    plan.candidates = placed.candidates; plan.moves = placed.moved.size(); plan.valid = true;
    return placed;
}
struct lock_plan { std::vector<size_t> requests; double saved_us = 0; bool considered = false; };
inline lock_plan plan_locks(const ssd_place_table & table, size_t ring_slots,
        const std::vector<ssd_place_item> & items, const ssd_place_limits & limits, double current_us) {
    std::vector<size_t> unlocked;
    auto would = items;
    for (size_t i = 0; i < items.size(); ++i) {
        auto & x = would[i];
        if (x.resident || x.routes <= 0) { continue; }
        if (x.read) { x.movable = false; continue; }
        if (x.movable && !x.locked) { x.locked = true; unlocked.push_back(i); }
    }
    lock_plan result;
    if (unlocked.empty()) { return result; }
    result.considered = true;
    ssd_place_table free_copy = table;
    if (!(free_copy.locked_us_per_mb > 0)) { free_copy.locked_us_per_mb = 1e-12; }
    auto alt = ssd_place_layer(free_copy, 1, ring_slots, would.data(), would.size(), limits);
    result.saved_us = current_us - alt.time;
    result.requests = std::move(alt.moved);
    result.requests.erase(std::remove_if(result.requests.begin(), result.requests.end(), [&](size_t i) {
        return std::find(unlocked.begin(), unlocked.end(), i) == unlocked.end();
    }), result.requests.end());
    return result;
}

struct prefetch_plan { int layer, ranks; bool hinted, open_gate; };
inline prefetch_plan plan_prefetch(int next_layer, int hint_layer, int hint_n, int topk, bool demand_reads) {
    const bool hinted = hint_n && next_layer >= 0 && hint_layer == next_layer;
    return {next_layer, hinted ? std::min(topk, hint_n) : 0, hinted, !demand_reads};
}
// How likely the next layer selects a novel expert of a hint rank: the share of the rank's novel experts it selected,
// by the rule of succession (no evidence: one half).
inline double prefetch_use_probability(uint64_t selected, uint64_t novel) {
    return (double(selected) + 1.0) / (double(novel) + 2.0);
}
// A speculative read's worth in units of one read. p is the chance the next layer uses the expert.
// Measured from the start of the drive's idle window, issue_us is when the read is issued and start_us
// is when the drive starts it. These coincide for serial reads. Queued reads may start later.
// read_us is the read duration and windows holds observed gaps (length in us, weight). If the window ends
// with a fraction r of the read left, using the expert saves the completed fraction (1 - r).
// A wrong read competes with new demand with estimated probability (1 - no_demand_probability).
// The score is p * (1 - r) - (1 - p) * (1 - no_demand_probability) * r. An issued read that has not started has
// r = 1. A read not yet issued can be dropped at no cost. With no observed window the score is p.
inline double prefetch_read_value(double p, double issue_us, double start_us, double read_us,
        const std::vector<std::pair<double, double>> & windows, double no_demand_probability = 0.0) {
    const double remaining_cost = 1.0 - (1.0 - p) * no_demand_probability;
    double value = 0, weight = 0;
    for (const auto & w : windows) {
        weight += w.second;
        if (w.first >= start_us + read_us) { value += w.second * p; }
        else if (w.first > start_us) { value += w.second * (p - remaining_cost * ((start_us + read_us - w.first) / read_us)); }
        else if (w.first > issue_us) { value -= w.second * (1.0 - p) * (1.0 - no_demand_probability); }
    }
    return weight > 0 ? value / weight : p;
}
// How many of a plan's reads, taken in order, to keep: the run whose summed worth (prefetch_read_value) is largest,
// none if no run is worth anything. A read the window ends before is never issued and costs nothing, so a read past
// a stretch of windows that end can be worth something again in the longer ones.
inline size_t best_read_run(const std::vector<double> & worth) {
    double total = 0, best_total = 0;
    size_t best = 0;
    for (size_t i = 0; i < worth.size(); ++i) {
        total += worth[i];
        if (total > best_total) { best_total = total; best = i + 1; }
    }
    return best;
}
struct prefetch_rank { bool novel, skipped, request; };
inline prefetch_rank plan_prefetch_rank(int32_t expert, bool held, bool cached, int rank, int topk) {
    return {expert >= 0 && !held && !cached, expert >= 0 && held && rank < topk, expert >= 0 && !held && rank < topk};
}

// Grouped-prefill feedback is measured by the executor, then applied before
// the next layer builds its table. The two stages deliberately leave the
// backend-cost observation between fitting expert lines and fitting overhead.
struct prefill_feedback {
    ssd_prefill_fit gpu, host;
    double upload_us, ssd_upload_us, engine_overhead_us, transient_wait_us;
    double output_add_us, total_worker_us, read_wait_us;
    uint64_t read_bytes;
    double read_us;
    int ntokens;
};
struct prefill_fit_result {
    double gpu_lane_us, gpu_overhead_us;
    ssd_prefill_overhead_fit overhead;
};
inline prefill_fit_result observe_prefill_lines(prefill_learning & learning, cost_lines & cost,
        const cost_lines & prior, const prefill_feedback & f) {
    const double upload_us = f.upload_us + f.ssd_upload_us;
    const bool gpu_work = f.gpu.n + f.host.n > 0.0;
    const bool engine = f.engine_overhead_us > 0.0;
    const double gpu_lane_us = f.gpu.t + f.host.t + (engine ? f.transient_wait_us : upload_us);
    const double gpu_overhead_us = !gpu_work ? 0.0 : f.output_add_us + (engine ? f.engine_overhead_us :
        std::max(0.0, f.total_worker_us - f.read_wait_us - gpu_lane_us));
    // each line from the last layers that measured it; narrow-spread tail passes cannot evict wide passes
    push_prefill_fit(learning.cpu, learning.cpu_fit, learning.window);
    push_prefill_fit(learning.gpu, f.gpu, learning.window);
    push_prefill_fit(learning.gpu_host, f.host, learning.window);
    if (gpu_work) { learning.overhead.push({ double(f.ntokens), gpu_overhead_us }, learning.window); }
    if (f.read_bytes > 0 && f.read_us > 0.0) { learning.reads = { double(f.read_bytes), f.read_us }; }
    ssd_prefill_fit cpu, gpu, gpu_host;
    ssd_prefill_overhead_fit overhead;
    for (const auto & s : learning.cpu.items) { cpu.add(s); }
    for (const auto & s : learning.gpu.items) { gpu.add(s); }
    for (const auto & s : learning.gpu_host.items) { gpu_host.add(s); }
    for (const auto & s : learning.overhead.items) { overhead.add(int(s.tokens), s.us); }
    ssd_prefill_fit_line(cpu, prior.cpu_fixed_us, prior.cpu_route_us, cost.cpu_fixed_us, cost.cpu_route_us);
    ssd_prefill_fit_line(gpu, prior.gpu_fixed_us, prior.gpu_route_us, cost.gpu_fixed_us, cost.gpu_route_us);
    ssd_prefill_fit_line(gpu_host, prior.gpu_host_fixed_us > 0 || prior.gpu_host_route_us > 0 ? prior.gpu_host_fixed_us :
        prior.gpu_fixed_us, prior.gpu_host_fixed_us > 0 || prior.gpu_host_route_us > 0 ? prior.gpu_host_route_us :
        prior.gpu_route_us, cost.gpu_host_fixed_us, cost.gpu_host_route_us);
    return { gpu_lane_us, gpu_overhead_us, overhead };
}
inline void observe_prefill_overhead(prefill_learning & learning, cost_lines & cost,
        const ssd_prefill_overhead_fit & overhead, double row_prior) {
    overhead.fit(row_prior, cost.gpu_overhead_fixed_us, cost.gpu_token_us);
    ++learning.calibrations;
}

// Only metadata crosses the prefill policy boundary. Payload addresses, cache
// leases and their lifetime stay with the executor; this scratch is reused.
struct prefill_expert { int32_t id; bool resident, ram, leased; uint64_t bytes; };
struct prefill_choice { size_t index; int source; }; // 0: RAM, 1: SSD
struct prefill_selection {
    std::vector<prefill_choice> chosen;
    size_t ram_candidates = 0, ssd_candidates = 0, ssd_limit = 0;
    double time_before = 0, time_after = 0, cpu_before = 0, gpu_before = 0;
    double cpu_after = 0, gpu_after = 0, link_after = 0;
    bool in_ring = false;
    ssd_place_result placed;
};
struct prefill_input {
    const std::vector<prefill_expert> & experts;
    const std::vector<int> & routes;
    const std::vector<ssd_place_item> & items;
    const ssd_place_table & table;
    int ntokens;
    size_t ssd_staging_limit, ring_slots;
};
struct prefill_candidates {
    size_t ram_candidates = 0, ssd_candidates = 0, ssd_limit = 0;
};
// The experts a layer could move to the GPU: from a leased RAM entry, or from the drive.
inline prefill_candidates count_prefill(const prefill_input & in, uint64_t & candidate_count) {
    const auto & source = in.experts;
    prefill_candidates out;
    for (size_t i = 0; i < source.size(); ++i) {
        if (source[i].resident || in.routes[i] <= 0) { continue; }
        if (source[i].ram && source[i].leased) { ++out.ram_candidates; }
        else if (!source[i].ram) { ++out.ssd_candidates; }
    }
    candidate_count = out.ssd_candidates;
    out.ssd_limit = in.ssd_staging_limit;
    return out;
}
inline prefill_selection plan_prefill(const prefill_input & in, const prefill_candidates & counted, bool & in_place) {
    const auto & source = in.experts;
    const auto & table = in.table;
    prefill_selection out;
    out.ram_candidates = counted.ram_candidates; out.ssd_candidates = counted.ssd_candidates;
    out.ssd_limit = counted.ssd_limit;
    ssd_place_limits limits;
    limits.reads = out.ssd_limit;
    out.placed = ssd_place_layer(table, in.ntokens, in.ring_slots, in.items.data(), in.items.size(), limits);
    in_place = !table.one(in.ntokens) && out.placed.in_place;
    for (size_t i : out.placed.moved) { out.chosen.push_back({ i, source[i].ram ? 0 : 1 }); }
    out.time_before = out.placed.time_none; out.time_after = out.placed.time; out.in_ring = out.placed.ring;
    for (size_t i = 0; i < source.size(); ++i) {
        if (!source[i].resident) { out.cpu_before += table.cpu(in.ntokens, in.routes[i]); }
    }
    out.cpu_after = out.placed.cpu; out.gpu_after = out.placed.gpu_lane; out.link_after = out.placed.link;
    return out;
}

// What a decode use of an expert outside the GPU tier costs: from the RAM cache, its compute by the faster processor
// that can take it; from the drive, no less than its share of the layer's reads (io_us over its `ssd` drive experts).
struct expert_use_costs { double ram_us = 0, drive_us = 0; };
inline expert_use_costs miss_costs(size_t ssd, double cpu_expert_us, double io_us, bool in_place, double host_expert_us) {
    double compute = cpu_expert_us;
    if (in_place && host_expert_us > 0) { compute = std::min(compute, host_expert_us); }
    return { compute, ssd ? std::max(compute, io_us / double(ssd)) : 0.0 };
}

// Coverage-preserving elastic prefix homing on unified memory:
// returns the largest additional prefix `add` in [0, min(max_fit, unheld_layer_bytes.size())] whose
// unified bytes fit `host_budget` (free headroom + reclaimable caches) and either reach full-fit
// (tail == 0) or leave residual host budget R(add) = host_budget - H(add) >= min_tail_coverage * U(add)
// for the remaining unheld unified tail (including any `ineligible_unheld_bytes`).
inline size_t uma_homing_prefix(
        const std::vector<uint64_t> & unheld_layer_bytes,
        uint64_t host_budget,
        size_t max_fit,
        double min_tail_coverage = 0.70,
        uint64_t ineligible_unheld_bytes = 0) {
    const size_t n = unheld_layer_bytes.size();
    const size_t limit = std::min(max_fit, n);
    const auto sat_add = [](uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; };
    uint64_t total_unheld = ineligible_unheld_bytes;
    for (uint64_t b : unheld_layer_bytes) { total_unheld = sat_add(total_unheld, b); }
    if (total_unheld == 0) { return limit; }
    std::vector<uint64_t> prefix(limit + 1, 0);
    for (size_t i = 0; i < limit; ++i) {
        prefix[i + 1] = sat_add(prefix[i], unheld_layer_bytes[i]);
    }
    for (size_t add = limit; add > 0; --add) {
        const uint64_t added = prefix[add];
        if (added > host_budget) { continue; }
        const uint64_t residual = host_budget - added;
        const uint64_t tail = total_unheld >= added ? total_unheld - added : 0;
        if (tail == 0 || double(residual) >= min_tail_coverage * double(tail)) {
            return add;
        }
    }
    return 0;
}

struct discrete_homing_layer {
    uint64_t bytes = 0;
    size_t   device = 0;
    bool     is_draft = false;
};

struct discrete_homing_plan {
    size_t   add = 0;
    uint64_t planned_bytes = 0;
    uint64_t tail_bytes = 0;
    uint64_t tier_residual_bytes = 0;
    bool     mtp_tail_rule = false;
};

// Coverage-preserving elastic prefix homing on discrete GPU(s) with a per-expert VRAM residency tier.
// Each layer in `unheld_layers` belongs to a device in [0, n_devs). A prefix [0, add) must fit every
// device's `dev_avail` and the aggregate `total_budget`, and leave either zero tail on each active device
// or residual tier VRAM >= `min_tail_coverage` of that device's unheld tail (and at least
// `min_tier_headroom_bytes` of raw VRAM so tier initialization never fails). When `max_fit` holds every
// trunk routed layer and only appended draft/NextN layer(s) remain unheld (with no ineligible layers),
// `max_fit` is also admitted if either tier VRAM or `host_ram_budget` covers >= `min_tail_coverage` of
// those draft bytes (preserving `min_tier_headroom_bytes` per draft device). When `full_trunk_only` is
// true (decode probe), partial trunk prefixes are rejected so probe timing never double-counts split
// trunk layers, while a full-trunk hold with only draft tail unheld is still allowed.
inline discrete_homing_plan discrete_tier_homing_prefix(
        const std::vector<discrete_homing_layer> & unheld_layers,
        const std::vector<uint64_t> & dev_avail,
        const std::vector<uint64_t> & dev_tier_budget,
        uint64_t total_budget,
        uint64_t host_ram_budget = 0,
        double min_tail_coverage = 0.70,
        uint64_t ineligible_unheld_bytes = 0,
        uint64_t min_tier_headroom_bytes = 0,
        bool full_trunk_only = false) {
    discrete_homing_plan none{};
    const size_t n = unheld_layers.size();
    const size_t n_devs = std::min(dev_avail.size(), dev_tier_budget.size());
    if (n == 0 || n_devs == 0) { return none; }

    const auto sat_add = [](uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; };
    std::vector<uint64_t> total_on_dev(n_devs, 0);
    uint64_t total_unheld = ineligible_unheld_bytes;
    for (const auto & l : unheld_layers) {
        if (l.device >= n_devs) { return none; }
        total_on_dev[l.device] = sat_add(total_on_dev[l.device], l.bytes);
        total_unheld = sat_add(total_unheld, l.bytes);
    }

    std::vector<uint64_t> used_dev(n_devs, 0);
    uint64_t used_total = 0;
    size_t max_fit = 0;
    while (max_fit < n) {
        const auto & l = unheld_layers[max_fit];
        if (l.bytes > total_budget - used_total) { break; }
        if (l.bytes > dev_avail[l.device] - used_dev[l.device]) { break; }
        used_total += l.bytes;
        used_dev[l.device] += l.bytes;
        ++max_fit;
    }
    if (max_fit == 0) { return none; }

    const auto tail_is_draft_only = [&](size_t add) {
        if (ineligible_unheld_bytes > 0) { return false; }
        for (size_t i = add; i < n; ++i) {
            if (!unheld_layers[i].is_draft) { return false; }
        }
        return true;
    };

    const auto build_plan = [&](size_t add, bool mtp_rule) {
        discrete_homing_plan out{};
        out.add = add;
        out.mtp_tail_rule = mtp_rule;
        std::vector<uint64_t> added_dev(n_devs, 0);
        for (size_t i = 0; i < add; ++i) {
            out.planned_bytes = sat_add(out.planned_bytes, unheld_layers[i].bytes);
            added_dev[unheld_layers[i].device] = sat_add(added_dev[unheld_layers[i].device], unheld_layers[i].bytes);
        }
        out.tail_bytes = total_unheld >= out.planned_bytes ? total_unheld - out.planned_bytes : 0;
        if (out.tail_bytes > 0) {
            uint64_t sum_res = 0;
            for (size_t d = 0; d < n_devs; ++d) {
                const bool has_tail = total_on_dev[d] > added_dev[d] || (n_devs == 1 && ineligible_unheld_bytes > 0);
                if (!has_tail) { continue; }
                const uint64_t res_d = dev_tier_budget[d] > added_dev[d] ? dev_tier_budget[d] - added_dev[d] : 0;
                sum_res = sat_add(sum_res, res_d);
            }
            const uint64_t rem_total = total_budget >= out.planned_bytes ? total_budget - out.planned_bytes : 0;
            out.tier_residual_bytes = std::min(sum_res, rem_total);
        }
        return out;
    };

    size_t cov_add = 0;
    if (n_devs == 1) {
        std::vector<uint64_t> bytes(n, 0);
        for (size_t i = 0; i < n; ++i) { bytes[i] = unheld_layers[i].bytes; }
        const uint64_t tier_cap = std::min(dev_tier_budget[0], total_budget);
        size_t cand = uma_homing_prefix(bytes, tier_cap, max_fit, min_tail_coverage, ineligible_unheld_bytes);
        while (cand > 0) {
            const uint64_t added = build_plan(cand, false).planned_bytes;
            const uint64_t tail = total_unheld >= added ? total_unheld - added : 0;
            const uint64_t raw_res = dev_tier_budget[0] > added ? dev_tier_budget[0] - added : 0;
            if (tail == 0 || raw_res >= min_tier_headroom_bytes) {
                cov_add = cand;
                break;
            }
            cand = uma_homing_prefix(bytes, tier_cap, cand - 1, min_tail_coverage, ineligible_unheld_bytes);
        }
    } else {
        std::vector<uint64_t> added_dev = used_dev;
        uint64_t added_total = used_total;
        uint64_t agg_tier = 0;
        for (size_t d = 0; d < n_devs; ++d) { agg_tier = sat_add(agg_tier, dev_tier_budget[d]); }
        agg_tier = std::min(agg_tier, total_budget);

        for (size_t add = max_fit; add > 0; --add) {
            const uint64_t rem_total = total_budget >= added_total ? total_budget - added_total : 0;
            bool ok = true;
            uint64_t partial_res = 0;
            uint64_t partial_tail = 0;
            for (size_t d = 0; d < n_devs; ++d) {
                if (added_dev[d] == 0) { continue; }
                const uint64_t tail_d = total_on_dev[d] >= added_dev[d] ? total_on_dev[d] - added_dev[d] : 0;
                if (tail_d == 0) { continue; }
                if (added_dev[d] > dev_tier_budget[d]) { ok = false; break; }
                const uint64_t raw_res_d = dev_tier_budget[d] - added_dev[d];
                const uint64_t eff_res_d = std::min(raw_res_d, rem_total);
                if (raw_res_d < min_tier_headroom_bytes ||
                        double(eff_res_d) < min_tail_coverage * double(tail_d)) {
                    ok = false;
                    break;
                }
                partial_res = sat_add(partial_res, raw_res_d);
                partial_tail = sat_add(partial_tail, tail_d);
            }
            if (ok && partial_tail > 0 &&
                    double(std::min(partial_res, rem_total)) < min_tail_coverage * double(partial_tail)) {
                ok = false;
            }
            if (ok && ineligible_unheld_bytes > 0) {
                const uint64_t agg_tail = total_unheld >= added_total ? total_unheld - added_total : 0;
                if (added_total > agg_tier ||
                        double(agg_tier - added_total) < min_tail_coverage * double(agg_tail)) {
                    ok = false;
                }
            }
            if (ok) {
                cov_add = add;
                break;
            }
            const auto & drop = unheld_layers[add - 1];
            added_total -= drop.bytes;
            added_dev[drop.device] -= drop.bytes;
        }
    }

    // MTP-only tail rule: when `max_fit` holds every trunk routed layer and every remaining unheld
    // layer is a draft/NextN layer, admit `max_fit` if host RAM (or tier VRAM) covers >= min_tail_coverage
    // of those draft bytes while preserving `min_tier_headroom_bytes` per draft device.
    if (max_fit > cov_add && max_fit < n && tail_is_draft_only(max_fit)) {
        std::vector<uint64_t> draft_tail_dev(n_devs, 0);
        uint64_t draft_tail_total = 0;
        for (size_t i = max_fit; i < n; ++i) {
            const auto & l = unheld_layers[i];
            draft_tail_dev[l.device] = sat_add(draft_tail_dev[l.device], l.bytes);
            draft_tail_total = sat_add(draft_tail_total, l.bytes);
        }
        const uint64_t rem_total = total_budget >= used_total ? total_budget - used_total : 0;
        bool headroom_ok = true;
        bool tier_covers = true;
        uint64_t sum_draft_res = 0;
        for (size_t d = 0; d < n_devs; ++d) {
            if (draft_tail_dev[d] == 0) { continue; }
            const uint64_t raw_res_d = dev_tier_budget[d] > used_dev[d] ? dev_tier_budget[d] - used_dev[d] : 0;
            const uint64_t eff_res_d = std::min(raw_res_d, rem_total);
            if (raw_res_d < min_tier_headroom_bytes) { headroom_ok = false; }
            if (double(eff_res_d) < min_tail_coverage * double(draft_tail_dev[d])) { tier_covers = false; }
            sum_draft_res = sat_add(sum_draft_res, raw_res_d);
        }
        if (double(std::min(sum_draft_res, rem_total)) < min_tail_coverage * double(draft_tail_total)) {
            tier_covers = false;
        }
        const bool host_covers = double(host_ram_budget) >= min_tail_coverage * double(draft_tail_total);
        if (headroom_ok && (host_covers || tier_covers)) {
            return build_plan(max_fit, /*mtp_rule=*/true);
        }
    }

    if (cov_add > 0) {
        if (full_trunk_only && !tail_is_draft_only(cov_add)) {
            return none;
        }
        return build_plan(cov_add, /*mtp_rule=*/false);
    }
    return none;
}

// Minimum discrete-GPU driver headroom retained by each backend's per-expert VRAM tier:
//   - Vulkan: 384 MiB (matches vk_tier::driver_margin_mib)
//   - CUDA / ROCm / MUSA (and default discrete backends): 64 MiB (matches vram-tier's driver_margin_mib)
inline uint64_t discrete_driver_margin_bytes(std::string_view reg_name) noexcept {
    if (reg_name == "Vulkan") {
        return 384ULL << 20;
    }
    return 64ULL << 20;
}

// Per-device safety headroom for elastic full-fit expert homing (`all_fit_on_devs` and `plain_target_fits`):
//   - Unified memory (UMA): min(128 MiB, total / 16) (host ledger enforces its own floor).
//   - Discrete Vulkan: min(384 MiB, total / 16), clamped >= min(384 MiB, total) when tier_capable.
//   - Discrete CUDA / ROCm / MUSA (with elastic give_expert_layers): min(256 MiB, total / 16),
//     clamped >= min(64 MiB, total) when tier_capable.
//   - Other discrete backends: min(512 MiB, total / 16), clamped >= min(driver_margin, total) when tier_capable.
inline uint64_t elastic_full_fit_safety_bytes(
        bool shared, bool tier_capable, std::string_view reg_name, uint64_t total) noexcept {
    uint64_t cap = 512ULL << 20;
    if (shared) {
        cap = 128ULL << 20;
    } else if (reg_name == "Vulkan") {
        cap = 384ULL << 20;
    } else if (reg_name == "CUDA" || reg_name == "ROCm" || reg_name == "MUSA") {
        cap = 256ULL << 20;
    }
    uint64_t safety = total > 0 ? std::min<uint64_t>(cap, total / 16) : cap;
    if (!shared && tier_capable && total > 0) {
        const uint64_t margin = discrete_driver_margin_bytes(reg_name);
        safety = std::max<uint64_t>(safety, std::min<uint64_t>(margin, total));
    }
    return safety;
}

// Measured-cost placement policy between GPU-mapped decode slots (resolve_rows + main-graph
// GGML_OP_MUL_MAT_ID) and the overlapping CPU-sink (+ GPU host-lane) executor.
//
// Mapped decode waits for all missing reads of a layer (`placed.drive`) before the GPU computes
// all experts serially (`resolve_overhead_us + mapped_out_us`). The CPU-sink path overlaps ready
// experts and early up/gate halves with in-flight reads (`placed.time + sink_tail_us`, from
// `ssd_place_layer`). Because both share `placed.drive`, mapped decode wins on a layer when its
// exposed post-read cost is smaller than the CPU-sink's exposed post-read compute.
//
// `mapped_out_us` is measured directly from paired adjacent-token inter-layer wall gaps
// (`gap_mapped - gap_sink` on the same layer index), cancelling out intervening attention, dense
// layers, and shared experts. Before gap calibration (or when deciding whether to defer initial
// multi-GB page wiring), mapped GPU cost is lower-bounded from active expert bytes at a conservative
// unified-memory bandwidth prior (`1.5 us/MB` ~= 667 GB/s, strictly faster than M3 Max 400 GB/s and
// M5 Max 546 GB/s and near M3 Ultra 800 GB/s; compare graph-lane.cpp's 5.0 us/MB read prior).
//
// Hysteresis and switch costs derive from measured runtime data rather than fixed tuneables:
// - Per-layer deadband: measured EMA mean absolute deviation (`ema_sink_dev_us`) of `sink_exposed`,
//   floored at half one measured per-layer dispatch quantum (`0.5 * dispatch_us()`).
// - Graph switch/rebuild amortization (`switch_cost_us()`): one decode pass of measured per-layer
//   dispatch overhead (`n_layers * dispatch_us()`), scaling with model depth and host speed.
// - Unmapped -> mapped wiring amortization (`wiring_cost_us()`): measured two-thread Metal page
//   wiring rate (`4000 us/GB`, from 0.16 s per 40 GB wired in `map_slots`).
// - Initial wiring deferral (`should_defer_initial()`): defers Token 1 wiring only when deferred
//   experts exceed resident cache capacity (capacity misses are possible) and wiring cost exceeds
//   one graph dispatch pass (`wiring_cost_us(committed_bytes) > switch_cost_us()`).
struct mapped_decode_policy {
    // Measured two-thread Metal host-memory page-wiring rate (0.16 s / 40 GB = 4000 us/GB).
    static constexpr double wire_us_per_gb = 4000.0;
    // Conservative lower-bound GPU weight read time per MB (~667 GB/s unified memory bandwidth).
    static constexpr double prior_gpu_us_per_mb = 1.5;
    // Initial per-layer CPU-GPU dispatch floor before the first sink layer reports `fixed_us` / `resolve_overhead_us`.
    static constexpr double default_dispatch_us = 50.0;

    struct layer_state {
        bool prefer_mapped = true;
        double ema_sink_exposed_us = 0.0;
        double ema_sink_dev_us = 0.0;
        double ema_sink_no_io_us = 0.0;
        double ema_drive_us = 0.0;
        double ema_unique_ratio = 1.0;
        double ema_nslots = 0.0;
        uint64_t samples = 0;
    };
    struct mode_state {
        std::vector<layer_state> layers;
        double accrued_switch_us = 0.0;
        bool evaluated = false;
    };
    struct gap_obs {
        double us = 0.0;
        uint64_t token = 0;
        bool valid = false;
        bool clean = false;
    };

    std::vector<size_t> layer_format;
    std::vector<double> format_bytes;
    std::vector<double> format_mapped_out_us;
    std::array<mode_state, 2> modes; // 0: single-token (ntokens == 1), 1: multi-row (ntokens > 1)
    std::vector<gap_obs> sink_gap;
    std::vector<gap_obs> mapped_gap;

    uint64_t last_calibrated_token = 0;
    bool calibrated = false;
    bool calibrated_clean = false;
    bool probe_active = false;
    bool initial_deferred = false;
    bool initial_evaluated = false;
    std::vector<uint8_t> probe_layers;
    double global_mapped_out_us = 0.0;

    double sink_tail_io_us = 0.0;
    uint64_t sink_tail_io_count = 0;
    double resolve_overhead_us = 0.0;
    uint64_t resolve_overhead_count = 0;
    double last_fixed_us = 0.0;

    void init(size_t n_layers, const std::vector<double> & fmt_bytes, const std::vector<size_t> & lyr_fmt) {
        layer_format = lyr_fmt;
        format_bytes = fmt_bytes;
        if (format_bytes.empty()) { format_bytes.assign(1, 1.0); }
        if (layer_format.size() != n_layers) { layer_format.assign(n_layers, 0); }
        for (size_t & f : layer_format) {
            if (f >= format_bytes.size()) { f = 0; }
        }
        format_mapped_out_us.assign(format_bytes.size(), 0.0);
        for (auto & m : modes) {
            m = {};
            m.layers.assign(n_layers, layer_state{});
        }
        // Single-row mode starts eligible/mapped until deferred or demoted; multi-row mode remains
        // unevaluated until priced in decide() so an observation alone never reactivates mappings.
        modes[0].evaluated = true;
        modes[1].evaluated = false;
        for (auto & l : modes[1].layers) { l.prefer_mapped = false; }
        sink_gap.assign(n_layers, gap_obs{});
        mapped_gap.assign(n_layers, gap_obs{});
        probe_layers.assign(n_layers, 0);
        last_calibrated_token = 0;
        calibrated = false;
        calibrated_clean = false;
        probe_active = false;
        initial_deferred = false;
        initial_evaluated = false;
        global_mapped_out_us = 0.0;
        sink_tail_io_us = 0.0;
        sink_tail_io_count = 0;
        resolve_overhead_us = 0.0;
        resolve_overhead_count = 0;
        last_fixed_us = 0.0;
    }

    size_t n_layers() const noexcept { return layer_format.size(); }

    double dispatch_us() const noexcept {
        const double measured = std::max(
            resolve_overhead_count > 0 ? resolve_overhead_us : 0.0,
            last_fixed_us);
        return measured > 0.0 ? measured : default_dispatch_us;
    }

    // One full-model pass of measured per-layer dispatch overhead: scales graph rebuild/probe cost
    // with model depth and host dispatch latency.
    double switch_cost_us() const noexcept {
        return double(std::max<size_t>(1, layer_format.size())) * dispatch_us();
    }

    static double wiring_cost_us(uint64_t committed_bytes) noexcept {
        return (double(committed_bytes) / 1e9) * wire_us_per_gb;
    }

    // Defer Token 1 wiring only when capacity misses are possible (deferred experts exceed resident
    // cache bytes) and speculative page wiring would cost more than one graph dispatch pass.
    bool should_defer_initial(uint64_t committed_bytes, uint64_t deferred_expert_bytes) const noexcept {
        if (layer_format.empty() || committed_bytes == 0 || deferred_expert_bytes == 0) { return false; }
        return committed_bytes < deferred_expert_bytes && wiring_cost_us(committed_bytes) > switch_cost_us();
    }

    void defer_initial() noexcept {
        initial_deferred = true;
        initial_evaluated = false;
        modes[0].evaluated = false;
    }

    bool prefer_mapped(size_t layer_index, int ntokens) const noexcept {
        const size_t mode = ntokens > 1 ? 1 : 0;
        if (layer_index >= layer_format.size()) { return true; }
        if (modes[mode].evaluated) { return modes[mode].layers[layer_index].prefer_mapped; }
        // Unevaluated multi-row mode inherits single-row's evaluated state (or true during initial deferral)
        // so it uses already-mapped slots on cache-friendly models without triggering new mappings when
        // single-row has demoted to CPU-sink.
        return modes[0].evaluated ? modes[0].layers[layer_index].prefer_mapped : true;
    }

    bool any_mapped() const noexcept {
        for (const auto & m : modes) {
            if (!m.evaluated) { continue; }
            for (const auto & l : m.layers) {
                if (l.prefer_mapped) { return true; }
            }
        }
        return false;
    }

    // Whether layer `i` should keep its device slot buffer mapped right now.
    // Only evaluated modes activate device mappings: an observation in an unevaluated mode cannot
    // trigger settle() or page wiring before decide() prices it.
    bool layer_mapped_active(size_t layer_index) const noexcept {
        if (layer_index >= layer_format.size()) { return true; }
        if (probe_active) { return true; }
        if (modes[0].evaluated && modes[0].layers[layer_index].prefer_mapped) { return true; }
        return modes[1].evaluated && modes[1].layers[layer_index].prefer_mapped;
    }

    // Whether the device should keep any slot buffers mapped right now.
    bool any_mapped_active() const noexcept {
        for (size_t i = 0; i < layer_format.size(); ++i) {
            if (layer_mapped_active(i)) { return true; }
        }
        return false;
    }

    size_t mapped_count(int ntokens) const noexcept {
        const size_t mode = ntokens > 1 ? 1 : 0;
        size_t count = 0;
        for (size_t i = 0; i < layer_format.size(); ++i) {
            if (prefer_mapped(i, ntokens)) { ++count; }
        }
        (void) mode;
        return count;
    }

    double layer_deadband_us(const layer_state & ls) const noexcept {
        return std::max(0.5 * dispatch_us(), ls.ema_sink_dev_us);
    }

    // I/O overlap is material only when in-flight reads hide more than one full per-layer dispatch
    // quantum (and one measured MAD) of CPU compute; tiny fixtures with sub-dispatch compute stay mapped.
    bool is_io_overlapped(const layer_state & ls) const noexcept {
        return ls.ema_drive_us > 0.0 &&
            ls.ema_sink_exposed_us + std::max(dispatch_us(), ls.ema_sink_dev_us) < ls.ema_sink_no_io_us;
    }

    // Conservative lower-bound estimate of mapped GPU exposed time for layer `i` before gap calibration.
    double prior_mapped_exposed_us(size_t layer_index, const layer_state & ls) const noexcept {
        const size_t f = layer_format[layer_index];
        const double expert_mb = (f < format_bytes.size() && format_bytes[f] > 0.0)
            ? (format_bytes[f] / 1e6) : 0.0;
        const double active_mb = expert_mb * std::max(1.0, ls.ema_nslots) * ls.ema_unique_ratio;
        const double resolve_est = resolve_overhead_count > 0
            ? resolve_overhead_us : std::max(0.5 * default_dispatch_us, last_fixed_us);
        return resolve_est + prior_gpu_us_per_mb * active_mb;
    }

    double estimated_mapped_exposed_us(size_t layer_index, const layer_state & ls) const noexcept {
        if (calibrated) {
            const double mapped_out = format_mapped_out_us[layer_format[layer_index]] * ls.ema_unique_ratio;
            return resolve_overhead_us + mapped_out;
        }
        return prior_mapped_exposed_us(layer_index, ls);
    }

    static double median_of(std::vector<double> values) {
        if (values.empty()) { return 0.0; }
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2;
        return (values.size() & 1u) != 0u
            ? values[mid]
            : values[mid - 1] + 0.5 * (values[mid] - values[mid - 1]);
    }

    static void update_overhead(double & ema, uint64_t & count, double sample) {
        if (!std::isfinite(sample) || sample < 0.0) { return; }
        if (count == 0 || (count <= 2 && ema > 0.0 && sample < ema * 0.25)) {
            ema = sample;
            ++count;
            return;
        }
        const double cap = std::max(4.0 * ema, ema + 200.0);
        ema = 0.9 * ema + 0.1 * std::min(sample, cap);
        ++count;
    }

    // Unbiased signed residual EMA: symmetric clamping avoids the upward drift of clamping negative
    // residuals to zero on noisy I/O-overlapping layers.
    static void update_signed_residual(double & ema, uint64_t & count, double sample) {
        if (!std::isfinite(sample)) { return; }
        const double bounded = std::clamp(sample, -500.0, 500.0);
        if (count == 0) {
            ema = bounded;
            ++count;
            return;
        }
        const double clamped = std::clamp(bounded, ema - 200.0, ema + 200.0);
        ema = 0.9 * ema + 0.1 * clamped;
        ++count;
    }

    void observe_gap(size_t layer_index, bool mapped, int ntokens, uint64_t token, double gap_us, bool clean) {
        if (ntokens != 1 || layer_index >= sink_gap.size() || !std::isfinite(gap_us) || !(gap_us > 0.0)) { return; }
        gap_obs & slot = mapped ? mapped_gap[layer_index] : sink_gap[layer_index];
        slot = { gap_us, token, true, clean };
    }

    bool calibrate_mapped_out(uint64_t current_token) {
        struct pair_sample { size_t layer; double delta; bool clean; };
        std::vector<pair_sample> all_pairs;
        std::vector<pair_sample> clean_pairs;
        for (size_t i = 0; i < sink_gap.size(); ++i) {
            const auto & sg = sink_gap[i];
            const auto & mg = mapped_gap[i];
            if (!sg.valid || !mg.valid) { continue; }
            const uint64_t newest = std::max(sg.token, mg.token);
            const uint64_t diff = sg.token >= mg.token ? (sg.token - mg.token) : (mg.token - sg.token);
            if (newest <= last_calibrated_token || diff > 4) { continue; }
            const pair_sample ps{ i, mg.us - sg.us, sg.clean && mg.clean };
            all_pairs.push_back(ps);
            if (ps.clean) { clean_pairs.push_back(ps); }
        }
        if (all_pairs.empty()) { return false; }
        // Never overwrite an already-clean calibration with wiring-dirty pairs.
        if (calibrated_clean && clean_pairs.empty()) { return false; }
        const bool use_clean = !clean_pairs.empty() &&
            (calibrated_clean || clean_pairs.size() >= std::min<size_t>(4, (all_pairs.size() + 1) / 2));
        const auto & chosen = use_clean ? clean_pairs : all_pairs;
        if (chosen.empty()) { return false; }

        std::vector<double> deltas;
        std::vector<double> ref_byte_samples;
        std::vector<std::vector<double>> fmt_deltas(format_bytes.size());
        deltas.reserve(chosen.size());
        ref_byte_samples.reserve(chosen.size());
        for (const auto & p : chosen) {
            deltas.push_back(p.delta);
            const size_t f = layer_format[p.layer];
            if (format_bytes[f] > 0.0) { ref_byte_samples.push_back(format_bytes[f]); }
            fmt_deltas[f].push_back(p.delta);
        }
        const double med_all = std::max(0.0, median_of(deltas));
        const double ref_bytes = median_of(ref_byte_samples);
        const bool reseed = !calibrated || (use_clean && !calibrated_clean);
        global_mapped_out_us = reseed ? med_all : 0.8 * global_mapped_out_us + 0.2 * med_all;
        for (size_t f = 0; f < format_bytes.size(); ++f) {
            if (fmt_deltas[f].size() >= 3) {
                const double med_f = std::max(0.0, median_of(fmt_deltas[f]));
                format_mapped_out_us[f] = reseed ? med_f : 0.8 * format_mapped_out_us[f] + 0.2 * med_f;
            } else {
                const double scale = (ref_bytes > 0.0 && format_bytes[f] > 0.0) ? format_bytes[f] / ref_bytes : 1.0;
                format_mapped_out_us[f] = global_mapped_out_us * scale;
            }
        }
        calibrated = true;
        if (use_clean) { calibrated_clean = true; }
        last_calibrated_token = current_token;
        return true;
    }

    void observe_layer(size_t layer_index, int ntokens, int nslots, size_t unique_experts, bool mapped,
            double placed_time_us, double placed_drive_us, double cpu_only_no_io_us, double fallback_fixed_us,
            double total_us, double io_or_wait_us, bool has_io, bool has_pending) {
        const size_t mode = ntokens > 1 ? 1 : 0;
        if (layer_index >= modes[mode].layers.size()) { return; }
        if (!std::isfinite(placed_time_us) || !std::isfinite(placed_drive_us) || !std::isfinite(cpu_only_no_io_us)) {
            return;
        }
        const double model_exposed = std::max(0.0, placed_time_us - placed_drive_us);
        if (!mapped) {
            if (has_io && !has_pending && std::isfinite(total_us) && std::isfinite(io_or_wait_us) && io_or_wait_us > 0.0) {
                const double actual_exposed = std::max(0.0, total_us - io_or_wait_us);
                update_signed_residual(sink_tail_io_us, sink_tail_io_count, actual_exposed - model_exposed);
            }
        } else if (std::isfinite(total_us) && std::isfinite(io_or_wait_us)) {
            update_overhead(resolve_overhead_us, resolve_overhead_count, std::max(0.0, total_us - io_or_wait_us));
        }

        const double tail_hit = std::max(0.0, std::isfinite(fallback_fixed_us) ? fallback_fixed_us : 0.0);
        if (tail_hit > 0.0) { last_fixed_us = tail_hit; }
        const double sink_exposed = placed_drive_us > 0.0
            ? std::max(0.0, model_exposed + (sink_tail_io_count ? sink_tail_io_us : tail_hit))
            : (model_exposed + tail_hit);
        const double sink_no_io = std::max(0.0, cpu_only_no_io_us) + tail_hit;
        const double unique_ratio = ntokens > 1
            ? std::max(1.0, double(unique_experts) / double(std::max(1, nslots)))
            : 1.0;
        const double nslots_d = double(std::max(1, nslots));

        auto & ls = modes[mode].layers[layer_index];
        if (ls.samples == 0) {
            ls.ema_sink_exposed_us = sink_exposed;
            ls.ema_sink_dev_us = 0.0;
            ls.ema_sink_no_io_us = sink_no_io;
            ls.ema_drive_us = std::max(0.0, placed_drive_us);
            ls.ema_unique_ratio = unique_ratio;
            ls.ema_nslots = nslots_d;
        } else {
            constexpr double alpha = 0.25;
            const double abs_dev = std::fabs(sink_exposed - ls.ema_sink_exposed_us);
            ls.ema_sink_exposed_us = (1.0 - alpha) * ls.ema_sink_exposed_us + alpha * sink_exposed;
            ls.ema_sink_dev_us = ls.samples == 1
                ? abs_dev
                : (1.0 - alpha) * ls.ema_sink_dev_us + alpha * abs_dev;
            ls.ema_sink_no_io_us = (1.0 - alpha) * ls.ema_sink_no_io_us + alpha * sink_no_io;
            ls.ema_drive_us = (1.0 - alpha) * ls.ema_drive_us + alpha * std::max(0.0, placed_drive_us);
            ls.ema_unique_ratio = (1.0 - alpha) * ls.ema_unique_ratio + alpha * unique_ratio;
            ls.ema_nslots = (1.0 - alpha) * ls.ema_nslots + alpha * nslots_d;
        }
        ++ls.samples;
    }

    // Evaluates the per-layer mapped vs CPU-sink placement for `ntokens` using the latest measured costs.
    // Returns true if one or more layers flipped mode.
    bool decide(int ntokens, uint64_t current_token, uint64_t committed_bytes = 0) {
        calibrate_mapped_out(current_token);
        const size_t mode = ntokens > 1 ? 1 : 0;
        auto & m = modes[mode];
        if (m.layers.empty()) { return false; }
        const double rebuild_us = switch_cost_us();

        // After a deferred initial CPU-sink token on a large RAM cache, evaluate every layer against the
        // conservative physical GPU lower-bound prior before committing to settle() and multi-GB Metal page wiring.
        if (initial_deferred && !initial_evaluated) {
            initial_deferred = false;
            initial_evaluated = true;
            m.evaluated = true;
            std::vector<uint8_t> want(m.layers.size(), 1);
            size_t want_mapped_count = 0;
            double total_saves_us = 0.0;
            double mapped_subset_saves_us = 0.0;
            for (size_t i = 0; i < m.layers.size(); ++i) {
                const auto & ls = m.layers[i];
                bool w = true;
                if (ls.samples > 0) {
                    const double mapped_exposed = prior_mapped_exposed_us(i, ls);
                    const double saves_us = ls.ema_sink_exposed_us - mapped_exposed;
                    const double deadband_us = layer_deadband_us(ls);
                    const bool io_overlapped = is_io_overlapped(ls);
                    total_saves_us += saves_us;
                    if (saves_us < -deadband_us && io_overlapped) {
                        w = false;
                    } else if (saves_us > 0.0) {
                        mapped_subset_saves_us += saves_us;
                    }
                }
                want[i] = w ? 1 : 0;
                want_mapped_count += w ? 1 : 0;
            }
            // If the model is net slower mapped and the few layers wanting mapped do not even save one
            // graph dispatch pass per token, keep all layers on CPU-sink so no multi-GB wiring occurs.
            if (want_mapped_count > 0 && want_mapped_count < m.layers.size() &&
                    total_saves_us < 0.0 && mapped_subset_saves_us < rebuild_us) {
                std::fill(want.begin(), want.end(), 0);
            }
            bool changed = false;
            for (size_t i = 0; i < m.layers.size(); ++i) {
                const bool w = want[i] != 0;
                if (m.layers[i].prefer_mapped != w) {
                    m.layers[i].prefer_mapped = w;
                    changed = true;
                }
            }
            m.accrued_switch_us = 0.0;
            return changed;
        }

        // Handle warm 1-token CPU-sink probe (single-row only) to calibrate exact mapped_out_us when
        // mapped decode is active on an I/O-overlapped workload.
        if (mode == 0 && probe_active) {
            probe_active = false;
            if (!calibrated) {
                // Warm probe finished without producing a paired interior gap (e.g., 1-layer model): restore mapped.
                bool changed = false;
                for (size_t i = 0; i < m.layers.size(); ++i) {
                    if (probe_layers[i] && !m.layers[i].prefer_mapped) {
                        m.layers[i].prefer_mapped = true;
                        changed = true;
                    }
                    probe_layers[i] = 0;
                }
                return changed;
            }
            std::fill(probe_layers.begin(), probe_layers.end(), 0);
            std::vector<uint8_t> want(m.layers.size(), 1);
            size_t want_mapped_count = 0;
            double total_saves_us = 0.0;
            double mapped_subset_saves_us = 0.0;
            for (size_t i = 0; i < m.layers.size(); ++i) {
                const auto & ls = m.layers[i];
                bool w = true;
                if (ls.samples > 0) {
                    const double mapped_exposed = estimated_mapped_exposed_us(i, ls);
                    const double saves_us = ls.ema_sink_exposed_us - mapped_exposed;
                    const double deadband_us = layer_deadband_us(ls);
                    const bool io_overlapped = is_io_overlapped(ls);
                    total_saves_us += saves_us;
                    if (saves_us < -deadband_us && io_overlapped) {
                        w = false;
                    } else if (saves_us > 0.0) {
                        mapped_subset_saves_us += saves_us;
                    }
                }
                want[i] = w ? 1 : 0;
                want_mapped_count += w ? 1 : 0;
            }
            if (want_mapped_count > 0 && want_mapped_count < m.layers.size() &&
                    total_saves_us < 0.0 && mapped_subset_saves_us < rebuild_us) {
                std::fill(want.begin(), want.end(), 0);
            }
            bool changed = false;
            for (size_t i = 0; i < m.layers.size(); ++i) {
                const bool w = want[i] != 0;
                if (m.layers[i].prefer_mapped != w) {
                    m.layers[i].prefer_mapped = w;
                    changed = true;
                }
            }
            m.accrued_switch_us = 0.0;
            return changed;
        }

        // Trigger a 1-token warm CPU-sink probe when uncalibrated single-row mapped decode has recorded a
        // warm mapped gap and I/O overlap hides enough compute to plausibly beat GPU execution.
        if (mode == 0 && !calibrated && m.evaluated) {
            bool has_warm_mapped_gap = false;
            for (const auto & mg : mapped_gap) {
                if (mg.valid && mg.token == current_token) { has_warm_mapped_gap = true; break; }
            }
            if (has_warm_mapped_gap) {
                double hidden_sum = 0.0;
                std::vector<uint8_t> cand(m.layers.size(), 0);
                for (size_t i = 0; i < m.layers.size(); ++i) {
                    const auto & ls = m.layers[i];
                    if (ls.samples == 0 || !ls.prefer_mapped || !is_io_overlapped(ls)) { continue; }
                    if (ls.ema_sink_no_io_us <= 2.0 * dispatch_us()) { continue; }
                    if (ls.ema_sink_exposed_us <= 2.0 * prior_mapped_exposed_us(i, ls)) {
                        cand[i] = 1;
                        hidden_sum += ls.ema_sink_no_io_us - ls.ema_sink_exposed_us;
                    }
                }
                if (hidden_sum >= rebuild_us) {
                    probe_active = true;
                    probe_layers = cand;
                    for (size_t i = 0; i < m.layers.size(); ++i) {
                        if (cand[i]) { m.layers[i].prefer_mapped = false; }
                    }
                    return true;
                }
            }
        }

        const bool was_any_mapped = any_mapped_active();
        if (!m.evaluated) {
            // Seed a newly seen mode from whether device mappings already exist (so it never activates
            // multi-GB wiring without pricing itself and amortizing wiring_cost_us first).
            for (size_t i = 0; i < m.layers.size(); ++i) {
                m.layers[i].prefer_mapped = was_any_mapped && modes[0].evaluated && modes[0].layers[i].prefer_mapped;
            }
            m.evaluated = true;
        }

        std::vector<uint8_t> want(m.layers.size(), 1);
        double token_gain = 0.0;
        double total_saves_us = 0.0;
        double mapped_subset_saves_us = 0.0;
        size_t want_mapped_count = 0;
        bool any_diff = false;
        for (size_t i = 0; i < m.layers.size(); ++i) {
            const auto & ls = m.layers[i];
            want[i] = ls.prefer_mapped ? 1 : 0;
            if (ls.samples == 0) { want_mapped_count += want[i]; continue; }
            const double mapped_exposed = estimated_mapped_exposed_us(i, ls);
            const double saves_us = ls.ema_sink_exposed_us - mapped_exposed;
            const double deadband_us = layer_deadband_us(ls);
            const bool io_overlapped = is_io_overlapped(ls);
            total_saves_us += saves_us;
            bool next = ls.prefer_mapped;
            if (ls.prefer_mapped) {
                if (saves_us < -deadband_us && io_overlapped) {
                    next = false;
                }
            } else {
                if (saves_us > deadband_us) {
                    next = true;
                }
            }
            if (next && saves_us > 0.0) { mapped_subset_saves_us += saves_us; }
            want[i] = next ? 1 : 0;
            want_mapped_count += next ? 1 : 0;
        }
        if (want_mapped_count > 0 && want_mapped_count < m.layers.size() &&
                total_saves_us < 0.0 && mapped_subset_saves_us < rebuild_us) {
            std::fill(want.begin(), want.end(), 0);
            want_mapped_count = 0;
        }
        for (size_t i = 0; i < m.layers.size(); ++i) {
            const auto & ls = m.layers[i];
            const bool next = want[i] != 0;
            if (next != ls.prefer_mapped) {
                const double mapped_exposed = estimated_mapped_exposed_us(i, ls);
                const double saves_us = ls.ema_sink_exposed_us - mapped_exposed;
                const double deadband_us = layer_deadband_us(ls);
                token_gain += std::max(0.0, std::abs(saves_us) - deadband_us);
                any_diff = true;
            }
        }
        if (any_diff && token_gain > 0.0) {
            m.accrued_switch_us += token_gain;
        } else {
            m.accrued_switch_us *= 0.5;
            return false;
        }
        const double wire_us = (!was_any_mapped && want_mapped_count > 0 && committed_bytes > 0)
            ? wiring_cost_us(committed_bytes) : 0.0;
        const double threshold_us = std::max(rebuild_us, wire_us);
        if (m.accrued_switch_us < threshold_us) { return false; }
        for (size_t i = 0; i < m.layers.size(); ++i) {
            m.layers[i].prefer_mapped = want[i] != 0;
        }
        m.accrued_switch_us = 0.0;
        return true;
    }
};

}} // namespace ssd::place
