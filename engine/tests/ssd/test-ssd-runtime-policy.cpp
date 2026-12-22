// Numeric policy contract: no backend, model, file, cache or worker is needed.
#include "../../ggml/src/ggml-ssd/place/runtime-policy.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <limits>

using namespace ssd::place;
static void check(bool ok, const char * message) {
    if (!ok) { std::fprintf(stderr, "runtime policy: %s\n", message); std::exit(1); }
}
static bool near(double a, double b) { return std::fabs(a - b) <= 1e-12 * std::max(1.0, std::max(std::fabs(a), std::fabs(b))); }

static void learning_contract() {
    decode_learning s;
    observe_expert(s, {100, 40, true, false});
    check(s.cpu_expert_us == 100 && s.early == .4 && s.cpu_alone_us == 100, "first expert supplies unscaled priors");
    observe_expert(s, {200, 100, true, true});
    check(s.cpu_expert_us == 110 && near(s.early, .41) && s.cpu_shared_us == 200 && s.cpu_moved() == 2,
        "per-expert updates preserve EMA and shared-DRAM slowdown");
    observe_read_rate(s, 1000, 10); observe_read_rate(s, 3000, 10);
    check(s.read_bytes_per_us == 120, "I/O observation updates rate after completion");
    observe_read_rate(s, 1, 0);
    check(s.read_bytes_per_us == 120, "zero-duration reads cannot train rate");
    check(observe_layer(s, 1000000, 10, 100, 80) == 0, "fixed lane overhead is nonnegative");
    for (int i = 1; i < 70; ++i) { observe_layer(s, uint64_t(i + 1) * 1000000, i + 10, 100, 110); }
    check(s.reads.size() == 64 && s.reads.front().first == 7 && s.reads.back().first == 70, "drive fit retains the last64 reading layers");
    const size_t before = s.reads.size(); observe_layer(s, 0, 99, 100, 110);
    check(s.reads.size() == before, "cache-only layers cannot evict read observations");

    // 0.7 CPUs of other work over 10 s, the counters within 0.5 CPU-s: one CPU stays with it.
    check(decode_reserve(0, 7e9, 10e9, 0.5e9) == 1, "measured other work rounds up to whole CPUs");
    check(decode_reserve(0, 0.2e9, 10e9, 0.1e9) == 1 && decode_reserve(3, 0, 10e9, 0) == 0, "any work keeps a CPU, none keeps none");
    // A band across a whole CPU (0.95..1.05) keeps the current choice; a narrower one decides.
    check(decode_reserve(1, 10e9, 10e9, 0.5e9) == 1 && decode_reserve(2, 10e9, 10e9, 0.5e9) == 2, "a straddling band keeps the choice");
    check(decode_reserve(1, 15e9, 10e9, 0.5e9) == 2, "a band past a whole CPU moves the choice");
    check(decode_reserve(2, 1e9, 0, 0) == 2, "no wall time measured keeps the choice");
    check(decode_participants(18, 18, 1) == 17 && decode_participants(16, 61, 2) == 16 && decode_participants(4, 4, 9) == 1,
          "decode keeps its pool within the CPUs the reserve leaves, and at least one thread");
}

static void prefetch_contract() {
    // the next routed layer (5) and the layer the hint names
    auto p = plan_prefetch(5, 5, 5, 2, false);
    check(p.hinted && p.layer == 5 && p.ranks == 2 && p.open_gate, "prefetch preserves prefix rank order and idle gate");
    check(plan_prefetch(5, 5, 5, 0, true).ranks == 0, "depth0 records hints but schedules no reads");
    check(!plan_prefetch(5, 6, 5, 2, true).hinted, "mismatched hints do not schedule a later layer");
    check(!plan_prefetch(-1, -1, 5, 2, true).hinted, "after the last routed layer nothing is hinted");
    auto rank = plan_prefetch_rank(7, false, true, 0, 2);
    check(!rank.novel && rank.request && !rank.skipped, "cached candidate still reaches executor reservation and skip feedback");
    rank = plan_prefetch_rank(7, true, false, 0, 2);
    check(!rank.novel && !rank.request && rank.skipped, "GPU-held rank skips source resolution");
    rank = plan_prefetch_rank(7, false, false, 3, 2);
    check(rank.novel && !rank.request && !rank.skipped, "ranks past depth remain counted without requests");
    check(!plan_prefetch_rank(-1, false, false, 0, 2).request, "invalid expert never reaches resolver");
    // A read pays its use probability where the window outlasts it, p - r where the window ends with a share r of it
    // left, p - 1 where it ends after the read's issue and before the drive gets to it, nothing where it ends before
    // the issue; no window seen: p. The rule of succession gives one half without evidence.
    const std::vector<std::pair<double, double>> long_windows = {{5000, 1}}, short_windows = {{500, 3}, {5000, 1}};
    check(near(prefetch_read_value(.6, 0, 0, 1000, long_windows), .6), "a read the window covers is worth its use");
    check(near(prefetch_read_value(.6, 0, 0, 1000, {{500, 1}}), .1), "a read the window ends halfway through is worth p - 1/2");
    check(near(prefetch_read_value(.6, 1000, 1000, 1000, {{500, 1}}), 0), "a read the window ends before is dropped at no cost");
    check(near(prefetch_read_value(.4, 0, 0, 1000, short_windows), (3 * -.1 + .4) / 4), "the windows are weighed by how often they occur");
    check(near(prefetch_read_value(.7, 0, 0, 1000, {}), .7), "no window seen: the read is worth its use");
    check(near(prefetch_read_value(.6, 0, 1000, 1000, {{500, 1}}), -.4),
          "a read issued but not reached when the window ends is all left to finish: p - 1");
    check(near(prefetch_read_value(.6, 1000, 2000, 1000, {{500, 1}}), 0), "a read the window ends before its issue costs nothing");
    check(near(prefetch_read_value(.9, 0, 1000, 1000, {{500, 1}, {1500, 1}, {2500, 1}}), (-.1 + .4 + .9) / 3),
          "a read in flight behind others: queued, half read and read windows");
    check(near(prefetch_read_value(.25, 0, 0, 1000, {{600, 1}}, .6), .03), "a partial wrong read competes only when the target has demand");
    check(near(prefetch_read_value(.25, 0, 1000, 1000, {{500, 1}}, .6), -.3), "a queued wrong read competes at its full remaining length when there is demand");
    check(near(prefetch_read_value(1, 0, 0, 1000, {{600, 1}}, 1), .6), "a sure hit saves the completed part");
    check(near(prefetch_read_value(.25, 0, 0, 1000, long_windows, 1), .25), "a finished read gets its original benefit");
    check(near(prefetch_read_value(.25, 1000, 1000, 1000, {{500, 1}}, 1), 0), "an unissued read costs nothing");
    check(best_read_run({.5, -.2, -.2, .6}) == 4 && best_read_run({.5, -.4, .1}) == 1 && best_read_run({-.1, .3}) == 2 &&
          best_read_run({-.1}) == 0 && best_read_run({}) == 0, "a plan keeps the run of reads worth the most");
    check(near(prefetch_use_probability(0, 0), .5) && near(prefetch_use_probability(9, 10), 10.0 / 12),
          "use probability by the rule of succession");
}

static void placement_contract() {
    cost_lines prior, cost;
    decode_learning decode; prefill_learning prefill;
    lane_measurement measured = {2, 3, 4, 5, 1, 100, 200, 7, true};
    lane_geometry lane = {4096, 2048, false, false};
    auto t = make_table(cost, prior, decode, prefill, measured, lane, 1, 4096);
    check(t.cpu_one_us == 291 && t.vector.device.call_us == 2 && t.vector.moved.expert_us == 5,
        "unknown CPU expert uses configured prior with measured vector lanes");
    check(t.in_place && t.route_us == 0 && near(t.token_us, .6144), "decode has no route transfers and retains row geometry prior");
    t = make_table(cost, prior, decode, prefill, measured, lane, 32, 4096);
    check(!t.in_place && near(t.route_us, .4096), "non-batched capability cannot promise grouped in-place reads");
    lane.batched = lane.in_place = true;
    check(make_table(cost, prior, decode, prefill, measured, lane, 32, 0).in_place, "batched capability enables grouped in-place evaluation");

    t.cpu_one_us = 100; t.vector.device = {0,1,0}; t.vector.moved = {0,1,0};
    t.link_busy_us = 0; t.in_place = false; t.locked_us_per_mb = 1;
    std::vector<ssd_place_item> items(3);
    for (auto & x : items) { x.routes = 1; x.mb = .01; x.locked = x.movable = x.needs_slot = true; }
    std::vector<double> pending(3, 0); pending[1] = .001;
    decode_plan plan; describe_decode(plan, items, pending);
    check(plan.ram == 3 && plan.pending == 1 && plan.locked == 3, "pending prefetch is explicit workload input");
    ssd_place_limits limits; limits.slots = 1;
    auto placed = plan_decode(plan, t, 4, items, limits);
    check(plan.valid && plan.moves == 1 && placed.moved.size() == 1 && plan.gpu[placed.moved[0]], "device-slot limit constrains actual GPU plan");
    items[0].locked = items[1].locked = items[2].locked = false;
    const auto locks = plan_locks(t, 4, items, limits, 300);
    check(locks.considered && !locks.requests.empty() && locks.saved_us > 0, "page-lock plan contains request indices and saved time only");
    const auto use = miss_costs(1, 100, 600, true, 80), hidden = miss_costs(4, 100, 200, false, 80);
    check(near(use.ram_us, 80) && near(use.drive_us, 600), "a use from RAM costs the in-place compute, one from the drive its share of the reads");
    check(near(hidden.ram_us, 100) && near(hidden.drive_us, 100), "a use from the drive costs no less than its compute");

    std::vector<prefill_expert> experts = {{9,false,true,true,1024},{2,false,true,true,1024},{1,false,false,false,1024}};
    std::vector<int> routes = {4,4,4}; std::vector<ssd_place_item> empty;
    prefill_input input{experts,routes,empty,t,32,1,2}; uint64_t candidates = 0;
    const auto counted = count_prefill(input,candidates);
    check(candidates == 1 && counted.ram_candidates == 2 && counted.ssd_candidates == 1 && counted.ssd_limit == 1,
        "prefill candidates: leased RAM entries and drive reads, the reads limited by the staging");
    bool in_place = false; const auto selected = plan_prefill(input,counted,in_place);
    check(selected.ssd_limit == 1 && selected.chosen.empty(), "a plan without placeable items moves nothing");

    // Non-decode-host UMA graph-lane: host_call_us=0, host_expert_us=1e6, vector_tokens=1, in_place_only=true.
    // A 1-token tail pass must keep every expert on the CPU and miss_costs must retain cpu_expert_us.
    lane_measurement uma_no_decode = {0, 0, 0, 1e6, 1, 0, 0, 0, true, true};
    lane_geometry uma_lane = {0, 0, true, true};
    decode_learning uma_dec; uma_dec.cpu_expert_us = 450.0;
    const auto t_tail1 = make_table(cost, prior, uma_dec, prefill, uma_no_decode, uma_lane, 1, 0);
    std::vector<ssd_place_item> tail_items(8);
    for (auto & x : tail_items) { x.routes = 1; x.mb = 6.3; x.movable = true; }
    const auto tail_placed = ssd_place_layer(t_tail1, 1, 8, tail_items.data(), tail_items.size());
    check(tail_placed.moved.empty(), "1-token tail pass on non-decode-host UMA must stay on CPU");
    check(near(miss_costs(1, 450.0, 2000.0, true, uma_no_decode.host_expert_us).ram_us, 450.0),
        "non-decode-host UMA miss_costs must use cpu_expert_us");

    // Non-double-scaling of cpu_one_us: when cpu_alone_us is observed (100 us) and subsequent
    // moved layers raise cpu_expert_us toward cpu_shared_us (200 us), make_table() must keep
    // cpu_one_us anchored to cpu_alone_us (100 us) so cpu_moved (2.0) is applied exactly once.
    {
        decode_learning d;
        observe_expert(d, {100.0, 40.0, true, false});
        for (int i = 0; i < 30; ++i) { observe_expert(d, {200.0, 80.0, true, true}); }
        check(d.cpu_expert_us > 190.0 && near(d.cpu_alone_us, 100.0) && near(d.cpu_shared_us, 200.0),
            "moved observations raise cpu_expert_us while keeping cpu_alone_us uncontaminated");
        const auto td = make_table(cost, prior, d, prefill, measured, lane, 1, 0);
        check(near(td.cpu_one_us, 100.0) && near(td.cpu_moved, 2.0),
            "make_table must use cpu_alone_us for cpu_one_us to avoid double-scaling by cpu_moved");
    }

    // Outlier clamping and stale-layer relaxation for cpu_shared_us / cpu_moved:
    // a single OS preemption spike cannot blow up cpu_expert_us or cpu_moved beyond 3.0.
    {
        decode_learning d;
        observe_expert(d, {100.0, 40.0, true, false});
        observe_expert(d, {50000.0, 20000.0, true, true}); // extreme OS jitter outlier
        check(near(d.cpu_expert_us, 100.0) && d.cpu_shared_us <= 400.0 && d.cpu_moved() <= 3.0,
            "extreme OS jitter outlier must not corrupt cpu_expert_us and cpu_moved must stay <= 3.0");
        const double before_relax = d.cpu_shared_us;
        for (int i = 0; i < 120; ++i) { observe_layer(d, 0, 0, 100.0, 110.0); }
        check(d.cpu_shared_us < before_relax && d.cpu_shared_us > d.cpu_alone_us,
            "stale cpu_shared_us without moved observations must relax smoothly toward cpu_alone_us");
        observe_expert(d, {120.0, 50.0, true, true});
        check(d.shared_stale_layers == 0, "fresh moved observation must reset stale counter");
    }

    // NNLS-clamped host_call_us == 0 with positive host_expert_us must preserve 0 (never inject resident_call_us).
    {
        lane_measurement zero_call = {15.0, 10.0, 0.0, 25.0, 1, 0, 0, 0, true, true};
        const auto tz = make_table(cost, prior, decode, prefill, zero_call, uma_lane, 1, 0);
        check(tz.vector.moved.call_us == 0.0 && tz.vector.moved.expert_us == 25.0,
            "measured host_call_us==0 with host_expert_us>0 must not fall back to resident_call_us");
    }
}

static void calibration_contract() {
    prefill_learning s; s.window = 2; cost_lines prior, cost;
    s.cpu_fit.add(1,100); s.cpu_fit.add(2,200);
    prefill_feedback f = {}; f.gpu.add(1,20); f.gpu.add(2,30); f.ntokens = 32;
    f.read_bytes = 1000000; f.read_us = 100; f.engine_overhead_us = 10; f.output_add_us = 3; f.transient_wait_us = 7;
    auto fit = observe_prefill_lines(s,cost,prior,f);
    check(fit.gpu_lane_us == 57 && fit.gpu_overhead_us == 13 && s.cpu.items.size() == 1 && s.gpu.items.size() == 1 &&
        s.calibrations == 0,
        "event overhead excludes transient waits and defers publication count until overhead fit");
    observe_prefill_overhead(s,cost,fit.overhead,.1);
    check(s.calibrations == 1 && near(cost.gpu_overhead_fixed_us,9.8) && cost.gpu_token_us == .1, "one row count keeps transfer prior and fits fixed part");
    f.ntokens = 64; f.engine_overhead_us = 20; fit = observe_prefill_lines(s,cost,prior,f); observe_prefill_overhead(s,cost,fit.overhead,.1);
    f.ntokens = 128; f.engine_overhead_us = 40; fit = observe_prefill_lines(s,cost,prior,f); observe_prefill_overhead(s,cost,fit.overhead,.1);
    check(s.gpu.items.size() == 2 && s.gpu.next == 1 && s.overhead.items.size() == 2 && fit.overhead.min_tokens == 64 &&
        fit.overhead.max_tokens == 128,
        "calibration expiry is the existing per-pass circular window");
    f.gpu = {}; f.engine_overhead_us = 0; f.upload_us = 4; f.ssd_upload_us = 6; f.total_worker_us = 50; f.read_wait_us = 10;
    fit = observe_prefill_lines(s,cost,prior,f);
    check(fit.gpu_lane_us == 10 && fit.gpu_overhead_us == 0, "CPU-only sample cannot train GPU overhead from worker bookkeeping");

    // Mixed cold+warm graph-lane pass: engine_overhead_us excludes cold batch compute from gpu_overhead_us.
    prefill_learning m; m.window = 4; cost_lines m_cost;
    prefill_feedback mf = {}; mf.ntokens = 4096;
    mf.host.add(100, 15000); mf.host.add(300, 18000);
    mf.total_worker_us = 63000; mf.read_wait_us = 0; mf.engine_overhead_us = 1200; mf.output_add_us = 300;
    const auto mfit = observe_prefill_lines(m, m_cost, prior, mf);
    check(near(mfit.gpu_lane_us, 33000.0) && near(mfit.gpu_overhead_us, 1500.0),
        "explicit engine_overhead_us excludes uncalibrated cold batch compute from gpu_overhead_us");

    // The drive's line follows the newest layer with reads: two layers at 1 GB/s, then one at 10 GB/s and one without
    // reads, price the next layer's reads at 10 GB/s.
    prefill_learning d; d.window = 4; cost_lines none;
    prefill_feedback r = {}; r.ntokens = 32;
    for (const double us : {1e6, 1e6, 1e5, 0.0}) {
        r.read_bytes = us > 0 ? 1000000000 : 0; r.read_us = us; (void) observe_prefill_lines(d,none,prior,r);
    }
    decode_learning idle;
    lane_measurement measured = {2, 3, 4, 5, 1, 100, 200, 7, true};
    lane_geometry lane = {4096, 2048, true, true};
    const auto t = make_table(none, prior, idle, d, measured, lane, 32, 0);
    check(d.reads.us == 1e5 && near(t.drive_us_per_mb, 100) && t.drive_fixed_us == 0,
        "the drive's line follows the newest grouped-prefill layer with reads");
}
// A line learns only from the layers that measured it. A request's last short pass keeps every expert on the CPU,
// layer after layer; counted as samples, its layers pushed the GPU lane's out of the window, and the next layers that
// ran one-route experts on the lane were left to price it alone: the prior's shape scaled to 450 us an expert, about
// 100 us a route, so the next prompt kept its experts on the CPU.
static void lane_window_contract() {
    prefill_learning s; s.window = 4; cost_lines prior, cost;
    prefill_feedback wide = {}; wide.ntokens = 2048;
    for (const double x : {100.0, 300.0, 1000.0, 3000.0}) { wide.host.add(x, 100 + 0.94 * x); }
    for (int i = 0; i < 4; ++i) { s.cpu_fit = {}; s.cpu_fit.add(10, 200); (void) observe_prefill_lines(s, cost, prior, wide); }
    check(std::fabs(cost.gpu_host_route_us - 0.94) < 0.02 && std::fabs(cost.gpu_host_fixed_us - 100) < 20,
        "a wide pass fits the lane's line");
    const double fixed = cost.gpu_host_fixed_us, route = cost.gpu_host_route_us;
    prefill_feedback tail = {}; tail.ntokens = 4;
    for (int i = 0; i < 4; ++i) { s.cpu_fit = {}; s.cpu_fit.add(1, 50); (void) observe_prefill_lines(s, cost, prior, tail); }
    check(cost.gpu_host_fixed_us == fixed && cost.gpu_host_route_us == route && s.gpu_host.items.size() == 4,
        "a pass without lane work leaves the lane's line and samples");
    prefill_feedback one = {}; one.ntokens = 1;
    for (int i = 0; i < 8; ++i) { one.host.add(1, 450); }
    for (int i = 0; i < 8; ++i) { s.cpu_fit = {}; (void) observe_prefill_lines(s, cost, prior, one); }
    check(cost.gpu_host_route_us > 0.5 && cost.gpu_host_route_us < 1.5 &&
        cost.gpu_host_fixed_us + 300 * cost.gpu_host_route_us < 1000,
        "a full window of one-route layers after a wide pass does not evict or poison the lane's slope");

    // Cold-start short prompt (only narrow x=1 resident hits) keeps slope bounded by prior_slope,
    // and immediately switches cleanly once a wide pass arrives.
    prefill_learning cold; cold.window = 4; cost_lines cold_cost;
    prefill_feedback short_res = {}; short_res.ntokens = 4;
    for (int i = 0; i < 8; ++i) { short_res.gpu.add(1.0, 450.0); }
    for (int i = 0; i < 4; ++i) { (void) observe_prefill_lines(cold, cold_cost, prior, short_res); }
    check(near(cold_cost.gpu_route_us, prior.gpu_route_us) && near(cold_cost.gpu_fixed_us, 450.0 - prior.gpu_route_us),
        "cold-start short pass does not scale gpu_route_us up to ~111 us/route");
    prefill_feedback wide_gpu = {}; wide_gpu.ntokens = 2048;
    for (const double x : {100.0, 300.0, 1000.0, 3000.0}) { wide_gpu.gpu.add(x, 100.0 + 0.94 * x); }
    (void) observe_prefill_lines(cold, cold_cost, prior, wide_gpu);
    check(std::fabs(cold_cost.gpu_route_us - 0.94) < 0.02 && std::fabs(cold_cost.gpu_fixed_us - 100.0) < 20.0 &&
        cold.gpu.items.size() == 1,
        "first wide pass replaces cold-start narrow samples immediately");
}

// A long prompt's layers price the GPU work of the short prompts after it. An M3 Ultra's lane, which reads the experts where
// the RAM cache holds them, has 14 ms of overhead a layer at 4,333 rows and 0.6 ms at 88: rows of one count do not tell the
// part that is fixed, and the 14 ms taken as fixed kept the lane from every short prompt that followed.
static void overhead_rows_contract() {
    const lane_geometry in_place = {0, 0, true, true}, linked = {4096, 2048, true, false};
    const lane_measurement measured = {2, 3, 4, 5, 1, 0, 0, 0, true, true};
    prefill_learning s; s.window = 4; cost_lines prior, cost;
    const auto layer = [&](int rows, double overhead_us) {
        prefill_feedback f = {}; f.ntokens = rows; f.host.add(100, 1000); f.engine_overhead_us = overhead_us;
        const auto fit = observe_prefill_lines(s, cost, prior, f);
        observe_prefill_overhead(s, cost, fit.overhead, overhead_row_share(prior, in_place, 0));
    };
    const auto priced = [&](int rows) {
        const auto t = make_table(cost, prior, decode_learning(), s, measured, in_place, rows, 0);
        return t.overhead_fixed_us + rows * t.token_us;
    };
    check(priced(88) == 0, "no overhead is known before a layer measured it");
    for (int i = 0; i < 2; ++i) { layer(4333, 14000); }
    check(std::fabs(priced(4333) - 14000) < 1 && priced(88) < 600, "one long prompt's overhead goes by the row");
    for (int i = 0; i < 2; ++i) { layer(88, 600); }
    check(std::fabs(priced(4333) - 14000) < 1 && std::fabs(priced(88) - 600) < 1 && cost.gpu_overhead_fixed_us > 300,
        "a second row count tells the fixed part");
    check(overhead_row_share(prior, linked, 100) == overhead_row_prior(prior, linked, 100) &&
        near(overhead_row_prior(prior, linked, 100), 0.6144), "behind a link a row's transfer is its prior");
    prior.gpu_token_us = 2;
    check(overhead_row_share(prior, in_place, 0) == 2, "a configured price is kept");
}

static void homing_margin_contract() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t GiB = 1ULL << 30;

    // Backend-aware discrete driver margin matches vk_tier (384 MiB) and vram-tier (64 MiB).
    check(discrete_driver_margin_bytes("Vulkan") == 384 * MiB, "Vulkan driver margin must be 384 MiB");
    check(discrete_driver_margin_bytes("CUDA") == 64 * MiB, "CUDA driver margin must be 64 MiB");
    check(discrete_driver_margin_bytes("ROCm") == 64 * MiB, "ROCm driver margin must be 64 MiB");
    check(discrete_driver_margin_bytes("MUSA") == 64 * MiB, "MUSA driver margin must be 64 MiB");
    check(discrete_driver_margin_bytes("SYCL") == 64 * MiB, "unknown discrete backend defaults to 64 MiB margin");
    check(discrete_driver_margin_bytes("") == 64 * MiB, "empty backend name defaults to 64 MiB margin");

    // Unified memory (UMA): min(128 MiB, total / 16), never clamped up to discrete driver margin.
    check(elastic_full_fit_safety_bytes(true, true, "Vulkan", 24 * GiB) == 128 * MiB, "UMA 24 GiB cap is 128 MiB");
    check(elastic_full_fit_safety_bytes(true, true, "CUDA", 1 * GiB) == 64 * MiB, "UMA 1 GiB scales as total/16");
    check(elastic_full_fit_safety_bytes(true, false, "Metal", 512 * MiB) == 32 * MiB, "UMA 512 MiB scales without clamp");
    check(elastic_full_fit_safety_bytes(true, true, "Metal", 0) == 128 * MiB, "UMA total=0 keeps 128 MiB cap");

    // Discrete Vulkan: min(384 MiB, total / 16), clamped >= min(384 MiB, total) when tier_capable.
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 24 * GiB) == 384 * MiB, "Vulkan 24 GiB full-fit safety is 384 MiB");
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 4 * GiB) == 384 * MiB, "Vulkan 4 GiB tier_capable clamps to 384 MiB");
    check(elastic_full_fit_safety_bytes(false, false, "Vulkan", 4 * GiB) == 256 * MiB, "Vulkan 4 GiB non-tier uses total/16");
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 256 * MiB) == 256 * MiB, "Vulkan tiny GPU clamps at total");
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 0) == 384 * MiB, "Vulkan total=0 keeps 384 MiB cap");

    // Discrete CUDA / ROCm / MUSA: min(256 MiB, total / 16), clamped >= min(64 MiB, total) when tier_capable.
    for (const char * name : { "CUDA", "ROCm", "MUSA" }) {
        check(elastic_full_fit_safety_bytes(false, true, name, 24 * GiB) == 256 * MiB,
            "CUDA-family 24 GiB full-fit safety is 256 MiB");
        check(elastic_full_fit_safety_bytes(false, false, name, 24 * GiB) == 256 * MiB,
            "CUDA-family non-tier 24 GiB full-fit safety is 256 MiB");
        check(elastic_full_fit_safety_bytes(false, true, name, 2 * GiB) == 128 * MiB,
            "CUDA-family 2 GiB uses total/16 (128 MiB)");
        check(elastic_full_fit_safety_bytes(false, true, name, 512 * MiB) == 64 * MiB,
            "CUDA-family 512 MiB tier_capable clamps to 64 MiB");
        check(elastic_full_fit_safety_bytes(false, false, name, 512 * MiB) == 32 * MiB,
            "CUDA-family 512 MiB non-tier uses total/16 (32 MiB)");
        check(elastic_full_fit_safety_bytes(false, true, name, 32 * MiB) == 32 * MiB,
            "CUDA-family tiny GPU clamps at total");
        check(elastic_full_fit_safety_bytes(false, true, name, 0) == 256 * MiB,
            "CUDA-family total=0 keeps 256 MiB cap");
    }

    // Other discrete backends retain 512 MiB cap (clamped >= 64 MiB when tier_capable).
    check(elastic_full_fit_safety_bytes(false, true, "Other", 24 * GiB) == 512 * MiB, "other discrete 24 GiB stays 512 MiB");
    check(elastic_full_fit_safety_bytes(false, false, "Other", 4 * GiB) == 256 * MiB, "other discrete 4 GiB scales as total/16");
    check(elastic_full_fit_safety_bytes(false, true, "Other", 512 * MiB) == 64 * MiB, "other discrete 512 MiB tier_capable clamps to 64 MiB");

    // 24 GiB near-fit check: 20,129 MiB free vs 19,744 MiB total experts leaves 385 MiB free,
    // which passes CUDA full-fit (256 MiB safety) while staying below partial-fit (512 MiB safety).
    const uint64_t total_24g = 24 * GiB;
    const uint64_t unheld = 19744 * MiB;
    const uint64_t free_vram = unheld + 385 * MiB;
    const uint64_t cuda_ff_safety = elastic_full_fit_safety_bytes(false, true, "CUDA", total_24g);
    const uint64_t vk_ff_safety = elastic_full_fit_safety_bytes(false, true, "Vulkan", total_24g);
    const uint64_t partial_safety = 512 * MiB;
    check(free_vram - cuda_ff_safety >= unheld, "24 GiB CUDA full-fit admits case with 385 MiB free remaining");
    check(free_vram - vk_ff_safety >= unheld, "24 GiB Vulkan full-fit admits case with 385 MiB free (>= 384 MiB)");
    check(free_vram - partial_safety < unheld, "partial-fit 512 MiB safety remains stricter than 385 MiB");
}

static void cost_filter_contract() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Physical edge cases: non-positive / non-finite ignored before and after seeding without consuming cold-start state.
    {
        cost_filter f;
        for (const double bad : {0.0, -1.0, -1e9, nan, inf, -inf}) {
            check(f.observe(bad) == 0.0 && f.seen == 0, "invalid sample before seeding must be ignored");
        }
        // Single-sample immediate-read contract preserved.
        check(f.observe(250.0) == 250.0, "first valid sample must be visible immediately");
        for (const double bad : {0.0, -5.0, nan, inf, -inf}) {
            check(f.observe(bad) == 250.0, "invalid sample after seeding must leave estimate unchanged");
        }
        // Even-window median must not overflow on extreme finite doubles.
        cost_filter big;
        const double huge = 1e308;
        big.observe(1.0);
        for (int i = 0; i < 4; ++i) { big.observe(huge); }
        check(std::isfinite(big.value) && near(big.value, huge), "even-window median must not overflow finite doubles");
    }

    // Cold-start single spike (9631.0 / 18739.4, ratio 1.95x) followed by normal samples (110.9 / 1664.2):
    // median-of-3 cold-start recovery drops immediately to steady-state (~15x ratio) on the 3rd valid sample.
    {
        cost_filter ram, drive;
        ram.observe(0.0); drive.observe(nan); // must not disturb cold-start seen count
        check(near(ram.observe(9631.0), 9631.0) && near(drive.observe(18739.4), 18739.4),
            "single cold-start sample remains immediately readable");
        ram.observe(110.9); drive.observe(1664.2);
        ram.observe(112.0); drive.observe(1660.0);
        check(near(ram.value, 112.0) && near(drive.value, 1664.2) && drive.value / ram.value > 14.5,
            "cold-start spike must recover via median-of-3 on 3rd sample");

        // Median-of-3 also rejects a low glitch paired with a high cold-start spike.
        cost_filter both;
        both.observe(9631.0);
        both.observe(1.0);
        both.observe(110.9);
        check(near(both.value, 110.9), "cold-start median-of-3 must reject both high spike and low glitch");

        // Cold-start multi-layer burst (5 stalled layers) recovers on the 3rd normal layer.
        cost_filter ram_burst, drive_burst;
        for (int i = 0; i < 5; ++i) { ram_burst.observe(9631.0); drive_burst.observe(18739.4); }
        for (int i = 0; i < 3; ++i) { ram_burst.observe(110.9); drive_burst.observe(1664.2); }
        check(near(ram_burst.value, 110.9) && near(drive_burst.value, 1664.2) &&
              std::fabs(drive_burst.value / ram_burst.value - 1664.2 / 110.9) < 1e-9,
            "multi-layer cold-start burst must snap cleanly to steady state after 3 normal layers");

        // Mirrors test-ssd-vram-elastic: 5x drive spike on layer 1 + 39 normal layers, constant RAM.
        cost_filter elastic_ram, elastic_drv;
        for (int l = 1; l <= 40; ++l) {
            elastic_ram.observe(400.0);
            elastic_drv.observe(l == 1 ? 10000.0 : 2000.0);
        }
        check(std::fabs(elastic_ram.value - 400.0) < 1e-12 && std::fabs(elastic_drv.value - 2000.0) < 1e-12,
            "5x layer-1 drive spike and constant RAM stream must stay exact");
    }

    // Mid-run transient outlier spikes (100x upward for 1..3 layers, 100x downward for 1..2 layers) are rejected,
    // and cold-start shortcut never adopts early upward spikes.
    {
        cost_filter early_up;
        early_up.observe(110.9);
        early_up.observe(9631.0);
        early_up.observe(9500.0);
        check(near(early_up.value, 110.9), "early 2-sample upward spike must not trigger cold-start shortcut");
        early_up.observe(110.9);
        check(near(early_up.value, 110.9), "normal sample after early upward spike resets outlier run");

        cost_filter f;
        for (int i = 0; i < 10; ++i) { f.observe(110.9); }
        for (int k = 0; k < 3; ++k) {
            check(near(f.observe(11090.0), 110.9), "1..3 transient 100x upward spikes must be rejected");
        }
        check(near(f.observe(110.9), 110.9), "in-band sample resets pending upward outlier run");
        check(near(f.observe(11090.0), 110.9), "later isolated 100x spike after reset must still be rejected");
        check(near(f.observe(1.0), 110.9) && near(f.observe(1.0), 110.9),
            "1..2 transient downward glitches must be rejected");
        check(near(f.observe(110.9), 110.9), "in-band sample restores normal tracking after downward glitch");
    }

    // Genuine sustained regime shifts converge cleanly in both directions without spike contamination.
    {
        cost_filter up;
        for (int i = 0; i < 10; ++i) { up.observe(110.0); }
        for (int i = 0; i < 3; ++i) { check(near(up.observe(500.0), 110.0), "upward shift waits for 4 samples"); }
        check(near(up.observe(50000.0), 500.0), "4-sample upward re-anchor uses median and ignores embedded spike");
        for (int i = 0; i < 5; ++i) { up.observe(500.0); }
        check(near(up.value, 500.0), "sustained upward regime shift settles at 500");

        // Invalid samples mid-shift do not reset the pending shift run.
        cost_filter down;
        down.observe(500.0);
        down.observe(110.0);
        down.observe(nan);
        down.observe(0.0);
        down.observe(110.0);
        check(near(down.value, 110.0), "invalid samples must not break cold-start recovery");

        cost_filter down_mid;
        for (int i = 0; i < 10; ++i) { down_mid.observe(500.0); }
        down_mid.observe(110.0);
        down_mid.observe(-3.0);
        down_mid.observe(110.0);
        check(near(down_mid.value, 500.0), "mid-run downward shift waits for 3 samples");
        check(near(down_mid.observe(110.0), 110.0), "mid-run sustained downward shift snaps to 110 on 3rd sample");
    }

    // End-to-end decode_learning + miss_costs + admission filters (cold-start stall, SSD-only tail after single RAM hit,
    // full top-8 mid-run stalled batch, genuine upward shift, and manual cpu_expert_us override).
    {
        decode_learning d;
        cost_filter ram, drive;
        bool seen_ram = false;
        auto run_layer = [&](double cpu_us, int experts, bool has_ram, size_t ssd, double ssd_us_per_expert) {
            for (int e = 0; e < experts; ++e) {
                observe_expert(d, {cpu_us, 0.4 * cpu_us, ssd == 0, false});
            }
            const auto c = miss_costs(ssd, d.cpu_expert_us, double(ssd) * ssd_us_per_expert, false, 0.0);
            if (has_ram && c.ram_us > 0.0) { seen_ram = true; }
            if (has_ram || seen_ram) { ram.observe(c.ram_us); }
            if (ssd > 0) { drive.observe(c.drive_us); }
        };
        // L0 stalls all 8 experts with a single RAM hit; L1..L39 are normal SSD-only layers.
        run_layer(9631.0, 8, true, 7, 18739.4);
        check(near(ram.value, 9631.0) && near(drive.value, 18739.4), "L0 seeds initial cold-start values");
        for (int l = 1; l < 40; ++l) {
            run_layer(110.9, 8, false, 8, 1664.2);
        }
        check(near(d.cpu_expert_us, 110.9) && near(ram.value, 110.9) && near(drive.value, 1664.2) &&
              drive.value / ram.value > 14.9,
            "cold-start L0 stall followed by SSD-only normal layers must converge to ~110.9 / ~1664.2 (~15x)");

        // Single mid-run stalled top-8 layer (8 identical outliers) must not contaminate cpu_expert_us or tier filters.
        run_layer(9631.0, 8, true, 4, 18739.4);
        check(near(d.cpu_expert_us, 110.9) && near(d.cpu_alone_us, 0.0) &&
              near(ram.value, 110.9) && near(drive.value, 1664.2),
            "full top-8 mid-run stalled layer must not corrupt cpu_expert_us or admission costs");

        // Sustained genuine CPU slowdown (110.9 -> 500.0) across multiple layers still converges cleanly.
        for (int l = 0; l < 8; ++l) {
            run_layer(500.0, 4, true, 4, 8000.0);
        }
        check(near(d.cpu_expert_us, 500.0) && near(ram.value, 500.0) && near(drive.value, 8000.0),
            "sustained CPU and drive shift across layers must converge to new steady state");

        // Manual override of cpu_expert_us resyncs cpu_expert_filter cleanly.
        decode_learning manual;
        manual.cpu_expert_us = 450.0;
        observe_expert(manual, {500.0, 200.0, true, false});
        check(near(manual.cpu_expert_us, 455.0), "manual cpu_expert_us assignment must resync filter");
        // Non-finite/non-positive expert_us leaves decode_learning untouched.
        observe_expert(manual, {nan, nan, true, false});
        observe_expert(manual, {0.0, 0.0, true, false});
        check(near(manual.cpu_expert_us, 455.0) && near(manual.cpu_alone_us, 500.0),
            "invalid expert_us must not corrupt decode_learning");
    }
}

static void mapped_decode_policy_contract() {
    // 1. Calibration from paired adjacent-token gaps: prefers clean pairs, scales small formats by bytes,
    // ignores stale pairs (diff > 4), and never lets dirty pairs overwrite a clean calibration.
    {
        mapped_decode_policy p;
        std::vector<double> fmt_bytes = { 100.0, 150.0 };
        std::vector<size_t> lyr_fmt(12, 0);
        lyr_fmt[0] = 1; lyr_fmt[1] = 1; // only 2 layers of format 1 (< 3 => byte-scaled from format 0)
        p.init(12, fmt_bytes, lyr_fmt);

        // Token 1 (CPU-sink): layers 0..3 dirty (wiring active, slower gap), layers 4..11 clean.
        for (size_t i = 0; i < 4; ++i) { p.observe_gap(i, false, 1, 1, 2500.0, false); }
        for (size_t i = 4; i < 12; ++i) { p.observe_gap(i, false, 1, 1, 2000.0, true); }
        check(!p.calibrate_mapped_out(1), "cannot calibrate before mapped gaps exist");

        // Token 2 (mapped): true outside-sink delta is +350 us on format 0.
        for (size_t i = 0; i < 12; ++i) { p.observe_gap(i, true, 1, 2, 2350.0, true); }
        check(p.calibrate_mapped_out(2) && p.calibrated && p.calibrated_clean, "clean calibration succeeds");
        check(near(p.global_mapped_out_us, 350.0) && near(p.format_mapped_out_us[0], 350.0),
            "clean pairs ignore dirty wiring layers and recover exact 350 us delta");
        check(near(p.format_mapped_out_us[1], 525.0),
            "small format with < 3 pairs scales from global median by format bytes");

        // Dirty pairs on a later token cannot overwrite an already-clean calibration.
        for (size_t i = 0; i < 12; ++i) {
            p.observe_gap(i, false, 1, 4, 3000.0, false);
            p.observe_gap(i, true, 1, 5, 2200.0, true);
        }
        check(!p.calibrate_mapped_out(5) && near(p.global_mapped_out_us, 350.0),
            "dirty pairs must not overwrite a clean calibration");

        // Stale gap pairs (|t_mapped - t_sink| > 4) are ignored.
        mapped_decode_policy stale;
        stale.init(4, { 100.0 }, { 0, 0, 0, 0 });
        for (size_t i = 0; i < 4; ++i) {
            stale.observe_gap(i, false, 1, 1, 2000.0, true);
            stale.observe_gap(i, true, 1, 10, 2400.0, true);
        }
        check(!stale.calibrate_mapped_out(10) && !stale.calibrated, "stale token pairs (>4 apart) must not calibrate");
    }

    // 2. Warm-probe lifecycle on an I/O-bound model: Token 1 cold CPU-sink (no gap), Token 2 warm mapped
    // triggers 1-token warm CPU-sink probe, Token 3 calibrates exact mapped_out_us and keeps CPU-sink
    // (any_mapped_active() drops to false), then warming cache switches back to mapped.
    {
        constexpr size_t N = 40;
        mapped_decode_policy p;
        p.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));

        // Token 1 (cold CPU-sink, I/O-bound, no gap recorded): drive=4900, placed=4940, cpu_no_io=928.
        // exposed ~240 us sits just above prior (~225 us) so Token 1 stays mapped until Token 2 warm probe.
        for (size_t i = 0; i < N; ++i) {
            p.observe_layer(i, 1, 8, 8, false, 4940.0, 4900.0, 928.0, 40.0, 5140.0, 4900.0, true, false);
        }
        check(!p.decide(1, 1) && p.mapped_count(1) == N && !p.probe_active,
            "Token 1 stays mapped and does not probe before warm mapped gaps");

        // Token 2 (warm mapped, I/O-bound): records warm mapped_gap and resolve_ov=70.
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, true, 1, 2, 2345.0, true);
            p.observe_layer(i, 1, 8, 8, true, 4940.0, 4900.0, 928.0, 40.0, 4970.0, 4900.0, true, false);
        }
        check(p.decide(1, 2) && p.probe_active && p.mapped_count(1) == 0 && p.any_mapped_active(),
            "Token 2 I/O-bound triggers warm CPU-sink probe while keeping device buffers wired");

        // Token 3 (warm CPU-sink probe): records warm sink_gap=2000 => calibrated mapped_out=345 us.
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, false, 1, 3, 2000.0, true);
            p.observe_layer(i, 1, 8, 8, false, 4940.0, 4900.0, 928.0, 40.0, 5140.0, 4900.0, true, false);
        }
        check(!p.decide(1, 3) && p.calibrated && !p.probe_active && p.mapped_count(1) == 0 && !p.any_mapped_active(),
            "Token 3 warm probe calibrates exact 345 us, stays on CPU-sink with zero extra switch, and frees buffers");
        check(near(p.global_mapped_out_us, 345.0), "warm probe recovers exact 345 us mapped_out_us");

        // Cache warms up (M = 0): drive=0, placed=928, fixed=40 => sink_exposed climbs above 415 + deadband.
        bool returned_to_mapped = false;
        for (uint64_t tok = 4; tok <= 12; ++tok) {
            for (size_t i = 0; i < N; ++i) {
                p.observe_layer(i, 1, 8, 8, false, 928.0, 0.0, 928.0, 40.0, 968.0, 0.0, false, false);
            }
            if (p.decide(1, tok)) { returned_to_mapped = true; break; }
        }
        check(returned_to_mapped && p.mapped_count(1) == N && p.any_mapped_active(),
            "warmed cache returns all layers to mapped decode");
    }

    // 2b. Warm probe restores mapped decode immediately if the measured GPU cost turns out faster than CPU-sink.
    {
        constexpr size_t N = 20;
        mapped_decode_policy p;
        p.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            p.observe_layer(i, 1, 8, 8, false, 4940.0, 4900.0, 928.0, 40.0, 5200.0, 4900.0, true, false);
        }
        check(!p.decide(1, 1), "token 1 stays mapped");
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, true, 1, 2, 2040.0, true);
            p.observe_layer(i, 1, 8, 8, true, 4940.0, 4900.0, 928.0, 40.0, 4920.0, 4900.0, true, false);
        }
        check(p.decide(1, 2) && p.probe_active, "enters warm probe");
        // Warm probe measures mapped_out_us = 40 us => mapped_exposed = 60 us << sink_exposed = 300 us.
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, false, 1, 3, 2000.0, true);
            p.observe_layer(i, 1, 8, 8, false, 4940.0, 4900.0, 928.0, 40.0, 5200.0, 4900.0, true, false);
        }
        check(p.decide(1, 3) && p.calibrated && !p.probe_active && p.mapped_count(1) == N,
            "warm probe immediately restores all layers to mapped when GPU beats CPU-sink");
    }

    // 3. Cache-friendly workload (M=0 and small misses where compute >> prior) never triggers warm probe and stays 100% mapped.
    {
        constexpr size_t N = 40;
        mapped_decode_policy p;
        p.init(N, { 1.7e6 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            p.observe_layer(i, 1, 8, 8, false, 1440.0, 300.0, 1440.0, 40.0, 1480.0, 300.0, true, false);
        }
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, true, 1, 2, 1850.0, true);
            p.observe_layer(i, 1, 8, 8, true, 1440.0, 0.0, 1440.0, 40.0, 20.0, 0.0, false, false);
        }
        check(!p.decide(1, 2) && !p.probe_active && p.mapped_count(1) == N,
            "cache-friendly model stays 100% mapped without triggering warm probe");
    }

    // 4. Mixed layers: hit-heavy half stays mapped when its savings exceed switch_cost_us(), while a stray single
    // hit-heavy layer whose savings fall below switch_cost_us() demotes with the model so device buffers are freed.
    {
        constexpr size_t N = 40;
        mapped_decode_policy p;
        p.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            const bool io_bound = i >= 20;
            p.observe_gap(i, false, 1, 1, 2000.0, true);
            p.observe_layer(i, 1, 8, 8, false, io_bound ? 4940.0 : 928.0, io_bound ? 4900.0 : 0.0, 928.0, 40.0,
                io_bound ? 5060.0 : 968.0, io_bound ? 4900.0 : 0.0, io_bound, false);
        }
        for (size_t i = 0; i < N; ++i) {
            const bool io_bound = i >= 20;
            p.observe_gap(i, true, 1, 2, 2345.0, true);
            p.observe_layer(i, 1, 8, 8, true, io_bound ? 4940.0 : 928.0, io_bound ? 4900.0 : 0.0, 928.0, 40.0,
                io_bound ? 4920.0 : 20.0, io_bound ? 4900.0 : 0.0, io_bound, false);
        }
        check(p.decide(1, 2) && p.mapped_count(1) == 20, "only I/O-bound half switches to CPU-sink");
        for (size_t i = 0; i < 20; ++i) { check(p.prefer_mapped(i, 1) && p.layer_mapped_active(i), "hit-heavy layer stays mapped"); }
        for (size_t i = 20; i < N; ++i) { check(!p.prefer_mapped(i, 1) && !p.layer_mapped_active(i), "I/O-bound layer switches to CPU-sink"); }

        // 1 stray hit-heavy layer out of 40 (saves ~550 us < switch_cost_us = 2800 us) demotes with the model.
        mapped_decode_policy stray;
        stray.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            const bool io_bound = i >= 1;
            stray.observe_layer(i, 1, 8, 8, false, io_bound ? 4940.0 : 928.0, io_bound ? 4900.0 : 0.0, 928.0, 40.0,
                io_bound ? 5140.0 : 968.0, io_bound ? 4900.0 : 0.0, io_bound, false);
        }
        for (size_t i = 0; i < N; ++i) {
            const bool io_bound = i >= 1;
            stray.observe_gap(i, true, 1, 2, 2345.0, true);
            stray.observe_layer(i, 1, 8, 8, true, io_bound ? 4940.0 : 928.0, io_bound ? 4900.0 : 0.0, 928.0, 40.0,
                io_bound ? 4970.0 : 70.0, io_bound ? 4900.0 : 0.0, io_bound, false);
        }
        check(stray.decide(1, 2) && stray.probe_active, "stray-layer I/O model enters warm probe");
        for (size_t i = 0; i < N; ++i) {
            const bool io_bound = i >= 1;
            stray.observe_gap(i, false, 1, 3, 2000.0, true);
            stray.observe_layer(i, 1, 8, 8, false, io_bound ? 4940.0 : 928.0, io_bound ? 4900.0 : 0.0, 928.0, 40.0,
                io_bound ? 5140.0 : 968.0, io_bound ? 4900.0 : 0.0, io_bound, false);
        }
        stray.decide(1, 3);
        check(stray.calibrated && !stray.probe_active && stray.mapped_count(1) == 0 && !stray.any_mapped_active(),
            "stray single hit-heavy layer demotes with model so device buffers are freed");

        // Even when calibrated mapped_exposed exceeds cpu_no_io on an I/O-bound model, io_overlapped still demotes cleanly.
        mapped_decode_policy slow_gpu;
        slow_gpu.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            slow_gpu.observe_layer(i, 1, 8, 8, false, 4940.0, 4900.0, 928.0, 40.0, 5140.0, 4900.0, true, false);
            slow_gpu.observe_gap(i, true, 1, 2, 2800.0, true);
            slow_gpu.observe_layer(i, 1, 8, 8, true, 4940.0, 4900.0, 928.0, 40.0, 4960.0, 4900.0, true, false);
        }
        check(slow_gpu.decide(1, 2) && slow_gpu.probe_active, "slow_gpu enters probe");
        for (size_t i = 0; i < N; ++i) {
            slow_gpu.observe_gap(i, false, 1, 3, 2000.0, true);
            slow_gpu.observe_layer(i, 1, 8, 8, false, 4940.0, 4900.0, 928.0, 40.0, 5140.0, 4900.0, true, false);
        }
        slow_gpu.decide(1, 3);
        check(slow_gpu.calibrated && !slow_gpu.probe_active && slow_gpu.mapped_count(1) == 0,
            "large mapped_out_us (> cpu_no_io) still demotes I/O-bound layers to CPU-sink");
    }

    // 5. Multi-row MTP decode (ntokens > 1) stays mapped independently of single-token I/O-bound switches.
    {
        constexpr size_t N = 24;
        mapped_decode_policy p;
        p.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, false, 1, 1, 2000.0, true);
            p.observe_layer(i, 1, 8, 8, false, 4940.0, 4900.0, 928.0, 40.0, 5060.0, 4900.0, true, false);
            p.observe_gap(i, true, 1, 2, 2345.0, true);
            p.observe_layer(i, 1, 8, 8, true, 4940.0, 4900.0, 928.0, 40.0, 4920.0, 4900.0, true, false);
            // Multi-row verification (ntokens=8, 24 unique experts): compute (6000 us) dominates drive (1500 us).
            p.observe_layer(i, 8, 8, 24, true, 6000.0, 1500.0, 6000.0, 40.0, 1520.0, 1500.0, true, false);
        }
        check(!p.decide(8, 2) && p.mapped_count(8) == N, "multi-row compute-bound stays mapped");
        check(p.decide(1, 2) && p.mapped_count(1) == 0 && p.any_mapped_active(),
            "single-token I/O-bound switches to CPU-sink while multi-row stays mapped");
    }

    // 6. Tiny synthetic fixtures (cpu_no_io <= mapped_exposed) stay mapped so slot correctness tests stay in slots.
    {
        constexpr size_t N = 4;
        mapped_decode_policy p;
        p.init(N, { 1e4 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, false, 1, 1, 300.0, true);
            p.observe_layer(i, 1, 2, 2, false, 20.0, 15.0, 10.0, 5.0, 25.0, 15.0, true, false);
            p.observe_gap(i, true, 1, 2, 500.0, true);
            p.observe_layer(i, 1, 2, 2, true, 20.0, 15.0, 10.0, 5.0, 20.0, 15.0, true, false);
        }
        for (uint64_t tok = 2; tok <= 20; ++tok) {
            check(!p.decide(1, tok) && p.mapped_count(1) == N,
                "tiny synthetic fixture (cpu_no_io < mapped_exposed) must stay mapped");
        }
    }

    // 7. Derived switch_cost_us() and per-layer MAD deadband prevent switching on tiny borderline gains.
    {
        constexpr size_t N = 12;
        mapped_decode_policy p;
        p.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        for (size_t i = 0; i < N; ++i) {
            p.observe_gap(i, false, 1, 1, 2000.0, true);
            // sink_exposed=330 vs mapped_exposed=365 (fixed=40 => switch_cost=480, deadband=20 => net 15/layer = 180/tok).
            p.observe_layer(i, 1, 8, 8, false, 5200.0, 4900.0, 928.0, 40.0, 5230.0, 4900.0, true, false);
            p.observe_gap(i, true, 1, 2, 2345.0, true);
            p.observe_layer(i, 1, 8, 8, true, 5200.0, 4900.0, 928.0, 40.0, 4920.0, 4900.0, true, false);
        }
        check(near(p.switch_cost_us(), 480.0), "switch_cost_us derives from n_layers * dispatch_us");
        check(!p.decide(1, 2) && p.mapped_count(1) == N,
            "borderline 180 us/token gain does not trigger 480 us graph rebuild on token 2");
        // Noisy layer widens its own MAD deadband automatically.
        p.observe_layer(0, 1, 8, 8, true, 5400.0, 4900.0, 928.0, 40.0, 4920.0, 4900.0, true, false);
        check(p.layer_deadband_us(p.modes[0].layers[0]) > 20.0,
            "measured per-layer variability widens deadband above dispatch floor");
    }

    // 8. Deferred initial evaluation (derived from committed pages, slot capacity coverage, and decode
    // sample presence), unbiased signed residual, multi-row transition without premature mapping
    // activation, and warm-cache recovery in both modes without any single-row mapped gap.
    {
        constexpr size_t N = 16;
        // (a) Deferral decision derives purely from committed pages & slot capacity coverage (no startup constant).
        mapped_decode_policy io_heavy;
        io_heavy.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        check(!io_heavy.should_defer_initial(0, 12, 16),
            "fresh cache with zero committed pages must not defer");
        check(!io_heavy.should_defer_initial(10ULL << 20, 128, 128),
            "fully cached model (enabled_slots >= total_deferred_experts) must not defer");
        check(io_heavy.should_defer_initial(32ULL << 30, 2000, 12096),
            "partially cached model with committed pages and no decode samples yet must defer Token 1 wiring");

        // I/O-bound Token 1 (zero residual: total == placed_time == 3120, drive == 3000 -> sink_exposed == 120 < prior 229.8).
        io_heavy.defer_initial();
        for (size_t i = 0; i < N; ++i) {
            io_heavy.observe_layer(i, 1, 8, 8, false, 3120.0, 3000.0, 1150.0, 45.0, 3120.0, 3000.0, true, false);
        }
        check(!io_heavy.should_defer_initial(32ULL << 30, 2000, 12096),
            "once decode layers have been observed, initial deferral is no longer needed");
        check(near(io_heavy.sink_tail_io_us, 0.0), "zero residual keeps sink_tail_io_us at 0");
        check(io_heavy.decide(1, 1, 32ULL << 30) && io_heavy.mapped_count(1) == 0 && !io_heavy.any_mapped_active(),
            "deferred initial eval must demote I/O-hidden single-row workload before wiring 32 GiB");

        // F11 regression: multi-row observation after single-row demotion must NOT activate mappings before
        // decide(2, ...) prices the multi-row work (prior = 414.6 us > sink_exposed = 120 us).
        for (size_t i = 0; i < N; ++i) {
            io_heavy.observe_layer(i, 2, 8, 16, false, 3120.0, 3000.0, 2300.0, 45.0, 3120.0, 3000.0, true, false);
        }
        check(!io_heavy.any_mapped_active() && io_heavy.mapped_count(2) == 0,
            "multi-row observation alone must not reactivate mappings after single-row demotion");
        check(!io_heavy.decide(2, 2, 32ULL << 30) && io_heavy.mapped_count(2) == 0 && !io_heavy.any_mapped_active(),
            "decide(2, ...) must price I/O-bound multi-row work and keep mappings off");

        // Warm-cache recovery for multi-row WITHOUT injecting any single-row mapped gap.
        bool multi_promoted = false;
        for (uint64_t tok = 3; tok <= 30; ++tok) {
            for (size_t i = 0; i < N; ++i) {
                io_heavy.observe_layer(i, 2, 8, 16, false, 2300.0, 0.0, 2300.0, 45.0, 2345.0, 0.0, false, false);
            }
            if (io_heavy.decide(2, tok, 32ULL << 30)) { multi_promoted = true; break; }
        }
        check(multi_promoted && io_heavy.mapped_count(2) == N && io_heavy.any_mapped_active(),
            "multi-row must amortize wiring cost and recover on warm cache without single-row mapped gaps");

        // Warm-cache recovery for single-row as well, without injecting any single-row mapped gap.
        bool single_promoted = false;
        for (uint64_t tok = 31; tok <= 60; ++tok) {
            for (size_t i = 0; i < N; ++i) {
                io_heavy.observe_layer(i, 1, 8, 8, false, 1150.0, 0.0, 1150.0, 45.0, 1195.0, 0.0, false, false);
            }
            if (io_heavy.decide(1, tok, 32ULL << 30)) { single_promoted = true; break; }
        }
        check(single_promoted && io_heavy.mapped_count(1) == N,
            "single-row must also recover on warm cache without prior single-row mapped gaps");

        // (b) Unbiased signed residual does not drift upward on zero-mean +/-100 us noise,
        // and a single warm token cannot pay for 32 GiB wiring.
        mapped_decode_policy noisy;
        noisy.init(N, { 15.4e6 }, std::vector<size_t>(N, 0));
        noisy.defer_initial();
        for (size_t i = 0; i < N; ++i) {
            const double actual_total = (i % 2 == 0) ? 3220.0 : 3020.0;
            noisy.observe_layer(i, 1, 8, 8, false, 3120.0, 3000.0, 1150.0, 45.0, actual_total, 3000.0, true, false);
        }
        check(std::fabs(noisy.sink_tail_io_us) < 60.0, "signed sink_tail_io_us must not drift upward on zero-mean noise");
        check(noisy.decide(1, 1, 32ULL << 30) && noisy.mapped_count(1) == 0, "noisy I/O-bound demotes on Token 1");
        for (size_t i = 0; i < N; ++i) {
            noisy.observe_layer(i, 1, 8, 8, false, 600.0, 100.0, 1150.0, 45.0, 600.0, 100.0, true, false);
        }
        check(!noisy.decide(1, 2, 32ULL << 30) && noisy.mapped_count(1) == 0,
            "single warm token must not trigger 32 GiB Metal wiring");

        // (c) Cache-friendly model (1.7 MB/expert * 8 experts -> prior ~55 us, sink_exposed ~400 us).
        mapped_decode_policy cached;
        cached.init(N, { 1.7e6 }, std::vector<size_t>(N, 0));
        cached.defer_initial();
        for (size_t i = 0; i < N; ++i) {
            cached.observe_layer(i, 1, 8, 8, false, 360.0, 0.0, 360.0, 35.0, 395.0, 0.0, false, false);
        }
        check(!cached.decide(1, 1, 15ULL << 30) && cached.mapped_count(1) == N && cached.any_mapped_active(),
            "deferred initial eval must immediately keep cache-friendly workload mapped");
    }
}

int main() {
    learning_contract(); prefetch_contract(); placement_contract(); calibration_contract(); lane_window_contract();
    overhead_rows_contract(); homing_margin_contract(); cost_filter_contract(); mapped_decode_policy_contract();
    std::puts("RUNTIME_POLICY_PASS learning placement prefetch calibration homing_margin cost_filter mapped_decode");
}
