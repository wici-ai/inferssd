// SPDX-License-Identifier: Apache-2.0
// Grouped prefill over a ggml backend, for a GPU that shares host memory: see graph-lane.h.
#include "graph-lane.h"
#include "shared-memory.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "host/arbiter.h"
#include "io/ring-types.h"
#include "place/layer-plan.h"
#include "platform/memory.h"
#include "platform/threads.h"
#include "telemetry/telemetry.h"
#include "../../ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ssd { namespace gpu {
namespace {

using lane_clock = std::chrono::steady_clock;
double elapsed_us(lane_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(lane_clock::now() - start).count();
}
void report(char * error, size_t size, const char * message) {
    if (error && size) { std::snprintf(error, size, "%s", message); }
}

// The most experts one graph takes. No more of a pass's streamed experts land at once than the sink's read ring holds;
// a larger graph would only take more working memory for copies of weights the device cannot read in place.
constexpr size_t batch_experts = size_t(ssd::io::expert_ring_depth);
// A bound on one expert's tensors in a graph: 3 weights, its rows, 3 products and up to 9 activation ops (SiTU from
// plain operations), 16 in all.
constexpr size_t tensors_per_expert = 24;
// Vulkan refuses host memory whose pointer or size is off the device's minImportedHostPointerAlignment, which ggml does
// not report (4 KiB on the GPUs we have seen); Metal maps the pages around any pointer. The lane's own working memory
// takes a bound above that.
constexpr size_t work_alignment = size_t(1) << 16;

// A range of host memory the device reads in place.
struct imported_range {
    const char * base;
    size_t bytes;
    ggml_backend_buffer_t buffer;
};

struct lane_expert {
    int32_t request;
    const void * role[3];
    int (*stage)(void *, int32_t, int);
    void * stage_context;
    std::vector<int32_t> rows;  // its tokens, ascending; a token's duplicate routes are merged
    std::vector<float> weights;
    std::vector<std::pair<size_t, float>> extra_weights; // some activations round each weighted route separately
};

// The chain's line from whole graphs: a graph of c experts and r rows takes c * fixed + r * route. Least squares over
// the pass, both terms kept at or above zero; a pass's per-expert sums for the cost table are then built from the line.
struct batch_fit {
    double cc = 0, cr = 0, rr = 0, ct = 0, rt = 0;
    void add(double count, double rows, double us) {
        cc += count * count; cr += count * rows; rr += rows * rows; ct += count * us; rt += rows * us;
    }
    void line(double & fixed, double & route) const {
        const double det = cc * rr - cr * cr;
        fixed = det > 0 ? (ct * rr - rt * cr) / det : -1.0;
        route = det > 0 ? (rt * cc - ct * cr) / det : -1.0;
        if (fixed < 0) { fixed = 0; route = rr > 0 ? rt / rr : 0; }
        else if (route < 0) { route = 0; fixed = cc > 0 ? ct / cc : 0; }
    }
};

struct lane {
    using import_fn = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, size_t);
    ggml_backend_dev_t device = nullptr;
    ggml_backend_t backend = nullptr;
    ssd::host::context_client * host = nullptr;
    telemetry::writer * events = nullptr;
    graph_times_fn graph_times = nullptr;
    transformed_weight_alignment_fn transformed_weight_alignment = nullptr;
    int32_t prepared_layer = -1;
    struct measurements {
        size_t graphs = 0, timed = 0, schedule_timed = 0, queue_timed = 0, cold = 0;
        double submit = 0, wait = 0, active = 0, schedule = 0, queue = 0;
        uint64_t reordered_weight_bytes = 0;
    } measured;
    import_fn import_no_res = nullptr;
    bool decode_host_enabled = false;
    size_t tensor_alignment = 1;
    std::mutex imports_mutex;
    std::vector<imported_range> imports;
    // The rows of a pass and copies of the weights the device cannot read where they are.
    void * work = nullptr;
    size_t work_bytes = 0;
    ggml_backend_buffer_t work_buffer = nullptr;
    char * work_base = nullptr;
    int latent = 0, hidden = 0;
    ggml_type up_type = GGML_TYPE_COUNT, gate_type = GGML_TYPE_COUNT, down_type = GGML_TYPE_COUNT;  // the prepared layer's
    bool format_known = false, usable = false;
    // Every format of the declared layout, with the device's answer, and each layer's (layer_format, by layer ID). A
    // pass's working memory holds copies of the largest expert of those it runs, whichever layer comes next.
    struct known_format {
        ggml_type up, gate, down;
        bool usable, oai_bf16 = false;
        uint32_t output_inner_roles = 0;
        std::set<std::pair<int, size_t>> warmed = {};
    };
    std::vector<known_format> formats;
    std::vector<int> layer_format;
    int selected_format = -1;
    bool has_oai_bf16 = false;
    size_t largest_expert = 0;
    bool pass_ready = false;  // this pass's working memory is there (reserve_pass): else every expert stays on the CPU
    int pass_tokens = 0;      // the tokens it was reserved for
    int pass_graph_rows = 0;  // not all tokens share a single graph
    // Persistent worker serving both grouped prefill passes and decode host batches.
    struct decode_route {
        int32_t out_route;
        int32_t input_row;
        float weight;
    };
    struct decode_batch {
        std::vector<ssd_vram_host_job> jobs;
    };
    struct prepared_decode_job {
        ssd_vram_host_job job;
        std::vector<int32_t> urows;
        std::vector<decode_route> routes;
        std::vector<size_t> route_urow;
        size_t copy_bytes = 0;
    };
    struct inflight_decode {
        std::vector<prepared_decode_job> items;
        size_t pos = 0, end = 0;
        uint64_t sub_rows = 0;
        ggml_context * ctx = nullptr;
        std::vector<ggml_tensor *> outputs;
        lane_clock::time_point compute_start = {};
        double build_us = 0.0;
        double submit_us = 0.0;
        bool active = false;
    };
    std::mutex work_mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::thread worker;
    bool worker_started = false;
    bool worker_stop = false;
    bool prefill_pending = false;
    bool worker_busy = false;
    inflight_decode decode_inflight;
    std::deque<decode_batch> decode_queue;
    // One grouped-prefill pass, from launch to finish.
    std::vector<lane_expert> experts;
    const char * input = nullptr;
    size_t input_stride = 0;
    ssd_vram_activation activation = {};
    std::vector<float> post_norm;  // latent weights of a per-expert post norm, or empty
    float post_norm_eps = 0.0f;
    int ntokens = 0;
    std::vector<float> accumulator;
    std::vector<uint8_t> touched;
    std::string failure;
    ssd_vram_prefill_stats stats = {};
    batch_fit fit;
    double last_fixed_us = 0, last_route_us = 0;
    uint64_t total_experts = 0, total_routes = 0, copied_bytes = 0;
    uint64_t copied_bytes_at_launch = 0;
    // One decode layer (1-row or multi-row speculative), from format prepare/launch to finish.
    bool decode_live = false;
    bool decode_multi_row = false;
    bool decode_work_ready = false;
    bool decode_layer_used = false;
    int decode_nrequests = 0;
    int decode_routes = 0;
    ssd_vram_activation decode_activation = {};
    std::vector<float> decode_input_copy;
    std::vector<std::vector<decode_route>> decode_req_routes;
    std::vector<float> decode_out;
    std::vector<uint8_t> decode_done;
    std::string decode_failure;
    std::mutex costs_mutex;
    std::deque<std::pair<double, double>> decode_samples;
    double decode_call_us = 0.0, decode_expert_us = 0.0;
    double decode_build_us = 0.0, decode_submit_us = 0.0, decode_compute_us = 0.0, decode_out_us = 0.0, decode_wait_us = 0.0;
    uint64_t decode_batches = 0, decode_experts = 0, decode_total_routes = 0;

    ~lane() {
        drain();
        {
            std::lock_guard<std::mutex> lock(work_mutex);
            worker_stop = true;
        }
        work_cv.notify_one();
        if (worker.joinable()) { worker.join(); }
        GGML_LOG_INFO("[graph_lane] experts=%llu routes=%llu copied_bytes=%llu decode_batches=%llu decode_experts=%llu "
            "decode_routes=%llu decode_call_us=%.1f decode_expert_us=%.1f decode_build_ms=%.1f decode_submit_ms=%.1f "
            "decode_compute_ms=%.1f decode_out_ms=%.1f decode_wait_ms=%.1f\n",
            (unsigned long long) total_experts, (unsigned long long) total_routes, (unsigned long long) copied_bytes,
            (unsigned long long) decode_batches, (unsigned long long) decode_experts,
            (unsigned long long) decode_total_routes, decode_call_us, decode_expert_us,
            decode_build_us / 1e3, decode_submit_us / 1e3, decode_compute_us / 1e3, decode_out_us / 1e3,
            decode_wait_us / 1e3);
        release_work();
        for (const auto & range : imports) { ggml_backend_buffer_free(range.buffer); }
        if (backend) { ggml_backend_free(backend); }
    }
    void ensure_worker() {
        std::lock_guard<std::mutex> lock(work_mutex);
        if (worker_started) { return; }
        worker = std::thread([this] { worker_loop(); });
        worker_started = true;
    }
    void drain() {
        std::unique_lock<std::mutex> lock(work_mutex);
        done_cv.wait(lock, [this] {
            return !prefill_pending && !decode_inflight.active && decode_queue.empty() && !worker_busy;
        });
    }
    void worker_loop() {
        (void) ssd::platform::set_thread_role(ssd::platform::thread_role::io);
        for (;;) {
            bool do_prefill = false;
            inflight_decode inflight;
            bool do_inflight = false;
            decode_batch batch;
            bool do_decode = false;
            {
                std::unique_lock<std::mutex> lock(work_mutex);
                work_cv.wait(lock, [this] {
                    return worker_stop || prefill_pending || decode_inflight.active || !decode_queue.empty();
                });
                if (prefill_pending) {
                    prefill_pending = false;
                    worker_busy = true;
                    do_prefill = true;
                } else if (decode_inflight.active) {
                    inflight = std::move(decode_inflight);
                    decode_inflight = {};
                    worker_busy = true;
                    do_inflight = true;
                } else if (!decode_queue.empty()) {
                    batch = std::move(decode_queue.front());
                    decode_queue.pop_front();
                    // Coalesce any decode batches already queued so the backend executes them in one graph.
                    while (!decode_queue.empty()) {
                        auto & more = decode_queue.front().jobs;
                        batch.jobs.insert(batch.jobs.end(), more.begin(), more.end());
                        decode_queue.pop_front();
                    }
                    worker_busy = true;
                    do_decode = true;
                } else if (worker_stop) {
                    return;
                }
            }
            if (do_prefill) {
                run_pass();
            } else if (do_inflight) {
                try {
                    complete_decode_subbatch(inflight);
                    if (decode_failure.empty() && inflight.end < inflight.items.size()) {
                        run_decode_items(inflight.items, inflight.end);
                    }
                } catch (const std::exception & e) {
                    if (decode_failure.empty()) { decode_failure = e.what(); }
                }
            } else if (do_decode) {
                try {
                    if (decode_failure.empty()) {
                        auto items = prepare_decode_items(batch.jobs.data(), batch.jobs.size());
                        run_decode_items(items, 0);
                    }
                } catch (const std::exception & e) {
                    if (decode_failure.empty()) { decode_failure = e.what(); }
                }
            }
            {
                std::lock_guard<std::mutex> lock(work_mutex);
                worker_busy = false;
                if (!prefill_pending && !decode_inflight.active && decode_queue.empty()) { done_cv.notify_all(); }
            }
        }
    }
    void release_work() {
        if (work_buffer) { ggml_backend_buffer_free(work_buffer); work_buffer = nullptr; }
        if (work) { ssd::platform::aligned_free(work); work = nullptr; }
        work_bytes = 0; work_base = nullptr;
        pass_ready = false;
        decode_work_ready = false;
    }
    void release_pass() {
        release_work();
        std::vector<float>().swap(accumulator);
        std::vector<uint8_t>().swap(touched);
    }
    size_t expert_bytes(ggml_type up, ggml_type gate, ggml_type down) const {
        return (ggml_row_size(up, latent) + ggml_row_size(gate, latent)) * hidden + ggml_row_size(down, hidden) * latent;
    }
    size_t row_bytes() const {
        // OAI-BF16 adds two explicit casts after the fused activation. The BF16 result takes half a float row.
        return (size_t(2) * latent + size_t(has_oai_bf16 ? 5 : 4) * hidden) * sizeof(float);
    }
    size_t work_needed(int rows) const {
        const size_t padding = batch_experts * tensors_per_expert * std::max<size_t>(tensor_alignment, 64);
        const size_t bytes = size_t(rows) * row_bytes() + batch_experts * largest_expert + padding;
        return (bytes + work_alignment - 1) & ~(work_alignment - 1);
    }
    double decode_prior_expert_us() const {
        // Conservative unified-memory read prior (~200 GB/s = 5 us/MB); do not reuse prefill's last_fixed_us because
        // short tail prefill passes have no call_us intercept and absorb command-buffer overhead into last_fixed_us.
        return std::max(10.0, double(largest_expert) / 1e6 * 5.0);
    }
    size_t decode_work_needed(int rows, size_t max_experts) const {
        const size_t rows_cap = size_t(std::max(64, rows));
        const size_t experts_cap = std::max<size_t>(32, max_experts);
        const size_t padding = experts_cap * tensors_per_expert * std::max<size_t>(tensor_alignment, 64);
        const size_t bytes = rows_cap * row_bytes() + size_t(2) * largest_expert + padding;
        return (bytes + work_alignment - 1) & ~(work_alignment - 1);
    }
    void materialize_work(size_t needed) {
        work = ssd::platform::aligned_alloc_bytes(work_alignment, needed);
        if (!work) { throw std::runtime_error("the GPU lane cannot allocate its working memory"); }
        // arena_populate also succeeds by touching pages individually (its false return is not an error).
        (void) ssd::platform::arena_populate(work, needed);
        work_buffer = import_no_res ? import_no_res(device, work, needed, needed)
                                    : ggml_backend_dev_buffer_from_host_ptr(device, work, needed, needed);
        if (!work_buffer) { throw std::runtime_error("the GPU cannot read the lane's working memory in place"); }
        work_base = static_cast<char *>(ggml_backend_buffer_get_base(work_buffer));
        if (!work_base) { throw std::runtime_error("the GPU lane's work buffer has no base"); }
        work_bytes = needed;
    }
    void ensure_decode_work(int rows, size_t max_experts) {
        decode_work_ready = false;
        if (!decode_host_enabled || !format_known || !usable || !largest_expert || rows <= 0) { return; }
        const size_t needed = decode_work_needed(rows, max_experts);
        if (work_bytes >= needed) {
            decode_work_ready = true;
            return;
        }
        release_work();
        ssd::host::allocation_ticket ticket;
        try {
            if (host) {
                auto grant = host->take(needed, 0, ssd::host::requester::outside, false,
                    ssd::host::allocation_class::tracked);
                if (!grant) { throw std::runtime_error(grant.error); }
                ticket = std::move(grant.value);
            }
            materialize_work(needed);
            ticket.commit();
            decode_work_ready = true;
        } catch (const std::exception & e) {
            release_work();
            ticket.cancel();
            GGML_LOG_INFO("[graph_lane] decode stays on the CPU: %s\n", e.what());
        }
    }
    // Before a pass's reads, the one point where the host budget can make room: no layer holds a lease. Sized for every
    // format the device runs (the layer about to be prepared may be any of them). The lane is optional, so a refusal
    // leaves this pass to the CPU and fails nothing.
    void reserve_pass(int tokens, int max_graph_rows) {
        drain();
        pass_ready = false;
        if (!format_known || !largest_expert || tokens <= 0 || max_graph_rows <= 0 || max_graph_rows > tokens) { return; }
        ssd::host::allocation_ticket ticket;
        try {
            const size_t needed = work_needed(max_graph_rows);
            const bool replace_work = work_bytes < needed;
            if (replace_work) { release_work(); }
            const size_t values = size_t(tokens) * size_t(latent);
            // Price the whole new allocations, including the old vectors that can coexist during reserve(). The
            // work is released above, and one ticket holds both its replacement and the output growth until all
            // of their pages are materialized and the backend has imported the work buffer.
            const uint64_t growth = (replace_work ? uint64_t(needed) : 0) +
                (values > accumulator.capacity() ? uint64_t(values) * sizeof(float) : 0) +
                (size_t(tokens) > touched.capacity() ? uint64_t(tokens) : 0);
            if (host && growth) {
                auto grant = host->take(growth, 0, ssd::host::requester::gpu_tier, true,
                    ssd::host::allocation_class::tracked);
                if (!grant) { throw std::runtime_error(grant.error); }
                ticket = std::move(grant.value);
            }
            if (replace_work) { materialize_work(needed); }
            // reserve alone does not first-touch new pages. Value-initialize all of the new capacity now, not after
            // the read ring starts, and keep the ticket pending until the import and both allocations succeed.
            accumulator.reserve(values);
            accumulator.resize(values);
            touched.reserve(size_t(tokens));
            touched.resize(size_t(tokens));
            ticket.commit();
            pass_ready = true;
            pass_tokens = tokens;
            pass_graph_rows = max_graph_rows;
        } catch (const std::exception & e) {
            // Free any partially materialized work while its ticket is still held, including an imported handle,
            // then cancel the admission. The sink sees transient_available()==false before starting its reads.
            release_pass();
            ticket.cancel();
            GGML_LOG_INFO("[graph_lane] this pass stays on the CPU: %s\n", e.what());
        }
    }
    char * host_of(const ggml_tensor * tensor) const {
        return static_cast<char *>(work) + (static_cast<const char *>(tensor->data) - work_base);
    }
    // The declared layout: its formats, each with the device's answer, and which layer has which.
    void declare(const ssd_expert_layout & layout) {
        if (format_known) { throw std::runtime_error("the GPU lane's expert layout is declared twice"); }
        latent = layout.latent; hidden = layout.hidden;
        for (int k = 0; k < layout.n_formats; ++k) {
            const auto & f = layout.formats[k];
            learn(ggml_type(f.role[SSD_EXPERT_UP].type), ggml_type(f.role[SSD_EXPERT_GATE].type),
                ggml_type(f.role[SSD_EXPERT_DOWN].type), f.output_inner_roles);
        }
        for (int i = 0; i < layout.n_layers; ++i) {
            const int32_t id = layout.layers[i].id;
            if (id < 0 || id >= SSD_VRAM_MAX_LAYERS) { throw std::runtime_error("invalid GPU lane expert layer"); }
            if (size_t(id) >= layer_format.size()) { layer_format.resize(size_t(id) + 1, -1); }
            layer_format[size_t(id)] = layout.layers[i].format;
        }
        format_known = true;
    }
    // The prepared layer's format: whether the device runs it.
    void select(int32_t layer) {
        const int k = layer >= 0 && size_t(layer) < layer_format.size() ? layer_format[size_t(layer)] : -1;
        if (k < 0) { throw std::runtime_error("the GPU lane has no expert format for layer " + std::to_string(layer)); }
        prepared_layer = layer;
        selected_format = k;
        const known_format & now = formats[size_t(k)];
        up_type = now.up; gate_type = now.gate; down_type = now.down; usable = now.usable;
    }
    // Whether the device can run a format at all, from its own answer about the chain's operations: the layout's
    // formats in their order.
    void learn(ggml_type up_type_, ggml_type gate_type_, ggml_type down_type_, uint32_t output_inner_roles) {
        known_format known = { up_type_, gate_type_, down_type_, false };
        known.output_inner_roles = output_inner_roles;
        const auto whole = [&](ggml_type type, int columns) {
            return int(type) >= 0 && int(type) < int(GGML_TYPE_COUNT) && ggml_blck_size(type) > 0 && columns % ggml_blck_size(type) == 0;
        };
        ggml_init_params params{ggml_tensor_overhead() * tensors_per_expert, nullptr, true};
        ggml_context * ctx = whole(up_type_, latent) && whole(gate_type_, latent) && whole(down_type_, hidden) ?
            ggml_init(params) : nullptr;
        if (ctx) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, 2);
            const auto weight = [&](ggml_type type, int columns, int rows, int role) {
                if (!store::output_inner(output_inner_roles, role)) { return ggml_new_tensor_2d(ctx, type, columns, rows); }
                ggml_tensor * raw = ggml_new_tensor_2d(ctx, type, rows, columns);
                return ggml_cont(ctx, ggml_transpose(ctx, raw));
            };
            ggml_tensor * up = weight(up_type_, latent, hidden, SSD_EXPERT_UP);
            ggml_tensor * gate = weight(gate_type_, latent, hidden, SSD_EXPERT_GATE);
            ggml_tensor * down = weight(down_type_, hidden, latent, SSD_EXPERT_DOWN);
            ggml_tensor * u = ggml_mul_mat(ctx, up, x);
            ggml_tensor * g = ggml_mul_mat(ctx, gate, x);
            ggml_tensor * d = ggml_mul_mat(ctx, down, u);
            // The products and what every activation can be made of (activate).
            ggml_tensor * plain[] = { u, g, d, ggml_mul(ctx, u, u), ggml_silu(ctx, u), ggml_clamp(ctx, u, -1.0f, 1.0f),
                ggml_scale(ctx, u, 2.0f), ggml_tanh(ctx, u), ggml_sigmoid(ctx, u) };
            known.usable = true;
            for (ggml_tensor * op : plain) { known.usable = known.usable && ggml_backend_dev_supports_op(device, op); }
            for (ggml_tensor * op : { up, gate, down }) {
                if (op->op == GGML_OP_CONT) { known.usable &= ggml_backend_dev_supports_op(device, op); }
            }
            if (known.usable && known.up == GGML_TYPE_BF16 && known.gate == GGML_TYPE_BF16 && known.down == GGML_TYPE_BF16) {
                ggml_tensor * fused = ggml_swiglu_oai(ctx, g, u, 1.702f, 7.0f);
                ggml_tensor * rounded = ggml_cast(ctx, fused, GGML_TYPE_BF16);
                ggml_tensor * restored = ggml_cast(ctx, rounded, GGML_TYPE_F32);
                known.oai_bf16 = ggml_backend_dev_supports_op(device, fused) &&
                    ggml_backend_dev_supports_op(device, rounded) && ggml_backend_dev_supports_op(device, restored) &&
                    ggml_backend_dev_supports_op(device, ggml_mul_mat(ctx, down, restored));
                has_oai_bf16 |= known.oai_bf16;
            }
            ggml_free(ctx);
        }
        formats.push_back(known);
        if (known.usable) {
            size_t bytes = expert_bytes(up_type_, gate_type_, down_type_);
            // Imported raw data still needs a graph-owned reordered matrix. Also allow copied raw data when the ring
            // offset is not device-aligned; the canonical case retains its existing single-copy upper bound.
            if (store::output_inner(output_inner_roles, SSD_EXPERT_UP)) { bytes += ggml_row_size(up_type_, latent) * hidden; }
            if (store::output_inner(output_inner_roles, SSD_EXPERT_GATE)) { bytes += ggml_row_size(gate_type_, latent) * hidden; }
            if (store::output_inner(output_inner_roles, SSD_EXPERT_DOWN)) { bytes += ggml_row_size(down_type_, hidden) * latent; }
            largest_expert = std::max(largest_expert, bytes);
        }
    }
    // The fused operation where the device has it, else the same math from plain operations.
    ggml_tensor * activate(ggml_context * ctx, ggml_tensor * gate, ggml_tensor * up, const ssd_vram_activation & act) const {
        switch (act.kind) {
            case SSD_VRAM_ACTIVATION_SWIGLU: {
                ggml_tensor * fused = ggml_swiglu_split(ctx, gate, up);
                return ggml_backend_dev_supports_op(device, fused) ? fused : ggml_mul(ctx, ggml_silu(ctx, gate), up);
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_CLAMP: {
                const float limit = act.swiglu_limit;
                ggml_tensor * fused = ggml_swiglu_clamp(ctx, gate, up, limit);
                if (ggml_backend_dev_supports_op(device, fused)) { return fused; }
                ggml_tensor * bounded = ggml_clamp(ctx, gate, -std::numeric_limits<float>::max(), limit);
                return ggml_mul(ctx, ggml_silu(ctx, bounded), ggml_clamp(ctx, up, -limit, limit));
            }
            case SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16: {
                ggml_tensor * activated = ggml_swiglu_oai(ctx, gate, up, 1.702f, act.swiglu_limit);
                return ggml_cast(ctx, ggml_cast(ctx, activated, GGML_TYPE_BF16), GGML_TYPE_F32);
            }
            case SSD_VRAM_ACTIVATION_SITU: {
                const float beta = act.situ_beta, linear = act.situ_linear_beta;
                // row_bytes() allows four hidden rows: up, gate, its bounded copy and its sigmoid.
                ggml_tensor * bounded = ggml_scale(ctx, gate, 1.0f / beta);
                bounded = ggml_tanh_inplace(ctx, bounded);
                bounded = ggml_scale_inplace(ctx, bounded, beta);
                bounded = ggml_mul_inplace(ctx, bounded, ggml_sigmoid(ctx, gate));
                if (linear > 0.0f) {
                    up = ggml_scale_inplace(ctx, up, 1.0f / linear);
                    up = ggml_tanh_inplace(ctx, up);
                    up = ggml_scale_inplace(ctx, up, linear);
                }
                return ggml_mul_inplace(ctx, bounded, up);
            }
            default:
                throw std::runtime_error("the GPU lane has no such activation");
        }
    }
    // The range the device can read these bytes in, at an offset it allows (a copy of it); false: they need a copy.
    // The ranges are sorted by base and do not overlap: the read ring's buffers and the RAM cache's slots.
    bool readable(const void * data, size_t bytes, size_t required_alignment, imported_range & out) {
        const char * pointer = static_cast<const char *>(data);
        std::lock_guard<std::mutex> lock(imports_mutex);
        auto after = std::upper_bound(imports.begin(), imports.end(), pointer,
            [](const char * p, const imported_range & r) { return p < r.base; });
        if (after == imports.begin()) { return false; }
        const imported_range & range = *(after - 1);
        const uintptr_t offset = reinterpret_cast<uintptr_t>(pointer) - reinterpret_cast<uintptr_t>(range.base);
        if (offset > range.bytes || bytes > range.bytes - offset || offset % required_alignment) {
            return false;
        }
        out = range;
        return true;
    }
    // A weight matrix where it is, when the device can read it there; else a copy in working memory.
    void place_weights(ggml_tensor * tensor, const void * data, bool transformed, ggml_tallocr & scratch) {
        const size_t bytes = ggml_nbytes(tensor);
        imported_range range = {};
        const size_t alternative = transformed && transformed_weight_alignment ?
            transformed_weight_alignment(backend, tensor->type) : 0;
        const size_t required_alignment = alternative ? std::min(tensor_alignment, alternative) : tensor_alignment;
        if (readable(data, bytes, required_alignment, range)) {
            const size_t offset = size_t(static_cast<const char *>(data) - range.base);
            if (ggml_backend_tensor_alloc(range.buffer, tensor,
                    static_cast<char *>(ggml_backend_buffer_get_base(range.buffer)) + offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane cannot place a weight matrix in host memory");
            }
            return;
        }
        if (ggml_tallocr_alloc(&scratch, tensor) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("the GPU lane's working memory is too small");
        }
        std::memcpy(host_of(tensor), data, bytes);
        copied_bytes += bytes;
    }
    void run_batch(size_t first, size_t count) {
        const auto start = lane_clock::now();
        const size_t nodes = count * tensors_per_expert;
        ggml_init_params params{ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true};
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { throw std::runtime_error("the GPU lane cannot build a graph"); }
        struct context_free { ggml_context * c; ~context_free() { ggml_free(c); } } owner{ctx};
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, nodes, false);
        ggml_tallocr scratch = ggml_tallocr_new(work_buffer);
        std::vector<ggml_tensor *> inputs(count), ups(count), gates(count), acts(count), outputs(count);
        uint64_t rows = 0;
        const uint32_t storage = formats[size_t(selected_format)].output_inner_roles;
        for (size_t i = 0; i < count; ++i) {
            const lane_expert & expert = experts[first + i];
            rows += expert.rows.size();
            const auto weight = [&](ggml_type type, int columns, int rows, int role) {
                const bool output_inner = store::output_inner(storage, role);
                ggml_tensor * raw = ggml_new_tensor_2d(ctx, type, output_inner ? rows : columns, output_inner ? columns : rows);
                place_weights(raw, expert.role[role], output_inner, scratch);
                if (events && output_inner) { measured.reordered_weight_bytes += ggml_nbytes(raw); }
                return output_inner ? ggml_cont(ctx, ggml_transpose(ctx, raw)) : raw;
            };
            ggml_tensor * up = weight(up_type, latent, hidden, SSD_EXPERT_UP);
            ggml_tensor * gate = weight(gate_type, latent, hidden, SSD_EXPERT_GATE);
            ggml_tensor * down = weight(down_type, hidden, latent, SSD_EXPERT_DOWN);
            inputs[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, int64_t(expert.rows.size()));
            if (ggml_tallocr_alloc(&scratch, inputs[i]) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane's working memory is too small");
            }
            ups[i] = ggml_mul_mat(ctx, up, inputs[i]);
            gates[i] = ggml_mul_mat(ctx, gate, inputs[i]);
            acts[i] = activate(ctx, gates[i], ups[i], activation);
            outputs[i] = ggml_mul_mat(ctx, down, acts[i]);
        }
        // Breadth-first expansion: all up/gate matmuls, then activations, then down matmuls.
        // Grouping independent stages minimizes GPU synchronization barriers across experts.
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, ups[i]);
            ggml_build_forward_expand(graph, gates[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, acts[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, outputs[i]);
        }
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            // In-place activation nodes share the storage of their input.
            const ggml_status placed = node->view_src ? ggml_backend_view_init(node) : ggml_tallocr_alloc(&scratch, node);
            if (placed != GGML_STATUS_SUCCESS) { throw std::runtime_error("the GPU lane's working memory is too small"); }
        }
        const size_t row_size = size_t(latent) * sizeof(float);
        const bool oai_bf16 = activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
        for (size_t i = 0; i < count; ++i) {
            char * to = host_of(inputs[i]);
            for (int32_t token : experts[first + i].rows) {
                const char * from = input + size_t(token) * input_stride;
                if (oai_bf16) {
                    const auto * v = reinterpret_cast<const float *>(from);
                    auto * w = reinterpret_cast<float *>(to);
                    for (int c = 0; c < latent; ++c) { w[c] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v[c])); }
                } else { std::memcpy(to, from, row_size); }
                to += row_size;
            }
        }
        const double fill_us = elapsed_us(start);
        const auto compute_start = lane_clock::now();
        ggml_status status;
        double submit_us = 0, wait_us = 0;
        if (events) {
            status = ggml_backend_graph_compute_async(backend, graph);
            const auto wait_start = lane_clock::now();
            ggml_backend_synchronize(backend);
            submit_us = std::chrono::duration<double, std::micro>(wait_start - compute_start).count();
            wait_us = elapsed_us(wait_start);
        } else {
            status = ggml_backend_graph_compute(backend, graph);
        }
        if (status != GGML_STATUS_SUCCESS) { throw std::runtime_error("the GPU lane's graph failed"); }
        const double compute_us = elapsed_us(compute_start);
        if (events) {
            ++measured.graphs;
            measured.submit += submit_us;
            measured.wait += wait_us;
            double active = 0, schedule = -1, queue = -1;
            if (graph_times && graph_times(backend, &active, &schedule, &queue)) {
                ++measured.timed;
                measured.active += active;
                if (schedule >= 0) { ++measured.schedule_timed; measured.schedule += schedule; }
                if (queue >= 0) { ++measured.queue_timed; measured.queue += queue; }
            }
        }
        const auto add_start = lane_clock::now();
        for (size_t i = 0; i < count; ++i) {
            const lane_expert & expert = experts[first + i];
            float * from = reinterpret_cast<float *>(host_of(outputs[i]));
            size_t extra = 0;
            for (size_t row = 0; row < expert.rows.size(); ++row, from += latent) {
                if (!post_norm.empty()) {
                    double sum = 0;
                    for (int c = 0; c < latent; ++c) { from[c] *= post_norm[size_t(c)]; sum += double(from[c]) * from[c]; }
                    const float scale = 1.0f / std::sqrt(float(sum / latent) + post_norm_eps);
                    for (int c = 0; c < latent; ++c) { from[c] *= scale; }
                }
                const size_t token = size_t(expert.rows[row]);
                float * to = accumulator.data() + token * size_t(latent);
                const float weight = expert.weights[row];
                touched[token] = 1;
                if (oai_bf16) {
                    const auto add_route = [&](float route_weight) {
                        for (int c = 0; c < latent; ++c) {
                            to[c] += ggml_bf16_to_fp32(ggml_fp32_to_bf16(from[c] * route_weight));
                        }
                    };
                    add_route(weight);
                    while (extra < expert.extra_weights.size() && expert.extra_weights[extra].first == row) {
                        add_route(expert.extra_weights[extra++].second);
                    }
                } else {
                    for (int c = 0; c < latent; ++c) { to[c] += from[c] * weight; }
                }
            }
        }
        const double add_us = elapsed_us(add_start);
        // Pipeline compilation belongs to request time, not the steady per-route fit. The cached format's
        // dimensions, activation and exact row count each omit their first successful graph only.
        auto & known = formats[size_t(selected_format)];
        size_t new_shapes = 0;
        for (size_t i = 0; i < count; ++i) {
            // The graph succeeded; failed reads/graphs never mark a shape warm. Counts are bounded by the ubatch.
            new_shapes += known.warmed.emplace(activation.kind, experts[first + i].rows.size()).second;
        }
        if (events && new_shapes) { ++measured.cold; }
        if (!new_shapes) {
            fit.add(double(count), double(rows), compute_us);
            for (size_t i = 0; i < count; ++i) {
                const double r = double(experts[first + i].rows.size());
                stats.host_fit_experts += 1; stats.host_fit_routes += r; stats.host_fit_routes_sq += r * r;
            }
        } else {
            GGML_LOG_INFO("[graph_lane] event=calibration_cold up=%s gate=%s down=%s latent=%d hidden=%d "
                "activation=%d new_shapes=%zu experts=%zu routes=%llu compute_us=%.3f\n", ggml_type_name(up_type),
                ggml_type_name(gate_type), ggml_type_name(down_type), latent, hidden, activation.kind, new_shapes, count,
                (unsigned long long) rows, compute_us);
        }
        stats.engine_overhead_us += fill_us + add_us;
        stats.ssd_transient_experts += count;
        stats.ssd_transient_routes += rows;
        total_experts += count;
        total_routes += rows;
    }
    std::vector<prepared_decode_job> prepare_decode_items(const ssd_vram_host_job * jobs, size_t count) {
        const size_t role_nbytes[3] = {
            ggml_row_size(up_type, latent) * size_t(hidden),
            ggml_row_size(gate_type, latent) * size_t(hidden),
            ggml_row_size(down_type, hidden) * size_t(latent),
        };
        std::vector<prepared_decode_job> items;
        items.reserve(count);
        for (size_t idx = 0; idx < count; ++idx) {
            const auto & job = jobs[idx];
            prepared_decode_job item = {};
            item.job = job;
            if (!decode_multi_row) {
                item.urows.push_back(0);
                item.routes.push_back({ job.row, 0, job.weight });
                item.route_urow.push_back(0);
            } else {
                const auto & rr = decode_req_routes[size_t(job.row)];
                if (rr.empty()) { continue; }
                item.routes = rr;
                item.route_urow.reserve(rr.size());
                for (const auto & r : rr) {
                    if (item.urows.empty() || item.urows.back() != r.input_row) {
                        item.urows.push_back(r.input_row);
                    }
                    item.route_urow.push_back(item.urows.size() - 1);
                }
            }
            for (int role = 0; role < 3; ++role) {
                imported_range tmp = {};
                if (!readable(job.role[role], role_nbytes[role], tensor_alignment, tmp)) { item.copy_bytes += role_nbytes[role]; }
            }
            items.push_back(std::move(item));
        }
        return items;
    }
    void submit_decode_subbatch(const std::vector<prepared_decode_job> & items, size_t pos, inflight_decode & out) {
        const size_t pad = std::max<size_t>(tensor_alignment, 64);
        const size_t row_size = size_t(latent) * sizeof(float);
        size_t end = pos;
        size_t used_bytes = 0;
        uint64_t sub_rows = 0;
        while (end < items.size()) {
            const size_t need = items[end].urows.size() * row_bytes() + items[end].copy_bytes +
                tensors_per_expert * pad;
            if (end > pos && used_bytes + need > work_bytes) { break; }
            used_bytes += need;
            sub_rows += items[end].urows.size();
            ++end;
        }
        const size_t count = end - pos;
        const auto batch_start = lane_clock::now();
        const size_t nodes = count * tensors_per_expert;
        ggml_init_params params{ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true};
        ggml_context * ctx = ggml_init(params);
        if (!ctx) { throw std::runtime_error("the GPU lane cannot build a decode graph"); }
        struct context_guard { ggml_context * c; ~context_guard() { if (c) { ggml_free(c); } } } guard{ctx};
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, nodes, false);
        ggml_tallocr scratch = ggml_tallocr_new(work_buffer);
        std::vector<ggml_tensor *> inputs(count), ups(count), gates(count), acts(count), outputs(count);
        for (size_t i = 0; i < count; ++i) {
            const auto & item = items[pos + i];
            ggml_tensor * up = ggml_new_tensor_2d(ctx, up_type, latent, hidden);
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, gate_type, latent, hidden);
            ggml_tensor * down = ggml_new_tensor_2d(ctx, down_type, hidden, latent);
            place_weights(up, item.job.role[0], false, scratch);
            place_weights(gate, item.job.role[1], false, scratch);
            place_weights(down, item.job.role[2], false, scratch);
            inputs[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, int64_t(item.urows.size()));
            if (ggml_tallocr_alloc(&scratch, inputs[i]) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("the GPU lane's decode working memory is too small");
            }
            ups[i] = ggml_mul_mat(ctx, up, inputs[i]);
            gates[i] = ggml_mul_mat(ctx, gate, inputs[i]);
            acts[i] = activate(ctx, gates[i], ups[i], decode_activation);
            outputs[i] = ggml_mul_mat(ctx, down, acts[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, ups[i]);
            ggml_build_forward_expand(graph, gates[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, acts[i]);
        }
        for (size_t i = 0; i < count; ++i) {
            ggml_build_forward_expand(graph, outputs[i]);
        }
        for (int n = 0; n < ggml_graph_n_nodes(graph); ++n) {
            ggml_tensor * node = ggml_graph_node(graph, n);
            const ggml_status placed = node->view_src ? ggml_backend_view_init(node) : ggml_tallocr_alloc(&scratch, node);
            if (placed != GGML_STATUS_SUCCESS) { throw std::runtime_error("the GPU lane's decode working memory is too small"); }
        }
        for (size_t i = 0; i < count; ++i) {
            const auto & item = items[pos + i];
            char * to = host_of(inputs[i]);
            for (int32_t row : item.urows) {
                std::memcpy(to, decode_input_copy.data() + size_t(row) * size_t(latent), row_size);
                to += row_size;
            }
        }
        const double build_us = elapsed_us(batch_start);
        const auto compute_start = lane_clock::now();
        if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("the GPU lane's decode graph failed");
        }
        const double submit_us = elapsed_us(compute_start);
        out.pos = pos;
        out.end = end;
        out.sub_rows = sub_rows;
        out.ctx = ctx;
        out.outputs = std::move(outputs);
        out.compute_start = compute_start;
        out.build_us = build_us;
        out.submit_us = submit_us;
        out.active = true;
        guard.c = nullptr;
    }
    void complete_decode_subbatch(inflight_decode & in) {
        struct context_free { ggml_context *& c; ~context_free() { if (c) { ggml_free(c); c = nullptr; } } } owner{in.ctx};
        ggml_backend_synchronize(backend);
        const double compute_us = elapsed_us(in.compute_start);
        const auto out_start = lane_clock::now();
        const size_t row_size = size_t(latent) * sizeof(float);
        const size_t count = in.end - in.pos;
        for (size_t i = 0; i < count; ++i) {
            const auto & item = in.items[in.pos + i];
            const float * out_base = reinterpret_cast<const float *>(host_of(in.outputs[i]));
            for (size_t k = 0; k < item.routes.size(); ++k) {
                const auto & r = item.routes[k];
                const float * from = out_base + item.route_urow[k] * size_t(latent);
                float * to = decode_out.data() + size_t(r.out_route) * size_t(latent);
                if (r.weight == 1.0f) {
                    std::memcpy(to, from, row_size);
                } else {
                    const float w = r.weight;
                    for (int c = 0; c < latent; ++c) { to[c] = from[c] * w; }
                }
                decode_done[size_t(r.out_route)] = 1;
            }
        }
        const double out_us = elapsed_us(out_start);
        const double batch_us = in.build_us + compute_us + out_us;
        decode_build_us += in.build_us;
        decode_submit_us += in.submit_us;
        decode_compute_us += compute_us;
        decode_out_us += out_us;
        auto & known = formats[size_t(selected_format)];
        size_t new_shapes = 0;
        for (size_t i = 0; i < count; ++i) {
            new_shapes += known.warmed.emplace(decode_activation.kind, in.items[in.pos + i].urows.size()).second;
        }
        if (!new_shapes) {
            decode_samples.emplace_back(double(count), batch_us);
            if (decode_samples.size() > 64) { decode_samples.pop_front(); }
            ssd_prefill_fit s;
            for (const auto & sample : decode_samples) { s.add(sample.first, sample.second); }
            const double prior_call = 200.0;
            const double prior_expert = decode_prior_expert_us();
            double call = prior_call, expert = prior_expert;
            ssd_prefill_fit_line(s, prior_call, prior_expert, call, expert);
            std::lock_guard<std::mutex> lock(costs_mutex);
            decode_call_us = call;
            decode_expert_us = expert;
        }
        ++decode_batches;
        decode_experts += count;
        decode_total_routes += in.sub_rows;
        in.active = false;
    }
    void run_decode_items(std::vector<prepared_decode_job> & items, size_t start_pos) {
        size_t pos = start_pos;
        while (pos < items.size()) {
            inflight_decode sub;
            submit_decode_subbatch(items, pos, sub);
            sub.items = std::move(items);
            complete_decode_subbatch(sub);
            items = std::move(sub.items);
            pos = sub.end;
        }
    }
    void run_pass() {
        const auto start = lane_clock::now();
        size_t next = 0;
        const size_t row_limit = size_t(std::min(ntokens, pass_graph_rows));
        while (next < experts.size()) {
            lane_expert & head = experts[next];
            const auto wait_start = lane_clock::now();
            const bool ready = !head.stage || head.stage(head.stage_context, head.request, 0);
            stats.read_wait_us += elapsed_us(wait_start);
            if (!ready) {
                if (failure.empty()) { failure = "a read of the GPU lane failed"; }
                ++next;
                continue;
            }
            size_t count = 1, rows = head.rows.size();
            while (next + count < experts.size() && count < batch_experts) {
                const lane_expert & more = experts[next + count];
                if (rows + more.rows.size() > row_limit) { break; }
                if (more.stage && !more.stage(more.stage_context, more.request, 2)) { break; }
                rows += more.rows.size();
                ++count;
            }
            if (failure.empty()) {
                try {
                    run_batch(next, count);
                } catch (const std::exception & e) {
                    failure = e.what();
                }
            }
            // After a failure the reads still run to their end: the ring's credits go back, and the CPU's lane finishes.
            for (size_t i = 0; i < count; ++i) {
                const lane_expert & done = experts[next + i];
                if (done.stage) { done.stage(done.stage_context, done.request, 1); }
            }
            next += count;
        }
        double fixed = 0, route = 0;
        fit.line(fixed, route);
        if (stats.host_fit_experts > 0) {
            last_fixed_us = fixed; last_route_us = route;
            stats.host_fit_us = fixed * stats.host_fit_experts + route * stats.host_fit_routes;
            stats.host_fit_route_us = fixed * stats.host_fit_routes + route * stats.host_fit_routes_sq;
        }
        stats.total_worker_us = elapsed_us(start);
    }
    int launch(const void * rows, size_t stride, const int32_t * route_request, const float * weights, int nslots, int tokens,
            const ssd_vram_prefill_transient * transient, int transient_count, const ssd_vram_prefill_launch * options,
            char * error, size_t error_size) {
        try {
            drain();
            input = static_cast<const char *>(rows);
            input_stride = stride; ntokens = tokens; activation = options->activation;
            const bool oai_bf16 = activation.kind == SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
            if (oai_bf16 && (selected_format < 0 || !formats[size_t(selected_format)].oai_bf16 ||
                    options->post_norm || !(activation.swiglu_limit > 0.0f) || !std::isfinite(activation.swiglu_limit))) {
                throw std::runtime_error("the GPU lane cannot run this OAI SwiGLU BF16 chain");
            }
            if (options->post_norm) { post_norm.assign(options->post_norm, options->post_norm + latent); post_norm_eps = options->post_norm_eps; }
            else { post_norm.clear(); }
            failure.clear(); stats = {}; fit = {}; measured = {};
            copied_bytes_at_launch = copied_bytes;
            if (!pass_ready || tokens <= 0 || tokens > pass_tokens || work_bytes < work_needed(pass_graph_rows)) {
                throw std::runtime_error("the GPU lane was given a pass it did not reserve");
            }
            experts.clear();
            experts.reserve(size_t(transient_count));
            std::vector<int32_t> expert_of_request;
            for (int i = 0; i < transient_count; ++i) {
                const auto & t = transient[i];
                experts.push_back({ t.request_index, { t.role[0], t.role[1], t.role[2] }, t.stage, t.stage_context, {}, {}, {} });
                if (size_t(t.request_index) >= expert_of_request.size()) { expert_of_request.resize(size_t(t.request_index) + 1, -1); }
                expert_of_request[size_t(t.request_index)] = i;
            }
            for (int token = 0; token < tokens; ++token) {
                for (int slot = 0; slot < nslots; ++slot) {
                    const size_t route = size_t(token) * size_t(nslots) + size_t(slot);
                    const int32_t request = route_request[route];
                    if (request < 0 || size_t(request) >= expert_of_request.size() || expert_of_request[size_t(request)] < 0) { continue; }
                    auto & expert = experts[size_t(expert_of_request[size_t(request)])];
                    if (!expert.rows.empty() && expert.rows.back() == token) {
                        if (oai_bf16) { expert.extra_weights.emplace_back(expert.rows.size() - 1, weights[route]); }
                        else { expert.weights.back() += weights[route]; }
                        continue;
                    }
                    expert.rows.push_back(token);
                    expert.weights.push_back(weights[route]);
                }
            }
            if (std::any_of(experts.begin(), experts.end(), [&](const lane_expert & e) { return e.rows.size() > size_t(pass_graph_rows); })) {
                throw std::runtime_error("a GPU expert exceeds its announced graph row bound");
            }
            // reserve_pass materialized these buffers before any read; clear only the active prefix here.
            std::fill_n(accumulator.begin(), size_t(tokens) * size_t(latent), 0.0f);
            std::fill_n(touched.begin(), size_t(tokens), uint8_t(0));
            ensure_worker();
            {
                std::lock_guard<std::mutex> lock(work_mutex);
                prefill_pending = true;
            }
            work_cv.notify_one();
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    void publish_measurements() const noexcept {
        if (!events || !measured.graphs) { return; }
        try {
            const auto complete = [&](size_t samples, double us) -> std::string {
                return samples == measured.graphs ? std::to_string(us) : "null";
            };
            // Device time and host waits overlap; these fields are not a decomposition of worker wall time.
            (void) events->event("ssd.gpu.graph_lane",
                "{\"layer\":" + std::to_string(prepared_layer) +
                ",\"graphs\":" + std::to_string(measured.graphs) +
                ",\"timed_graphs\":" + std::to_string(measured.timed) +
                ",\"cold_graphs\":" + std::to_string(measured.cold) +
                ",\"experts\":" + std::to_string(stats.ssd_transient_experts) +
                ",\"routes\":" + std::to_string(stats.ssd_transient_routes) +
                ",\"output_inner_roles\":" + std::to_string(formats[size_t(selected_format)].output_inner_roles) +
                ",\"host_weight_copy_bytes\":" + std::to_string(copied_bytes - copied_bytes_at_launch) +
                ",\"gpu_weight_reorder_bytes\":" + std::to_string(measured.reordered_weight_bytes) +
                ",\"graph_workspace_bytes\":" + std::to_string(work_bytes) +
                ",\"graph_rows_bound\":" + std::to_string(pass_graph_rows) +
                ",\"host_output_reserved_bytes\":" + std::to_string(accumulator.capacity() * sizeof(float) + touched.capacity()) +
                ",\"host_submit_us\":" + std::to_string(measured.submit) +
                ",\"host_wait_us\":" + std::to_string(measured.wait) +
                ",\"ssd_ready_wait_us\":" + std::to_string(stats.read_wait_us) +
                ",\"host_fill_add_us\":" + std::to_string(stats.engine_overhead_us) +
                ",\"gpu_command_active_us\":" + complete(measured.timed, measured.active) +
                ",\"driver_schedule_sum_us\":" + complete(measured.schedule_timed, measured.schedule) +
                ",\"post_schedule_queue_sum_us\":" + complete(measured.queue_timed, measured.queue) +
                ",\"complete\":" + (failure.empty() ? "true" : "false") + "}");
        } catch (const std::exception &) {
            // Observations must not change inference or the credit return path.
        }
    }
    int finish(float * output, size_t stride, ssd_vram_prefill_stats * out, char * error, size_t error_size) {
        drain();
        const auto start = lane_clock::now();
        if (failure.empty()) {
            for (int token = 0; token < ntokens; ++token) {
                if (!touched[size_t(token)]) { continue; }
                float * to = output + size_t(token) * stride;
                const float * from = accumulator.data() + size_t(token) * size_t(latent);
                for (int c = 0; c < latent; ++c) { to[c] += from[c]; }
            }
        }
        stats.output_add_us += elapsed_us(start);
        if (out) { *out = stats; }
        publish_measurements();
        experts.clear();
        if (!failure.empty()) { report(error, error_size, failure.c_str()); return 1; }
        return 0;
    }
    int decode_prepare(const ssd_vram_request * requests, int count, int * slots, bool multi_row,
            char * error, size_t error_size) {
        std::fill(slots, slots + count, -1);
        decode_live = false;
        decode_work_ready = false;
        decode_layer_used = false;
        decode_multi_row = multi_row;
        decode_nrequests = count;
        decode_routes = multi_row ? 0 : count;
        decode_failure.clear();
        if (!count) { return 0; }
        try {
            select(requests[0].layer);
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    bool supports_decode_activation(const ssd_vram_activation & act) const {
        // Decode inserts canonical raw weights and does not round input rows and weighted routes to BF16.
        return selected_format >= 0 && !formats[size_t(selected_format)].output_inner_roles &&
            act.kind != SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
    }
    int decode_launch_one(const void * rows, size_t input_bytes, const ssd_vram_activation * act,
            char * error, size_t error_size) {
        if (!decode_host_enabled || !decode_nrequests) { decode_live = false; return 0; }
        try {
            drain();
            const size_t row_bytes_f32 = size_t(latent) * sizeof(float);
            if (!rows || input_bytes < row_bytes_f32 || !act) {
                throw std::runtime_error("invalid GPU lane decode launch input");
            }
            if (!supports_decode_activation(*act)) { decode_live = false; return 0; }
            decode_input_copy.resize(size_t(latent));
            std::memcpy(decode_input_copy.data(), rows, row_bytes_f32);
            decode_activation = *act;
            decode_routes = decode_nrequests;
            decode_out.resize(size_t(decode_routes) * size_t(latent));
            decode_done.assign(size_t(decode_routes), 0);
            decode_failure.clear();
            ensure_decode_work(decode_routes, size_t(decode_nrequests));
            decode_live = decode_work_ready;
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    int decode_launch_rows(const void * rows, size_t stride, const int32_t * route_request,
            const int32_t * route_row, const float * route_weight, int routes, const ssd_vram_activation * act,
            char * error, size_t error_size) {
        if (!decode_host_enabled || !decode_nrequests || routes <= 0) { decode_live = false; return 0; }
        try {
            drain();
            const size_t row_bytes_f32 = size_t(latent) * sizeof(float);
            if (!rows || stride < row_bytes_f32 || !route_request || !route_row || !route_weight || !act) {
                throw std::runtime_error("invalid GPU lane multi-row decode launch input");
            }
            if (!supports_decode_activation(*act)) { decode_live = false; return 0; }
            decode_req_routes.assign(size_t(decode_nrequests), {});
            int32_t max_row = -1;
            for (int k = 0; k < routes; ++k) {
                if (route_request[k] < 0 || route_request[k] >= decode_nrequests || route_row[k] < 0) {
                    throw std::runtime_error("GPU lane decode route index out of range");
                }
                if (k > 0 && route_row[k] < route_row[k - 1]) {
                    throw std::runtime_error("GPU lane decode routes out of row order");
                }
                max_row = std::max(max_row, route_row[k]);
                decode_req_routes[size_t(route_request[k])].push_back({ k, route_row[k], route_weight[k] });
            }
            decode_input_copy.resize(size_t(max_row + 1) * size_t(latent));
            const char * src = static_cast<const char *>(rows);
            for (int32_t r = 0; r <= max_row; ++r) {
                std::memcpy(decode_input_copy.data() + size_t(r) * size_t(latent), src + size_t(r) * stride, row_bytes_f32);
            }
            decode_activation = *act;
            decode_routes = routes;
            decode_out.resize(size_t(routes) * size_t(latent));
            decode_done.assign(size_t(routes), 0);
            decode_failure.clear();
            ensure_decode_work(routes, size_t(decode_nrequests));
            decode_live = decode_work_ready;
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    int decode_host_launch(const ssd_vram_host_job * jobs, int count, int * accepted, char * error, size_t error_size) {
        if (accepted) { *accepted = 0; }
        if (!decode_host_enabled || !decode_live || !usable || !decode_work_ready || count <= 0) { return 0; }
        if (!jobs) { report(error, error_size, "null GPU lane host jobs"); return 1; }
        for (int i = 0; i < count; ++i) {
            if (jobs[i].row < 0 || jobs[i].row >= decode_nrequests) {
                report(error, error_size, "GPU lane host job row out of range");
                return 1;
            }
        }
        try {
            ensure_worker();
            decode_layer_used = true;
            bool submit_now = false;
            {
                std::lock_guard<std::mutex> lock(work_mutex);
                if (!worker_busy && !prefill_pending && !decode_inflight.active && decode_queue.empty() && decode_failure.empty()) {
                    worker_busy = true;
                    submit_now = true;
                } else {
                    decode_queue.push_back({ std::vector<ssd_vram_host_job>(jobs, jobs + count) });
                }
            }
            if (submit_now) {
                // Encode and commit the command buffer on the calling thread before the CPU sink wakes its worker
                // threads, guaranteeing true hardware overlap on Apple Silicon where 17+ CPU/IO threads can otherwise
                // starve an idle helper thread until the CPU phase finishes.
                bool handed_off = false;
                struct busy_guard {
                    lane * self;
                    bool & handed;
                    ~busy_guard() {
                        if (!handed) {
                            std::lock_guard<std::mutex> lock(self->work_mutex);
                            self->worker_busy = false;
                            if (!self->prefill_pending && !self->decode_inflight.active && self->decode_queue.empty()) {
                                self->done_cv.notify_all();
                            }
                        }
                    }
                } guard{this, handed_off};
                auto items = prepare_decode_items(jobs, size_t(count));
                if (!items.empty()) {
                    inflight_decode local;
                    submit_decode_subbatch(items, 0, local);
                    local.items = std::move(items);
                    {
                        std::lock_guard<std::mutex> lock(work_mutex);
                        decode_inflight = std::move(local);
                        handed_off = true;
                    }
                    work_cv.notify_one();
                }
            } else {
                work_cv.notify_one();
            }
            if (accepted) { *accepted = 1; }
            return 0;
        } catch (const std::exception & e) {
            report(error, error_size, e.what());
            return 1;
        }
    }
    int decode_finish(float * contributions, size_t stride, char * error, size_t error_size) {
        if (!decode_live) { return 0; }
        const auto wait_start = lane_clock::now();
        drain();
        if (decode_layer_used) { decode_wait_us += elapsed_us(wait_start); }
        decode_live = false;
        decode_layer_used = false;
        if (!decode_failure.empty()) {
            report(error, error_size, decode_failure.c_str());
            decode_failure.clear();
            return 1;
        }
        const size_t row_bytes_f32 = size_t(latent) * sizeof(float);
        for (size_t r = 0; r < decode_done.size(); ++r) {
            if (!decode_done[r]) { continue; }
            std::memcpy(contributions + r * stride, decode_out.data() + r * size_t(latent), row_bytes_f32);
        }
        return 0;
    }
};

lane * self(void * context) { return static_cast<lane *>(context); }

// The device of each ordinal the provider handed out.
std::mutex devices_mutex;
std::vector<ggml_backend_dev_t> devices;

// A device the lane can serve: integrated, or one that says it takes host memory. -1 for any other.
int device_ordinal(ggml_backend_t backend) {
    const ggml_backend_dev_t device = ggml_backend_get_device(backend);
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(device, &props);
    if (props.type != GGML_BACKEND_DEVICE_TYPE_IGPU && !props.caps.buffer_from_host_ptr) { return -1; }
    std::lock_guard<std::mutex> lock(devices_mutex);
    const auto found = std::find(devices.begin(), devices.end(), device);
    if (found != devices.end()) { return int(found - devices.begin()); }
    devices.push_back(device);
    return int(devices.size()) - 1;
}

void * create_lane(const settings::snapshot *, const runtime_services * services, char * error, size_t error_size) noexcept {
    try {
        ggml_backend_dev_t device;
        {
            std::lock_guard<std::mutex> lock(devices_mutex);
            if (!services || services->gpu_device < 0 || size_t(services->gpu_device) >= devices.size()) {
                throw std::runtime_error("the GPU lane has no such device");
            }
            device = devices[size_t(services->gpu_device)];
        }
        auto created = std::make_unique<lane>();
        created->device = device;
        created->host = services->host;
        created->events = services->events;
        // Its own backend: the lane's worker runs while the context's graph waits for the sink.
        created->backend = ggml_backend_dev_init(device, nullptr);
        if (!created->backend) { throw std::runtime_error("the GPU lane cannot open its device"); }
        created->tensor_alignment = ggml_backend_get_alignment(created->backend);
        const auto reg = ggml_backend_dev_backend_reg(device);
        if (reg) {
            created->import_no_res = reinterpret_cast<lane::import_fn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_buffer_from_host_ptr"));
            // Keep decode on the CPU when host imports consume the backend's device residency budget.
            created->decode_host_enabled = created->import_no_res != nullptr;
            if (created->events) {
                created->graph_times = reinterpret_cast<graph_times_fn>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_graph_times"));
            }
            created->transformed_weight_alignment = reinterpret_cast<transformed_weight_alignment_fn>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_transformed_weight_alignment"));
        }
        return created.release();
    } catch (const std::exception & e) {
        report(error, error_size, e.what());
        return nullptr;
    }
}

// ---- The tier's tables: no residency across layers; decode host jobs run in place where supported.
void * tier_create(uint64_t, char * error, size_t error_size) { report(error, error_size, "the GPU lane starts from settings"); return nullptr; }
void tier_destroy(void * context) { delete self(context); }
int tier_begin(void *, uint64_t, uint64_t, int, char *, size_t) { return 0; }
int tier_declare(void * context, const ssd_expert_layout * layout, char * error, size_t error_size) {
    try { self(context)->declare(ssd::store::checked_layout(layout)); return 0; }
    catch (const std::exception & e) { report(error, error_size, e.what()); return 1; }
}
int tier_admit(void *, const ssd_vram_request *, const void *, const void *, const void *, int, char *, size_t) { return 0; }
int tier_finish(void * context, float * contributions, size_t stride, char * error, size_t error_size) {
    return self(context)->decode_finish(contributions, stride, error, error_size);
}
int tier_cancel(void * context, char *, size_t) {
    auto & l = *self(context);
    l.drain();
    l.experts.clear();
    l.decode_live = false;
    l.decode_failure.clear();
    return 0;
}
const ssd_vram_tier_api tier_table = { 3, sizeof(ssd_vram_tier_api), tier_create, tier_destroy, tier_declare, tier_begin, tier_admit, tier_finish, tier_cancel };

int format_prepare(void * context, const ssd_vram_request * requests, int count, int * slots, char * error, size_t error_size) {
    return self(context)->decode_prepare(requests, count, slots, false, error, error_size);
}
int format_launch(void * context, const void * input, size_t input_bytes, const ssd_vram_activation * activation,
        char * error, size_t error_size) {
    return self(context)->decode_launch_one(input, input_bytes, activation, error, error_size);
}
int format_prepare_rows(void * context, const ssd_vram_request * requests, int count, int, int * slots,
        char * error, size_t error_size) {
    return self(context)->decode_prepare(requests, count, slots, true, error, error_size);
}
int format_launch_rows(void * context, const void * input, size_t input_stride, const int32_t * route_request,
        const int32_t * route_row, const float * route_weight, int routes, const ssd_vram_activation * activation,
        char * error, size_t error_size) {
    return self(context)->decode_launch_rows(input, input_stride, route_request, route_row, route_weight, routes,
        activation, error, error_size);
}
const ssd_vram_format_api format_table = { 5, sizeof(ssd_vram_format_api), format_prepare, format_launch,
    format_prepare_rows, format_launch_rows };

int prefill_prepare(void * context, const ssd_vram_request * requests, int count, int * slots, char * error, size_t error_size) {
    std::fill(slots, slots + count, -1);
    if (!count) { return 0; }
    try { self(context)->select(requests[0].layer); return 0; }
    catch (const std::exception & e) { report(error, error_size, e.what()); return 1; }
}
// The prepared layer's format runs here and its experts fit the pass's working memory; else the layer stays on the CPU.
int prefill_transient_available(void * context) {
    const auto & l = *self(context);
    return l.usable && l.pass_ready && l.work_bytes >= l.work_needed(l.pass_graph_rows);
}
int prefill_launch(void * context, const void * input, size_t stride, const int32_t * route_request, const float * weights, int nslots, int ntokens,
        const ssd_vram_prefill_transient * transient, int count, const ssd_vram_prefill_launch * options, char * error, size_t error_size) {
    return self(context)->launch(input, stride, route_request, weights, nslots, ntokens, transient, count, options, error, error_size);
}
int prefill_finish(void * context, float * output, size_t stride, ssd_vram_prefill_stats * stats, char * error, size_t error_size) {
    return self(context)->finish(output, stride, stats, error, error_size);
}
int prefill_cold_active(void *) { return 0; }
int prefill_admit_cold(void *, const ssd_vram_request *, const void *, const void *, const void *, int * admitted, char * error, size_t error_size) {
    if (admitted) { *admitted = 0; }
    report(error, error_size, "retired");
    return 1;
}
void prefill_lane_info(void * context, ssd_vram_prefill_lane * out) {
    const auto & l = *self(context);
    *out = {};
    out->engine = l.usable ? SSD_VRAM_PREFILL_ENGINE_BATCHED : SSD_VRAM_PREFILL_ENGINE_NONE;
    out->in_place = 1;
    out->post_norm = 1;
    if (l.selected_format >= 0 && l.formats[size_t(l.selected_format)].oai_bf16) {
        out->activation_caps = 1u << SSD_VRAM_ACTIVATION_SWIGLU_OAI_BF16;
    }
}
// No slot table: nothing to seed.
int prefill_seed_routes(void *, const int32_t *, int, char *, size_t) { return 0; }
int prefill_seed_host(void *, int32_t, const void *, const void *, const void *, char *, size_t) { return 0; }
int prefill_seed_wait(void *, int32_t, char *, size_t) { return 0; }
const ssd_vram_prefill_api prefill_table = { SSD_VRAM_PREFILL_API_VERSION, sizeof(ssd_vram_prefill_api), prefill_prepare, prefill_transient_available, prefill_launch,
    prefill_finish, tier_cancel, prefill_cold_active, prefill_admit_cold, prefill_lane_info,
    prefill_seed_routes, prefill_seed_host, prefill_seed_wait };

int elastic_phase_complete(void * context, int decode, char *, size_t) {
    if (decode) { self(context)->drain(); self(context)->release_pass(); }
    return 0;
}
int elastic_reserve_accumulate(void * context, int tokens, int max_graph_rows, char *, size_t) {
    self(context)->reserve_pass(tokens, max_graph_rows);
    return 0;
}
// The formats are the declared layout's: nothing to take at load.
int elastic_reserve(void *, char *, size_t) { return 0; }
// The graph lane keeps no expert of its own: nothing to preload.
int elastic_preload_slots(void *, int * slots, char *, size_t) { *slots = 0; return 0; }
int elastic_preload(void *, const ssd_vram_request *, const void *, const void *, const void *, int * copied, char *, size_t) {
    *copied = 0;
    return 0;
}
// The lane's working memory is optional (a pass it cannot have runs on the CPU, reserve_pass): nothing a pass cannot
// run without, so nothing to hold with the prompt's graph.
int elastic_reserve_pass(void *, int, ssd_vram_grouped_pass_memory * outstanding, char *, size_t) {
    if (outstanding) { *outstanding = {}; }
    return 0;
}
const ssd_vram_elastic_api elastic_table = { SSD_VRAM_ELASTIC_API_VERSION, sizeof(ssd_vram_elastic_api), elastic_phase_complete, elastic_reserve_accumulate,
    elastic_reserve, elastic_preload_slots, elastic_preload, elastic_reserve_pass };

int host_available(void * context) {
    const auto & l = *self(context);
    return l.decode_host_enabled && l.decode_live && l.usable && l.decode_work_ready ? 1 : 0;
}
int host_launch(void * context, const ssd_vram_host_job * jobs, int count, int * accepted, char * error, size_t error_size) {
    return self(context)->decode_host_launch(jobs, count, accepted, error, error_size);
}
void host_costs(void * context, double * resident_us, double * host_us) {
    *resident_us = 0.0;
    auto & l = *self(context);
    if (!l.decode_host_enabled) { *host_us = 0.0; return; }
    std::lock_guard<std::mutex> lock(l.costs_mutex);
    *host_us = l.decode_expert_us > 0.0 ? l.decode_expert_us : l.decode_prior_expert_us();
}
// Host memory the lane reads in place (the read ring, a RAM cache slot) for as long as it is registered: the backend's
// import for such memory where it has one (ggml_backend_ssd_dev_buffer_from_host_ptr: Metal maps it without a residency
// set), else buffer_from_host_ptr.
int host_register(void * context, const void * pointer, size_t bytes, char * error, size_t error_size) {
    auto & l = *self(context);
    void * memory = const_cast<void *>(pointer);
    ggml_backend_buffer_t buffer = l.import_no_res ? l.import_no_res(l.device, memory, bytes, bytes)
                                                   : ggml_backend_dev_buffer_from_host_ptr(l.device, memory, bytes, bytes);
    if (!buffer) { report(error, error_size, "the device cannot read this memory in place"); return 1; }
    const char * base = static_cast<const char *>(pointer);
    std::lock_guard<std::mutex> lock(l.imports_mutex);
    auto at = std::upper_bound(l.imports.begin(), l.imports.end(), base,
        [](const char * p, const imported_range & r) { return p < r.base; });
    l.imports.insert(at, { base, bytes, buffer });
    return 0;
}
int host_unregister(void * context, const void * pointer, char *, size_t) {
    auto & l = *self(context);
    l.drain();
    const char * base = static_cast<const char *>(pointer);
    std::lock_guard<std::mutex> lock(l.imports_mutex);
    auto at = std::lower_bound(l.imports.begin(), l.imports.end(), base,
        [](const imported_range & r, const char * p) { return r.base < p; });
    if (at != l.imports.end() && at->base == base) {
        ggml_backend_buffer_free(at->buffer);
        l.imports.erase(at);
    }
    return 0;
}
void host_costs2(void * context, ssd_vram_host_costs * costs) {
    *costs = {};
    costs->in_place = 1;
    costs->in_place_only = 1;
    auto & l = *self(context);
    if (l.decode_host_enabled) {
        std::lock_guard<std::mutex> lock(l.costs_mutex);
        costs->host_call_us = l.decode_call_us > 0.0 ? l.decode_call_us : 200.0;
        costs->host_expert_us = l.decode_expert_us > 0.0 ? l.decode_expert_us : l.decode_prior_expert_us();
        return;
    }
    // A one-expert graph: what the fit found, or until then no gain from the GPU over a CPU's expert.
    costs->host_expert_us = l.last_fixed_us + l.last_route_us > 0 ? l.last_fixed_us + l.last_route_us : 1e6;
}
const ssd_vram_host_api host_table = { 3, sizeof(ssd_vram_host_api), host_available, host_launch, host_costs, host_register, host_unregister, host_costs2 };

const settings_api settings_table = { 2, sizeof(settings_api), sizeof(runtime_services), create_lane };

// Whether the device's memory is the host's DRAM, which the host ledger then prices its buffers out of
// (shared-memory.h). The lane is no GPU tier either way: it holds no expert across layers.
bool device_is_unified(int ordinal) {
    ggml_backend_dev_t device;
    {
        std::lock_guard<std::mutex> lock(devices_mutex);
        if (ordinal < 0 || size_t(ordinal) >= devices.size()) { return false; }
        device = devices[size_t(ordinal)];
    }
    return shares_host_memory(device);
}
bool attach_services(ggml_backend_t, const runtime_services *, char *, size_t) noexcept { return true; }
void * no_stream(ggml_backend_t) { return nullptr; }

} // namespace

const provider_v1 * graph_lane_provider() {
    static const provider_v1 provider = {
        2, sizeof(provider_v1),
        &tier_table, nullptr, &format_table, &prefill_table, &elastic_table, nullptr,
        &host_table, nullptr, &settings_table, nullptr, nullptr,
        device_is_unified, device_ordinal, attach_services, no_stream,
    };
    return &provider;
}

}} // namespace ssd::gpu
