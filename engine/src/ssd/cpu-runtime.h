#pragma once

#include "ggml-cpu/ssd/cpu-sink.h"
#include "cpu-prefill.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/gpu/shared-memory.h"
#include "ggml-ssd/platform/memory.h"
#include "ggml-ssd/settings/settings.h"
#include "ggml-ssd/telemetry/telemetry.h"
#include "ggml-ssd/store/expert-layout.h"
#include "../../ggml/src/ggml-impl.h"

#include <cerrno>
#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>


// Only metadata is retained here. Expert tensors are deliberately absent from
// the custom op's graph sources, so the scheduler cannot copy their payloads.
struct llama_ssd_cpu_sink_runtime;

struct llama_ssd_cpu_sink_node {
    ggml_backend_reg_t cpu_reg;
    llama_ssd_cpu_sink_runtime * runtime;
    float situ_beta;
    float situ_linear_beta;
    // SITU nodes keep the K3 entries (run, grouped prefill).
    // Other activations are decode-only through ssd_cpu_sink_run_activation; a decode step of several rows runs any
    // activation through ssd_cpu_sink_run_rows.
    ssd_cpu_sink_activation activation = {};
    int layer; // a routed layer of the runtime's expert layout
    int slots = 0; // routes a token
    int hint_slots = 0; // predicted next-layer routes a token (0: no hint)
    bool post_exp_norm = false;
    float post_exp_norm_eps = 0.0f;
    bool up_bias = false;
    bool gate_bias = false;
    bool down_bias = false;
    bool up_scale = false;
    bool gate_scale = false;
    bool down_scale = false;
    bool merged_gate_up_scale = false;
    bool prefill = false;
};

// What a prompt graph's sink nodes on one executor ask of its CPU workspace: the most routes a token takes, and
// whether a layer keeps SWIGLU's u row or the post-expert norm's output.
struct llama_ssd_prefill_pass {
    bool layers = false;
    int slots = 0;
    bool swiglu = false;
    bool post_exp_norm = false;
};

// What a graph's sink nodes on an EP rank ask of its EP scratch buffers (both prefill and decode).
struct llama_ssd_ep_pass {
    bool active = false;
    int slots = 0;
    int hint_slots = 0;
    bool ungated_post_exp_norm = false;
    bool up_bias = false;
    bool gate_bias = false;
    bool down_bias = false;
    int scale_cols = 0;
};

// OS VM-backed scratch buffer mirroring prefill_vm_buffer in ggml-cpu/ssd/cpu-prefill.cpp:
// releasing returns pages directly to the OS so host admission reflects drops immediately.
template<class T>
struct llama_ssd_vm_buffer {
    T * ptr = nullptr;
    size_t count = 0;
    size_t mapped_bytes = 0;

    llama_ssd_vm_buffer() = default;
    ~llama_ssd_vm_buffer() { (void) release(); }
    llama_ssd_vm_buffer(const llama_ssd_vm_buffer &) = delete;
    llama_ssd_vm_buffer & operator=(const llama_ssd_vm_buffer &) = delete;

    T * data() noexcept { return ptr; }
    const T * data() const noexcept { return ptr; }
    T & operator[](size_t i) noexcept { return ptr[i]; }
    const T & operator[](size_t i) const noexcept { return ptr[i]; }
    size_t capacity() const noexcept { return count; }

    bool release() noexcept {
        if (!ptr) { return false; }
        ssd::platform::arena_release(ptr, mapped_bytes);
        ptr = nullptr;
        count = 0;
        mapped_bytes = 0;
        return true;
    }

    static size_t aligned_bytes(size_t elements) {
        if (!elements) { return 0; }
        if (elements > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        const size_t raw = elements * sizeof(T);
        const size_t page = ssd::platform::page_size();
        if (raw > std::numeric_limits<size_t>::max() - (page - 1)) {
            throw std::bad_alloc();
        }
        return (raw + page - 1) & ~(page - 1);
    }

    void allocate(size_t elements) {
        (void) release();
        if (!elements) { return; }
        const size_t bytes = aligned_bytes(elements);
        std::string why;
        void * mem = ssd::platform::arena_reserve(bytes, nullptr, 0, &why);
        if (!mem) { throw std::runtime_error(why.empty() ? "EP workspace reserve failed" : why); }
        if (!ssd::platform::arena_commit(mem, bytes)) {
            ssd::platform::arena_release(mem, bytes);
            throw std::bad_alloc();
        }
        ssd::platform::arena_populate(mem, bytes);
        ptr = static_cast<T *>(mem);
        count = elements;
        mapped_bytes = bytes;
    }
};

// A routed layer's RAM cache slots as its GPU maps them (ssd_cpu_sink_map_slots): decode's graph computes the layer's
// experts in them with GGML_OP_MUL_MAT_ID, the slot an expert is in standing for the expert.
struct llama_ssd_slot_map {
    ssd_cpu_sink_slots slots = {};
    ggml_backend_buffer_t buffer = nullptr; // null: the layer's experts stay on the CPU path
    const ssd_expert_format * format = nullptr;

    bool holds(const ssd_cpu_sink_slots & now) const {
        return slots.base == now.base && slots.count == now.count && slots.generation == now.generation;
    }
    // Whether a ubatch of `routes` routes (`ntokens` rows) to the layer's `experts` should run in mapped slots.
    bool takes(int64_t routes, int64_t experts, int ntokens = 1) const {
        const bool preferred = ntokens > 1 ? slots.prefer_mapped_multi : slots.prefer_mapped;
        return buffer && preferred && std::min(routes, experts) <= slots.count;
    }
    // One role's matrices, a slot each.
    ggml_tensor * tensor(ggml_context * ctx, int role) const {
        const ssd_expert_role & f = format->role[role];
        ggml_tensor * t = ggml_new_tensor_3d(ctx, ggml_type(f.type), f.columns, f.rows, slots.count);
        t->nb[2] = slots.stride;
        t->nb[3] = slots.stride * uint64_t(slots.count);
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
        GGML_ASSERT(ggml_backend_tensor_alloc(buffer, t, base + slots.role[role]) == GGML_STATUS_SUCCESS);
        return t;
    }
};

struct llama_ssd_cpu_sink_runtime {
    const ssd::settings::snapshot & settings;
    const ssd::runtime_services & services;
    ggml_backend_dev_t gpu_dev = nullptr;
    // The routed experts, described once from the model's expert tensors and the source index; the sink and its GPU
    // tier borrow it for the runtime's lifetime.
    const ssd::store::expert_layout layout;
    std::mutex mutex;
    ssd_cpu_sink * sink = nullptr;
    std::vector<llama_ssd_cpu_sink_runtime *> ep_peers;
    const int ep_rank, ep_size;
    const int ep_full_experts;
    const int ep_decode_participants;
    llama_ssd_vm_buffer<int32_t> ep_ids, ep_hint;
    llama_ssd_vm_buffer<float> ep_partial, ep_post_norm, ep_up_bias, ep_gate_bias, ep_down_bias, ep_scales;
    uint64_t ep_workspace = 0;
    double ep_node_total_us = 0.0;
    std::mutex ep_mutex;
    std::condition_variable ep_condition;
    bool ep_ready = false;
    int64_t ep_start = 0, ep_end = 0;

    static int64_t routed_expert_count(const std::vector<ssd::store::expert_layout::routed_layer> & routed) {
        if (routed.empty()) { return 0; }
        const auto & first = routed.front();
        const ggml_tensor * t = first.gate_up ? first.gate_up : first.role[SSD_EXPERT_UP];
        return t ? t->ne[2] : 0;
    }

    int64_t full_experts() const noexcept {
        return ep_size > 1 ? int64_t(ep_full_experts) : layout.abi()->experts;
    }

    uint64_t ep_workspace_bytes() const noexcept {
        return ep_workspace;
    }

    const int32_t * routes(const ggml_tensor * tensor, llama_ssd_vm_buffer<int32_t> & local) const {
        const auto * src = static_cast<const int32_t *>(tensor->data);
        if (ep_size == 1) { return src; }
        const size_t count = size_t(ggml_nelements(tensor));
        GGML_ASSERT(local.capacity() >= count);
        std::transform(src, src + count, local.data(), [this](int32_t id) {
            return id >= 0 && id % ep_size == ep_rank ? id / ep_size : -1;
        });
        return local.data();
    }

    const float * gather_ep_rows(const float * src, int64_t row_width, llama_ssd_vm_buffer<float> & dst) const {
        if (ep_size == 1 || !src) { return src; }
        const int64_t local_experts = layout.abi()->experts;
        const size_t needed = size_t(local_experts) * size_t(row_width);
        GGML_ASSERT(dst.capacity() >= needed);
        for (int64_t e = 0; e < local_experts; ++e) {
            const int64_t global_e = e * ep_size + ep_rank;
            std::memcpy(dst.data() + size_t(e) * size_t(row_width),
                src + size_t(global_e) * size_t(row_width), size_t(row_width) * sizeof(float));
        }
        return dst.data();
    }
    llama_ssd_cpu_prefill_runtime prefill;
    decltype(&ssd_cpu_sink_run) run = nullptr;
    decltype(&ssd_cpu_sink_run_activation) run_activation = nullptr;
    decltype(&ssd_cpu_sink_destroy) destroy = nullptr;
    decltype(&ssd_cpu_sink_cache_configure) cache_configure = nullptr;
    decltype(&ssd_cpu_sink_cache_begin) cache_begin = nullptr;
    decltype(&ssd_cpu_sink_request_begin) request_begin = nullptr;
    decltype(&ssd_cpu_sink_vram_phase_complete) vram_phase_complete = nullptr;
    decltype(&ssd_cpu_sink_cache_get_stats) cache_get_stats = nullptr;
    decltype(&ssd::cpu::cache_make_room_configured) cache_make_room = nullptr; // optional
    decltype(&ssd::cpu::cache_prefill_room_configured) cache_prefill_room = nullptr; // optional
    ggml_backend_reg_t cpu_reg = nullptr;
    const ssd::cpu::api_v2 * cpu_api = nullptr;
    uint64_t calls = 0;
    uint64_t read_requests = 0;
    uint64_t read_bytes = 0;
    uint64_t read_errors = 0;
    uint64_t fallback_count = 0;
    double total_us = 0.0;
    const uint64_t epoch;
    uint64_t cache_budget = 0;
    uint64_t vram_budget = 0;
    int cache_max_per_layer = 8;
    std::vector<int32_t> layer_priority;
    std::vector<int32_t> homed_layers;
    decltype(&ssd_cpu_sink_prefetch_hint) prefetch_hint = nullptr; // optional
    decltype(&ssd_cpu_sink_run_rows) run_rows = nullptr;
    decltype(&ssd_cpu_sink_prefill_hint) prefill_hint = nullptr;
    bool sequence_known = false;
    llama_seq_id sequence = 0;
    bool cache_decode_active = false;
    // A prefill phase is open from a prefill begin() until phase_complete(true) or a decode begin(); while its
    // reclaimer is still armed, repeated non-decode reserve calls skip the transition. After phase_complete(false)
    // disarms the reclaimer (for example after chunk 1 of a multi-chunk prompt), a subsequent non-decode begin()
    // re-arms it via request_begin() without reopening a new prompt or releasing seeds.
    bool prefill_open = false;
    bool prefill_reclaim_armed = false;
    bool cache_keep_across_requests = false;
    // The file pages the weight rows of the last prefill graph reserved gather (prefill_room): the load step leaves
    // them uncommitted for the first prefill.
    uint64_t prefill_pages = 0;
    // The CPU workspace the last prompt graph reserved (reserve_workspace).
    uint64_t prefill_workspace = 0;
    // The layers' GPU when it computes decode's experts in the RAM cache, and what it maps of it, in the layout's order.
    // slot_generation counts the mappings made and dropped, as a graph built before holds tensors in them; slots_used:
    // the graph of this step is of them (map_slots, until leave_slots). When that step began (ggml_time_us, 0 after
    // another graph), how long the last mapping took and how long decode has run since.
    // Leaf mutex guarding slot_maps, slot_generation, slot_drop_count, slots_used, slots_at, slots_map_us,
    // slots_decode_us, and mapping; never acquired before mutex or sink->run_mutex (drop_maps runs from the host
    // reclaimer callback under sink->run_mutex).
    mutable std::mutex maps_mutex;
    ggml_backend_dev_t slot_device = nullptr;
    std::vector<llama_ssd_slot_map> slot_maps;
    uint64_t slot_generation = 0;
    uint64_t slot_drop_count = 0;
    bool slots_used = false;
    int64_t slots_at = 0, slots_map_us = 0, slots_decode_us = 0;
    // The mappings being made (map_slots, until finish_mapping).
    struct {
        struct fresh { size_t layer, bytes; ggml_backend_buffer_t buffer; };
        std::vector<fresh> slots;
        std::array<std::thread, 2> threads;
        std::atomic<size_t> next{0};
        int64_t start = 0;
        std::atomic<int64_t> end{0};
        std::atomic<int> active{0};
    } mapping;
    // Inter-layer wall-gap tracker (guarded by mutex) for calibrating mapped-GPU outside-sink cost.
    struct {
        int prev_index = -1;
        int32_t prev_layer = -1;
        bool prev_mapped = false;
        int prev_ntokens = 0;
        int64_t prev_exit_us = 0;
        bool prev_clean = false;
        bool cold_token = false; // true on a reply's first decode token (cold pipelines + background wiring)
        void reset() noexcept { prev_index = -1; }
    } slot_gap;

    // routed: the model's routed layers in model order, each with its up, gate and down expert tensors.
    llama_ssd_cpu_sink_runtime(uint64_t context_epoch,
            const std::vector<ssd::store::expert_layout::routed_layer> & routed,
            const ssd::settings::snapshot & configured, const ssd::runtime_services & runtime_services,
            const ssd::store::source_view & source, bool probe_mode = false,
            ggml_backend_dev_t device = nullptr, int rank = 0, int shards = 1)
        : settings(configured), services(runtime_services), gpu_dev(device),
          layout(ssd::store::expert_layout::build(routed, source, rank, shards)),
          ep_rank(rank), ep_size(shards), ep_full_experts(int(routed_expert_count(routed))),
          ep_decode_participants(configured.integer("cpu.decode_participants") ? int(*configured.integer("cpu.decode_participants")) : 0),
          epoch(context_epoch) {
        // Supported v0.1 profile: resource-sized RAM cache, model-order priority,
        // fixed eight-expert read ring.
        cache_budget = std::numeric_limits<uint64_t>::max();
        cache_keep_across_requests = true;
        vram_budget = probe_mode ? 0 : settings.vram_budget()->tier_bytes(services.gpu != nullptr);
        const ssd_expert_layout & experts = *layout.abi();
        cache_max_per_layer = int(std::min<int64_t>(experts.experts, 896));
        for (int i = 0; i < experts.n_layers; ++i) { layer_priority.push_back(experts.layers[i].id); }
        // A GPU that keeps experts in no tier of its own (vram.budget 0 leaves them to the CPU) but maps host memory
        // computes decode's in the RAM cache.
        if (ep_size == 1 && device && vram_budget && services.gpu && !services.gpu->residency && ssd::gpu::shares_host_memory(device)) {
            ggml_backend_dev_props props = {};
            ggml_backend_dev_get_props(device, &props);
            if (props.caps.buffer_from_host_ptr) { slot_device = device; }
        }
        if (slot_device) {
            slot_maps.resize(size_t(experts.n_layers));
            for (int i = 0; i < experts.n_layers; ++i) {
                slot_maps[size_t(i)].format = &experts.formats[experts.layers[i].format];
                slot_maps[size_t(i)].slots.prefer_mapped = true;
                slot_maps[size_t(i)].slots.prefer_mapped_multi = true;
            }
        }
    }

    ~llama_ssd_cpu_sink_runtime() {
        release_ep_workspace_locked();
        prefill.reset();
        if (sink) {
            GGML_LOG_INFO(
                "[ssd_cpu_sink_total] calls=%" PRIu64 " read_requests=%" PRIu64
                " read_bytes=%" PRIu64 " total_us=%.0f read_errors=%" PRIu64
                " fallback_count=%" PRIu64 "\n",
                calls, read_requests, read_bytes, total_us, read_errors, fallback_count);
            print_cache_stats("before_destroy", cache_decode_active, 0);
            destroy(sink);
        }
        drop_maps();
    }

    void bind_provider(ggml_backend_reg_t registry) {
        if (!registry) { throw std::runtime_error("CPU sink requires a loaded CPU backend"); }
        if (cpu_api) {
            if (registry != cpu_reg) { throw std::runtime_error("CPU sink backend changed while borrowed"); }
            return;
        }
        const auto get = reinterpret_cast<ssd::cpu::get_api_v2>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_ssd_api_v2"));
        const auto * api = get ? get() : nullptr;
        if (!ssd::cpu::valid(api)) {
            throw std::runtime_error("CPU sink executor ABI mismatch; rebuild the CPU backend and model together");
        }
        cpu_api = api;
        cpu_reg = registry;
        cache_make_room = api->cache_make_room;
        cache_prefill_room = api->cache_prefill_room;
    }

    void bind_provider_before_create() {
        if (cpu_api) { return; }
        const auto registry = ggml_backend_reg_by_name("CPU");
        if (!registry) {
            throw std::runtime_error("CPU sink requires a loaded CPU backend for host memory admission");
        }
        bind_provider(registry);
    }

    void initialize(ggml_backend_reg_t registry) {
        if (sink) {
            GGML_ASSERT(registry == cpu_reg);
            return;
        }
        bind_provider(registry);
        const auto create = cpu_api->create;
        run = cpu_api->run;
        run_activation = cpu_api->run_activation;
        destroy = cpu_api->destroy;
        cache_configure = cpu_api->cache_configure;
        cache_begin = cpu_api->cache_begin;
        request_begin = cpu_api->request_begin;
        vram_phase_complete = cpu_api->vram_phase_complete;
        cache_get_stats = cpu_api->cache_get_stats;
        prefetch_hint = cpu_api->prefetch_hint;
        run_rows = cpu_api->run_rows;
        prefill_hint = cpu_api->prefill_hint;
        constexpr int ring_experts = 8;
        char error[512] = {};
        sink = create(&settings, &services, layout.abi(), error, sizeof(error));
        if (!sink) {
            throw std::runtime_error(std::string("CPU sink initialization failed: ") + error + "; no fallback");
        }
        if (slot_device) {
            cpu_api->serve_slots(sink, [](void * self) { static_cast<llama_ssd_cpu_sink_runtime *>(self)->drop_maps(); }, this);
        }
        if (!cache_configure(sink, cache_budget, layer_priority.data(),
                static_cast<int>(layer_priority.size()), cache_max_per_layer, error, sizeof(error))) {
            throw std::runtime_error(std::string("CPU sink cache configuration failed: ") + error + "; no fallback");
        }
        if (!homed_layers.empty()) {
            if (!cache_configure(sink, 0, homed_layers.data(),
                    static_cast<int>(homed_layers.size()), std::numeric_limits<int>::min(), error, sizeof(error))) {
                throw std::runtime_error(std::string("CPU sink homed-layer configuration failed: ") + error + "; no fallback");
            }
        }
        GGML_LOG_INFO(
            "[ssd_cpu_sink] enabled ring_experts=%d n_tokens=1 expert_h2d_bytes=0"
            " cache_budget=%" PRIu64 " cache_max_experts_per_layer=%d epoch=%" PRIu64
            " cache_admission=direct_read fixed_scope=ring_only\n",
            ring_experts, cache_budget, cache_max_per_layer, epoch);
    }

    // Requires maps_mutex. Drops every mapping whose slots are not now[i] any more (null: every one).
    void drop_maps_locked(const ssd_cpu_sink_slots * now = nullptr) {
        finish_mapping_locked();
        if (!now) { ++slot_drop_count; }
        for (size_t i = 0; i < slot_maps.size(); ++i) {
            auto & map = slot_maps[i];
            if (now && map.holds(now[i])) { continue; }
            if (map.buffer) { ggml_backend_buffer_free(map.buffer); ++slot_generation; }
            map.buffer = nullptr;
            map.slots = {};
        }
    }
    void drop_maps(const ssd_cpu_sink_slots * now = nullptr) {
        std::lock_guard<std::mutex> lock(maps_mutex);
        drop_maps_locked(now);
    }
    // For the decode graph about to be built (its token begun in the RAM cache, the GPU idle): the GPU maps each layer's
    // slots, where they changed since the last one. A layer the GPU has no room to map stays on the CPU path until it has.
    // Whether a mapping changed.
    bool map_slots() {
        std::lock_guard<std::mutex> lock(mutex);
        slot_gap.reset();
        if (!slot_device || !sink) { return false; }
        uint64_t before = 0;
        uint64_t drops = 0;
        int64_t start = 0;
        bool first = false, grow = false, had_any_buffer = false;
        size_t n_layers = 0;
        {
            std::lock_guard<std::mutex> mlock(maps_mutex);
            slots_used = true;
            before = slot_generation;
            finish_mapping_locked();
            start = ggml_time_us();
            for (const auto & map : slot_maps) {
                if (map.buffer) { had_any_buffer = true; break; }
            }
            // A cache that takes more slots has most layers mapped again: it does once decode has run ten times as long as the
            // last mapping took, and not before a reply's first token.
            if (slots_at) { slots_decode_us += start - slots_at; }
            first = !slots_at;
            grow = !first && had_any_buffer && slots_decode_us >= 10 * slots_map_us;
            drops = slot_drop_count;
            n_layers = slot_maps.size();
        }
        slot_gap.cold_token = first;
        std::vector<ssd_cpu_sink_slots> now(n_layers);
        cpu_api->map_slots(sink, now.data(), int(now.size()), grow);
        std::lock_guard<std::mutex> mlock(maps_mutex);
        // If a concurrent reclaimer or cache release dropped mappings while unlocked, `now` may refer to a gone arena.
        if (slot_drop_count != drops) {
            slots_at = ggml_time_us();
            return slot_generation != before;
        }
        drop_maps_locked(now.data());
        // The GPU keeps its working set resident beside the other processes' (Metal's recommendedMaxWorkingSetSize is for
        // all of them), and past it every command buffer waits for pages: on a Mac with a limit of 78 GiB decode ran at
        // full speed with 2.5 GiB of it free and at a third with 0.6. So a sixteenth stays free.
        const size_t most = ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(slot_device));
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(slot_device, &free, &total);
        const size_t gpu_reserve = services.gpu_reserve_bytes > std::numeric_limits<size_t>::max()
            ? std::numeric_limits<size_t>::max() : size_t(services.gpu_reserve_bytes);
        const size_t base_keep = total / 16;
        const size_t keep = base_keep <= std::numeric_limits<size_t>::max() - gpu_reserve
            ? base_keep + gpu_reserve : std::numeric_limits<size_t>::max();
        mapping.slots.clear();
        for (size_t i = 0; i < slot_maps.size(); ++i) {
            auto & map = slot_maps[i];
            if (map.holds(now[i]) && (map.buffer || !now[i].count)) {
                if (map.slots.prefer_mapped != now[i].prefer_mapped ||
                        map.slots.prefer_mapped_multi != now[i].prefer_mapped_multi) {
                    map.slots.prefer_mapped = now[i].prefer_mapped;
                    map.slots.prefer_mapped_multi = now[i].prefer_mapped_multi;
                    if (map.buffer) { ++slot_generation; }
                }
                continue;
            }
            map.slots = now[i];
            if (now[i].count <= 0 || now[i].stride == 0) { continue; }
            if (uint64_t(now[i].stride) > std::numeric_limits<size_t>::max() / uint64_t(now[i].count)) { continue; }
            const size_t bytes = size_t(now[i].stride) * size_t(now[i].count);
            if (bytes == 0 || bytes > most || (total && (free <= keep || bytes > free - keep))) { continue; }
            free -= total ? bytes : 0;
            mapping.slots.push_back({ i, bytes, nullptr });
        }
        if (!mapping.slots.empty()) {
            // The kernel wires a mapping's pages one after the other on the thread that asks: two threads halve that, and
            // more don't (40 GB on an M3 Ultra: 0.33 s, 0.16 s with two to eight). A reply's first token does not wait for
            // them: its graph computes these layers on the CPU path, and the next one finds them mapped.
            mapping.next = 0; mapping.start = start; mapping.end = 0;
            mapping.active.store(0, std::memory_order_relaxed);
            const auto work = [this] {
                for (size_t i; (i = mapping.next++) < mapping.slots.size();) {
                    auto & m = mapping.slots[i];
                    m.buffer = ggml_backend_dev_buffer_from_host_ptr(slot_device, slot_maps[m.layer].slots.base, m.bytes, m.bytes);
                }
                mapping.end = ggml_time_us();
            };
            const auto run = [this, work] {
                work();
                mapping.active.fetch_sub(1, std::memory_order_release);
            };
            try {
                for (auto & thread : mapping.threads) {
                    mapping.active.fetch_add(1, std::memory_order_relaxed);
                    try {
                        thread = std::thread(run);
                    } catch (...) {
                        mapping.active.fetch_sub(1, std::memory_order_release);
                        throw;
                    }
                }
            } catch (const std::system_error &) { work(); }
            if (!first && had_any_buffer) { finish_mapping_locked(); }
        }
        slots_at = ggml_time_us();
        return slot_generation != before;
    }
    // Requires maps_mutex. Waits for the mappings under way: the layers' from here on.
    void finish_mapping_locked() {
        for (auto & thread : mapping.threads) { if (thread.joinable()) { thread.join(); } }
        if (mapping.slots.empty()) { return; }
        for (auto & m : mapping.slots) {
            if (!m.buffer) { continue; }
            ggml_backend_buffer_set_usage(m.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            slot_maps[m.layer].buffer = m.buffer;
            ++slot_generation;
        }
        slots_map_us = mapping.end - mapping.start;
        slots_decode_us = 0;
        mapping.slots.clear();
    }
    void finish_mapping() {
        std::lock_guard<std::mutex> lock(maps_mutex);
        finish_mapping_locked();
    }
    // Before any other graph, which computes nothing in the slots. Finish any in-flight mapping threads so they do not
    // overlap prompt memory checks or execution; the mappings stay for the next that does, as long as nothing needs their room.
    void leave_slots() {
        std::lock_guard<std::mutex> lock(maps_mutex);
        finish_mapping_locked();
        slots_used = false;
        slots_at = 0;
    }
    uint64_t current_slot_generation() const {
        std::lock_guard<std::mutex> lock(maps_mutex);
        return slots_used ? slot_generation : 0;
    }
    const llama_ssd_slot_map * slots_of(int layer) const {
        std::lock_guard<std::mutex> lock(maps_mutex);
        const int index = slots_used ? ssd::store::expert_layer_index(*layout.abi(), layer) : -1;
        return index < 0 ? nullptr : &slot_maps[size_t(index)];
    }

    // Before a graph with sink nodes runs: its CPU threads join this executor's calls
    // (llama_ssd_cpu_sink_compute), so it exists before the first of them.
    void prepare_graph(ggml_backend_reg_t registry) {
        std::lock_guard<std::mutex> lock(mutex);
        initialize(registry);
    }

    bool has_active_sink() {
        std::lock_guard<std::mutex> lock(mutex);
        return sink != nullptr;
    }

    uint64_t cache_committed_bytes() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cache_get_stats) { return 0; }
        ssd_cpu_sink_cache_stats stats = {};
        cache_get_stats(sink, &stats);
        return stats.committed_bytes;
    }

    uint64_t tier_device_bytes() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cpu_api || !cpu_api->vram_device_bytes) { return 0; }
        return cpu_api->vram_device_bytes(sink);
    }

    uint64_t reclaimable_tier_device_bytes() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !vram_budget || !services.gpu || !services.gpu->residency || !services.gpu->elastic ||
                !cpu_api || !cpu_api->vram_device_bytes) {
            return 0;
        }
        if (services.gpu->device_is_unified && services.gpu_device >= 0 &&
                services.gpu->device_is_unified(services.gpu_device)) {
            return 0;
        }
        return cpu_api->vram_device_bytes(sink);
    }

    bool release_tier() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cpu_api || !cpu_api->vram_release) { return true; }
        char error[512] = {};
        if (!cpu_api->vram_release(sink, error, sizeof(error))) {
            GGML_LOG_INFO("[ssd_vram_tier] event=release_tier status=skip reason=%s\n", error);
            return false;
        }
        return true;
    }

    // Reorder cache layer priority before the sink initializes (for example, to prioritize
    // unheld tail layers ahead of layers already homed natively on the GPU).
    void set_layer_priority(const std::vector<int32_t> & preferred) {
        std::lock_guard<std::mutex> lock(mutex);
        if (sink || preferred.empty()) { return; }
        std::vector<int32_t> ordered;
        ordered.reserve(layer_priority.size());
        for (int32_t id : preferred) {
            if (std::find(layer_priority.begin(), layer_priority.end(), id) != layer_priority.end() &&
                    std::find(ordered.begin(), ordered.end(), id) == ordered.end()) {
                ordered.push_back(id);
            }
        }
        for (int32_t id : layer_priority) {
            if (std::find(ordered.begin(), ordered.end(), id) == ordered.end()) {
                ordered.push_back(id);
            }
        }
        layer_priority = std::move(ordered);
    }

    // Synchronize the set of GPU-homed layers excluded from RAM cache capacity so 100% of remaining
    // cache budget concentrates on unheld layers, and re-enables layers evicted back to the SSD sink.
    void set_homed_layers(const std::vector<int32_t> & homed) {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<int32_t> local;
        local.reserve(homed.size());
        const ssd_expert_layout & experts = *layout.abi();
        for (int32_t id : homed) {
            for (int i = 0; i < experts.n_layers; ++i) {
                if (experts.layers[i].id == id) {
                    if (std::find(local.begin(), local.end(), id) == local.end()) {
                        local.push_back(id);
                    }
                    break;
                }
            }
        }
        std::sort(local.begin(), local.end());
        if (local == homed_layers) { return; }
        homed_layers = std::move(local);
        if (sink && cache_configure) {
            char error[512] = {};
            if (!cache_configure(sink, 0, homed_layers.empty() ? nullptr : homed_layers.data(),
                    static_cast<int>(homed_layers.size()), std::numeric_limits<int>::min(), error, sizeof(error))) {
                GGML_LOG_INFO("[ssd_cpu_sink_cache] homed_layers update failed: %s\n", error);
            }
        }
    }

    // Explicitly release idle RAM-cache host imports during prefill_refit() or device working-set
    // refusal, reclaiming GPU working-set footprint without evicting RAM cache slots.
    void release_host_imports() {
        std::lock_guard<std::mutex> lock(mutex);
        if (sink && slot_device) { cpu_api->map_slots(sink, nullptr, 0, false); }
        if (!sink || !cpu_api || !cpu_api->vram_reserve_pass) { return; }
        char error[512] = {};
        (void) cpu_api->vram_reserve_pass(sink, 0, error, sizeof(error));
    }

    // The threads of the decode pool (`pool`) a decode graph with sink nodes runs on, after prepare_graph: the pool
    // less the CPUs the machine's other work takes (ssd_cpu_sink_decode_threads).
    int decode_threads(int pool) {
        std::lock_guard<std::mutex> lock(mutex);
        return cpu_api->decode_threads(sink, pool);
    }

    void print_cache_stats(const char * reason, bool decode, uint64_t token) {
        if (!sink || !cache_budget) { return; }
        ssd_cpu_sink_cache_stats stats = {};
        cache_get_stats(sink, &stats);
        GGML_LOG_INFO(
            "[ssd_cpu_sink_cache] reason=%s epoch=%" PRIu64 " token=%" PRIu64 " decode=%d"
            " budget_bytes=%" PRIu64 " capacity_bytes=%" PRIu64 " mapped_bytes=%" PRIu64
            " committed_bytes=%" PRIu64 " enabled_bytes=%" PRIu64 " valid_bytes=%" PRIu64 " peak_bytes=%" PRIu64
            " hits=%" PRIu64 " misses=%" PRIu64 " admitted_bytes=%" PRIu64 " evictions=%" PRIu64
            " admission_skips=%" PRIu64 " clears=%" PRIu64 " pressure_stops=%" PRIu64 " copy_us=%.0f"
            " page_table_estimate_bytes=%" PRIu64 " last_guard_extra_bytes=%" PRIu64
            " peak_guard_extra_bytes=%" PRIu64
            " shrink_ops=%" PRIu64 " phase_grows=%" PRIu64
            " released_bytes=%" PRIu64 " refaulted_bytes=%" PRIu64
            " guard_reclaims=%" PRIu64 " shrink_us=%" PRIu64
            " prefill_hits=%" PRIu64 " prefill_misses=%" PRIu64
            " prefill_hit_bytes=%" PRIu64 " prefill_leases=%" PRIu64 "\n",
            reason, epoch, token, decode ? 1 : 0, stats.budget_bytes, stats.capacity_bytes,
            stats.mapped_bytes, stats.committed_bytes, stats.enabled_bytes, stats.valid_bytes, stats.peak_bytes,
            stats.hits, stats.misses, stats.admitted_bytes, stats.evictions,
            stats.admission_skips, stats.clears, stats.pressure_stops, stats.copy_us,
            stats.page_table_bytes, stats.last_guard_extra_bytes, stats.peak_guard_extra_bytes,
            stats.shrink_ops, stats.phase_grows, stats.released_bytes,
            stats.refaulted_bytes, stats.guard_reclaims, stats.shrink_us,
            stats.prefill_hits, stats.prefill_misses, stats.prefill_hit_bytes, stats.prefill_leases);
    }

    void begin(ggml_backend_reg_t registry, uint64_t token, bool decode, llama_seq_id seq = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        transition(registry, token, decode, seq, false);
    }
    // A request's prefill boundary (llama_ssd_prefill_phase): a new prefill phase, also when one is open. A prompt
    // evaluated outside any request leaves its phase open, since no decode token follows it: the server evaluates two
    // tokens at load to probe sequence removal, and its first request would otherwise run inside that phase.
    void begin_request() {
        std::lock_guard<std::mutex> lock(mutex);
        transition(nullptr, 0, false, 0, true);
    }
    // Requires mutex.
    void transition(ggml_backend_reg_t registry, uint64_t token, bool decode, llama_seq_id seq, bool request) {
        slot_gap.reset();
        if (!decode) { finish_mapping(); }
        const bool observe = services.debug && (services.debug->trace || services.debug->profile);
        if (!cache_budget && !vram_budget && !observe) { return; }
        if (decode) { initialize(registry); }
        const bool rearm_prefill = !decode && (!prefill_open || !prefill_reclaim_armed);
        if (!sink || (!decode && !request && !rearm_prefill)) { return; }
        char error[512] = {};
        if (decode && sequence_known && sequence != seq) {
            if (!cache_begin(sink, epoch, token, false, error, sizeof(error))) {
                GGML_ABORT("CPU sink cache sequence reset failed: %s; no fallback", error);
            }
        }
        const bool begun = (!decode && (request || rearm_prefill)) ? request_begin(sink, epoch, error, sizeof(error)) :
            cache_begin(sink, epoch, token, decode, error, sizeof(error));
        if (!begun) {
            GGML_ABORT("CPU sink cache phase/token transition failed: %s; no fallback", error);
        }
        sequence_known = decode;
        sequence = seq;
        cache_decode_active = decode;
        prefill_open = !decode;
        prefill_reclaim_armed = !decode;
        if (!decode) {
            ssd_cpu_sink_cache_stats stats = {};
            cache_get_stats(sink, &stats);
            if (!cache_keep_across_requests && (stats.mapped_bytes || stats.committed_bytes || stats.valid_bytes)) {
                GGML_ABORT("CPU sink cache retained payload at prefill/unsupported batch boundary");
            }
            print_cache_stats(stats.mapped_bytes ? "retain" : "release", false, token);
        } else {
            if (services.debug && services.debug->trace) { print_cache_stats("token_begin", true, token); }
        }
    }

    // At load, after the context reserved its worst-case graph: the sink, and on unified memory the GPU tier's
    // storage for these routed experts, so that no request waits for its page population (the tier decides; a
    // discrete GPU keeps its arena after the first prefill). Off unified memory the RAM cache takes its pages here
    // instead, with a GPU tier or without one, when it can give room back to the first prefill's ledger requests
    // (CACHE_PARTIAL_RECLAIM or CACHE_ELASTIC; the sink decides). The sink exists from here on, so the first request's
    // prefill goes through cache_begin and make_room as every later one does; a cache that cannot give room back is
    // still sized at the first decode token. A failure leaves both to the first decode.
    void reserve_tier(ggml_backend_reg_t registry, int experts_used) {
        std::lock_guard<std::mutex> lock(mutex);
        if ((!vram_budget && !cache_budget) || !registry) { return; }
        initialize(registry);
        const auto reserve = cpu_api->vram_reserve;
        // the load-time graph's pages, held from here to the first decode token: the load step leaves their room
        if (prefill_pages && cache_prefill_room) { cache_prefill_room(sink, &settings, &services, prefill_pages, 0, 0); }
        char error[512] = {};
        if (reserve && !reserve(sink, experts_used, error, sizeof(error))) {
            GGML_LOG_INFO("[ssd_vram_elastic] event=reserve status=fail error=%s\n", error);
        }
    }

    // At load, after the load's passes and before any request: the expert caches filled from the drive by the sink
    // (ssd_cpu_sink_preload). Nothing to do before the sink exists (no reserve made it).
    bool preload(std::string & error) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !cpu_api) { return true; }
        char message[512] = {};
        if (cpu_api->preload(sink, message, sizeof(message))) { return true; }
        error = message;
        return false;
    }

    // Room for `host_bytes` of host memory and `device_bytes` of GPU memory the caller is about to allocate, from
    // the CPU backend's host-memory ledger, which counts device memory only where the GPU shares the DRAM: the
    // expert caches give back what it needs (on unified memory the GPU tier first). Before the first graph creates
    // the sink the ledger alone decides.
    bool make_room(uint64_t host_bytes, uint64_t device_bytes = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        bind_provider_before_create();
        return cache_make_room(sink, &settings, &services, host_bytes, device_bytes);
    }

    ssd::result<ssd::host::allocation_ticket> take_room(uint64_t host_bytes,
            uint64_t device_bytes = 0, uint64_t pages = UINT64_MAX) {
        std::lock_guard<std::mutex> lock(mutex);
        bind_provider_before_create();
        if (pages != UINT64_MAX) { prefill_pages = pages; }
        return cpu_api->take_room(sink, &settings, &services, host_bytes, device_bytes, pages);
    }

    // Room for a prefill graph about to be allocated (ssd_cpu_sink_cache_prefill_room): its compute buffers and the
    // file pages of the weight rows it gathers, which the ledger holds until the first decode token.
    bool prefill_room(uint64_t pages, uint64_t host_bytes, uint64_t device_bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        prefill_pages = pages;
        bind_provider_before_create();
        return cache_prefill_room(sink, &settings, &services, pages, host_bytes, device_bytes);
    }

    // A prompt graph of `tokens` tokens being reserved: the GPU tier's working memory a pass of that many tokens cannot
    // run without, held at that size before the graph takes its room (ssd_cpu_sink_vram_reserve_pass). False refuses
    // the graph.
    bool reserve_pass(uint32_t tokens, ssd_reserve_failure * failure = nullptr) {
        if (failure) { *failure = {}; }
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !vram_budget) { return true; }
        char error[512] = {};
        if (!cpu_api->vram_reserve_pass(sink, int(std::min<uint32_t>(tokens, uint32_t(std::numeric_limits<int>::max()))), error, sizeof(error))) {
            if (failure && cpu_api->vram_last_pass_failure) {
                cpu_api->vram_last_pass_failure(sink, failure);
            }
            GGML_LOG_INFO("[ssd_vram_elastic] a pass of %u tokens cannot have its GPU working memory: %s\n",
                tokens, error);
            return false;
        }
        return true;
    }

    // Release any GPU working memory held for a prompt pass (for example between prefill_refit probes or on failure).
    void release_pass() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !vram_budget) { return; }
        char error[512] = {};
        if (!cpu_api->vram_release_pass(sink, error, sizeof(error))) {
            GGML_LOG_ERROR("[ssd_vram_elastic] failed to release GPU pass working memory: %s\n", error);
        }
    }

    // A prompt graph of `tokens` tokens that has its memory: the CPU workspace its routed layers need, held at that
    // size (ssd_cpu_prefill_reserve), as the pass's first layer would take it. False refuses the graph.
    bool reserve_workspace(uint32_t tokens, const llama_ssd_prefill_pass & pass, ssd_reserve_failure * failure = nullptr) {
        if (failure) { *failure = {}; }
        std::lock_guard<std::mutex> lock(mutex);
        if (!sink || !pass.layers) { return true; }
        prefill.initialize(cpu_reg, sink);
        char error[512] = {};
        uint64_t held = 0;
        if (!prefill.reserve(prefill.context, int(std::min<uint32_t>(tokens, uint32_t(std::numeric_limits<int>::max()))),
                pass.slots, pass.swiglu, pass.post_exp_norm, &held, error, sizeof(error))) {
            if (failure && prefill.last_reserve_failure) {
                prefill.last_reserve_failure(prefill.context, failure);
            }
            prefill_workspace = 0;
            GGML_LOG_INFO("[ssd_cpu_prefill] a pass of %u tokens cannot have its workspace: %s\n", tokens, error);
            return false;
        }
        if (held != prefill_workspace) {
            GGML_LOG_INFO("[ssd_cpu_prefill] event=workspace tokens=%u slots=%d bytes=%" PRIu64 "\n",
                tokens, pass.slots, held);
            prefill_workspace = held;
        }
        return true;
    }

    bool release_ep_workspace_locked() noexcept {
        bool freed = false;
        freed |= ep_ids.release();
        freed |= ep_hint.release();
        freed |= ep_partial.release();
        freed |= ep_post_norm.release();
        freed |= ep_up_bias.release();
        freed |= ep_gate_bias.release();
        freed |= ep_down_bias.release();
        freed |= ep_scales.release();
        if (freed && services.host) {
            (void) services.host->note_known_memory_change();
        }
        ep_workspace = 0;
        return freed;
    }

    // Admit and reserve all EP scratch buffers through the host arbiter before first touch
    // (both prefill and decode), matching cpu-prefill.cpp's VM-backed exact-sizing lifecycle.
    bool reserve_ep_workspace(uint32_t tokens, const llama_ssd_ep_pass & pass, bool exact,
            ssd_reserve_failure * failure = nullptr) {
        if (failure) { *failure = {}; }
        std::lock_guard<std::mutex> lock(mutex);
        if (ep_size <= 1 || !pass.active || tokens == 0) {
            if (exact) { release_ep_workspace_locked(); }
            return true;
        }
        const auto * abi = layout.abi();
        if (!abi) { return true; }
        const size_t latent = size_t(abi->latent);
        const size_t hidden = size_t(abi->hidden);
        const size_t local_experts = size_t(abi->experts);
        auto mul_checked = [](size_t a, size_t b) -> size_t {
            if (a != 0 && b > std::numeric_limits<size_t>::max() / a) { throw std::bad_alloc(); }
            return a * b;
        };
        size_t i_want[2] = {};
        size_t f_want[6] = {};
        try {
            i_want[0] = mul_checked(size_t(tokens), size_t(std::max(0, pass.slots)));
            i_want[1] = pass.hint_slots > 0 ? mul_checked(size_t(tokens), size_t(pass.hint_slots)) : 0;
            f_want[0] = ep_rank != 0 ? mul_checked(size_t(tokens), latent) : 0;
            f_want[1] = pass.ungated_post_exp_norm ? mul_checked(local_experts, latent) : 0;
            f_want[2] = pass.up_bias ? mul_checked(local_experts, hidden) : 0;
            f_want[3] = pass.gate_bias ? mul_checked(local_experts, hidden) : 0;
            f_want[4] = pass.down_bias ? mul_checked(local_experts, latent) : 0;
            f_want[5] = pass.scale_cols > 0 ? mul_checked(local_experts, size_t(pass.scale_cols)) : 0;
        } catch (const std::bad_alloc &) {
            if (failure) {
                failure->host_pool = true;
                failure->cause = SSD_RESERVE_FAIL_RESOURCE;
            }
            if (exact) { release_ep_workspace_locked(); }
            return false;
        }

        llama_ssd_vm_buffer<int32_t> * i_bufs[2] = { &ep_ids, &ep_hint };
        llama_ssd_vm_buffer<float> * f_bufs[6] = {
            &ep_partial, &ep_post_norm, &ep_up_bias, &ep_gate_bias, &ep_down_bias, &ep_scales
        };
        bool replace_i[2] = {};
        bool replace_f[6] = {};
        bool freed = false;
        uint64_t growth = 0;
        auto add_growth = [&](size_t add_bytes) {
            if (add_bytes > std::numeric_limits<uint64_t>::max() - growth) { throw std::bad_alloc(); }
            growth += uint64_t(add_bytes);
        };
        try {
            for (size_t k = 0; k < 2; ++k) {
                const bool change = exact ? i_bufs[k]->capacity() != i_want[k] : i_want[k] > i_bufs[k]->capacity();
                if (change) {
                    freed |= i_bufs[k]->release();
                    replace_i[k] = i_want[k] > 0;
                    if (replace_i[k]) { add_growth(llama_ssd_vm_buffer<int32_t>::aligned_bytes(i_want[k])); }
                }
            }
            for (size_t k = 0; k < 6; ++k) {
                const bool change = exact ? f_bufs[k]->capacity() != f_want[k] : f_want[k] > f_bufs[k]->capacity();
                if (change) {
                    freed |= f_bufs[k]->release();
                    replace_f[k] = f_want[k] > 0;
                    if (replace_f[k]) { add_growth(llama_ssd_vm_buffer<float>::aligned_bytes(f_want[k])); }
                }
            }
        } catch (const std::bad_alloc &) {
            if (freed && services.host) { (void) services.host->note_known_memory_change(); }
            release_ep_workspace_locked();
            if (failure) {
                failure->host_pool = true;
                failure->cause = SSD_RESERVE_FAIL_RESOURCE;
            }
            return false;
        }
        if (freed && services.host) {
            (void) services.host->note_known_memory_change();
        }
        auto update_total = [&]() noexcept {
            uint64_t total = 0;
            for (auto * b : i_bufs) { total += uint64_t(b->mapped_bytes); }
            for (auto * b : f_bufs) { total += uint64_t(b->mapped_bytes); }
            ep_workspace = total;
        };
        if (growth == 0) {
            update_total();
            return true;
        }

        ssd::host::allocation_ticket ticket;
        try {
            bind_provider_before_create();
            auto admitted = cpu_api->take_room(sink, &settings, &services, growth, 0, UINT64_MAX);
            if (!admitted) {
                if (failure) {
                    failure->host_pool = true;
                    if (admitted.code == ssd::status::resource) {
                        failure->cause = SSD_RESERVE_FAIL_RESOURCE;
                        const auto & obs = admitted.value.observation();
                        const uint64_t deficit = std::max(obs.limits_shortage, obs.cgroup_shortage);
                        const uint64_t shortfall = deficit > 0 ? deficit : obs.shortage();
                        if (shortfall > 0) {
                            failure->has_deficit = true;
                            failure->deficit_bytes = shortfall;
                        }
                    } else {
                        failure->cause = SSD_RESERVE_FAIL_OTHER;
                    }
                }
                GGML_LOG_INFO("[ssd_ep_workspace] rank=%d/%d tokens=%u refused %" PRIu64 " bytes: %s\n",
                    ep_rank, ep_size, tokens, growth, admitted.error.c_str());
                if (exact) { release_ep_workspace_locked(); }
                else { update_total(); }
                return false;
            }
            ticket = std::move(admitted.value);
            for (size_t k = 0; k < 2; ++k) {
                if (replace_i[k]) { i_bufs[k]->allocate(i_want[k]); }
            }
            for (size_t k = 0; k < 6; ++k) {
                if (replace_f[k]) { f_bufs[k]->allocate(f_want[k]); }
            }
            ticket.commit();
            update_total();
            return true;
        } catch (const std::bad_alloc &) {
            ticket.cancel();
            release_ep_workspace_locked();
            if (failure) {
                failure->host_pool = true;
                failure->cause = SSD_RESERVE_FAIL_RESOURCE;
            }
            return false;
        } catch (const std::exception & e) {
            ticket.cancel();
            release_ep_workspace_locked();
            if (failure) {
                failure->host_pool = true;
                failure->cause = SSD_RESERVE_FAIL_OTHER;
            }
            GGML_LOG_INFO("[ssd_ep_workspace] rank=%d/%d tokens=%u failed: %s\n",
                ep_rank, ep_size, tokens, e.what());
            return false;
        }
    }

    // Release any CPU prefill and EP scratch workspace back to the OS immediately.
    void release_workspace() {
        std::lock_guard<std::mutex> lock(mutex);
        if (prefill.context && prefill.release) {
            prefill.release(prefill.context);
        }
        if (prefill_workspace != 0) {
            GGML_LOG_INFO("[ssd_cpu_prefill] event=workspace_release bytes=%" PRIu64 "\n", prefill_workspace);
            prefill_workspace = 0;
        }
        release_ep_workspace_locked();
    }

    bool phase_complete(bool decode) {
        std::lock_guard<std::mutex> lock(mutex);
        if (decode) { prefill_open = false; }
        prefill_reclaim_armed = false;
        if (!sink) { return true; }
        char error[512] = {};
        if (!vram_phase_complete(sink, decode, error, sizeof(error))) {
            GGML_LOG_INFO("[ssd_vram_elastic] phase completion failed: %s\n", error);
            return false;
        }
        return true;
    }
};

// Each executor owns the expert layout and caches for the layers placed on its device.
// Host allocations are admitted once, through the shared process arbiter.
struct llama_ssd_executor_group {
    using routed_layer = ssd::store::expert_layout::routed_layer;
    std::vector<std::unique_ptr<llama_ssd_cpu_sink_runtime>> executors;
    std::vector<llama_ssd_cpu_sink_runtime *> by_layer;
    // Primary tensor pointer (gate_up or up) registered per physical layer to guard against secondary MoE tables.
    std::vector<const ggml_tensor *> by_layer_primary;
    // Optional virtual-to-physical routed layer mapping for architectures with aliased looped layers.
    std::vector<int> layer_map;

    int physical_layer(int layer) const noexcept {
        return layer >= 0 && size_t(layer) < layer_map.size() ? layer_map[size_t(layer)] : layer;
    }

    bool matches_layer_tensor(int layer, const ggml_tensor * primary_exps) const noexcept {
        return primary_exps != nullptr && layer >= 0 &&
            size_t(layer) < by_layer_primary.size() &&
            by_layer_primary[size_t(layer)] == primary_exps;
    }

    void add(uint64_t epoch, const std::vector<routed_layer> & routed, const ssd::settings::snapshot & settings,
            const ssd::runtime_services & services, const ssd::store::source_view & sources, bool probe_mode = false,
            ggml_backend_dev_t device = nullptr, int rank = 0, int shards = 1) {
        auto executor = std::make_unique<llama_ssd_cpu_sink_runtime>(
            epoch, routed, settings, services, sources, probe_mode, device, rank, shards);
        if (!executors.empty()) {
            const auto & first = *primary().layout.abi();
            const auto & next = *executor->layout.abi();
            if (first.latent != next.latent || first.hidden != next.hidden || (shards == 1 && first.experts != next.experts)) {
                throw std::runtime_error("routed expert dimensions differ across devices");
            }
        }
        if (size_t(routed.back().id) >= by_layer.size()) {
            by_layer.resize(size_t(routed.back().id) + 1);
            by_layer_primary.resize(size_t(routed.back().id) + 1);
        }
        if (rank == 0) {
            for (const auto & layer : routed) {
                by_layer[layer.id] = executor.get();
                by_layer_primary[layer.id] = layer.gate_up ? layer.gate_up : layer.role[SSD_EXPERT_UP];
            }
        }
        executors.emplace_back(std::move(executor));
    }

    llama_ssd_cpu_sink_runtime & primary() const { return *executors.front(); }

    bool is_expert_parallel() const noexcept {
        return !executors.empty() && executors.front()->ep_size > 1;
    }

    bool can_prefetch_after(int layer) const {
        return executors.size() == 1 || !primary().ep_peers.empty() ||
            (layer >= 0 && size_t(layer + 1) < by_layer.size() && by_layer[layer] == by_layer[layer + 1]);
    }

    bool has_cache() const { return primary().cache_budget || primary().vram_budget; }

    bool has_gpu_residency_provider() const {
        for (const auto & executor : executors) {
            if (executor && executor->services.gpu && executor->services.gpu->residency) {
                return true;
            }
        }
        return false;
    }

    bool uses_gpu_residency_tier() const {
        for (const auto & executor : executors) {
            if (executor && executor->vram_budget && executor->services.gpu && executor->services.gpu->residency) {
                return true;
            }
        }
        return false;
    }

    // the wall time the executors' calls took, in microseconds.
    // For single-rank and layer-split graphs, layers run sequentially across executors so summing each
    // executor's total_us matches elapsed sink time. For expert-parallel graphs, concurrent ranks overlap
    // within each node, so primary().ep_node_total_us accounts elapsed wall time once per node through
    // combination while each executor retains its own rank total_us separately.
    double total_us() const {
        if (is_expert_parallel()) {
            std::lock_guard<std::mutex> lock(primary().mutex);
            return primary().ep_node_total_us;
        }
        double us = 0.0;
        for (const auto & executor : executors) {
            std::lock_guard<std::mutex> lock(executor->mutex);
            us += executor->total_us;
        }
        return us;
    }

    bool validate_decode_threads(int n_threads, std::string * error = nullptr) const {
        if (!is_expert_parallel()) { return true; }
        const int fixed = primary().ep_decode_participants;
        if (fixed > 0 && fixed > n_threads) {
            if (error) {
                *error = "cpu.decode_participants=" + std::to_string(fixed) +
                    " exceeds the call's " + std::to_string(n_threads) + " decode threads";
            }
            return false;
        }
        return true;
    }

    // Effective CPU thread team size ggml_graph_compute will use, accounting for any attached
    // ggml_threadpool that holds fewer threads than requested_threads (ggml-cpu.c clamps to tp->n_threads).
    static int effective_cpu_threads(ggml_backend_t backend_cpu, ggml_threadpool_t tp, int requested_threads) {
        int effective = requested_threads;
        if (tp && backend_cpu) {
            auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
            if (reg) {
                auto * get_n_threads = reinterpret_cast<int (*)(ggml_threadpool_t)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_get_n_threads"));
                if (get_n_threads) {
                    const int pool_threads = get_n_threads(tp);
                    if (pool_threads > 0 && pool_threads < effective) {
                        effective = pool_threads;
                    }
                }
            }
        }
        return effective;
    }

    void begin(ggml_backend_reg_t registry, uint64_t token, bool decode, llama_seq_id seq = 0) {
        for (auto & executor : executors) { executor->begin(registry, token, decode, seq); }
    }

    void begin_request() {
        for (auto & executor : executors) { executor->begin_request(); }
    }

    bool phase_complete(bool decode) {
        for (auto & executor : executors) { if (!executor->phase_complete(decode)) { return false; } }
        return true;
    }

    bool preload(std::string & error) {
        for (auto & executor : executors) { if (!executor->preload(error)) { return false; } }
        return true;
    }

    bool reserve_pass(uint32_t tokens, ggml_backend_dev_t * failed_dev = nullptr, ssd_reserve_failure * failure = nullptr) {
        if (failed_dev) { *failed_dev = nullptr; }
        if (failure) { *failure = {}; }
        for (auto & executor : executors) {
            ssd_reserve_failure exec_fail = {};
            if (!executor->reserve_pass(tokens, &exec_fail)) {
                if (failed_dev) { *failed_dev = executor->gpu_dev; }
                if (failure) { *failure = exec_fail; }
                release_pass();
                return false;
            }
        }
        return true;
    }

    void release_pass() {
        for (auto & executor : executors) { executor->release_pass(); }
    }

    // Reserve each executor's prefill workspace (when prefill_tokens > 0) and EP scratch workspace
    // (when ep_tokens > 0 and ep_size > 1, for both prefill and decode). Any failure rolls back all ranks.
    bool reserve_workspace(uint32_t prefill_tokens, uint32_t ep_tokens, bool ep_exact,
            const std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> & nodes,
            ssd_reserve_failure * failure = nullptr) {
        if (failure) { *failure = {}; }
        for (auto & executor : executors) {
            llama_ssd_prefill_pass pass;
            llama_ssd_ep_pass ep_pass;
            for (const auto & node : nodes) {
                const bool owned = node->runtime == executor.get() ||
                    std::find(node->runtime->ep_peers.begin(), node->runtime->ep_peers.end(), executor.get()) !=
                        node->runtime->ep_peers.end();
                if (!owned) { continue; }
                ep_pass.active = true;
                ep_pass.slots = std::max(ep_pass.slots, node->slots);
                ep_pass.hint_slots = std::max(ep_pass.hint_slots, node->hint_slots);
                const bool ungated_act = node->activation.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR_CLAMP;
                ep_pass.ungated_post_exp_norm = ep_pass.ungated_post_exp_norm || (node->post_exp_norm && ungated_act);
                ep_pass.up_bias = ep_pass.up_bias || node->up_bias;
                ep_pass.gate_bias = ep_pass.gate_bias || node->gate_bias;
                ep_pass.down_bias = ep_pass.down_bias || node->down_bias;
                const int n_cols = int(node->up_scale) +
                    int(node->gate_scale && !node->merged_gate_up_scale) + int(node->down_scale);
                ep_pass.scale_cols = std::max(ep_pass.scale_cols, n_cols);
                if (!node->prefill) { continue; }
                pass.layers = true;
                pass.slots = std::max(pass.slots, node->slots);
                pass.swiglu = pass.swiglu ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_GEGLU ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_REGLU ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_POST_CLAMP ||
                    node->activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_OAI_MOE;
                pass.post_exp_norm = pass.post_exp_norm || node->post_exp_norm;
            }
            ssd_reserve_failure exec_fail = {};
            if (prefill_tokens > 0 && !executor->reserve_workspace(prefill_tokens, pass, &exec_fail)) {
                if (failure) { *failure = exec_fail; }
                release_workspace();
                return false;
            }
            if (executor->ep_size > 1 && ep_tokens > 0 &&
                    !executor->reserve_ep_workspace(ep_tokens, ep_pass, ep_exact, &exec_fail)) {
                if (failure) { *failure = exec_fail; }
                release_workspace();
                return false;
            }
        }
        return true;
    }

    bool reserve_workspace(uint32_t tokens, const std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> & nodes,
            ssd_reserve_failure * failure = nullptr) {
        return reserve_workspace(tokens, is_expert_parallel() ? tokens : 0, true, nodes, failure);
    }

    void release_workspace() {
        for (auto & executor : executors) { executor->release_workspace(); }
    }

    void reserve_tier(ggml_backend_reg_t registry, int experts_used) {
        for (auto & executor : executors) { executor->reserve_tier(registry, experts_used); }
    }

    bool has_active_sink() const {
        for (const auto & executor : executors) {
            if (executor && executor->has_active_sink()) { return true; }
        }
        return false;
    }

    uint64_t cache_committed_bytes() const {
        uint64_t total = 0;
        for (const auto & executor : executors) {
            if (executor) { total += executor->cache_committed_bytes(); }
        }
        return total;
    }

    uint64_t tier_device_bytes_for(const ssd::runtime_services * target) const {
        uint64_t total = 0;
        for (const auto & executor : executors) {
            if (executor && (!target || &executor->services == target)) {
                const uint64_t b = executor->tier_device_bytes();
                total = b > UINT64_MAX - total ? UINT64_MAX : total + b;
            }
        }
        return total;
    }

    uint64_t reclaimable_tier_device_bytes_for(const ssd::runtime_services * target) const {
        uint64_t total = 0;
        for (const auto & executor : executors) {
            if (executor && (!target || &executor->services == target)) {
                const uint64_t b = executor->reclaimable_tier_device_bytes();
                total = b > UINT64_MAX - total ? UINT64_MAX : total + b;
            }
        }
        return total;
    }

    bool release_tier(const ssd::runtime_services * target = nullptr) {
        bool ok = true;
        for (auto & executor : executors) {
            if (executor && (!target || &executor->services == target)) {
                if (!executor->release_tier()) { ok = false; }
            }
        }
        return ok;
    }

    void set_layer_priority(const std::vector<int32_t> & preferred) {
        for (auto & executor : executors) {
            if (executor) { executor->set_layer_priority(preferred); }
        }
    }

    void set_homed_layers(const std::vector<int32_t> & homed) {
        for (auto & executor : executors) {
            if (executor) { executor->set_homed_layers(homed); }
        }
    }

    void release_host_imports() {
        for (auto & executor : executors) {
            if (executor) { executor->release_host_imports(); }
        }
    }

    void prepare_graph(ggml_backend_reg_t registry) {
        for (auto & executor : executors) { executor->prepare_graph(registry); }
    }

    // Whether a GPU computes decode's experts in the RAM cache's slots (llama_ssd_slot_map).
    bool maps_slots() const {
        return std::any_of(executors.begin(), executors.end(), [](const auto & e) { return e->slot_device != nullptr; });
    }
    bool map_slots() {
        bool changed = false;
        for (auto & executor : executors) { changed = executor->map_slots() || changed; }
        return changed;
    }
    void leave_slots() { for (auto & executor : executors) { executor->leave_slots(); } }
    // Of the mappings this step's graph is of: 0 for none.
    uint64_t slot_generation() const {
        uint64_t total = 0;
        for (const auto & executor : executors) { total += executor->current_slot_generation(); }
        return total;
    }
    // The slots of physical layer `layer` the GPU maps, when it computes a ubatch of `routes` routes (`ntokens` rows) there; else null.
    const llama_ssd_slot_map * slots_for(int layer, int64_t routes, int ntokens = 1) const {
        const auto * runtime = layer >= 0 && size_t(layer) < by_layer.size() ? by_layer[size_t(layer)] : nullptr;
        if (!runtime || runtime->ep_size > 1) { return nullptr; }
        const auto * map = runtime->slots_of(layer);
        return map && map->takes(routes, runtime->layout.abi()->experts, ntokens) ? map : nullptr;
    }
};

// One call of the executor per node: the CPU backend's ggml threads are its
// compute participants. ith 0 opens it and runs the layer; the call closes on
// every exit, after all nth - 1 others joined.
struct llama_ssd_cpu_sink_call {
    const llama_ssd_cpu_sink_runtime & runtime;
    llama_ssd_cpu_sink_call(const llama_ssd_cpu_sink_runtime & owner, int nth) : runtime(owner) {
        char error[256] = {};
        if (!runtime.cpu_api->call_open(runtime.sink, nth, error, sizeof(error))) {
            GGML_ABORT("CPU sink call failed to open: %s", error);
        }
    }
    ~llama_ssd_cpu_sink_call() { runtime.cpu_api->call_close(runtime.sink); }
    llama_ssd_cpu_sink_call(const llama_ssd_cpu_sink_call &) = delete;
    llama_ssd_cpu_sink_call & operator=(const llama_ssd_cpu_sink_call &) = delete;
};

// A decode ubatch's measures: the sum of its runs (pending_reads, zero after every run, the last one's).
inline void llama_ssd_add_row_stats(ssd_cpu_sink_stats & sum, const ssd_cpu_sink_stats & row) {
    sum.experts += row.experts;
    sum.read_requests += row.read_requests;
    sum.read_bytes += row.read_bytes;
    sum.read_errors += row.read_errors;
    sum.fallback_count += row.fallback_count;
    sum.ring_bytes += row.ring_bytes;
    sum.total_us += row.total_us;
    sum.io_us += row.io_us;
    sum.compute_us += row.compute_us;
    sum.wait_io_us += row.wait_io_us;
    sum.input_quantize_us += row.input_quantize_us;
    sum.hidden_quantize_us += row.hidden_quantize_us;
    sum.up_gate_us += row.up_gate_us;
    sum.down_reduce_us += row.down_reduce_us;
    sum.demand_bytes += row.demand_bytes;
    sum.cache_hits += row.cache_hits;
    sum.cache_hit_bytes += row.cache_hit_bytes;
    sum.cache_misses += row.cache_misses;
    sum.cache_admitted += row.cache_admitted;
    sum.cache_admitted_bytes += row.cache_admitted_bytes;
    sum.cache_copy_us += row.cache_copy_us;
    sum.cache_fill_read_requests += row.cache_fill_read_requests;
    sum.cache_fill_read_bytes += row.cache_fill_read_bytes;
    sum.ring_read_requests += row.ring_read_requests;
    sum.ring_read_bytes += row.ring_read_bytes;
    sum.fixed_read_requests += row.fixed_read_requests;
    sum.read_completions += row.read_completions;
    sum.pending_reads = row.pending_reads;
    sum.cache_new_slot_bytes += row.cache_new_slot_bytes;
    sum.compute_cpu_us += row.compute_cpu_us;
    sum.caller_cpu_us += row.caller_cpu_us;
    sum.io_cpu_us += row.io_cpu_us;
    sum.io_wait_us += row.io_wait_us;
    sum.io_credit_wait_us += row.io_credit_wait_us;
    sum.other_us += row.other_us;
    sum.ready_scratch_bytes = std::max(sum.ready_scratch_bytes, row.ready_scratch_bytes);
    sum.ready_out_of_order_experts += row.ready_out_of_order_experts;
    sum.ordered_reduce_us += row.ordered_reduce_us;
}

// The next layer's predicted experts (hint: each row's, likeliest first) to the sink's prefetch: every row's likeliest,
// then every row's next, without repeats.
inline void llama_ssd_hand_hint(llama_ssd_cpu_sink_runtime & runtime, int layer, const ggml_tensor * hint, int ntokens) {
    const auto * predicted = runtime.routes(hint, runtime.ep_hint);
    const int per_row = static_cast<int>(ggml_nelements(hint) / ntokens);
    int32_t merged[64];
    int n = 0;
    for (int rank = 0; rank < per_row && n < 64; ++rank) {
        for (int r = 0; r < ntokens && n < 64; ++r) {
            const int32_t expert = predicted[size_t(r) * per_row + rank];
            if (expert >= 0 && std::find(merged, merged + n, expert) == merged + n) { merged[n++] = expert; }
        }
    }
    runtime.prefetch_hint(runtime.sink, layer + 1, merged, n);
}

// Record the outside-sink wall gap from the previous routed layer's exit to this layer's entry (mutex held).
inline void llama_ssd_record_slot_gap_enter(llama_ssd_cpu_sink_runtime & runtime, int32_t layer, int ntokens,
        int64_t enter_us) {
    if (!runtime.slot_device || !runtime.sink || !runtime.cpu_api || runtime.slot_gap.cold_token) { return; }
    const int cur_index = ssd::store::expert_layer_index(*runtime.layout.abi(), layer);
    if (runtime.slot_gap.prev_index >= 0 && cur_index == runtime.slot_gap.prev_index + 1 &&
            ntokens == runtime.slot_gap.prev_ntokens && enter_us > runtime.slot_gap.prev_exit_us) {
        runtime.cpu_api->observe_slot_gap(runtime.sink, runtime.slot_gap.prev_layer, runtime.slot_gap.prev_mapped,
            ntokens, double(enter_us - runtime.slot_gap.prev_exit_us), runtime.slot_gap.prev_clean);
    }
}
inline void llama_ssd_record_slot_gap_exit(llama_ssd_cpu_sink_runtime & runtime, int32_t layer, bool mapped,
        int ntokens, int64_t exit_us) {
    if (!runtime.slot_device || !runtime.sink || runtime.slot_gap.cold_token) { return; }
    const int cur_index = ssd::store::expert_layer_index(*runtime.layout.abi(), layer);
    if (cur_index < 0) { runtime.slot_gap.reset(); return; }
    runtime.slot_gap.prev_index = cur_index;
    runtime.slot_gap.prev_layer = layer;
    runtime.slot_gap.prev_mapped = mapped;
    runtime.slot_gap.prev_ntokens = ntokens;
    runtime.slot_gap.prev_exit_us = exit_us;
    runtime.slot_gap.prev_clean = runtime.mapping.active.load(std::memory_order_acquire) == 0;
}

// The node of a decode layer whose experts the GPU computes in the RAM cache's slots: the experts its tokens select in
// (src 0, and the prefetch hint in src 1), and the slot each is in out, once every one of them is there.
inline void llama_ssd_cpu_sink_resolve(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) { return; }
    auto & node = *static_cast<llama_ssd_cpu_sink_node *>(userdata);
    GGML_ASSERT(node.runtime && node.runtime->sink && node.runtime->cpu_api);
    auto & runtime = *node.runtime;
    const ggml_tensor * ids = dst->src[0];
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ggml_nelements(ids) == ggml_nelements(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_I32 && ggml_is_contiguous(dst));
    const int nslots = static_cast<int>(dst->ne[0]), ntokens = static_cast<int>(dst->ne[1]);
    std::lock_guard<std::mutex> lock(runtime.mutex);
    llama_ssd_record_slot_gap_enter(runtime, node.layer, ntokens, ggml_time_us());
    if (const ggml_tensor * hint = dst->src[1]; hint && runtime.prefetch_hint) {
        GGML_ASSERT(hint->type == GGML_TYPE_I32 && ggml_is_contiguous(hint) && ggml_nelements(hint) % ntokens == 0);
        llama_ssd_hand_hint(runtime, node.layer, hint, ntokens);
    }
    ssd_cpu_sink_stats stats = {};
    char error[512] = {};
    if (!runtime.cpu_api->resolve_rows(runtime.sink, node.layer, static_cast<const int32_t *>(ids->data), nslots, ntokens,
            static_cast<int32_t *>(dst->data), &stats, error, sizeof(error))) {
        GGML_ABORT("CPU sink layer=%d cannot bring its experts into the RAM cache: %s read_errors=%" PRIu64, node.layer, error,
            stats.read_errors);
    }
    llama_ssd_record_slot_gap_exit(runtime, node.layer, true, ntokens, ggml_time_us());
    runtime.calls++;
    runtime.read_requests += stats.read_requests;
    runtime.read_bytes += stats.read_bytes;
    runtime.read_errors += stats.read_errors;
    runtime.total_us += stats.total_us;
}

inline void llama_ssd_cpu_sink_compute_rank(ggml_tensor * dst, int ith, int nth,
        llama_ssd_cpu_sink_node & node, llama_ssd_cpu_sink_runtime & runtime) {
    // Every CPU-backend ggml thread enters (n_tasks = GGML_N_TASKS_MAX). No C++
    // exception may escape this callback.
    GGML_ASSERT(ith >= 0 && ith < nth);
    // The graph prepared the executor before it started (prepare_graph).
    GGML_ASSERT(runtime.sink && runtime.cpu_api);
    if (ith != 0) {
        runtime.cpu_api->call_join(runtime.sink, ith, nth);
        return;
    }
    const llama_ssd_cpu_sink_call call(runtime, nth);
    std::lock_guard<std::mutex> lock(runtime.mutex);
    const int64_t latent = runtime.layout.abi()->latent;

    const ggml_tensor * input = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const ggml_tensor * weights = dst->src[2];
    GGML_ASSERT(input->type == GGML_TYPE_F32 && ggml_is_contiguous(input));
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids));
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights));
    GGML_ASSERT(ggml_nelements(ids) == ggml_nelements(weights));
    const int ntokens = static_cast<int>(dst->ne[1]);
    GGML_ASSERT(ntokens >= 1);
    GGML_ASSERT(ggml_nelements(input) == latent * ntokens);
    GGML_ASSERT(ggml_nelements(ids) % ntokens == 0);
    const int nslots = static_cast<int>(ggml_nelements(ids) / ntokens);

    const auto * selected = runtime.routes(ids, runtime.ep_ids);
    auto * result = static_cast<float *>(dst->data);
    if (runtime.ep_rank != 0) {
        GGML_ASSERT(runtime.ep_partial.capacity() >= size_t(latent) * size_t(ntokens));
        result = runtime.ep_partial.data();
    }
    if (runtime.ep_size > 1 && std::all_of(selected, selected + size_t(nslots) * size_t(ntokens),
            [](int32_t expert) { return expert < 0; })) {
        std::fill(result, result + size_t(latent) * size_t(ntokens), 0.0f);
        return;
    }

    ssd_cpu_sink_stats stats = {};
    ssd_cpu_prefill_stats grouped_stats = {};
    char error[512] = {};
    bool ok;
    ssd_cpu_sink_activation activation = node.activation;
    const int64_t hidden = runtime.layout.abi()->hidden;
    const int64_t local_experts = runtime.layout.abi()->experts;
    const int64_t full_experts = runtime.full_experts();
    if (node.post_exp_norm) {
        const ggml_tensor * norm = dst->src[3];
        GGML_ASSERT(norm && norm->type == GGML_TYPE_F32 && ggml_is_contiguous(norm));
        const bool ungated_act = activation.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR ||
            activation.kind == SSD_CPU_SINK_ACTIVATION_RELU_SQR_CLAMP;
        const int64_t rows = ungated_act ? full_experts : 1;
        GGML_ASSERT(ggml_nelements(norm) == latent * rows);
        const auto * norm_data = static_cast<const float *>(norm->data);
        activation.post_exp_norm = ungated_act ? runtime.gather_ep_rows(norm_data, latent, runtime.ep_post_norm) : norm_data;
        activation.post_exp_norm_eps = node.post_exp_norm_eps;
    }
    auto bind_bias = [&](bool enabled, int slot, int64_t rows, llama_ssd_vm_buffer<float> & scratch) -> const float * {
        if (!enabled) { return nullptr; }
        const ggml_tensor * bias = dst->src[slot];
        GGML_ASSERT(bias && bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == rows * full_experts);
        return runtime.gather_ep_rows(static_cast<const float *>(bias->data), rows, scratch);
    };
    activation.up_bias = bind_bias(node.up_bias, 5, hidden, runtime.ep_up_bias);
    activation.gate_bias = bind_bias(node.gate_bias, 6, hidden, runtime.ep_gate_bias);
    activation.down_bias = bind_bias(node.down_bias, 7, latent, runtime.ep_down_bias);
    const bool has_scales = node.up_scale || node.gate_scale || node.down_scale;
    if (has_scales) {
        const ggml_tensor * scales = dst->src[8];
        const int n_cols = int(node.up_scale) + int(node.gate_scale && !node.merged_gate_up_scale) + int(node.down_scale);
        GGML_ASSERT(scales && scales->type == GGML_TYPE_F32 && ggml_is_contiguous(scales));
        GGML_ASSERT(ggml_nelements(scales) == full_experts * n_cols);
        const auto * base = static_cast<const float *>(scales->data);
        const float * col_base = base;
        int64_t col_stride = full_experts;
        if (runtime.ep_size > 1) {
            GGML_ASSERT(runtime.ep_scales.capacity() >= size_t(local_experts) * size_t(n_cols));
            for (int c = 0; c < n_cols; ++c) {
                for (int64_t e = 0; e < local_experts; ++e) {
                    const int64_t global_e = e * runtime.ep_size + runtime.ep_rank;
                    runtime.ep_scales[size_t(c) * size_t(local_experts) + size_t(e)] =
                        base[size_t(c) * size_t(full_experts) + size_t(global_e)];
                }
            }
            col_base = runtime.ep_scales.data();
            col_stride = local_experts;
        }
        int col = 0;
        if (node.up_scale) {
            activation.up_scale = col_base + size_t(col++) * size_t(col_stride);
        }
        if (node.gate_scale) {
            activation.gate_scale = node.merged_gate_up_scale
                ? activation.up_scale
                : col_base + size_t(col++) * size_t(col_stride);
        }
        if (node.down_scale) {
            activation.down_scale = col_base + size_t(col++) * size_t(col_stride);
        }
    }
    const bool has_bias = node.up_bias || node.gate_bias || node.down_bias;
    const bool situ = node.activation.kind == SSD_CPU_SINK_ACTIVATION_SITU &&
        !node.activation.weight_before_ffn && !node.post_exp_norm && !has_bias && !has_scales;
    if (node.prefill) {
        // the next layer's predicted experts for every token, for the sink's read-ahead
        if (const ggml_tensor * hint = dst->src[4]; hint && runtime.prefill_hint) {
            GGML_ASSERT(hint->type == GGML_TYPE_I32 && ggml_is_contiguous(hint) && hint->ne[1] == ntokens);
            runtime.prefill_hint(runtime.sink, node.layer + 1, runtime.routes(hint, runtime.ep_hint), ntokens,
                static_cast<int>(hint->ne[0]));
        }
        runtime.prefill.initialize(node.cpu_reg, runtime.sink);
        ok = runtime.prefill.run_activation(runtime.prefill.context, node.layer,
            static_cast<const float *>(input->data), selected,
            static_cast<const float *>(weights->data), nslots, ntokens,
            &activation, result,
            &grouped_stats, error, sizeof(error));
        stats = grouped_stats.stream;
    } else {
        // A decode ubatch: one token, or a token and the draft rows it verifies, as one run of the layer, which finds or
        // reads each expert its rows select once and computes it for every row that routes to it. A run of rows takes
        // at most 256 routes (ssd_cpu_sink_run_rows): a longer draft runs as consecutive runs of rows.
        const ggml_tensor * hint = situ ? nullptr : dst->src[4];
        GGML_ASSERT(!hint || (hint->type == GGML_TYPE_I32 && ggml_is_contiguous(hint) &&
            ggml_nelements(hint) % ntokens == 0));
        const auto * in = static_cast<const float *>(input->data);
        const auto * id = selected;
        const auto * wt = static_cast<const float *>(weights->data);
        auto * out = result;
        llama_ssd_record_slot_gap_enter(runtime, node.layer, ntokens, ggml_time_us());
        const int per_run = ntokens == 1 ? 1 : std::max(1, 256 / std::max(1, nslots));
        ok = true;
        for (int row = 0; row < ntokens && ok; row += per_run) {
            const int rows = std::min(per_run, ntokens - row);
            // The next layer's predicted experts, for the sink's prefetch, before the last run only: a run drops the
            // prefetches of layers other than its own. Every row's, likeliest first in each row, without repeats.
            if (hint && runtime.prefetch_hint && row + rows == ntokens) {
                llama_ssd_hand_hint(runtime, node.layer, hint, ntokens);
            }
            ssd_cpu_sink_stats row_stats = {};
            const size_t in_offset = size_t(row) * size_t(latent);
            const size_t slot_offset = size_t(row) * size_t(nslots);
            if (rows > 1) {
                // ssd_cpu_sink_run's activation for a SiTU node
                ssd_cpu_sink_activation rows_activation = activation;
                if (situ) {
                    rows_activation = {};
                    rows_activation.kind = SSD_CPU_SINK_ACTIVATION_SITU;
                    rows_activation.situ_beta = node.situ_beta;
                    rows_activation.situ_linear_beta = node.situ_linear_beta;
                }
                ok = runtime.run_rows(runtime.sink, node.layer, in + in_offset, id + slot_offset, wt + slot_offset, nslots,
                    rows, &rows_activation, out + in_offset, &row_stats, error, sizeof(error));
            } else {
                ok = situ ?
                    runtime.run(runtime.sink, node.layer, in + in_offset, id + slot_offset, wt + slot_offset, nslots,
                        node.situ_beta, node.situ_linear_beta, out + in_offset, &row_stats, error, sizeof(error)) :
                    runtime.run_activation(runtime.sink, node.layer, in + in_offset, id + slot_offset, wt + slot_offset,
                        nslots, &activation, out + in_offset, &row_stats, error, sizeof(error));
            }
            llama_ssd_add_row_stats(stats, row_stats);
        }
        if (ok) { llama_ssd_record_slot_gap_exit(runtime, node.layer, false, ntokens, ggml_time_us()); }
    }
    if (!ok) {
        GGML_ABORT("CPU sink layer=%d failed: %s read_errors=%" PRIu64
            " fallback_count=%" PRIu64 "; output discarded", node.layer, error,
            stats.read_errors, stats.fallback_count);
    }
    runtime.calls++;
    runtime.read_requests += stats.read_requests;
    runtime.read_bytes += stats.read_bytes;
    runtime.read_errors += stats.read_errors;
    runtime.fallback_count += stats.fallback_count;
    runtime.total_us += stats.total_us;
    if (node.prefill && runtime.services.events) {
        const auto published = runtime.services.events->event("ssd.prefill.layer",
            "{\"layer\":" + std::to_string(node.layer) + ",\"n_tokens\":" + std::to_string(ntokens) +
            ",\"gpu_device\":" + std::to_string(runtime.services.gpu ? runtime.services.gpu_device : -1) +
            ",\"gpu_routes\":" + std::to_string(grouped_stats.gpu_routes + grouped_stats.gpu_transient_routes +
                grouped_stats.gpu_ssd_transient_routes) +
            ",\"read_bytes\":" + std::to_string(grouped_stats.ssd_bytes) + "}");
        if (!published) { GGML_ABORT("prefill telemetry failed after layer drain: %s", published.error.c_str()); }
    }
    if (runtime.calls == 1 || (runtime.services.debug && runtime.services.debug->trace)) {
        if (node.prefill) {
            GGML_LOG_INFO(
                "[ssd_cpu_prefill_layer] layer=%d n_tokens=%d slots=%d unique_experts=%" PRIu64
                " routed_slots=%" PRIu64 " expert_token_pairs=%" PRIu64 " max_group_tokens=%" PRIu64
                " workspace_bytes=%" PRIu64 " gpu_experts=%" PRIu64 " gpu_routes=%" PRIu64
                " gpu_transient_experts=%" PRIu64 " gpu_transient_routes=%" PRIu64
                " gpu_transient_upload_bytes=%" PRIu64 " gpu_transient_upload_us=%.3f gpu_worker_us=%.3f"
                " gpu_ssd_transient_candidates=%" PRIu64 " gpu_ssd_transient_experts=%" PRIu64
                " gpu_ssd_transient_routes=%" PRIu64 " gpu_ssd_transient_upload_bytes=%" PRIu64
                " gpu_ssd_transient_upload_us=%.3f"
                " ram_experts=%" PRIu64 " ram_routes=%" PRIu64 " ram_bytes=%" PRIu64
                " ssd_experts=%" PRIu64 " ssd_routes=%" PRIu64 " ssd_bytes=%" PRIu64 "\n",
                node.layer, ntokens, nslots, stats.experts, grouped_stats.routed_slots,
                grouped_stats.expert_token_pairs, grouped_stats.max_group_tokens, grouped_stats.workspace_bytes,
                grouped_stats.gpu_experts, grouped_stats.gpu_routes,
                grouped_stats.gpu_transient_experts, grouped_stats.gpu_transient_routes,
                grouped_stats.gpu_transient_upload_bytes, grouped_stats.gpu_transient_upload_us,
                grouped_stats.gpu_worker_us,
                grouped_stats.gpu_ssd_transient_candidates, grouped_stats.gpu_ssd_transient_experts,
                grouped_stats.gpu_ssd_transient_routes, grouped_stats.gpu_ssd_transient_upload_bytes,
                grouped_stats.gpu_ssd_transient_upload_us,
                grouped_stats.ram_experts, grouped_stats.ram_routes, grouped_stats.ram_bytes,
                grouped_stats.ssd_experts, grouped_stats.ssd_routes, grouped_stats.ssd_bytes);
        }
        GGML_LOG_INFO(
            "[ssd_cpu_sink_layer] layer=%d calls=%" PRIu64 " experts=%" PRIu64
            " reads=%" PRIu64 " bytes=%" PRIu64 " ring_bytes=%" PRIu64
            " total_us=%.0f io_us=%.0f compute_us=%.0f wait_io_us=%.0f"
            " input_quantize_us=%.0f hidden_quantize_us=%.0f up_gate_us=%.0f down_reduce_us=%.0f"
            " demand_bytes=%" PRIu64 " cache_hits=%" PRIu64 " cache_misses=%" PRIu64
            " cache_admitted=%" PRIu64 " cache_admitted_bytes=%" PRIu64 " cache_copy_us=%.0f"
            " cache_fill_read_requests=%" PRIu64 " cache_fill_read_bytes=%" PRIu64
            " ring_read_requests=%" PRIu64 " ring_read_bytes=%" PRIu64
            " fixed_read_requests=%" PRIu64 " read_completions=%" PRIu64 " pending_reads=%" PRIu64
            " cache_new_slot_bytes=%" PRIu64
            " read_errors=%" PRIu64 " fallback_count=%" PRIu64 "\n",
            node.layer, runtime.calls, stats.experts, stats.read_requests,
            stats.read_bytes, stats.ring_bytes, stats.total_us, stats.io_us,
            stats.compute_us, stats.wait_io_us, stats.input_quantize_us, stats.hidden_quantize_us,
            stats.up_gate_us, stats.down_reduce_us, stats.demand_bytes, stats.cache_hits, stats.cache_misses,
            stats.cache_admitted, stats.cache_admitted_bytes, stats.cache_copy_us,
            stats.cache_fill_read_requests, stats.cache_fill_read_bytes, stats.ring_read_requests, stats.ring_read_bytes,
            stats.fixed_read_requests, stats.read_completions, stats.pending_reads, stats.cache_new_slot_bytes,
            stats.read_errors, stats.fallback_count);
    }
}

// The graph's existing CPU workers form one team per EP rank, including each
// rank's CPU miss path. In decode with a fixed cpu.decode_participants > 0,
// only the first cpu.decode_participants threads participate and are split
// across active ranks (any remaining ranks run sequentially on thread 0). Only
// the coordinators rendezvous before the graph can consume their sum.
inline void llama_ssd_cpu_sink_compute(ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto & node = *static_cast<llama_ssd_cpu_sink_node *>(userdata);
    GGML_ASSERT(node.runtime);
    auto & primary = *node.runtime;
    if (primary.ep_peers.empty()) {
        llama_ssd_cpu_sink_compute_rank(dst, ith, nth, node, primary);
        return;
    }
    const int fixed = !node.prefill ? primary.ep_decode_participants : 0;
    if (fixed > nth) {
        GGML_ABORT("cpu.decode_participants=%d exceeds the call's %d threads", fixed, nth);
    }
    const int pool_nth = fixed > 0 ? fixed : nth;
    if (ith >= pool_nth) {
        return;
    }
    const int ep_ranks = 1 + int(primary.ep_peers.size());
    const int active = std::min(ep_ranks, pool_nth);
    const int base = pool_nth / active;
    const int rem = pool_nth % active;
    auto rank_begin = [&](int r) { return r * base + std::min(r, rem); };
    auto rank_size = [&](int r) { return base + (r < rem ? 1 : 0); };

    int my_rank = 0;
    for (int r = 0; r < active; ++r) {
        if (ith < rank_begin(r) + rank_size(r)) {
            my_rank = r;
            break;
        }
    }
    const int local_ith = ith - rank_begin(my_rank);
    const int local_nth = rank_size(my_rank);

    if (my_rank > 0) {
        auto & peer = *primary.ep_peers[size_t(my_rank - 1)];
        const auto start = ggml_time_us();
        llama_ssd_cpu_sink_compute_rank(dst, local_ith, local_nth, node, peer);
        if (local_ith == 0) {
            {
                std::lock_guard<std::mutex> lock(peer.ep_mutex);
                peer.ep_start = start;
                peer.ep_end = ggml_time_us();
                peer.ep_ready = true;
            }
            peer.ep_condition.notify_one();
        }
        return;
    }

    const auto start = ggml_time_us();
    llama_ssd_cpu_sink_compute_rank(dst, local_ith, local_nth, node, primary);
    if (local_ith != 0) { return; }
    const auto local_end = ggml_time_us();

    int64_t node_start = start;
    for (int r = 1; r < active; ++r) {
        auto & peer = *primary.ep_peers[size_t(r - 1)];
        std::unique_lock<std::mutex> lock(peer.ep_mutex);
        peer.ep_condition.wait(lock, [&] { return peer.ep_ready; });
        peer.ep_ready = false;
        node_start = std::min(node_start, peer.ep_start);
    }
    for (int r = active; r < ep_ranks; ++r) {
        auto & peer = *primary.ep_peers[size_t(r - 1)];
        peer.ep_start = ggml_time_us();
        llama_ssd_cpu_sink_compute_rank(dst, 0, 1, node, peer);
        peer.ep_end = ggml_time_us();
    }

    const auto both_ready = ggml_time_us();
    auto * result = static_cast<float *>(dst->data);
    const size_t n_out = size_t(ggml_nelements(dst));
    for (auto * peer : primary.ep_peers) {
        GGML_ASSERT(peer->ep_partial.capacity() >= n_out);
        const float * partial = peer->ep_partial.data();
        for (size_t i = 0; i < n_out; ++i) {
            result[i] += partial[i];
        }
    }
    const auto combine_end = ggml_time_us();
    {
        std::lock_guard<std::mutex> lock(primary.mutex);
        primary.ep_node_total_us += double(std::max<int64_t>(0, combine_end - node_start));
    }
    if (primary.services.events) {
        const auto & peer1 = *primary.ep_peers.front();
        const int64_t overlap = std::max<int64_t>(0, std::min(local_end, peer1.ep_end) - std::max(start, peer1.ep_start));
        const auto saved = primary.services.events->event("ssd.ep.combine",
            "{\"layer\":" + std::to_string(node.layer) + ",\"tokens\":" + std::to_string(dst->ne[1]) +
            ",\"prefill\":" + std::to_string(node.prefill) + ",\"threads\":" + std::to_string(pool_nth) +
            ",\"ep_size\":" + std::to_string(ep_ranks) +
            ",\"rank0_us\":" + std::to_string(local_end - start) + ",\"rank1_us\":" + std::to_string(peer1.ep_end - peer1.ep_start) +
            ",\"overlap_us\":" + std::to_string(overlap) + ",\"join_us\":" + std::to_string(both_ready - local_end) +
            ",\"sum_us\":" + std::to_string(combine_end - both_ready) + "}");
        if (!saved) { GGML_ABORT("expert-parallel timing: %s", saved.error.c_str()); }
    }
}
