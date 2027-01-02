// Inspect private metadata without creating workers or a GPU context.
// Real file identities exercise version rejection and RAM lease vetoes.
#include "ggml-ssd/host/expert-cache.h"
#include "test-resources.h"
#include <algorithm>
#include <stdexcept>
#include <vector>
using sink_cache = ssd::host::expert_cache;
using sink_request = ssd::host::expert_request;
// The fixture owns the vector. Detach it before cache destruction, including on assertion failure.
struct arena_guard {
    char * & arena;
    ~arena_guard() { arena = nullptr; }
};
// A hand-made cache's slots: every layer's `stride` bytes, each role `role` bytes, the entries laid out as geometry does.
static void lay_out(sink_cache & c, size_t stride, size_t role) {
    c.stride = stride;
    for (auto & l : c.layers) { l.stride = stride; std::fill(l.role_bytes, l.role_bytes + 3, role); }
    c.layout_slots();
}
// A cache whose slots a case counts to the byte: the fixture's machine has 8 GiB, of which 1 GiB and the cache's own
// committed slots are used.
struct controlled_host {
    const uint64_t * committed = nullptr;
    void attach(ssd::host::expert_cache_options & opt) {
        opt.budget.machine_used = [this] { return (1ull << 30) + (committed ? *committed : 0); };
    }
    void track(const sink_cache & c) { committed = &c.stats.committed_bytes; }
    void untrack() { committed = nullptr; }
};
int main() {
    // As llama_backend_init does: on Windows ggml_time_us divides by the timer frequency this records.
    ggml_time_init();
    try {
    int checks = 0;
    auto require = [&](bool ok, int line = __builtin_LINE()) {
        ++checks;
        if (!ok) {
            throw std::runtime_error("cache lease assertion #" + std::to_string(checks) + " at line " + std::to_string(line));
        }
    };
    const std::string path = test_resources::temp_file("ssd-cache-lease");
    const int fd = ssd::platform::open_buffered(path.c_str()); require(fd >= 0);
    ssd::host::expert_cache_options configuration;
    configuration.budget.machine_room_bytes = 8ull << 30; // the fixture's machine, whatever this one has free
    configuration.require_shared = false; configuration.cache_policy = "lru";
    sink_cache cache(configuration); sink_cache::layer layer; layer.id = 1; layer.count = 1;
    cache.layers.push_back(layer); cache.entries.resize(1); lay_out(cache, 12288, 4096);
    sink_request r; r.id = 5;
    auto & e = cache.entries[0]; e.id = 5; e.valid = e.resident = e.enabled = true;
    for (int role = 0; role < 3; ++role) {
        r.role[role] = {fd,uint64_t(role)*4096,4096}; e.source[role] = sink_cache::key(r.role[role]);
    }
    cache.stats.valid_bytes = cache.stats.committed_bytes = cache.stride;
    cache.acquire_lease(0,r); require(e.leases == 1);
    e.protected_now = true; cache.release_lease(0); require(!e.protected_now && !e.leases && e.valid);
    {
        // A read-ahead slot comes from an entry its pass is not likely to use (keep), the older one first otherwise;
        // a load-time preload takes only an empty or redundant VRAM-backup slot (never a unique entry), and none while
        // decode runs.
        sink_cache c(configuration); sink_cache::layer l; l.id = 1; l.count = 2;
        c.layers.push_back(l); c.entries.resize(2); lay_out(c, 12288, 4096); c.stats.budget_bytes = 1; c.prefill_read = true;
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        for (int i = 0; i < 2; ++i) {
            auto & x = c.entries[size_t(i)]; x.id = 5 + i; x.valid = x.resident = x.enabled = true; x.last_touch = uint64_t(i + 1);
        }
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(8 + role)*4096,4096}; }
        std::vector<uint8_t> keep(16, 0); keep[5] = 1;
        require(c.prefetch_reserve(1, 9, n.role) == 0);
        c.prefetch_done(0, c.generation, false);
        c.entries[0].id = 5; c.entries[0].valid = true; c.stats.valid_bytes += c.stride;
        require(c.prefetch_reserve(1, 9, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, true, false);
        require(c.entries[1].valid && c.entries[1].id == 9 && !c.entries[1].prefetched);
        require(c.preload_reserve(1, 11, n.role) == -1);
        c.entries[0].valid = false; c.stats.valid_bytes -= c.stride;
        c.active = true; require(c.preload_reserve(1, 11, n.role) == -1); c.active = false;
        require(c.preload_reserve(1, 11, n.role) == 0 && c.entries[0].inflight);
        c.prefetch_done(0, c.generation, false);
        // A copy of an expert the GPU tier holds (tier_held) is a backup: a read-ahead takes its slot before any other
        // entry's, even one older, and even where the pass is likely to use the expert (the tier serves it).
        c.entries[0].id = 5; c.entries[0].valid = true; c.entries[0].last_touch = 1; c.stats.valid_bytes += c.stride;
        c.entries[1].last_touch = 2;
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int i = 0; i < count; ++i) { held[i] = layer == 1 && experts[i] == 9; } };
        keep[9] = 1;
        require(c.prefetch_reserve(1, 12, n.role, &keep) == 1 && c.entries[0].valid && c.entries[1].inflight);
        c.prefetch_done(1, c.generation, false);
        // A prefill read-ahead's slot keeps its entry until a read into it is issued: one never issued comes back as it
        // was, with its bytes counted again and no eviction; an issued one evicts it once.
        c.tier_held = nullptr;
        c.entries[1].id = 6; c.entries[1].valid = true; c.entries[1].last_touch = 3; c.stats.valid_bytes += c.stride;
        const auto before = c.stats.valid_bytes, evictions = c.stats.evictions;
        sink_cache::prefetch_prior prior;
        const int slot = c.prefetch_reserve(1, 13, n.role, nullptr, &prior);
        require(slot >= 0 && prior.valid && c.entries[size_t(slot)].inflight && !c.entries[size_t(slot)].valid &&
                c.stats.evictions == evictions);
        const int32_t held = prior.id;
        c.prefetch_restore(slot, c.generation, prior);
        require(!c.entries[size_t(slot)].inflight && c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == held &&
                c.stats.valid_bytes == before && c.stats.evictions == evictions);
        require(c.prefetch_reserve(1, 13, n.role, nullptr, &prior) == slot);
        c.prefetch_issued(prior);
        c.prefetch_done(slot, c.generation, true, false);
        require(c.entries[size_t(slot)].valid && c.entries[size_t(slot)].id == 13 && c.stats.evictions == evictions + 1 &&
                c.stats.valid_bytes == before);
    }
    {
        // A slot lent to a later layer (prefetch_borrow) and never read into goes back to its own layer as it was.
        // Finished layers' unique entries appear after `costless` (empty slots and VRAM backups).
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1;
        for (int id = 1; id <= 2; ++id) { sink_cache::layer l; l.id = id; l.begin = size_t(id - 1); l.count = 1; c.layers.push_back(l); }
        c.entries.resize(2); lay_out(c, 12288, 4096);
        std::vector<char> arena(2 * c.stride); c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        auto & own = c.entries[0]; own.id = 4; own.layer_index = 0; own.valid = own.resident = own.enabled = true;
        c.entries[1].layer_index = 1; c.entries[1].resident = c.entries[1].enabled = true;
        c.entries[1].id = 7; c.entries[1].valid = true;
        c.stats.valid_bytes = 2 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(20 + role)*4096,4096}; }
        sink_cache::prefetch_prior prior;
        // Layer 1 (l.id < calling=2) is finished: unique valid slot 0 is rank 2 (after costless=0).
        const auto finished_only = c.lendable(2, 2);
        require(finished_only.order == std::vector<size_t>({ 0 }) && finished_only.costless == 0);
        // Layer 2 (l.id > calling=1) is unreached: unique valid slot 1 is never lent.
        require(c.lendable(1, 1).order.empty());
        c.tier_held = [](void *, int32_t layer_id, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) { held[k] = layer_id == 1 && experts[k] == 4; }
        };
        const auto as_backup = c.lendable(2, 2);
        require(as_backup.order == std::vector<size_t>({ 0 }) && as_backup.costless == 1);
        require(c.prefetch_borrow(0, 2, 9, n.role, &prior) == 0 && own.lent && own.layer_index == 1 && c.lent.size() == 1);
        c.prefetch_restore(0, c.generation, prior);
        require(!own.lent && c.lent.empty() && own.layer_index == 0 && own.id == 4 && own.valid &&
                c.stats.valid_bytes == 2 * c.stride && !c.stats.evictions);
        c.tier_held = nullptr;
    }
    {
        // In a global allocation each layer sees every slot. Only layer 1 has finished when layer 2 plans layer 3.
        auto shared = configuration;
        shared.cache_allocation = "global";
        sink_cache c(shared); c.prefill_read = true;
        const int32_t ids[] = { 1, 2, 3, 4 };
        const uint64_t reads[] = { 4096, 4096, 4096 };
        c.configure(4 * 12288, ids, 4, 1, reads, 16);
        require(c.geometry(1) && c.entries.size() == 4);
        std::vector<char> arena(size_t(c.offsets.back())); c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        for (size_t i = 0; i < c.entries.size(); ++i) {
            auto & x = c.entries[i];
            x.layer_index = i; x.id = int32_t(i); x.valid = x.resident = x.enabled = true;
        }
        const auto donors = c.lendable(3, 2);
        require(donors.costless == 0 && donors.order == std::vector<size_t>({ 0 }));
    }
    {
        // Four layers of two slots, the call for layer 2 planning layer 3's read-ahead: it may borrow no slot of either
        // layer, and never unique valid entries of unreached layers (layer 4). Empty slots (rank 0) and redundant VRAM
        // backups (rank 1, colder first) come in the `costless` prefix, followed by finished layer 1's coldest unique
        // entries (rank 2). A lent slot cannot be lent again.
        sink_cache c(configuration); c.prefill_read = true; c.stats.budget_bytes = 1;
        for (int id = 1; id <= 4; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(2 * (id - 1)); l.count = 2; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 12288, 4096);
        std::vector<char> arena(8 * c.stride); c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.layer_index = i / 2; x.id = int32_t(20 + i); x.valid = x.resident = x.enabled = true;
            x.last_touch = 100 - i; // a later layer's entries are older
        }
        c.entries[7].valid = false; c.entries[7].id = -1;
        c.stats.valid_bytes = 7 * c.stride;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(40 + role)*4096,4096}; }
        // Without VRAM backups: empty slot 7 is costless (1), followed by finished layer 1's colder slot 1 then 0;
        // unreached layer 4's unique valid slot 6 is never lent.
        const auto empty_and_finished = c.lendable(3, 2);
        require(empty_and_finished.order == std::vector<size_t>({ 7, 1, 0 }) && empty_and_finished.costless == 1);
        require(c.empty_slots(0) == 1 && c.empty_slots(c.stride) == 1);
        // Mark layer 1's expert 20 (slot 0, warmer) and layer 4's expert 26 (slot 6, colder) as VRAM backups, while
        // layer 1's expert 21 (slot 1) stays unique: costless prefix is {7, 6, 0} (costless=3), followed by rank-2 {1}.
        c.tier_held = [](void *, int32_t layer_id, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) {
                held[k] = (layer_id == 1 && experts[k] == 20) || (layer_id == 4 && experts[k] == 26);
            }
        };
        const auto lent = c.lendable(3, 2);
        const auto & order = lent.order;
        require(order == std::vector<size_t>({ 7, 6, 0, 1 }) && lent.costless == 3);
        for (size_t k = 0; k < lent.costless; ++k) {
            sink_cache::prefetch_prior prior;
            require(c.prefetch_borrow(order[k], 3, int32_t(30 + k), n.role, &prior) == int(order[k]));
            require(c.prefetch_borrow(order[k], 3, int32_t(40 + k), n.role, &prior) == -1);
        }
        require(c.lent.size() == 3 && c.empty_slots(0) == 3);
        const auto after_costless = c.lendable(3, 2);
        require(after_costless.order == std::vector<size_t>({ 1 }) && after_costless.costless == 0);
        require(!c.entries[1].lent && !c.entries[1].inflight && c.entries[1].valid);
        for (size_t i = 2; i < 6; ++i) { require(!c.entries[i].lent && !c.entries[i].inflight && c.entries[i].valid); }
        c.tier_held = nullptr;
    }
    {
        // A guard's shrink for room: a layer whose slots past its share are busy leaves the rest to the others' coldest
        // idle slots, and every busy slot stays.
        sink_cache c(configuration); c.partial_reclaim = true;
        for (int id = 1; id <= 2; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(4 * (id - 1)); l.count = 4; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 3 * c.page_size, c.page_size);
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i]; x.enabled = true; x.layer_index = i / 4; x.id = int32_t(i % 4); x.last_touch = i + 1;
        }
        c.stats.enabled_bytes = 8 * c.stride;
        for (size_t i = 1; i < 4; ++i) { c.entries[i].leases = 1; } // layer 1: one idle slot of four
        require(c.shrink_to(4, true, "test", false) == 4);
        require(c.entries[1].enabled && c.entries[2].enabled && c.entries[3].enabled && !c.entries[0].enabled);
        size_t second = 0;
        for (size_t i = 4; i < 8; ++i) { second += c.entries[i].enabled; }
        require(second == 1 && c.entries[7].enabled); // the coldest of layer 2 went, its warmest stayed
        // The leases leave a 3+1 split. Filling a layer's deficit when the
        // budget cannot grow would immediately undo the guard's reclaim.
        c.enable_to(4);
        require(c.enabled_slots() == 4 && c.stats.enabled_bytes == 4 * c.stride);
        c.enable_to(5);
        require(c.enabled_slots() == 5 && c.stats.enabled_bytes == 5 * c.stride);
        // a strict shrink (a phase boundary) keeps each layer to its share and refuses a busy one
        c.enable_to(8);
        c.entries[0].leases = 1;
        bool refused = false;
        try { c.shrink_to(4, false, "test", true); } catch (const std::runtime_error &) { refused = true; }
        require(refused);
    }
    {
        // A pressure reclaim must free pages on its first pass even when the
        // layer above quota has only enabled, never-committed slots.
        sink_cache c(configuration); c.partial_reclaim = true;
        for (size_t i = 0; i < 2; ++i) {
            sink_cache::layer l; l.id = int32_t(i); l.begin = i * 8; l.count = 8; c.layers.push_back(l);
        }
        c.entries.resize(16); lay_out(c, 3 * c.page_size, c.page_size);
        require(!c.map_arena());
        for (size_t i = 0; i < c.entries.size(); ++i) {
            auto & x = c.entries[i]; x.enabled = true; x.layer_index = i / 8;
            if (i < 5) { require(c.page_in(i)); x.valid = x.resident = true; }
        }
        c.stats.enabled_bytes = 16 * c.stride;
        c.stats.committed_bytes = c.stats.valid_bytes = 5 * c.stride;
        c.entries[0].leases = 1;
        c.entries[1].reserved = c.entries[2].protected_now = c.entries[3].inflight = true;
        require(c.shrink_to(15, true, "host_room", false) == 15);
        require(c.stats.released_bytes == c.stride && !c.entries[4].enabled && c.entries[4].was_released);
        require(c.stats.committed_bytes == 4 * c.stride && c.stats.valid_bytes == 4 * c.stride);
        // With no reclaimable resident left, preserve the lazy slots. A strict
        // phase boundary can still reduce the logical quota.
        require(c.shrink_to(14, true, "host_room", false) == 15 && c.stats.shrink_ops == 1);
        require(c.shrink_to(14, false, "prefill_phase", true) == 14 && c.stats.released_bytes == c.stride);
        for (size_t i = 0; i < 4; ++i) { require(c.entries[i].enabled && c.entries[i].resident); }
    }
    {
        // Layers whose experts differ in size (a quantization's mix) each get slots of their own size: a budget of two
        // slots a layer holds two of each, laid out one layer after the other, each slot's roles where its layer puts
        // them, and the bytes held count each slot's own size. A read-ahead borrows another layer's slot only when it
        // holds the borrower's expert.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        sink_cache c(uniform); c.prefill_read = true;
        const int32_t ids[] = { 1, 2 };
        const uint64_t reads[] = { 4096, 4096, 4096, 8192, 8192, 8192 };
        c.configure(2 * 12288 + 2 * 24576, ids, 2, 4, reads, 16, true);
        require(c.geometry(1) && c.entries.size() == 4 && c.stride == 24576);
        require(c.layers[0].stride == 12288 && c.layers[1].stride == 24576 && c.layers[1].begin == 2 && c.layers[1].count == 2);
        require(c.offsets == std::vector<uint64_t>({ 0, 12288, 24576, 49152, 73728 }) && c.stats.capacity_bytes == 73728);
        std::vector<char> arena(size_t(c.offsets.back())); c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        c.entries[2].layer_index = 1;
        require(c.data(2, 2) == arena.data() + 24576 + 2 * 8192 && c.data(1, 1) == arena.data() + 12288 + 4096);
        for (size_t i = 0; i < 4; ++i) {
            auto & x = c.entries[i]; x.layer_index = i / 2; x.id = int32_t(i); x.valid = x.resident = x.enabled = true;
        }
        c.stats.valid_bytes = 73728;
        sink_request n; n.id = 9;
        for (int role = 0; role < 3; ++role) { n.role[role] = {fd,uint64_t(60 + role)*4096,4096}; }
        // Layer 1 (S, id 1) calling for layer 1: unreached layer 2 (2S, id 2 > 1) is never lent unless a backup;
        // layer 2 (2S, id 2) cannot borrow smaller S-stride slots from finished layer 1 (id 1).
        require(c.lendable(1, 1).order.empty() && c.lendable(2, 2).order.empty());
        c.tier_held = [](void *, int32_t layer_id, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) {
                held[k] = (layer_id == 1 && experts[k] == 1) || (layer_id == 2 && experts[k] == 3);
            }
        };
        require(c.lendable(1, 1).order == std::vector<size_t>({ 3 }) && c.lendable(1, 1).costless == 1 &&
                c.lendable(2, 2).order.empty());
        require(c.prefetch_borrow(0, 2, 9, n.role) == -1);
        sink_cache::prefetch_prior prior;
        require(c.prefetch_borrow(3, 1, 9, n.role, &prior) == 3 && c.entries[3].layer_index == 0 &&
                c.stats.valid_bytes == 73728 - 24576);
        require(c.data(3, 1) == arena.data() + 49152 + 4096);
        c.prefetch_restore(3, c.generation, prior);
        require(c.entries[3].layer_index == 1 && c.stats.valid_bytes == 73728);
        c.tier_held = nullptr;
        // one slot of each more does not fit: the budget's slots are four
        sink_cache d(uniform);
        d.configure(2 * 12288 + 2 * 24576 + 24575, ids, 2, 4, reads, 16, true);
        require(d.geometry(1) && d.entries.size() == 5 && d.layers[0].count == 3 && d.layers[1].count == 2 &&
                d.stats.capacity_bytes == 3 * 12288 + 2 * 24576);
    }
    {
        // Mixed-stride tie-break in lendable(): when allocation != global, a borrower of stride S receives compatible
        // S-stride empty/backup slots ahead of 2S-stride slots even when the 2S-stride layer has lower slot indices
        // or older backup entries, preserving larger-stride empty slots for larger-stride layers.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        sink_cache c(uniform); c.prefill_read = true;
        // Layer 1 (borrower): S; Layer 2 (lower indices): 2S; Layer 3 (higher indices): S; Layer 4 (calling): S.
        const int32_t ids[] = { 1, 2, 3, 4 };
        const uint64_t reads[] = {
            4096, 4096, 4096,
            8192, 8192, 8192,
            4096, 4096, 4096,
            4096, 4096, 4096,
        };
        c.configure(6 * 12288 + 2 * 24576, ids, 4, 4, reads, 16, true);
        require(c.geometry(1) && c.entries.size() == 8 &&
                c.layers[0].stride == 12288 && c.layers[1].stride == 24576 &&
                c.layers[2].stride == 12288 && c.layers[3].stride == 12288);
        std::vector<char> arena(size_t(c.offsets.back())); c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i]; x.layer_index = i / 2; x.enabled = true; x.resident = true; x.valid = false; x.id = -1;
        }
        // All donor slots empty: layer 3 (S, slots 4, 5) must precede layer 2 (2S, slots 2, 3).
        const auto empty_tie = c.lendable(1, 4);
        require(empty_tie.order == std::vector<size_t>({ 4, 5, 2, 3 }));
        // Larger-stride borrower (layer 2, 2S) cannot borrow smaller S-stride slots from layers 1 or 3.
        require(c.lendable(2, 4).order.empty());
        // Mixed rank 0 (empty), rank 1 (VRAM backup), and rank 2 (finished unique valid): empty 2S slot 2 beats
        // rank 1, then S-stride backup slot 4 (newer last_touch=10) beats 2S-stride backup slot 3 (older last_touch=1)
        // in the costless prefix (costless=3), followed by finished layer 3's unique valid slot 5 at rank 2.
        c.entries[3].valid = true; c.entries[3].id = 30; c.entries[3].last_touch = 1;
        c.entries[4].valid = true; c.entries[4].id = 40; c.entries[4].last_touch = 10;
        c.entries[5].valid = true; c.entries[5].id = 41; c.entries[5].last_touch = 2;
        c.tier_held = [](void *, int32_t layer_id, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) {
                held[k] = (layer_id == 2 && experts[k] == 30) || (layer_id == 3 && experts[k] == 40);
            }
        };
        const auto mixed_tie = c.lendable(1, 4);
        require(mixed_tie.order == std::vector<size_t>({ 2, 4, 3, 5 }) && mixed_tie.costless == 3);
        c.tier_held = nullptr;
        // Mixed-stride rank 2 preference: when a later layer in the pass needs 2S (layer 5), planning layer 4 (S) from
        // calling layer 3 prefers finished 2S donor layer 1 over colder finished S donor layer 2, so one shared 2S
        // empty pool serves both S and 2S remaining layers.
        {
            const int32_t ids5[] = { 1, 2, 3, 4, 5 };
            const uint64_t reads5[] = {
                8192, 8192, 8192, // layer 1 (finished): 2S
                4096, 4096, 4096, // layer 2 (finished): S
                4096, 4096, 4096, // layer 3 (calling): S
                4096, 4096, 4096, // layer 4 (borrower): S
                8192, 8192, 8192, // layer 5 (future): 2S
            };
            sink_cache m(uniform); m.prefill_read = true;
            m.configure(3 * 12288 + 2 * 24576, ids5, 5, 4, reads5, 16, true);
            require(m.geometry(1) && m.entries.size() == 5 &&
                    m.layers[0].stride == 24576 && m.layers[1].stride == 12288 && m.layers[4].stride == 24576);
            std::vector<char> marena(size_t(m.offsets.back())); m.arena = marena.data();
            arena_guard clear_marena{ m.arena };
            for (size_t i = 0; i < 5; ++i) {
                auto & x = m.entries[i]; x.layer_index = i; x.id = int32_t(10 + i); x.enabled = x.resident = x.valid = true;
            }
            m.entries[0].last_touch = 50; // layer 1 (2S) warmer
            m.entries[1].last_touch = 1;  // layer 2 (S) colder
            const auto r2 = m.lendable(4, 3);
            require(r2.costless == 0 && r2.order == std::vector<size_t>({ 0, 1 }));
            require(m.empty_slots(0) == 0 && m.empty_slots(24576) == 0);
            m.entries[1].valid = false; m.entries[1].id = -1; // one S-stride empty slot
            require(m.empty_slots(0) == 1 && m.empty_slots(12288) == 1 && m.empty_slots(24576) == 0);
            // With layer 5 reduced to S, S-stride donors cover all remaining layers and precede larger 2S donors.
            m.layers[4].stride = 12288;
            m.entries[1].valid = true; m.entries[1].id = 11;
            const auto r2_small = m.lendable(4, 3);
            require(r2_small.costless == 0 && r2_small.order == std::vector<size_t>({ 1, 0 }));
        }
    }
    {
        // shrink_to() must protect handed-over lent slots (lent=true, inflight=false, valid=true, leases=0) from
        // guard reclaims and strict phase shrinks until return_borrowed() hands them back.
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_prefill_read = true;
        opt.cache_partial_reclaim = true;
        sink_cache c(opt);
        for (int id = 1; id <= 2; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(2 * (id - 1)); l.count = 2; c.layers.push_back(l);
        }
        c.entries.resize(4);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = sink_cache::auto_budget;
        require(!c.map_arena());
        require(c.commit_slots(0, 4));
        for (size_t i = 0; i < 4; ++i) {
            auto & x = c.entries[i];
            x.layer_index = i / 2; x.enabled = true; x.resident = true;
            if (i > 0) { x.valid = true; x.id = int32_t(10 + i); x.last_touch = 10 + i; }
        }
        c.stats.enabled_bytes = c.stats.committed_bytes = 4 * c.stride;
        c.stats.valid_bytes = 3 * c.stride;
        sink_request n; n.id = 99;
        for (int role = 0; role < 3; ++role) {
            n.role[role] = { fd, uint64_t(70 + role) * c.page_size, c.page_size, 0, 0, {} };
        }
        require(c.prefetch_borrow(0, 2, 99, n.role) == 0 && c.entries[0].lent && c.entries[0].inflight);
        // Simulate lookahead_handover(2): inflight clears while lent stays true and valid=true before prepare_prefill_read.
        c.prefetch_done(0, c.generation, true, false);
        c.entries[0].last_touch = 0; // coldest slot: without !e.lent it would be discarded first
        require(c.entries[0].lent && !c.entries[0].inflight && c.entries[0].valid && !c.entries[0].leases);
        // Even if tier_held marks expert 99 as a backup, guard_reclaim shrink_to must skip the lent slot.
        c.tier_held = [](void *, int32_t layer_id, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) { held[k] = layer_id == 2 && experts[k] == 99; }
        };
        require(c.shrink_to(1, true, "prefill_headroom", false) == 1);
        require(c.entries[0].enabled && c.entries[0].resident && c.entries[0].valid && c.entries[0].lent &&
                c.lent == std::vector<size_t>({ 0 }));
        require(!c.entries[1].enabled && !c.entries[2].enabled && !c.entries[3].enabled);
        require(c.shrink_to(0, true, "prefill_headroom", false) == 1);
        require(c.entries[0].enabled && c.entries[0].resident && c.entries[0].valid && c.entries[0].lent &&
                c.lent == std::vector<size_t>({ 0 }));
        bool strict_refused = false;
        try { c.shrink_to(0, false, "prefill_phase", true); } catch (const std::runtime_error &) { strict_refused = true; }
        require(strict_refused && c.entries[0].enabled && c.entries[0].lent);
        // Homing the donor must also leave the handed-over slot with the borrower.
        const int32_t donor = 1;
        c.set_homed_layers(&donor, 1);
        require(c.layers[0].homed && c.entries[0].enabled && c.entries[0].resident && c.entries[0].lent);
        require(c.entries[0].valid && c.entries[0].layer_index == 1 && c.entries[0].id == 99 &&
                c.stats.valid_bytes == c.stride && c.stats.committed_bytes == c.stride);
        // Once returned, the slot is idle again and can be reclaimed cleanly.
        c.return_borrowed(-1);
        require(c.lent.empty() && !c.entries[0].lent && !c.entries[0].valid);
        require(c.shrink_to(0, true, "prefill_headroom", false) == 0 && !c.entries[0].enabled);
        c.tier_held = nullptr;
        c.release();
    }
    {
        // Shared-arena page_tables() and slot_page_tables() accuracy:
        // a 32 GiB contiguous arena must estimate ~64 MiB on 4 KiB pages (~16 MiB on 16 KiB pages),
        // never charging all upper page-table levels per individual slot (~1.46 GiB overcount).
        sink_cache c(configuration);
        const uint64_t arena_bytes = 32ull * 1024 * 1024 * 1024;
        const uint64_t ptes_per_page = c.page_size / sizeof(uint64_t);
        const uint64_t expected_leaf = sink_cache::ceil_div(arena_bytes, c.page_size * ptes_per_page) * c.page_size;
        const uint64_t pt = c.page_tables(arena_bytes);
        require(pt >= expected_leaf && pt <= expected_leaf + (expected_leaf / 64) + 16 * c.page_size);
        const uint64_t slot_sz = 3355443ull; // ~3.2 MiB expert slot
        const uint64_t per_slot = c.slot_page_tables(c.slot_payload_bytes(slot_sz));
        const uint64_t sum_10k = 10000ull * per_slot;
        require(per_slot > 0 && sum_10k < pt * 2 && c.slot_cost(slot_sz) < c.slot_payload_bytes(slot_sz) + (slot_sz / 100));
    }
    {
        // Homed-layer exclusion: when layers 0..39 are natively homed on GPU, 100% of cache
        // capacity concentrates on unheld layer 40; evicting layer 39 automatically re-enables
        // layer 39 and rebalances enabled slots without dropping the arena.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        uniform.cache_keep = true;
        uniform.cache_partial_reclaim = true;
        sink_cache c(uniform);
        const int n_layers = 41;
        std::vector<int32_t> layer_ids(n_layers);
        std::vector<uint64_t> layer_reads(size_t(n_layers) * 3, c.page_size);
        for (int i = 0; i < n_layers; ++i) { layer_ids[size_t(i)] = i; }
        c.configure(sink_cache::auto_budget, layer_ids.data(), n_layers, 16, layer_reads.data(), 64, true);
        std::vector<int32_t> homed40(40);
        for (int i = 0; i < 40; ++i) { homed40[size_t(i)] = i; }
        c.set_homed_layers(homed40.data(), homed40.size());
        require(c.active_layers() == 1 && c.active_slot_limit() == 16);
        const auto assigned = c.assign(12);
        for (int i = 0; i < 40; ++i) { require(assigned[size_t(i)] == 0); }
        require(assigned[40] == 12);

        // Manually build a room-sized layout (16 virtual slots per layer) and test enable_to / shrink_to / rebalance.
        c.entries.resize(size_t(n_layers) * 16);
        for (int i = 0; i < n_layers; ++i) {
            c.layers[size_t(i)].begin = size_t(i) * 16;
            c.layers[size_t(i)].count = 16;
            for (size_t k = 0; k < 16; ++k) {
                c.entries[size_t(i) * 16 + k].layer_index = size_t(i);
            }
        }
        lay_out(c, 3 * c.page_size, c.page_size);
        c.enable_to(12);
        require(c.enabled_slots() == 12);
        for (int i = 0; i < 40; ++i) {
            for (size_t k = 0; k < 16; ++k) { require(!c.entries[size_t(i) * 16 + k].enabled); }
        }
        size_t l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) { l40_enabled += c.entries[40 * 16 + k].enabled; }
        require(l40_enabled == 12);

        // Evict layer 39 from homes -> layers 39 & 40 both active, 12 enabled slots rebalance to 6 + 6.
        std::vector<int32_t> homed39(39);
        for (int i = 0; i < 39; ++i) { homed39[size_t(i)] = i; }
        c.set_homed_layers(homed39.data(), homed39.size());
        require(c.active_layers() == 2 && c.enabled_slots() == 12);
        size_t l39_enabled = 0; l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) {
            l39_enabled += c.entries[39 * 16 + k].enabled;
            l40_enabled += c.entries[40 * 16 + k].enabled;
        }
        require(l39_enabled == 6 && l40_enabled == 6);

        // Shrink to 8 -> 4 + 4 across active layers 39 & 40, still 0 on homed 0..38.
        require(c.shrink_to(8, true, "test_homed", false) == 8);
        l39_enabled = 0; l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) {
            l39_enabled += c.entries[39 * 16 + k].enabled;
            l40_enabled += c.entries[40 * 16 + k].enabled;
        }
        require(l39_enabled == 4 && l40_enabled == 4);

        // Re-home layer 39 -> layer 39 slots disabled cleanly, layer 40 untouched.
        c.set_homed_layers(homed40.data(), homed40.size());
        l39_enabled = 0; l40_enabled = 0;
        for (size_t k = 0; k < 16; ++k) {
            l39_enabled += c.entries[39 * 16 + k].enabled;
            l40_enabled += c.entries[40 * 16 + k].enabled;
        }
        require(l39_enabled == 0 && l40_enabled == 4 && c.enabled_slots() == 4);

        // Home all 41 layers -> 0 active layers, 0 enabled slots.
        c.set_homed_layers(layer_ids.data(), layer_ids.size());
        require(c.active_layers() == 0 && c.active_slot_limit() == 0 && c.enabled_slots() == 0);
    }
    {
        // Backup-first shrink_to():
        // (a) Strict per-layer shrink evicts redundant VRAM backups ahead of colder unique RAM-only entries.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        uniform.cache_keep = true;
        uniform.cache_partial_reclaim = true;
        sink_cache c(uniform);
        for (int id = 1; id <= 2; ++id) {
            sink_cache::layer l; l.id = id; l.begin = size_t(4 * (id - 1)); l.count = 4; c.layers.push_back(l);
        }
        c.entries.resize(8); lay_out(c, 3 * c.page_size, c.page_size);
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.enabled = true; x.valid = true; x.resident = false;
            x.layer_index = i / 4; x.id = int32_t(10 + i);
            x.last_touch = i + 1; // higher index = warmer
        }
        c.stats.enabled_bytes = c.stats.valid_bytes = 8 * c.stride;
        // Mark the warmest slots of layer 1 (id 12, 13 -> slots 2, 3) and layer 2 (id 17 -> slot 7) as VRAM backups.
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) {
                held[k] = (layer == 1 && (experts[k] == 12 || experts[k] == 13)) || (layer == 2 && experts[k] == 17);
            }
        };
        require(c.shrink_to(4, false, "test_backup_strict", true) == 4);
        // Layer 1 dropped its 2 backups (slots 2, 3), preserving colder unique slots 0, 1.
        require(c.entries[0].enabled && c.entries[1].enabled && !c.entries[2].enabled && !c.entries[3].enabled);
        // Layer 2 dropped its 1 backup (slot 7) plus its coldest unique slot (slot 4), preserving slots 5, 6.
        require(!c.entries[4].enabled && c.entries[5].enabled && c.entries[6].enabled && !c.entries[7].enabled);

        // (b) Non-strict guard_reclaim sheds redundant VRAM backups cross-layer before touching ANY unique slot.
        for (size_t i = 0; i < 8; ++i) {
            auto & x = c.entries[i];
            x.enabled = true; x.valid = true; x.resident = false;
            x.layer_index = i / 4; x.id = int32_t(10 + i);
            x.last_touch = i + 1;
        }
        c.stats.enabled_bytes = c.stats.valid_bytes = 8 * c.stride;
        // Layer 1 has 3 backups (ids 11, 12, 13); layer 2 has 0 backups (all 4 unique!).
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) {
                held[k] = layer == 1 && experts[k] >= 11 && experts[k] <= 13;
            }
        };
        require(c.shrink_to(5, true, "test_backup_cross_layer", false) == 5);
        require(c.entries[0].enabled && !c.entries[1].enabled && !c.entries[2].enabled && !c.entries[3].enabled);
        for (size_t i = 4; i < 8; ++i) { require(c.entries[i].enabled && c.entries[i].valid); }
        c.tier_held = nullptr;
    }
    {
        // holds_retained(), demote_from_tier() with non-4KiB GGUF data_offset alignment, failure cleanup,
        // and replace_idle_slot() swap-on-promote.
        ssd::host::expert_cache_options uniform = configuration;
        uniform.cache_allocation = "uniform";
        uniform.cache_keep = true;
        sink_cache c(uniform);
        sink_cache::layer l; l.id = 3; l.begin = 0; l.count = 2;
        c.layers.push_back(l);
        c.entries.resize(2);
        const size_t role_sz = 2 * c.page_size; // 8 KiB per role so unaligned offset + payload fits
        lay_out(c, 3 * role_sz, role_sz);
        std::vector<char> arena(2 * c.stride, 0);
        c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        c.stats.budget_bytes = c.stride * 2;
        c.stats.enabled_bytes = c.stats.committed_bytes = c.stride * 2;
        for (size_t i = 0; i < 2; ++i) {
            auto & x = c.entries[i];
            x.enabled = true; x.resident = true; x.valid = true; x.layer_index = 0;
            x.id = int32_t(i); x.last_touch = i + 1;
        }
        c.stats.valid_bytes = 2 * c.stride;
        // Inactive prefill phase: holds() is false, holds_retained() sees kept valid entries!
        c.active = false;
        require(!c.holds(3, 0) && c.holds_retained(3, 0) && !c.holds_retained(3, 9));
        c.keep_across_requests = false;
        require(!c.holds_retained(3, 0));
        c.keep_across_requests = true;

        ssd_vram_request victim = {};
        victim.layer = 3; victim.expert = 9;
        // Unaligned logical offset (mod 4096 = 128) tests exact ssd_expert_read_of data_offset placement!
        const size_t payload_n = 512;
        const size_t unaligned_off = 128;
        for (int r = 0; r < 3; ++r) {
            victim.role[r] = { 1, 7, 1000000, uint64_t(4096 * (r + 1) + unaligned_off), payload_n, 1, 2, 3, 4, 0 };
        }
        // Without any backup or empty slot, demote_from_tier must refuse to touch unique RAM-only slots.
        bool copied = false;
        require(!c.demote_from_tier(victim, false, [&](void *, void *, void *) { copied = true; return true; }));
        require(!copied && c.holds_retained(3, 0) && c.holds_retained(3, 1));

        // Mark expert 1 (slot 1) as a redundant VRAM backup, but exclude expert 1 -> still refused.
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int k = 0; k < count; ++k) { held[k] = layer == 3 && experts[k] == 1; }
        };
        const int32_t excl[1] = { 1 };
        require(!c.demote_from_tier(victim, false, [&](void *, void *, void *) { copied = true; return true; }, 3, excl, 1));
        require(!copied);

        // Failed D2H into backup slot 1 must leave slot 1 cleanly empty (never restoring potentially corrupted bytes).
        require(!c.demote_from_tier(victim, false, [&](void * u, void *, void *) {
            std::memset(u, 0xee, payload_n); return false;
        }));
        require(!c.entries[1].valid && !c.entries[1].inflight && c.entries[0].valid && c.stats.valid_bytes == c.stride);

        // Succeeding D2H lands into now-empty resident slot 1 at exact data_offset = 128 for each role.
        require(c.demote_from_tier(victim, false, [&](void * u, void * g, void * d) {
            std::memset(u, 0x11, payload_n);
            std::memset(g, 0x22, payload_n);
            std::memset(d, 0x33, payload_n);
            return true;
        }));
        require(c.entries[1].valid && c.entries[1].id == 9 && c.holds_retained(3, 9) && c.stats.valid_bytes == 2 * c.stride);
        require(static_cast<unsigned char>(c.data(1, 0)[unaligned_off]) == 0x11 &&
                static_cast<unsigned char>(c.data(1, 0)[0]) == 0x00 &&
                static_cast<unsigned char>(c.data(1, 1)[unaligned_off]) == 0x22 &&
                static_cast<unsigned char>(c.data(1, 2)[unaligned_off]) == 0x33);

        // Already in RAM -> skip redundant demotion.
        copied = false;
        require(!c.demote_from_tier(victim, false, [&](void *, void *, void *) { copied = true; return true; }));
        require(!copied);

        // replace_idle_slot() swap-on-promote: rejects while leased/protected, succeeds once idle (payload_align_zero=true).
        ssd_vram_request victim2 = victim;
        victim2.expert = 14;
        std::vector<char> s0(payload_n, 0x44), s1(payload_n, 0x55), s2(payload_n, 0x66);
        const void * src[3] = { s0.data(), s1.data(), s2.data() };
        c.entries[0].leases = 1;
        require(!c.replace_idle_slot(0, 0, victim2, true, src));
        c.entries[0].leases = 0;
        c.entries[0].protected_now = true;
        require(!c.replace_idle_slot(0, 0, victim2, true, src));
        c.entries[0].protected_now = false;
        require(c.replace_idle_slot(0, 0, victim2, true, src));
        require(c.entries[0].valid && c.entries[0].id == 14 && c.stats.valid_bytes == 2 * c.stride &&
                static_cast<unsigned char>(c.data(0, 0)[0]) == 0x44 &&
                static_cast<unsigned char>(c.data(0, 1)[0]) == 0x55 &&
                static_cast<unsigned char>(c.data(0, 2)[0]) == 0x66);
        // Split async demote lifecycle: begin_demote reserves inflight slot; end_demote(false) rolls back;
        // end_demote(true) publishes and guards against duplicates if the expert entered another slot meanwhile.
        c.tier_held = [](void *, int32_t layer, const int32_t * ids, int n, uint8_t * out) {
            for (int i = 0; i < n; ++i) { out[i] = (layer == 3 && (ids[i] == 14 || ids[i] == 9)) ? 1 : 0; }
        };
        ssd_vram_request victim3 = victim;
        victim3.expert = 21;
        sink_cache::demote_reservation res;
        void * dst3[3] = {};
        require(c.begin_demote(victim3, true, res, dst3) && res.slot >= 0);
        require(c.entries[size_t(res.slot)].inflight && !c.entries[size_t(res.slot)].valid);
        require(!c.end_demote(res, false));
        require(!c.entries[size_t(res.slot)].inflight && !c.entries[size_t(res.slot)].valid);
        require(c.begin_demote(victim3, true, res, dst3));
        std::memset(dst3[0], 0x77, payload_n);
        std::memset(dst3[1], 0x88, payload_n);
        std::memset(dst3[2], 0x99, payload_n);
        require(c.end_demote(res, true) && c.holds_retained(3, 21) &&
                static_cast<unsigned char>(c.data(res.slot, 0)[0]) == 0x77 &&
                static_cast<unsigned char>(c.data(res.slot, 1)[0]) == 0x88 &&
                static_cast<unsigned char>(c.data(res.slot, 2)[0]) == 0x99);
        // Duplicate guard: if victim4 enters another valid slot before end_demote(true), end_demote refuses duplicate.
        ssd_vram_request victim4 = victim;
        victim4.expert = 22;
        c.tier_held = [](void *, int32_t layer, const int32_t * ids, int n, uint8_t * out) {
            for (int i = 0; i < n; ++i) { out[i] = (layer == 3 && ids[i] == 21) ? 1 : 0; }
        };
        require(c.begin_demote(victim4, true, res, dst3));
        const int other = res.slot == 0 ? 1 : 0;
        c.entries[size_t(other)].valid = true;
        c.entries[size_t(other)].id = 22;
        require(!c.end_demote(res, true) && !c.entries[size_t(res.slot)].valid && !c.entries[size_t(res.slot)].inflight);
        c.tier_held = nullptr;
    }
    {
        // count_decay2 half-life = 16.0: decays to 0.5 after 16 steps (preserving multi-token heat),
        // and still decays 2 consecutive hits below 1.0 after 30 skipped steps (policy_decay_forgets_old_heat).
        ssd::host::expert_cache_options dec = configuration;
        dec.cache_policy = "count_decay2";
        sink_cache c(dec);
        sink_cache::layer l; l.id = 1; l.count = 1;
        l.count_frequency[7] = 1.0; l.count_step = 1;
        c.layers.push_back(l);
        c.age_steps = 17; // +16 tokens -> exact 0.5
        const double at16 = c.score(0, 7).second;
        require(std::fabs(at16 - 0.5) < 1e-9);
        c.layers[0].count_frequency[7] = 1.0 + std::exp2(-1.0 / sink_cache::count_decay_half_life);
        c.layers[0].count_step = 2;
        c.age_steps = 32; // +30 tokens -> < 1.0
        require(c.score(0, 7).second < 1.0);
    }
    {
        // Shared grouped-prefill admission lifecycle (reserve_mode::protect_unique + prefetch_done):
        // - duplicate suppression compares all three source_keys (same expert with a different role offset is admitted);
        // - takes resident empty first, then redundant VRAM backup (tier_held), never evicting unique valid entries;
        // - direct publish updates cache_admitted stats, copy publish updates valid_bytes only, cancel clears inflight.
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_prefill_read = true;
        opt.cache_prefill_admit = true;
        opt.cache_partial_reclaim = true;
        sink_cache c(opt);
        sink_cache::layer l; l.id = 1; l.count = 3;
        c.layers.push_back(l);
        c.entries.resize(3);
        lay_out(c, 12288, 4096);
        c.stats.budget_bytes = 3 * c.stride;
        std::vector<char> arena(3 * c.stride);
        c.arena = arena.data();
        arena_guard clear_arena{ c.arena };
        for (size_t i = 0; i < 3; ++i) {
            c.entries[i].enabled = true;
            c.entries[i].resident = true;
            c.entries[i].layer_index = 0;
        }
        // Slot 0: unique valid expert 5 with source A; Slot 1: VRAM-backed valid expert 6; Slot 2: resident empty.
        sink_request src_a; src_a.id = 5;
        sink_request src_b; src_b.id = 5;
        for (int role = 0; role < 3; ++role) {
            src_a.role[role] = { fd, uint64_t(role) * 4096, 4096 };
            src_b.role[role] = { fd, uint64_t(role == 2 ? 12 : role) * 4096, 4096 };
            c.entries[0].source[role] = sink_cache::key(src_a.role[role]);
            c.entries[1].source[role] = sink_cache::key({ fd, uint64_t(20 + role) * 4096, 4096 });
        }
        c.entries[0].id = 5; c.entries[0].valid = true; c.entries[0].last_touch = 1;
        c.entries[1].id = 6; c.entries[1].valid = true; c.entries[1].last_touch = 2;
        c.stats.valid_bytes = 2 * c.stride;
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int i = 0; i < count; ++i) { held[i] = layer == 1 && experts[i] == 6; }
        };

        sink_request req_new; req_new.id = 7;
        sink_request req_overflow; req_overflow.id = 8;
        for (int role = 0; role < 3; ++role) {
            req_new.role[role] = { fd, uint64_t(30 + role) * 4096, 4096 };
            req_overflow.role[role] = { fd, uint64_t(40 + role) * 4096, 4096 };
        }
        // Order: exact duplicate of slot 0 (suppressed), same id=5 with different role-2 offset (takes empty slot 2),
        // expert 7 (takes VRAM backup slot 1), expert 8 (unique slot 0 protected -> not admitted).
        std::vector<sink_request> reqs = { src_a, src_b, req_new, req_overflow };
        ssd_cpu_sink_stats cur = {};
        const uint64_t gen = c.prepare_prefill_admit(reqs, 1, 4, cur);
        require(reqs[0].cache_admit == -1);
        require(reqs[1].cache_admit == 2 && c.entries[2].inflight && c.entries[2].id == 5);
        require(reqs[2].cache_admit == 1 && c.entries[1].inflight && c.entries[1].id == 7);
        require(reqs[3].cache_admit == -1 && c.entries[0].valid && c.entries[0].id == 5 && !c.entries[0].inflight);

        // Direct publish on slot 2 updates valid_bytes + admitted stats; cancel on slot 1 clears inflight.
        c.prefetch_done(reqs[1].cache_admit, gen, true, false, &cur);
        require(!c.entries[2].inflight && c.entries[2].valid && !c.entries[2].prefetched &&
                cur.cache_admitted == 1 && cur.cache_admitted_bytes == c.stride &&
                c.stats.admitted_bytes == c.stride && c.stats.valid_bytes == 2 * c.stride);
        c.prefetch_done(reqs[2].cache_admit, gen, false, false);
        require(!c.entries[1].inflight && !c.entries[1].valid && c.entries[1].id == -1 &&
                c.stats.valid_bytes == 2 * c.stride);

        // Streamed-copy publish on slot 1 updates valid_bytes without incrementing direct cache_admitted.
        std::vector<sink_request> reqs2 = { req_overflow };
        const uint64_t gen2 = c.prepare_prefill_admit(reqs2, 1, 4, cur);
        require(reqs2[0].cache_admit == 1);
        c.commit_prefill_admit(reqs2[0].cache_admit, gen2, true, false, nullptr);
        require(!c.entries[1].inflight && c.entries[1].valid && c.entries[1].id == 8 &&
                c.entries[1].last_touch == 0 && cur.cache_admitted == 1 && c.stats.valid_bytes == 3 * c.stride);
        // Cold prefill-admitted entry (last_touch=0) sorts colder than preloaded unique slot 0 (last_touch=1).
        require(c.colder(1, 0) && !c.colder(0, 1));
        // If preload_reserve later covers a cold warmup-admitted expert, it promotes its last_touch
        // into the monotonic preload order while returning -2 (already cached).
        require(c.preload_reserve(1, 8, req_overflow.role) == -2 && c.entries[1].last_touch > 0);
        // When VRAM holds expert 5 (slots 0 and 2), preload_reserve reclaims redundant VRAM backup
        // slots for unique experts instead of leaving duplicate VRAM copies in RAM, while never evicting
        // unique non-backup slot 1 (expert 8).
        c.tier_held = [](void *, int32_t layer, const int32_t * experts, int count, uint8_t * held) {
            for (int i = 0; i < count; ++i) { held[i] = layer == 1 && experts[i] == 5; }
        };
        sink_request preload_unique; preload_unique.id = 12;
        for (int role = 0; role < 3; ++role) { preload_unique.role[role] = { fd, uint64_t(48 + role) * 4096, 4096 }; }
        const int reclaimed = c.preload_reserve(1, 12, preload_unique.role);
        require((reclaimed == 0 || reclaimed == 2) && c.entries[size_t(reclaimed)].inflight &&
                c.entries[1].valid && c.entries[1].id == 8);
        c.prefetch_done(reclaimed, c.generation, true, false);
        const int reclaimed2 = c.preload_reserve(1, 13, req_new.role);
        require((reclaimed2 == 0 || reclaimed2 == 2) && reclaimed2 != reclaimed && c.entries[1].valid && c.entries[1].id == 8);
        c.prefetch_done(reclaimed2, c.generation, true, false);
        // Once all backups are replaced with unique entries, preload_reserve stops without evicting uniques.
        require(c.preload_reserve(1, 14, src_b.role) == -1 && c.entries[1].valid && c.entries[1].id == 8);
        c.tier_held = nullptr;
    }
    {
        // prepare_prefill_admit() must query tier_held at most once per layer, prioritize CPU-lane misses
        // ahead of GPU-streamed transients when spare slots are scarce, and publish cold last_touch=0 so
        // later shrink_to evicts one-off prefill admissions before preloaded unique entries.
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_prefill_read = true;
        opt.cache_prefill_admit = true;
        opt.cache_partial_reclaim = true;
        sink_cache c(opt);
        sink_cache::layer l; l.id = 1; l.count = 3;
        c.layers.push_back(l);
        c.entries.resize(3);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = 3 * c.stride;
        require(!c.map_arena());
        require(c.commit_slots(0, 3));
        for (size_t i = 0; i < 3; ++i) {
            c.entries[i].enabled = true;
            c.entries[i].resident = true;
            c.entries[i].layer_index = 0;
        }
        c.stats.enabled_bytes = c.stats.committed_bytes = 3 * c.stride;
        // Slots 0 and 1 hold preloaded unique experts (last_touch >= 1); slot 2 is the single empty slot.
        c.entries[0].id = 10; c.entries[0].valid = true; c.entries[0].last_touch = 1;
        c.entries[1].id = 11; c.entries[1].valid = true; c.entries[1].last_touch = 2;
        for (int role = 0; role < 3; ++role) {
            c.entries[0].source[role] = sink_cache::key({ fd, uint64_t(role) * c.page_size, c.page_size });
            c.entries[1].source[role] = sink_cache::key({ fd, uint64_t(4 + role) * c.page_size, c.page_size });
        }
        c.stats.valid_bytes = 2 * c.stride;
        int tier_held_calls = 0;
        c.tier_held_arg = &tier_held_calls;
        c.tier_held = [](void * arg, int32_t, const int32_t *, int count, uint8_t * held) {
            ++(*static_cast<int *>(arg));
            std::fill(held, held + count, uint8_t(0));
        };
        sink_request gpu_miss; gpu_miss.id = 20; gpu_miss.vram_ssd_transient = true;
        sink_request cpu_miss; cpu_miss.id = 21; cpu_miss.vram_ssd_transient = false;
        for (int role = 0; role < 3; ++role) {
            gpu_miss.role[role] = { fd, uint64_t(8 + role) * c.page_size, c.page_size };
            cpu_miss.role[role] = { fd, uint64_t(12 + role) * c.page_size, c.page_size };
        }
        // GPU-streamed transient appears before CPU miss, yet the sole spare slot must go to the CPU miss.
        std::vector<sink_request> reqs = { gpu_miss, cpu_miss };
        ssd_cpu_sink_stats cur = {};
        const uint64_t gen = c.prepare_prefill_admit(reqs, 1, 2, cur);
        require(tier_held_calls == 1);
        require(reqs[0].cache_admit == -1 && reqs[1].cache_admit == 2);
        c.commit_prefill_admit(reqs[1].cache_admit, gen, true, true, &cur);
        require(c.entries[2].valid && c.entries[2].id == 21 && c.entries[2].last_touch == 0);
        // Shrinking from 3 -> 2 slots must discard the cold prefill admission (slot 2) before preloaded slots 0 & 1.
        require(c.shrink_to(2, false, "test_cold_prefill", true) == 2);
        require(c.entries[0].enabled && c.entries[0].valid && c.entries[1].enabled && c.entries[1].valid && !c.entries[2].enabled);
        c.tier_held = nullptr;
        c.tier_held_arg = nullptr;
        c.release();
    }
    {
        // A layer temporarily evicted from GPU homes (homed -> !homed) must not commit fresh
        // uncommitted (!resident) OS pages during prefill, avoiding commit-and-discard churn when
        // hold_expert_layers() re-homes it right after prefill. Once decode observes the layer
        // still unhomed, fresh prefill admission resumes normally.
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_prefill_read = true;
        opt.cache_prefill_admit = true;
        opt.cache_partial_reclaim = true;
        sink_cache c(opt);
        for (int lid = 0; lid < 2; ++lid) {
            sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 2); l.count = 2;
            c.layers.push_back(l);
        }
        c.entries.resize(4);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = sink_cache::auto_budget;
        c.epoch = 1;
        require(!c.map_arena());
        // Initially layer 0 is GPU-homed and layer 1 holds 2 resident preloaded slots.
        const int32_t homed0[1] = { 0 };
        c.set_homed_layers(homed0, 1);
        require(c.layers[0].homed && !c.layers[0].homed_evicted);
        require(c.commit_slots(2, 2));
        for (size_t i = 2; i < 4; ++i) {
            c.entries[i].enabled = true;
            c.entries[i].resident = true;
            c.entries[i].valid = true;
            c.entries[i].id = int32_t(i);
            c.entries[i].layer_index = 1;
            c.entries[i].last_touch = 1;
        }
        c.stats.enabled_bytes = c.stats.committed_bytes = c.stats.valid_bytes = 2 * c.stride;
        // Temporarily evict layer 0 from GPU homes during prefill: layer 0 gets an uncommitted slot.
        c.set_homed_layers(nullptr, 0);
        require(!c.layers[0].homed && c.layers[0].homed_evicted);
        require(c.entries[0].enabled && !c.entries[0].resident);
        const uint64_t released_before = c.stats.released_bytes;
        sink_request miss0; miss0.id = 30;
        for (int role = 0; role < 3; ++role) {
            miss0.role[role] = { fd, uint64_t(16 + role) * c.page_size, c.page_size };
        }
        std::vector<sink_request> reqs = { miss0 };
        ssd_cpu_sink_stats cur = {};
        (void) c.prepare_prefill_admit(reqs, 0, 2, cur);
        require(reqs[0].cache_admit == -1 && !c.entries[0].resident);
        // Re-homing layer 0 right after prefill discards zero extra bytes and clears homed_evicted.
        c.set_homed_layers(homed0, 1);
        require(c.layers[0].homed && !c.layers[0].homed_evicted);
        require(c.stats.released_bytes == released_before);
        // If layer 0 is evicted and stays unhomed into decode, decode clears homed_evicted so later
        // prefills can commit fresh slots on it normally.
        c.set_homed_layers(nullptr, 0);
        require(!c.layers[0].homed && c.layers[0].homed_evicted);
        c.begin(1, 0, true);
        require(!c.layers[0].homed && !c.layers[0].homed_evicted);
        c.begin(0, 0, false);
        std::vector<sink_request> reqs2 = { miss0 };
        const uint64_t gen2 = c.prepare_prefill_admit(reqs2, 0, 2, cur);
        require(reqs2[0].cache_admit >= 0 && c.entries[size_t(reqs2[0].cache_admit)].resident);
        c.commit_prefill_admit(reqs2[0].cache_admit, gen2, true, true, &cur);
        require(c.entries[size_t(reqs2[0].cache_admit)].valid);
        c.release();
    }
    {
        // Guard-reclaim empty-slot shedding with a VRAM tier (shrink_to) must balance discards across
        // layers via water-filling instead of draining layer 0 to exhaustion before preload/prefill.
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        sink_cache c(opt);
        for (int lid = 0; lid < 4; ++lid) {
            sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 4); l.count = 4;
            c.layers.push_back(l);
        }
        c.entries.resize(16);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = 16 * c.stride;
        require(!c.map_arena());
        require(c.commit_slots(0, 16));
        for (size_t i = 0; i < 16; ++i) {
            c.entries[i].layer_index = i / 4;
            c.entries[i].enabled = true;
            c.entries[i].resident = true;
        }
        c.stats.enabled_bytes = c.stats.committed_bytes = 16 * c.stride;
        c.tier_held = [](void *, int32_t, const int32_t *, int count, uint8_t * held) {
            std::fill(held, held + count, uint8_t(0));
        };
        // Shed 4 of 16 empty resident slots: must remove 1 slot per layer (leaving 3 per layer),
        // never 4 from layer 0.
        require(c.shrink_to(12, true, "prefill_headroom", false) == 12);
        for (size_t li = 0; li < 4; ++li) {
            size_t en = 0;
            for (size_t i = c.layers[li].begin; i < c.layers[li].begin + c.layers[li].count; ++i) {
                en += c.entries[i].enabled ? 1 : 0;
            }
            require(en == 3);
        }
        c.tier_held = nullptr;
        c.release();
    }
    {
        // A CPU decode prefetch that loses its resident slot to reclaim must not turn a later demand hit into a
        // prefetch hit. Leave the second slot untouched so a guard reclaim selects the only resident slot.
        controlled_host host;
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_policy = "count_decay2";
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        host.attach(opt);
        sink_cache c(opt);
        host.track(c);
        sink_cache::layer l; l.id = 1; l.count = 2;
        c.layers.push_back(l);
        c.entries.resize(2);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = 2 * c.stride;
        c.begin(1, 1, true);
        require(!c.map_arena());
        c.enable_to(2);
        require(c.page_in(0));
        c.count_resident({ { 0, 1 } });
        ssd::platform::file_identity file;
        require(ssd::platform::identity(fd, file));
        sink_request ahead = {}; ahead.id = 9;
        for (int role = 0; role < 3; ++role) {
            ahead.role[role] = { fd, uint64_t(role) * c.page_size, c.page_size, 0, c.page_size, file };
        }
        require(c.prefetch_reserve(1, ahead.id, ahead.role) == 0);
        c.prefetch_done(0, c.generation, true);
        require(c.entries[0].valid && c.entries[0].prefetched && !c.layers[0].device_slots);
        require(c.shrink_to(1, true, "test", false) == 1);
        require(!c.entries[0].enabled && !c.entries[0].resident && !c.entries[0].valid);
        const bool marked_after_reclaim = c.entries[0].prefetched;
        const uint64_t unused_after_reclaim = c.prefetch_unused;

        c.regrow("test");
        sink_request demand = ahead; demand.id = 10;
        ssd_cpu_sink_stats cur = {};
        std::vector<sink_request> batch = { demand };
        c.prepare(batch, 1, cur);
        require(batch[0].cache_hit == -1 && batch[0].cache_admit == 0);
        c.admit(batch[0], cur);
        batch = { demand };
        c.prepare(batch, 1, cur);
        require(batch[0].cache_hit == 0 && cur.cache_hits == 1 && c.prefetch_hits == 0);
        require(!marked_after_reclaim && unused_after_reclaim == 1 && c.prefetch_unused == 1);
        c.acquire_lease(0, batch[0]);
        c.release_lease(0);

        // Replacing a prefetched expert's source invalidates it even when the expert ID is unchanged.
        require(c.prefetch_reserve(1, ahead.id, ahead.role) == 0);
        c.prefetch_done(0, c.generation, true);
        require(c.entries[0].valid && c.entries[0].prefetched);
        ahead.role[0].offset += c.stride;
        batch = { ahead };
        c.prepare(batch, 1, cur);
        require(batch[0].cache_hit == -1 && batch[0].cache_admit == 0);
        require(!c.entries[0].prefetched && c.prefetch_unused == 2);
        c.admit(batch[0], cur);
        batch = { ahead };
        c.prepare(batch, 1, cur);
        require(batch[0].cache_hit == 0 && cur.cache_hits == 2 && c.prefetch_hits == 0 && c.prefetch_unused == 2);
        c.release();
        host.untrack();
    }
    {
        // Slots a device maps for decode (one_range): two layers of six, every slot filled with its expert's number.
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        sink_cache c(opt);
        for (int lid = 0; lid < 2; ++lid) {
            sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 6); l.count = 6;
            c.layers.push_back(l);
        }
        c.entries.resize(12);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = 12 * c.stride;
        c.epoch = 1;
        require(!c.map_arena());
        require(c.commit_slots(0, 12));
        const auto holds = [&](size_t slot, int32_t id) { // the expert, wherever it was moved from
            const auto * bytes = reinterpret_cast<const int32_t *>(c.arena + c.offsets[slot]);
            return c.entries[slot].valid && c.entries[slot].id == id && bytes[0] == id && bytes[c.stride / 4 - 1] == id;
        };
        for (size_t i = 0; i < 12; ++i) {
            auto & x = c.entries[i];
            x.layer_index = i / 6; x.id = int32_t(40 + i); x.enabled = x.resident = x.valid = true;
            x.last_touch = i % 6 == 1 || i % 6 == 3 ? i + 1 : 100 + i; // the coldest lie in the layer's midst
            std::fill_n(reinterpret_cast<int32_t *>(c.arena + c.offsets[i]), c.stride / 4, x.id);
        }
        c.entries[5].prefetched = true; // one of the hot tail experts that will move into a hole
        c.stats.enabled_bytes = c.stats.committed_bytes = c.stats.valid_bytes = 12 * c.stride;
        int let_go = 0;
        c.one_range = true;
        c.let_go_arg = &let_go;
        c.let_go = [](void * n) { ++*static_cast<int *>(n); };
        c.begin(1, 1, true);
        require(!c.layers[0].device_slots); // none until the device is to map them
        c.settle(true, 1);
        require(c.layers[0].device_slots == 6 && c.layers[1].device_slots == 6);

        // A reclaim that may give back two slots' bytes stops at two mapped ones, though their pages go only later.
        require(c.shrink_to(8, true, "test_device", false, 2 * c.stride) == 10 && !c.stats.released_bytes);
        require(c.entries[1].returning && c.entries[3].returning && c.ledger.state().returning == 2 * c.stride);

        // Given back while a graph of the device's may use the mapping: out of use at once, the pages with the device
        // still, the ledger counting them as gone.
        require(c.shrink_to(8, true, "test_device", false) == 8);
        for (size_t i : { 1, 3, 7, 9 }) {
            require(!c.entries[i].enabled && !c.entries[i].valid && c.entries[i].returning && c.entries[i].resident);
        }
        require(!let_go && c.ledger.state().returning == 4 * c.stride && c.stats.committed_bytes == 12 * c.stride);
        // ... where an in_place run that finds no other slot takes one again.
        require(c.take_back(c.layers[1]) == 7 && c.entries[7].enabled && !c.entries[7].returning &&
                c.ledger.state().returning == 3 * c.stride);
        require(c.shrink_to(8, true, "test_device", false) == 8 && c.entries[7].returning);

        // The next token: each layer's slots one range again, the last ones' experts moved into the holes.
        c.begin(1, 2, true);
        c.settle(true, 1);
        require(c.layers[0].device_slots == 4 && c.layers[1].device_slots == 4);
        for (size_t i : { 0, 2, 6, 8 }) { require(holds(i, int32_t(40 + i))); }
        for (size_t layer : { 0, 6 }) {
            std::vector<int32_t> moved = { c.entries[layer + 1].id, c.entries[layer + 3].id };
            std::sort(moved.begin(), moved.end());
            require(moved == std::vector<int32_t>({ int32_t(44 + layer), int32_t(45 + layer) }));
            for (size_t i : { 1, 3 }) { require(holds(layer + i, c.entries[layer + i].id) && c.entries[layer + i].enabled); }
            require(!c.entries[layer + 4].enabled && !c.entries[layer + 5].enabled);
        }
        require(c.stats.valid_bytes == 8 * c.stride && c.stats.evictions == 4 && c.stats.enabled_bytes == 8 * c.stride);
        for (size_t i : { 1, 3 }) { require(c.entries[i].prefetched == (c.entries[i].id == 45)); }
        require(!c.entries[5].prefetched && c.prefetch_unused == 0);
        // The mapping before this one held the last slots' pages: they go at the token after, the device's to keep no more.
        require(c.entries[4].resident && c.entries[5].resident && c.ledger.state().returning == 4 * c.stride);
        c.begin(1, 3, true);
        c.settle(true, 1);
        require(!c.entries[4].resident && !c.entries[5].resident && !c.ledger.state().returning &&
                c.stats.committed_bytes == 8 * c.stride && c.layers[0].device_slots == 4 && !let_go);

        // A prompt leaves the mapping alone, and so does the token after it while the cache is not to grow. A later token
        // takes the budget's slots back.
        c.begin(0, 0, false);
        c.begin(1, 4, true);
        c.settle(false, 1);
        require(c.layers[0].device_slots == 4 && c.enabled_slots() == 8);
        c.begin(1, 5, true);
        c.settle(true, 1);
        require(!let_go && c.layers[0].device_slots == 6 && c.enabled_slots() == 12);

        // A prompt that needs the room has the device let go, and the pages go at once.
        c.begin(0, 0, false);
        require(!let_go && c.layers[0].device_slots == 6);
        require(c.shrink_to(6, true, "test_device", false) == 6);
        require(let_go == 1 && !c.layers[0].device_slots && !c.layers[1].device_slots && !c.ledger.state().returning &&
                c.stats.committed_bytes == 6 * c.stride && c.stats.enabled_bytes == 6 * c.stride);
        // What a token gave back and no later one settled goes as the next prompt begins.
        c.begin(1, 6, true);
        c.settle(false, 1); // with nothing mapped that would stay, the budget's slots come back at once
        require(c.layers[0].device_slots == 6);
        require(c.shrink_to(10, true, "test_device", false) == 10 && c.ledger.state().returning > 0 && let_go == 1);
        c.begin(0, 0, false);
        require(let_go == 2 && !c.layers[0].device_slots && !c.ledger.state().returning);
        // The arena never goes from under a mapping.
        c.begin(1, 7, true);
        c.settle(true, 1);
        require(c.layers[0].device_slots == 6);
        c.release();
        require(let_go == 3 && !c.layers[0].device_slots && !c.ledger.state().returning);
        c.let_go = nullptr;
    }
    {
        // The same limit over a reclaim's rounds (reclaim_for_guard, as a read-ahead's staging asks): the mapped slots it
        // gave back count though their pages go only at the next token, so the room still short of more stops it there.
        controlled_host host;
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        host.attach(opt);
        sink_cache c(opt);
        host.track(c);
        for (int lid = 0; lid < 2; ++lid) {
            sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 6); l.count = 6;
            c.layers.push_back(l);
        }
        c.entries.resize(12);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = 12 * c.stride;
        c.epoch = 1;
        require(!c.map_arena());
        require(c.commit_slots(0, 12));
        for (size_t i = 0; i < 12; ++i) {
            auto & x = c.entries[i];
            x.layer_index = i / 6; x.id = int32_t(i); x.enabled = x.resident = x.valid = true; x.last_touch = i + 1;
            ssd::host::touch_pages(c.arena + c.offsets[i], size_t(c.stride), size_t(c.page_size));
        }
        c.stats.enabled_bytes = c.stats.committed_bytes = c.stats.valid_bytes = 12 * c.stride;
        c.one_range = true;
        c.begin(1, 1, true);
        c.settle(true, 1);
        require(c.layers[0].device_slots == 6 && c.layers[1].device_slots == 6);
        uint64_t surplus = 0;
        if (c.check_room(0, nullptr, &surplus, true) == sink_cache::room_ok && surplus != UINT64_MAX && surplus > c.stride) {
            c.ledger.set_prefill_pages(surplus - c.stride); // one slot's room free
            require(!c.reclaim_for_guard(6 * c.stride, "test_device", true, 2 * c.stride));
            require(c.enabled_slots() == 10 && !c.stats.released_bytes && c.ledger.state().returning == 2 * c.stride);
        }
        c.release();
        host.untrack();
    }
    {
        // A layer the GPU gives back (homed -> !homed) takes its share of the slots at once, while the device maps the
        // others': a layer with fewer than its share takes none past its mapping, which the device would not see, until
        // the next token maps it again.
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        sink_cache c(opt);
        for (int lid = 0; lid < 3; ++lid) {
            sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 4); l.count = 4;
            c.layers.push_back(l);
        }
        c.entries.resize(12);
        lay_out(c, 3 * c.page_size, c.page_size);
        c.stats.budget_bytes = sink_cache::auto_budget;
        c.epoch = 1;
        c.one_range = true;
        require(!c.map_arena());
        const int32_t homed[] = { 0 };
        c.set_homed_layers(homed, 1);
        for (size_t i = 4; i < 12; ++i) { c.entries[i].layer_index = i / 4; if (!c.entries[i].enabled) { c.enable_slot(i); } }
        c.begin(1, 1, true);
        c.regrow_due = nullptr; // the sizes are this test's, not the machine's
        for (size_t i : { 5, 6, 7 }) { c.give_back_slot(i, "test"); }
        c.settle(true, 1);
        require(!c.layers[0].device_slots && c.layers[1].device_slots == 1 && c.layers[2].device_slots == 4);
        c.set_homed_layers(nullptr, 0); // five slots for three layers: two, two and one
        size_t of[3] = {};
        for (size_t i = 0; i < 12; ++i) { of[i / 4] += c.entries[i].enabled; }
        require(of[0] >= 1 && of[1] == 1 && !c.entries[5].enabled && of[2] < 4);
        c.release();
    }
    {
        // settle() must cap uncommitted enabled slots (e.g. from a fixed budget exceeding free RAM) to available
        // host headroom and take a ledger ticket rather than blindly populating every enabled slot.
        controlled_host host;
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        host.attach(opt);
        sink_cache c(opt);
        host.track(c);
        for (int lid = 0; lid < 2; ++lid) {
            sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 6); l.count = 6;
            c.layers.push_back(l);
        }
        c.entries.resize(12);
        // Use slots larger than OS/cgroup accounting batch jitter so the surplus window is stable across platforms.
        const size_t role_sz = std::max<size_t>(c.page_size, 512 * 1024);
        lay_out(c, 3 * role_sz, role_sz);
        c.stats.budget_bytes = 12 * c.stride;
        c.epoch = 1;
        c.one_range = true;
        require(!c.map_arena());
        for (size_t i = 0; i < 12; ++i) {
            c.entries[i].layer_index = i / 6;
            c.entries[i].enabled = true;
        }
        // Two slots per layer are already resident; the remaining four per layer are uncommitted.
        for (size_t base : { size_t(0), size_t(6) }) {
            require(c.commit_slots(base, 2));
            for (size_t k = 0; k < 2; ++k) {
                auto & e = c.entries[base + k];
                e.resident = e.valid = true;
                e.id = int32_t(base + k);
                e.last_touch = base + k + 1;
                ssd::host::touch_pages(c.arena + c.offsets[base + k], size_t(c.stride), size_t(c.page_size));
            }
        }
        c.stats.enabled_bytes = 12 * c.stride;
        c.stats.committed_bytes = c.stats.valid_bytes = 4 * c.stride;
        c.begin(1, 1, true);
        c.regrow_due = nullptr;
        uint64_t surplus = 0;
        if (c.check_room(0, nullptr, &surplus, true) == sink_cache::room_ok && surplus != UINT64_MAX) {
            const uint64_t slot_touch = c.layers[0].slot_touch;
            if (surplus > 3 * slot_touch) {
                // Leave room for two uncommitted slots with margin against OS jitter, but strictly less than three.
                c.ledger.set_prefill_pages(surplus - 2 * slot_touch - slot_touch / 2);
                c.settle(true, 1);
                require(c.layers[0].device_slots == 3 && c.layers[1].device_slots == 3);
                require(c.enabled_slots() == 6 && c.stats.committed_bytes == 6 * c.stride);
                for (const auto & l : c.layers) {
                    for (size_t i = l.begin; i < l.begin + l.device_slots; ++i) {
                        require(c.entries[i].enabled && c.entries[i].resident);
                    }
                    for (size_t i = l.begin + l.device_slots; i < l.begin + l.count; ++i) {
                        require(!c.entries[i].enabled && !c.entries[i].resident);
                    }
                }
            }
        }
        c.release();
        host.untrack();
    }
    {
        // F2 & F3: settle(false, ...) on a fully resident mapped cache must detect a new shortage and reclaim idle
        // slots without a prior shrink call, and repeated reclaim under the same shortage must not double-evict.
        controlled_host host;
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        host.attach(opt);
        sink_cache c(opt);
        host.track(c);
        for (int lid = 0; lid < 2; ++lid) {
            sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 6); l.count = 6;
            c.layers.push_back(l);
        }
        c.entries.resize(12);
        const size_t role_sz = std::max<size_t>(c.page_size, 512 * 1024);
        lay_out(c, 3 * role_sz, role_sz);
        c.stats.budget_bytes = 12 * c.stride;
        c.epoch = 1;
        c.one_range = true;
        require(!c.map_arena());
        require(c.commit_slots(0, 12));
        for (size_t i = 0; i < 12; ++i) {
            auto & e = c.entries[i];
            e.layer_index = i / 6; e.id = int32_t(i); e.enabled = e.resident = e.valid = true; e.last_touch = i + 1;
            ssd::host::touch_pages(c.arena + c.offsets[i], size_t(c.stride), size_t(c.page_size));
        }
        c.stats.enabled_bytes = c.stats.committed_bytes = c.stats.valid_bytes = 12 * c.stride;
        c.begin(1, 1, true);
        c.settle(true, 1);
        require(c.layers[0].device_slots == 6 && c.layers[1].device_slots == 6);
        uint64_t surplus = 0;
        if (c.check_room(0, nullptr, &surplus, true) == sink_cache::room_ok && surplus != UINT64_MAX) {
            // Create a shortage of ~2 slots while the cache is fully resident, then advance token and call settle(false, 1).
            c.ledger.set_prefill_pages(surplus + 2 * c.stride);
            c.begin(1, 2, true);
            c.settle(false, 1);
            const size_t enabled_after = c.enabled_slots();
            const uint64_t returning_after = c.returning_bytes;
            require(enabled_after < 12 && returning_after >= 2 * c.stride);
            require(c.layers[0].device_slots + c.layers[1].device_slots == enabled_after);
            // A second reclaim check under the exact same shortage while mapped must not double-evict.
            require(c.reclaim_for_guard(0, "decode_headroom", true));
            require(c.enabled_slots() == enabled_after && c.returning_bytes == returning_after);
            // At the next token, the tail returning slots are discarded and returning_bytes returns to zero.
            c.ledger.set_prefill_pages(0);
            c.begin(1, 3, true);
            c.settle(false, 1);
            require(c.returning_bytes == 0 && c.ledger.state().returning == 0);
            require(c.stats.committed_bytes == c.enabled_slots() * c.stride);
        }
        c.release();
        host.untrack();
    }
    {
        // F4: an automatic room-sized cache with one_range that initially fails metadata admission (retaining nonzero
        // stride with zero capacity and no arena) must still clear that empty geometry in begin() and bootstrap once
        // headroom returns during the same decode.
        controlled_host host;
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        host.attach(opt);
        sink_cache c(opt);
        host.track(c);
        c.one_range = true;
        const int32_t prio[] = { 1, 2 };
        const uint64_t reads[] = { 4096, 4096, 4096, 4096, 4096, 4096 };
        c.configure(sink_cache::auto_budget, prio, 2, 4, reads, 8, true);
        uint64_t surplus = 0;
        if (c.check_room(0, nullptr, &surplus, true) == sink_cache::room_ok && surplus != UINT64_MAX) {
            c.begin(1, 1, true);
            // Exhaust room so geometry() fails metadata admission and leaves stride != 0, entries empty, arena == nullptr.
            c.ledger.set_prefill_pages(surplus + (16ull << 20));
            sink_request req = {};
            req.id = 0;
            for (int role = 0; role < 3; ++role) {
                req.role[role] = { fd, uint64_t(role) * 4096, 4096 };
            }
            std::vector<sink_request> batch = { req };
            ssd_cpu_sink_stats cur = {};
            c.prepare(batch, 1, cur);
            require(c.stride != 0 && c.entries.empty() && !c.arena && c.stats.capacity_bytes == 0);
            // Restore headroom during the same decode; begin() must run regrow() even with one_range when !arena.
            c.ledger.set_prefill_pages(0);
            c.begin(1, 2, true);
            require(c.stride == 0);
            batch = { req };
            cur = {};
            c.prepare(batch, 1, cur);
            require(c.arena != nullptr && !c.entries.empty() && c.stats.capacity_bytes > 0 && batch[0].cache_admit >= 0);
            c.admit(batch[0], cur);
            c.begin(1, 3, true);
            c.settle(true, 1);
            require(c.layers[0].device_slots > 0 && c.layers[1].device_slots > 0);
        }
        c.release();
        host.untrack();
    }
    {
        // Regrowth cushion: empty caches (before == 0, e.g. after all-homed eviction) require only one slot
        // of cushion so they can bootstrap; populated caches also retain OS-level working-set headroom.
        const uint64_t os_headroom = ssd::platform::arena_regrow_headroom_bytes();
#if defined(_WIN32)
        require(os_headroom == (256ull << 20));
#else
        require(os_headroom == 0);
#endif
        sink_cache c(configuration);
        c.slot_cost_bytes = 10ull << 20;
        require(c.regrow_cushion_bytes(0) == c.slot_cost_bytes);
        require(c.regrow_cushion_bytes(1) == std::max<uint64_t>(c.slot_cost_bytes, os_headroom));
        c.slot_cost_bytes = 512ull << 20;
        require(c.regrow_cushion_bytes(1) == c.slot_cost_bytes);
    }
    {
        // Exact byte-budget enforcement in shrink_to() and reclaim_for_guard() (uniform stride):
        // With 40 resident slots of 8 units, 5 units free, and a 20-unit release cap (2.5 slots), a shortage of
        // >16 units (needing 3 slots = 24 units) must drop only 2 slots (16 units <= 20 units), never 3 (24 units).
        const uint64_t unit = 64ull << 10; // 64 KiB: page-aligned on both 4 KiB and 16 KiB hosts
        const uint64_t slot_sz = 8 * unit;
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        auto setup_uniform_40 = [&](sink_cache & c) {
            for (int lid = 0; lid < 4; ++lid) {
                sink_cache::layer l; l.id = lid; l.begin = size_t(lid * 10); l.count = 10;
                c.layers.push_back(l);
            }
            c.entries.resize(40);
            lay_out(c, slot_sz, 2 * unit);
            c.stats.budget_bytes = 40 * slot_sz;
            require(!c.map_arena());
            require(c.commit_slots(0, 40));
            for (size_t i = 0; i < 40; ++i) {
                auto & e = c.entries[i];
                e.layer_index = i / 10;
                e.id = int32_t(i % 10);
                e.enabled = e.resident = e.valid = true;
                e.last_touch = i + 1;
                ssd::host::touch_pages(c.arena + c.offsets[i], size_t(slot_sz), size_t(c.page_size));
            }
            c.stats.enabled_bytes = c.stats.committed_bytes = c.stats.valid_bytes = 40 * slot_sz;
        };
        {
            sink_cache c(opt);
            setup_uniform_40(c);
            const uint64_t cap = 20 * unit;
            require(c.shrink_to(37, true, "lookahead_staging", false, cap) == 38);
            require(c.stats.released_bytes == 16 * unit && c.stats.released_bytes <= cap);
            require(c.stats.valid_bytes == 38 * slot_sz);
            // Remaining 4 units cannot fit another 8-unit victim: 0 more slots discarded.
            require(c.shrink_to(37, true, "lookahead_staging", false, cap - c.stats.released_bytes) == 38);
            require(c.stats.released_bytes == 16 * unit);
            c.release();
        }
        {
            controlled_host host;
            ssd::host::expert_cache_options cap_opt = opt;
            host.attach(cap_opt);
            sink_cache c(cap_opt);
            host.track(c);
            setup_uniform_40(c);
            uint64_t surplus = 0;
            if (c.check_room(0, nullptr, &surplus, true) == sink_cache::room_ok &&
                    surplus != UINT64_MAX && surplus > 5 * unit) {
                c.ledger.set_prefill_pages(surplus - 5 * unit);
                const uint64_t cap = 20 * unit;
                const uint64_t extra = 24 * unit + c.page_size; // shortage = 19*unit + page_size (> 16*unit)
                require(!c.reclaim_for_guard(extra, "lookahead_staging", true, cap));
                require(c.stats.released_bytes == 16 * unit && c.stats.released_bytes <= cap);
                require(c.enabled_slots() == 38);
            }
            c.release();
            host.untrack();
        }
    }
    {
        // Exact byte-budget enforcement in shrink_to() and reclaim_for_guard() (mixed per-layer strides):
        // Victims whose actual slot_bytes exceed the remaining byte budget are skipped while smaller-stride victims
        // that fit are reclaimed, never exceeding max_release_bytes.
        const uint64_t unit = 64ull << 10;
        ssd::host::expert_cache_options opt = configuration;
        opt.cache_allocation = "uniform";
        opt.cache_keep = true;
        opt.cache_partial_reclaim = true;
        const int32_t ids[] = { 1, 2, 3 };
        // Layer 1: 8*unit, Layer 2: 6*unit, Layer 3: 4*unit (4 slots each -> 72*unit total).
        const uint64_t reads[] = {
            3 * unit, 3 * unit, 2 * unit,
            2 * unit, 2 * unit, 2 * unit,
            2 * unit, 1 * unit, 1 * unit,
        };
        auto setup_mixed_12 = [&](sink_cache & c) {
            c.configure(72 * unit, ids, 3, 4, reads, 16, true);
            require(c.geometry(1) && c.entries.size() == 12 &&
                    c.layers[0].stride == 8 * unit && c.layers[1].stride == 6 * unit &&
                    c.layers[2].stride == 4 * unit);
            require(!c.map_arena());
            require(c.commit_slots(0, 12));
            for (size_t i = 0; i < 12; ++i) {
                auto & e = c.entries[i];
                e.layer_index = i / 4;
                e.id = int32_t(i % 4);
                e.enabled = e.resident = e.valid = true;
                e.last_touch = i + 1;
                ssd::host::touch_pages(c.arena + c.offsets[i], size_t(c.slot_bytes(i)), size_t(c.page_size));
            }
            c.stats.enabled_bytes = c.stats.committed_bytes = c.stats.valid_bytes = 72 * unit;
        };
        {
            sink_cache c(opt);
            setup_mixed_12(c);
            // Cap = 12*unit, target = 9 (want 3 slots): drops Layer 1 (8*unit), skips Layer 2 (6*unit > 4*unit),
            // drops Layer 3 (4*unit) -> exact 12*unit, never overshoots.
            require(c.shrink_to(9, true, "lookahead_staging", false, 12 * unit) == 10);
            require(c.stats.released_bytes == 12 * unit);
            auto enabled_in = [&](size_t li) {
                size_t n = 0;
                for (size_t i = c.layers[li].begin; i < c.layers[li].begin + c.layers[li].count; ++i) {
                    n += c.entries[i].enabled ? 1 : 0;
                }
                return n;
            };
            require(enabled_in(0) == 3 && enabled_in(1) == 4 && enabled_in(2) == 3);
            // Second shrink with 10*unit cap: uniform_wanted(7) trims Layer 2 (6*unit) and Layer 3 (4*unit)
            // -> exact 10*unit without overshooting.
            const uint64_t rel_before = c.stats.released_bytes;
            require(c.shrink_to(7, true, "lookahead_staging", false, 10 * unit) == 8);
            require(c.stats.released_bytes - rel_before == 10 * unit);
            // Third shrink with 9*unit cap: drops Layer 1 (8*unit); remaining 1*unit cannot fit 6*unit or 4*unit.
            const uint64_t rel_before2 = c.stats.released_bytes;
            require(c.shrink_to(6, true, "lookahead_staging", false, 9 * unit) == 7);
            require(c.stats.released_bytes - rel_before2 == 8 * unit &&
                    c.stats.released_bytes - rel_before2 <= 9 * unit);
            c.release();
        }
        {
            controlled_host host;
            ssd::host::expert_cache_options cap_opt = opt;
            host.attach(cap_opt);
            sink_cache c(cap_opt);
            host.track(c);
            setup_mixed_12(c);
            uint64_t surplus = 0;
            if (c.check_room(0, nullptr, &surplus, true) == sink_cache::room_ok &&
                    surplus != UINT64_MAX && surplus > 1 * unit) {
                c.ledger.set_prefill_pages(surplus - 1 * unit);
                const uint64_t cap = 12 * unit;
                const uint64_t extra = 15 * unit; // shortage = 14*unit > 12*unit cap
                require(!c.reclaim_for_guard(extra, "lookahead_staging", true, cap));
                // uniform_wanted(10) drops Layer 2 (6*unit) + Layer 3 (4*unit) = 10*unit; remaining 2*unit
                // cannot fit another slot (min 4*unit), so reclaim stops cleanly within the 12*unit cap.
                require(c.stats.released_bytes == 10 * unit && c.stats.released_bytes <= cap);
            }
            c.release();
            host.untrack();
        }
    }
    ssd::platform::close_fd(fd); test_resources::remove_file(path); std::printf("CACHE_LEASE_PASS assertions=%d\n",checks); return 0;
} catch (const std::exception & e) { std::fprintf(stderr,"CACHE_LEASE_FAIL: %s\n",e.what()); return 1; } }
