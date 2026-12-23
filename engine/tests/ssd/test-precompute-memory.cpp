#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "ggml-backend-impl.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <numeric>

static std::atomic<long> fail_after{-1};
static std::atomic<size_t> allocations{0};
void * operator new(size_t bytes) {
    ++allocations;
    const auto remaining = fail_after.load();
    if (remaining == 0) { throw std::bad_alloc(); }
    if (remaining > 0) { --fail_after; }
    if (auto * result = std::malloc(bytes ? bytes : 1)) { return result; }
    throw std::bad_alloc();
}
void operator delete(void * value) noexcept { std::free(value); }
void * operator new[](size_t bytes) { return ::operator new(bytes); }
void operator delete[](void * value) noexcept { ::operator delete(value); }
#if defined(__cpp_sized_deallocation)
void operator delete(void * value, size_t) noexcept { ::operator delete(value); }
void operator delete[](void * value, size_t) noexcept { ::operator delete(value); }
#endif
static void require(bool condition, const char * message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); std::abort(); }
}
static llama_ubatch batch(std::vector<llama_pos> positions, llama_seq_id seq = 0) {
    llama_ubatch result{};
    result.data = std::make_shared<llama_ubatch::data_t>();
    auto & data = *result.data;
    data.pos = std::move(positions);
    const auto n = data.pos.size();
    data.n_seq_id.assign(n, 1);
    data.seq_id_data.assign(n, seq);
    data.seq_id.resize(n);
    data.token.resize(n);
    data.seq_id_unq = {seq};
    for (size_t i = 0; i < n; ++i) { data.seq_id[i] = &data.seq_id_data[i]; data.token[i] = 100 + data.pos[i]; }
    result.b_equal_seqs = 1;
    result.n_tokens = result.n_seq_tokens = n;
    result.n_seqs = result.n_seqs_unq = result.n_pos = 1;
    result.pos = data.pos.data(); result.token = data.token.data();
    result.n_seq_id = data.n_seq_id.data(); result.seq_id = data.seq_id.data();
    result.seq_id_unq = data.seq_id_unq.data();
    return result;
}
static llama_kv_cache::slot_info slot(std::vector<uint32_t> indices, int stream = 0) {
    return {uint32_t(stream), uint32_t(stream), {stream}, {std::move(indices)}};
}
static void require_prefix(const llama_kv_cache & kv) {
    require(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 10, "prefix metadata changed");
    auto query = batch({11});
    std::vector<llama_token> previous;
    kv.get_prev_tokens(query, 3, previous);
    require(previous == std::vector<llama_token>({108, 109, 110}), "Engram token metadata changed");
}
static void cells_partial_insert_oom() {
    llama_kv_cells cells;
    cells.resize(4); cells.pos_set(0, 1); cells.seq_add(0, 0); cells.seq_add(0, 1);
    cells.ext_set(0, {2, 3, 42});
    for (bool fail_sequence : {false, true}) {
        auto saved = cells.save_metadata({0, 1, 0});
        cells.rm(0);
        bool refused = false;
        if (fail_sequence) { cells.pos_set(0, 2); }
        fail_after = 0;
        try { if (fail_sequence) { cells.seq_add(0, 0); } else { cells.pos_set(0, 2); } }
        catch (const std::bad_alloc &) { refused = true; }
        const auto before = allocations.load();
        const bool restored = cells.restore_metadata(saved);
        const auto after = allocations.load();
        fail_after = -1;
        require(refused && restored && before == after, "partial insert undo allocated or failed");
        require(cells.get_used() == 1 && cells.seq_pos_max(0) == 1 && cells.seq_pos_max(1) == 1,
                "shared sequence indexes not restored");
        require(cells.seq_pos_tok_le(0, 2) == 42, "cell ext token not restored");
    }
}
static std::vector<llama_pos> span(llama_pos first, llama_pos count) {
    std::vector<llama_pos> result(count);
    std::iota(result.begin(), result.end(), first);
    return result;
}
static std::vector<uint32_t> cells_of(const std::vector<llama_pos> & positions) {
    return std::vector<uint32_t>(positions.begin(), positions.end());
}
static bool same_recurrent(const llama_memory_recurrent & mem, const llama_memory_recurrent::metadata_undo & saved) {
    if (mem.head != saved.head || mem.used != saved.used || mem.n != saved.n || mem.rs_z != saved.rs_z ||
            mem.cells.size() != saved.cells.size() || mem.rs_idx != saved.rs_idx) { return false; }
    for (size_t i = 0; i < mem.cells.size(); ++i) {
        const auto & a = mem.cells[i];
        const auto & b = saved.cells[i];
        if (a.pos != b.pos || a.src != b.src || a.src0 != b.src0 || a.tail != b.tail || a.rs_max != b.rs_max ||
                a.seq_id != b.seq_id) {
            return false;
        }
    }
    return true;
}
static void require_named(bool condition, const char * name, const char * message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s: %s\n", name, message); std::abort(); }
}
// A prompt ubatch whose graph gets no memory is undone and split again (prefill_refit). Each allocation the
// capture and the apply make fails in turn, then none fails: the undo must succeed, allocate nothing, and leave
// the caches as they were.
static void undo_every_failure(const char * name, const std::function<std::unique_ptr<llama_memory_context_i>()> & make,
                               const std::function<bool()> & unchanged) {
    size_t total = 0;
    {
        auto context = make();
        const auto start = allocations.load();
        require_named(context->apply_precompute(), name, "apply failed");
        total = allocations.load() - start;
        require_named(context->cancel_precompute() && unchanged(), name, "undo after a full apply failed");
    }
    for (size_t budget = 0; budget <= total + 1; ++budget) {
        auto context = make();
        fail_after = (long) budget;
        try { (void) context->apply_precompute(); } catch (const std::bad_alloc &) {}
        fail_after = 0;
        const auto a = allocations.load();
        const bool undone = context->cancel_precompute();
        const auto b = allocations.load();
        fail_after = -1;
        require_named(undone && a == b, name, "undo allocated or failed");
        require_named(unchanged(), name, "caches changed after the undo");
    }
}
// Qwen3.6 and the other hybrid models: a prompt from position 0 (nothing reused) and one after a kept prefix.
static void recurrent_and_hybrid_undo(llama_model & model) {
    for (const bool prefix : {false, true}) {
        const auto first  = prefix ? span(0, 11) : std::vector<llama_pos>();
        const auto prompt = prefix ? span(11, 10) : span(0, 10);
        const llama_pos last = prefix ? 10 : -1;

        llama_memory_recurrent recr(model, GGML_TYPE_F32, GGML_TYPE_F32, false, 1, 1, 0, {});
        if (prefix) { require(recr.find_slot(batch(first)), "recurrent prefix"); }
        const auto recr_saved = recr.save_metadata();
        undo_every_failure("recurrent",
            [&] { return std::make_unique<llama_memory_recurrent_context>(&recr, std::vector<llama_ubatch>{batch(prompt)}); },
            [&] { return same_recurrent(recr, *recr_saved) && recr.seq_pos_max(0) == last; });

        llama_memory_hybrid hybrid(model, GGML_TYPE_F32, GGML_TYPE_F32, false, 32, 1, 0, LLAMA_SWA_TYPE_NONE,
                                   GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, false, true);
        if (prefix) {
            hybrid.get_mem_attn()->apply_ubatch(slot(cells_of(first)), batch(first));
            require(hybrid.get_mem_recr()->find_slot(batch(first)), "hybrid recurrent prefix");
        }
        const auto hybrid_saved = hybrid.get_mem_recr()->save_metadata();
        undo_every_failure("hybrid",
            [&] { return std::make_unique<llama_memory_hybrid_context>(&hybrid,
                      llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))}, std::vector<llama_ubatch>{batch(prompt)}); },
            [&] { return same_recurrent(*hybrid.get_mem_recr(), *hybrid_saved) &&
                      hybrid.get_mem_attn()->seq_pos_max(0) == last && hybrid.get_mem_recr()->seq_pos_max(0) == last; });

        llama_memory_hybrid_iswa iswa(model, GGML_TYPE_F32, GGML_TYPE_F32, false, true, 32, 16, 1,
                                      GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, false, true);
        auto * base = iswa.get_mem_attn()->get_base();
        auto * swa  = iswa.get_mem_attn()->get_swa();
        if (prefix) {
            base->apply_ubatch(slot(cells_of(first)), batch(first));
            swa->apply_ubatch(slot(cells_of(first)), batch(first));
            require(iswa.get_mem_recr()->find_slot(batch(first)), "hybrid iswa recurrent prefix");
        }
        const auto iswa_saved = iswa.get_mem_recr()->save_metadata();
        const llama_pos swa_min = swa->seq_pos_min(0);
        undo_every_failure("hybrid iswa",
            [&] { return std::make_unique<llama_memory_hybrid_iswa_context>(&iswa,
                      llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))},
                      llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))}, std::vector<llama_ubatch>{batch(prompt)}); },
            [&] { return same_recurrent(*iswa.get_mem_recr(), *iswa_saved) && base->seq_pos_max(0) == last &&
                      swa->seq_pos_max(0) == last && swa->seq_pos_min(0) == swa_min; });

        // qwen4exp: the indexer cache and the pool layout too
        model.hparams.indexer_kpool = 2;
        llama_memory_hybrid_idx idx(model, GGML_TYPE_F32, GGML_TYPE_F32, false, 32, 1, 0, LLAMA_SWA_TYPE_NONE,
                                    GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, false, true, nullptr, nullptr,
                                    [](int32_t) { return true; });
        model.hparams.indexer_kpool = 0;
        require(idx.get_mem_idx() != nullptr && idx.get_kpool() == 2, "indexer cache setup");
        if (prefix) {
            idx.get_mem_attn()->apply_ubatch(slot(cells_of(first)), batch(first));
            idx.get_mem_idx()->apply_ubatch(slot(cells_of(first)), batch(first));
            require(idx.get_mem_recr()->find_slot(batch(first)), "hybrid idx recurrent prefix");
            (void) idx.kpool_layout_update();
        }
        const auto idx_saved = idx.get_mem_recr()->save_metadata();
        const auto make_idx = [&] { return std::make_unique<llama_memory_hybrid_idx_context>(&idx,
            llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))},
            llama_kv_cache::slot_info_vec_t{slot(cells_of(prompt))}, std::vector<llama_ubatch>{batch(prompt)}); };
        undo_every_failure("hybrid idx", make_idx,
            [&] { return same_recurrent(*idx.get_mem_recr(), *idx_saved) && idx.get_mem_attn()->seq_pos_max(0) == last &&
                      idx.get_mem_idx()->seq_pos_max(0) == last; });
        // the dropped layout is rebuilt from the restored cells when the prompt is applied again
        auto applied = make_idx();
        require(applied->apply_precompute(), "hybrid idx apply after an undo");
        applied->submit_precompute();
        require(idx.get_mem_idx()->seq_pos_max(0) == prompt.back(), "hybrid idx apply after an undo did not publish");
    }
}

// The refit's ubatch search, whatever probe it ends on: the graph left reserved is the one of the size it returns.
// Under live non-monotonic OS/device memory, if re-reserving the discovered ceiling fails, search falls back downward
// to the largest size that still fits (or 0 if nothing fits) instead of failing immediately.
static void refit_search_holds_selected() {
    struct search_case { uint32_t target, fits; bool again; uint32_t expect; const char * name; };
    for (const auto & c : {search_case{48040, 25856, true, 25856, "ends refused"},
                           search_case{35418, 18432, true, 18432, "ends accepted"},
                           search_case{48040, 25856, false, 25600, "second reserve refused falls back"}}) {
        uint32_t held = 0, last = 0;
        bool reserved_fits = false;
        const uint32_t got = llama_prefill_ubatch_search(c.target, 1, [&](uint32_t n) {
            bool ok = n <= c.fits && !(n == c.fits && reserved_fits && !c.again);
            reserved_fits = reserved_fits || (ok && n == c.fits);
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got == c.expect, c.name, "search selected another size");
        require_named(got == 0 || (held == got && last == got), c.name, "the graph held is not the selected size's");
    }

    // Non-monotonic headroom drop mid-search: ceiling drops from 25856 to 12000 once 25856 is probed.
    {
        uint32_t limit = 25856, held = 0, last = 0;
        bool dropped = false;
        const uint32_t got = llama_prefill_ubatch_search(48040, 1, [&](uint32_t n) {
            const bool ok = n <= limit;
            if (ok && n == 25856 && !dropped) {
                limit = 12000;
                dropped = true;
            }
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got == 11776, "mid-search drop", "search did not converge to dropped ceiling");
        require_named(held == got && last == got, "mid-search drop", "held reservation mismatch");
    }

    // Non-monotonic total exhaustion: after initial ceiling succeeds, even ubatch=1 refuses.
    {
        uint32_t limit = 25856, held = 0;
        bool dropped = false;
        const uint32_t got = llama_prefill_ubatch_search(48040, 1, [&](uint32_t n) {
            const bool ok = n <= limit;
            if (ok && n == 25856 && !dropped) {
                limit = 0;
                dropped = true;
            }
            held = ok ? n : 0;
            return ok;
        });
        require_named(got == 0 && held == 0, "total exhaustion", "expected 0 when all smaller sizes fail");
    }

    // Non-monotonic drop down to 1-token fallback.
    {
        uint32_t limit = 25856, held = 0, last = 0;
        bool dropped = false;
        const uint32_t got = llama_prefill_ubatch_search(48040, 1, [&](uint32_t n) {
            const bool ok = n <= limit;
            if (ok && n == 25856 && !dropped) {
                limit = 1;
                dropped = true;
            }
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got == 1 && held == 1 && last == 1, "drop to 1-token", "failed to fall back to 1 token");
    }

    // Continuous adversarial headroom drain on every probe: must terminate in O(log target) probes
    // and hold the returned size.
    {
        uint32_t limit = 30000, held = 0, last = 0, probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(65536, 1, [&](uint32_t n) {
            ++probes;
            const bool ok = n <= limit;
            limit = limit > 800 ? limit - 800 : 1024;
            held = ok ? n : 0;
            last = n;
            return ok;
        });
        require_named(got > 0 && held == got && last == got, "continuous drain", "did not hold returned size");
        require_named(probes <= 48, "continuous drain", "probe count was not O(log target)");
    }
}

static void resident_prefill_ubatch_and_homes_protection() {
    // Unheld-aware ubatch target: cap causal prompts at 2048 when zero routed layers are unheld,
    // keep the full configured ubatch whenever any routed layer is unheld or attention is non-causal.
    require(llama_prefill_target_ubatch(16384, 32768, 1, /*causal=*/true, /*unheld=*/0) == 2048,
            "fully resident causal long prompt should cap at 2048");
    require(llama_prefill_target_ubatch(0, 32768, 1, true, 0) == 2048,
            "unspecified token count with zero unheld layers should cap at 2048");
    require(llama_prefill_target_ubatch(1024, 32768, 1, true, 0) == 1024,
            "short resident prompt should keep its exact token count");
    require(llama_prefill_target_ubatch(16384, 512, 1, true, 0) == 512,
            "resident cap must not raise a smaller configured ubatch");
    require(llama_prefill_target_ubatch(16384, 32768, 256, true, 0) == 2048,
            "resident cap must align with dividing granularity");
    require(llama_prefill_target_ubatch(16384, 32768, 300, true, 0) == 1800,
            "resident cap must round down to a granularity multiple");
    require(llama_prefill_target_ubatch(16384, 32768, 4096, true, 0) == 4096,
            "resident cap must respect granularity larger than 2048");
    require(llama_prefill_target_ubatch(16384, 32768, 1, /*causal=*/false, 0) == 16384,
            "non-causal prompt must never split below requested tokens");
    require(llama_prefill_target_ubatch(16384, 32768, 1, true, /*unheld=*/1) == 16384,
            "any unheld routed layer must preserve one-pass ubatch amortization");
    require(llama_prefill_target_ubatch(16384, 32768, 1, true, /*unheld=*/40) == 16384,
            "spilled model must preserve full configured ubatch");

    // Refit-before-evict predicate: protect GPU-homed expert layers while a refittable causal prompt
    // exceeds the 512-token floor, and allow elastic eviction once ubatch <= 512 or outside refit.
    require(llama_prefill_refit_protects_homes(true, true, true, true, 16384, 1ULL << 30),
            "16K refittable prompt with homed experts must protect homes");
    require(llama_prefill_refit_protects_homes(true, true, true, true, 513, 1),
            "513-token refittable prompt must protect homes");
    require(!llama_prefill_refit_protects_homes(true, true, true, true, 512, 1ULL << 30),
            "512-token floor must allow evicting homed experts if needed");
    require(!llama_prefill_refit_protects_homes(true, true, true, true, 256, 1ULL << 30),
            "below-floor prompt must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, true, true, true, 16384, 0),
            "no held expert bytes needs no homes protection");
    require(!llama_prefill_refit_protects_homes(false, true, true, true, 16384, 1ULL << 30),
            "decode step must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, false, true, true, 16384, 1ULL << 30),
            "non-actual-shape reserve must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, true, false, true, 16384, 1ULL << 30),
            "already-reserved prompt pass must allow eviction");
    require(!llama_prefill_refit_protects_homes(true, true, true, false, 16384, 1ULL << 30),
            "non-causal prompt cannot refit smaller ubatch and must allow eviction");

    // Generalized refit-before-evict predicate: protects any resident state (expert homes,
    // dense homes, or spillable resident KV layers) above the 512-token floor even when no
    // expert layers are homed on the device (e.g., unified-memory Vulkan or streamed MoE).
    require(llama_prefill_refit_before_evict(true, true, true, true, 16384, true),
            "16K refittable prompt with protected resident state must refit before spilling/evicting");
    require(llama_prefill_refit_before_evict(true, true, true, true, 513, true),
            "513-token refittable prompt with protected resident state must refit first");
    require(!llama_prefill_refit_before_evict(true, true, true, true, 512, true),
            "512-token floor must allow spilling/evicting if needed");
    require(!llama_prefill_refit_before_evict(true, true, true, true, 16384, false),
            "no protected resident state needs no refit-before-evict guard");
    require(!llama_prefill_refit_before_evict(false, true, true, true, 16384, true),
            "decode step must allow spilling/evicting");
    require(!llama_prefill_refit_before_evict(true, true, true, false, 16384, true),
            "non-causal prompt cannot refit smaller ubatch and must allow spilling/evicting");

    // End-to-end refit search simulation:
    // Case A: GPU has room for ubatch <= 2048 alongside 4 homed layers -> shrinks to 2048 with 0 evictions.
    {
        size_t held_layers = 4;
        size_t evictions = 0;
        const size_t layer_bytes = 512ULL << 20;
        const size_t base_free = 1024ULL << 20; // fits 2048 tokens (512 KiB/token = 1024 MiB)
        const uint32_t got = llama_prefill_ubatch_search(16384, 1, [&](uint32_t n) {
            const size_t need = size_t(n) * (512ULL << 10);
            const size_t avail = base_free + (4 - held_layers) * layer_bytes;
            if (need <= avail) {
                return true;
            }
            if (!llama_prefill_refit_protects_homes(true, true, true, true, n, held_layers * layer_bytes) &&
                    held_layers > 0) {
                --held_layers;
                ++evictions;
                return need <= base_free + (4 - held_layers) * layer_bytes;
            }
            return false;
        });
        require(got == 2048 && held_layers == 4 && evictions == 0,
                "refit-first search should shrink oversized prompt to 2048 with zero expert evictions");
    }

    // Case B: Tight KV cache leaves room for only 128 MiB -> probes > 512 refuse with 0 evictions,
    // and probe 512 evicts one tail layer to succeed rather than collapsing to ubatch=1.
    {
        size_t held_layers = 4;
        size_t evictions = 0;
        const size_t layer_bytes = 512ULL << 20;
        const size_t base_free = 128ULL << 20; // 512 tokens needs 256 MiB -> requires evicting 1 layer
        const uint32_t got = llama_prefill_ubatch_search(16384, 1, [&](uint32_t n) {
            const size_t need = size_t(n) * (512ULL << 10);
            const size_t avail = base_free + (4 - held_layers) * layer_bytes;
            if (need <= avail) {
                return true;
            }
            if (!llama_prefill_refit_protects_homes(true, true, true, true, n, held_layers * layer_bytes) &&
                    held_layers > 0) {
                --held_layers;
                ++evictions;
                return need <= base_free + (4 - held_layers) * layer_bytes;
            }
            return false;
        });
        require(got >= 512 && held_layers == 3 && evictions == 1,
                "tight KV search should refuse >512 probes without eviction and evict one tail layer at floor");
    }

    // Dense refit-before-evict predicate and unified search floor (LLAMA_PREFILL_DENSE_HOMES_FLOOR = 64):
    require(llama_prefill_refit_before_evict(true, true, true, true, 512, true, LLAMA_PREFILL_DENSE_HOMES_FLOOR),
            "512-token dense prompt must protect homes/KV");
    require(llama_prefill_refit_before_evict(true, true, true, true, 65, true, LLAMA_PREFILL_DENSE_HOMES_FLOOR),
            "65-token dense prompt must protect homes/KV above 64-token floor");
    require(!llama_prefill_refit_before_evict(true, true, true, true, 64, true, LLAMA_PREFILL_DENSE_HOMES_FLOOR),
            "64-token dense floor must allow eviction/spill");
    require(!llama_prefill_refit_before_evict(true, true, true, false, 512, true, LLAMA_PREFILL_DENSE_HOMES_FLOOR),
            "unsplittable dense prompt (non-causal or pooled) must allow eviction/spill");
    require(!llama_prefill_refit_before_evict(false, true, true, true, 512, true, LLAMA_PREFILL_DENSE_HOMES_FLOOR),
            "dense decode step must allow eviction/spill");
    require(!llama_prefill_refit_before_evict(true, false, true, true, 512, true, LLAMA_PREFILL_DENSE_HOMES_FLOOR),
            "post-submission dense ubatch (refit disabled) must allow eviction/spill");

    // Case D1: Dense refit (failed=512, floor=64) with an underestimated initial_probe=32 (<= 64).
    // Search must defer the sub-floor hint, probe (64, 512) first, and land on 128 with 0 evictions.
    {
        size_t held_layers = 4;
        size_t evictions = 0;
        const size_t layer_bytes = 256ULL << 20;
        const size_t base_free = 128ULL << 20; // fits up to 128 tokens at 1 MiB/token
        llama_prefill_ubatch_hint hint;
        hint.homes_floor           = LLAMA_PREFILL_DENSE_HOMES_FLOOR;
        hint.min_step              = LLAMA_PREFILL_DENSE_HOMES_FLOOR;
        hint.initial_probe         = 32; // below dense floor; must be deferred until >64 is exhausted
        hint.target_already_failed = true;
        std::vector<uint32_t> probed;
        const uint32_t got = llama_prefill_ubatch_search(512, 1, [&](uint32_t n) {
            probed.push_back(n);
            const size_t need = size_t(n) * (1ULL << 20);
            const size_t avail = base_free + (4 - held_layers) * layer_bytes;
            if (need <= avail) {
                return true;
            }
            if (!llama_prefill_refit_before_evict(true, true, true, true, n, held_layers > 0, hint.homes_floor) &&
                    held_layers > 0) {
                --held_layers;
                ++evictions;
                return need <= base_free + (4 - held_layers) * layer_bytes;
            }
            return false;
        }, hint);
        require(got == 128 && held_layers == 4 && evictions == 0,
                "dense search must defer sub-64 hint, probe >64 first, and fit 128 with zero evictions");
        require(!probed.empty() && probed.front() > LLAMA_PREFILL_DENSE_HOMES_FLOOR,
                "dense search must not probe <=64 before exhausting >64");
    }

    // Case D2: Tight dense budget (only 32 MiB free before eviction) -> probes > 64 refuse with
    // zero evictions, then crossing down to <= 64 evicts one tail layer to succeed at 64.
    {
        size_t held_layers = 4;
        size_t evictions = 0;
        const size_t layer_bytes = 64ULL << 20;
        const size_t base_free = 32ULL << 20; // 65 tokens needs 65 MiB -> >64 fails; 64 evicts 1 layer (96 MiB)
        llama_prefill_ubatch_hint hint;
        hint.homes_floor           = LLAMA_PREFILL_DENSE_HOMES_FLOOR;
        hint.min_step              = LLAMA_PREFILL_DENSE_HOMES_FLOOR;
        hint.target_already_failed = true;
        const uint32_t got = llama_prefill_ubatch_search(512, 1, [&](uint32_t n) {
            const size_t need = size_t(n) * (1ULL << 20);
            const size_t avail = base_free + (4 - held_layers) * layer_bytes;
            if (need <= avail) {
                return true;
            }
            if (!llama_prefill_refit_before_evict(true, true, true, true, n, held_layers > 0, hint.homes_floor) &&
                    held_layers > 0) {
                --held_layers;
                ++evictions;
                return need <= base_free + (4 - held_layers) * layer_bytes;
            }
            return false;
        }, hint);
        require(got >= 64 && held_layers == 3 && evictions == 1,
                "tight dense search must exhaust >64 cleanly and evict once at the 64-token floor");
    }

    // One-shot estimator & chunk-boundary snapping (e.g. 2669 tokens @ 0.263 MiB/tok):
    // 2048 fails (needed ~538.6 MiB); with 255 MiB available, raw = floor(0.95*2048*255/538.6) = 921
    // -> snaps to 896 (3 balanced chunks: ceil(2669/896)=3). Because 2 chunks could still fit below
    // 2048, search climbs upward to the largest fitting aligned size and re-holds 896 when none fits.
    {
        const uint64_t needed = uint64_t(2048.0 * 0.263 * 1048576.0);
        const uint64_t avail  = uint64_t(255.0 * 1048576.0);
        const uint32_t est = llama_prefill_estimate_ubatch(2048, 2669, 1, avail, needed, 128);
        require(est == 896, "2669-token 255 MiB estimate should pick 896 (3 chunks, not 768 = 4 chunks)");
        uint32_t probes = 0, held = 0;
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 2669;
        hint.initial_probe         = est;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        const uint32_t got = llama_prefill_ubatch_search(2048, 1, [&](uint32_t n) {
            ++probes;
            const bool ok = n <= 960;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(got == 896 && held == 896 && probes == 5,
                "guided search verifies larger aligned sizes and re-holds 896 when none fits");

        // When 896 was underestimated and 2 chunks actually fit, search climbs to the largest fitting
        // aligned size (1408 at limit=1500, and 1536 at limit=1600 to shrink the tail pass).
        probes = 0;
        held = 0;
        const uint32_t climbed = llama_prefill_ubatch_search(2048, 1, [&](uint32_t n) {
            ++probes;
            const bool ok = n <= 1500;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(climbed == 1408 && held == 1408 && probes == 5,
                "guided search must climb from 896 to 1408 and hold 1408 when limit=1500");

        held = 0;
        const uint32_t climbed_hi = llama_prefill_ubatch_search(2048, 1, [&](uint32_t n) {
            const bool ok = n <= 1600;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(climbed_hi == 1536 && held == 1536,
                "guided search must keep climbing among equal-pass candidates to 1536 when limit=1600");
    }

    // A repeat failure can give no useful estimate or suggest a needlessly tiny pass.
    for (uint32_t initial : {0u, 106u, 16128u}) {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = 23520;
        hint.initial_probe = initial;
        hint.min_step = 128;
        hint.target_already_failed = hint.repeated_refit = true;
        uint32_t probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(16256, 1, [&](uint32_t) { ++probes; return true; }, hint);
        require(got == 8064 && probes == 1, "repeated real-graph refusal must back off geometrically");
    }

    const uint64_t bytes_per_row = 512ULL << 10;
    // Synthetic 4 GiB UMA heap. The Q3_K pass holds 8,192,000 bytes at 256 rows
    // and 4,915,200 at 128. Releasing it folds into proportional needed_bytes (not fixed keep),
    // while trimming other caches increases available headroom.
    const auto pass_bytes = [](uint32_t rows) { return rows > 1 ? 1638400u + rows * 25600u : 0u; };
    struct refit_case { uint32_t target, room_mib, trim_mib, expected, max_probes; };
    for (const auto c : {refit_case{256, 68, 0, 121, 3}, refit_case{128, 34, 0, 60, 3}, refit_case{256, 68, 8, 128, 1}}) {
        const size_t headroom = size_t(256) << 20;
        const size_t capacity = headroom + (size_t(c.room_mib) << 20);
        size_t available = capacity - pass_bytes(c.target);
        ggml_backend_device device{};
        device.context = &available;
        device.iface.get_memory = [](ggml_backend_dev_t dev, size_t * free, size_t * total) {
            *total = size_t(4) << 30;
            *free = *static_cast<size_t *>(dev->context);
        };
        llama_prefill_refit_failure fail;
        fail.valid = true;
        fail.failed_ubatch = c.target;
        fail.limiting_dev = &device;
        fail.limiting_keep = headroom;
        fail.avail_bytes = available - headroom;
        fail.needed_bytes = c.target * bytes_per_row;
        llama_prefill_rollback_pass(&device, fail, [&]() { available += pass_bytes(c.target); });
        require(available == capacity, "refit must release the entire failed pass");
        require(fail.limiting_keep == headroom, "pass rollback must not inflate fixed limiting_keep");
        require(fail.needed_bytes == c.target * bytes_per_row + pass_bytes(c.target),
                "pass rollback must fold released pass memory into proportional needed_bytes");
        available += size_t(c.trim_mib) << 20;
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = c.target;
        hint.min_step = 128;
        hint.target_already_failed = true;
        const uint64_t avail_est = llama_prefill_effective_avail_bytes(
            available, size_t(4) << 30, fail.limiting_keep, 0);
        hint.initial_probe = llama_prefill_estimate_ubatch(c.target, c.target, 1,
                avail_est, fail.needed_bytes, hint.min_step);
        uint32_t probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(c.target, 1, [&](uint32_t n) {
            ++probes;
            return n * bytes_per_row + pass_bytes(n) <= available - headroom;
        }, hint);
        require(got == c.expected && probes <= c.max_probes,
                "refit must credit real cache gains while scaling pass working memory with ubatch");
    }
    {
        llama_prefill_refit_failure fail;
        bool released = false;
        llama_prefill_rollback_pass(nullptr, fail, [&]() { released = true; });
        require(released && fail.limiting_keep == 0 && fail.needed_bytes == 0,
                "host refusals must roll back even without device telemetry");
    }

    // The geometric probe can fail even though the measured estimate below one search step fits.
    // Above the 512 homes-protection floor, search probes (512, failed) before touching <= 512,
    // and still preserves the usable sub-step estimate when all larger sizes fail.
    for (uint32_t target : {256u, 16256u}) {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = target == 256 ? 3840 : 23520;
        hint.min_step = 128;
        hint.target_already_failed = hint.repeated_refit = true;
        hint.initial_probe = llama_prefill_estimate_ubatch(target, hint.requested_tokens, 1,
                56ULL << 20, target * bytes_per_row, hint.min_step);
        std::vector<uint32_t> probes;
        const uint32_t got = llama_prefill_ubatch_search(target, 1, [&](uint32_t n) {
            probes.push_back(n);
            return n <= 112;
        }, hint);
        require(got == 106, "a rejected half-size probe must preserve a usable sub-step estimate");
        if (target == 256) {
            require(probes == std::vector<uint32_t>{128, 106},
                    "below homes floor, rejected half-size probe jumps straight to sub-step estimate");
        } else {
            bool saw_above_floor = false;
            bool saw_at_or_below_floor_before_513 = false;
            bool saw_513 = false;
            for (uint32_t p : probes) {
                if (p > LLAMA_PREFILL_REFIT_HOMES_FLOOR) { saw_above_floor = true; }
                if (p == LLAMA_PREFILL_REFIT_HOMES_FLOOR + 1) { saw_513 = true; }
                if (p <= LLAMA_PREFILL_REFIT_HOMES_FLOOR && !saw_513) { saw_at_or_below_floor_before_513 = true; }
            }
            require(saw_above_floor && saw_513 && !saw_at_or_below_floor_before_513 && probes.back() == 106,
                    "above homes floor, search must exhaust >512 probes before crossing to sub-step estimate");
        }
        require(llama_prefill_ubatch_search(target, 1, [](uint32_t) { return false; }, hint) == 0,
                "report failure when even one row is refused");
    }

    // Admitting a refitted batch clears only that probe, even when the next graph is the same size.
    {
        llama_prefill_refit_state state;
        state.trimmed = true;
        state.probed_ubatch = 16256;
        require(state.repeated(16256) && !state.repeated(8192), "only a refused stand-in is a repeat");
        state.admitted();
        require(state.trimmed, "successful admission must keep the per-request trim history");
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens = 23520;
        hint.min_step = 128;
        hint.target_already_failed = true;
        hint.repeated_refit = state.repeated(16256);
        hint.initial_probe = llama_prefill_estimate_ubatch(16256, hint.requested_tokens, 1,
                16000 * bytes_per_row, 16256 * bytes_per_row, hint.min_step);
        uint32_t probes = 0;
        const uint32_t got = llama_prefill_ubatch_search(16256, 1, [&](uint32_t n) {
            ++probes;
            return n <= 16000;
        }, hint);
        require(got == 11776 && probes == 1, "a fresh refusal after admission must use current telemetry");
    }

    // Chunk boundary beats step=128 when it cuts chunk count (2669 tokens: ceil(2669/2)=1335 -> 1344).
    {
        const uint32_t est = llama_prefill_estimate_ubatch(2048, 2669, 1, 700, 1000, 128);
        require(est == 1344, "estimator should pick 1344 (2 chunks) over 1280 (3 chunks)");
    }

    // Slight linear overestimate (1344 fails when limit=1000) steps down directly to 896 (3 chunks) in 2 probes.
    {
        uint32_t probes = 0;
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 2669;
        hint.initial_probe         = 1344;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        const uint32_t got = llama_prefill_ubatch_search(2048, 1, [&](uint32_t n) {
            ++probes;
            return n <= 1000;
        }, hint);
        require(got == 896 && probes == 2, "slight overestimate steps down to 3-chunk boundary 896 in 2 probes");
    }

    // Must not drop across LLAMA_PREFILL_REFIT_HOMES_FLOOR (512) solely to shrink same-chunk balance.
    {
        // raw = floor(0.95 * 2048 * 340 / 1000) = 661 -> snapped = 640 (> 512, 4 chunks for 2000),
        // whereas ceil(2000/4) = 500 -> aligned 512 (<= 512). Keep 640 to protect GPU-homed experts.
        const uint32_t est = llama_prefill_estimate_ubatch(2048, 2000, 1, 340, 1000, 128);
        require(est == 640, "estimator must keep 640 rather than crossing 512 homes-protection floor");
    }

    // Non-power-of-two granularity respected by estimator.
    {
        const uint32_t est = llama_prefill_estimate_ubatch(2400, 5000, 300, 550, 1000, 128);
        require(est > 0 && est % 300 == 0 && est < 2400, "estimator preserves exact granularity alignment");
    }
}

static void rollback_pass_scales_with_ubatch() {
    // Reproduce a long 49,377-token prompt on a 24 GiB discrete GPU where F_total - keep is just
    // 2 MiB above P(49377) (~1.15 GiB). Folding P(49377) into fixed limiting_keep collapsed avail
    // to ~2 MiB (initial_probe = 4); folding it into proportional needed_bytes keeps the estimate
    // near the true ceiling (>= 2048).
    constexpr uint32_t target = 49377;
    constexpr uint64_t total  = 24ULL << 30;
    constexpr uint64_t keep   = 128ULL << 20;
    const auto graph_bytes = [](uint32_t rows) -> uint64_t {
        return uint64_t(rows) * (384ULL << 10);
    };
    const auto pass_bytes = [](uint32_t rows) -> uint64_t {
        return rows > 1 ? (16ULL << 20) + uint64_t(rows) * (24ULL << 10) : 0ULL;
    };

    const uint64_t p_failed = pass_bytes(target);
    const uint64_t g_failed = graph_bytes(target);
    const uint64_t f_total  = keep + p_failed + (2ULL << 20);
    size_t available = size_t(f_total - p_failed);
    ggml_backend_device device{};
    device.context = &available;
    device.iface.get_memory = [](ggml_backend_dev_t dev, size_t * free, size_t * total_out) {
        *total_out = size_t(total);
        *free = *static_cast<size_t *>(dev->context);
    };

    llama_prefill_refit_failure fail;
    fail.valid         = true;
    fail.failed_ubatch = target;
    fail.limiting_dev  = &device;
    fail.limiting_keep = keep;
    fail.avail_bytes   = available > keep ? available - keep : 0;
    fail.needed_bytes  = g_failed;

    llama_prefill_rollback_pass(&device, fail, [&]() { available += size_t(p_failed); });
    require(available == size_t(f_total), "rollback_pass_scales_with_ubatch: pass was not fully released");
    require(fail.limiting_keep == keep, "rollback_pass_scales_with_ubatch: pass bytes leaked into limiting_keep");
    require(fail.needed_bytes == g_failed + p_failed, "rollback_pass_scales_with_ubatch: needed_bytes missing pass");
    require(fail.avail_bytes == f_total - keep, "rollback_pass_scales_with_ubatch: avail_bytes not restored");

    const uint64_t avail_for_est = llama_prefill_effective_avail_bytes(available, total, fail.limiting_keep, 0);
    const uint32_t est = llama_prefill_estimate_ubatch(target, target, 1, avail_for_est, fail.needed_bytes, 128);
    require(est >= 2048, "rollback_pass_scales_with_ubatch: initial_probe collapsed instead of scaling with ubatch");

    llama_prefill_ubatch_hint hint;
    hint.requested_tokens      = target;
    hint.initial_probe         = est;
    hint.min_step              = 128;
    hint.target_already_failed = true;
    uint32_t held = 0;
    const uint32_t got = llama_prefill_ubatch_search(target, 1, [&](uint32_t n) {
        const bool ok = graph_bytes(n) + pass_bytes(n) <= f_total - keep;
        held = ok ? n : 0;
        return ok;
    }, hint);
    // True ceiling ~= 2909 (step-128 ceiling = 2816 -> 18 chunks). Refit must climb all the way
    // to the largest fitting aligned size on the 128-token search grid (2816, not 4).
    const uint32_t true_ceiling = uint32_t((f_total - keep - (16ULL << 20)) / ((384ULL + 24ULL) << 10));
    const uint32_t step_ceiling = (true_ceiling / 128) * 128;
    const uint32_t optimal_chunks = (target + step_ceiling - 1) / step_ceiling;
    require(got == step_ceiling && held == step_ceiling && got >= 2048 && got <= true_ceiling &&
            (target + got - 1) / got == optimal_chunks,
            "rollback_pass_scales_with_ubatch: refit did not climb to aligned ceiling");
}

static void search_climbs_past_underestimated_initial_probe() {
    // Case 1: Adversarial initial_probe = 4 on 49,377 tokens (true limit 6144) must climb to 6144
    // and never touch <= 512 while > 512 fits.
    {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 49377;
        hint.initial_probe         = 4;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        std::vector<uint32_t> probes;
        const uint32_t got = llama_prefill_ubatch_search(49377, 1, [&](uint32_t n) {
            probes.push_back(n);
            return n <= 6144;
        }, hint);
        require(got == 6144, "adversarial initial_probe=4 on 49377 must climb to 6144");
        for (uint32_t p : probes) {
            require(p > LLAMA_PREFILL_REFIT_HOMES_FLOOR,
                    "adversarial initial_probe=4 must not probe <= 512 before exhausting > 512");
        }
    }

    // Case 2: Underestimated initial_probe = 768 (> 512) on 49,377 tokens (true limit 6144) must climb to 6144.
    {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 49377;
        hint.initial_probe         = 768;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        const uint32_t got = llama_prefill_ubatch_search(49377, 1, [&](uint32_t n) {
            return n <= 6144;
        }, hint);
        require(got == 6144, "underestimated initial_probe=768 must climb upward to 6144");
    }

    // Case 3: initial_probe = 122 on 557 tokens (true limit 512) must probe (512, 557) BEFORE touching <= 512,
    // and climb to 512 (or chunk-optimal 2 chunks when requested_tokens = 557).
    {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 0;
        hint.initial_probe         = 122;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        std::vector<uint32_t> probes;
        const uint32_t got = llama_prefill_ubatch_search(557, 1, [&](uint32_t n) {
            probes.push_back(n);
            return n <= 512;
        }, hint);
        require(got == 512, "initial_probe=122 on 557 (limit=512) must climb to 512");
        require(!probes.empty() && probes[0] > LLAMA_PREFILL_REFIT_HOMES_FLOOR && probes[0] < 557,
                "initial_probe=122 on 557 must probe (512, 557) before touching <= 512");
    }
    {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 557;
        hint.initial_probe         = 122;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        std::vector<uint32_t> probes;
        uint32_t held = 0;
        const uint32_t got = llama_prefill_ubatch_search(557, 1, [&](uint32_t n) {
            probes.push_back(n);
            const bool ok = n <= 512;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(!probes.empty() && probes[0] > LLAMA_PREFILL_REFIT_HOMES_FLOOR && probes[0] < 557,
                "557-token prompt must probe (512, 557) before touching <= 512");
        require(got == 512 && held == 512,
                "557-token prompt with initial_probe=122 must climb to and hold 512 (512+45, not 384+173)");
    }
    {
        // When 540 actually fits above the 512 homes-protection floor, zero <= 512 probes may run.
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 557;
        hint.initial_probe         = 122;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        std::vector<uint32_t> probes;
        const uint32_t got = llama_prefill_ubatch_search(557, 1, [&](uint32_t n) {
            probes.push_back(n);
            return n <= 540;
        }, hint);
        require(got > LLAMA_PREFILL_REFIT_HOMES_FLOOR && got <= 540,
                "557-token prompt with limit=540 must stay above 512 homes floor");
        for (uint32_t p : probes) {
            require(p > LLAMA_PREFILL_REFIT_HOMES_FLOOR,
                    "must not probe <= 512 when a size in (512, 557) fits");
        }
    }

    // Case 4: Provably chunk-optimal initial_probe (15381 -> 7744, 2 chunks) must still return in 1 probe.
    {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 15381;
        hint.initial_probe         = 7744;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        uint32_t probes = 0, held = 0;
        const uint32_t got = llama_prefill_ubatch_search(15381, 1, [&](uint32_t n) {
            ++probes;
            const bool ok = n <= 10000;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(got == 7744 && held == 7744 && probes == 1,
                "chunk-optimal 15381 -> 7744 must still short-circuit in 1 probe");
    }

    // Case 5 (deferred sub-floor hint must run right after (512, failed) fails, before coarse binary search <= 512):
    // Graph cost 150 + n MiB with 260 MiB avail on target=557 -> estimator yields 192.
    {
        const uint64_t avail  = 260ULL << 20;
        const uint64_t needed = (150ULL + 557ULL) << 20;
        const uint32_t est = llama_prefill_estimate_ubatch(557, 557, 1, avail, needed, 128);
        require(est == 192, "557-token 150+n MiB @ 260 MiB estimate should yield 192");

        // Subcase 5a: limit = 110 -> probes (512, 557) first, then tries deferred 192 (fails) -> step-down 64 (holds 64, 9 passes; not 1 = 557 passes).
        {
            llama_prefill_ubatch_hint hint;
            hint.requested_tokens      = 557;
            hint.initial_probe         = est;
            hint.min_step              = 128;
            hint.target_already_failed = true;
            std::vector<uint32_t> probes;
            uint32_t held = 0;
            const uint32_t got = llama_prefill_ubatch_search(557, 1, [&](uint32_t n) {
                probes.push_back(n);
                const bool ok = n <= 110;
                held = ok ? n : 0;
                return ok;
            }, hint);
            require(!probes.empty() && probes[0] > LLAMA_PREFILL_REFIT_HOMES_FLOOR && probes[0] < 557,
                    "deferred hint case 5a must probe (512, 557) first");
            require(got == 64 && held == 64 && (557 + got - 1) / got <= 9,
                    "deferred hint case 5a must evaluate step-down 64 instead of falling to 1");
        }

        // Subcase 5b: limit = 205 -> probes (512, 557) first, then tries deferred 192 -> holds 192 (3 passes; not 128 = 5 passes).
        {
            llama_prefill_ubatch_hint hint;
            hint.requested_tokens      = 557;
            hint.initial_probe         = est;
            hint.min_step              = 128;
            hint.target_already_failed = true;
            std::vector<uint32_t> probes;
            uint32_t held = 0;
            const uint32_t got = llama_prefill_ubatch_search(557, 1, [&](uint32_t n) {
                probes.push_back(n);
                const bool ok = n <= 205;
                held = ok ? n : 0;
                return ok;
            }, hint);
            require(!probes.empty() && probes[0] > LLAMA_PREFILL_REFIT_HOMES_FLOOR && probes[0] < 557,
                    "deferred hint case 5b must probe (512, 557) first");
            require(got >= 192 && got <= 205 && held == got && (557 + got - 1) / got <= 3,
                    "deferred hint case 5b must preserve 192 (3 passes) instead of dropping to 128");
        }

        // Subcase 5c: initial_probe = 600 (> 512) fails and p2 crosses <= 512 -> must probe (512, 600) first,
        // then evaluate deferred p2 without regressing to coarse binary search.
        {
            llama_prefill_ubatch_hint hint;
            hint.requested_tokens      = 700;
            hint.initial_probe         = 600;
            hint.min_step              = 128;
            hint.target_already_failed = true;
            std::vector<uint32_t> probes;
            uint32_t held = 0;
            const uint32_t got = llama_prefill_ubatch_search(700, 1, [&](uint32_t n) {
                probes.push_back(n);
                const bool ok = n <= 480;
                held = ok ? n : 0;
                return ok;
            }, hint);
            require(probes.size() >= 2 && probes[0] == 600 &&
                    probes[1] > LLAMA_PREFILL_REFIT_HOMES_FLOOR && probes[1] < 600,
                    "sub-floor p2 must probe (512, 600) before crossing <= 512");
            require(got >= 448 && got <= 480 && held == got && (700 + got - 1) / got == 2,
                    "sub-floor deferred p2 must still find 2-chunk ubatch <= 480");
        }
    }

    // Case 6 (unaligned initial_probe below target must still try larger step-aligned probe when it cuts chunks):
    // requested=1400, target=400, step=128, granularity=1, room=384 -> estimator returns 320 (5 passes);
    // search must climb to aligned 384 (4 passes) instead of stopping because 400 <= 320 + 128.
    {
        const uint32_t est = llama_prefill_estimate_ubatch(400, 1400, 1, 384, 400, 128);
        require(est == 320, "1400-token target=400 room=384 estimate should yield 320");
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 1400;
        hint.initial_probe         = est;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        uint32_t held = 0;
        const uint32_t got = llama_prefill_ubatch_search(400, 1, [&](uint32_t n) {
            const bool ok = n <= 384;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(got == 384 && held == 384 && (1400 + got - 1) / got == 4,
                "unaligned initial_probe=320 with target=400 must climb to aligned 384 (4 passes)");
    }

    // Case 7 (default path with no initial hint must prefer 512 + 45 over equal-pass 384 + 173):
    // For target=557, requested=557, step=128, granularity=1, limit=512, search must probe 513 first
    // to protect GPU-homed experts, then climb 256 -> 384 -> 512 and hold 512 (not stop at 384).
    {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 557;
        hint.initial_probe         = 0;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        std::vector<uint32_t> probes;
        uint32_t held = 0;
        const uint32_t got = llama_prefill_ubatch_search(557, 1, [&](uint32_t n) {
            probes.push_back(n);
            const bool ok = n <= 512;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(probes == std::vector<uint32_t>({513, 256, 384, 512}),
                "557-token default search with room for 512 must probe 513 then climb 256 -> 384 -> 512");
        require(got == 512 && held == 512,
                "557-token default search with room for 512 must select and hold 512 (512+45, not 384+173)");
    }

    // Deferred step-down p2 must not trigger a second step-down when it also fails:
    // target=557, requested=557, initial_probe=547 (fails -> deferred p2=419), limit=384 ->
    // probes 547, 513, 419, then binary searches to 384 rather than stepping down again to 291.
    {
        llama_prefill_ubatch_hint hint;
        hint.requested_tokens      = 557;
        hint.initial_probe         = 547;
        hint.min_step              = 128;
        hint.target_already_failed = true;
        std::vector<uint32_t> probes;
        uint32_t held = 0;
        const uint32_t got = llama_prefill_ubatch_search(557, 1, [&](uint32_t n) {
            probes.push_back(n);
            const bool ok = n <= 384;
            held = ok ? n : 0;
            return ok;
        }, hint);
        require(probes == std::vector<uint32_t>({547, 513, 419, 128, 256, 384}),
                "deferred p2 failure must enter binary search instead of performing a second step-down");
        require(got == 384 && held == 384,
                "deferred p2 failure on 557 with room for 384 must select and hold 384");
    }
}

static void reclaimable_elastic_tier_avail() {
    constexpr uint64_t total       = 24ULL << 30;
    constexpr uint64_t free_raw    = 256ULL << 20;
    constexpr uint64_t keep        = 128ULL << 20;
    constexpr uint64_t reclaimable = 10ULL << 30;

    // Without reclaimable elastic tier bytes, raw availability collapses to 128 MiB.
    const uint64_t without_tier = llama_prefill_effective_avail_bytes(free_raw, total, keep, 0);
    require(without_tier == (128ULL << 20), "raw free minus keep should equal 128 MiB");

    // With 10 GiB of reclaimable elastic tier blocks, availability reflects the true ~10.125 GiB headroom.
    const uint64_t with_tier = llama_prefill_effective_avail_bytes(free_raw, total, keep, reclaimable);
    require(with_tier == reclaimable + (128ULL << 20),
            "reclaimable elastic tier bytes must be added to discrete availability");

    const uint64_t needed = 18ULL << 30;
    const uint32_t est_no_tier   = llama_prefill_estimate_ubatch(49377, 49377, 1, without_tier, needed, 128);
    const uint32_t est_with_tier = llama_prefill_estimate_ubatch(49377, 49377, 1, with_tier, needed, 128);
    require(est_no_tier < 512 && est_with_tier >= 24576,
            "elastic tier availability prevents catastrophic memo/refit collapse on full discrete tiers");

    // Clamping and boundary checks: never exceed total - keep, handle overflow, total == 0, free > total.
    require(llama_prefill_effective_avail_bytes(20ULL << 30, total, keep, 10ULL << 30) == total - keep,
            "free + reclaimable must clamp to total_bytes");
    require(llama_prefill_effective_avail_bytes(free_raw, total, keep, UINT64_MAX) == total - keep,
            "reclaimable overflow must clamp cleanly to total_bytes");
    require(llama_prefill_effective_avail_bytes(free_raw, 0, keep, reclaimable) == 0,
            "zero total_bytes must return zero availability");
    require(llama_prefill_effective_avail_bytes(total + 1, total, keep, reclaimable) == reclaimable - keep,
            "bogus free > total must reset free to 0 before adding reclaimable tier bytes");
    require(llama_prefill_effective_avail_bytes(64ULL << 20, total, keep, 0) == 0,
            "effective_free <= keep must saturate to zero");
}

int main() {
    cells_partial_insert_oom();
    refit_search_holds_selected();
    resident_prefill_ubatch_and_homes_protection();
    rollback_pass_scales_with_ubatch();
    search_climbs_past_underestimated_initial_probe();
    reclaimable_elastic_tier_avail();
    llama_model model(llama_model_default_params());
    model.hparams = {};
    model.arch = LLM_ARCH_LLAMA;
    model.hparams.n_swa = 4;
    model.hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    model.hparams.n_embd_head_k_full = 8;
    model.hparams.n_embd_head_v_full = 8;
    model.hparams.indexer_head_size = 4;
    llama_kv_cache kv(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true, 32, 2, 1,
                      4, LLAMA_SWA_TYPE_STANDARD, {}, {});
    auto prefix = batch({0,1,2,3,4,5,6,7,8,9,10});
    kv.apply_ubatch(slot({0,1,2,3,4,5,6,7,8,9,10}), prefix);
    kv.seq_cp(0, 1, 0, 4); // shared rows outside the overwritten slot
    auto overwrite = batch({11});
    const auto overwrite_slot = slot({6});
    auto saved = kv.save_ubatch_metadata(overwrite_slot);
    require(saved->streams.size() == 1 && saved->streams[0].second.rows.size() == 7,
            "purge outside written slot was not captured");
    kv.apply_ubatch(overwrite_slot, overwrite);
    require(kv.seq_pos_min(0) == 7 && kv.seq_pos_max(0) == 11, "actual overwrite did not purge");
    fail_after = 0;
    const auto before = allocations.load();
    const bool restored = kv.restore_ubatch_metadata(*saved);
    const auto after = allocations.load();
    fail_after = -1;
    require(restored && before == after, "real KV undo allocated");
    require_prefix(kv);
    require(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3, "shared purged sequence changed");

    // Exercise every capture allocation plus the first two actual index insert
    // failures. The failing batch overwrites an existing prefix position.
    llama_kv_cache_context measure(&kv, {overwrite_slot}, {overwrite});
    const auto start = allocations.load();
    require(measure.save_precompute(), "capture unavailable");
    const auto capture_allocations = allocations.load() - start;
    measure.discard_precompute();
    for (size_t budget = 0; budget <= capture_allocations + 3; ++budget) {
        llama_kv_cache_context context(&kv, {overwrite_slot}, {overwrite});
        fail_after = budget;
        try { (void) context.apply_precompute(); } catch (const std::bad_alloc &) {}
        fail_after = 0;
        const auto a = allocations.load();
        const bool undone = context.cancel_precompute();
        const auto b = allocations.load();
        fail_after = -1;
        require(undone && a == b, "capture/apply OOM cancellation was not allocation-free");
        require_prefix(kv);
    }
    // A two-stream write may purge different ranges in each stream.
    llama_kv_cache split(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, false, 32, 2, 1,
                         4, LLAMA_SWA_TYPE_STANDARD, {}, {});
    split.apply_ubatch(slot({0,1,2,3,4,5,6,7,8,9,10}, 0), prefix);
    split.apply_ubatch(slot({0,1,2,3,4,5,6,7,8,9,10}, 1), batch({0,1,2,3,4,5,6,7,8,9,10}, 1));
    auto dual = batch({11,11});
    dual.data->seq_id_data[1] = 1;
    const llama_kv_cache::slot_info dual_slot{0, 1, {0,1}, {{6},{4}}};
    auto dual_saved = split.save_ubatch_metadata(dual_slot);
    split.apply_ubatch(dual_slot, dual);
    fail_after = 0;
    const auto dual_before = allocations.load();
    const bool dual_restored = split.restore_ubatch_metadata(*dual_saved);
    const auto dual_after = allocations.load();
    fail_after = -1;
    require(dual_restored && dual_before == dual_after && split.seq_pos_min(0) == 0 &&
            split.seq_pos_max(0) == 10 && split.seq_pos_min(1) == 0 && split.seq_pos_max(1) == 10,
            "multi-stream purge restoration failed");

    // Force prepare's own speculative write to overwrite a non-oldest SWA
    // cell, purging other cells outside its selected slot. Every allocation
    // failure must restore both the original slot and all purged positions.
    llama_kv_cache planning(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true, 32, 2, 1,
                            4, LLAMA_SWA_TYPE_STANDARD, {}, {});
    std::vector<llama_pos> reordered{7,0,1,2,3,4,5,6};
    std::vector<uint32_t> all_indices;
    for (int i = 8; i < 32; ++i) { reordered.push_back(i); }
    for (uint32_t i = 0; i < 32; ++i) { all_indices.push_back(i); }
    planning.apply_ubatch(slot(all_indices), batch(reordered));
    const std::vector<llama_ubatch> wrap_plan{batch({32}), batch({33})};
    const auto plan_start = allocations.load();
    require(planning.prepare(wrap_plan).size() == 2, "wrap prepare failed");
    const auto plan_allocations = allocations.load() - plan_start;
    for (size_t budget = 0; budget <= plan_allocations; ++budget) {
        fail_after = budget;
        try { (void) planning.prepare(wrap_plan); } catch (const std::bad_alloc &) {}
        fail_after = -1;
        require(planning.seq_pos_min(0) == 0 && planning.seq_pos_max(0) == 31,
                "prepare purge/exception changed prefix");
        std::vector<llama_token> tokens;
        planning.get_prev_tokens(wrap_plan[0], 32, tokens);
        for (int i = 0; i < 32; ++i) { require(tokens[i] == 100+i, "prepare purge lost token metadata"); }
    }
    // A submitted ubatch has no metadata-only restore path.
    llama_kv_cache_context submitted(&kv, {slot({11})}, {overwrite});
    require(submitted.apply_precompute(), "submit setup");
    submitted.submit_precompute();
    require(!submitted.cancel_precompute() && kv.seq_pos_max(0) == 11, "submitted work was metadata-rolled back");

    // Real compound DSV4 raw context: base and direct SWA publish together;
    // even a late snapshot OOM must leave both prefixes unchanged.
    llama_kv_cache_iswa raw(model, GGML_TYPE_F32, GGML_TYPE_F32, false, false, true,
                            false, 32, 2, 4, 1, {}, {});
    for (auto * cache : {raw.get_base(), raw.get_swa()}) {
        cache->apply_ubatch(slot({0,1}), batch({0,1}));
    }
    const auto append = batch({2});
    const auto append_slot = slot({2});
    for (size_t budget = 0; budget < 28; ++budget) {
        llama_kv_cache_dsv4_raw_context context(&raw, {append_slot}, {append_slot}, {append_slot}, {append}, {append});
        fail_after = budget;
        try { (void) context.apply_precompute(); } catch (const std::bad_alloc &) {}
        fail_after = 0;
        const auto a = allocations.load();
        const bool undone = context.cancel_precompute();
        const auto b = allocations.load();
        fail_after = -1;
        require(undone && a == b, "compound raw undo allocated or failed");
        require(raw.get_base()->seq_pos_max(0) == 1 && raw.get_swa()->seq_pos_max(0) == 1,
                "compound raw snapshot/apply OOM changed prefix");
    }
    // prepare's speculative apply also restores overwritten/purged metadata
    // on exceptions, rather than leaving its simulation published.
    const std::vector<llama_ubatch> planned = {append, batch({3})};
    for (size_t budget = 0; budget < 65; ++budget) {
        fail_after = budget;
        try { (void) raw.get_swa()->prepare(planned); } catch (const std::bad_alloc &) {}
        fail_after = -1;
        require(raw.get_swa()->seq_pos_max(0) == 1, "prepare exception leaked simulated metadata");
    }
    recurrent_and_hybrid_undo(model);
    std::puts("PRECOMPUTE_METADATA_PASS: purge/ext/shared indexes, OOM capture/partial inserts, compound raw, prepare exception, submit boundary, recurrent and hybrid, refit search");
}
