#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool check_close(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

struct built_large_graph {
    ggml_cgraph * gf = nullptr;
    std::vector<ggml_tensor *> leafs;
    ggml_tensor * delta = nullptr;
    ggml_tensor * out = nullptr;
    int expected_nodes = 0;
    int expected_tensors = 0;
};

built_large_graph build_large_graph(ggml_context * ctx, size_t initial_max_nodes, int n_leafs, int n_chain) {
    built_large_graph g;
    g.gf = ggml_new_graph_custom(ctx, initial_max_nodes, false);
    GGML_ASSERT(g.gf != nullptr);

    g.leafs.reserve((size_t) n_leafs);
    ggml_tensor * cur = nullptr;
    for (int i = 0; i < n_leafs; ++i) {
        ggml_tensor * leaf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        GGML_ASSERT(leaf != nullptr);
        ggml_format_name(leaf, "in_%d", i);
        ggml_set_input(leaf);
        g.leafs.push_back(leaf);
        if (cur == nullptr) {
            cur = ggml_scale(ctx, leaf, 1.0f);
        } else {
            cur = ggml_add(ctx, cur, leaf);
        }
    }

    g.delta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    GGML_ASSERT(g.delta != nullptr);
    ggml_set_name(g.delta, "delta");
    ggml_set_input(g.delta);
    for (int i = 0; i < n_chain; ++i) {
        cur = ggml_add(ctx, cur, g.delta);
    }
    ggml_set_name(cur, "final_out");
    ggml_set_output(cur);
    g.out = cur;

    ggml_build_forward_expand(g.gf, cur);
    g.expected_nodes   = n_leafs + n_chain;
    g.expected_tensors = n_leafs + 1 + g.expected_nodes;
    return g;
}

// Exercises owned no_alloc ggml_context slab chaining, ggml_cgraph dynamic array/hash growth
// (both deep chains that rehash mid-recursion and wide fan-in with many leafs), and
// ggml_backend_sched dynamic hash_set growth (reserve_size, reserve, prepare_graph on a
// dedicated graph, alloc_graph, compute, plan detach/swap, and set/get_tensor_backend).
void test_growable_context_graph_and_sched() {
    constexpr size_t initial_max_nodes = 16;
    const size_t initial_mem_size =
        ggml_tensor_overhead() * initial_max_nodes +
        ggml_graph_overhead_custom(initial_max_nodes, false);

    ggml_init_params params = {
        /* .mem_size   = */ initial_mem_size,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);
    void * const slab0_ptr = ggml_get_mem_buffer(ctx);
    const size_t slab0_size = ggml_get_mem_size(ctx);
    GGML_ASSERT(slab0_ptr != nullptr);
    GGML_ASSERT(slab0_size >= initial_mem_size);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == slab0_size);

    constexpr int n_leafs = 600;
    constexpr int n_chain = 2400;
    built_large_graph g = build_large_graph(ctx, initial_max_nodes, n_leafs, n_chain);

    GGML_ASSERT(ggml_graph_n_nodes(g.gf) == g.expected_nodes);
    GGML_ASSERT(ggml_graph_size(g.gf) >= g.expected_nodes);
    // Initial contiguous buffer/size pair stays unchanged while total/used grow across chained slabs.
    GGML_ASSERT(ggml_get_mem_buffer(ctx) == slab0_ptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == slab0_size);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) > slab0_size);
    GGML_ASSERT(ggml_used_mem(ctx) > slab0_size);

    // Walk every tensor across slab boundaries via ggml_get_first_tensor / ggml_get_next_tensor.
    int walked = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        walked++;
    }
    GGML_ASSERT(walked == g.expected_tensors);
    GGML_ASSERT(ggml_get_tensor(ctx, "in_0") == g.leafs.front());
    GGML_ASSERT(ggml_get_tensor(ctx, "in_599") == g.leafs.back());
    GGML_ASSERT(ggml_get_tensor(ctx, "final_out") == g.out);

    // Create a 2-backend scheduler with tiny initial graph_size = 16 to verify explicit per-tensor
    // backend assignments across two backends survive hash_set growth.
    ggml_backend_t cpu0 = ggml_backend_cpu_init();
    ggml_backend_t cpu1 = ggml_backend_cpu_init();
    GGML_ASSERT(cpu0 != nullptr && cpu1 != nullptr);
    ggml_backend_t backends[2] = { cpu0, cpu1 };
    ggml_backend_buffer_type_t bufts[2] = {
        ggml_backend_get_default_buffer_type(cpu0),
        ggml_backend_get_default_buffer_type(cpu1),
    };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, initial_max_nodes, false, true);
    GGML_ASSERT(sched != nullptr);

    // Explicitly assign alternating backends to 64 tensors before split so set_tensor_backend grows hash_set.
    for (int i = 0; i < 64; ++i) {
        ggml_backend_sched_set_tensor_backend(sched, g.leafs[i], backends[i & 1]);
    }
    for (int i = 0; i < 64; ++i) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, g.leafs[i]) == backends[i & 1]);
    }
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, g.out) == nullptr);

    // reserve_size and reserve must both succeed on the grown graph.
    size_t sizes[2] = { 0, 0 };
    ggml_backend_sched_reserve_size(sched, g.gf, sizes);
    GGML_ASSERT(sizes[0] + sizes[1] > 0);
    ggml_backend_sched_reset(sched);

    GGML_ASSERT(ggml_backend_sched_reserve(sched, g.gf));

    // Exercise prepare_graph on its own dedicated graph (discarded on reset per ggml-backend.h).
    {
        ggml_context * prep_ctx = ggml_init(params);
        GGML_ASSERT(prep_ctx != nullptr);
        built_large_graph gp = build_large_graph(prep_ctx, initial_max_nodes, n_leafs, n_chain);
        for (int i = 0; i < 64; ++i) {
            ggml_backend_sched_set_tensor_backend(sched, gp.leafs[i], backends[i & 1]);
        }
        size_t prep_sizes[2] = { 0, 0 };
        GGML_ASSERT(ggml_backend_sched_prepare_graph(sched, gp.gf, prep_sizes));
        GGML_ASSERT(prep_sizes[0] + prep_sizes[1] > 0);
        ggml_backend_sched_reset(sched);
        ggml_free(prep_ctx);
    }

    // Allocate and compute a fresh graph after resetting the prepared transaction.
    ggml_reset(ctx);
    GGML_ASSERT(ggml_get_mem_buffer(ctx) == slab0_ptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == slab0_size);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == slab0_size);
    GGML_ASSERT(ggml_used_mem(ctx) == 0);

    built_large_graph g2 = build_large_graph(ctx, initial_max_nodes, n_leafs, n_chain);
    for (int i = 0; i < 64; ++i) {
        ggml_backend_sched_set_tensor_backend(sched, g2.leafs[i], backends[i & 1]);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, g2.gf));
    for (int i = 0; i < 64; ++i) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, g2.leafs[i]) == backends[i & 1]);
    }

    const float leaf_vals[4]  = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float delta_vals[4] = { 0.5f, 0.25f, 0.125f, 0.0625f };
    for (ggml_tensor * leaf : g2.leafs) {
        ggml_backend_tensor_set(leaf, leaf_vals, 0, sizeof(leaf_vals));
    }
    ggml_backend_tensor_set(g2.delta, delta_vals, 0, sizeof(delta_vals));

    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, g2.gf) == GGML_STATUS_SUCCESS);

    float out_vals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    ggml_backend_tensor_get(g2.out, out_vals, 0, sizeof(out_vals));
    for (int k = 0; k < 4; ++k) {
        const float expected = float(n_leafs) * leaf_vals[k] + float(n_chain) * delta_vals[k];
        GGML_ASSERT(check_close(out_vals[k], expected, 1e-2f));
    }

    // Exercise plan detach & swap on the grown scheduler.
    ggml_backend_sched_plan_t plan = ggml_backend_sched_plan_detach(sched);
    GGML_ASSERT(plan != nullptr);
    GGML_ASSERT(ggml_backend_sched_plan_swap(sched, plan));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, g2.gf) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_plan_free(plan);

    // Verify ggml_reset frees all chained slabs back to the initial slab0 capacity.
    ggml_backend_sched_reset(sched);
    ggml_reset(ctx);
    GGML_ASSERT(ggml_get_mem_buffer(ctx) == slab0_ptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == slab0_size);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == slab0_size);
    GGML_ASSERT(ggml_used_mem(ctx) == 0);
    GGML_ASSERT(ggml_get_first_tensor(ctx) == nullptr);

    // A normal small graph after reset must stay within slab 0 without allocating extra slabs.
    ggml_cgraph * gf_small = ggml_new_graph_custom(ctx, initial_max_nodes, false);
    GGML_ASSERT(gf_small != nullptr);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * c = ggml_add(ctx, a, b);
    ggml_set_input(a);
    ggml_set_input(b);
    ggml_set_output(c);
    ggml_build_forward_expand(gf_small, c);
    GGML_ASSERT(ggml_get_mem_size(ctx) == slab0_size);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == slab0_size);

    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf_small));
    ggml_backend_tensor_set(a, leaf_vals, 0, sizeof(leaf_vals));
    ggml_backend_tensor_set(b, delta_vals, 0, sizeof(delta_vals));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf_small) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(c, out_vals, 0, sizeof(out_vals));
    for (int k = 0; k < 4; ++k) {
        GGML_ASSERT(check_close(out_vals[k], leaf_vals[k] + delta_vals[k]));
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu0);
    ggml_backend_free(cpu1);
    ggml_free(ctx);
}

// Exercises ggml_graph_cpy and ggml_graph_add_node growing a small destination graph.
void test_growable_graph_cpy_and_add_node() {
    ggml_init_params params = { 4096, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_cgraph * src = ggml_new_graph_custom(ctx, 8, false);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * cur = x;
    for (int i = 0; i < 200; ++i) {
        cur = ggml_scale(ctx, cur, 1.0f);
    }
    ggml_build_forward_expand(src, cur);
    GGML_ASSERT(ggml_graph_n_nodes(src) == 200);

    ggml_cgraph * dst = ggml_new_graph_custom(ctx, 8, false);
    // The destination shares a prefix with src and also has a branch of its own.
    ggml_tensor * prefix = ggml_graph_node(src, 0);
    ggml_tensor * old_branch = ggml_scale(ctx, x, 2.0f);
    ggml_build_forward_expand(dst, prefix);
    ggml_build_forward_expand(dst, old_branch);
    ggml_graph_cpy(src, dst);
    GGML_ASSERT(ggml_graph_n_nodes(dst) == 200);
    GGML_ASSERT(ggml_graph_size(dst) >= 200);
    GGML_ASSERT(ggml_graph_node(dst, 199) == cur);
    GGML_ASSERT(!ggml_hash_contains(&dst->visited_hash_set, old_branch));
    GGML_ASSERT(ggml_hash_contains(&dst->visited_hash_set, prefix));
    GGML_ASSERT(dst->use_counts[ggml_hash_find(&dst->visited_hash_set, prefix)] == 1);
    ggml_build_forward_expand(dst, old_branch);
    GGML_ASSERT(ggml_graph_n_nodes(dst) == 201);

    // Grow via ggml_graph_add_node beyond current capacity.
    ggml_cgraph * manual = ggml_new_graph_custom(ctx, 4, false);
    for (int i = 0; i < 100; ++i) {
        ggml_graph_add_node(manual, cur);
    }
    GGML_ASSERT(ggml_graph_n_nodes(manual) == 100);
    GGML_ASSERT(ggml_graph_size(manual) >= 100);

    ggml_free(ctx);
}

// Verifies that non-owned external buffers and no_alloc=false contexts do not chain extra slabs.
void test_non_growable_contexts_preserve_fixed_pool() {
    // External buffer (mem_buffer_owned = false, no_alloc = true)
    const size_t ext_bytes = ggml_tensor_overhead() * 4;
    std::vector<unsigned char> backing(ext_bytes + 64, 0);
    uintptr_t raw = reinterpret_cast<uintptr_t>(backing.data());
    void * aligned = reinterpret_cast<void *>((raw + 15u) & ~uintptr_t(15u));

    ggml_init_params ext_params = { ext_bytes, aligned, true };
    ggml_context * ext_ctx = ggml_init(ext_params);
    GGML_ASSERT(ext_ctx != nullptr);
    GGML_ASSERT(ggml_get_mem_buffer(ext_ctx) == aligned);
    GGML_ASSERT(ggml_get_mem_size(ext_ctx) == ext_bytes);
    GGML_ASSERT(ggml_get_total_mem_size(ext_ctx) == ext_bytes);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(ggml_new_tensor_1d(ext_ctx, GGML_TYPE_F32, 4) != nullptr);
    }
    GGML_ASSERT(ggml_used_mem(ext_ctx) == ext_bytes);
    GGML_ASSERT(ggml_get_mem_size(ext_ctx) == ext_bytes);
    GGML_ASSERT(ggml_get_total_mem_size(ext_ctx) == ext_bytes);
#ifdef NDEBUG
    GGML_ASSERT(ggml_new_buffer(ext_ctx, 64) == nullptr);
    GGML_ASSERT(ggml_get_mem_size(ext_ctx) == ext_bytes);
    GGML_ASSERT(ggml_get_total_mem_size(ext_ctx) == ext_bytes);
#endif
    ggml_free(ext_ctx);

    // Owned allocating context (mem_buffer_owned = true, no_alloc = false)
    const size_t alloc_bytes = ggml_tensor_overhead() * 2 + 64;
    ggml_init_params alloc_params = { alloc_bytes, nullptr, false };
    ggml_context * alloc_ctx = ggml_init(alloc_params);
    GGML_ASSERT(alloc_ctx != nullptr);
    const size_t init_alloc_size = ggml_get_mem_size(alloc_ctx);
    GGML_ASSERT(ggml_get_total_mem_size(alloc_ctx) == init_alloc_size);
    ggml_tensor * t = ggml_new_tensor_1d(alloc_ctx, GGML_TYPE_F32, 4);
    GGML_ASSERT(t != nullptr && t->data != nullptr);
    GGML_ASSERT(ggml_get_mem_size(alloc_ctx) == init_alloc_size);
    GGML_ASSERT(ggml_get_total_mem_size(alloc_ctx) == init_alloc_size);
#ifdef NDEBUG
    GGML_ASSERT(ggml_new_buffer(alloc_ctx, init_alloc_size) == nullptr);
    GGML_ASSERT(ggml_get_mem_size(alloc_ctx) == init_alloc_size);
    GGML_ASSERT(ggml_get_total_mem_size(alloc_ctx) == init_alloc_size);
#endif
    ggml_free(alloc_ctx);
}

// Verify geometric slab sizing, growth at capacity, and contiguous vs aggregate memory sizes.
void test_sizing_contracts() {
    constexpr size_t small_pool = 4096;
    ggml_init_params params = { small_pool, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);
    void * const base_ptr = ggml_get_mem_buffer(ctx);
    GGML_ASSERT(base_ptr != nullptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == small_pool);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == small_pool);

    const size_t t_overhead = ggml_tensor_overhead();
    const size_t fits_in_slab0 = small_pool / t_overhead;
    for (size_t i = 0; i < fits_in_slab0; ++i) {
        GGML_ASSERT(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4) != nullptr);
    }
    GGML_ASSERT(ggml_get_mem_size(ctx) == small_pool);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == small_pool);

    // One more tensor triggers exactly one 2x growth slab (8192 bytes); mem_buffer/mem_size keep slab 0's extent.
    GGML_ASSERT(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4) != nullptr);
    GGML_ASSERT(ggml_get_mem_buffer(ctx) == base_ptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == small_pool);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == small_pool + small_pool * 2);

    // Reset releases extra slabs while preserving slab 0's contiguous buffer/size pair.
    ggml_reset(ctx);
    GGML_ASSERT(ggml_get_mem_buffer(ctx) == base_ptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == small_pool);
    GGML_ASSERT(ggml_get_total_mem_size(ctx) == small_pool);
    GGML_ASSERT(ggml_used_mem(ctx) == 0);
    ggml_free(ctx);

    // A ggml_cgraph(size=16) with 15 leafs + 15 nodes (30/37 > 75% hash occupancy)
    // must keep its initial capacity without premature growth.
    const size_t graph_pool = ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(16, false);
    ggml_init_params gparams = { graph_pool, nullptr, true };
    ggml_context * gctx = ggml_init(gparams);
    GGML_ASSERT(gctx != nullptr);
    const size_t gctx_init_size = ggml_get_mem_size(gctx);

    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 16, false);
    GGML_ASSERT(gf != nullptr);
    ggml_tensor * cur = nullptr;
    for (int i = 0; i < 15; ++i) {
        ggml_tensor * leaf = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 4);
        cur = (cur == nullptr) ? ggml_scale(gctx, leaf, 1.0f) : ggml_add(gctx, cur, leaf);
    }
    ggml_build_forward_expand(gf, cur);
    GGML_ASSERT(ggml_graph_n_nodes(gf) == 15);
    GGML_ASSERT(ggml_graph_size(gf) == 16);
    GGML_ASSERT(ggml_get_mem_size(gctx) == gctx_init_size);
    GGML_ASSERT(ggml_get_total_mem_size(gctx) == gctx_init_size);
    ggml_free(gctx);
}

// Growing a graph from size 9 to 18 keeps the same prime hash size (37)
// while reallocating visited_hash_set.keys and reinserting entries in slot order.
// With a wraparound collision at slot 36 -> 0 between scale 9 and scale 10, rehashing swaps
// their slots; traversal must re-lookup by saved keys pointer so use_counts remain exact.
void test_rehash_wraparound_same_prime() {
    ggml_init_params params = { 256 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    // ggml_hash_size(9 * 2) == 37 and ggml_hash_size(18 * 2) == 37.
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 9, false);
    GGML_ASSERT(gf != nullptr);
    GGML_ASSERT(gf->visited_hash_set.size == 37);

    // Keep leaf and scale0..8 off buckets 0 and 36 so only scale9 and scale10 contest 36 -> 0.
    ggml_tensor * leaf = nullptr;
    for (int tries = 0; tries < 256; ++tries) {
        ggml_tensor * cand = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        const size_t bucket = ggml_hash(cand) % 37;
        if (bucket != 0 && bucket != 36) {
            leaf = cand;
            break;
        }
    }
    GGML_ASSERT(leaf != nullptr);

    std::vector<ggml_tensor *> chain;
    chain.reserve(12);
    ggml_tensor * cur = leaf;
    for (int i = 0; i < 9; ++i) {
        ggml_tensor * next = nullptr;
        for (int tries = 0; tries < 256; ++tries) {
            ggml_tensor * cand = ggml_scale(ctx, cur, 1.0f);
            const size_t bucket = ggml_hash(cand) % 37;
            if (bucket != 0 && bucket != 36) {
                next = cand;
                break;
            }
        }
        GGML_ASSERT(next != nullptr);
        cur = next;
        chain.push_back(cur);
    }

    // Advance allocations in the same slab until scale 9 lands on hash bucket 36.
    ggml_tensor * scale9 = nullptr;
    for (int tries = 0; tries < 256; ++tries) {
        ggml_tensor * cand = ggml_scale(ctx, cur, 1.0f);
        if (ggml_hash(cand) % 37 == 36) {
            scale9 = cand;
            break;
        }
    }
    GGML_ASSERT(scale9 != nullptr);
    chain.push_back(scale9);

    // Advance allocations until scale 10 also lands on hash bucket 36 (colliding with scale 9).
    ggml_tensor * scale10 = nullptr;
    for (int tries = 0; tries < 256; ++tries) {
        ggml_tensor * cand = ggml_scale(ctx, scale9, 1.0f);
        if (ggml_hash(cand) % 37 == 36) {
            scale10 = cand;
            break;
        }
    }
    GGML_ASSERT(scale10 != nullptr);
    chain.push_back(scale10);

    // Root at scale10 (11-scale chain): scale10 initially takes slot 36 and scale9 wraps to slot 0.
    // When scale9 triggers growth (9 -> 18, prime 37 unchanged), rehashing puts scale9 at 36 and scale10 at 0.
    // If traversal checks size instead of keys pointer, scale9 returns stale slot 0 (scale10),
    // leaving scale9 with use_count 0 and scale10 with use_count 1 instead of 1 and 0.
    ggml_build_forward_expand(gf, scale10);

    GGML_ASSERT(gf->n_nodes == 11);
    GGML_ASSERT(gf->size == 18);
    GGML_ASSERT(gf->visited_hash_set.size == 37);
    // Confirm the exact wraparound slot swap occurred during rehash (scale9 -> 36, scale10 -> 0).
    GGML_ASSERT(ggml_hash_find(&gf->visited_hash_set, scale9) == 36);
    GGML_ASSERT(ggml_hash_find(&gf->visited_hash_set, scale10) == 0);

    // Every tensor except the final root scale10 must have use_count == 1; scale10 must have 0.
    {
        const size_t pos = ggml_hash_find(&gf->visited_hash_set, leaf);
        GGML_ASSERT(pos != GGML_HASHSET_FULL && ggml_bitset_get(gf->visited_hash_set.used, pos));
        GGML_ASSERT(gf->use_counts[pos] == 1);
    }
    for (size_t i = 0; i < chain.size(); ++i) {
        const size_t pos = ggml_hash_find(&gf->visited_hash_set, chain[i]);
        GGML_ASSERT(pos != GGML_HASHSET_FULL && ggml_bitset_get(gf->visited_hash_set.used, pos));
        const int32_t expected_uses = (i + 1 < chain.size()) ? 1 : 0;
        GGML_ASSERT(gf->use_counts[pos] == expected_uses);
    }

    ggml_free(ctx);
}

// Starting from graph_size = 2, split graphs that previously aborted on
// (a) Pass 3 probing NULL src->view_src for unassigned leaves, and
// (b) Pass 4b probing an out-of-graph preallocated view_src base on inplace ops.
void test_sched_split_size2_edge_cases() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu != nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu);

    // Case (a): F32 add of two unallocated, unflagged leaves on a size-2 scheduler.
    {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, &buft, 1, 2, false, true);
        GGML_ASSERT(sched != nullptr);

        ggml_init_params params = { 64 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2, false);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_tensor * c = ggml_add(ctx, a, b);
        ggml_build_forward_expand(gf, c);

        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
        const float va[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        const float vb[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
        ggml_backend_tensor_set(a, va, 0, sizeof(va));
        ggml_backend_tensor_set(b, vb, 0, sizeof(vb));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        float vc[4] = { 0 };
        ggml_backend_tensor_get(c, vc, 0, sizeof(vc));
        for (int i = 0; i < 4; ++i) {
            GGML_ASSERT(check_close(vc[i], va[i] + vb[i]));
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
    }

    // Case (b): Two ggml_scale_inplace ops on a ggml_view_tensor of a preallocated CPU base
    // absent from graph->leafs/nodes, starting from a size-2 scheduler (3 graph keys -> prime 3).
    {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, &buft, 1, 2, false, true);
        GGML_ASSERT(sched != nullptr);

        ggml_init_params base_params = { 4096, nullptr, true };
        ggml_context * base_ctx = ggml_init(base_params);
        GGML_ASSERT(base_ctx != nullptr);
        ggml_tensor * base = ggml_new_tensor_1d(base_ctx, GGML_TYPE_F32, 4);
        ggml_backend_buffer_t base_buf = ggml_backend_alloc_ctx_tensors(base_ctx, cpu);
        GGML_ASSERT(base_buf != nullptr);
        const float init_vals[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        ggml_backend_tensor_set(base, init_vals, 0, sizeof(init_vals));

        ggml_init_params gparams = { 64 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gparams);
        GGML_ASSERT(ctx != nullptr);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2, false);
        ggml_tensor * v  = ggml_view_tensor(ctx, base);
        ggml_tensor * s1 = ggml_scale_inplace(ctx, v, 2.0f);
        ggml_tensor * s2 = ggml_scale_inplace(ctx, s1, 3.0f);
        ggml_build_forward_expand(gf, s2);
        GGML_ASSERT(gf->n_leafs == 1 && gf->n_nodes == 2);

        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        float out[4] = { 0 };
        ggml_backend_tensor_get(base, out, 0, sizeof(out));
        for (int i = 0; i < 4; ++i) {
            GGML_ASSERT(check_close(out[i], init_vals[i] * 6.0f));
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_backend_buffer_free(base_buf);
        ggml_free(base_ctx);
    }

    ggml_backend_free(cpu);
}

} // namespace

int main() {
    test_growable_context_graph_and_sched();
    test_growable_graph_cpy_and_add_node();
    test_non_growable_contexts_preserve_fixed_pool();
    test_sizing_contracts();
    test_rehash_wraparound_same_prime();
    test_sched_split_size2_edge_cases();
    std::puts("growable context, cgraph, and scheduler tests passed");
    return 0;
}
