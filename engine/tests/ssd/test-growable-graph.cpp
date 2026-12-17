#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool check_close(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

// Exercises owned no_alloc ggml_context slab chaining, ggml_cgraph dynamic array/hash growth
// (both deep chains that rehash mid-recursion and wide fan-in with many leafs), and
// ggml_backend_sched dynamic hash_set growth (reserve, reserve_size, prepare, alloc, compute,
// plan detach/swap, and set/get_tensor_backend across growth).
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
    const size_t slab0_size = ggml_get_mem_size(ctx);
    GGML_ASSERT(slab0_size >= initial_mem_size);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, initial_max_nodes, false);
    GGML_ASSERT(gf != nullptr);

    // Wide fan-in (600 distinct leaf tensors) + deep chain (2400 compute nodes) far beyond 16.
    constexpr int n_leafs = 600;
    constexpr int n_chain = 2400;
    std::vector<ggml_tensor *> leafs;
    leafs.reserve(n_leafs);

    ggml_tensor * cur = nullptr;
    for (int i = 0; i < n_leafs; ++i) {
        ggml_tensor * leaf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        GGML_ASSERT(leaf != nullptr);
        ggml_format_name(leaf, "in_%d", i);
        ggml_set_input(leaf);
        leafs.push_back(leaf);
        if (cur == nullptr) {
            cur = ggml_scale(ctx, leaf, 1.0f);
        } else {
            cur = ggml_add(ctx, cur, leaf);
        }
    }

    ggml_tensor * delta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    GGML_ASSERT(delta != nullptr);
    ggml_set_name(delta, "delta");
    ggml_set_input(delta);
    for (int i = 0; i < n_chain; ++i) {
        cur = ggml_add(ctx, cur, delta);
    }
    ggml_set_name(cur, "final_out");
    ggml_set_output(cur);

    ggml_build_forward_expand(gf, cur);

    const int expected_nodes = n_leafs + n_chain;
    GGML_ASSERT(ggml_graph_n_nodes(gf) == expected_nodes);
    GGML_ASSERT(ggml_graph_size(gf) >= expected_nodes);
    GGML_ASSERT(ggml_get_mem_size(ctx) > slab0_size);
    GGML_ASSERT(ggml_used_mem(ctx) > slab0_size);

    // Walk every tensor across slab boundaries via ggml_get_first_tensor / ggml_get_next_tensor.
    int walked = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        walked++;
    }
    const int expected_tensors = n_leafs + 1 + expected_nodes;
    GGML_ASSERT(walked == expected_tensors);
    GGML_ASSERT(ggml_get_tensor(ctx, "in_0") == leafs.front());
    GGML_ASSERT(ggml_get_tensor(ctx, "in_599") == leafs.back());
    GGML_ASSERT(ggml_get_tensor(ctx, "final_out") == cur);

    // Create a 2-backend scheduler with tiny initial graph_size = 16 so multi-backend copies
    // and explicit per-tensor backend assignments are exercised across hash_set growth.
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
        ggml_backend_sched_set_tensor_backend(sched, leafs[i], backends[i & 1]);
    }
    for (int i = 0; i < 64; ++i) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, leafs[i]) == backends[i & 1]);
    }
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, cur) == nullptr);

    // reserve_size, reserve, prepare_graph, alloc_graph, compute, and plan detach/swap must all succeed.
    size_t sizes[2] = { 0, 0 };
    ggml_backend_sched_reserve_size(sched, gf, sizes);
    GGML_ASSERT(sizes[0] + sizes[1] > 0);
    ggml_backend_sched_reset(sched);

    GGML_ASSERT(ggml_backend_sched_reserve(sched, gf));

    // Re-apply explicit assignments after reserve's reset and verify they survive split growth.
    for (int i = 0; i < 64; ++i) {
        ggml_backend_sched_set_tensor_backend(sched, leafs[i], backends[i & 1]);
    }
    size_t prep_sizes[2] = { 0, 0 };
    GGML_ASSERT(ggml_backend_sched_prepare_graph(sched, gf, prep_sizes));
    GGML_ASSERT(prep_sizes[0] + prep_sizes[1] > 0);
    ggml_backend_sched_reset(sched);

    for (int i = 0; i < 64; ++i) {
        ggml_backend_sched_set_tensor_backend(sched, leafs[i], backends[i & 1]);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
    for (int i = 0; i < 64; ++i) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched, leafs[i]) == backends[i & 1]);
    }

    const float leaf_vals[4]  = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float delta_vals[4] = { 0.5f, 0.25f, 0.125f, 0.0625f };
    for (ggml_tensor * leaf : leafs) {
        ggml_backend_tensor_set(leaf, leaf_vals, 0, sizeof(leaf_vals));
    }
    ggml_backend_tensor_set(delta, delta_vals, 0, sizeof(delta_vals));

    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

    float out_vals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    ggml_backend_tensor_get(cur, out_vals, 0, sizeof(out_vals));
    for (int k = 0; k < 4; ++k) {
        const float expected = float(n_leafs) * leaf_vals[k] + float(n_chain) * delta_vals[k];
        GGML_ASSERT(check_close(out_vals[k], expected, 1e-2f));
    }

    // Exercise plan detach & swap on the grown scheduler.
    ggml_backend_sched_plan_t plan = ggml_backend_sched_plan_detach(sched);
    GGML_ASSERT(plan != nullptr);
    GGML_ASSERT(ggml_backend_sched_plan_swap(sched, plan));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_plan_free(plan);

    // Verify ggml_reset frees all chained slabs back to the initial slab0 capacity.
    ggml_backend_sched_reset(sched);
    ggml_reset(ctx);
    GGML_ASSERT(ggml_get_mem_size(ctx) == slab0_size);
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
    ggml_graph_cpy(src, dst);
    GGML_ASSERT(ggml_graph_n_nodes(dst) == 200);
    GGML_ASSERT(ggml_graph_size(dst) >= 200);
    GGML_ASSERT(ggml_graph_node(dst, 199) == cur);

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
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(ggml_new_tensor_1d(ext_ctx, GGML_TYPE_F32, 4) != nullptr);
    }
    GGML_ASSERT(ggml_used_mem(ext_ctx) == ext_bytes);
    GGML_ASSERT(ggml_get_mem_size(ext_ctx) == ext_bytes);
#ifdef NDEBUG
    GGML_ASSERT(ggml_new_buffer(ext_ctx, 64) == nullptr);
    GGML_ASSERT(ggml_get_mem_size(ext_ctx) == ext_bytes);
#endif
    ggml_free(ext_ctx);

    // Owned allocating context (mem_buffer_owned = true, no_alloc = false)
    const size_t alloc_bytes = ggml_tensor_overhead() * 2 + 64;
    ggml_init_params alloc_params = { alloc_bytes, nullptr, false };
    ggml_context * alloc_ctx = ggml_init(alloc_params);
    GGML_ASSERT(alloc_ctx != nullptr);
    const size_t init_alloc_size = ggml_get_mem_size(alloc_ctx);
    ggml_tensor * t = ggml_new_tensor_1d(alloc_ctx, GGML_TYPE_F32, 4);
    GGML_ASSERT(t != nullptr && t->data != nullptr);
    GGML_ASSERT(ggml_get_mem_size(alloc_ctx) == init_alloc_size);
#ifdef NDEBUG
    GGML_ASSERT(ggml_new_buffer(alloc_ctx, init_alloc_size) == nullptr);
    GGML_ASSERT(ggml_get_mem_size(alloc_ctx) == init_alloc_size);
#endif
    ggml_free(alloc_ctx);
}

} // namespace

// Verifies geometric slab sizing without an artificial floor (F1) and exact-capacity
// growth without premature rehashing at 75% occupancy (F2).
void test_sizing_contracts() {
    // 1. A full 4 KiB owned no_alloc context grows by 2x (8 KiB), not an arbitrary larger floor.
    constexpr size_t small_pool = 4096;
    ggml_init_params params = { small_pool, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == small_pool);

    const size_t t_overhead = ggml_tensor_overhead();
    const size_t fits_in_slab0 = small_pool / t_overhead;
    for (size_t i = 0; i < fits_in_slab0; ++i) {
        GGML_ASSERT(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4) != nullptr);
    }
    GGML_ASSERT(ggml_get_mem_size(ctx) == small_pool);

    // One more tensor triggers exactly one 2x growth slab (8192 bytes).
    GGML_ASSERT(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4) != nullptr);
    GGML_ASSERT(ggml_get_mem_size(ctx) == small_pool + small_pool * 2);
    ggml_free(ctx);

    // 2. A ggml_cgraph(size=16) with 15 leafs + 15 nodes (30/37 > 75% hash occupancy)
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
    ggml_free(gctx);
}

int main() {
    test_growable_context_graph_and_sched();
    test_growable_graph_cpy_and_add_node();
    test_non_growable_contexts_preserve_fixed_pool();
    test_sizing_contracts();
    std::puts("growable context, cgraph, and scheduler tests passed");
    return 0;
}
