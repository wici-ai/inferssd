// SPDX-License-Identifier: Apache-2.0
// Regression tests for ggml_backend_sched_plan detach/swap sharing reserved galloc buffers,
// buffer-epoch invalidation on reallocation, and mixed-quant MUL_MAT_ID cache/alignment parity.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct linear_graph {
    ggml_context * ctx   = nullptr;
    ggml_cgraph  * graph = nullptr;
    ggml_tensor  * x     = nullptr;
    ggml_tensor  * y     = nullptr;
    int32_t        n     = 0;

    ~linear_graph() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

bool build_linear_graph(linear_graph & g, ggml_tensor * w, int32_t n_tokens) {
    g.n = n_tokens;
    const size_t mem_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false);
    ggml_init_params gp = { mem_size, nullptr, true };
    g.ctx = ggml_init(gp);
    if (!g.ctx) {
        return false;
    }

    g.x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, w->ne[0], n_tokens);
    ggml_set_input(g.x);

    ggml_tensor * h = ggml_mul_mat(g.ctx, w, g.x);
    ggml_tensor * s = ggml_silu(g.ctx, h);
    g.y = ggml_scale(g.ctx, s, 0.5f);
    ggml_set_output(g.y);

    g.graph = ggml_new_graph_custom(g.ctx, 32, false);
    ggml_build_forward_expand(g.graph, g.y);
    return true;
}

std::vector<float> expected_output(const std::vector<float> & w_data, int32_t k, int32_t m,
        const std::vector<float> & x_data, int32_t n) {
    std::vector<float> out((size_t) m * n, 0.0f);
    for (int32_t col = 0; col < n; ++col) {
        for (int32_t row = 0; row < m; ++row) {
            float dot = 0.0f;
            for (int32_t i = 0; i < k; ++i) {
                dot += w_data[(size_t) row * k + i] * x_data[(size_t) col * k + i];
            }
            const float silu = dot / (1.0f + std::exp(-dot));
            out[(size_t) col * m + row] = 0.5f * silu;
        }
    }
    return out;
}

bool test_plan_detach_swap_and_epoch(ggml_backend_t cpu) {
    constexpr int32_t k = 16;
    constexpr int32_t m = 12;

    ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, k, m);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);

    std::vector<float> w_data((size_t) k * m);
    for (size_t i = 0; i < w_data.size(); ++i) {
        w_data[i] = 0.05f * (float) ((int) (i % 13) - 6);
    }
    ggml_backend_tensor_set(w, w_data.data(), 0, w_data.size() * sizeof(float));

    ggml_backend_t backends[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, false);

    // Detaching an unallocated scheduler must return NULL.
    if (ggml_backend_sched_plan_detach(sched) != nullptr) {
        std::fprintf(stderr, "sched_plan_cache: detach succeeded before allocation\n");
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return false;
    }

    // Reserve for n = 8 so n = 2 and n = 6 both fit without growing buffers.
    {
        linear_graph reserve_g;
        build_linear_graph(reserve_g, w, 8);
        if (!ggml_backend_sched_reserve(sched, reserve_g.graph)) {
            std::fprintf(stderr, "sched_plan_cache: initial reserve failed\n");
            ggml_backend_sched_free(sched);
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
            return false;
        }
    }

    linear_graph g2;
    linear_graph g6;
    build_linear_graph(g2, w, 2);
    build_linear_graph(g6, w, 6);

    // Allocate shape A (n=2), detach it, then allocate shape B (n=6).
    if (!ggml_backend_sched_alloc_graph(sched, g2.graph)) {
        std::fprintf(stderr, "sched_plan_cache: alloc g2 failed\n");
        return false;
    }
    ggml_backend_sched_plan_t plan_a = ggml_backend_sched_plan_detach(sched);
    if (!plan_a) {
        std::fprintf(stderr, "sched_plan_cache: detach g2 failed\n");
        return false;
    }

    if (!ggml_backend_sched_alloc_graph(sched, g6.graph)) {
        std::fprintf(stderr, "sched_plan_cache: alloc g6 failed\n");
        ggml_backend_sched_plan_free(plan_a);
        return false;
    }

    auto run_and_check = [&](linear_graph & g, float bias) -> bool {
        std::vector<float> x_data((size_t) k * g.n);
        for (size_t i = 0; i < x_data.size(); ++i) {
            x_data[i] = bias + 0.03f * (float) ((int) (i % 11) - 5);
        }
        ggml_backend_tensor_set(g.x, x_data.data(), 0, x_data.size() * sizeof(float));
        if (ggml_backend_sched_graph_compute(sched, g.graph) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "sched_plan_cache: compute failed for n=%d\n", g.n);
            return false;
        }
        std::vector<float> got((size_t) m * g.n);
        ggml_backend_tensor_get(g.y, got.data(), 0, got.size() * sizeof(float));
        const auto want = expected_output(w_data, k, m, x_data, g.n);
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::fabs(got[i] - want[i]) > 1e-4f) {
                std::fprintf(stderr, "sched_plan_cache: mismatch n=%d idx=%zu got=%g want=%g\n",
                        g.n, i, got[i], want[i]);
                return false;
            }
        }
        return true;
    };

    bool ok = true;
    // Run B -> swap A -> run A -> swap B -> run B -> swap A -> run A
    ok = ok && run_and_check(g6, 0.25f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g2, -0.5f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g6, 0.75f);
    ok = ok && ggml_backend_sched_plan_swap(sched, plan_a);
    ok = ok && run_and_check(g2, 0.1f);

    // Force a buffer reallocation via a much larger reserve; plan_a (holding B's old epoch)
    // must now be rejected by ggml_backend_sched_plan_swap.
    if (ok) {
        linear_graph big_g;
        build_linear_graph(big_g, w, 512);
        if (!ggml_backend_sched_reserve(sched, big_g.graph)) {
            std::fprintf(stderr, "sched_plan_cache: large reserve failed\n");
            ok = false;
        } else if (ggml_backend_sched_plan_swap(sched, plan_a)) {
            std::fprintf(stderr, "sched_plan_cache: swap succeeded after galloc buffer reallocation\n");
            ok = false;
        }
    }

    ggml_backend_sched_plan_free(plan_a);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// Exercises mixed-quant MUL_MAT_ID (Q4_K, Q8_0, Q4_K, Q6_K, Q5_K, IQ4_XS) sharing one ids tensor
// on GPU vs CPU across N=1 and grouped N=2,4 with ne00=512 (testing both even and odd Q6_K blocks
// and mmid_cache reuse + invalidation across non-K-quant intervening MUL_MAT_ID ops).
bool test_gpu_mixed_quant_mul_mat_id(ggml_backend_t cpu) {
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        return true; // headless CPU CI
    }
    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!gpu) {
        return true;
    }

    constexpr int32_t ne00 = 512; // 2 QK_K super-blocks -> exercises odd block_q6_K alignment
    constexpr int32_t ne01 = 64;
    constexpr int32_t ne02 = 8;
    constexpr int32_t ne20 = 2;

    const ggml_type types[6] = {
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q8_0,   // non-K-quant intervening MUL_MAT_ID (tests mmid_cache invalidation)
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_IQ4_XS,
    };

    // Prepare shared quantized weights (identical bytes on CPU and GPU).
    std::vector<std::vector<uint8_t>> raw_weights(6);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float) (uint32_t) (rng >> 40) / (float) (1u << 24)) * 2.0f - 1.0f;
    };

    for (int t = 0; t < 6; ++t) {
        const size_t n_elems = (size_t) ne00 * ne01 * ne02;
        std::vector<float> f32(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            f32[i] = 0.2f * next_f();
        }
        const size_t row_bytes = ggml_row_size(types[t], ne00);
        raw_weights[t].resize(row_bytes * (size_t) ne01 * ne02);
        ggml_quantize_chunk(types[t], f32.data(), raw_weights[t].data(), 0, ne01 * ne02, ne00, nullptr);
    }

    auto run_on = [&](ggml_backend_t backend, int32_t ne21,
            const std::vector<float> & x_data, const std::vector<int32_t> & ids_data,
            std::vector<float> & out) -> bool {
        ggml_init_params wp = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * ws[6];
        for (int t = 0; t < 6; ++t) {
            ws[t] = ggml_new_tensor_3d(wctx, types[t], ne00, ne01, ne02);
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) {
            ggml_free(wctx);
            return false;
        }
        for (int t = 0; t < 6; ++t) {
            ggml_backend_tensor_set(ws[t], raw_weights[t].data(), 0, raw_weights[t].size());
        }

        const size_t gmem = ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false);
        ggml_init_params gp = { gmem, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ne00, 1, ne21);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, ne20, ne21);
        ggml_set_input(x);
        ggml_set_input(ids);

        ggml_tensor * acc = ggml_mul_mat_id(gctx, ws[0], x, ids);
        for (int t = 1; t < 6; ++t) {
            ggml_tensor * cur = ggml_mul_mat_id(gctx, ws[t], x, ids);
            acc = ggml_add(gctx, acc, cur);
        }
        ggml_set_output(acc);

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
        ggml_build_forward_expand(gf, acc);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        bool ok = ggml_gallocr_alloc_graph(alloc, gf);
        if (ok) {
            ggml_backend_tensor_set(x,   x_data.data(),   0, x_data.size()   * sizeof(float));
            ggml_backend_tensor_set(ids, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
            if (ok) {
                out.resize((size_t) ggml_nelements(acc));
                ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            }
        }
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return ok;
    };

    bool ok = true;
    const int32_t batches[3] = { 1, 2, 4 };
    for (int32_t ne21 : batches) {
        std::vector<float> x_data((size_t) ne00 * ne21);
        for (size_t i = 0; i < x_data.size(); ++i) {
            x_data[i] = 0.5f * next_f();
        }
        std::vector<int32_t> ids_data((size_t) ne20 * ne21);
        for (int32_t tok = 0; tok < ne21; ++tok) {
            ids_data[(size_t) tok * ne20 + 0] = (tok * 3) % ne02;
            ids_data[(size_t) tok * ne20 + 1] = (tok * 3 + 5) % ne02;
        }

        std::vector<float> ref;
        std::vector<float> got;
        if (!run_on(cpu, ne21, x_data, ids_data, ref) || !run_on(gpu, ne21, x_data, ids_data, got)) {
            std::fprintf(stderr, "sched_plan_cache: mixed-quant MUL_MAT_ID run failed for ne21=%d\n", ne21);
            ok = false;
            break;
        }
        // Also compute exact F32 reference from dequantized weights (CPU dot kernels quantize x to Q8_K/Q8_0,
        // while Metal multiplies dequantized weights directly by F32 x).
        std::vector<float> exact((size_t) ne01 * ne20 * ne21, 0.0f);
        for (int t = 0; t < 6; ++t) {
            const auto * traits = ggml_get_type_traits(types[t]);
            const size_t row_bytes = ggml_row_size(types[t], ne00);
            std::vector<float> row_f32((size_t) ne00);
            for (int32_t tok = 0; tok < ne21; ++tok) {
                for (int32_t slot = 0; slot < ne20; ++slot) {
                    const int32_t exp_id = ids_data[(size_t) tok * ne20 + slot];
                    const float * x_row = x_data.data() + (size_t) tok * ne00;
                    for (int32_t r = 0; r < ne01; ++r) {
                        const uint8_t * w_ptr = raw_weights[t].data() +
                            ((size_t) exp_id * ne01 + (size_t) r) * row_bytes;
                        traits->to_float(w_ptr, row_f32.data(), ne00);
                        float dot = 0.0f;
                        for (int32_t c = 0; c < ne00; ++c) {
                            dot += row_f32[c] * x_row[c];
                        }
                        exact[((size_t) tok * ne20 + (size_t) slot) * ne01 + (size_t) r] += dot;
                    }
                }
            }
        }
        float max_diff_exact = 0.0f;
        double err_sq = 0.0, ref_sq = 0.0;
        double exact_err_sq = 0.0, exact_sq = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_diff_exact = std::max(max_diff_exact, std::fabs(exact[i] - got[i]));
            const double d = (double) ref[i] - (double) got[i];
            err_sq += d * d;
            ref_sq += (double) ref[i] * (double) ref[i];
            const double de = (double) exact[i] - (double) got[i];
            exact_err_sq += de * de;
            exact_sq += (double) exact[i] * (double) exact[i];
        }
        const double nmse       = ref_sq   > 0.0 ? err_sq       / ref_sq   : err_sq;
        const double nmse_exact = exact_sq > 0.0 ? exact_err_sq / exact_sq : exact_err_sq;
        const char * bname = ggml_backend_name(gpu);
        const bool is_metal = bname && (std::strncmp(bname, "MTL", 3) == 0 || std::strncmp(bname, "Metal", 5) == 0);
        if ((is_metal && !(max_diff_exact < 1e-4f)) || !(nmse < 1e-3) || !(nmse_exact < 1e-3)) {
            std::fprintf(stderr, "sched_plan_cache: mixed-quant MUL_MAT_ID ne21=%d max_diff_exact=%g nmse=%g nmse_exact=%g\n",
                    ne21, max_diff_exact, nmse, nmse_exact);
            ok = false;
            break;
        }
        std::fprintf(stderr, "sched_plan_cache: mixed-quant MUL_MAT_ID ne21=%d OK (max_diff_exact=%g, nmse=%g, nmse_exact=%g)\n",
                ne21, max_diff_exact, nmse, nmse_exact);
    }

    ggml_backend_free(gpu);
    return ok;
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool ok = true;
    ok = test_plan_detach_swap_and_epoch(cpu) && ok;
    ok = test_gpu_mixed_quant_mul_mat_id(cpu) && ok;
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
