// Regression test for 2-stage cp.async sparse MoE MMQ kernels (Q4_K & Q5_K, BM=64, BN=8/16/32):
// compares GPU MUL_MAT_ID outputs against CPU reference across sparse expert distributions,
// empty experts, skewed/multi-tile hot experts (multi-group and >BN tokens), and Qwen4/Muse-Glimmer shapes.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_dev_t find_cuda_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            const char * name = ggml_backend_dev_name(dev);
            if (name && std::strncmp(name, "CUDA", 4) == 0) {
                return dev;
            }
        }
    }
    return nullptr;
}

static void fill_deterministic(std::vector<float> & v, uint32_t seed, float scale) {
    uint32_t x = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        x = x * 1664525u + 1013904223u;
        v[i] = ((float) (int32_t) (x >> 8) / 8388608.0f - 1.0f) * scale;
    }
}

static bool test_moe_case(
        ggml_backend_t gpu, ggml_backend_t cpu,
        ggml_type wtype, int64_t K, int64_t N, int64_t n_exp, int64_t n_used, int64_t n_tok,
        bool skewed_hot_expert, const char * label) {
    std::vector<float> w_f32((size_t) (K * N * n_exp));
    std::vector<float> x_f32((size_t) (K * n_used * n_tok));
    std::vector<int32_t> ids_h((size_t) (n_used * n_tok));
    fill_deterministic(w_f32, 1001u + (uint32_t) wtype + (uint32_t) K, 0.35f);
    fill_deterministic(x_f32, 2002u + (uint32_t) N + (uint32_t) n_tok, 0.8f);

    // Route to even experts, sending the first route of every other token to expert 3 in skewed cases.
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t e = 0; e < n_used; ++e) {
            int32_t eid;
            if (skewed_hot_expert && e == 0 && (t % 2 == 0)) {
                eid = 3;
            } else {
                eid = (int32_t) (((t * 7 + e * 13) % (n_exp / 2)) * 2);
            }
            ids_h[(size_t) (t * n_used + e)] = eid;
        }
    }

    // Quantize once on host so CPU and GPU see identical quantized weights.
    const size_t row_bytes = ggml_row_size(wtype, K);
    std::vector<uint8_t> w_q((size_t) (N * n_exp) * row_bytes);
    ggml_quantize_chunk(wtype, w_f32.data(), w_q.data(), 0, N * n_exp, K, nullptr);

    auto run_on = [&](ggml_backend_t backend, std::vector<float> & out) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, wtype, K, N, n_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());
        ggml_backend_tensor_set(x, x_f32.data(), 0, x_f32.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_h.data(), 0, ids_h.size() * sizeof(int32_t));

        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * mm = ggml_mul_mat_id(gctx, w, x, ids);
        ggml_set_output(mm);
        ggml_build_forward_expand(gf, mm);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        out.resize((size_t) ggml_nelements(mm));
        ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_out, gpu_out;
    run_on(cpu, ref_out);
    run_on(gpu, gpu_out);

    // Determinism check: second GPU run must be bitwise identical.
    std::vector<float> gpu_out2;
    run_on(gpu, gpu_out2);
    if (gpu_out.size() != gpu_out2.size() ||
        std::memcmp(gpu_out.data(), gpu_out2.data(), gpu_out.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL [%s]: non-deterministic GPU output across repeated runs\n", label);
        return false;
    }

    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (!std::isfinite(ref_out[i]) || !std::isfinite(gpu_out[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite output at %zu\n", label, i);
            return false;
        }
        float d = std::fabs(ref_out[i] - gpu_out[i]);
        max_abs = std::max(max_abs, d);
        sum_sq_err += (double) d * (double) d;
        sum_sq_ref += (double) ref_out[i] * (double) ref_out[i];
    }
    const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
    if (rel_l2 > 2e-2) {
        std::fprintf(stderr, "FAIL [%s]: rel_l2=%.4e max_abs=%.4e\n", label, rel_l2, max_abs);
        return false;
    }
    std::printf("PASS [%s]: n=%zu rel_l2=%.4e max_abs=%.4e (bitwise deterministic)\n",
                label, ref_out.size(), rel_l2, max_abs);
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_cuda_dev();
    if (!dev) {
        std::printf("[mmq-moe-fast] SKIP (no CUDA device)\n");
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(gpu != nullptr && cpu != nullptr);

    bool ok = true;
    // Q4_K sparse (avg_cols=1..2 -> mmq_x=8 -> MMQ_LAUNCH_MOE_FAST_CPASYNC) + empty experts
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q4_K,  512, 128, 32, 4, 16, false, "Q4_K-K512-N128-E32-sparse");
    // Q4_K skewed hot expert (expert 3 gets 12 columns across two 8-col groups in one BN=32 tile) + K=2048
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q4_K, 2048, 256, 32, 4, 24, true,  "Q4_K-K2048-N256-E32-hottile");
    // Q5_K K=512 (Qwen4 down_exps shape) + empty experts + skewed hot expert (two 8-col groups in one BN=32 tile)
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q5_K,  512, 256, 32, 4, 24, true,  "Q5_K-K512-N256-E32-hottile");
    // Q5_K K=1024 sparse
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q5_K, 1024, 128, 32, 4, 16, false, "Q5_K-K1024-N128-E32-sparse");
    // Boundary + fallback cases:
    //   - E=8, avg_cols=4 <= 8 (n_tok=16 selects BN=16): exercises small-E fast path
    //   - N=96 (not multiple of BM=64) and E=4, avg_cols=12 > 8: must fall back cleanly to standard MMQ
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q5_K,  512, 128,  8, 2, 16, false, "Q5_K-K512-N128-E8-avg4");
    // One row tile, avg 8 cols/expert (eligibility boundary), with 16 cols/active expert (two 8-col groups in one BN=32 tile).
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q4_K,  512,  64,  8, 2, 32, false, "Q4_K-K512-N64-E8-avg8");
    // Exercise MMVQ dispatch boundary (n_tok=8), MAX_G=2 (BN=16, n_tok=16), and MAX_G=4 (BN=32, n_tok=65
    // where skewed expert 3 receives 33 columns across one full BN=32 tile plus a 1-column tail tile)
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q4_K,  512, 128, 32, 4,  8, true,  "Q4_K-K512-N128-E32-n8-mmvq-boundary");
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q5_K,  512, 256, 64, 4, 16, true,  "Q5_K-K512-N256-E64-bn16-skew");
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q5_K,  512, 256, 64, 4, 65, true,  "Q5_K-K512-N256-E64-bn32-multitile-skew");
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q4_K,  512, 128, 65, 4, 65, true,  "Q4_K-K512-N128-E65-bn32-multitile-skew");
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q4_K,  512,  96, 32, 4, 16, false, "Q4_K-fallback-N96");
    ok &= test_moe_case(gpu, cpu, GGML_TYPE_Q5_K,  512, 128,  4, 2, 24, false, "Q5_K-fallback-dense-avg12");

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
