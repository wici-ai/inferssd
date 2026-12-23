// Standalone CUDA/HIP regression test for Blackwell native NVFP4 MMQ fast GEMM:
//   - F6: deterministic 5-candidate MSE scale search on [2.625, 1.5 x 15, 0...]
//   - F5: activation-precision gating (W4A8 default for N<=24 & GGML_PREC_Q8; W4A4 for N>24 / GGML_PREC_Q4)
//   - F4: padded ggml_view_2d (M=1, K=1024, nb1=640 bytes, N=32) fallback without Q8_1/NVFP4 mismatch
//   - F3: 2D (>= 4 K-blocks) and Stream-K (>= 16 K-blocks) targets suitable for compute-sanitizer --tool racecheck
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool backend_has_blackwell_fp4(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    if (!fn) {
        return false;
    }
    const ggml_backend_feature * features = fn(reg);
    if (!features) {
        return false;
    }
    for (int i = 0; features[i].name != nullptr; ++i) {
        if (std::strcmp(features[i].name, "BLACKWELL_NATIVE_FP4") == 0) {
            return true;
        }
    }
    return false;
}

static bool run_selector_case(
        ggml_backend_t dev, int64_t N, enum ggml_prec prec_src1, bool expect_w4a4) {
    const int64_t M = 64;
    const int64_t K = 256;
    struct ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    if (prec_src1 != GGML_PREC_DEFAULT) {
        if (!ggml_prec_set_src(c, prec_src1, 1) || ggml_prec_get_src(c, 1) != prec_src1) {
            fprintf(stderr, "FAIL: ggml_prec_set_src/get_src mismatch\n");
            ggml_free(ctx);
            return false;
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);

    // Rows 0..15 of A are exact one-hot selectors e_0 .. e_15 (1.0f is exact in NVFP4).
    std::vector<float> f_a((size_t) M * K, 0.0f);
    for (int64_t r = 0; r < 16; ++r) {
        f_a[(size_t) r * K + r] = 6.0f; // exact in NVFP4 (UE4M3 scale 1.0 * FP4 6.0)
    }
    std::vector<uint8_t> q_a(ggml_nbytes(a));
    ggml_quantize_chunk(GGML_TYPE_NVFP4, f_a.data(), q_a.data(), 0, M, K, nullptr);
    ggml_backend_tensor_set(a, q_a.data(), 0, q_a.size());

    // Column 0 of B: 2.625 followed by fifteen 1.5 values and zeros (alpha = 2.625/(6*448) = 1/1024).
    // Upstream 5-candidate MSE search selects UE4M3 scale 384 (0x7c), reconstructing 2.625 -> 2.25
    // and 1.5 -> 1.5 exactly (single max-derived scale 448 would reconstruct 1.5 -> 1.3125).
    std::vector<float> f_b((size_t) N * K, 0.0f);
    f_b[0] = 2.625f;
    for (int k = 1; k < 16; ++k) {
        f_b[k] = 1.5f;
    }
    ggml_backend_tensor_set(b, f_b.data(), 0, f_b.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    ggml_backend_graph_compute(dev, gf);
    ggml_backend_synchronize(dev);

    std::vector<float> got((size_t) M * N);
    ggml_backend_tensor_get(c, got.data(), 0, got.size() * sizeof(float));

    bool ok = true;
    if (expect_w4a4) {
        if (fabsf((got[0] / 6.0f) - 2.25f) > 1e-6f) {
            fprintf(stderr, "FAIL selector(N=%lld,prec=%d,W4A4): (got[0] / 6.0f)=%.6f expected 2.250000\n",
                    (long long) N, (int) prec_src1, (got[0] / 6.0f));
            ok = false;
        }
        for (int k = 1; k < 16; ++k) {
            if (fabsf((got[k] / 6.0f) - 1.5f) > 1e-6f) {
                fprintf(stderr, "FAIL selector(N=%lld,prec=%d,W4A4): got[%d]=%.6f expected 1.500000\n",
                        (long long) N, (int) prec_src1, k, (got[k] / 6.0f));
                ok = false;
                break;
            }
        }
    } else {
        // W4A8 (Q8_1) preserves 2.625 accurately (far from W4A4's 2.25) and 1.5 accurately.
        if (fabsf((got[0] / 6.0f) - 2.625f) > 0.03f) {
            fprintf(stderr, "FAIL selector(N=%lld,prec=%d,W4A8): (got[0] / 6.0f)=%.6f expected ~2.625\n",
                    (long long) N, (int) prec_src1, (got[0] / 6.0f));
            ok = false;
        }
        for (int k = 1; k < 16; ++k) {
            if (fabsf((got[k] / 6.0f) - 1.5f) > 0.03f) {
                fprintf(stderr, "FAIL selector(N=%lld,prec=%d,W4A8): got[%d]=%.6f expected ~1.5\n",
                        (long long) N, (int) prec_src1, k, (got[k] / 6.0f));
                ok = false;
                break;
            }
        }
    }
    if (ok) {
        printf("PASS selector(N=%lld, prec=%d, expect=%s): (got[0] / 6.0f)=%.6f (got[1] / 6.0f)=%.6f\n",
               (long long) N, (int) prec_src1, expect_w4a4 ? "W4A4" : "W4A8", (got[0] / 6.0f), (got[1] / 6.0f));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_padded_view_case(ggml_backend_t dev, ggml_backend_t cpu) {
    // F4 regression: M=1, K=1024, row stride 640 bytes (16-byte aligned, NOT a multiple of 36B block_nvfp4), N=32.
    // Must fall back cleanly to Q8_1 in both pool sizing and execution without mismatching buffers.
    const int64_t M = 1;
    const int64_t K = 1024;
    const int64_t N = 32;
    const size_t  nb1 = 640; // 16-byte aligned, 640 % 36 == 28 != 0

    // Backing buffer >= nb1 * 2 bytes so view_2d is strictly in bounds.
    const size_t raw_bytes = nb1 * 2;
    const int64_t raw_blks = (int64_t) ((raw_bytes + ggml_type_size(GGML_TYPE_NVFP4) - 1) / ggml_type_size(GGML_TYPE_NVFP4));

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> f_a(K), f_b((size_t) N * K);
    for (float & v : f_a) v = dist(rng);
    for (float & v : f_b) v = dist(rng);
    std::vector<uint8_t> q_a(raw_blks * ggml_type_size(GGML_TYPE_NVFP4), 0);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, f_a.data(), q_a.data(), 0, 1, K, nullptr);

    auto run_on = [&](ggml_backend_t bkend, std::vector<float> & out) {
        struct ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * a_raw = ggml_new_tensor_1d(ctx, GGML_TYPE_NVFP4, raw_blks * ggml_blck_size(GGML_TYPE_NVFP4));
        ggml_tensor * a     = ggml_view_2d(ctx, a_raw, K, M, nb1, 0);
        ggml_tensor * b     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * c     = ggml_mul_mat(ctx, a, b);
        ggml_prec_set_src(c, GGML_PREC_Q4, 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bkend);
        ggml_backend_tensor_set(a_raw, q_a.data(), 0, q_a.size());
        ggml_backend_tensor_set(b, f_b.data(), 0, f_b.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        ggml_backend_graph_compute(bkend, gf);
        ggml_backend_synchronize(bkend);

        out.resize((size_t) M * N);
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref, got;
    run_on(cpu, ref);
    run_on(dev, got);

    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    const double nmse = ref2 > 0.0 ? err2 / ref2 : err2;
    if (!std::isfinite(nmse) || nmse > 5e-4) {
        fprintf(stderr, "FAIL padded_view(M=1,K=1024,nb1=640,N=32): nmse=%.6e (limit 5e-4)\n", nmse);
        return false;
    }
    printf("PASS padded_view(M=1,K=1024,nb1=640,N=32): nmse=%.6e\n", nmse);
    return true;
}

static bool run_multik_case(ggml_backend_t dev, ggml_backend_t cpu, int64_t M, int64_t K, int64_t N, bool expect_w4a4) {
    // F3 racecheck & correctness target with >= 4 K-blocks per CTA (2D and Stream-K).
    std::mt19937 rng(777 + (int) M + (int) K);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> f_a((size_t) M * K), f_b((size_t) N * K);
    for (float & v : f_a) v = dist(rng);
    for (float & v : f_b) v = dist(rng);
    std::vector<uint8_t> q_a((size_t) M * ggml_row_size(GGML_TYPE_NVFP4, K));
    ggml_quantize_chunk(GGML_TYPE_NVFP4, f_a.data(), q_a.data(), 0, M, K, nullptr);

    auto run_on = [&](ggml_backend_t bkend, std::vector<float> & out) {
        struct ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bkend);
        ggml_backend_tensor_set(a, q_a.data(), 0, q_a.size());
        ggml_backend_tensor_set(b, f_b.data(), 0, f_b.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        ggml_backend_graph_compute(bkend, gf);
        ggml_backend_synchronize(bkend);

        out.resize((size_t) M * N);
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref, got;
    run_on(cpu, ref);
    run_on(dev, got);

    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    const double nmse = ref2 > 0.0 ? err2 / ref2 : err2;
    const double lim  = expect_w4a4 ? 2e-2 : 5e-4;
    if (!std::isfinite(nmse) || nmse > lim) {
        fprintf(stderr, "FAIL multik(M=%lld,K=%lld,N=%lld): nmse=%.6e (limit %.2e)\n",
                (long long) M, (long long) K, (long long) N, nmse, lim);
        return false;
    }
    printf("PASS multik(M=%lld,K=%lld,N=%lld): nmse=%.6e\n", (long long) M, (long long) K, (long long) N, nmse);
    return true;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t dev = ggml_backend_cuda_init(0);
    if (!dev) {
        printf("SKIP: no CUDA/HIP device available\n");
        ggml_backend_free(cpu);
        return 77;
    }
    const bool bw_fp4 = backend_has_blackwell_fp4(dev);
    printf("Device BLACKWELL_NATIVE_FP4=%d\n", (int) bw_fp4);

    bool ok = true;
    // F5 + F6: precision gating & upstream 5-candidate MSE scale verification
    ok &= run_selector_case(dev, 32, GGML_PREC_DEFAULT, bw_fp4);
    ok &= run_selector_case(dev, 32, GGML_PREC_Q8,      false);
    ok &= run_selector_case(dev, 24, GGML_PREC_DEFAULT, false);
    ok &= run_selector_case(dev, 24, GGML_PREC_Q4,      bw_fp4);
    // F4: padded ggml_view_2d (nb1=640, 16B-aligned, non-multiple of 36B block_nvfp4)
    ok &= run_padded_view_case(dev, cpu);
    // F3: >= 4 K-blocks 2D and >= 16 K-blocks Stream-K for racecheck
    ok &= run_multik_case(dev, cpu, 256, 1024, 32, bw_fp4);
    ok &= run_multik_case(dev, cpu, 512, 4096, 32, bw_fp4);

    ggml_backend_free(dev);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
