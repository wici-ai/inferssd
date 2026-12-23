// Standalone CUDA/HIP regression test for Blackwell native NVFP4 MMQ fast GEMM:
//   - F6: deterministic 5-candidate MSE scale search on [2.625, 1.5 x 15, 0...]
//   - F5: activation-precision gating (W4A8 default for N<=24 & GGML_PREC_Q8; W4A4 for N>24 / GGML_PREC_Q4)
//   - F4: padded ggml_view_2d (M=1, K=1024, nb1=640 bytes, N=32) fallback without Q8_1/NVFP4 mismatch
//   - F3: 2D (>= 4 K-blocks) and Stream-K (>= 16 K-blocks) targets suitable for compute-sanitizer --tool racecheck
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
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


// F5b: Broadcast [2048,256,1,1] x [2048,16,2,1] has 16 columns per channel (32 flattened).
// DEFAULT must decide before flattening (stay W4A8 -> reconstructs 2.625); Q4 enables W4A4 on Blackwell (-> 2.25 & 1.5).
static bool run_broadcast_prec_case(ggml_backend_t dev, ggml_prec prec_src1, bool expect_w4a4) {
    constexpr int64_t K = 2048;
    constexpr int64_t M = 256;
    constexpr int64_t N = 16;
    constexpr int64_t C = 2;

    std::vector<float> a_f32((size_t) M * K, 0.0f);
    a_f32[0 * K + 0] = 6.0f;
    a_f32[1 * K + 1] = 6.0f;
    std::vector<uint8_t> a_nvfp4(ggml_row_size(GGML_TYPE_NVFP4, K) * (size_t) M);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, a_f32.data(), a_nvfp4.data(), 0, M, K, nullptr);

    std::vector<float> b_f32((size_t) C * N * K, 0.0f);
    for (int64_t ch = 0; ch < C; ++ch) {
        for (int64_t col = 0; col < N; ++col) {
            float * row = b_f32.data() + ((size_t) ch * N + col) * K;
            row[0] = 2.625f;
            for (int i = 1; i < 16; ++i) {
                row[i] = 1.5f;
            }
        }
    }

    ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, C);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    if (prec_src1 != GGML_PREC_DEFAULT) {
        if (!ggml_prec_set_src(out, prec_src1, 1)) {
            fprintf(stderr, "FAIL broadcast: ggml_prec_set_src(%d) failed\n", (int) prec_src1);
            ggml_free(ctx);
            return false;
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    ggml_backend_tensor_set(a, a_nvfp4.data(), 0, a_nvfp4.size());
    ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(dev, gf);
    ggml_backend_synchronize(dev);

    std::vector<float> got((size_t) M * N * C);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const float exp0 = expect_w4a4 ? 2.25f : 2.625f;
    const float exp1 = 1.5f;
    const float tol  = expect_w4a4 ? 1e-4f : 3e-2f;
    for (int64_t ch = 0; ch < C; ++ch) {
        for (int64_t col = 0; col < N; ++col) {
            const float v0 = got[((size_t) ch * N + col) * M + 0] / 6.0f;
            const float v1 = got[((size_t) ch * N + col) * M + 1] / 6.0f;
            if (fabsf(v0 - exp0) > tol || fabsf(v1 - exp1) > tol) {
                fprintf(stderr, "FAIL broadcast(prec=%d,expect_w4a4=%d) ch=%lld col=%lld: got (%.6f, %.6f) expected (%.6f, %.6f)\n",
                        (int) prec_src1, (int) expect_w4a4, (long long) ch, (long long) col, v0, v1, exp0, exp1);
                return false;
            }
        }
    }
    printf("PASS broadcast(prec=%d,expect_w4a4=%d): [2048,256,1,1]x[2048,16,2,1] -> (%.6f, %.6f)\n",
           (int) prec_src1, (int) expect_w4a4, got[0] / 6.0f, got[1] / 6.0f);
    return true;
}

// F7: Verify ggml_prec_set_src rejects unsupported precision levels (e.g. GGML_PREC_F32/BF16/F16),
// CUDA supports_op rejects out-of-scope op_params[3], and MXFP4 with GGML_PREC_Q8 bypasses the
// native Blackwell 4-bit packer to achieve strict < 5e-4 NMSE.
static bool run_f7_prec_api_and_mxfp4_q8_case(ggml_backend_t dev, ggml_backend_t cpu) {
    constexpr int64_t K = 2048;
    constexpr int64_t M = 256;
    constexpr int64_t N = 32;

    // 1. Setter rejection & supports_op rejection on unsupported precision requests
    {
        ggml_init_params ip{ 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, N);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);
        ggml_tensor * add = ggml_add(ctx, b, b);

        if (ggml_prec_set_src(c, GGML_PREC_F32, 1) ||
            ggml_prec_set_src(c, GGML_PREC_BF16, 1) ||
            ggml_prec_set_src(c, GGML_PREC_F16, 1) ||
            ggml_prec_set_src(c, GGML_PREC_Q8, 0) ||
            ggml_prec_set_src(add, GGML_PREC_Q8, 1)) {
            fprintf(stderr, "FAIL F7: ggml_prec_set_src accepted an unsupported precision/index/op\n");
            ggml_free(ctx);
            return false;
        }
        if (ggml_prec_get_src(c, 1) != GGML_PREC_DEFAULT) {
            fprintf(stderr, "FAIL F7: rejected ggml_prec_set_src mutated op_params\n");
            ggml_free(ctx);
            return false;
        }
        // Even if a caller directly tampers with op_params[3], CUDA supports_op must reject it.
        c->op_params[3] = (int32_t) GGML_PREC_F32;
        ggml_backend_dev_t cuda_dev = ggml_backend_get_device(dev);
        if (ggml_backend_dev_supports_op(cuda_dev, c)) {
            fprintf(stderr, "FAIL F7: CUDA supports_op accepted unsupported GGML_PREC_F32 in op_params[3]\n");
            ggml_free(ctx);
            return false;
        }
        ggml_free(ctx);
    }

    // 2. MXFP4 x F32 (M=256, K=2048, N=32) with GGML_PREC_Q8 bypasses native 4-bit packer (< 5e-4 NMSE)
    std::vector<float> a_f32((size_t) M * K);
    std::vector<float> b_f32((size_t) N * K);
    uint32_t rng = 0x12345678u;
    auto next_u = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (rng >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    };
    for (size_t i = 0; i < a_f32.size(); ++i) {
        a_f32[i] = next_u();
    }
    for (size_t i = 0; i < b_f32.size(); ++i) {
        b_f32[i] = next_u();
    }
    std::vector<uint8_t> a_mxfp4(ggml_row_size(GGML_TYPE_MXFP4, K) * (size_t) M);
    ggml_quantize_chunk(GGML_TYPE_MXFP4, a_f32.data(), a_mxfp4.data(), 0, M, K, nullptr);

    auto run_mx = [&](ggml_backend_t bkend, ggml_prec prec, std::vector<float> & out) -> bool {
        ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP4, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, N);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);
        if (prec != GGML_PREC_DEFAULT && !ggml_prec_set_src(c, prec, 1)) {
            ggml_free(ctx);
            return false;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bkend);
        ggml_backend_tensor_set(a, a_mxfp4.data(), 0, a_mxfp4.size());
        ggml_backend_tensor_set(b, b_f32.data(),   0, b_f32.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        ggml_backend_graph_compute(bkend, gf);
        ggml_backend_synchronize(bkend);
        out.resize((size_t) M * N);
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> ref, got_q8;
    if (!run_mx(cpu, GGML_PREC_DEFAULT, ref) || !run_mx(dev, GGML_PREC_Q8, got_q8)) {
        fprintf(stderr, "FAIL F7: MXFP4 Q8 execution failed\n");
        return false;
    }
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got_q8[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    const double nmse = ref2 > 0.0 ? err2 / ref2 : err2;
    if (!std::isfinite(nmse) || nmse > 5e-4) {
        fprintf(stderr, "FAIL F7: MXFP4 GGML_PREC_Q8 nmse=%.6e (limit 5e-4)\n", nmse);
        return false;
    }
    printf("PASS F7: API rejection ok, MXFP4 GGML_PREC_Q8 (M=%lld,K=%lld,N=%lld) nmse=%.6e (< 5e-4)\n",
           (long long) M, (long long) K, (long long) N, nmse);
    return true;
}


// F8: MXFP4 with GGML_PREC_Q8 must retain F32 accumulation/output range (no FP16 overflow at 131072)
// for both dense MUL_MAT and indexed MUL_MAT_ID.
static bool run_f8_mxfp4_q8_range_case(ggml_backend_t dev) {
    constexpr int64_t K = 4096;
    constexpr int64_t M = 256;
    constexpr int64_t N = 32;
    constexpr float expected = float(K) * 4.0f * 8.0f; // 131072.0f (> FP16 max 65504)

    std::vector<float> a_f32((size_t) M * K, 4.0f);
    std::vector<uint8_t> a_mx(ggml_row_size(GGML_TYPE_MXFP4, K) * (size_t) M);
    ggml_quantize_chunk(GGML_TYPE_MXFP4, a_f32.data(), a_mx.data(), 0, M, K, nullptr);
    std::vector<float> b_f32((size_t) N * K, 8.0f);

    // 1) Dense MUL_MAT
    {
        ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP4, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, N);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);
        if (!ggml_prec_set_src(c, GGML_PREC_Q8, 1)) {
            fprintf(stderr, "FAIL F8 dense: ggml_prec_set_src failed\n");
            ggml_free(ctx);
            return false;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(a, a_mx.data(),  0, a_mx.size());
        ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        if (dev->iface.graph_reserve && !dev->iface.graph_reserve(dev, &gf, 1)) {
            fprintf(stderr, "FAIL F8 dense: graph_reserve failed\n");
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        std::vector<float> got((size_t) M * N);
        ggml_backend_tensor_get(c, got.data(), 0, got.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double err2 = 0.0, ref2 = 0.0;
        for (float v : got) {
            if (!std::isfinite(v)) {
                fprintf(stderr, "FAIL F8 dense: non-finite output %g (expected %.1f)\n", v, expected);
                return false;
            }
            const double d = (double) v - (double) expected;
            err2 += d * d;
            ref2 += (double) expected * (double) expected;
        }
        const double nmse = err2 / ref2;
        if (nmse > 5e-4) {
            fprintf(stderr, "FAIL F8 dense: nmse=%.6e (got[0]=%.1f expected=%.1f)\n", nmse, got[0], expected);
            return false;
        }
    }

    // 2) Indexed MUL_MAT_ID (2 experts, 2 active experts, 32 tokens)
    {
        constexpr int64_t E = 2;
        std::vector<uint8_t> a_mx_e(a_mx.size() * (size_t) E);
        for (int64_t e = 0; e < E; ++e) {
            memcpy(a_mx_e.data() + (size_t) e * a_mx.size(), a_mx.data(), a_mx.size());
        }
        std::vector<int32_t> ids_data((size_t) (2 * N));
        for (int64_t t = 0; t < N; ++t) {
            ids_data[(size_t) (2 * t + 0)] = 0;
            ids_data[(size_t) (2 * t + 1)] = 1;
        }
        ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, K, M, E);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,   K, 1, N);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,   2, N);
        ggml_tensor * c   = ggml_mul_mat_id(ctx, a, b, ids);
        if (!ggml_prec_set_src(c, GGML_PREC_Q8, 1)) {
            fprintf(stderr, "FAIL F8 mul_mat_id: ggml_prec_set_src failed\n");
            ggml_free(ctx);
            return false;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(a,   a_mx_e.data(),   0, a_mx_e.size());
        ggml_backend_tensor_set(b,   b_f32.data(),    0, b_f32.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        if (dev->iface.graph_reserve && !dev->iface.graph_reserve(dev, &gf, 1)) {
            fprintf(stderr, "FAIL F8 mul_mat_id: graph_reserve failed\n");
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        std::vector<float> got((size_t) M * 2 * N);
        ggml_backend_tensor_get(c, got.data(), 0, got.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double err2 = 0.0, ref2 = 0.0;
        for (float v : got) {
            if (!std::isfinite(v)) {
                fprintf(stderr, "FAIL F8 mul_mat_id: non-finite output %g (expected %.1f)\n", v, expected);
                return false;
            }
            const double d = (double) v - (double) expected;
            err2 += d * d;
            ref2 += (double) expected * (double) expected;
        }
        const double nmse = err2 / ref2;
        if (nmse > 5e-4) {
            fprintf(stderr, "FAIL F8 mul_mat_id: nmse=%.6e (got[0]=%.1f expected=%.1f)\n", nmse, got[0], expected);
            return false;
        }
    }

    printf("PASS F8: MXFP4 GGML_PREC_Q8 dense & indexed finite range (expected=%.1f, nmse < 5e-4)\n", expected);
    return true;
}

// F9: Indexed MUL_MAT_ID with a padded src1 view [2048, 2, 32] of [2048, 3, 32] (distinct poison
// rows in slot 2) and MXFP4 + GGML_PREC_Q8 must preserve token stride nb12/nb11 and match CPU.
static bool run_f9_mxfp4_q8_padded_mmid_case(ggml_backend_t dev, ggml_backend_t cpu) {
    constexpr int64_t K = 2048;
    constexpr int64_t M = 128;
    constexpr int64_t E = 2;
    constexpr int64_t N = 32;

    uint32_t rng = 0x9E3779B9u;
    auto next_u = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (rng >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    };

    std::vector<float> a_f32((size_t) E * M * K);
    for (float & v : a_f32) { v = next_u(); }
    std::vector<uint8_t> a_mx(ggml_row_size(GGML_TYPE_MXFP4, K) * (size_t) (E * M));
    ggml_quantize_chunk(GGML_TYPE_MXFP4, a_f32.data(), a_mx.data(), 0, E * M, K, nullptr);

    // Base [K, 3, N]: slots 0 and 1 hold distinct token-dependent values; slot 2 holds large poison values!
    std::vector<float> b_full((size_t) N * 3 * K);
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t s = 0; s < 3; ++s) {
            float * row = b_full.data() + ((size_t) t * 3 + (size_t) s) * (size_t) K;
            if (s == 2) {
                for (int64_t k = 0; k < K; ++k) { row[k] = 100.0f * (float) (t + 1); }
            } else {
                for (int64_t k = 0; k < K; ++k) { row[k] = next_u(); }
            }
        }
    }
    std::vector<int32_t> ids_data((size_t) (2 * N));
    for (int64_t t = 0; t < N; ++t) {
        ids_data[(size_t) (2 * t + 0)] = 0;
        ids_data[(size_t) (2 * t + 1)] = 1;
    }

    auto run_one = [&](ggml_backend_t bkend, std::vector<float> & out) -> bool {
        ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a      = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, K, M, E);
        ggml_tensor * b_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,   K, 3, N);
        ggml_tensor * b_view = ggml_view_3d(ctx, b_base, K, 2, N, b_base->nb[1], b_base->nb[2], 0);
        ggml_tensor * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,   2, N);
        ggml_tensor * c      = ggml_mul_mat_id(ctx, a, b_view, ids);
        if (!ggml_prec_set_src(c, GGML_PREC_Q8, 1)) {
            ggml_free(ctx);
            return false;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bkend);
        ggml_backend_tensor_set(a,      a_mx.data(),     0, a_mx.size());
        ggml_backend_tensor_set(b_base, b_full.data(),   0, b_full.size() * sizeof(float));
        ggml_backend_tensor_set(ids,    ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        if (bkend->iface.graph_reserve && !bkend->iface.graph_reserve(bkend, &gf, 1)) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_graph_compute(bkend, gf);
        ggml_backend_synchronize(bkend);
        out.resize((size_t) M * 2 * N);
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> ref, got;
    if (!run_one(cpu, ref) || !run_one(dev, got)) {
        fprintf(stderr, "FAIL F9: execution failed\n");
        return false;
    }
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
    }
    const double nmse = ref2 > 0.0 ? err2 / ref2 : err2;
    if (!std::isfinite(nmse) || nmse > 5e-4) {
        fprintf(stderr, "FAIL F9: padded MUL_MAT_ID [2048,2,32] of [2048,3,32] nmse=%.6e (limit 5e-4)\n", nmse);
        return false;
    }
    printf("PASS F9: MXFP4 GGML_PREC_Q8 padded MUL_MAT_ID [2048,2,32] of [2048,3,32] nmse=%.6e (< 5e-4)\n", nmse);
    return true;
}

// F10: Indexed MUL_MAT_ID reservation on MXFP4 [4096, 4096, 4] x F32 [4096, 2, 32] with GGML_PREC_Q8
// must reserve enough scratch for execution. On Blackwell the reserve log also reports
// preparation of the cuBLAS handle, which lives outside the ggml pool.
static bool run_f10_mxfp4_q8_mmid_reserve_case() {
    ggml_backend_t dev = ggml_backend_cuda_init(0);
    if (!dev) {
        fprintf(stderr, "FAIL F10: could not create a fresh backend\n");
        return false;
    }
    constexpr int64_t K = 4096;
    constexpr int64_t M = 4096;
    constexpr int64_t E = 4;
    constexpr int64_t N = 32;

    ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, K, M, E);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,   K, 2, N);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,   2, N);
    ggml_tensor * c   = ggml_mul_mat_id(ctx, a, b, ids);
    if (!ggml_prec_set_src(c, GGML_PREC_Q8, 1)) {
        fprintf(stderr, "FAIL F10: ggml_prec_set_src failed\n");
        ggml_free(ctx);
        ggml_backend_free(dev);
        return false;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    if (!buf) {
        fprintf(stderr, "FAIL F10: alloc_ctx_tensors failed\n");
        ggml_free(ctx);
        ggml_backend_free(dev);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0);
    std::vector<int32_t> ids_data((size_t) (2 * N));
    for (int64_t t = 0; t < N; ++t) {
        ids_data[(size_t) (2 * t + 0)] = 0;
        ids_data[(size_t) (2 * t + 1)] = 1;
    }
    ggml_backend_tensor_set(ids, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);

    // Enable pool_hold so graph_reserve prepares cuBLAS and scratch up front.
    auto hold = reinterpret_cast<void (*)(ggml_backend_t, bool)>(
        ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), "ggml_backend_pool_hold"));
    if (!hold || !dev->iface.graph_reserve) {
        fprintf(stderr, "FAIL F10: missing pool_hold or graph_reserve\n");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(dev);
        return false;
    }
    hold(dev, true);

    bool ok = true;
    if (!dev->iface.graph_reserve(dev, &gf, 1)) {
        fprintf(stderr, "FAIL F10: graph_reserve failed\n");
        ok = false;
    }
    ggml_backend_synchronize(dev);

    // Both VMM and legacy pool growth count toward held bytes. Device-wide free
    // memory also reflects other processes and, on unified memory, the host.
    size_t held_after_reserve = 0, reachable = 0;
    ggml_cuda_reserve_state(0, &held_after_reserve, &reachable);

    if (ok && ggml_backend_graph_compute(dev, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL F10: graph_compute failed\n");
        ok = false;
    }
    ggml_backend_synchronize(dev);

    size_t held_after_compute = 0;
    ggml_cuda_reserve_state(0, &held_after_compute, &reachable);
    if (ok && held_after_compute > held_after_reserve) {
        fprintf(stderr, "FAIL F10: execution grew the pool by %zu bytes beyond graph_reserve\n",
                held_after_compute - held_after_reserve);
        ok = false;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(dev);
    if (ok) {
        printf("PASS F10: MXFP4 [4096,4096,4] x [4096,2,32] GGML_PREC_Q8 fit within graph_reserve (held bytes %zu -> %zu)\n",
               held_after_reserve, held_after_compute);
    }
    return ok;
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
    // F5b: multi-channel broadcast [2048,256,1,1] x [2048,16,2,1] (decides before flattening)
    ok &= run_broadcast_prec_case(dev, GGML_PREC_DEFAULT, false);
    ok &= run_broadcast_prec_case(dev, GGML_PREC_Q4,      bw_fp4);
    // F7: API rejection & MXFP4 GGML_PREC_Q8 precision execution
    ok &= run_f7_prec_api_and_mxfp4_q8_case(dev, cpu);
    ok &= run_f8_mxfp4_q8_range_case(dev);
    ok &= run_f9_mxfp4_q8_padded_mmid_case(dev, cpu);
    ok &= run_f10_mxfp4_q8_mmid_reserve_case();

    ggml_backend_free(dev);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
