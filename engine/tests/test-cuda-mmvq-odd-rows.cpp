// Bounds-sensitive regression test for multi-row-per-block MMVQ (mul_mat_vec_q) on odd row counts.
// Compare odd-M products with CPU results for both the ordinary (Q4_0) and
// hoisted multi-column (Q4_K) weight loops, among other quantization types.
//
// On Linux, when the runtime exports the host registration API, place the weights just
// before a PROT_NONE page so a GPU read of row M can fault on the mapped allocation.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static ggml_backend_dev_t find_cuda_or_rocm_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            const char * name = ggml_backend_dev_name(dev);
            if (name && (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "ROCm", 4) == 0)) {
                return dev;
            }
        }
    }
    return nullptr;
}

#if defined(__linux__)
struct gpu_host_reg_api {
    using reg_fn_t     = int (*)(void *, size_t, unsigned int);
    using unreg_fn_t   = int (*)(void *);
    using get_ptr_fn_t = int (*)(void **, void *, unsigned int);
    using sync_fn_t    = int (*)();

    reg_fn_t     host_register   = nullptr;
    unreg_fn_t   host_unregister = nullptr;
    get_ptr_fn_t get_device_ptr  = nullptr;
    sync_fn_t    device_sync     = nullptr;
    const char * kind            = nullptr;

    static gpu_host_reg_api resolve(bool is_rocm) {
        gpu_host_reg_api api;
        const char * r_sym = is_rocm ? "hipHostRegister"         : "cudaHostRegister";
        const char * u_sym = is_rocm ? "hipHostUnregister"       : "cudaHostUnregister";
        const char * p_sym = is_rocm ? "hipHostGetDevicePointer" : "cudaHostGetDevicePointer";
        const char * s_sym = is_rocm ? "hipDeviceSynchronize"    : "cudaDeviceSynchronize";

        api.host_register   = reinterpret_cast<reg_fn_t>(dlsym(RTLD_DEFAULT, r_sym));
        api.host_unregister = reinterpret_cast<unreg_fn_t>(dlsym(RTLD_DEFAULT, u_sym));
        api.get_device_ptr  = reinterpret_cast<get_ptr_fn_t>(dlsym(RTLD_DEFAULT, p_sym));
        api.device_sync     = reinterpret_cast<sync_fn_t>(dlsym(RTLD_DEFAULT, s_sym));
        api.kind            = is_rocm ? "HIP" : "CUDA";
        return api;
    }

    bool valid() const {
        return host_register && host_unregister && get_device_ptr && device_sync;
    }
};

// Place quantized weights so the final byte of row M-1 sits immediately before a PROT_NONE guard page.
static bool test_guard_page_oob(
        ggml_backend_t gpu, ggml_backend_t cpu, const gpu_host_reg_api & api,
        ggml_type tp, int64_t M, int64_t K, int64_t N) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t row_bytes = ggml_row_size(tp, K);
    const size_t nbytes = (size_t) M * row_bytes;
    const size_t data_pages = ((nbytes + page - 1) / page) * page;
    const size_t guard_bytes = 64 * 1024;
    const size_t offset = data_pages - nbytes;
    GGML_ASSERT((offset % 16) == 0);

    std::mt19937 rng(1234 + (uint32_t) tp + (uint32_t) N);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> a_f32((size_t) (M * K));
    std::vector<float> b_f32((size_t) (N * K));
    for (float & v : a_f32) v = dist(rng);
    for (float & v : b_f32) v = dist(rng);

    std::vector<uint8_t> a_q(nbytes);
    ggml_quantize_chunk(tp, a_f32.data(), a_q.data(), 0, M, K, nullptr);

    void * raw = mmap(nullptr, data_pages + guard_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    GGML_ASSERT(raw != MAP_FAILED);
    GGML_ASSERT(mprotect((char *) raw + data_pages, guard_bytes, PROT_NONE) == 0);
    std::memset(raw, 0xFF, offset);
    std::memcpy((char *) raw + offset, a_q.data(), nbytes);

    constexpr unsigned int kHostRegisterMapped = 0x02; // hipHostRegisterMapped == cudaHostRegisterMapped == 0x02
    int err = api.host_register(raw, data_pages, kHostRegisterMapped);
    if (err != 0) {
        std::fprintf(stderr, "FAIL [guard %s %s M=%lld K=%lld N=%lld]: host_register err=%d\n",
                     api.kind, ggml_type_name(tp), (long long) M, (long long) K, (long long) N, err);
        munmap(raw, data_pages + guard_bytes);
        return false;
    }

    void * dev_ptr = nullptr;
    err = api.get_device_ptr(&dev_ptr, raw, 0);
    GGML_ASSERT(err == 0 && dev_ptr != nullptr);

    // Run on GPU with src0->data pointing directly to the guard-abutting mapped device address.
    std::vector<float> gpu_out((size_t) (M * N));
    {
        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, tp, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buf != nullptr);

        void * orig_a_data = a->data;
        a->data = (char *) dev_ptr + offset;
        ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        ggml_status st = ggml_backend_graph_compute(gpu, gf);
        int sync_err = api.device_sync();
        if (st != GGML_STATUS_SUCCESS || sync_err != 0) {
            std::fprintf(stderr, "FAIL [guard %s %s M=%lld K=%lld N=%lld]: st=%d sync_err=%d\n",
                         api.kind, ggml_type_name(tp), (long long) M, (long long) K, (long long) N,
                         (int) st, sync_err);
            a->data = orig_a_data;
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            api.host_unregister(raw);
            munmap(raw, data_pages + guard_bytes);
            return false;
        }
        ggml_backend_tensor_get(c, gpu_out.data(), 0, gpu_out.size() * sizeof(float));

        a->data = orig_a_data;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    api.host_unregister(raw);
    munmap(raw, data_pages + guard_bytes);

    // Compare against CPU reference.
    std::vector<float> cpu_out((size_t) (M * N));
    {
        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, tp, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(a, a_q.data(), 0, a_q.size());
        ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(c, cpu_out.data(), 0, cpu_out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    double sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        if (!std::isfinite(gpu_out[i])) {
            std::fprintf(stderr, "FAIL [guard %s M=%lld K=%lld N=%lld]: non-finite output at %zu\n",
                         ggml_type_name(tp), (long long) M, (long long) K, (long long) N, i);
            return false;
        }
        const double d = (double) gpu_out[i] - (double) cpu_out[i];
        sum_sq += d * d;
        ref_sq += (double) cpu_out[i] * (double) cpu_out[i];
    }
    const double nmse = sum_sq / (ref_sq + 1e-12);
    if (nmse > 5e-3) {
        std::fprintf(stderr, "FAIL [guard %s M=%lld K=%lld N=%lld]: nmse=%.3e\n",
                     ggml_type_name(tp), (long long) M, (long long) K, (long long) N, nmse);
        return false;
    }
    std::printf("PASS [guard-page %s]: %-6s M=%4lld K=%4lld N=%d nmse=%.3e\n",
                api.kind, ggml_type_name(tp), (long long) M, (long long) K, (int) N, nmse);
    return true;
}
#endif // defined(__linux__)

// Portable check covering odd row counts with 0xFF-poisoned trailing row after a view of M rows.
static bool test_odd_rows_accuracy(
        ggml_backend_t gpu, ggml_backend_t cpu, ggml_type tp, int64_t M, int64_t K, int64_t N) {
    std::mt19937 rng(4321 + (uint32_t) tp + (uint32_t) M + (uint32_t) N);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> a_f32((size_t) (M * K));
    std::vector<float> b_f32((size_t) (N * K));
    for (float & v : a_f32) v = dist(rng);
    for (float & v : b_f32) v = dist(rng);

    const size_t row_bytes = ggml_row_size(tp, K);
    std::vector<uint8_t> a_q_padded((size_t) (M + 1) * row_bytes, 0xFF); // row M poisoned with 0xFF
    ggml_quantize_chunk(tp, a_f32.data(), a_q_padded.data(), 0, M, K, nullptr);

    auto run_on = [&](ggml_backend_t bk, std::vector<float> & out) {
        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a_full = ggml_new_tensor_2d(ctx, tp, K, M + 1);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(a_full, a_q_padded.data(), 0, a_q_padded.size());
        ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));

        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * a = ggml_view_2d(gctx, a_full, K, M, a_full->nb[1], 0);
        ggml_tensor * c = ggml_mul_mat(gctx, a, b);
        ggml_set_output(c);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, c);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bk));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(bk, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(bk);

        out.resize((size_t) (M * N));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> gpu_out, cpu_out;
    run_on(gpu, gpu_out);
    run_on(cpu, cpu_out);

    double sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        if (!std::isfinite(gpu_out[i])) {
            std::fprintf(stderr, "FAIL [odd-rows %s M=%lld K=%lld N=%lld]: non-finite at %zu\n",
                         ggml_type_name(tp), (long long) M, (long long) K, (long long) N, i);
            return false;
        }
        const double d = (double) gpu_out[i] - (double) cpu_out[i];
        sum_sq += d * d;
        ref_sq += (double) cpu_out[i] * (double) cpu_out[i];
    }
    const double nmse = sum_sq / (ref_sq + 1e-12);
    if (nmse > 5e-3) {
        std::fprintf(stderr, "FAIL [odd-rows %s M=%lld K=%lld N=%lld]: nmse=%.3e\n",
                     ggml_type_name(tp), (long long) M, (long long) K, (long long) N, nmse);
        return false;
    }
    std::printf("PASS [odd-rows]: %-6s M=%4lld K=%4lld N=%d nmse=%.3e\n",
                ggml_type_name(tp), (long long) M, (long long) K, (int) N, nmse);
    return true;
}

static double compute_nmse(const std::vector<float> & got, const std::vector<float> & ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return den > 0.0 ? num / den : num;
}

static std::vector<float> cpu_iq1m_fp16_ref(
        const std::vector<uint8_t> & a_q, const std::vector<float> & b_f32,
        int64_t M, int64_t K, int64_t N) {
    const auto * traits = ggml_get_type_traits(GGML_TYPE_IQ1_M);
    const size_t row_bytes = ggml_row_size(GGML_TYPE_IQ1_M, K);
    std::vector<float> a_f16_as_f32((size_t) (M * K));
    std::vector<float> row_tmp((size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        traits->to_float(a_q.data() + (size_t) r * row_bytes, row_tmp.data(), K);
        for (int64_t k = 0; k < K; ++k) {
            a_f16_as_f32[(size_t) r * K + k] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(row_tmp[(size_t) k]));
        }
    }
    std::vector<float> b_f16_as_f32((size_t) (N * K));
    for (size_t i = 0; i < b_f32.size(); ++i) {
        b_f16_as_f32[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(b_f32[i]));
    }
    std::vector<float> out((size_t) (M * N), 0.0f);
    for (int64_t c = 0; c < N; ++c) {
        for (int64_t r = 0; r < M; ++r) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += double(a_f16_as_f32[(size_t) r * K + k]) * double(b_f16_as_f32[(size_t) c * K + k]);
            }
            out[(size_t) c * M + r] = float(acc);
        }
    }
    return out;
}

static bool test_iq1m_fp16_precision_and_layouts(ggml_backend_t gpu, int64_t M, int64_t K, int64_t N, bool test_views) {
    const ggml_type tp = GGML_TYPE_IQ1_M;
    const int64_t blck_size = ggml_blck_size(tp);
    const size_t  type_size = ggml_type_size(tp);
    GGML_ASSERT(K % blck_size == 0);
    std::mt19937 rng(2026 + (uint32_t) M * 13u + (uint32_t) K + (uint32_t) N);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const size_t row_bytes = ggml_row_size(tp, K);
    std::vector<uint8_t> a_q((size_t) M * row_bytes, 0);
    const int64_t half_m = M / 2;
    const int64_t nblocks = K / blck_size;
    for (int64_t r = 0; r < half_m; ++r) {
        for (int64_t b = 0; b < nblocks; ++b) {
            uint8_t * blk = a_q.data() + (size_t) r * row_bytes + (size_t) b * type_size;
            // qs=0, qh=0 -> grid 0 (-1 + 0.125 = -0.875), unit sub-block scales, f16 d = 1.0 (0x3C00)
            uint16_t sc[4] = { 0x0000u, 0x0000u, 0xC000u, 0x3000u };
            std::memcpy(blk + 48, sc, sizeof(sc));
        }
    }
    std::vector<float> a_rand((size_t) (M - half_m) * K);
    for (float & v : a_rand) v = dist(rng);
    ggml_quantize_chunk(tp, a_rand.data(), a_q.data() + (size_t) half_m * row_bytes, 0, M - half_m, K, nullptr);

    // Logical F32 activations: col 0..3 = +1.0f (exact reproducer), col 4..N-1 = random
    std::vector<float> b_logical((size_t) (N * K));
    for (int64_t col = 0; col < N; ++col) {
        for (int64_t k = 0; k < K; ++k) {
            b_logical[(size_t) col * K + k] = (col < 4) ? 1.0f : dist(rng);
        }
    }

    auto eval_graph = [&](auto build_b) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, tp, K, M);
        std::vector<float> b_host;
        ggml_tensor * b_backing = nullptr;
        ggml_tensor * b_input = build_b(ctx, b_backing, b_host);

        ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * c = ggml_mul_mat(gctx, a, b_input);
        ggml_set_output(c);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, c);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(wbuf != nullptr);
        ggml_backend_tensor_set(a, a_q.data(), 0, a_q.size());
        ggml_backend_tensor_set(b_backing, b_host.data(), 0, b_host.size() * sizeof(float));

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);

        std::vector<float> out((size_t) (M * N));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
        return out;
    };

    const auto fp16_ref = cpu_iq1m_fp16_ref(a_q, b_logical, M, K, N);

    auto check_against_fp16 = [&](const char * label, const std::vector<float> & got, double max_nmse, float det_tol) -> bool {
        const float expected = -0.875f * (float) K;
        for (int64_t col = 0; col < std::min<int64_t>(N, 4); ++col) {
            for (int64_t r = 0; r < half_m; ++r) {
                const float v = got[(size_t) col * M + r];
                if (!std::isfinite(v) || std::fabs(v - expected) > det_tol) {
                    std::fprintf(stderr, "FAIL [%s M=%lld K=%lld N=%lld]: det row=%lld col=%lld got=%.4f expected=%.4f\n",
                                 label, (long long) M, (long long) K, (long long) N,
                                 (long long) r, (long long) col, v, expected);
                    return false;
                }
            }
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < fp16_ref.size(); ++i) {
            if (!std::isfinite(got[i])) {
                std::fprintf(stderr, "FAIL [%s M=%lld K=%lld N=%lld]: non-finite at %zu\n",
                             label, (long long) M, (long long) K, (long long) N, i);
                return false;
            }
            max_diff = std::max(max_diff, std::fabs(got[i] - fp16_ref[i]));
        }
        const double nmse = compute_nmse(got, fp16_ref);
        if (!std::isfinite(nmse) || nmse > max_nmse) {
            std::fprintf(stderr, "FAIL [%s M=%lld K=%lld N=%lld]: nmse=%.3e (max=%.3e) max_abs_diff=%.3e\n",
                         label, (long long) M, (long long) K, (long long) N, nmse, max_nmse, max_diff);
            return false;
        }
        std::printf("PASS [%s]: iq1_m  M=%3lld K=%4lld N=%3lld nmse=%.3e max_abs_diff=%.3e\n",
                    label, (long long) M, (long long) K, (long long) N, nmse, max_diff);
        return true;
    };

    bool ok = true;

    // Contiguous fused FP16-activation TensorCore GEMM (N <= 64, or N <= 128 for M*K >= 2M) matches exact
    // FP16 x FP16 -> FP32 tightly (<1e-8); wider/smaller BLAS fallback matches <1e-5 even on FP16-accum cuBLAS.
    const bool expect_fused = N <= 64 || (N <= 128 && M * K >= 2048LL * 1024);
    auto contig = eval_graph([&](ggml_context * ctx, ggml_tensor *& backing, std::vector<float> & host) {
        backing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        host = b_logical;
        return backing;
    });
    ok &= check_against_fp16("iq1m-fp16-contig", contig, expect_fused ? 1e-8 : 1e-5, expect_fused ? 1e-4f : 1e-3f);

    if (!test_views) {
        return ok;
    }

    // 1. Padded row stride: K+1 floats (not divisible by 4) with -1.0f sentinel padding
    const int64_t K_pad = K + 1;
    auto padded = eval_graph([&](ggml_context * ctx, ggml_tensor *& backing, std::vector<float> & host) {
        backing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_pad, N);
        host.assign((size_t) (N * K_pad), -1.0f);
        for (int64_t col = 0; col < N; ++col) {
            std::memcpy(host.data() + (size_t) col * K_pad, b_logical.data() + (size_t) col * K, (size_t) K * sizeof(float));
        }
        return ggml_view_2d(ctx, backing, K, N, backing->nb[1], 0);
    });
    ok &= check_against_fp16("iq1m-padded-stride", padded, 1e-5, 1e-3f);

    // 2. Transposed F32 activation matrix: ggml_transpose of [N, K]
    auto transposed = eval_graph([&](ggml_context * ctx, ggml_tensor *& backing, std::vector<float> & host) {
        backing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, K);
        host.resize((size_t) (N * K));
        for (int64_t col = 0; col < N; ++col) {
            for (int64_t k = 0; k < K; ++k) {
                host[(size_t) k * N + col] = b_logical[(size_t) col * K + k];
            }
        }
        return ggml_transpose(ctx, backing);
    });
    ok &= check_against_fp16("iq1m-transposed-f32", transposed, 1e-5, 1e-3f);

    // 3. Contiguous F32 view with 4-byte (non-float4) base offset
    auto unaligned = eval_graph([&](ggml_context * ctx, ggml_tensor *& backing, std::vector<float> & host) {
        backing = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 + N * K);
        host.resize((size_t) (1 + N * K));
        host[0] = -1000.0f;
        std::memcpy(host.data() + 1, b_logical.data(), b_logical.size() * sizeof(float));
        return ggml_view_2d(ctx, backing, K, N, (size_t) K * sizeof(float), sizeof(float));
    });
    ok &= check_against_fp16("iq1m-unaligned-offset", unaligned, 1e-5, 1e-3f);

    return ok;
}

static bool test_iq1m_mmid_and_transposed_ids(
        ggml_backend_t gpu, int64_t M, int64_t K, int64_t E, int64_t U, int64_t N, int64_t ne11) {
    const ggml_type tp = GGML_TYPE_IQ1_M;
    const size_t row_bytes = ggml_row_size(tp, K);
    std::mt19937 rng(4242 + (uint32_t) N * 31u + (uint32_t) ne11 * 7u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> w_f32((size_t) (E * M * K));
    for (float & v : w_f32) v = dist(rng);
    std::vector<uint8_t> w_q((size_t) (E * M) * row_bytes);
    ggml_quantize_chunk(tp, w_f32.data(), w_q.data(), 0, E * M, K, nullptr);

    std::vector<float> b_f32((size_t) (N * ne11 * K));
    for (float & v : b_f32) v = dist(rng);

    // Deterministic unique experts per token (requires U <= E)
    GGML_ASSERT(U <= E);
    std::vector<int32_t> ids_contig((size_t) (N * U));
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t u = 0; u < U; ++u) {
            ids_contig[(size_t) t * U + u] = (int32_t) ((t * 3 + u) % E);
        }
    }

    // Exact CPU FP16 x FP16 -> FP32 reference
    const auto * traits = ggml_get_type_traits(tp);
    std::vector<float> ref((size_t) (N * U * M), 0.0f);
    std::vector<float> row_tmp((size_t) K);
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t u = 0; u < U; ++u) {
            const int64_t e = ids_contig[(size_t) t * U + u];
            const int64_t ch = u % ne11;
            const float * bx = b_f32.data() + ((size_t) t * ne11 + ch) * K;
            for (int64_t r = 0; r < M; ++r) {
                traits->to_float(w_q.data() + ((size_t) e * M + r) * row_bytes, row_tmp.data(), K);
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const float wf = ggml_fp16_to_fp32(ggml_fp32_to_fp16(row_tmp[(size_t) k]));
                    const float bf = ggml_fp16_to_fp32(ggml_fp32_to_fp16(bx[(size_t) k]));
                    acc += double(wf) * double(bf);
                }
                ref[((size_t) t * U + u) * M + r] = float(acc);
            }
        }
    }

    auto eval_mmid = [&](bool transpose_ids) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_3d(ctx, tp, K, M, E);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, N);
        ggml_tensor * ids_backing = nullptr;
        ggml_tensor * ids_in = nullptr;
        std::vector<int32_t> ids_host;
        if (!transpose_ids) {
            ids_backing = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, N);
            ids_in = ids_backing;
            ids_host = ids_contig;
        } else {
            // Transposed [N, U] -> logical [U, N] with nb[0] = N * 4, nb[1] = 4 (F7 reproducer)
            ids_backing = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N, U);
            ids_in = ggml_transpose(ctx, ids_backing);
            ids_host.resize((size_t) (N * U));
            for (int64_t t = 0; t < N; ++t) {
                for (int64_t u = 0; u < U; ++u) {
                    ids_host[(size_t) u * N + t] = ids_contig[(size_t) t * U + u];
                }
            }
        }

        ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * c = ggml_mul_mat_id(gctx, a, b, ids_in);
        ggml_set_output(c);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, c);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(wbuf != nullptr);
        ggml_backend_tensor_set(a, w_q.data(), 0, w_q.size());
        ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));
        ggml_backend_tensor_set(ids_backing, ids_host.data(), 0, ids_host.size() * sizeof(int32_t));

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);

        std::vector<float> out((size_t) (N * U * M));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
        return out;
    };

    const auto out_contig = eval_mmid(false);
    const double nmse_contig = compute_nmse(out_contig, ref);
    const double contig_tol = (N > 8) ? 1e-8 : 5e-4;
    if (!std::isfinite(nmse_contig) || nmse_contig > contig_tol) {
        std::fprintf(stderr, "FAIL [iq1m-mmid-contig M=%lld K=%lld E=%lld U=%lld N=%lld ne11=%lld]: nmse=%.3e (tol=%.1e)\n",
                     (long long) M, (long long) K, (long long) E, (long long) U, (long long) N, (long long) ne11, nmse_contig, contig_tol);
        return false;
    }
    std::printf("PASS [iq1m-mmid-contig]: iq1_m  M=%3lld K=%3lld E=%lld U=%lld N=%3lld ne11=%lld nmse=%.3e\n",
                (long long) M, (long long) K, (long long) E, (long long) U, (long long) N, (long long) ne11, nmse_contig);

    const auto out_trans = eval_mmid(true);
    const double nmse_trans = compute_nmse(out_trans, ref);
    // When per-expert token count in the host fallback is <= 8, each expert slice uses MMVQ (Q8_1, < 5e-4);
    // when > 8, each expert slice uses FP16 (< 1e-5). Wrong transposed-ID indexing yields NMSE > 1.0.
    const double trans_tol = (N * U / E > 8) ? 1e-5 : 5e-4;
    if (!std::isfinite(nmse_trans) || nmse_trans > trans_tol) {
        std::fprintf(stderr, "FAIL [iq1m-mmid-transposed-ids M=%lld K=%lld E=%lld U=%lld N=%lld ne11=%lld]: nmse=%.3e (tol=%.1e)\n",
                     (long long) M, (long long) K, (long long) E, (long long) U, (long long) N, (long long) ne11, nmse_trans, trans_tol);
        return false;
    }
    std::printf("PASS [iq1m-mmid-transposed-ids]: iq1_m  M=%3lld K=%3lld E=%lld U=%lld N=%3lld ne11=%lld nmse=%.3e\n",
                (long long) M, (long long) K, (long long) E, (long long) U, (long long) N, (long long) ne11, nmse_trans);
    return true;
}

static void fill_iq1m_const_block(uint8_t * blk, uint16_t d_f16_bits) {
    // qs=0, qh=0 -> grid 0 (-1 + 0.125 = -0.875), unit sub-block scales (sc_odd = 1), block scale d_f16
    std::memset(blk, 0, 48);
    uint16_t sc[4] = {
        uint16_t((d_f16_bits & 0x000Fu) << 12),
        uint16_t((d_f16_bits & 0x00F0u) << 8),
        uint16_t((d_f16_bits & 0x0F00u) << 4),
        uint16_t( d_f16_bits & 0xF000u),
    };
    std::memcpy(blk + 48, sc, sizeof(sc));
}

// F4: Padded IQ1_M weight rows (non-contiguous src0) must keep baseline FP32 dequant + SGEMM precision
// rather than rounding FP16-underflowing activations (2^-26) to zero, for both dense and expert slices.
static bool test_iq1m_padded_weight_rows_fp32_precision(ggml_backend_t gpu) {
    const ggml_type tp = GGML_TYPE_IQ1_M;
    const int64_t K = 256;
    const int64_t K_backing = 512;
    const int64_t M = 64;
    const int64_t N = 16;
    const size_t  type_size = ggml_type_size(tp); // 56 bytes
    const size_t  backing_row_bytes = ggml_row_size(tp, K_backing); // 112 bytes
    const float   act_val = std::ldexp(1.0f, -26); // underflows FP16 subnormal min (2^-24) to 0
    const float   expected = -0.875f * (float) K * act_val; // -3.337860107421875e-6f

    bool ok = true;

    // 1. Dense [256, 64] view from [512, 64] with 112-byte row pitch, aligned F32 [256, 16] activations
    {
        std::vector<uint8_t> w_host((size_t) M * backing_row_bytes, 0xFF);
        for (int64_t r = 0; r < M; ++r) {
            fill_iq1m_const_block(w_host.data() + (size_t) r * backing_row_bytes, 0x3C00u); // d = 1.0
            fill_iq1m_const_block(w_host.data() + (size_t) r * backing_row_bytes + type_size, 0x4000u); // padded col = 2.0
        }
        std::vector<float> b_host((size_t) (N * K), act_val);

        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a_backing = ggml_new_tensor_2d(ctx, tp, K_backing, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * a_view = ggml_view_2d(gctx, a_backing, K, M, backing_row_bytes, 0);
        ggml_tensor * c = ggml_mul_mat(gctx, a_view, b);
        ggml_set_output(c);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, c);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(wbuf != nullptr);
        ggml_backend_tensor_set(a_backing, w_host.data(), 0, w_host.size());
        ggml_backend_tensor_set(b, b_host.data(), 0, b_host.size() * sizeof(float));

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);

        std::vector<float> out((size_t) (M * N));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);

        float max_err = 0.0f;
        for (size_t i = 0; i < out.size(); ++i) {
            if (!std::isfinite(out[i]) || std::fabs(out[i] - expected) > 1e-10f) {
                std::fprintf(stderr, "FAIL [iq1m-padded-w-dense]: idx=%zu got=%.9e expected=%.9e\n",
                             i, out[i], expected);
                ok = false;
                break;
            }
            max_err = std::max(max_err, std::fabs(out[i] - expected));
        }
        if (ok) {
            std::printf("PASS [iq1m-padded-w-dense]: iq1_m M=%lld K=%lld pitch=%zu N=%lld got=%.7e max_err=%.3e\n",
                        (long long) M, (long long) K, backing_row_bytes, (long long) N, out[0], max_err);
        }
    }

    // 2. MUL_MAT_ID [256, 64, 2] view from [512, 64, 2] with 112-byte row pitch, N=16 (each expert gets 16 > 8 tokens)
    {
        const int64_t E = 2;
        const int64_t U = 2;
        const size_t  expert_bytes = (size_t) M * backing_row_bytes;
        std::vector<uint8_t> w_host((size_t) E * expert_bytes, 0xFF);
        for (int64_t e = 0; e < E; ++e) {
            for (int64_t r = 0; r < M; ++r) {
                uint8_t * row = w_host.data() + (size_t) e * expert_bytes + (size_t) r * backing_row_bytes;
                fill_iq1m_const_block(row, 0x3C00u);
                fill_iq1m_const_block(row + type_size, 0x4000u);
            }
        }
        std::vector<float> b_host((size_t) (N * K), act_val);
        std::vector<int32_t> ids_host((size_t) (N * U));
        for (int64_t t = 0; t < N; ++t) {
            ids_host[(size_t) t * U + 0] = 0;
            ids_host[(size_t) t * U + 1] = 1;
        }

        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a_backing = ggml_new_tensor_3d(ctx, tp, K_backing, M, E);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, N);

        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * a_view = ggml_view_3d(gctx, a_backing, K, M, E, backing_row_bytes, expert_bytes, 0);
        ggml_tensor * c = ggml_mul_mat_id(gctx, a_view, b, ids);
        ggml_set_output(c);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, c);

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(wbuf != nullptr);
        ggml_backend_tensor_set(a_backing, w_host.data(), 0, w_host.size());
        ggml_backend_tensor_set(b, b_host.data(), 0, b_host.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_host.data(), 0, ids_host.size() * sizeof(int32_t));

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);

        std::vector<float> out((size_t) (N * U * M));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);

        bool mmid_ok = true;
        float max_err = 0.0f;
        for (size_t i = 0; i < out.size(); ++i) {
            if (!std::isfinite(out[i]) || std::fabs(out[i] - expected) > 1e-10f) {
                std::fprintf(stderr, "FAIL [iq1m-padded-w-mmid]: idx=%zu got=%.9e expected=%.9e\n",
                             i, out[i], expected);
                mmid_ok = false;
                break;
            }
            max_err = std::max(max_err, std::fabs(out[i] - expected));
        }
        ok &= mmid_ok;
        if (mmid_ok) {
            std::printf("PASS [iq1m-padded-w-mmid]: iq1_m M=%lld K=%lld E=%lld pitch=%zu N=%lld got=%.7e max_err=%.3e\n",
                        (long long) M, (long long) K, (long long) E, backing_row_bytes, (long long) N, out[0], max_err);
        }
    }

    return ok;
}

// F9: Contiguous IQ1_M view at non-4-byte-aligned offset (e.g. byte offset 2 or 1) must fall back
// cleanly to alignment-safe dequantize_block_iq1_m without misaligned-address faults.
static bool test_iq1m_unaligned_weight_offset(ggml_backend_t gpu, size_t byte_offset) {
    const ggml_type tp = GGML_TYPE_IQ1_M;
    const int64_t K = 256;
    const int64_t M = 64;
    const int64_t N = 16;
    const size_t  row_bytes = ggml_row_size(tp, K); // 56 bytes
    const size_t  nbytes = (size_t) M * row_bytes;

    std::mt19937 rng(9001 + (uint32_t) byte_offset * 17u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<uint8_t> a_q(nbytes, 0);
    for (int64_t r = 0; r < M / 2; ++r) {
        fill_iq1m_const_block(a_q.data() + (size_t) r * row_bytes, 0x3C00u);
    }
    std::vector<float> a_rand((size_t) (M - M / 2) * K);
    for (float & v : a_rand) v = dist(rng);
    ggml_quantize_chunk(tp, a_rand.data(), a_q.data() + (size_t) (M / 2) * row_bytes, 0, M - M / 2, K, nullptr);

    std::vector<float> b_host((size_t) (N * K));
    for (int64_t col = 0; col < N; ++col) {
        for (int64_t k = 0; k < K; ++k) {
            b_host[(size_t) col * K + k] = (col < 4) ? 1.0f : dist(rng);
        }
    }

    // Backing allocation has 1 extra row (56 bytes) so byte_offset in [1..55] fits cleanly.
    GGML_ASSERT(byte_offset > 0 && byte_offset < row_bytes);
    std::vector<uint8_t> backing_host((size_t) (M + 1) * row_bytes, 0xFF);
    std::memcpy(backing_host.data() + byte_offset, a_q.data(), nbytes);

    ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a_backing = ggml_new_tensor_2d(ctx, tp, K, M + 1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

    ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * a_view = ggml_view_2d(gctx, a_backing, K, M, row_bytes, byte_offset);
    ggml_tensor * c = ggml_mul_mat(gctx, a_view, b);
    ggml_set_output(c);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, c);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(wbuf != nullptr);
    ggml_backend_tensor_set(a_backing, backing_host.data(), 0, backing_host.size());
    ggml_backend_tensor_set(b, b_host.data(), 0, b_host.size() * sizeof(float));

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(gpu);

    std::vector<float> out((size_t) (M * N));
    ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

    ggml_gallocr_free(alloc);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);

    const auto ref = cpu_iq1m_fp16_ref(a_q, b_host, M, K, N);
    const float expected_det = -0.875f * (float) K;
    for (int64_t col = 0; col < 4; ++col) {
        for (int64_t r = 0; r < M / 2; ++r) {
            const float v = out[(size_t) col * M + r];
            if (!std::isfinite(v) || std::fabs(v - expected_det) > 1e-3f) {
                std::fprintf(stderr, "FAIL [iq1m-unaligned-w offs=%zu]: det row=%lld col=%lld got=%.4f expected=%.4f\n",
                             byte_offset, (long long) r, (long long) col, v, expected_det);
                return false;
            }
        }
    }
    const double nmse = compute_nmse(out, ref);
    if (!std::isfinite(nmse) || nmse > 1e-5) {
        std::fprintf(stderr, "FAIL [iq1m-unaligned-w offs=%zu]: nmse=%.3e\n", byte_offset, nmse);
        return false;
    }
    std::printf("PASS [iq1m-unaligned-w]: iq1_m M=%lld K=%lld N=%lld offset=%zu nmse=%.3e\n",
                (long long) M, (long long) K, (long long) N, byte_offset, nmse);
    return true;
}

struct pool_growth_log_state {
    int warnings = 0;
};

static void pool_growth_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    auto * st = static_cast<pool_growth_log_state *>(user_data);
    if ((level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) && text != nullptr) {
        if (std::strstr(text, "past its") != nullptr ||
            std::strstr(text, "reservation") != nullptr ||
            std::strstr(text, "grows by") != nullptr) {
            st->warnings++;
            std::fprintf(stderr, "POOL_GROWTH_WARN: %s", text);
        }
    }
}

enum class iq1m_mmid_layout { transposed_ids, padded_experts, compute_view };

// F8: Verify graph_reserve covers every reachable per-expert dispatch (MMVQ, fused IQ1_M Split-K, BLAS)
// in the sorted MUL_MAT_ID fallback with zero pool growth during execution.
static bool test_iq1m_mmid_reserve_no_pool_growth(
        ggml_backend_dev_t dev, ggml_backend_t cpu, int64_t M, int64_t K, int64_t E, int64_t U, int64_t N,
        iq1m_mmid_layout layout = iq1m_mmid_layout::transposed_ids) {
    const ggml_type tp = GGML_TYPE_IQ1_M;
    const size_t row_bytes = ggml_row_size(tp, K);
    const size_t type_size = ggml_type_size(tp);
    const int64_t nblocks = K / ggml_blck_size(tp);

    const bool transpose_ids = layout == iq1m_mmid_layout::transposed_ids;
    const size_t expert_bytes = (size_t) M * row_bytes;
    const size_t pitch = layout == iq1m_mmid_layout::padded_experts ? GGML_PAD(expert_bytes, 256) : expert_bytes;
    const int64_t backing_rows = (int64_t) ((pitch * E + row_bytes - 1) / row_bytes);

    // Deterministic blocks: expert e uses scale d = 1.0 (0x3C00) for even experts, 0.5 (0x3800) for odd experts.
    std::vector<uint8_t> w_q((size_t) backing_rows * row_bytes);
    uint8_t blk_even[56], blk_odd[56];
    fill_iq1m_const_block(blk_even, 0x3C00u);
    fill_iq1m_const_block(blk_odd,  0x3800u);
    for (int64_t e = 0; e < E; ++e) {
        const uint8_t * pat = (e & 1) ? blk_odd : blk_even;
        uint8_t * base = w_q.data() + (size_t) e * pitch;
        for (int64_t r = 0; r < M; ++r) {
            uint8_t * row = base + (size_t) r * row_bytes;
            for (int64_t b = 0; b < nblocks; ++b) {
                std::memcpy(row + (size_t) b * type_size, pat, type_size);
            }
        }
    }

    std::vector<float> b_host((size_t) (N * K), 1.0f);
    // Balanced routing: every expert receives exactly (N * U) / E tokens.
    GGML_ASSERT(U <= E && (N * U) % E == 0);
    std::vector<int32_t> ids_host((size_t) (N * U));
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t u = 0; u < U; ++u) {
            const int32_t e = (int32_t) ((t * U + u) % E);
            ids_host[transpose_ids ? u * N + t : t * U + u] = e;
        }
    }

    // Use a fresh backend instance so prior tests cannot leave an oversized pool reservation.
    ggml_backend_t gpu_case = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(gpu_case != nullptr);

    pool_growth_log_state log_state;
    ggml_log_set(pool_growth_log_cb, &log_state);

    ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * backing = transpose_ids ? ggml_new_tensor_3d(ctx, tp, K, M, E)
                                          : ggml_new_tensor_2d(ctx, tp, K, backing_rows);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N);
    ggml_tensor * ids_backing = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, transpose_ids ? N : U, transpose_ids ? U : N);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx, gpu_case);
    GGML_ASSERT(wbuf != nullptr);
    if (layout == iq1m_mmid_layout::compute_view) {
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    }
    ggml_backend_tensor_set(backing, w_q.data(), 0, w_q.size());
    ggml_backend_tensor_set(b, b_host.data(), 0, b_host.size() * sizeof(float));
    ggml_backend_tensor_set(ids_backing, ids_host.data(), 0, ids_host.size() * sizeof(int32_t));

    ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * a = transpose_ids ? backing : ggml_view_3d(gctx, backing, K, M, E, row_bytes, pitch, 0);
    ggml_tensor * ids_in = transpose_ids ? ggml_transpose(gctx, ids_backing) : ids_backing;
    ggml_tensor * c = ggml_mul_mat_id(gctx, a, b, ids_in);
    ggml_set_output(c);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, c);

    ggml_backend_t backends[2] = { gpu_case, cpu };
    ggml_backend_buffer_type_t bufts[2] = {
        ggml_backend_get_default_buffer_type(gpu_case),
        ggml_backend_get_default_buffer_type(cpu),
    };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, true);
    GGML_ASSERT(sched != nullptr);
    ggml_backend_sched_set_tensor_backend(sched, c, gpu_case);

    bool ok = ggml_backend_sched_reserve(sched, gf);
    if (!ok) {
        std::fprintf(stderr, "FAIL [iq1m-mmid-reserve M=%lld K=%lld E=%lld U=%lld N=%lld]: sched_reserve failed\n",
                     (long long) M, (long long) K, (long long) E, (long long) U, (long long) N);
    }
    if (ok) {
        ok = ggml_backend_sched_alloc_graph(sched, gf);
    }
    if (ok) {
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        ggml_backend_synchronize(gpu_case);
    }

    std::vector<float> out((size_t) (N * U * M));
    if (ok) {
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    }

    ggml_log_set(nullptr, nullptr);
    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_backend_free(gpu_case);

    if (log_state.warnings != 0) {
        std::fprintf(stderr, "FAIL [iq1m-mmid-reserve M=%lld K=%lld E=%lld U=%lld N=%lld]: %d pool growth warning(s)\n",
                     (long long) M, (long long) K, (long long) E, (long long) U, (long long) N, log_state.warnings);
        return false;
    }
    if (!ok) {
        return false;
    }

    // Check sampled rows across every (token, slot) against exact deterministic product.
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t u = 0; u < U; ++u) {
            const int32_t e = ids_host[transpose_ids ? u * N + t : t * U + u];
            const float expected = ((e & 1) ? -0.4375f : -0.875f) * (float) K;
            const float tol = std::fabs(expected) * 5e-3f + 1e-2f;
            for (int64_t r : { int64_t(0), M / 2, M - 1 }) {
                const float v = out[((size_t) t * U + u) * M + r];
                if (!std::isfinite(v) || std::fabs(v - expected) > tol) {
                    std::fprintf(stderr, "FAIL [iq1m-mmid-reserve M=%lld K=%lld N=%lld]: t=%lld u=%lld r=%lld got=%.4f expected=%.4f\n",
                                 (long long) M, (long long) K, (long long) N, (long long) t, (long long) u, (long long) r, v, expected);
                    return false;
                }
            }
        }
    }

    std::printf("PASS [iq1m-mmid-reserve]: iq1_m M=%4lld K=%4lld E=%lld U=%lld N=%2lld pitch=%zu (per-expert=%lld) pool_growth_warns=0\n",
                (long long) M, (long long) K, (long long) E, (long long) U, (long long) N, pitch, (long long) ((N * U) / E));
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_cuda_or_rocm_dev();
    if (!dev) {
        std::printf("[cuda-mmvq-odd-rows] SKIP (no CUDA/ROCm device)\n");
        return 0;
    }
    const bool is_rocm = std::strncmp(ggml_backend_dev_name(dev), "ROCm", 4) == 0;
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(gpu != nullptr && cpu != nullptr);

    bool ok = true;

#if defined(__linux__)
    const gpu_host_reg_api api = gpu_host_reg_api::resolve(is_rocm);
    if (api.valid()) {
        // RDNA4 processes two Q8_0 rows per block only at N=8.
        for (ggml_type tp : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ1_M }) {
            for (int64_t N : { int64_t(2), int64_t(4), int64_t(8) }) {
                ok &= test_guard_page_oob(gpu, cpu, api, tp, 4097, 4096, N);
            }
        }
        ok &= test_guard_page_oob(gpu, cpu, api, GGML_TYPE_Q8_0, 4097, 4096, 8);
    } else {
        std::fprintf(stderr, "WARN: %s host register symbols unavailable; skipping guard-page phase\n", api.kind);
    }
#else
    (void) is_rocm;
#endif

    for (ggml_type tp : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ1_M, GGML_TYPE_Q8_0 }) {
        for (int64_t M : { int64_t(1), int64_t(3), int64_t(129), int64_t(4097) }) {
            for (int64_t N : { int64_t(2), int64_t(8) }) {
                ok &= test_odd_rows_accuracy(gpu, cpu, tp, M, 4096, N);
            }
        }
    }

    // F1 + F4: dense IQ1_M FP16-activation TensorCore precision, odd-M, Split-K, large-M*K fused N=128, and strided/transposed/unaligned views
    for (int64_t N : { int64_t(16), int64_t(64), int64_t(128), int64_t(512) }) {
        ok &= test_iq1m_fp16_precision_and_layouts(gpu, 67, 256, N, N == 16 || N == 128);
    }
    ok &= test_iq1m_fp16_precision_and_layouts(gpu, 1027, 2048, 128, false);
    ok &= test_iq1m_fp16_precision_and_layouts(gpu, 131, 1024, 16, false);

    // F4: padded IQ1_M weight rows must preserve FP32 dequant + SGEMM precision (dense + expert slices)
    ok &= test_iq1m_padded_weight_rows_fp32_precision(gpu);

    // F9: contiguous IQ1_M weight views at non-4-byte-aligned byte offsets (offset 2 and odd offset 1)
    ok &= test_iq1m_unaligned_weight_offset(gpu, 2);
    ok &= test_iq1m_unaligned_weight_offset(gpu, 1);

    // F7: IQ1_M MUL_MAT_ID contiguous + transposed ids at N=8 (RDNA4 MMVQ boundary) and N=16, 64
    ok &= test_iq1m_mmid_and_transposed_ids(gpu, 64, 256, 2, 2, 8, 1);
    for (int64_t N : { int64_t(16), int64_t(64) }) {
        for (int64_t ne11 : { int64_t(1), int64_t(2) }) {
            ok &= test_iq1m_mmid_and_transposed_ids(gpu, 67, 256, 8, 2, N, ne11);
        }
    }
    ok &= test_iq1m_mmid_and_transposed_ids(gpu, 67, 256, 2, 2, 16, 1);

    // F8: Graph reserve followed by execution with zero pool growth across MMVQ & Split-K fallback regimes
    ok &= test_iq1m_mmid_reserve_no_pool_growth(dev, cpu,   67,  256, 8, 2, 16); // 4-tok MMVQ slices
    ok &= test_iq1m_mmid_reserve_no_pool_growth(dev, cpu,   64,  256, 2, 2,  8); // N=8 transposed-ID fallback
    ok &= test_iq1m_mmid_reserve_no_pool_growth(dev, cpu, 4032, 4096, 8, 2, 64); // 82-SM Split-K reproducer
    ok &= test_iq1m_mmid_reserve_no_pool_growth(dev, cpu, 2048, 4096, 8, 2, 64); // 64-CU RDNA4 Split-K reproducer
    ok &= test_iq1m_mmid_reserve_no_pool_growth(dev, cpu, 6144, 4096, 8, 2, 64); // 170-SM VMM-boundary Split-K reproducer

    // At eight tokens, contiguous IDs alone cannot guarantee a valid direct MMVQ launch.
    // 67 rows at 56 bytes each round up to a 3840-byte expert pitch, not a whole number of blocks.
    ok &= test_iq1m_mmid_reserve_no_pool_growth(dev, cpu, 67, 256, 2, 2, 8, iq1m_mmid_layout::padded_experts);
    ok &= test_iq1m_mmid_reserve_no_pool_growth(dev, cpu, 64, 256, 2, 2, 8, iq1m_mmid_layout::compute_view);

    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
