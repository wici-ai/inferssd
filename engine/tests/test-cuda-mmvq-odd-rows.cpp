// Bounds-sensitive regression test for multi-row-per-block MMVQ (mul_mat_vec_q) on odd row counts.
// Verifies that when rows_per_block > 1 (e.g. RDNA4 and generic CUDA for ncols_dst=2..8),
// the trailing block for an odd-M weight matrix never reads past row M-1 in either the ordinary
// loop (Q4_0) or the hoisted-ncols loop (Q4_K, Q6_K, MXFP4, IQ4_XS, Q8_0), and matches CPU output.
//
// On Linux CUDA/HIP, maps the weight buffer directly against an unmapped PROT_NONE guard page via
// hipHostRegister / cudaHostRegister so any OOB read of row M triggers a hardware GPU memory fault.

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
        // Test ordinary loop (Q4_0) and hoisted-ncols loop (Q4_K, Q6_K, MXFP4, IQ4_XS, Q8_0)
        // directly against an unmapped PROT_NONE guard page.
        for (ggml_type tp : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_XS }) {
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

    for (ggml_type tp : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0 }) {
        for (int64_t M : { int64_t(1), int64_t(3), int64_t(129), int64_t(4097) }) {
            for (int64_t N : { int64_t(2), int64_t(8) }) {
                ok &= test_odd_rows_accuracy(gpu, cpu, tp, M, 4096, N);
            }
        }
    }

    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
