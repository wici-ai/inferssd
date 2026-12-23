#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
#include "ggml-cuda.h"
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Shape {
    int64_t hidden_size;
    int64_t block_size;
    int64_t n_blocks;
    int64_t group_size;
    int     side;
};

static ggml_tensor * build_conv(
        ggml_context * ctx,
        ggml_tensor *  hidden,
        ggml_tensor *  dynamic,
        ggml_tensor *  base,
        const Shape &  s,
        float          fill_val,
        bool           bad_bcast_t0,
        ggml_tensor ** out_term0) {
    const int64_t n_tokens = s.block_size * s.n_blocks;
    const int64_t n_groups = s.hidden_size / s.group_size;

    ggml_tensor * blocks = ggml_reshape_3d(ctx, hidden, s.hidden_size, s.block_size, s.n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, 2, 2, n_tokens);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < 2; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx, blocks, s.hidden_size, s.block_size - tap, s.n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            ggml_tensor * zeros = ggml_fill(ctx,
                    ggml_new_tensor_3d(ctx, hidden->type, s.hidden_size, tap, s.n_blocks), fill_val);
            values = ggml_concat(ctx, zeros, previous, 1);
        }
        values = ggml_reshape_2d(ctx, values, s.hidden_size, n_tokens);

        ggml_tensor * base_t = ggml_view_1d(ctx, base, s.hidden_size,
                (size_t) s.side * base->nb[2] + (size_t) tap * base->nb[1]);
        ggml_tensor * term_base = ggml_mul(ctx, values, base_t);

        ggml_tensor * coeff_t = ggml_cont(ctx, ggml_view_3d(ctx, coeffs,
                n_groups, 1, n_tokens,
                coeffs->nb[1], coeffs->nb[3],
                (size_t) s.side * coeffs->nb[2] + (size_t) tap * coeffs->nb[1]));
        if (!(tap == 0 && bad_bcast_t0)) {
            coeff_t = ggml_reshape_3d(ctx, coeff_t, 1, n_groups, n_tokens);
        }
        ggml_tensor * term_dyn = ggml_reshape_2d(ctx,
                ggml_mul(ctx, ggml_reshape_3d(ctx, values, s.group_size, n_groups, n_tokens), coeff_t),
                s.hidden_size, n_tokens);

        ggml_tensor * term = ggml_add(ctx, term_dyn, term_base);
        if (tap == 0 && out_term0) {
            *out_term0 = term;
        }
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return result;
}

static int verify_one(
        ggml_backend_t cpu,
        ggml_backend_t gpu,
        const Shape &  s,
        float          fill_val,
        bool           ext_consumer,
        bool           use_mul_mat_producer,
        bool           bad_bcast_t0,
        bool           bench,
        double *       out_us_unfused_ab,
        double *       out_us_fused_ab,
        double *       out_us_unfused_ba,
        double *       out_us_fused_ba) {
    const int64_t n_tokens = s.block_size * s.n_blocks;
    const int64_t n_groups = s.hidden_size / s.group_size;

    std::vector<float> h_hidden((size_t) s.hidden_size * n_tokens);
    std::vector<float> h_dyn((size_t) n_groups * 4 * n_tokens);
    std::vector<float> h_proj((size_t) s.hidden_size * n_groups * 4);
    std::vector<float> h_base((size_t) s.hidden_size * 4);
    for (size_t i = 0; i < h_hidden.size(); ++i) h_hidden[i] = sinf((float)(i % 997) * 0.13f);
    for (size_t i = 0; i < h_dyn.size(); ++i)    h_dyn[i]    = cosf((float)(i % 991) * 0.17f) * 0.5f;
    for (size_t i = 0; i < h_proj.size(); ++i)   h_proj[i]   = cosf((float)(i % 977) * 0.11f) * (0.5f / sqrtf((float) s.hidden_size));
    for (size_t i = 0; i < h_base.size(); ++i)   h_base[i]   = sinf((float)(i % 983) * 0.19f) * 0.25f;

    auto run_on = [&](ggml_backend_t dev, bool force_unfused, std::vector<float> & out, double * us_out) {
        ggml_init_params p{ ggml_tensor_overhead() * 96 + 16384, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.hidden_size, n_tokens);
        ggml_tensor * proj_w = use_mul_mat_producer
            ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.hidden_size, n_groups * 4)
            : nullptr;
        ggml_tensor * dynamic = use_mul_mat_producer
            ? ggml_mul_mat(ctx, proj_w, hidden)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_groups * 4, n_tokens);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.hidden_size, 2, 2);
        ggml_tensor * term0   = nullptr;
        ggml_tensor * res     = build_conv(ctx, hidden, dynamic, base, s, fill_val, bad_bcast_t0, &term0);
        if (force_unfused && term0) {
            ggml_set_output(term0);
        }
        ggml_tensor * final_t = ext_consumer ? ggml_add(ctx, res, term0) : res;

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(hidden, h_hidden.data(), 0, h_hidden.size() * sizeof(float));
        if (use_mul_mat_producer) {
            ggml_backend_tensor_set(proj_w, h_proj.data(), 0, h_proj.size() * sizeof(float));
        } else {
            ggml_backend_tensor_set(dynamic, h_dyn.data(), 0, h_dyn.size() * sizeof(float));
        }
        ggml_backend_tensor_set(base, h_base.data(), 0, h_base.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, final_t);
        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);

        out.resize((size_t) s.hidden_size * n_tokens);
        ggml_backend_tensor_get(final_t, out.data(), 0, out.size() * sizeof(float));

        if (us_out) {
            for (int i = 0; i < 30; ++i) ggml_backend_graph_compute(dev, gf);
            ggml_backend_synchronize(dev);
            auto t0 = std::chrono::steady_clock::now();
            const int iters = 300;
            for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(dev, gf);
            ggml_backend_synchronize(dev);
            auto t1 = std::chrono::steady_clock::now();
            *us_out = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref_cpu, ref_gpu_unfused, got_gpu_fused;
    run_on(cpu, false, ref_cpu, nullptr);
    run_on(gpu, true,  ref_gpu_unfused, bench ? out_us_unfused_ab : nullptr);
    run_on(gpu, false, got_gpu_fused,   bench ? out_us_fused_ab   : nullptr);
    if (bench) {
        std::vector<float> tmp;
        run_on(gpu, false, tmp, out_us_fused_ba);
        run_on(gpu, true,  tmp, out_us_unfused_ba);
    }

    float max_abs_cpu = 0.0f;
    size_t bit_diffs_gpu = 0;
    uint32_t first_unfused_bits = 0, first_fused_bits = 0;
    size_t first_diff_idx = 0;
    for (size_t i = 0; i < ref_cpu.size(); ++i) {
        if (!std::isfinite(ref_cpu[i]) || !std::isfinite(ref_gpu_unfused[i]) || !std::isfinite(got_gpu_fused[i])) {
            fprintf(stderr, "FAIL non-finite output at idx=%zu shape=(%lld,%lld,%lld,%lld,side=%d)\n",
                    i, (long long) s.hidden_size, (long long) s.block_size, (long long) s.n_blocks,
                    (long long) s.group_size, s.side);
            return 1;
        }
        float d = fabsf(ref_cpu[i] - got_gpu_fused[i]);
        if (d > max_abs_cpu) max_abs_cpu = d;

        uint32_t bu = 0, bf = 0;
        std::memcpy(&bu, &ref_gpu_unfused[i], sizeof(uint32_t));
        std::memcpy(&bf, &got_gpu_fused[i],   sizeof(uint32_t));
        if (bu != bf) {
            if (bit_diffs_gpu == 0) {
                first_diff_idx = i;
                first_unfused_bits = bu;
                first_fused_bits = bf;
            }
            ++bit_diffs_gpu;
        }
    }

    const float cpu_tol = use_mul_mat_producer ? 5e-3f : 1e-5f;
    if (bit_diffs_gpu != 0 || max_abs_cpu > cpu_tol) {
        fprintf(stderr, "FAIL shape=(%lld,%lld,%lld,%lld,side=%d,fill=%.1f,ext=%d,mm=%d,badb=%d) "
                        "gpu_bit_diffs=%zu (first idx=%zu unfused=0x%08x fused=0x%08x) max_abs_cpu=%.6e\n",
                (long long) s.hidden_size, (long long) s.block_size, (long long) s.n_blocks,
                (long long) s.group_size, s.side, fill_val, (int) ext_consumer,
                (int) use_mul_mat_producer, (int) bad_bcast_t0,
                bit_diffs_gpu, first_diff_idx, first_unfused_bits, first_fused_bits, max_abs_cpu);
        return 1;
    }

    if (bench) {
        printf("%s %lld %lld %lld %lld %d %.2f %.2f %.2f %.2f %zu %.3e\n",
               use_mul_mat_producer ? "BENCH_MM" : "BENCH",
               (long long) s.hidden_size, (long long) s.block_size, (long long) s.n_blocks,
               (long long) s.group_size, s.side,
               *out_us_unfused_ab, *out_us_fused_ab, *out_us_unfused_ba, *out_us_fused_ba,
               bit_diffs_gpu, max_abs_cpu);
    }
    return 0;
}

int main(int argc, char ** argv) {
    const bool bench = argc > 1 && strcmp(argv[1], "--bench") == 0;
    ggml_backend_t cpu = ggml_backend_cpu_init();
#if defined(GGML_USE_CUDA) || defined(GGML_USE_HIP)
    ggml_backend_t gpu = ggml_backend_cuda_init(0);
#else
    ggml_backend_t gpu = nullptr;
#endif
    if (!gpu) {
        fprintf(stderr, "No CUDA/HIP device available\n");
        ggml_backend_free(cpu);
        return 77;
    }

    std::vector<Shape> shapes = {
        { 256,  8,  1, 16, 0 },
        { 300,  5,  3, 15, 1 },
        { 2048, 8,  1, 32, 0 },
        { 2048, 8,  4, 32, 1 },
        { 2048, 16, 1, 16, 0 },
        { 2048, 16, 4, 16, 0 },
        { 2048, 16, 10, 16, 1 },
        { 4096, 16, 4, 32, 0 },
    };
    for (const auto & s : shapes) {
        double u_ab = 0, f_ab = 0, u_ba = 0, f_ba = 0;
        if (verify_one(cpu, gpu, s, 0.0f, false, false, false, bench, &u_ab, &f_ab, &u_ba, &f_ba) != 0) {
            return 1;
        }
    }
    // Include the dynamic projection in both the parity check and the two timing orders.
    for (int side : { 0, 1 }) {
        double u_ab = 0, f_ab = 0, u_ba = 0, f_ba = 0;
        if (verify_one(cpu, gpu, { 256, 8, 2, 16, side }, 0.0f, false, true, false, bench,
                       &u_ab, &f_ab, &u_ba, &f_ba) != 0) return 1;
    }
    if (!bench) {
        // Negative guards: non-zero FILL, external consumer, and wrong [n_groups, 1, T] broadcast fallback
        if (verify_one(cpu, gpu, { 256,  8, 2, 16, 0 }, 1.0f, false, false, false, false, nullptr, nullptr, nullptr, nullptr) != 0) return 1;
        if (verify_one(cpu, gpu, { 256,  8, 2, 16, 0 }, 0.0f, true,  false, false, false, nullptr, nullptr, nullptr, nullptr) != 0) return 1;
        if (verify_one(cpu, gpu, { 256,  8, 2, 16, 0 }, 0.0f, false, false, true,  false, nullptr, nullptr, nullptr, nullptr) != 0) return 1;
        printf("test-cuda-dflash2-conv: all %zu shapes + real-producer + negative guards passed (0 GPU bit diffs)\n", shapes.size());
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
