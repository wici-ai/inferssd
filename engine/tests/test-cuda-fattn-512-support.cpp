// Regression test for CUDA/HIP 512/512 MLA FlashAttention dispatch support & accuracy:
// explicitly asserts ggml_backend_dev_supports_op() == true (preventing silent backend skips)
// for non-multiple-of-4 GQA ratios (e.g. GQA=6, n_q=8, KV=512 on RDNA4) as well as multi-row
// and decode boundary shapes with both V==K and separate V.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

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

static bool run_case(
        ggml_backend_dev_t dev, ggml_backend_t gpu, ggml_backend_t cpu,
        int64_t gqa, int64_t n_q, int64_t n_kv, bool v_is_k, const char * label) {
    const int64_t D = 512;
    const int64_t m_rows = GGML_PAD(n_q, 64);

    std::vector<float> q_h((size_t) (D * gqa * n_q));
    for (size_t i = 0; i < q_h.size(); ++i) {
        q_h[i] = 0.05f * std::sin((float) (i * 7 + 1));
    }
    std::vector<ggml_fp16_t> k_h((size_t) (D * n_kv));
    std::vector<ggml_fp16_t> v_h(v_is_k ? 0 : (size_t) (D * n_kv));
    for (size_t i = 0; i < k_h.size(); ++i) {
        k_h[i] = ggml_fp32_to_fp16(0.08f * std::cos((float) (i * 11 + 3)));
        if (!v_is_k) {
            v_h[i] = ggml_fp32_to_fp16(0.12f * std::sin((float) (i * 13 + 5)));
        }
    }
    std::vector<ggml_fp16_t> mask_h((size_t) (n_kv * m_rows), ggml_fp32_to_fp16(0.0f));
    std::vector<float> sinks_h((size_t) gqa, 0.0f);

    auto exec_on = [&](ggml_backend_t backend, bool assert_support, std::vector<float> & out) -> bool {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q0    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, gqa, n_q, 1);
        ggml_tensor * k0    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, n_kv, 1);
        ggml_tensor * v0    = v_is_k ? nullptr : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, n_kv, 1);
        ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, m_rows, 1, 1);
        ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, gqa);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(q0, q_h.data(), 0, q_h.size() * sizeof(float));
        ggml_backend_tensor_set(k0, k_h.data(), 0, k_h.size() * sizeof(ggml_fp16_t));
        if (v0) {
            ggml_backend_tensor_set(v0, v_h.data(), 0, v_h.size() * sizeof(ggml_fp16_t));
        }
        ggml_backend_tensor_set(mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(sinks, sinks_h.data(), 0, sinks_h.size() * sizeof(float));

        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * q = ggml_permute(gctx, q0, 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(gctx, k0, 0, 2, 1, 3);
        ggml_tensor * v = v_is_k ? ggml_permute(gctx, k0, 0, 2, 1, 3) : ggml_permute(gctx, v0, 0, 2, 1, 3);
        ggml_tensor * dst = ggml_flash_attn_ext(gctx, q, k, v, mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(dst, sinks);
        ggml_flash_attn_ext_set_prec(dst, GGML_PREC_F32);

        if (assert_support && !ggml_backend_dev_supports_op(dev, dst)) {
            std::fprintf(stderr, "FAIL [%s]: ggml_backend_dev_supports_op returned false\n", label);
            ggml_free(gctx);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }

        ggml_set_output(dst);
        ggml_build_forward_expand(gf, dst);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);

        out.resize((size_t) ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> ref_out, gpu_out;
    if (!exec_on(gpu, true, gpu_out)) {
        return false;
    }
    exec_on(cpu, false, ref_out);

    float max_abs = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (!std::isfinite(gpu_out[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite output at %zu\n", label, i);
            return false;
        }
        max_abs = std::max(max_abs, std::fabs(ref_out[i] - gpu_out[i]));
    }
    if (max_abs > 1e-2f) {
        std::fprintf(stderr, "FAIL [%s]: max_abs=%.6f > 1e-2\n", label, max_abs);
        return false;
    }
    std::printf("PASS [%s]: supports_op=true max_abs=%.6f\n", label, max_abs);
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_cuda_or_rocm_dev();
    if (!dev) {
        std::printf("[cuda-fattn-512-support] SKIP (no CUDA/ROCm device)\n");
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(gpu != nullptr && cpu != nullptr);

    bool ok = true;
    // F1 regression case: GQA=6 (not divisible by 4 -> TILE unsupported, must keep MMA support)
    ok &= run_case(dev, gpu, cpu,   6, 8,  512, true,  "512-gqa6-nb8-kv512-Vk");
    // F2 multi-row cases (both V==K and separate V)
    ok &= run_case(dev, gpu, cpu, 128, 4,  512, true,  "512-gqa128-nb4-kv512-Vk");
    ok &= run_case(dev, gpu, cpu, 128, 4,  512, false, "512-gqa128-nb4-kv512-Vn");
    ok &= run_case(dev, gpu, cpu,  16, 4, 4096, true,  "512-gqa16-nb4-kv4096-Vk");
    // Decode boundary cases (below and above 393216 / 196608 score thresholds)
    ok &= run_case(dev, gpu, cpu, 128, 1,  512, true,  "512-gqa128-nb1-kv512-Vk");
    ok &= run_case(dev, gpu, cpu, 128, 1, 4096, true,  "512-gqa128-nb1-kv4096-Vk");
    ok &= run_case(dev, gpu, cpu, 128, 1, 4096, false, "512-gqa128-nb1-kv4096-Vn");
    ok &= run_case(dev, gpu, cpu, 128, 2,  512, true,  "512-gqa128-nb2-kv512-Vk");
    ok &= run_case(dev, gpu, cpu, 128, 2, 1024, true,  "512-gqa128-nb2-kv1024-Vk");

    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
