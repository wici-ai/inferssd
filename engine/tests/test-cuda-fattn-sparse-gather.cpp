// Regression tests for CUDA/HIP sparse FlashAttention gather-dequant head-offset boundaries:
// verifies that gathered F16 K/V tensors with head offsets exceeding INT32_MAX (both when nb12
// fits in int32_t but nb12 * z_KV overflows, and when nb12 itself exceeds INT32_MAX) execute
// without illegal memory access and produce accurate outputs across all heads on both MMA and
// fallback sparse paths.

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

// Builds a sparse-idx FA graph where each query attends to KV row 0 (followed by n_idx - 1 invalid -1 entries),
// so the exact attention output for every (query, q_head) equals dequant(V[row 0, q_head / gqa]).
static bool run_gather_offset_case(
        ggml_backend_t gpu,
        int64_t D,
        int64_t n_kv_head,
        int64_t gqa,
        int64_t n_kv,
        int64_t n_q,
        int64_t n_idx,
        bool v_is_k_view,
        const char * label) {
    const int64_t n_head = n_kv_head * gqa;

    ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * Q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  D, n_q, n_head, 1);
    ggml_tensor * K_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, D, n_kv_head, n_kv, 1);
    ggml_tensor * V_raw = v_is_k_view ? nullptr
        : ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, D, n_kv_head, n_kv, 1);
    ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32,  n_idx, n_q, 1, 1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) {
        std::fprintf(stderr, "FAIL [%s]: buffer allocation failed\n", label);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_memset(K_raw, 0, 0, ggml_nbytes(K_raw));
    if (V_raw) {
        ggml_backend_tensor_memset(V_raw, 0, 0, ggml_nbytes(V_raw));
    }

    // Distinct per-head row 0 values so any head-offset wraparound produces a large error.
    std::vector<float> row0_f32((size_t) (D * n_kv_head));
    for (int64_t h = 0; h < n_kv_head; ++h) {
        for (int64_t d = 0; d < D; ++d) {
            row0_f32[(size_t) (h * D + d)] = (float) (h + 1) * 0.25f + (float) ((d % 7) - 3) * 0.05f;
        }
    }
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_0, D);
    std::vector<uint8_t> row0_q((size_t) n_kv_head * row_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, row0_f32.data(), row0_q.data(), 0, n_kv_head, D, nullptr);

    std::vector<float> row0_deq((size_t) (D * n_kv_head));
    ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(row0_q.data(), row0_deq.data(), D * n_kv_head);

    ggml_backend_tensor_set(K_raw, row0_q.data(), 0, row0_q.size());
    if (V_raw) {
        ggml_backend_tensor_set(V_raw, row0_q.data(), 0, row0_q.size());
    }

    std::vector<float> q_h((size_t) ggml_nelements(Q), 0.1f);
    ggml_backend_tensor_set(Q, q_h.data(), 0, q_h.size() * sizeof(float));

    std::vector<int32_t> m_h((size_t) (n_idx * n_q), -1);
    for (int64_t q = 0; q < n_q; ++q) {
        m_h[(size_t) (q * n_idx)] = 0;
    }
    ggml_backend_tensor_set(mask, m_h.data(), 0, m_h.size() * sizeof(int32_t));

    ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * K = ggml_permute(gctx, K_raw, 0, 2, 1, 3);
    ggml_tensor * V = v_is_k_view
        ? ggml_view_4d(gctx, K, D, K->ne[1], K->ne[2], K->ne[3], K->nb[1], K->nb[2], K->nb[3], 0)
        : ggml_permute(gctx, V_raw, 0, 2, 1, 3);

    ggml_tensor * out = ggml_flash_attn_ext(gctx, Q, K, V, mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_mask_mode(out, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    if (!ggml_gallocr_alloc_graph(alloc, gf)) {
        std::fprintf(stderr, "FAIL [%s]: graph alloc failed\n", label);
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const ggml_status st = ggml_backend_graph_compute(gpu, gf);
    ggml_backend_synchronize(gpu);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [%s]: graph compute failed (%d)\n", label, (int) st);
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> out_h((size_t) ggml_nelements(out));
    ggml_backend_tensor_get(out, out_h.data(), 0, out_h.size() * sizeof(float));

    // Check first, middle, and last query across every single head (including heads past INT32_MAX).
    float max_err = 0.0f;
    const int64_t check_qs[3] = { 0, n_q / 2, n_q - 1 };
    for (int qi = 0; qi < 3; ++qi) {
        const int64_t q = check_qs[qi];
        for (int64_t hq = 0; hq < n_head; ++hq) {
            const int64_t hk = hq / gqa;
            for (int64_t d = 0; d < D; ++d) {
                const float got = out_h[(size_t) ((q * n_head + hq) * D + d)];
                const float exp = row0_deq[(size_t) (hk * D + d)];
                if (!std::isfinite(got)) {
                    std::fprintf(stderr, "FAIL [%s]: non-finite output at q=%lld hq=%lld d=%lld\n",
                                 label, (long long) q, (long long) hq, (long long) d);
                    ggml_gallocr_free(alloc);
                    ggml_free(gctx);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return false;
                }
                max_err = std::max(max_err, std::fabs(got - exp));
            }
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (max_err > 1e-2f) {
        std::fprintf(stderr, "FAIL [%s]: max_err=%.6f > 1e-2\n", label, max_err);
        return false;
    }
    std::printf("PASS [%s]: max_err=%.6f\n", label, max_err);
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_cuda_or_rocm_dev();
    if (!dev) {
        std::printf("[cuda-fattn-sparse-gather] SKIP (no CUDA/ROCm device)\n");
        return 0;
    }

    size_t free_bytes = 0, total_bytes = 0;
    ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
    const double free_gib = (double) free_bytes / (1024.0 * 1024.0 * 1024.0);
    if (free_gib < 6.0) {
        std::printf("[cuda-fattn-sparse-gather] SKIP (free VRAM %.2f GiB < 6.0 GiB)\n", free_gib);
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(gpu != nullptr);

    bool ok = true;

    // 1. Stride nb12 fits in int32_t (327680 * 512 = 167772160), product nb12 * z_KV overflows INT32_MAX at z_KV >= 13
    //    (packed permuted Q4_0 K with V_is_K_view: ~4.2 GiB VRAM, exercises sparse MMA).
    ok &= run_gather_offset_case(gpu, 256, 16, 8, 655360, 160, 2048, true,
                                 "mma-product-overflow-v-is-k");

    // 2. Same nb12 * z_KV > INT32_MAX boundary on sparse fallback MHA kernel (gqa == 1, ~4.2 GiB VRAM).
    ok &= run_gather_offset_case(gpu, 256, 16, 1, 655360, 160, 2048, true,
                                 "fallback-product-overflow-v-is-k");

    // 3. Stride nb12 itself exceeds INT32_MAX (4198400 * 512 = 2149580800 > INT32_MAX, ~6.8 GiB VRAM).
    if (free_gib >= 9.0) {
        ok &= run_gather_offset_case(gpu, 256, 2, 8, 8396800, 2050, 2048, true,
                                     "mma-stride-overflow-v-is-k");
    }

    // 4. Separate packed permuted Q4_0 K and V ([256,16,655360,1] -> [256,655360,16,1], ~8.5 GiB VRAM).
    if (free_gib >= 11.0) {
        ok &= run_gather_offset_case(gpu, 256, 16, 8, 655360, 160, 2048, false,
                                     "mma-product-overflow-packed-permuted");
    }

    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
