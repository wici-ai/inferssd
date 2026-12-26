// Regression tests for Vulkan dense FlashAttention partial GQA grouping:
// 1. Padded Q head stride (nbq1 divisible by 8 floats, nbq2 = 132 floats not divisible by 8)
//    under GQA grouping on CoopMat2/CM1/Scalar compared against CPU reference.
// 2. Bitwise parity between a single dispatch and forced row-range dispatches with a short
//    1-row final tail (64 + 64 + 1 rows) for high GQA ratios (> max_gqa).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_dev_t find_vk_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            const char * name = ggml_backend_dev_name(dev);
            if (name && std::strncmp(name, "Vulkan", 6) == 0) {
                return dev;
            }
        }
    }
    return nullptr;
}

static bool test_padded_q_head_stride(ggml_backend_t vk, ggml_backend_t cpu) {
    // Q shaped [128, 1, 64, 1] with 4 padding floats per head:
    //   nbq2 = 132 * sizeof(float) (not divisible by 8 floats -> must NOT select aligned CM2 variant)
    //   nbq1 = 64 * 132 * sizeof(float) = 8448 * sizeof(float) (divisible by 8 floats!)
    const int64_t D = 128;
    const int64_t D_pad = 132;
    const int64_t n_head = 64;
    const int64_t n_kv = 512;

    std::vector<float> q_raw_h((size_t) (D_pad * n_head));
    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t d = 0; d < D_pad; ++d) {
            if (d < D) {
                q_raw_h[(size_t) (h * D_pad + d)] = 0.05f * std::sin((float) (h * 31 + d * 7 + 1));
            } else {
                // Sentinel in padding slots so any misaligned head load causes a large error.
                q_raw_h[(size_t) (h * D_pad + d)] = 100.0f;
            }
        }
    }

    std::vector<ggml_fp16_t> k_h((size_t) (D * n_kv));
    std::vector<ggml_fp16_t> v_h((size_t) (D * n_kv));
    for (int64_t t = 0; t < n_kv; ++t) {
        for (int64_t d = 0; d < D; ++d) {
            k_h[(size_t) (t * D + d)] = ggml_fp32_to_fp16(0.1f * std::cos((float) (t * 13 + d * 5 + 3)));
            v_h[(size_t) (t * D + d)] = ggml_fp32_to_fp16(0.2f * std::sin((float) (t * 17 + d * 3 + 2)));
        }
    }

    auto run_on = [&](ggml_backend_t backend, std::vector<float> & out) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D_pad, n_head, 1, 1);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, 1, 1);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, 1, 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(q_raw, q_raw_h.data(), 0, q_raw_h.size() * sizeof(float));
        ggml_backend_tensor_set(k, k_h.data(), 0, k_h.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(v, v_h.data(), 0, v_h.size() * sizeof(ggml_fp16_t));

        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        const size_t nbq2 = (size_t) D_pad * sizeof(float);
        const size_t nbq1 = (size_t) n_head * nbq2;
        ggml_tensor * q = ggml_view_4d(gctx, q_raw, D, 1, n_head, 1, nbq1, nbq2, nbq1, 0);
        ggml_tensor * dst = ggml_flash_attn_ext(gctx, q, k, v, nullptr, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(dst, GGML_PREC_F32);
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
    };

    std::vector<float> ref_out, vk_out;
    run_on(cpu, ref_out);
    run_on(vk, vk_out);

    float max_abs = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        if (!std::isfinite(vk_out[i])) {
            std::fprintf(stderr, "FAIL [padded-q-head-stride-gqa]: non-finite output at %zu\n", i);
            return false;
        }
        max_abs = std::max(max_abs, std::fabs(ref_out[i] - vk_out[i]));
    }
    if (max_abs > 1e-2f) {
        std::fprintf(stderr, "FAIL [padded-q-head-stride-gqa]: max_abs=%.6f > 1e-2\n", max_abs);
        return false;
    }
    std::printf("PASS [padded-q-head-stride-gqa]: max_abs=%.6f\n", max_abs);
    return true;
}

static bool test_row_range_short_tail_bitwise(ggml_backend_t vk, ggml_backend_dev_t vk_dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(vk_dev);
    using set_max_flops_fn = uint64_t (*)(ggml_backend_t, uint64_t);
    auto set_max_flops = reinterpret_cast<set_max_flops_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_set_max_flops_per_submit"));
    if (!set_max_flops) {
        std::fprintf(stderr, "FAIL [row-range-short-tail-bitwise]: missing ggml_vk_test_set_max_flops_per_submit\n");
        return false;
    }

    // 129 queries, 68 Q heads, 2 KV heads (qk_ratio = 34 > max_gqa = 32), D = 256, KV = 8192.
    // Under a 64 GFLOP budget, ggml_vk_flash_attn splits into ranges of 64, 64, and 1 rows.
    // Zero Q/K with V[d=0] = {4096, -4096, 1} at keys {0, 4, 8} distinguishes row_split=4 vs row_split=1 in FP16.
    const int64_t D = 256;
    const int64_t n_q = 129;
    const int64_t n_head = 68;
    const int64_t n_kv_head = 2;
    const int64_t n_kv = 8192;

    ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_head, n_q, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, n_kv_head, 1);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, n_kv_head, 1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_tensor_memset(q_raw, 0, 0, ggml_nbytes(q_raw));
    ggml_backend_tensor_memset(k, 0, 0, ggml_nbytes(k));
    ggml_backend_tensor_memset(v, 0, 0, ggml_nbytes(v));

    const ggml_fp16_t v_pos = ggml_fp32_to_fp16(4096.0f);
    const ggml_fp16_t v_neg = ggml_fp32_to_fp16(-4096.0f);
    const ggml_fp16_t v_one = ggml_fp32_to_fp16(1.0f);
    for (int64_t hk = 0; hk < n_kv_head; ++hk) {
        const size_t head_off = (size_t) hk * v->nb[2];
        ggml_backend_tensor_set(v, &v_pos, head_off + 0 * v->nb[1], sizeof(v_pos));
        ggml_backend_tensor_set(v, &v_neg, head_off + 4 * v->nb[1], sizeof(v_neg));
        ggml_backend_tensor_set(v, &v_one, head_off + 8 * v->nb[1], sizeof(v_one));
    }

    auto run_with_budget = [&](uint64_t budget, std::vector<float> & out) {
        const uint64_t prev = set_max_flops(vk, budget);

        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * q = ggml_permute(gctx, q_raw, 0, 2, 1, 3);
        ggml_tensor * dst = ggml_flash_attn_ext(gctx, q, k, v, nullptr, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(dst, GGML_PREC_DEFAULT);
        ggml_set_output(dst);
        ggml_build_forward_expand(gf, dst);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(vk));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(vk);

        out.resize((size_t) ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        set_max_flops(vk, prev);
    };

    std::vector<float> single_out, ranged_out;
    run_with_budget(UINT64_MAX / 4, single_out);
    run_with_budget(64ULL * 1000ULL * 1000ULL * 1000ULL, ranged_out);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (single_out.size() != ranged_out.size() ||
        std::memcmp(single_out.data(), ranged_out.data(), single_out.size() * sizeof(float)) != 0) {
        size_t first_diff = 0;
        for (; first_diff < single_out.size(); ++first_diff) {
            if (std::memcmp(&single_out[first_diff], &ranged_out[first_diff], sizeof(float)) != 0) {
                break;
            }
        }
        std::fprintf(stderr, "FAIL [row-range-short-tail-bitwise]: mismatch at idx %zu (single=%.8g ranged=%.8g)\n",
                     first_diff, single_out[first_diff], ranged_out[first_diff]);
        return false;
    }
    std::printf("PASS [row-range-short-tail-bitwise]: %zu floats bitwise equal (row 128 d=0: %.8g)\n",
                single_out.size(), single_out[(size_t) (128 * n_head * D)]);
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t vk_dev = find_vk_dev();
    if (!vk_dev) {
        std::printf("[vulkan-fattn-gqa] SKIP (no Vulkan device)\n");
        return 0;
    }

    ggml_backend_t vk  = ggml_backend_dev_init(vk_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(vk != nullptr && cpu != nullptr);

    bool ok = true;
    ok &= test_padded_q_head_stride(vk, cpu);
    ok &= test_row_range_short_tail_bitwise(vk, vk_dev);

    ggml_backend_free(cpu);
    ggml_backend_free(vk);
    return ok ? 0 : 1;
}
