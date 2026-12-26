// Raw-byte regression test for HIP/ROCm NVFP4 scale decoding across all 256 accepted byte values
// (0x00..0xFF, including 0x7F -> 0.0f, 0x80 -> +0.0f, 0x81..0xFE unsigned positive scales such as
// 0xB8 -> +0.5f, and 0xFF -> 240.0f). Compares GPU dequantization (CPY), MMVQ (n=1), and MMQ (n=16)
// directly against the CPU reference.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static ggml_backend_dev_t find_rocm_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            const char * name = ggml_backend_dev_name(dev);
            if (name && std::strncmp(name, "ROCm", 4) == 0) {
                return dev;
            }
        }
    }
    return nullptr;
}

static bool test_nvfp4_raw_scales(ggml_backend_dev_t dev, ggml_backend_t gpu, ggml_backend_t cpu) {
    // 64 rows x 64 cols = 64 block_nvfp4 blocks = 256 sub-block scales (exact 0x00..0xFF coverage).
    // Each sub-block has qs filled with 0x11 (code 1 = +0.5 in FP4 E2M1 -> kvalue = +1.0,
    // so dequantized weight == +0.5 * 2 * scale_decoded == ggml_ue4m3_to_fp32(d)).
    const int64_t K = 64;
    const int64_t M = 64;
    GGML_ASSERT(QK_NVFP4 == 64 && QK_NVFP4_SUB == 16);

    std::vector<block_nvfp4> raw((size_t) M);
    for (int64_t r = 0; r < M; ++r) {
        for (int s = 0; s < 4; ++s) {
            raw[(size_t) r].d[s] = (uint8_t) (r * 4 + s); // 0x00 .. 0xFF
        }
        std::memset(raw[(size_t) r].qs, 0x11, sizeof(raw[(size_t) r].qs));
    }

    // 1. Direct dequantization (exercises convert.cu dequantize_block_nvfp4 vs CPU dequantize_row_nvfp4)
    std::vector<float> ref_deq((size_t) (K * M));
    const auto * traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    GGML_ASSERT(traits != nullptr && traits->to_float != nullptr);
    traits->to_float(raw.data(), ref_deq.data(), K * M);

    std::vector<float> gpu_deq((size_t) (K * M));
    {
        using dequant_fn_t = bool (*)(ggml_backend_t, enum ggml_type, const void *, enum ggml_type, void *, int64_t);
        auto dequant_fn = reinterpret_cast<dequant_fn_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_dequantize_row"));
        GGML_ASSERT(dequant_fn != nullptr);

        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M);
        ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, M);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(a, raw.data(), 0, raw.size() * sizeof(block_nvfp4));

        GGML_ASSERT(dequant_fn(gpu, GGML_TYPE_NVFP4, a->data, GGML_TYPE_F32, y->data, K * M));
        ggml_backend_tensor_get(y, gpu_deq.data(), 0, gpu_deq.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Check every element of all 256 raw scale sub-blocks (including sign bit of +/-0.0f).
    for (int b = 0; b < 256; ++b) {
        for (int j = 0; j < QK_NVFP4_SUB; ++j) {
            const size_t idx = (size_t) b * QK_NVFP4_SUB + (size_t) j;
            uint32_t rbits = 0, gbits = 0;
            std::memcpy(&rbits, &ref_deq[idx], sizeof(rbits));
            std::memcpy(&gbits, &gpu_deq[idx], sizeof(gbits));
            if (rbits != gbits) {
                std::fprintf(stderr, "FAIL [dequant]: byte 0x%02X elem=%d cpu=%.8g (0x%08x) != gpu=%.8g (0x%08x)\n",
                             b, j, ref_deq[idx], rbits, gpu_deq[idx], gbits);
                return false;
            }
        }
    }
    // Sanity spot checks for 0x7F (0.0f), 0xB8 (+0.5f), 0xFF (240.0f).
    if (gpu_deq[0x7F * 16] != 0.0f || gpu_deq[0xB8 * 16] != 0.5f || gpu_deq[0xFF * 16] != 240.0f) {
        std::fprintf(stderr, "FAIL [spot]: 0x7F=%.6g 0xB8=%.6g 0xFF=%.6g\n",
                     gpu_deq[0x7F * 16], gpu_deq[0xB8 * 16], gpu_deq[0xFF * 16]);
        return false;
    }
    std::printf("PASS [dequant]: all 256 raw NVFP4 scale bytes bitwise identical to CPU\n");

    // 2. MUL_MAT at n=1 (MMVQ vecdotq.cuh) and n=16 (MMQ mmq.cuh) with distinct per-sub-block activations
    for (int64_t N : { int64_t(1), int64_t(16) }) {
        std::vector<float> b_h((size_t) (K * N));
        for (int64_t col = 0; col < N; ++col) {
            for (int64_t k = 0; k < K; ++k) {
                // Non-zero constant per sub-block so all 4 sub-block scales contribute cleanly.
                const int sub = (int) (k / 16);
                b_h[(size_t) (col * K + k)] = (float) (sub + 1) * 0.25f + (float) (col % 3) * 0.125f;
            }
        }

        auto run_mm = [&](ggml_backend_t backend, std::vector<float> & out) {
            ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, M);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, N);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            GGML_ASSERT(buf != nullptr);
            ggml_backend_tensor_set(a, raw.data(), 0, raw.size() * sizeof(block_nvfp4));
            ggml_backend_tensor_set(b, b_h.data(), 0, b_h.size() * sizeof(float));

            ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_tensor * mm = ggml_mul_mat(gctx, a, b);
            ggml_set_output(mm);
            ggml_build_forward_expand(gf, mm);

            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);

            out.resize((size_t) (M * N));
            ggml_backend_tensor_get(mm, out.data(), 0, out.size() * sizeof(float));

            ggml_gallocr_free(alloc);
            ggml_free(gctx);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        };

        std::vector<float> ref_mm, gpu_mm;
        run_mm(cpu, ref_mm);
        run_mm(gpu, gpu_mm);

        float max_rel = 0.0f;
        for (size_t i = 0; i < ref_mm.size(); ++i) {
            const float diff = std::fabs(ref_mm[i] - gpu_mm[i]);
            const float denom = std::max(1.0f, std::fabs(ref_mm[i]));
            max_rel = std::max(max_rel, diff / denom);
            if (!std::isfinite(gpu_mm[i]) || diff / denom > 2e-2f) {
                std::fprintf(stderr, "FAIL [mul_mat n=%lld]: idx=%zu cpu=%.6f gpu=%.6f\n",
                             (long long) N, i, ref_mm[i], gpu_mm[i]);
                return false;
            }
        }
        std::printf("PASS [mul_mat n=%lld]: max_rel=%.6f across all 256 raw scale bytes\n",
                    (long long) N, max_rel);
    }

    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = find_rocm_dev();
    if (!dev) {
        std::printf("[hip-nvfp4-scales] SKIP (no ROCm device)\n");
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(gpu != nullptr && cpu != nullptr);

    const bool ok = test_nvfp4_raw_scales(dev, gpu, cpu);

    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
