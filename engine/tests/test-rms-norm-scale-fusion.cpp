// Regression test: fused RMS_NORM + SCALE must be bitwise identical to separate
// RMS_NORM followed by SCALE across graph layouts and command-buffer splits
// (including GDN Q/K L2 normalization shapes: ne0=128, scale=1/sqrt(128)).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool device_supports_case(
        ggml_backend_dev_t dev,
        int64_t ne0, int64_t ne1, int64_t ne2,
        float eps, float scale) {
    const size_t ctx_size = ggml_tensor_overhead() * 16;
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    ggml_tensor * y = ggml_scale(ctx, n, scale);
    const bool ok = ggml_backend_dev_supports_op(dev, n) && ggml_backend_dev_supports_op(dev, y);
    ggml_free(ctx);
    return ok;
}

std::vector<float> run_fused(
        ggml_backend_t backend,
        const std::vector<float> & input,
        int64_t ne0, int64_t ne1, int64_t ne2,
        float eps, float scale) {
    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    ggml_tensor * y = ggml_scale(ctx, n, scale);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> out(input.size());
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

std::vector<float> run_unfused(
        ggml_backend_t backend,
        const std::vector<float> & input,
        int64_t ne0, int64_t ne1, int64_t ne2,
        float eps, float scale) {
    // Pass 1: RMS_NORM alone.
    std::vector<float> mid(input.size());
    {
        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> mem(ctx_size);
        ggml_init_params params = { ctx_size, mem.data(), true };
        ggml_context * ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);

        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, n);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(n, mid.data(), 0, mid.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Pass 2: SCALE alone.
    std::vector<float> out(input.size());
    {
        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> mem(ctx_size);
        ggml_init_params params = { ctx_size, mem.data(), true };
        ggml_context * ctx = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);

        ggml_tensor * n = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_tensor * y = ggml_scale(ctx, n, scale);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(n, mid.data(), 0, mid.size() * sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return out;
}

int check_backend(ggml_backend_dev_t dev) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);
    const char * name = ggml_backend_dev_name(dev);

    struct shape_case {
        int64_t ne0, ne1, ne2;
        float eps, scale;
    };
    const shape_case cases[] = {
        { 128, 8, 45, 1e-6f / 128.0f, 1.0f / std::sqrt(128.0f) }, // float4 path, exact GDN L2 norm
        {  30, 4,  7, 1e-5f /  30.0f, 1.0f / std::sqrt( 30.0f) }, // scalar float path (ne0 % 4 != 0)
        { 128, 4,  5, 1e-6f,          1.0f                     }, // scale == 1.0f fast path
    };

    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float) (uint32_t) (rng >> 40) / (float) (1u << 24)) * 6.0f - 3.0f;
    };

    int ran = 0;
    for (const auto & tc : cases) {
        if (!device_supports_case(dev, tc.ne0, tc.ne1, tc.ne2, tc.eps, tc.scale)) {
            std::printf("[%s] SKIP ne0=%lld (RMS_NORM or SCALE unsupported on device)\n", name, (long long) tc.ne0);
            continue;
        }
        const size_t n = (size_t) tc.ne0 * (size_t) tc.ne1 * (size_t) tc.ne2;
        std::vector<float> input(n);
        for (size_t i = 0; i < n; ++i) { input[i] = next_f(); }
        input[0] = 0.0f;
        input[1] = -0.0f;

        const auto fused   = run_fused(backend, input, tc.ne0, tc.ne1, tc.ne2, tc.eps, tc.scale);
        const auto unfused = run_unfused(backend, input, tc.ne0, tc.ne1, tc.ne2, tc.eps, tc.scale);

        size_t diffs = 0;
        for (size_t i = 0; i < n; ++i) {
            if (fused[i] == 0.0f && unfused[i] == 0.0f) {
                continue;
            }
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &fused[i], sizeof(a));
            std::memcpy(&b, &unfused[i], sizeof(b));
            if (a != b) {
                if (diffs < 5) {
                    std::fprintf(stderr, "[%s] ne0=%lld scale=%.9g idx=%zu mismatch: fused=%.9g (0x%08x) unfused=%.9g (0x%08x)\n",
                        name, (long long) tc.ne0, tc.scale, i, fused[i], a, unfused[i], b);
                }
                ++diffs;
            }
        }
        if (diffs > 0) {
            std::fprintf(stderr, "[%s] FAIL: %zu / %zu elements differed between fused and unfused RMS_NORM+SCALE\n",
                name, diffs, n);
            std::abort();
        }
        ++ran;
    }

    ggml_backend_free(backend);
    if (ran > 0) {
        std::printf("[%s] PASS (RMS_NORM+SCALE fused == unfused bitwise across %d shapes)\n", name, ran);
    }
    return ran;
}

} // namespace

int main() {
    ggml_backend_load_all();
    int total_ran = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_CPU ||
            type == GGML_BACKEND_DEVICE_TYPE_GPU ||
            type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            total_ran += check_backend(dev);
        }
    }
    GGML_ASSERT(total_ran > 0);
    return 0;
}
