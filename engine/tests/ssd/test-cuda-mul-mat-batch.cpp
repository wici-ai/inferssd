// Regression tests for CUDA/HIP MUL_MAT batch boundaries:
// 1. Graph reservation and compute on an empty 4th dimension (ne13 == 0).
// 2. Strided batched F16xF16 GEMM past the old 16 * 65535 pointer-grid threshold.
// 3. Broadcast batched F16xF16 GEMM pointer setup past 16 * 65535 batches.
// 4. Quantized MXFP4 large batches covering both oversized products and oversized single axes.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static void check_near(float got, float expected, float tol, const char * message) {
    if (!(std::fabs(got - expected) <= tol)) {
        std::fprintf(stderr, "FAIL: %s (got %.6f, expected %.6f)\n", message, got, expected);
        std::exit(1);
    }
}

static void test_empty_batch_reserve(ggml_backend_t backend) {
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    check(ctx != nullptr, "empty batch ctx init");

    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 16, 1, 1);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 1, 1, 0);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    // Reserve before allocation (as the backend scheduler does with unallocated tensors) and after allocation.
    check(backend->iface.graph_reserve == nullptr || backend->iface.graph_reserve(backend, &graph, 1),
          "empty batch unallocated graph_reserve failed");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "empty batch tensor allocation");
    check(backend->iface.graph_reserve == nullptr || backend->iface.graph_reserve(backend, &graph, 1),
          "empty batch graph_reserve failed");
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
          "empty batch graph_compute failed");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::puts("PASS empty batch graph_reserve");
}

static void test_large_f16_batched_gemm(ggml_backend_t backend, bool broadcast) {
    constexpr int64_t k = 4;
    constexpr int64_t m = 4;
    constexpr int64_t n = 1;
    constexpr int64_t batch = 1048576; // 16 * 65536, above the old 2D pointer-setup gridDim.y limit

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    check(ctx != nullptr, "large f16 ctx init");

    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, k, m, broadcast ? 1 : batch, 1);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, k, n, batch, 1);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "large f16 tensor allocation");

    const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f);
    const ggml_fp16_t last_val = ggml_fp32_to_fp16(broadcast ? 3.0f : 2.0f);
    std::vector<ggml_fp16_t> a_host(ggml_nelements(a), one);
    std::vector<ggml_fp16_t> b_host(ggml_nelements(b), one);
    for (int64_t i = 0; i < k * n; ++i) {
        b_host[(batch - 1) * k * n + i] = last_val;
    }
    ggml_backend_tensor_set(a, a_host.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, b_host.data(), 0, ggml_nbytes(b));

    check(backend->iface.graph_reserve == nullptr || backend->iface.graph_reserve(backend, &graph, 1),
          "large f16 graph_reserve failed");
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
          "large f16 graph_compute failed");

    float first_out[m] = {};
    float last_out[m] = {};
    ggml_backend_tensor_get(out, first_out, 0, sizeof(first_out));
    ggml_backend_tensor_get(out, last_out, (size_t) (batch - 1) * m * sizeof(float), sizeof(last_out));
    const float expected_last = broadcast ? 12.0f : 8.0f;
    for (int64_t i = 0; i < m; ++i) {
        check_near(first_out[i], 4.0f, 1e-2f, "large f16 first slice mismatch");
        check_near(last_out[i], expected_last, 1e-2f, "large f16 last slice mismatch");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("PASS large F16xF16 %s batched GEMM (batch=%lld)\n",
                broadcast ? "broadcast" : "strided", (long long) batch);
}

static void test_large_mxfp4_batch(ggml_backend_t backend, int64_t ne12, int64_t ne13) {
    constexpr int64_t k = 32;
    constexpr int64_t m = 16;
    constexpr int64_t n = 9;
    const int64_t batch = ne12 * ne13;

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    check(ctx != nullptr, "mxfp4 ctx init");

    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_MXFP4, k, m, 1, 1);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, ne12, ne13);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    if (!ggml_backend_supports_op(backend, out)) {
        ggml_free(ctx);
        return;
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "mxfp4 tensor allocation");

    std::vector<float> a_f32(k * m, 1.0f);
    std::vector<uint8_t> a_q(ggml_nbytes(a));
    ggml_quantize_chunk(GGML_TYPE_MXFP4, a_f32.data(), a_q.data(), 0, m, k, nullptr);
    std::vector<float> b_host((size_t) k * n * batch, 1.0f);
    for (int64_t i = 0; i < k * n; ++i) {
        b_host[(size_t) (batch - 1) * k * n + i] = 2.0f;
    }
    ggml_backend_tensor_set(a, a_q.data(), 0, a_q.size());
    ggml_backend_tensor_set(b, b_host.data(), 0, ggml_nbytes(b));

    check(backend->iface.graph_reserve == nullptr || backend->iface.graph_reserve(backend, &graph, 1),
          "mxfp4 graph_reserve failed");
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
          "mxfp4 graph_compute failed");

    float first_out[m * n] = {};
    float last_out[m * n] = {};
    ggml_backend_tensor_get(out, first_out, 0, sizeof(first_out));
    ggml_backend_tensor_get(out, last_out, (size_t) (batch - 1) * m * n * sizeof(float), sizeof(last_out));
    for (int64_t i = 0; i < m * n; ++i) {
        check_near(first_out[i], 32.0f, 1e-1f, "mxfp4 first slice mismatch");
        check_near(last_out[i], 64.0f, 1e-1f, "mxfp4 last slice mismatch");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("PASS MXFP4 batch=[%lld, %lld]\n", (long long) ne12, (long long) ne13);
}

int main() {
    if (ggml_backend_cuda_get_device_count() < 1) {
        std::puts("No CUDA/HIP device; skipping test");
        return 77;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    check(backend != nullptr, "CUDA/HIP backend initialization failed");

    test_empty_batch_reserve(backend);
    test_large_f16_batched_gemm(backend, false);
    test_large_f16_batched_gemm(backend, true);
    test_large_mxfp4_batch(backend, 256, 256);
    test_large_mxfp4_batch(backend, 70000, 1);

    ggml_backend_free(backend);
    return 0;
}
