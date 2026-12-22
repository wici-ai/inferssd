// Regression tests for CUDA/HIP MUL_MAT batch boundaries:
// 1. Graph reservation and compute on an empty 4th dimension (ne13 == 0).
// 2. Strided batched F16xF16 GEMM past the old 16 * 65535 pointer-grid threshold.
// 3. Broadcast batched F16xF16 GEMM pointer setup past 16 * 65535 batches.
// 4. Quantized MXFP4 large batches covering oversized products, oversized single axes,
//    and partial QK_K-block (< 256 elements) FP16/FP32 dequantization boundaries.
// 5. Multi-matrix quantized compute-buffer src0 padding clear (must not clobber matrix 1+).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static void test_mxfp4_partial_block_boundary(ggml_backend_t backend, ggml_prec prec) {
    // 4 rows * 32 cols = 128 elements (< QK_K = 256): partial dequantization block must stay in bounds.
    constexpr int64_t k = 32;
    constexpr int64_t m = 4;
    constexpr int64_t n = 9;
    constexpr int64_t ne12 = 70000;

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    check(ctx != nullptr, "mxfp4 partial block ctx init");

    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_MXFP4, k, m, 1, 1);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, ne12, 1);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_mul_mat_set_prec(out, prec);
    if (!ggml_backend_supports_op(backend, out)) {
        ggml_free(ctx);
        return;
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "mxfp4 partial block tensor allocation");

    std::vector<float> a_f32(k * m, 1.0f);
    std::vector<uint8_t> a_q(ggml_nbytes(a));
    ggml_quantize_chunk(GGML_TYPE_MXFP4, a_f32.data(), a_q.data(), 0, m, k, nullptr);
    std::vector<float> b_host((size_t) k * n * ne12, 1.0f);
    for (int64_t i = 0; i < k * n; ++i) {
        b_host[(size_t) (ne12 - 1) * k * n + i] = 2.0f;
    }
    ggml_backend_tensor_set(a, a_q.data(), 0, a_q.size());
    ggml_backend_tensor_set(b, b_host.data(), 0, ggml_nbytes(b));

    check(backend->iface.graph_reserve == nullptr || backend->iface.graph_reserve(backend, &graph, 1),
          "mxfp4 partial block graph_reserve failed");
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
          "mxfp4 partial block graph_compute failed");

    float first_out[m * n] = {};
    float last_out[m * n] = {};
    ggml_backend_tensor_get(out, first_out, 0, sizeof(first_out));
    ggml_backend_tensor_get(out, last_out, (size_t) (ne12 - 1) * m * n * sizeof(float), sizeof(last_out));
    for (int64_t i = 0; i < m * n; ++i) {
        check_near(first_out[i], 32.0f, 1e-1f, "mxfp4 partial block first slice mismatch");
        check_near(last_out[i], 64.0f, 1e-1f, "mxfp4 partial block last slice mismatch");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("PASS MXFP4 partial-block boundary (ne=%lld, prec=%s)\n",
                (long long) (k * m), prec == GGML_PREC_F32 ? "f32" : "default");
}

static void test_mxfp4_dequant_write_boundary(ggml_backend_t backend, int64_t ne) {
    // Guarded destination test for partial QK_K (< 256) MXFP4 dequantization on both FP16 and FP32.
    // Fails immediately if dequantize_block_mxfp4 writes beyond `ne` into the sentinel tail.
    using dequantize_row_fn = bool (*)(ggml_backend_t, enum ggml_type, const void *, enum ggml_type, void *, int64_t);
    auto dequantize_row = reinterpret_cast<dequantize_row_fn>(
            ggml_backend_reg_get_proc_address(ggml_backend_cuda_reg(), "ggml_backend_cuda_dequantize_row"));
    check(dequantize_row != nullptr, "missing ggml_backend_cuda_dequantize_row proc");

    constexpr int64_t total_elems = 256; // full QK_K tile covered by one threadblock
    check(ne > 0 && ne < total_elems && ne % 32 == 0, "invalid partial-block element count");

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
    check(ctx != nullptr, "mxfp4 guard ctx init");

    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP4, 32, ne / 32);
    ggml_tensor * dst_f16 = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, total_elems);
    ggml_tensor * dst_f32 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, total_elems);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "mxfp4 guard tensor allocation");

    std::vector<float> src_f32((size_t) ne, 1.0f);
    std::vector<uint8_t> src_q(ggml_nbytes(src));
    ggml_quantize_chunk(GGML_TYPE_MXFP4, src_f32.data(), src_q.data(), 0, ne / 32, 32, nullptr);
    ggml_backend_tensor_set(src, src_q.data(), 0, src_q.size());

    const ggml_fp16_t sentinel_f16 = ggml_fp32_to_fp16(-123.5f);
    std::vector<ggml_fp16_t> host_f16((size_t) total_elems, sentinel_f16);
    ggml_backend_tensor_set(dst_f16, host_f16.data(), 0, ggml_nbytes(dst_f16));
    check(dequantize_row(backend, GGML_TYPE_MXFP4, src->data, GGML_TYPE_F16, dst_f16->data, ne),
          "dequantize_row MXFP4->F16 failed");
    ggml_backend_tensor_get(dst_f16, host_f16.data(), 0, ggml_nbytes(dst_f16));
    for (int64_t i = 0; i < ne; ++i) {
        check_near(ggml_fp16_to_fp32(host_f16[(size_t) i]), 1.0f, 1e-2f, "mxfp4->f16 dequant value mismatch");
    }
    for (int64_t i = ne; i < total_elems; ++i) {
        check(host_f16[(size_t) i] == sentinel_f16, "mxfp4->f16 wrote beyond conversion buffer");
    }

    const float sentinel_f32 = -123.5f;
    std::vector<float> host_f32((size_t) total_elems, sentinel_f32);
    ggml_backend_tensor_set(dst_f32, host_f32.data(), 0, ggml_nbytes(dst_f32));
    check(dequantize_row(backend, GGML_TYPE_MXFP4, src->data, GGML_TYPE_F32, dst_f32->data, ne),
          "dequantize_row MXFP4->F32 failed");
    ggml_backend_tensor_get(dst_f32, host_f32.data(), 0, ggml_nbytes(dst_f32));
    for (int64_t i = 0; i < ne; ++i) {
        check_near(host_f32[(size_t) i], 1.0f, 1e-2f, "mxfp4->f32 dequant value mismatch");
    }
    for (int64_t i = ne; i < total_elems; ++i) {
        check(std::memcmp(&host_f32[(size_t) i], &sentinel_f32, sizeof(float)) == 0,
              "mxfp4->f32 wrote beyond conversion buffer");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("PASS MXFP4 guarded write boundary (ne=%lld, f16 & f32)\n", (long long) ne);
}

static void test_compute_buffer_multi_matrix_q8_0(ggml_backend_t backend, int64_t n) {
    // Contiguous compute-buffer quantized src0 with ne02 > 1 and ne00 % MATRIX_ROW_PADDING != 0:
    // padding clear must occur after all ne02*ne03 matrices rather than zeroing matrix 1+.
    constexpr int64_t k = 32;
    constexpr int64_t m = 16;
    constexpr int64_t ne02 = 2;
    constexpr int64_t ne12 = 70000;

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    check(ctx != nullptr, "multi-matrix q8_0 ctx init");

    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, k, m, ne02, 1);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, ne12, 1);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "multi-matrix q8_0 tensor allocation");
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

    std::vector<float> a_f32((size_t) k * m * ne02, 1.0f);
    for (int64_t i = k * m; i < k * m * ne02; ++i) {
        a_f32[(size_t) i] = 2.0f;
    }
    std::vector<uint8_t> a_q(ggml_nbytes(a));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, a_f32.data(), a_q.data(), 0, m * ne02, k, nullptr);
    std::vector<float> b_host((size_t) k * n * ne12, 1.0f);
    ggml_backend_tensor_set(a, a_q.data(), 0, a_q.size());
    ggml_backend_tensor_set(b, b_host.data(), 0, ggml_nbytes(b));

    check(backend->iface.graph_reserve == nullptr || backend->iface.graph_reserve(backend, &graph, 1),
          "multi-matrix q8_0 graph_reserve failed");
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
          "multi-matrix q8_0 graph_compute failed");

    std::vector<float> slice_out((size_t) m * n, 0.0f);
    // Batch 0 uses matrix 0 (expected 32.0); batches 35000 and 69999 use matrix 1 (expected 64.0).
    for (const auto [batch_idx, expected] : std::vector<std::pair<int64_t, float>>{
             {0, 32.0f}, {ne12 / 2, 64.0f}, {ne12 - 1, 64.0f}}) {
        ggml_backend_tensor_get(out, slice_out.data(),
                                (size_t) batch_idx * m * n * sizeof(float), slice_out.size() * sizeof(float));
        for (float v : slice_out) {
            check_near(v, expected, 1e-1f, "multi-matrix compute-buffer q8_0 output mismatch");
        }
    }

    // Verify input weights in the compute buffer were not overwritten by padding clear.
    std::vector<uint8_t> a_after(a_q.size(), 0);
    ggml_backend_tensor_get(a, a_after.data(), 0, a_after.size());
    check(std::memcmp(a_q.data(), a_after.data(), a_q.size()) == 0,
          "multi-matrix compute-buffer q8_0 corrupted src0 weights");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("PASS compute-buffer multi-matrix Q8_0 (n=%lld, ne12=%lld)\n", (long long) n, (long long) ne12);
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
    test_mxfp4_partial_block_boundary(backend, GGML_PREC_DEFAULT);
    test_mxfp4_partial_block_boundary(backend, GGML_PREC_F32);
    test_mxfp4_dequant_write_boundary(backend, 128);
    test_mxfp4_dequant_write_boundary(backend, 32);
    test_compute_buffer_multi_matrix_q8_0(backend, 1);
    test_compute_buffer_multi_matrix_q8_0(backend, 9);

    ggml_backend_free(backend);
    return 0;
}
