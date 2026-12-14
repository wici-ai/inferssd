// A four-column verification step takes the FP32 GEMM path for a single-row gate.
// Its scratch space must not become an allocation owned by each captured graph.
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

int main() {
    cudaDeviceProp props = {};
    if (cudaGetDeviceProperties(&props, 0) != cudaSuccess || props.major < 8 || std::getenv("GGML_CUDA_DISABLE_GRAPHS")) {
        return 77;
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    check(backend != nullptr, "CUDA backend initialization failed");
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto captures = reinterpret_cast<ggml_backend_graph_captures_t>(
            ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_GRAPH_CAPTURES_PROC_NAME));
    check(captures != nullptr, "missing capture counter");

    constexpr int k = 2048, n = 4;
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * result = ggml_mul_mat(ctx, gate, input);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, result);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "tensor allocation failed");
    std::vector<float> data(k * n, 1.0f);
    ggml_backend_tensor_set(gate, data.data(), 0, ggml_nbytes(gate));

    // Warm up, capture, then replay with different inputs at the same addresses.
    for (int pass = 1; pass <= 3; ++pass) {
        data[0] = float(pass);
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "GEMM failed");
        float values[n];
        ggml_backend_tensor_get(result, values, 0, sizeof(values));
        for (int j = 0; j < n; ++j) {
            check(values[j] == k + (j == 0 ? pass - 1 : 0), "incorrect GEMM output");
        }
    }
    check(captures(backend) > 0, "GEMM was never captured");
    unsigned long long peak = 0;
    check(cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrUsedMemHigh, &peak) == cudaSuccess,
          "cannot query graph memory");
    std::printf("GEMM graph allocation peak: %llu bytes\n", peak);
    check(peak == 0, "GEMM captured a device allocation outside the backend pool");

    ggml_backend_free(backend);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
