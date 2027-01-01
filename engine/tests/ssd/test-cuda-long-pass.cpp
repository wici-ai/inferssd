// What a prompt pass of more than 65535 tokens asks of a CUDA device and a shorter one does not: norms over rows that are
// heads, with the tokens in the dimension after them (the norms of Q and K), and relu^2 over more than 2^31 elements (a
// feed-forward layer 32768 wide). The second takes 4.3 GB of device memory: run the test by hand on an owned device (see
// its target in CMakeLists.txt).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "test-cuda-long-pass FAILED: %s\n", what);
        std::exit(1);
    }
}

constexpr int64_t WIDTH = 16, HEADS = 3, TOKENS = 131075; // three grids of tokens, and a multiple of 7

using build_fn = std::function<ggml_tensor * (ggml_context *, ggml_tensor * x, ggml_tensor * row, ggml_tensor * full, ggml_tensor * seven)>;

// the graph over x [width, heads, tokens], a view into rows twice as wide as its heads when `strided`
static std::vector<float> run(ggml_backend_t backend, bool strided, const build_fn & build) {
    ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
    ggml_context * ctx = ggml_init(params);
    const int64_t stored = strided ? 2*HEADS : HEADS;
    ggml_tensor * data = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, WIDTH, stored, TOKENS);
    ggml_tensor * x    = strided ? ggml_view_3d(ctx, data, WIDTH, HEADS, TOKENS, data->nb[1], data->nb[2], 0) : data;
    ggml_tensor * row  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, WIDTH);
    ggml_tensor * full = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, WIDTH, HEADS, TOKENS);
    ggml_tensor * seven = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, WIDTH, 1, 7);
    ggml_tensor * y    = build(ctx, x, row, full, seven);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "allocate the norms");
    for (ggml_tensor * t : { data, row, full, seven }) {
        std::vector<float> values(ggml_nelements(t));
        uint32_t state = 12345u + (uint32_t) values.size();
        for (float & v : values) {
            state = state*1664525u + 1013904223u;
            v = (float) (state >> 8)/float(1 << 24) - 0.25f;
        }
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "compute the norms");
    std::vector<float> out(ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return out;
}

static void check_norms(ggml_backend_t gpu, ggml_backend_t cpu) {
    const struct { const char * name; build_fn build; } cases[] = {
        { "norm",            [](ggml_context * c, ggml_tensor * x, ggml_tensor *, ggml_tensor *, ggml_tensor *) { return ggml_norm(c, x, 1e-6f); } },
        { "l2 norm",         [](ggml_context * c, ggml_tensor * x, ggml_tensor *, ggml_tensor *, ggml_tensor *) { return ggml_l2_norm(c, x, 1e-6f); } },
        { "rms norm",        [](ggml_context * c, ggml_tensor * x, ggml_tensor *, ggml_tensor *, ggml_tensor *) { return ggml_rms_norm(c, x, 1e-6f); } },
        { "rms norm, scale", [](ggml_context * c, ggml_tensor * x, ggml_tensor *, ggml_tensor *, ggml_tensor *) { return ggml_scale(c, ggml_rms_norm(c, x, 1e-6f), 0.5f); } },
        { "rms norm, a weight row", [](ggml_context * c, ggml_tensor * x, ggml_tensor * row, ggml_tensor *, ggml_tensor *) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), row); } },
        { "rms norm, weights for every token", [](ggml_context * c, ggml_tensor * x, ggml_tensor *, ggml_tensor * full, ggml_tensor *) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), full); } },
        { "rms norm, a weight row and a bias", [](ggml_context * c, ggml_tensor * x, ggml_tensor * row, ggml_tensor * full, ggml_tensor *) { return ggml_add(c, ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), row), full); } },
        { "rms norm, weights that repeat every 7 tokens", [](ggml_context * c, ggml_tensor * x, ggml_tensor *, ggml_tensor *, ggml_tensor * seven) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), seven); } },
    };
    for (const auto & item : cases) {
        for (const bool strided : { false, true }) {
            const auto want = run(cpu, strided, item.build), got = run(gpu, strided, item.build);
            require(want.size() == got.size(), item.name);
            for (size_t i = 0; i < want.size(); ++i) {
                require(std::fabs(want[i] - got[i]) <= 1e-4f*(1.0f + std::fabs(want[i])), item.name);
            }
        }
        std::printf("%s: ok\n", item.name);
    }
}

// relu^2 at the first and the last elements of an input that is 0 but for those
static void check_relu_sqr(ggml_backend_t gpu, bool fused) {
    constexpr int64_t width = 32768, rows = 65537; // 32768 elements over 2^31
    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, rows);
    ggml_tensor * y = ggml_relu_inplace(ctx, x);
    if (fused) {
        y = ggml_sqr_inplace(ctx, y);
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    require(buffer != nullptr, "allocate 4.3 GB on the device");

    const std::vector<float> in = { 3.0f, -3.0f, 0.5f, 7.0f };
    std::vector<ggml_fp16_t> half(in.size());
    ggml_fp32_to_fp16_row(in.data(), half.data(), (int64_t) in.size());
    const size_t bytes = half.size()*sizeof(ggml_fp16_t), last = ggml_nbytes(x) - bytes;
    ggml_backend_tensor_memset(x, 0, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(x, half.data(), 0, bytes);
    ggml_backend_tensor_set(x, half.data(), last, bytes);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "compute relu^2");
    for (const size_t offset : { size_t(0), last }) {
        std::vector<float> out(in.size());
        ggml_backend_tensor_get(y, half.data(), offset, bytes);
        ggml_fp16_to_fp32_row(half.data(), out.data(), (int64_t) out.size());
        for (size_t i = 0; i < in.size(); ++i) {
            const float relu = in[i] > 0.0f ? in[i] : 0.0f;
            require(out[i] == (fused ? relu*relu : relu), offset ? "the last elements of relu^2" : "the first elements of relu^2");
        }
    }
    std::printf("%s over 2^31 elements: ok\n", fused ? "relu^2" : "relu");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !gpu; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (std::strncmp(ggml_backend_dev_name(dev), "CUDA", 4) == 0) {
            gpu = ggml_backend_dev_init(dev, nullptr);
        }
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(gpu && cpu, "open a CUDA device and the CPU");
    check_norms(gpu, cpu);
    check_relu_sqr(gpu, false);
    check_relu_sqr(gpu, true);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    std::puts("test-cuda-long-pass PASSED");
    return 0;
}
