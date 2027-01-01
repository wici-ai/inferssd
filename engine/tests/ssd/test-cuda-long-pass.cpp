// What a prompt pass of more than 65535 tokens asks of a CUDA device and a shorter one does not: norms over rows that are
// heads, with the tokens in the dimension after them (the norms of Q and K), and relu^2 over more than 2^31 elements (a
// feed-forward layer 32768 wide). It takes up to 10.7 GB of device memory: run it by hand on an owned device (see its
// target in CMakeLists.txt).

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

using leaf_fn  = std::function<ggml_tensor * (int64_t heads, int64_t tokens)>; // weights or a bias, WIDTH wide
using build_fn = std::function<ggml_tensor * (ggml_context *, ggml_tensor * x, const leaf_fn & leaf)>;

// the graph over x [width, heads, tokens], a view into rows twice as wide as its heads when `strided`
static std::vector<float> run(ggml_backend_t backend, int64_t heads, int64_t tokens, bool strided, const build_fn & build) {
    ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
    ggml_context * ctx = ggml_init(params);
    std::vector<ggml_tensor *> leaves;
    const leaf_fn leaf = [&](int64_t ne1, int64_t ne2) {
        leaves.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, WIDTH, ne1, ne2));
        return leaves.back();
    };
    ggml_tensor * data = leaf(strided ? 2*heads : heads, tokens);
    ggml_tensor * x    = strided ? ggml_view_3d(ctx, data, WIDTH, heads, tokens, data->nb[1], data->nb[2], 0) : data;
    ggml_tensor * y    = build(ctx, x, leaf);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buffer != nullptr, "allocate the norms");
    for (ggml_tensor * t : leaves) {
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

static bool same(float want, float got) {
    return std::fabs(want - got) <= 1e-4f*(1.0f + std::fabs(want));
}

static void check_norms(ggml_backend_t gpu, ggml_backend_t cpu) {
    const auto rms = [](ggml_context * c, ggml_tensor * x) { return ggml_rms_norm(c, x, 1e-6f); };
    const struct { const char * name; int64_t heads, tokens; build_fn build; } cases[] = {
        { "norm", HEADS, TOKENS, [&](ggml_context * c, ggml_tensor * x, const leaf_fn &) { return ggml_norm(c, x, 1e-6f); } },
        { "l2 norm", HEADS, TOKENS, [&](ggml_context * c, ggml_tensor * x, const leaf_fn &) { return ggml_l2_norm(c, x, 1e-6f); } },
        { "rms norm", HEADS, TOKENS, [&](ggml_context * c, ggml_tensor * x, const leaf_fn &) { return rms(c, x); } },
        { "rms norm, scale", HEADS, TOKENS, [&](ggml_context * c, ggml_tensor * x, const leaf_fn &) { return ggml_scale(c, rms(c, x), 0.5f); } },
        { "rms norm, a weight row", HEADS, TOKENS,
            [&](ggml_context * c, ggml_tensor * x, const leaf_fn & leaf) { return ggml_mul(c, rms(c, x), leaf(1, 1)); } },
        { "rms norm, weights for every token", HEADS, TOKENS,
            [&](ggml_context * c, ggml_tensor * x, const leaf_fn & leaf) { return ggml_mul(c, rms(c, x), leaf(HEADS, TOKENS)); } },
        { "rms norm, a weight row and a bias", HEADS, TOKENS,
            [&](ggml_context * c, ggml_tensor * x, const leaf_fn & leaf) { return ggml_add(c, ggml_mul(c, rms(c, x), leaf(1, 1)), leaf(HEADS, TOKENS)); } },
        { "rms norm, weights that repeat every 7 tokens", HEADS, TOKENS,
            [&](ggml_context * c, ggml_tensor * x, const leaf_fn & leaf) { return ggml_mul(c, rms(c, x), leaf(1, 7)); } },
        { "rms norm, weights that repeat after more than a grid", 1, 131072,
            [&](ggml_context * c, ggml_tensor * x, const leaf_fn & leaf) { return ggml_mul(c, rms(c, x), leaf(1, 65536)); } },
        { "rms norm, weights every 2 tokens and a bias every 3", 1, 65538,
            [&](ggml_context * c, ggml_tensor * x, const leaf_fn & leaf) { return ggml_add(c, ggml_mul(c, rms(c, x), leaf(1, 2)), leaf(1, 3)); } },
    };
    for (const auto & item : cases) {
        for (const bool strided : { false, true }) {
            const auto want = run(cpu, item.heads, item.tokens, strided, item.build), got = run(gpu, item.heads, item.tokens, strided, item.build);
            require(want.size() == got.size(), item.name);
            for (size_t i = 0; i < want.size(); ++i) {
                require(same(want[i], got[i]), item.name);
            }
        }
        std::printf("%s: ok\n", item.name);
    }
}

// rows before and after 2^31 elements of an input that is 0 but for those, in place
static void check_wide_norms(ggml_backend_t gpu) {
    constexpr int64_t width = 8192, heads = 5, tokens = 65536;
    const int64_t rows[] = { 0, 52428*heads + 4, tokens*heads - 1 }; // the second starts at 2^31
    const struct { const char * name; ggml_tensor * (*op)(ggml_context *, ggml_tensor *, float); } cases[] = {
        { "norm", ggml_norm_inplace }, { "rms norm", ggml_rms_norm_inplace }, { "l2 norm", ggml_l2_norm_inplace },
    };
    std::vector<float> in(width), out(width);
    for (int64_t i = 0; i < width; ++i) {
        in[i] = (float) (i % 13) - 4.0f;
    }
    double sum = 0.0, squares = 0.0;
    for (const float v : in) {
        sum += v;
        squares += (double) v*v;
    }
    const double mean = sum/width;
    for (const auto & item : cases) {
        ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, heads, tokens);
        ggml_tensor * y = item.op(ctx, x, 1e-6f);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        require(buffer != nullptr, "allocate 10.7 GB on the device");
        ggml_backend_tensor_memset(x, 0, 0, ggml_nbytes(x));
        for (const int64_t row : rows) {
            ggml_backend_tensor_set(x, in.data(), row*x->nb[1], x->nb[1]);
        }
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "compute the wide norms");
        const bool   centered = y->op == GGML_OP_NORM;
        const double divisor  = y->op == GGML_OP_L2_NORM ? std::sqrt(squares) : std::sqrt(squares/width - (centered ? mean*mean : 0.0));
        for (const int64_t row : rows) {
            ggml_backend_tensor_get(y, out.data(), row*y->nb[1], y->nb[1]);
            for (int64_t i = 0; i < width; ++i) {
                require(same((float) ((in[i] - (centered ? mean : 0.0))/divisor), out[i]), item.name);
            }
        }
        std::printf("%s over 2^31 elements: ok\n", item.name);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
}

// One float per sample keeps the allocation below that of check_wide_norms while the last grid stride crosses INT_MAX.
static void check_sample_stride(ggml_backend_t gpu) {
    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, INT32_MAX);
    ggml_tensor * y = ggml_l2_norm_inplace(ctx, x, 1e-6f);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    require(buffer != nullptr, "allocate the sample stride test");
    const float value = -2.0f;
    const size_t last = ggml_nbytes(x) - sizeof(value);
    ggml_backend_tensor_memset(x, 0, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(x, &value, last, sizeof(value));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "compute l2 norm over INT32_MAX samples");
    float out;
    ggml_backend_tensor_get(y, &out, last, sizeof(out));
    require(same(-1.0f, out), "last sample of l2 norm");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::puts("l2 norm over INT32_MAX samples: ok");
}

// relu^2 at the first and the last elements of an input that is 0 but for those
static void check_relu_sqr(ggml_backend_t gpu, bool fused) {
    constexpr int64_t width = 32768, rows = 65537; // 32768 elements over 2^31
    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, rows);
    // a relu in place is a view, which the backend does not fuse with the square
    ggml_tensor * y = fused ? ggml_sqr_inplace(ctx, ggml_relu(ctx, x)) : ggml_relu_inplace(ctx, x);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    require(buffer != nullptr, "allocate up to 8.6 GB on the device");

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
    check_wide_norms(gpu);
    check_sample_stride(gpu);
    check_relu_sqr(gpu, false);
    check_relu_sqr(gpu, true);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    std::puts("test-cuda-long-pass PASSED");
    return 0;
}
