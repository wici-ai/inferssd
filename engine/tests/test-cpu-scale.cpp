#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <initializer_list>

int main() {
    constexpr int pitch = 37, width = 33, rows = 7, offset = 2;
    auto * ctx = ggml_init({1024 * 1024, nullptr, false});
    if (!ctx) {
        return 1;
    }
    auto * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, pitch, rows);
    for (int i = 0; i < pitch * rows; ++i) {
        static_cast<float *>(base->data)[i] = float(i);
    }
    auto * view = ggml_view_2d(ctx, base, width, rows, base->nb[1], offset * base->nb[0]);
    for (float bias : {0.0f, 0.5f}) {
        auto * out = ggml_scale_bias(ctx, view, 0.25f, bias);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        if (ggml_graph_compute_with_ctx(ctx, graph, 3) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            return 1;
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < width; ++c) {
                const float expected = 0.25f * float(r * pitch + offset + c) + bias;
                const float actual = static_cast<const float *>(out->data)[r * width + c];
                if (actual != expected) {
                    std::fprintf(stderr, "SCALE bias=%g row=%d col=%d expected=%g actual=%g\n", bias, r, c, expected, actual);
                    ggml_free(ctx);
                    return 1;
                }
            }
        }
    }
    ggml_free(ctx);
    return 0;
}
