// The Vulkan backend reorders a graph before it computes it (ggml_vk_graph_optimize). Nodes that share storage through
// views have to stay in order there, although neither is the other's source: rows written into a cache and read back
// have to be read after the write, as qwen4exp and glm5-next do with the pooled keys of their sparse attention
// (scatter_pooled, then gather_pooled), and rows read before others overwrite them have to be read before that write.
// Computes one graph of each kind on the GPU and on the CPU and compares. Needs an owned Vulkan GPU; skips (77)
// elsewhere. Not in ctest. An argument names another device to compare with the CPU, MTL0 for example.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int64_t N_EMBD  = 64;
static constexpr int64_t N_ROWS  = 128;
static constexpr int64_t N_CELLS = 512;
static constexpr float   HELD    = 7.0f; // every value of the cache before the graph runs

// The graph's result on BACKEND, empty when it could not be computed. The values that the first of the two accesses
// waits for take several steps, so an optimizer that misses the dependency has the second one ready first.
static std::vector<float> compute(ggml_backend_t backend, ggml_backend_t cpu, bool write_first) {
    ggml_context * ctx_data = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    ggml_tensor * cache = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, 2 * N_EMBD, N_CELLS);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, N_EMBD, N_EMBD);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, N_EMBD, N_ROWS);
    ggml_tensor * cells = ggml_new_tensor_1d(ctx_data, GGML_TYPE_I32, N_ROWS);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_data, backend);
    if (!buffer) {
        ggml_free(ctx_data);
        return {};
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> values(ggml_nelements(cache), HELD);
    ggml_backend_tensor_set(cache, values.data(), 0, ggml_nbytes(cache));
    values.assign(ggml_nelements(w), 0.0f);
    for (int64_t i = 0; i < N_EMBD; ++i) {
        values[i * N_EMBD + i] = 1.0f;
        values[i * N_EMBD + (i + 1) % N_EMBD] = 0.5f;
    }
    ggml_backend_tensor_set(w, values.data(), 0, ggml_nbytes(w));
    values.resize(ggml_nelements(x));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(i % 97) / 97.0f + 0.01f;
    }
    ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    std::vector<int32_t> rows(N_ROWS);
    for (int64_t i = 0; i < N_ROWS; ++i) {
        rows[i] = int32_t(N_CELLS - N_ROWS + i);
    }
    ggml_backend_tensor_set(cells, rows.data(), 0, ggml_nbytes(cells));

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * view = ggml_view_2d(ctx, cache, N_EMBD, N_CELLS, cache->nb[1], ggml_row_size(cache->type, N_EMBD));
    ggml_tensor * cur = ggml_mul_mat(ctx, w, ggml_mul_mat(ctx, w, x));
    ggml_tensor * result;
    if (write_first) {
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, view, ggml_mul_mat(ctx, w, cur), cells));
        result = ggml_get_rows(ctx, view, cells);
        ggml_build_forward_expand(gf, result);
    } else {
        result = ggml_mul_mat(ctx, view, cur);
        ggml_build_forward_expand(gf, result);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, view, x, cells));
    }

    ggml_backend_t backends[] = { backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, backend == cpu ? 1 : 2,
            GGML_DEFAULT_GRAPH_SIZE, false, true);
    std::vector<float> out;
    if (ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) {
        out.resize(ggml_nelements(result));
        ggml_backend_tensor_get(result, out.data(), 0, ggml_nbytes(result));
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx_data);
    return out;
}

int main(int argc, char ** argv) {
    const char * wanted = argc > 1 ? argv[1] : "Vulkan";
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !dev; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!strncmp(ggml_backend_dev_name(d), wanted, strlen(wanted))) {
            dev = d;
        }
    }
    if (!dev) {
        std::printf("SKIP: no %s device\n", wanted);
        return 77;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!gpu || !cpu) {
        std::printf("FAIL: cannot initialize %s\n", ggml_backend_dev_name(dev));
        return 1;
    }
    bool failed = false;
    for (bool write_first : { true, false }) {
        const std::vector<float> got = compute(gpu, cpu, write_first);
        const std::vector<float> ref = compute(cpu, cpu, write_first);
        size_t wrong = got.size() == ref.size() ? 0 : ref.size();
        for (size_t i = 0; i < ref.size() && got.size() == ref.size(); ++i) {
            wrong += !(std::fabs(got[i] - ref[i]) <= 0.01f * std::max(1.0f, std::fabs(ref[i])));
        }
        const bool ok = !wrong && !ref.empty();
        failed = failed || !ok;
        std::printf("%s: %s, rows %s: %zu of %zu values differ from the CPU's\n", ok ? "PASS" : "FAIL",
                ggml_backend_dev_name(dev), write_first ? "written, then read" : "read, then overwritten",
                wrong, ref.size());
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failed ? 1 : 0;
}
