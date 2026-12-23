// The Vulkan backend reorders a graph before it computes it (ggml_vk_graph_optimize). Nodes that share storage through
// views have to stay in order there, although neither is the other's source: rows written into a cache and read back
// have to be read after the write, as qwen4exp and glm5-next do with the pooled keys of their sparse attention
// (scatter_pooled, then gather_pooled), and rows read before others overwrite them have to be read before that write.
// The same holds for an op that writes a source view in place (ggml_gated_delta_net_planes).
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

// Same check for ggml_gated_delta_net_planes, which writes its src[6] view in place while its output is not a view.
static std::vector<float> compute_gdn_planes(
        ggml_backend_t backend, ggml_backend_t cpu, bool write_first, bool * supported) {
    *supported = true;
    static constexpr int64_t GDN_S      = 32;
    static constexpr int64_t GDN_H      = 2;
    static constexpr int64_t GDN_D      = GDN_S * GDN_S * GDN_H;
    static constexpr int64_t GDN_TOK    = 2;
    static constexpr int64_t GDN_PLANES = 2;

    ggml_context * ctx_data = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    ggml_tensor * cache = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, GDN_D, GDN_PLANES + 1);
    ggml_tensor * q     = ggml_new_tensor_4d(ctx_data, GGML_TYPE_F32, GDN_S, GDN_H, GDN_TOK, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx_data, GGML_TYPE_F32, GDN_S, GDN_H, GDN_TOK, 1);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx_data, GGML_TYPE_F32, GDN_S, GDN_H, GDN_TOK, 1);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx_data, GGML_TYPE_F32, 1, GDN_H, GDN_TOK, 1);
    ggml_tensor * beta  = ggml_new_tensor_4d(ctx_data, GGML_TYPE_F32, 1, GDN_H, GDN_TOK, 1);
    ggml_tensor * state = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, GDN_D, 1);
    ggml_tensor * w_s   = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, GDN_S, GDN_S);
    ggml_tensor * w_d   = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, 4, GDN_D);
    ggml_tensor * x_a   = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, 4, 4);
    ggml_tensor * x_b   = ggml_new_tensor_2d(ctx_data, GGML_TYPE_F32, 4, 4);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_data, backend);
    if (!buffer) {
        ggml_free(ctx_data);
        return {};
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    auto fill = [](ggml_tensor * t, float base, float step) {
        std::vector<float> values(ggml_nelements(t));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = base + step * float(i % 19);
        }
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    };
    fill(cache, HELD, 0.0f);
    fill(q, 0.05f, 0.01f);
    fill(k, 0.04f, 0.01f);
    fill(v, 0.03f, 0.01f);
    fill(g, -0.1f, -0.01f);
    fill(beta, 0.2f, 0.02f);
    fill(state, 0.1f, 0.005f);
    {
        std::vector<float> values(GDN_S * GDN_S, 0.0f);
        for (int64_t i = 0; i < GDN_S; ++i) {
            values[i * GDN_S + i] = 1.0f;
        }
        ggml_backend_tensor_set(w_s, values.data(), 0, ggml_nbytes(w_s));
    }
    fill(w_d, 0.01f, 0.002f);
    fill(x_a, 0.1f, 0.01f);
    fill(x_b, 0.2f, 0.01f);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * planes    = ggml_view_3d(ctx, cache, GDN_D, GDN_PLANES, 1,
            cache->nb[1], cache->nb[1] * GDN_PLANES, cache->nb[1]);
    ggml_tensor * read_view = ggml_view_2d(ctx, cache, GDN_D, GDN_PLANES, cache->nb[1], cache->nb[1]);
    ggml_tensor * gdn;
    ggml_tensor * result;
    if (write_first) {
        ggml_tensor * q_cur = ggml_mul_mat(ctx, w_s, ggml_mul_mat(ctx, w_s, q));
        gdn = ggml_gated_delta_net_planes(ctx, q_cur, k, v, g, beta, state, planes);
        ggml_build_forward_expand(gf, gdn);
        result = ggml_cont(ctx, read_view);
        ggml_build_forward_expand(gf, result);
    } else {
        ggml_tensor * cur = ggml_mul_mat(ctx, w_d, ggml_mul_mat(ctx, x_a, x_b));
        result = ggml_mul_mat(ctx, read_view, cur);
        ggml_build_forward_expand(gf, result);
        gdn = ggml_gated_delta_net_planes(ctx, q, k, v, g, beta, state, planes);
        ggml_build_forward_expand(gf, gdn);
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    *supported = dev && ggml_backend_dev_supports_op(dev, gdn);
    std::vector<float> out;
    if (*supported) {
        ggml_backend_t backends[] = { backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, backend == cpu ? 1 : 2,
                GGML_DEFAULT_GRAPH_SIZE, false, true);
        if (ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) {
            out.resize(ggml_nelements(result));
            ggml_backend_tensor_get(result, out.data(), 0, ggml_nbytes(result));
        }
        ggml_backend_sched_free(sched);
    }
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
    auto check = [&](const char * label, const std::vector<float> & got, const std::vector<float> & ref) {
        size_t wrong = got.size() == ref.size() ? 0 : ref.size();
        for (size_t i = 0; i < ref.size() && got.size() == ref.size(); ++i) {
            wrong += !(std::fabs(got[i] - ref[i]) <= 0.01f * std::max(1.0f, std::fabs(ref[i])));
        }
        const bool ok = !wrong && !ref.empty();
        std::printf("%s: %s, %s: %zu of %zu values differ from the CPU's\n", ok ? "PASS" : "FAIL",
                ggml_backend_dev_name(dev), label, wrong, ref.size());
        return ok;
    };
    bool failed = false;
    for (bool write_first : { true, false }) {
        const std::vector<float> got = compute(gpu, cpu, write_first);
        const std::vector<float> ref = compute(cpu, cpu, write_first);
        if (!check(write_first ? "rows written, then read" : "rows read, then overwritten", got, ref)) {
            failed = true;
        }
    }
    for (bool write_first : { true, false }) {
        bool gpu_ok = false;
        bool cpu_ok = false;
        const std::vector<float> got = compute_gdn_planes(gpu, cpu, write_first, &gpu_ok);
        if (!gpu_ok) {
            std::printf("SKIP: %s, planes %s: op not supported\n", ggml_backend_dev_name(dev),
                    write_first ? "written, then read" : "read, then overwritten");
            continue;
        }
        const std::vector<float> ref = compute_gdn_planes(cpu, cpu, write_first, &cpu_ok);
        const bool ok = check(write_first ? "planes written, then read" : "planes read, then overwritten", got, ref);
        if (!cpu_ok || !ok) {
            failed = true;
        }
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failed ? 1 : 0;
}
