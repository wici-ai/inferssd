// Regression test for large GGML_OP_MUL_MAT_ID batches whose token count exceeds the per-block shared memory
// budget in ggml-cuda/mmid.cu (mm_ids_helper). Exercises both the shared-memory fast path and the two-pass
// global-memory fallback across the exact smpbo/4 boundary and large batches (> smpbo/4 on all GPUs), covering
// specialized and generic n_expert_used, broadcast vs per-slot src1, empty experts, strided ids, and both
// quantized (mmq) and F16 (mmf / fallback) weight types.
//
// Model-free GPU test; kept out of CTest and run explicitly on an owned CUDA or HIP GPU.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#if !defined(GGML_MMID_TEST_NO_RUNTIME_QUERY)
#    if defined(GGML_USE_HIP)
#        include <hip/hip_runtime_api.h>
#    else
#        include <cuda_runtime.h>
#    endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

size_t query_smpbo(int device) {
#if defined(GGML_MMID_TEST_NO_RUNTIME_QUERY)
    (void) device;
    return 0;
#elif defined(GGML_USE_HIP)
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
        return 0;
    }
    return prop.sharedMemPerBlock;
#else
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        return 0;
    }
    return prop.sharedMemPerBlockOptin;
#endif
}

struct case_spec {
    const char * name;
    ggml_type    type_a;
    int64_t      k;
    int64_t      m;
    int64_t      n_experts;
    int64_t      n_expert_used;
    int64_t      ne11;          // 1 (broadcast) or n_expert_used
    int64_t      n_tokens;
    int64_t      ids_stride;    // >= n_expert_used; > n_expert_used tests strided ids view
    uint64_t     empty_mask;    // bitmask of experts that must receive 0 tokens
    uint32_t     seed;
};

struct case_data {
    std::vector<uint8_t> weights;
    std::vector<float>   src1;
    std::vector<int32_t> ids;   // layout: [n_tokens][ids_stride]
};

case_data make_case_data(const case_spec & spec) {
    require(spec.ids_stride >= spec.n_expert_used, "ids_stride < n_expert_used");
    require(spec.n_experts > 0 && spec.n_experts <= 63, "n_experts out of mask range");

    std::vector<int32_t> active_experts;
    for (int32_t e = 0; e < spec.n_experts; ++e) {
        if ((spec.empty_mask & (uint64_t(1) << e)) == 0) {
            active_experts.push_back(e);
        }
    }
    require(int64_t(active_experts.size()) >= spec.n_expert_used, "too few active experts");

    std::mt19937 rng(spec.seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    case_data data;

    // Generate expert weights [k, m, n_experts] and quantize/convert on host so CPU and GPU see identical bytes.
    const size_t weight_elems = size_t(spec.k) * size_t(spec.m) * size_t(spec.n_experts);
    std::vector<float> weights_f32(weight_elems);
    for (float & v : weights_f32) {
        v = dist(rng);
    }

    const size_t row_bytes = ggml_row_size(spec.type_a, spec.k);
    data.weights.resize(row_bytes * size_t(spec.m) * size_t(spec.n_experts));
    if (spec.type_a == GGML_TYPE_F32) {
        std::memcpy(data.weights.data(), weights_f32.data(), data.weights.size());
    } else {
        ggml_quantize_chunk(spec.type_a, weights_f32.data(), data.weights.data(),
                            0, spec.m * spec.n_experts, spec.k, nullptr);
    }

    // Generate activations [k, ne11, n_tokens].
    data.src1.resize(size_t(spec.k) * size_t(spec.ne11) * size_t(spec.n_tokens));
    for (float & v : data.src1) {
        v = dist(rng);
    }

    // Generate distinct expert IDs per token, leaving experts in empty_mask unused.
    // Padding columns beyond n_expert_used (when ids_stride > n_expert_used) are set to 0
    // so any stride bug in Pass 1 or Pass 2 immediately corrupts nex_prev.
    data.ids.assign(size_t(spec.n_tokens) * size_t(spec.ids_stride), 0);
    std::vector<int32_t> perm = active_experts;
    for (int64_t it = 0; it < spec.n_tokens; ++it) {
        for (int64_t iex = 0; iex < spec.n_expert_used; ++iex) {
            std::uniform_int_distribution<size_t> pick(size_t(iex), perm.size() - 1);
            std::swap(perm[size_t(iex)], perm[pick(rng)]);
            data.ids[size_t(it) * size_t(spec.ids_stride) + size_t(iex)] = perm[size_t(iex)];
        }
    }

    // Ensure the last token uses the highest active expert so the tail token and final expert_bounds are exercised.
    const int32_t max_active = *std::max_element(active_experts.begin(), active_experts.end());
    int32_t * last_row = data.ids.data() + size_t(spec.n_tokens - 1) * size_t(spec.ids_stride);
    bool has_max = false;
    for (int64_t iex = 0; iex < spec.n_expert_used; ++iex) {
        if (last_row[iex] == max_active) {
            has_max = true;
            break;
        }
    }
    if (!has_max) {
        last_row[spec.n_expert_used - 1] = max_active;
    }

    return data;
}

std::vector<float> run_mul_mat_id(
        ggml_backend_t backend,
        const case_spec & spec,
        const case_data & data,
        int64_t n_tokens_override,
        bool poison_dst_nan) {
    const int64_t n_tokens = n_tokens_override > 0 ? n_tokens_override : spec.n_tokens;
    require(n_tokens <= spec.n_tokens, "n_tokens_override exceeds case data");

    const size_t ctx_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ggml_init_params params = { ctx_size, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    require(ctx != nullptr, "ggml_init failed");

    ggml_tensor * as = ggml_new_tensor_3d(ctx, spec.type_a, spec.k, spec.m, spec.n_experts);
    ggml_tensor * b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, spec.k, spec.ne11, n_tokens);
    ggml_tensor * ids_backing = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, spec.ids_stride, n_tokens);
    ggml_tensor * ids = spec.ids_stride == spec.n_expert_used
        ? ids_backing
        : ggml_view_2d(ctx, ids_backing, spec.n_expert_used, n_tokens, ids_backing->nb[1], 0);
    ggml_tensor * dst = ggml_mul_mat_id(ctx, as, b, ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");

    ggml_backend_tensor_set(as, data.weights.data(), 0, data.weights.size());
    ggml_backend_tensor_set(b, data.src1.data(), 0,
                            size_t(spec.k) * size_t(spec.ne11) * size_t(n_tokens) * sizeof(float));
    ggml_backend_tensor_set(ids_backing, data.ids.data(), 0,
                            size_t(spec.ids_stride) * size_t(n_tokens) * sizeof(int32_t));

    const size_t dst_elems = size_t(spec.m) * size_t(spec.n_expert_used) * size_t(n_tokens);
    if (poison_dst_nan) {
        std::vector<float> nans(dst_elems, std::numeric_limits<float>::quiet_NaN());
        ggml_backend_tensor_set(dst, nans.data(), 0, dst_elems * sizeof(float));
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    const ggml_status st = ggml_backend_graph_compute(backend, graph);
    require(st == GGML_STATUS_SUCCESS, std::string("ggml_backend_graph_compute failed for ") + spec.name);

    std::vector<float> out(dst_elems);
    ggml_backend_tensor_get(dst, out.data(), 0, dst_elems * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

struct compare_metrics {
    double global_nmse      = 0.0;
    double worst_slice_nmse = 0.0;
    int64_t worst_token     = -1;
    int64_t worst_slot      = -1;
};

compare_metrics compare_outputs(
        const case_spec & spec,
        int64_t n_tokens,
        const std::vector<float> & got,
        const std::vector<float> & ref) {
    require(got.size() == ref.size(), "output size mismatch");

    const double max_global_nmse = 5e-4;
    const double max_slice_nmse  = spec.type_a == GGML_TYPE_F16 ? 1e-3 : 2e-2;

    double total_err2  = 0.0;
    double total_norm2 = 0.0;
    compare_metrics m{};

    for (int64_t it = 0; it < n_tokens; ++it) {
        for (int64_t iex = 0; iex < spec.n_expert_used; ++iex) {
            const size_t base = (size_t(it) * size_t(spec.n_expert_used) + size_t(iex)) * size_t(spec.m);
            double slice_err2  = 0.0;
            double slice_norm2 = 0.0;
            for (int64_t r = 0; r < spec.m; ++r) {
                const float g = got[base + size_t(r)];
                const float e = ref[base + size_t(r)];
                if (!std::isfinite(g) || !std::isfinite(e)) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                        "%s: non-finite output at token=%lld slot=%lld row=%lld (got=%g ref=%g)",
                        spec.name, (long long) it, (long long) iex, (long long) r, double(g), double(e));
                    throw std::runtime_error(buf);
                }
                const double d = double(g) - double(e);
                slice_err2  += d * d;
                slice_norm2 += double(e) * double(e);
            }
            total_err2  += slice_err2;
            total_norm2 += slice_norm2;

            // Normalize per-slice error by max(slice_norm2, 1.0) so every individual token (including
            // tokens past smpbo/4 and the last token) is verified without false positives on tiny vectors.
            const double slice_nmse = slice_err2 / std::max(slice_norm2, 1.0);
            if (slice_nmse > m.worst_slice_nmse) {
                m.worst_slice_nmse = slice_nmse;
                m.worst_token      = it;
                m.worst_slot       = iex;
            }
            if (slice_nmse > max_slice_nmse) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                    "%s: per-slice NMSE %.6e > %.6e at token=%lld/%lld slot=%lld (slice_norm2=%.4f)",
                    spec.name, slice_nmse, max_slice_nmse,
                    (long long) it, (long long) n_tokens, (long long) iex, slice_norm2);
                throw std::runtime_error(buf);
            }
        }
    }

    m.global_nmse = total_norm2 > 0.0 ? total_err2 / total_norm2 : total_err2;
    if (m.global_nmse > max_global_nmse) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s: global NMSE %.6e > %.6e", spec.name, m.global_nmse, max_global_nmse);
        throw std::runtime_error(buf);
    }

    return m;
}

void run_single_case(ggml_backend_t gpu, ggml_backend_t cpu, const case_spec & spec) {
    const case_data data = make_case_data(spec);
    const std::vector<float> got = run_mul_mat_id(gpu, spec, data, spec.n_tokens, /*poison_dst_nan=*/true);
    const std::vector<float> ref = run_mul_mat_id(cpu, spec, data, spec.n_tokens, /*poison_dst_nan=*/false);
    const compare_metrics m = compare_outputs(spec, spec.n_tokens, got, ref);
    std::printf("[PASS] %-36s type=%-4s n_tokens=%-6lld n_used=%lld ne11=%lld stride=%lld "
                "nmse=%.3e worst_slice=%.3e (tok=%lld)\n",
                spec.name, ggml_type_name(spec.type_a), (long long) spec.n_tokens,
                (long long) spec.n_expert_used, (long long) spec.ne11, (long long) spec.ids_stride,
                m.global_nmse, m.worst_slice_nmse, (long long) m.worst_token);
}

// Runs the exact same prefix of smpbo_tokens tokens on the shared-memory path (n_tokens = smpbo_tokens)
// and on the global-memory fallback path (n_tokens = smpbo_tokens + 1), verifying both against CPU and
// asserting bit-for-bit identity on all smpbo_tokens prefix outputs.
void run_boundary_pair(ggml_backend_t gpu, ggml_backend_t cpu, const case_spec & spec_plus_one) {
    const int64_t n_shared = spec_plus_one.n_tokens - 1;
    require(n_shared > 0, "invalid boundary token count");

    const case_data data = make_case_data(spec_plus_one);
    const std::vector<float> got_shared = run_mul_mat_id(gpu, spec_plus_one, data, n_shared, /*poison_dst_nan=*/true);
    const std::vector<float> got_global = run_mul_mat_id(gpu, spec_plus_one, data, spec_plus_one.n_tokens, /*poison_dst_nan=*/true);
    const std::vector<float> ref_global = run_mul_mat_id(cpu, spec_plus_one, data, spec_plus_one.n_tokens, /*poison_dst_nan=*/false);

    const compare_metrics m = compare_outputs(spec_plus_one, spec_plus_one.n_tokens, got_global, ref_global);

    // Every token in [0, n_shared) must be bit-for-bit identical between use_shared=true and use_shared=false.
    for (size_t i = 0; i < got_shared.size(); ++i) {
        if (std::memcmp(&got_shared[i], &got_global[i], sizeof(float)) != 0) {
            const int64_t stride_tok = spec_plus_one.n_expert_used * spec_plus_one.m;
            const int64_t tok  = int64_t(i) / stride_tok;
            const int64_t rem  = int64_t(i) % stride_tok;
            const int64_t slot = rem / spec_plus_one.m;
            const int64_t row  = rem % spec_plus_one.m;
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "%s: boundary bit-for-bit mismatch between use_shared=true (%lld) and use_shared=false (%lld) "
                "at token=%lld slot=%lld row=%lld (shared=%g global=%g)",
                spec_plus_one.name, (long long) n_shared, (long long) spec_plus_one.n_tokens,
                (long long) tok, (long long) slot, (long long) row,
                double(got_shared[i]), double(got_global[i]));
            throw std::runtime_error(buf);
        }
    }

    std::printf("[PASS] %-36s type=%-4s boundary=%lld/%lld n_used=%lld ne11=%lld stride=%lld "
                "bit-exact=yes nmse=%.3e worst_slice=%.3e\n",
                spec_plus_one.name, ggml_type_name(spec_plus_one.type_a),
                (long long) n_shared, (long long) spec_plus_one.n_tokens,
                (long long) spec_plus_one.n_expert_used, (long long) spec_plus_one.ne11,
                (long long) spec_plus_one.ids_stride, m.global_nmse, m.worst_slice_nmse);
}

} // namespace

int main() {
    try {
        const auto t0 = std::chrono::steady_clock::now();

        const int n_devices = ggml_backend_cuda_get_device_count();
        if (n_devices <= 0) {
            std::puts("No CUDA/HIP device available; skipping test-cuda-mmid-large-batch.");
            return 77;
        }

        const size_t smpbo = query_smpbo(0);
        const int64_t smpbo_tokens = smpbo > 0 ? int64_t(smpbo / 4) : 25344;
        const int64_t large_tokens = std::max<int64_t>(60211, smpbo_tokens + 1024);

        std::printf("test-cuda-mmid-large-batch: smpbo=%zu bytes (smpbo/4=%lld tokens), large_tokens=%lld\n",
                    smpbo, (long long) smpbo_tokens, (long long) large_tokens);

        ggml_backend_t gpu = ggml_backend_cuda_init(0);
        require(gpu != nullptr, "ggml_backend_cuda_init(0) failed");

        ggml_backend_t cpu = ggml_backend_cpu_init();
        require(cpu != nullptr, "ggml_backend_cpu_init() failed");
        const int cpu_threads = int(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u));
        ggml_backend_cpu_set_n_threads(cpu, cpu_threads);

        // 1. Small fast-path cases (use_shared = true): Q4_0 (mmq.cu) and F16 (mmf.cu).
        const std::vector<case_spec> small_cases = {
            { "small_q4_0_u2_bcast",      GGML_TYPE_Q4_0,  32, 16, 10, 2, 1, 256,  2, (1u << 0) | (1u << 9), 101 },
            { "small_q4_0_u6_perslot",    GGML_TYPE_Q4_0,  32, 16, 10, 6, 6, 257,  6, (1u << 4),             102 },
            { "small_q4_0_u8_bcast",      GGML_TYPE_Q4_0,  32, 16, 10, 8, 1, 257,  8, (1u << 9),             103 },
            { "small_q4_0_u3_generic",    GGML_TYPE_Q4_0,  32, 16, 10, 3, 3, 257, 10, (1u << 0) | (1u << 5), 104 },
            { "small_f16_mmf_u2_bcast",   GGML_TYPE_F16,  128, 64, 10, 2, 1, 256,  2, (1u << 9),             105 },
            { "small_f16_mmf_u6_perslot", GGML_TYPE_F16,  128, 64, 10, 6, 6, 257,  6, (1u << 0),             106 },
            { "small_f16_mmf_u8_perslot", GGML_TYPE_F16,  128, 64, 10, 8, 8, 256,  8, (1u << 4),             107 },
            { "small_f16_mmf_u3_generic", GGML_TYPE_F16,  128, 64, 10, 3, 1, 257, 10, (1u << 0) | (1u << 9), 108 },
        };
        for (const auto & c : small_cases) {
            run_single_case(gpu, cpu, c);
        }

        // 2. Exact smpbo/4 vs smpbo/4 + 1 boundary pairs across all specialized (2, 4, 6, 8, 16, 32) and
        //    generic (1, 3) template instantiations: verify CPU accuracy and bit-for-bit prefix match
        //    between use_shared = true and use_shared = false.
        const std::vector<case_spec> boundary_cases = {
            { "boundary_q4_0_u1_generic", GGML_TYPE_Q4_0,  32, 16,  6,  1, 1, smpbo_tokens + 1,  1, (uint64_t(1) << 0) | (uint64_t(1) << 5),   200 },
            { "boundary_q4_0_u2_bcast",   GGML_TYPE_Q4_0,  32, 16, 10,  2, 1, smpbo_tokens + 1,  2, (uint64_t(1) << 9),                        201 },
            { "boundary_q4_0_u4_perslot", GGML_TYPE_Q4_0,  32, 16, 10,  4, 4, smpbo_tokens + 1,  4, (uint64_t(1) << 4),                        202 },
            { "boundary_q4_0_u6_perslot", GGML_TYPE_Q4_0,  32, 16, 10,  6, 6, smpbo_tokens + 1,  6, (uint64_t(1) << 0) | (uint64_t(1) << 4),   203 },
            { "boundary_q4_0_u8_bcast",   GGML_TYPE_Q4_0,  32, 16, 10,  8, 1, smpbo_tokens + 1,  8, (uint64_t(1) << 5),                        204 },
            { "boundary_q4_0_u16_bcast",  GGML_TYPE_Q4_0,  32, 16, 20, 16, 1, smpbo_tokens + 1, 16, (uint64_t(1) << 0) | (uint64_t(1) << 19),  205 },
            { "boundary_q4_0_u32_bcast",  GGML_TYPE_Q4_0,  32, 16, 36, 32, 1, smpbo_tokens + 1, 32, (uint64_t(1) << 0) | (uint64_t(1) << 35),  206 },
            { "boundary_q4_0_u3_generic", GGML_TYPE_Q4_0,  32, 16, 10,  3, 3, smpbo_tokens + 1, 10, (uint64_t(1) << 0) | (uint64_t(1) << 9),   207 },
        };
        for (const auto & c : boundary_cases) {
            run_boundary_pair(gpu, cpu, c);
        }

        // 3. Large batches exceeding smpbo/4 on every GPU (including H100/B200).
        const std::vector<case_spec> large_cases = {
            { "large_q4_0_u2_bcast",      GGML_TYPE_Q4_0,  32, 16, 10, 2, 1, large_tokens,  2, (1u << 0) | (1u << 9), 301 },
            { "large_q4_0_u2_perslot",    GGML_TYPE_Q4_0,  32, 16, 10, 2, 2, large_tokens,  2, (1u << 4),             302 },
            { "large_q4_0_u6_bcast",      GGML_TYPE_Q4_0,  32, 16, 10, 6, 1, large_tokens,  6, (1u << 9),             303 },
            { "large_q4_0_u8_perslot",    GGML_TYPE_Q4_0,  32, 16, 10, 8, 8, large_tokens,  8, (1u << 0),             304 },
            { "large_q4_0_u3_generic",    GGML_TYPE_Q4_0,  32, 16, 10, 3, 1, large_tokens, 10, (1u << 5),             305 },
            { "large_f16_u2_bcast",       GGML_TYPE_F16,  128, 64, 10, 2, 1, large_tokens,  2, (1u << 9),             306 },
        };
        for (const auto & c : large_cases) {
            run_single_case(gpu, cpu, c);
        }

        ggml_backend_free(cpu);
        ggml_backend_free(gpu);

        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("test-cuda-mmid-large-batch: ALL %zu cases PASSED in %lld ms\n",
                    small_cases.size() + boundary_cases.size() + large_cases.size(),
                    (long long) elapsed_ms);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test-cuda-mmid-large-batch FAILED: %s\n", e.what());
        return 1;
    }
}
