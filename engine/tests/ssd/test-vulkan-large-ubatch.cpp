// Boundary verification for Vulkan compute dispatches whose row/token dimensions exceed
// Vulkan's minimum guaranteed maxComputeWorkGroupCount (65535), such as 66k-token prefill ubatches.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan/vulkan-admission.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int64_t N_LARGE = 66000;

void fill_pattern(ggml_tensor * t, uint32_t seed) {
    const int64_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F32) {
        std::vector<float> buf(n);
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t h = (uint32_t(i) * 2654435761u) ^ (seed * 2246822519u);
            buf[i] = float(int32_t(h & 0xFFFFu) - 32768) / 32768.0f;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> buf(n);
        for (int64_t i = 0; i < n; ++i) {
            buf[i] = int32_t((uint64_t(i) + seed) % 4u);
        }
        ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(int32_t));
    }
}

bool run_case(ggml_backend_t vk, ggml_backend_t cpu, const char * name,
              const std::function<ggml_tensor *(ggml_context *)> & build,
              float max_abs_tol = 1e-4f) {
    auto eval = [&](ggml_backend_t backend, std::vector<float> & out) -> bool {
        ggml_init_params params { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * dst = build(ctx);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(gf, dst);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            ggml_free(ctx);
            return false;
        }
        uint32_t seed = 1;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
                if (t->type == GGML_TYPE_I32 && std::strcmp(t->name, "pos") == 0) {
                    const int64_t n = ggml_nelements(t);
                    std::vector<int32_t> pos(n);
                    for (int64_t i = 0; i < n; ++i) {
                        pos[i] = int32_t(i % 2048);
                    }
                    ggml_backend_tensor_set(t, pos.data(), 0, n * sizeof(int32_t));
                } else {
                    fill_pattern(t, seed++);
                }
            }
        }
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    };

    std::vector<float> ref, got;
    if (!eval(cpu, ref)) {
        std::fprintf(stderr, "%s: CPU eval failed\n", name);
        return false;
    }
    if (!eval(vk, got)) {
        std::fprintf(stderr, "%s: Vulkan eval failed\n", name);
        return false;
    }
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "%s: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
        return false;
    }
    float max_diff = 0.0f;
    size_t worst_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const bool ref_inf = std::isinf(ref[i]);
        const bool got_inf = std::isinf(got[i]);
        if (ref_inf || got_inf) {
            if (ref_inf != got_inf || std::signbit(ref[i]) != std::signbit(got[i])) {
                std::fprintf(stderr, "%s: inf mismatch at %zu (got=%g ref=%g)\n", name, i, got[i], ref[i]);
                return false;
            }
            continue;
        }
        if (std::isnan(got[i]) || std::isnan(ref[i])) {
            std::fprintf(stderr, "%s: NaN at %zu (got=%g ref=%g)\n", name, i, got[i], ref[i]);
            return false;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_diff) {
            max_diff = d;
            worst_idx = i;
        }
    }
    if (max_diff > max_abs_tol) {
        std::fprintf(stderr, "%s: max_diff=%g at %zu (got=%g ref=%g)\n",
                     name, max_diff, worst_idx, got[worst_idx], ref[worst_idx]);
        return false;
    }
    std::printf("  PASS %-32s (n=%zu, max_diff=%.3g)\n", name, ref.size(), max_diff);
    return true;
}

bool test_sync_staging_chunking_unit() {
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;

    // 1. Oversized 150 MiB request is capped at kVkSyncStagingMaxBytes (16 MiB); never asks for 150 MiB.
    {
        std::vector<size_t> attempts;
        size_t alloc_size = 0;
        const bool ok = ssd::gpu::vk_ensure_sync_staging_capacity(
            0, 150 * MiB, 1024 * MiB, [&](size_t sz) {
                attempts.push_back(sz);
                alloc_size = sz;
                return true;
            });
        if (!ok || attempts.size() != 1 || alloc_size != ssd::gpu::kVkSyncStagingMaxBytes) {
            std::fprintf(stderr, "sync_staging cap check failed (ok=%d size=%zu)\n", int(ok), alloc_size);
            return false;
        }
    }

    // 2. Under tight Vulkan heap pressure (e.g. 8 MiB request with only 1.5 MiB free),
    //    step down by halving without failing at 8 MiB.
    {
        std::vector<size_t> attempts;
        size_t alloc_size = 0;
        const size_t free_limit = 1536 * KiB;
        const bool ok = ssd::gpu::vk_ensure_sync_staging_capacity(
            0, 8 * MiB, 1024 * MiB, [&](size_t sz) {
                attempts.push_back(sz);
                if (sz <= free_limit) {
                    alloc_size = sz;
                    return true;
                }
                return false;
            });
        if (!ok || alloc_size != 1 * MiB || attempts.size() != 4 ||
                attempts[0] != 8 * MiB || attempts[1] != 4 * MiB ||
                attempts[2] != 2 * MiB || attempts[3] != 1 * MiB) {
            std::fprintf(stderr, "sync_staging step-down check failed (ok=%d size=%zu n=%zu)\n",
                         int(ok), alloc_size, attempts.size());
            return false;
        }
    }

    // 3. Existing working staging buffer is preserved and reused at 0 free bytes when growth OOMs.
    {
        size_t current = 256 * KiB;
        std::vector<size_t> attempts;
        const bool ok = ssd::gpu::vk_ensure_sync_staging_capacity(
            current, 150 * MiB, 1024 * MiB, [&](size_t sz) {
                attempts.push_back(sz);
                return false; // 0 free bytes for any larger replacement
            });
        if (!ok || attempts.empty() || attempts.back() <= current) {
            std::fprintf(stderr, "sync_staging existing-buffer reuse check failed (ok=%d n=%zu)\n",
                         int(ok), attempts.size());
            return false;
        }
    }

    // 4. Already-large-enough buffer makes zero allocation calls.
    {
        size_t calls = 0;
        const bool ok = ssd::gpu::vk_ensure_sync_staging_capacity(
            ssd::gpu::kVkSyncStagingMaxBytes, 150 * MiB, 1024 * MiB, [&](size_t) {
                ++calls;
                return true;
            });
        if (!ok || calls != 0) {
            std::fprintf(stderr, "sync_staging zero-alloc reuse check failed\n");
            return false;
        }
    }

    // 5. With no existing buffer and 0 bytes free even at the 4 KiB floor, returns false cleanly.
    {
        std::vector<size_t> attempts;
        const bool ok = ssd::gpu::vk_ensure_sync_staging_capacity(
            0, 8 * MiB, 1024 * MiB, [&](size_t sz) {
                attempts.push_back(sz);
                return false;
            });
        if (ok || attempts.empty() || attempts.back() != ssd::gpu::kVkSyncStagingMinBytes) {
            std::fprintf(stderr, "sync_staging floor-exhaustion check failed\n");
            return false;
        }
    }

    // 6. 1D contiguous, 2D multi-row, and 2D sub-row chunking reproduce exact packed bytes.
    auto check_2d = [](size_t width, size_t height, size_t spitch, size_t staging_cap) -> bool {
        const size_t src_bytes = height == 1 ? width : (height - 1) * spitch + width;
        std::vector<uint8_t> src(src_bytes);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = uint8_t((i * 131 + 17) & 0xFFu);
        }
        std::vector<uint8_t> dst(width * height, 0xCCu);
        size_t chunks = 0;
        ssd::gpu::vk_for_each_2d_staging_chunk(width, height, spitch, staging_cap,
            [&](size_t dst_rel, size_t src_rel, size_t chunk_w, size_t chunk_rows) {
                ++chunks;
                if (chunk_w * chunk_rows > staging_cap) {
                    std::fprintf(stderr, "chunk exceeded staging_cap (%zu > %zu)\n",
                                 chunk_w * chunk_rows, staging_cap);
                    std::abort();
                }
                for (size_t r = 0; r < chunk_rows; ++r) {
                    std::memcpy(dst.data() + dst_rel + r * chunk_w,
                                src.data() + src_rel + r * (chunk_rows == 1 ? 0 : spitch),
                                chunk_w);
                }
            });
        if (chunks == 0) {
            return false;
        }
        for (size_t r = 0; r < height; ++r) {
            const size_t s_off = height == 1 ? 0 : r * spitch;
            if (std::memcmp(dst.data() + r * width, src.data() + s_off, width) != 0) {
                std::fprintf(stderr, "2D chunk mismatch at row %zu\n", r);
                return false;
            }
        }
        return true;
    };
    if (!check_2d(100000, 1, 0, 4096) ||
        !check_2d(300, 17, 512, 1024) ||
        !check_2d(300, 17, 512, 128) ||
        !check_2d(512, 16, 512, 1500)) {
        return false;
    }
    std::printf("  PASS %-32s\n", "sync_staging_chunking_unit");
    return true;
}

bool test_vulkan_unpinned_large_transfer(ggml_backend_t vk) {
    // Exercise > kVkSyncStagingMaxBytes (20 MiB > 16 MiB) unpinned host<->device roundtrip
    // on both buffer set/get and async set_tensor/get_tensor paths.
    constexpr size_t n_floats = (size_t(20) << 20) / sizeof(float);
    ggml_init_params params { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_floats);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
    if (!buf) {
        ggml_free(ctx);
        std::fprintf(stderr, "unpinned_large_transfer: failed to allocate 20 MiB tensor\n");
        return false;
    }
    std::vector<float> src(n_floats), dst(n_floats, 0.0f);
    for (size_t i = 0; i < n_floats; ++i) {
        src[i] = float(int32_t((i * 2654435761u) & 0xFFFFu) - 32768) / 1024.0f;
    }
    ggml_backend_tensor_set(t, src.data(), 0, src.size() * sizeof(float));
    ggml_backend_tensor_get(t, dst.data(), 0, dst.size() * sizeof(float));
    bool ok = (src == dst);
    if (ok) {
        std::fill(dst.begin(), dst.end(), 0.0f);
        for (size_t i = 0; i < n_floats; ++i) {
            src[i] = -src[i];
        }
        ggml_backend_tensor_set_async(vk, t, src.data(), 0, src.size() * sizeof(float));
        ggml_backend_tensor_get_async(vk, t, dst.data(), 0, dst.size() * sizeof(float));
        ggml_backend_synchronize(vk);
        ok = (src == dst);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (!ok) {
        std::fprintf(stderr, "unpinned_large_transfer: roundtrip mismatch\n");
        return false;
    }
    std::printf("  PASS %-32s (20 MiB)\n", "unpinned_large_transfer");
    return true;
}

} // namespace

int main() {
    if (!test_sync_staging_chunking_unit()) {
        std::printf("FAIL\n");
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t vk_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (name && std::strncmp(name, "Vulkan", 6) == 0) {
            vk_dev = dev;
            break;
        }
    }
    if (!vk_dev) {
        std::printf("SKIP: no Vulkan backend available\n");
        return 0;
    }

    ggml_backend_t vk = ggml_backend_dev_init(vk_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!vk || !cpu) {
        std::fprintf(stderr, "failed to initialize Vulkan or CPU backend\n");
        if (vk) { ggml_backend_free(vk); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    std::printf("Vulkan large-ubatch boundary suite on %s (N=%lld)\n",
                ggml_backend_dev_description(vk_dev), (long long) N_LARGE);

    bool ok = true;

    // 0. > 16 MiB unpinned host<->device staging roundtrip (sync & async paths)
    ok = ok && test_vulkan_unpinned_large_transfer(vk);

    // 1. RMS_NORM X-dim > 65535 (hidden-dim norm)
    ok = ok && run_case(vk, cpu, "rms_norm_x_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_LARGE);
        return ggml_rms_norm(ctx, a, 1e-6f);
    });

    // 2. RMS_NORM Y-dim > 65535 (per-head Q/K norm)
    ok = ok && run_case(vk, cpu, "rms_norm_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        return ggml_rms_norm(ctx, a, 1e-6f);
    });

    // 3. Fused RMS_NORM + MUL Y-dim > 65535
    ok = ok && run_case(vk, cpu, "rms_norm_mul_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        return ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), w);
    });

    // 4. Fused RMS_NORM + MUL + ROPE (NEOX) Y-dim > 65535
    ok = ok && run_case(vk, cpu, "rms_norm_mul_rope_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_LARGE);
        ggml_set_name(pos, "pos");
        ggml_tensor * norm = ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), w);
        return ggml_rope_ext(ctx, norm, pos, nullptr, 16, GGML_ROPE_TYPE_NEOX, 0,
                             10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    });

    // 5. ADD_ID Y-dim > 65535 (MoE bias add)
    ok = ok && run_case(vk, cpu, "add_id_y_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, N_LARGE);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, N_LARGE);
        return ggml_add_id(ctx, a, b, ids);
    });

    // 6. DSV4_HC_PRE Y-dim > 65535
    ok = ok && run_case(vk, cpu, "dsv4_hc_pre_y_66k", [](ggml_context * ctx) {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 4, N_LARGE);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, N_LARGE);
        return ggml_dsv4_hc_pre(ctx, x, w);
    });

    // 7. DSV4_HC_POST Z-dim > 65535
    ok = ok && run_case(vk, cpu, "dsv4_hc_post_z_66k", [](ggml_context * ctx) {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_LARGE);
        ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 4, N_LARGE);
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, N_LARGE);
        ggml_tensor * comb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, N_LARGE);
        return ggml_dsv4_hc_post(ctx, x, res, post, comb);
    });

    // 8. DIAG_MASK_INF nrows > 65535
    ok = ok && run_case(vk, cpu, "diag_mask_inf_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, N_LARGE / 2);
        return ggml_diag_mask_inf(ctx, a, 1);
    });

    // 9. Fused UNARY_MUL contiguous + broadcast-rhs > 262144 elements (3D dispatch)
    ok = ok && run_case(vk, cpu, "unary_mul_silu_66k", [](ggml_context * ctx) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, N_LARGE);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, N_LARGE);
        return ggml_mul(ctx, b, ggml_silu(ctx, a));
    });

    ok = ok && run_case(vk, cpu, "unary_mul_sigmoid_bcast_66k", [](ggml_context * ctx) {
        ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, N_LARGE);
        ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, N_LARGE);
        return ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
    });

    // 10. Fused SSM_CONV + SILU > 65535 tokens
    ok = ok && run_case(vk, cpu, "ssm_conv_silu_66k", [](ggml_context * ctx) {
        ggml_tensor * sx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 + N_LARGE, 16);
        ggml_tensor * c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 16);
        return ggml_silu(ctx, ggml_ssm_conv(ctx, sx, c));
    });

    // 11. Transposed CONCAT > 65535 columns/rows (GDN conv input layout)
    ok = ok && run_case(vk, cpu, "concat_transpose_66k", [](ggml_context * ctx) {
        ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 16);
        ggml_tensor * seq   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, N_LARGE);
        return ggml_concat(ctx, state, ggml_transpose(ctx, seq), 0);
    });

    ggml_backend_free(vk);
    ggml_backend_free(cpu);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
