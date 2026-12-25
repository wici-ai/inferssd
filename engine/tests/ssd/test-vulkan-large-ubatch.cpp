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

    // 7. End-to-end constrained-allocator unpinned transfer simulation (512 KiB with 64 KiB cap):
    //    must step down staging capacity to <= 64 KiB and transfer non-repeating bytes exactly.
    {
        constexpr size_t total_bytes = 512 * KiB;
        constexpr size_t heap_cap    = 64 * KiB;
        std::vector<uint8_t> src(total_bytes), dst(total_bytes, 0x5Au);
        for (size_t i = 0; i < total_bytes; ++i) {
            src[i] = uint8_t(((i * 131u) ^ (i >> 8) ^ (i >> 16)) & 0xFFu);
        }
        std::vector<uint8_t> staging;
        const bool alloc_ok = ssd::gpu::vk_ensure_sync_staging_capacity(
            staging.size(), total_bytes, 1024 * MiB, [&](size_t sz) {
                if (sz > heap_cap) {
                    return false;
                }
                staging.resize(sz);
                return true;
            });
        if (!alloc_ok || staging.empty() || staging.size() > heap_cap) {
            std::fprintf(stderr, "sync_staging constrained transfer alloc failed (ok=%d sz=%zu)\n",
                         int(alloc_ok), staging.size());
            return false;
        }
        size_t chunks = 0;
        ssd::gpu::vk_for_each_2d_staging_chunk(total_bytes, 1, 0, staging.size(),
            [&](size_t dst_off, size_t src_off, size_t chunk_w, size_t) {
                ++chunks;
                std::memcpy(staging.data(), src.data() + src_off, chunk_w);
                std::memcpy(dst.data() + dst_off, staging.data(), chunk_w);
            });
        if (chunks != total_bytes / heap_cap || src != dst) {
            std::fprintf(stderr, "sync_staging constrained transfer mismatch (chunks=%zu)\n", chunks);
            return false;
        }
    }

    std::printf("  PASS %-32s\n", "sync_staging_chunking_unit");
    return true;
}

bool test_vulkan_unpinned_large_transfer(ggml_backend_t vk, ggml_backend_dev_t vk_dev) {
    // Non-repeating pattern mixing high index bits and chunk markers so offset-zero bugs cannot pass.
    auto fill_non_repeating = [](std::vector<float> & buf, uint32_t salt) {
        for (size_t i = 0; i < buf.size(); ++i) {
            const uint32_t lo = uint32_t(i);
            const uint32_t hi = uint32_t(i >> 16);
            const uint32_t h  = ((lo * 2654435761u) ^ ((hi + 1u) * 2246822519u) ^ (salt * 3266489917u));
            buf[i] = float(int32_t(h >> 8) - (1 << 23)) / 1024.0f;
        }
    };

    // 1. Exercise > kVkSyncStagingMaxBytes (20 MiB > 16 MiB) unpinned host<->device roundtrip
    //    on both buffer set/get and async set_tensor/get_tensor paths.
    {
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
        fill_non_repeating(src, 1u);
        ggml_backend_tensor_set(t, src.data(), 0, src.size() * sizeof(float));
        ggml_backend_tensor_get(t, dst.data(), 0, dst.size() * sizeof(float));
        bool ok = (src == dst);
        if (ok) {
            std::fill(dst.begin(), dst.end(), 0.0f);
            fill_non_repeating(src, 2u);
            ggml_backend_tensor_set_async(vk, t, src.data(), 0, src.size() * sizeof(float));
            ggml_backend_tensor_get_async(vk, t, dst.data(), 0, dst.size() * sizeof(float));
            ggml_backend_synchronize(vk);
            ok = (src == dst);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!ok) {
            std::fprintf(stderr, "unpinned_large_transfer: 20 MiB roundtrip mismatch\n");
            return false;
        }
        std::printf("  PASS %-32s (20 MiB)\n", "unpinned_large_transfer");
    }

    // 2. Real-Vulkan constrained staging transfer (64 KiB cap across 2 MiB = 32 chunks):
    //    proves the unpinned transfer completes byte-for-byte under staging OOM pressure,
    //    reuses an existing staging buffer at 0 free bytes for growth, and keeps gc.contexts
    //    and command buffers O(1) across many chunks on both transfer and compute queue paths.
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(vk_dev);
    using set_limit_fn = void (*)(size_t);
    using reset_fn     = void (*)(ggml_backend_t);
    using stats_fn     = void (*)(ggml_backend_t, size_t *, size_t *, size_t *, size_t *, size_t *);
    auto set_limit = reinterpret_cast<set_limit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_set_sync_staging_limit"));
    auto reset_stg = reinterpret_cast<reset_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_reset_sync_staging"));
    auto get_stats = reinterpret_cast<stats_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_get_sync_staging_stats"));
    if (set_limit && reset_stg && get_stats) {
        struct limit_guard {
            set_limit_fn fn;
            ~limit_guard() { fn(0); }
        } guard{ set_limit };

        constexpr size_t cap_bytes = size_t(64) << 10; // 64 KiB
        constexpr size_t xfer_bytes = size_t(2) << 20; // 2 MiB (32 chunks)
        constexpr size_t n_floats = xfer_bytes / sizeof(float);

        ggml_init_params params { ggml_tensor_overhead() * 4, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_floats);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
        if (!buf) {
            ggml_free(ctx);
            std::fprintf(stderr, "constrained_staging: failed to allocate 2 MiB tensor\n");
            return false;
        }

        std::vector<float> src(n_floats), dst(n_floats, 0.0f);
        reset_stg(vk);
        ggml_backend_synchronize(vk);
        set_limit(cap_bytes);

        size_t ctx_stg_0 = 0, dev_stg_0 = 0, gc_0 = 0, comp_0 = 0, xfer_0 = 0;
        get_stats(vk, &ctx_stg_0, &dev_stg_0, &gc_0, &comp_0, &xfer_0);

        fill_non_repeating(src, 3u);
        ggml_backend_tensor_set(t, src.data(), 0, xfer_bytes);
        ggml_backend_tensor_get(t, dst.data(), 0, xfer_bytes);
        bool ok = (src == dst);

        if (ok) {
            std::fill(dst.begin(), dst.end(), 0.0f);
            fill_non_repeating(src, 4u);
            ggml_backend_tensor_set_async(vk, t, src.data(), 0, xfer_bytes);
            ggml_backend_tensor_get_async(vk, t, dst.data(), 0, xfer_bytes);
            size_t ctx_stg_1 = 0, dev_stg_1 = 0, gc_1 = 0, comp_1 = 0, xfer_1 = 0;
            get_stats(vk, &ctx_stg_1, &dev_stg_1, &gc_1, &comp_1, &xfer_1);
            ggml_backend_synchronize(vk);

            const bool bounded_stg = ctx_stg_1 <= cap_bytes && dev_stg_1 <= cap_bytes;
            const bool bounded_res = (gc_1 - gc_0) <= 4 && (comp_1 - comp_0) <= 4 && (xfer_1 - xfer_0) <= 4;
            if (src != dst || !bounded_stg || !bounded_res) {
                std::fprintf(stderr,
                    "constrained_staging(64KiB/32chunks) failed: eq=%d ctx_stg=%zu dev_stg=%zu d_gc=%zu d_comp=%zu d_xfer=%zu\n",
                    int(src == dst), ctx_stg_1, dev_stg_1, gc_1 - gc_0, comp_1 - comp_0, xfer_1 - xfer_0);
                ok = false;
            }
        }

        // Now drop limit to 1 byte (0 bytes free for growth) with existing 64 KiB staging buffer:
        // must reuse existing staging without destroying it or failing.
        if (ok) {
            set_limit(1);
            std::fill(dst.begin(), dst.end(), 0.0f);
            fill_non_repeating(src, 5u);
            ggml_backend_tensor_set(t, src.data(), 0, xfer_bytes);
            ggml_backend_tensor_get(t, dst.data(), 0, xfer_bytes);
            if (src != dst) {
                std::fprintf(stderr, "constrained_staging(0-free reuse sync) mismatch\n");
                ok = false;
            }
        }
        if (ok) {
            std::fill(dst.begin(), dst.end(), 0.0f);
            fill_non_repeating(src, 6u);
            ggml_backend_tensor_set_async(vk, t, src.data(), 0, xfer_bytes);
            ggml_backend_tensor_get_async(vk, t, dst.data(), 0, xfer_bytes);
            ggml_backend_synchronize(vk);
            if (src != dst) {
                std::fprintf(stderr, "constrained_staging(0-free reuse async) mismatch\n");
                ok = false;
            }
        }

        set_limit(0);
        reset_stg(vk);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!ok) {
            return false;
        }
        std::printf("  PASS %-32s (64 KiB cap, 32 chunks, O(1) cmds)\n", "constrained_staging_transfer");
    }

    return true;
}

bool test_vulkan_graph_reserve_prealloc(ggml_backend_t vk, ggml_backend_t cpu, ggml_backend_dev_t vk_dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(vk_dev);
    using set_limit_fn = void (*)(size_t);
    using get_sizes_fn = void (*)(ggml_backend_t, size_t *, size_t *, size_t *);
    auto set_limit = reinterpret_cast<set_limit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_set_prealloc_limit"));
    auto get_sizes = reinterpret_cast<get_sizes_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_get_prealloc_sizes"));
    auto get_fail  = reinterpret_cast<ggml_backend_get_last_reserve_failure_fn>(
        ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_GET_LAST_RESERVE_FAILURE_PROC_NAME));
    if (!set_limit || !get_sizes || !get_fail) {
        std::fprintf(stderr, "graph_reserve_prealloc: missing Vulkan reserve proc(s)\n");
        return false;
    }

    struct limit_guard {
        set_limit_fn fn;
        ~limit_guard() { fn(0); }
    } guard{ set_limit };

    // Build a graph whose op deterministically needs prealloc_x and prealloc_y on every Vulkan GPU
    // (large-column SOFT_MAX with ncols > 16384 allocates tmp_size in both prealloc_x and prealloc_y,
    // independent of vendor coopmat/mmq features).
    auto build_large_softmax = [](ggml_context * ctx, int64_t nrows) -> ggml_cgraph * {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32768, nrows);
        ggml_tensor * out = ggml_soft_max(ctx, a);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(gf, out);
        return gf;
    };

    ggml_backend_t backends[2] = { vk, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    if (!sched) {
        std::fprintf(stderr, "graph_reserve_prealloc: failed to create scheduler\n");
        return false;
    }

    // 1. Reserve a 256-row large-column softmax (needs 64 * 256 * 4 = 64 KiB in prealloc_x and prealloc_y).
    bool ok = true;
    {
        ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = build_large_softmax(ctx, 256);
        set_limit(0);
        if (!ggml_backend_sched_reserve(sched, gf)) {
            std::fprintf(stderr, "graph_reserve_prealloc: unconstrained 256-row reserve failed\n");
            ok = false;
        } else {
            size_t sx = 0, sy = 0, ssk = 0;
            get_sizes(vk, &sx, &sy, &ssk);
            const size_t expected = size_t(64) * 256 * sizeof(float);
            if (sx < expected || sy < expected) {
                std::fprintf(stderr, "graph_reserve_prealloc: expected prealloc >= %zu, got x=%zu y=%zu\n",
                             expected, sx, sy);
                ok = false;
            }
        }
        ggml_free(ctx);
    }

    // 2. Under a tight 128 KiB scratch budget, growing to a 2048-row graph (512 KiB) must fail cleanly
    //    inside ggml_backend_sched_reserve with structured scratch memory-pressure deficit
    //    instead of succeeding and aborting inside graph_compute.
    if (ok) {
        constexpr size_t tight_limit = size_t(128) << 10;
        ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = build_large_softmax(ctx, 2048);
        set_limit(tight_limit);
        const bool reserved = ggml_backend_sched_reserve(sched, gf);
        const auto info = ggml_backend_sched_get_reserve_failure_info(sched);
        struct ggml_backend_alloc_failure_info vk_fail = {};
        const bool has_vk_fail = get_fail(vk, &vk_fail);
        if (reserved ||
            info.kind != GGML_BACKEND_SCHED_RESERVE_FAIL_SCRATCH ||
            !info.is_memory_pressure || info.host_pool || !info.has_deficit || info.deficit_bytes == 0 ||
            !has_vk_fail || !vk_fail.is_memory_pressure || !vk_fail.has_deficit) {
            std::fprintf(stderr,
                "graph_reserve_prealloc: tight limit expected SCRATCH OOM failure (reserved=%d kind=%d mp=%d host=%d has_def=%d def=%zu vk=%d)\n",
                int(reserved), int(info.kind), int(info.is_memory_pressure), int(info.host_pool),
                int(info.has_deficit), info.deficit_bytes, int(has_vk_fail));
            ok = false;
        }
        ggml_free(ctx);
    }

    // 3. Refitting to a smaller 256-row graph (64 KiB <= 128 KiB limit) under the same tight limit
    //    must succeed cleanly in reserve and compute without triggering any OOM.
    if (ok) {
        constexpr size_t tight_limit = size_t(128) << 10;
        ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = build_large_softmax(ctx, 256);
        set_limit(tight_limit);
        if (!ggml_backend_sched_reserve(sched, gf)) {
            std::fprintf(stderr, "graph_reserve_prealloc: refitted 256-row reserve failed under 128 KiB limit\n");
            ok = false;
        } else {
            size_t sx = 0, sy = 0, ssk = 0;
            get_sizes(vk, &sx, &sy, &ssk);
            if (sx > tight_limit || sy > tight_limit || sx < size_t(64) * 256 * sizeof(float)) {
                std::fprintf(stderr, "graph_reserve_prealloc: refitted prealloc out of bounds (x=%zu y=%zu)\n", sx, sy);
                ok = false;
            } else {
                ggml_backend_sched_alloc_graph(sched, gf);
                ggml_tensor * a = ggml_graph_node(gf, 0)->src[0];
                std::vector<float> host_in(ggml_nelements(a), 0.25f);
                ggml_backend_tensor_set(a, host_in.data(), 0, host_in.size() * sizeof(float));
                const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
                if (st != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "graph_reserve_prealloc: refitted graph_compute failed (%d)\n", int(st));
                    ok = false;
                }
            }
        }
        ggml_free(ctx);
    }

    // 4. Shrinking from a 2048-row graph back to a small-column graph (0 prealloc needed)
    //    releases scratch VRAM instead of pinning prefill scratch across decode.
    if (ok) {
        set_limit(0);
        {
            ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_cgraph * gf = build_large_softmax(ctx, 2048);
            ok = ggml_backend_sched_reserve(sched, gf);
            ggml_free(ctx);
        }
        if (ok) {
            ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
            ggml_tensor * out = ggml_soft_max(ctx, a);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
            ggml_build_forward_expand(gf, out);
            if (!ggml_backend_sched_reserve(sched, gf)) {
                std::fprintf(stderr, "graph_reserve_prealloc: small-graph shrink reserve failed\n");
                ok = false;
            } else {
                size_t sx = 0, sy = 0, ssk = 0;
                get_sizes(vk, &sx, &sy, &ssk);
                if (sx != 0 || sy != 0) {
                    std::fprintf(stderr, "graph_reserve_prealloc: expected shrink to 0, got x=%zu y=%zu\n", sx, sy);
                    ok = false;
                }
            }
            ggml_free(ctx);
        }
    }

    // 5. LIGHTNING_INDEXER_SELECT (internally tiled indexer + nested Top-K):
    //    must reserve nested Top-K scratch via the shared dispatcher, fail cleanly before
    //    compute when budget is below the 64-row Top-K double buffer, and cause zero scratch
    //    growth during graph_compute after a successful reserve.
    if (ok) {
        auto build_indexer_select = [](ggml_context * ctx) -> ggml_cgraph * {
            const int64_t hsk = 128, nh = 4, n_pool = 65, nb = 135;
            const int32_t n_top = 8, n_blk = 4, n_extra = 3, n_kv = 260, n_tile = 64;
            const int64_t tile_cap = std::min<int64_t>(n_tile, nb);
            ggml_tensor * q      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hsk, nh, nb);
            ggml_tensor * k      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hsk, 1, n_pool);
            ggml_tensor * w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nh, tile_cap);
            ggml_tensor * vis    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nb);
            ggml_tensor * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_blk, n_pool);
            ggml_tensor * extra  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_extra, nb);
            ggml_tensor * out    = ggml_lightning_indexer_select(
                ctx, q, k, w, vis, blocks, extra, n_top, n_kv, 0,
                GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE, n_tile);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32, false);
            ggml_build_forward_expand(gf, out);
            return gf;
        };

        // First: tight limit (4096 B) must fail during reserve before compute.
        {
            ggml_init_params p { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_cgraph * gf = build_indexer_select(ctx);
            set_limit(4096);
            const bool reserved = ggml_backend_sched_reserve(sched, gf);
            const auto info = ggml_backend_sched_get_reserve_failure_info(sched);
            if (reserved ||
                info.kind != GGML_BACKEND_SCHED_RESERVE_FAIL_SCRATCH ||
                !info.is_memory_pressure || !info.has_deficit || info.deficit_bytes == 0) {
                std::fprintf(stderr,
                    "graph_reserve_prealloc: indexer tight limit expected SCRATCH OOM (reserved=%d kind=%d mp=%d has_def=%d def=%zu)\n",
                    int(reserved), int(info.kind), int(info.is_memory_pressure),
                    int(info.has_deficit), info.deficit_bytes);
                ok = false;
            }
            ggml_free(ctx);
        }

        // Second: unconstrained reserve must preallocate nested Top-K scratch and compute
        // must execute with zero additional scratch growth.
        if (ok) {
            set_limit(0);
            ggml_init_params p { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_cgraph * gf = build_indexer_select(ctx);
            if (!ggml_backend_sched_reserve(sched, gf)) {
                std::fprintf(stderr, "graph_reserve_prealloc: unconstrained indexer reserve failed\n");
                ok = false;
            } else {
                size_t sx0 = 0, sy0 = 0, ssk0 = 0;
                get_sizes(vk, &sx0, &sy0, &ssk0);
                if (sx0 == 0) {
                    std::fprintf(stderr, "graph_reserve_prealloc: indexer reserve left prealloc_x=0\n");
                    ok = false;
                } else {
                    ggml_backend_sched_alloc_graph(sched, gf);
                    ggml_tensor * out = ggml_graph_node(gf, 0);
                    for (int s = 0; s < 6; ++s) {
                        ggml_tensor * t = out->src[s];
                        if (!t) { continue; }
                        if (t->type == GGML_TYPE_F32) {
                            std::vector<float> v(ggml_nelements(t), 0.125f);
                            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
                        } else if (t->type == GGML_TYPE_I32) {
                            std::vector<int32_t> v(ggml_nelements(t), s == 3 ? 65 : 0);
                            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(int32_t));
                        }
                    }
                    const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
                    size_t sx1 = 0, sy1 = 0, ssk1 = 0;
                    get_sizes(vk, &sx1, &sy1, &ssk1);
                    if (st != GGML_STATUS_SUCCESS || sx1 != sx0 || sy1 != sy0 || ssk1 != ssk0) {
                        std::fprintf(stderr,
                            "graph_reserve_prealloc: indexer compute failed or grew scratch (st=%d x:%zu->%zu y:%zu->%zu sk:%zu->%zu)\n",
                            int(st), sx0, sx1, sy0, sy1, ssk0, ssk1);
                        ok = false;
                    }
                }
            }
            ggml_free(ctx);
        }
    }

    set_limit(0);
    ggml_backend_sched_free(sched);
    if (ok) {
        std::printf("  PASS %-32s\n", "graph_reserve_prealloc");
    }
    return ok;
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

    // 0. > 16 MiB unpinned host<->device staging roundtrip & constrained 64 KiB staging test
    ok = ok && test_vulkan_unpinned_large_transfer(vk, vk_dev);

    // 0b. graph_reserve prealloc sizing, structured scratch OOM failure, and ubatch-shrink refit
    ok = ok && test_vulkan_graph_reserve_prealloc(vk, cpu, vk_dev);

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
