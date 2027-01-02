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

    // 3. Pinned async upload ring (set_tensor_async + event_record + event_synchronize,
    //    without ggml_backend_synchronize): verifies byte-for-byte integrity and that
    //    gc.contexts, compute_cmd_pool, and transfer_cmd_pool stay O(1) across 64 batches
    //    on both exclusive device buffers and concurrent-transfer buffers.
    if (get_stats) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(vk_dev, &props);
        ggml_backend_buffer_type_t host_buft = props.caps.host_buffer
            ? ggml_backend_dev_host_buffer_type(vk_dev)
            : nullptr;
        using alloc_concurrent_fn = ggml_backend_buffer_t (*)(ggml_backend_dev_t, size_t);
        auto alloc_concurrent = reinterpret_cast<alloc_concurrent_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_alloc_concurrent_buffer"));
        if (props.caps.async && props.caps.events && host_buft) {
            constexpr size_t n_slots      = 4;
            constexpr size_t n_rounds     = 64;
            constexpr size_t slot_floats  = 4096;
            constexpr size_t slot_bytes   = slot_floats * sizeof(float);
            constexpr size_t total_floats = slot_floats * n_rounds;
            constexpr size_t total_bytes  = total_floats * sizeof(float);

            auto run_ring = [&](const char * label, bool use_concurrent) -> bool {
                ggml_init_params params { ggml_tensor_overhead() * 4, nullptr, true };
                ggml_context * ctx = ggml_init(params);
                ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, total_floats);
                ggml_backend_buffer_t dev_buf = nullptr;
                if (use_concurrent) {
                    dev_buf = alloc_concurrent(vk_dev, total_bytes);
                    if (dev_buf && ggml_backend_tensor_alloc(dev_buf, t, ggml_backend_buffer_get_base(dev_buf)) != GGML_STATUS_SUCCESS) {
                        ggml_backend_buffer_free(dev_buf);
                        dev_buf = nullptr;
                    }
                } else {
                    dev_buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
                }
                std::vector<ggml_backend_buffer_t> hbufs;
                std::vector<ggml_backend_event_t>  events;
                bool alloc_ok = (dev_buf != nullptr);
                for (size_t s = 0; alloc_ok && s < n_slots; ++s) {
                    ggml_backend_buffer_t hb = ggml_backend_buft_alloc_buffer(host_buft, slot_bytes);
                    ggml_backend_event_t  ev = ggml_backend_event_new(vk_dev);
                    if (!hb || !ev) {
                        if (hb) { ggml_backend_buffer_free(hb); }
                        if (ev) { ggml_backend_event_free(ev); }
                        alloc_ok = false;
                        break;
                    }
                    hbufs.push_back(hb);
                    events.push_back(ev);
                }
                bool ok = alloc_ok;
                std::vector<float> expected(total_floats);
                std::vector<float> actual(total_floats, 0.0f);
                if (ok) {
                    fill_non_repeating(expected, use_concurrent ? 11u : 7u);
                    ggml_backend_synchronize(vk);
                    size_t gc_0 = 0, comp_0 = 0, xfer_0 = 0;
                    get_stats(vk, nullptr, nullptr, &gc_0, &comp_0, &xfer_0);

                    std::vector<bool> recorded(n_slots, false);
                    for (size_t r = 0; r < n_rounds; ++r) {
                        const size_t s = r % n_slots;
                        if (recorded[s]) {
                            ggml_backend_event_synchronize(events[s]);
                            recorded[s] = false;
                        }
                        void * dst_host = ggml_backend_buffer_get_base(hbufs[s]);
                        std::memcpy(dst_host, expected.data() + r * slot_floats, slot_bytes);
                        ggml_backend_tensor_set_async(vk, t, dst_host, r * slot_bytes, slot_bytes);
                        ggml_backend_event_record(events[s], vk);
                        recorded[s] = true;
                    }
                    // Repeat back-to-back event_record pairs on the same event with synchronize
                    // between pairs so leaking the earlier record exceeds the O(slots) bound.
                    for (size_t p = 0; p < 16; ++p) {
                        if (recorded[0]) {
                            ggml_backend_event_synchronize(events[0]);
                            recorded[0] = false;
                        }
                        void * host0 = ggml_backend_buffer_get_base(hbufs[0]);
                        std::memcpy(host0, expected.data(), slot_bytes);
                        ggml_backend_tensor_set_async(vk, t, host0, 0, slot_bytes);
                        ggml_backend_event_record(events[0], vk);
                        ggml_backend_tensor_set_async(vk, t, host0, 0, slot_bytes);
                        ggml_backend_event_record(events[0], vk);
                        recorded[0] = true;
                    }

                    for (size_t s = 0; s < n_slots; ++s) {
                        if (recorded[s]) {
                            ggml_backend_event_synchronize(events[s]);
                            recorded[s] = false;
                        }
                    }

                    size_t gc_1 = 0, comp_1 = 0, xfer_1 = 0;
                    get_stats(vk, nullptr, nullptr, &gc_1, &comp_1, &xfer_1);

                    ggml_backend_tensor_get(t, actual.data(), 0, total_bytes);
                    const bool data_ok = (expected == actual);
                    const bool bounded = (gc_1 - gc_0) <= 4 &&
                                         (comp_1 - comp_0) <= n_slots + 2 &&
                                         (xfer_1 - xfer_0) <= n_slots + 2;
                    if (!data_ok || !bounded) {
                        std::fprintf(stderr,
                            "event_ring_resource_bounds(%s) failed: eq=%d d_gc=%zu d_comp=%zu d_xfer=%zu (slots=%zu rounds=%zu)\n",
                            label, int(data_ok), gc_1 - gc_0, comp_1 - comp_0, xfer_1 - xfer_0, n_slots, n_rounds);
                        ok = false;
                    }
                    ggml_backend_synchronize(vk);
                }
                for (auto * ev : events) { ggml_backend_event_free(ev); }
                for (auto * hb : hbufs)  { ggml_backend_buffer_free(hb); }
                if (dev_buf) { ggml_backend_buffer_free(dev_buf); }
                ggml_free(ctx);
                if (ok) {
                    std::printf("  PASS %-32s (%s, %zu rounds, O(1) cmds)\n", "event_ring_resource_bounds", label, n_rounds);
                }
                return ok;
            };

            if (!run_ring("exclusive", false)) {
                return false;
            }
            if (alloc_concurrent && !run_ring("concurrent", true)) {
                return false;
            }

            // Cross-backend event lifetime test: record E on backend A, sync A,
            // record E on backend B, destroy backend A, then synchronize E.
            // Must not dereference A's freed command pool entries.
            {
                ggml_backend_t vk_a = ggml_backend_dev_init(vk_dev, nullptr);
                ggml_backend_t vk_b = ggml_backend_dev_init(vk_dev, nullptr);
                ggml_backend_event_t ev = ggml_backend_event_new(vk_dev);
                ggml_backend_buffer_t hb = ggml_backend_buft_alloc_buffer(host_buft, slot_bytes);
                ggml_init_params p_a { ggml_tensor_overhead() * 4, nullptr, true };
                ggml_init_params p_b { ggml_tensor_overhead() * 4, nullptr, true };
                ggml_context * ctx_a = ggml_init(p_a);
                ggml_context * ctx_b = ggml_init(p_b);
                ggml_tensor * ta = ggml_new_tensor_1d(ctx_a, GGML_TYPE_F32, slot_floats);
                ggml_tensor * tb = ggml_new_tensor_1d(ctx_b, GGML_TYPE_F32, slot_floats);
                ggml_backend_buffer_t ba = vk_a ? ggml_backend_alloc_ctx_tensors(ctx_a, vk_a) : nullptr;
                ggml_backend_buffer_t bb = vk_b ? ggml_backend_alloc_ctx_tensors(ctx_b, vk_b) : nullptr;
                bool ok = vk_a && vk_b && ev && hb && ba && bb;
                if (ok) {
                    std::vector<float> src_a(slot_floats), src_b(slot_floats), got_b(slot_floats, 0.0f);
                    fill_non_repeating(src_a, 13u);
                    fill_non_repeating(src_b, 17u);
                    void * hptr = ggml_backend_buffer_get_base(hb);
                    std::memcpy(hptr, src_a.data(), slot_bytes);
                    ggml_backend_tensor_set_async(vk_a, ta, hptr, 0, slot_bytes);
                    ggml_backend_event_record(ev, vk_a);
                    ggml_backend_synchronize(vk_a);

                    std::memcpy(hptr, src_b.data(), slot_bytes);
                    ggml_backend_tensor_set_async(vk_b, tb, hptr, 0, slot_bytes);
                    ggml_backend_event_record(ev, vk_b);

                    ggml_backend_buffer_free(ba);
                    ba = nullptr;
                    ggml_free(ctx_a);
                    ctx_a = nullptr;
                    ggml_backend_free(vk_a);
                    vk_a = nullptr;

                    ggml_backend_event_synchronize(ev);
                    ggml_backend_tensor_get(tb, got_b.data(), 0, slot_bytes);
                    if (got_b != src_b) {
                        std::fprintf(stderr, "two_backend_event_lifetime: backend B data mismatch\n");
                        ok = false;
                    }
                    ggml_backend_synchronize(vk_b);
                }
                if (ev)    { ggml_backend_event_free(ev); }
                if (hb)    { ggml_backend_buffer_free(hb); }
                if (ba)    { ggml_backend_buffer_free(ba); }
                if (bb)    { ggml_backend_buffer_free(bb); }
                if (ctx_a) { ggml_free(ctx_a); }
                if (ctx_b) { ggml_free(ctx_b); }
                if (vk_a)  { ggml_backend_free(vk_a); }
                if (vk_b)  { ggml_backend_free(vk_b); }
                if (!ok) {
                    return false;
                }
                std::printf("  PASS %-32s\n", "two_backend_event_lifetime");
            }
        }
    }

    return true;
}

bool test_vulkan_prealloc_admission_unit() {
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t GiB = size_t(1) << 30;

    // 1. Per-binding (maxStorageBufferRange) vs total buffer/memory allocation limits:
    //    768 MiB per Top-K double-buffer half (1,536 MiB total) fits a 1 GiB binding limit
    //    when both max_buffer_size and max_memory_allocation_size are 2 GiB, and fails when
    //    either the per-binding limit or either total allocation limit is exceeded.
    {
        const uint64_t half  = 768ULL * MiB;
        const uint64_t total = 2ULL * half;
        if (!ssd::gpu::vk_prealloc_fits_limits(total, half, 1ULL * GiB, 2ULL * GiB, 2ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: Top-K double buffer should fit 1 GiB range + 2 GiB alloc\n");
            return false;
        }
        if (ssd::gpu::vk_prealloc_fits_limits(total, half, 1ULL * GiB, 2ULL * GiB, 1ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: total > maxMemoryAllocationSize must be rejected\n");
            return false;
        }
        if (ssd::gpu::vk_prealloc_fits_limits(total, half, 1ULL * GiB, 1ULL * GiB, 2ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: total > maxBufferSize must be rejected\n");
            return false;
        }
        if (ssd::gpu::vk_prealloc_fits_limits(total, half, 512ULL * MiB, 2ULL * GiB, 2ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: binding > maxStorageBufferRange must be rejected\n");
            return false;
        }
        if (ssd::gpu::vk_prealloc_fits_limits(total, total, 1ULL * GiB, 2ULL * GiB, 2ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: single binding > maxStorageBufferRange must be rejected\n");
            return false;
        }
        if (!ssd::gpu::vk_prealloc_fits_limits(total, 0, 512ULL * MiB, 2ULL * GiB, 2ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: zero-binding single-pass allocation should fit total limit\n");
            return false;
        }
    }

    // 2. Single heap full shortfall across multiple pending buffers (512 KiB X + 512 KiB Y
    //    with 128 KiB available): must account for both buffers once -> exact 896 KiB deficit,
    //    not 384 KiB from X alone.
    {
        const ssd::gpu::vk_scratch_alloc_req reqs[2] = {
            { 512 * KiB, 1u, false },
            { 512 * KiB, 1u, false },
        };
        const ssd::gpu::vk_heap_budget_snapshot heaps[1] = {
            { true, true, 128 * KiB, 0 },
        };
        const auto plan = ssd::gpu::vk_plan_scratch_batch_admission(reqs, 2, heaps, 1);
        const size_t def = ssd::gpu::vk_heap_budget_deficit(heaps[0].eff_budget_bytes, heaps[0].usage_bytes, plan.primary_need_bytes);
        if (plan.action != ssd::gpu::vk_batch_admit_action::reclaim_and_check ||
            plan.primary_heap_idx != 0 || plan.primary_need_bytes != 1024 * KiB ||
            !plan.deficit_exact || def != 896 * KiB) {
            std::fprintf(stderr, "prealloc_admission_unit: single-heap pair shortfall failed (need=%zu def=%zu exact=%d)\n",
                         plan.primary_need_bytes, def, int(plan.deficit_exact));
            return false;
        }
    }

    // 3. Driver allocation granularity (e.g. 64 KiB aligned RMS alongside X + Y) and pre-existing
    //    heap overage must each be counted exactly once.
    {
        const ssd::gpu::vk_scratch_alloc_req reqs[3] = {
            { 512 * KiB, 1u, false },
            { 512 * KiB, 1u, false },
            {  64 * KiB, 1u, false },
        };
        const ssd::gpu::vk_heap_budget_snapshot heaps[1] = {
            { true, true, 1024 * MiB, 1056 * MiB }, // 32 MiB pre-existing overage
        };
        const auto plan = ssd::gpu::vk_plan_scratch_batch_admission(reqs, 3, heaps, 1);
        const size_t def = ssd::gpu::vk_heap_budget_deficit(heaps[0].eff_budget_bytes, heaps[0].usage_bytes, plan.primary_need_bytes);
        if (plan.action != ssd::gpu::vk_batch_admit_action::reclaim_and_check ||
            plan.primary_need_bytes != 1088 * KiB || !plan.deficit_exact ||
            def != 32 * MiB + 1088 * KiB) {
            std::fprintf(stderr, "prealloc_admission_unit: granularity+overage shortfall failed (need=%zu def=%zu)\n",
                         plan.primary_need_bytes, def);
            return false;
        }
    }

    // 4. Unmeasured heap or host fallback must not fabricate a measured deficit; non-primary
    //    single heap must leave deficit_exact = false so primary-heap KV is not compressed.
    {
        const ssd::gpu::vk_scratch_alloc_req reqs[2] = {
            { 512 * KiB, 1u, false },
            { 512 * KiB, 1u, false },
        };
        const ssd::gpu::vk_heap_budget_snapshot unmeasured[1] = {
            { false, true, 0, 0 },
        };
        if (ssd::gpu::vk_plan_scratch_batch_admission(reqs, 2, unmeasured, 1).action != ssd::gpu::vk_batch_admit_action::admit) {
            std::fprintf(stderr, "prealloc_admission_unit: unmeasured heap must fall through to admit\n");
            return false;
        }
        const ssd::gpu::vk_heap_budget_snapshot non_primary[1] = {
            { true, false, 128 * KiB, 0 },
        };
        const auto np_plan = ssd::gpu::vk_plan_scratch_batch_admission(reqs, 2, non_primary, 1);
        if (np_plan.action != ssd::gpu::vk_batch_admit_action::reclaim_and_check || np_plan.deficit_exact) {
            std::fprintf(stderr, "prealloc_admission_unit: non-primary heap must leave deficit_exact=false\n");
            return false;
        }
        const ssd::gpu::vk_scratch_alloc_req host_fb[2] = {
            { 512 * KiB, 1u, true },
            { 512 * KiB, 1u, true },
        };
        const ssd::gpu::vk_heap_budget_snapshot tight[1] = {
            { true, true, 128 * KiB, 0 },
        };
        if (ssd::gpu::vk_plan_scratch_batch_admission(host_fb, 2, tight, 1).action != ssd::gpu::vk_batch_admit_action::admit) {
            std::fprintf(stderr, "prealloc_admission_unit: host fallback must bypass strict DEVICE_LOCAL rejection\n");
            return false;
        }
        const ssd::gpu::vk_scratch_alloc_req no_mem[1] = {
            { 512 * KiB, 0u, false },
        };
        if (ssd::gpu::vk_plan_scratch_batch_admission(no_mem, 1, tight, 1).action != ssd::gpu::vk_batch_admit_action::reject_no_mem_type) {
            std::fprintf(stderr, "prealloc_admission_unit: empty heap mask without fallback must reject_no_mem_type\n");
            return false;
        }
    }

    // 5. Multi-heap admission (primary VRAM + secondary BAR):
    //    - fits across both heaps -> admit
    //    - secondary heap cannot fit any buffer -> exact full deficit on primary heap
    //    - secondary heap can fit one buffer while pair overflows -> reclaim primary, deficit_exact=false
    {
        const ssd::gpu::vk_scratch_alloc_req reqs[2] = {
            { 512 * KiB, 0b11u, false },
            { 512 * KiB, 0b11u, false },
        };
        const ssd::gpu::vk_heap_budget_snapshot both_fit[2] = {
            { true, true,  600 * KiB, 0 },
            { true, false, 600 * KiB, 0 },
        };
        if (ssd::gpu::vk_plan_scratch_batch_admission(reqs, 2, both_fit, 2).action != ssd::gpu::vk_batch_admit_action::admit) {
            std::fprintf(stderr, "prealloc_admission_unit: multi-heap fit must admit\n");
            return false;
        }

        const ssd::gpu::vk_heap_budget_snapshot sec_full[2] = {
            { true, true,  128 * KiB, 0 },
            { true, false,  64 * KiB, 0 },
        };
        const auto p_exact = ssd::gpu::vk_plan_scratch_batch_admission(reqs, 2, sec_full, 2);
        const size_t def = ssd::gpu::vk_heap_budget_deficit(sec_full[0].eff_budget_bytes, sec_full[0].usage_bytes, p_exact.primary_need_bytes);
        if (p_exact.action != ssd::gpu::vk_batch_admit_action::reclaim_and_check ||
            p_exact.primary_heap_idx != 0 || p_exact.primary_need_bytes != 1024 * KiB ||
            !p_exact.deficit_exact || def != 896 * KiB) {
            std::fprintf(stderr, "prealloc_admission_unit: multi-heap full secondary must report exact primary deficit\n");
            return false;
        }

        const ssd::gpu::vk_heap_budget_snapshot sec_partial[2] = {
            { true, true,  128 * KiB, 0 },
            { true, false, 600 * KiB, 0 },
        };
        const auto p_partial = ssd::gpu::vk_plan_scratch_batch_admission(reqs, 2, sec_partial, 2);
        if (p_partial.action != ssd::gpu::vk_batch_admit_action::reclaim_and_check ||
            p_partial.primary_heap_idx != 0 || p_partial.primary_need_bytes != 512 * KiB ||
            p_partial.deficit_exact) {
            std::fprintf(stderr, "prealloc_admission_unit: multi-heap partial secondary must keep deficit_exact=false\n");
            return false;
        }
    }

    // 6. Per-heap memory budget clamping (drivers reporting heapBudget > heap.size):
    //    - WDDM iGPU reporting budget=47817 MiB > heap.size=37032 MiB must clamp effective
    //      budget to heap.size so 0 <= free <= total always holds.
    //    - Usage above heap.size (even when below raw budget) clamps free to 0.
    //    - Spec-compliant budget <= heap.size and no-membudget paths stay exact.
    //    - Multi-heap accumulation saturates without violating free <= total.
    {
        const auto oversub = ssd::gpu::vk_heap_memory_from_budget(
            37032ULL * MiB, /*membudget_supported=*/true, 47817ULL * MiB, 3638ULL * MiB);
        if (oversub.total_bytes != size_t(37032ULL * MiB) ||
            oversub.free_bytes != size_t((37032ULL - 3638ULL) * MiB) ||
            oversub.free_bytes > oversub.total_bytes) {
            std::fprintf(stderr,
                "prealloc_admission_unit: heapBudget > heap.size clamp failed (free=%zu total=%zu)\n",
                oversub.free_bytes, oversub.total_bytes);
            return false;
        }

        const auto over_heap = ssd::gpu::vk_heap_memory_from_budget(
            37032ULL * MiB, /*membudget_supported=*/true, 47817ULL * MiB, 38000ULL * MiB);
        if (over_heap.free_bytes != 0 || over_heap.total_bytes != size_t(37032ULL * MiB)) {
            std::fprintf(stderr,
                "prealloc_admission_unit: usage >= heap.size must clamp free to 0 (free=%zu)\n",
                over_heap.free_bytes);
            return false;
        }

        // Admission must include the existing overage as well as the new request.
        const auto budget = ssd::gpu::vk_clamp_heap_budget(8ULL * GiB, 12ULL * GiB);
        if (ssd::gpu::vk_heap_budget_deficit(budget, 9ULL * GiB, 4 * MiB) != GiB + 4 * MiB) {
            std::fprintf(stderr, "prealloc_admission_unit: heap budget clamp lost admission overage\n");
            return false;
        }

        const auto normal = ssd::gpu::vk_heap_memory_from_budget(
            16ULL * GiB, /*membudget_supported=*/true, 14ULL * GiB, 4ULL * GiB);
        if (normal.free_bytes != size_t(10ULL * GiB) || normal.total_bytes != size_t(16ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: normal budget must remain exact\n");
            return false;
        }

        const auto no_ext = ssd::gpu::vk_heap_memory_from_budget(
            8ULL * GiB, /*membudget_supported=*/false, 0, 4ULL * GiB);
        if (no_ext.free_bytes != size_t(8ULL * GiB) || no_ext.total_bytes != size_t(8ULL * GiB)) {
            std::fprintf(stderr, "prealloc_admission_unit: unsupported membudget must report full heap.size\n");
            return false;
        }

        size_t sum_free = 0, sum_total = 0;
        ssd::gpu::vk_accumulate_heap_memory(sum_free, sum_total, oversub);
        ssd::gpu::vk_accumulate_heap_memory(sum_free, sum_total, normal);
        if (sum_total != oversub.total_bytes + normal.total_bytes ||
            sum_free != oversub.free_bytes + normal.free_bytes ||
            sum_free > sum_total) {
            std::fprintf(stderr, "prealloc_admission_unit: multi-heap accumulation mismatch\n");
            return false;
        }

        size_t sat_free = SIZE_MAX - 100, sat_total = SIZE_MAX - 50;
        ssd::gpu::vk_accumulate_heap_memory(sat_free, sat_total, { 200, 200 });
        if (sat_total != SIZE_MAX || sat_free != SIZE_MAX) {
            std::fprintf(stderr, "prealloc_admission_unit: multi-heap saturation failed\n");
            return false;
        }
    }

    std::printf("  PASS %-32s\n", "prealloc_admission_unit");
    return true;
}

bool test_vulkan_graph_reserve_prealloc(ggml_backend_t vk, ggml_backend_t cpu, ggml_backend_dev_t vk_dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(vk_dev);
    using set_limit_fn      = void (*)(size_t);
    using set_max_range_fn  = void (*)(uint64_t);
    using set_max_flops_fn  = uint64_t (*)(ggml_backend_t, uint64_t);
    using get_sizes_fn      = void (*)(ggml_backend_t, size_t *, size_t *, size_t *, size_t *);
    using get_alloc_size_fn = size_t (*)(ggml_backend_t, size_t);
    using track_x_bind_fn   = uint64_t (*)(ggml_backend_t, bool);
    using pool_hold_fn      = void (*)(ggml_backend_t, bool);
    auto set_limit      = reinterpret_cast<set_limit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_set_prealloc_limit"));
    auto set_max_range  = reinterpret_cast<set_max_range_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_set_max_storage_buffer_range"));
    auto set_max_flops  = reinterpret_cast<set_max_flops_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_set_max_flops_per_submit"));
    auto get_sizes      = reinterpret_cast<get_sizes_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_get_prealloc_sizes"));
    auto get_alloc_size = reinterpret_cast<get_alloc_size_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_get_buffer_alloc_size"));
    auto track_x_bind   = reinterpret_cast<track_x_bind_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_track_prealloc_x_bind"));
    auto pool_hold      = reinterpret_cast<pool_hold_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_pool_hold"));
    auto get_fail       = reinterpret_cast<ggml_backend_get_last_reserve_failure_fn>(
        ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_GET_LAST_RESERVE_FAILURE_PROC_NAME));
    if (!set_limit || !set_max_range || !set_max_flops || !get_sizes ||
        !get_alloc_size || !track_x_bind || !pool_hold || !get_fail) {
        std::fprintf(stderr, "graph_reserve_prealloc: missing Vulkan reserve proc(s)\n");
        return false;
    }

    struct state_guard {
        ggml_backend_t   backend;
        set_limit_fn     limit_fn;
        set_max_range_fn range_fn;
        pool_hold_fn     hold_fn;
        track_x_bind_fn  track_fn;
        ~state_guard() {
            limit_fn(0);
            range_fn(0);
            hold_fn(backend, false);
            (void) track_fn(backend, false);
        }
    } guard{ vk, set_limit, set_max_range, pool_hold, track_x_bind };

    auto fill_allocated_leaves = [](ggml_context * ctx, int32_t i32_val = 0) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src != nullptr || !t->buffer) {
                continue;
            }
            const size_t n = size_t(ggml_nelements(t));
            if (t->type == GGML_TYPE_F32) {
                std::vector<float> v(n, 0.125f);
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
            } else if (t->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> v(n, ggml_fp32_to_fp16(0.0f));
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
            } else if (t->type == GGML_TYPE_I32) {
                std::vector<int32_t> v(n, i32_val);
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(int32_t));
            }
        }
    };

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

    const size_t sz_64k    = size_t(64) * 256 * sizeof(float);
    const size_t sz_512k   = size_t(64) * 2048 * sizeof(float);
    const size_t alloc_64k  = get_alloc_size(vk, sz_64k);
    const size_t alloc_512k = get_alloc_size(vk, sz_512k);
    const size_t alloc_rms  = get_alloc_size(vk, 1024);

    ggml_backend_t backends[2] = { vk, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    if (!sched) {
        std::fprintf(stderr, "graph_reserve_prealloc: failed to create scheduler\n");
        return false;
    }

    // 1. Reserve a 256-row large-column softmax (needs 64 KiB each in prealloc_x and prealloc_y,
    //    plus 1 KiB RMS partials).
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
            size_t sx = 0, sy = 0, ssk = 0, srms = 0;
            get_sizes(vk, &sx, &sy, &ssk, &srms);
            if (sx < sz_64k || sy < sz_64k || srms == 0) {
                std::fprintf(stderr, "graph_reserve_prealloc: expected prealloc >= %zu and rms > 0, got x=%zu y=%zu rms=%zu\n",
                             sz_64k, sx, sy, srms);
                ok = false;
            }
        }
        ggml_free(ctx);
    }

    // 2. With RMS already held, growing to a 2048-row softmax (512 KiB each for X and Y) on a
    //    single heap with 128 KiB available must report the exact combined shortfall of BOTH
    //    pending buffers (alloc_512k + alloc_512k - 128 KiB = 896 KiB when granularity <= 512 KiB),
    //    not 384 KiB from X alone.
    if (ok) {
        constexpr size_t tight_limit = size_t(128) << 10;
        const size_t expected_deficit = (alloc_512k + alloc_512k) - tight_limit;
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
            !info.is_memory_pressure || info.host_pool || !info.has_deficit ||
            info.deficit_bytes != expected_deficit ||
            !has_vk_fail || !vk_fail.is_memory_pressure || vk_fail.host_pool ||
            !vk_fail.has_deficit || vk_fail.deficit_bytes != expected_deficit) {
            std::fprintf(stderr,
                "graph_reserve_prealloc: exact combined shortfall mismatch (reserved=%d kind=%d mp=%d host=%d has_def=%d sched_def=%zu vk_def=%zu expected=%zu)\n",
                int(reserved), int(info.kind), int(info.is_memory_pressure), int(info.host_pool),
                int(info.has_deficit), info.deficit_bytes, vk_fail.deficit_bytes, expected_deficit);
            ok = false;
        }
        ggml_free(ctx);
    }

    // 3. Refitting to a 256-row softmax (alloc_64k + alloc_64k with RMS held) under an exact-fit
    //    heap budget succeeds in reserve, alloc_graph, and compute without triggering OOM.
    if (ok) {
        const size_t exact_pair_budget = alloc_64k + alloc_64k;
        ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_cgraph * gf = build_large_softmax(ctx, 256);
        set_limit(exact_pair_budget);
        if (!ggml_backend_sched_reserve(sched, gf)) {
            std::fprintf(stderr, "graph_reserve_prealloc: refitted 256-row reserve failed under exact %zu B budget\n",
                         exact_pair_budget);
            ok = false;
        } else {
            size_t sx = 0, sy = 0, ssk = 0, srms = 0;
            get_sizes(vk, &sx, &sy, &ssk, &srms);
            if (sx != sz_64k || sy != sz_64k) {
                std::fprintf(stderr, "graph_reserve_prealloc: refitted prealloc mismatch (x=%zu y=%zu expected=%zu)\n",
                             sx, sy, sz_64k);
                ok = false;
            } else if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                std::fprintf(stderr, "graph_reserve_prealloc: refitted alloc_graph failed\n");
                ok = false;
            } else {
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
                size_t sx = 0, sy = 0, ssk = 0, srms = 0;
                get_sizes(vk, &sx, &sy, &ssk, &srms);
                if (sx != 0 || sy != 0) {
                    std::fprintf(stderr, "graph_reserve_prealloc: expected shrink to 0, got x=%zu y=%zu\n", sx, sy);
                    ok = false;
                }
            }
            ggml_free(ctx);
        }
    }

    // 5. Empty Vulkan split list (CPU-only graph with a fresh Vulkan backend registered):
    //    must not allocate RMS or any scratch under a tight budget (< 1 KiB), must include
    //    RMS allocation granularity when a Vulkan graph first needs RMS, and must preserve
    //    pool_hold and release semantics across empty split lists.
    if (ok) {
        ggml_backend_t vk_fresh = ggml_backend_dev_init(vk_dev, nullptr);
        if (!vk_fresh) {
            std::fprintf(stderr, "graph_reserve_prealloc: failed to init fresh Vulkan backend\n");
            ok = false;
        } else {
            ggml_backend_t fresh_backends[2] = { vk_fresh, cpu };
            ggml_backend_sched_t sched_fresh = ggml_backend_sched_new(fresh_backends, nullptr, 2, 64, false, true);
            if (!sched_fresh) {
                std::fprintf(stderr, "graph_reserve_prealloc: failed to create fresh scheduler\n");
                ok = false;
            } else {
                auto reserve_cpu_only = [&](size_t budget_bytes) -> bool {
                    ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                    ggml_context * ctx = ggml_init(p);
                    ggml_tensor * a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
                    ggml_tensor * out = ggml_scale(ctx, a, 2.0f);
                    ggml_cgraph * gf  = ggml_new_graph_custom(ctx, 16, false);
                    ggml_build_forward_expand(gf, out);
                    ggml_backend_sched_reset(sched_fresh);
                    ggml_backend_sched_set_tensor_backend(sched_fresh, a, cpu);
                    ggml_backend_sched_set_tensor_backend(sched_fresh, out, cpu);
                    set_limit(budget_bytes);
                    const bool r = ggml_backend_sched_reserve(sched_fresh, gf);
                    ggml_free(ctx);
                    return r;
                };

                // 5a. Fresh backend + CPU-only graph under 512 B budget (< 1 KiB RMS): must succeed with 0 scratch.
                if (!reserve_cpu_only(512)) {
                    std::fprintf(stderr, "graph_reserve_prealloc: CPU-only graph failed on fresh Vulkan backend under 512 B budget\n");
                    ok = false;
                } else {
                    size_t sx = 0, sy = 0, ssk = 0, srms = 0;
                    get_sizes(vk_fresh, &sx, &sy, &ssk, &srms);
                    if (sx != 0 || sy != 0 || ssk != 0 || srms != 0) {
                        std::fprintf(stderr, "graph_reserve_prealloc: CPU-only graph allocated scratch (x=%zu y=%zu sk=%zu rms=%zu)\n",
                                     sx, sy, ssk, srms);
                        ok = false;
                    }
                }

                // 5b. Fresh backend + Vulkan softmax with budget == alloc_64k + alloc_64k (no room for RMS):
                //     must fail with exact deficit == alloc_rms (including RMS driver granularity).
                if (ok) {
                    ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                    ggml_context * ctx = ggml_init(p);
                    ggml_cgraph * gf = build_large_softmax(ctx, 256);
                    set_limit(alloc_64k + alloc_64k);
                    const bool reserved = ggml_backend_sched_reserve(sched_fresh, gf);
                    const auto info = ggml_backend_sched_get_reserve_failure_info(sched_fresh);
                    struct ggml_backend_alloc_failure_info vk_fail = {};
                    const bool has_vk_fail = get_fail(vk_fresh, &vk_fail);
                    if (reserved ||
                        info.kind != GGML_BACKEND_SCHED_RESERVE_FAIL_SCRATCH ||
                        !info.is_memory_pressure || !info.has_deficit ||
                        info.deficit_bytes != alloc_rms ||
                        !has_vk_fail || !vk_fail.has_deficit || vk_fail.deficit_bytes != alloc_rms) {
                        std::fprintf(stderr,
                            "graph_reserve_prealloc: fresh backend RMS granularity deficit mismatch (reserved=%d sched_def=%zu vk_def=%zu expected=%zu)\n",
                            int(reserved), info.deficit_bytes, vk_fail.deficit_bytes, alloc_rms);
                        ok = false;
                    }
                    ggml_free(ctx);
                }

                // 5c. Hold and release behavior across empty split lists:
                //     reserve Vulkan graph -> pool_hold=true + CPU-only keeps scratch ->
                //     pool_hold=false + CPU-only releases all scratch (including RMS).
                if (ok) {
                    ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                    ggml_context * ctx = ggml_init(p);
                    ggml_cgraph * gf = build_large_softmax(ctx, 256);
                    set_limit(0);
                    ok = ggml_backend_sched_reserve(sched_fresh, gf);
                    ggml_free(ctx);
                }
                if (ok) {
                    pool_hold(vk_fresh, true);
                    if (!reserve_cpu_only(512)) {
                        std::fprintf(stderr, "graph_reserve_prealloc: pool_hold CPU-only reserve failed\n");
                        ok = false;
                    } else {
                        size_t sx = 0, sy = 0, ssk = 0, srms = 0;
                        get_sizes(vk_fresh, &sx, &sy, &ssk, &srms);
                        if (sx != sz_64k || sy != sz_64k || srms == 0) {
                            std::fprintf(stderr, "graph_reserve_prealloc: pool_hold dropped scratch on empty split (x=%zu y=%zu rms=%zu)\n",
                                         sx, sy, srms);
                            ok = false;
                        }
                    }
                    pool_hold(vk_fresh, false);
                }
                if (ok) {
                    if (!reserve_cpu_only(512)) {
                        std::fprintf(stderr, "graph_reserve_prealloc: release CPU-only reserve failed\n");
                        ok = false;
                    } else {
                        size_t sx = 0, sy = 0, ssk = 0, srms = 0;
                        get_sizes(vk_fresh, &sx, &sy, &ssk, &srms);
                        if (sx != 0 || sy != 0 || ssk != 0 || srms != 0) {
                            std::fprintf(stderr, "graph_reserve_prealloc: empty split without pool_hold kept scratch (x=%zu y=%zu sk=%zu rms=%zu)\n",
                                         sx, sy, ssk, srms);
                            ok = false;
                        }
                    }
                }
                ggml_backend_sched_free(sched_fresh);
            }
            ggml_backend_free(vk_fresh);
        }
    }

    // 6. Unbound-tensor sizing (pointer-overflow clean) for LIGHTNING_INDEXER_SELECT (tiled
    //    nested Top-K) plus multi-slice MUL_MAT and FLASH_ATTN_EXT row ranges.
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

        // 6a. Unconstrained reserve first to capture exact nested Top-K scratch size and verify
        //     alloc_graph + compute with zero additional scratch growth.
        size_t idx_sx = 0;
        {
            set_limit(0);
            ggml_init_params p { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_cgraph * gf = build_indexer_select(ctx);
            if (!ggml_backend_sched_reserve(sched, gf)) {
                std::fprintf(stderr, "graph_reserve_prealloc: unconstrained indexer reserve failed\n");
                ok = false;
            } else {
                size_t sx0 = 0, sy0 = 0, ssk0 = 0, srms0 = 0;
                get_sizes(vk, &sx0, &sy0, &ssk0, &srms0);
                idx_sx = sx0;
                if (sx0 == 0) {
                    std::fprintf(stderr, "graph_reserve_prealloc: indexer reserve left prealloc_x=0\n");
                    ok = false;
                } else if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                    std::fprintf(stderr, "graph_reserve_prealloc: indexer alloc_graph failed\n");
                    ok = false;
                } else {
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
                    size_t sx1 = 0, sy1 = 0, ssk1 = 0, srms1 = 0;
                    get_sizes(vk, &sx1, &sy1, &ssk1, &srms1);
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

        // 6b. Shrink to 0 (keeping RMS held), then test tight budget (4096 B < idx_sx) before compute.
        if (ok) {
            {
                ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
                ggml_tensor * out = ggml_soft_max(ctx, a);
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
                ggml_build_forward_expand(gf, out);
                set_limit(0);
                ok = ggml_backend_sched_reserve(sched, gf);
                ggml_free(ctx);
            }
            if (ok) {
                const size_t alloc_idx = get_alloc_size(vk, idx_sx);
                const size_t idx_budget = alloc_idx > 4096 ? 4096 : (alloc_idx / 2);
                const size_t expected_def = alloc_idx - idx_budget;
                ggml_init_params p { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_cgraph * gf = build_indexer_select(ctx);
                set_limit(idx_budget);
                const bool reserved = ggml_backend_sched_reserve(sched, gf);
                const auto info = ggml_backend_sched_get_reserve_failure_info(sched);
                struct ggml_backend_alloc_failure_info vk_fail = {};
                const bool has_vk_fail = get_fail(vk, &vk_fail);
                if (reserved ||
                    info.kind != GGML_BACKEND_SCHED_RESERVE_FAIL_SCRATCH ||
                    !info.is_memory_pressure || !info.has_deficit || info.deficit_bytes != expected_def ||
                    !has_vk_fail || !vk_fail.has_deficit || vk_fail.deficit_bytes != expected_def) {
                    std::fprintf(stderr,
                        "graph_reserve_prealloc: indexer tight limit exact deficit mismatch (reserved=%d sched_def=%zu vk_def=%zu expected=%zu)\n",
                        int(reserved), info.deficit_bytes, vk_fail.deficit_bytes, expected_def);
                    ok = false;
                }
                ggml_free(ctx);
            }
        }

        // 6c. Multi-slice MUL_MAT (can_slice_n) and FLASH_ATTN_EXT (query row ranges) on unbound
        //     tensors: verifies ggml_vk_row_range preserves null data across r0 > 0 without UB.
        if (ok) {
            set_limit(0);
            const uint64_t prev_flops = set_max_flops(vk, 1000000ULL);
            struct flops_guard {
                ggml_backend_t   backend;
                set_max_flops_fn fn;
                uint64_t         prev;
                ~flops_guard() {
                    if (prev > 0) {
                        (void) fn(backend, prev);
                    }
                }
            } fguard{ vk, set_max_flops, prev_flops };

            {
                ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
                ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
                ggml_tensor * out = ggml_mul_mat(ctx, a, b);
                ggml_cgraph * gf  = ggml_new_graph_custom(ctx, 16, false);
                ggml_build_forward_expand(gf, out);
                if (!ggml_backend_sched_reserve(sched, gf)) {
                    std::fprintf(stderr, "graph_reserve_prealloc: multi-slice unbound MUL_MAT reserve failed\n");
                    ok = false;
                }
                ggml_free(ctx);
            }
            if (ok) {
                ggml_init_params p { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 128, 2);
                ggml_tensor * k    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 256, 2);
                ggml_tensor * v    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 256, 2);
                ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 128);
                ggml_tensor * out  = ggml_flash_attn_ext(ctx, q, k, v, mask, 0.125f, 0.0f, 0.0f);
                ggml_cgraph * gf   = ggml_new_graph_custom(ctx, 32, false);
                ggml_build_forward_expand(gf, out);
                if (!ggml_backend_sched_reserve(sched, gf)) {
                    std::fprintf(stderr, "graph_reserve_prealloc: multi-slice unbound FLASH_ATTN_EXT reserve failed\n");
                    ok = false;
                }
                ggml_free(ctx);
            }
        }
    }

    // 7. Top-K double-buffer per-binding vs total allocation limit boundary and shared-X binding
    //    ranges for sibling ops (ARGSORT, SOFT_MAX, non-contiguous MUL_MAT_VEC & MUL_MAT_VEC_ID).
    if (ok) {
        set_limit(0);
        set_max_range(0);
        auto build_topk = [](ggml_context * ctx) -> ggml_cgraph * {
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 128);
            ggml_tensor * out = ggml_top_k(ctx, a, 8);
            ggml_cgraph * gf  = ggml_new_graph_custom(ctx, 16, false);
            ggml_build_forward_expand(gf, out);
            return gf;
        };

        size_t sx_topk = 0;
        {
            ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_cgraph * gf = build_topk(ctx);
            if (!ggml_backend_sched_reserve(sched, gf)) {
                std::fprintf(stderr, "graph_reserve_prealloc: unconstrained Top-K reserve failed\n");
                ok = false;
            } else {
                size_t sy = 0, ssk = 0, srms = 0;
                get_sizes(vk, &sx_topk, &sy, &ssk, &srms);
                if (sx_topk == 0 || (sx_topk % 2) != 0) {
                    std::fprintf(stderr, "graph_reserve_prealloc: unexpected Top-K prealloc_x=%zu\n", sx_topk);
                    ok = false;
                }
            }
            ggml_free(ctx);
        }

        if (ok) {
            const size_t dbl_sz    = sx_topk / 2;
            const size_t eff_range = dbl_sz + dbl_sz / 2; // dbl_sz < eff_range < sx_topk

            // 7a. Shrink scratch to 0, then reserve + compute Top-K under eff_range:
            //     must admit 2 * dbl_sz total while binding only dbl_sz per descriptor.
            {
                ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
                ggml_tensor * out = ggml_soft_max(ctx, a);
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
                ggml_build_forward_expand(gf, out);
                ok = ggml_backend_sched_reserve(sched, gf);
                ggml_free(ctx);
            }
            if (ok) {
                set_max_range(eff_range);
                (void) track_x_bind(vk, true);
                ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_cgraph * gf = build_topk(ctx);
                if (!ggml_backend_sched_reserve(sched, gf)) {
                    std::fprintf(stderr, "graph_reserve_prealloc: Top-K double buffer rejected at range=%zu (half=%zu total=%zu)\n",
                                 eff_range, dbl_sz, sx_topk);
                    ok = false;
                } else if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                    std::fprintf(stderr, "graph_reserve_prealloc: Top-K alloc_graph failed\n");
                    ok = false;
                } else {
                    fill_allocated_leaves(ctx);
                    const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
                    const uint64_t max_bind = track_x_bind(vk, false);
                    size_t sx = 0, sy = 0, ssk = 0, srms = 0;
                    get_sizes(vk, &sx, &sy, &ssk, &srms);
                    if (st != GGML_STATUS_SUCCESS || sx != sx_topk || max_bind != dbl_sz) {
                        std::fprintf(stderr,
                            "graph_reserve_prealloc: Top-K compute/bind mismatch (st=%d sx=%zu max_bind=%llu expected_bind=%zu)\n",
                            int(st), sx, (unsigned long long) max_bind, dbl_sz);
                        ok = false;
                    }
                }
                ggml_free(ctx);
            }

            // 7b. Keep prealloc_x held at sx_topk (> eff_range) and verify other users of shared X
            //     bind only their required range (<= eff_range, strictly < sx_topk).
            if (ok) {
                pool_hold(vk, true);
                auto verify_shared_x_op = [&](const char * label, size_t expected_exact_bind,
                                              const std::function<ggml_cgraph *(ggml_context *)> & build_fn) -> bool {
                    ggml_init_params p { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true };
                    ggml_context * ctx = ggml_init(p);
                    ggml_cgraph * gf = build_fn(ctx);
                    (void) track_x_bind(vk, true);
                    bool step_ok = true;
                    if (!ggml_backend_sched_reserve(sched, gf)) {
                        std::fprintf(stderr, "graph_reserve_prealloc: shared-X %s reserve failed\n", label);
                        step_ok = false;
                    } else if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                        std::fprintf(stderr, "graph_reserve_prealloc: shared-X %s alloc_graph failed\n", label);
                        step_ok = false;
                    } else {
                        fill_allocated_leaves(ctx, 0);
                        const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
                        const uint64_t max_bind = track_x_bind(vk, false);
                        size_t sx = 0, sy = 0, ssk = 0, srms = 0;
                        get_sizes(vk, &sx, &sy, &ssk, &srms);
                        const bool range_ok = (expected_exact_bind > 0)
                            ? (max_bind == expected_exact_bind)
                            : (max_bind > 0 && max_bind <= eff_range && max_bind < sx_topk);
                        if (st != GGML_STATUS_SUCCESS || sx != sx_topk || !range_ok) {
                            std::fprintf(stderr,
                                "graph_reserve_prealloc: shared-X %s bound wrong range (st=%d sx=%zu max_bind=%llu expected=%zu limit=%zu)\n",
                                label, int(st), sx, (unsigned long long) max_bind, expected_exact_bind, eff_range);
                            step_ok = false;
                        }
                    }
                    (void) track_x_bind(vk, false);
                    ggml_free(ctx);
                    return step_ok;
                };

                ok = ok && verify_shared_x_op("argsort_large", size_t(2048) * 4 * 2 * sizeof(int),
                    [](ggml_context * ctx) {
                        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
                        ggml_tensor * out = ggml_argsort(ctx, a, GGML_SORT_ORDER_DESC);
                        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
                        ggml_build_forward_expand(gf, out);
                        return gf;
                    });
                ok = ok && verify_shared_x_op("soft_max_large", size_t(64) * 16 * sizeof(float),
                    [](ggml_context * ctx) {
                        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32768, 16);
                        ggml_tensor * out = ggml_soft_max(ctx, a);
                        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
                        ggml_build_forward_expand(gf, out);
                        return gf;
                    });
                ok = ok && verify_shared_x_op("mul_mat_vec_nc", 0,
                    [](ggml_context * ctx) {
                        ggml_tensor * a_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, 32);
                        ggml_tensor * a_raw = ggml_scale(ctx, a_in, 1.0f);
                        ggml_tensor * a     = ggml_view_2d(ctx, a_raw, 64, 32, 80 * sizeof(float), 0);
                        ggml_tensor * b     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
                        ggml_tensor * out   = ggml_mul_mat(ctx, a, b);
                        ggml_cgraph * gf    = ggml_new_graph_custom(ctx, 16, false);
                        ggml_build_forward_expand(gf, out);
                        return gf;
                    });
                ok = ok && verify_shared_x_op("mul_mat_vec_id_nc", 0,
                    [](ggml_context * ctx) {
                        ggml_tensor * a_in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 80, 32, 2);
                        ggml_tensor * a_raw = ggml_scale(ctx, a_in, 1.0f);
                        ggml_tensor * a     = ggml_view_3d(ctx, a_raw, 64, 32, 2, 80 * sizeof(float), 80 * 32 * sizeof(float), 0);
                        ggml_tensor * b     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 1);
                        ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
                        ggml_tensor * out   = ggml_mul_mat_id(ctx, a, b, ids);
                        ggml_cgraph * gf    = ggml_new_graph_custom(ctx, 16, false);
                        ggml_build_forward_expand(gf, out);
                        return gf;
                    });
                ok = ok && verify_shared_x_op("mul_mat_nc", 0,
                    [](ggml_context * ctx) {
                        ggml_tensor * a_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, 32);
                        ggml_tensor * a_raw = ggml_scale(ctx, a_in, 1.0f);
                        ggml_tensor * a     = ggml_view_2d(ctx, a_raw, 64, 32, 80 * sizeof(float), 0);
                        ggml_tensor * b     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
                        ggml_tensor * out   = ggml_mul_mat(ctx, a, b);
                        ggml_cgraph * gf    = ggml_new_graph_custom(ctx, 16, false);
                        ggml_build_forward_expand(gf, out);
                        return gf;
                    });
                pool_hold(vk, false);
            }

            // 7c. Reject boundaries: Top-K single half > eff_range, and single-binding SOFT_MAX > eff_range,
            //     must both report non-memory-pressure cap failure (has_deficit=false).
            if (ok) {
                set_max_range(dbl_sz - 1);
                ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_cgraph * gf = build_topk(ctx);
                const bool reserved = ggml_backend_sched_reserve(sched, gf);
                const auto info = ggml_backend_sched_get_reserve_failure_info(sched);
                struct ggml_backend_alloc_failure_info vk_fail = {};
                const bool has_vk_fail = get_fail(vk, &vk_fail);
                if (reserved ||
                    info.kind != GGML_BACKEND_SCHED_RESERVE_FAIL_SCRATCH ||
                    info.is_memory_pressure || info.has_deficit || info.deficit_bytes != 0 ||
                    !has_vk_fail || vk_fail.is_memory_pressure || vk_fail.has_deficit) {
                    std::fprintf(stderr,
                        "graph_reserve_prealloc: Top-K half > range expected non-OOM cap failure (reserved=%d kind=%d mp=%d has_def=%d)\n",
                        int(reserved), int(info.kind), int(info.is_memory_pressure), int(info.has_deficit));
                    ok = false;
                }
                ggml_free(ctx);
            }
            if (ok) {
                set_max_range(eff_range);
                const int64_t big_rows = int64_t((eff_range / (64 * sizeof(float))) + 64);
                ggml_init_params p { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_cgraph * gf = build_large_softmax(ctx, big_rows);
                const bool reserved = ggml_backend_sched_reserve(sched, gf);
                const auto info = ggml_backend_sched_get_reserve_failure_info(sched);
                struct ggml_backend_alloc_failure_info vk_fail = {};
                const bool has_vk_fail = get_fail(vk, &vk_fail);
                if (reserved ||
                    info.kind != GGML_BACKEND_SCHED_RESERVE_FAIL_SCRATCH ||
                    info.is_memory_pressure || info.has_deficit || info.deficit_bytes != 0 ||
                    !has_vk_fail || vk_fail.is_memory_pressure || vk_fail.has_deficit) {
                    std::fprintf(stderr,
                        "graph_reserve_prealloc: single-binding softmax > range expected non-OOM cap failure (reserved=%d kind=%d mp=%d has_def=%d)\n",
                        int(reserved), int(info.kind), int(info.is_memory_pressure), int(info.has_deficit));
                    ok = false;
                }
                ggml_free(ctx);
            }
            set_max_range(0);
        }
    }

    set_limit(0);
    set_max_range(0);
    ggml_backend_sched_free(sched);
    if (ok) {
        std::printf("  PASS %-32s\n", "graph_reserve_prealloc");
    }
    return ok;
}

} // namespace

int main() {
    if (!test_sync_staging_chunking_unit() || !test_vulkan_prealloc_admission_unit()) {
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

    // 0c. Production BF16 coopmat selection / extension request and null vk::Device teardown safety
    {
        bool caps_ok = true;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(vk_dev);
        using destroy_null_fn = bool (*)();
        using configure_cm_fn = bool (*)(bool, bool, bool, bool, bool, bool, bool *, bool *, int *, int *);
        auto destroy_null = reinterpret_cast<destroy_null_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_destroy_uninitialized_device"));
        auto configure_cm = reinterpret_cast<configure_cm_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_vk_test_configure_coopmat_and_extensions"));
        if (!destroy_null || !configure_cm) {
            std::fprintf(stderr, "Vulkan coopmat/dtor test hooks missing\n");
            caps_ok = false;
        } else {
            if (!destroy_null()) {
                std::fprintf(stderr, "failed device creation must clear the cached device and propagate the error\n");
                caps_ok = false;
            }

            bool cm_sup = false, bf16_sup = false;
            int bf16_ext = -1, cm_ext = -1;

            // Case 1: Driver reports matching BF16 coopmat shape without advertising VK_KHR_shader_bfloat16
            // (override unset): must keep coopmat_bf16_support false and omit VK_KHR_shader_bfloat16.
            const bool bf16_compiled = configure_cm(
                /*coopmat_support=*/true, /*bfloat16_support=*/false, /*shader_bf16_coopmat_feature=*/false,
                /*disable_bf16_env=*/false, /*include_f16_f32=*/true, /*include_bf16_f32=*/true,
                &cm_sup, &bf16_sup, &bf16_ext, &cm_ext);
            if (!cm_sup || bf16_sup || bf16_ext != 0 || cm_ext != 1) {
                std::fprintf(stderr,
                    "coopmat_bf16 Case 1 failed: cm_sup=%d bf16_sup=%d bf16_ext=%d cm_ext=%d\n",
                    int(cm_sup), int(bf16_sup), bf16_ext, cm_ext);
                caps_ok = false;
            }

            // Case 2: Extension advertised, but shaderBFloat16CooperativeMatrix is false:
            // coopmat_bf16_support stays false while VK_KHR_shader_bfloat16 is requested once.
            configure_cm(
                true, true, false, false, true, true,
                &cm_sup, &bf16_sup, &bf16_ext, &cm_ext);
            if (!cm_sup || bf16_sup || bf16_ext != 1 || cm_ext != 1) {
                std::fprintf(stderr,
                    "coopmat_bf16 Case 2 failed: cm_sup=%d bf16_sup=%d bf16_ext=%d cm_ext=%d\n",
                    int(cm_sup), int(bf16_sup), bf16_ext, cm_ext);
                caps_ok = false;
            }

            // Case 3: Extension advertised + shaderBFloat16CooperativeMatrix true + matching BF16 shape:
            // coopmat_bf16_support is enabled (when compiled with bf16 glslc support) and extension is pushed ONCE.
            configure_cm(
                true, true, true, false, true, true,
                &cm_sup, &bf16_sup, &bf16_ext, &cm_ext);
            if (!cm_sup || bf16_sup != bf16_compiled || bf16_ext != 1 || cm_ext != 1) {
                std::fprintf(stderr,
                    "coopmat_bf16 Case 3 failed: compiled=%d cm_sup=%d bf16_sup=%d bf16_ext=%d cm_ext=%d\n",
                    int(bf16_compiled), int(cm_sup), int(bf16_sup), bf16_ext, cm_ext);
                caps_ok = false;
            }

            // Case 4: Only BF16 shape without F32-acc F16 shape disables matrix cores cleanly.
            configure_cm(
                true, true, true, false, false, true,
                &cm_sup, &bf16_sup, &bf16_ext, &cm_ext);
            if (cm_sup || bf16_sup || bf16_ext != 1 || cm_ext != 0) {
                std::fprintf(stderr,
                    "coopmat_bf16 Case 4 failed: cm_sup=%d bf16_sup=%d bf16_ext=%d cm_ext=%d\n",
                    int(cm_sup), int(bf16_sup), bf16_ext, cm_ext);
                caps_ok = false;
            }

            // Case 5: GGML_VK_DISABLE_BFLOAT16 suppresses BF16 even with matching shapes and features.
            configure_cm(
                true, true, true, true, true, true,
                &cm_sup, &bf16_sup, &bf16_ext, &cm_ext);
            if (!cm_sup || bf16_sup || bf16_ext != 0 || cm_ext != 1) {
                std::fprintf(stderr,
                    "coopmat_bf16 Case 5 failed: cm_sup=%d bf16_sup=%d bf16_ext=%d cm_ext=%d\n",
                    int(cm_sup), int(bf16_sup), bf16_ext, cm_ext);
                caps_ok = false;
            }
        }
        if (caps_ok) {
            std::printf("  PASS %-32s\n", "coopmat_bf16_and_null_device_dtor");
        }
        ok = ok && caps_ok;
    }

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
