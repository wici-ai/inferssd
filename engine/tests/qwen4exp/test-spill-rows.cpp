#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "llama-attn-spill.h"
#include "llama-kv-working-set.h"
#ifdef TEST_CUDA_GATHER
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

// A hole in the cache and an incomplete final pool must preserve row order, both heads,
// asymmetric K/V head widths, and exact mask values while skipping both -inf and NaN entries
// to match sparse Flash Attention backends. Every unused output position is masked even on reuse.
static bool check_rows(int dim_k, int dim_v) {
    constexpr int heads = 2, cells = 513, max_visible = 4;
    ggml_context * ctx = ggml_init({4*1024*1024, nullptr, false});
    ggml_context * storage = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
    auto * k = ggml_new_tensor_3d(storage, GGML_TYPE_F16, dim_k, heads, cells);
    auto * v = ggml_new_tensor_3d(storage, GGML_TYPE_F16, dim_v, heads, cells);
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(storage, ggml_backend_cpu_buffer_type());
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cells);
    auto * source_mask = static_cast<ggml_fp16_t *>(mask->data);
    for (int i = 0; i < cells*dim_k*heads; ++i) {
        static_cast<ggml_fp16_t *>(k->data)[i] = ggml_fp32_to_fp16(float(10 + i));
    }
    for (int i = 0; i < cells*dim_v*heads; ++i) {
        static_cast<ggml_fp16_t *>(v->data)[i] = ggml_fp32_to_fp16(float(-10 - i));
    }
    bool ok = !llm_build_spilled_kv_rows(ctx, max_visible, k, v, mask); // resident
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    ok &= !llm_build_spilled_kv_rows(ctx, 0, k, v, mask);              // dense attention
    ok &= !llm_build_spilled_kv_rows(ctx, cells, k, v, mask);          // no transfer savings
    auto * multi_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cells, 2);
    ok &= !llm_build_spilled_kv_rows(ctx, max_visible, k, v, multi_mask);
    auto * packed = llm_build_spilled_kv_rows(ctx, max_visible, k, v, mask);
    GGML_ASSERT(packed);
    const int64_t capacity = k->ne[2];
    ok &= packed->type == GGML_TYPE_I8 &&
          k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && mask->type == GGML_TYPE_F16 &&
          capacity == GGML_PAD(int64_t(max_visible), GGML_FLASH_ATTN_KQ_STRIDE) &&
          capacity < cells &&
          capacity % GGML_FLASH_ATTN_KQ_STRIDE == 0 &&
          k->view_offs % LLAMA_SPILLED_KV_ALIGN == 0 &&
          v->view_offs % LLAMA_SPILLED_KV_ALIGN == 0 &&
          mask->view_offs % LLAMA_SPILLED_KV_ALIGN == 0;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, packed);
    const auto hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    const auto nan_h  = ggml_fp32_to_fp16(std::numeric_limits<float>::quiet_NaN());
    for (const std::vector<int> & visible : std::vector<std::vector<int>>{{0, 3, 4, cells - 1}, {4, cells - 1}, {}}) {
        std::fill_n(source_mask, cells, hidden);
        source_mask[1] = nan_h;
        source_mask[6] = nan_h;
        for (int i : visible) {
            source_mask[i] = ggml_fp32_to_fp16(-0.25f*i);
        }
        if (ggml_graph_compute_with_ctx(ctx, graph, 4) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        for (int64_t i = 0; i < capacity; ++i) {
            const bool live = size_t(i) < visible.size();
            ok &= static_cast<ggml_fp16_t *>(mask->data)[i] == (live ? source_mask[visible[i]] : hidden);
            for (int j = 0; j < dim_k*heads; ++j) {
                const float key = live ? float(10 + visible[i]*dim_k*heads + j) : 0.0f;
                ok &= static_cast<ggml_fp16_t *>(k->data)[i*dim_k*heads + j] == ggml_fp32_to_fp16(key);
            }
            for (int j = 0; j < dim_v*heads; ++j) {
                const float val = live ? float(-10 - (visible[i]*dim_v*heads + j)) : 0.0f;
                ok &= static_cast<ggml_fp16_t *>(v->data)[i*dim_v*heads + j] == ggml_fp32_to_fp16(val);
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(storage);
    ggml_free(ctx);
    return ok;
}

// Compact capacity must eliminate the 2x sparse-min-kv zero-padding waste:
// e.g. n_kv_max=2051 -> capacity=2304 (< 4096, previously rejected because 4352 >= 4096),
// and n_kv_max=2048 -> capacity=2048 (zero wasted padding rows).
static bool check_compact_capacity() {
    bool ok = true;
    struct cap_case {
        int32_t n_kv_max;
        int64_t cells;
        int64_t want_cap;
    };
    for (const cap_case tc : { cap_case{2051, 4096, 2304}, cap_case{2048, 3072, 2048}, cap_case{300, 600, 512} }) {
        ggml_context * ctx = ggml_init({4*1024*1024, nullptr, false});
        ggml_context * storage = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
        auto * k = ggml_new_tensor_3d(storage, GGML_TYPE_F16, 32, 1, tc.cells);
        auto * v = ggml_new_tensor_3d(storage, GGML_TYPE_F16, 32, 1, tc.cells);
        auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(storage, ggml_backend_cpu_buffer_type());
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
        auto * sel = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tc.n_kv_max);
        auto * packed = llm_build_spilled_kv_rows(ctx, tc.n_kv_max, k, v, sel);
        ok &= packed != nullptr &&
              k->ne[2] == tc.want_cap &&
              v->ne[2] == tc.want_cap &&
              sel->ne[0] == tc.want_cap &&
              sel->type == GGML_TYPE_F16 &&
              k->ne[2] < ggml_flash_attn_sparse_min_kv(tc.n_kv_max);
        ggml_backend_buffer_free(buf);
        ggml_free(storage);
        ggml_free(ctx);
    }
    return ok;
}

static void fill_kv_tensor(ggml_tensor * t, int seed_offset) {
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    std::vector<float> f32(static_cast<size_t>(ne0 * nrows));
    for (int64_t i = 0; i < ne0 * nrows; ++i) {
        f32[static_cast<size_t>(i)] = 0.03f * float(((i + seed_offset) % 19) - 9);
    }
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(t->data, f32.data(), ggml_nbytes(t));
    } else if (t->type == GGML_TYPE_BF16) {
        auto * dst = static_cast<ggml_bf16_t *>(t->data);
        for (int64_t i = 0; i < ne0 * nrows; ++i) {
            dst[i] = ggml_fp32_to_bf16(f32[static_cast<size_t>(i)]);
        }
    } else {
        ggml_quantize_chunk(t->type, f32.data(), t->data, 0, nrows, ne0, nullptr);
    }
}

// Multi-threaded (nth=1 vs nth=4) packing across F16, BF16, F32, Q8_0, Q4_0 and mixed K/V types
// with both I32 sparse index and F16 dense mask selectors must produce byte-identical output.
static bool check_multithreaded_and_quantized_pack() {
    constexpr int64_t dk = 64, dv = 64, heads = 2, cells = 600, n_kv_max = 300;
    const std::pair<ggml_type, ggml_type> type_pairs[] = {
        { GGML_TYPE_F16,  GGML_TYPE_F16  },
        { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
        { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
        { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 },
        { GGML_TYPE_BF16, GGML_TYPE_BF16 },
        { GGML_TYPE_F32,  GGML_TYPE_F32  },
    };
    const auto hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    const auto keep   = ggml_fp32_to_fp16(0.0f);

    std::vector<int32_t> picks;
    for (int32_t idx = 599; idx >= 0; idx -= 3) {
        picks.push_back(idx); // 200 distinct unordered indices across [0..599]
    }
    std::vector<int32_t> sorted_picks = picks;
    std::sort(sorted_picks.begin(), sorted_picks.end());

    bool ok = true;
    for (const auto & tp : type_pairs) {
        for (int use_i32 = 0; use_i32 < 2; ++use_i32) {
            ggml_context * ctx = ggml_init({16*1024*1024, nullptr, false});
            ggml_context * storage = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
            auto * k_orig = ggml_new_tensor_3d(storage, tp.first,  dk, heads, cells);
            auto * v_orig = ggml_new_tensor_3d(storage, tp.second, dv, heads, cells);
            auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(storage, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
            fill_kv_tensor(k_orig, 13);
            fill_kv_tensor(v_orig, 71);

            ggml_tensor * sel_orig = use_i32
                ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv_max)
                : ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cells);
            if (use_i32) {
                auto * mi = static_cast<int32_t *>(sel_orig->data);
                std::fill_n(mi, n_kv_max, -1);
                for (size_t j = 0; j < picks.size(); ++j) {
                    mi[j] = picks[j];
                }
                mi[picks.size()] = static_cast<int32_t>(cells + 5); // out-of-range sentinel
            } else {
                auto * mf = static_cast<ggml_fp16_t *>(sel_orig->data);
                std::fill_n(mf, cells, hidden);
                for (int32_t idx : picks) {
                    mf[idx] = keep;
                }
            }

            ggml_tensor * kp = k_orig, * vp = v_orig, * mp = sel_orig;
            auto * packed = llm_build_spilled_kv_rows(ctx, n_kv_max, kp, vp, mp);
            ok &= packed != nullptr &&
                  kp->type == tp.first && vp->type == tp.second &&
                  kp->ne[2] == 512 && vp->ne[2] == 512 && mp->ne[0] == 512;
            if (!ok) {
                ggml_backend_buffer_free(buf);
                ggml_free(storage);
                ggml_free(ctx);
                return false;
            }

            auto * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, packed);

            const size_t nbytes = ggml_nbytes(packed);
            std::memset(packed->data, 0xA5, nbytes);
            ok &= ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS;
            std::vector<uint8_t> ref_bytes(nbytes);
            std::memcpy(ref_bytes.data(), packed->data, nbytes);

            std::memset(packed->data, 0x5A, nbytes);
            ok &= ggml_graph_compute_with_ctx(ctx, graph, 4) == GGML_STATUS_SUCCESS;
            ok &= std::memcmp(ref_bytes.data(), packed->data, nbytes) == 0;

            const size_t k_row_bytes = kp->nb[2];
            const size_t v_row_bytes = vp->nb[2];
            const auto * k_src = static_cast<const char *>(k_orig->data);
            const auto * v_src = static_cast<const char *>(v_orig->data);
            const auto * k_dst = static_cast<const char *>(kp->data);
            const auto * v_dst = static_cast<const char *>(vp->data);
            const auto * m_dst = static_cast<const ggml_fp16_t *>(mp->data);
            std::vector<uint8_t> zero_k(k_row_bytes, 0);
            std::vector<uint8_t> zero_v(v_row_bytes, 0);
            for (int64_t r = 0; r < kp->ne[2]; ++r) {
                if (static_cast<size_t>(r) < sorted_picks.size()) {
                    const size_t src_idx = static_cast<size_t>(sorted_picks[static_cast<size_t>(r)]);
                    ok &= std::memcmp(k_dst + size_t(r)*k_row_bytes, k_src + src_idx*k_orig->nb[2], k_row_bytes) == 0;
                    ok &= std::memcmp(v_dst + size_t(r)*v_row_bytes, v_src + src_idx*v_orig->nb[2], v_row_bytes) == 0;
                    ok &= m_dst[r] == keep;
                } else {
                    ok &= std::memcmp(k_dst + size_t(r)*k_row_bytes, zero_k.data(), k_row_bytes) == 0;
                    ok &= std::memcmp(v_dst + size_t(r)*v_row_bytes, zero_v.data(), v_row_bytes) == 0;
                    ok &= m_dst[r] == hidden;
                }
            }

            ggml_backend_buffer_free(buf);
            ggml_free(storage);
            ggml_free(ctx);
        }
    }
    return ok;
}

// Packing spilled sparse K/V/mask before permute + dense ggml_flash_attn_ext (n_kv_max=0) must
// match unpacked sparse ggml_flash_attn_ext across F16, Q8_0, and Q4_0 and both F16/I32 selectors.
static bool check_flash_attn_parity_case(ggml_type type_k, ggml_type type_v, bool use_i32) {
    constexpr int dim = 64, n_head = 4, n_head_kv = 2, cells = 512, n_kv_max = 16;
    ggml_context * ctx = ggml_init({16*1024*1024, nullptr, false});
    ggml_context * storage = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
    auto * k = ggml_new_tensor_3d(storage, type_k, dim, n_head_kv, cells);
    auto * v = ggml_new_tensor_3d(storage, type_v, dim, n_head_kv, cells);
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(storage, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);

    auto * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, n_head, 1);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, 1, 1, 1);
    auto * idxs = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_kv_max, 1, 1, 1);

    for (int i = 0; i < dim*n_head; ++i) {
        static_cast<float *>(q->data)[i] = 0.05f*float((i % 7) - 3);
    }
    fill_kv_tensor(k, 5);
    fill_kv_tensor(v, 29);

    const auto hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    auto * mdata = static_cast<ggml_fp16_t *>(mask->data);
    std::fill_n(mdata, cells, hidden);
    auto * idata = static_cast<int32_t *>(idxs->data);
    std::fill_n(idata, n_kv_max, -1);
    const int32_t picks[] = { 399, 0, 256, 7, 511, 33, 129, 64, 255 };
    for (size_t j = 0; j < sizeof(picks)/sizeof(picks[0]); ++j) {
        mdata[picks[j]] = ggml_fp32_to_fp16(0.0f);
        idata[j] = picks[j];
    }

    const float scale = 1.0f / std::sqrt(float(dim));
    auto * q_perm = ggml_permute(ctx, q, 0, 2, 1, 3);
    auto * fa_ref = ggml_flash_attn_ext(ctx, q_perm,
            ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(fa_ref, n_kv_max);
    ggml_flash_attn_ext_set_prec(fa_ref, GGML_PREC_F32);

    ggml_tensor * kp = k, * vp = v, * mp = use_i32 ? idxs : mask;
    auto * packed = llm_build_spilled_kv_rows(ctx, n_kv_max, kp, vp, mp);
    bool ok = packed != nullptr && kp->ne[2] == 256;
    if (ok) {
        // Dense FlashAttention (n_kv_max=0) over the compact packed K/V/mask, matching build_attn_mha.
        auto * fa_pack = ggml_flash_attn_ext(ctx, q_perm,
                ggml_permute(ctx, kp, 0, 2, 1, 3), ggml_permute(ctx, vp, 0, 2, 1, 3), mp, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(fa_pack, GGML_PREC_F32);

        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, fa_ref);
        ggml_build_forward_expand(graph, fa_pack);
        ok = ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS;
        if (ok) {
            const auto * ref  = static_cast<const float *>(fa_ref->data);
            const auto * pack = static_cast<const float *>(fa_pack->data);
            for (int64_t i = 0; i < ggml_nelements(fa_ref); ++i) {
                if (ref[i] != pack[i]) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok && ggml_graph_compute_with_ctx(ctx, graph, 4) == GGML_STATUS_SUCCESS) {
            const auto * ref  = static_cast<const float *>(fa_ref->data);
            const auto * pack = static_cast<const float *>(fa_pack->data);
            for (int64_t i = 0; i < ggml_nelements(fa_ref); ++i) {
                if (!(std::fabs(ref[i] - pack[i]) <= 1e-3f)) {
                    ok = false;
                    break;
                }
            }
        } else {
            ok = false;
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(storage);
    ggml_free(ctx);
    return ok;
}

static bool check_flash_attn_parity() {
    bool ok = true;
    ok &= check_flash_attn_parity_case(GGML_TYPE_F16,  GGML_TYPE_F16,  false);
    ok &= check_flash_attn_parity_case(GGML_TYPE_F16,  GGML_TYPE_F16,  true);
    ok &= check_flash_attn_parity_case(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false);
    ok &= check_flash_attn_parity_case(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true);
    ok &= check_flash_attn_parity_case(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, false);
    ok &= check_flash_attn_parity_case(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, true);
    return ok;
}

// Run the real planner and custom node with host buffers standing in for the
// device. The reference graph uses the original spill packer on every pass.
static bool gather_on_host(ggml_backend_t, const ggml_tensor * k, const ggml_tensor * v,
        ggml_tensor * hot_k, ggml_tensor * hot_v, ggml_tensor * out_k, ggml_tensor * out_v,
        ggml_tensor *, const int32_t * plan, int32_t count) {
    const int64_t padded = out_k->ne[2];
    auto gather = [&](const ggml_tensor * src, ggml_tensor * cache, ggml_tensor * dst) {
        const size_t bytes = src->nb[2];
        std::memset(dst->data, 0, ggml_nbytes(dst));
        for (int i = 0; i < count; ++i) {
            const int slot = plan[padded + i];
            GGML_ASSERT(slot >= 0 && slot < cache->ne[2]);
            auto * hit = static_cast<char *>(cache->data) + slot*bytes;
            if (plan[i] >= 0) {
                GGML_ASSERT(plan[i] < src->ne[2]);
                std::memcpy(hit, static_cast<const char *>(src->data) + plan[i]*bytes, bytes);
            }
            std::memcpy(static_cast<char *>(dst->data) + i*bytes, hit, bytes);
        }
    };
    gather(k, hot_k, out_k);
    gather(v, hot_v, out_v);
    return true;
}

static bool check_hot_rows(ggml_backend_t backend = nullptr) {
    auto gather = gather_on_host;
    auto host = ggml_backend_cpu_buffer_type();
    auto device = host;
    if (backend) {
        auto dev = ggml_backend_get_device(backend);
        device = ggml_backend_dev_buffer_type(dev);
        host = ggml_backend_dev_host_buffer_type(dev);
        gather = reinterpret_cast<ggml_kv_gather_fn>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), GGML_KV_GATHER_PROC));
        if (!gather || !host) {
            return false;
        }
    }
    constexpr int cells = 16384, top = 2048, tail = 3;
    constexpr int capacity = 2*top, padded = GGML_PAD(top + tail, GGML_FLASH_ATTN_KQ_STRIDE);
    ggml_context_ptr ctx(ggml_init({8*1024*1024, nullptr, false}));
    ggml_context_ptr storage(ggml_init({ggml_tensor_overhead()*2, nullptr, true}));
    auto * k = ggml_new_tensor_3d(storage.get(), GGML_TYPE_F16, 256, 2, cells);
    auto * v = ggml_dup_tensor(storage.get(), k);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(storage.get(), host));
    if (!buf || (backend && !gather(backend, k, v, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0))) {
        return false;
    }
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    for (int i = 0; i < ggml_nelements(k); ++i) {
        static_cast<uint16_t *>(k->data)[i] = uint16_t(i ^ (i >> 16));
        static_cast<uint16_t *>(v->data)[i] = uint16_t(~i ^ (i >> 16));
    }
    auto * sel = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, top + tail);
    auto * ids = static_cast<int32_t *>(sel->data);
    llama_kv_working_set ws(backend, gather, k, capacity, padded);
    ws.buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ws.ctx.get(), device));
    ggml_tensor * args[] = {k, v, sel};
    auto * mask = ggml_custom_4d(ctx.get(), GGML_TYPE_F16, padded, 1, 1, 1, args, 3,
                                 llama_kv_working_set::pack, 1, &ws);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, mask);
    auto * reference = llm_build_spilled_kv_rows(ctx.get(), top + tail, k, v, sel);
    GGML_ASSERT(reference);
    ggml_build_forward_expand(graph, reference);
    std::vector<uint8_t> bytes(ggml_nbytes(ws.out_k));
    auto equal_rows = [&](ggml_tensor * out, ggml_tensor * ref) {
        ggml_backend_tensor_get(out, bytes.data(), 0, bytes.size());
        return !std::memcmp(bytes.data(), ref->data, bytes.size());
    };
    auto check = [&]() {
        return ggml_graph_compute_with_ctx(ctx.get(), graph, 4) == GGML_STATUS_SUCCESS &&
               !std::memcmp(mask->data, sel->data, ggml_nbytes(mask)) &&
               equal_rows(ws.out_k, k) && equal_rows(ws.out_v, v);
    };

    // Reverse order, invalid sentinels, repeated row and an incomplete pool.
    for (int i = 0; i < top; ++i) {
        ids[i] = top - i - 1;
    }
    ids[top] = -1;
    ids[top + 1] = cells;
    ids[top + 2] = 0;
    if (!check() || ws.misses != top || !check() || ws.misses != top) {
        return false;
    }
    // Simultaneous hits that collide in the directory must be independently removable.
    ids[top] = 2*capacity + 1;
    if (!check() || ws.misses != top + 1) {
        return false;
    }
    auto * input = static_cast<uint16_t *>(mask->src[0]->data);
    input[0] ^= 1;
    ws.clock.invalidate(0);
    if (!check() || ws.misses != top + 2) {
        return false;
    }
    // Reuse some rows, pin hits near the end and force multiple CLOCK wraps.
    for (int step = 1; step < 24; ++step) {
        for (int i = 0; i < top + tail; ++i) {
            ids[i] = (step*1024 + i*3) % cells;
        }
        if (!check()) {
            return false;
        }
    }
    std::fill_n(ids, top + tail, -1);
    if (!check()) {
        return false;
    }
    ws.clock.clear();
    ids[0] = 0;
    const auto previous = ws.misses;
    return check() && ws.misses == previous + 1;
}

int main(int argc, char ** argv) {
#ifdef TEST_CUDA_GATHER
    if (argc == 2 && !std::strcmp(argv[1], "--cuda")) {
        ggml_backend_ptr backend(ggml_backend_cuda_init(0));
        return backend && check_hot_rows(backend.get()) ? 0 : 1;
    }
#else
    GGML_UNUSED(argv);
#endif
    if (argc != 1) {
        return 1;
    }
    if (!check_hot_rows()) {
        std::fprintf(stderr, "CLOCK gather differs from the original FP16 spill path\n");
        return 1;
    }
    if (!check_rows(3, 3) || !check_rows(4, 2)) {
        std::fprintf(stderr, "Qwen4 compact K/V or mask differs from the selected source rows\n");
        return 1;
    }
    if (!check_compact_capacity()) {
        std::fprintf(stderr, "Compact spilled KV capacity check failed\n");
        return 1;
    }
    if (!check_multithreaded_and_quantized_pack()) {
        std::fprintf(stderr, "Multi-threaded or quantized spilled KV packing check failed\n");
        return 1;
    }
    if (!check_flash_attn_parity()) {
        std::fprintf(stderr, "Packed sparse Flash Attention output differs from unpacked reference\n");
        return 1;
    }
    return 0;
}
