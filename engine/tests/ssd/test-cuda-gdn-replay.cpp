// GPU regression test for strict-F32 CUDA/HIP Gated Delta Net rollback replay kernel.
// Verifies 0-ULP bitwise parity against forward ggml_gated_delta_net across S_v={64,128},
// k_step={0,1,2,3,5,7}, conv rolling buffer replay, tiny plane copies, async overlap sync,
// and invalid-parameter rejection.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// Must match ggml_cuda_gdn_replay_params in engine/ggml/src/ggml-cuda/gated_delta_net.cuh.
struct gdn_replay_params {
    int32_t               n_layers;
    int32_t               n_seqs_replay;
    const int32_t *       h_cell_ids;
    const int32_t *       h_k_steps;
    int32_t               n_rs_seq;
    int32_t               S_v;
    int32_t               H_v;
    int32_t               H_k;
    int32_t               conv_cols;
    int32_t               conv_channels;
    float * const *       h_s_live;
    const float * const * h_s_prev;
    const float * const * h_kv_buf;
    const float * const * h_gb_buf;
    float * const *       h_r_live;
    const float * const * h_r_prev;
    const float * const * h_rx_buf;
    int32_t               n_tiny_tensors;
    int32_t               tiny_plane_stride;
    const uint32_t *      h_tiny_planes;
    void * const *        h_tiny_ptrs;
    const size_t *        h_tiny_row_bytes;
    int32_t               sync;
};

using gdn_replay_fn_t = bool (*)(ggml_backend_dev_t dev, const void * params);

struct prng {
    uint64_t state;
    explicit prng(uint64_t seed) : state(seed) {}
    float uniform(float lo, float hi) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const float u = (float) (uint32_t) (state >> 40) / (float) (1u << 24);
        return lo + u * (hi - lo);
    }
};

// Reference forward state after `k_step` steps via the backend's own ggml_gated_delta_net op.
std::vector<float> forward_gdn_state_gpu(
        ggml_backend_t backend,
        int32_t S_v, int32_t H_v, int32_t H_k, int32_t k_step,
        const std::vector<float> & s_init,
        const std::vector<float> & k_seq,   // [k_step, H_k, S_v]
        const std::vector<float> & v_seq,   // [k_step, H_v, S_v]
        const std::vector<float> & g_seq,   // [k_step, H_v]
        const std::vector<float> & b_seq) { // [k_step, H_v]
    if (k_step == 0) {
        return s_init;
    }
    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, k_step, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, k_step, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, k_step, 1);
    ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, k_step, 1);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, k_step, 1);
    ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v,    1);
    ggml_tensor * dst = ggml_gated_delta_net(ctx, q, k, v, g, b, s);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);

    std::vector<float> zeros_q(k_seq.size(), 0.0f);
    ggml_backend_tensor_set(q, zeros_q.data(), 0, zeros_q.size() * sizeof(float));
    ggml_backend_tensor_set(k, k_seq.data(),   0, k_seq.size()   * sizeof(float));
    ggml_backend_tensor_set(v, v_seq.data(),   0, v_seq.size()   * sizeof(float));
    ggml_backend_tensor_set(g, g_seq.data(),   0, g_seq.size()   * sizeof(float));
    ggml_backend_tensor_set(b, b_seq.data(),   0, b_seq.size()   * sizeof(float));
    ggml_backend_tensor_set(s, s_init.data(),  0, s_init.size()  * sizeof(float));

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    const size_t attn_elems  = (size_t) S_v * (size_t) H_v * (size_t) k_step;
    const size_t state_elems = (size_t) S_v * (size_t) S_v * (size_t) H_v;
    std::vector<float> out_state(state_elems);
    ggml_backend_tensor_get(dst, out_state.data(), attn_elems * sizeof(float), state_elems * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out_state;
}

void test_replay_case(
        ggml_backend_dev_t dev,
        ggml_backend_t backend,
        gdn_replay_fn_t replay_fn,
        int32_t S_v, int32_t H_v, int32_t H_k,
        int32_t n_layers, int32_t n_cells, int32_t n_rs_seq,
        const std::vector<int32_t> & cell_ids,
        const std::vector<int32_t> & k_steps,
        int32_t conv_cols, int32_t conv_channels,
        bool test_tiny, int32_t sync_flag, uint64_t seed) {
    prng rng(seed);
    const int32_t n_seqs_replay = (int32_t) cell_ids.size();
    const size_t  state_elems   = (size_t) S_v * (size_t) S_v * (size_t) H_v;
    const size_t  k_dim         = (size_t) H_k * (size_t) S_v;
    const size_t  v_dim         = (size_t) H_v * (size_t) S_v;
    const size_t  kv_dim        = k_dim + v_dim;
    const size_t  gb_dim        = (size_t) (2 * H_v);
    const size_t  r_cell_elems  = (size_t) conv_cols * (size_t) conv_channels;
    const bool    do_conv       = (conv_cols > 0 && conv_channels > 0);

    const size_t ctx_size = ggml_tensor_overhead() * (size_t) (n_layers * 8 + 8);
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    std::vector<ggml_tensor *> t_s_live(n_layers), t_s_prev(n_layers), t_kv_buf(n_layers), t_gb_buf(n_layers);
    std::vector<ggml_tensor *> t_r_live(n_layers, nullptr), t_r_prev(n_layers, nullptr), t_rx_buf(n_layers, nullptr);

    for (int l = 0; l < n_layers; ++l) {
        t_s_live[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, n_cells);
        t_s_prev[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, n_cells);
        t_kv_buf[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) kv_dim, n_rs_seq, n_cells);
        t_gb_buf[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) gb_dim, n_rs_seq, n_cells);
        if (do_conv) {
            t_r_live[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) r_cell_elems, n_cells);
            t_r_prev[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) r_cell_elems, n_cells);
            t_rx_buf[l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, conv_channels, n_rs_seq, n_cells);
        }
    }

    const int32_t tiny_planes_total = 3;
    const size_t  tiny_row_bytes[2] = { 64u, 37u }; // aligned uint4 path + unaligned byte path
    ggml_tensor * t_tiny[2]         = { nullptr, nullptr };
    if (test_tiny) {
        t_tiny[0] = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) tiny_row_bytes[0], (int64_t) n_cells * tiny_planes_total);
        t_tiny[1] = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) tiny_row_bytes[1], (int64_t) n_cells * tiny_planes_total);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);

    std::vector<std::vector<float>> h_s_prev(n_layers), h_kv(n_layers), h_gb(n_layers);
    std::vector<std::vector<float>> h_r_prev(n_layers), h_rx(n_layers);

    for (int l = 0; l < n_layers; ++l) {
        h_s_prev[l].resize((size_t) n_cells * state_elems);
        for (float & x : h_s_prev[l]) { x = rng.uniform(-0.5f, 0.5f); }
        std::vector<float> s_poison((size_t) n_cells * state_elems, -777.0f);

        h_kv[l].resize((size_t) n_cells * (size_t) n_rs_seq * kv_dim);
        for (float & x : h_kv[l]) { x = rng.uniform(-0.25f, 0.25f); }

        h_gb[l].resize((size_t) n_cells * (size_t) n_rs_seq * gb_dim);
        for (int c = 0; c < n_cells; ++c) {
            for (int t = 0; t < n_rs_seq; ++t) {
                float * gb_t = h_gb[l].data() + ((size_t) c * (size_t) n_rs_seq + (size_t) t) * gb_dim;
                for (int h = 0; h < H_v; ++h) {
                    gb_t[h]       = rng.uniform(-1.5f, -0.05f); // log decay g
                    gb_t[H_v + h] = rng.uniform(0.05f, 0.95f);  // beta
                }
            }
        }

        ggml_backend_tensor_set(t_s_live[l], s_poison.data(),    0, s_poison.size()    * sizeof(float));
        ggml_backend_tensor_set(t_s_prev[l], h_s_prev[l].data(), 0, h_s_prev[l].size() * sizeof(float));
        ggml_backend_tensor_set(t_kv_buf[l], h_kv[l].data(),     0, h_kv[l].size()     * sizeof(float));
        ggml_backend_tensor_set(t_gb_buf[l], h_gb[l].data(),     0, h_gb[l].size()     * sizeof(float));

        if (do_conv) {
            h_r_prev[l].resize((size_t) n_cells * r_cell_elems);
            for (float & x : h_r_prev[l]) { x = rng.uniform(-2.0f, 2.0f); }
            std::vector<float> r_poison((size_t) n_cells * r_cell_elems, -888.0f);

            h_rx[l].resize((size_t) n_cells * (size_t) n_rs_seq * (size_t) conv_channels);
            for (float & x : h_rx[l]) { x = rng.uniform(-2.0f, 2.0f); }

            ggml_backend_tensor_set(t_r_live[l], r_poison.data(),    0, r_poison.size()    * sizeof(float));
            ggml_backend_tensor_set(t_r_prev[l], h_r_prev[l].data(), 0, h_r_prev[l].size() * sizeof(float));
            ggml_backend_tensor_set(t_rx_buf[l], h_rx[l].data(),     0, h_rx[l].size()     * sizeof(float));
        }
    }

    std::vector<uint8_t> h_tiny[2];
    std::vector<uint32_t> tiny_planes(n_seqs_replay, 0u);
    if (test_tiny) {
        for (int i = 0; i < n_seqs_replay; ++i) {
            tiny_planes[i] = (uint32_t) (i % tiny_planes_total); // includes 0, 1, 2
        }
        for (int ti = 0; ti < 2; ++ti) {
            h_tiny[ti].resize((size_t) n_cells * (size_t) tiny_planes_total * tiny_row_bytes[ti]);
            for (size_t b = 0; b < h_tiny[ti].size(); ++b) {
                h_tiny[ti][b] = (uint8_t) ((b * 131u + (size_t) ti * 17u + 3u) & 0xffu);
            }
            ggml_backend_tensor_set(t_tiny[ti], h_tiny[ti].data(), 0, h_tiny[ti].size());
        }
    }

    std::vector<float *>       p_s_live(n_layers), p_r_live(n_layers, nullptr);
    std::vector<const float *> p_s_prev(n_layers), p_kv(n_layers), p_gb(n_layers);
    std::vector<const float *> p_r_prev(n_layers, nullptr), p_rx(n_layers, nullptr);
    for (int l = 0; l < n_layers; ++l) {
        p_s_live[l] = (float *)       t_s_live[l]->data;
        p_s_prev[l] = (const float *) t_s_prev[l]->data;
        p_kv[l]     = (const float *) t_kv_buf[l]->data;
        p_gb[l]     = (const float *) t_gb_buf[l]->data;
        if (do_conv) {
            p_r_live[l] = (float *)       t_r_live[l]->data;
            p_r_prev[l] = (const float *) t_r_prev[l]->data;
            p_rx[l]     = (const float *) t_rx_buf[l]->data;
        }
    }
    void * p_tiny[2] = { t_tiny[0] ? t_tiny[0]->data : nullptr, t_tiny[1] ? t_tiny[1]->data : nullptr };

    gdn_replay_params rp = {};
    rp.n_layers          = n_layers;
    rp.n_seqs_replay     = n_seqs_replay;
    rp.h_cell_ids        = cell_ids.data();
    rp.h_k_steps         = k_steps.data();
    rp.n_rs_seq          = n_rs_seq;
    rp.S_v               = S_v;
    rp.H_v               = H_v;
    rp.H_k               = H_k;
    rp.conv_cols         = conv_cols;
    rp.conv_channels     = conv_channels;
    rp.h_s_live          = p_s_live.data();
    rp.h_s_prev          = p_s_prev.data();
    rp.h_kv_buf          = p_kv.data();
    rp.h_gb_buf          = p_gb.data();
    rp.h_r_live          = do_conv ? p_r_live.data() : nullptr;
    rp.h_r_prev          = do_conv ? p_r_prev.data() : nullptr;
    rp.h_rx_buf          = do_conv ? p_rx.data()     : nullptr;
    rp.n_tiny_tensors    = test_tiny ? 2 : 0;
    rp.tiny_plane_stride = test_tiny ? n_cells : 0;
    rp.h_tiny_planes     = test_tiny ? tiny_planes.data() : nullptr;
    rp.h_tiny_ptrs       = test_tiny ? p_tiny : nullptr;
    rp.h_tiny_row_bytes  = test_tiny ? tiny_row_bytes : nullptr;
    rp.sync              = sync_flag;

    // Warm up backend stream registration via one forward GDN op before async test.
    if (sync_flag == 0) {
        std::vector<float> dummy_s(state_elems, 0.0f);
        std::vector<float> dummy_k(k_dim, 0.0f);
        std::vector<float> dummy_v(v_dim, 0.0f);
        std::vector<float> dummy_g(H_v, -0.5f);
        std::vector<float> dummy_b(H_v, 0.5f);
        (void) forward_gdn_state_gpu(backend, S_v, H_v, H_k, 1, dummy_s, dummy_k, dummy_v, dummy_g, dummy_b);
    }

    GGML_ASSERT(replay_fn(dev, &rp));

    // Read back immediately without explicit backend sync when sync_flag == 0
    // to exercise ggml_cuda_gdn_replay_sync_if_overlaps on tensor_get!
    for (int l = 0; l < n_layers; ++l) {
        std::vector<float> got_s((size_t) n_cells * state_elems);
        ggml_backend_tensor_get(t_s_live[l], got_s.data(), 0, got_s.size() * sizeof(float));

        for (int si = 0; si < n_seqs_replay; ++si) {
            const int cell   = cell_ids[si];
            const int k_step = k_steps[si];

            std::vector<float> s_init(
                h_s_prev[l].begin() + (ptrdiff_t) ((size_t) cell * state_elems),
                h_s_prev[l].begin() + (ptrdiff_t) (((size_t) cell + 1u) * state_elems));

            std::vector<float> k_seq((size_t) k_step * k_dim);
            std::vector<float> v_seq((size_t) k_step * v_dim);
            std::vector<float> g_seq((size_t) k_step * (size_t) H_v);
            std::vector<float> b_seq((size_t) k_step * (size_t) H_v);
            for (int t = 0; t < k_step; ++t) {
                const float * kv_t = h_kv[l].data() + ((size_t) cell * (size_t) n_rs_seq + (size_t) t) * kv_dim;
                const float * gb_t = h_gb[l].data() + ((size_t) cell * (size_t) n_rs_seq + (size_t) t) * gb_dim;
                std::memcpy(k_seq.data() + (size_t) t * k_dim, kv_t,         k_dim * sizeof(float));
                std::memcpy(v_seq.data() + (size_t) t * v_dim, kv_t + k_dim, v_dim * sizeof(float));
                std::memcpy(g_seq.data() + (size_t) t * (size_t) H_v, gb_t,         (size_t) H_v * sizeof(float));
                std::memcpy(b_seq.data() + (size_t) t * (size_t) H_v, gb_t + H_v,   (size_t) H_v * sizeof(float));
            }

            const auto ref_s = forward_gdn_state_gpu(backend, S_v, H_v, H_k, k_step, s_init, k_seq, v_seq, g_seq, b_seq);
            const float * got_cell = got_s.data() + (size_t) cell * state_elems;
            size_t diffs = 0;
            for (size_t i = 0; i < state_elems; ++i) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &got_cell[i], sizeof(a));
                std::memcpy(&b, &ref_s[i],    sizeof(b));
                if (a != b) {
                    if (diffs < 5) {
                        std::fprintf(stderr, "S_v=%d l=%d cell=%d k=%d idx=%zu mismatch: got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                            S_v, l, cell, k_step, i, got_cell[i], a, ref_s[i], b);
                    }
                    ++diffs;
                }
            }
            if (diffs > 0) {
                std::fprintf(stderr, "FAIL: S_v=%d l=%d cell=%d k=%d had %zu / %zu non-bitwise elements\n",
                    S_v, l, cell, k_step, diffs, state_elems);
                std::abort();
            }
        }

        if (do_conv) {
            std::vector<float> got_r((size_t) n_cells * r_cell_elems);
            ggml_backend_tensor_get(t_r_live[l], got_r.data(), 0, got_r.size() * sizeof(float));
            for (int si = 0; si < n_seqs_replay; ++si) {
                const int cell   = cell_ids[si];
                const int k_step = k_steps[si];
                for (int ch = 0; ch < conv_channels; ++ch) {
                    const float * got_ch = got_r.data() + (size_t) cell * r_cell_elems + (size_t) ch * (size_t) conv_cols;
                    const float * prev_ch = h_r_prev[l].data() + (size_t) cell * r_cell_elems + (size_t) ch * (size_t) conv_cols;
                    const float * rx_cell = h_rx[l].data() + (size_t) cell * (size_t) n_rs_seq * (size_t) conv_channels;
                    for (int j = 0; j < conv_cols; ++j) {
                        const int pos = k_step + j;
                        const float exp_v = (pos < conv_cols)
                            ? prev_ch[pos]
                            : rx_cell[(size_t) (pos - conv_cols) * (size_t) conv_channels + (size_t) ch];
                        uint32_t a = 0, b = 0;
                        std::memcpy(&a, &got_ch[j], sizeof(a));
                        std::memcpy(&b, &exp_v,     sizeof(b));
                        if (a != b) {
                            std::fprintf(stderr, "FAIL conv: l=%d cell=%d k=%d ch=%d j=%d got=%.9g exp=%.9g\n",
                                l, cell, k_step, ch, j, got_ch[j], exp_v);
                            std::abort();
                        }
                    }
                }
            }
        }
    }

    if (test_tiny) {
        for (int ti = 0; ti < 2; ++ti) {
            std::vector<uint8_t> got_tiny(h_tiny[ti].size());
            ggml_backend_tensor_get(t_tiny[ti], got_tiny.data(), 0, got_tiny.size());
            for (int si = 0; si < n_seqs_replay; ++si) {
                const int      cell  = cell_ids[si];
                const uint32_t plane = tiny_planes[si];
                const size_t   rb    = tiny_row_bytes[ti];
                const uint8_t * exp_row = h_tiny[ti].data() + ((size_t) cell + (size_t) plane * (size_t) n_cells) * rb;
                const uint8_t * got_row = got_tiny.data() + (size_t) cell * rb;
                if (std::memcmp(got_row, exp_row, rb) != 0) {
                    std::fprintf(stderr, "FAIL tiny[%d]: cell=%d plane=%u mismatch\n", ti, cell, plane);
                    std::abort();
                }
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void test_invalid_params(ggml_backend_dev_t dev, gdn_replay_fn_t replay_fn) {
    GGML_ASSERT(!replay_fn(nullptr, nullptr));
    GGML_ASSERT(!replay_fn(dev, nullptr));

    int32_t cell = 0;
    int32_t k    = 1;
    float dummy  = 0.0f;
    float * s_live_ptrs[1]       = { &dummy };
    const float * s_prev_ptrs[1] = { &dummy };
    const float * kv_ptrs[1]     = { &dummy };
    const float * gb_ptrs[1]     = { &dummy };

    gdn_replay_params base = {};
    base.n_layers      = 1;
    base.n_seqs_replay = 1;
    base.h_cell_ids    = &cell;
    base.h_k_steps     = &k;
    base.n_rs_seq      = 4;
    base.S_v           = 128;
    base.H_v           = 8;
    base.H_k           = 4;
    base.h_s_live      = s_live_ptrs;
    base.h_s_prev      = s_prev_ptrs;
    base.h_kv_buf      = kv_ptrs;
    base.h_gb_buf      = gb_ptrs;

    { auto p = base; p.n_layers = 0;       GGML_ASSERT(!replay_fn(dev, &p)); }
    { auto p = base; p.n_seqs_replay = 0;  GGML_ASSERT(!replay_fn(dev, &p)); }
    { auto p = base; p.S_v = 96;           GGML_ASSERT(!replay_fn(dev, &p)); }
    { auto p = base; p.H_v = 6; p.H_k = 4; GGML_ASSERT(!replay_fn(dev, &p)); }
    { int32_t bad_c = -1; auto p = base; p.h_cell_ids = &bad_c; GGML_ASSERT(!replay_fn(dev, &p)); }
    { int32_t bad_k = -1; auto p = base; p.h_k_steps  = &bad_k; GGML_ASSERT(!replay_fn(dev, &p)); }
    { int32_t bad_k =  5; auto p = base; p.h_k_steps  = &bad_k; GGML_ASSERT(!replay_fn(dev, &p)); }
    { auto p = base; p.h_kv_buf = nullptr; GGML_ASSERT(!replay_fn(dev, &p)); }
    { auto p = base; p.conv_cols = 3; p.conv_channels = 16; GGML_ASSERT(!replay_fn(dev, &p)); }
    { auto p = base; p.n_tiny_tensors = 1; GGML_ASSERT(!replay_fn(dev, &p)); }
}

} // namespace

int main() {
    ggml_backend_load_all();

    int tested = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto replay_fn = (gdn_replay_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gdn_replay_v1");
        if (!replay_fn) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        GGML_ASSERT(backend != nullptr);
        const char * name = ggml_backend_dev_name(dev);

        // 1. S_v = 128, sync=1, GQA H_v=8/H_k=4, 2 layers, 4 cells, k={0,1,3,7}, conv + tiny planes
        test_replay_case(dev, backend, replay_fn,
            /*S_v=*/128, /*H_v=*/8, /*H_k=*/4, /*n_layers=*/2, /*n_cells=*/4, /*n_rs_seq=*/8,
            /*cell_ids=*/{ 3, 0, 2, 1 }, /*k_steps=*/{ 0, 1, 3, 7 },
            /*conv_cols=*/4, /*conv_channels=*/259, /*test_tiny=*/true, /*sync_flag=*/1, 0x1001ULL);

        // 2. S_v = 128, sync=0 (async + overlap sync verification via ggml_backend_tensor_get)
        test_replay_case(dev, backend, replay_fn,
            /*S_v=*/128, /*H_v=*/4, /*H_k=*/2, /*n_layers=*/2, /*n_cells=*/3, /*n_rs_seq=*/6,
            /*cell_ids=*/{ 2, 0, 1 }, /*k_steps=*/{ 5, 0, 2 },
            /*conv_cols=*/3, /*conv_channels=*/128, /*test_tiny=*/true, /*sync_flag=*/0, 0x2002ULL);

        // 3. S_v = 64, sync=1, no conv / no tiny tensors
        test_replay_case(dev, backend, replay_fn,
            /*S_v=*/64, /*H_v=*/4, /*H_k=*/2, /*n_layers=*/2, /*n_cells=*/3, /*n_rs_seq=*/6,
            /*cell_ids=*/{ 1, 2, 0 }, /*k_steps=*/{ 0, 2, 5 },
            /*conv_cols=*/0, /*conv_channels=*/0, /*test_tiny=*/false, /*sync_flag=*/1, 0x3003ULL);

        // 4. Invalid parameter rejection
        test_invalid_params(dev, replay_fn);

        ggml_backend_free(backend);
        std::printf("[%s] PASS (GDN F32 replay: S_v=64/128 0-ULP bitwise parity, k=0..7, conv, tiny, async sync, validation)\n", name);
        ++tested;
    }

    if (tested == 0) {
        std::printf("SKIP: no CUDA/HIP device exposing ggml_backend_cuda_gdn_replay_v1\n");
        return 77;
    }
    return 0;
}
