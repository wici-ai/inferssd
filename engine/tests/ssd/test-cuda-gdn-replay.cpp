// GPU regression test for strict-F32 CUDA/HIP Gated Delta Net rollback replay kernel.
// Verifies 0-ULP bitwise parity against forward ggml_gated_delta_net across S_v={64,128},
// k_step=0..7, conv rolling buffer replay, tiny plane copies, two-backend stream
// isolation (including CUDA graph reuse), consecutive async overlap tracking (cell 1 -> cell 0),
// whole-buffer clear fencing, and invalid-parameter / duplicate-cell / tiny-stride rejection.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-gdn-replay.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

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
        const std::vector<float> & k_seq,
        const std::vector<float> & v_seq,
        const std::vector<float> & g_seq,
        const std::vector<float> & b_seq) {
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

void assert_bitwise_equal(const float * got, const float * ref, size_t n, const char * tag) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], sizeof(a));
        std::memcpy(&b, &ref[i], sizeof(b));
        if (a != b) {
            if (diffs < 5) {
                std::fprintf(stderr, "%s idx=%zu mismatch: got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                    tag, i, got[i], a, ref[i], b);
            }
            ++diffs;
        }
    }
    if (diffs > 0) {
        std::fprintf(stderr, "FAIL %s: %zu / %zu non-bitwise elements\n", tag, diffs, n);
        std::abort();
    }
}

void test_replay_case(
        ggml_backend_t backend,
        ggml_gdn_replay_fn replay_fn,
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
    const size_t  tiny_row_bytes[2] = { 64u, 37u };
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
                    gb_t[h]       = rng.uniform(-1.5f, -0.05f);
                    gb_t[H_v + h] = rng.uniform(0.05f, 0.95f);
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
            tiny_planes[i] = (uint32_t) (i % tiny_planes_total);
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

    ggml_gdn_replay_params rp = {};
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

    GGML_ASSERT(replay_fn(backend, &rp));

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
                std::memcpy(g_seq.data() + (size_t) t * (size_t) H_v, gb_t,       (size_t) H_v * sizeof(float));
                std::memcpy(b_seq.data() + (size_t) t * (size_t) H_v, gb_t + H_v, (size_t) H_v * sizeof(float));
            }

            const auto ref_s = forward_gdn_state_gpu(backend, S_v, H_v, H_k, k_step, s_init, k_seq, v_seq, g_seq, b_seq);
            assert_bitwise_equal(got_s.data() + (size_t) cell * state_elems, ref_s.data(), state_elems, "replay_s");
        }

        if (do_conv) {
            std::vector<float> got_r((size_t) n_cells * r_cell_elems);
            ggml_backend_tensor_get(t_r_live[l], got_r.data(), 0, got_r.size() * sizeof(float));
            for (int si = 0; si < n_seqs_replay; ++si) {
                const int cell   = cell_ids[si];
                const int k_step = k_steps[si];
                for (int ch = 0; ch < conv_channels; ++ch) {
                    const float * got_ch  = got_r.data()       + (size_t) cell * r_cell_elems + (size_t) ch * (size_t) conv_cols;
                    const float * prev_ch = h_r_prev[l].data() + (size_t) cell * r_cell_elems + (size_t) ch * (size_t) conv_cols;
                    const float * rx_cell = h_rx[l].data()     + (size_t) cell * (size_t) n_rs_seq * (size_t) conv_channels;
                    for (int j = 0; j < conv_cols; ++j) {
                        const int pos = k_step + j;
                        const float exp_v = (pos < conv_cols)
                            ? prev_ch[pos]
                            : rx_cell[(size_t) (pos - conv_cols) * (size_t) conv_channels + (size_t) ch];
                        assert_bitwise_equal(&got_ch[j], &exp_v, 1, "replay_conv");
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
                GGML_ASSERT(std::memcmp(got_row, exp_row, rb) == 0);
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// F1 regression: two backends on the same GPU + cached CUDA graph reuse on backend A while backend B runs GDN.
void test_two_backends_graph_reuse(ggml_backend_dev_t dev, ggml_gdn_replay_fn replay_fn) {
    ggml_backend_t backend_a = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t backend_b = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend_a != nullptr && backend_b != nullptr);

    constexpr int32_t S_v = 128, H_v = 4, H_k = 2, n_rs_seq = 4;
    const size_t state_elems = (size_t) S_v * S_v * H_v;
    const size_t k_dim       = (size_t) H_k * S_v;
    const size_t v_dim       = (size_t) H_v * S_v;
    const size_t kv_dim      = k_dim + v_dim;
    const size_t gb_dim      = (size_t) (2 * H_v);

    // Build a graph on backend A that writes s_prev via ggml_cpy (exercising cached graph replay on A's stream)
    // and then immediately invokes replay_fn(backend_a, ...) with sync=0.
    const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * t_src_s  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, 1);
    ggml_tensor * t_s_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, 1);
    ggml_tensor * t_s_live = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, 1);
    ggml_tensor * t_kv     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) kv_dim, n_rs_seq, 1);
    ggml_tensor * t_gb     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) gb_dim, n_rs_seq, 1);
    ggml_tensor * t_cpy    = ggml_cpy(ctx, t_src_s, t_s_prev);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_cpy);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend_a);
    GGML_ASSERT(buf != nullptr);

    prng rng(0x5151ULL);
    std::vector<float> h_s0(state_elems), h_kv(n_rs_seq * kv_dim), h_gb(n_rs_seq * gb_dim);
    for (float & x : h_s0) { x = rng.uniform(-0.5f, 0.5f); }
    for (float & x : h_kv) { x = rng.uniform(-0.25f, 0.25f); }
    for (int t = 0; t < n_rs_seq; ++t) {
        for (int h = 0; h < H_v; ++h) {
            h_gb[(size_t) t * gb_dim + h]       = rng.uniform(-1.0f, -0.1f);
            h_gb[(size_t) t * gb_dim + H_v + h] = rng.uniform(0.1f, 0.9f);
        }
    }
    ggml_backend_tensor_set(t_src_s, h_s0.data(), 0, h_s0.size() * sizeof(float));
    ggml_backend_tensor_set(t_kv,    h_kv.data(), 0, h_kv.size() * sizeof(float));
    ggml_backend_tensor_set(t_gb,    h_gb.data(), 0, h_gb.size() * sizeof(float));

    // Warm up CUDA graph on backend A (multiple runs to enter cached graph capture/launch).
    for (int w = 0; w < 4; ++w) {
        GGML_ASSERT(ggml_backend_graph_compute(backend_a, gf) == GGML_STATUS_SUCCESS);
    }

    // Run GDN on backend B on the same GPU to verify backend A's replay does NOT hijack B's stream.
    {
        std::vector<float> b_s(state_elems, 0.1f);
        std::vector<float> b_k(k_dim, 0.1f), b_v(v_dim, 0.1f), b_g(H_v, -0.3f), b_b(H_v, 0.5f);
        (void) forward_gdn_state_gpu(backend_b, S_v, H_v, H_k, 1, b_s, b_k, b_v, b_g, b_b);
    }

    const int32_t cell = 0, k_step = 3;
    float *       p_live[1] = { (float *) t_s_live->data };
    const float * p_prev[1] = { (const float *) t_s_prev->data };
    const float * p_kv[1]   = { (const float *) t_kv->data };
    const float * p_gb[1]   = { (const float *) t_gb->data };

    ggml_gdn_replay_params rp = {};
    rp.n_layers = 1; rp.n_seqs_replay = 1;
    rp.h_cell_ids = &cell; rp.h_k_steps = &k_step;
    rp.n_rs_seq = n_rs_seq; rp.S_v = S_v; rp.H_v = H_v; rp.H_k = H_k;
    rp.h_s_live = p_live; rp.h_s_prev = p_prev; rp.h_kv_buf = p_kv; rp.h_gb_buf = p_gb;

    // Allocate descriptors before the measured launch. First-use allocation can
    // synchronize the device and hide a missing producer dependency.
    rp.sync = 1;
    GGML_ASSERT(replay_fn(backend_a, &rp));
    for (float & x : h_s0) { x = rng.uniform(-0.5f, 0.5f); }
    ggml_backend_tensor_set(t_src_s, h_s0.data(), 0, h_s0.size() * sizeof(float));
    std::vector<float> poison(state_elems, -999.0f);
    ggml_backend_tensor_set(t_s_live, poison.data(), 0, poison.size() * sizeof(float));

    rp.sync = 0;
    GGML_ASSERT(ggml_backend_graph_compute_async(backend_a, gf) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(replay_fn(backend_a, &rp));

    std::vector<float> got_s(state_elems);
    ggml_backend_tensor_get(t_s_live, got_s.data(), 0, got_s.size() * sizeof(float));

    std::vector<float> k_seq(k_step * k_dim), v_seq(k_step * v_dim), g_seq(k_step * H_v), b_seq(k_step * H_v);
    for (int t = 0; t < k_step; ++t) {
        const float * kv_t = h_kv.data() + (size_t) t * kv_dim;
        const float * gb_t = h_gb.data() + (size_t) t * gb_dim;
        std::memcpy(k_seq.data() + (size_t) t * k_dim, kv_t,         k_dim * sizeof(float));
        std::memcpy(v_seq.data() + (size_t) t * v_dim, kv_t + k_dim, v_dim * sizeof(float));
        std::memcpy(g_seq.data() + (size_t) t * H_v,   gb_t,         (size_t) H_v * sizeof(float));
        std::memcpy(b_seq.data() + (size_t) t * H_v,   gb_t + H_v,   (size_t) H_v * sizeof(float));
    }
    const auto ref_s = forward_gdn_state_gpu(backend_a, S_v, H_v, H_k, k_step, h_s0, k_seq, v_seq, g_seq, b_seq);
    assert_bitwise_equal(got_s.data(), ref_s.data(), state_elems, "two_backends_graph_reuse");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend_b);
    ggml_backend_free(backend_a);
}

// F2 & F3 regressions:
// - F2: two consecutive async calls (cell 1 then cell 0, S_v=64, H_v=4, 1 layer, no optional outputs)
//       followed by immediate read of cell 1 (must NOT drop cell 1's overlap fence!).
// - F3: async replay followed immediately by ggml_backend_buffer_clear(buf, 0) must leave all zeros.
void test_async_multi_overlap_and_clear(ggml_backend_t backend, ggml_gdn_replay_fn replay_fn) {
    constexpr int32_t S_v = 64, H_v = 4, H_k = 2, n_cells = 2, n_rs_seq = 6;
    const size_t state_elems = (size_t) S_v * S_v * H_v;
    const size_t state_bytes = state_elems * sizeof(float);
    const size_t k_dim       = (size_t) H_k * S_v;
    const size_t v_dim       = (size_t) H_v * S_v;
    const size_t kv_dim      = k_dim + v_dim;
    const size_t gb_dim      = (size_t) (2 * H_v);

    const size_t ctx_size = ggml_tensor_overhead() * 16;
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * t_s_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, n_cells);
    ggml_tensor * t_kv     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) kv_dim, n_rs_seq, n_cells);
    ggml_tensor * t_gb     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) gb_dim, n_rs_seq, n_cells);
    // Keep live cell 1 beyond the entire range touched by a cell 0 replay.
    ggml_tensor * t_s_live = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, n_cells);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf != nullptr);

    prng rng(0x6262ULL);
    std::vector<float> h_prev(n_cells * state_elems), h_kv(n_cells * n_rs_seq * kv_dim), h_gb(n_cells * n_rs_seq * gb_dim);
    for (float & x : h_prev) { x = rng.uniform(0.1f, 0.9f); }
    for (float & x : h_kv)   { x = rng.uniform(-0.25f, 0.25f); }
    for (int c = 0; c < n_cells; ++c) {
        for (int t = 0; t < n_rs_seq; ++t) {
            float * gb_t = h_gb.data() + ((size_t) c * n_rs_seq + t) * gb_dim;
            for (int h = 0; h < H_v; ++h) {
                gb_t[h]       = rng.uniform(-1.0f, -0.1f);
                gb_t[H_v + h] = rng.uniform(0.1f, 0.9f);
            }
        }
    }
    std::vector<float> poison(n_cells * state_elems, -555.0f);
    ggml_backend_tensor_set(t_s_live, poison.data(), 0, poison.size() * sizeof(float));
    ggml_backend_tensor_set(t_s_prev, h_prev.data(), 0, h_prev.size() * sizeof(float));
    ggml_backend_tensor_set(t_kv,     h_kv.data(),   0, h_kv.size()   * sizeof(float));
    ggml_backend_tensor_set(t_gb,     h_gb.data(),   0, h_gb.size()   * sizeof(float));

    float *       p_live[1] = { (float *) t_s_live->data };
    const float * p_prev[1] = { (const float *) t_s_prev->data };
    const float * p_kv[1]   = { (const float *) t_kv->data };
    const float * p_gb[1]   = { (const float *) t_gb->data };

    // F2: enqueue cell 1 (k=5, sync=0) then cell 0 (k=2, sync=0), then read cell 1 immediately.
    const int32_t c1 = 1, k1 = 5;
    const int32_t c0 = 0, k0 = 2;
    ggml_gdn_replay_params rp = {};
    rp.n_layers = 1; rp.n_seqs_replay = 1;
    rp.n_rs_seq = n_rs_seq; rp.S_v = S_v; rp.H_v = H_v; rp.H_k = H_k;
    rp.h_s_live = p_live; rp.h_s_prev = p_prev; rp.h_kv_buf = p_kv; rp.h_gb_buf = p_gb;
    rp.sync = 0;

    std::vector<float> got_c1(state_elems);
    rp.h_cell_ids = &c1; rp.h_k_steps = &k1;
    GGML_ASSERT(replay_fn(backend, &rp));
    rp.h_cell_ids = &c0; rp.h_k_steps = &k0;
    GGML_ASSERT(replay_fn(backend, &rp));

    // Read ONLY cell 1 (offset = 65536) right away — must sync cell 1's replay!
    ggml_backend_tensor_get(t_s_live, got_c1.data(), state_bytes, state_bytes);

    std::vector<float> s1_init(h_prev.begin() + (ptrdiff_t) state_elems, h_prev.end());
    std::vector<float> k1_seq(k1 * k_dim), v1_seq(k1 * v_dim), g1_seq(k1 * H_v), b1_seq(k1 * H_v);
    for (int t = 0; t < k1; ++t) {
        const float * kv_t = h_kv.data() + ((size_t) 1 * n_rs_seq + t) * kv_dim;
        const float * gb_t = h_gb.data() + ((size_t) 1 * n_rs_seq + t) * gb_dim;
        std::memcpy(k1_seq.data() + (size_t) t * k_dim, kv_t,         k_dim * sizeof(float));
        std::memcpy(v1_seq.data() + (size_t) t * v_dim, kv_t + k_dim, v_dim * sizeof(float));
        std::memcpy(g1_seq.data() + (size_t) t * H_v,   gb_t,         (size_t) H_v * sizeof(float));
        std::memcpy(b1_seq.data() + (size_t) t * H_v,   gb_t + H_v,   (size_t) H_v * sizeof(float));
    }
    const auto ref_c1 = forward_gdn_state_gpu(backend, S_v, H_v, H_k, k1, s1_init, k1_seq, v1_seq, g1_seq, b1_seq);
    assert_bitwise_equal(got_c1.data(), ref_c1.data(), state_elems, "f2_cell1_after_cell0");

    // Wrap both descriptor slots without a host read, then overwrite a snapshot
    // outside the live range while the last replay may still be reading it.
    ggml_backend_tensor_set(t_s_live, poison.data(), 0, poison.size() * sizeof(float));
    for (int iter = 0; iter < 3; ++iter) {
        rp.h_cell_ids = iter == 2 ? &c1 : &c0;
        rp.h_k_steps  = iter == 2 ? &k1 : &k0;
        GGML_ASSERT(replay_fn(backend, &rp));
    }
    ggml_backend_tensor_memset(t_s_prev, 0, state_bytes, state_bytes);
    ggml_backend_tensor_get(t_s_live, got_c1.data(), state_bytes, state_bytes);
    assert_bitwise_equal(got_c1.data(), ref_c1.data(), state_elems, "snapshot_overwrite");

    // F3: async replay writing nonzero state followed immediately by ggml_backend_buffer_clear(buf, 0).
    for (int iter = 0; iter < 16; ++iter) {
        ggml_backend_tensor_set(t_s_prev, h_prev.data(), 0, h_prev.size() * sizeof(float));
        rp.h_cell_ids = &c1; rp.h_k_steps = &k1;
        GGML_ASSERT(replay_fn(backend, &rp));
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_synchronize(backend);

        std::vector<float> got_all(n_cells * state_elems, 1.0f);
        ggml_backend_tensor_get(t_s_live, got_all.data(), 0, got_all.size() * sizeof(float));
        for (size_t i = 0; i < got_all.size(); ++i) {
            if (got_all[i] != 0.0f) {
                std::fprintf(stderr, "FAIL F3 clear: iter=%d idx=%zu got=%.9g expected 0.0\n", iter, i, got_all[i]);
                std::abort();
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void test_invalid_params(ggml_backend_t backend, ggml_gdn_replay_fn replay_fn) {
    GGML_ASSERT(!replay_fn(nullptr, nullptr));
    GGML_ASSERT(!replay_fn(backend, nullptr));

    int32_t cell = 0;
    int32_t k    = 1;
    float dummy  = 0.0f;
    float * s_live_ptrs[1]       = { &dummy };
    const float * s_prev_ptrs[1] = { &dummy };
    const float * kv_ptrs[1]     = { &dummy };
    const float * gb_ptrs[1]     = { &dummy };

    ggml_gdn_replay_params base = {};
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

    { auto p = base; p.n_layers = 0;       GGML_ASSERT(!replay_fn(backend, &p)); }
    { auto p = base; p.n_seqs_replay = 0;  GGML_ASSERT(!replay_fn(backend, &p)); }
    { auto p = base; p.S_v = 96;           GGML_ASSERT(!replay_fn(backend, &p)); }
    { auto p = base; p.H_v = 6; p.H_k = 4; GGML_ASSERT(!replay_fn(backend, &p)); }
    { int32_t bad_c = -1; auto p = base; p.h_cell_ids = &bad_c; GGML_ASSERT(!replay_fn(backend, &p)); }
    { int32_t bad_k = -1; auto p = base; p.h_k_steps  = &bad_k; GGML_ASSERT(!replay_fn(backend, &p)); }
    { int32_t bad_k =  5; auto p = base; p.h_k_steps  = &bad_k; GGML_ASSERT(!replay_fn(backend, &p)); }
    { auto p = base; p.h_kv_buf = nullptr; GGML_ASSERT(!replay_fn(backend, &p)); }
    { auto p = base; p.conv_cols = 3; p.conv_channels = 16; GGML_ASSERT(!replay_fn(backend, &p)); }
    { auto p = base; p.n_tiny_tensors = 1; GGML_ASSERT(!replay_fn(backend, &p)); }

    // F4: reject duplicate destination cell IDs ({0, 0} with steps {0, 1}).
    {
        int32_t dup_cells[2] = { 0, 0 };
        int32_t dup_steps[2] = { 0, 1 };
        auto p = base;
        p.n_seqs_replay = 2;
        p.h_cell_ids    = dup_cells;
        p.h_k_steps     = dup_steps;
        GGML_ASSERT(!replay_fn(backend, &p));
    }

    // F4: reject tiny-plane cell ID >= tiny_plane_stride (prevents source/live row aliasing).
    {
        int32_t bad_cell      = 2;
        uint32_t tiny_plane   = 1;
        uint8_t tiny_buf[64]  = {};
        void * tiny_ptrs[1]   = { tiny_buf };
        size_t tiny_bytes[1]  = { 16 };
        auto p = base;
        p.h_cell_ids        = &bad_cell;
        p.n_tiny_tensors    = 1;
        p.tiny_plane_stride = 2; // cell 2 >= stride 2 -> invalid!
        p.h_tiny_planes     = &tiny_plane;
        p.h_tiny_ptrs       = tiny_ptrs;
        p.h_tiny_row_bytes  = tiny_bytes;
        GGML_ASSERT(!replay_fn(backend, &p));
    }
}

// Regression: preparing replay descriptors at backend bind keeps rollback replay working
// even after VRAM headroom later drops below the CUDA memory reserve.
void test_prepare_survives_exhausted_reserve(
        ggml_backend_dev_t dev,
        int cuda_dev_idx,
        ggml_gdn_replay_fn replay_fn,
        ggml_gdn_replay_prepare_fn prepare_fn) {
    GGML_ASSERT(prepare_fn != nullptr);
    GGML_ASSERT(!prepare_fn(nullptr));

    ggml_backend_t prepared   = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t unprepared = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(prepared != nullptr && unprepared != nullptr);

    // Prepare must succeed once and stay idempotent.
    GGML_ASSERT(prepare_fn(prepared));
    GGML_ASSERT(prepare_fn(prepared));

    constexpr int32_t S_v = 64, H_v = 4, H_k = 2, n_rs_seq = 4;
    const size_t state_elems = (size_t) S_v * S_v * H_v;
    const size_t k_dim       = (size_t) H_k * S_v;
    const size_t v_dim       = (size_t) H_v * S_v;
    const size_t kv_dim      = k_dim + v_dim;
    const size_t gb_dim      = (size_t) (2 * H_v);

    const size_t ctx_size = ggml_tensor_overhead() * 16;
    std::vector<uint8_t> mem(ctx_size);
    ggml_init_params params = { ctx_size, mem.data(), true };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * t_s_live = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, 1);
    ggml_tensor * t_s_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) state_elems, 1);
    ggml_tensor * t_kv     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) kv_dim, n_rs_seq, 1);
    ggml_tensor * t_gb     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) gb_dim, n_rs_seq, 1);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, prepared);
    GGML_ASSERT(buf != nullptr);

    prng rng(0x9090ULL);
    std::vector<float> h_s0(state_elems), h_kv(n_rs_seq * kv_dim), h_gb(n_rs_seq * gb_dim);
    for (float & x : h_s0) { x = rng.uniform(-0.5f, 0.5f); }
    for (float & x : h_kv) { x = rng.uniform(-0.25f, 0.25f); }
    for (int t = 0; t < n_rs_seq; ++t) {
        for (int h = 0; h < H_v; ++h) {
            h_gb[(size_t) t * gb_dim + h]       = rng.uniform(-1.0f, -0.1f);
            h_gb[(size_t) t * gb_dim + H_v + h] = rng.uniform(0.1f, 0.9f);
        }
    }
    std::vector<float> poison(state_elems, -777.0f);
    ggml_backend_tensor_set(t_s_live, poison.data(), 0, poison.size() * sizeof(float));
    ggml_backend_tensor_set(t_s_prev, h_s0.data(),   0, h_s0.size() * sizeof(float));
    ggml_backend_tensor_set(t_kv,     h_kv.data(),   0, h_kv.size() * sizeof(float));
    ggml_backend_tensor_set(t_gb,     h_gb.data(),   0, h_gb.size() * sizeof(float));

    const int32_t cell = 0, k_step = 2;
    float *       p_live[1] = { (float *) t_s_live->data };
    const float * p_prev[1] = { (const float *) t_s_prev->data };
    const float * p_kv[1]   = { (const float *) t_kv->data };
    const float * p_gb[1]   = { (const float *) t_gb->data };

    ggml_gdn_replay_params rp = {};
    rp.n_layers = 1; rp.n_seqs_replay = 1;
    rp.h_cell_ids = &cell; rp.h_k_steps = &k_step;
    rp.n_rs_seq = n_rs_seq; rp.S_v = S_v; rp.H_v = H_v; rp.H_k = H_k;
    rp.h_s_live = p_live; rp.h_s_prev = p_prev; rp.h_kv_buf = p_kv; rp.h_gb_buf = p_gb;
    rp.sync = 1;

    size_t free_bytes = 0, total_bytes = 0;
    ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
    GGML_ASSERT(total_bytes > 0);

    struct reserve_guard {
        int dev_idx;
        ~reserve_guard() { ggml_cuda_set_memory_reserve(dev_idx, 0); }
    } guard{ cuda_dev_idx };

    // Exhaust reclaimable VRAM headroom above the reserve; an unprepared context must fail
    // lazy descriptor allocation, while the prepared context must replay without allocating.
    ggml_cuda_set_memory_reserve(cuda_dev_idx, total_bytes);
    GGML_ASSERT(!replay_fn(unprepared, &rp));
    GGML_ASSERT(replay_fn(prepared, &rp));
    ggml_cuda_set_memory_reserve(cuda_dev_idx, 0);

    std::vector<float> got_s(state_elems);
    ggml_backend_tensor_get(t_s_live, got_s.data(), 0, got_s.size() * sizeof(float));

    std::vector<float> k_seq(k_step * k_dim), v_seq(k_step * v_dim), g_seq(k_step * H_v), b_seq(k_step * H_v);
    for (int t = 0; t < k_step; ++t) {
        const float * kv_t = h_kv.data() + (size_t) t * kv_dim;
        const float * gb_t = h_gb.data() + (size_t) t * gb_dim;
        std::memcpy(k_seq.data() + (size_t) t * k_dim, kv_t,         k_dim * sizeof(float));
        std::memcpy(v_seq.data() + (size_t) t * v_dim, kv_t + k_dim, v_dim * sizeof(float));
        std::memcpy(g_seq.data() + (size_t) t * H_v,   gb_t,         (size_t) H_v * sizeof(float));
        std::memcpy(b_seq.data() + (size_t) t * H_v,   gb_t + H_v,   (size_t) H_v * sizeof(float));
    }
    const auto ref_s = forward_gdn_state_gpu(prepared, S_v, H_v, H_k, k_step, h_s0, k_seq, v_seq, g_seq, b_seq);
    assert_bitwise_equal(got_s.data(), ref_s.data(), state_elems, "prepared_under_reserve");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(unprepared);
    ggml_backend_free(prepared);
}

} // namespace

int main() {
    ggml_backend_load_all();

    int tested = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto replay_fn = (ggml_gdn_replay_fn) ggml_backend_reg_get_proc_address(reg, GGML_GDN_REPLAY_PROC);
        if (!replay_fn) {
            continue;
        }
        auto prepare_fn = (ggml_gdn_replay_prepare_fn) ggml_backend_reg_get_proc_address(reg, GGML_GDN_REPLAY_PREPARE_PROC);
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        GGML_ASSERT(backend != nullptr);
        const char * name = ggml_backend_dev_name(dev);

        // 1. S_v = 128, sync=1, GQA H_v=8/H_k=4, 2 layers, 4 cells, k={0,1,3,7}, conv + tiny planes
        test_replay_case(backend, replay_fn,
            128, 8, 4, 2, 4, 8, { 3, 0, 2, 1 }, { 0, 1, 3, 7 },
            4, 259, true, 1, 0x1001ULL);

        // 2. S_v = 128, sync=0 (async + overlap sync verification via ggml_backend_tensor_get)
        test_replay_case(backend, replay_fn,
            128, 4, 2, 2, 3, 6, { 2, 0, 1 }, { 5, 0, 2 },
            3, 128, true, 0, 0x2002ULL);

        // 3. S_v = 64, sync=1, no conv / no tiny tensors
        test_replay_case(backend, replay_fn,
            64, 4, 2, 2, 5, 6, { 1, 2, 0, 3, 4 }, { 0, 2, 5, 4, 6 },
            0, 0, false, 1, 0x3003ULL);

        // 4. F1: two backends on same device + cached CUDA graph reuse
        test_two_backends_graph_reuse(dev, replay_fn);

        // 5. F2 & F3: consecutive async calls (cell 1 -> cell 0) + whole-buffer clear fence
        test_async_multi_overlap_and_clear(backend, replay_fn);

        // 6. F4: invalid params, duplicate cell IDs, tiny-plane stride overflow
        test_invalid_params(backend, replay_fn);

        // 7. Eager descriptor preparation survives VRAM reserve exhaustion
        test_prepare_survives_exhausted_reserve(dev, tested, replay_fn, prepare_fn);

        ggml_backend_free(backend);
        std::printf("[%s] PASS (GDN F32 replay: S_v=64/128 0-ULP, k=0..7, conv, tiny, 2-ctx graph reuse, multi-async overlap, buffer clear, validation, eager prepare)\n", name);
        ++tested;
    }

    if (tested == 0) {
        std::printf("SKIP: no CUDA/HIP device exposing %s\n", GGML_GDN_REPLAY_PROC);
        return 77;
    }
    return 0;
}
