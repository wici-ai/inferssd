// SPDX-License-Identifier: Apache-2.0
#include "music3.h"
#include "music-vae.h"
#include "clip-graph.h"
#include "ggml-cpp.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace {

constexpr llama_token tok_im_start    = 151644;
constexpr llama_token tok_audio_cfg   = 151654;
constexpr llama_token tok_audio_start = 151669;
constexpr llama_token tok_audio_end   = 151670;
constexpr llama_token tok_code0       = 151675;
constexpr int n_semantic = 16384;
constexpr int n_residual = 7;
constexpr int n_latent = 128;
constexpr int vae_ratio = 512;
constexpr int top_k = 50;

struct music3_weights {
    ggml_tensor * depth_input;
    ggml_tensor * position;
    ggml_tensor * semantic;
    ggml_tensor * embed;
    ggml_tensor * head;
    ggml_tensor * depth_norm;
    ggml_tensor * cond_layer_w;
    ggml_tensor * cond_w;
    ggml_tensor * cond_b;
    ggml_tensor * time_freq;
    ggml_tensor * time_in_w, * time_in_b;
    ggml_tensor * time_out_w, * time_out_b;
    ggml_tensor * pre_w, * proj_in_w, * proj_out_w, * post_w;
    std::vector<clip_layer> depth, dit;

    explicit music3_weights(clip_ctx * ctx) {
        auto require = [&](const std::string & name) {
            auto * tensor = clip_audio_generator_tensor(ctx, name.c_str());
            if (!tensor) {
                throw std::runtime_error("missing MiniMax Music3 tensor " + name);
            }
            return tensor;
        };
        auto read_layer = [&](const std::string & p, bool with_bias) {
            clip_layer layer {};
            layer.ln_1_w = require(p + ".ln1.weight");
            layer.ln_2_w = require(p + ".ln2.weight");
            layer.q_w = require(p + ".attn_q.weight");
            layer.k_w = require(p + ".attn_k.weight");
            layer.v_w = require(p + ".attn_v.weight");
            layer.o_w = require(p + ".attn_out.weight");
            layer.ff_up_w = require(p + ".ffn_up.weight");
            layer.ff_gate_w = require(p + ".ffn_gate.weight");
            layer.ff_down_w = require(p + ".ffn_down.weight");
            if (with_bias) {
                layer.ln_1_b = require(p + ".ln1.bias");
                layer.ln_2_b = require(p + ".ln2.bias");
                layer.ff_up_b = require(p + ".ffn_up.bias");
                layer.ff_gate_b = require(p + ".ffn_gate.bias");
                layer.ff_down_b = require(p + ".ffn_down.bias");
            }
            return layer;
        };

        depth_input = require("a.gen.code.proj_in.weight");
        position = require("a.gen.code.position_embd.weight");
        semantic = require("a.gen.code.out_embd.weight");
        embed = require("a.gen.code.embd.weight");
        head = require("a.gen.code.head.weight");
        depth_norm = require("a.gen.code.post_ln.weight");
        cond_layer_w = require("a.gen.cond.layer_w");
        cond_w = require("a.gen.cond.proj.weight");
        cond_b = require("a.gen.cond.proj.bias");
        time_freq = require("a.gen.flow.time_freq");
        time_in_w = require("a.gen.flow.time_in.weight");
        time_in_b = require("a.gen.flow.time_in.bias");
        time_out_w = require("a.gen.flow.time_out.weight");
        time_out_b = require("a.gen.flow.time_out.bias");
        pre_w = require("a.gen.flow.pre.weight");
        proj_in_w = require("a.gen.flow.proj_in.weight");
        proj_out_w = require("a.gen.flow.proj_out.weight");
        post_w = require("a.gen.flow.post.weight");

        const auto & hp = *clip_get_hparams(ctx);
        for (int i = 0; i < hp.n_layer; ++i) {
            depth.push_back(read_layer("a.gen.code.blk." + std::to_string(i), false));
        }
        for (int i = 0;; ++i) {
            const std::string p = "a.gen.flow.blk." + std::to_string(i);
            if (!clip_audio_generator_tensor(ctx, (p + ".attn_q.weight").c_str())) {
                break;
            }
            dit.push_back(read_layer(p, true));
        }

        const int64_t width = hp.n_embd;
        const int64_t n_dit = proj_in_w->ne[1];
        const int64_t n_cond = cond_w->ne[2];
        const int64_t n_input = 2 * n_latent + n_cond;
        if (dit.empty() || n_dit % 64 || n_cond <= 0 ||
            depth_input->ne[0] != width || depth_input->ne[1] != width || position->ne[0] != width ||
            position->ne[1] < n_residual + 1 || depth_norm->ne[0] != width ||
            semantic->ne[0] != width || semantic->ne[1] != n_semantic || embed->ne[0] != width || head->ne[0] != width ||
            embed->ne[1] != head->ne[1] || head->ne[1] < top_k || embed->ne[2] != n_residual || head->ne[2] != n_residual ||
            cond_layer_w->ne[0] != n_residual + 1 || cond_w->ne[0] != 3 || cond_w->ne[1] != width || cond_b->ne[0] != n_cond ||
            pre_w->ne[0] != n_input || pre_w->ne[1] != n_input || proj_in_w->ne[0] != n_input ||
            proj_out_w->ne[0] != n_dit || proj_out_w->ne[1] != n_latent || post_w->ne[0] != n_latent || post_w->ne[1] != n_latent ||
            time_freq->ne[0] * 2 != time_in_w->ne[0] || time_in_w->ne[1] != time_out_w->ne[0] ||
            time_in_b->ne[0] != time_in_w->ne[1] || time_out_w->ne[1] != n_dit || time_out_b->ne[0] != n_dit) {
            throw std::runtime_error("inconsistent MiniMax Music3 generator dimensions");
        }
    }
};

enum class music3_stage { depth, condition, velocity };

struct music3_graph : clip_graph {
    music3_graph(clip_ctx * clip, const clip_image_f32 & dummy, const music3_weights & weights,
            music3_stage stage, int n_rows, float cfg_scale = 1.0f, float temp = 0.0f)
        : clip_graph(clip, dummy), weights(weights), stage(stage), n_rows(n_rows),
          n_out(latent_frames(n_rows)), cfg_scale(cfg_scale), temp(temp) {}

    ggml_cgraph * build() override {
        switch (stage) {
            case music3_stage::depth:      return build_depth();
            case music3_stage::condition:  return build_cond();
            case music3_stage::velocity:   return build_dit();
        }
        GGML_ABORT("invalid MiniMax Music3 generation stage");
    }

    static int64_t latent_frames(int64_t n_frames);

private:
    const music3_weights & weights;
    music3_stage stage;
    int n_rows, n_out;
    float cfg_scale, temp;
    static constexpr int dit_d_head = 64;
    static constexpr int dit_n_rot = 32;
    static constexpr float dit_theta = 10000.0f;
    static constexpr float dit_eps = 1e-5f;

    ggml_tensor * depth_stack(ggml_tensor * x, ggml_tensor * mask);
    ggml_cgraph * build_depth();
    ggml_cgraph * build_cond();
    ggml_cgraph * build_dit();
};

ggml_tensor * music3_graph::depth_stack(ggml_tensor * x, ggml_tensor * mask) {
    const int64_t n_pos = x->ne[1];
    const int64_t batch = x->ne[2];
    x = ggml_reshape_2d(ctx0, x, n_embd, n_pos * batch);
    for (int il = 0; il < int(weights.depth.size()); ++il) {
        const auto & layer = weights.depth[il];
        auto * h = build_norm(x, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        auto * q = ggml_reshape_4d(ctx0, build_mm(layer.q_w, h), d_head, n_head, n_pos, batch);
        auto * k = ggml_reshape_4d(ctx0, build_mm(layer.k_w, h), d_head, n_head, n_pos, batch);
        auto * v = ggml_reshape_4d(ctx0, build_mm(layer.v_w, h), d_head, n_head, n_pos, batch);
        x = ggml_add(ctx0, x, build_attn(layer.o_w, nullptr, q, k, v, mask, kq_scale, il));
        h = build_norm(x, layer.ln_2_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = ggml_add(ctx0, x, build_ffn(h, layer.ff_up_w, nullptr,
                layer.ff_gate_w, nullptr, layer.ff_down_w, nullptr, FFN_SILU, il));
    }
    x = build_norm(x, weights.depth_norm, nullptr, NORM_TYPE_RMS, eps, -1);
    return ggml_reshape_3d(ctx0, x, n_embd, n_pos, batch);
}

// latent frames of a window of n_frames, see MiniMaxMusic3ConditionEncoder of the reference
int64_t music3_graph::latent_frames(int64_t n_frames) {
    const double n = (double) n_frames * 44100.0 / 24000.0 * 960.0 / 512.0;
    return std::max<int64_t>(1, (int64_t) n);
}

// one frame of the depth decoder (RVQDepthDecoder): row 0 is the backbone hidden, row p > 0 the embedding of code p - 1
// each step reruns the 4 layers over the rows so far (at most 8, no KV cache), like the reference
ggml_cgraph * music3_graph::build_depth() {
    const int64_t n_cb  = weights.head->ne[2]; // residual codebooks
    const int64_t n_voc = weights.head->ne[1];
    const int64_t B     = n_rows; // cond, then uncond with guidance

    ggml_tensor * inp_h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, B);
    ggml_set_name(inp_h, "inp_feats");
    ggml_set_input(inp_h);

    ggml_tensor * code0 = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(code0, "inp_code0");
    ggml_set_input(code0);

    ggml_tensor * inp_rand = temp > 0.0f ? ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_cb) : nullptr;
    if (inp_rand) {
        ggml_set_name(inp_rand, "inp_rand");
        ggml_set_input(inp_rand);
    }

    // [n_embd, 1, B], the codes are the same in all rows
    auto project = [&](ggml_tensor * x) {
        ggml_tensor * y = build_mm(weights.depth_input, x);
        y = ggml_reshape_3d(ctx0, y, n_embd, 1, y->ne[1]);
        return y->ne[2] == B ? y : ggml_repeat_4d(ctx0, y, n_embd, 1, B, 1);
    };

    ggml_tensor * e0  = ggml_get_rows(ctx0, weights.semantic, code0);
    ggml_tensor * seq = ggml_concat(ctx0, project(inp_h), project(e0), 1);

    ggml_tensor * out_codes = code0;
    ggml_tensor * hiddens   = ggml_view_2d(ctx0, inp_h, n_embd, 1, inp_h->nb[1], 0); // cond row of each step
    ggml_tensor * embd_sum  = e0;

    for (int64_t g = 0; g < n_cb; g++) {
        const int64_t n_pos = g + 2;

        ggml_tensor * ones = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pos, n_pos), 1.0f);
        ggml_tensor * mask = ggml_log(ctx0, ggml_tri(ctx0, ones, GGML_TRI_TYPE_LOWER_DIAG));
        if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
            mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
        }
        ggml_tensor * pos = ggml_view_2d(ctx0, weights.position, n_embd, n_pos, weights.position->nb[1], 0);

        ggml_tensor * out  = depth_stack(ggml_add(ctx0, seq, pos), mask); // [n_embd, n_pos, B]
        ggml_tensor * last = ggml_cont(ctx0, ggml_view_2d(ctx0, out, n_embd, B, out->nb[2], (n_pos - 1) * out->nb[1]));
        hiddens = ggml_concat(ctx0, hiddens, ggml_view_2d(ctx0, last, n_embd, 1, last->nb[1], 0), 1);

        ggml_tensor * head = ggml_view_2d(ctx0, weights.head, n_embd, n_voc, weights.head->nb[1], g * weights.head->nb[2]);
        ggml_tensor * logits = ggml_mul_mat(ctx0, head, last); // [n_voc, B]
        if (B > 1) {
            ggml_tensor * cond   = ggml_view_1d(ctx0, logits, n_voc, 0);
            ggml_tensor * uncond = ggml_view_1d(ctx0, logits, n_voc, logits->nb[1]);
            logits = ggml_add(ctx0, uncond, ggml_scale(ctx0, ggml_sub(ctx0, cond, uncond), cfg_scale));
        }

        ggml_tensor * code;
        if (temp > 0.0f) {
            ggml_tensor * rnd = ggml_view_1d(ctx0, inp_rand, 1, g * inp_rand->nb[0]);
            code = sample_audio_code(ggml_scale(ctx0, logits, 1.0f / temp), rnd, top_k, 1.0f);
        } else {
            code = ggml_argmax(ctx0, logits);
        }
        code = ggml_reshape_1d(ctx0, code, 1);
        out_codes = ggml_concat(ctx0, out_codes, code, 0);

        ggml_tensor * table = ggml_view_2d(ctx0, weights.embed, n_embd, n_voc, weights.embed->nb[1], g * weights.embed->nb[2]);
        ggml_tensor * e = ggml_get_rows(ctx0, table, code);
        embd_sum = ggml_add(ctx0, embd_sum, e);
        if (g + 1 < n_cb) {
            seq = ggml_concat(ctx0, seq, project(e), 1);
        }
    }

    out_codes = ggml_cast(ctx0, out_codes, GGML_TYPE_F32);
    ggml_set_name(out_codes, "out_codes");
    ggml_set_output(out_codes);
    ggml_build_forward_expand(gf, out_codes);

    // condition row of the frame: the 8 hidden states mixed by the condition encoder weights
    ggml_tensor * cond_row = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, hiddens)), weights.cond_layer_w);
    ggml_set_name(cond_row, "out_feats");
    ggml_set_output(cond_row);
    ggml_build_forward_expand(gf, cond_row);

    // backbone input of the next frame: (E_lm[semantic] + sum of E_cb[g][code g]) / sqrt(n_cb + 1), must be the last node
    ggml_tensor * out_embd = ggml_scale(ctx0, embd_sum, 1.0f / sqrtf((float) (n_cb + 1)));
    ggml_set_name(out_embd, "out_embd");
    ggml_set_output(out_embd);
    ggml_build_forward_expand(gf, out_embd);
    return gf;
}

// frame rows [n_embd, n_rows] -> conv k = 3 -> nearest resampling to n_out latent frames
ggml_cgraph * music3_graph::build_cond() {
    const auto & m = weights;

    ggml_tensor * inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_rows);
    ggml_set_name(inp, "inp_feats");
    ggml_set_input(inp);

    ggml_tensor * idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_out);
    ggml_set_name(idx, "inp_idx");
    ggml_set_input(idx);

    ggml_tensor * x = ggml_cont(ctx0, ggml_transpose(ctx0, inp)); // [T, n_embd]
    // Build the convolution as a matmul so the shared SSD scheduler stages its actual weights.
    auto * patches = ggml_im2col(ctx0, m.cond_w, x, 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
    auto * kernel = ggml_reshape_2d(ctx0, m.cond_w, 3 * n_embd, m.cond_w->ne[2]);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, kernel, patches)));
    x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, m.cond_b, 1, m.cond_b->ne[0]));
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // [n_cond, T]
    x = ggml_get_rows(ctx0, x, idx);
    ggml_set_name(x, "out_feats");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return gf;
}

// one velocity pass of the DiT over a window, the cond and uncond (zero condition) inputs as a batch of 2
// the input rows are [latent, zeros, condition], the time embedding is prepended as one extra token
ggml_cgraph * music3_graph::build_dit() {
    const auto & m = weights;
    const int64_t n_in    = m.pre_w->ne[0];
    const int64_t n_dit   = m.proj_in_w->ne[1];
    const int64_t n_head  = n_dit / dit_d_head;
    const int64_t n_pos   = n_rows + 1;
    const int64_t B       = 2;

    ggml_tensor * inp = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_in, n_rows, B);
    ggml_set_name(inp, "inp_feats");
    ggml_set_input(inp);

    ggml_tensor * inp_t = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1);
    ggml_set_name(inp_t, "inp_t");
    ggml_set_input(inp_t);

    ggml_tensor * x = ggml_add(ctx0, inp, build_mm(m.pre_w, inp));
    x = build_mm(m.proj_in_w, x); // [n_dit, n_rows, B]

    // time token: Fourier features -> linear -> silu -> linear
    ggml_tensor * ang  = ggml_mul(ctx0, m.time_freq, inp_t);
    ggml_tensor * temb = ggml_concat(ctx0, ggml_cos(ctx0, ang), ggml_sin(ctx0, ang), 0);
    temb = ggml_silu(ctx0, ggml_add(ctx0, build_mm(m.time_in_w, temb), m.time_in_b));
    temb = ggml_add(ctx0, build_mm(m.time_out_w, temb), m.time_out_b);
    temb = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, temb, n_dit, 1, 1), n_dit, 1, B, 1);
    x = ggml_concat(ctx0, temb, x, 1); // [n_dit, n_pos, B]
    x = ggml_reshape_2d(ctx0, x, n_dit, n_pos * B);

    ggml_tensor * pos = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) n_pos, 1.0f), GGML_TYPE_I32);
    const float kq = 1.0f / sqrtf((float) dit_d_head);

    for (size_t il = 0; il < m.dit.size(); il++) {
        const auto & layer = m.dit[il];

        ggml_tensor * h = build_norm(x, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, dit_eps, (int) il);
        ggml_tensor * q = ggml_reshape_4d(ctx0, build_mm(layer.q_w, h), dit_d_head, n_head, n_pos, B);
        ggml_tensor * k = ggml_reshape_4d(ctx0, build_mm(layer.k_w, h), dit_d_head, n_head, n_pos, B);
        ggml_tensor * v = ggml_reshape_4d(ctx0, build_mm(layer.v_w, h), dit_d_head, n_head, n_pos, B);

        // only the first dit_n_rot dims of each head rotate
        q = ggml_rope_ext(ctx0, q, pos, nullptr, dit_n_rot, GGML_ROPE_TYPE_NEOX, 0, dit_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx0, k, pos, nullptr, dit_n_rot, GGML_ROPE_TYPE_NEOX, 0, dit_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        x = ggml_add(ctx0, x, build_attn(layer.o_w, nullptr, q, k, v, nullptr, kq, (int) il));

        h = build_norm(x, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, dit_eps, (int) il);
        h = build_ffn(h, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b, layer.ff_down_w, layer.ff_down_b, FFN_SILU, (int) il);
        x = ggml_add(ctx0, x, h);
    }

    // drop the time token
    x = ggml_reshape_3d(ctx0, x, n_dit, n_pos, B);
    x = ggml_view_3d(ctx0, x, n_dit, n_rows, B, x->nb[1], x->nb[2], x->nb[1]);
    x = build_mm(m.proj_out_w, ggml_cont(ctx0, x));
    x = ggml_add(ctx0, x, build_mm(m.post_w, x)); // [n_latent, n_rows, B]

    // classifier-free guidance
    ggml_tensor * cond   = ggml_view_2d(ctx0, x, n_latent, n_rows, x->nb[1], 0);
    ggml_tensor * uncond = ggml_view_2d(ctx0, x, n_latent, n_rows, x->nb[1], x->nb[2]);
    x = ggml_add(ctx0, uncond, ggml_scale(ctx0, ggml_sub(ctx0, cond, uncond), cfg_scale));
    ggml_set_name(x, "out_feats");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    return gf;
}


struct flow_state {
    std::vector<float> latent, condition;
};

std::vector<float> music3_render_window(clip_ctx * clip, const music3_weights & weights, int threads,
        const float * rows, int frames, int steps, std::mt19937 & rng, flow_state & state) {
    const clip_image_f32 dummy{1, 1, {}};
    const int n_embd = clip_get_hparams(clip)->n_embd;
    const size_t n_cond = weights.cond_w->ne[2];
    const size_t n_in = weights.pre_w->ne[0];
    const size_t n_lat = music3_graph::latent_frames(frames);
    std::vector<float> condition;
    {
        music3_graph builder(clip, dummy, weights, music3_stage::condition, frames);
        std::vector<int32_t> indices(n_lat);
        const float scale = float(frames) / float(n_lat);
        for (size_t i = 0; i < n_lat; ++i) {
            indices[i] = std::min(int(std::floor(float(i) * scale)), frames - 1);
        }
        clip_audio_generator_eval(clip, threads, builder.build(),
                {{"inp_feats", rows, size_t(frames) * n_embd * sizeof(float)},
                 {"inp_idx", indices.data(), indices.size() * sizeof(int32_t)}},
                {{"out_feats", condition}});
    }

    constexpr size_t overlap_frames = 172;
    const size_t n_overlap = std::min(state.latent.size() / n_latent, n_lat);
    std::copy_n(state.condition.begin(), n_overlap * n_cond, condition.begin());

    std::normal_distribution<float> gaussian;
    std::vector<float> x(n_lat * n_latent);
    for (auto & v : x) {
        v = gaussian(rng);
    }
    const std::vector<float> noise_overlap(x.begin(), x.begin() + n_overlap * n_latent);
    std::vector<float> dit_in(2 * n_lat * n_in, 0.0f);
    for (size_t i = 0; i < n_lat; ++i) {
        std::copy_n(condition.data() + i * n_cond, n_cond, dit_in.data() + i * n_in + 2 * n_latent);
    }

    // Inverted FlowMatchEulerDiscreteScheduler timesteps.
    std::vector<float> ts(steps + 1, 1.0f);
    for (int i = 0; i < steps; ++i) {
        const double sigma = steps > 1 ? 1.0 + i * (1.0 / steps - 1.0) / (steps - 1) : 1.0;
        ts[i] = 1.0f - float(sigma);
    }

    {
        music3_graph builder(clip, dummy, weights, music3_stage::velocity, n_lat, 1.7f);
        auto * graph = builder.build();
        std::vector<float> velocity;
        for (int i = 0; i < steps; ++i) {
            const float t = ts[i];
            for (size_t j = 0; j < n_overlap * n_latent; ++j) {
                x[j] = (1.0f - (1.0f - 1e-6f) * t) * noise_overlap[j] + t * state.latent[j];
            }
            for (size_t b = 0; b < 2; ++b) {
                for (size_t r = 0; r < n_lat; ++r) {
                    std::copy_n(x.data() + r * n_latent, n_latent, dit_in.data() + (b * n_lat + r) * n_in);
                }
            }
            clip_audio_generator_eval(clip, threads, graph,
                    {{"inp_feats", dit_in.data(), dit_in.size() * sizeof(float)}, {"inp_t", &t, sizeof(t)}},
                    {{"out_feats", velocity}});
            if (velocity.size() != x.size()) {
                throw std::runtime_error("invalid MiniMax Music3 DiT velocity shape");
            }
            const float dt = ts[i + 1] - ts[i];
            for (size_t j = 0; j < x.size(); ++j) {
                x[j] += dt * velocity[j];
            }
        }
    }
    std::copy_n(state.latent.begin(), n_overlap * n_latent, x.begin());
    const size_t first = n_lat > 2 * overlap_frames ? n_lat - 2 * overlap_frames : 0;
    const size_t last  = n_lat > overlap_frames ? n_lat - overlap_frames : 0;
    state.latent.assign(x.begin() + first * n_latent, x.begin() + last * n_latent);
    state.condition.assign(condition.begin() + first * n_cond, condition.begin() + last * n_cond);

    std::vector<float> pcm(2 * n_lat * vae_ratio);
    for (int c = 0; c < 2; ++c) {
        constexpr size_t n_mono = n_latent / 2;
        std::vector<float> mono(n_lat * n_mono);
        for (size_t i = 0; i < n_lat; ++i) {
            std::copy_n(x.data() + i * n_latent + c * n_mono, n_mono, mono.data() + i * n_mono);
        }
        const auto samples = mtmd_music_vae_decode(clip, threads, 1, mono);
        if (samples.size() * 2 != pcm.size()) {
            throw std::runtime_error("invalid MiniMax Music3 vocoder ratio");
        }
        for (size_t i = 0; i < samples.size(); ++i) {
            pcm[2 * i + c] = std::tanh(samples[i]);
        }
    }
    return pcm;
}

using semantic_logits = std::vector<float>;

llama_token music3_sample(const semantic_logits & cond, const semantic_logits & uncond,
        float cfg, float temperature, std::mt19937 & rng) {
    std::vector<std::pair<float, int>> candidates;
    for (int i = 0; i < int(cond.size()); ++i) {
        if (i == 0 || i >= tok_code0 - tok_audio_end) {
            candidates.emplace_back(cond[i], i);
        }
    }
    std::nth_element(candidates.begin(), candidates.begin() + top_k - 1, candidates.end(), std::greater<>());
    const float cutoff = candidates[top_k - 1].first;
    std::vector<std::pair<float, int>> guided;
    for (const auto & entry : candidates) {
        if (entry.first >= cutoff) {
            const float u = uncond.empty() ? entry.first : uncond[entry.second];
            guided.emplace_back(u + (entry.first - u) * cfg, entry.second);
        }
    }
    std::sort(guided.begin(), guided.end(), std::greater<>());
    if (temperature <= 0.0f) {
        return tok_audio_end + guided.front().second;
    }
    const float limit = guided[std::min(guided.size(), size_t(top_k)) - 1].first;
    std::vector<double> probabilities;
    double sum = 0.0;
    for (const auto & entry : guided) {
        if (entry.first < limit) {
            break;
        }
        probabilities.push_back(std::exp(double(entry.first - guided.front().first) / temperature));
        sum += probabilities.back();
    }
    double draw = std::uniform_real_distribution<double>(0.0, sum)(rng);
    for (size_t i = 0; i < probabilities.size(); ++i) {
        draw -= probabilities[i];
        if (draw <= 0.0) {
            return tok_audio_end + guided[i].second;
        }
    }
    return tok_audio_end + guided[probabilities.size() - 1].second;
}

} // namespace

std::vector<float> mtmd_music3_generate(const char * path, const llama_model * model, llama_context * ctx,
        bool use_gpu, llama_flash_attn_type flash_attn, const std::string & prompt, int max_frames,
        float temperature, float cfg_scale, int flow_steps, uint32_t seed) {
    const int width = llama_model_n_embd_inp(model);
    const int threads = llama_n_threads(ctx);
    clip_context_params pp {};
    pp.use_gpu = use_gpu;
    pp.flash_attn_type = static_cast<clip_flash_attn_type>(flash_attn);
    auto * pool = llama_model_ssd_weights(model);
    if (pool) {
        pp.ssd_services = llama_ssd_context_services(ctx);
        pp.use_gpu &= pp.ssd_services != nullptr;
    }
    if (llama_model_n_devices(model) > 0) {
        pp.preferred_device = llama_model_get_device(model, 0);
    }
    const std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(
            clip_init_music_generator(path, pp, pool, "minimax_music3_gen", width), clip_free);
    const music3_weights weights(clip.get());

    const auto * vocab = llama_model_get_vocab(model);
    if (llama_vocab_n_tokens(vocab) < tok_code0 + n_semantic || prompt.empty() ||
            prompt.size() > size_t(std::numeric_limits<int32_t>::max() - 16)) {
        throw std::runtime_error("invalid MiniMax Music3 vocabulary or prompt");
    }
    std::vector<llama_token> tokens(prompt.size() + 16);
    const int n_prompt = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), false, true);
    if (n_prompt < 3 || n_prompt > 5000 || tokens[0] != tok_im_start || tokens[n_prompt - 1] != tok_audio_start) {
        throw std::runtime_error("MiniMax Music3 needs its embedded tags-and-lyrics prompt template");
    }
    tokens.resize(n_prompt);

    const bool use_cfg = cfg_scale != 1.0f;
    const int n_seq = use_cfg ? 2 : 1;
    const int context = llama_n_ctx_seq(ctx);
    if (llama_n_seq_max(ctx) < uint32_t(n_seq) || int64_t(n_prompt + 1) * n_seq > context) {
        throw std::runtime_error("MiniMax Music3 prompt and guidance sequences do not fit the context");
    }
    const int frames_limit = max_frames < 0 ? 9000 : std::min(max_frames, 9000);
    if (frames_limit == 0) {
        throw std::runtime_error("MiniMax Music3 needs at least one output frame");
    }
    if (!std::isfinite(temperature) || !std::isfinite(cfg_scale) || cfg_scale <= 0.0f ||
            flow_steps < 1 || flow_steps > 1000) {
        throw std::runtime_error("invalid MiniMax Music3 flow or sampling parameters");
    }
    const uint32_t seed_used = seed == UINT32_MAX ? std::random_device{}() : seed;
    std::mt19937 sampler_rng(seed_used), generator_rng(seed_used);
    semantic_logits logit_rows[2];
    std::vector<float> hidden(size_t(n_seq) * width);
    llama_set_embeddings(ctx, true);

    auto save = [&](int sequence, int row) {
        const auto * logits = llama_get_logits_ith(ctx, row);
        const auto * embd = llama_get_embeddings_ith(ctx, row);
        if (!logits || !embd) {
            throw std::runtime_error("MiniMax Music3 backbone did not return logits and hidden rows");
        }
        auto & current = logit_rows[sequence];
        current.assign(logits + tok_audio_end, logits + tok_code0 + n_semantic);
        std::copy_n(embd, width, hidden.data() + size_t(sequence) * width);
    };
    for (int s = 0; s < n_seq; ++s) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), s, 0, -1)) {
            throw std::runtime_error("could not reset a MiniMax Music3 KV sequence");
        }
        if (s) {
            std::fill(tokens.begin() + 1, tokens.end() - 2, tok_audio_cfg);
        }
        for (int offset = 0; offset < n_prompt;) {
            const int n = std::min(n_prompt - offset, int(llama_n_batch(ctx)));
            std::vector<llama_pos> pos(n);
            std::vector<int32_t> n_ids(n, 1);
            llama_seq_id seq = s;
            std::vector<llama_seq_id *> ids(n, &seq);
            std::vector<int8_t> output(n, 0);
            output.back() = offset + n == n_prompt;
            for (int j = 0; j < n; ++j) {
                pos[j] = offset + j;
            }
            const llama_batch batch {n, tokens.data() + offset, nullptr, pos.data(), n_ids.data(), ids.data(), output.data()};
            if (llama_decode(ctx, batch) != 0) {
                throw std::runtime_error("MiniMax Music3 prompt prefill failed");
            }
            offset += n;
        }
        save(s, -1);
    }

    constexpr size_t win_frames = 200;
    constexpr size_t win_hop = 100;
    constexpr size_t crop_left  = 86 * vae_ratio * 2;
    constexpr size_t crop_right = (344 - 86) * vae_ratio * 2;
    size_t windows = 0;
    size_t dropped = 0;
    int emitted = 0;
    const clip_image_f32 dummy{1, 1, {}};
    std::vector<float> condition_rows, pcm;
    flow_state flow;
    auto render = [&](bool last) {
        const size_t start = windows * win_hop;
        const size_t end = std::min(start + win_frames, size_t(emitted));
        auto frames = music3_render_window(clip.get(), weights, threads,
                condition_rows.data() + (start - dropped) * width, int(end - start), flow_steps, generator_rng, flow);
        const size_t left = windows == 0 ? 0 : crop_left;
        const size_t right = last ? 0 : crop_right;
        if (frames.size() < left + right) {
            throw std::runtime_error("MiniMax Music3 overlap exceeds the generated audio window");
        }
        pcm.insert(pcm.end(), frames.begin() + left, frames.end() - right);
        ++windows;
        const size_t advance = std::min(windows * win_hop, size_t(emitted));
        condition_rows.erase(condition_rows.begin(), condition_rows.begin() + (advance - dropped) * width);
        dropped = advance;
    };

    for (llama_pos pos = n_prompt; emitted < frames_limit; ++pos) {
        const llama_token token = music3_sample(logit_rows[0], logit_rows[1], cfg_scale, temperature, sampler_rng);
        if (token == tok_audio_end) {
            break;
        }
        const int32_t code0 = token - tok_code0;
        std::vector<float> embd, condition, codes;
        {
            music3_graph builder(clip.get(), dummy, weights, music3_stage::depth, n_seq, cfg_scale, temperature);
            std::vector<clip_audio_input> inputs = {
                {"inp_feats", hidden.data(), hidden.size() * sizeof(float)}, {"inp_code0", &code0, sizeof(code0)},
            };
            float random[n_residual];
            if (temperature > 0.0f) {
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                for (auto & r : random) {
                    r = uniform(generator_rng);
                }
                inputs.push_back({"inp_rand", random, sizeof(random)});
            }
            clip_audio_generator_eval(clip.get(), threads, builder.build(), inputs,
                    {{"out_codes", codes}, {"out_feats", condition}, {"out_embd", embd}});
        }
        if (condition.size() != size_t(width) || embd.size() != size_t(width) || codes.size() != n_residual + 1) {
            throw std::runtime_error("invalid MiniMax Music3 depth decoder outputs");
        }
        // The first row updates the backbone only, as in the published pipeline.
        if (pos > n_prompt) {
            condition_rows.insert(condition_rows.end(), condition.begin(), condition.end());
            ++emitted;
            while (size_t(emitted) > windows * win_hop + win_frames) {
                render(false);
            }
            if (emitted == frames_limit) {
                break;
            }
        }
        if (int64_t(pos + 1) * n_seq > context) {
            break;
        }
        llama_pos positions[] = {pos, pos};
        int32_t n_ids[] = {1, 1};
        llama_seq_id seqs[] = {0, 1};
        llama_seq_id * ids[] = {&seqs[0], &seqs[1]};
        int8_t output[] = {1, 1};
        if (use_cfg) {
            embd.resize(2 * size_t(width));
            std::copy_n(embd.data(), width, embd.data() + width);
        }
        const llama_batch batch {n_seq, nullptr, embd.data(), positions, n_ids, ids, output};
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("MiniMax Music3 semantic feedback decode failed");
        }
        for (int s = 0; s < n_seq; ++s) {
            save(s, s);
        }
    }
    if (!emitted) {
        throw std::runtime_error("MiniMax Music3 stopped before the first audio frame");
    }
    while (windows == 0 || windows * win_hop + win_hop < size_t(emitted)) {
        const bool last = (windows + 2) * win_hop >= size_t(emitted);
        render(last);
        if (last) {
            break;
        }
    }
    return pcm;
}
