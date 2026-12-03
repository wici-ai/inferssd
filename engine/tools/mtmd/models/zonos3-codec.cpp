#include "../mtmd-zonos3-codec.h"

#include "../clip-graph.h"
#include "../mtmd-audio.h"
#include "../zonos3-speaker.h"
#include "src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>

namespace {

constexpr int n_stages = 5;
constexpr int stage_ctx[n_stages] = {150, 300, 480, 480, 480};
constexpr int head_dim = 64;
constexpr float ln_eps = 1e-5f;
constexpr float convnext_eps = 1e-6f;
constexpr int hop = 184;
constexpr int n_fft[2] = {736, 2208};
constexpr int rs_orig = 736;
constexpr int rs_new = 735;
constexpr int spectrogram_width = n_fft[0] + n_fft[1] + 4;
constexpr size_t codec_chunk_frames = 8;
constexpr char hidden_input[] = "inp_hidden";
constexpr char code_input[] = "inp_codes";
constexpr char keep_input[] = "inp_keep";
constexpr char codec_output[] = "out_feats";

struct zonos3_weights {
    struct convnext {
        ggml_tensor * dw_w   = nullptr; // [K, C]
        ggml_tensor * dw_b   = nullptr;
        ggml_tensor * norm_w = nullptr;
        ggml_tensor * norm_b = nullptr;
        ggml_tensor * pw1_w  = nullptr;
        ggml_tensor * pw1_b  = nullptr;
        ggml_tensor * pw2_w  = nullptr;
        ggml_tensor * pw2_b  = nullptr;
    };
    struct layer {
        ggml_tensor * norm1_w    = nullptr;
        ggml_tensor * norm1_b    = nullptr;
        ggml_tensor * qkv_w      = nullptr;
        ggml_tensor * wo_w       = nullptr;
        ggml_tensor * attn_scale = nullptr;
        ggml_tensor * norm2_w    = nullptr;
        ggml_tensor * norm2_b    = nullptr;
        ggml_tensor * ffn1_w     = nullptr;
        ggml_tensor * ffn2_w     = nullptr;
        ggml_tensor * ffn_scale  = nullptr;
    };
    struct stage {
        ggml_tensor * in_w  = nullptr;
        ggml_tensor * out_w = nullptr; // nullptr in the last stage
        std::vector<layer> layers;
    };

    ggml_tensor * sem_table = nullptr; // folded through its out_proj
    ggml_tensor * sem_bias  = nullptr;
    std::vector<convnext> sem;
    ggml_tensor * sem_out_w = nullptr;
    ggml_tensor * sem_out_b = nullptr;
    ggml_tensor * res_table = nullptr; // merged
    ggml_tensor * res_bias  = nullptr; // [latent, n_codebooks - 1]

    std::vector<stage> stages;

    std::vector<convnext> head;
    ggml_tensor * head_norm_w = nullptr;
    ggml_tensor * head_norm_b = nullptr;
    ggml_tensor * head_out_w  = nullptr; // both iSTFT branches
    ggml_tensor * head_out_b  = nullptr;

    ggml_tensor * code_head = nullptr;
    ggml_tensor * code_embd = nullptr;
    ggml_tensor * mixer = nullptr;
    ggml_tensor * resample = nullptr;

    explicit zonos3_weights(clip_ctx * clip);
    bool legacy_bias() const { return res_bias->ne[1] == 1; }
};

struct state_slot {
    std::string name;
    int64_t ne0;
    int64_t ne1;
};

struct codec_tensors {
    clip_ctx * clip;

    ggml_tensor * get(const std::string & name, bool required = true) const {
        auto * tensor = clip_audio_generator_tensor(clip, name.c_str());
        if (!tensor && required) {
            throw std::runtime_error("missing Zonos3 tensor " + name);
        }
        return tensor;
    }

    ggml_tensor * matrix(const std::string & name, int64_t in, int64_t out = 0) const {
        auto * tensor = get(name);
        if (!ggml_is_matrix(tensor) || tensor->ne[0] != in || (out && tensor->ne[1] != out)) {
            throw std::runtime_error("invalid Zonos3 matrix " + name);
        }
        return tensor;
    }

    ggml_tensor * vector(const std::string & name, int64_t width) const {
        auto * tensor = get(name);
        if (!ggml_is_vector(tensor) || tensor->ne[0] != width || tensor->type != GGML_TYPE_F32) {
            throw std::runtime_error("invalid Zonos3 vector " + name);
        }
        return tensor;
    }

    void convnext(const std::string & base, int64_t width, std::vector<zonos3_weights::convnext> & blocks) const {
        for (size_t i = 0; ; ++i) {
            const auto name = base + std::to_string(i);
            auto * depthwise = get(name + ".dw.weight", false);
            if (!depthwise) {
                break;
            }
            if (depthwise->type != GGML_TYPE_F32 || !ggml_is_matrix(depthwise) ||
                    depthwise->ne[0] < 2 || depthwise->ne[1] != width) {
                throw std::runtime_error("invalid Zonos3 depthwise convolution " + name);
            }
            auto & block = blocks.emplace_back();
            block.dw_w = depthwise;
            block.dw_b = vector(name + ".dw.bias", width);
            block.norm_w = vector(name + ".norm.weight", width);
            block.norm_b = vector(name + ".norm.bias", width);
            block.pw1_w = matrix(name + ".pw1.weight", width);
            block.pw1_b = vector(name + ".pw1.bias", block.pw1_w->ne[1]);
            block.pw2_w = matrix(name + ".pw2.weight", block.pw1_w->ne[1], width);
            block.pw2_b = vector(name + ".pw2.bias", width);
        }
        if (blocks.empty()) {
            throw std::runtime_error("missing Zonos3 ConvNeXt blocks " + base);
        }
    }
};

zonos3_weights::zonos3_weights(clip_ctx * clip) {
    const codec_tensors t{clip};
    const int64_t talker_width = clip_n_mmproj_embd(clip);
    code_head = t.matrix("a.gen.code.head.weight", talker_width, zonos3_head_size * zonos3_codebooks);
    code_embd = t.matrix("a.gen.code.out_embd.weight", talker_width, zonos3_head_size * zonos3_codebooks);

    constexpr int n_residual = zonos3_codebooks - 1;
    sem_table = t.get("a.gen.wav.sem.table");
    sem_bias = t.vector("a.gen.wav.sem.bias", sem_table->ne[0]);
    t.convnext("a.gen.wav.sem.", sem_table->ne[0], sem);
    sem_out_w = t.matrix("a.gen.wav.sem.out.weight", sem_table->ne[0]);
    sem_out_b = t.vector("a.gen.wav.sem.out.bias", sem_out_w->ne[1]);
    res_table = t.matrix("a.gen.wav.res.table", sem_out_w->ne[1], n_residual * zonos3_codebook_size);
    res_bias = t.matrix("a.gen.wav.res.bias", sem_out_w->ne[1]);
    if (!ggml_is_matrix(sem_table) || sem_table->ne[1] != zonos3_codebook_size ||
            res_bias->type != GGML_TYPE_F32 || (!legacy_bias() && res_bias->ne[1] != n_residual)) {
        throw std::runtime_error("invalid Zonos3 residual codebook layout");
    }

    int64_t previous_width = sem_out_w->ne[1];
    for (int s = 0; s < n_stages; ++s) {
        auto & stage = stages.emplace_back();
        const auto name = "a.gen.wav.stage." + std::to_string(s);
        stage.in_w = t.matrix(name + ".in.weight", previous_width);
        const auto width = stage.in_w->ne[1];
        if (width % head_dim != 0) {
            throw std::runtime_error("invalid Zonos3 attention width " + name);
        }
        for (size_t il = 0; ; ++il) {
            const auto layer_name = name + ".blk." + std::to_string(il);
            if (!t.get(layer_name + ".qkv.weight", false)) {
                break;
            }
            auto & layer = stage.layers.emplace_back();
            layer.norm1_w    = t.vector(layer_name + ".norm1.weight", width);
            layer.norm1_b    = t.vector(layer_name + ".norm1.bias", width);
            layer.qkv_w      = t.matrix(layer_name + ".qkv.weight", width, width * 3);
            layer.wo_w       = t.matrix(layer_name + ".wo.weight", width, width);
            layer.attn_scale = t.vector(layer_name + ".attn_scale", width);
            layer.norm2_w    = t.vector(layer_name + ".norm2.weight", width);
            layer.norm2_b    = t.vector(layer_name + ".norm2.bias", width);
            layer.ffn1_w     = t.matrix(layer_name + ".ffn1.weight", width);
            layer.ffn2_w     = t.matrix(layer_name + ".ffn2.weight", layer.ffn1_w->ne[1], width);
            layer.ffn_scale  = t.vector(layer_name + ".ffn_scale", width);
        }
        if (stage.layers.empty()) {
            throw std::runtime_error("missing Zonos3 attention layers " + name);
        }

        stage.out_w = t.get(name + ".out.weight", false);
        if (stage.out_w && (!ggml_is_matrix(stage.out_w) || stage.out_w->ne[0] != width)) {
            throw std::runtime_error("invalid Zonos3 stage output " + name);
        }
        previous_width = stage.out_w ? stage.out_w->ne[1] : width;
        if (s + 1 < n_stages) {
            if (previous_width % 2 != 0) {
                throw std::runtime_error("invalid Zonos3 upsampling width " + name);
            }
            previous_width /= 2;
        }
    }

    t.convnext("a.gen.wav.head.", previous_width, head);
    head_norm_w = t.vector("a.gen.wav.head.norm.weight", previous_width);
    head_norm_b = t.vector("a.gen.wav.head.norm.bias", previous_width);
    head_out_w = t.matrix("a.gen.wav.head.out.weight", previous_width, spectrogram_width);
    head_out_b = t.vector("a.gen.wav.head.out.bias", spectrogram_width);
    mixer = t.get("a.gen.wav.mixer.weight");
    resample = t.get("a.gen.wav.resample.weight");
    if (mixer->type != GGML_TYPE_F32 || !ggml_is_matrix(mixer) || mixer->ne[0] % 2 != 1 || mixer->ne[1] != 2 ||
            resample->type != GGML_TYPE_F32 || !ggml_is_matrix(resample) ||
            resample->ne[1] != rs_new || resample->ne[0] < rs_orig || (resample->ne[0] - rs_orig) % 2 != 0) {
        throw std::runtime_error("invalid Zonos3 mixer or resampler geometry");
    }
}

std::vector<state_slot> decoder_state_slots(const zonos3_weights & z) {
    std::vector<state_slot> slots;
    slots.push_back({"pos", 1, 1});
    for (size_t i = 0; i < z.sem.size(); i++) {
        slots.push_back({"sem_conv_" + std::to_string(i), z.sem[i].dw_w->ne[0] - 1, z.sem[i].dw_w->ne[1]});
    }
    for (size_t s = 0; s < z.stages.size(); s++) {
        const int64_t d = z.stages[s].layers.empty() ? 0 : z.stages[s].layers[0].wo_w->ne[1];
        for (size_t il = 0; il < z.stages[s].layers.size(); il++) {
            const std::string sfx = std::to_string(s) + "_" + std::to_string(il);
            slots.push_back({"tfm_k_" + sfx, d, stage_ctx[s] - 1});
            slots.push_back({"tfm_v_" + sfx, d, stage_ctx[s] - 1});
        }
    }
    for (size_t i = 0; i < z.head.size(); i++) {
        slots.push_back({"head_conv_" + std::to_string(i), z.head[i].dw_w->ne[0] - 1, z.head[i].dw_w->ne[1]});
    }
    return slots;
}

enum class codec_stage { logits, embedding, spectrogram };

const clip_image_f32 graph_shape{1, 1, {}};

struct zonos3_codec_graph final : clip_graph {
    zonos3_codec_graph(clip_ctx * clip, const zonos3_weights & weights, codec_stage stage, int n_frames = 0)
        : clip_graph(clip, graph_shape), z(weights), stage(stage), n_frames(n_frames) {}

    ggml_cgraph * build() override;

private:
    const zonos3_weights & z;
    const codec_stage stage;
    const int n_frames;
    std::map<std::string, ggml_tensor *> state_in;
    std::vector<std::pair<std::string, ggml_tensor *>> state_out;

    ggml_cgraph * build_gen_wav();
    ggml_tensor * convnext(ggml_tensor * x, const zonos3_weights::convnext & b, const std::string & name);
    ggml_tensor * moss_layer(ggml_tensor * x, const zonos3_weights::layer & l, int s, int il, ggml_tensor * base);
};

ggml_cgraph * zonos3_codec_graph::build() {
    if (stage == codec_stage::spectrogram) {
        return build_gen_wav();
    }
    ggml_tensor * result;
    if (stage == codec_stage::logits) {
        auto * hidden = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_mmproj_embd);
        ggml_set_name(hidden, hidden_input);
        ggml_set_input(hidden);
        constexpr float softcap = 15.0f;
        auto * logits = ggml_mul_mat(ctx0, z.code_head, hidden);
        result = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f / softcap)), softcap);
    } else {
        auto * codes = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, zonos3_codebooks);
        ggml_set_name(codes, code_input);
        ggml_set_input(codes);
        auto * rows = ggml_get_rows(ctx0, z.code_embd, codes);
        result = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, rows)));
        result = ggml_reshape_2d(ctx0, result, n_mmproj_embd, 1);
    }
    ggml_set_name(result, codec_output);
    ggml_set_output(result);
    ggml_build_forward_expand(gf, result);
    return gf;
}

static ggml_tensor * zonos3_layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), w), b);
}

// causal ConvNeXt block, the conv history is kept in the state
ggml_tensor * zonos3_codec_graph::convnext(ggml_tensor * x, const zonos3_weights::convnext & b, const std::string & state_name) {
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t K = b.dw_w->ne[0];

    ggml_tensor * hist = state_in.at(state_name); // [K - 1, C]
    ggml_tensor * xt   = ggml_concat(ctx0, hist, ggml_cont(ctx0, ggml_transpose(ctx0, x)), 0); // [K - 1 + T, C]
    state_out.push_back({state_name, ggml_cont(ctx0, ggml_view_2d(ctx0, xt, K - 1, C, xt->nb[1], (size_t) T * xt->nb[0]))});

    ggml_tensor * h = ggml_ssm_conv(ctx0, ggml_reshape_3d(ctx0, xt, K - 1 + T, C, 1), b.dw_w); // [C, T, 1]
    h = ggml_add(ctx0, ggml_reshape_2d(ctx0, h, C, T), b.dw_b);
    h = zonos3_layer_norm(ctx0, h, b.norm_w, b.norm_b, convnext_eps);
    h = ggml_gelu_erf(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, b.pw1_w, h), b.pw1_b));
    h = ggml_add(ctx0, ggml_mul_mat(ctx0, b.pw2_w, h), b.pw2_b);
    return ggml_add(ctx0, x, h);
}

// windowed causal MOSS layer, adapted from qwen3tts code2wav tfm_layer_forward()
ggml_tensor * zonos3_codec_graph::moss_layer(ggml_tensor * x, const zonos3_weights::layer & l, int s, int il, ggml_tensor * base) {
    const int64_t d      = x->ne[0];
    const int64_t N      = x->ne[1];
    const int64_t n_head = d / head_dim;
    const int64_t W      = stage_ctx[s];
    const int64_t prefix = W - 1;
    const int64_t n_kv   = prefix + N;
    const std::string sfx = std::to_string(s) + "_" + std::to_string(il);

    ggml_tensor * h   = zonos3_layer_norm(ctx0, x, l.norm1_w, l.norm1_b, ln_eps);
    ggml_tensor * qkv = ggml_mul_mat(ctx0, l.qkv_w, h); // [3d, N]
    auto section = [&](int i) {
        return ggml_cont(ctx0, ggml_view_3d(ctx0, qkv, head_dim, n_head, N, ggml_row_size(qkv->type, head_dim), qkv->nb[1],
                                            ggml_row_size(qkv->type, i * d)));
    };

    ggml_tensor * pos = ggml_cast(ctx0, ggml_add(ctx0, ggml_arange(ctx0, 0.0f, (float) N, 1.0f), base), GGML_TYPE_I32);
    ggml_tensor * q = ggml_rope_ext(ctx0, section(0), pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * k = ggml_rope_ext(ctx0, section(1), pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * v = section(2);

    ggml_tensor * k_full = ggml_concat(ctx0, state_in.at("tfm_k_" + sfx), ggml_reshape_2d(ctx0, k, d, N), 1); // [d, n_kv]
    ggml_tensor * v_full = ggml_concat(ctx0, state_in.at("tfm_v_" + sfx), ggml_reshape_2d(ctx0, v, d, N), 1);
    state_out.push_back({"tfm_k_" + sfx, ggml_cont(ctx0, ggml_view_2d(ctx0, k_full, d, prefix, k_full->nb[1], (size_t) N * k_full->nb[1]))});
    state_out.push_back({"tfm_v_" + sfx, ggml_cont(ctx0, ggml_view_2d(ctx0, v_full, d, prefix, v_full->nb[1], (size_t) N * v_full->nb[1]))});

    // key j is visible to query i iff 0 <= (prefix + i) - j < W and j >= prefix - base (cold start)
    ggml_tensor * pos_k = ggml_reshape_2d(ctx0, ggml_arange(ctx0, 0.0f, (float) n_kv, 1.0f), n_kv, 1);
    ggml_tensor * pos_q = ggml_reshape_2d(ctx0, ggml_arange(ctx0, (float) prefix, (float) (prefix + N), 1.0f), 1, N);
    ggml_tensor * diff  = ggml_sub(ctx0, ggml_repeat_4d(ctx0, pos_q, n_kv, N, 1, 1), pos_k); // [n_kv, N]
    ggml_tensor * keep  = ggml_mul(ctx0, ggml_step(ctx0, ggml_scale_bias(ctx0, diff, 1.0f, 0.5f)),
                                         ggml_step(ctx0, ggml_scale_bias(ctx0, diff, -1.0f, (float) W - 0.5f)));
    keep = ggml_mul(ctx0, keep, ggml_step(ctx0, ggml_scale_bias(ctx0, ggml_add(ctx0, pos_k, base), 1.0f, 0.5f - (float) prefix)));
    ggml_tensor * mask = ggml_reshape_4d(ctx0, ggml_log(ctx0, keep), n_kv, N, 1, 1); // 0 = keep, -inf = masked
    if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
        mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
    }

    ggml_tensor * attn = build_attn(l.wo_w, nullptr,
                                    ggml_reshape_4d(ctx0, q, head_dim, n_head, N, 1),
                                    ggml_reshape_4d(ctx0, k_full, head_dim, n_head, n_kv, 1),
                                    ggml_reshape_4d(ctx0, v_full, head_dim, n_head, n_kv, 1),
                                    mask, 1.0f / sqrtf((float) head_dim), il);
    x = ggml_add(ctx0, x, ggml_mul(ctx0, attn, l.attn_scale));

    h = zonos3_layer_norm(ctx0, x, l.norm2_w, l.norm2_b, ln_eps);
    h = ggml_mul_mat(ctx0, l.ffn2_w, ggml_gelu_erf(ctx0, ggml_mul_mat(ctx0, l.ffn1_w, h)));
    return ggml_add(ctx0, x, ggml_mul(ctx0, h, l.ffn_scale));
}

ggml_cgraph * zonos3_codec_graph::build_gen_wav() {
    const int64_t T = n_frames;

    for (const auto & slot : decoder_state_slots(z)) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, slot.ne0, slot.ne1);
        ggml_set_name(t, ("state_in_" + slot.name).c_str());
        ggml_set_input(t);
        state_in[slot.name] = t;
    }

    // codebook-major, residual codes are rows of the merged table
    ggml_tensor * inp_codes = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T * zonos3_codebooks);
    ggml_set_name(inp_codes, code_input);
    ggml_set_input(inp_codes);
    auto codes_of = [&](int c) {
        return ggml_view_1d(ctx0, inp_codes, T, (size_t) c * T * ggml_element_size(inp_codes));
    };

    // 1 for a known residual code, 0 for a missing one (early decode of a frame), codebook-major
    ggml_tensor * inp_keep = nullptr;
    if (!z.legacy_bias()) {
        inp_keep = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, T * (zonos3_codebooks - 1));
        ggml_set_name(inp_keep, keep_input);
        ggml_set_input(inp_keep);
    }

    ggml_tensor * x = ggml_add(ctx0, ggml_get_rows(ctx0, z.sem_table, codes_of(0)), z.sem_bias); // [semantic_dim, T]
    for (size_t i = 0; i < z.sem.size(); i++) {
        x = convnext(x, z.sem[i], "sem_conv_" + std::to_string(i));
    }
    x = ggml_add(ctx0, ggml_mul_mat(ctx0, z.sem_out_w, x), z.sem_out_b); // [latent, T]
    for (int c = 1; c < zonos3_codebooks; c++) {
        auto * residual = ggml_get_rows(ctx0, z.res_table, codes_of(c));
        if (inp_keep) {
            auto * bias = ggml_view_1d(ctx0, z.res_bias, z.res_bias->ne[0], (size_t) (c - 1) * z.res_bias->nb[1]);
            auto * keep = ggml_view_2d(ctx0, inp_keep, 1, T, inp_keep->nb[0], (size_t) (c - 1) * T * inp_keep->nb[0]);
            residual = ggml_mul(ctx0, ggml_add(ctx0, residual, bias), keep);
        }
        x = ggml_add(ctx0, x, residual);
    }
    // The original public projector stored the sum of the nine codebook biases.
    if (z.legacy_bias()) {
        x = ggml_add(ctx0, x, z.res_bias);
    }
    cb(x, "zac_latent", -1);

    ggml_tensor * frames = ggml_reshape_1d(ctx0, state_in.at("pos"), 1);
    int cpf = 1; // positions per frame
    for (int s = 0; s < n_stages; s++) {
        const auto & st = z.stages[s];
        x = ggml_mul_mat(ctx0, st.in_w, x);
        ggml_tensor * base = ggml_scale(ctx0, frames, (float) cpf);
        for (size_t il = 0; il < st.layers.size(); il++) {
            x = moss_layer(x, st.layers[il], s, (int) il, base);
        }
        if (st.out_w) {
            x = ggml_mul_mat(ctx0, st.out_w, x);
        }
        if (s + 1 < n_stages) {
            // patch up x2: out[ch, 2t + j] = in[2ch + j, t]
            const int64_t C = x->ne[0], N = x->ne[1];
            x = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, x, 2, C / 2, N), 1, 0, 2, 3));
            x = ggml_reshape_2d(ctx0, x, C / 2, 2 * N);
            cpf *= 2;
        }
        cb(x, "zac_stage_out", s);
    }
    state_out.push_back({"pos", ggml_scale_bias(ctx0, state_in.at("pos"), 1.0f, (float) T)});

    for (size_t i = 0; i < z.head.size(); i++) {
        x = convnext(x, z.head[i], "head_conv_" + std::to_string(i));
    }
    x = zonos3_layer_norm(ctx0, x, z.head_norm_w, z.head_norm_b, convnext_eps);
    ggml_tensor * spec = ggml_add(ctx0, ggml_mul_mat(ctx0, z.head_out_w, x), z.head_out_b); // [n_fft0 + 2 + n_fft1 + 2, 16T]
    ggml_set_name(spec, codec_output);
    ggml_set_output(spec);
    ggml_build_forward_expand(gf, spec);

    for (auto & slot : state_out) {
        ggml_set_name(slot.second, ("state_out_" + slot.first).c_str());
        ggml_set_output(slot.second);
        ggml_build_forward_expand(gf, slot.second);
    }
    return gf;
}

std::vector<float> read_f32(const ggml_tensor * tensor) {
    std::vector<float> values(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error(std::string("nonfinite Zonos3 tensor ") + tensor->name);
    }
    return values;
}

} // namespace

struct mtmd_zonos3_codec {
    using clip_owner = std::unique_ptr<clip_ctx, decltype(&clip_free)>;
    clip_owner clip;
    zonos3_weights weights;
    const int n_threads;
    const int width;
    std::vector<std::string> voices;
    std::map<std::string, std::vector<float>> state;
    std::unique_ptr<mtmd_audio_zonos3_synth> synth;

    mtmd_zonos3_codec(clip_owner ctx, int threads, int width, std::vector<std::string> voices)
        : clip(std::move(ctx)), weights(clip.get()), n_threads(threads), width(width), voices(std::move(voices)) {}

    std::vector<float> compute(codec_stage stage, const clip_audio_input & input) const {
        zonos3_codec_graph graph(clip.get(), weights, stage);
        std::vector<float> result;
        clip_audio_generator_eval(clip.get(), n_threads, graph.build(), {input}, {{codec_output, result}});
        return result;
    }

    void decode(const int32_t * frames, int n_frames, std::vector<float> & pcm) {
        std::vector<int32_t> codes(size_t(n_frames) * zonos3_codebooks);
        std::vector<float> keep(size_t(n_frames) * (zonos3_codebooks - 1), 1.0f);
        for (int f = 0; f < n_frames; ++f) {
            for (int c = 0; c < zonos3_codebooks; ++c) {
                int32_t code = frames[f * zonos3_codebooks + c];
                if (code == -1) {
                    keep[(c - 1) * n_frames + f] = 0.0f;
                    code = 0;
                }
                codes[c * n_frames + f] = code + std::max(c - 1, 0) * zonos3_codebook_size;
            }
        }

        if (!synth) {
            for (const auto & slot : decoder_state_slots(weights)) {
                state.emplace(slot.name, std::vector<float>(size_t(slot.ne0) * slot.ne1, 0.0f));
            }
            synth = std::make_unique<mtmd_audio_zonos3_synth>(read_f32(weights.mixer), read_f32(weights.resample),
                n_fft[0], n_fft[1], hop, rs_orig, rs_new);
        }

        zonos3_codec_graph codec_graph(clip.get(), weights, codec_stage::spectrogram, n_frames);
        auto * graph = codec_graph.build();
        std::vector<float> spec;
        std::vector<clip_audio_input> inputs{{code_input, codes.data(), codes.size() * sizeof(int32_t)}};
        if (!weights.legacy_bias()) {
            inputs.push_back({keep_input, keep.data(), keep.size() * sizeof(float)});
        }
        std::vector<clip_audio_output> outputs{{codec_output, spec}};
        for (auto & slot : state) {
            auto * in = ggml_graph_get_tensor(graph, ("state_in_" + slot.first).c_str());
            auto * out = ggml_graph_get_tensor(graph, ("state_out_" + slot.first).c_str());
            inputs.push_back({in->name, slot.second.data(), slot.second.size() * sizeof(float)});
            outputs.push_back({out->name, slot.second});
        }
        clip_audio_generator_eval(clip.get(), n_threads, graph, inputs, outputs);
        if (spec.size() != size_t(n_frames) * (1 << (n_stages - 1)) * spectrogram_width) {
            throw std::runtime_error("invalid Zonos3 output spectrogram dimensions");
        }
        synth->push(spec.data(), spec.size() / spectrogram_width, pcm);
    }
};

mtmd_zonos3_codec * mtmd_zonos3_codec_init(const char * path, const llama_model * model,
        llama_context * ctx, const llama_model_params & placement, bool use_gpu, bool flash_attention) {
    clip_context_params params{};
    params.ssd_services = llama_ssd_context_services(ctx);
    params.flash_attn_type = flash_attention ? CLIP_FLASH_ATTN_TYPE_ENABLED : CLIP_FLASH_ATTN_TYPE_DISABLED;
    params.use_gpu = use_gpu && placement.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
    if (params.use_gpu) {
        params.preferred_device = llama_model_get_device(model, 0);
        if (ggml_backend_dev_type(params.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META) {
            params.preferred_device = placement.devices ? placement.devices[0] : nullptr;
        }
    }
    const int width = llama_model_n_embd(model);
    const int threads = llama_n_threads(ctx);
    std::vector<std::string> voices;
    mtmd_zonos3_codec::clip_owner clip(
        clip_init_zonos3(path, params, llama_model_ssd_weights(model), width, voices), clip_free);
    return new mtmd_zonos3_codec(std::move(clip), threads, width, std::move(voices));
}

void mtmd_zonos3_codec_free(mtmd_zonos3_codec * codec) {
    delete codec;
}

const std::vector<std::string> & mtmd_zonos3_codec_voices(const mtmd_zonos3_codec * codec) {
    return codec->voices;
}

std::vector<float> mtmd_zonos3_codec_voice(const mtmd_zonos3_codec * codec, const std::string & name) {
    const auto & names = codec->voices;
    if (name.empty() && names.empty()) {
        return {};
    }
    const auto & selected = name.empty() ? names.front() : name;
    const auto match = std::find_if(names.begin(), names.end(), [&](const std::string & key) {
        return std::equal(key.begin(), key.end(), selected.begin(), selected.end(),
            [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); });
    });
    if (match == names.end()) {
        throw std::runtime_error("unknown Zonos3 voice " + selected);
    }
    return read_f32(codec_tensors{codec->clip.get()}.get("voice." + *match));
}

std::vector<float> mtmd_zonos3_codec_logits(const mtmd_zonos3_codec * codec, const float * hidden) {
    if (!hidden) {
        throw std::runtime_error("Zonos3 requires a talker hidden state");
    }
    return codec->compute(codec_stage::logits, {hidden_input, hidden, size_t(codec->width) * sizeof(float)});
}

bool mtmd_zonos3_codec_has_speaker(const mtmd_zonos3_codec * codec) {
    return clip_audio_generator_tensor(codec->clip.get(), "a.spk.proj.weight") != nullptr;
}

std::vector<float> mtmd_zonos3_codec_speaker(const mtmd_zonos3_codec * codec, const std::vector<float> & pcm) {
    if (!mtmd_zonos3_codec_has_speaker(codec)) {
        throw std::runtime_error("this Zonos3 projector has no speaker reference encoder");
    }
    return zonos3_encode_mect_speaker(codec->clip.get(), codec->n_threads, codec->width, pcm);
}

std::vector<float> mtmd_zonos3_codec_embed(const mtmd_zonos3_codec * codec, const std::vector<int32_t> & row) {
    if (row.size() != zonos3_codebooks) {
        throw std::runtime_error("Zonos3 needs ten codes per talker row");
    }
    std::array<int32_t, zonos3_codebooks> codes;
    for (size_t c = 0; c < codes.size(); ++c) {
        if (row[c] < 0 || row[c] >= zonos3_head_size) {
            throw std::runtime_error("invalid Zonos3 talker code index");
        }
        codes[c] = row[c] + int32_t(c) * zonos3_head_size;
    }
    return codec->compute(codec_stage::embedding, {code_input, codes.data(), sizeof(codes)});
}

std::vector<float> mtmd_zonos3_codec_decode(mtmd_zonos3_codec * codec, const std::vector<int32_t> & frames) {
    if (frames.size() % zonos3_codebooks != 0) {
        throw std::runtime_error("Zonos3 requires whole codec frames");
    }
    for (size_t i = 0; i < frames.size(); ++i) {
        const int code = frames[i];
        const bool missing = code == -1 && i % zonos3_codebooks != 0 && !codec->weights.legacy_bias();
        if (!missing && (code < 0 || code >= zonos3_codebook_size)) {
            throw std::runtime_error("invalid Zonos3 codec index for this projector");
        }
    }
    std::vector<float> result;
    const size_t total = frames.size() / zonos3_codebooks;
    for (size_t offset = 0; offset < total; ) {
        const size_t count = std::min(codec_chunk_frames, total - offset);
        codec->decode(frames.data() + offset * zonos3_codebooks, int(count), result);
        offset += count;
    }
    return result;
}

std::vector<float> mtmd_zonos3_codec_flush(mtmd_zonos3_codec * codec) {
    std::vector<float> result;
    if (codec->synth) {
        codec->synth->flush(result);
        codec->synth.reset();
        codec->state.clear();
    }
    return result;
}
