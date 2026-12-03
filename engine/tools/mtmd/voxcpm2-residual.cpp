// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 The ggml authors
#include "voxcpm2-residual.h"
#include "mtmd-llama-weights.h"

#include "ggml-cpp.h"
#include "gguf.h"

#include <cmath>
#include <stdexcept>

llama_model * mtmd_voxcpm2_load_residual(const char * path, llama_model_params placement, ggml_ssd_weights * weights) {
    constexpr uint32_t head_dim = 128;
    constexpr uint32_t context = 8192;
    const std::string prefix = "a.gen.res.";
    mtmd_llama_weights source(path);
    const auto * header = source.metadata();
    const auto type = gguf_find_key(header, "clip.gen.audio.projector_type");
    const auto epsilon = gguf_find_key(header, "clip.gen.audio.attention.layer_norm_epsilon");
    if (type < 0 || gguf_get_kv_type(header, type) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(header, type)) != "voxcpm2_gen" ||
            epsilon < 0 || gguf_get_kv_type(header, epsilon) != GGUF_TYPE_FLOAT32) {
        throw std::runtime_error("invalid VoxCPM2 projector metadata");
    }
    const float eps = gguf_get_val_f32(header, epsilon);
    const auto * q = source.tensor(prefix + "blk.0.attn_q.weight");
    const auto * k = source.tensor(prefix + "blk.0.attn_k.weight");
    const auto * gate = source.tensor(prefix + "blk.0.ffn_gate.weight");
    if (!q || !k || !gate || !std::isfinite(eps) || eps <= 0.0f || !ggml_is_matrix(q) ||
            !ggml_is_matrix(k) || !ggml_is_matrix(gate) || q->ne[0] <= 0 || q->ne[1] <= 0 ||
            k->ne[1] <= 0 || gate->ne[1] <= 0 || q->ne[0] != k->ne[0] || q->ne[0] != gate->ne[0] ||
            q->ne[1] % head_dim || k->ne[1] % head_dim || q->ne[1] % k->ne[1] ||
            q->ne[0] > UINT32_MAX || q->ne[1] > UINT32_MAX || k->ne[1] > UINT32_MAX || gate->ne[1] > UINT32_MAX) {
        throw std::runtime_error("invalid VoxCPM2 residual transformer dimensions");
    }
    uint32_t n_layer = 0;
    while (source.tensor(prefix + "blk." + std::to_string(n_layer) + ".attn_norm.weight")) {
        ++n_layer;
    }
    if (!n_layer) {
        throw std::runtime_error("VoxCPM2 projector has no residual transformer blocks");
    }

    // The residual LM uses the existing Granite graph with RoPE disabled.
    gguf_context_ptr dst(gguf_init_empty());
    gguf_set_val_str(dst.get(), "general.architecture", "granite");
    gguf_set_val_str(dst.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(dst.get(), "granite.vocab_size", 1);
    gguf_set_val_u32(dst.get(), "granite.context_length", context);
    gguf_set_val_u32(dst.get(), "granite.embedding_length", uint32_t(q->ne[0]));
    gguf_set_val_u32(dst.get(), "granite.feed_forward_length", uint32_t(gate->ne[1]));
    gguf_set_val_u32(dst.get(), "granite.block_count", n_layer);
    gguf_set_val_u32(dst.get(), "granite.attention.head_count", uint32_t(q->ne[1] / head_dim));
    gguf_set_val_u32(dst.get(), "granite.attention.head_count_kv", uint32_t(k->ne[1] / head_dim));
    gguf_set_val_u32(dst.get(), "granite.attention.key_length", head_dim);
    gguf_set_val_u32(dst.get(), "granite.attention.value_length", head_dim);
    gguf_set_val_f32(dst.get(), "granite.attention.layer_norm_rms_epsilon", eps);
    gguf_set_val_f32(dst.get(), "granite.logit_scale", 1.0f);
    gguf_set_val_bool(dst.get(), "granite.rope.scaling.finetuned", false);
    return source.load(dst.get(), prefix, size_t(n_layer) * 9 + 1, placement, weights);
}
