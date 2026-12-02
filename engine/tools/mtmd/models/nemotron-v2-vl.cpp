#include "models.h"

#include <string>

ggml_tensor * clip_graph_nemotron_v2_vl::build_temporal_input() {
    GGML_ASSERT(video_frames == 1 || video_frames == 2);
    ggml_tensor * raw = build_inp_raw(video_frames * 3);
    if (video_frames == 1) {
        raw = ggml_concat(ctx0, raw, raw, 2);
    }
    auto * patches = ggml_conv_2d(ctx0, model.patch_embeddings_1, raw, patch_size, patch_size, 0, 0, 1, 1);
    return ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, patches, n_patches, n_embd)));
}

ggml_tensor * clip_graph_nemotron_v2_vl::build_dynamic_position() {
    // A source row is one patch embedding. Gather the four neighboring positions
    // through the usual file-backed rows operation, so the full table need not fit in RAM.
    auto * rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, int64_t(n_patches) * 4);
    ggml_set_name(rows, "nemotron_omni_positions");
    ggml_set_input(rows);
    auto * table = ggml_reshape_2d(ctx0, model.position_embeddings, n_embd, model.position_embeddings->ne[1]);
    auto * samples = ggml_get_rows(ctx0, table, rows);
    ggml_tensor * pos = nullptr;
    for (int corner = 0; corner < 4; ++corner) {
        auto * weights = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_patches);
        ggml_format_name(weights, "nemotron_omni_weights_%d", corner);
        ggml_set_input(weights);
        auto * patch = ggml_view_2d(ctx0, samples, n_embd, n_patches, samples->nb[1],
            size_t(corner) * n_patches * samples->nb[1]);
        auto * weighted = ggml_mul(ctx0, patch, weights);
        pos = pos ? ggml_add(ctx0, pos, weighted) : weighted;
    }
    return pos;
}

ggml_cgraph * clip_graph_nemotron_v2_vl::build() {
    GGML_ASSERT(model.class_embedding != nullptr);
    GGML_ASSERT(model.position_embeddings != nullptr);

    const int n_registers = model.class_embedding->ne[1];
    const int n_pos = n_patches + n_registers;

    const bool omni = proj_type == PROJECTOR_TYPE_NEMOTRON_OMNI;
    ggml_tensor * inp = video_frames ? build_temporal_input() : build_inp();

    inp = ggml_add(ctx0, inp, omni ? build_dynamic_position() : model.position_embeddings);
    cb(inp, "inp_pos", -1);

    inp = ggml_concat(ctx0, model.class_embedding, inp, 1);

    ggml_tensor * cur = build_vit(inp, n_pos, NORM_TYPE_NORMAL, hparams.ffn_op, nullptr, nullptr);

    cur = ggml_view_2d(ctx0, cur,
        n_embd, n_patches,
        ggml_row_size(cur->type, n_embd),
        n_registers * ggml_row_size(cur->type, n_embd));

    cur = build_patch_merge_permute(cur, model.hparams.n_merge);

    {
        cur = build_norm(cur, model.mm_0_w, nullptr, NORM_TYPE_RMS, omni ? 1e-5f : 1e-6f, -1);
        cur = build_ffn(cur, model.mm_1_w, nullptr, nullptr, nullptr, model.mm_3_w, nullptr, FFN_RELU_SQR, -1);
    }

    ggml_build_forward_expand(gf, cur);

    return gf;
}
