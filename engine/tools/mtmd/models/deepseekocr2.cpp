// SPDX-License-Identifier: MIT
#include "models.h"

ggml_cgraph * clip_graph_deepseekocr2::build() {
    auto * sam = build_sam(build_inp_raw());
    auto * input = ggml_reshape_3d(ctx0, sam, sam->ne[0] * sam->ne[1], sam->ne[2], sam->ne[3]);
    input = ggml_cont(ctx0, ggml_permute(ctx0, input, 1, 0, 2, 3));
    const int64_t image_tokens = input->ne[1];
    GGML_ASSERT(image_tokens == 144 || image_tokens == 256);

    // The published tower appends one learned query per SAM token.
    auto * queries = image_tokens == 144 ? model.resample_query_768 : model.resample_query_1024;
    queries = ggml_cast(ctx0, queries, input->type);
    queries = ggml_repeat_4d(ctx0, queries, queries->ne[0], image_tokens, input->ne[2], 1);
    input = ggml_concat(ctx0, input, queries, 1);
    const int64_t n_pos = input->ne[1];

    auto * mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pos, n_pos);
    ggml_set_name(mask, "deepseekocr2_mask");
    ggml_set_input(mask);
    if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
        mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
    }
    auto * positions = ggml_cast(ctx0, ggml_arange(ctx0, 0, n_pos, 1), GGML_TYPE_I32);
    const auto rope = [&](ggml_tensor * tensor, const clip_layer &) {
        return ggml_rope_ext(ctx0, tensor, positions, nullptr, d_head, GGML_ROPE_TYPE_NEOX,
            131072, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };

    const std::vector<ggml_tensor *> layer_masks(n_layer, mask);
    auto * output = build_vit(input, n_pos, NORM_TYPE_RMS, FFN_SILU, nullptr, rope, layer_masks);
    output = ggml_cont(ctx0, ggml_view_3d(ctx0, output, output->ne[0], image_tokens, output->ne[2],
        output->nb[1], output->nb[2], output->nb[1] * image_tokens));
    output = ggml_add(ctx0, ggml_mul_mat(ctx0, model.mm_fc_w, output), model.mm_fc_b);
    if (img.add_viewsep) {
        auto * separator = ggml_repeat_4d(ctx0, model.view_seperator, output->ne[0], 1, output->ne[2], 1);
        output = ggml_concat(ctx0, output, separator, 1);
    }
    cb(output, "dsocr2_output", -1);
    ggml_build_forward_expand(gf, output);
    return gf;
}
