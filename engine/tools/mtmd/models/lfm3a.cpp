#include "models.h"

ggml_cgraph * clip_graph_lfm3a::build() {
    auto downsample = [&](ggml_tensor * x, int stage) {
        auto * w = model.pre_encode_conv_X_w[stage];
        auto * b = model.pre_encode_conv_X_b[stage];
        x = ggml_pad_ext(ctx0, x, 1, 1, 0, 0, 0, 0, 0, 0);
        x = stage == 0 ? ggml_conv_2d(ctx0, w, x, 2, 2, 0, 1, 1, 1)
                       : ggml_conv_2d_dw_direct(ctx0, w, x, 2, 2, 0, 1, 1, 1);
        x = ggml_add(ctx0, x, b);
        if (stage != 0) {
            x = ggml_conv_2d_direct(ctx0, model.pre_encode_conv_X_w[stage + 1], x, 1, 1, 0, 0, 1, 1);
            x = ggml_add(ctx0, x, model.pre_encode_conv_X_b[stage + 1]);
        }
        return ggml_silu_inplace(ctx0, x);
    };

    // Downsample [frames, mel bins, 1] by eight in each spatial dimension.
    ggml_tensor * cur = build_inp_raw(1);
    for (const int stage : {0, 2, 5}) {
        cur = downsample(cur, stage);
    }
    cb(cur, "downsample.conv", -1);
    const int n_pos = cur->ne[0];
    cur = ggml_reshape_2d(ctx0, cur, n_pos, cur->ne[1] * cur->ne[2]);
    cur = ggml_cont(ctx0, ggml_transpose(ctx0, cur));
    cur = ggml_add(ctx0, build_mm(model.pre_encode_out_w, cur), model.pre_encode_out_b);
    cb(cur, "downsample.out", -1);

    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // Keep the same padded attention window as a fresh upstream encoder state.
    const int prefix = hparams.attn_window_size - 1;
    ggml_tensor * mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, prefix + n_pos, n_pos);
    ggml_set_name(mask, "lfm3a_mask");
    ggml_set_input(mask);
    if (flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
        mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
    }

    const int n_head_kv = hparams.n_head_kv;
    const int n_embd_kv = d_head * n_head_kv;
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        ggml_tensor * residual = cur;
        cur = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        cb(cur, "operator_norm", il);

        if (layer.conv_dw_w) {
            ggml_tensor * bcx = build_mm(layer.conv_pw1_w, cur);
            cb(bcx, "conv_in_proj", il);
            ggml_tensor * b = ggml_view_2d(ctx0, bcx, n_embd, n_pos, bcx->nb[1], 0);
            ggml_tensor * c = ggml_view_2d(ctx0, bcx, n_embd, n_pos, bcx->nb[1], ggml_row_size(bcx->type, n_embd));
            ggml_tensor * x = ggml_view_2d(ctx0, bcx, n_embd, n_pos, bcx->nb[1], ggml_row_size(bcx->type, 2 * n_embd));
            ggml_tensor * bx = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul(ctx0, b, x)));
            bx = ggml_pad_ext(ctx0, bx, layer.conv_dw_w->ne[0] - 1, 0, 0, 0, 0, 0, 0, 0);
            bx = ggml_reshape_3d(ctx0, bx, bx->ne[0], n_embd, 1);
            cur = ggml_reshape_2d(ctx0, ggml_ssm_conv(ctx0, bx, layer.conv_dw_w), n_embd, n_pos);
            cb(cur, "conv_conv", il);
            cur = build_mm(layer.conv_pw2_w, ggml_mul(ctx0, c, cur));
            cb(cur, "conv_out_proj", il);
        } else {
            auto * q = ggml_reshape_3d(ctx0, build_mm(layer.q_w, cur), d_head, n_head, n_pos);
            auto * k = ggml_reshape_3d(ctx0, build_mm(layer.k_w, cur), d_head, n_head_kv, n_pos);
            auto * v = ggml_reshape_2d(ctx0, build_mm(layer.v_w, cur), n_embd_kv, n_pos);
            q = build_norm(q, layer.q_norm, nullptr, NORM_TYPE_RMS, eps, il);
            k = build_norm(k, layer.k_norm, nullptr, NORM_TYPE_RMS, eps, il);
            q = ggml_rope_ext(ctx0, q, positions, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0,
                             hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx0, k, positions, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0,
                             hparams.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_reshape_2d(ctx0, k, n_embd_kv, n_pos);
            k = ggml_pad_ext(ctx0, k, 0, 0, prefix, 0, 0, 0, 0, 0);
            v = ggml_pad_ext(ctx0, v, 0, 0, prefix, 0, 0, 0, 0, 0);
            k = ggml_reshape_3d(ctx0, k, d_head, n_head_kv, prefix + n_pos);
            v = ggml_reshape_3d(ctx0, v, d_head, n_head_kv, prefix + n_pos);
            cur = build_attn(layer.o_w, nullptr, q, k, v, mask, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        residual = ggml_add(ctx0, cur, residual);
        cur = build_norm(residual, layer.ln_2_w, nullptr, NORM_TYPE_RMS, eps, il);
        cb(cur, "ffn_norm", il);
        cur = build_ffn(cur, layer.ff_up_w, nullptr, layer.ff_gate_w, nullptr, layer.ff_down_w, nullptr, FFN_SILU, il);
        cur = ggml_add(ctx0, cur, residual);
    }

    cur = build_norm(cur, model.post_ln_w, nullptr, NORM_TYPE_RMS, eps, -1);
    cb(cur, "embedding_norm", -1);
    cur = build_norm(cur, model.mm_0_w, model.mm_0_b, NORM_TYPE_NORMAL, 1e-5f, -1);
    cur = build_ffn(cur, model.mm_1_w, model.mm_1_b, nullptr, nullptr, model.mm_3_w, model.mm_3_b, FFN_GELU_ERF, -1);
    cb(cur, "projected", -1);
    ggml_build_forward_expand(gf, cur);
    return gf;
}
