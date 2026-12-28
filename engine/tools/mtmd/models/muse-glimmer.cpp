#include "models.h"

#include <cmath>

ggml_tensor * clip_graph_muse_glimmer::build_mm(ggml_tensor * w, ggml_tensor * x) const {
    ggml_tensor * cur = ggml_mul_mat(ctx0, w, x);
    ggml_prec_set_acc(cur, GGML_PREC_BF16);
    return cur;
}

// Muse Glimmer vision encoder: 50-layer ViT with 2D RoPE, sparse block-diagonal
// window attention (every 4th + last layer global), pixel-shuffle downsample, then
// 3-linear adapter MLP + LLM vision projection.
//
// Precomputed host inputs (filled in clip.cpp clip_image_batch_encode):
//   muse_glimmer_pos_w/_h  [n_tok] i32         : 1-indexed RoPE positions (sparse-permuted order)
//   muse_glimmer_sp_perm   [n_tok] i32         : window grouping permutation (applied after pos_embd)
//   muse_glimmer_inv_perm  [n_tok] i32         : inverse of sp_perm (applied after build_vit)
//   muse_glimmer_ds_perm   [n_tok] i32         : pixel-shuffle gather (raster order)
//   muse_glimmer_attn_mask [n_tok, n_tok] f32/f16 : block-diagonal window mask (present when n_layer > 1)
ggml_cgraph * clip_graph_muse_glimmer::build() {
    const int ds = hparams.n_merge;              // pixel-shuffle downsample factor (2)
    constexpr int sparse_period = 4;             // 3 sparse layers + 1 global, repeating
    GGML_ASSERT(ds > 0 && n_patches_x % ds == 0 && n_patches_y % ds == 0);

    const int n_tok     = n_patches;
    const int n_out     = (n_patches_x / ds) * (n_patches_y / ds);
    const float rope_base = hparams.rope_theta;  // 10000

    auto inp_i32 = [&](const char * name, int64_t n) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };

    ggml_tensor * pos_w    = inp_i32("muse_glimmer_pos_w",    n_tok);
    ggml_tensor * pos_h    = inp_i32("muse_glimmer_pos_h",    n_tok);
    ggml_tensor * sp_perm  = inp_i32("muse_glimmer_sp_perm",  n_tok);
    ggml_tensor * inv_perm = inp_i32("muse_glimmer_inv_perm", n_tok);
    ggml_tensor * ds_perm  = inp_i32("muse_glimmer_ds_perm",  n_tok);

    ggml_tensor * sp_mask = nullptr;
    if (n_layer > 1) {
        sp_mask = ggml_new_tensor_2d(ctx0,
            flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED ? GGML_TYPE_F16 : GGML_TYPE_F32, n_tok, n_tok);
        ggml_set_name(sp_mask, "muse_glimmer_attn_mask");
        ggml_set_input(sp_mask);
    }

    // Bilinear-resized learned position embeddings:
    // Muse Glimmer 1.0 swaps width/height to match its trainer; 1.5 uses row-major ij indexing.
    const int n_per_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(model.position_embeddings->ne[1]))));
    const bool swap_pos_wh = proj_type == PROJECTOR_TYPE_MUSE_GLIMMER;
    const int pos_w_out = swap_pos_wh ? n_patches_y : n_patches_x;
    const int pos_h_out = swap_pos_wh ? n_patches_x : n_patches_y;
    ggml_tensor * pos_embd = ggml_reshape_3d(ctx0, model.position_embeddings, n_embd, n_per_side, n_per_side);
    pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);
    pos_embd = ggml_interpolate(ctx0, pos_embd, pos_w_out, pos_h_out, n_embd, 1, GGML_SCALE_MODE_BILINEAR);
    pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);
    pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, n_tok);

    // Exact pt=2 temporal Conv3d via (patch_embeddings_0, patch_embeddings_1) when available
    // (for still images, both temporal slices see the same frame and sum identically);
    // falls back to single conv2d for legacy folded mmproj files without patch_embeddings_1.
    ggml_tensor * x = nullptr;
    if (model.patch_embeddings_1 != nullptr) {
        ggml_tensor * inp_raw = build_inp_raw();
        ggml_tensor * x0 = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
        ggml_tensor * x1 = ggml_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
        x = ggml_add(ctx0, x0, x1);
        x = ggml_reshape_2d(ctx0, x, n_tok, n_embd);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
        if (model.patch_bias) {
            x = ggml_add(ctx0, x, model.patch_bias);
            cb(x, "patch_bias", -1);
        }
    } else {
        x = build_inp();
    }
    x = ggml_add(ctx0, x, pos_embd);
    cb(x, "after_posemb", -1);

    // Group patches into pgrid x pgrid windows (sparse attention order)
    x = ggml_get_rows(ctx0, x, sp_perm);
    cb(x, "after_sp_perm", -1);

    // Per-layer mask: sparse layers get sp_mask, global layers (every sparse_period-th and last) get none
    std::vector<ggml_tensor *> attn_mask_layers(n_layer, nullptr);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_global = (il == n_layer - 1) || ((il + 1) % sparse_period == 0);
        attn_mask_layers[il] = is_global ? nullptr : sp_mask;
    }

    // 2D RoPE: first half of head_dim uses width pos, second half uses height pos
    auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
        return build_rope_2d(ctx0, cur, pos_w, pos_h, rope_base, false);
    };

    // pre_ln, per-layer transformer, post_ln (all inside build_vit); reference uses exact (erf) GELU
    x = build_vit(x, n_tok, NORM_TYPE_NORMAL, FFN_GELU_ERF, nullptr, add_pos, attn_mask_layers);

    // Un-permute back to original raster grid order (post_ln is token-wise, so inv_perm commutes with it)
    x = ggml_get_rows(ctx0, x, inv_perm);
    cb(x, "after_inv_perm", -1);

    // Pixel-shuffle downsample: gather ds*ds spatial neighbors then concat channel-outer.
    // out[c*(ds*ds)+s, o] = x[ds_perm gathered][o*(ds*ds)+s, c]
    x = ggml_get_rows(ctx0, x, ds_perm);                  // [n_embd, n_tok], grouped
    x = ggml_reshape_3d(ctx0, x, n_embd, ds * ds, n_out); // [c, s, o]
    x = ggml_permute(ctx0, x, 1, 0, 2, 3);                // [s, c, o]
    x = ggml_cont(ctx0, x);
    x = ggml_reshape_2d(ctx0, x, n_embd * ds * ds, n_out);
    cb(x, "encoder_out", -1);

    // 3-linear adapter MLP + LLM vision projection with exact GELU
    x = build_mm(model.mm_0_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_1_w, x);
    x = ggml_gelu_erf(ctx0, x);
    x = build_mm(model.mm_2_w, x);
    cb(x, "projected", -1);

    ggml_build_forward_expand(gf, x);
    return gf;
}
