#include "mtmd-image.h"

#include <cmath>
#include <cstdio>

bool test_nemochonk_pixtral_vision();

// Minimal stubs so mtmd-image.cpp can be unit-tested across all platforms (including Windows DLL builds).
struct clip_ctx {
    clip_hparams hparams;
};

struct clip_logger_state g_logger_state = { clip_log_callback_default, nullptr };

const clip_hparams * clip_get_hparams(const struct clip_ctx * ctx) {
    return &ctx->hparams;
}

struct clip_image_u8 * clip_image_u8_init(void) {
    return new clip_image_u8();
}

void clip_image_u8_free(struct clip_image_u8 * img) {
    delete img;
}

struct clip_image_f32 * clip_image_f32_init(void) {
    return new clip_image_f32();
}

void clip_image_f32_free(struct clip_image_f32 * img) {
    delete img;
}

void clip_image_size_free(struct clip_image_size * img_size) {
    delete img_size;
}

bool test_nemochonk_pixtral_vision() {
    clip_hparams hp;
    hp.image_longest_edge = 1540;
    hp.patch_size = 14;
    hp.n_merge = 2;

    // Floor before align vs round-half-even before align.
    hp.image_floor_before_align = true;
    hp.image_round_half_even = false;
    auto sz = mtmd_image_preprocessor_longest_edge::get_target_size(hp, { 2000, 110 });
    if (sz.width != 1540 || sz.height != 84) {
        std::fprintf(stderr, "floor_before_align mismatch: got %dx%d\n", sz.width, sz.height);
        return false;
    }

    hp.image_floor_before_align = false;
    hp.image_round_half_even = true;
    sz = mtmd_image_preprocessor_longest_edge::get_target_size(hp, { 2000, 110 });
    if (sz.width != 1540 || sz.height != 112) {
        std::fprintf(stderr, "round_half_even (84.7 -> 85 -> 112) mismatch: got %dx%d\n", sz.width, sz.height);
        return false;
    }
    sz = mtmd_image_preprocessor_longest_edge::get_target_size(hp, { 3080, 169 });
    if (sz.width != 1540 || sz.height != 84) {
        std::fprintf(stderr, "round_half_even tie-to-even (84.5 -> 84 -> 84) mismatch: got %dx%d\n", sz.width, sz.height);
        return false;
    }
    sz = mtmd_image_preprocessor_longest_edge::get_target_size(hp, { 3080, 171 });
    if (sz.width != 1540 || sz.height != 112) {
        std::fprintf(stderr, "round_half_even tie-to-even (85.5 -> 86 -> 112) mismatch: got %dx%d\n", sz.width, sz.height);
        return false;
    }
    sz = mtmd_image_preprocessor_longest_edge::get_target_size(hp, { 4000, 1 });
    if (sz.width != 1540 || sz.height != 28) {
        std::fprintf(stderr, "round_half_even min-1 clamp mismatch: got %dx%d\n", sz.width, sz.height);
        return false;
    }

    // Default Pixtral limits (from set_limit_image_tokens(0, 55*55)) preserve existing rounding & sizing.
    {
        clip_hparams def_hp = hp;
        def_hp.set_limit_image_tokens(0, 55 * 55);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(def_hp, { 896, 896 });
        if (sz.width != 896 || sz.height != 896) {
            std::fprintf(stderr, "default Pixtral 896x896 mismatch: got %dx%d\n", sz.width, sz.height);
            return false;
        }
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(def_hp, { 112, 112 });
        if (sz.width != 112 || sz.height != 112) {
            std::fprintf(stderr, "default Pixtral 112x112 mismatch: got %dx%d\n", sz.width, sz.height);
            return false;
        }
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(def_hp, { 2000, 110 });
        if (sz.width != 1540 || sz.height != 112) {
            std::fprintf(stderr, "default Pixtral 2000x110 mismatch: got %dx%d\n", sz.width, sz.height);
            return false;
        }
    }

    // Explicit --image-max-tokens override downscales aligned dimensions to honor token cap.
    {
        clip_hparams max_hp = hp;
        max_hp.custom_image_max_tokens = 64;
        max_hp.set_limit_image_tokens(0, 55 * 55);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(max_hp, { 896, 896 });
        if (sz.width != 224 || sz.height != 224) {
            std::fprintf(stderr, "max_tokens=64 on 896x896 mismatch: got %dx%d (want 224x224)\n", sz.width, sz.height);
            return false;
        }
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(max_hp, { 2000, 110 });
        if (sz.width % 28 != 0 || sz.height % 28 != 0 || (sz.width / 28) * (sz.height / 28) > 64) {
            std::fprintf(stderr, "max_tokens=64 on 2000x110 exceeded limit: got %dx%d\n", sz.width, sz.height);
            return false;
        }
        // Extreme aspect ratio where one axis hits the align_size floor still respects max_tokens.
        clip_hparams extreme_hp = hp;
        extreme_hp.custom_image_max_tokens = 40;
        extreme_hp.set_limit_image_tokens(0, 55 * 55);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(extreme_hp, { 3000, 10 });
        if (sz.width % 28 != 0 || sz.height % 28 != 0 || (sz.width / 28) * (sz.height / 28) > 40) {
            std::fprintf(stderr, "max_tokens=40 on 3000x10 exceeded limit: got %dx%d\n", sz.width, sz.height);
            return false;
        }
    }

    // Explicit --image-min-tokens override upscales aligned dimensions while keeping longest-edge cap on larger inputs.
    {
        clip_hparams min_hp = hp;
        min_hp.custom_image_min_tokens = 64;
        min_hp.set_limit_image_tokens(0, 55 * 55);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(min_hp, { 112, 112 });
        if (sz.width != 224 || sz.height != 224) {
            std::fprintf(stderr, "min_tokens=64 on 112x112 mismatch: got %dx%d (want 224x224)\n", sz.width, sz.height);
            return false;
        }
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(min_hp, { 2000, 110 });
        if (sz.width != 1540 || sz.height != 112) {
            std::fprintf(stderr, "min_tokens=64 on 2000x110 should preserve Pixtral longest-edge: got %dx%d\n", sz.width, sz.height);
            return false;
        }
    }

    // Simultaneous --image-min-tokens and --image-max-tokens satisfy both bounds together.
    {
        clip_hparams both_hp = hp;
        both_hp.custom_image_min_tokens = 63;
        both_hp.custom_image_max_tokens = 64;
        both_hp.set_limit_image_tokens(0, 55 * 55);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(both_hp, { 225, 224 });
        if (sz.width != 224 || sz.height != 224) {
            std::fprintf(stderr, "min=63 max=64 on 225x224 mismatch: got %dx%d (want 224x224)\n", sz.width, sz.height);
            return false;
        }
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(both_hp, { 197, 196 });
        if (sz.width != 224 || sz.height != 224) {
            std::fprintf(stderr, "min=63 max=64 on 197x196 mismatch: got %dx%d (want 224x224)\n", sz.width, sz.height);
            return false;
        }
        // Tight bounds where naive floor/ceil crosses the opposite bound still select a feasible grid.
        clip_hparams tight_dn = hp;
        tight_dn.custom_image_min_tokens = 62;
        tight_dn.custom_image_max_tokens = 63;
        tight_dn.set_limit_image_tokens(0, 55 * 55);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(tight_dn, { 225, 224 });
        const int tok_dn = (sz.width / 28) * (sz.height / 28);
        if (sz.width % 28 != 0 || sz.height % 28 != 0 || tok_dn < 62 || tok_dn > 63) {
            std::fprintf(stderr, "min=62 max=63 on 225x224 out of bounds: got %dx%d (%d tok)\n", sz.width, sz.height, tok_dn);
            return false;
        }
        clip_hparams tight_up = hp;
        tight_up.custom_image_min_tokens = 50;
        tight_up.custom_image_max_tokens = 56;
        tight_up.set_limit_image_tokens(0, 55 * 55);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(tight_up, { 196, 196 });
        const int tok_up = (sz.width / 28) * (sz.height / 28);
        if (sz.width % 28 != 0 || sz.height % 28 != 0 || tok_up < 50 || tok_up > 56) {
            std::fprintf(stderr, "min=50 max=56 on 196x196 out of bounds: got %dx%d (%d tok)\n", sz.width, sz.height, tok_up);
            return false;
        }
    }

    // n_merge == 0 is treated as no merging (effective merge factor 1).
    {
        clip_hparams no_merge_hp = hp;
        no_merge_hp.n_merge = 0;
        no_merge_hp.set_limit_image_tokens(0, 110 * 110);
        sz = mtmd_image_preprocessor_longest_edge::get_target_size(no_merge_hp, { 2000, 110 });
        if (sz.width != 1540 || sz.height != 98) {
            std::fprintf(stderr, "n_merge=0 on 2000x110 mismatch: got %dx%d (want 1540x98)\n", sz.width, sz.height);
            return false;
        }
    }

    // RESIZE_ALGO_BICUBIC_OPENCV preserves interpolation when explicit token bounds resize the image.
    {
        clip_ctx cap_ctx;
        cap_ctx.hparams = hp;
        cap_ctx.hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_OPENCV;
        cap_ctx.hparams.custom_image_max_tokens = 64;
        cap_ctx.hparams.set_limit_image_tokens(0, 55 * 55);
        for (int c = 0; c < 3; ++c) {
            cap_ctx.hparams.image_mean[c] = 0.0f;
            cap_ctx.hparams.image_std[c] = 1.0f;
        }
        clip_image_u8 big_img;
        big_img.nx = 896;
        big_img.ny = 896;
        big_img.buf.assign(size_t(big_img.nx) * size_t(big_img.ny) * 3, 128);
        mtmd_image_preprocessor_longest_edge cap_preproc(&cap_ctx);
        clip_image_f32_batch cap_batch;
        if (!cap_preproc.preprocess(big_img, cap_batch) || cap_batch.entries.size() != 1) {
            std::fprintf(stderr, "bicubic_opencv preprocess with max_tokens=64 failed\n");
            return false;
        }
        if (cap_batch.entries[0]->nx != 224 || cap_batch.entries[0]->ny != 224) {
            std::fprintf(stderr, "bicubic_opencv preprocess with max_tokens=64 got %dx%d (want 224x224)\n",
                cap_batch.entries[0]->nx, cap_batch.entries[0]->ny);
            return false;
        }
    }

    // RESIZE_ALGO_BICUBIC_OPENCV on 2x2 checkerboard -> 4x4 matches cv2.INTER_CUBIC on float32 (no [0,1] clamp).
    clip_ctx ctx;
    ctx.hparams.image_longest_edge = 4;
    ctx.hparams.patch_size = 1;
    ctx.hparams.n_merge = 1;
    ctx.hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_OPENCV;
    ctx.hparams.image_floor_before_align = false;
    ctx.hparams.image_round_half_even = false;
    for (int c = 0; c < 3; ++c) {
        ctx.hparams.image_mean[c] = 0.0f;
        ctx.hparams.image_std[c] = 1.0f;
    }

    clip_image_u8 img;
    img.nx = 2;
    img.ny = 2;
    img.buf = {
        0,   0,   0,     255, 255, 255,
        255, 255, 255,   0,   0,   0,
    };

    mtmd_image_preprocessor_longest_edge preproc(&ctx);
    clip_image_f32_batch batch;
    if (!preproc.preprocess(img, batch) || batch.entries.size() != 1) {
        std::fprintf(stderr, "RESIZE_ALGO_BICUBIC_OPENCV preprocess failed\n");
        return false;
    }
    const clip_image_f32 & out = *batch.entries[0];
    if (out.nx != 4 || out.ny != 4 || out.buf.size() != 4 * 4 * 3) {
        std::fprintf(stderr, "RESIZE_ALGO_BICUBIC_OPENCV unexpected output dims %dx%d\n", out.nx, out.ny);
        return false;
    }
    const float expected_row0[4] = { -0.23318481f, 0.16888428f, 0.83111572f, 1.23318481f };
    for (int x = 0; x < 4; ++x) {
        for (int c = 0; c < 3; ++c) {
            const float got = out.buf[size_t(x) * 3 + size_t(c)];
            if (std::fabs(got - expected_row0[x]) > 1e-6f) {
                std::fprintf(stderr, "RESIZE_ALGO_BICUBIC_OPENCV mismatch at x=%d c=%d: got=%g want=%g\n",
                    x, c, got, expected_row0[x]);
                return false;
            }
        }
    }
    return true;
}
