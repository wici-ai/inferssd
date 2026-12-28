// Image token limits of the glm5v, deepseek4v, deepseek41v and inkling2v preprocessors, checked on the sizes they
// compute (no model): without overrides test-1.jpeg (640x488) keeps its sizes, and --image-min-tokens /
// --image-max-tokens hold on the final grid (for every deepseek4v lead pad count), or fail at load when no grid of the
// layout meets them or their pixel count does not fit int32.

#include "test-mtmd-image-ctx.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

bool test_mtmd_image_token_limits();

namespace {

bool check(bool ok, const std::string & what) {
    if (!ok) {
        std::fprintf(stderr, "image token limits: %s\n", what.c_str());
    }
    return ok;
}

std::string size_str(const clip_image_size & s) {
    return std::to_string(s.width) + "x" + std::to_string(s.height);
}

// the hparams the loader sets from the published GGUF files (clip.cpp, load_hparams) and the overrides
clip_hparams glm5v_hparams(int min_tok, int max_tok) {
    clip_hparams hp;
    hp.patch_size = 14;
    hp.n_merge = 2;
    hp.image_min_pixels = 12544;   // clip.vision.image_min_pixels
    hp.image_max_pixels = 6272000; // clip.vision.image_max_pixels
    hp.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
    hp.custom_image_min_tokens = min_tok;
    hp.custom_image_max_tokens = max_tok;
    hp.set_limit_image_tokens();
    return hp;
}

clip_hparams inkling2v_hparams(int min_tok, int max_tok) {
    clip_hparams hp;
    hp.patch_size = 20;
    hp.n_merge = 2;
    hp.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
    hp.custom_image_min_tokens = min_tok;
    hp.custom_image_max_tokens = max_tok;
    hp.set_limit_image_tokens(1, 4096);
    return hp;
}

// patch 14, a 3x3 aligner and a 544x544 minimum, as in the DeepSeek-V4.1 GGUF
clip_hparams deepseek_hparams(projector_type proj, int min_tok, int max_tok) {
    clip_hparams hp;
    hp.patch_size = 14;
    hp.n_merge = 3;
    hp.image_min_pixels = 295936;
    for (int c = 0; c < 3; ++c) {
        hp.image_mean[c] = 0.5f;
        hp.image_std[c] = 0.5f;
    }
    hp.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
    hp.image_pad_color = {127, 127, 127};
    hp.custom_image_min_tokens = min_tok;
    hp.custom_image_max_tokens = max_tok;
    if (proj == PROJECTOR_TYPE_DEEPSEEK4V) {
        hp.dsv4_max_wh_ratio = 8;
        hp.set_limit_dsv4_tokens(proj, 384);
    } else {
        hp.dsv4_max_wh_ratio = 0;
        hp.set_limit_dsv4_tokens(proj, 1024);
    }
    return hp;
}

// grid cells of a padded canvas
int cells(const clip_image_size & s, int cell) {
    return (s.width / cell) * (s.height / cell);
}

int inkling2v_tokens(const clip_hparams & hp, const clip_image_size & input) {
    const int cell = hp.patch_size * hp.n_merge;
    const clip_image_size size = mtmd_image_preprocessor_inkling2v::get_target_size(hp, input);
    return cells({CLIP_ALIGN(size.width, cell), CLIP_ALIGN(size.height, cell)}, cell);
}

struct dsv_grid {
    int w;
    int h;
};

dsv_grid deepseek_grid(const clip_hparams & hp, const clip_image_size & target) {
    return { ((target.width / hp.patch_size) + hp.n_merge - 1) / hp.n_merge,
             ((target.height / hp.patch_size) + hp.n_merge - 1) / hp.n_merge };
}

clip_image_size deepseek41v_target(const clip_hparams & hp, const clip_image_size & input) {
    clip_image_size target{0, 0};
    mtmd_image_preprocessor_deepseek41v::plan_grid(input.width, input.height, hp.patch_size, hp.n_merge,
                                                   hp.dsv4_max_n_token, hp.dsv4_min_n_token, hp.image_min_pixels,
                                                   target.width, target.height);
    return target;
}

clip_image_size deepseek_target(projector_type proj, const clip_hparams & hp, const clip_image_size & input) {
    return proj == PROJECTOR_TYPE_DEEPSEEK4V ? mtmd_image_preprocessor_deepseek4v::get_target_size(hp, input)
                                              : deepseek41v_target(hp, input);
}

// token block of an image, after lead_pad lead pads for deepseek4v (0 to 3, from the image's position in the prompt)
int deepseek_block(projector_type proj, const dsv_grid & g, int lead_pad = dsv4_max_lead_pad) {
    return proj == PROJECTOR_TYPE_DEEPSEEK4V ? dsv4_get_block_layout(g.w, g.h, lead_pad).n_out
                                              : dsv41_n_block_tokens(g.w, g.h);
}

const char * deepseek_name(projector_type proj) {
    return proj == PROJECTOR_TYPE_DEEPSEEK4V ? "deepseek4v" : "deepseek41v";
}

// image sizes of the DeepSeek sweeps: squares, wide and tall images, strips and the 8:1 stretch limit of deepseek4v
const std::vector<clip_image_size> & deepseek_sweep_sizes() {
    static const std::vector<clip_image_size> sizes = {
        {1, 1}, {10, 10}, {42, 42}, {84, 56}, {224, 224}, {640, 488}, {488, 640}, {1000, 120}, {120, 1000},
        {2000, 2000}, {3000, 10}, {10, 3000}, {4000, 300}, {300, 4000}, {1999, 1501}, {12557, 279},
    };
    return sizes;
}

template <typename F>
bool throws_runtime_error(F && f, const std::string & expect_in_message) {
    try {
        f();
    } catch (const std::runtime_error & e) {
        const std::string msg = e.what();
        return check(msg.find(expect_in_message) != std::string::npos,
                     "error message \"" + msg + "\" does not name \"" + expect_in_message + "\"");
    }
    return false;
}

bool test_defaults() {
    const clip_image_size test1{640, 488};
    bool ok = true;

    const clip_image_size glm = mtmd_image_preprocessor_glm5v::get_canvas_size(glm5v_hparams(-1, -1), test1);
    ok &= check(glm.width == 644 && glm.height == 504 && cells(glm, 28) == 414,
                "glm5v default canvas of 640x488 is " + size_str(glm) + ", expected 644x504 (414 tokens)");

    const clip_hparams ink_hp = inkling2v_hparams(-1, -1);
    const clip_image_size ink = mtmd_image_preprocessor_inkling2v::get_target_size(ink_hp, test1);
    ok &= check(ink.width == 640 && ink.height == 488 && inkling2v_tokens(ink_hp, test1) == 208,
                "inkling2v default size of 640x488 is " + size_str(ink) + ", expected 640x488 unresized (208 tokens)");

    const clip_hparams v41_hp = deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK41V, -1, -1);
    const clip_image_size v41 = deepseek41v_target(v41_hp, test1);
    ok &= check(v41_hp.dsv4_max_n_token == 1024 && v41_hp.image_min_pixels == 295936 &&
                v41.width == 644 && v41.height == 490 &&
                deepseek_block(PROJECTOR_TYPE_DEEPSEEK41V, deepseek_grid(v41_hp, v41)) == 206,
                "deepseek41v default size of 640x488 is " + size_str(v41) + ", expected 644x490 (206 tokens)");

    const clip_hparams v4_hp = deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK4V, -1, -1);
    const clip_image_size v4 = mtmd_image_preprocessor_deepseek4v::get_target_size(v4_hp, test1);
    ok &= check(v4_hp.dsv4_max_n_token == 384 && v4.width == 644 && v4.height == 490,
                "deepseek4v default size of 640x488 is " + size_str(v4) + ", expected 644x490");
    return ok;
}

// Inkling-2 pads the image to whole cells without resizing, so the overrides must act on that padded grid
bool test_inkling2v_limits() {
    bool ok = true;
    // 224x224 pads to 6x6 = 36 cells; --image-min-tokens 64 upscales it to 8x8
    const int up = inkling2v_tokens(inkling2v_hparams(64, -1), {224, 224});
    ok &= check(up == 64,
                "inkling2v 224x224 with --image-min-tokens 64 gives " + std::to_string(up) + " tokens, expected 64");
    // the smart resize raises the 10-pixel edge to one cell and keeps 109 cells along the other; the cap is 40
    const int thin = inkling2v_tokens(inkling2v_hparams(-1, 40), {3000, 10});
    ok &= check(thin == 40,
                "inkling2v 3000x10 with --image-max-tokens 40 gives " + std::to_string(thin) + " tokens, expected 40");
    const int tall = inkling2v_tokens(inkling2v_hparams(-1, 40), {10, 3000});
    ok &= check(tall == 40,
                "inkling2v 10x3000 with --image-max-tokens 40 gives " + std::to_string(tall) + " tokens, expected 40");
    return ok;
}

bool test_glm5v_limits() {
    bool ok = true;
    const clip_hparams hp = glm5v_hparams(63, 64);
    // 3x2 cells: the upscale to 63 cells gives 10x7 = 70, above 64, and the height search, which never goes above the
    // input height, ends at 3x2; 9x7 = 63 is within both limits
    clip_image_size c = mtmd_image_preprocessor_glm5v::get_canvas_size(hp, {84, 56});
    ok &= check(c.width == 252 && c.height == 196,
                "glm5v 84x56 with limits 63-64 gives canvas " + size_str(c) + ", expected 252x196 (9x7 cells)");
    c = mtmd_image_preprocessor_glm5v::get_canvas_size(hp, {56, 84});
    ok &= check(c.width == 196 && c.height == 252,
                "glm5v 56x84 with limits 63-64 gives canvas " + size_str(c) + ", expected 196x252 (7x9 cells)");
    // a downscale with close limits: the search stops at 54x1 cells, below 63
    c = mtmd_image_preprocessor_glm5v::get_canvas_size(hp, {3000, 10});
    ok &= check(cells(c, 28) >= 63 && cells(c, 28) <= 64,
                "glm5v 3000x10 with limits 63-64 gives canvas " + size_str(c) + " (" + std::to_string(cells(c, 28)) +
                " cells)");
    return ok;
}

bool test_deepseek_limits() {
    bool ok = true;
    // a 2x2 grid is the V4.1 block of 2 * (2 + 1) + 2 = 8 tokens
    const clip_hparams v41_8 = deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK41V, -1, 8);
    const dsv_grid g = deepseek_grid(v41_8, deepseek41v_target(v41_8, {2000, 2000}));
    const int n = deepseek_block(PROJECTOR_TYPE_DEEPSEEK41V, g);
    ok &= check(v41_8.dsv4_max_n_token == 8 && g.w == 2 && g.h == 2 && n == 8,
                "deepseek41v 2000x2000 with --image-max-tokens 8 gives a " + std::to_string(g.w) + "x" +
                std::to_string(g.h) + " grid of " + std::to_string(n) + " tokens, expected 2x2 and 8");

    // one cell is 1 * (1 + 1) + 2 = 4 tokens for V4.1; V4 pads it to 2 rows of cell and newline, so with start, end
    // and up to 3 lead pads it takes 9
    ok &= check(throws_runtime_error([] { deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK41V, -1, 3); }, "is below 4"),
                "deepseek41v accepts --image-max-tokens 3");
    ok &= check(throws_runtime_error([] { deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK4V, -1, 8); }, "is below 9"),
                "deepseek4v accepts --image-max-tokens 8");

    // every cap the loader accepts is met by a grid of at least one cell (the first miss of each layout is reported)
    auto caps_met = [](projector_type proj, int min_cap) {
        const char * name = deepseek_name(proj);
        for (int cap = min_cap; cap <= 64; ++cap) {
            const clip_hparams hp = deepseek_hparams(proj, -1, cap);
            for (const clip_image_size & s : deepseek_sweep_sizes()) {
                const clip_image_size t = deepseek_target(proj, hp, s);
                const dsv_grid gs = deepseek_grid(hp, t);
                const int block = deepseek_block(proj, gs);
                if (!check(gs.w >= 1 && gs.h >= 1 && block <= cap,
                           std::string(name) + " " + size_str(s) + " with --image-max-tokens " + std::to_string(cap) +
                           " gives a " + std::to_string(gs.w) + "x" + std::to_string(gs.h) + " grid of " +
                           std::to_string(block) + " tokens")) {
                    return false;
                }
            }
        }
        return true;
    };
    ok &= caps_met(PROJECTOR_TYPE_DEEPSEEK4V, 9);
    ok &= caps_met(PROJECTOR_TYPE_DEEPSEEK41V, 4);

    return ok;
}

// an explicit minimum bounds the final block like the maximum, with every deepseek4v lead pad count
bool test_deepseek_min_and_max() {
    bool ok = true;
    // 2000x2000 with limits 60-66: the solver alone gives a 6x6 grid for V4 (46 to 49 tokens) and 7x7 for V4.1 (58)
    for (projector_type proj : {PROJECTOR_TYPE_DEEPSEEK4V, PROJECTOR_TYPE_DEEPSEEK41V}) {
        const clip_hparams hp = deepseek_hparams(proj, 60, 66);
        const dsv_grid g = deepseek_grid(hp, deepseek_target(proj, hp, {2000, 2000}));
        const int n_lead = proj == PROJECTOR_TYPE_DEEPSEEK4V ? dsv4_max_lead_pad : 0;
        for (int lead = 0; lead <= n_lead; ++lead) {
            const int n = deepseek_block(proj, g, lead);
            ok &= check(n >= 60 && n <= 66,
                        std::string(deepseek_name(proj)) + " 2000x2000 with limits 60-66 gives a " +
                        std::to_string(g.w) + "x" + std::to_string(g.h) + " grid of " + std::to_string(n) +
                        " tokens with " + std::to_string(lead) + " lead pads");
        }
    }

    // every pair of limits is either met by each image for every lead pad count or rejected at load, as the grids of
    // the layout decide (the first miss of each layout is reported)
    auto pairs_met = [](projector_type proj) {
        const char * name = deepseek_name(proj);
        const int min_cap = proj == PROJECTOR_TYPE_DEEPSEEK4V ? 9 : 4;
        for (int max_tok = min_cap; max_tok <= 96; ++max_tok) {
            for (int min_tok = 1; min_tok <= 80; ++min_tok) {
                bool feasible = false;
                for (int h = 1; !feasible && deepseek_block(proj, {1, h}) <= max_tok; ++h) {
                    for (int w = 1; deepseek_block(proj, {w, h}) <= max_tok; ++w) {
                        if (deepseek_block(proj, {w, h}, 0) >= min_tok) {
                            feasible = true;
                            break;
                        }
                    }
                }
                const std::string limits = std::to_string(min_tok) + "-" + std::to_string(max_tok);
                if (!feasible) {
                    const bool rejected =
                        throws_runtime_error([&] { deepseek_hparams(proj, min_tok, max_tok); }, "admit no image");
                    if (!check(rejected, std::string(name) + " accepts limits " + limits + ", which no block fits")) {
                        return false;
                    }
                    continue;
                }
                clip_hparams hp;
                try {
                    hp = deepseek_hparams(proj, min_tok, max_tok);
                } catch (const std::runtime_error & e) {
                    return check(false, std::string(name) + " rejects limits " + limits + ": " + e.what());
                }
                for (const clip_image_size & s : deepseek_sweep_sizes()) {
                    const dsv_grid g = deepseek_grid(hp, deepseek_target(proj, hp, s));
                    const int lo = deepseek_block(proj, g, 0);
                    const int hi = deepseek_block(proj, g);
                    if (!check(g.w >= 1 && g.h >= 1 && lo >= min_tok && hi <= max_tok,
                               std::string(name) + " " + size_str(s) + " with limits " + limits + " gives a " +
                               std::to_string(g.w) + "x" + std::to_string(g.h) + " grid of " + std::to_string(lo) +
                               " to " + std::to_string(hi) + " tokens")) {
                        return false;
                    }
                }
            }
        }
        return true;
    };
    ok &= pairs_met(PROJECTOR_TYPE_DEEPSEEK4V);
    ok &= pairs_met(PROJECTOR_TYPE_DEEPSEEK41V);

    // V4 blocks take 4k + 2 tokens and 0 to 3 lead pads, so 60-64 holds none of 58-61 and 62-65; for V4.1 the minimum
    // above the maximum is what no block fits
    ok &= check(throws_runtime_error([] { deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK4V, 60, 64); },
                                     "--image-min-tokens 60 and a maximum of 64 image tokens admit no image: the "
                                     "nearest blocks take 58-61 and 62-65 tokens"),
                "deepseek4v accepts limits 60-64");
    ok &= check(throws_runtime_error([] { deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK41V, 200, 100); },
                                     "--image-min-tokens 200 and a maximum of 100 image tokens admit no image: the "
                                     "nearest blocks take 100 and 200 tokens"),
                "deepseek41v accepts limits 200-100");
    // the model's maximum applies when only the minimum is explicit
    ok &= check(throws_runtime_error([] { deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK41V, 2000, -1); },
                                     "a maximum of 1024 image tokens admit no image"),
                "deepseek41v accepts --image-min-tokens 2000 under its maximum of 1024");
    return ok;
}

// with a small cap, the aspect-preserving resize before the padding scales a strip below half a pixel across; it keeps
// one pixel instead of asking the resize for a zero size
bool test_deepseek_thin_strips() {
    bool ok = true;
    for (projector_type proj : {PROJECTOR_TYPE_DEEPSEEK4V, PROJECTOR_TYPE_DEEPSEEK41V}) {
        const bool v4 = proj == PROJECTOR_TYPE_DEEPSEEK4V;
        for (int cap : {v4 ? 9 : 4, 16}) {
            clip_ctx ctx;
            ctx.hparams = deepseek_hparams(proj, -1, cap);
            for (const clip_image_size & s : {clip_image_size{3000, 1}, clip_image_size{1, 3000}}) {
                clip_image_u8 img;
                img.nx = s.width;
                img.ny = s.height;
                img.buf.assign(size_t(s.width) * s.height * 3, 200);
                std::unique_ptr<mtmd_image_preprocessor> pp;
                if (v4) {
                    pp = std::make_unique<mtmd_image_preprocessor_deepseek4v>(&ctx);
                } else {
                    pp = std::make_unique<mtmd_image_preprocessor_deepseek41v>(&ctx);
                }
                const clip_image_size t = v4 ? mtmd_image_preprocessor_deepseek4v::get_target_size(ctx.hparams, s)
                                             : deepseek41v_target(ctx.hparams, s);
                clip_image_f32_batch batch;
                const bool done = pp->preprocess(img, batch) && batch.entries.size() == 1;
                // the strip (200) is still there besides the gray padding (127): (200 / 255 - 0.5) / 0.5 = 0.57
                bool strip = false;
                for (size_t i = 0; done && i < batch.entries[0]->buf.size(); ++i) {
                    strip |= batch.entries[0]->buf[i] > 0.5f;
                }
                ok &= check(done && batch.entries[0]->nx == t.width && batch.entries[0]->ny == t.height && strip,
                            std::string(v4 ? "deepseek4v " : "deepseek41v ") + size_str(s) +
                            " with --image-max-tokens " + std::to_string(cap) + " is not preprocessed to " +
                            size_str(t) + " with the strip kept");
            }
        }
    }
    return ok;
}

// an override whose pixel count does not fit int32 fails at load instead of wrapping
bool test_oversized_overrides() {
    const int int_max = std::numeric_limits<int32_t>::max();
    bool ok = true;
    // 784 pixels per glm5v token: 2739137 tokens fit, one more does not
    ok &= check(glm5v_hparams(-1, 2739137).image_max_pixels == 2739137 * 784, "glm5v --image-max-tokens 2739137");
    ok &= check(throws_runtime_error([] { glm5v_hparams(-1, 2739138); }, "at most 2739137 tokens"),
                "glm5v accepts --image-max-tokens 2739138");
    ok &= check(throws_runtime_error([&] { glm5v_hparams(int_max, -1); }, "at most 2739137 tokens"),
                "glm5v accepts --image-min-tokens 2147483647");
    // 1764 pixels per deepseek token: 1217394 tokens fit
    ok &= check(throws_runtime_error([&] { deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK41V, -1, int_max); },
                                     "at most 1217394 tokens"),
                "deepseek41v accepts --image-max-tokens 2147483647");
    ok &= check(throws_runtime_error([&] { deepseek_hparams(PROJECTOR_TYPE_DEEPSEEK4V, int_max, -1); },
                                     "at most 1217394 tokens"),
                "deepseek4v accepts --image-min-tokens 2147483647");
    return ok;
}

clip_hparams hy_v4_flash_hparams(int min_tok, int max_tok) {
    clip_hparams hp;
    hp.patch_size = 16;
    hp.n_merge = 2;
    hp.image_min_pixels = 4096;    // clip.vision.image_min_pixels (4 * 32^2)
    hp.image_max_pixels = 4194304; // clip.vision.image_max_pixels (4096 * 32^2)
    hp.image_resize_algo = RESIZE_ALGO_LANCZOS;
    hp.image_resize_pad = false;
    hp.custom_image_min_tokens = min_tok;
    hp.custom_image_max_tokens = max_tok;
    hp.set_limit_hy_v4_flash_tokens();
    return hp;
}

int hy_v4_flash_tokens(const clip_hparams & hp, const clip_image_size & input) {
    const int cell = hp.patch_size * hp.n_merge;
    const clip_image_size target = mtmd_image_preprocessor_hy_v4_flash::get_target_size(hp, input);
    const int ow = target.width / cell;
    const int oh = target.height / cell;
    return (ow + 1) * oh;
}

bool test_hy_v4_flash_limits() {
    bool ok = true;
    const clip_hparams def_hp = hy_v4_flash_hparams(-1, -1);
    const clip_image_size def_sz = mtmd_image_preprocessor_hy_v4_flash::get_target_size(def_hp, {500, 333});
    ok &= check(def_sz.width == 512 && def_sz.height == 320 && hy_v4_flash_tokens(def_hp, {500, 333}) == 170,
                "hy_v4_flash default 500x333 gives " + size_str(def_sz) + ", expected 512x320 (170 tokens)");

    // Explicit cap includes row newlines: 24x16 (patch=4, merge=2 -> 3x2 grid = 8 tokens) under cap 6 -> 6 tokens
    clip_hparams tiny;
    tiny.patch_size = 4;
    tiny.n_merge = 2;
    tiny.image_min_pixels = 4 * 64;
    tiny.image_max_pixels = 64 * 64;
    tiny.image_resize_algo = RESIZE_ALGO_LANCZOS;
    tiny.custom_image_max_tokens = 6;
    tiny.set_limit_hy_v4_flash_tokens();
    const int tiny_tok = hy_v4_flash_tokens(tiny, {24, 16});
    const clip_image_size tiny_sz = mtmd_image_preprocessor_hy_v4_flash::get_target_size(tiny, {24, 16});
    ok &= check(tiny_sz.width == 16 && tiny_sz.height == 16 && tiny_tok == 6,
                "hy_v4_flash 24x16 with --image-max-tokens 6 gives " + size_str(tiny_sz) + " (" +
                std::to_string(tiny_tok) + " tokens), expected 16x16 (6 tokens)");

    // Geometry preservation under explicit token limits (F4):
    // 1024x1024 with --image-max-tokens 512 must keep square 22x22 (704x704, 506 tokens), not a 1x256 strip.
    {
        const clip_hparams hp_max = hy_v4_flash_hparams(-1, 512);
        const clip_image_size sz  = mtmd_image_preprocessor_hy_v4_flash::get_target_size(hp_max, {1024, 1024});
        const int tok = hy_v4_flash_tokens(hp_max, {1024, 1024});
        ok &= check(sz.width == 22 * 32 && sz.height == 22 * 32 && tok == 506,
                    "hy_v4_flash 1024x1024 with --image-max-tokens 512 gives " + size_str(sz) + " (" +
                    std::to_string(tok) + " tokens), expected 704x704 (22x22, 506 tokens)");
    }
    // 256x256 with --image-min-tokens 512 must stay near square (23x22 -> 736x704, 528 tokens), not a 1x256 strip.
    {
        const clip_hparams hp_min = hy_v4_flash_hparams(512, -1);
        const clip_image_size sz  = mtmd_image_preprocessor_hy_v4_flash::get_target_size(hp_min, {256, 256});
        const int tok = hy_v4_flash_tokens(hp_min, {256, 256});
        ok &= check(sz.width == 23 * 32 && sz.height == 22 * 32 && tok == 528,
                    "hy_v4_flash 256x256 with --image-min-tokens 512 gives " + size_str(sz) + " (" +
                    std::to_string(tok) + " tokens), expected 736x704 (23x22, 528 tokens)");
    }
    // Exact tight budget [512, 512] on 1024x1024 must search better factorizations and pick 31x16 (992x512), not 1x256.
    {
        const clip_hparams hp_exact = hy_v4_flash_hparams(512, 512);
        const clip_image_size sz    = mtmd_image_preprocessor_hy_v4_flash::get_target_size(hp_exact, {1024, 1024});
        const int tok = hy_v4_flash_tokens(hp_exact, {1024, 1024});
        ok &= check(sz.width == 31 * 32 && sz.height == 16 * 32 && tok == 512,
                    "hy_v4_flash 1024x1024 with exact limit 512-512 gives " + size_str(sz) + " (" +
                    std::to_string(tok) + " tokens), expected 992x512 (31x16, 512 tokens)");
    }

    // Impossible bounds fail at load
    ok &= check(throws_runtime_error([] { hy_v4_flash_hparams(-1, 1); }, "is below 2"),
                "hy_v4_flash accepts --image-max-tokens 1");
    ok &= check(throws_runtime_error([] { hy_v4_flash_hparams(20, 10); }, "admit no hy_v4_flash image"),
                "hy_v4_flash accepts --image-min-tokens 20 with --image-max-tokens 10");
    ok &= check(throws_runtime_error([] { hy_v4_flash_hparams(9000, -1); }, "admit no hy_v4_flash image"),
                "hy_v4_flash accepts --image-min-tokens 9000 under GGUF max pixels");
    ok &= check(throws_runtime_error([] { hy_v4_flash_hparams(-1, std::numeric_limits<int32_t>::max()); }, "at most"),
                "hy_v4_flash accepts overflowing --image-max-tokens");

    // Sweep caps and min/max pairs across all image aspect ratios
    for (int cap : {2, 3, 4, 6, 8, 12, 24, 64}) {
        const clip_hparams hp = hy_v4_flash_hparams(-1, cap);
        for (const clip_image_size & s : deepseek_sweep_sizes()) {
            const int n = hy_v4_flash_tokens(hp, s);
            ok &= check(n >= 2 && n <= cap,
                        "hy_v4_flash " + size_str(s) + " with --image-max-tokens " + std::to_string(cap) +
                        " gives " + std::to_string(n) + " tokens");
        }
    }
    for (const auto & [min_t, max_t] : std::vector<std::pair<int, int>>{{6, 6}, {10, 12}, {60, 64}}) {
        const clip_hparams hp = hy_v4_flash_hparams(min_t, max_t);
        for (const clip_image_size & s : deepseek_sweep_sizes()) {
            const int n = hy_v4_flash_tokens(hp, s);
            ok &= check(n >= min_t && n <= max_t,
                        "hy_v4_flash " + size_str(s) + " with limits " + std::to_string(min_t) + "-" +
                        std::to_string(max_t) + " gives " + std::to_string(n) + " tokens");
        }
    }

    // Verify Lanczos-3 resampling differs from Pillow bicubic on a sharp impulse step (24x16 -> 16x16)
    {
        clip_ctx ctx_l, ctx_b;
        ctx_l.hparams = tiny;
        ctx_l.hparams.image_resize_algo = RESIZE_ALGO_LANCZOS;
        ctx_b.hparams = tiny;
        ctx_b.hparams.image_resize_algo = RESIZE_ALGO_BICUBIC_PILLOW;
        for (int c = 0; c < 3; ++c) {
            ctx_l.hparams.image_mean[c] = ctx_b.hparams.image_mean[c] = 0.0f;
            ctx_l.hparams.image_std[c]  = ctx_b.hparams.image_std[c]  = 1.0f;
        }
        clip_image_u8 img;
        img.nx = 24;
        img.ny = 16;
        img.buf.assign(24 * 16 * 3, 0);
        for (int y = 0; y < 16; ++y) {
            for (int x = 10; x < 14; ++x) {
                for (int c = 0; c < 3; ++c) {
                    img.buf[(y * 24 + x) * 3 + c] = 255;
                }
            }
        }
        clip_image_f32_batch b_l, b_b;
        mtmd_image_preprocessor_hy_v4_flash pp_l(&ctx_l);
        mtmd_image_preprocessor_hy_v4_flash pp_b(&ctx_b);
        ok &= check(pp_l.preprocess(img, b_l) && pp_b.preprocess(img, b_b), "hy_v4_flash resize preprocess failed");
        float max_diff = 0.0f;
        for (size_t i = 0; i < b_l.entries[0]->buf.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(b_l.entries[0]->buf[i] - b_b.entries[0]->buf[i]));
        }
        ok &= check(max_diff > 1e-3f, "RESIZE_ALGO_LANCZOS must produce distinct samples from RESIZE_ALGO_BICUBIC_PILLOW");
    }
    return ok;
}

clip_hparams muse_glimmer_hparams(int min_tok, int max_tok) {
    clip_hparams hp;
    hp.patch_size = 14;
    hp.n_merge = 2;
    hp.image_resize_algo = RESIZE_ALGO_LANCZOS;
    hp.image_resize_pad = false;
    hp.custom_image_min_tokens = min_tok;
    hp.custom_image_max_tokens = max_tok;
    hp.set_limit_image_tokens(1, 4096);
    return hp;
}

int muse_glimmer_tokens(const clip_hparams & hp, const clip_image_size & input) {
    const int cell = hp.patch_size * hp.n_merge;
    const clip_image_size target = mtmd_image_preprocessor_muse_glimmer::get_target_size(hp, input);
    return cells(target, cell);
}

bool test_muse_glimmer_limits() {
    bool ok = true;
    const clip_hparams def_hp = muse_glimmer_hparams(-1, -1);
    const clip_image_size def_sz = mtmd_image_preprocessor_muse_glimmer::get_target_size(def_hp, {640, 488});
    ok &= check(def_sz.width == 616 && def_sz.height == 476 && muse_glimmer_tokens(def_hp, {640, 488}) == 374,
                "muse_glimmer default 640x488 gives " + size_str(def_sz) + ", expected 616x476 (374 tokens)");

    // Thin strips under --image-max-tokens must never exceed the cap
    for (const clip_image_size & s : {clip_image_size{3000, 10}, clip_image_size{10, 3000}}) {
        const int tok = muse_glimmer_tokens(muse_glimmer_hparams(-1, 40), s);
        ok &= check(tok >= 1 && tok <= 40,
                    "muse_glimmer " + size_str(s) + " with --image-max-tokens 40 gives " + std::to_string(tok) + " tokens");
    }
    // Explicit --image-min-tokens upscales small images to at least the minimum
    const int up = muse_glimmer_tokens(muse_glimmer_hparams(64, -1), {112, 112});
    ok &= check(up == 64,
                "muse_glimmer 112x112 with --image-min-tokens 64 gives " + std::to_string(up) + " tokens, expected 64");

    // Sweep caps and min/max pairs across all image aspect ratios
    for (int cap : {1, 2, 4, 8, 16, 40, 64}) {
        const clip_hparams hp = muse_glimmer_hparams(-1, cap);
        for (const clip_image_size & s : deepseek_sweep_sizes()) {
            const int n = muse_glimmer_tokens(hp, s);
            ok &= check(n >= 1 && n <= cap,
                        "muse_glimmer " + size_str(s) + " with --image-max-tokens " + std::to_string(cap) +
                        " gives " + std::to_string(n) + " tokens");
        }
    }
    for (const auto & [min_t, max_t] : std::vector<std::pair<int, int>>{{6, 6}, {10, 12}, {60, 64}}) {
        const clip_hparams hp = muse_glimmer_hparams(min_t, max_t);
        for (const clip_image_size & s : deepseek_sweep_sizes()) {
            const int n = muse_glimmer_tokens(hp, s);
            ok &= check(n >= min_t && n <= max_t,
                        "muse_glimmer " + size_str(s) + " with limits " + std::to_string(min_t) + "-" +
                        std::to_string(max_t) + " gives " + std::to_string(n) + " tokens");
        }
    }

    ok &= check(throws_runtime_error([] { muse_glimmer_hparams(-1, std::numeric_limits<int32_t>::max()); }, "at most"),
                "muse_glimmer accepts overflowing --image-max-tokens");
    return ok;
}

} // namespace

bool test_mtmd_image_token_limits() {
    bool ok = true;
    ok &= test_defaults();
    ok &= test_inkling2v_limits();
    ok &= test_glm5v_limits();
    ok &= test_deepseek_limits();
    ok &= test_deepseek_min_and_max();
    ok &= test_deepseek_thin_strips();
    ok &= test_oversized_overrides();
    ok &= test_hy_v4_flash_limits();
    ok &= test_muse_glimmer_limits();
    return ok;
}
