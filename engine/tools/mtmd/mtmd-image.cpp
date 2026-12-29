#include "mtmd-image.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

//
// base implementation
//

void mtmd_image_preprocessor::img_u8_to_f32(const clip_image_u8 & src, clip_image_f32 & dst, const float mean[3], const float std[3]) {
    dst.nx = src.nx;
    dst.ny = src.ny;
    dst.buf.resize(src.buf.size());

    // TODO @ngxson : seems like this could be done more efficiently on cgraph
    for (size_t i = 0; i < src.buf.size(); ++i) {
        int c = i % 3; // rgb
        dst.buf[i] = (static_cast<float>(src.buf[i]) / 255.0f - mean[c]) / std[c];
    }
}

void mtmd_image_preprocessor::img_u8_to_f32(const clip_image_u8 & src, clip_image_f32 & dst) {
    dst.nx = src.nx;
    dst.ny = src.ny;
    dst.buf.resize(src.buf.size());

    for (size_t i = 0; i < src.buf.size(); ++i) {
        dst.buf[i] = static_cast<float>(src.buf[i]);
    }
}

// set of tools to manipulate images
// in the future, we can have HW acceleration by allowing this struct to access 3rd party lib like imagick or opencv
struct img_tool {
    static void resize(
            const clip_image_u8 & src,
            clip_image_u8 & dst,
            const clip_image_size & target_resolution,
            resize_algo algo,
            bool add_padding = true, // TODO: define the behavior for add_padding = false
            std::array<uint8_t, 3> pad_color = {0, 0, 0}) {
        dst.nx = target_resolution.width;
        dst.ny = target_resolution.height;
        dst.buf.resize(3 * dst.nx * dst.ny);

        if (dst.nx == src.nx && dst.ny == src.ny) {
            // no resize needed, simple copy
            dst.buf = src.buf;
            return;
        }

        if (!add_padding) {
            // direct resize
            switch (algo) {
                case RESIZE_ALGO_BILINEAR:
                    resize_bilinear(src, dst, target_resolution.width, target_resolution.height);
                    break;
                case RESIZE_ALGO_BICUBIC:
                    resize_bicubic(src, dst, target_resolution.width, target_resolution.height);
                    break;
                case RESIZE_ALGO_BICUBIC_PILLOW:
                    resize_pillow(src, dst, target_resolution.width, target_resolution.height, RESIZE_ALGO_BICUBIC_PILLOW);
                    break;
                case RESIZE_ALGO_LANCZOS:
                    resize_pillow(src, dst, target_resolution.width, target_resolution.height, RESIZE_ALGO_LANCZOS);
                    break;
                default:
                    throw std::runtime_error("Unsupported resize algorithm");
            }
        } else {
            // resize with padding
            clip_image_u8 resized_image;
            float scale_w = static_cast<float>(target_resolution.width) / src.nx;
            float scale_h = static_cast<float>(target_resolution.height) / src.ny;
            float scale = std::min(scale_w, scale_h);
            int new_width  = std::min(static_cast<int>(std::ceil(src.nx * scale)), target_resolution.width);
            int new_height = std::min(static_cast<int>(std::ceil(src.ny * scale)), target_resolution.height);

            switch (algo) {
                case RESIZE_ALGO_BILINEAR:
                    resize_bilinear(src, resized_image, new_width, new_height);
                    break;
                case RESIZE_ALGO_BICUBIC:
                    resize_bicubic(src, resized_image, new_width, new_height);
                    break;
                case RESIZE_ALGO_BICUBIC_PILLOW:
                    resize_pillow(src, resized_image, new_width, new_height, RESIZE_ALGO_BICUBIC_PILLOW);
                    break;
                case RESIZE_ALGO_LANCZOS:
                    resize_pillow(src, resized_image, new_width, new_height, RESIZE_ALGO_LANCZOS);
                    break;
                default:
                    throw std::runtime_error("Unsupported resize algorithm");
            }

            // fill dst with pad_color
            fill(dst, pad_color);

            int offset_x = (target_resolution.width  - new_width)  / 2;
            int offset_y = (target_resolution.height - new_height) / 2;

            composite(dst, resized_image, offset_x, offset_y);
        }
    }

    static void crop(const clip_image_u8 & image, clip_image_u8 & dst, int x, int y, int w, int h) {
        GGML_ASSERT(x >= 0 && y >= 0 && w > 0 && h > 0);
        GGML_ASSERT(x + w <= image.nx && y + h <= image.ny);
        dst.nx = w;
        dst.ny = h;
        dst.buf.resize(3 * w * h);

        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                int src_idx = 3 * ((y + i)*image.nx + (x + j));
                int dst_idx = 3 * (i*w + j);
                dst.buf[dst_idx]     = image.buf[src_idx];
                dst.buf[dst_idx + 1] = image.buf[src_idx + 1];
                dst.buf[dst_idx + 2] = image.buf[src_idx + 2];
            }
        }
    }

    // the short edge of a very thin image is raised to align_size, so the area can be above max_pixels: cut the long edge
    static clip_image_size limit_long_edge(clip_image_size size, int align_size, int max_pixels) {
        if ((int64_t) size.width * size.height > max_pixels) {
            int & long_edge  = size.width > size.height ? size.width  : size.height;
            int & short_edge = size.width > size.height ? size.height : size.width;
            long_edge = std::max(align_size, max_pixels / short_edge / align_size * align_size);
        }
        return size;
    }

    // calculate the size of the **resized** image, while preserving the aspect ratio
    // the calculated size will be aligned to the nearest multiple of align_size
    // if H or W size is larger than longest_edge, it will be resized to longest_edge
    static clip_image_size calc_size_preserved_ratio(const clip_image_size & inp_size, const int align_size, const int longest_edge) {
        GGML_ASSERT(align_size > 0);
        if (inp_size.width <= 0 || inp_size.height <= 0 || longest_edge <= 0) {
            return {0, 0};
        }

        float scale = std::min(static_cast<float>(longest_edge) / inp_size.width,
                               static_cast<float>(longest_edge) / inp_size.height);

        float target_width_f  = static_cast<float>(inp_size.width)  * scale;
        float target_height_f = static_cast<float>(inp_size.height) * scale;

        auto ceil_by_factor = [f = align_size](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(f))) * f; };
        int aligned_width  = ceil_by_factor(target_width_f);
        int aligned_height = ceil_by_factor(target_height_f);

        return {aligned_width, aligned_height};
    }

    // calculate the size of the **resized** image, while preserving the aspect ratio
    // the calculated size will have min_pixels <= W*H <= max_pixels
    // this is referred as "smart_resize" in transformers code
    static clip_image_size calc_size_preserved_ratio(const clip_image_size & inp_size, const int align_size, const int min_pixels, const int max_pixels) {
        GGML_ASSERT(align_size > 0);
        const int width  = inp_size.width;
        const int height = inp_size.height;

        auto round_by_factor = [f = align_size](float x) { return static_cast<int>(std::round(x / static_cast<float>(f))) * f; };
        auto ceil_by_factor  = [f = align_size](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(f))) * f; };
        auto floor_by_factor = [f = align_size](float x) { return static_cast<int>(std::floor(x / static_cast<float>(f))) * f; };

        // always align up first
        int h_bar = std::max(align_size, round_by_factor(height));
        int w_bar = std::max(align_size, round_by_factor(width));

        if (h_bar * w_bar > max_pixels) {
            const auto beta = std::sqrt(static_cast<float>(height * width) / max_pixels);
            h_bar = std::max(align_size, floor_by_factor(height / beta));
            w_bar = std::max(align_size, floor_by_factor(width  / beta));
        } else if (h_bar * w_bar < min_pixels) {
            const auto beta = std::sqrt(static_cast<float>(min_pixels) / (height * width));
            h_bar = ceil_by_factor(height * beta);
            w_bar = ceil_by_factor(width * beta);
        }

        return {w_bar, h_bar};
    }

    // size of an image smart-resized to whole align_size cells within [min_pixels, max_pixels] (0: no bound), for a
    // preprocessor whose own sizing left the limits; when rounding to one bound crosses the other, it takes the grid
    // within both that best keeps the aspect ratio
    static clip_image_size calc_size_within_pixels(const clip_image_size & original_size, const int align_size,
                                                   const int64_t min_pixels, const int64_t max_pixels) {
        GGML_ASSERT(align_size > 0 && original_size.width > 0 && original_size.height > 0);
        const int64_t patch_area = int64_t(align_size) * align_size;
        const int64_t min_tok = min_pixels > 0 ? std::max<int64_t>(1, (min_pixels + patch_area - 1) / patch_area) : 1;
        const int64_t max_tok = max_pixels > 0 ? std::max<int64_t>(1, max_pixels / patch_area) : 0;

        auto fits_bounds = [min_tok, max_tok](int64_t gx, int64_t gy) {
            const int64_t area = gx * gy;
            return area >= min_tok && (max_tok == 0 || area <= max_tok);
        };

        auto round_grid = [align_size](double x) -> int64_t {
            return std::max<int64_t>(1, static_cast<int64_t>(std::round(x / align_size)));
        };
        auto floor_grid = [align_size](double x, double eps) -> int64_t {
            return std::max<int64_t>(1, static_cast<int64_t>(std::floor(x / align_size + eps)));
        };
        auto ceil_grid = [align_size](double x, double eps) -> int64_t {
            return std::max<int64_t>(1, static_cast<int64_t>(std::ceil(x / align_size - eps)));
        };

        // Start from original aspect ratio (matching calc_size_preserved_ratio / smart_resize).
        const double orig_w = double(original_size.width);
        const double orig_h = double(original_size.height);
        const double orig_pixels = orig_w * orig_h;
        int64_t gx = round_grid(orig_w);
        int64_t gy = round_grid(orig_h);

        if (max_tok > 0 && gx * gy > max_tok) {
            const double beta = std::sqrt(orig_pixels / double(max_tok * patch_area));
            gx = floor_grid(orig_w / beta, 1e-9);
            gy = floor_grid(orig_h / beta, 1e-9);
            if (gx * gy > max_tok) {
                gx = floor_grid(orig_w / beta, 0.0);
                gy = floor_grid(orig_h / beta, 0.0);
            }
            if (gx * gy > max_tok) {
                if (gy == 1) {
                    gx = std::max<int64_t>(1, max_tok);
                } else if (gx == 1) {
                    gy = std::max<int64_t>(1, max_tok);
                }
            }
        } else if (gx * gy < min_tok) {
            const double beta = std::sqrt(double(min_tok * patch_area) / orig_pixels);
            gx = ceil_grid(orig_w * beta, 1e-9);
            gy = ceil_grid(orig_h * beta, 1e-9);
            if (gx * gy < min_tok) {
                gx = ceil_grid(orig_w * beta, 0.0);
                gy = ceil_grid(orig_h * beta, 0.0);
            }
        }

        // When both min and max bounds are active and single-sided rounding crosses the opposite bound,
        // select the feasible aligned grid in [min_tok, max_tok] that best preserves the input aspect ratio.
        if (max_tok > 0 && min_tok <= max_tok && !fits_bounds(gx, gy)) {
            const bool wide = original_size.width >= original_size.height;
            const double long_short_ratio = wide ? (orig_w / orig_h) : (orig_h / orig_w);
            const double log_target_ratio = std::log(long_short_ratio);
            const int64_t max_short = static_cast<int64_t>(std::sqrt(double(max_tok)));
            double best_err = std::numeric_limits<double>::infinity();
            int64_t best_area = -1;
            int64_t best_a = 1;
            int64_t best_b = max_tok;
            for (int64_t a = 1; a <= max_short; ++a) {
                const int64_t b_lo = std::max<int64_t>(a, (min_tok + a - 1) / a);
                const int64_t b_hi = max_tok / a;
                if (b_lo > b_hi) {
                    continue;
                }
                const double ideal_b = double(a) * long_short_ratio;
                const int64_t cand_b[2] = {
                    std::clamp<int64_t>(static_cast<int64_t>(std::floor(ideal_b)), b_lo, b_hi),
                    std::clamp<int64_t>(static_cast<int64_t>(std::ceil(ideal_b)),  b_lo, b_hi),
                };
                for (int64_t b : cand_b) {
                    const double err = std::fabs(std::log(double(b) / double(a)) - log_target_ratio);
                    const int64_t area = a * b;
                    if (err + 1e-12 < best_err || (std::fabs(err - best_err) <= 1e-12 && area > best_area)) {
                        best_err = err;
                        best_area = area;
                        best_a = a;
                        best_b = b;
                    }
                }
            }
            gx = wide ? best_b : best_a;
            gy = wide ? best_a : best_b;
        }

        return { static_cast<int>(gx * align_size), static_cast<int>(gy * align_size) };
    }

    // draw src image into dst image at offset (offset_x, offset_y)
    static void composite(clip_image_u8 & dst, const clip_image_u8 & src, int offset_x, int offset_y) {
        for (int y = 0; y < src.ny; ++y) {
            for (int x = 0; x < src.nx; ++x) {
                int dx = x + offset_x;
                int dy = y + offset_y;
                // skip pixels that would be out of bounds in the destination
                if (dx < 0 || dy < 0 || dx >= dst.nx || dy >= dst.ny) {
                    continue;
                }
                size_t dst_idx = 3 * (static_cast<size_t>(dy) * dst.nx + static_cast<size_t>(dx));
                size_t src_idx = 3 * (static_cast<size_t>(y) * src.nx + static_cast<size_t>(x));
                dst.buf[dst_idx + 0] = src.buf[src_idx + 0];
                dst.buf[dst_idx + 1] = src.buf[src_idx + 1];
                dst.buf[dst_idx + 2] = src.buf[src_idx + 2];
            }
        }
    }

    // fill the image with a solid color
    static void fill(clip_image_u8 & img, const std::array<uint8_t, 3> & color) {
        for (size_t i = 0; i < img.buf.size(); i += 3) {
            img.buf[i]     = color[0];
            img.buf[i + 1] = color[1];
            img.buf[i + 2] = color[2];
        }
    }

private:
    // Bilinear resize function
    static void resize_bilinear(const clip_image_u8 & src, clip_image_u8 & dst, int target_width, int target_height) {
        if (src.nx == 0 || src.ny == 0) { dst.nx = dst.ny = 0; dst.buf.clear(); return; }
        if (target_width  <= 0) target_width  = 1;
        if (target_height <= 0) target_height = 1;

        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize(3 * target_width * target_height);

        float x_ratio = target_width  > 1 ? static_cast<float>(src.nx - 1) / (target_width  - 1) : 0.0f;
        float y_ratio = target_height > 1 ? static_cast<float>(src.ny - 1) / (target_height - 1) : 0.0f;

        for (int y = 0; y < target_height; ++y) {
            for (int x = 0; x < target_width; ++x) {
                float px = x * x_ratio;
                float py = y * y_ratio;

                int x0 = std::min(static_cast<int>(px), src.nx - 1);
                int y0 = std::min(static_cast<int>(py), src.ny - 1);
                int x1 = std::min(x0 + 1, src.nx - 1);
                int y1 = std::min(y0 + 1, src.ny - 1);

                float xf = px - x0;
                float yf = py - y0;

                for (int c = 0; c < 3; ++c) {
                    float top    = lerp(static_cast<float>(src.buf[3 * (y0 * src.nx + x0) + c]),
                                        static_cast<float>(src.buf[3 * (y0 * src.nx + x1) + c]),
                                        xf);
                    float bottom = lerp(static_cast<float>(src.buf[3 * (y1 * src.nx + x0) + c]),
                                        static_cast<float>(src.buf[3 * (y1 * src.nx + x1) + c]),
                                        xf);
                    dst.buf[3 * (y * target_width + x) + c] = static_cast<uint8_t>(lerp(top, bottom, yf));
                }
            }
        }
    }

    // Bicubic resize function
    // part of image will be cropped if the aspect ratio is different
    static bool resize_bicubic(const clip_image_u8 & img, clip_image_u8 & dst, int target_width, int target_height) {
        const int nx = img.nx;
        const int ny = img.ny;

        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize(3 * target_width * target_height);

        float Cc;
        float C[5] = {};
        float d0, d2, d3, a0, a1, a2, a3;
        int i, j, k, jj;
        int x, y;
        float dx, dy;
        float tx, ty;

        tx = (float)nx / (float)target_width;
        ty = (float)ny / (float)target_height;

        // Bicubic interpolation; adapted from ViT.cpp, inspired from :
        //    -> https://github.com/yglukhov/bicubic-interpolation-image-processing/blob/master/libimage.c#L36
        //    -> https://en.wikipedia.org/wiki/Bicubic_interpolation

        for (i = 0; i < target_height; i++) {
            for (j = 0; j < target_width; j++) {
                x = (int)(tx * j);
                y = (int)(ty * i);

                dx = tx * j - x;
                dy = ty * i - y;

                for (k = 0; k < 3; k++) {
                    for (jj = 0; jj <= 3; jj++) {
                        d0 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x - 1, 0, nx - 1)) * 3 + k] - img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];
                        d2 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x + 1, 0, nx - 1)) * 3 + k] - img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];
                        d3 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x + 2, 0, nx - 1)) * 3 + k] - img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];
                        a0 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];

                        a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                        a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
                        a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;

                        C[jj] = a0 + a1 * dx + a2 * dx * dx + a3 * dx * dx * dx;

                        d0 = C[0] - C[1];
                        d2 = C[2] - C[1];
                        d3 = C[3] - C[1];
                        a0 = C[1];
                        a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                        a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
                        a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;
                        Cc = a0 + a1 * dy + a2 * dy * dy + a3 * dy * dy * dy;

                        const uint8_t Cc2 = std::min(std::max(std::round(Cc), 0.0f), 255.0f);
                        dst.buf[(i * target_width + j) * 3 + k] = float(Cc2);
                    }
                }
            }
        }

        return true;
    }

    // Bicubic/Lanczos resize function using Pillow's ImagingResample algorithm
    // Adapted from https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
    //
    // Key Difference with resize_bicubic:
    // 1. Uses separable filtering: horizontal pass followed by vertical pass
    // 2. Pre-computes normalized filter coefficients for each output pixel
    // 3. Applies convolution using fixed-point integer arithmetic for performance
    static bool resize_pillow(const clip_image_u8 & img, clip_image_u8 & dst, int target_width, int target_height, resize_algo algo) {
        // Fixed-point precision: 22 bits = 32 (int32_t) - 8 (uint8_t pixels) - 2 (headroom for accumulation)
        // This allows encoding fractional weights as integers: weight * 2^22
        const int PRECISION_BITS = 32 - 8 - 2;

        // Filter support radius: bicubic extends 2 pixels, lanczos extends 3 pixels
        const double filter_support = algo == RESIZE_ALGO_LANCZOS ? 3.0 : 2.0;

        // Returns filter weight for distance x from pixel center
        // Note: for bicubic, Pillow uses a = -0.5 (GGML/PyTorch takes a = -0.75)
        auto resample_filter = [algo](double x) -> double {
            if (algo == RESIZE_ALGO_LANCZOS) {
                if (-3.0 <= x && x < 3.0) {
                    auto sinc = [](double v) {
                        if (v == 0.0) {
                            return 1.0;
                        }
                        const double pi_v = v * 3.141592653589793238462643383279502884;
                        return std::sin(pi_v) / pi_v;
                    };
                    return sinc(x) * sinc(x / 3.0);
                }
                return 0.0;
            }
            constexpr double a = -0.5;
            if (x < 0.0) {
                x = -x;
            }
            if (x < 1.0) {
                return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
            }
            if (x < 2.0) {
                return (((x - 5) * x + 8) * x - 4) * a;
            }
            return 0.0;  // Zero outside [-2, 2]
        };

        // Clipping function for 8-bit values
        auto clip8 = [](int val) -> uint8_t {
            if (val < 0) return 0;
            if (val > 255) return 255;
            return static_cast<uint8_t>(val);
        };

        // Precompute filter coefficients for ONE dimension (horizontal or vertical)
        //
        // Parameters:
        //   inSize  - Number of pixels in input dimension (e.g., src_width or src_height)
        //   outSize - Number of pixels in output dimension (e.g., target_width or target_height)
        //   bounds  - [OUTPUT] Array of size outSize*2 storing input pixel ranges:
        //             bounds[xx*2+0] = first input pixel index for output pixel xx (xmin)
        //             bounds[xx*2+1] = number of input pixels for output pixel xx (xcnt)
        //   weights - [OUTPUT] Array of size outSize*ksize storing fixed-point filter weights:
        //             kk[xx*ksize + x] = weight for input pixel x contributing to output pixel xx
        //
        // Returns: kernel size (ksize) - number of input pixels that contribute to each output pixel
        auto precompute_weights = [&](int inSize, int outSize,
                                     std::vector<int> & bounds, std::vector<int32_t> & weights) -> int {
            GGML_ASSERT(inSize > 0 && outSize > 0);
            double support, scale, filterscale;
            double center, ww, ss;
            int xx, x, ksize, xmin, xmax, xcnt;

            // Calculate scaling factor: ratio of input range to output size
            filterscale = scale = (double)inSize / outSize;
            // For upsampling (scale < 1), keep filterscale = 1 to maintain filter sharpness
            // For downsampling (scale > 1), widen filter to prevent aliasing
            if (filterscale < 1.0) {
                filterscale = 1.0;
            }

            // Determine filter support radius and kernel size
            support = filter_support * filterscale;  // Widen filter when downsampling
            ksize = static_cast<int>(std::ceil(support)) * 2 + 1;  // Total pixels in kernel

            std::vector<double> pre_weights(outSize * ksize);  // Temporary weights
            bounds.resize(outSize * 2);

            // For each output pixel, compute its filter coefficients
            for (xx = 0; xx < outSize; xx++) {
                // Calculate the center position in input space (pixel-center convention: +0.5)
                center = (xx + 0.5) * scale;
                ww = 0.0;  // Sum of weights for normalization
                ss = 1.0 / filterscale;  // Scale factor for filter function

                // Determine the range of input pixels that contribute to this output pixel
                xmin = static_cast<int>(center - support + 0.5);
                if (xmin < 0) {
                    xmin = 0;
                }

                xmax = static_cast<int>(center + support + 0.5);
                if (xmax > inSize) {
                    xmax = inSize;
                }

                xcnt = xmax - xmin;

                // Compute filter weights for each contributing input pixel
                for (x = 0; x < xcnt; x++) {
                    // Distance from input pixel center to output pixel center in input space
                    double w = resample_filter((x + xmin - center + 0.5) * ss);
                    pre_weights[xx * ksize + x] = w;
                    ww += w;  // Accumulate for normalization
                }

                // Normalize weights to sum to 1.0 (preserves brightness)
                for (x = 0; x < xcnt; x++) {
                    if (ww != 0.0) {
                        pre_weights[xx * ksize + x] /= ww;
                    }
                }

                // Zero-pad remaining kernel positions
                for (; x < ksize; x++) {
                    pre_weights[xx * ksize + x] = 0;
                }

                // Store input pixel range for this output pixel
                bounds[xx * 2 + 0] = xmin;
                bounds[xx * 2 + 1] = xcnt;
            }

            // Convert floating-point coefficients to fixed-point integers
            // Formula: int32 = round(float * 2^PRECISION_BITS)
            weights.resize(outSize * ksize);
            for (int i = 0; i < outSize * ksize; i++) {
                if (pre_weights[i] < 0) {
                    weights[i] = static_cast<int32_t>(-0.5 + pre_weights[i] * (1 << PRECISION_BITS));
                } else {
                    weights[i] = static_cast<int32_t>(0.5 + pre_weights[i] * (1 << PRECISION_BITS));
                }
            }

            return ksize;
        };

        // Horizontal resampling pass
        // Resizes width from imIn.nx to imOut.nx, preserving height
        auto resample_horizontal = [&](const clip_image_u8 & imIn, clip_image_u8 & imOut,
                                       int ksize, const std::vector<int> & bounds, const std::vector<int32_t> & weights) {
            imOut.ny = imIn.ny;
            imOut.buf.resize(3 * imOut.nx * imOut.ny);

            // Process each row independently
            for (int yy = 0; yy < imOut.ny; yy++) {
                // For each output pixel in this row
                for (int xx = 0; xx < imOut.nx; xx++) {
                    // Get the range of input pixels and filter coefficients
                    int xmin = bounds[xx * 2 + 0];  // First input pixel index
                    int xcnt = bounds[xx * 2 + 1];  // Number of input pixels

                    // Initialize accumulators for RGB channels with rounding bias (0.5 in fixed-point)
                    int32_t ss0 = 1 << (PRECISION_BITS - 1);
                    int32_t ss1 = 1 << (PRECISION_BITS - 1);
                    int32_t ss2 = 1 << (PRECISION_BITS - 1);

                    // Convolve: sum weighted input pixels
                    for (int x = 0; x < xcnt; x++) {
                        int src_idx = ((yy * imIn.nx) + (x + xmin)) * 3;
                        ss0 += static_cast<uint8_t>(imIn.buf[src_idx + 0]) * weights[xx * ksize + x];  // R channel
                        ss1 += static_cast<uint8_t>(imIn.buf[src_idx + 1]) * weights[xx * ksize + x];  // G channel
                        ss2 += static_cast<uint8_t>(imIn.buf[src_idx + 2]) * weights[xx * ksize + x];  // B channel
                    }

                    // Convert back from fixed-point (divide by 2^PRECISION_BITS) and clamp to [0,255]
                    int dst_idx = (yy * imOut.nx + xx) * 3;
                    imOut.buf[dst_idx + 0] = clip8(ss0 >> PRECISION_BITS);
                    imOut.buf[dst_idx + 1] = clip8(ss1 >> PRECISION_BITS);
                    imOut.buf[dst_idx + 2] = clip8(ss2 >> PRECISION_BITS);
                }
            }
        };

        // Vertical resampling pass
        // Resizes height from imIn.ny to imOut.ny, preserving width
        auto resample_vertical = [&](const clip_image_u8 & imIn, clip_image_u8 & imOut,
                                     int ksize, const std::vector<int> & bounds, const std::vector<int32_t> & weight) {
            imOut.nx = imIn.nx;
            imOut.buf.resize(3 * imOut.nx * imOut.ny);

            // For each output row
            for (int yy = 0; yy < imOut.ny; yy++) {
                // Get the range of input rows and filter coefficients
                int ymin = bounds[yy * 2 + 0];  // First input row index
                int ycnt = bounds[yy * 2 + 1];  // Number of input rows

                // Process each column in this output row
                for (int xx = 0; xx < imOut.nx; xx++) {
                    // Initialize accumulators for RGB channels with rounding bias
                    int32_t ss0 = 1 << (PRECISION_BITS - 1);
                    int32_t ss1 = 1 << (PRECISION_BITS - 1);
                    int32_t ss2 = 1 << (PRECISION_BITS - 1);

                    // Convolve: sum weighted input pixels vertically
                    for (int y = 0; y < ycnt; y++) {
                        int src_idx = ((y + ymin) * imIn.nx + xx) * 3;
                        ss0 += static_cast<uint8_t>(imIn.buf[src_idx + 0]) * weight[yy * ksize + y];  // R channel
                        ss1 += static_cast<uint8_t>(imIn.buf[src_idx + 1]) * weight[yy * ksize + y];  // G channel
                        ss2 += static_cast<uint8_t>(imIn.buf[src_idx + 2]) * weight[yy * ksize + y];  // B channel
                    }

                    // Convert back from fixed-point and clamp to [0,255]
                    int dst_idx = (yy * imOut.nx + xx) * 3;
                    imOut.buf[dst_idx + 0] = clip8(ss0 >> PRECISION_BITS);
                    imOut.buf[dst_idx + 1] = clip8(ss1 >> PRECISION_BITS);
                    imOut.buf[dst_idx + 2] = clip8(ss2 >> PRECISION_BITS);
                }
            }
        };

        // Main resampling logic using separable two-pass approach
        const int src_width = img.nx;
        const int src_height = img.ny;

        dst.nx = target_width;
        dst.ny = target_height;

        bool need_horizontal = (target_width != src_width);
        bool need_vertical = (target_height != src_height);

        // Precompute filter coefficients for both dimensions
        std::vector<int> bounds_horiz, bounds_vert;
        std::vector<int32_t> weights_horiz, weights_vert;
        int ksize_horiz = 0, ksize_vert = 0;

        if (need_horizontal) {
            ksize_horiz = precompute_weights(src_width, target_width, bounds_horiz, weights_horiz);
        }

        if (need_vertical) {
            ksize_vert = precompute_weights(src_height, target_height, bounds_vert, weights_vert);
        }

        // Perform two-pass resampling
        if (need_horizontal && need_vertical) {
            // Both horizontal and vertical
            clip_image_u8 temp;
            temp.nx = target_width;
            resample_horizontal(img, temp, ksize_horiz, bounds_horiz, weights_horiz);
            resample_vertical(temp, dst, ksize_vert, bounds_vert, weights_vert);
        } else if (need_horizontal) {
            // Only horizontal
            resample_horizontal(img, dst, ksize_horiz, bounds_horiz, weights_horiz);
        } else if (need_vertical) {
            // Only vertical
            resample_vertical(img, dst, ksize_vert, bounds_vert, weights_vert);
        } else {
            // No resizing needed - direct copy
            dst.buf = img.buf;
        }

        return true;
    }

    static inline int clip(int x, int lower, int upper) {
        return std::max(lower, std::min(x, upper));
    }

    // Linear interpolation between two points
    static inline float lerp(float s, float e, float t) {
        return s + (e - s) * t;
    }
};


//
// mtmd_image_preprocessor_llava_uhd
//

bool mtmd_image_preprocessor_llava_uhd::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const clip_image_size original_size{img.nx, img.ny};
    auto const inst = get_slice_instructions(original_size);
    std::vector<clip_image_u8_ptr> imgs = slice_image(img, inst);

    for (size_t i = 0; i < imgs.size(); ++i) {
        // clip_image_save_to_bmp(*imgs[i], "slice_" + std::to_string(i) + ".bmp");
        clip_image_f32_ptr res(clip_image_f32_init());
        img_u8_to_f32(*imgs[i], *res, hparams.image_mean, hparams.image_std);
        output.entries.push_back(std::move(res));
    }

    output.grid_x = inst.grid_size.width;
    output.grid_y = inst.grid_size.height;
    return true;
}

mtmd_image_preprocessor_llava_uhd::slice_instructions mtmd_image_preprocessor_llava_uhd::get_slice_instructions(const clip_image_size & original_size) {
    mtmd_image_preprocessor_llava_uhd::slice_instructions res;
    const int patch_size      = get_slice_align();
    const int slice_size      = hparams.image_size;
    const int original_width  = original_size.width;
    const int original_height = original_size.height;

    const bool has_slices    = original_size.width > slice_size || original_size.height > slice_size;
    const bool has_pinpoints = !hparams.image_res_candidates.empty();

    if (!has_slices) {
        // skip slicing logic
        res.overview_size = clip_image_size{slice_size, slice_size};
        res.refined_size  = clip_image_size{0, 0};
        res.grid_size     = clip_image_size{0, 0};

        return res;
    }

    if (has_pinpoints) {
        // has pinpoints, use them to calculate the grid size (e.g. llava-1.6)
        auto refine_size = select_best_resolution(
            original_size,
            hparams.image_res_candidates);
        res.overview_size         = clip_image_size{slice_size, slice_size};
        res.refined_size          = refine_size;
        res.grid_size             = clip_image_size{0, 0};

        LOG_DBG("%s: using pinpoints for slicing\n", __func__);
        LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d\n",
                __func__, original_width, original_height,
                res.overview_size.width, res.overview_size.height,
                res.refined_size.width,  res.refined_size.height);

        for (int y = 0; y < refine_size.height; y += slice_size) {
            for (int x = 0; x < refine_size.width; x += slice_size) {
                slice_coordinates slice;
                slice.x = x;
                slice.y = y;
                slice.size.width  = std::min(slice_size, refine_size.width  - x);
                slice.size.height = std::min(slice_size, refine_size.height - y);
                res.slices.push_back(slice);
                LOG_DBG("%s: slice %d: x=%d, y=%d, size=%dx%d\n",
                        __func__, (int)res.slices.size() - 1,
                        slice.x, slice.y, slice.size.width, slice.size.height);
            }
        }

        res.grid_size.height = refine_size.height / slice_size;
        res.grid_size.width  = refine_size.width  / slice_size;
        LOG_DBG("%s: grid size: %d x %d\n", __func__, res.grid_size.width, res.grid_size.height);

        return res;
    }

    // no pinpoints, dynamically calculate the grid size (e.g. minicpmv)

    auto best_size    = get_best_resize(original_size, slice_size, patch_size, !has_slices);
    res.overview_size = best_size;

    {
        const int max_slice_nums = hparams.max_slice_nums > 0 ? hparams.max_slice_nums : 9;
        const float log_ratio = log((float)original_width / original_height);
        const float ratio = (float)original_width * original_height / (slice_size * slice_size);
        const int multiple = fmin(ceil(ratio), max_slice_nums);

        auto best_grid   = get_best_grid(max_slice_nums, multiple, log_ratio);
        auto refine_size = get_refine_size(original_size, best_grid, slice_size, patch_size, true);
        res.grid_size    = best_grid;
        res.refined_size = refine_size;

        LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
                __func__, original_width, original_height,
                res.overview_size.width, res.overview_size.height,
                res.refined_size.width, res.refined_size.height,
                res.grid_size.width, res.grid_size.height);

        int width  = refine_size.width;
        int height = refine_size.height;
        int grid_x = int(width  / best_grid.width);
        int grid_y = int(height / best_grid.height);
        for (int patches_y = 0,                    ic = 0;
                patches_y < refine_size.height && ic < best_grid.height;
                patches_y += grid_y,              ic += 1) {
            for (int patches_x = 0,                   jc = 0;
                    patches_x < refine_size.width && jc < best_grid.width;
                    patches_x += grid_x,             jc += 1) {
                slice_coordinates slice;
                slice.x = patches_x;
                slice.y = patches_y;
                slice.size.width  = grid_x;
                slice.size.height = grid_y;
                res.slices.push_back(slice);
                LOG_DBG("%s: slice %d: x=%d, y=%d, size=%dx%d\n",
                        __func__, (int)res.slices.size() - 1,
                        slice.x, slice.y, slice.size.width, slice.size.height);
            }
        }
    }

    return res;
}

std::vector<clip_image_u8_ptr> mtmd_image_preprocessor_llava_uhd::slice_image(const clip_image_u8 & img, const mtmd_image_preprocessor_llava_uhd::slice_instructions & inst, bool overview_first) {
    std::vector<clip_image_u8_ptr> output;

    // resize to overview size
    clip_image_u8_ptr resized_img(clip_image_u8_init());
    img_tool::resize(img, *resized_img, inst.overview_size, hparams.image_resize_algo_ov,
                        hparams.image_pad_ov, hparams.image_pad_color_ov);
    if (overview_first) {
        output.push_back(std::move(resized_img));
    }

    if (inst.slices.empty()) {
        // no slices, just return the resized image
        if (!overview_first) {
            output.push_back(std::move(resized_img));
        }
        return output;
    }

    // resize to refined size
    clip_image_u8_ptr refined_img(clip_image_u8_init());
    img_tool::resize(img, *refined_img, inst.refined_size, hparams.image_resize_algo_rf,
                        hparams.image_pad_rf, hparams.image_pad_color_rf);

    // create slices
    for (const auto & slice : inst.slices) {
        int x = slice.x;
        int y = slice.y;
        int w = slice.size.width;
        int h = slice.size.height;

        clip_image_u8_ptr img_slice(clip_image_u8_init());
        img_tool::crop(*refined_img, *img_slice, x, y, w, h);
        output.push_back(std::move(img_slice));
    }

    if (!overview_first) {
        output.push_back(std::move(resized_img));
    }

    return output;
}

clip_image_size mtmd_image_preprocessor_llava_uhd::get_best_resize(const clip_image_size & original_size, int scale_resolution, int patch_size, bool allow_upscale) {
    int width  = original_size.width;
    int height = original_size.height;
    if ((width * height > scale_resolution * scale_resolution) || allow_upscale) {
        float r = static_cast<float>(width) / height;
        height  = static_cast<int>(scale_resolution / std::sqrt(r));
        width   = static_cast<int>(height * r);
    }
    clip_image_size res;
    res.width  = ensure_divide(width,  patch_size);
    res.height = ensure_divide(height, patch_size);
    return img_tool::limit_long_edge(res, patch_size, clip_hparams::uhd_max_pixels(scale_resolution, patch_size));
}

clip_image_size mtmd_image_preprocessor_llava_uhd::resize_maintain_aspect_ratio(const clip_image_size & orig, const clip_image_size & target_max) {
    float scale_width  = static_cast<float>(target_max.width)  / orig.width;
    float scale_height = static_cast<float>(target_max.height) / orig.height;
    float scale = std::min(scale_width, scale_height);
    return clip_image_size{
        static_cast<int>(orig.width  * scale),
        static_cast<int>(orig.height * scale),
    };
}

clip_image_size mtmd_image_preprocessor_llava_uhd::select_best_resolution(const clip_image_size & original_size, const std::vector<clip_image_size> & possible_resolutions) {
    clip_image_size best_fit;
    int min_wasted_area = std::numeric_limits<int>::max();
    int max_effective_resolution = 0;

    for (const clip_image_size & candidate : possible_resolutions) {
        auto target_size = resize_maintain_aspect_ratio(original_size, candidate);
        int effective_resolution = std::min(
            target_size.width * target_size.height,
            original_size.width * original_size.height);
        int wasted_area = (candidate.width * candidate.height) - effective_resolution;

        if (effective_resolution > max_effective_resolution || (effective_resolution == max_effective_resolution && wasted_area < min_wasted_area)) {
            max_effective_resolution = effective_resolution;
            min_wasted_area = wasted_area;
            best_fit = candidate;
        }

        LOG_DBG("%s: candidate: %d x %d, target: %d x %d, wasted: %d, effective: %d\n", __func__, candidate.width, candidate.height, target_size.width, target_size.height, wasted_area, effective_resolution);
    }

    return best_fit;
}

int mtmd_image_preprocessor_llava_uhd::ensure_divide(int length, int patch_size) {
    return std::max(align_round(static_cast<double>(length) / patch_size) * patch_size, patch_size);
}

clip_image_size mtmd_image_preprocessor_llava_uhd::get_refine_size(const clip_image_size & original_size, const clip_image_size & grid, int scale_resolution, int patch_size, bool allow_upscale) {
    int width  = original_size.width;
    int height = original_size.height;
    int grid_x = grid.width;
    int grid_y = grid.height;

    int refine_width  = ensure_divide(width, grid_x);
    int refine_height = ensure_divide(height, grid_y);

    clip_image_size grid_size;
    grid_size.width  = refine_width  / grid_x;
    grid_size.height = refine_height / grid_y;

    auto best_grid_size  = get_best_resize(grid_size, scale_resolution, patch_size, allow_upscale);
    int best_grid_width  = best_grid_size.width;
    int best_grid_height = best_grid_size.height;

    clip_image_size refine_size;
    refine_size.width  = best_grid_width  * grid_x;
    refine_size.height = best_grid_height * grid_y;
    return refine_size;
}

clip_image_size mtmd_image_preprocessor_llava_uhd::get_best_grid(const int max_slice_nums, const int multiple, const float log_ratio) {
    std::vector<int> candidate_split_grids_nums;
    for (int i : {multiple - 1, multiple, multiple + 1}) {
        if (i == 1 || i > max_slice_nums) {
            continue;
        }
        candidate_split_grids_nums.push_back(i);
    }

    std::vector<clip_image_size> candidate_grids;
    for (int split_grids_nums : candidate_split_grids_nums) {
        int m = 1;
        while (m <= split_grids_nums) {
            if (split_grids_nums % m == 0) {
                candidate_grids.push_back(clip_image_size{m, split_grids_nums / m});
            }
            ++m;
        }
    }

    clip_image_size best_grid{1, 1};
    float min_error = std::numeric_limits<float>::infinity();
    for (const auto& grid : candidate_grids) {
        float error = std::abs(log_ratio - std::log(1.0 * grid.width / grid.height));
        if (error < min_error) {
            best_grid = grid;
            min_error = error;
        }
    }
    return best_grid;
}

//
// mtmd_image_preprocessor_minicpmv
//

mtmd_image_preprocessor_llava_uhd::slice_instructions mtmd_image_preprocessor_minicpmv::get_slice_instructions(const clip_image_size & original_size) {
    // overview only for small images, unlike generic llava-uhd which slices once one side exceeds scale resolution
    const int   slice_size = hparams.image_size;
    const float ratio      = (float) original_size.width * original_size.height / (slice_size * slice_size);
    if (ratio <= 1.0f) {
        mtmd_image_preprocessor_llava_uhd::slice_instructions inst;
        inst.overview_size = get_best_resize(original_size, slice_size, get_slice_align(), true);
        inst.refined_size  = clip_image_size{0, 0};
        inst.grid_size     = clip_image_size{0, 0};
        return inst;
    }
    return mtmd_image_preprocessor_llava_uhd::get_slice_instructions(original_size);
}

//
// mtmd_image_preprocessor_fixed_size
//

bool mtmd_image_preprocessor_fixed_size::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    clip_image_u8 resized_image;
    int sz = hparams.image_size;
    img_tool::resize(img, resized_image, {sz, sz},
                        hparams.image_resize_algo,
                        hparams.image_resize_pad,
                        hparams.image_pad_color);
    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(resized_image, *img_f32, hparams.image_mean, hparams.image_std);
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// mtmd_image_preprocessor_dyn_size
//

bool mtmd_image_preprocessor_dyn_size::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    GGML_ASSERT(hparams.image_min_pixels > 0 && hparams.image_max_pixels > 0);
    clip_image_u8 resized_image;
    const clip_image_size original_size{img.nx, img.ny};
    // the original pixtral model doesn't have n_merge
    const int cur_merge = hparams.n_merge == 0 ? 1 : hparams.n_merge;
    const clip_image_size target_size = img_tool::calc_size_preserved_ratio(
        original_size,
        hparams.patch_size * cur_merge,
        hparams.image_min_pixels,
        hparams.image_max_pixels);
    img_tool::resize(img, resized_image, target_size,
                        hparams.image_resize_algo,
                        hparams.image_resize_pad,
                        hparams.image_pad_color);
    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(resized_image, *img_f32, hparams.image_mean, hparams.image_std);
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// mtmd_image_preprocessor_hy_v4_flash
//

clip_image_size mtmd_image_preprocessor_hy_v4_flash::get_target_size(const clip_hparams & hparams, const clip_image_size & original_size) {
    GGML_ASSERT(hparams.image_min_pixels > 0 && hparams.image_max_pixels > 0);
    const int cur_merge = hparams.n_merge == 0 ? 1 : hparams.n_merge;
    const int cell = hparams.patch_size * cur_merge;
    GGML_ASSERT(cell > 0 && original_size.width > 0 && original_size.height > 0);

    // Without explicit --image-*-tokens overrides, preserve exact GGUF pixel defaults.
    if (hparams.hy_min_n_token <= 0 && hparams.hy_max_n_token <= 0) {
        return img_tool::calc_size_preserved_ratio(
            original_size, cell, hparams.image_min_pixels, hparams.image_max_pixels);
    }

    const int64_t cell_area = static_cast<int64_t>(cell) * cell;
    const int64_t min_tok   = hparams.hy_min_n_token > 0 ? hparams.hy_min_n_token : 2;
    const int64_t max_cells = hparams.hy_max_n_token > 0 ? 0 : std::max<int64_t>(1, hparams.image_max_pixels / cell_area);
    const int64_t max_tok   = hparams.hy_max_n_token > 0 ? hparams.hy_max_n_token : (2 * max_cells);
    const int64_t min_cells = hparams.hy_min_n_token > 0 ? 1 : std::max<int64_t>(1, (hparams.image_min_pixels + cell_area - 1) / cell_area);

    auto chunk_tokens = [](int64_t w, int64_t h) -> int64_t {
        return (w + 1) * h;
    };
    auto fits = [&](int64_t w, int64_t h) -> bool {
        if (w < 1 || h < 1) {
            return false;
        }
        const int64_t t = chunk_tokens(w, h);
        if (t < min_tok || t > max_tok) {
            return false;
        }
        if (max_cells > 0 && w * h > max_cells) {
            return false;
        }
        return true;
    };

    const double aspect = static_cast<double>(original_size.width) / static_cast<double>(original_size.height);

    // Start from the natural aligned grid (applying GGUF pixel defaults for any unoverridden side).
    int64_t w = std::max<int64_t>(1, static_cast<int64_t>(std::round(static_cast<double>(original_size.width)  / cell)));
    int64_t h = std::max<int64_t>(1, static_cast<int64_t>(std::round(static_cast<double>(original_size.height) / cell)));
    if (hparams.hy_min_n_token <= 0 && w * h < min_cells) {
        const double beta = std::sqrt(static_cast<double>(min_cells * cell_area) / (static_cast<double>(original_size.width) * original_size.height));
        w = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(original_size.width  * beta / cell)));
        h = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(original_size.height * beta / cell)));
    }
    if (hparams.hy_max_n_token <= 0 && w * h > max_cells) {
        const double beta = std::sqrt((static_cast<double>(original_size.width) * original_size.height) / static_cast<double>(max_cells * cell_area));
        w = std::max<int64_t>(1, static_cast<int64_t>(std::floor(original_size.width  / beta / cell)));
        h = std::max<int64_t>(1, static_cast<int64_t>(std::floor(original_size.height / beta / cell)));
    }

    if (fits(w, h)) {
        return { static_cast<int>(w * cell), static_cast<int>(h * cell) };
    }

    // Solve (aspect * h + 1) * h = target_tok for continuous (w_f, h_f) preserving source geometry.
    auto solve_for_tokens = [&](int64_t target_tok, bool prefer_upper) -> std::pair<int64_t, int64_t> {
        double h_f = (-1.0 + std::sqrt(1.0 + 4.0 * aspect * static_cast<double>(target_tok))) / (2.0 * aspect);
        if (!prefer_upper && max_cells > 0) {
            h_f = std::min(h_f, std::sqrt(static_cast<double>(max_cells) / aspect));
        }
        double w_f = aspect * h_f;
        // Project onto the feasible quadrant (w >= 1, h >= 1) along the target boundary so thin
        // strips stay near the target token count without collapsing non-strip images to 1 column.
        if (h_f < 1.0) {
            h_f = 1.0;
            w_f = std::max(1.0, static_cast<double>(target_tok - 1));
            if (max_cells > 0) {
                w_f = std::min(w_f, static_cast<double>(max_cells));
            }
        } else if (w_f < 1.0) {
            w_f = 1.0;
            h_f = std::max(1.0, static_cast<double>(target_tok) / 2.0);
            if (max_cells > 0) {
                h_f = std::min(h_f, static_cast<double>(max_cells));
            }
        }

        const int64_t h_lo = std::max<int64_t>(1, static_cast<int64_t>(std::floor(h_f)));
        const int64_t h_hi = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(h_f)));
        const int64_t w_lo = std::max<int64_t>(1, static_cast<int64_t>(std::floor(w_f)));
        const int64_t w_hi = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(w_f)));

        int64_t best_w    = 0;
        int64_t best_h    = 0;
        double  best_cost = std::numeric_limits<double>::infinity();
        int64_t best_tok  = prefer_upper ? std::numeric_limits<int64_t>::max() : -1;

        for (int64_t ch : { h_lo, h_hi }) {
            for (int64_t cw : { w_lo, w_hi }) {
                if (!fits(cw, ch)) {
                    continue;
                }
                const double dw   = std::log(static_cast<double>(cw) / w_f);
                const double dh   = std::log(static_cast<double>(ch) / h_f);
                const double cost = dw * dw + dh * dh;
                const int64_t tok = chunk_tokens(cw, ch);
                const bool better_tok = prefer_upper ? (tok < best_tok) : (tok > best_tok);
                if (best_w == 0 || cost + 1e-12 < best_cost || (std::fabs(cost - best_cost) <= 1e-12 && better_tok)) {
                    best_w    = cw;
                    best_h    = ch;
                    best_cost = cost;
                    best_tok  = tok;
                }
            }
        }
        return { best_w, best_h };
    };

    const int64_t cur_tok = chunk_tokens(w, h);
    const bool scale_up   = cur_tok < min_tok;
    const int64_t target_tok = scale_up ? min_tok : max_tok;
    if (cur_tok > max_tok || (max_cells > 0 && w * h > max_cells)) {
        auto [sw, sh] = solve_for_tokens(max_tok, /* prefer_upper = */ false);
        if (sw > 0 && sh > 0) {
            return { static_cast<int>(sw * cell), static_cast<int>(sh * cell) };
        }
    } else if (scale_up) {
        auto [sw, sh] = solve_for_tokens(min_tok, /* prefer_upper = */ true);
        if (sw > 0 && sh > 0) {
            return { static_cast<int>(sw * cell), static_cast<int>(sh * cell) };
        }
    }

    // Fallback: search all feasible grids in [min_tok, max_tok] (and w * h <= max_cells) for the closest aspect ratio.
    int64_t best_w = 0;
    int64_t best_h = 0;
    double best_err = std::numeric_limits<double>::infinity();
    int64_t best_tok = -1;
    const int64_t h_limit = max_cells > 0 ? std::min(max_tok / 2, max_cells) : (max_tok / 2);
    for (int64_t ch = 1; ch <= h_limit; ++ch) {
        int64_t w_max = max_tok / ch - 1;
        if (max_cells > 0) {
            w_max = std::min(w_max, max_cells / ch);
        }
        const int64_t w_min = std::max<int64_t>(1, (min_tok + ch - 1) / ch - 1);
        if (w_min > w_max) {
            continue;
        }
        const double ideal = aspect * static_cast<double>(ch);
        for (double cand : { std::floor(ideal), std::ceil(ideal) }) {
            const int64_t cw = std::max(w_min, std::min(w_max, static_cast<int64_t>(cand)));
            const double err = std::fabs(std::log(static_cast<double>(cw) / static_cast<double>(ch)) - std::log(aspect));
            const int64_t tok = chunk_tokens(cw, ch);
            const bool closer_tok = best_w == 0 || std::llabs(tok - target_tok) < std::llabs(best_tok - target_tok);
            if (err + 1e-12 < best_err || (std::fabs(err - best_err) <= 1e-12 && closer_tok)) {
                best_err = err;
                best_tok = tok;
                best_w = cw;
                best_h = ch;
            }
        }
    }
    GGML_ASSERT(best_w >= 1 && best_h >= 1 && fits(best_w, best_h));
    return { static_cast<int>(best_w * cell), static_cast<int>(best_h * cell) };
}

bool mtmd_image_preprocessor_hy_v4_flash::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    clip_image_u8 resized_image;
    const clip_image_size original_size{img.nx, img.ny};
    const clip_image_size target_size = get_target_size(hparams, original_size);
    img_tool::resize(img, resized_image, target_size,
                        hparams.image_resize_algo,
                        hparams.image_resize_pad,
                        hparams.image_pad_color);
    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(resized_image, *img_f32, hparams.image_mean, hparams.image_std);
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// mtmd_image_preprocessor_glm5v
//

// The canvas is ceil-aligned to patch_size*n_merge and fitted to the token budget.
// Only rescaled to meet the budget and sits top-left, with black padding on the right and bottom
clip_image_size mtmd_image_preprocessor_glm5v::get_canvas_size(const clip_hparams & hparams, const clip_image_size & img_size) {
    GGML_ASSERT(hparams.image_min_pixels > 0 && hparams.image_max_pixels > 0);

    const int64_t factor  = hparams.patch_size * hparams.n_merge;
    const int64_t min_px  = hparams.image_min_pixels; // single-frame pixel counts
    const int64_t max_px  = hparams.image_max_pixels;
    const int64_t height  = img_size.height;
    const int64_t width   = img_size.width;

    auto align = [factor](int64_t v) { return (v + factor - 1) / factor * factor; };

    // aligned canvas within the budget
    int64_t canvas_h = align(height);
    int64_t canvas_w = align(width);

    if (canvas_h * canvas_w < min_px) {
        const double scale = std::sqrt((double) min_px / (double) (height * width));
        canvas_h = align(std::max<int64_t>(1, (int64_t) std::ceil(height * scale)));
        canvas_w = align(std::max<int64_t>(1, (int64_t) std::ceil(width  * scale)));
    }

    if (canvas_h * canvas_w > max_px) {
        // largest content height whose aligned canvas fits the budget
        int64_t lo = 1, hi = height;
        int64_t best_h = factor, best_w = factor;
        while (lo <= hi) {
            const int64_t ch = (lo + hi) / 2;
            const int64_t cw = std::max<int64_t>(1, width * ch / height);
            const int64_t ah = align(ch);
            const int64_t aw = align(cw);
            if (ah * aw <= max_px) {
                best_h = ah;
                best_w = aw;
                lo = ch + 1;
            } else {
                hi = ch - 1;
            }
        }
        canvas_h = best_h;
        canvas_w = best_w;
    }

    if (canvas_h * canvas_w < min_px || canvas_h * canvas_w > max_px) {
        // the steps above can miss the minimum: the height search never goes above the original height, so an upscale
        // that overshoots the maximum falls back below the minimum, and with close limits a downscale can skip past it
        const clip_image_size within = img_tool::calc_size_within_pixels(img_size, (int) factor, min_px, max_px);
        canvas_h = within.height;
        canvas_w = within.width;
    }
    return {(int) canvas_w, (int) canvas_h};
}

bool mtmd_image_preprocessor_glm5v::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const int64_t min_px  = hparams.image_min_pixels;
    const int64_t height  = img.ny;
    const int64_t width   = img.nx;

    const clip_image_size canvas_size = get_canvas_size(hparams, {img.nx, img.ny});
    const int64_t canvas_h = canvas_size.height;
    const int64_t canvas_w = canvas_size.width;

    // Scaled to fit the canvas, and never upscaled, unless below the min budget
    double scale = std::min((double) canvas_h / height, (double) canvas_w / width);
    if (height * width >= min_px) {
        scale = std::min(1.0, scale);
    }
    const int content_h = (int) std::max<int64_t>(1, std::min<int64_t>(canvas_h, (int64_t) std::floor(height * scale)));
    const int content_w = (int) std::max<int64_t>(1, std::min<int64_t>(canvas_w, (int64_t) std::floor(width  * scale)));

    clip_image_u8 content;
    img_tool::resize(img, content, clip_image_size{content_w, content_h}, hparams.image_resize_algo, false);

    clip_image_u8 canvas;
    canvas.nx = (int) canvas_w;
    canvas.ny = (int) canvas_h;
    canvas.buf.resize(3 * canvas.nx * canvas.ny);
    img_tool::fill(canvas, {0, 0, 0});
    img_tool::composite(canvas, content, 0, 0);

    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(canvas, *img_f32, hparams.image_mean, hparams.image_std);
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// mtmd_image_preprocessor_longest_edge
//

// cv2.INTER_CUBIC on float32 pixels, without antialiasing or clipping, followed by mean/std normalization
static void resize_bicubic_opencv_f32(
        const clip_image_u8 & img,
        clip_image_f32 & dst,
        const clip_image_size & size,
        const float mean[3],
        const float std[3]) {
    dst.nx = size.width;
    dst.ny = size.height;
    dst.buf.resize(3 * size_t(size.width) * size_t(size.height));

    if (img.nx == size.width && img.ny == size.height) {
        for (size_t i = 0; i < img.buf.size(); ++i) {
            const int c = int(i % 3);
            dst.buf[i] = (static_cast<float>(img.buf[i]) / 255.0f - mean[c]) / std[c];
        }
        return;
    }

    struct filter {
        int   idx[4];
        float w[4];
    };
    auto filters = [](int in, int out) {
        std::vector<filter> result(out);
        const double scale = double(in) / out;
        constexpr float a = -0.75f;
        for (int i = 0; i < out; ++i) {
            const float pos  = float((i + 0.5) * scale - 0.5);
            const int   base = int(std::floor(pos));
            const float x    = pos - base;
            const float y    = 1.0f - x;
            auto & f = result[i];
            for (int j = 0; j < 4; ++j) {
                f.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
            }
            f.w[0] = a * x * y * y;
            f.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
            f.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
            f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
        }
        return result;
    };

    const auto cols = filters(img.nx, size.width);
    const auto rows = filters(img.ny, size.height);
    size_t offset = 0;
    for (const auto & row : rows) {
        for (const auto & col : cols) {
            float rgb[3] = {};
            for (int j = 0; j < 4; ++j) {
                const size_t row_off = size_t(row.idx[j]) * size_t(img.nx);
                for (int i = 0; i < 4; ++i) {
                    const size_t pix_off = 3 * (row_off + size_t(col.idx[i]));
                    const float w = col.w[i] * row.w[j];
                    for (int c = 0; c < 3; ++c) {
                        rgb[c] += float(img.buf[pix_off + c]) * w;
                    }
                }
            }
            for (int c = 0; c < 3; ++c) {
                dst.buf[offset++] = (rgb[c] / 255.0f - mean[c]) / std[c];
            }
        }
    }
}

clip_image_size mtmd_image_preprocessor_longest_edge::get_target_size(
        const clip_hparams & hparams,
        const clip_image_size & original_size) {
    GGML_ASSERT(hparams.image_longest_edge > 0);
    if (original_size.width <= 0 || original_size.height <= 0) {
        return {0, 0};
    }
    // the original pixtral model doesn't have n_merge
    const int cur_merge = hparams.n_merge == 0 ? 1 : hparams.n_merge;
    const int align_size = hparams.patch_size * cur_merge;
    GGML_ASSERT(align_size > 0);

    clip_image_size target;
    if (hparams.image_floor_before_align || hparams.image_round_half_even) {
        clip_image_size size = original_size;
        const double ratio = double(std::max(size.width, size.height)) / hparams.image_longest_edge;
        if (ratio > 1.0) {
            auto resize_edge = [&](int edge) {
                if (hparams.image_round_half_even) {
                    return std::max(1, static_cast<int>(std::nearbyint(edge / ratio)));
                }
                return static_cast<int>(std::floor(edge / ratio));
            };
            size.width  = resize_edge(size.width);
            size.height = resize_edge(size.height);
            if (size.width <= 0 || size.height <= 0) {
                throw std::runtime_error("image dimensions must be positive after resizing");
            }
        }
        target = img_tool::calc_size_preserved_ratio(
                size,
                align_size,
                std::min(hparams.image_longest_edge, std::max(size.width, size.height)));
    } else {
        target = img_tool::calc_size_preserved_ratio(
                original_size,
                align_size,
                hparams.image_longest_edge);
    }

    const int64_t patch_area = int64_t(align_size) * align_size;
    const int64_t min_pixels = hparams.image_min_pixels > 0
        ? int64_t(hparams.image_min_pixels)
        : (hparams.custom_image_min_tokens > 0 ? int64_t(hparams.custom_image_min_tokens) * patch_area : 0);
    const int64_t max_pixels = hparams.image_max_pixels > 0
        ? int64_t(hparams.image_max_pixels)
        : (hparams.custom_image_max_tokens > 0 ? int64_t(hparams.custom_image_max_tokens) * patch_area : 0);

    const int64_t target_pixels = int64_t(target.width) * target.height;
    const bool exceeds_max = max_pixels > 0 && target_pixels > max_pixels;
    const bool below_min   = min_pixels > 0 && target_pixels < min_pixels;
    if (exceeds_max || below_min) {
        target = img_tool::calc_size_within_pixels(original_size, align_size, min_pixels, max_pixels);
    }

    return target;
}

bool mtmd_image_preprocessor_longest_edge::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const clip_image_size original_size{img.nx, img.ny};
    const clip_image_size target_size = get_target_size(hparams, original_size);
    clip_image_f32_ptr img_f32(clip_image_f32_init());
    if (hparams.image_resize_algo == RESIZE_ALGO_BICUBIC_OPENCV) {
        resize_bicubic_opencv_f32(img, *img_f32, target_size, hparams.image_mean, hparams.image_std);
    } else {
        clip_image_u8 resized_image;
        img_tool::resize(img, resized_image, target_size,
                            hparams.image_resize_algo,
                            hparams.image_resize_pad,
                            hparams.image_pad_color);
        img_u8_to_f32(resized_image, *img_f32, hparams.image_mean, hparams.image_std);
    }
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// mtmd_image_preprocessor_lfm2
//

mtmd_image_preprocessor_llava_uhd::slice_instructions mtmd_image_preprocessor_lfm2::get_slice_instructions(const clip_image_size & original_size) {
    mtmd_image_preprocessor_llava_uhd::slice_instructions inst;
    const int align_size = hparams.patch_size * hparams.n_merge;
    inst.overview_size = img_tool::calc_size_preserved_ratio(
                            original_size, align_size,
                            hparams.image_min_pixels, hparams.image_max_pixels);
    // tile if either dimension exceeds tile_size with tolerance
    const bool needs_tiling = original_size.width > tile_size * max_pixels_tolerance || original_size.height > tile_size * max_pixels_tolerance;

    if (!needs_tiling) {
        inst.refined_size = clip_image_size{0, 0};
        inst.grid_size    = clip_image_size{0, 0};
        return inst;
    }

    const clip_image_size grid = get_grid_layout(original_size.height, original_size.width);

    inst.grid_size    = grid;
    inst.refined_size = clip_image_size{tile_size * grid.width, tile_size * grid.height};

    LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
            __func__,
            original_size.width, original_size.height,
            inst.overview_size.width, inst.overview_size.height,
            inst.refined_size.width, inst.refined_size.height,
            grid.width, grid.height);

    for (int row = 0; row < grid.height; row++) {
        for (int col = 0; col < grid.width; col++) {
            mtmd_image_preprocessor_llava_uhd::slice_coordinates slice;
            slice.x    = col * tile_size;
            slice.y    = row * tile_size;
            slice.size = clip_image_size{tile_size, tile_size};
            inst.slices.push_back(slice);
            LOG_DBG("%s: slice %d: x=%d, y=%d, size=%d x %d\n",
                    __func__, (int)inst.slices.size() - 1,
                    slice.x, slice.y, slice.size.width, slice.size.height);
        }
    }

    return inst;
}

clip_image_size mtmd_image_preprocessor_lfm2::find_closest_aspect_ratio(
        float aspect_ratio,
        const std::vector<clip_image_size> & target_ratios,
        int width, int height) {
    float best_ratio_diff = std::numeric_limits<float>::max();
    clip_image_size best_ratio = {1, 1};
    const float area = static_cast<float>(width * height);

    for (const auto & ratio : target_ratios) {
        const float target_aspect_ratio = static_cast<float>(ratio.width) / ratio.height;
        const float ratio_diff = std::abs(aspect_ratio - target_aspect_ratio);
        if (ratio_diff < best_ratio_diff) {
            best_ratio_diff = ratio_diff;
            best_ratio = ratio;
        } else if (ratio_diff == best_ratio_diff) {
            const float target_area = static_cast<float>(tile_size * tile_size * ratio.width * ratio.height);
            if (area > 0.5f * target_area) {
                best_ratio = ratio;
            }
        }
    }
    return best_ratio;
}

std::vector<clip_image_size> mtmd_image_preprocessor_lfm2::get_target_ratios() {
    std::vector<clip_image_size> ratios;
    for (int n = min_tiles; n <= max_tiles; n++) {
        for (int w = 1; w <= n; w++) {
            for (int h = 1; h <= n; h++) {
                if (w * h >= min_tiles && w * h <= max_tiles) {
                    bool found = false;
                    for (const auto & r : ratios) {
                        if (r.width == w && r.height == h) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        ratios.push_back({w, h});
                    }
                }
            }
        }
    }
    std::sort(ratios.begin(), ratios.end(), [](const clip_image_size & a, const clip_image_size & b) {
        return a.width * a.height < b.width * b.height;
    });
    return ratios;
}

clip_image_size mtmd_image_preprocessor_lfm2::get_grid_layout(int height, int width) {
    const float aspect_ratio = static_cast<float>(width) / height;
    const auto ratios = get_target_ratios();
    return find_closest_aspect_ratio(aspect_ratio, ratios, width, height);
}

//
// mtmd_image_preprocessor_idefics3
//

bool mtmd_image_preprocessor_idefics3::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    // The refined size has two steps:
    // 1. Resize w/ aspect-ratio preserving such that the longer side is
    //      the preprocessor longest size
    // 2. Resize w/out preserving aspect ratio such that both sides are
    //      multiples of image_size (always rounding up)
    //
    // CITE: https://github.com/huggingface/transformers/blob/main/src/transformers/models/idefics3/image_processing_idefics3.py#L737
    const clip_image_size original_size{img.nx, img.ny};
    const clip_image_size refined_size = img_tool::calc_size_preserved_ratio(
        original_size, hparams.image_size, hparams.image_longest_edge);
    // LOG_INF("%s: original size: %d x %d, refined size: %d x %d\n",
    //         __func__, original_size.width, original_size.height,
    //         refined_size.width, refined_size.height);

    mtmd_image_preprocessor_llava_uhd::slice_instructions instructions;
    instructions.overview_size = clip_image_size{hparams.image_size, hparams.image_size};
    instructions.refined_size = refined_size;
    instructions.grid_size = clip_image_size{
        static_cast<int>(std::ceil(static_cast<float>(refined_size.width) / hparams.image_size)),
        static_cast<int>(std::ceil(static_cast<float>(refined_size.height) / hparams.image_size)),
    };
    for (int y = 0; y < refined_size.height; y += hparams.image_size) {
        for (int x = 0; x < refined_size.width; x += hparams.image_size) {
            // LOG_INF("%s: adding slice at x=%d, y=%d\n", __func__, x, y);
            instructions.slices.push_back(mtmd_image_preprocessor_llava_uhd::slice_coordinates{
                /* x    */x,
                /* y    */y,
                /* size */clip_image_size{
                    std::min(hparams.image_size, refined_size.width - x),
                    std::min(hparams.image_size, refined_size.height - y)
                }
            });
        }
    }
    auto imgs = slice_image(img, instructions);

    // cast and normalize to f32
    for (size_t i = 0; i < imgs.size(); ++i) {
        // clip_image_save_to_bmp(*imgs[i], "slice_" + std::to_string(i) + ".bmp");
        clip_image_f32_ptr res(clip_image_f32_init());
        img_u8_to_f32(*imgs[i], *res, hparams.image_mean, hparams.image_std);
        output.entries.push_back(std::move(res));
    }

    output.grid_x = instructions.grid_size.width;
    output.grid_y = instructions.grid_size.height;
    return true;
}

//
// mtmd_image_preprocessor_internvl
//

bool mtmd_image_preprocessor_internvl::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    GGML_ASSERT(!hparams.image_res_candidates.empty());
    const clip_image_size original_size{img.nx, img.ny};
    auto const inst = get_slice_instructions(original_size);
    std::vector<clip_image_u8_ptr> imgs = slice_image(img, inst, false);

    for (size_t i = 0; i < imgs.size(); ++i) {
        clip_image_f32_ptr res(clip_image_f32_init());
        img_u8_to_f32(*imgs[i], *res, hparams.image_mean, hparams.image_std);
        output.entries.push_back(std::move(res));
    }
    return true;
}

//
// DeepSeek-V4-Flash-Vision (deepseek4v)
//
// port of load_image / safe_resize / solve_resize_ratio / grid_tokens from inference/image_processor.py
// the resize solver picks the largest target size (multiple of patch_size) whose LLM token block fits max_n_token
//

// upstream img_tool::resize with PAD_NEAREST: aspect-preserving resize and centered padding, with sizes and offsets
// rounded to the nearest integer for Pillow byte-parity; img_tool::resize in this tree only pads with ceil rounding
static void dsv4_resize_pad_nearest(
        const clip_image_u8 & src,
        clip_image_u8 & dst,
        const clip_image_size & target_resolution,
        resize_algo algo,
        std::array<uint8_t, 3> pad_color) {
    if (target_resolution.width == src.nx && target_resolution.height == src.ny) {
        // no resize needed, simple copy
        dst = src;
        return;
    }

    clip_image_u8 resized_image;
    float scale_w = static_cast<float>(target_resolution.width) / src.nx;
    float scale_h = static_cast<float>(target_resolution.height) / src.ny;
    float scale = std::min(scale_w, scale_h);

    // a strip that scales below half a pixel across keeps one pixel, the resize needs a size of at least 1
    int new_width  = std::max(1, std::min(static_cast<int>(std::round(src.nx * scale)), target_resolution.width));
    int new_height = std::max(1, std::min(static_cast<int>(std::round(src.ny * scale)), target_resolution.height));

    img_tool::resize(src, resized_image, {new_width, new_height}, algo, false);

    // fill dst with pad_color
    dst.nx = target_resolution.width;
    dst.ny = target_resolution.height;
    dst.buf.resize(3 * (size_t) dst.nx * dst.ny);
    img_tool::fill(dst, pad_color);

    int offset_x = static_cast<int>(std::round((target_resolution.width  - new_width)  / 2.0f));
    int offset_y = static_cast<int>(std::round((target_resolution.height - new_height) / 2.0f));
    img_tool::composite(dst, resized_image, offset_x, offset_y);
}

// ref: grid_tokens()
mtmd_image_preprocessor_deepseek4v::grid_info mtmd_image_preprocessor_deepseek4v::grid_tokens(int best_height, int best_width, int patch_size, int r) {
    grid_info g;
    g.n_llm_h = ((best_height / patch_size) + r - 1) / r;
    g.n_llm_w = ((best_width  / patch_size) + r - 1) / r;
    g.n_tokens = dsv4_get_block_layout(g.n_llm_w, g.n_llm_h, 0).n_out;
    return g;
}

// ref: solve_resize_ratio()
void mtmd_image_preprocessor_deepseek4v::solve_resize_ratio(int height, int width, int p, int r, int max_n_token,
                                                            int & best_height, int & best_width) {
    const double ratio   = (double) height / width;
    const double max_w_f = std::sqrt((max_n_token - 2) / ratio + 0.25) - 0.5;
    const double max_h_f = max_w_f * ratio;
    if (max_w_f < 1.0) {
        const int max_w = 1;
        int max_h = (max_n_token - 2) / (max_w + 1);
        if (max_h % 2 == 1) {
            max_h -= 1;
        }
        best_width  = max_w * p * r;
        best_height = max_h * p * r;
    } else if (max_h_f < 2.0) {
        const int max_h = 2;
        // at least one column: a 1x2 grid (6 tokens) fits the smallest budget the loader allows, while with a floor
        // of 2 columns (10 tokens) safe_resize lowers a budget below 10 until the solver returns a grid of no rows
        const int max_w = std::max(((max_n_token - 2) / max_h) - 1, 1);
        best_width  = max_w * p * r;
        best_height = max_h * p * r;
    } else {
        const int max_w_i = (int) std::floor(max_w_f);
        int max_h_i = (int) std::floor(max_h_f);
        if (max_h_i % 2 == 1) {
            max_h_i -= 1;
        }
        const double beta = std::min(
            (double) max_w_i * p * r / width,
            (double) max_h_i * p * r / height);
        best_width  = (int) std::floor(width  * beta / p) * p;
        best_height = (int) std::floor(height * beta / p) * p;
    }
}

// ref: safe_resize()
void mtmd_image_preprocessor_deepseek4v::safe_resize(int height, int width, int & best_height, int & best_width,
                                                     int p, int r, int max_n_token) {
    max_n_token -= dsv4_max_lead_pad; // reserve room for the position-dependent lead pads
    grid_info g = grid_tokens(best_height, best_width, p, r);
    int budget = max_n_token;
    while (g.n_tokens > max_n_token) {
        solve_resize_ratio(height, width, p, r, budget, best_height, best_width);
        g = grid_tokens(best_height, best_width, p, r);
        budget -= 1;
    }
}

// ref: load_image()
clip_image_size mtmd_image_preprocessor_deepseek4v::get_target_size(const clip_hparams & hparams, const clip_image_size & orig) {
    const int p           = hparams.patch_size;
    const int r           = hparams.n_merge;
    const int max_n_token = hparams.dsv4_max_n_token;
    const int max_wh      = hparams.dsv4_max_wh_ratio;

    int width  = orig.width;
    int height = orig.height;
    if (max_wh > 0 && width > height * max_wh) {
        width = height * max_wh;
    }
    if (hparams.image_min_pixels > 0 && width * height > 0
            && width * height < hparams.image_min_pixels) {
        const double up = std::sqrt((double) hparams.image_min_pixels / ((double) width * height));
        width  = (int) (width  * up);
        height = (int) (height * up);
    }
    int best_width  = CLIP_ALIGN(width,  p);
    int best_height = CLIP_ALIGN(height, p);
    safe_resize(height, width, best_height, best_width, p, r, max_n_token);
    if (hparams.dsv4_min_n_token > 0 && grid_tokens(best_height, best_width, p, r).n_tokens < hparams.dsv4_min_n_token) {
        // an explicit minimum bounds the final block too, which the solver can cut below it to meet the maximum
        int n_llm_w = 0;
        int n_llm_h = 0;
        GGML_ASSERT(dsv_find_grid(PROJECTOR_TYPE_DEEPSEEK4V, (double) width / height, hparams.dsv4_min_n_token,
                                  max_n_token, n_llm_w, n_llm_h));
        best_width  = n_llm_w * p * r;
        best_height = n_llm_h * p * r;
    }
    return {best_width, best_height};
}

bool mtmd_image_preprocessor_deepseek4v::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const int max_wh = hparams.dsv4_max_wh_ratio;

    const clip_image_size orig = {img.nx, img.ny};
    const clip_image_size best = get_target_size(hparams, orig);
    const int best_width  = best.width;
    const int best_height = best.height;

    clip_image_u8 resized;
    if (max_wh > 0 && orig.width >= max_wh * orig.height) {
        // extreme aspect ratio: plain stretch resize, no padding
        img_tool::resize(img, resized, {best_width, best_height}, hparams.image_resize_algo, false);
    } else {
        // aspect-preserving resize + centered padding (PIL ImageOps.pad)
        dsv4_resize_pad_nearest(img, resized, {best_width, best_height}, hparams.image_resize_algo,
                                hparams.image_pad_color);
    }

    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(resized, *img_f32, hparams.image_mean, hparams.image_std);
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// DeepSeek-V4.1-Flash (deepseek41v)
//
// port of plan_image_grid / load_image from inference/image_processor.py (V4.1)
// differs from deepseek4v: block = h * (w + 1) + 2 tokens, no even-row rounding, a single solve, no stretch path
//

void mtmd_image_preprocessor_deepseek41v::plan_grid(int width, int height, int p, int r, int max_n_token, int min_n_token,
                                                    int min_pixels, int & best_width, int & best_height) {
    auto n_tokens = [&](int bh, int bw) {
        const int n_llm_h = ((bh / p) + r - 1) / r;
        const int n_llm_w = ((bw / p) + r - 1) / r;
        return n_llm_h * (n_llm_w + 1) + 2;
    };
    const double aspect = (double) width / height;
    if (min_pixels > 0 && (int64_t) width * height > 0 && (int64_t) width * height < min_pixels) {
        // python: ratio = (min_pixels / (w * h)) ** 0.5; int(w * ratio)
        const double ratio = std::sqrt((double) min_pixels / ((double) width * (double) height));
        width  = (int) (width  * ratio);
        height = (int) (height * ratio);
    }
    best_width  = CLIP_ALIGN(width,  p);
    best_height = CLIP_ALIGN(height, p);
    if (n_tokens(best_height, best_width) > max_n_token) {
        // solve_resize_ratio: largest aspect-preserving size whose token block fits
        const double ratio   = (double) height / width;
        const double max_w_f = std::sqrt((max_n_token - 2) / ratio + 0.25) - 0.5;
        const double max_h_f = max_w_f * ratio;
        const int cell = p * r;
        if (max_w_f < 1.0) {
            best_height = (max_n_token - 2) / 2 * cell;
            best_width  = cell;
        } else if (max_h_f < 1.0) {
            best_height = cell;
            best_width  = (max_n_token - 3) * cell;
        } else {
            const double beta = std::min(std::floor(max_w_f) * cell / width, std::floor(max_h_f) * cell / height);
            best_height = (int) std::floor(height * beta / p) * p;
            best_width  = (int) std::floor(width  * beta / p) * p;
        }
        GGML_ASSERT(n_tokens(best_height, best_width) <= max_n_token);
    }
    if (min_n_token > 0 && n_tokens(best_height, best_width) < min_n_token) {
        // an explicit minimum bounds the final block too, which the solver can cut below it to meet the maximum
        int n_llm_w = 0;
        int n_llm_h = 0;
        GGML_ASSERT(dsv_find_grid(PROJECTOR_TYPE_DEEPSEEK41V, aspect, min_n_token, max_n_token, n_llm_w, n_llm_h));
        best_width  = n_llm_w * p * r;
        best_height = n_llm_h * p * r;
    }
}

bool mtmd_image_preprocessor_deepseek41v::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const int p = hparams.patch_size;
    const clip_image_size orig = {img.nx, img.ny};
    int best_width = 0, best_height = 0;
    plan_grid(orig.width, orig.height, p, hparams.n_merge, hparams.dsv4_max_n_token, hparams.dsv4_min_n_token,
              hparams.image_min_pixels, best_width, best_height);

    // PIL ImageOps.pad(color=127): ImageOps.contain then a centered paste; python round is half to even
    auto round_half_even = [](double x) { return (int) std::nearbyint(x); };
    int new_w = best_width;
    int new_h = best_height;
    const double im_ratio   = (double) orig.width / orig.height;
    const double dest_ratio = (double) best_width / best_height;
    if (im_ratio != dest_ratio) {
        // a strip that scales below half a pixel across keeps one pixel, the resize needs a size of at least 1
        if (im_ratio > dest_ratio) {
            new_h = std::max(1, round_half_even((double) orig.height / orig.width * best_width));
        } else {
            new_w = std::max(1, round_half_even((double) orig.width / orig.height * best_height));
        }
    }
    clip_image_u8 resized;
    img_tool::resize(img, resized, {new_w, new_h}, hparams.image_resize_algo, false);

    clip_image_u8 padded;
    if (new_w == best_width && new_h == best_height) {
        padded = std::move(resized);
    } else {
        padded.nx = best_width;
        padded.ny = best_height;
        padded.buf.resize(3 * (size_t) padded.nx * padded.ny);
        img_tool::fill(padded, hparams.image_pad_color);
        const int off_x = round_half_even((best_width  - new_w) * 0.5);
        const int off_y = round_half_even((best_height - new_h) * 0.5);
        img_tool::composite(padded, resized, off_x, off_y);
    }

    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(padded, *img_f32, hparams.image_mean, hparams.image_std);

    // load_image rounds the normalized input to bf16 (round to nearest even)
    for (float & v : img_f32->buf) {
        v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
    }
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// mtmd_image_preprocessor_deepseekocr
//

bool mtmd_image_preprocessor_deepseekocr::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const std::vector native_resolutions = {
        /*512 tiny , 640 small, */ 1024 /* base */, 1280 /* large */
    };
    // original image size
    const clip_image_size original_size{img.nx, img.ny};
    const int orig_w = original_size.width;
    const int orig_h = original_size.height;
    const int orig_area = orig_h * orig_w;

    size_t mode_i = 0;
    int min_diff = orig_area;

    for (size_t i = 0; i < native_resolutions.size(); i++) {
        int r = native_resolutions[i];
        if (std::abs(orig_area - r * r) < min_diff) {
            mode_i = i;
            min_diff = std::abs(orig_area - r * r);
        }
    }

    /* Native Resolution (Base/Large) */
    const int image_size = native_resolutions[mode_i];

    // scaled and padded image
    clip_image_u8_ptr scaled_img(clip_image_u8_init());
    img_tool::resize(img, *scaled_img, clip_image_size{image_size, image_size}, hparams.image_resize_algo);

    clip_image_f32_ptr res(clip_image_f32_init());
    img_u8_to_f32(*scaled_img, *res, hparams.image_mean, hparams.image_std);
    output.entries.push_back(std::move(res));

    output.grid_x = 1;
    output.grid_y = 1;
    return true;
}

//
// mtmd_image_preprocessor_step3vl
//

void mtmd_image_preprocessor_step3vl::img_u8_resize_bilinear_to_f32(
        const clip_image_u8 & src,
        clip_image_f32 & dst,
        int target_width,
        int target_height,
        const float mean[3],
        const float std[3]) {
    if (src.nx == target_width && src.ny == target_height) {
        img_u8_to_f32(src, dst, mean, std);
        return;
    }

    dst.nx = target_width;
    dst.ny = target_height;
    dst.buf.resize(3 * target_width * target_height);

    const float scale_x = static_cast<float>(src.nx) / target_width;
    const float scale_y = static_cast<float>(src.ny) / target_height;

    for (int y = 0; y < target_height; ++y) {
        const float src_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int y0_floor = static_cast<int>(std::floor(src_y));
        const int y0 = std::max(0, std::min(y0_floor, src.ny - 1));
        const int y1 = std::max(0, std::min(y0_floor + 1, src.ny - 1));
        const float ly = src_y - y0_floor;

        for (int x = 0; x < target_width; ++x) {
            const float src_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int x0_floor = static_cast<int>(std::floor(src_x));
            const int x0 = std::max(0, std::min(x0_floor, src.nx - 1));
            const int x1 = std::max(0, std::min(x0_floor + 1, src.nx - 1));
            const float lx = src_x - x0_floor;

            const size_t idx00 = 3 * (y0 * src.nx + x0);
            const size_t idx01 = 3 * (y0 * src.nx + x1);
            const size_t idx10 = 3 * (y1 * src.nx + x0);
            const size_t idx11 = 3 * (y1 * src.nx + x1);
            const size_t idx_dst = 3 * (y * target_width + x);

            for (int c = 0; c < 3; ++c) {
                const float v00 = (static_cast<float>(src.buf[idx00 + c]) / 255.0f - mean[c]) / std[c];
                const float v01 = (static_cast<float>(src.buf[idx01 + c]) / 255.0f - mean[c]) / std[c];
                const float v10 = (static_cast<float>(src.buf[idx10 + c]) / 255.0f - mean[c]) / std[c];
                const float v11 = (static_cast<float>(src.buf[idx11 + c]) / 255.0f - mean[c]) / std[c];

                const float top = v00 + (v01 - v00) * lx;
                const float bot = v10 + (v11 - v10) * lx;
                dst.buf[idx_dst + c] = top + (bot - top) * ly;
            }
        }
    }
}

int mtmd_image_preprocessor_step3vl::get_image_longest_edge(const clip_hparams & params) {
    return params.image_longest_edge > 0 ? params.image_longest_edge : default_image_longest_edge;
}

int mtmd_image_preprocessor_step3vl::determine_window_size(const clip_hparams & params, int longer, int shorter) {
    const int image_size = params.image_size;
    const int crop_size  = default_image_crop_size;
    const float aspect_ratio = static_cast<float>(longer) / shorter;

    if (longer <= image_size) {
        return aspect_ratio > small_aspect_ratio_limit ? shorter : 0;
    }

    return aspect_ratio > wide_aspect_ratio_limit ? std::min(shorter, crop_size) : crop_size;
}

int mtmd_image_preprocessor_step3vl::calc_crop_extent(int length, int window_size) {
    const float ratio = static_cast<float>(length) / window_size;
    if (ratio < 1.0f) {
        return length;
    }

    const float decimal = ratio - std::floor(ratio);
    const int rounded = decimal > crop_rounding_threshold
        ? static_cast<int>(std::floor(ratio)) + 1
        : static_cast<int>(std::floor(ratio));
    return window_size * rounded;
}

std::vector<int> mtmd_image_preprocessor_step3vl::calc_grid(int length, int window_size) {
    const int n = length <= window_size
        ? 1
        : static_cast<int>(std::ceil(static_cast<float>(length - window_size) / window_size + 1.0f));
    std::vector<int> starts(n);

    for (int i = 0; i < n; ++i) {
        starts[i] = window_size * i;
    }

    if (n > 1 && starts.back() + window_size > length) {
        starts.back() = length - window_size;
    }

    return starts;
}

clip_image_u8 mtmd_image_preprocessor_step3vl::prepare_image(const clip_image_u8 & img, const clip_hparams & params) {
    clip_image_u8 resized = img;
    const float aspect_ratio = img.ny > 0 ? static_cast<float>(img.nx) / img.ny : 1.0f;
    if (std::min(img.nx, img.ny) < 32 &&
        (aspect_ratio > wide_aspect_ratio_limit ||
         aspect_ratio < 1.0f / wide_aspect_ratio_limit)) {
        const int square_size = std::max(img.nx, img.ny);
        clip_image_u8 padded;
        padded.nx = square_size;
        padded.ny = square_size;
        padded.buf.resize(3 * square_size * square_size);
        img_tool::fill(padded, {0, 0, 0});
        img_tool::composite(padded, img, 0, 0);
        resized = std::move(padded);
    }

    const int max_image_size = get_image_longest_edge(params);
    if (std::max(resized.nx, resized.ny) > max_image_size) {
        const float scale = static_cast<float>(max_image_size) / std::max(resized.nx, resized.ny);
        const clip_image_size new_size = {
            std::max(1, static_cast<int>(std::floor(resized.nx * scale))),
            std::max(1, static_cast<int>(std::floor(resized.ny * scale))),
        };
        clip_image_u8 scaled;
        img_tool::resize(resized, scaled, new_size, RESIZE_ALGO_BILINEAR, false);
        resized = std::move(scaled);
    }

    return resized;
}

clip_image_u8 mtmd_image_preprocessor_step3vl::crop_with_black_padding(const clip_image_u8 & image, int x, int y, int w, int h) {
    clip_image_u8 dst;
    dst.nx = w;
    dst.ny = h;
    dst.buf.resize(3 * w * h, 0);

    const int src_x0 = std::max(0, x);
    const int src_y0 = std::max(0, y);
    const int src_x1 = std::min(image.nx, x + w);
    const int src_y1 = std::min(image.ny, y + h);

    if (src_x0 >= src_x1 || src_y0 >= src_y1) {
        return dst;
    }

    const int dst_x0 = src_x0 - x;
    const int dst_y0 = src_y0 - y;

    for (int yy = 0; yy < src_y1 - src_y0; ++yy) {
        for (int xx = 0; xx < src_x1 - src_x0; ++xx) {
            const int src_idx = 3 * ((src_y0 + yy) * image.nx + (src_x0 + xx));
            const int dst_idx = 3 * ((dst_y0 + yy) * w + (dst_x0 + xx));
            dst.buf[dst_idx + 0] = image.buf[src_idx + 0];
            dst.buf[dst_idx + 1] = image.buf[src_idx + 1];
            dst.buf[dst_idx + 2] = image.buf[src_idx + 2];
        }
    }

    return dst;
}

mtmd_image_preprocessor_step3vl::slice_instructions mtmd_image_preprocessor_step3vl::build_slice_instructions(
        const clip_hparams & params,
        const clip_image_size & prepared_size) {
    slice_instructions instructions;
    instructions.overview_size = prepared_size;

    const int window_size = determine_window_size(
        params,
        std::max(prepared_size.width, prepared_size.height),
        std::min(prepared_size.width, prepared_size.height));
    if (window_size <= 0) {
        instructions.refined_size = clip_image_size{0, 0};
        instructions.grid_size    = clip_image_size{0, 0};
        return instructions;
    }

    const int crop_width  = calc_crop_extent(prepared_size.width,  window_size);
    const int crop_height = calc_crop_extent(prepared_size.height, window_size);
    instructions.refined_size = clip_image_size{crop_width, crop_height};

    const auto xs = calc_grid(crop_width,  window_size);
    const auto ys = calc_grid(crop_height, window_size);
    instructions.grid_size = clip_image_size{
        static_cast<int>(xs.size()),
        static_cast<int>(ys.size()),
    };

    for (int y : ys) {
        for (int x : xs) {
            instructions.slices.push_back(slice_coordinates{
                /* x    */ x,
                /* y    */ y,
                /* size */ clip_image_size{window_size, window_size},
            });
        }
    }

    return instructions;
}

bool mtmd_image_preprocessor_step3vl::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    clip_image_u8 prepared = prepare_image(img, hparams);
    const auto instructions = build_slice_instructions(hparams, {prepared.nx, prepared.ny});

    clip_image_f32_ptr overview_f32(clip_image_f32_init());
    img_u8_resize_bilinear_to_f32(
        prepared,
        *overview_f32,
        hparams.image_size,
        hparams.image_size,
        hparams.image_mean,
        hparams.image_std);
    output.entries.push_back(std::move(overview_f32));

    if (instructions.slices.empty()) {
        output.grid_x = 0;
        output.grid_y = 0;
        return true;
    }

    clip_image_u8 img_for_crop = prepared;
    if (instructions.refined_size.width != prepared.nx || instructions.refined_size.height != prepared.ny) {
        clip_image_u8 refined;
        img_tool::resize(prepared, refined, instructions.refined_size, RESIZE_ALGO_BILINEAR, false);
        img_for_crop = std::move(refined);
    }

    const int crop_size = default_image_crop_size;
    for (const auto & slice : instructions.slices) {
        // If the requested patch extends past the source image, pad the out-of-bounds area with black.
        clip_image_u8 patch = crop_with_black_padding(img_for_crop, slice.x, slice.y, slice.size.width, slice.size.height);

        clip_image_f32_ptr patch_f32(clip_image_f32_init());
        img_u8_resize_bilinear_to_f32(
            patch,
            *patch_f32,
            crop_size,
            crop_size,
            hparams.image_mean,
            hparams.image_std);
        output.entries.push_back(std::move(patch_f32));
    }

    output.grid_x = instructions.grid_size.width;
    output.grid_y = instructions.grid_size.height;

    return true;
}

//
// mtmd_image_preprocessor_youtuvl
//

bool mtmd_image_preprocessor_youtuvl::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const int patch_size = hparams.patch_size;   // typically 16
    const int merge_size = hparams.n_merge;      // typically 2
    const int align_size = patch_size * merge_size;  // 32

    const int max_num_patches = hparams.image_max_pixels > 0 ?
        hparams.image_max_pixels / (patch_size * patch_size) : 256;

    // Linear search for optimal scale to fit within max_num_patches
    float scale = 1.0f;
    int target_height = img.ny;
    int target_width  = img.nx;

    auto get_scaled_image_size = [align_size](float scale, int size) -> int {
        float scaled_size = size * scale;
        // Round up to nearest multiple of align_size
        int aligned = static_cast<int>(std::ceil(scaled_size / align_size)) * align_size;
        // Ensure at least one patch
        return std::max(align_size, aligned);
    };

    // Linear search with 0.02 step size
    while (scale > 0.0f) {
        target_height = get_scaled_image_size(scale, img.ny);
        target_width  = get_scaled_image_size(scale, img.nx);

        int num_patches_h = target_height / patch_size;
        int num_patches_w = target_width / patch_size;
        int num_patches = num_patches_h * num_patches_w;

        if (num_patches > max_num_patches) {
            scale -= 0.02f;
        } else {
            break;
        }
    }

    clip_image_size new_size = {target_width, target_height};

    // Resize the image
    clip_image_u8 resized;
    img_tool::resize(img, resized, new_size, hparams.image_resize_algo, hparams.image_resize_pad);

    // Normalize to float32
    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(resized, *img_f32, hparams.image_mean, hparams.image_std);
    // Add to results
    output.entries.push_back(std::move(img_f32));
    return true;
}

//
// mtmd_image_preprocessor_inkling2v
//

clip_image_size mtmd_image_preprocessor_inkling2v::get_target_size(const clip_hparams & hparams, const clip_image_size & input) {
    const int align = hparams.patch_size * hparams.n_merge;
    clip_image_size size = input;
    const bool too_large = hparams.image_max_pixels > 0 &&
        int64_t(CLIP_ALIGN(size.width, align)) * CLIP_ALIGN(size.height, align) > hparams.image_max_pixels;
    if (too_large) {
        // the reference does not resize; this only bounds the number of image tokens
        size = img_tool::calc_size_preserved_ratio(size, align, 0, hparams.image_max_pixels);
    }
    // the padded grid must meet both limits: an image below --image-min-tokens is upscaled, and a strip whose short
    // edge the resize above raises to one cell can still be above the maximum
    const int64_t grid_pixels = int64_t(CLIP_ALIGN(size.width, align)) * CLIP_ALIGN(size.height, align);
    if ((hparams.image_min_pixels > 0 && grid_pixels < hparams.image_min_pixels) ||
            (hparams.image_max_pixels > 0 && grid_pixels > hparams.image_max_pixels)) {
        size = img_tool::calc_size_within_pixels(input, align, hparams.image_min_pixels, hparams.image_max_pixels);
    }
    return size;
}

bool mtmd_image_preprocessor_inkling2v::preprocess(const clip_image_u8 & input, clip_image_f32_batch & output) {
    const int align = hparams.patch_size * hparams.n_merge;
    const clip_image_size size = get_target_size(hparams, {input.nx, input.ny});
    const bool resize = size.width != input.nx || size.height != input.ny;
    clip_image_u8 resized;
    if (resize) {
        img_tool::resize(input, resized, size, hparams.image_resize_algo, false);
    }
    const clip_image_u8 & img = resize ? resized : input;
    const int width  = CLIP_ALIGN(size.width,  align);
    const int height = CLIP_ALIGN(size.height, align);
    clip_image_f32_ptr padded(clip_image_f32_init());
    padded->nx = width;
    padded->ny = height;
    padded->buf.assign(size_t(width) * height * 3, -1.0f);
    for (int y = 0; y < size.height; ++y) {
        std::copy_n(img.buf.begin() + size_t(y) * size.width * 3, size_t(size.width) * 3, padded->buf.begin() + size_t(y) * width * 3);
    }
    // Match the reference's fused rescale and normalization, including negative padding.
    float mean[3], std[3];
    for (int c = 0; c < 3; ++c) {
        mean[c] = hparams.image_mean[c] * 255.0f;
        std[c] = hparams.image_std[c] * 255.0f;
    }
    for (size_t i = 0; i < padded->buf.size(); ++i) {
        const int c = i % 3;
        padded->buf[i] = (padded->buf[i] - mean[c]) / std[c];
    }
    output.entries.push_back(std::move(padded));
    return true;
}

//
// mtmd_image_preprocessor_muse_glimmer
//

// Replicates transformers' get_aspect_ratio_preserving_size for Muse Glimmer.
static clip_image_size muse_glimmer_grid_size(int img_w, int img_h, int patch_hw, int max_tokens) {
    double i_nph = static_cast<double>(img_h) / patch_hw;
    double i_npw = static_cast<double>(img_w) / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = { static_cast<int>(std::floor(i_nph)), static_cast<int>(std::ceil(i_nph)) };
    const int ws[2] = { static_cast<int>(std::floor(i_npw)), static_cast<int>(std::ceil(i_npw)) };
    const double target_ar = static_cast<double>(img_h) / static_cast<double>(img_w);
    int    best_nph = -1;
    int    best_npw = -1;
    double best_d   = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) {
                continue;
            }
            const double d = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int n_tokens      = nph * npw;
            const int best_n_tokens = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d   = d;
            }
        }
    }
    if (best_nph < 0) { // no floor/ceil candidate fit under the cap: round and clamp
        best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
        best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
    }
    return clip_image_size{ best_npw * patch_hw, best_nph * patch_hw };
}

clip_image_size mtmd_image_preprocessor_muse_glimmer::get_target_size(const clip_hparams & hparams, const clip_image_size & original_size) {
    const int patch_hw   = hparams.patch_size * hparams.n_merge;
    const int64_t patch_area = static_cast<int64_t>(patch_hw) * patch_hw;
    GGML_ASSERT(patch_area > 0 && hparams.image_max_pixels > 0);
    const int max_tokens = static_cast<int>(hparams.image_max_pixels / patch_area);

    clip_image_size target_size = muse_glimmer_grid_size(
        original_size.width, original_size.height, patch_hw, max_tokens);
    const int64_t grid_pixels = static_cast<int64_t>(target_size.width) * target_size.height;
    if ((hparams.image_min_pixels > 0 && grid_pixels < hparams.image_min_pixels) ||
            (hparams.image_max_pixels > 0 && grid_pixels > hparams.image_max_pixels)) {
        target_size = img_tool::calc_size_within_pixels(original_size, patch_hw, hparams.image_min_pixels, hparams.image_max_pixels);
    }
    return target_size;
}

bool mtmd_image_preprocessor_muse_glimmer::preprocess(const clip_image_u8 & img, clip_image_f32_batch & output) {
    const clip_image_size target_size = get_target_size(hparams, {img.nx, img.ny});

    // PIL resizes directly to (target_w, target_h) -- a stretch, no padding.
    clip_image_u8 resized_image;
    img_tool::resize(img, resized_image, target_size, hparams.image_resize_algo, false);

    clip_image_f32_ptr img_f32(clip_image_f32_init());
    img_u8_to_f32(resized_image, *img_f32, hparams.image_mean, hparams.image_std);
    output.entries.push_back(std::move(img_f32));
    return true;
}
