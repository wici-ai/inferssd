// Verify MXFP4 x Q8_0 dot kernels (1x and vec_dot_rows) against an independent
// FP64 reference across edge lengths, row/column counts, strides, and E8M0/FP16 regimes.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

static constexpr int k_qk_mxfp4 = 32;
static constexpr size_t k_mxfp4_block_bytes = 17; // uint8_t e + uint8_t qs[16]
static constexpr size_t k_q8_0_block_bytes  = 34; // ggml_fp16_t d + int8_t qs[32]

static constexpr int8_t k_mxfp4_values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

static double e8m0_half_to_f64(uint8_t e) {
    uint32_t bits = e < 2 ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return double(f);
}

static double ref_dot_fp64(int n, const uint8_t * vx, const uint8_t * vy, double * l1_out) {
    const int nb = n / k_qk_mxfp4;
    double sum = 0.0;
    double l1 = 0.0;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t * bx = vx + size_t(ib) * k_mxfp4_block_bytes;
        const uint8_t * by = vy + size_t(ib) * k_q8_0_block_bytes;
        const double ex = e8m0_half_to_f64(bx[0]);
        ggml_fp16_t h = 0;
        std::memcpy(&h, by, sizeof(h));
        const double dy = double(ggml_fp16_to_fp32(h));
        const int8_t * qs8 = reinterpret_cast<const int8_t *>(by + 2);
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q4 = bx[1 + j];
            sumi += int(qs8[j])      * int(k_mxfp4_values[q4 & 0x0f]);
            sumi += int(qs8[j + 16]) * int(k_mxfp4_values[q4 >> 4]);
        }
        const double term = (ex * dy) * double(sumi);
        sum += term;
        l1 += std::abs(term);
    }
    if (l1_out) {
        *l1_out = l1;
    }
    return sum;
}

static void fill_mxfp4_random(uint8_t * dst, int n_rows, size_t row_stride, int nb, std::mt19937 & rng, int mode) {
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 134);
    const uint8_t edge_exps[] = { 0, 1, 2, 120, 127, 128, 132 };
    for (int r = 0; r < n_rows; ++r) {
        uint8_t * row = dst + size_t(r) * row_stride;
        for (int ib = 0; ib < nb; ++ib) {
            uint8_t * blk = row + size_t(ib) * k_mxfp4_block_bytes;
            if (mode == 0) {
                blk[0] = uint8_t(exp_dist(rng));
                for (int j = 0; j < 16; ++j) { blk[1 + j] = uint8_t(byte_dist(rng)); }
            } else if (mode == 1) {
                // Edge E8M0 exponents including denormals (0, 1) and asymmetric non-cancelling nibbles.
                blk[0] = edge_exps[(r * 7 + ib) % (sizeof(edge_exps) / sizeof(edge_exps[0]))];
                const uint8_t pat = ((r + ib) & 1) ? 0x76u : 0xe5u;
                for (int j = 0; j < 16; ++j) { blk[1 + j] = (j == 0 && (ib & 2)) ? 0x00u : pat; }
            } else if (mode == 2) {
                // All-zero weights.
                blk[0] = 127;
                std::memset(blk + 1, 0, 16);
            } else {
                // High-magnitude correlated nibbles producing odd 15-16 bit integer dot sums,
                // so (e * d_y) * sumi exceeds 24-bit FP32 precision and exposes FMA contraction order.
                blk[0] = uint8_t(126 + ((r + ib) & 3));
                std::memset(blk + 1, 0x77, 16);
                blk[1] = 0x71;
            }
        }
    }
}

static void fill_q8_0(ggml_from_float_t quant_q8, uint8_t * dst, int n_cols, size_t col_stride, int n,
        std::mt19937 & rng, int mode) {
    std::normal_distribution<float> sample(0.0f, 0.5f);
    std::vector<float> tmp(size_t(n), 0.0f);
    for (int c = 0; c < n_cols; ++c) {
        uint8_t * col = dst + size_t(c) * col_stride;
        if (mode == 0) {
            for (int i = 0; i < n; ++i) { tmp[size_t(i)] = sample(rng); }
            quant_q8(tmp.data(), col, n);
        } else if (mode == 1) {
            // Maximum int8 magnitudes and negative-zero / positive-zero FP16 block scales.
            const int nb = n / k_qk_mxfp4;
            for (int ib = 0; ib < nb; ++ib) {
                uint8_t * blk = col + size_t(ib) * k_q8_0_block_bytes;
                ggml_fp16_t d = (ib % 5 == 0) ? ggml_fp16_t(0x8000u)
                              : (ib % 5 == 1) ? ggml_fp16_t(0x0000u)
                              : ggml_fp32_to_fp16((ib & 1) ? -0.125f : 0.25f);
                std::memcpy(blk, &d, sizeof(d));
                int8_t * qs = reinterpret_cast<int8_t *>(blk + 2);
                for (int j = 0; j < 32; ++j) {
                    const int8_t mag = (j < 16) ? int8_t(127) : int8_t(63);
                    qs[j] = ((j + c + ib) & 3) ? mag : int8_t(-mag);
                }
            }
        } else if (mode == 2) {
            std::memset(col, 0, col_stride);
        } else {
            // Odd 11-bit FP16 significands paired with correlated high-magnitude int8 values.
            const int nb = n / k_qk_mxfp4;
            for (int ib = 0; ib < nb; ++ib) {
                uint8_t * blk = col + size_t(ib) * k_q8_0_block_bytes;
                const uint16_t bits = uint16_t(0x3c01u + ((c * 19 + ib * 31) & 0x3feu));
                std::memcpy(blk, &bits, sizeof(bits));
                int8_t * qs = reinterpret_cast<int8_t *>(blk + 2);
                for (int j = 0; j < 32; ++j) {
                    qs[j] = int8_t(125 - ((j + c + ib) & 3));
                }
                qs[0] = int8_t(127 - ((c + ib) & 1) * 2);
            }
        }
    }
}

static void check_case(const ggml_type_traits_cpu * mx_traits, ggml_from_float_t quant_q8,
        int n, int n_rows, size_t pad_bytes, int mode, std::mt19937 & rng) {
    const int nb = n / k_qk_mxfp4;
    const size_t min_row_bytes = size_t(nb) * k_mxfp4_block_bytes;
    const size_t row_stride = min_row_bytes + pad_bytes;
    const size_t col_stride = size_t(nb) * k_q8_0_block_bytes;

    std::vector<uint8_t> weights(size_t(n_rows) * std::max<size_t>(row_stride, 1), 0x5Au);
    std::vector<uint8_t> inputs(4 * std::max<size_t>(col_stride, 1), 0x3Cu);
    fill_mxfp4_random(weights.data(), n_rows, row_stride, nb, rng, mode);
    fill_q8_0(quant_q8, inputs.data(), 4, col_stride, n, rng, mode);

    std::vector<float> single(size_t(4) * size_t(n_rows), NAN);
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t * wx = weights.data() + size_t(r) * row_stride;
        for (int c = 0; c < 4; ++c) {
            const uint8_t * wy = inputs.data() + size_t(c) * col_stride;
            float val = NAN;
            mx_traits->vec_dot(n, &val, 0, wx, 0, wy, 0, 1);
            single[size_t(c) * size_t(n_rows) + size_t(r)] = val;

            double l1 = 0.0;
            const double ref = ref_dot_fp64(n, wx, wy, &l1);
            const double scale = std::max(std::abs(ref), l1);
            const double tol = 1e-5 + 1e-4 * scale;
            require(std::isfinite(val), "vec_dot_mxfp4_q8_0 produced non-finite value");
            require(std::abs(double(val) - ref) <= tol,
                    "vec_dot_mxfp4_q8_0 differs from FP64 reference (n=" + std::to_string(n) +
                    " got=" + std::to_string(val) + " ref=" + std::to_string(ref) + ")");
        }
    }

    if (mx_traits->vec_dot_rows) {
        for (int n_cols = 1; n_cols <= 4; ++n_cols) {
            std::vector<float> out_buf(size_t(n_cols) * size_t(n_rows), NAN);
            const void * vy[4] = {};
            float * out[4] = {};
            for (int c = 0; c < n_cols; ++c) {
                vy[c] = inputs.data() + size_t(c) * col_stride;
                out[c] = out_buf.data() + size_t(c) * size_t(n_rows);
            }
            mx_traits->vec_dot_rows(n, n_rows, weights.data(), row_stride, vy, out, n_cols);
            for (int c = 0; c < n_cols; ++c) {
                for (int r = 0; r < n_rows; ++r) {
                    const float got = out[c][r];
                    const float exp = single[size_t(c) * size_t(n_rows) + size_t(r)];
                    if (!same_bits(got, exp)) {
                        std::fprintf(stderr,
                            "bitwise mismatch mode=%d n=%d n_rows=%d n_cols=%d pad=%zu row=%d col=%d got=%.9g exp=%.9g\n",
                            mode, n, n_rows, n_cols, pad_bytes, r, c, double(got), double(exp));
                        throw std::runtime_error("vec_dot_mxfp4_q8_0_rows differs bitwise from 1x vec_dot");
                    }
                }
            }
        }
    }
}

int main() {
    try {
        ggml_cpu_init();
        const auto * mx_traits = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
        const auto * q8_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        require(mx_traits && mx_traits->vec_dot && mx_traits->vec_dot_type == GGML_TYPE_Q8_0,
                "MXFP4 CPU traits incomplete");
        require(q8_traits && q8_traits->from_float, "Q8_0 CPU traits incomplete");
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)
        require(mx_traits->vec_dot_rows != nullptr, "MXFP4 vec_dot_rows must be registered on x86-64/ARM64");
#endif

        std::mt19937 rng(20261224u);
        const int lengths[] = { 0, 32, 64, 96, 128, 160, 288, 320, 512, 2304, 5120 };
        const int row_counts[] = { 1, 2, 3, 4, 5, 7, 15, 16, 17, 33 };

        int cases = 0;
        for (int n : lengths) {
            for (int n_rows : row_counts) {
                if (n >= 2304 && n_rows > 17) { continue; }
                const size_t pad = (n_rows & 1) ? 0 : 64;
                check_case(mx_traits, q8_traits->from_float, n, n_rows, pad, 0, rng);
                ++cases;
            }
            for (int mode : { 1, 2, 3 }) {
                for (int n_rows : { 1, 2, 3, 4, 5, 16 }) {
                    check_case(mx_traits, q8_traits->from_float, n, n_rows, 0, mode, rng);
                    ++cases;
                }
            }
        }

        // Verify zero-row call is a safe no-op.
        if (mx_traits->vec_dot_rows) {
            const void * vy[1] = { nullptr };
            float * out[1] = { nullptr };
            mx_traits->vec_dot_rows(64, 0, nullptr, 0, vy, out, 1);
        }

        // Targeted nonzero check for every edge E8M0 exponent (including denormals 0, 1).
        {
            const uint8_t edge_exps[] = { 0, 1, 2, 120, 127, 128, 132 };
            uint8_t wblk[k_mxfp4_block_bytes] = {};
            uint8_t xblk[k_q8_0_block_bytes]  = {};
            const ggml_fp16_t d_one = ggml_fp32_to_fp16(1.0f);
            std::memcpy(xblk, &d_one, sizeof(d_one));
            std::memset(xblk + 2, 10, 32); // all q8 = +10
            std::memset(wblk + 1, 0x76u, 16); // lo nibble = +8 (idx 6), hi nibble = +12 (idx 7) -> sumi = 16*10*(8+12) = 3200
            for (uint8_t e : edge_exps) {
                wblk[0] = e;
                float val1 = NAN;
                mx_traits->vec_dot(k_qk_mxfp4, &val1, 0, wblk, 0, xblk, 0, 1);
                const double expected = e8m0_half_to_f64(e) * 3200.0;
                require(expected > 0.0 && val1 > 0.0f, "edge E8M0 test expected strictly positive result");
                require(std::abs(double(val1) - expected) <= 1e-6 * expected,
                        "edge E8M0 scale mismatch for e=" + std::to_string(int(e)));
                if (mx_traits->vec_dot_rows) {
                    float valr = NAN;
                    const void * vy[1] = { xblk };
                    float * out[1] = { &valr };
                    mx_traits->vec_dot_rows(k_qk_mxfp4, 1, wblk, k_mxfp4_block_bytes, vy, out, 1);
                    require(same_bits(valr, val1), "edge E8M0 rows vs 1x mismatch");
                }
            }
        }

        std::printf("MXFP4_DOT_UNIT_TEST_OK cases=%d vec_dot_rows=%d\n",
                cases, mx_traits->vec_dot_rows ? 1 : 0);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "MXFP4_DOT_UNIT_TEST_FAILED: %s\n", error.what());
        return 1;
    }
}
