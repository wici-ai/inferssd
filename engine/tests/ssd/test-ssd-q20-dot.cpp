// Verify Q2_0 x Q8_0 vec_dot_rows bitwise parity against 1x vec_dot across
// even/odd block lengths, cache-boundary sizes, row/column counts, padded strides,
// and edge scales/inputs.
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

static void check_case(const ggml_type_traits_cpu * q2_traits, ggml_from_float_t quant_q8,
        int n, int n_rows, size_t pad_bytes, bool raw_edge, std::mt19937 & rng) {
    const size_t min_row_bytes = ggml_row_size(GGML_TYPE_Q2_0, n);
    const size_t row_stride = min_row_bytes + pad_bytes;
    const size_t col_stride = ggml_row_size(GGML_TYPE_Q8_0, n);
    const int nb = n / 64;

    std::vector<uint8_t> weights(size_t(n_rows) * std::max<size_t>(row_stride, 1), 0x5Au);
    std::vector<uint8_t> inputs(4 * std::max<size_t>(col_stride, 1), 0x3Cu);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> fdist(0.0f, 2.0f);
    std::vector<float> tmp(static_cast<size_t>(n));

    for (int r = 0; r < n_rows; ++r) {
        uint8_t * row = weights.data() + size_t(r) * row_stride;
        if (!raw_edge) {
            for (float & v : tmp) { v = fdist(rng); }
            if (n > 0) {
                q2_traits->from_float(tmp.data(), row, n);
            }
        } else {
            // block_q2_0 = fp16 d (2) + qs[16] = 18 bytes; exercise all 4 2-bit codes (0..3) and edge scales.
            for (int ib = 0; ib < nb; ++ib) {
                uint8_t * blk = row + size_t(ib) * 18;
                ggml_fp16_t d;
                if (ib == 0 && (r & 1)) {
                    d = ggml_fp16_t(0x8000u); // -0.0
                } else if (ib == 1 && (r & 1)) {
                    d = ggml_fp16_t(0x0001u); // smallest positive fp16 subnormal
                } else {
                    d = ggml_fp32_to_fp16(0.05f * fdist(rng));
                }
                std::memcpy(blk, &d, sizeof(d));
                for (int j = 2; j < 18; ++j) {
                    blk[j] = (r == 0 && ib == 0) ? uint8_t(0xFFu) : uint8_t(byte_dist(rng));
                }
            }
        }
    }
    for (int c = 0; c < 4; ++c) {
        if (!raw_edge) {
            for (float & v : tmp) { v = fdist(rng); }
            if (n > 0) {
                quant_q8(tmp.data(), inputs.data() + size_t(c) * col_stride, n);
            }
        } else {
            // block_q8_0 = fp16 d (2) + int8 qs[32] = 34 bytes; include extreme int8 values (-128 and +127).
            const int nq8 = n / 32;
            uint8_t * col = inputs.data() + size_t(c) * col_stride;
            for (int ib = 0; ib < nq8; ++ib) {
                uint8_t * blk = col + size_t(ib) * 34;
                const ggml_fp16_t d = (c == 3 && ib == 0)
                        ? ggml_fp16_t(0x8000u)
                        : ggml_fp32_to_fp16(0.05f * fdist(rng));
                std::memcpy(blk, &d, sizeof(d));
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = (c == 0 && ib == 0) ? int8_t(-128)
                                   : (c == 1 && ib == 0) ? int8_t(127)
                                   : int8_t(byte_dist(rng) - 128);
                    blk[2 + j] = uint8_t(q);
                }
            }
        }
    }

    std::vector<float> single(size_t(4) * size_t(n_rows), NAN);
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t * wx = weights.data() + size_t(r) * row_stride;
        for (int c = 0; c < 4; ++c) {
            const uint8_t * wy = inputs.data() + size_t(c) * col_stride;
            float val = NAN;
            q2_traits->vec_dot(n, &val, 0, wx, 0, wy, 0, 1);
            require(std::isfinite(val), "vec_dot_q2_0_q8_0 produced non-finite value");
            single[size_t(c) * size_t(n_rows) + size_t(r)] = val;
        }
    }

    if (q2_traits->vec_dot_rows) {
        for (int n_cols = 1; n_cols <= 4; ++n_cols) {
            std::vector<float> out_buf(size_t(n_cols) * size_t(n_rows), NAN);
            const void * vy[4] = {};
            float * out[4] = {};
            for (int c = 0; c < n_cols; ++c) {
                vy[c] = inputs.data() + size_t(c) * col_stride;
                out[c] = out_buf.data() + size_t(c) * size_t(n_rows);
            }
            q2_traits->vec_dot_rows(n, n_rows, weights.data(), row_stride, vy, out, n_cols);
            for (int c = 0; c < n_cols; ++c) {
                for (int r = 0; r < n_rows; ++r) {
                    const float got = out[c][r];
                    const float exp = single[size_t(c) * size_t(n_rows) + size_t(r)];
                    require(same_bits(got, exp),
                            "vec_dot_q2_0_q8_0_rows differs bitwise from 1x vec_dot");
                }
            }
        }
    }
}

int main() {
    try {
        ggml_cpu_init();
        const auto * q2_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);
        const auto * q8_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        require(q2_traits && q2_traits->from_float && q2_traits->vec_dot &&
                q2_traits->vec_dot_type == GGML_TYPE_Q8_0,
                "Q2_0 CPU traits incomplete");
        require(q8_traits && q8_traits->from_float, "Q8_0 CPU traits incomplete");
#if defined(__x86_64__) || defined(_M_X64)
        require(q2_traits->vec_dot_rows != nullptr, "Q2_0 vec_dot_rows must be registered on x86-64");
#endif

        std::mt19937 rng(20261224u);
        const int lengths[] = {
            0, 64, 128, 192, 256, 640,
            1984, 2048, 2112,       // C=4 K-tile boundary (31, 32, 33 Q2_0 blocks)
            2304, 2560,
            2624, 2688, 2752,       // C=3 K-tile boundary (41, 42, 43 Q2_0 blocks)
            4032, 4096, 4160,       // C=2 K-tile boundary & 2x C=4 tile (63, 64, 65 Q2_0 blocks)
            6144,
            8128, 8192, 8256, 8320, // C=1 K-tile boundary (127, 128, 129, 130 Q2_0 blocks)
            16384                   // multi-tile across all C=1..4
        };
        const int row_counts[] = { 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 25, 33 };
        int cases = 0;
        for (int n : lengths) {
            for (int n_rows : row_counts) {
                const size_t pad = (n_rows & 1) ? 0 : 64;
                check_case(q2_traits, q8_traits->from_float, n, n_rows, pad, (n_rows & 2) != 0, rng);
                ++cases;
            }
        }
        if (q2_traits->vec_dot_rows) {
            const void * vy[4] = {};
            float sentinels[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
            float * out[4] = { &sentinels[0], &sentinels[1], &sentinels[2], &sentinels[3] };
            for (int n_cols = 1; n_cols <= 4; ++n_cols) {
                q2_traits->vec_dot_rows(64, 0, nullptr, 0, vy, out, n_cols);
                for (int c = 0; c < 4; ++c) {
                    require(same_bits(sentinels[c], float(c + 1)), "n_rows=0 modified output");
                }
            }
        }
        std::printf("Q20_DOT_UNIT_TEST_OK cases=%d vec_dot_rows=%d\n",
                cases, q2_traits->vec_dot_rows ? 1 : 0);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Q20_DOT_UNIT_TEST_FAIL: %s\n", error.what());
        return 1;
    }
}
