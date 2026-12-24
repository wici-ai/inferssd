// Verify IQ4_NL x Q8_0 vec_dot_rows bitwise parity against 1x vec_dot across
// even/odd block lengths, row/column counts, padded strides, and edge scales.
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

static void check_case(const ggml_type_traits_cpu * iq4_traits, ggml_from_float_t quant_q8,
        int n, int n_rows, size_t pad_bytes, bool raw_edge, std::mt19937 & rng) {
    const size_t min_row_bytes = ggml_row_size(GGML_TYPE_IQ4_NL, n);
    const size_t row_stride = min_row_bytes + pad_bytes;
    const size_t col_stride = ggml_row_size(GGML_TYPE_Q8_0, n);
    const int nb = n / 32;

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
                iq4_traits->from_float(tmp.data(), row, n);
            }
        } else {
            // block_iq4_nl = fp16 d (2) + qs[16] = 18 bytes
            for (int ib = 0; ib < nb; ++ib) {
                uint8_t * blk = row + size_t(ib) * 18;
                const ggml_fp16_t d = (ib == 0 && (r & 1))
                        ? ggml_fp16_t(0x8000u)
                        : ggml_fp32_to_fp16(0.05f * fdist(rng));
                std::memcpy(blk, &d, sizeof(d));
                for (int j = 2; j < 18; ++j) { blk[j] = uint8_t(byte_dist(rng)); }
            }
        }
    }
    for (int c = 0; c < 4; ++c) {
        for (float & v : tmp) { v = fdist(rng); }
        if (n > 0) {
            quant_q8(tmp.data(), inputs.data() + size_t(c) * col_stride, n);
        }
    }

    std::vector<float> single(size_t(4) * size_t(n_rows), NAN);
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t * wx = weights.data() + size_t(r) * row_stride;
        for (int c = 0; c < 4; ++c) {
            const uint8_t * wy = inputs.data() + size_t(c) * col_stride;
            float val = NAN;
            iq4_traits->vec_dot(n, &val, 0, wx, 0, wy, 0, 1);
            require(std::isfinite(val), "vec_dot_iq4_nl_q8_0 produced non-finite value");
            single[size_t(c) * size_t(n_rows) + size_t(r)] = val;
        }
    }

    if (iq4_traits->vec_dot_rows) {
        for (int n_cols = 1; n_cols <= 4; ++n_cols) {
            std::vector<float> out_buf(size_t(n_cols) * size_t(n_rows), NAN);
            const void * vy[4] = {};
            float * out[4] = {};
            for (int c = 0; c < n_cols; ++c) {
                vy[c] = inputs.data() + size_t(c) * col_stride;
                out[c] = out_buf.data() + size_t(c) * size_t(n_rows);
            }
            iq4_traits->vec_dot_rows(n, n_rows, weights.data(), row_stride, vy, out, n_cols);
            for (int c = 0; c < n_cols; ++c) {
                for (int r = 0; r < n_rows; ++r) {
                    const float got = out[c][r];
                    const float exp = single[size_t(c) * size_t(n_rows) + size_t(r)];
                    require(same_bits(got, exp),
                            "vec_dot_iq4_nl_q8_0_rows differs bitwise from 1x vec_dot");
                }
            }
        }
    }
}

int main() {
    try {
        ggml_cpu_init();
        const auto * iq4_traits = ggml_get_type_traits_cpu(GGML_TYPE_IQ4_NL);
        const auto * q8_traits  = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        require(iq4_traits && iq4_traits->from_float && iq4_traits->vec_dot &&
                iq4_traits->vec_dot_type == GGML_TYPE_Q8_0,
                "IQ4_NL CPU traits incomplete");
        require(q8_traits && q8_traits->from_float, "Q8_0 CPU traits incomplete");
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)
        require(iq4_traits->vec_dot_rows != nullptr, "IQ4_NL vec_dot_rows must be registered on x86-64/ARM64");
#endif

        std::mt19937 rng(20261224u);
        const int lengths[] = { 0, 32, 64, 96, 128, 256, 288, 2304, 4096, 5120 };
        const int row_counts[] = { 1, 2, 3, 4, 5, 16, 17 };
        int cases = 0;
        for (int n : lengths) {
            for (int n_rows : row_counts) {
                const size_t pad = (n_rows & 1) ? 0 : 64;
                check_case(iq4_traits, q8_traits->from_float, n, n_rows, pad, (n_rows & 2) != 0, rng);
                ++cases;
            }
        }
        if (iq4_traits->vec_dot_rows) {
            std::vector<uint8_t> dummy_y(ggml_row_size(GGML_TYPE_Q8_0, 64), 0);
            float dummy_out = 123.0f;
            const void * vy[1] = { dummy_y.data() };
            float * out[1] = { &dummy_out };
            iq4_traits->vec_dot_rows(64, 0, nullptr, 0, vy, out, 1);
            require(same_bits(dummy_out, 123.0f), "n_rows=0 modified output");
        }
        std::printf("IQ4NL_DOT_UNIT_TEST_OK cases=%d vec_dot_rows=%d\n",
                cases, iq4_traits->vec_dot_rows ? 1 : 0);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "IQ4NL_DOT_UNIT_TEST_FAIL: %s\n", error.what());
        return 1;
    }
}
