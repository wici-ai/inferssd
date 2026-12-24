// Verify Q2_K x Q8_K vec_dot_rows bitwise parity against 1x vec_dot across
// lengths, row/column counts, padded strides, and edge scales.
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

static void check_case(const ggml_type_traits_cpu * q2_traits, ggml_from_float_t quant_q8k,
        int n, int n_rows, size_t pad_bytes, std::mt19937 & rng) {
    const size_t min_row_bytes = ggml_row_size(GGML_TYPE_Q2_K, n);
    const size_t row_stride = min_row_bytes + pad_bytes;
    const size_t col_stride = ggml_row_size(GGML_TYPE_Q8_K, n);
    const int nb = n / 256;

    std::vector<uint8_t> weights(size_t(n_rows) * std::max<size_t>(row_stride, 1), 0x5Au);
    std::vector<uint8_t> inputs(4 * std::max<size_t>(col_stride, 1), 0x3Cu);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> fdist(0.0f, 2.0f);

    for (int r = 0; r < n_rows; ++r) {
        uint8_t * row = weights.data() + size_t(r) * row_stride;
        for (int ib = 0; ib < nb; ++ib) {
            // block_q2_K = 16 (scales) + 64 (qs) + 2 (fp16 d) + 2 (fp16 dmin) = 84 bytes
            uint8_t * blk = row + size_t(ib) * 84;
            for (int j = 0; j < 80; ++j) { blk[j] = uint8_t(byte_dist(rng)); }
            const ggml_fp16_t d = ggml_fp32_to_fp16(ib == 0 && (r & 1) ? 0.0f : 0.05f * fdist(rng));
            const ggml_fp16_t dmin = ggml_fp32_to_fp16(ib == 1 && (r & 1) ? 0.0f : 0.05f * fdist(rng));
            std::memcpy(blk + 80, &d, sizeof(d));
            std::memcpy(blk + 82, &dmin, sizeof(dmin));
        }
    }
    std::vector<float> tmp(static_cast<size_t>(n));
    for (int c = 0; c < 4; ++c) {
        for (float & v : tmp) { v = fdist(rng); }
        if (n > 0) {
            quant_q8k(tmp.data(), inputs.data() + size_t(c) * col_stride, n);
        }
    }

    std::vector<float> single(size_t(4) * size_t(n_rows), NAN);
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t * wx = weights.data() + size_t(r) * row_stride;
        for (int c = 0; c < 4; ++c) {
            const uint8_t * wy = inputs.data() + size_t(c) * col_stride;
            float val = NAN;
            q2_traits->vec_dot(n, &val, 0, wx, 0, wy, 0, 1);
            require(std::isfinite(val), "vec_dot_q2_K_q8_K produced non-finite value");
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
                            "vec_dot_q2_K_q8_K_rows differs bitwise from 1x vec_dot");
                }
            }
        }
    }
}

int main() {
    try {
        ggml_cpu_init();
        const auto * q2_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q2_K);
        const auto * q8k_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        require(q2_traits && q2_traits->vec_dot && q2_traits->vec_dot_type == GGML_TYPE_Q8_K,
                "Q2_K CPU traits incomplete");
        require(q8k_traits && q8k_traits->from_float, "Q8_K CPU traits incomplete");
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)
        require(q2_traits->vec_dot_rows != nullptr, "Q2_K vec_dot_rows must be registered on x86-64/ARM64");
#endif

        std::mt19937 rng(20261224u);
        const int lengths[] = { 0, 256, 512, 768, 2048, 4096, 5120, 8704 };
        const int row_counts[] = { 1, 2, 3, 4, 5, 16, 17 };
        int cases = 0;
        for (int n : lengths) {
            for (int n_rows : row_counts) {
                const size_t pad = (n_rows & 1) ? 0 : 64;
                check_case(q2_traits, q8k_traits->from_float, n, n_rows, pad, rng);
                ++cases;
            }
        }
        if (q2_traits->vec_dot_rows) {
            const void * vy[4] = {};
            float sentinels[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
            float * out[4] = { &sentinels[0], &sentinels[1], &sentinels[2], &sentinels[3] };
            for (int n_cols = 1; n_cols <= 4; ++n_cols) {
                q2_traits->vec_dot_rows(256, 0, nullptr, 0, vy, out, n_cols);
                for (int c = 0; c < 4; ++c) {
                    require(same_bits(sentinels[c], float(c + 1)), "n_rows=0 modified output");
                }
            }
        }
        std::printf("Q2K_DOT_UNIT_TEST_OK cases=%d vec_dot_rows=%d\n",
                cases, q2_traits->vec_dot_rows ? 1 : 0);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Q2K_DOT_UNIT_TEST_FAIL: %s\n", error.what());
        return 1;
    }
}
