// Verify SIMD quantize_row_q8_K against quantize_row_q8_K_ref (bit-exact parity)
// across random, all-zero, constant, subnormal, extreme, and exact +M/-M tie inputs.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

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

// ISA flags are private to ggml-cpu. Only the SIMD kernels clear bsums on zero blocks.
static bool clears_zero_block_sums() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return ggml_cpu_has_neon();
#else
    return ggml_cpu_has_avx2() || ggml_cpu_has_avx512();
#endif
}

static void check_row(ggml_from_float_t quant_fn, const std::vector<float> & x, const char * label) {
    const int64_t n = static_cast<int64_t>(x.size());
    const int64_t nb = n / QK_K;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_K, n);
    require(row_bytes == size_t(nb) * sizeof(block_q8_K), "unexpected Q8_K row_bytes");

    std::vector<block_q8_K> ref(static_cast<size_t>(nb));
    std::vector<block_q8_K> got(static_cast<size_t>(nb));
    std::memset(ref.data(), 0, row_bytes);
    std::memset(got.data(), 0xA5, row_bytes);

    quantize_row_q8_K_ref(x.data(), ref.data(), n);
    quant_fn(x.data(), got.data(), n);

    for (int64_t ib = 0; ib < nb; ++ib) {
        require(std::memcmp(&got[ib].d, &ref[ib].d, sizeof(float)) == 0,
                std::string(label) + ": scale mismatch at block " + std::to_string(ib));
        require(std::memcmp(got[ib].qs, ref[ib].qs, QK_K) == 0,
                std::string(label) + ": qs mismatch at block " + std::to_string(ib));
        if (ref[ib].d != 0.0f) {
            require(std::memcmp(got[ib].bsums, ref[ib].bsums, sizeof(ref[ib].bsums)) == 0,
                    std::string(label) + ": bsums mismatch at block " + std::to_string(ib));
        } else if (clears_zero_block_sums()) {
            for (int g = 0; g < QK_K / 16; ++g) {
                require(got[ib].bsums[g] == 0,
                        std::string(label) + ": non-zero bsum for zero block " + std::to_string(ib));
            }
        }
    }
}

int main() {
    try {
        ggml_cpu_init();
        const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        require(traits && traits->from_float, "Q8_K CPU traits missing from_float");
        const ggml_from_float_t quant_fn = traits->from_float;

        std::mt19937 rng(20261224u);
        std::normal_distribution<float> dist(0.0f, 3.0f);

        const int lengths[] = { 256, 512, 768, 1024, 2304, 4096, 5120, 8192 };
        int cases = 0;

        for (int n : lengths) {
            std::vector<float> x(static_cast<size_t>(n));

            // 1. Gaussian random
            for (float & v : x) { v = dist(rng); }
            check_row(quant_fn, x, "random");
            ++cases;

            // 2. All zeros (including -0.0f)
            for (int i = 0; i < n; ++i) { x[size_t(i)] = (i & 1) ? -0.0f : 0.0f; }
            check_row(quant_fn, x, "zero");
            ++cases;

            // 3. Strictly positive and strictly negative blocks
            for (int i = 0; i < n; ++i) { x[size_t(i)] = 1.0f + std::abs(dist(rng)); }
            check_row(quant_fn, x, "all-positive");
            ++cases;
            for (int i = 0; i < n; ++i) { x[size_t(i)] = -1.0f - std::abs(dist(rng)); }
            check_row(quant_fn, x, "all-negative");
            ++cases;

            // 4. Exact +M/-M ties in both orders across every block
            for (int i = 0; i < n; ++i) { x[size_t(i)] = 0.25f * float((i % 17) - 8); }
            for (int b = 0; b < n / QK_K; ++b) {
                if (b & 1) {
                    x[size_t(b * QK_K + 3)]   =  10.0f;
                    x[size_t(b * QK_K + 200)] = -10.0f;
                } else {
                    x[size_t(b * QK_K + 17)]  = -10.0f;
                    x[size_t(b * QK_K + 18)]  =  10.0f;
                }
            }
            check_row(quant_fn, x, "exact-tie");
            ++cases;

            // 5. True half-way tie values (max = 127.0 -> iscale = -1.0 -> exact .5 ties)
            for (int i = 0; i < n; ++i) {
                const int idx = i % QK_K;
                if (idx == 0) { x[size_t(i)] = 127.0f; }
                else if (idx == QK_K - 1) { x[size_t(i)] = 0.0f; }
                else { x[size_t(i)] = float(idx - 128) + 0.5f; }
            }
            check_row(quant_fn, x, "halfway");
            ++cases;

            // 6. True subnormals alongside normal maxima and mixed zero/nonzero blocks
            for (int i = 0; i < n; ++i) {
                const int b = i / QK_K;
                const int idx = i % QK_K;
                if (b & 1) {
                    x[size_t(i)] = 0.0f;
                } else if (idx == 0) {
                    x[size_t(i)] = 1.0f;
                } else if (idx < 32) {
                    x[size_t(i)] = (idx & 1) ? -1e-40f : 1e-40f;
                } else {
                    x[size_t(i)] = (idx & 1) ? -1e-20f : 1e-20f;
                }
            }
            check_row(quant_fn, x, "subnormal-mixed-zero");
            ++cases;
        }

        std::printf("Q8K_QUANT_UNIT_TEST_OK cases=%d check_zero_bsums=%d\n", cases, clears_zero_block_sums());
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Q8K_QUANT_UNIT_TEST_FAILED: %s\n", error.what());
        return 1;
    }
}
