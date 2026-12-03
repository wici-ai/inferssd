#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The Cygnet release fits one temperature to each answer using its first read's residual stream.
struct llama_h2o_cygnet {
    static constexpr std::array<uint32_t, 4> residual_layers = {10, 16, 21, 26};
    static constexpr size_t hidden = 2560;
    static constexpr size_t residual_width = residual_layers.size() * hidden;
    static constexpr size_t components = 32;
    static constexpr std::array<size_t, 12> features = {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15};
    static constexpr size_t inputs = components + features.size();

    std::vector<std::string> labels;
    std::vector<int32_t> token_ids;
    std::array<double, 5> temperatures{}; // choice 2, choice 3–5, choice 6+, noul, score
    double noul_floor = 0;
    double idk_cutoff = 0;
    double zlo = 0;
    double zhi = 0;
    std::string manifest_md5;
    std::vector<float> pca_mu;
    std::vector<float> pca_sd;
    std::vector<double> pca_mean;
    std::vector<double> pca_comp;
    std::vector<double> base_mu;
    std::vector<double> base_sd;
    std::vector<double> base_th;
};
