#pragma once
#include "ggml-ssd/gpu/vram-tier-api.h"
// The routed experts' activation on the GPU, shared by the tier's engines: SwiGLU, SwiGLU with its clamp (an
// infinite limit leaves it unclamped), or SiTU with its optional linear soft cap. The CPU sink computes the same
// (compute_rows).
static __device__ __forceinline__ float ssd_vram_activate(float up, float gate, int kind, float situ_beta,
        float situ_linear_beta, float swiglu_limit) {
    if (kind == SSD_VRAM_ACTIVATION_SWIGLU) {
        return gate / (1.0f + expf(-gate)) * up;
    }
    if (kind == SSD_VRAM_ACTIVATION_SWIGLU_CLAMP) {
        const float g = fminf(gate, swiglu_limit);
        const float u = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
        return g / (1.0f + expf(-g)) * u;
    }
    if (kind == SSD_VRAM_ACTIVATION_SWIGLU_POST_CLAMP) {
        const float g = fminf(gate / (1.0f + expf(-gate)), swiglu_limit);
        const float u = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
        return g * u;
    }
    if (kind == SSD_VRAM_ACTIVATION_SWIGLU_OAI_MOE) {
        constexpr float alpha = 1.702f;
        const float g = fminf(gate, swiglu_limit);
        const float u = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
        return (g / (1.0f + expf(alpha * (-g)))) * (u + 1.0f);
    }
    if (kind == SSD_VRAM_ACTIVATION_GEGLU) {
        constexpr float gelu_coef_a = 0.044715f;
        constexpr float sqrt_2_over_pi = 0.79788456080286535587989211986876f;
        return 0.5f * gate * (1.0f + tanhf(sqrt_2_over_pi * gate * (1.0f + gelu_coef_a * gate * gate))) * up;
    }
    if (kind == SSD_VRAM_ACTIVATION_REGLU) {
        return (gate > 0.0f ? gate : 0.0f) * up;
    }
    const float a = (situ_beta * tanhf(gate / situ_beta)) / (1.0f + expf(-gate));
    const float u = situ_linear_beta > 0.0f ? situ_linear_beta * tanhf(up / situ_linear_beta) : up;
    return a * u;
}
