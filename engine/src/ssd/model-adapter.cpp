// SPDX-License-Identifier: Apache-2.0
#include "model-adapter.h"

#include "llama-hparams.h"

#include <cmath>

namespace llama_ssd {

expert_requirements describe_experts(
        llm_arch architecture, const llama_hparams & hparams, int layer) noexcept {
    switch (architecture) {
        case LLM_ARCH_ERGO:
            return {expert_quantization::executor_checked, expert_activation::relu_sqr, 0.0f, false, true};
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            return {expert_quantization::executor_checked, expert_activation::situ, 0.0f, false, false, true};
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
            return {expert_quantization::executor_checked, expert_activation::situ};
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
            return {expert_quantization::executor_checked, expert_activation::swiglu_clamp,
                layer >= 0 ? hparams.swiglu_clamp_exp[layer] : 0.0f, true, false};
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_BAILINGMOE3:
            if (layer >= 0 && hparams.swiglu_clamp_exp[layer] > 1e-6f) {
                return {expert_quantization::executor_checked, expert_activation::swiglu_clamp,
                    hparams.swiglu_clamp_exp[layer], true, false};
            }
            return {expert_quantization::executor_checked, expert_activation::swiglu};
        case LLM_ARCH_MUSE_SPARK:
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, true};
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_ZONOS3:
            return {expert_quantization::executor_checked, expert_activation::swiglu, 0.0f, false, false};
        default:
            return {};
    }
}

namespace {

bool separate_contiguous_experts(const expert_inputs & in, bool ungated) noexcept {
    if (!in.up || !in.down || in.gate_up) { return false; }
    if (ungated) {
        if (in.gate || !in.post_norm || in.post_norm->ne[0] != in.n_embd ||
                in.post_norm->ne[1] != in.up->ne[2] || !ggml_is_matrix(in.post_norm)) { return false; }
    } else if (!in.gate || !ggml_is_contiguous(in.gate) || !ggml_are_same_shape(in.up, in.gate)) {
        return false;
    }
    return ggml_is_contiguous(in.up) && ggml_is_contiguous(in.down) && in.up->ne[3] == 1 &&
        in.down->ne[3] == 1 && in.down->ne[0] == in.up->ne[1] &&
        in.down->ne[1] == in.n_embd && in.up->ne[0] == in.n_embd &&
        in.down->ne[2] == in.up->ne[2];
}

bool has_extra_parameters(const expert_inputs & in) noexcept {
    return in.gate_up_bias || in.gate_input_bias ||
        in.up_bias || in.gate_bias || in.down_bias ||
        in.up_scale || in.gate_scale || in.down_scale ||
        in.weight_before_ffn;
}

expert_refusal first_refusal(const expert_requirements & requirements, const expert_inputs & in) noexcept {
    if (requirements.quantization == expert_quantization::unsupported ||
            requirements.activation == expert_activation::unsupported) {
        return expert_refusal::unsupported_model;
    }
    if (!in.backend_available || !in.runtime_available) { return expert_refusal::no_executor; }
    if (requirements.merged_gate_up) {
        const auto * gu = in.gate_up;
        const auto * down = in.down;
        if (!gu || !down || in.up || in.gate || !ggml_is_contiguous(gu) || !ggml_is_contiguous(down) ||
                gu->ne[3] != 1 || down->ne[3] != 1 || gu->ne[1] % 2 || gu->ne[1]/2 != down->ne[0] ||
                gu->ne[0] != in.n_embd || down->ne[1] != in.n_embd || gu->ne[2] != down->ne[2]) {
            return expert_refusal::layout;
        }
    } else if (!separate_contiguous_experts(in, requirements.activation == expert_activation::relu_sqr)) {
        return expert_refusal::layout;
    }
    if (has_extra_parameters(in)) { return expert_refusal::extra_parameters; }
    if (in.has_lora) { return expert_refusal::lora; }
    if (!in.gate_matches_model) { return expert_refusal::incompatible_gate; }
    if (requirements.finite_clamp && !(std::isfinite(requirements.clamp) && requirements.clamp > 1e-6f)) {
        return expert_refusal::invalid_clamp;
    }
    if (requirements.require_post_norm && !in.post_norm) { return expert_refusal::missing_post_norm; }
    return expert_refusal::none;
}

} // namespace

expert_validation validate_experts(const expert_requirements & requirements, const expert_inputs & in) noexcept {
    const expert_refusal refusal = first_refusal(requirements, in);
    if (refusal != expert_refusal::none) { return {refusal, {}}; }
    return {expert_refusal::none, {requirements.activation, requirements.clamp, in.post_norm != nullptr,
        in.post_norm_eps, in.routed_scale == 0.0f ? 1.0f : in.routed_scale}};
}

std::string describe_refusal(expert_refusal refusal) {
    switch (refusal) {
        case expert_refusal::none: return {};
        case expert_refusal::unsupported_model: return "this model architecture has no SSD expert support";
        case expert_refusal::no_executor: return "the CPU backend or the SSD runtime is unavailable";
        case expert_refusal::layout:
            return "routed expert tensors must be contiguous and match this architecture's up, gate and down shapes";
        case expert_refusal::extra_parameters:
            return "routed experts with biases, scales or weights applied before the layer are not supported";
        case expert_refusal::lora: return "LoRA adapters are not supported with SSD experts";
        case expert_refusal::incompatible_gate: return "routed expert activation does not match the model";
        case expert_refusal::invalid_clamp: return "the model's SwiGLU clamp must be finite and positive";
        case expert_refusal::missing_post_norm: return "this model requires a normalization tensor after its experts";
    }
    return "unknown expert refusal";
}

} // namespace llama_ssd
