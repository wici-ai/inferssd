// Real tensor metadata/ggml layout predicates; no payload or device execution.
#include "ssd/model-adapter.h"
#include "llama-hparams.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace {
size_t comparisons = 0;
#define CHECK(value) do { if (!(value)) { \
    std::fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__, #value); std::abort(); \
} } while (0)

ggml_tensor tensor(ggml_type type, int64_t columns, int64_t rows, int64_t experts) {
    ggml_tensor value{};
    value.type = type;
    value.ne[0] = columns; value.ne[1] = rows; value.ne[2] = experts; value.ne[3] = 1;
    value.nb[0] = ggml_type_size(type);
    value.nb[1] = ggml_row_size(type, columns);
    value.nb[2] = value.nb[1] * rows;
    value.nb[3] = value.nb[2] * experts;
    return value;
}

struct fixture {
    ggml_tensor up = tensor(GGML_TYPE_MXFP4, 256, 512, 4);
    ggml_tensor gate = up;
    ggml_tensor down = tensor(GGML_TYPE_MXFP4, 512, 256, 4);
    ggml_tensor norm = tensor(GGML_TYPE_F32, 256, 4, 1);

    llama_ssd::expert_inputs inputs() const {
        return {true, true, &up, &gate, &down, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            256, 1, true, false, false, false, &norm, 1e-5f, 0.0f};
    }
};

// Frozen acceptance expressions from main b3904ade6's shared graph callsite,
// and those of qwen4exp and qwen35moe: SiLU-gated experts, up and gate of one
// type, no post norm required. DeepSeek's once required MXFP4 experts (the GPU
// tier's hand engine); it takes any format now, as the others do. Keep this
// independent of the extracted requirement flags and validator.
bool baseline_accepts(llm_arch arch, float clamp, const llama_ssd::expert_inputs & in) {
    const bool layout = in.backend_available && in.runtime_available && in.up && in.gate && in.down &&
        ggml_is_contiguous(in.up) && ggml_is_contiguous(in.gate) && ggml_is_contiguous(in.down) &&
        ggml_are_same_shape(in.up, in.gate) && in.up->ne[3] == 1 &&
        in.down->ne[3] == 1 && in.down->ne[0] == in.up->ne[1] &&
        in.down->ne[1] == in.n_embd && in.up->ne[0] == in.n_embd &&
        in.down->ne[2] == in.up->ne[2] &&
        !in.gate_up && !in.gate_up_bias && !in.gate_input_bias &&
        !in.up_bias && !in.gate_bias && !in.down_bias &&
        !in.up_scale && !in.gate_scale && !in.down_scale &&
        !in.weight_before_ffn && !in.has_lora;
    const bool deepseek = layout && arch == LLM_ARCH_DEEPSEEK41 &&
        in.gate_matches_model && std::isfinite(clamp) && clamp > 1e-6f;
    const bool muse = layout && arch == LLM_ARCH_MUSE_SPARK && in.gate_matches_model && in.post_norm;
    const bool qwen = layout && (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_QWEN35MOE) && in.gate_matches_model;
    return deepseek || muse || qwen;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

bool compare(llm_arch arch, float clamp, const llama_ssd::expert_inputs & in, int layer = 0) {
    llama_hparams hparams{};
    hparams.swiglu_clamp_exp[0] = clamp;
    const auto requirements = llama_ssd::describe_experts(arch, hparams, layer);
    const auto actual = llama_ssd::validate_experts(requirements, in);
    const float old_clamp = arch == LLM_ARCH_DEEPSEEK41 && layer >= 0 ? clamp : 0.0f;
    CHECK(actual.accepted() == baseline_accepts(arch, old_clamp, in));
    ++comparisons;
    if (actual.accepted()) {
        const auto & out = actual.execution;
        CHECK(out.activation == (arch == LLM_ARCH_DEEPSEEK41 ? llama_ssd::expert_activation::swiglu_clamp :
            llama_ssd::expert_activation::swiglu));
        CHECK(same_bits(out.clamp, old_clamp));
        CHECK(out.post_norm == (in.post_norm != nullptr));
        CHECK(same_bits(out.post_norm_eps, in.post_norm_eps));
        CHECK(same_bits(out.routed_scale, in.routed_scale == 0.0f ? 1.0f : in.routed_scale));
        CHECK(actual.refusal == llama_ssd::expert_refusal::none);
        CHECK(llama_ssd::describe_refusal(actual.refusal).empty());
    } else {
        CHECK(actual.refusal != llama_ssd::expert_refusal::none);
        CHECK(!llama_ssd::describe_refusal(actual.refusal).empty());
    }
    return actual.accepted();
}

void model_and_numeric_boundaries() {
    fixture f;
    auto in = f.inputs();
    CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, in));
    CHECK(compare(LLM_ARCH_QWEN4EXP, 0.0f, in));
    CHECK(compare(LLM_ARCH_QWEN35MOE, 0.0f, in));
    CHECK(!compare(LLM_ARCH_GPT2, 7.0f, in));
    const float limits[] = {-INFINITY, -1.0f, -0.0f, 0.0f, 1e-6f,
        std::nextafter(1e-6f, INFINITY), 1.0f, INFINITY, std::numeric_limits<float>::quiet_NaN()};
    for (float limit : limits) {
        compare(LLM_ARCH_DEEPSEEK41, limit, in);
        CHECK(compare(LLM_ARCH_MUSE_SPARK, limit, in));
        CHECK(compare(LLM_ARCH_QWEN4EXP, limit, in)); // no clamp: the layer limit is not read
        CHECK(compare(LLM_ARCH_QWEN35MOE, limit, in)); // no clamp: the layer limit is not read
    }
    CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in, -1));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 7.0f, in, -1));
    CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in, -1));
    CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in, -1));
    llama_hparams layers{};
    layers.swiglu_clamp_exp[0] = 3.0f;
    layers.swiglu_clamp_exp[1] = 9.0f;
    CHECK(llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK41, layers, 0).clamp == 3.0f);
    CHECK(llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK41, layers, 1).clamp == 9.0f);
    for (float scale : limits) {
        in.routed_scale = scale;
        in.post_norm_eps = scale; // Preserve the backend's existing validation boundary.
        CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    in = f.inputs(); in.post_norm = nullptr;
    CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in)); // optional for DeepSeek
    CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
    CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
    CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    for (int tokens : {1, 2, 32}) {
        for (bool prefill : {false, true}) {
            in = f.inputs(); in.n_tokens = tokens; in.prefill = prefill;
            CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
            CHECK(compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
            CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
            CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
        }
    }
}

// Routed experts as each Qwen model loads them: separate up/gate and down,
// no post norm. qwen4exp (Qwen3.8-Flash-Next) has Q8_0 [2560, 640, 512];
// qwen35moe (Qwen3.6-35B-A3B, Unsloth UD-Q4_K_XL) has Q4_K up/gate
// [2048, 512, 256] and Q5_K down. The fused gate_up form, per-expert scales
// and LoRA stay on the graph.
void qwen_experts(llm_arch arch, ggml_type up_gate, ggml_type down, int64_t n_embd, int64_t n_ff,
        int64_t n_expert) {
    fixture f;
    f.up = f.gate = tensor(up_gate, n_embd, n_ff, n_expert);
    f.down = tensor(down, n_ff, n_embd, n_expert);
    auto in = f.inputs();
    in.n_embd = n_embd; in.post_norm = nullptr; in.post_norm_eps = 0.0f; in.routed_scale = 1.0f;
    CHECK(compare(arch, 0.0f, in));
    const auto accepted = llama_ssd::validate_experts(llama_ssd::describe_experts(arch, llama_hparams{}, 0), in);
    CHECK(accepted.accepted() && accepted.execution.activation == llama_ssd::expert_activation::swiglu &&
        !accepted.execution.post_norm && accepted.execution.routed_scale == 1.0f);
    for (int prefill = 0; prefill < 2; ++prefill) {
        auto batch = in; batch.n_tokens = 512; batch.prefill = prefill;
        CHECK(compare(arch, 0.0f, batch));
    }
    const ggml_tensor gate_up = tensor(up_gate, n_embd, 2 * n_ff, n_expert);
    const ggml_tensor scale = tensor(GGML_TYPE_F32, n_expert, 1, 1);
    const ggml_tensor bad_scale = tensor(GGML_TYPE_Q8_0, n_expert, 1, 1);
    auto fused = in; fused.up = nullptr; fused.gate = nullptr; fused.gate_up = &gate_up;
    const auto fused_ok = llama_ssd::validate_experts(llama_ssd::describe_experts(arch, llama_hparams{}, 0), fused);
    CHECK(fused_ok.accepted() && fused_ok.execution.activation == llama_ssd::expert_activation::swiglu);
    ++comparisons;
    fused = in; fused.gate_up = &gate_up;
    CHECK(!compare(arch, 0.0f, fused));
    using member = const ggml_tensor * llama_ssd::expert_inputs::*;
    for (member field : {&llama_ssd::expert_inputs::up_scale, &llama_ssd::expert_inputs::gate_scale,
            &llama_ssd::expert_inputs::down_scale}) {
        auto scaled = in; scaled.*field = &scale;
        CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(arch, llama_hparams{}, 0), scaled).accepted());
        auto invalid_scale = in; invalid_scale.*field = &bad_scale;
        CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(arch, llama_hparams{}, 0), invalid_scale).refusal ==
            llama_ssd::expert_refusal::layout);
        comparisons += 2;
    }
    auto lora = in; lora.has_lora = true;
    CHECK(!compare(arch, 0.0f, lora));
    auto gelu = in; gelu.gate_matches_model = false;
    CHECK(!compare(arch, 0.0f, gelu));
    const ggml_type other_type = up_gate == GGML_TYPE_Q4_K ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
    const ggml_tensor other = tensor(other_type, n_embd, n_ff, n_expert);
    auto mixed = in; mixed.gate = &other;
    CHECK(compare(arch, 0.0f, mixed)); // the executor checks the gate's type
}

void kimi_k3_quantized_experts(llm_arch arch) {
    const auto requirements = llama_ssd::describe_experts(arch, llama_hparams{}, 1);
    for (const auto up : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}) {
        for (const auto down : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}) {
            fixture f;
            f.up = f.gate = tensor(up, 3584, 3072, 896);
            f.down = tensor(down, 3072, 3584, 896);
            auto in = f.inputs();
            in.n_embd = 3584;
            in.post_norm = nullptr;
            for (int tokens : {1, 16}) {
                in.n_tokens = tokens;
                in.prefill = tokens > 1;
                const auto validated = llama_ssd::validate_experts(requirements, in);
                CHECK(validated.accepted() && validated.execution.activation == llama_ssd::expert_activation::situ);
                ++comparisons;
            }
            in.gate_matches_model = false;
            CHECK(llama_ssd::validate_experts(requirements, in).refusal == llama_ssd::expert_refusal::incompatible_gate);
            ++comparisons;
        }
    }
}

void ungated_relu_sqr_admission() {
    using refusal = llama_ssd::expert_refusal;
    llama_hparams hparams{};
    const auto nemotron_req = llama_ssd::describe_experts(LLM_ARCH_NEMOTRON_H_MOE, hparams, 0);
    CHECK(nemotron_req.quantization == llama_ssd::expert_quantization::executor_checked);
    CHECK(nemotron_req.activation == llama_ssd::expert_activation::relu_sqr);
    CHECK(nemotron_req.clamp == 0.0f && !nemotron_req.finite_clamp && !nemotron_req.require_post_norm);

    const auto ergo_req = llama_ssd::describe_experts(LLM_ARCH_ERGO, hparams, 0);
    CHECK(ergo_req.quantization == llama_ssd::expert_quantization::executor_checked);
    CHECK(ergo_req.activation == llama_ssd::expert_activation::relu_sqr);
    CHECK(ergo_req.clamp == 0.0f && !ergo_req.finite_clamp && ergo_req.require_post_norm);
    {
        llama_hparams ergo_nonuniform{};
        ergo_nonuniform.n_layer = 3;
        ergo_nonuniform.n_ff_exp_ergo[0] = 384;
        ergo_nonuniform.n_ff_exp_ergo[1] = 192;
        ergo_nonuniform.n_ff_exp_ergo[2] = 384;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_ERGO, ergo_nonuniform, -1).activation ==
              llama_ssd::expert_activation::unsupported);
    }

    fixture f;
    auto in = f.inputs();
    in.gate = nullptr;
    in.post_norm = nullptr;
    in.post_norm_eps = 0.0f;
    for (bool prefill : {false, true}) {
        auto run = in;
        run.prefill = prefill;
        run.n_tokens = prefill ? 16 : 1;
        const auto ok = llama_ssd::validate_experts(nemotron_req, run);
        CHECK(ok.accepted() && ok.execution.activation == llama_ssd::expert_activation::relu_sqr &&
            !ok.execution.post_norm && ok.execution.routed_scale == 1.0f);
        ++comparisons;
    }
    auto with_gate = in;
    with_gate.gate = &f.gate;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_gate).refusal == refusal::layout);

    const ggml_tensor gate_up = tensor(GGML_TYPE_MXFP4, 256, 1024, 4);
    auto with_gate_up = in;
    with_gate_up.up = nullptr;
    with_gate_up.gate_up = &gate_up;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_gate_up).refusal == refusal::layout);

    const ggml_tensor scale = tensor(GGML_TYPE_F32, 4, 1, 1);
    auto with_up_scale = in;
    with_up_scale.up_scale = &scale;
    with_up_scale.down_scale = &scale;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_up_scale).accepted());
    auto with_gate_scale = in;
    with_gate_scale.gate_scale = &scale;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_gate_scale).refusal == refusal::layout);

    const ggml_tensor bad_norm = tensor(GGML_TYPE_F32, 256, 3, 1);
    auto with_bad_norm = in;
    with_bad_norm.post_norm = &bad_norm;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_bad_norm).refusal == refusal::layout);

    auto with_wrong_gate = in;
    with_wrong_gate.gate_matches_model = false;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_wrong_gate).refusal == refusal::incompatible_gate);

    CHECK(!llama_ssd::validate_experts(ergo_req, in).accepted());
    auto ergo_ok = in;
    ergo_ok.post_norm = &f.norm;
    ergo_ok.post_norm_eps = 1e-5f;
    const auto validated_ergo = llama_ssd::validate_experts(ergo_req, ergo_ok);
    CHECK(validated_ergo.accepted() && validated_ergo.execution.activation == llama_ssd::expert_activation::relu_sqr &&
        validated_ergo.execution.post_norm);

    const llama_ssd::expert_requirements clamped_req = {
        llama_ssd::expert_quantization::executor_checked,
        llama_ssd::expert_activation::relu_sqr_clamp,
        16.0f, true, false, false, false, false,
    };
    const auto clamped_ok = llama_ssd::validate_experts(clamped_req, in);
    CHECK(clamped_ok.accepted() &&
        clamped_ok.execution.activation == llama_ssd::expert_activation::relu_sqr_clamp &&
        clamped_ok.execution.clamp == 16.0f && !clamped_ok.execution.post_norm);
    CHECK(llama_ssd::validate_experts(clamped_req, with_gate).refusal == refusal::layout);
    CHECK(llama_ssd::validate_experts(clamped_req, with_gate_up).refusal == refusal::layout);
    for (float bad : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        auto bad_clamped = clamped_req;
        bad_clamped.clamp = bad;
        CHECK(llama_ssd::validate_experts(bad_clamped, in).refusal == refusal::invalid_clamp);
    }
    comparisons += 10;
}

void layout_refusals() {
    fixture f;
    using member = const ggml_tensor * llama_ssd::expert_inputs::*;
    for (member field : {&llama_ssd::expert_inputs::up, &llama_ssd::expert_inputs::gate,
            &llama_ssd::expert_inputs::down}) {
        auto in = f.inputs(); in.*field = nullptr;
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    for (member field : {&llama_ssd::expert_inputs::gate_up, &llama_ssd::expert_inputs::gate_up_bias,
            &llama_ssd::expert_inputs::gate_input_bias, &llama_ssd::expert_inputs::up_bias,
            &llama_ssd::expert_inputs::gate_bias, &llama_ssd::expert_inputs::down_bias,
            &llama_ssd::expert_inputs::up_scale, &llama_ssd::expert_inputs::gate_scale,
            &llama_ssd::expert_inputs::down_scale}) {
        auto in = f.inputs(); in.*field = &f.up;
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    using flag = bool llama_ssd::expert_inputs::*;
    for (flag field : {&llama_ssd::expert_inputs::backend_available,
            &llama_ssd::expert_inputs::runtime_available, &llama_ssd::expert_inputs::gate_matches_model,
            &llama_ssd::expert_inputs::weight_before_ffn, &llama_ssd::expert_inputs::has_lora}) {
        auto in = f.inputs(); in.*field = !(in.*field);
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    for (int defect = 0; defect < 8; ++defect) {
        fixture bad;
        switch (defect) {
            case 0: bad.up.nb[1] *= 2; break;
            case 1: bad.gate.nb[1] *= 2; break;
            case 2: bad.down.nb[1] *= 2; break;
            case 3: bad.gate = tensor(GGML_TYPE_MXFP4, 256, 256, 4); break;
            case 4: bad.down = tensor(GGML_TYPE_MXFP4, 256, 256, 4); break;
            case 5: bad.down = tensor(GGML_TYPE_MXFP4, 512, 512, 4); break;
            case 6: bad.down = tensor(GGML_TYPE_MXFP4, 512, 256, 3); break;
            case 7: bad.up.ne[3] = bad.gate.ne[3] = 2; break;
        }
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, bad.inputs()));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, bad.inputs()));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, bad.inputs()));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, bad.inputs()));
    }
}

void quantization_contract() {
    const ggml_type types[] = {GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_BF16,
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_F16, GGML_TYPE_F32};
    for (ggml_type up : types) {
        for (ggml_type gate : types) {
            for (ggml_type down : types) {
                fixture f;
                f.up = tensor(up, 256, 512, 4);
                f.gate = tensor(gate, 256, 512, 4);
                f.down = tensor(down, 512, 256, 4);
                compare(LLM_ARCH_DEEPSEEK41, 7.0f, f.inputs());
                compare(LLM_ARCH_MUSE_SPARK, 7.0f, f.inputs());
                compare(LLM_ARCH_QWEN4EXP, 7.0f, f.inputs());
                compare(LLM_ARCH_QWEN35MOE, 7.0f, f.inputs());
            }
        }
    }
    // No process/layer-wide format restriction is added by model admission.
    // CUDA residency's separate, inherited cross-layer restriction is unchanged.
    fixture first, next;
    first.up = first.gate = tensor(GGML_TYPE_Q4_K, 256, 512, 4);
    first.down = tensor(GGML_TYPE_Q5_K, 512, 256, 4);
    next.up = next.gate = tensor(GGML_TYPE_Q8_0, 256, 512, 4);
    next.down = tensor(GGML_TYPE_Q4_K, 512, 256, 4);
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, first.inputs()));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, next.inputs()));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, first.inputs()));
}
llama_ssd::expert_refusal refusal_of(llm_arch arch, const llama_ssd::expert_inputs & in, float clamp = 7.0f) {
    llama_hparams hparams{};
    hparams.swiglu_clamp_exp[0] = clamp;
    return llama_ssd::validate_experts(llama_ssd::describe_experts(arch, hparams, 0), in).refusal;
}

// A single defect names itself, so a person sees the requirement their model missed.
void refusal_reasons() {
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    const auto good = f.inputs();
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, good) == refusal::none);
    CHECK(refusal_of(LLM_ARCH_QWEN3NEXT, good) == refusal::none);
    CHECK(refusal_of(LLM_ARCH_GPT2, good) == refusal::unsupported_model);
    auto in = good; in.backend_available = false;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::no_executor);
    in = good; in.runtime_available = false;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::no_executor);
    in = good; in.down = nullptr;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::layout);
    in = good; in.gate_up = &f.up;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::layout);
    CHECK(refusal_of(LLM_ARCH_QWEN3NEXT, in) == refusal::layout);
    in = good; in.up_bias = &f.up;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::extra_parameters);
    in = good; in.down_scale = &f.up;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::layout);
    in = good; in.weight_before_ffn = true;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::extra_parameters);
    in = good; in.has_lora = true;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::lora);
    in = good; in.gate_matches_model = false;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::incompatible_gate);
    // a decode ubatch of several rows (a draft to verify): the decode runs each row as one token
    in = good; in.n_tokens = 2;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::none);
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, good, 0.0f) == refusal::invalid_clamp);
    in = good; in.post_norm = nullptr;
    CHECK(refusal_of(LLM_ARCH_MUSE_SPARK, in) == refusal::missing_post_norm);
}

// DeepSeek-V4.1-Flash Q3_K_M as published: Q3_K up and gate, Q4_K down in most layers; Qwen3.8-Flash-Next UD-IQ1_S
// layer 18: IQ2_XXS up, IQ2_S gate, Q2_0 down. The model adds no type rule, so up and gate of different types pass
// admission: the executor that runs them checks their types.
void different_up_and_gate_types_pass_admission() {
    fixture f;
    f.up = f.gate = tensor(GGML_TYPE_Q3_K, 256, 512, 4);
    f.down = tensor(GGML_TYPE_Q4_K, 512, 256, 4);
    llama_hparams hparams{};
    hparams.swiglu_clamp_exp[0] = 7.0f;
    const auto qwen_next = llama_ssd::describe_experts(LLM_ARCH_QWEN3NEXT, hparams, 0);
    CHECK(llama_ssd::validate_experts(qwen_next, f.inputs()).accepted());
    const auto deepseek = llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK41, hparams, 0);
    CHECK(llama_ssd::validate_experts(deepseek, f.inputs()).accepted());
    f.gate = tensor(GGML_TYPE_Q4_K, 256, 512, 4);
    CHECK(llama_ssd::validate_experts(deepseek, f.inputs()).accepted());

    fixture qwen;
    qwen.up = tensor(GGML_TYPE_IQ2_XXS, 256, 512, 4);
    qwen.gate = tensor(GGML_TYPE_IQ2_S, 256, 512, 4);
    qwen.down = tensor(GGML_TYPE_Q2_0, 512, 256, 4);
    CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_QWEN4EXP, hparams, 0), qwen.inputs()).accepted());
}

void standard_silu_moe_admission() {
    using refusal = llama_ssd::expert_refusal;
    const llm_arch admitted[] = {
        LLM_ARCH_AFMOE,
        LLM_ARCH_ARCTIC,
        LLM_ARCH_BAILINGMOE,
        LLM_ARCH_BAILINGMOE2,
        LLM_ARCH_COHERE2MOE,
        LLM_ARCH_DBRX,
        LLM_ARCH_DEEPSEEK,
        LLM_ARCH_DEEPSEEK2,
        LLM_ARCH_DEEPSEEK2OCR,
        LLM_ARCH_DEEPSEEK32,
        LLM_ARCH_DOTS1,
        LLM_ARCH_DOTS3NOTE,
        LLM_ARCH_ERNIE4_5_MOE,
        LLM_ARCH_EXAONE_MOE,
        LLM_ARCH_FLINT,
        LLM_ARCH_GLM4_MOE,
        LLM_ARCH_GLM_DSA,
        LLM_ARCH_GRANITE,
        LLM_ARCH_GRANITE_HYBRID,
        LLM_ARCH_GRANITE_MOE,
        LLM_ARCH_GRANITE_SWA,
        LLM_ARCH_HUNYUAN_MOE,
        LLM_ARCH_HY_V3,
        LLM_ARCH_JAMBA,
        LLM_ARCH_KIMI_LINEAR,
        LLM_ARCH_KOLIBRI1,
        LLM_ARCH_LAGUNA,
        LLM_ARCH_LFM2MOE,
        LLM_ARCH_LLADA_MOE,
        LLM_ARCH_LLAMA,
        LLM_ARCH_MIMO2,
        LLM_ARCH_MINICPM,
        LLM_ARCH_MINICPM5_MOE,
        LLM_ARCH_MINIMAX_M2,
        LLM_ARCH_MISTRAL3,
        LLM_ARCH_MISTRAL4,
        LLM_ARCH_MISTRAL_LARGE4,
        LLM_ARCH_OLMOE,
        LLM_ARCH_PHIMOE,
        LLM_ARCH_QWEN2MOE,
        LLM_ARCH_QWEN35MOE,
        LLM_ARCH_QWEN3MOE,
        LLM_ARCH_QWEN3NEXT,
        LLM_ARCH_QWEN3VLMOE,
        LLM_ARCH_QWEN4EXP,
        LLM_ARCH_RND1,
        LLM_ARCH_ZAYA1,
    };
    fixture f;
    f.up = f.gate = tensor(GGML_TYPE_Q4_K, 256, 512, 8);
    f.down = tensor(GGML_TYPE_Q5_K, 512, 256, 8);
    auto base = f.inputs();
    base.post_norm = nullptr;
    base.post_norm_eps = 0.0f;
    const ggml_tensor gate_up = tensor(GGML_TYPE_Q4_K, 256, 1024, 8);
    const ggml_tensor scale = tensor(GGML_TYPE_F32, 8, 1, 1);

    llama_hparams empty_hparams{};
    llama_hparams moe_hparams{};
    moe_hparams.n_expert = 8;
    for (const llm_arch arch : admitted) {
        // Callers probing architecture support may pass zero-initialized hparams (n_expert == 0) or layer == -1.
        for (const auto & hp : {empty_hparams, moe_hparams}) {
            for (int layer : {-1, 0}) {
                const auto req = llama_ssd::describe_experts(arch, hp, layer);
                CHECK(req.quantization == llama_ssd::expert_quantization::executor_checked);
                CHECK(req.activation == llama_ssd::expert_activation::swiglu);
                CHECK(req.clamp == 0.0f && !req.finite_clamp && !req.require_post_norm);
                ++comparisons;
            }
        }
        const auto req = llama_ssd::describe_experts(arch, moe_hparams, 0);
        for (bool prefill : {false, true}) {
            auto in = base;
            in.prefill = prefill;
            in.n_tokens = prefill ? 16 : 1;
            const auto ok = llama_ssd::validate_experts(req, in);
            CHECK(ok.accepted() && ok.execution.activation == llama_ssd::expert_activation::swiglu &&
                !ok.execution.post_norm && ok.execution.routed_scale == 1.0f);
            ++comparisons;
        }
        auto fused_only = base;
        fused_only.up = nullptr;
        fused_only.gate = nullptr;
        fused_only.gate_up = &gate_up;
        const auto fused_res = llama_ssd::validate_experts(req, fused_only);
        CHECK(fused_res.accepted() && fused_res.execution.activation == llama_ssd::expert_activation::swiglu);
        ++comparisons;

        auto fused_extra = base;
        fused_extra.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, fused_extra).refusal == refusal::layout);

        auto fused_with_up = fused_only;
        fused_with_up.up = &f.up;
        CHECK(llama_ssd::validate_experts(req, fused_with_up).refusal == refusal::layout);

        auto fused_with_gate = fused_only;
        fused_with_gate.gate = &f.gate;
        CHECK(llama_ssd::validate_experts(req, fused_with_gate).refusal == refusal::layout);

        const ggml_tensor odd_gate_up = tensor(GGML_TYPE_Q4_K, 256, 1025, 8);
        auto fused_odd = fused_only;
        fused_odd.gate_up = &odd_gate_up;
        CHECK(llama_ssd::validate_experts(req, fused_odd).refusal == refusal::layout);

        ggml_tensor noncontig_gate_up = gate_up;
        noncontig_gate_up.nb[1] *= 2;
        auto fused_noncontig = fused_only;
        fused_noncontig.gate_up = &noncontig_gate_up;
        CHECK(llama_ssd::validate_experts(req, fused_noncontig).refusal == refusal::layout);

        const ggml_tensor bias = tensor(GGML_TYPE_F32, 1024, 8, 1);
        auto fused_biased = fused_only;
        fused_biased.gate_up_bias = &bias;
        CHECK(llama_ssd::validate_experts(req, fused_biased).refusal == refusal::extra_parameters);

        using member = const ggml_tensor * llama_ssd::expert_inputs::*;
        for (member field : {&llama_ssd::expert_inputs::up_scale, &llama_ssd::expert_inputs::gate_scale,
                &llama_ssd::expert_inputs::down_scale}) {
            auto scaled = base;
            scaled.*field = &scale;
            CHECK(llama_ssd::validate_experts(req, scaled).accepted());
        }
        const ggml_tensor wrong_len_scale = tensor(GGML_TYPE_F32, 7, 1, 1);
        auto bad_scale = base;
        bad_scale.down_scale = &wrong_len_scale;
        CHECK(llama_ssd::validate_experts(req, bad_scale).refusal == refusal::layout);
        auto wrong_gate = base;
        wrong_gate.gate_matches_model = false;
        CHECK(llama_ssd::validate_experts(req, wrong_gate).refusal == refusal::incompatible_gate);
    }

    // Unsupported activations, non-standard routing/tensor contracts, and embedding/dense-only archs
    // remain explicitly refused.
    const llm_arch excluded[] = {
        LLM_ARCH_BERT,
        LLM_ARCH_NOMIC_BERT_MOE,
        LLM_ARCH_NEMOTRON_H,
        LLM_ARCH_LFM2,
        LLM_ARCH_PHI3,
        LLM_ARCH_LLAMA_EMBED,
        LLM_ARCH_GPT2,
    };
    for (const llm_arch arch : excluded) {
        CHECK(llama_ssd::describe_experts(arch, moe_hparams, 0).activation == llama_ssd::expert_activation::unsupported);
        CHECK(refusal_of(arch, base) == refusal::unsupported_model);
        CHECK(refusal_of(arch, f.inputs()) == refusal::unsupported_model);
        ++comparisons;
    }
}

void optional_swiglu_clamp_admission() {
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    auto in = f.inputs();
    in.post_norm = nullptr;
    in.post_norm_eps = 0.0f;

    const std::pair<llm_arch, llama_ssd::expert_activation> clamp_archs[] = {
        { LLM_ARCH_HY_V4,       llama_ssd::expert_activation::swiglu_clamp },
        { LLM_ARCH_HY_V4_FLASH, llama_ssd::expert_activation::swiglu_clamp },
        { LLM_ARCH_GLM5_NEXT,   llama_ssd::expert_activation::swiglu_clamp },
        { LLM_ARCH_MAPLE,       llama_ssd::expert_activation::swiglu_clamp },
        { LLM_ARCH_DEEPSEEK4,   llama_ssd::expert_activation::swiglu_clamp },
        { LLM_ARCH_BAILINGMOE3, llama_ssd::expert_activation::swiglu_post_clamp },
        { LLM_ARCH_STEP35,      llama_ssd::expert_activation::swiglu_post_clamp },
    };
    for (const auto & [arch, clamped_act] : clamp_archs) {
        llama_hparams unclamped{};
        const auto probe_req = llama_ssd::describe_experts(arch, unclamped, -1);
        CHECK(probe_req.activation == llama_ssd::expert_activation::swiglu && !probe_req.finite_clamp);
        const auto layer_unclamped = llama_ssd::validate_experts(llama_ssd::describe_experts(arch, unclamped, 0), in);
        CHECK(layer_unclamped.accepted() && layer_unclamped.execution.activation == llama_ssd::expert_activation::swiglu &&
            layer_unclamped.execution.clamp == 0.0f);

        llama_hparams clamped{};
        clamped.swiglu_clamp_exp[0] = 7.0f;
        const auto layer_clamped = llama_ssd::validate_experts(llama_ssd::describe_experts(arch, clamped, 0), in);
        CHECK(layer_clamped.accepted() && layer_clamped.execution.activation == clamped_act &&
            layer_clamped.execution.clamp == 7.0f);

        for (float bad : {INFINITY, -INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
            llama_hparams invalid{};
            invalid.swiglu_clamp_exp[0] = bad;
            CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(arch, invalid, 0), in).refusal == refusal::invalid_clamp);
        }
        comparisons += 6;
    }

    // DeepSeek-V4 hash-routed layers bypass build_moe_ffn() and stay refused for SSD execution.
    llama_hparams hashed{};
    hashed.dsv4_hash_layer_count = 1;
    hashed.swiglu_clamp_exp[0] = 7.0f;
    CHECK(llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK4, hashed, -1).activation == llama_ssd::expert_activation::unsupported);
    CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK4, hashed, 0), in).refusal == refusal::unsupported_model);
    CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK4, hashed, 1), in).refusal == refusal::unsupported_model);
    comparisons += 3;
}

void geglu_and_reglu_admission() {
    using act = llama_ssd::expert_activation;
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    auto base = f.inputs();
    base.post_norm = nullptr;
    base.post_norm_eps = 0.0f;
    const ggml_tensor scale = tensor(GGML_TYPE_F32, f.up.ne[2], 1, 1);
    const ggml_tensor gate_up = tensor(f.up.type, f.up.ne[0], f.up.ne[1] * 2, f.up.ne[2]);
    const llama_hparams hparams{};

    const std::pair<llm_arch, act> cases[] = {
        { LLM_ARCH_GEMMA4, act::geglu },
        { LLM_ARCH_GROK, act::geglu },
        { LLM_ARCH_SMALLTHINKER, act::reglu },
    };
    for (const auto & [arch, expected] : cases) {
        const auto req = llama_ssd::describe_experts(arch, hparams, 0);
        CHECK(req.activation == expected && !req.finite_clamp && !req.require_post_norm);
        const auto separate = llama_ssd::validate_experts(req, base);
        CHECK(separate.accepted() && separate.execution.activation == expected);

        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        const auto merged_out = llama_ssd::validate_experts(req, merged);
        CHECK(merged_out.accepted() && merged_out.execution.activation == expected);

        auto scaled = merged;
        scaled.down_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, scaled).accepted());
        auto merged_gate_scale = merged;
        merged_gate_scale.gate_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, merged_gate_scale).refusal == refusal::layout);

        auto wrong_gate = base;
        wrong_gate.gate_matches_model = false;
        CHECK(llama_ssd::validate_experts(req, wrong_gate).refusal == refusal::incompatible_gate);
        comparisons += 5;
    }
}

void minimax_m3_and_inkling2_admission() {
    using act = llama_ssd::expert_activation;
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    auto base = f.inputs();
    base.post_norm = nullptr;
    base.post_norm_eps = 0.0f;
    const ggml_tensor bias = tensor(GGML_TYPE_F32, f.up.ne[0], f.up.ne[2], 1);
    const ggml_tensor scale = tensor(GGML_TYPE_F32, f.up.ne[2], 1, 1);
    const ggml_tensor gate_up = tensor(f.up.type, f.up.ne[0], f.up.ne[1] * 2, f.up.ne[2]);
    const ggml_tensor odd_gate_up = tensor(f.up.type, f.up.ne[0], f.up.ne[1] * 2 + 1, f.up.ne[2]);

    {
        llama_hparams m3{};
        m3.n_layer = 3;
        m3.n_layer_dense_lead = 1;
        m3.n_ff_exp = 256;
        m3.n_ff_exp_arr[0] = 256;
        m3.n_ff_exp_arr[1] = 512;
        m3.n_ff_exp_arr[2] = 512;
        const auto probe = llama_ssd::describe_experts(LLM_ARCH_MINIMAX_M3, m3, -1);
        const auto req = llama_ssd::describe_experts(LLM_ARCH_MINIMAX_M3, m3, 1);
        CHECK(probe.activation == act::swiglu_oai_moe && probe.clamp == 7.0f && probe.finite_clamp && !probe.require_post_norm);
        CHECK(req.activation == act::swiglu_oai_moe && req.clamp == 7.0f && req.finite_clamp && !req.require_post_norm);
        const auto separate = llama_ssd::validate_experts(req, base);
        CHECK(separate.accepted() && separate.execution.activation == act::swiglu_oai_moe && separate.execution.clamp == 7.0f);

        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        const auto merged_out = llama_ssd::validate_experts(req, merged);
        CHECK(merged_out.accepted() && merged_out.execution.activation == act::swiglu_oai_moe && merged_out.execution.clamp == 7.0f);

        auto wrong_gate = base;
        wrong_gate.gate_matches_model = false;
        CHECK(llama_ssd::validate_experts(req, wrong_gate).refusal == refusal::incompatible_gate);

        auto biased = base;
        biased.down_bias = &bias;
        CHECK(llama_ssd::validate_experts(req, biased).refusal == refusal::extra_parameters);

        auto scaled = base;
        scaled.down_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, scaled).accepted());

        for (float bad : {0.0f, 1e-7f, -7.0f, INFINITY, -INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
            auto bad_req = req;
            bad_req.clamp = bad;
            CHECK(llama_ssd::validate_experts(bad_req, base).refusal == refusal::invalid_clamp);
        }

        llama_hparams nonuniform = m3;
        nonuniform.n_ff_exp_arr[2] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MINIMAX_M3, nonuniform, -1).activation == act::unsupported);
        CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_MINIMAX_M3, nonuniform, 1), base).refusal ==
            refusal::unsupported_model);
        comparisons += 15;
    }

    for (llm_arch arch : { LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP }) {
        llama_hparams ink{};
        ink.n_layer = 4;
        ink.n_ff_exp = 512;
        for (uint32_t il = 0; il < ink.n_layer; ++il) { ink.n_ff_exp_arr[il] = 512; }
        const auto probe = llama_ssd::describe_experts(arch, ink, -1);
        const auto req = llama_ssd::describe_experts(arch, ink, 0);
        CHECK(probe.activation == act::situ && !probe.finite_clamp && !probe.require_post_norm);
        CHECK(req.activation == act::situ && !req.finite_clamp && !req.require_post_norm);

        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        const auto merged_out = llama_ssd::validate_experts(req, merged);
        CHECK(merged_out.accepted() && merged_out.execution.activation == act::situ);

        const auto separate = llama_ssd::validate_experts(req, base);
        CHECK(separate.accepted() && separate.execution.activation == act::situ);

        auto odd = merged;
        odd.gate_up = &odd_gate_up;
        CHECK(llama_ssd::validate_experts(req, odd).refusal == refusal::layout);

        auto wrong_gate = merged;
        wrong_gate.gate_matches_model = false;
        CHECK(llama_ssd::validate_experts(req, wrong_gate).refusal == refusal::incompatible_gate);

        auto biased = merged;
        biased.gate_up_bias = &bias;
        CHECK(llama_ssd::validate_experts(req, biased).refusal == refusal::extra_parameters);

        auto scaled = merged;
        scaled.up_scale = &scale;
        scaled.down_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, scaled).accepted());
        auto bad_merged_gate_scale = merged;
        bad_merged_gate_scale.gate_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, bad_merged_gate_scale).refusal == refusal::layout);

        llama_hparams nonuniform = ink;
        nonuniform.n_ff_exp_arr[1] = 1024;
        CHECK(llama_ssd::describe_experts(arch, nonuniform, -1).activation == act::unsupported);
        CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(arch, nonuniform, 0), merged).refusal ==
            refusal::unsupported_model);
        comparisons += 10;
    }
}

void batch6_and_openai_moe_admission() {
    using act = llama_ssd::expert_activation;
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    auto base = f.inputs();
    base.post_norm = nullptr;
    base.post_norm_eps = 0.0f;
    const ggml_tensor router_bias = tensor(GGML_TYPE_F32, f.up.ne[2], 1, 1);
    const ggml_tensor hidden_bias = tensor(GGML_TYPE_F32, f.up.ne[1], f.up.ne[2], 1);
    const ggml_tensor latent_bias = tensor(GGML_TYPE_F32, f.down.ne[1], f.down.ne[2], 1);
    const ggml_tensor scale = tensor(GGML_TYPE_F32, f.up.ne[2], 1, 1);
    const ggml_tensor gate_up = tensor(f.up.type, f.up.ne[0], f.up.ne[1] * 2, f.up.ne[2]);

    // maion-coder: interleaved routed layers with latent MoE width and uniform n_ff_exp_arr across MoE blocks.
    {
        const llama_hparams empty{};
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MAION_CODER, empty, -1).activation == act::swiglu);

        llama_hparams mc{};
        mc.n_layer = 4;
        mc.n_moe_layer_step = 2;
        mc.moe_latent_size = 128;
        mc.n_ff_exp = 512;
        mc.n_ff_exp_arr[0] = 256; // dense layer entry ignored
        mc.n_ff_exp_arr[1] = 512;
        mc.n_ff_exp_arr[2] = 128; // dense layer entry ignored
        mc.n_ff_exp_arr[3] = 512;
        const auto probe = llama_ssd::describe_experts(LLM_ARCH_MAION_CODER, mc, -1);
        const auto req = llama_ssd::describe_experts(LLM_ARCH_MAION_CODER, mc, 1);
        CHECK(probe.activation == act::swiglu && req.activation == act::swiglu && !req.require_expert_bias);

        fixture latent_fix;
        latent_fix.up = latent_fix.gate = tensor(GGML_TYPE_MXFP4, 128, 512, 4);
        latent_fix.down = tensor(GGML_TYPE_MXFP4, 512, 128, 4);
        auto in = latent_fix.inputs();
        in.n_embd = 128;
        in.post_norm = nullptr;
        in.post_norm_eps = 0.0f;
        const auto ok = llama_ssd::validate_experts(req, in);
        CHECK(ok.accepted() && ok.execution.activation == act::swiglu && !ok.execution.expert_bias);

        auto wrong_embd = in;
        wrong_embd.n_embd = 256;
        CHECK(llama_ssd::validate_experts(req, wrong_embd).refusal == refusal::layout);

        auto biased = in;
        biased.up_bias = &hidden_bias;
        CHECK(llama_ssd::validate_experts(req, biased).refusal == refusal::extra_parameters);

        auto scaled = in;
        scaled.down_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, scaled).accepted());

        llama_hparams nonuniform = mc;
        nonuniform.n_ff_exp_arr[3] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MAION_CODER, nonuniform, -1).activation == act::unsupported);
        CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_MAION_CODER, nonuniform, 1), in).refusal ==
            refusal::unsupported_model);

        llama_hparams zero_step = mc;
        zero_step.n_moe_layer_step = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MAION_CODER, zero_step, -1).activation == act::unsupported);
        comparisons += 9;
    }

    // beam: dense leading blocks skipped, uniform n_ff_exp_arr across routed blocks.
    {
        llama_hparams bm{};
        bm.n_layer = 3;
        bm.n_layer_dense_lead = 1;
        bm.n_ff_exp = 256;
        bm.n_ff_exp_arr[0] = 256; // dense lead ignored
        bm.n_ff_exp_arr[1] = 512;
        bm.n_ff_exp_arr[2] = 512;
        const auto req = llama_ssd::describe_experts(LLM_ARCH_BEAM, bm, 1);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_BEAM, bm, -1).activation == act::swiglu);
        CHECK(llama_ssd::validate_experts(req, base).accepted());

        auto biased = base;
        biased.down_bias = &latent_bias;
        CHECK(llama_ssd::validate_experts(req, biased).refusal == refusal::extra_parameters);

        auto scaled = base;
        scaled.gate_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, scaled).accepted());

        llama_hparams nonuniform = bm;
        nonuniform.n_ff_exp_arr[2] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_BEAM, nonuniform, -1).activation == act::unsupported);
        CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_BEAM, nonuniform, 1), base).refusal ==
            refusal::unsupported_model);
        comparisons += 6;
    }

    // flint, maple, and kolibri1 keep biases and scales refused.
    for (llm_arch arch : { LLM_ARCH_FLINT, LLM_ARCH_MAPLE, LLM_ARCH_KOLIBRI1 }) {
        const auto req = llama_ssd::describe_experts(arch, llama_hparams{}, 0);
        auto biased = base;
        biased.gate_bias = &hidden_bias;
        CHECK(llama_ssd::validate_experts(req, biased).refusal == refusal::extra_parameters);
        auto rbiased = base;
        rbiased.gate_input_bias = &router_bias;
        CHECK(llama_ssd::validate_experts(req, rbiased).refusal == refusal::extra_parameters);
        auto scaled = base;
        scaled.up_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, scaled).accepted());
        comparisons += 3;
    }

    // openai-moe (gpt-oss): SwiGLU-OAI MoE with separate weights and required floating-point per-expert biases.
    {
        const llama_hparams hp{};
        const auto probe = llama_ssd::describe_experts(LLM_ARCH_OPENAI_MOE, hp, -1);
        const auto req = llama_ssd::describe_experts(LLM_ARCH_OPENAI_MOE, hp, 0);
        CHECK(probe.activation == act::swiglu_oai_moe && probe.clamp == 7.0f && probe.finite_clamp &&
            !probe.require_post_norm && probe.require_expert_bias && !probe.allow_merged_gate_up);
        CHECK(req.activation == act::swiglu_oai_moe && req.require_expert_bias && !req.allow_merged_gate_up);

        for (ggml_type bias_type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            const ggml_tensor up_b = tensor(bias_type, f.up.ne[1], f.up.ne[2], 1);
            const ggml_tensor gate_b = tensor(bias_type, f.gate.ne[1], f.gate.ne[2], 1);
            const ggml_tensor down_b = tensor(bias_type, f.down.ne[1], f.down.ne[2], 1);
            auto in = base;
            in.gate_input_bias = &router_bias;
            in.up_bias = &up_b;
            in.gate_bias = &gate_b;
            in.down_bias = &down_b;
            for (bool prefill : { false, true }) {
                in.prefill = prefill;
                in.n_tokens = prefill ? 16 : 1;
                const auto ok = llama_ssd::validate_experts(req, in);
                CHECK(ok.accepted() && ok.execution.activation == act::swiglu_oai_moe &&
                    ok.execution.clamp == 7.0f && ok.execution.expert_bias);
                ++comparisons;
            }
            in.gate_input_bias = nullptr;
            CHECK(llama_ssd::validate_experts(req, in).accepted());
            ++comparisons;
        }

        auto biased_ok = base;
        biased_ok.gate_input_bias = &router_bias;
        biased_ok.up_bias = &hidden_bias;
        biased_ok.gate_bias = &hidden_bias;
        biased_ok.down_bias = &latent_bias;

        using member = const ggml_tensor * llama_ssd::expert_inputs::*;
        for (member field : { &llama_ssd::expert_inputs::up_bias, &llama_ssd::expert_inputs::gate_bias,
                &llama_ssd::expert_inputs::down_bias }) {
            auto missing = biased_ok;
            missing.*field = nullptr;
            CHECK(llama_ssd::validate_experts(req, missing).refusal == refusal::layout);
            ++comparisons;
        }

        auto bad_shape = biased_ok;
        bad_shape.up_bias = &latent_bias;
        CHECK(llama_ssd::validate_experts(req, bad_shape).refusal == refusal::layout);

        const ggml_tensor q8_bias = tensor(GGML_TYPE_Q8_0, f.up.ne[1], f.up.ne[2], 1);
        auto bad_type = biased_ok;
        bad_type.gate_bias = &q8_bias;
        CHECK(llama_ssd::validate_experts(req, bad_type).refusal == refusal::layout);

        ggml_tensor noncontig_bias = latent_bias;
        noncontig_bias.nb[1] *= 2;
        auto bad_stride = biased_ok;
        bad_stride.down_bias = &noncontig_bias;
        CHECK(llama_ssd::validate_experts(req, bad_stride).refusal == refusal::layout);

        // Interleaved merged gate_up weights stay refused for openai-moe.
        auto merged = biased_ok;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, merged).refusal == refusal::layout);

        {
            auto extra = biased_ok;
            extra.gate_up_bias = &scale;
            CHECK(llama_ssd::validate_experts(req, extra).refusal == refusal::extra_parameters);
            ++comparisons;
        }
        for (member field : { &llama_ssd::expert_inputs::up_scale,
                &llama_ssd::expert_inputs::gate_scale, &llama_ssd::expert_inputs::down_scale }) {
            auto scaled = biased_ok;
            scaled.*field = &scale;
            CHECK(llama_ssd::validate_experts(req, scaled).accepted());
            ++comparisons;
        }

        auto wrong_gate = biased_ok;
        wrong_gate.gate_matches_model = false;
        CHECK(llama_ssd::validate_experts(req, wrong_gate).refusal == refusal::incompatible_gate);

        auto before = biased_ok;
        before.weight_before_ffn = true;
        CHECK(llama_ssd::validate_experts(req, before).refusal == refusal::extra_parameters);

        auto lora = biased_ok;
        lora.has_lora = true;
        CHECK(llama_ssd::validate_experts(req, lora).refusal == refusal::lora);
        comparisons += 9;
    }
}

void round8_llama4_and_batch7_admission() {
    using act = llama_ssd::expert_activation;
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    auto base = f.inputs();
    base.post_norm = nullptr;
    base.post_norm_eps = 0.0f;
    const ggml_tensor hidden_bias = tensor(GGML_TYPE_F32, f.up.ne[1], f.up.ne[2], 1);
    const ggml_tensor latent_bias = tensor(GGML_TYPE_F32, f.down.ne[1], f.down.ne[2], 1);
    const ggml_tensor scale = tensor(GGML_TYPE_F32, f.up.ne[2], 1, 1);
    const ggml_tensor gate_up = tensor(f.up.type, f.up.ne[0], f.up.ne[1] * 2, f.up.ne[2]);

    // llama4: interleaved routed layers matching (layer + 1) % n_moe_layer_step == 0 and weight_before_ffn allowed.
    {
        const llama_hparams empty{};
        const auto empty_probe = llama_ssd::describe_experts(LLM_ARCH_LLAMA4, empty, -1);
        CHECK(empty_probe.activation == act::swiglu && empty_probe.allow_weight_before_ffn);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, empty, 0).activation == act::unsupported);

        llama_hparams maverick{};
        maverick.n_layer = 4;
        maverick.n_moe_layer_step = 2;
        maverick.n_expert = 128;
        maverick.n_expert_used = 1;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, maverick, -1).activation == act::swiglu);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, maverick, 0).activation == act::unsupported);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, maverick, 1).activation == act::swiglu);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, maverick, 2).activation == act::unsupported);
        const auto req = llama_ssd::describe_experts(LLM_ARCH_LLAMA4, maverick, 3);
        CHECK(req.activation == act::swiglu && req.allow_weight_before_ffn && !req.require_expert_bias);

        auto pre_w = base;
        pre_w.weight_before_ffn = true;
        for (bool prefill : { false, true }) {
            pre_w.prefill = prefill;
            pre_w.n_tokens = prefill ? 16 : 1;
            const auto ok = llama_ssd::validate_experts(req, pre_w);
            CHECK(ok.accepted() && ok.execution.activation == act::swiglu && ok.execution.weight_before_ffn);
            ++comparisons;
        }

        // Combined weight_before_ffn with expert bias or post_norm is refused even if requirements allow both.
        auto combo_req = req;
        combo_req.require_expert_bias = true;
        auto biased_pre = pre_w;
        biased_pre.up_bias = &hidden_bias;
        biased_pre.gate_bias = &hidden_bias;
        biased_pre.down_bias = &latent_bias;
        CHECK(llama_ssd::validate_experts(combo_req, biased_pre).refusal == refusal::extra_parameters);

        const ggml_tensor post_norm_t = tensor(GGML_TYPE_F32, f.down.ne[1], 1, 1);
        auto norm_pre = pre_w;
        norm_pre.post_norm = &post_norm_t;
        norm_pre.post_norm_eps = 1e-5f;
        CHECK(llama_ssd::validate_experts(req, norm_pre).refusal == refusal::extra_parameters);

        llama_hparams scout = maverick;
        scout.n_moe_layer_step = 1;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, scout, 0).activation == act::swiglu);

        llama_hparams zero_step = maverick;
        zero_step.n_moe_layer_step = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, zero_step, -1).activation == act::unsupported);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_LLAMA4, zero_step, 1).activation == act::unsupported);
        comparisons += 12;
    }

    // granite_swa: merged or separate experts, uniform n_ff when n_ff_exp == 0, weight_before_ffn refused.
    {
        llama_hparams gs{};
        gs.n_layer = 2;
        gs.n_expert = 8;
        gs.n_expert_used = 2;
        gs.n_ff_exp = 0;
        gs.n_ff_arr[0] = 512;
        gs.n_ff_arr[1] = 512;
        const auto req = llama_ssd::describe_experts(LLM_ARCH_GRANITE_SWA, gs, 0);
        CHECK(req.activation == act::swiglu && req.allow_merged_gate_up && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::validate_experts(req, base).accepted());
        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, merged).accepted());
        auto pre_w = base;
        pre_w.weight_before_ffn = true;
        CHECK(llama_ssd::validate_experts(req, pre_w).refusal == refusal::extra_parameters);
        gs.n_ff_arr[1] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_GRANITE_SWA, gs, -1).activation == act::unsupported);
        comparisons += 5;
    }

    // laguna and zaya1: standard SwiGLU with weight_before_ffn, biases, and scales refused.
    for (llm_arch arch : { LLM_ARCH_LAGUNA, LLM_ARCH_ZAYA1 }) {
        const auto req = llama_ssd::describe_experts(arch, llama_hparams{}, 0);
        CHECK(req.activation == act::swiglu && !req.allow_weight_before_ffn);
        auto in = base;
        if (arch == LLM_ARCH_ZAYA1) {
            in.up = nullptr;
            in.gate = nullptr;
            in.gate_up = &gate_up;
        }
        CHECK(llama_ssd::validate_experts(req, in).accepted());
        auto pre_w = in;
        pre_w.weight_before_ffn = true;
        CHECK(llama_ssd::validate_experts(req, pre_w).refusal == refusal::extra_parameters);
        auto scaled = in;
        scaled.up_scale = &scale;
        CHECK(llama_ssd::validate_experts(req, scaled).accepted());
        comparisons += 4;
    }

    // k2-horizon: dense lead ignored, uniform n_ff_exp_arr required across routed blocks.
    {
        llama_hparams k2{};
        k2.n_layer = 3;
        k2.n_layer_dense_lead = 1;
        k2.n_expert = 8;
        k2.n_expert_used = 2;
        k2.n_ff_exp_arr[0] = 256;
        k2.n_ff_exp_arr[1] = 512;
        k2.n_ff_exp_arr[2] = 512;
        const auto req = llama_ssd::describe_experts(LLM_ARCH_K2_HORIZON, k2, 1);
        CHECK(req.activation == act::swiglu && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::validate_experts(req, base).accepted());
        auto pre_w = base;
        pre_w.weight_before_ffn = true;
        CHECK(llama_ssd::validate_experts(req, pre_w).refusal == refusal::extra_parameters);
        k2.n_ff_exp_arr[2] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_K2_HORIZON, k2, -1).activation == act::unsupported);
        comparisons += 4;
    }

    // mellum: explicit n_ff_exp or exact n_ff / n_expert_used fallback; zero expert counts rejected.
    {
        llama_hparams ml{};
        ml.n_layer = 2;
        ml.n_expert = 8;
        ml.n_expert_used = 2;
        ml.n_ff_exp = 0;
        ml.n_ff_arr[0] = 1024;
        ml.n_ff_arr[1] = 1024;
        const auto req = llama_ssd::describe_experts(LLM_ARCH_MELLUM, ml, 0);
        CHECK(req.activation == act::swiglu && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::validate_experts(req, base).accepted());
        auto pre_w = base;
        pre_w.weight_before_ffn = true;
        CHECK(llama_ssd::validate_experts(req, pre_w).refusal == refusal::extra_parameters);

        llama_hparams indivisible = ml;
        indivisible.n_expert_used = 3;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MELLUM, indivisible, -1).activation == act::unsupported);

        llama_hparams explicit_ff = indivisible;
        explicit_ff.n_ff_exp = 512;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MELLUM, explicit_ff, -1).activation == act::swiglu);

        llama_hparams no_exp = ml;
        no_exp.n_expert = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MELLUM, no_exp, -1).activation == act::unsupported);

        llama_hparams no_used = ml;
        no_used.n_expert_used = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MELLUM, no_used, -1).activation == act::unsupported);
        comparisons += 7;
    }
}

void round9_grovemoe_and_batch8_admission() {
    using act = llama_ssd::expert_activation;
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    auto base = f.inputs();
    base.post_norm = nullptr;
    base.post_norm_eps = 0.0f;
    const ggml_tensor gate_up = tensor(f.up.type, f.up.ne[0], f.up.ne[1] * 2, f.up.ne[2]);
    const ggml_tensor router_bias = tensor(GGML_TYPE_F32, f.up.ne[2], 1, 1);

    // metis16: looped physical layers (n_layer / metis_n_pass), merged latent-width SwiGLU experts.
    {
        const auto empty_probe = llama_ssd::describe_experts(LLM_ARCH_METIS16, llama_hparams{}, -1);
        CHECK(empty_probe.activation == act::swiglu && empty_probe.allow_merged_gate_up);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_METIS16, llama_hparams{}, 0).activation == act::unsupported);

        llama_hparams metis{};
        metis.n_layer = 6;
        metis.metis_n_pass = 2;
        metis.moe_latent_size = 128;
        metis.n_ff_exp = 256;
        metis.n_ff_exp_arr[0] = 256;
        metis.n_ff_exp_arr[1] = 256;
        metis.n_ff_exp_arr[2] = 256;
        // Virtual layer entries beyond metis_n_layer_phys (3) are ignored.
        metis.n_ff_exp_arr[3] = 512;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_METIS16, metis, -1).activation == act::swiglu);
        const auto req = llama_ssd::describe_experts(LLM_ARCH_METIS16, metis, 2);
        CHECK(req.activation == act::swiglu && req.allow_merged_gate_up && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_METIS16, metis, 3).activation == act::unsupported);

        const ggml_tensor latent_gate_up = tensor(f.up.type, 128, 512, f.up.ne[2]);
        const ggml_tensor latent_down = tensor(f.down.type, 256, 128, f.down.ne[2]);
        auto in = base;
        in.n_embd = 128;
        in.up = nullptr;
        in.gate = nullptr;
        in.gate_up = &latent_gate_up;
        in.down = &latent_down;
        in.gate_input_bias = nullptr; // router bias is applied manually outside build_moe_ffn
        CHECK(llama_ssd::validate_experts(req, in).accepted());

        auto wrong_latent = in;
        wrong_latent.n_embd = f.up.ne[0];
        CHECK(llama_ssd::validate_experts(req, wrong_latent).refusal == refusal::layout);

        auto in_router_bias = in;
        in_router_bias.gate_input_bias = &router_bias;
        CHECK(llama_ssd::validate_experts(req, in_router_bias).refusal == refusal::extra_parameters);

        llama_hparams bad_div = metis;
        bad_div.n_layer = 5;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_METIS16, bad_div, -1).activation == act::unsupported);

        llama_hparams zero_pass = metis;
        zero_pass.metis_n_pass = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_METIS16, zero_pass, -1).activation == act::unsupported);

        llama_hparams zero_latent = metis;
        zero_latent.moe_latent_size = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_METIS16, zero_latent, -1).activation == act::unsupported);

        llama_hparams nonuniform = metis;
        nonuniform.n_ff_exp_arr[1] = 512;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_METIS16, nonuniform, -1).activation == act::unsupported);
        comparisons += 12;
    }

    // clover_moe: all layers SwiGLU, split or merged gate_up, uniform n_ff_exp_arr required.
    {
        llama_hparams clover{};
        clover.n_layer = 2;
        clover.n_ff_exp = 512;
        clover.n_ff_exp_arr[0] = 512;
        clover.n_ff_exp_arr[1] = 512;
        const auto req = llama_ssd::describe_experts(LLM_ARCH_CLOVER_MOE, clover, 0);
        CHECK(req.activation == act::swiglu && req.allow_merged_gate_up && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::validate_experts(req, base).accepted());
        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, merged).accepted());
        clover.n_ff_exp_arr[1] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_CLOVER_MOE, clover, -1).activation == act::unsupported);
        comparisons += 4;
    }

    // minimax-01: separate gated SwiGLU projections only, uniform n_ff_arr; ungated (null gate) refused.
    {
        llama_hparams mm{};
        mm.n_layer = 2;
        mm.n_ff_arr[0] = 512;
        mm.n_ff_arr[1] = 512;
        const auto req = llama_ssd::describe_experts(LLM_ARCH_MINIMAX_01, mm, 0);
        CHECK(req.activation == act::swiglu && !req.allow_merged_gate_up && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::validate_experts(req, base).accepted());
        auto ungated = base;
        ungated.gate = nullptr;
        CHECK(llama_ssd::validate_experts(req, ungated).refusal == refusal::layout);
        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, merged).refusal == refusal::layout);
        mm.n_ff_arr[1] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_MINIMAX_01, mm, -1).activation == act::unsupported);
        comparisons += 5;
    }

    // raon1: dense lead, separate SiTU experts, finite positive situ_beta and situ_linear_beta, uniform n_ff_exp_arr.
    {
        CHECK(llama_ssd::describe_experts(LLM_ARCH_RAON1_MINI, llama_hparams{}, -1).activation == act::situ);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_RAON1_MINI, llama_hparams{}, 0).activation == act::unsupported);

        llama_hparams raon{};
        raon.n_layer = 3;
        raon.n_layer_dense_lead = 1;
        raon.n_ff_exp = 512;
        raon.n_ff_exp_arr[0] = 256;
        raon.n_ff_exp_arr[1] = 512;
        raon.n_ff_exp_arr[2] = 0; // falls back to n_ff_exp (512)
        raon.situ_beta = 4.0f;
        raon.situ_linear_beta = 8.0f;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_RAON1_MINI, raon, 0).activation == act::unsupported);
        const auto req = llama_ssd::describe_experts(LLM_ARCH_RAON1_MINI, raon, 1);
        CHECK(req.activation == act::situ && !req.allow_merged_gate_up && !req.allow_weight_before_ffn);
        const auto ok = llama_ssd::validate_experts(req, base);
        CHECK(ok.accepted() && ok.execution.activation == act::situ);
        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, merged).refusal == refusal::layout);

        for (float bad : { 0.0f, -1.0f, INFINITY, -INFINITY, std::numeric_limits<float>::quiet_NaN() }) {
            auto bad_beta = raon;
            bad_beta.situ_beta = bad;
            CHECK(llama_ssd::describe_experts(LLM_ARCH_RAON1_MINI, bad_beta, -1).activation == act::unsupported);
            auto bad_lb = raon;
            bad_lb.situ_linear_beta = bad;
            CHECK(llama_ssd::describe_experts(LLM_ARCH_RAON1_MINI, bad_lb, -1).activation == act::unsupported);
        }
        raon.n_ff_exp_arr[2] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_RAON1_MINI, raon, -1).activation == act::unsupported);
        comparisons += 17;
    }

    // xing4_0: dense lead, split or merged SwiGLU experts, uniform n_ff_exp_arr with zero-entry fallback.
    {
        llama_hparams xing{};
        xing.n_layer = 3;
        xing.n_layer_dense_lead = 1;
        xing.n_ff_exp = 512;
        xing.n_ff_exp_arr[0] = 256;
        xing.n_ff_exp_arr[1] = 512;
        xing.n_ff_exp_arr[2] = 0; // falls back to n_ff_exp (512)
        CHECK(llama_ssd::describe_experts(LLM_ARCH_XING4_0, xing, 0).activation == act::unsupported);
        const auto req = llama_ssd::describe_experts(LLM_ARCH_XING4_0, xing, 1);
        CHECK(req.activation == act::swiglu && req.allow_merged_gate_up && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::validate_experts(req, base).accepted());
        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, merged).accepted());
        xing.n_ff_exp_arr[2] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_XING4_0, xing, -1).activation == act::unsupported);
        comparisons += 5;
    }

    // grovemoe: primary separate ffn_{up,gate,down}_exps only (chexps stay resident), valid n_group_experts required.
    {
        llama_hparams grove{};
        grove.n_layer = 2;
        grove.n_expert = 8;
        grove.n_expert_used = 2;
        grove.n_group_experts = 4;
        grove.n_ff_exp = 512;
        const auto req = llama_ssd::describe_experts(LLM_ARCH_GROVEMOE, grove, 0);
        CHECK(req.activation == act::swiglu && !req.allow_merged_gate_up && !req.allow_weight_before_ffn);
        CHECK(llama_ssd::validate_experts(req, base).accepted());
        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, merged).refusal == refusal::layout);

        llama_hparams group_one = grove;
        group_one.n_group_experts = 1;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_GROVEMOE, group_one, 0).activation == act::swiglu);

        llama_hparams group_zero = grove;
        group_zero.n_group_experts = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_GROVEMOE, group_zero, -1).activation == act::unsupported);

        llama_hparams group_indiv = grove;
        group_indiv.n_group_experts = 3;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_GROVEMOE, group_indiv, -1).activation == act::unsupported);

        llama_hparams fallback = grove;
        fallback.n_ff_exp = 0;
        fallback.n_ff_arr[0] = 1024;
        fallback.n_ff_arr[1] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_GROVEMOE, fallback, 0).activation == act::swiglu);
        fallback.n_ff_arr[0] = 1023;
        fallback.n_ff_arr[1] = 1023;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_GROVEMOE, fallback, -1).activation == act::unsupported);
        comparisons += 8;
    }

    // nemochonk: ungated tanh-clamped ReLU^2 latent MoE with dense/pure-mixer layers skipped and optional MTP block.
    {
        llama_hparams nemo{};
        nemo.n_layer = 3;
        nemo.n_mtp = 1;
        nemo.moe_latent_size = 256;
        nemo.relu_clamp = 16.0f;
        nemo.n_ff_exp_arr[0] = 0;   // dense FFN layer
        nemo.n_ff_exp_arr[1] = 512; // routed MoE layer
        nemo.n_ff_exp_arr[2] = 0;   // pure-mixer layer
        nemo.n_ff_exp_arr[3] = 512; // MTP routed MoE layer

        const auto arch_req = llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, nemo, -1);
        CHECK(arch_req.activation == act::relu_sqr_clamp && arch_req.clamp == 16.0f &&
              arch_req.finite_clamp && !arch_req.require_post_norm &&
              !arch_req.allow_merged_gate_up && !arch_req.allow_weight_before_ffn);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, nemo, 0).activation == act::unsupported);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, nemo, 1).activation == act::relu_sqr_clamp);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, nemo, 2).activation == act::unsupported);
        CHECK(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, nemo, 3).activation == act::relu_sqr_clamp);

        auto ungated = base;
        ungated.gate = nullptr;
        const auto ok = llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, nemo, 1), ungated);
        CHECK(ok.accepted() && ok.execution.activation == act::relu_sqr_clamp && ok.execution.clamp == 16.0f);

        auto merged = base;
        merged.up = nullptr;
        merged.gate = nullptr;
        merged.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(arch_req, merged).refusal == refusal::layout);

        llama_hparams bad_latent = nemo;
        bad_latent.moe_latent_size = 0;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, bad_latent, -1).activation == act::unsupported);

        llama_hparams bad_clamp = nemo;
        bad_clamp.relu_clamp = 0.0f;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, bad_clamp, -1).activation == act::unsupported);

        llama_hparams nonuniform = nemo;
        nonuniform.n_ff_exp_arr[3] = 1024;
        CHECK(llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, nonuniform, -1).activation == act::unsupported);

        llama_hparams empty{};
        const auto empty_req = llama_ssd::describe_experts(LLM_ARCH_NEMOCHONK, empty, -1);
        CHECK(empty_req.activation == act::relu_sqr_clamp && empty_req.clamp == 16.0f);
        comparisons += 11;
    }
}
} // namespace

int main() {
    model_and_numeric_boundaries();
    qwen_experts(LLM_ARCH_QWEN4EXP, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2560, 640, 512);
    qwen_experts(LLM_ARCH_QWEN35MOE, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 2048, 512, 256);
    kimi_k3_quantized_experts(LLM_ARCH_KIMI_K3);
    kimi_k3_quantized_experts(LLM_ARCH_KIMI_K31);
    ungated_relu_sqr_admission();
    optional_swiglu_clamp_admission();
    geglu_and_reglu_admission();
    minimax_m3_and_inkling2_admission();
    batch6_and_openai_moe_admission();
    round8_llama4_and_batch7_admission();
    round9_grovemoe_and_batch8_admission();
    layout_refusals();
    quantization_contract();
    refusal_reasons();
    different_up_and_gate_types_pass_admission();
    standard_silu_moe_admission();
    std::printf("model adapter: %zu frozen acceptance/descriptor comparisons passed\n", comparisons);
}
