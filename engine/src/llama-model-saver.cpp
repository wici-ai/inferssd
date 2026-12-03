#include "llama-model-saver.h"

#include "ggml.h"
#include "gguf.h"

#include "llama-arch.h"
#include "llama.h"
#include "llama-hparams.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

bool llama_model_saver_supports_arch(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_T5:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_VLLM_DECISION2:
        case LLM_ARCH_INKLING2_LOOP:
            return false;
        default:
            return true;
    }
}

llama_model_saver::llama_model_saver(const struct llama_model * model) :
        gguf_ctx(gguf_init_empty()), gguf_ctx_owned(true), model(model), llm_kv(model->arch) {
    GGML_ASSERT(llama_model_saver_supports_arch(model->arch));
}

llama_model_saver::llama_model_saver(enum llm_arch arch, struct gguf_context * gguf_ctx) :
        gguf_ctx(gguf_ctx == nullptr ? gguf_init_empty() : gguf_ctx), gguf_ctx_owned(gguf_ctx == nullptr), model(nullptr), llm_kv(arch) {}

llama_model_saver::~llama_model_saver() {
    if (gguf_ctx_owned) {
        gguf_free(gguf_ctx);
    }
}

void llama_model_saver::add_kv(const enum llm_kv key, const uint32_t value) {
    gguf_set_val_u32(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const int32_t value) {
    gguf_set_val_i32(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const float value) {
    gguf_set_val_f32(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const bool value) {
    gguf_set_val_bool(gguf_ctx, llm_kv(key).c_str(), value);
}

void llama_model_saver::add_kv(const enum llm_kv key, const char * value) {
    gguf_set_val_str(gguf_ctx, llm_kv(key).c_str(), value);
}

[[noreturn]]
void llama_model_saver::add_kv(const enum llm_kv key, const char value) {
    GGML_UNUSED(key);
    GGML_UNUSED(value);
    GGML_ABORT("fatal error"); // this should never be called, only needed to make the template below compile
}

template <typename Container>
void llama_model_saver::add_kv(const enum llm_kv key, const Container & value, const bool per_layer) {
    GGML_ASSERT(model != nullptr || !per_layer);
    size_t n_values = value.size();
    if (per_layer) {
        const auto & hparams = model->hparams;
        n_values = model->arch == LLM_ARCH_METIS16 ? hparams.n_block() : hparams.n_weight_layers();
    }
    GGML_ASSERT(n_values <= value.size());

    if (n_values == 0) {
        return;
    }

    if (per_layer) {
        bool all_values_the_same = true;
        for (size_t i = 1; i < n_values; ++i) {
            if (value[i] != value[0]) {
                all_values_the_same = false;
                break;
            }
        }
        if (all_values_the_same) {
            add_kv(key, value[0]);
            return;
        }
    }

    if (std::is_same<typename Container::value_type, uint8_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_UINT8, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, int8_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_INT8, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, uint32_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_UINT32, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, int32_t>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_INT32, value.data(), n_values);
    } else if (std::is_same<typename Container::value_type, float>::value) {
        gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_FLOAT32, value.data(), n_values);
    } else if (std::is_same<Container, std::string>::value) {
        gguf_set_val_str(gguf_ctx, llm_kv(key).c_str(), reinterpret_cast<const char *>(value.data()));
    } else {
        GGML_ABORT("fatal error");
    }
}
// instantiate for external usage:
template void llama_model_saver::add_kv<std::vector<uint32_t>>(const enum llm_kv, const std::vector<uint32_t> &, const bool);

void llama_model_saver::add_kv(const enum llm_kv key, const std::vector<std::string> & value) {
    std::vector<const char *> tmp(value.size());
    for (size_t i = 0; i < value.size(); ++i) {
        tmp[i] = value[i].c_str();
    }
    gguf_set_arr_str(gguf_ctx, llm_kv(key).c_str(), tmp.data(), tmp.size());
}

void llama_model_saver::add_tensor(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return;
    }
    if (gguf_find_tensor(gguf_ctx, tensor->name) >= 0) {
        const std::string tensor_name = tensor->name;
        GGML_ASSERT(
            tensor_name == "rope_freqs.weight" || tensor_name == "rope_factors_long.weight" ||
            tensor_name == "rope_factors_short.weight"); // FIXME
        return;
    }
    gguf_add_tensor(gguf_ctx, tensor);
}

void llama_model_saver::add_kv_from_model() {
    const llama_hparams & hparams = model->hparams;
    const llama_vocab   & vocab   = model->vocab;

    const int32_t n_vocab = vocab.n_tokens();
    std::vector<std::string> tokens(n_vocab);
    std::vector<float>       scores(n_vocab);
    std::vector<int32_t>     token_types(n_vocab);

    if (vocab.get_type() != LLAMA_VOCAB_TYPE_NONE) {
        for (int32_t id = 0; id < n_vocab; ++id) {
            const llama_vocab::token_data & token_data = vocab.get_token_data(id);

            tokens[id] = token_data.text;
            scores[id] = token_data.score;

            // FIXME should this be treated as flags?
            switch(token_data.attr) {
                case LLAMA_TOKEN_ATTR_UNKNOWN:      token_types[id] = LLAMA_TOKEN_TYPE_UNKNOWN;      break;
                case LLAMA_TOKEN_ATTR_UNUSED:       token_types[id] = LLAMA_TOKEN_TYPE_UNUSED;       break;
                case LLAMA_TOKEN_ATTR_NORMAL:       token_types[id] = LLAMA_TOKEN_TYPE_NORMAL;       break;
                case LLAMA_TOKEN_ATTR_CONTROL:      token_types[id] = LLAMA_TOKEN_TYPE_CONTROL;      break;
                case LLAMA_TOKEN_ATTR_USER_DEFINED: token_types[id] = LLAMA_TOKEN_TYPE_USER_DEFINED; break;
                case LLAMA_TOKEN_ATTR_BYTE:         token_types[id] = LLAMA_TOKEN_TYPE_BYTE;         break;
                // case LLAMA_TOKEN_ATTR_NORMALIZED:   ???
                // case LLAMA_TOKEN_ATTR_LSTRIP:       ???
                // case LLAMA_TOKEN_ATTR_RSTRIP:       ???
                case LLAMA_TOKEN_ATTR_UNDEFINED:
                default:                            token_types[id] = LLAMA_TOKEN_TYPE_UNDEFINED;    break;
            }
        }
    }

    // add_kv(LLM_KV_GENERAL_TYPE,                      ???);
    add_kv(LLM_KV_GENERAL_ARCHITECTURE,              model->arch_name());
    // add_kv(LLM_KV_GENERAL_QUANTIZATION_VERSION,      ???);
    // add_kv(LLM_KV_GENERAL_ALIGNMENT,                 ???);
    // add_kv(LLM_KV_GENERAL_FILE_TYPE,                 ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_SEQUENCE,         ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_TOP_K,            ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_TOP_P,            ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_MIN_P,            ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_XTC_PROBABILITY,  ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_XTC_THRESHOLD,    ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_TEMP,             ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_PENALTY_LAST_N,   ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_PENALTY_REPEAT,   ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_MIROSTAT,         ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_MIROSTAT_TAU,     ???);
    // add_kv(LLM_KV_GENERAL_SAMPLING_MIROSTAT_ETA,     ???);
    add_kv(LLM_KV_GENERAL_NAME,                      model->name);
    // add_kv(LLM_KV_GENERAL_AUTHOR,                    ???);
    // add_kv(LLM_KV_GENERAL_VERSION,                   ???);
    // add_kv(LLM_KV_GENERAL_URL,                       ???);
    // add_kv(LLM_KV_GENERAL_DESCRIPTION,               ???);
    // add_kv(LLM_KV_GENERAL_LICENSE,                   ???);
    // add_kv(LLM_KV_GENERAL_SOURCE_URL,                ???);
    // add_kv(LLM_KV_GENERAL_SOURCE_HF_REPO,            ???);

    if (model->arch == LLM_ARCH_INKLING2) {
        add_kv(LLM_KV_VOCAB_SIZE,                     hparams.n_vocab_padded);
        add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,            hparams.n_vocab_unpadded);
        add_kv(LLM_KV_ATTENTION_QK_CLIP,              hparams.f_qk_clip);
        add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,      hparams.n_relative);
        add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,      hparams.n_relative_extent);
        add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,        hparams.f_relative_clip);
        add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,      hparams.n_log_scale_floor);
        add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,      hparams.f_log_scale_alpha);
        add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,            hparams.attn_res_block_size);
        add_kv(LLM_KV_ACTIVATION_SITU_BETA,           hparams.situ_beta);
        add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,    hparams.situ_linear_beta);
    } else {
        add_kv(LLM_KV_VOCAB_SIZE,                     vocab.n_tokens());
    }
    add_kv(LLM_KV_CONTEXT_LENGTH,                    hparams.n_ctx_train);
    add_kv(LLM_KV_EMBEDDING_LENGTH,                  hparams.n_embd);
    if (hparams.n_embd_out_impl > 0) {
        add_kv(LLM_KV_EMBEDDING_LENGTH_OUT,          hparams.n_embd_out_impl);
    }
    if (model->arch == LLM_ARCH_GEMMA_EMBEDDING2) {
        add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,    hparams.n_embd_per_layer);
    }
    add_kv(LLM_KV_BLOCK_COUNT, model->arch == LLM_ARCH_HRM_TEXT || model->arch == LLM_ARCH_METIS16
            ? hparams.n_layer : hparams.n_weight_layers());
    if (model->arch == LLM_ARCH_HRM_TEXT) {
        add_kv(LLM_KV_HRM_LAYERS_PER_STACK, hparams.n_hrm_layers_per_stack);
        add_kv(LLM_KV_HRM_H_CYCLES, hparams.n_hrm_h_cycles);
        add_kv(LLM_KV_HRM_L_CYCLES, hparams.n_hrm_l_cycles);
        add_kv(LLM_KV_HRM_PREFIX_LM, hparams.hrm_prefix_lm);
    }
    if (model->arch == LLM_ARCH_NANBEIGE) {
        add_kv(LLM_KV_NUM_LOOPS, hparams.num_loops);
        add_kv(LLM_KV_SKIP_LOOP_FINAL_NORM, hparams.skip_loop_final_norm);
    }
    if (model->arch == LLM_ARCH_METIS16) {
        add_kv(LLM_KV_METIS_PASS_COUNT,               hparams.metis_n_pass);
        add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         hparams.dsv4_hc_mult);
        add_kv(LLM_KV_METIS_MEMORY_LENGTH,            hparams.metis_n_mem);
        add_kv(LLM_KV_METIS_ROUTE_LENGTH,             hparams.metis_n_route);
        add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       hparams.metis_pass_lora_rank);
        add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, hparams.metis_cont_limit);
        add_kv(LLM_KV_SSM_NORM_EPS,                  hparams.ssm_norm_eps);
        add_kv(LLM_KV_MOE_LATENT_SIZE,                hparams.moe_latent_size);
    }
    add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead);
    add_kv(LLM_KV_FEED_FORWARD_LENGTH,               hparams.n_ff_arr, true);
    if (model->arch == LLM_ARCH_K2_HORIZON) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_k2_horizon, true);
        add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT, hparams.n_value_expert);
        add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, hparams.n_value_expert_used);
    } else if (model->arch == LLM_ARCH_MAPLE) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_maple, true);
    } else if (model->arch == LLM_ARCH_COHERE2MOE) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_cohere2moe, true);
    } else if (model->arch == LLM_ARCH_BAILINGMOE3) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_bailingmoe3, true);
    } else if (model->arch == LLM_ARCH_MINICPM5_MOE) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_minicpm5, true);
    } else if (model->arch == LLM_ARCH_MELLUM || model->arch == LLM_ARCH_LAGUNA ||
            model->arch == LLM_ARCH_XING4_0 || model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_HY_V4 || model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_DOTS3NOTE || model->arch == LLM_ARCH_HY_V4_FLASH || model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_KIMI_K3 || model->arch == LLM_ARCH_KIMI_K31 || model->arch == LLM_ARCH_ZAYA1 || model->arch == LLM_ARCH_INKLING2 ||
            model->arch == LLM_ARCH_BEAM || model->arch == LLM_ARCH_METIS16 || model->arch == LLM_ARCH_RAON1_MINI || model->arch == LLM_ARCH_GLM5_NEXT) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_by_layer, true);
    } else if (model->arch == LLM_ARCH_FLINT) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_flint, true);
    } else if (model->arch == LLM_ARCH_MAION_CODER) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_maion, true);
        add_kv(LLM_KV_MOE_LATENT_SIZE, hparams.moe_latent_size);
    } else if (model->arch == LLM_ARCH_ZONOS3) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_by_layer, true);
        add_kv(LLM_KV_MOE_LATENT_SIZE, hparams.moe_latent_size);
        const auto key = llm_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS);
        gguf_set_arr_data(gguf_ctx, key.c_str(), GGUF_TYPE_BOOL, hparams.recurrent_layer_arr.data(), hparams.n_block());
    } else if (model->arch == LLM_ARCH_CLOVER_MOE) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_clover, true);
        const auto key = llm_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS);
        gguf_set_arr_data(gguf_ctx, key.c_str(), GGUF_TYPE_BOOL, hparams.recurrent_layer_arr.data(), hparams.n_block());
    } else if (model->arch == LLM_ARCH_KOLIBRI1) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_kolibri, true);
    } else if (model->arch == LLM_ARCH_ERGO) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_ergo, true);
    } else if (model->arch == LLM_ARCH_HY_V3) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_hy_v3, true);
    } else if (model->arch == LLM_ARCH_NEMOTRON_H_MOE &&
            std::any_of(hparams.n_ff_exp_by_layer.begin(), hparams.n_ff_exp_by_layer.begin() + hparams.n_layer,
                [&](uint32_t width) { return width != hparams.n_ff_exp; })) {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_by_layer, true);
    } else {
        add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
    }
    add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    add_kv(LLM_KV_EXPERT_CHUNK_FEED_FORWARD_LENGTH,  hparams.n_ff_chexp);
    add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                  hparams.swiglu_clamp_exp, true);
    add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP,                hparams.swiglu_clamp_shexp, true);
    add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,             hparams.use_par_res);
    // add_kv(LLM_KV_TENSOR_DATA_LAYOUT,                ???);
    add_kv(LLM_KV_EXPERT_COUNT,                      hparams.n_expert);
    if (model->arch == LLM_ARCH_GRANITE_SWA) {
        add_kv(LLM_KV_EXPERT_USED_COUNT, model->granite_swa_experts_used, true);
    } else if (model->arch == LLM_ARCH_INKLING2 ||
            (model->arch == LLM_ARCH_NEMOTRON_H_MOE &&
                std::any_of(hparams.n_expert_used_by_layer.begin(), hparams.n_expert_used_by_layer.begin() + hparams.n_layer,
                    [&](uint32_t top_k) { return top_k != hparams.n_expert_used; }))) {
        add_kv(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_by_layer, true);
    } else {
        add_kv(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used);
    }
    add_kv(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
    add_kv(LLM_KV_EXPERT_GROUP_COUNT,                hparams.n_expert_groups);
    add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT,           hparams.n_group_used);
    if (model->arch == LLM_ARCH_BAILINGMOE3) {
        add_kv(LLM_KV_KDA_SAFE_GATE, true);
        add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, hparams.kda_gate_lower_bound);
    }
    add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale);
    add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm);
    add_kv(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);
    add_kv(LLM_KV_EXPERT_GROUP_SCALE,                hparams.expert_group_scale);
    add_kv(LLM_KV_EXPERTS_PER_GROUP,                 hparams.n_group_experts);
    add_kv(LLM_KV_MOE_EVERY_N_LAYERS,                hparams.moe_every_n_layers);
    add_kv(LLM_KV_NUM_DEEPSTACK_LAYERS,              hparams.n_deepstack_layers);
    add_kv(LLM_KV_POOLING_TYPE,                      uint32_t(hparams.pooling_type));
    add_kv(LLM_KV_LOGIT_SCALE,                       hparams.f_logit_scale);
    add_kv(LLM_KV_DECODER_START_TOKEN_ID,            hparams.dec_start_token_id);
    add_kv(LLM_KV_DECODER_BLOCK_COUNT,               hparams.dec_n_layer);
    add_kv(LLM_KV_ATTN_LOGIT_SOFTCAPPING,            hparams.f_attn_logit_softcapping);
    add_kv(LLM_KV_ROUTER_LOGIT_SOFTCAPPING,          hparams.f_router_logit_softcapping);
    add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,           hparams.f_final_logit_softcapping);
    add_kv(LLM_KV_SWIN_NORM,                         hparams.swin_norm);
    add_kv(LLM_KV_RESCALE_EVERY_N_LAYERS,            hparams.rescale_every_n_layers);
    add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,                hparams.time_mix_extra_dim);
    add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,              hparams.time_decay_extra_dim);
    add_kv(LLM_KV_RESIDUAL_SCALE,                    hparams.f_residual_scale);
    if (model->arch == LLM_ARCH_ZAYA1) {
        add_kv(LLM_KV_ROUTER_HIDDEN_SIZE, hparams.n_router_hidden);
    }
    add_kv(LLM_KV_EMBEDDING_SCALE,                   hparams.f_embedding_scale);
    add_kv(LLM_KV_TOKEN_SHIFT_COUNT,                 hparams.token_shift_count);
    add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,         hparams.n_moe_layer_step);
    // add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,           ???);

    add_kv(LLM_KV_ATTENTION_HEAD_COUNT,              hparams.n_head_arr, true);
    add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,           hparams.n_head_kv_arr, true);
    add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS,          hparams.f_max_alibi_bias);
    add_kv(LLM_KV_ATTENTION_CLAMP_KQV,               hparams.f_clamp_kqv);
    add_kv(LLM_KV_ATTENTION_KEY_LENGTH,              hparams.n_embd_head_k_full);
    add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,            hparams.n_embd_head_v_full);
    add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,           hparams.f_norm_eps);
    add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    add_kv(LLM_KV_POST_NORM_EPS,                     hparams.f_post_norm_eps);
    add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,           hparams.f_norm_group_eps);
    add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,        hparams.n_norm_groups);
    add_kv(LLM_KV_ATTENTION_CAUSAL,                  hparams.causal_attn);
    add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,             hparams.n_lora_q);
    add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,            hparams.n_lora_kv);
    add_kv(LLM_KV_ATTENTION_DECAY_LORA_RANK,         hparams.n_lora_decay);
    add_kv(LLM_KV_ATTENTION_ICLR_LORA_RANK,          hparams.n_lora_iclr);
    add_kv(LLM_KV_ATTENTION_VALUE_RESIDUAL_MIX_LORA_RANK, hparams.n_lora_value_res_mix);
    add_kv(LLM_KV_ATTENTION_GATE_LORA_RANK,          hparams.n_lora_gate);
    add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT,  hparams.n_rel_attn_bkts);
    add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,          hparams.n_swa);
    if (model->arch == LLM_ARCH_MAPLE || model->arch == LLM_ARCH_GRANITE_SWA || model->arch == LLM_ARCH_LFM3 ||
            model->arch == LLM_ARCH_FLINT || model->arch == LLM_ARCH_DOMYN_EDGE || model->arch == LLM_ARCH_SPARK2_5 || model->arch == LLM_ARCH_INKLING2 ||
            model->arch == LLM_ARCH_BEAM) {
        add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, true);
    } else if (model->arch == LLM_ARCH_COHERE2MOE || model->arch == LLM_ARCH_MAION_CODER ||
            model->arch == LLM_ARCH_KOLIBRI1 || model->arch == LLM_ARCH_GEMMA_EMBEDDING2 || model->arch == LLM_ARCH_ERGO ||
            model->arch == LLM_ARCH_LIMITE || model->arch == LLM_ARCH_MUSE_GLIMMER || model->arch == LLM_ARCH_MELLUM || model->arch == LLM_ARCH_LAGUNA) {
        // A scalar encodes a window period, even when every layer uses the same attention type.
        add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN,
                std::vector<uint32_t>(hparams.swa_layers.begin(), hparams.swa_layers.begin() + hparams.n_layer));
    }
    if (model->arch == LLM_ARCH_GRANITE_SWA || model->arch == LLM_ARCH_FLINT || model->arch == LLM_ARCH_DOMYN_EDGE) {
        auto rope_enabled = hparams.rope_disabled_layers;
        std::transform(rope_enabled.begin(), rope_enabled.end(), rope_enabled.begin(),
                [](uint32_t disabled) { return uint32_t(!disabled); });
        add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, rope_enabled, true);
    }
    if (model->arch == LLM_ARCH_RICURSIVE) {
        std::array<bool, LLAMA_MAX_LAYERS> use_rope{};
        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
            use_rope[il] = hparams.is_swa(il);
        }
        for (auto key : {LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, LLM_KV_ATTENTION_ROPE_PATTERN}) {
            gguf_set_arr_data(gguf_ctx, llm_kv(key).c_str(), GGUF_TYPE_BOOL, use_rope.data(), hparams.n_layer);
        }
        add_kv(LLM_KV_SWIGLU_CLAMP, std::vector<float>(
                hparams.swiglu_clamp_exp.begin(), hparams.swiglu_clamp_exp.begin() + hparams.n_layer));
    }
    if (!model->granite_deepstack_mapping.empty()) {
        add_kv(LLM_KV_DEEPSTACK_MAPPING, model->granite_deepstack_mapping);
    }
    add_kv(LLM_KV_ATTENTION_SCALE,                   hparams.f_attention_scale);
    if (model->arch == LLM_ARCH_LIMITE) {
        add_kv(LLM_KV_ATTENTION_XSA_EPS, hparams.f_xsa_eps);
        add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, hparams.final_logit_sigmoid_capping);
        if (hparams.n_mudd_taps > 0) {
            add_kv(LLM_KV_MUDD_TAP_COUNT, hparams.n_mudd_taps);
            add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH, hparams.n_mudd_ff);
            add_kv(LLM_KV_MUDD_TAP_INDICES, std::vector<int32_t>(hparams.mudd_tap_idx.begin(),
                    hparams.mudd_tap_idx.begin() + hparams.n_layer * hparams.n_mudd_taps));
        }
    }
    add_kv(LLM_KV_ATTENTION_OUTPUT_SCALE,            hparams.f_attn_out_scale);
    add_kv(LLM_KV_ATTENTION_TEMPERATURE_LENGTH,      hparams.attn_temp_length);
    add_kv(LLM_KV_ATTENTION_TEMPERATURE_SCALE,       hparams.f_attn_temp_scale);
    add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,          hparams.n_embd_head_k_mla_impl);
    add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,        hparams.n_embd_head_v_mla_impl);
    add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,          hparams.n_embd_head_k_swa);
    add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,        hparams.n_embd_head_v_swa);
    add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,      hparams.indexer_n_head);
    add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,      hparams.indexer_head_size);
    add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,           hparams.indexer_top_k);
    if (model->arch == LLM_ARCH_MINIMAX_01) {
        const auto recurrent = llm_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS);
        gguf_set_arr_data(gguf_ctx, recurrent.c_str(), GGUF_TYPE_BOOL,
                hparams.recurrent_layer_arr.data(), hparams.n_layer);
    }
    if (model->arch == LLM_ARCH_MINIMAX_M3) {
        add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   hparams.indexer_block_size);
        add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, hparams.indexer_local_blocks);
        const auto types = llm_kv(LLM_KV_ATTENTION_INDEXER_TYPES);
        gguf_set_arr_data(gguf_ctx, types.c_str(), GGUF_TYPE_BOOL, hparams.indexer_full.data(), hparams.n_layer);
    }
    if (model->arch == LLM_ARCH_DOTS3NOTE) {
        add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA, hparams.n_lora_kv_swa);
        add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA, hparams.n_embd_head_k_mla_swa);
        add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, hparams.n_embd_head_v_mla_swa);
        const auto types = llm_kv(LLM_KV_ATTENTION_INDEXER_TYPES);
        gguf_set_arr_data(gguf_ctx, types.c_str(), GGUF_TYPE_BOOL, hparams.indexer_full.data(), hparams.n_layer);
        const auto pattern = llm_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN);
        std::array<bool, LLAMA_MAX_LAYERS> sliding{};
        std::transform(hparams.swa_layers.begin(), hparams.swa_layers.begin() + hparams.n_layer, sliding.begin(),
                [](uint32_t value) { return value != 0; });
        gguf_set_arr_data(gguf_ctx, pattern.c_str(), GGUF_TYPE_BOOL, sliding.data(), hparams.n_layer);
    }
    if (model->arch == LLM_ARCH_HY_V4 || model->arch == LLM_ARCH_HY_V4_FLASH) {
        add_kv(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult);
        add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, hparams.dsv4_hc_eps);
        add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, hparams.hc_magnitude);
    }
    if (hparams.indexer_top_k > 0 && (model->arch == LLM_ARCH_HY_V4 || model->arch == LLM_ARCH_MISTRAL_LARGE4)) {
        const auto key = llm_kv(LLM_KV_ATTENTION_INDEXER_TYPES);
        gguf_set_arr_data(gguf_ctx, key.c_str(), GGUF_TYPE_BOOL, hparams.indexer_full.data(), hparams.n_layer);
    }
    if (model->arch == LLM_ARCH_MISTRAL_LARGE4) {
        std::array<bool, LLAMA_MAX_LAYERS> has_rope{};
        std::vector<uint32_t> sources(hparams.n_layer);
        for (uint32_t il = 0; il < hparams.n_layer; ++il) {
            const auto & layer = model->get_mistral_large4_layer(il);
            has_rope[il] = layer.use_rope;
            sources[il] = layer.kv_source;
        }
        gguf_set_arr_data(gguf_ctx, llm_kv(LLM_KV_ATTENTION_ROPE_PATTERN).c_str(),
            GGUF_TYPE_BOOL, has_rope.data(), hparams.n_layer);
        add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP, sources);
    }

    if (model->arch == LLM_ARCH_HY_V4_FLASH) {
        add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL, hparams.indexer_kpool);
        add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, hparams.indexer_kpool_select_tail);
        add_kv(LLM_KV_EXPERT_LATENT_LENGTH, hparams.n_expert_latent);
        add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, true);
        if (hparams.ple_n_modules) {
            std::vector<uint32_t> engram_layers;
            for (uint32_t il = 0; il < hparams.n_layer; ++il) {
                if (hparams.is_ple(il)) {
                    engram_layers.push_back(il);
                }
            }
            const size_t heads = size_t(hparams.ple_n_heads) * hparams.ple_n_modules;
            add_kv(LLM_KV_PLE_LAYERS, engram_layers);
            add_kv(LLM_KV_PLE_NGRAM_SIZE, hparams.ple_ngram_size);
            add_kv(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
            add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
            const auto add_u64_array = [&](enum llm_kv key, const std::vector<uint64_t> & values) {
                gguf_set_arr_data(gguf_ctx, this->llm_kv(key).c_str(), GGUF_TYPE_UINT64, values.data(), values.size());
            };
            add_u64_array(LLM_KV_PLE_LAYER_MULTIPLIERS, model->engram_multipliers);
            add_u64_array(LLM_KV_PLE_HEAD_OFFSETS,
                    std::vector<uint64_t>(hparams.ple_head_offsets.begin(), hparams.ple_head_offsets.begin() + heads));
            add_u64_array(LLM_KV_PLE_HEAD_VOCAB_SIZES,
                    std::vector<uint64_t>(hparams.ple_head_vocab_sizes.begin(), hparams.ple_head_vocab_sizes.begin() + heads));
            add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID, model->engram_pad_id);
            add_kv(LLM_KV_ENGRAM_TOKEN_MAP, model->engram_token_map);
        }
    }

    const float rope_scaling_factor = hparams.rope_freq_scale_train == 1.0f ? 0.0f : 1.0f/hparams.rope_freq_scale_train;

    add_kv(LLM_KV_ROPE_DIMENSION_COUNT,              hparams.n_rot_full);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_ZYXT) {
        add_kv(LLM_KV_ROPE_SECTION_ORDER, "zyxt");
    }
    add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA,          hparams.n_rot_swa);
    add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,           hparams.rope_sections);
    if (model->arch == LLM_ARCH_SENSENOVA_U1) {
        add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, hparams.rope_freq_base_spatial);
    }
    add_kv(LLM_KV_ROPE_FREQ_BASE,                    hparams.rope_freq_base_train);
    add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,                hparams.rope_freq_base_train_swa);
    // add_kv(LLM_KV_ROPE_SCALE_LINEAR,                 rope_scaling_factor); // old name
    add_kv(LLM_KV_ROPE_SCALING_TYPE,                 llama_rope_scaling_type_name(hparams.rope_scaling_type_train));
    add_kv(LLM_KV_ROPE_SCALING_FACTOR,               rope_scaling_factor);
    add_kv(LLM_KV_ROPE_SCALING_ATTN_FACTOR,          hparams.rope_attn_factor);
    add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,         hparams.n_ctx_orig_yarn);
    add_kv(LLM_KV_ROPE_SCALING_FINETUNED,            hparams.rope_finetuned);
    const bool scaled_yarn_mul = model->arch == LLM_ARCH_XING4_0 || model->arch == LLM_ARCH_DEEPSEEK32;
    const float yarn_log_mul = scaled_yarn_mul ? 0.1f * hparams.rope_yarn_log_mul : hparams.rope_yarn_log_mul;
    add_kv(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,         yarn_log_mul);
    if (model->arch == LLM_ARCH_XING4_0) {
        add_kv(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult);
        add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
        add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, hparams.dsv4_hc_eps);
    }
    add_kv(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,      hparams.yarn_ext_factor);
    add_kv(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR,     hparams.yarn_attn_factor);
    add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,       hparams.yarn_beta_fast);
    add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,       hparams.yarn_beta_slow);

    // TODO: implement split file support
    // add_kv(LLM_KV_SPLIT_NO,                          ???);
    // add_kv(LLM_KV_SPLIT_COUNT,                       ???);
    // add_kv(LLM_KV_SPLIT_TENSORS_COUNT,               ???);

    add_kv(LLM_KV_SSM_INNER_SIZE,                    hparams.ssm_d_inner);
    add_kv(LLM_KV_SSM_CONV_KERNEL,                   hparams.ssm_d_conv);
    add_kv(LLM_KV_SSM_STATE_SIZE,                    hparams.ssm_d_state);
    add_kv(LLM_KV_SSM_TIME_STEP_RANK,                hparams.ssm_dt_rank);
    add_kv(LLM_KV_SSM_GROUP_COUNT,                   hparams.ssm_n_group);
    add_kv(LLM_KV_SSM_DT_B_C_RMS,                    hparams.ssm_dt_b_c_rms);

    add_kv(LLM_KV_KDA_HEAD_DIM,                      hparams.n_embd_head_kda);

    if (model->arch == LLM_ARCH_GLM5_NEXT) {
        add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL, hparams.indexer_kpool);
        add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, hparams.indexer_kpool_select_tail);
        const auto types = llm_kv(LLM_KV_ATTENTION_INDEXER_TYPES);
        gguf_set_arr_data(gguf_ctx, types.c_str(), GGUF_TYPE_BOOL, hparams.indexer_full.data(), hparams.n_layer);
        add_kv(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult);
        add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
        add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, hparams.dsv4_hc_eps);
        if (hparams.kda_gate_lower_bound > -INFINITY) {
            add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, hparams.kda_gate_lower_bound);
        }
    }

    if (model->arch == LLM_ARCH_RAON1_MINI) {
        add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS, hparams.f_norm_rms_eps_latent);
        add_kv(LLM_KV_HYPER_CONNECTION_COUNT,        hparams.dsv4_hc_mult);
        add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,      hparams.dsv4_hc_eps);
        add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE,    hparams.hc_magnitude);
        add_kv(LLM_KV_ACTIVATION_SITU_BETA,          hparams.situ_beta);
        add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA,   hparams.situ_linear_beta);
        if (hparams.kda_gate_lower_bound > -INFINITY) {
            add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, hparams.kda_gate_lower_bound);
        }
    }

    if (model->arch == LLM_ARCH_KIMI_K3 || model->arch == LLM_ARCH_KIMI_K31) {
        add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
        add_kv(LLM_KV_EXPERT_LATENT_LENGTH,        hparams.n_expert_latent);
        add_kv(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
        add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
        if (hparams.kda_gate_lower_bound > -INFINITY) {
            add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, hparams.kda_gate_lower_bound);
        }
        if (model->arch == LLM_ARCH_KIMI_K31) {
            const auto types = llm_kv(LLM_KV_ATTENTION_INDEXER_TYPES);
            gguf_set_arr_data(gguf_ctx, types.c_str(), GGUF_TYPE_BOOL, hparams.indexer_full.data(), hparams.n_layer);
        }
    }

    add_kv(LLM_KV_WKV_HEAD_SIZE,                     hparams.wkv_head_size);

    add_kv(LLM_KV_TOKENIZER_MODEL,                   vocab.get_tokenizer_model());
    add_kv(LLM_KV_TOKENIZER_PRE,                     vocab.get_tokenizer_pre());
    add_kv(LLM_KV_TOKENIZER_LIST,                    tokens);
    add_kv(LLM_KV_TOKENIZER_SUPPRESS_TOKENS,         vocab.get_suppress_tokens());
    add_kv(LLM_KV_TOKENIZER_TOKEN_TYPE,              token_types);
    add_kv(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT,        vocab.n_token_types());
    add_kv(LLM_KV_TOKENIZER_SCORES,                  scores);
    add_kv(LLM_KV_TOKENIZER_MERGES,                  vocab.get_bpe_merges());
    // FIXME llama_token is type i32 but when reading in a GGUF file u32 is expected, not an issue for writing though
    add_kv(LLM_KV_TOKENIZER_BOS_ID,                  uint32_t(vocab.token_bos()));
    add_kv(LLM_KV_TOKENIZER_EOS_ID,                  uint32_t(vocab.token_eos()));
    add_kv(LLM_KV_TOKENIZER_EOT_ID,                  uint32_t(vocab.token_eot()));
    add_kv(LLM_KV_TOKENIZER_EOM_ID,                  uint32_t(vocab.token_eom()));
    add_kv(LLM_KV_TOKENIZER_UNK_ID,                  uint32_t(vocab.token_unk()));
    add_kv(LLM_KV_TOKENIZER_SEP_ID,                  uint32_t(vocab.token_sep()));
    add_kv(LLM_KV_TOKENIZER_PAD_ID,                  uint32_t(vocab.token_pad()));
    // add_kv(LLM_KV_TOKENIZER_CLS_ID,                  uint32_t(vocab.token_bos())); // deprecated
    // add_kv(LLM_KV_TOKENIZER_MASK_ID,                 ???);
    add_kv(LLM_KV_TOKENIZER_ADD_BOS,                 vocab.get_add_bos());
    add_kv(LLM_KV_TOKENIZER_ADD_EOS,                 vocab.get_add_eos());
    add_kv(LLM_KV_TOKENIZER_ADD_SEP,                 vocab.get_add_sep());
    add_kv(LLM_KV_TOKENIZER_ADD_PREFIX,              vocab.get_add_space_prefix());
    add_kv(LLM_KV_TOKENIZER_REMOVE_EXTRA_WS,         vocab.get_remove_extra_whitespaces());
    gguf_set_val_bool(gguf_ctx, "tokenizer.ggml.clean_spaces", vocab.get_clean_spaces());
    add_kv(LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP,    vocab.get_precompiled_charsmap());
    // add_kv(LLM_KV_TOKENIZER_HF_JSON,                 ???);
    // add_kv(LLM_KV_TOKENIZER_RWKV,                    ???);
    add_kv(LLM_KV_TOKENIZER_FIM_PRE_ID,              uint32_t(vocab.token_fim_pre()));
    add_kv(LLM_KV_TOKENIZER_FIM_SUF_ID,              uint32_t(vocab.token_fim_suf()));
    add_kv(LLM_KV_TOKENIZER_FIM_MID_ID,              uint32_t(vocab.token_fim_mid()));
    add_kv(LLM_KV_TOKENIZER_FIM_PAD_ID,              uint32_t(vocab.token_fim_pad()));
    add_kv(LLM_KV_TOKENIZER_FIM_REP_ID,              uint32_t(vocab.token_fim_rep()));
    add_kv(LLM_KV_TOKENIZER_FIM_SEP_ID,              uint32_t(vocab.token_fim_sep()));

    if (model->arch == LLM_ARCH_GRANITE_SWITCH) {
        const auto & sw = model->granite_switch;
        std::vector<llama_token> activate(sw.n_adapters);
        std::vector<llama_token> substitute(sw.n_adapters);
        for (const auto & entry : sw.adapter_token_to_slot) {
            const size_t index = entry.second - 1;
            activate[index] = entry.first;
            substitute[index] = sw.adapter_token_to_substitute.at(entry.first);
        }
        add_kv(LLM_KV_ADAPTER_COUNT,                sw.n_adapters);
        add_kv(LLM_KV_ADAPTER_LORA_RANK,            sw.max_lora_rank);
        add_kv(LLM_KV_ADAPTER_ROUTER_GAIN,           sw.router_gain);
        add_kv(LLM_KV_ADAPTER_TOKEN_IDS_ACTIVATE,   activate);
        add_kv(LLM_KV_ADAPTER_TOKEN_IDS_SUBSTITUTE, substitute);
        for (const char * key : {"graniteswitch.decision.type", "tokenizer.chat_template.systemone"}) {
            const auto it = model->gguf_kv.find(key);
            if (it != model->gguf_kv.end()) {
                gguf_set_val_str(gguf_ctx, key, it->second.c_str());
            }
        }
        if (model->gguf_kv.count("tokenizer.chat_template.systemone")) {
            const char * templates[] = {"systemone"};
            gguf_set_arr_str(gguf_ctx, "tokenizer.chat_templates", templates, 1);
        }
    }

    // TODO: implement external LoRA support
    // add_kv(LLM_KV_ADAPTER_TYPE,                      ???);
    // add_kv(LLM_KV_ADAPTER_LORA_ALPHA,                ???);
    // add_kv(LLM_KV_ADAPTER_LORA_TASK_NAME,            ???);
    // add_kv(LLM_KV_ADAPTER_LORA_PROMPT_PREFIX,        ???);
    // add_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS,   ???);

    add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,           hparams.posnet.n_embd);
    add_kv(LLM_KV_POSNET_BLOCK_COUNT,                hparams.posnet.n_layer);

    add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH,         hparams.convnext.n_embd);
    add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,              hparams.convnext.n_layer);

    add_kv(LLM_KV_CLASSIFIER_OUTPUT_LABELS,          model->classifier_labels);

    add_kv(LLM_KV_SHORTCONV_L_CACHE,                 hparams.n_shortconv_l_cache);

    add_kv(LLM_KV_XIELU_ALPHA_N,                     hparams.xielu_alpha_n);
    add_kv(LLM_KV_XIELU_ALPHA_P,                     hparams.xielu_alpha_p);
    add_kv(LLM_KV_XIELU_BETA,                        hparams.xielu_beta);
    add_kv(LLM_KV_XIELU_EPS,                         hparams.xielu_eps);

    // deprecated
    // add_kv(LLM_KV_TOKENIZER_PREFIX_ID,               ???);
    // add_kv(LLM_KV_TOKENIZER_SUFFIX_ID,               ???);
    // add_kv(LLM_KV_TOKENIZER_MIDDLE_ID,               ???);

    add_kv(LLM_KV_DENSE_2_FEAT_IN,                   hparams.dense_2_feat_in);
    add_kv(LLM_KV_DENSE_2_FEAT_OUT,                  hparams.dense_2_feat_out);
    add_kv(LLM_KV_DENSE_3_FEAT_IN,                   hparams.dense_3_feat_in);
    add_kv(LLM_KV_DENSE_3_FEAT_OUT,                  hparams.dense_3_feat_out);
}

void llama_model_saver::add_tensors_from_model() {
    if (model->output != nullptr &&
            std::string(model->output->name) != std::string(model->tok_embd->name)) {
        add_tensor(model->tok_embd); // some models use the same tensor for tok_embd and output
    }
    add_tensor(model->value_embd);
    add_tensor(model->type_embd);
    add_tensor(model->pos_embd);
    add_tensor(model->tok_norm);
    add_tensor(model->tok_norm_b);
    add_tensor(model->tok_embd_proj);
    add_tensor(model->tok_embd_proj_b);
    add_tensor(model->output_norm);
    add_tensor(model->output_norm_b);
    add_tensor(model->output_res_query);
    add_tensor(model->output_res_score);
    add_tensor(model->output);
    add_tensor(model->output_b);
    add_tensor(model->output_norm_enc);
    add_tensor(model->cls);
    add_tensor(model->cls_b);
    add_tensor(model->cls_out);
    add_tensor(model->cls_out_b);
    add_tensor(model->cls_norm);
    add_tensor(model->hc_head_base);
    add_tensor(model->hc_head_fn);
    add_tensor(model->hc_head_scale);
    add_tensor(model->res_scale_in);
    add_tensor(model->res_scale_in_b);
    add_tensor(model->hrm_z_l_init);
    if (model->arch == LLM_ARCH_METIS16) {
        const auto & w = model->metis16;
        add_tensor(w.stream_embd);
        add_tensor(w.depth_mem_state_write);
        add_tensor(w.depth_mem_meta_write);
        add_tensor(w.depth_mem_entry_bias);
        add_tensor(w.depth_mem_query);
        add_tensor(w.depth_mem_query_b);
        add_tensor(w.depth_mem_key);
        add_tensor(w.depth_mem_key_b);
        add_tensor(w.depth_mem_value);
        add_tensor(w.depth_mem_value_b);
        add_tensor(w.depth_mem_out);
        add_tensor(w.depth_mem_out_b);
        add_tensor(w.depth_mem_route_state);
        add_tensor(w.depth_mem_route_retr);
        add_tensor(w.depth_mem_route_diff);
        add_tensor(w.depth_mem_route_hist);
        add_tensor(w.depth_mem_route_b);
        add_tensor(w.depth_mem_stream_gate);
        add_tensor(w.depth_mem_stream_gate_b);
        add_tensor(w.cont_hidden_state);
        add_tensor(w.cont_hidden_retr);
        add_tensor(w.cont_hidden_diff);
        add_tensor(w.cont_hidden_route);
        add_tensor(w.cont_hidden_b);
        add_tensor(w.cont_output);
        add_tensor(w.cont_output_b);
    }
    if (model->arch == LLM_ARCH_HY_V4_FLASH) {
        add_tensor(model->per_layer_tok_embd);
    }
    if (model->arch == LLM_ARCH_GEMMA_EMBEDDING2) {
        add_tensor(model->per_layer_model_proj);
        add_tensor(model->per_layer_proj_norm);
    }

    const size_t weight_layers = model->arch == LLM_ARCH_HRM_TEXT
            ? model->hparams.n_weight_layers() : model->layers.size() / model->hparams.num_loops;
    for (size_t il = 0; il < weight_layers; ++il) {
        const auto & layer = model->layers[il];
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            add_tensor(reinterpret_cast<const struct ggml_tensor * const *>(&layer)[i]);
        }
    }
    if (model->arch == LLM_ARCH_MISTRAL_LARGE4) {
        for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
            const auto & layer = model->get_mistral_large4_layer(il);
            add_tensor(layer.attn_ssmax_s);
            add_tensor(layer.attn_ssmax_b);
            add_tensor(layer.indexer_q_norm);
            add_tensor(layer.indexer_q_norm_b);
            add_tensor(layer.indexer_ssmax_s);
            add_tensor(layer.indexer_ssmax_b);
        }
    }
    // Generic projection calibration may have no dedicated member in llama_layer.
    for (const auto & named : model->tensors_by_name) {
        const auto & name = named.first;
        const auto suffix = name.rfind('.');
        if (suffix == std::string::npos ||
                (name.compare(suffix, std::string::npos, ".scale") != 0 &&
                 name.compare(suffix, std::string::npos, ".input_scale") != 0)) {
            continue;
        }
        const auto weight = name.substr(0, suffix) + ".weight";
        if (gguf_find_tensor(gguf_ctx, weight.c_str()) >= 0 && gguf_find_tensor(gguf_ctx, name.c_str()) < 0) {
            add_tensor(named.second);
        }
    }
}

void llama_model_saver::save(const std::string & path_model) {
    gguf_write_to_file(gguf_ctx, path_model.c_str(), false);
}

void llama_model_saver::save(FILE * file) {
    gguf_write_to_file_ptr(gguf_ctx, file, false);
}
