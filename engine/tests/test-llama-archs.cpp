#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "llama-ssd.h"

// TODO: replace with #include "llama-ext.h" in the future
#include "../src/llama-arch.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-model.h"
#include "../src/llama-model-loader.h"
#include "../src/ssd/dense-homes.h"
#include "../src/llama-model-saver.h"
#include "../src/models/deepseek41-engram.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <functional>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

// random values from the tensor's name, the same for every tensor of that name
static void set_tensor_data_named(struct ggml_tensor * tensor, const std::string & name, size_t seed) {
    std::hash<std::string> hasher;
    std::mt19937 gen(hasher(name) + seed);
    std::normal_distribution<float> dis(0.0f, 1.0e-2f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            tmp[i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            tmp[i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    set_tensor_data_named(tensor, tensor->name, *(const size_t *) userdata);
}

static void usage(char ** argv) {
    printf("Usage: %s [-a/--arch arch] [-s/--seed seed] [-v/--verbose] [--gemma4-shared-kv] [--kv-grow] [--nextn] "
           "[--engram-layouts] [--dense-ssd] [--file-ssd] [--seq-rm-startup] [--keep-at] [--keep-random] "
           "[--gpu-splits] [--dump-ops]\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// The DeepSeek-V4.1 fixture's Engram: two layers of 3-grams with 2 heads each, 4 buckets per layer, each
// layer's table laid out from row 0 (the engram.* layout)
static const std::array<uint32_t, 2> DSV41_ENGRAM_LAYERS     = { 1, 3 };
static const uint32_t                DSV41_ENGRAM_HEADS      = 2;
static const uint32_t                DSV41_ENGRAM_KEY_LENGTH = 64;
static const uint32_t                DSV41_ENGRAM_NGRAM      = 3;
static const std::vector<uint64_t>   DSV41_ENGRAM_MULTIPLIERS = { 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                  67716810739261ull, 51510806800915ull, 30921347202721ull };
static const std::vector<uint64_t>   DSV41_ENGRAM_PRIMES     = { 101, 103, 107, 109,   113, 127, 131, 137 };
static const std::vector<uint64_t>   DSV41_ENGRAM_OFFSETS    = {   0, 101, 204, 311,     0, 113, 240, 371 };
// the tokens the compressed token map marks -1; the pad token is 2, compressed 2
static const std::array<llama_token, 2> DSV41_ENGRAM_DEAD_TOKENS = { 5, 70 };

static bool encoder_fixture(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_BERT:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return true;
        default:
            return false;
    }
}

// n_nextn NextN blocks follow the model's blocks in the file, which counts them in block_count and
// sizes its per-block metadata for them too.
static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_ctx = 128, const uint32_t n_nextn = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(arch, ret.get());

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_QWEN3TTS) {
        n_vocab = 3072; // Match the codec output width used by the talker.
    }
    if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 12; // Two layers per stack, two high cycles and two low cycles.
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        n_embd = 128;
        n_head = 2;
        n_ff = 192;
    } else if (arch == LLM_ARCH_RAON1_MINI) {
        n_embd = 128;
        n_head = 1;
        n_ff = 192;
    } else if (arch == LLM_ARCH_ZAYA1) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_BEAM) {
        n_head = 4;
        n_layer = 4;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // Two passes over one Mamba2 layer and one attention layer.
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4;
    } else if (arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
        n_layer = 4;
    } else if (arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_ZONOS3) {
        n_layer = 4;
    } else if (arch == LLM_ARCH_GEMMA4) {
        n_embd = 128;
        n_head = 2;
        n_ff   = 192;
        n_layer = 5; // need at least 5 for swa_pattern (every 5th is full_attention)
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, ratio-2 and ratio-1 layers; 8 heads to fill the 8 output groups
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        n_embd = 128;
        n_ff   = 192;
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_XING4_0
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_MISTRAL4) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4;
        }
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE || arch == LLM_ARCH_ERGO) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    }

    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_block     = n_layer + n_nextn;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_block);
    if (arch != LLM_ARCH_KOLIBRI1) {
        ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    }
    if (n_nextn > 0) {
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, n_nextn);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_block);
        for (uint32_t il = 0; il < n_block; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE ||
            arch == LLM_ARCH_LFM3 || arch == LLM_ARCH_KIMI_LINEAR) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_block);
        for (uint32_t il = 0; il < n_block; il++) {
            n_head_per_layer.push_back(il == 1 ? 0 : n_head);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
    } else if (arch == LLM_ARCH_RAON1_MINI || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        std::vector<uint32_t> heads(n_block, 1);
        heads[0] = 0;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, heads);
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> heads(n_block);
        for (uint32_t il = 0; il < n_block; ++il) {
            heads[il] = n_head * (1 + il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, heads);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
    } else if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        std::vector<uint32_t> heads(n_block, n_head);
        heads[0] = heads[2] = 0;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, heads);
    } else if (arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 || arch == LLM_ARCH_BAILINGMOE3) {
        // KDA layers keep their query heads and use a zero KV-head count to select recurrence.
        std::vector<uint32_t> kv_heads(n_block, n_head);
        kv_heads[1] = 0;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,    n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv_heads);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        const uint32_t n_head_kv = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_MINIMAX_M3
            ? 1 : (arch == LLM_ARCH_MAION_CODER || arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_BEAM) ? 2 : n_head;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_COHERE2MOE) {
        const uint32_t head_dim = 2 * n_embd_head;
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   head_dim);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, head_dim);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   head_dim);
    } else if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_MINIMAX_M3 || arch == LLM_ARCH_PLM) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   arch == LLM_ARCH_PLM ? n_embd_head + n_embd_head/2 : n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_XING4_0
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_MISTRAL4) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE, 0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS, 1e-4f);
        gguf_set_arr_data(ret.get(), LLM_KV(arch)(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING).c_str(), GGUF_TYPE_FLOAT32,
                std::array<float, 3>{23.0f, 5.0f, 7.5f}.data(), 3);
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH, uint32_t(32));
        gguf_set_arr_data(ret.get(), LLM_KV(arch)(LLM_KV_MUDD_TAP_INDICES).c_str(), GGUF_TYPE_INT32,
                std::array<int32_t, 12>{-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 3}.data(), 12);
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED, n_vocab);
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0});
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP, 4.0f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE, uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH, uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT, n_ctx / 8);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP, 4.0f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, 0.25f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA, 4.0f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
        if (arch == LLM_ARCH_INKLING2_LOOP) {
            ms.add_kv(LLM_KV_LOOP_START, uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END, n_layer);
            ms.add_kv(LLM_KV_LOOP_COUNT, uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
        }
    } else if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
    } else if (arch == LLM_ARCH_DOMYN_EDGE) {
        const std::vector<uint32_t> pattern{1, 0};
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA, n_embd_head / 2);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head / 2);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head / 2);
    } else if (arch == LLM_ARCH_KOLIBRI1) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0});
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(0));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(5));
    } else if (arch == LLM_ARCH_GEMMA_EMBEDDING2) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_OUT, n_embd / 4);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, n_embd / 2);
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    } else if (arch == LLM_ARCH_LFM3) {
        // LFM3 declares this pattern for its active trunk layers.
        std::vector<uint32_t> pattern(n_layer);
        pattern[0] = 1;
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA, 10000.0f);
    } else if (arch == LLM_ARCH_SPARK2_5) {
        std::vector<uint32_t> pattern(n_layer);
        for (uint32_t il = 0; il < n_layer; ++il) {
            pattern[il] = il % 2;
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head / 2);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA, 10000.0f);
    } else if (arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_HY_V4_FLASH) {
        const uint32_t pattern_layers = arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT ? n_layer : n_block;
        std::vector<uint32_t> pattern(pattern_layers);
        for (uint32_t il = 0; il < pattern_layers; il++) {
            pattern[il] = il % 2;
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
            ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
            ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT, uint32_t(1));
            ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
            ms.add_kv(LLM_KV_EXPERT_GATING_FUNC, uint32_t(2));
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
    } else if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0, 1, 0});
        ms.add_kv(LLM_KV_ATTENTION_TEMPERATURE_LENGTH, uint32_t(8));
    } else if (arch == LLM_ARCH_RICURSIVE) {
        const std::array<bool, 4> pattern{true, false, true, false};
        std::vector<float> clamps(n_block, 0.0f);
        clamps[0] = clamps[2] = 2.0f;
        const LLM_KV kv(arch);
        gguf_set_arr_data(ret.get(), kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
                GGUF_TYPE_BOOL, pattern.data(), pattern.size());
        gguf_set_arr_data(ret.get(), kv(LLM_KV_ATTENTION_ROPE_PATTERN).c_str(),
                GGUF_TYPE_BOOL, pattern.data(), pattern.size());
        gguf_set_arr_data(ret.get(), kv(LLM_KV_SWIGLU_CLAMP).c_str(), GGUF_TYPE_FLOAT32, clamps.data(), clamps.size());
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
    } else if (arch != LLM_ARCH_DOTS3NOTE) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_NANBEIGE) {
        ms.add_kv(LLM_KV_NUM_LOOPS, uint32_t(2));
    }

    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_KDA_SAFE_GATE, true);
        ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, -5.0f);
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT, uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, 7.0f);
    }

    if (arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31) {
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,        n_embd/2);
        ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
        if (arch == LLM_ARCH_KIMI_K31) {
            const std::array<bool, 2> indexers{true, false};
            gguf_set_arr_data(ret.get(), LLM_KV(arch)(LLM_KV_ATTENTION_INDEXER_TYPES).c_str(),
                    GGUF_TYPE_BOOL, indexers.data(), indexers.size());
        }
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(2));
        ms.add_kv(LLM_KV_HRM_H_CYCLES, uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES, uint32_t(2));
        ms.add_kv(LLM_KV_HRM_PREFIX_LM, true);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff/2);
    }

    if (arch == LLM_ARCH_MOSHI) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, uint32_t(16));
    }
    if (arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-6f);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL, uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    }
    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS, 1.0e-6f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1.0e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, -5.0f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA, 4.0f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    }

    if (arch == LLM_ARCH_ZAYA1) {
        ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE, uint32_t(64));
    }

    if (arch == LLM_ARCH_MINIMAX_01) {
        ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));
        ms.add_kv(LLM_KV_RESIDUAL_SCALE, 3.5565588f);
    }

    if (arch == LLM_ARCH_MINIMAX_M3) {
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,             uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,            true);
    }

    if (arch == LLM_ARCH_DOTS3NOTE) {
        ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA, uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA, uint32_t(320));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA, uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA, 50000.0f);
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        const auto kv = LLM_KV(arch);
        const std::array<bool, 2> indexer_types{true, false};
        gguf_set_arr_data(ret.get(), kv(LLM_KV_ATTENTION_INDEXER_TYPES).c_str(),
                GGUF_TYPE_BOOL, indexer_types.data(), indexer_types.size());
        const std::array<bool, 2> sliding_layers{false, true};
        gguf_set_arr_data(ret.get(), kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
                GGUF_TYPE_BOOL, sliding_layers.data(), sliding_layers.size());
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-6f);
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        std::unique_ptr<bool[]> indexer_types(new bool[n_layer]{});
        indexer_types[0] = true;
        gguf_set_arr_data(ret.get(), LLM_KV(arch)(LLM_KV_ATTENTION_INDEXER_TYPES).c_str(),
                GGUF_TYPE_BOOL, indexer_types.get(), n_layer);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-6f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH, uint32_t(64));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA, 10000.0f);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL, uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
        ms.add_kv(LLM_KV_PLE_LAYERS, std::vector<uint32_t>{1});
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE, uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM, uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(32));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID, uint32_t(0));
        const auto kv = LLM_KV(arch);
        const std::array<bool, 4> indexer_types{true, false, true, false};
        gguf_set_arr_data(ret.get(), kv(LLM_KV_ATTENTION_INDEXER_TYPES).c_str(), GGUF_TYPE_BOOL,
                indexer_types.data(), indexer_types.size());
        const std::vector<int32_t> token_map(n_vocab, 0);
        gguf_set_arr_data(ret.get(), kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(), GGUF_TYPE_INT32, token_map.data(), token_map.size());
        const std::array<uint64_t, 3> multipliers{311, 1361, 8543};
        const std::array<uint64_t, 4> buckets{7, 11, 13, 17}, offsets{0, 7, 18, 31};
        gguf_set_arr_data(ret.get(), kv(LLM_KV_PLE_LAYER_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, multipliers.data(), multipliers.size());
        gguf_set_arr_data(ret.get(), kv(LLM_KV_PLE_HEAD_VOCAB_SIZES).c_str(), GGUF_TYPE_UINT64, buckets.data(), buckets.size());
        gguf_set_arr_data(ret.get(), kv(LLM_KV_PLE_HEAD_OFFSETS).c_str(), GGUF_TYPE_UINT64, offsets.data(), offsets.size());
    }

    if (arch == LLM_ARCH_XING4_0) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-6f);
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
    }

    if (arch == LLM_ARCH_LAGUNA) {
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC, uint32_t(2));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA, 10000.0f);
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT, uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_QWEN4EXP) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_block, 4));
    }

    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         n_head);
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           uint32_t(32));
        std::vector<uint32_t> compress_ratios = arch == LLM_ARCH_DEEPSEEK4 ?
            std::vector<uint32_t>{0, 4, 128} : std::vector<uint32_t>{0, 0, 2, 2, 1, 1};
        compress_ratios.resize(n_block, compress_ratios.back());
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,            compress_ratios);
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,    160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                     uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                     10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                  true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        // tokens no n-gram reaches across
        for (const llama_token dead : DSV41_ENGRAM_DEAD_TOKENS) {
            token_map[dead] = -1;
        }
        const LLM_KV kv(arch);
        ms.add_kv(LLM_KV_ENGRAM_LAYER_IDS,     std::vector<uint32_t>(DSV41_ENGRAM_LAYERS.begin(), DSV41_ENGRAM_LAYERS.end()));
        ms.add_kv(LLM_KV_ENGRAM_HEAD_COUNT,    DSV41_ENGRAM_HEADS);
        ms.add_kv(LLM_KV_ENGRAM_KEY_LENGTH,    DSV41_ENGRAM_KEY_LENGTH);
        ms.add_kv(LLM_KV_ENGRAM_MAX_NGRAM_SIZE, DSV41_ENGRAM_NGRAM);
        ms.add_kv(LLM_KV_ENGRAM_PAD_ID,        uint32_t(2));
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, DSV41_ENGRAM_MULTIPLIERS.data(), DSV41_ENGRAM_MULTIPLIERS.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_PRIMES).c_str(),      GGUF_TYPE_UINT64, DSV41_ENGRAM_PRIMES.data(),      DSV41_ENGRAM_PRIMES.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_OFFSETS).c_str(),     GGUF_TYPE_UINT64, DSV41_ENGRAM_OFFSETS.data(),     DSV41_ENGRAM_OFFSETS.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(),   GGUF_TYPE_INT32,  token_map.data(),   token_map.size());
    }

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(1));
    // Hy4 keeps a non-rotary prefix. Qwen uses its full attention head width.
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              (arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) ? uint32_t(128) : arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(64));
    if (arch != LLM_ARCH_KOLIBRI1) {
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, uint32_t(8));
    }
    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>{12, 10, 10, 0});
    } else if (arch != LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "no_vocab");
    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MAION_CODER || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ERGO) {
            const uint32_t expert_layers = arch == LLM_ARCH_MAION_CODER ? n_layer : n_block;
            std::vector<uint32_t> expert_widths(expert_layers, n_ff);
            expert_widths[1] = n_ff / 2;
            ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, expert_widths);
        } else {
            ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        }
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));
        const uint32_t gating = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ? LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS :
            arch == LLM_ARCH_MISTRAL_LARGE4 ? LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX : LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT, uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
    }

    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        ms.add_kv(LLM_KV_ADAPTER_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ADAPTER_LORA_RANK, uint32_t(8));
        ms.add_kv(LLM_KV_ADAPTER_ROUTER_GAIN, 15.0f);
        ms.add_kv(LLM_KV_ADAPTER_TOKEN_IDS_ACTIVATE, std::vector<uint32_t>{4, 5});
        ms.add_kv(LLM_KV_ADAPTER_TOKEN_IDS_SUBSTITUTE, std::vector<uint32_t>{6, 7});
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
    }

    if (arch == LLM_ARCH_CLOVER_MOE) {
        const std::array<bool, LLAMA_MAX_LAYERS> recurrent = {false, true};
        const auto key = LLM_KV(arch)(LLM_KV_ATTENTION_RECURRENT_LAYERS);
        gguf_set_arr_data(ms.gguf_ctx, key.c_str(), GGUF_TYPE_BOOL, recurrent.data(), n_block);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);
    }

    if (arch == LLM_ARCH_HY_V3) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    }

    if (arch == LLM_ARCH_GRANITE_SWA) {
        std::vector<uint32_t> pattern(n_block, 0);
        pattern[1] = 1;
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        std::vector<uint32_t> rope(n_block, 1);
        rope[1] = 0;
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, rope);
        const int32_t deepstack[] = {-1, 1};
        const auto key = LLM_KV(arch)(LLM_KV_DEEPSTACK_MAPPING);
        gguf_set_arr_data(ms.gguf_ctx, key.c_str(), GGUF_TYPE_INT32, deepstack, 2);
        if (moe) {
            ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);
            std::vector<uint32_t> expert_used(n_block, 1);
            expert_used[1] = 2;
            ms.add_kv(LLM_KV_EXPERT_USED_COUNT, expert_used);
        }
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_CLEF || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(4));
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
    }
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           arch == LLM_ARCH_ZAYA1 ? uint32_t(2) : uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : arch == LLM_ARCH_CLOVER_MOE ? uint32_t(1) : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    if (arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        const uint32_t head_size = 64;
        ms.add_kv(LLM_KV_WKV_HEAD_SIZE, head_size);
        ms.add_kv(LLM_KV_TOKEN_SHIFT_COUNT, arch == LLM_ARCH_RWKV7 ? uint32_t(2) : uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, arch == LLM_ARCH_RWKV6QWEN2 ? uint32_t(0) : n_embd / head_size);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_embd / head_size);
        for (const auto key : {LLM_KV_ATTENTION_DECAY_LORA_RANK, LLM_KV_ATTENTION_ICLR_LORA_RANK,
                               LLM_KV_ATTENTION_VALUE_RESIDUAL_MIX_LORA_RANK, LLM_KV_ATTENTION_GATE_LORA_RANK}) {
            ms.add_kv(key, uint32_t(16));
        }
    } else {
        ms.add_kv(LLM_KV_WKV_HEAD_SIZE, n_embd/n_head);
    }
    if (encoder_fixture(arch)) {
        ms.add_kv(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_CAUSAL, false);
        if (arch == LLM_ARCH_NOMIC_BERT_MOE) {
            ms.add_kv(LLM_KV_MOE_EVERY_N_LAYERS, uint32_t(2));
        }
    }
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,         uint32_t(3));

    if (arch == LLM_ARCH_VLLM_DECISION2) {
        const LLM_TN tn(arch);
        ggml_context_ptr meta(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        auto * key = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, n_embd, 32);
        ggml_set_name(key, tn(LLM_TENSOR_DECISION_KEY, "weight").str().c_str());
        gguf_add_tensor(ret.get(), key);
    }

    if (llm_arch_uses_clef_head(arch)) {
        ms.add_kv(LLM_KV_DECISION_ROUTING_BLOCK_COUNT, uint32_t(1));
        ms.add_kv(LLM_KV_DECISION_BLOCK_COUNT,         uint32_t(1));
        ms.add_kv(LLM_KV_DECISION_HEAD_COUNT,          uint32_t(2));

        // The decision loader infers its hidden and feed-forward widths from these shapes.
        const LLM_TN tn(arch);
        ggml_context_ptr meta(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
        auto * memory = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, n_embd, 32);
        auto * expand = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, 32, 64);
        ggml_set_name(memory, tn(LLM_TENSOR_DECISION_PROJ_MEMORY, "weight").str().c_str());
        ggml_set_name(expand, tn(LLM_TENSOR_DEC_FFN_UP, "weight", 0).str().c_str());
        gguf_add_tensor(ret.get(), memory);
        gguf_add_tensor(ret.get(), expand);
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static bool test_returns_embeddings(const llama_model & model) {
    return encoder_fixture(model.arch) || model.arch == LLM_ARCH_GEMMA_EMBEDDING2 || model.arch == LLM_ARCH_TINY_VOCA || llm_arch_uses_clef_head(model.arch);
}

// One CPU thread: the models are tiny, a second thread does not make them faster, and on a machine with fewer cores
// than threads the spinning threads slow everything down (4 of them made --nextn 25 times slower on 3 cores, the
// hosted macOS runner's).
static llama_context_params get_ctx_params(const llama_model & model, bool encode) {
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 1;
    ctx_params.n_threads_batch = 1;
    if (!encode && model.hparams.causal_attn && !llm_arch_uses_clef_head(model.arch)) {
        ctx_params.n_ubatch = 64;
    }
    if (test_returns_embeddings(model)) {
        ctx_params.embeddings = true;
        ctx_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    }
    return ctx_params;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;

    size_t tmp = seed;
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tmp, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    llama_context_ptr lctx(llama_init_from_model(model.get(), get_ctx_params(*model, encode)));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_test_outputs(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    if (model->arch == LLM_ARCH_VLLM_DECISION2 || llm_arch_uses_clef_head(model->arch)) {
        GGML_ASSERT(tokens.size() >= 6);
        std::vector<llama_token> token_ids(tokens);
        llama_batch batch = llama_batch_get_one(token_ids.data(), token_ids.size());
        std::vector<int32_t> tags(tokens.size(), LLAMA_DECISION_ORDER_NONE);
        std::vector<int8_t> outputs;
        if (model->arch == LLM_ARCH_VLLM_DECISION2) {
            // Separate the option spans and retain the last row of each span.
            tags[0] = tags[1] = LLAMA_DECISION_ORDER_QUESTION_CHOICE;
            tags[2] = tags[4] = tags[5] = LLAMA_DECISION_ORDER_OPTION;
            outputs.resize(tokens.size());
            outputs[1] = outputs[2] = outputs[5] = 1;
            batch.logits = outputs.data();
        } else {
            tags[0] = tags[1] = (1 << LLAMA_DECISION_CLEF_TAG_SHIFT) | LLAMA_DECISION_ORDER_QUESTION_CHOICE;
            tags[2] = tags[3] = (2 << LLAMA_DECISION_CLEF_TAG_SHIFT) | LLAMA_DECISION_ORDER_OPTION;
            tags[4] = tags[5] = (3 << LLAMA_DECISION_CLEF_TAG_SHIFT) | LLAMA_DECISION_ORDER_OPTION;
        }
        if (llama_decode_with_decision_order(lctx, batch, tags.data()) != 0) {
            throw std::runtime_error("failed to evaluate the decision head");
        }
        const float * scores = llama_get_embeddings(lctx);
        if (!scores || !std::isfinite(scores[0]) || !std::isfinite(scores[1])) {
            throw std::runtime_error("missing decision option scores");
        }
        return {scores[0], scores[1]};
    }
    const bool embeddings = test_returns_embeddings(*model);
    const uint32_t output_width = embeddings ? model->hparams.n_embd_out() : llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    llama_batch batch = llama_batch_init(n_ctx, 0, 1);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        common_batch_add(batch, tokens[pos], pos, {0}, true);
    }
    batch.n_tokens = n_tokens;
    if ((encode || model->arch == LLM_ARCH_T5ENCODER) && llama_encode(lctx, batch)) {
        llama_batch_free(batch);
        throw std::runtime_error("failed to encode batch");
    }
    if (model->arch != LLM_ARCH_T5ENCODER && llama_decode(lctx, batch)) {
        llama_batch_free(batch);
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens * output_width);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * values = embeddings ? llama_get_embeddings_ith(lctx, i) : llama_get_logits_ith(lctx, i);
        if (!values) {
            llama_batch_free(batch);
            throw std::runtime_error("missing architecture test outputs");
        }
        ret.insert(ret.end(), values, values + output_width);
    }
    llama_batch_free(batch);
    return ret;
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_ERGO:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_KOLIBRI1:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GEMMA4) {
        return false; // FIXME @ngxson
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        return false; // The file-backed matrix below exercises the hybrid attention and loop state.
    }
    if (arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // The file-backed test compares the scores from the tagged option spans.
    }
    if (arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        return false; // These sidecars require a paired target and cannot run standalone.
    }

    // FIXME some models are segfaulting with WebGPU:
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_KIMI_LINEAR) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    return true;
}

static int save_models(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level; // prints below this log level go to debug log
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_model_saver_supports_arch(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {});
            const std::string path = dir + "/" + llm_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: Saving %s model (%s) to %s...\n", __func__, llm_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model_and_ctx.first.get(), path.c_str());
        }
    }
    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return 0;
}

static int test_backends(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level; // prints below this log level go to debug log
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode) {}
    };

    std::vector<device_config> dev_configs;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, ggml_backend_dev_description(dev), LLAMA_SPLIT_MODE_LAYER);

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
    }

    bool all_ok = true;
    common_log_flush(common_log_main());
    printf("|%16s|%30s|%6s|%15s|%9s|\n", "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip");
    printf("|----------------|------------------------------|------|---------------|---------|\n");
    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
#if defined(GGML_USE_WEBGPU)
                skip = true; // FIXME
#endif // GGML_USE_WEBGPU
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_test_outputs(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llm_arch_supports_sm_tensor(arch)) {
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, dc.devs, dc.split_mode, encode);
                        logits_dev = get_test_outputs(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        if (nmse_val > 1e-4) {
                            all_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }
                    }

                    // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                    //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                    // tmpfile() can be null on Windows without administrator privileges.
                    FILE * file = llama_model_saver_supports_arch(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR ? tmpfile() : nullptr;
                    if (file != nullptr) {
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        llama_model_saver ms = llama_model_saver(model_and_ctx_dev.first.get());
                        ms.add_kv_from_model();
                        ms.add_tensors_from_model();
                        ms.save(file);
                        rewind(file);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, dc.devs, dc.split_mode, encode);
                            const std::vector<float> logits_roundtrip = get_test_outputs(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    all_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }
                        // the loaded model does not own the stream, and an open stream per row exhausts the
                        // descriptor limit, after which every later round trip is silently skipped
                        fclose(file);
                    }
                }

                printf("|%16s|%30s|%6s|%15s %10s|%20s|\n", llm_arch_name(arch), dc.label.c_str(),
                    config_name.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str());
            }
        }
    }
    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return all_ok ? 0 : 1;
}

// loads the GGUF file PATH on the CPU as a server does: mapped, with the routed experts deferred
static std::pair<llama_model_ptr, llama_context_ptr> get_file_model_and_ctx(const std::string & path, bool encode) {
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t no_devices[] = { nullptr };
    model_params.devices = no_devices;
    model_params.use_mmap = true;
    model_params.defer_experts = true;

    llama_model_ptr model(llama_model_load_from_file(path.c_str(), model_params));
    if (!model) {
        throw std::runtime_error("failed to load llama model from " + path);
    }
    llama_context_ptr lctx(llama_init_from_model(model.get(), get_ctx_params(*model, encode)));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

// Writes the GGUF file PATH: the metadata KV and every tensor of MODEL. With NEXTN it also holds the
// tensors of one NextN block after the model's blocks. Copy the last decoder block's tensors when they
// use the blk. prefix and always add a NextN-only tensor, including for encoder-only models.
static void save_model_file(const llama_model * model, const gguf_context * kv, const std::string & path, bool nextn, bool old_ergo_norm = false) {
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), kv);
    for (const auto & named : model->tensors_by_name) {
        // The Qwen2 variant omits the optional RWKV6 first-mix tensor.
        if (model->arch == LLM_ARCH_RWKV6QWEN2 && named.first.find(".time_mix_first.") != std::string::npos) {
            continue;
        }
        if (gguf_find_tensor(out.get(), named.first.c_str()) < 0) {
            const std::string current_norm = ".ffn_post_shexp_norm.";
            if (old_ergo_norm && named.first.find(current_norm) != std::string::npos) {
                auto legacy = *named.second;
                auto name = named.first;
                name.replace(name.find(current_norm), current_norm.size(), ".ffn_post_norm_shexp.");
                ggml_set_name(&legacy, name.c_str());
                gguf_add_tensor(out.get(), &legacy);
            } else {
                gguf_add_tensor(out.get(), named.second);
            }
        }
    }
    ggml_context_ptr ctx; // holds the NextN tensors until the file is written
    if (nextn) {
        const int32_t     n_layer = llama_model_n_layer(model);
        const std::string last    = "blk." + std::to_string(n_layer - 1) + ".";
        const std::string next    = "blk." + std::to_string(n_layer) + ".";
        std::vector<const ggml_tensor *> block;
        size_t bytes = 16 * sizeof(float);
        for (const auto & named : model->tensors_by_name) {
            if (named.first.rfind(last, 0) == 0 && std::find(block.begin(), block.end(), named.second) == block.end()) {
                block.push_back(named.second);
                bytes += ggml_nbytes(named.second);
            }
        }
        const ggml_init_params params = { bytes + (block.size() + 1) * (ggml_tensor_overhead() + GGML_MEM_ALIGN), nullptr, false };
        ctx.reset(ggml_init(params));
        std::vector<ggml_tensor *> head;
        for (const ggml_tensor * t : block) {
            ggml_tensor * copy = ggml_new_tensor(ctx.get(), t->type, ggml_n_dims(t), t->ne);
            ggml_set_name(copy, (next + (ggml_get_name(t) + last.size())).c_str());
            head.push_back(copy);
        }
        ggml_tensor * eh_proj = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16);
        ggml_set_name(eh_proj, (next + "nextn.eh_proj.weight").c_str());
        head.push_back(eh_proj);
        for (ggml_tensor * t : head) {
            if (gguf_find_tensor(out.get(), ggml_get_name(t)) < 0) {
                memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(out.get(), t);
            }
        }
    }
    if (!gguf_write_to_file(out.get(), path.c_str(), false)) {
        throw std::runtime_error("failed to write " + path);
    }
}

#if defined(LLAMA_SSD_STORE)
// Writes the GGUF file PATH of the KV and TENSORS named, each fused gate and up expert tensor as its gate and its up
// tensor, as the SSD expert store takes routed experts. Use the tuned store's supported BF16 format for the
// routed tensors. Only the headers are read: the data is zero.
static void save_headers_file(const std::string & path, const gguf_context * kv,
        const std::vector<std::pair<std::string, const ggml_tensor *>> & tensors) {
    const std::string fused = "ffn_gate_up_exps.weight";
    size_t bytes = 0;
    for (const auto & named : tensors) {
        bytes += ggml_nbytes(named.second) + 2 * (ggml_tensor_overhead() + GGML_MEM_ALIGN);
    }
    const ggml_init_params params = { bytes, nullptr, false };
    ggml_context_ptr ctx(ggml_init(params));
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), kv);
    const auto add = [&](const std::string & name, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int n_dims) {
        const int64_t ne[3] = { ne0, ne1, ne2 };
        ggml_tensor * t = ggml_new_tensor(ctx.get(), type, n_dims, ne);
        ggml_set_name(t, name.c_str());
        memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(out.get(), t);
    };
    for (const auto & [name, t] : tensors) {
        if (gguf_find_tensor(out.get(), name.c_str()) >= 0) {
            continue;
        }
        const auto type = ggml_n_dims(t) == 3 && name.find("_exps.weight") != std::string::npos ? GGML_TYPE_BF16 : t->type;
        if (name.size() > fused.size() && name.compare(name.size() - fused.size(), fused.size(), fused) == 0) {
            const std::string block = name.substr(0, name.size() - fused.size());
            add(block + "ffn_gate_exps.weight", type, t->ne[0], t->ne[1] / 2, t->ne[2], 3);
            add(block + "ffn_up_exps.weight",   type, t->ne[0], t->ne[1] / 2, t->ne[2], 3);
        } else {
            add(name, type, t->ne[0], t->ne[1], t->ne[2], ggml_n_dims(t));
        }
    }
    if (!gguf_write_to_file(out.get(), path.c_str(), false)) {
        throw std::runtime_error("failed to write " + path);
    }
}

// The facts of a model that drafts with an MTP head published as a file of its own, as --spec-type draft-mtp loads
// it (llama_ssd_model_facts with mtp): the head's block follows the model's layers, its tensors and its routed layer
// listed with the model's, and draft_layers counts it; the head file's copy of a tensor the model has is the model's.
// Without mtp, or without the head's file, they are the model's own facts.
static bool test_head_facts(const size_t seed) {
    using json = nlohmann::ordered_json;
    gguf_context_ptr kv = get_gguf_ctx(LLM_ARCH_QWEN4EXP, /* moe */ true);
    auto base = get_model_and_ctx(kv.get(), nullptr, seed, {});
    const llama_model * model = base.first.get();
    const int32_t n_layer = llama_model_n_layer(model);
    const std::string path_model = "test-llama-archs-mtp-model.gguf";
    const std::string path_head  = "test-llama-archs-mtp-head.gguf";
    struct remove_files {
        std::vector<std::string> paths;
        ~remove_files() {
            for (const auto & path : paths) {
                std::remove(path.c_str());
            }
        }
    } written{ { path_model, path_head } };

    // the head's file: the token table the model has too, then its block, the model's last (a full attention layer)
    // after the model's blocks with the tensor only a NextN block has
    std::vector<std::pair<std::string, const ggml_tensor *>> trunk, head;
    const std::string last = "blk." + std::to_string(n_layer - 1) + ".";
    const std::string next = "blk." + std::to_string(n_layer) + ".";
    for (const auto & [name, t] : model->tensors_by_name) {
        trunk.emplace_back(name, t);
        if (name == "token_embd.weight") {
            head.insert(head.begin(), { name, t });
        } else if (name.rfind(last, 0) == 0) {
            head.emplace_back(next + name.substr(last.size()), t);
        }
    }
    const ggml_init_params params = { ggml_tensor_overhead() + 16 * sizeof(float) + GGML_MEM_ALIGN, nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    head.emplace_back(next + "nextn.eh_proj.weight", ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16));
    gguf_context_ptr head_kv(gguf_init_empty());
    gguf_set_val_str(head_kv.get(), "general.architecture", llm_arch_name(LLM_ARCH_QWEN4EXP));
    save_headers_file(path_model, kv.get(), trunk);
    save_headers_file(path_head, head_kv.get(), head);

    const auto facts = [](const std::vector<std::string> & files, bool mtp) {
        std::vector<const char *> paths;
        for (const auto & file : files) {
            paths.push_back(file.c_str());
        }
        std::string text;
        char error[512];
        const auto append = [](const char * data, size_t size, void * user) { static_cast<std::string *>(user)->append(data, size); };
        if (!llama_ssd_model_facts(paths.data(), paths.size(), mtp, append, &text, error, sizeof error)) {
            throw std::runtime_error(std::string("model facts failed: ") + error);
        }
        return json::parse(text);
    };
    const json own      = facts({ path_model }, false);
    const json headless = facts({ path_model }, true);
    const json dropped  = facts({ path_model, path_head }, false);
    const json drafting = facts({ path_model, path_head }, true);
    if (!own["experts"].is_object()) {
        throw std::runtime_error("the model has no routed experts");
    }

    bool ok = own["draft_layers"] == 0 && headless == own && dropped["draft_layers"] == 0 &&
        dropped["tensors"] == own["tensors"] && dropped["experts"] == own["experts"];
    // every tensor of the head's block from the head's file (those of the block it copies and eh_proj), the others as
    // the model has them
    size_t n_last = 0;
    for (const auto & t : own["tensors"]) {
        n_last += t["name"].get<std::string>().rfind(last, 0) == 0;
    }
    json model_tensors = json::array();
    size_t n_head = 0;
    for (const auto & t : drafting["tensors"]) {
        if (t["name"].get<std::string>().rfind(next, 0) == 0) {
            ok = ok && t["file"] == 1;
            ++n_head;
        } else {
            model_tensors.push_back(t);
        }
    }
    // its routed layer after the model's, in the format of the layer it copies
    json layers = own["experts"]["layers"];
    ok = ok && layers.back()[0] == n_layer - 1;
    layers.push_back(json::array({ n_layer, layers.back()[1] }));
    return ok && drafting["draft_layers"] == 1 && drafting["layers"] == n_layer &&
        drafting["files"] == json::array({ path_model, path_head }) && n_head == n_last + 1 &&
        model_tensors == own["tensors"] && drafting["experts"]["layers"] == layers &&
        drafting["experts"]["formats"] == own["experts"]["formats"];
}
#endif

struct test_temp_directory {
    std::filesystem::path directory;

    explicit test_temp_directory(const char * prefix) {
        std::random_device entropy;
        do {
            directory = std::filesystem::temp_directory_path() / (prefix + std::to_string(entropy()));
        } while (!std::filesystem::create_directory(directory));
    }

    ~test_temp_directory() {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
    }
};

// Compare an explicit GGUF scale table with the same powers of two folded into
// each row of a dense weight or each row of each expert.
static void save_row_scaled_weight(const llama_model & model, const gguf_context * kv, const std::string & path,
        const ggml_tensor * w, bool fold) {
    GGML_ASSERT(w && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w));
    const size_t n_rows = size_t(w->ne[1] * w->ne[2]);
    const size_t bytes = ggml_nbytes(w) + (n_rows + w->ne[2]) * sizeof(float) + 3 * (ggml_tensor_overhead() + GGML_MEM_ALIGN);
    ggml_context_ptr ctx(ggml_init({bytes, nullptr, false}));
    gguf_context_ptr file(gguf_init_empty());
    gguf_set_kv(file.get(), kv);
    auto * scale = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w->ne[1], w->ne[2]);
    const std::string name = ggml_get_name(w);
    const std::string stem = name.substr(0, name.rfind('.'));
    const std::string scale_name = stem + ".scale";
    const std::string input_scale_name = stem + ".input_scale";
    ggml_set_name(scale, scale_name.c_str());
    auto * weight = ggml_dup_tensor(ctx.get(), w);
    ggml_set_name(weight, name.c_str());
    ggml_backend_tensor_get(w, weight->data, 0, ggml_nbytes(w));
    for (size_t row = 0; row < n_rows; ++row) {
        const float factor = std::ldexp(1.0f, int(row % 5) - 2);
        static_cast<float *>(scale->data)[row] = factor;
        if (fold) {
            auto * values = static_cast<float *>(weight->data) + row * w->ne[0];
            for (int64_t i = 0; i < w->ne[0]; ++i) {
                values[i] *= factor;
            }
        }
    }
    for (const auto & [key, tensor] : model.tensors_by_name) {
        if (key != scale_name && key != input_scale_name && gguf_find_tensor(file.get(), key.c_str()) < 0) {
            gguf_add_tensor(file.get(), key == name ? weight : tensor);
        }
    }
    if (!fold) {
        gguf_add_tensor(file.get(), scale);
        auto * input_scale = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, w->ne[2]);
        ggml_set_name(input_scale, input_scale_name.c_str());
        std::fill_n(static_cast<float *>(input_scale->data), w->ne[2], 0.625f);
        gguf_add_tensor(file.get(), input_scale);
    }
    if (!gguf_write_to_file(file.get(), path.c_str(), false)) {
        throw std::runtime_error("failed to write " + path);
    }
}

// Read the same GGUF resident and from disk. An architecture only passes if the graph
// reads file-backed weights, stays within budget and produces matching outputs.
static int test_file_ssd(llm_arch target, size_t seed) {
    struct io_log {
        ggml_log_callback previous;
        void * previous_data;
        nlohmann::json counters;

        io_log() {
            llama_log_get(&previous, &previous_data);
            llama_log_set([](ggml_log_level level, const char * text, void * data) {
                auto & log = *static_cast<io_log *>(data);
                const char prefix[] = "InferSSD SSD I/O ";
                if (std::strncmp(text, prefix, sizeof(prefix) - 1) == 0) {
                    log.counters = nlohmann::json::parse(text + sizeof(prefix) - 1, nullptr, false);
                } else if (level >= GGML_LOG_LEVEL_ERROR) {
                    log.previous(level, text, log.previous_data);
                }
            }, this);
        }

        ~io_log() { llama_log_set(previous, previous_data); }
    } log;
    test_temp_directory files("test-file-ssd-");
    const auto path = (files.directory / "model.gguf").string();
    const auto tokens = get_tokens(12, 128, seed);
    const uint64_t budget = 2u << 20;
    int tested = 0;
    bool passed = true;
    for (const auto arch : llm_arch_all()) {
        if (target != LLM_ARCH_UNKNOWN && arch != target) {
            continue;
        }
        if (!arch_supported(arch) && !encoder_fixture(arch) &&
                arch != LLM_ARCH_RWKV6 && arch != LLM_ARCH_RWKV6QWEN2 && arch != LLM_ARCH_RWKV7 &&
                arch != LLM_ARCH_ARWKV7 && arch != LLM_ARCH_CHAMELEON && arch != LLM_ARCH_GEMMA4 &&
                arch != LLM_ARCH_DEEPSEEK2OCR && arch != LLM_ARCH_INKLING2 && arch != LLM_ARCH_INKLING2_LOOP &&
                arch != LLM_ARCH_VLLM_DECISION2) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA ||
                            arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1 || arch == LLM_ARCH_T5ENCODER;
        for (const bool moe : {false, true}) {
            if ((moe && !moe_implemented(arch)) || (!moe && moe_mandatory(arch))) {
                continue;
            }
            ++tested;
            ggml_backend_dev_t devices[] = {nullptr};
            auto params = llama_model_default_params();
            params.devices = devices;
            params.n_gpu_layers = 0;
            params.use_extra_bufts = false;
            params.progress_callback = silent_model_load_progress;
            try {
                {
                    auto meta = get_gguf_ctx(arch, moe);
                    size_t state = seed;
                    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, &state, params));
                    if (!model) {
                        throw std::runtime_error("could not construct GGUF fixture");
                    }
                    save_model_file(model.get(), meta.get(), path, false);
                    if (arch == LLM_ARCH_ERGO) {
                        save_model_file(model.get(), meta.get(), path + ".legacy", false, true);
                    }
                    if (arch == LLM_ARCH_LLAMA) {
                        const auto * weight = moe ? model->layers[0].ffn_down_exps : model->layers[0].ffn_down;
                        save_row_scaled_weight(*model, meta.get(), path + ".scaled", weight, false);
                        save_row_scaled_weight(*model, meta.get(), path + ".folded", weight, true);
                    }
                    if ((arch == LLM_ARCH_LLAMA && !moe) || arch == LLM_ARCH_DEEPSEEK2) {
                        const auto * weight = arch == LLM_ARCH_LLAMA ? model->output : model->layers[0].wq_a;
                        save_row_scaled_weight(*model, meta.get(), path + ".projection.scaled", weight, false);
                        save_row_scaled_weight(*model, meta.get(), path + ".projection.folded", weight, true);
                    }
                }
                const auto evaluate = [&](const std::string & input, uint64_t weight_budget, bool experts_off = false) {
                    params.ssd_weight_budget = weight_budget;
                    params.ssd_weights_dense_only = experts_off;
                    llama_model_ptr model(llama_model_load_from_file(input.c_str(), params));
                    if (!model) {
                        throw std::runtime_error("GGUF load failed");
                    }
                    if (weight_budget && arch == LLM_ARCH_LLAMA && moe) {
                        const auto file_backed = [](const ggml_tensor * weight) {
                            return ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT;
                        };
                        if (std::filesystem::file_size(input) <= weight_budget || !file_backed(model->tok_embd) ||
                                file_backed(model->layers[0].ffn_down_exps) == experts_off) {
                            throw std::runtime_error("ordinary GGUF routed weight placement does not honor the expert mode");
                        }
                    }
                    llama_context_ptr ctx(llama_init_from_model(model.get(), get_ctx_params(*model, encode)));
                    if (!ctx) {
                        throw std::runtime_error("context creation failed");
                    }
                    return get_test_outputs(model.get(), ctx.get(), tokens, encode);
                };
                const auto compare_scales = [&](const std::string & stem) {
                    const auto folded = evaluate(path + stem + ".folded", 0);
                    const auto scaled = evaluate(path + stem + ".scaled", 0);
                    log.counters = nullptr;
                    const auto direct_scaled = evaluate(path + stem + ".scaled", budget);
                    if (scaled.empty() || !(nmse(folded, scaled) < 1e-8) || scaled != direct_scaled ||
                            !log.counters.is_object() || log.counters.at("direct_read_bytes") == 0 ||
                            log.counters.at("peak_weight_bytes") > budget) {
                        throw std::runtime_error("GGUF output-channel scales disagree with their folded weights");
                    }
                };
                if (arch == LLM_ARCH_LLAMA) {
                    compare_scales("");
                }
                if ((arch == LLM_ARCH_LLAMA && !moe) || arch == LLM_ARCH_DEEPSEEK2) {
                    compare_scales(".projection");
                }
                if (arch == LLM_ARCH_LLAMA && !moe) {
                    const auto input = path + ".projection.scaled";
                    const auto output = path + ".resaved";
                    params.ssd_weight_budget = 0;
                    llama_model_ptr model(llama_model_load_from_file(input.c_str(), params));
                    if (!model) {
                        throw std::runtime_error("could not load the calibrated model for export");
                    }
                    llama_model_save_to_file(model.get(), output.c_str());
                    gguf_context_ptr header(gguf_init_from_file(output.c_str(), {true, nullptr}));
                    if (!header || gguf_find_tensor(header.get(), "output.scale") < 0 ||
                            gguf_find_tensor(header.get(), "output.input_scale") < 0 ||
                            evaluate(output, budget) != evaluate(input, 0)) {
                        throw std::runtime_error("GGUF roundtrip lost output projection calibration");
                    }
                }
                const auto resident = evaluate(path, 0);
                if (arch == LLM_ARCH_LLAMA && moe) {
                    log.counters = nullptr;
                    const auto experts_off = evaluate(path, budget, true);
                    if (experts_off != resident || !log.counters.is_object() ||
                            log.counters.at("direct_read_bytes") == 0 || log.counters.at("peak_weight_bytes") > budget ||
                            log.counters.at("indexed_expert_read_calls") != 0 || log.counters.at("routed_weight_cache_calls") != 0) {
                        throw std::runtime_error("GGUF with experts off disagrees with the ordinary expert calculation");
                    }
                }
                log.counters = nullptr;
                const auto direct = evaluate(path, budget);
                if (arch == LLM_ARCH_ERGO && (evaluate(path + ".legacy", 0) != resident ||
                        evaluate(path + ".legacy", budget) != direct)) {
                    throw std::runtime_error("legacy Ergo shared-expert norms changed the outputs");
                }
                const double error = nmse(resident, direct);
                const auto & io = log.counters;
                if (arch == LLM_ARCH_LLAMA && moe && (!io.is_object() || io.at("indexed_expert_read_calls") == 0 ||
                        io.at("indexed_expert_read_bytes") == 0 || io.at("routed_weight_cache_calls") != 0)) {
                    throw std::runtime_error("unprofiled routed expert reads bypassed the verified source index");
                }
                const bool ok = !direct.empty() && std::isfinite(error) && error <= 1e-4 && io.is_object() &&
                    io.at("direct_read_calls") > 0 && io.at("direct_read_bytes") > 0 &&
                    io.at("peak_weight_bytes") > 0 && io.at("peak_weight_bytes") <= budget &&
                    io.at("weight_budget_bytes") == budget;
                printf("%s %s: %s, %zu values, NMSE %.3g, I/O %s\n", llm_arch_name(arch),
                       moe ? "MoE" : "dense", ok ? "OK" : "FAIL", direct.size(), error, io.dump().c_str());
                passed = passed && ok;
            } catch (const std::exception & e) {
                fprintf(stderr, "%s %s: %s\n", llm_arch_name(arch), moe ? "MoE" : "dense", e.what());
                passed = false;
            }
        }
    }
    return passed && tested > 0 ? 0 : 1;
}

// A file's NextN blocks are not part of the model. A model whose metadata counts one after its blocks
// has the same blocks and logits, bit for bit, as the model without it; loaded from a file that also
// holds the block's tensors, it has the same blocks, size and logits as loaded from the file without
// them. A file of NextN blocks alone does not load.
static int test_nextn(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level; // prints below this log level go to debug log
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);
    const std::string ok   = "\033[1;32mOK\033[0m";
    const std::string fail = "\033[1;31mFAIL\033[0m";

    bool all_ok = true;
    common_log_flush(common_log_main());
    printf("|%16s|%6s|%10s|%10s|\n", "Model arch.", "Config", "Metadata", "File");
    printf("|----------------|------|----------|----------|\n");
    for (const llm_arch & arch : llm_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_supported(arch)) {
            continue;
        }
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }
        if (arch == LLM_ARCH_GEMMA4) {
            continue; // FIXME: ISWA KV cache initialization needs more fixture params
        }
#if defined(GGML_USE_WEBGPU)
        continue; // FIXME
#endif // GGML_USE_WEBGPU

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string stem = std::string("test-llama-archs-nextn-") + llm_arch_name(arch) + (moe ? "-moe" : "-dense");
            const std::string path_trunk = stem + ".gguf";
            const std::string path_nextn = stem + "-nextn.gguf";
            bool meta_ok = false;
            bool file_ok = false;
            std::string error;
            try {
                gguf_context_ptr trunk      = get_gguf_ctx(arch, moe);
                gguf_context_ptr with_nextn = get_gguf_ctx(arch, moe, 128, 1);
                auto base = get_model_and_ctx(trunk.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                const int32_t n_layer = llama_model_n_layer(base.first.get());
                {
                    auto meta = get_model_and_ctx(with_nextn.get(), nullptr, seed, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                    meta_ok = llama_model_n_layer(meta.first.get()) == n_layer &&
                        get_test_outputs(meta.first.get(), meta.second.get(), tokens, encode) ==
                        get_test_outputs(base.first.get(), base.second.get(), tokens, encode);
                }
                save_model_file(base.first.get(), trunk.get(), path_trunk, false);
                save_model_file(base.first.get(), with_nextn.get(), path_nextn, true);
                auto from_trunk = get_file_model_and_ctx(path_trunk, encode);
                auto from_nextn = get_file_model_and_ctx(path_nextn, encode);
                file_ok = llama_model_n_layer(from_nextn.first.get()) == n_layer &&
                    llama_model_size(from_nextn.first.get()) == llama_model_size(from_trunk.first.get()) &&
                    get_test_outputs(from_nextn.first.get(), from_nextn.second.get(), tokens, encode) ==
                    get_test_outputs(from_trunk.first.get(), from_trunk.second.get(), tokens, encode);
            } catch (const std::exception & e) {
                error = e.what();
            }
            std::remove(path_trunk.c_str());
            std::remove(path_nextn.c_str());
            all_ok = all_ok && meta_ok && file_ok;
            printf("|%16s|%6s|%21s|%21s| %s\n", llm_arch_name(arch), moe ? "MoE" : "Dense",
                (meta_ok ? ok : fail).c_str(), (file_ok ? ok : fail).c_str(), error.c_str());
        }
    }

    if (target_arch == LLM_ARCH_UNKNOWN || target_arch == LLM_ARCH_LLAMA) {
        gguf_context_ptr heads_only = get_gguf_ctx(LLM_ARCH_LLAMA, false, 128, 1);
        const LLM_KV kv(LLM_ARCH_LLAMA);
        const uint32_t n_block = gguf_get_val_u32(heads_only.get(), gguf_find_key(heads_only.get(), kv(LLM_KV_BLOCK_COUNT).c_str()));
        gguf_set_val_u32(heads_only.get(), kv(LLM_KV_NEXTN_PREDICT_LAYERS).c_str(), n_block);
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        ggml_backend_dev_t no_devices[] = { nullptr };
        model_params.devices = no_devices;
        size_t tmp = seed;
        const llama_model_ptr model(llama_model_init_from_user(heads_only.get(), set_tensor_data, &tmp, model_params));
        const bool refused = model == nullptr;
        printf("NextN blocks only: %s\n", (refused ? ok : fail).c_str());
        all_ok = all_ok && refused;
    }
#if defined(LLAMA_SSD_STORE)
    if (target_arch == LLM_ARCH_UNKNOWN || target_arch == LLM_ARCH_QWEN4EXP) {
        bool head_ok = false;
        std::string error;
        try {
            head_ok = test_head_facts(seed);
        } catch (const std::exception & e) {
            error = e.what();
        }
        printf("MTP head file facts: %s %s\n", (head_ok ? ok : fail).c_str(), error.c_str());
        all_ok = all_ok && head_ok;
    }
#endif

    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
    return all_ok ? 0 : 1;
}

// decodes tokens [p0, p1) of sequence 0 in batches of n_batch, the last token's logits returned
static std::vector<float> decode_range(llama_context * lctx, const std::vector<llama_token> & tokens, uint32_t p0, uint32_t p1) {
    const uint32_t n_batch = llama_n_batch(lctx);
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<float> ret;
    for (uint32_t p = p0; p < p1; p += n_batch) {
        const uint32_t n = std::min(n_batch, p1 - p);
        batch.n_tokens = 0;
        for (uint32_t i = 0; i < n; i++) {
            common_batch_add(batch, tokens[p + i], p + i, {0}, i == n - 1);
        }
        if (llama_decode(lctx, batch)) {
            llama_batch_free(batch);
            throw std::runtime_error("failed to decode batch");
        }
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(lctx)));
    const float * logits = llama_get_logits_ith(lctx, -1);
    ret.assign(logits, logits + n_vocab);
    llama_batch_free(batch);
    return ret;
}

static std::vector<uint8_t> seq_state(llama_context * lctx) {
    std::vector<uint8_t> ret(llama_state_seq_get_size(lctx, 0));
    if (llama_state_seq_get_data(lctx, ret.data(), ret.size(), 0) != ret.size()) {
        throw std::runtime_error("failed to save the sequence state");
    }
    return ret;
}

// One CPU thread avoids spinning contention on small hosted CI runners.
static constexpr int32_t KEEP_TEST_THREADS = 1;

static int test_seq_rm_startup(size_t seed) {
    struct test_case {
        llm_arch arch;
        uint32_t rollback;
        common_context_seq_rm_type expected;
        bool probe;
    };
    const test_case cases[] = {
        { LLM_ARCH_LLAMA,      0, COMMON_CONTEXT_SEQ_RM_TYPE_PART, false },
        { LLM_ARCH_QWEN3NEXT,  0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, false },
        { LLM_ARCH_MAMBA,      0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, false },
        { LLM_ARCH_LFM3,       0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, false },
        { LLM_ARCH_QWEN4EXP,   0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, false },
        { LLM_ARCH_QWEN4EXP,   2, COMMON_CONTEXT_SEQ_RM_TYPE_RS,   true  },
        { LLM_ARCH_CLOVER_MOE, 0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, false },
        { LLM_ARCH_CLOVER_MOE, 2, COMMON_CONTEXT_SEQ_RM_TYPE_RS,   true  },
        { LLM_ARCH_DEEPSEEK41, 0, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, true  },
    };
    for (const auto & test : cases) {
        auto gguf = get_gguf_ctx(test.arch, moe_mandatory(test.arch));
        auto model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        ggml_backend_dev_t devices[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
        model_params.devices = devices;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, model_params));
        if (!model) {
            throw std::runtime_error("could not create the sequence removal fixture");
        }

        std::atomic<int> evaluations{0};
        auto params = llama_context_default_params();
        params.n_ctx = 128;
        params.n_batch = params.n_ubatch = 64;
        params.n_threads = params.n_threads_batch = KEEP_TEST_THREADS;
        params.n_rs_seq = test.rollback;
        params.offload_kqv = false;
        params.op_offload = false;
        params.cb_eval_user_data = &evaluations;
        params.cb_eval = [](ggml_tensor *, bool ask, void * data) {
            if (ask) {
                ++*static_cast<std::atomic<int> *>(data);
            }
            return false;
        };
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        if (!ctx || llama_n_rs_seq(ctx.get()) != test.rollback) {
            throw std::runtime_error("wrong sequence removal fixture context");
        }
        evaluations = 0;
        const auto actual = common_context_can_seq_rm(ctx.get());
        const int startup_evaluations = evaluations.load();
        printf("%s, rollback planes: %u, startup graph evaluations: %d\n",
               llm_arch_name(test.arch), test.rollback, startup_evaluations);
        auto * mem = llama_get_memory(ctx.get());
        const auto capability = test.probe ? llama_seq_rm_tail::unknown :
            test.expected == COMMON_CONTEXT_SEQ_RM_TYPE_PART ? llama_seq_rm_tail::partial : llama_seq_rm_tail::full_only;
        if (mem->get_seq_rm_tail() != capability || llama_context_seq_rm_tail(ctx.get()) != capability ||
                llama_memory_guarantees_partial_seq_rm(mem) != (capability == llama_seq_rm_tail::partial) ||
                actual != test.expected || (startup_evaluations > 0) != test.probe ||
                llama_memory_seq_pos_max(mem, 0) != -1) {
            throw std::runtime_error("wrong startup sequence removal classification or graph execution");
        }
        llama_token tokens[] = { 0, 0 };
        if (llama_decode(ctx.get(), llama_batch_get_one(tokens, 2)) != 0) {
            throw std::runtime_error("could not decode the sequence removal fixture");
        }
        llama_synchronize(ctx.get());
        if (evaluations.load() <= startup_evaluations || llama_memory_seq_pos_max(mem, 0) != 1 ||
                llama_memory_seq_rm(mem, 0, 1, -1) != (test.expected != COMMON_CONTEXT_SEQ_RM_TYPE_FULL) ||
                !llama_memory_seq_rm(mem, 0, 0, -1)) {
            throw std::runtime_error("wrong partial tail or whole sequence removal");
        }
    }
    return 0;
}

// A recurrent state kept inside a ubatch (llama_state_seq_keep_at): a context asked to keep the state after k of a
// prompt's tokens decodes the prompt in one batch, its ubatches split there only for the gated delta net, and saves
// that state afterwards. On the CPU the state is byte for byte the one of a context that stopped its batch at k, and
// the whole checkpoint, restored in a fresh context, gives the first token after it the logits and the state that
// context gives it. (The fixture's gated delta net adds less to the residual than its precision, so the logits alone
// do not tell another prompt's recurrent state from this one's; the state after the token does.)
// k inside the only ubatch, inside a later one, and at a ubatch's end. A removal the memory rejects leaves the state
// kept. Without a request the graph is the one without kept states. Where the sequence's positions are not its token
// indices up to k (M-RoPE positions can jump) the state is not kept; positions that jump after k do not matter. A
// model whose graphs do not keep states refuses the request.
static int test_keep_at(const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        ggml_log_callback callback;
        void * user_data;
        ggml_log_level min_level;
    };
    user_data_t ud;
    llama_log_get(&ud.callback, &ud.user_data);
    ud.min_level = log_level;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        user_data_t * ud = (user_data_t *) user_data;
        ud->callback(level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ud->user_data);
    }, &ud);

    const uint32_t n_ctx = 1024;
    const uint32_t n     = 300;
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

    int failures = 0;
    for (const llm_arch arch : { LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN3NEXT, LLM_ARCH_QWEN35, LLM_ARCH_QWEN4EXP, LLM_ARCH_LLAMA }) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch), n_ctx);
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        std::vector<ggml_backend_dev_t> devs = { cpu, nullptr };
        model_params.devices = devs.data();
        size_t tmp = seed;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const std::vector<llama_token> tokens = get_tokens(n + 1, n_vocab, seed);
        // another prompt of the same length
        const std::vector<llama_token> other = get_tokens(n + 1, n_vocab, seed + 1);

        const auto make_ctx = [&](uint32_t n_ubatch, uint32_t n_seq = 1) {
            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = n_ctx;
            ctx_params.n_batch         = 512;
            ctx_params.n_ubatch        = n_ubatch;
            ctx_params.n_seq_max       = n_seq;
            ctx_params.kv_unified      = n_seq > 1; // a copy shares the cells
            ctx_params.n_threads       = KEEP_TEST_THREADS;
            ctx_params.n_threads_batch = KEEP_TEST_THREADS;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            return lctx;
        };
        // tokens [i0, i1) of the prompt at positions pos[i0 .. i1), in one batch; the last token's logits
        const auto decode_at = [&](llama_context * lctx, const std::vector<llama_token> & toks,
                                   const std::vector<llama_pos> & pos, uint32_t i0, uint32_t i1) {
            llama_batch batch = llama_batch_init(i1 - i0, 0, 1);
            for (uint32_t i = i0; i < i1; i++) {
                common_batch_add(batch, toks[i], pos[i], {0}, i == i1 - 1);
            }
            const int32_t ret = llama_decode(lctx, batch);
            llama_batch_free(batch);
            if (ret != 0) {
                throw std::runtime_error("failed to decode batch");
            }
            const float * logits = llama_get_logits_ith(lctx, -1);
            return std::vector<float>(logits, logits + n_vocab);
        };
        std::vector<llama_pos> pos_index(n + 1);
        for (uint32_t i = 0; i <= n; i++) {
            pos_index[i] = i;
        }
        const auto state_at = [](llama_context * lctx, int32_t n_tokens, llama_state_seq_flags flags) {
            std::vector<uint8_t> ret(llama_state_seq_get_size_at(lctx, 0, flags, n_tokens));
            if (ret.empty() || llama_state_seq_get_data_at(lctx, ret.data(), ret.size(), 0, flags, n_tokens) != ret.size()) {
                throw std::runtime_error("failed to save the state");
            }
            return ret;
        };
        const auto restore = [](llama_context * lctx, const std::vector<uint8_t> & state, llama_state_seq_flags flags) {
            if (llama_state_seq_set_data_ext(lctx, state.data(), state.size(), 0, flags) != state.size()) {
                throw std::runtime_error("failed to restore the state");
            }
        };
        const auto argmax = [](const std::vector<float> & v) {
            return (int) (std::max_element(v.begin(), v.end()) - v.begin());
        };
        const std::string name = llm_arch_name(arch);
        bool ok = true;

        if (arch == LLM_ARCH_LLAMA) {
            llama_context_ptr lctx = make_ctx(512);
            ok = !llama_state_seq_keep_at(lctx.get(), 0, 177);
            LOG_INF("%s: %s: request refused: %s\n", __func__, name.c_str(), ok ? "yes" : "no");
            printf("%s: %s: %s\n", __func__, name.c_str(), ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
            continue;
        }

        // Restoring a partial checkpoint replaces only the recurrence. A numbered full export must pair
        // it with exactly that many attention cells (and indexer cells when present).
        {
            constexpr uint32_t k = 177;
            llama_context_ptr lctx = make_ctx(512);
            decode_at(lctx.get(), tokens, pos_index, 0, k);
            const auto prefix = seq_state(lctx.get());
            const auto recurrent = state_at(lctx.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            decode_at(lctx.get(), tokens, pos_index, k, n);
            const auto later = state_at(lctx.get(), n, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            restore(lctx.get(), recurrent, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const bool exact = state_at(lctx.get(), k, 0) == prefix;
            const bool trimmed = llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, k, -1);
            restore(lctx.get(), later, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const bool unavailable = !llama_state_seq_can_save_at(lctx.get(), 0, k) &&
                                     !llama_state_seq_can_save_at(lctx.get(), 0, n);
            printf("partial restore %s: exact prefix=%d, longer recurrent state refused=%d\n",
                    name.c_str(), exact, unavailable);
            ok = ok && exact && trimmed && unavailable;
        }
        if (arch == LLM_ARCH_QWEN4EXP) {
            // Its indexer follows the bounded export. Its model graph does not keep an in-batch state.
            failures += ok ? 0 : 1;
            continue;
        }

        if (arch == LLM_ARCH_QWEN35MOE) {
            llama_context_ptr lctx = make_ctx(512);
            llama_memory_t mem = llama_get_memory(lctx.get());
            auto total = [&]() {
                size_t bytes = 0;
                for (const auto & item : mem->memory_breakdown()) { bytes += item.second; }
                return bytes;
            };
            // The first kept state needs a budget grant. A refusal leaves nothing allocated and can be retried.
            bool grant = false;
            int calls = 0;
            size_t charged = 0;
            mem->set_commit([&](size_t host, size_t device, bool, const std::function<bool()> & allocate) {
                ++calls;
                charged = host + device;
                return grant && allocate();
            });
            const size_t before = total();
            const bool refused = !llama_state_seq_keep_at(lctx.get(), 0, 177);
            const size_t on_refusal = total() - before;
            grant = true;
            const bool accepted = llama_state_seq_keep_at(lctx.get(), 0, 177);
            const size_t growth = total() - before;
            const bool reused = llama_state_seq_keep_at(lctx.get(), 0, 200);
            printf("checkpoint admission: refused=%d, growth on refusal=%zu, accepted=%d, reused=%d, "
                   "calls=%d, charged=%zu, growth=%zu\n", refused, on_refusal, accepted, reused, calls, charged, growth);
            ok = ok && refused && on_refusal == 0 && accepted && reused && calls == 2 && charged == growth && growth > 0;

            // A full memory clear also zeros the checkpoint buffers populated by the decode.
            decode_at(lctx.get(), tokens, pos_index, 0, n);
            const auto * recurrent = static_cast<llama_memory_hybrid *>(mem)->get_mem_recr();
            const auto nonzero_bytes = [&]() {
                size_t count = 0;
                for (const auto * rows : { &recurrent->r_keep, &recurrent->s_keep }) {
                    for (const auto * row : *rows) {
                        if (row) {
                            std::vector<uint8_t> bytes(ggml_nbytes(row));
                            ggml_backend_tensor_get(row, bytes.data(), 0, bytes.size());
                            count += std::count_if(bytes.begin(), bytes.end(), [](uint8_t b) { return b != 0; });
                        }
                    }
                }
                return count;
            };
            const size_t populated = nonzero_bytes();
            llama_memory_clear(mem, true);
            const size_t remaining = nonzero_bytes();
            printf("nonzero checkpoint bytes before and after a full clear: %zu -> %zu\n", populated, remaining);
            ok = ok && populated > 0 && remaining == 0;
        }

        for (const auto & [n_ubatch, k] : std::vector<std::pair<uint32_t, uint32_t>>{ { 512, 177 }, { 128, 177 }, { 128, 256 } }) {
            const std::string label = name + ", ubatch " + std::to_string(n_ubatch) + ", kept after " + std::to_string(k);

            // the prompt in one batch, the state after k kept
            llama_context_ptr kept = make_ctx(n_ubatch);
            const bool asked = llama_state_seq_keep_at(kept.get(), 0, k);
            const std::vector<float> logits_kept = decode_at(kept.get(), tokens, pos_index, 0, n);
            const bool can = llama_state_seq_can_save_at(kept.get(), 0, k) && !llama_state_seq_can_save_at(kept.get(), 0, k + 1);
            ok = ok && asked && can;
            if (!asked || !can) {
                LOG_ERR("%s: %s: request %s, state %s\n", __func__, label.c_str(), asked ? "taken" : "refused",
                        can ? "kept" : "not kept");
                continue;
            }
            const std::vector<uint8_t> state_kept = state_at(kept.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const std::vector<uint8_t> full_kept  = state_at(kept.get(), k, 0);

            // the reference: the batch stopped at k, then the prompt's next token on its own
            llama_context_ptr ref = make_ctx(n_ubatch);
            decode_at(ref.get(), tokens, pos_index, 0, k);
            const std::vector<uint8_t> state_ref = state_at(ref.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const std::vector<uint8_t> full_ref  = state_at(ref.get(), k, 0);
            const std::vector<float> next_ref = decode_at(ref.get(), tokens, pos_index, k, k + 1);
            const std::vector<uint8_t> after_ref = state_at(ref.get(), k + 1, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const std::vector<float> logits_ref = decode_at(ref.get(), tokens, pos_index, k + 1, n);

            // the whole checkpoint restored in a fresh context: the first token after it
            llama_context_ptr restored = make_ctx(n_ubatch);
            restore(restored.get(), full_kept, 0);
            const std::vector<float> next_restored = decode_at(restored.get(), tokens, pos_index, k, k + 1);
            const std::vector<uint8_t> after_restored = state_at(restored.get(), k + 1, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

            // the comparison's power: the attention half of this prompt with the recurrent state of another prompt
            llama_context_ptr swapped = make_ctx(n_ubatch);
            decode_at(swapped.get(), other, pos_index, 0, k);
            const std::vector<uint8_t> state_other = state_at(swapped.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(swapped.get()), 0, -1, -1);
            decode_at(swapped.get(), tokens, pos_index, 0, k);
            restore(swapped.get(), state_other, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const std::vector<float> next_swapped = decode_at(swapped.get(), tokens, pos_index, k, k + 1);
            const std::vector<uint8_t> after_swapped = state_at(swapped.get(), k + 1, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

            const bool same_state = state_kept == state_ref && full_kept == full_ref;
            const bool same_next  = next_restored == next_ref && after_restored == after_ref;
            const bool swap_seen  = after_swapped != after_ref;
            const double e_prompt = nmse(logits_ref, logits_kept);
            LOG_INF("%s: %s: state %s the reference's (%zu bytes, %zu with the attention half); first token after the "
                    "restored checkpoint %s (token %d, reference %d); with another prompt's recurrent state the state "
                    "after it %s, logits nmse %.3g; prompt logits nmse %.3g\n", __func__, label.c_str(),
                    same_state ? "equal to" : "DIFFERS from", state_kept.size(), full_kept.size(),
                    same_next ? "identical" : "DIFFERENT", argmax(next_restored), argmax(next_ref),
                    swap_seen ? "differs" : "IS THE SAME", nmse(next_ref, next_swapped), e_prompt);
            ok = ok && same_state && same_next && swap_seen && e_prompt < 1e-6;

            // a removal the memory rejects (the recurrent state cannot drop its last tokens) keeps the state, and so
            // does one past the sequence's end
            llama_memory_t mem = llama_get_memory(kept.get());
            const bool rejected = !llama_memory_seq_rm(mem, 0, 100, -1);
            const bool past_end = llama_memory_seq_rm(mem, 0, n + 5, -1);
            const bool still = llama_state_seq_can_save_at(kept.get(), 0, k) &&
                               state_at(kept.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == state_kept;
            LOG_INF("%s: %s: removal from 100 %s, past the end %s; state %s\n", __func__, label.c_str(),
                    rejected ? "rejected" : "TAKEN", past_end ? "taken" : "REJECTED", still ? "kept" : "LOST");
            ok = ok && rejected && past_end && still;

            if (arch == LLM_ARCH_QWEN3NEXT) {
                // position updates past the state's tokens keep it (an empty add and divide 33 tokens after them,
                // the positions from 23 tokens after them on moved forward by 4: at 210 and 200 for k = 177), one
                // from before them discards it (M-RoPE caches cannot be shifted)
                const auto still_kept = [&]() {
                    return llama_state_seq_can_save_at(kept.get(), 0, k) &&
                           state_at(kept.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == state_kept;
                };
                llama_memory_seq_add(mem, 0, k + 33, k + 33, 5);
                const bool after_add = still_kept();
                llama_memory_seq_div(mem, 0, k + 33, k + 33, 2);
                const bool after_div = still_kept();
                llama_memory_seq_add(mem, 0, k + 23, -1, 4);
                const bool after_shift = still_kept();
                llama_memory_seq_add(mem, 0, 100, -1, 4);
                const bool dropped = !llama_state_seq_can_save_at(kept.get(), 0, k);
                LOG_INF("%s: %s: state after an empty add %s, an empty divide %s, positions moved after it %s; "
                        "moved from 100 %s\n", __func__, label.c_str(), after_add ? "kept" : "LOST",
                        after_div ? "kept" : "LOST", after_shift ? "kept" : "LOST", dropped ? "discarded" : "STILL KEPT");
                ok = ok && after_add && after_div && after_shift && dropped;

                // Another sequence that shares the cells (copied, in a unified cache) moves them for sequence 0 too.
                // Positions 0 and 1 swapped through sequence 1 (by way of a free position) discard the state, which
                // a fresh context would otherwise load with the swapped attention cells; a removal through sequence 1
                // and its positions moved past the state's tokens keep it.
                llama_context_ptr two = make_ctx(n_ubatch, 2);
                llama_state_seq_keep_at(two.get(), 0, k);
                decode_at(two.get(), tokens, pos_index, 0, n);
                llama_memory_t mem2 = llama_get_memory(two.get());
                const std::vector<uint8_t> state_two = state_at(two.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                llama_memory_seq_cp(mem2, 0, 1, -1, -1);
                const auto kept_in_two = [&]() {
                    return llama_state_seq_can_save_at(two.get(), 0, k) &&
                           state_at(two.get(), k, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == state_two;
                };
                const bool after_copy = kept_in_two();
                const bool removed = llama_memory_seq_rm(mem2, 1, k + 23, k + 33);
                llama_memory_seq_add(mem2, 1, k + 73, -1, 5);
                const bool after_other = removed && kept_in_two();
                llama_memory_seq_add(mem2, 1, 1, 2, 999);
                llama_memory_seq_add(mem2, 1, 0, 1, 1);
                llama_memory_seq_add(mem2, 1, 1000, 1001, -1000);
                const bool swapped_out = !llama_state_seq_can_save_at(two.get(), 0, k);
                LOG_INF("%s: %s: shared with sequence 1: state after the copy %s, after its removal and positions moved "
                        "past the state %s; positions 0 and 1 swapped through it %s\n", __func__, label.c_str(),
                        after_copy ? "kept" : "LOST", after_other ? "kept" : "LOST", swapped_out ? "discarded" : "STILL KEPT");
                ok = ok && after_copy && after_other && swapped_out;
            }

            // a later request the batch does not reach keeps nothing, and the prompt's logits are those without one
            llama_context_ptr plain = make_ctx(n_ubatch);
            const std::vector<float> logits_plain = decode_at(plain.get(), tokens, pos_index, 0, n);
            llama_context_ptr beyond = make_ctx(n_ubatch);
            llama_state_seq_keep_at(beyond.get(), 0, n + 10);
            const std::vector<float> logits_beyond = decode_at(beyond.get(), tokens, pos_index, 0, n);
            const bool same = logits_beyond == logits_plain && !llama_state_seq_can_save_at(beyond.get(), 0, n + 10);
            LOG_INF("%s: %s: a request past the batch: %s\n", __func__, label.c_str(), same ? "identical" : "DIFFERENT");
            ok = ok && same;
        }

        if (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE) {
            // M-RoPE positions that jump by 20 after token `at`: before k in the ubatch that keeps the state (the
            // only one) or in an earlier ubatch, the state is not kept; after k, it is the reference's. Nor is the
            // state after k tokens whose last position the tokens after them repeat, kept or current.
            const auto jumped = [&](uint32_t at) {
                std::vector<llama_pos> pos = pos_index;
                for (uint32_t i = at; i <= n; i++) {
                    pos[i] += 20;
                }
                return pos;
            };
            const auto repeated = [&](uint32_t at) {
                std::vector<llama_pos> pos = pos_index;
                for (uint32_t i = at; i <= n; i++) {
                    pos[i] = at - 1;
                }
                return pos;
            };
            struct positions_case {
                uint32_t n_ubatch;
                std::vector<llama_pos> pos;
                uint32_t k;
                bool kept;
                std::string what;
            };
            const std::vector<positions_case> cases = {
                { 512, jumped(80),    177, false, "positions jump after 80" },
                { 128, jumped(80),    197, false, "positions jump after 80" },
                { 512, jumped(200),   177, true,  "positions jump after 200" },
                { 512, repeated(280), 280, false, "position 279 repeated after 280 tokens" },
            };
            for (const auto & c : cases) {
                const std::string label = name + ", ubatch " + std::to_string(c.n_ubatch) + ", " + c.what +
                    ", kept after " + std::to_string(c.k);
                llama_context_ptr lctx = make_ctx(c.n_ubatch);
                const bool asked = llama_state_seq_keep_at(lctx.get(), 0, c.k);
                decode_at(lctx.get(), tokens, c.pos, 0, n);
                const bool can = llama_state_seq_can_save_at(lctx.get(), 0, c.k);
                bool good = asked && can == c.kept;
                if (good && can) {
                    llama_context_ptr ref = make_ctx(c.n_ubatch);
                    decode_at(ref.get(), tokens, pos_index, 0, c.k);
                    good = state_at(lctx.get(), c.k, 0) == state_at(ref.get(), c.k, 0);
                }
                LOG_INF("%s: %s: state %s\n", __func__, label.c_str(), can ? "kept" : "not kept");
                ok = ok && good;
            }
        }
        printf("%s: %s: %s\n", __func__, name.c_str(), ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    llama_log_set(ud.callback, ud.user_data);
    return failures == 0 ? 0 : 1;
}

// A differential random test of the kept state (llama_state_seq_keep_at) on the tiny hybrid models, on the CPU. Random
// operations on two sequences: decodes of random sizes, each perhaps with a request to keep the state at a random
// place (inside a ubatch, at its start or end, at or past the batch's end, or already decoded), M-RoPE positions that
// jump or repeat for Qwen3.5, removals, position updates (Qwen3-Next), copies, resets. A model of the memory, written
// apart from it, applies the rule of llama_memory_recurrent::keep_changed to the operations' ranges. After each step,
// llama_state_seq_can_save_at holds for a sequence's current length, the kept place and a place at random exactly
// where the model says it should. Where it holds, the saved state is byte for byte that of a context that decoded the
// same tokens in the same ubatches and stopped there (or kept the state there, where stopping would give the ubatch
// another shape), and restored in a fresh context it continues with the logits and the state that context continues
// with (see the comparison below). A full reset leaves the kept rows zero. Fixed seeds; it prints the seeds that
// found a failure, and how many places it checked. Of 16 seeds, these three each catch every old fix reverted at
// least twice (as a pair of model and seed): a kept state's positions unchecked (a gap), the current state's
// positions unchecked (a repeat), a rejected removal that loses the kept state, an empty position update that loses
// it, a full reset that leaves the kept rows.
struct keep_random_seq {
    std::vector<llama_token> tok; // the tokens decoded into the recurrent state, in order
    std::vector<llama_pos>   pos; // their positions when decoded
    std::vector<uint32_t>    ub;  // where its ubatches started (indices into tok)
    llama_pos rec = -1;           // the recurrent state's position (-1: empty)
    bool rec_moved = false;       // an update moved it since it was decoded (its state is no fresh decode's then)
};

// an attention cell of the model: one position for every sequence it holds (a copy shares the cells)
struct keep_random_cell {
    llama_pos pos;
    uint8_t   seqs;          // bit s: sequence s
    bool      moved = false; // an update moved it
};

static int test_keep_random(const ggml_log_level log_level) {
    struct user_data_t {
        ggml_log_callback callback;
        void * user_data;
        ggml_log_level min_level;
    };
    user_data_t ud;
    llama_log_get(&ud.callback, &ud.user_data);
    ud.min_level = log_level;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        user_data_t * ud = (user_data_t *) user_data;
        ud->callback(level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ud->user_data);
    }, &ud);

    const uint32_t n_ctx   = 1024; // the cells both sequences share
    const uint32_t n_steps = 20;
    const std::vector<uint32_t> seeds = { 2, 9, 15 };
    const llama_pos max_pos = std::numeric_limits<llama_pos>::max();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

    int failures = 0;
    for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN3NEXT }) {
        const bool mrope = arch != LLM_ARCH_QWEN3NEXT;
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch), n_ctx);
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        std::vector<ggml_backend_dev_t> devs = { cpu, nullptr };
        model_params.devices = devs.data();
        size_t tmp = 42;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const std::string name = llm_arch_name(arch);
        std::vector<uint32_t> failed;
        // what the seeds exercised: places checked, of them savable, compared whole or by their recurrent part, states
        // the graph kept
        size_t n_checked = 0, n_savable = 0, n_whole = 0, n_kept = 0, n_moved = 0;

        for (const uint32_t seed : seeds) {
            std::mt19937 rng(seed * 7919 + (uint32_t) arch);
            // inclusive; the same numbers on every platform (std::uniform_int_distribution is the library's own)
            const auto rnd = [&](int64_t lo, int64_t hi) {
                return lo >= hi ? lo : lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1));
            };
            const uint32_t n_ubatch = std::vector<uint32_t>{ 64, 128, 512 }[rnd(0, 2)];
            const auto make_ctx = [&]() {
                llama_context_params ctx_params = llama_context_default_params();
                ctx_params.n_ctx           = n_ctx;
                ctx_params.n_batch         = 512;
                ctx_params.n_ubatch        = n_ubatch;
                ctx_params.n_seq_max       = 2;
                ctx_params.kv_unified      = true; // a copy shares the cells (between streams it is a pending copy)
                ctx_params.n_threads       = KEEP_TEST_THREADS;
                ctx_params.n_threads_batch = KEEP_TEST_THREADS;
                llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
                if (!lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                return lctx;
            };
            // tokens [i0, i1) at their positions into sequence s, in one batch; the last token's logits
            const auto decode = [&](llama_context * lctx, llama_seq_id s, const std::vector<llama_token> & toks,
                                    const std::vector<llama_pos> & ps, size_t i0, size_t i1) {
                llama_batch batch = llama_batch_init(i1 - i0, 0, 1);
                for (size_t i = i0; i < i1; i++) {
                    common_batch_add(batch, toks[i], ps[i], {s}, i == i1 - 1);
                }
                const int32_t ret = llama_decode(lctx, batch);
                llama_batch_free(batch);
                if (ret != 0) {
                    throw std::runtime_error("failed to decode batch");
                }
                const float * logits = llama_get_logits_ith(lctx, -1);
                return std::vector<float>(logits, logits + n_vocab);
            };
            const auto state_at = [](llama_context * lctx, llama_seq_id s, int32_t n) {
                std::vector<uint8_t> ret(llama_state_seq_get_size_at(lctx, s, 0, n));
                if (ret.empty() || llama_state_seq_get_data_at(lctx, ret.data(), ret.size(), s, 0, n) != ret.size()) {
                    throw std::runtime_error("failed to save the state");
                }
                return ret;
            };

            llama_context_ptr live = make_ctx();
            llama_memory_t mem = llama_get_memory(live.get());
            // the references: made once, cleared (as a fresh context) for each place
            llama_context_ptr ref_ctx = make_ctx(), restored_ctx = make_ctx(), next_ctx = make_ctx();
            const auto fresh = [](llama_context_ptr & lctx) {
                llama_memory_clear(llama_get_memory(lctx.get()), true);
                return lctx.get();
            };
            keep_random_seq model_seq[2];
            // the attention cells; after a copy the sequences share them, and their recurrent cell until either
            // decodes (it then takes a cell of its own) or goes
            std::vector<keep_random_cell> cells;
            bool rec_shared = false;
            struct {
                llama_seq_id seq = -1;
                llama_pos    n   = 0;
                bool captured    = false;
            } keep;
            struct {
                llama_seq_id seq = -1;
                llama_pos    n   = 0;
            } asked;
            // The rule, on the cells: the kept state goes when its sequence's positions [p0, p1) change (-1: every
            // sequence's), moved to start at q0, from or to below its place, and when another sequence moves a cell
            // the kept sequence holds too from or to below it.
            const auto changed = [&](llama_seq_id s, llama_pos p0, llama_pos p1, llama_pos q0) {
                if (keep.seq >= 0 && p0 < p1 && (s < 0 || s == keep.seq) && std::min(p0, q0) < keep.n) {
                    keep = {};
                }
            };
            const auto moved_shared = [&](llama_pos from, llama_pos to) {
                if (keep.seq >= 0 && std::min(from, to) < keep.n) {
                    keep = {};
                }
            };
            const auto attn_of = [&](llama_seq_id c) {
                std::vector<llama_pos> ret;
                for (const auto & cell : cells) {
                    if (cell.seqs & (1u << c)) {
                        ret.push_back(cell.pos);
                    }
                }
                return ret;
            };
            const auto drop_seq = [&](llama_seq_id c, llama_pos p0, llama_pos p1) { // sequence c off [p0, p1)
                for (auto & cell : cells) {
                    if (cell.pos >= p0 && cell.pos < p1) {
                        cell.seqs &= (uint8_t) ~(1u << c);
                    }
                }
                cells.erase(std::remove_if(cells.begin(), cells.end(), [](const keep_random_cell & x) { return x.seqs == 0; }),
                            cells.end());
            };
            // the attention cells below n are positions 0 .. n - 1, one each
            const auto prefix_ok = [&](llama_seq_id c, llama_pos n) {
                std::vector<llama_pos> below;
                for (llama_pos p : attn_of(c)) {
                    if (p < n) {
                        below.push_back(p);
                    }
                }
                std::sort(below.begin(), below.end());
                for (size_t i = 0; i < below.size(); i++) {
                    if (below[i] != (llama_pos) i) {
                        return false;
                    }
                }
                return (llama_pos) below.size() == n;
            };
            const auto expected = [&](llama_seq_id c, llama_pos n) {
                const auto & mc = model_seq[c];
                const bool current = n == mc.rec + 1;
                const bool kept = keep.seq == c && keep.n == n && keep.captured && n <= mc.rec;
                return (current || kept) && prefix_ok(c, n);
            };
            // a state no fresh decode gives: one of its cells, or its recurrent state, moved by an update
            const auto moved_state = [&](llama_seq_id c, llama_pos n) {
                for (const auto & cell : cells) {
                    if ((cell.seqs & (1u << c)) && cell.pos < n && cell.moved) {
                        return true;
                    }
                }
                return n == model_seq[c].rec + 1 && model_seq[c].rec_moved;
            };

            std::string log;
            bool ok = true;
            const auto fail = [&](const std::string & what) {
                if (ok) {
                    LOG_ERR("%s: %s, seed %u: %s\n%s", __func__, name.c_str(), seed, what.c_str(), log.c_str());
                }
                ok = false;
            };

            for (uint32_t step = 0; step < n_steps && ok; step++) {
                const llama_seq_id s = (llama_seq_id) (rnd(0, 3) == 0 ? 1 : 0);
                auto & m = model_seq[s];
                const int op = (int) rnd(0, 99);
                char line[256];
                const bool kept_here = keep.seq == s && keep.n > 1;
                // a state kept before the end of its sequence (at the end the current state is the same one), and
                // whether the other sequence shares a cell below it
                const bool kept_before_end = !mrope && keep.seq >= 0 && keep.captured && keep.n > 1 &&
                                             keep.n <= model_seq[keep.seq].rec;
                const bool shared_below = kept_before_end && std::any_of(cells.begin(), cells.end(), [&](const keep_random_cell & x) {
                    return x.seqs == 3 && x.pos < keep.n;
                });
                // A position update of sequence us: add (by may be negative) or divide [p0, p1). A cell it moves moves for
                // every sequence it holds, the other's kept state's too; the recurrent cell is the other's too while
                // it is shared.
                const auto update = [&](llama_seq_id us, bool add, llama_pos p0, llama_pos p1, int by) {
                    if (add) {
                        llama_memory_seq_add(mem, us, p0, p1, by);
                    } else {
                        llama_memory_seq_div(mem, us, p0, p1, by);
                    }
                    const llama_pos q1 = p1 < 0 ? max_pos : p1;
                    if (p0 >= q1) {
                        return;
                    }
                    changed(us, p0, q1, add ? p0 + by : p0 / by);
                    const auto move = [&](llama_pos x) { return add ? x + by : x / by; };
                    for (auto & cell : cells) {
                        if ((cell.seqs & (1u << us)) && cell.pos >= p0 && cell.pos < q1) {
                            if (keep.seq >= 0 && keep.seq != us && (cell.seqs & (1u << keep.seq))) {
                                moved_shared(cell.pos, move(cell.pos));
                            }
                            cell.pos = move(cell.pos);
                            cell.moved = true;
                        }
                    }
                    auto & mu = model_seq[us];
                    if (mu.rec >= p0 && mu.rec < q1) {
                        const llama_pos to = move(mu.rec);
                        if (rec_shared) {
                            auto & other = model_seq[1 - us];
                            if (keep.seq == 1 - us) {
                                moved_shared(mu.rec, to);
                            }
                            other.rec = to;
                            other.rec_moved = true;
                        }
                        mu.rec = to;
                        mu.rec_moved = true;
                    }
                };
                // the other sequence's positions from below the kept place moved forward and back: its own positions
                // are then where they were, and the kept sequence's too, in the cells they share, which moved
                const auto round_trip_other = [&](llama_seq_id us) {
                    const llama_pos p0 = (llama_pos) rnd(0, keep.n - 1);
                    const int by = (int) rnd(1, 8);
                    update(us, true, p0, -1, by);
                    update(us, true, p0 + by, -1, -by);
                    log += line;
                    snprintf(line, sizeof(line), "  move seq %d [%d, end) by %d and back\n", us, p0, by);
                };
                if (op < 40 || m.rec < 0) {
                    // a decode, perhaps with a request to keep a state
                    const llama_pos start = m.rec + 1 + (mrope && rnd(0, 5) == 0 ? (llama_pos) rnd(1, 20) : 0);
                    const uint32_t len = (uint32_t) rnd(1, 140);
                    if (cells.size() + len > 900 || start > 900) {
                        llama_memory_clear(mem, true);
                        model_seq[0] = {};
                        model_seq[1] = {};
                        cells.clear();
                        rec_shared = false;
                        keep = {};
                        log += "  reset (full)\n";
                        continue;
                    }
                    std::vector<llama_token> toks(len);
                    std::vector<llama_pos> ps(len);
                    int shape = mrope ? (int) rnd(0, 3) : 0; // 0: consecutive, 1: a jump, 2: a repeat
                    shape = shape == 3 ? 0 : shape;
                    const uint32_t at = (uint32_t) rnd(0, len - 1);
                    const uint32_t run = (uint32_t) rnd(1, 12);
                    llama_pos p = start;
                    for (uint32_t i = 0; i < len; i++) {
                        toks[i] = (llama_token) rnd(0, n_vocab - 1);
                        if (i > 0) {
                            p += shape == 2 && i > at && i <= at + run ? 0 : 1;
                            p += shape == 1 && i == at ? (llama_pos) rnd(1, 20) : 0;
                        }
                        ps[i] = p;
                    }
                    std::string req = "no request";
                    if (rnd(0, 9) < 7) {
                        const int where = (int) rnd(0, 5);
                        llama_pos k = 0;
                        switch (where) {
                            case 0:  k = start + (llama_pos) rnd(1, std::max<int64_t>(1, len - 1)); break; // inside
                            case 1:  k = start + (llama_pos) (n_ubatch * rnd(0, (len - 1) / n_ubatch)); break; // a ubatch's start
                            case 2:  k = start + (llama_pos) std::min<int64_t>(len, n_ubatch * rnd(1, 4)); break; // a ubatch's end
                            case 3:  k = start + (llama_pos) len; break;                       // the batch's end
                            case 4:  k = start + (llama_pos) len + (llama_pos) rnd(1, 40); break; // past it
                            default: k = (llama_pos) rnd(1, std::max<int64_t>(1, m.rec + 1)); break; // decoded already
                        }
                        k = std::max<llama_pos>(k, 1);
                        if (!llama_state_seq_keep_at(live.get(), s, k)) {
                            fail("a request to keep a state was refused");
                            break;
                        }
                        keep = { s, k, false };
                        asked = { s, k };
                        req = "keep at " + std::to_string(k);
                    }
                    decode(live.get(), s, toks, ps, 0, len);
                    const uint32_t base = (uint32_t) m.tok.size();
                    for (uint32_t c = 0; c < len; c += n_ubatch) {
                        const uint32_t nc = std::min(n_ubatch, len - c);
                        m.ub.push_back(base + c);
                        if (keep.seq == s && !keep.captured) {
                            const int64_t i = (int64_t) keep.n - ps[c];
                            keep.captured = i > 0 && i <= (int64_t) nc;
                        }
                    }
                    m.tok.insert(m.tok.end(), toks.begin(), toks.end());
                    m.pos.insert(m.pos.end(), ps.begin(), ps.end());
                    for (llama_pos q : ps) {
                        cells.push_back({ q, (uint8_t) (1u << s) });
                    }
                    m.rec = ps.back();
                    rec_shared = false;
                    snprintf(line, sizeof(line), "  decode seq %d: %u tokens at %d .. %d (%s), %s\n", s, len, ps.front(),
                            ps.back(), shape == 0 ? "consecutive" : shape == 1 ? "a jump" : "a repeat", req.c_str());
                } else if (op < 65) {
                    // a removal: empty, inside, of the last tokens (rejected), from the start, past the end, any, of
                    // the last tokens from before the kept place (rejected)
                    const int kind = (int) rnd(0, kept_here ? 7 : 5);
                    llama_pos p0 = 0, p1 = -1;
                    switch (kind) {
                        case 0:  p0 = p1 = (llama_pos) rnd(0, m.rec + 10); break;
                        case 1:  p0 = (llama_pos) rnd(0, m.rec); p1 = (llama_pos) rnd(p0, m.rec); break;
                        case 2:  p0 = (llama_pos) rnd(1, std::max(1, m.rec)); p1 = -1; break;
                        case 3:  p0 = 0; p1 = -1; break;
                        case 4:  p0 = m.rec + (llama_pos) rnd(1, 10); p1 = -1; break;
                        case 5:  p0 = (llama_pos) rnd(0, m.rec + 5); p1 = rnd(0, 1) ? -1 : (llama_pos) rnd(p0, m.rec + 5); break;
                        default: p0 = (llama_pos) rnd(1, keep.n - 1); p1 = -1; break;
                    }
                    const bool got = llama_memory_seq_rm(mem, s, p0, p1);
                    const llama_pos q0 = std::max(p0, 0), q1 = p1 < 0 ? max_pos : p1;
                    const bool rejected = m.rec >= 0 && 0 < q0 && q0 <= m.rec && q1 > m.rec;
                    snprintf(line, sizeof(line), "  remove seq %d [%d, %d): %s\n", s, p0, p1, got ? "done" : "rejected");
                    if (got == rejected) {
                        log += line;
                        fail("the removal was " + std::string(got ? "done" : "rejected") + " against the model");
                        break;
                    }
                    if (got) {
                        // its own positions; another sequence's cells there keep it
                        changed(s, q0, q1, q0);
                        drop_seq(s, q0, q1);
                        if (m.rec >= 0 && q0 <= m.rec && m.rec < q1) {
                            // the recurrent state goes (the attention cells past the range stay)
                            m = {};
                            rec_shared = false;
                        }
                    }
                } else if (op < 85 && !mrope && shared_below && rnd(0, 1) == 0) {
                    snprintf(line, sizeof(line), "  (the other sequence shares cells below the kept place)\n");
                    round_trip_other(1 - keep.seq);
                } else if (op < 85 && !mrope) {
                    // A position update, of either sequence, after a copy too: add (forward or back) or divide, on an
                    // empty range, on one after the kept place, or anywhere, or positions moved forward and back again
                    // (they are then where they were, in cells an update moved).
                    const bool add = rnd(0, 1) == 0;
                    const int kind = (int) rnd(0, 3);
                    llama_pos p0 = kind == 1 && kept_here ? (llama_pos) rnd(keep.n, m.rec + 5) : (llama_pos) rnd(0, m.rec + 10);
                    llama_pos p1 = kind == 0 ? p0 : kind == 3 || rnd(0, 1) ? -1 : (llama_pos) rnd(p0, m.rec + 10);
                    int by = add ? (int) rnd(1, 8) : (int) rnd(2, 3);
                    if (kind == 3) {
                        // forward and back: the positions from p0 on
                        update(s, true, p0, -1, by);
                        update(s, true, p0 + by, -1, -by);
                        snprintf(line, sizeof(line), "  move seq %d [%d, end) by %d and back\n", s, p0, by);
                    } else {
                        if (add && p0 > 0 && rnd(0, 2) == 0) {
                            by = -std::min<int>(by, p0); // back, no position below 0
                        }
                        update(s, add, p0, p1, by);
                        snprintf(line, sizeof(line), "  %s seq %d [%d, %d) by %d\n", add ? "add" : "divide", s, p0, p1, by);
                    }
                } else if (op < 93) {
                    // the other sequence copied over this one, or, when a state is kept before its sequence's end, the
                    // kept sequence copied over the other and the copy's positions from below its place moved forward
                    // and back: the cells they share are the kept state's
                    const bool kept_source = kept_before_end;
                    const llama_seq_id dst = kept_source ? 1 - keep.seq : s;
                    const llama_seq_id src = 1 - dst;
                    llama_memory_seq_rm(mem, dst, -1, -1);
                    changed(dst, 0, max_pos, 0);
                    llama_memory_seq_cp(mem, src, dst, -1, -1);
                    drop_seq(dst, 0, max_pos);
                    for (auto & cell : cells) {
                        if (cell.seqs & (1u << src)) {
                            cell.seqs |= (uint8_t) (1u << dst);
                        }
                    }
                    model_seq[dst] = model_seq[src];
                    rec_shared = model_seq[dst].rec >= 0;
                    snprintf(line, sizeof(line), "  copy seq %d over seq %d\n", src, dst);
                    if (kept_source) {
                        round_trip_other(dst);
                    }
                } else if (op < 96) {
                    // this sequence only: the other goes, and with it a state it kept
                    llama_memory_seq_keep(mem, s);
                    if (keep.seq != s) {
                        keep = {};
                    }
                    drop_seq(1 - s, 0, max_pos);
                    model_seq[1 - s] = {};
                    rec_shared = false;
                    snprintf(line, sizeof(line), "  keep seq %d only\n", s);
                } else {
                    // a full reset, which also clears the kept rows
                    llama_memory_clear(mem, true);
                    model_seq[0] = {};
                    model_seq[1] = {};
                    cells.clear();
                    rec_shared = false;
                    keep = {};
                    const auto * recurrent = static_cast<llama_memory_hybrid *>(mem)->get_mem_recr();
                    size_t nonzero = 0;
                    for (const auto * rows : { &recurrent->r_keep, &recurrent->s_keep }) {
                        for (const auto * row : *rows) {
                            if (row) {
                                std::vector<uint8_t> bytes(ggml_nbytes(row));
                                ggml_backend_tensor_get(row, bytes.data(), 0, bytes.size());
                                nonzero += std::count_if(bytes.begin(), bytes.end(), [](uint8_t b) { return b != 0; });
                            }
                        }
                    }
                    snprintf(line, sizeof(line), "  reset: %zu nonzero kept bytes\n", nonzero);
                    if (nonzero != 0) {
                        log += line;
                        fail("a full reset left the kept rows nonzero");
                        break;
                    }
                }
                log += line;

                // the checks: each sequence's current length, the kept place, and a place at random
                for (llama_seq_id c = 0; c < 2 && ok; c++) {
                    const auto & mc = model_seq[c];
                    std::vector<llama_pos> places = { mc.rec + 1, (llama_pos) rnd(1, mc.rec + 5) };
                    if (asked.seq == c) {
                        places.push_back(asked.n); // the last place asked for, kept or since lost
                    }
                    std::sort(places.begin(), places.end());
                    places.erase(std::unique(places.begin(), places.end()), places.end());
                    for (const llama_pos n : places) {
                        if (n < 1) {
                            continue;
                        }
                        const bool want = expected(c, n);
                        const bool can = llama_state_seq_can_save_at(live.get(), c, n);
                        n_checked++;
                        n_savable += can ? 1 : 0;
                        n_kept += can && n != mc.rec + 1 ? 1 : 0;
                        if (want != can) {
                            fail("step " + std::to_string(step) + ": seq " + std::to_string(c) + " after " +
                                 std::to_string(n) + " tokens: saving " + (can ? "allowed" : "refused") +
                                 ", the model says " + (want ? "allowed" : "refused"));
                            break;
                        }
                        if (!can) {
                            continue;
                        }
                        if (moved_state(c, n)) {
                            n_moved++; // savable, and not a fresh decode's: no reference to compare with
                            continue;
                        }
                        // The reference decodes the same tokens of the same sequence in the same ubatches: stopped at n
                        // (cut inside the ubatch that holds n), or, where that would change the ubatch's shape for the
                        // other layers (one of the two parts under 32 rows, which the CPU and BLAS kernels compute
                        // differently), the whole ubatch with the same request to keep the state at n. The states are
                        // compared whole where the live sequence's attention cells below n lie in the order of their
                        // positions, as the reference's do (a state lists its cells in the cache's order), else their
                        // recurrent parts; -0.0 counts as 0.0 (a cleared state row keeps the sign of what it held).
                        llama_memory_hybrid * hybrid = static_cast<llama_memory_hybrid *>(mem);
                        bool in_order = true;
                        {
                            int64_t last = -1;
                            for (const auto & [p, cell] : hybrid->get_mem_attn()->get_cells(c).seq_pos_get(c)) {
                                if (p >= n) {
                                    break;
                                }
                                in_order = in_order && (int64_t) cell > last;
                                last = cell;
                            }
                        }
                        const llama_state_seq_flags flags = in_order ? 0 : LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                        n_whole += in_order ? 1 : 0;
                        const auto state_of = [&](llama_context * lctx, int32_t at, llama_state_seq_flags f) {
                            std::vector<uint8_t> ret(llama_state_seq_get_size_at(lctx, c, f, at));
                            if (ret.empty() || llama_state_seq_get_data_at(lctx, ret.data(), ret.size(), c, f, at) != ret.size()) {
                                throw std::runtime_error("failed to save the state");
                            }
                            for (size_t q = 0; q + 4 <= ret.size(); q += 4) {
                                uint32_t w;
                                memcpy(&w, &ret[q], 4);
                                if (w == 0x80000000u) {
                                    memset(&ret[q], 0, 4);
                                }
                            }
                            return ret;
                        };
                        const std::vector<uint8_t> whole = state_at(live.get(), c, n);
                        const std::vector<uint8_t> saved = state_of(live.get(), n, flags);
                        size_t j = 0; // the ubatch that holds token n - 1
                        while (j + 1 < mc.ub.size() && mc.ub[j + 1] < (size_t) n) {
                            j++;
                        }
                        const size_t j_end = j + 1 < mc.ub.size() ? mc.ub[j + 1] : mc.tok.size();
                        const bool cut = (size_t) n == j_end || ((size_t) n - mc.ub[j] >= 32 && j_end - mc.ub[j] >= 32);
                        llama_context * ref = fresh(ref_ctx);
                        for (size_t u = 0; u <= j; u++) {
                            const size_t i0 = mc.ub[u];
                            const size_t i1 = u < j ? mc.ub[u + 1] : cut ? (size_t) n : j_end;
                            if (u == j && !cut && !llama_state_seq_keep_at(ref, c, n)) {
                                fail("the reference's request to keep a state was refused");
                            }
                            decode(ref, c, mc.tok, mc.pos, i0, i1);
                        }
                        const std::vector<uint8_t> ref_whole = state_at(ref, c, n);
                        const std::vector<uint8_t> ref_saved = state_of(ref, n, flags);
                        const bool same = ref_saved == saved;
                        // restored whole in a fresh context, the next token, as the reference continues (restored too
                        // where it went past n): the same logits (with the cells in the same order) and the same state
                        llama_context * restored = fresh(restored_ctx);
                        if (llama_state_seq_set_data_ext(restored, whole.data(), whole.size(), c, 0) != whole.size()) {
                            fail("failed to restore the state after " + std::to_string(n) + " tokens");
                            break;
                        }
                        llama_context * cont = ref;
                        if (!cut) {
                            cont = fresh(next_ctx);
                            llama_state_seq_set_data_ext(cont, ref_whole.data(), ref_whole.size(), c, 0);
                        }
                        const std::vector<llama_token> next = { (llama_token) rnd(0, n_vocab - 1) };
                        const std::vector<llama_pos> at_n = { n };
                        const bool same_logits = decode(restored, c, next, at_n, 0, 1) == decode(cont, c, next, at_n, 0, 1);
                        const bool same_next = (!in_order || same_logits) &&
                                               state_of(restored, n + 1, flags) == state_of(cont, n + 1, flags);
                        if (!same || !same_next) {
                            size_t first = 0;
                            while (first < std::min(saved.size(), ref_saved.size()) && saved[first] == ref_saved[first]) {
                                first++;
                            }
                            fail("step " + std::to_string(step) + ": seq " + std::to_string(c) + " after " +
                                 std::to_string(n) + " tokens (" + (cut ? "stopped" : "kept") + " reference): " +
                                 (!same ? "the saved state differs from the reference's (" + std::to_string(saved.size()) +
                                  " and " + std::to_string(ref_saved.size()) + " bytes, first at " + std::to_string(first) + ")" :
                                  std::string("the restored state continues differently")));
                        }
                    }
                }
            }
            if (!ok) {
                failed.push_back(seed);
            }
            LOG_INF("%s: %s, seed %u, ubatch %u: %s\n%s", __func__, name.c_str(), seed, n_ubatch, ok ? "ok" : "FAIL",
                    log.c_str());
        }
        std::string list;
        for (uint32_t f : failed) {
            list += " " + std::to_string(f);
        }
        printf("%s: %s: %zu places checked, %zu savable (%zu kept states, %zu with moved cells), %zu compared whole: %s%s\n",
               __func__, name.c_str(), n_checked, n_savable, n_kept, n_moved, n_whole, failed.empty() ? "OK" : "FAIL, seeds",
               list.c_str());
        failures += failed.empty() ? 0 : 1;
    }

    llama_log_set(ud.callback, ud.user_data);
    return failures == 0 ? 0 : 1;
}

// Compare sparse output rows with the same prompt requesting every row (the full graph).
// The first ubatch has no requested output; later ones cross the sliding window.
static int test_gemma4_shared_kv(size_t seed) {
    auto gguf = get_gguf_ctx(LLM_ARCH_GEMMA4, false);
    const LLM_KV kv(LLM_ARCH_GEMMA4);
    const bool pattern[] = {true, true, false, true, false};
    gguf_set_arr_data(gguf.get(), kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(),
                      GGUF_TYPE_BOOL, pattern, 5);
    gguf_set_val_u32(gguf.get(), kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS).c_str(), 2);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mp));
    if (!model) {
        throw std::runtime_error("failed to create shared-KV Gemma 4 fixture");
    }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto tokens = get_tokens(53, vocab, seed);
    const std::vector<int> positions = {17, 29, 48, 52};
    for (auto flash : {LLAMA_FLASH_ATTN_TYPE_DISABLED, LLAMA_FLASH_ATTN_TYPE_ENABLED}) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_ubatch = 16;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.flash_attn_type = flash;
        cp.op_offload = cp.offload_kqv = false;
        const auto run = [&](bool all) {
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            if (!ctx) {
                throw std::runtime_error("failed to create shared-KV Gemma 4 context");
            }
            llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
            for (int i = 0; i < (int) tokens.size(); ++i) {
                common_batch_add(batch, tokens[i], i, {0}, all || std::binary_search(positions.begin(), positions.end(), i));
            }
            const int rc = llama_decode(ctx.get(), batch);
            llama_batch_free(batch);
            if (rc != 0) {
                throw std::runtime_error("shared-KV Gemma 4 decode failed");
            }
            std::vector<float> result;
            for (const int pos : positions) {
                const float * row = llama_get_logits_ith(ctx.get(), pos);
                result.insert(result.end(), row, row + vocab);
            }
            return result;
        };
        const auto reference = run(true);
        const auto sparse = run(false);
        const double error = nmse(reference, sparse);
        if (!(error < 1e-6)) {
            fprintf(stderr, "shared-KV sparse outputs: NMSE %g (flash attention %d)\n", error, int(flash));
            return 1;
        }
    }
    return 0;
}

// A KV cache allocates its cells as they are used, 8192 at a time (llama_kv_cache::n_grow_default). A context that
// grows its cache past them while decoding gives the logits of one whose cache holds every cell from the start (two
// sequences in streams of their own); the cells it held keep what they held as it grows; and a sequence's state
// restored into a fresh context, which grows its cache to take it, gives the logits it gives restored into a full one.
static int test_kv_grow(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        ggml_log_callback callback;
        void * user_data;
        ggml_log_level min_level;
        int grows = 0; // the cache's growths and trims it logged (llama_kv_cache::grow_cells, trim_cells)
        int trims = 0;
    };
    user_data_t ud;
    llama_log_get(&ud.callback, &ud.user_data);
    ud.min_level = log_level;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        user_data_t * ud = (user_data_t *) user_data;
        ud->grows += strncmp(text, "grow_cells:", 11) == 0;
        ud->trims += strncmp(text, "trim_cells:", 11) == 0;
        ud->callback(level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ud->user_data);
    }, &ud);

    const uint32_t n_ctx = 16384;
    const uint32_t n0    = 8000; // fits the first 8192 cells
    const uint32_t n1    = 9000; // does not

    // the CPU, and every GPU with the model and its cache on it
    std::vector<ggml_backend_dev_t> devices = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) };
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            devices.push_back(dev);
        }
    }

    int failures = 0;
    for (ggml_backend_dev_t device : devices)
    for (const llm_arch arch : { LLM_ARCH_LLAMA, LLM_ARCH_QWEN35MOE, LLM_ARCH_DEEPSEEK41, LLM_ARCH_QWEN4EXP }) {
        if (target_arch != LLM_ARCH_UNKNOWN && arch != target_arch) {
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe_mandatory(arch), n_ctx);

        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        std::vector<ggml_backend_dev_t> devs = { device, nullptr };
        model_params.devices = devs.data();
        size_t tmp = seed;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const std::vector<llama_token> tokens = get_tokens(n1 + 1, n_vocab, seed);

        const auto make_ctx = [&](uint32_t n_seq_max) {
            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = n_ctx*n_seq_max;
            ctx_params.n_batch         = 1000;
            ctx_params.n_ubatch        = 250;
            ctx_params.n_seq_max       = n_seq_max;
            ctx_params.kv_unified      = false;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            return lctx;
        };

        const std::string label = std::string(llm_arch_name(arch)) + " on " + ggml_backend_dev_name(device);
        const char * name = label.c_str();
        bool ok = true;

        // grows from 8192 cells to 16384 between n0 and n1, in place; a device without growable buffers (the CPU on
        // Windows, Vulkan without sparse residency buffers) allocates every cell at once
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
        auto * growable_buft = (ggml_backend_buffer_type_t (*)(ggml_backend_dev_t))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_buffer_type_growable");
        const bool grows = growable_buft && growable_buft(device);
        llama_context_ptr grown = make_ctx(1);
        decode_range(grown.get(), tokens, 0, n0);
        const std::vector<uint8_t> state_n0 = seq_state(grown.get());
        int decode_commits = 0;
        int decode_restore_commits = 0;
        llama_get_memory(grown.get())->set_commit([&](size_t, size_t, bool restoring, const std::function<bool()> & allocate) {
            ++decode_commits;
            decode_restore_commits += restoring ? 1 : 0;
            return allocate();
        });
        ud.grows = 0;
        decode_range(grown.get(), tokens, n0, n1);
        llama_get_memory(grown.get())->set_commit({});
        LOG_INF("%s: %s: grew: %s (%s, commits=%d, restore=%d)\n", __func__, name, ud.grows > 0 ? "yes" : "no",
                grows ? "growable" : "not growable", decode_commits, decode_restore_commits);
        ok = ok && (ud.grows > 0) == grows && (decode_commits > 0) == grows && decode_restore_commits == 0;
        const std::vector<uint8_t> state_n1 = seq_state(grown.get());
        std::vector<uint8_t> whole_state(llama_state_get_size(grown.get()));
        if (llama_state_get_data(grown.get(), whole_state.data(), whole_state.size()) != whole_state.size()) {
            throw std::runtime_error("failed to save the whole state");
        }
        const std::vector<float> logits_grown = decode_range(grown.get(), tokens, n1, n1 + 1);

        // every cell from the start: a sequence in a stream of its own
        llama_context_ptr full = make_ctx(2);
        decode_range(full.get(), tokens, 0, n1);
        const std::vector<uint8_t> state_full = seq_state(full.get());
        const std::vector<float> logits_full = decode_range(full.get(), tokens, n1, n1 + 1);
        LOG_INF("%s: %s: grown vs full cache: %s (nmse %.3g)\n", __func__, name,
                logits_grown == logits_full ? "identical" : "DIFFERENT", nmse(logits_grown, logits_full));
        ok = ok && logits_grown == logits_full;

        // the sequence's state restored into a cache of 8192 cells, and the full cache's into one like it (a restored
        // DeepSeek-V4.1 sequence does not give the logits of the one saved, so the two restores compare)
        std::vector<float> logits_restored[2];
        for (uint32_t i = 0; i < 2; i++) {
            llama_context_ptr restored = make_ctx(i + 1);
            const std::vector<uint8_t> & state = i == 0 ? state_n1 : state_full;
            int restore_commits = 0;
            int restore_non_restore = 0;
            if (i == 0) {
                llama_get_memory(restored.get())->set_commit([&](size_t, size_t, bool restoring, const std::function<bool()> & allocate) {
                    ++restore_commits;
                    restore_non_restore += restoring ? 0 : 1;
                    return allocate();
                });
            }
            if (llama_state_seq_set_data(restored.get(), state.data(), state.size(), 0) != state.size()) {
                throw std::runtime_error("failed to restore the sequence state");
            }
            if (i == 0) {
                llama_get_memory(restored.get())->set_commit({});
                LOG_INF("%s: %s: seq restore commits=%d, non_restore=%d\n", __func__, name,
                        restore_commits, restore_non_restore);
                ok = ok && (restore_commits > 0) == grows && restore_non_restore == 0;
            }
            logits_restored[i] = decode_range(restored.get(), tokens, n1, n1 + 1);
        }
        LOG_INF("%s: %s: restored into a grown vs a full cache: %s (nmse %.3g)\n", __func__, name,
                logits_restored[0] == logits_restored[1] ? "identical" : "DIFFERENT",
                nmse(logits_restored[0], logits_restored[1]));
        ok = ok && logits_restored[0] == logits_restored[1];

        // whole-cache restore into a cache of 8192 cells also marks every growth commit as restoring
        {
            llama_context_ptr restored_whole = make_ctx(1);
            int whole_commits = 0;
            int whole_non_restore = 0;
            llama_get_memory(restored_whole.get())->set_commit([&](size_t, size_t, bool restoring, const std::function<bool()> & allocate) {
                ++whole_commits;
                whole_non_restore += restoring ? 0 : 1;
                return allocate();
            });
            if (llama_state_set_data(restored_whole.get(), whole_state.data(), whole_state.size()) != whole_state.size()) {
                throw std::runtime_error("failed to restore the whole state");
            }
            llama_get_memory(restored_whole.get())->set_commit({});
            const std::vector<float> logits_whole = decode_range(restored_whole.get(), tokens, n1, n1 + 1);
            const auto & whole_ref = arch == LLM_ARCH_DEEPSEEK41 ? logits_grown : logits_restored[0];
            const double whole_nmse = nmse(logits_whole, whole_ref);
            // Whole-cache restore compacts wrapped SWA cells from index 0, so DeepSeek-V4.1 FA tiling can differ by ~1 ULP.
            const bool whole_ok = arch == LLM_ARCH_DEEPSEEK41 ? whole_nmse < 1e-10 : logits_whole == whole_ref;
            LOG_INF("%s: %s: whole restore commits=%d, non_restore=%d, logits=%s (nmse %.3g)\n", __func__, name,
                    whole_commits, whole_non_restore, whole_ok ? "identical" : "DIFFERENT", whole_nmse);
            ok = ok && (whole_commits > 0) == grows && whole_non_restore == 0 && whole_ok;
        }

        // the first n0 cells after the growth, where the cache can drop the later ones; then a request of one token
        // gives back the cells past 8192, and the cache decodes as one that never grew
        if (llama_memory_seq_rm(llama_get_memory(grown.get()), 0, n0, -1)) {
            const bool same = seq_state(grown.get()) == state_n0;
            LOG_INF("%s: %s: first %u cells after growth: %s\n", __func__, name, n0, same ? "identical" : "DIFFERENT");
            ok = ok && same;

            ud.trims = 0;
            if (!llama_ssd_prefill_phase(grown.get(), true, n0 + 1, 1)) {
                throw std::runtime_error("failed to begin a request");
            }
            LOG_INF("%s: %s: trimmed: %s\n", __func__, name, ud.trims > 0 ? "yes" : "no");
            ok = ok && (ud.trims > 0) == grows;
            const std::vector<float> logits_trimmed = decode_range(grown.get(), tokens, n0, n0 + 1);
            llama_context_ptr small = make_ctx(1);
            decode_range(small.get(), tokens, 0, n0);
            const bool same_trimmed = logits_trimmed == decode_range(small.get(), tokens, n0, n0 + 1);
            LOG_INF("%s: %s: trimmed vs never grown: %s\n", __func__, name, same_trimmed ? "identical" : "DIFFERENT");
            ok = ok && same_trimmed;
        } else {
            // a memory that cannot drop part of a sequence (a recurrent state) starts over: a request of n0 tokens
            // gives back the cells past 8192, and the cache decodes them as one that never grew
            llama_memory_clear(llama_get_memory(grown.get()), true);
            ud.trims = 0;
            if (!llama_ssd_prefill_phase(grown.get(), true, n0, n0)) {
                throw std::runtime_error("failed to begin a request");
            }
            LOG_INF("%s: %s: trimmed: %s\n", __func__, name, ud.trims > 0 ? "yes" : "no");
            ok = ok && (ud.trims > 0) == grows;
            decode_range(grown.get(), tokens, 0, n0);
            const std::vector<float> logits_trimmed = decode_range(grown.get(), tokens, n0, n0 + 1);
            llama_context_ptr small = make_ctx(1);
            decode_range(small.get(), tokens, 0, n0);
            const bool same_trimmed = logits_trimmed == decode_range(small.get(), tokens, n0, n0 + 1);
            LOG_INF("%s: %s: trimmed vs never grown: %s\n", __func__, name, same_trimmed ? "identical" : "DIFFERENT");
            ok = ok && same_trimmed;
        }

        printf("%s: %s: %s\n", __func__, name, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    llama_log_set(ud.callback, ud.user_data);
    return failures == 0 ? 0 : 1;
}

// A model without routed experts in an SSD context (settings, no expert source) computes as it does without one: its
// prompt and its next tokens give the same logits, the CPU's work memory taken from the context's host budget, the
// prompt's graph holding the one output the request asks for.
static int test_dense_ssd(const size_t seed, const ggml_log_level log_level) {
    struct user_data_t {
        ggml_log_callback callback;
        void * user_data;
        ggml_log_level min_level;
    };
    user_data_t ud;
    llama_log_get(&ud.callback, &ud.user_data);
    ud.min_level = log_level;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        user_data_t * ud = (user_data_t *) user_data;
        ud->callback(level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ud->user_data);
    }, &ud);

    const uint32_t n_ctx    = 1024;
    const uint32_t n_prompt = 600; // more than one batch
    const uint32_t n_next   = 4;

    char error[512] = {};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> options(
        llama_ssd_options_create(nullptr, nullptr, 0, nullptr, error, sizeof(error)), llama_ssd_options_free);
    if (!options) {
        throw std::runtime_error(std::string("failed to create SSD options: ") + error);
    }

    // every GPU with the model and its cache on it; the CPU where there is none (with a GPU the SSD context runs the
    // layers on it, wherever the model keeps their weights)
    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            devices.push_back(dev);
        }
    }
    if (devices.empty()) {
        devices.push_back(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    }

    int failures = 0;
    for (ggml_backend_dev_t device : devices) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA, false, n_ctx);
        // F16 layer matrices: the CPU converts their activations first, in the work memory it takes from the
        // context's host budget (F32 ones need none)
        const LLM_KV kv(LLM_ARCH_LLAMA);
        const uint32_t n_layer = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), kv(LLM_KV_BLOCK_COUNT).c_str()));
        for (uint32_t il = 0; il < n_layer; il++) {
            for (const char * name : { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_down", "ffn_up" }) {
                ggml_tensor t;
                memset(&t, 0, sizeof(ggml_tensor));
                t.type = GGML_TYPE_F16;
                ggml_format_name(&t, "blk.%" PRIu32 ".%s.weight", il, name);
                gguf_add_tensor(gguf_ctx.get(), &t);
            }
        }
        const bool on_cpu = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
        // the model, its layers' matrices homed in buft when there is one, or homed for the SSD context to place
        const auto load = [&](ggml_backend_buffer_type_t buft, const char * pattern, bool ssd_homes = false) {
            llama_model_params model_params = llama_model_default_params();
            model_params.progress_callback = silent_model_load_progress;
            model_params.ssd_homes = ssd_homes;
            // the CPU as a CPU-only server has it: no device list, the context's own CPU backend running the graph
            std::vector<ggml_backend_dev_t> devs = { device, nullptr };
            model_params.devices = on_cpu ? nullptr : devs.data();
            model_params.n_gpu_layers = on_cpu ? 0 : 999;
            const llama_model_tensor_buft_override homes[] = { { pattern, buft }, { nullptr, nullptr } };
            model_params.tensor_buft_overrides = buft ? homes : nullptr;
            size_t tmp = seed;
            llama_model_ptr loaded(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp, model_params));
            if (!loaded) {
                throw std::runtime_error("failed to create llama model");
            }
            return loaded;
        };
        llama_model_ptr model = load(nullptr, nullptr);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const std::vector<llama_token> tokens = get_tokens(n_prompt + n_next, n_vocab, seed);

        // a request as the server makes it: its prompt between the phase's begin and the prefill's end, then its
        // next tokens one at a time; placed: after the context is made, before its first batch
        const auto run = [&](const llama_model * m, const llama_ssd_options * ssd,
                             const std::function<void()> & placed = {}) {
            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = n_ctx;
            ctx_params.n_batch         = 256;
            ctx_params.n_ubatch        = 256;
            ctx_params.n_seq_max       = 1;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.ssd_options     = ssd;
            llama_context_ptr lctx(llama_init_from_model(const_cast<llama_model *>(m), ctx_params));
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            if (placed) {
                placed();
            }
            if (!llama_ssd_prefill_phase(lctx.get(), true, n_prompt, n_prompt)) {
                throw std::runtime_error("failed to begin a request");
            }
            std::vector<float> logits = decode_range(lctx.get(), tokens, 0, n_prompt);
            if (!llama_ssd_prefill_phase(lctx.get(), false, 0, 0)) {
                throw std::runtime_error("failed to end the prompt");
            }
            for (uint32_t p = n_prompt; p < n_prompt + n_next; ++p) {
                const std::vector<float> next = decode_range(lctx.get(), tokens, p, p + 1);
                logits.insert(logits.end(), next.begin(), next.end());
            }
            return logits;
        };
        const std::vector<float> plain = run(model.get(), nullptr);
        const auto check = [&](const char * what, const std::vector<float> & got, bool mixed_kernels = false) {
            const bool identical = plain == got;
            const double error = nmse(plain, got);
            const bool ok = identical || (mixed_kernels && error <= 1e-12);
            printf("%s: llama on %s: %s vs no SSD context: %s (nmse %.3g)\n", __func__, ggml_backend_dev_name(device),
                    what, identical ? "identical" : ok ? "numerically equal" : "DIFFERENT", error);
            failures += ok ? 0 : 1;
        };
        check("SSD context", run(model.get(), options.get()));
        if (!on_cpu) {
            // the second layer's matrices in host memory, plain and pinned: the GPU runs their products, their
            // bytes streamed in for each graph, and gives the logits it gives with them in its memory
            const char * layer = "blk\\.1\\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_down|ffn_up)\\.weight";
            // The generic scheduler can select different kernels for host-resident inputs.
            const bool has_dense_transport = llama_ssd_device_streams(device);
            check("matrices streamed from host memory",
                    run(load(ggml_backend_cpu_buffer_type(), layer).get(), options.get()), !has_dense_transport);
            ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(device);
            if (pinned) {
                check("matrices streamed from pinned memory", run(load(pinned, layer).get(), options.get()), !has_dense_transport);
            }
            // the layers' matrices homed for the SSD context: the GPU holds every layer its memory has room for (all
            // of them here), and streams the ones it gives back
            llama_model_ptr homed = load(nullptr, nullptr, true);
            llama_dense_homes * homes = homed->dense_homes();
            if (has_dense_transport) {
                if (!homes || homes->held_bytes() != 0 || homes->streamed_bytes() == 0) {
                    throw std::runtime_error("the layers' matrices were not homed in host memory");
                }
                check("matrices homed and held", run(homed.get(), options.get(), [&] {
                    if (homes->streamed_bytes() != 0) {
                        throw std::runtime_error("the GPU did not hold every layer");
                    }
                }));
                check("one layer given back", run(homed.get(), options.get(), [&] { homes->give_back(1); }));
                check("every layer given back", run(homed.get(), options.get(), [&] {
                    homes->give_back(SIZE_MAX);
                    if (homes->held_bytes() != 0) {
                        throw std::runtime_error("a layer was not given back");
                    }
                }));
            } else if (homes) {
                throw std::runtime_error("layers homed for a GPU that does not stream");
            }
        }
    }

    llama_log_set(ud.callback, ud.user_data);
    return failures == 0 ? 0 : 1;
}

// unsloth's DeepSeek-V4.1 GGUFs lay the Engram out another way: ple.* keys, every layer's table in one
// per_layer_token_embd, stored as MXFP8, whose head offsets run on across the layers, and for each layer
// the product of engram_q and engram_k as engram_gate. The same weights in either layout give the same logits.
struct dsv41_engram_layouts_data {
    size_t seed;
    std::vector<uint8_t> table; // MXFP8 rows of every Engram layer, the first layer's first
};

static const size_t DSV41_ENGRAM_ROW_BYTES = DSV41_ENGRAM_KEY_LENGTH / 32 * 33; // MXFP8: 33 bytes for 32 values

// rows of Engram layer e's table: its last bucket's end
static uint64_t dsv41_engram_rows(size_t e) {
    const size_t n_cols = (DSV41_ENGRAM_NGRAM - 1) * DSV41_ENGRAM_HEADS;
    uint64_t rows = 0;
    for (size_t b = 0; b < n_cols; ++b) {
        rows = std::max(rows, DSV41_ENGRAM_OFFSETS[e*n_cols + b] + DSV41_ENGRAM_PRIMES[e*n_cols + b]);
    }
    return rows;
}

static void set_engram_layouts_data(struct ggml_tensor * tensor, void * userdata) {
    const auto & ud = *(const dsv41_engram_layouts_data *) userdata;
    const std::string name = tensor->name;
    if (name == "per_layer_token_embd.weight") {
        GGML_ASSERT(tensor->type == GGML_TYPE_MXFP8 && ggml_nbytes(tensor) == ud.table.size());
        ggml_backend_tensor_set(tensor, ud.table.data(), 0, ud.table.size());
        return;
    }
    uint64_t first_row = 0;
    for (size_t e = 0; e < DSV41_ENGRAM_LAYERS.size(); first_row += dsv41_engram_rows(e++)) {
        if (name == "blk." + std::to_string(DSV41_ENGRAM_LAYERS[e]) + ".engram_embd.weight") {
            // the layer's rows of the MXFP8 table, decoded
            std::vector<float> values(ggml_nelements(tensor));
            ggml_get_type_traits(GGML_TYPE_MXFP8)->to_float(
                ud.table.data() + first_row*DSV41_ENGRAM_ROW_BYTES, values.data(), (int64_t) values.size());
            ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
            return;
        }
    }
    const std::string k = ".engram_k.weight", gate = ".engram_gate.";
    if (name.size() > k.size() && name.compare(name.size() - k.size(), k.size(), k) == 0) {
        // q * 1 is q: the per-layer model's q is the one-table model's gate
        const std::vector<float> ones(ggml_nelements(tensor), 1.0f);
        ggml_backend_tensor_set(tensor, ones.data(), 0, ggml_nbytes(tensor));
        return;
    }
    std::string source = name;
    const size_t at = source.find(gate);
    if (at != std::string::npos) {
        source.replace(at, gate.size(), ".engram_q.");
    }
    set_tensor_data_named(tensor, source, ud.seed);
}

// The model's files as llama_model_load_from_splits takes them (the model, then its --shard/--ple files), with the
// extra-shard rules of upstream llama.cpp 9581154a: a PLE-only file (one tensor, per_layer_token_embd.weight) replaces
// the model's table or stands for a numbered shard holding only the table, which is then skipped, present or missing,
// as long as the declared tensor count accounts for it; a given file named as a numbered shard replaces that shard
// wherever it lies; any other extra is appended; an extra's split numbering is ignored; a tensor found twice, but for
// the table an extra replaces, is refused. Every load that succeeds gives the logits of the model in one file.
static void test_engram_files(const llama_model * model, const gguf_context * kv,
                              llama_model_params model_params, llama_context_params ctx_params,
                              const std::vector<llama_token> & tokens, const std::vector<float> & logits) {
    namespace fs = std::filesystem;
    test_temp_directory files("test-dsv41-ple-");
    fs::create_directory(files.directory / "tables");
    fs::create_directory(files.directory / "elsewhere");

    std::vector<const ggml_tensor *> all, backbone;
    const ggml_tensor * ple = nullptr;
    for (const auto & named : model->tensors_by_name) {
        if (std::find(all.begin(), all.end(), named.second) != all.end()) {
            continue;
        }
        all.push_back(named.second);
        if (named.first == "per_layer_token_embd.weight") {
            ple = named.second;
        } else {
            backbone.push_back(named.second);
        }
    }
    GGML_ASSERT(ple && backbone.size() > 1);

    // NAME: TENSORS, the model's KV with METADATA, and the split keys with SPLIT_NO >= 0
    auto write = [&](const std::string & name, const std::vector<const ggml_tensor *> & tensors,
                     bool metadata, int split_no = -1, int split_count = 2, int tensor_count = -1) {
        gguf_context_ptr out(gguf_init_empty());
        if (metadata) {
            gguf_set_kv(out.get(), kv);
        }
        if (split_no >= 0) {
            gguf_set_val_u16(out.get(), "split.no", split_no);
            gguf_set_val_u16(out.get(), "split.count", split_count);
            gguf_set_val_i32(out.get(), "split.tensors.count", tensor_count < 0 ? (int) all.size() : tensor_count);
        }
        for (const ggml_tensor * tensor : tensors) {
            gguf_add_tensor(out.get(), tensor);
        }
        const std::string path = (files.directory / name).string();
        if (!gguf_write_to_file(out.get(), path.c_str(), false)) {
            throw std::runtime_error("failed to write " + path);
        }
        return path;
    };
    // PATH cut to its header and the first byte of its data: what it holds cannot be read
    auto truncate = [](const std::string & path) {
        gguf_init_params read_params = { true, nullptr };
        gguf_context_ptr meta(gguf_init_from_file(path.c_str(), read_params));
        GGML_ASSERT(meta);
        fs::resize_file(path, gguf_get_data_offset(meta.get()) + 1);
    };

    int accepted = 0, rejected = 0;
    // mode: 0 mmap, 1 no mmap, 2 mlock, 3 whole-tensor checks
    auto check = [&](const char * label, const std::vector<std::string> & paths, bool valid, int mode = 0,
                     ggml_type type = GGML_TYPE_MXFP8) {
        std::vector<const char *> c_paths;
        for (const auto & path : paths) {
            c_paths.push_back(path.c_str());
        }
        auto params = model_params;
        params.use_mmap = mode != 1;
        params.use_mlock = mode == 2;
        params.check_tensors = mode == 3;
        llama_model_ptr loaded(c_paths.size() == 1 ? llama_model_load_from_file(c_paths[0], params)
                                                   : llama_model_load_from_splits(c_paths.data(), c_paths.size(), params));
        if (bool(loaded) != valid) {
            throw std::runtime_error(std::string(label) + (valid ? ": load failed" : ": invalid input accepted"));
        }
        if (!valid) {
            ++rejected;
            return;
        }
        if (!loaded->per_layer_tok_embd || loaded->per_layer_tok_embd->type != type) {
            throw std::runtime_error(std::string(label) + ": the table is not the one expected");
        }
        llama_context_ptr loaded_ctx(llama_init_from_model(loaded.get(), ctx_params));
        if (!loaded_ctx || get_test_outputs(loaded.get(), loaded_ctx.get(), tokens) != logits) {
            throw std::runtime_error(std::string(label) + ": logits changed in mode " + std::to_string(mode));
        }
        ++accepted;
    };

    const std::string full = write("embedded.gguf", all, true);
    const std::string base = write("backbone.gguf", backbone, true);
    // ISTA-DASLab's table keeps the numbering of the shard it stands for, and no architecture
    const std::string table = write("tables/arbitrary-name.gguf", {ple}, false, 5, 6);

    // a table of other bytes with the same values: an F32 decode, and one with rows past the last bucket's
    // room for the tables below: 1 + (1 and 7 rows) + 1/2 + 1 of the table's values
    const size_t table_bytes = ggml_nelements(ple)*sizeof(float);
    const ggml_init_params init = { 4*table_bytes + 8*ple->ne[0]*sizeof(float) + 8*ggml_tensor_overhead(), nullptr, false };
    ggml_context_ptr tensor_ctx(ggml_init(init));
    auto make_table = [&](int64_t width, int64_t rows) {
        ggml_tensor * tensor = ggml_new_tensor_2d(tensor_ctx.get(), GGML_TYPE_F32, width, rows);
        ggml_set_name(tensor, "per_layer_token_embd.weight");
        memset(tensor->data, 0, ggml_nbytes(tensor));
        return tensor;
    };
    ggml_tensor * f32 = make_table(ple->ne[0], ple->ne[1]);
    ggml_get_type_traits(ple->type)->to_float(ple->data, (float *) f32->data, ggml_nelements(ple));
    const std::string f32_table = write("tables/decoded.gguf", {f32}, false);
    ggml_tensor * padded = make_table(ple->ne[0], ple->ne[1] + 7);
    memcpy(padded->data, f32->data, ggml_nbytes(f32));
    const std::string padded_table = write("tables/padded.gguf", {padded}, false);

    for (int mode = 0; mode < 4; ++mode) {
        check("embedded", {full}, true, mode);
        check("single file plus its table", {base, table}, true, mode);
        check("table replaced by an extra", {full, f32_table}, true, mode, GGML_TYPE_F32);
    }
    check("table with rows past the last bucket", {base, padded_table}, true, 0, GGML_TYPE_F32);
    check("single file without its table", {base}, false);

    // a numbered model whose second shard holds only the table
    const std::string first = write("split-00001-of-00002.gguf", backbone, true, 0);
    const std::string second = write("split-00002-of-00002.gguf", {ple}, false, 1);
    check("complete numbered model", {first}, true);
    check("numbered shard given by its own name", {first, second}, true);
    check("numbered table replaced by an extra", {first, f32_table}, true, 0, GGML_TYPE_F32);
    truncate(second);
    check("numbered table shard unreadable", {first}, false);
    check("numbered table shard skipped for an extra", {first, table}, true);
    fs::remove(second);
    for (int mode = 0; mode < 4; ++mode) {
        check("numbered table shard missing", {first, table}, true, mode);
    }
    check("numbered table shard missing without an extra", {first}, false);
    write("split-00001-of-00002.gguf", backbone, true, 0, 2, (int) all.size() + 1);
    check("missing shard the tensor count does not account for", {first, table}, false);
    const std::string three = write("three-00001-of-00003.gguf", backbone, true, 0, 3);
    check("two missing shards", {three, table}, false);

    // a numbered model whose table sits in the middle shard, and whose last shard lies in another directory
    auto most = backbone;
    most.pop_back();
    const std::string middle = write("middle-00001-of-00003.gguf", most, true, 0, 3);
    const std::string last = write("elsewhere/middle-00003-of-00003.gguf", {backbone.back()}, false, 2, 3);
    check("shard elsewhere not given", {middle, table}, false);
    check("shard elsewhere given by its name", {middle, last, table}, true);
    check("shard elsewhere given by its name, without mmap", {middle, last, table}, true, 1);
    check("shard elsewhere given, table missing", {middle, last}, false);

    // other extras are appended to the model: a tensor the model lacks, but no tensor twice
    check("single file plus an extra with its last tensor", {write("most.gguf", most, true),
          write("extra.gguf", {backbone.back()}, false), table}, true);
    check("extra repeating a model tensor", {base, write("other.gguf", {backbone.front()}, false), table}, false);
    check("table and another tensor in one extra", {base, write("mixed.gguf", {ple, backbone.front()}, false)}, false);
    check("two tables", {base, table, f32_table}, false);
    check("one table given twice", {base, table, (files.directory / "tables" / "." / "arbitrary-name.gguf").string()},
          false);
    check("model given as its own extra", {full, (files.directory / "." / "embedded.gguf").string()}, false);
    check("missing extra", {base, (files.directory / "absent.gguf").string()}, false);

    check("table too narrow", {base, write("width.gguf", {make_table(ple->ne[0] / 2, ple->ne[1])}, false)}, false);
    check("table too short", {base, write("rows.gguf", {make_table(ple->ne[0], ple->ne[1] - 1)}, false)}, false);
    const std::string cut = write("tables/cut.gguf", {ple}, false);
    truncate(cut);
    check("table cut short", {base, cut}, false);
    printf("%s: %d identical-logit loads, %d invalid inputs refused\n", __func__, accepted, rejected);
}

// One Engram in each layout a GGUF stores: engram.*, ple.* (one table, offsets running on across the layers, the pad
// named by its token) and antirez's e4m3_e8m0_32_row264 (8 heads of 256 over 4-grams in two layers, U32 arrays, each
// layer's offsets from its prime sums). Each reader gives the same parameters, and the one hash the same rows: ple.*'s
// offset by the rows of the layers before.
static int test_engram_readers(const size_t seed) {
    const llm_arch arch = LLM_ARCH_DEEPSEEK41;
    const LLM_KV kv(arch);
    const uint32_t n_gram = 4, n_head = 8, key = 256, n_cols = (n_gram - 1)*n_head;
    const std::array<uint32_t, 2> layers = { 1, 3 };
    const uint32_t vocab = 128, compressed = 97, pad = 2;

    std::mt19937_64 gen(seed);
    std::vector<int32_t> token_map(vocab);
    for (auto & id : token_map) {
        id = int32_t(gen() % compressed);
    }
    uint32_t pad_token = vocab - 1; // a token other than the pad's compressed id stands for it
    token_map[pad_token] = (int32_t) pad;
    std::vector<uint64_t> mult(layers.size()*n_gram);
    for (auto & m : mult) {
        m = (gen() % (uint64_t(1) << 37)) | 1; // odd, and below INT64_MAX / compressed
    }
    std::vector<uint64_t> primes(layers.size()*n_cols), offsets(primes.size()), global(primes.size());
    std::vector<uint32_t> rows(layers.size());
    uint64_t base = 0;
    for (size_t e = 0; e < layers.size(); ++e) {
        uint64_t offset = 0;
        for (uint32_t c = 0; c < n_cols; ++c) {
            const size_t k = e*n_cols + c;
            primes[k]  = 1009 + gen() % 50000;
            offsets[k] = offset;
            global[k]  = base + offset;
            offset    += primes[k];
        }
        rows[e] = (uint32_t) offset;
        base   += offset;
    }

    auto layout = [&](int which) {
        gguf_context_ptr g = get_gguf_ctx(arch, moe_mandatory(arch));
        for (const llm_kv k : { LLM_KV_ENGRAM_LAYER_IDS, LLM_KV_ENGRAM_HEAD_COUNT, LLM_KV_ENGRAM_KEY_LENGTH,
                                LLM_KV_ENGRAM_MAX_NGRAM_SIZE, LLM_KV_ENGRAM_PAD_ID, LLM_KV_ENGRAM_MULTIPLIERS,
                                LLM_KV_ENGRAM_PRIMES, LLM_KV_ENGRAM_OFFSETS, LLM_KV_ENGRAM_TOKEN_MAP }) {
            GGML_ASSERT(gguf_remove_key(g.get(), kv(k).c_str()) >= 0);
        }
        gguf_context * c = g.get();
        const std::vector<uint32_t> ids(layers.begin(), layers.end());
        if (which == 1) {
            gguf_set_arr_data(c, kv(LLM_KV_PLE_LAYERS).c_str(), GGUF_TYPE_UINT32, ids.data(), ids.size());
            gguf_set_val_u32 (c, kv(LLM_KV_PLE_HEADS_PER_NGRAM).c_str(), n_head);
            gguf_set_val_u32 (c, kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER).c_str(), key);
            gguf_set_val_u32 (c, kv(LLM_KV_PLE_NGRAM_SIZE).c_str(), n_gram);
            gguf_set_val_u32 (c, kv(LLM_KV_ENGRAM_PAD_TOKEN_ID).c_str(), pad_token);
            gguf_set_arr_data(c, kv(LLM_KV_PLE_LAYER_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, mult.data(), mult.size());
            gguf_set_arr_data(c, kv(LLM_KV_PLE_HEAD_VOCAB_SIZES).c_str(), GGUF_TYPE_UINT64, primes.data(), primes.size());
            gguf_set_arr_data(c, kv(LLM_KV_PLE_HEAD_OFFSETS).c_str(), GGUF_TYPE_UINT64, global.data(), global.size());
            gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(), GGUF_TYPE_INT32, token_map.data(), token_map.size());
            return g;
        }
        gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_LAYER_IDS).c_str(), GGUF_TYPE_UINT32, ids.data(), ids.size());
        gguf_set_val_u32 (c, kv(LLM_KV_ENGRAM_PAD_ID).c_str(), pad);
        gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, mult.data(), mult.size());
        if (which == 0) {
            gguf_set_val_u32 (c, kv(LLM_KV_ENGRAM_HEAD_COUNT).c_str(), n_head);
            gguf_set_val_u32 (c, kv(LLM_KV_ENGRAM_KEY_LENGTH).c_str(), key);
            gguf_set_val_u32 (c, kv(LLM_KV_ENGRAM_MAX_NGRAM_SIZE).c_str(), n_gram);
            gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_PRIMES).c_str(), GGUF_TYPE_UINT64, primes.data(), primes.size());
            gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_OFFSETS).c_str(), GGUF_TYPE_UINT64, offsets.data(), offsets.size());
            gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(), GGUF_TYPE_INT32, token_map.data(), token_map.size());
            return g;
        }
        // antirez's files name the model's other hyperparameters after its config.json
        auto value = [&](llm_kv from, double fallback) -> double {
            const int64_t id = gguf_find_key(c, kv(from).c_str());
            if (id < 0) {
                GGML_ASSERT(!std::isnan(fallback));
                return fallback;
            }
            gguf_type type = gguf_get_kv_type(c, id);
            const void * data = gguf_get_val_data(c, id);
            if (type == GGUF_TYPE_ARRAY) {
                type = gguf_get_arr_type(c, id);
                data = gguf_get_arr_data(c, id);
            }
            switch (type) {
                case GGUF_TYPE_UINT32:  return *(const uint32_t *) data;
                case GGUF_TYPE_INT32:   return *(const int32_t *) data;
                case GGUF_TYPE_FLOAT32: return *(const float *) data;
                case GGUF_TYPE_BOOL:    return *(const int8_t *) data;
                default:                GGML_ABORT("unexpected type of %s", kv(from).c_str());
            }
        };
        const struct { const char * name; llm_kv from; gguf_type type; double fallback; } renamed[] = {
            { "max_position_embeddings", LLM_KV_CONTEXT_LENGTH, GGUF_TYPE_UINT32, NAN },
            { "hidden_size", LLM_KV_EMBEDDING_LENGTH, GGUF_TYPE_UINT32, NAN },
            { "num_hidden_layers", LLM_KV_BLOCK_COUNT, GGUF_TYPE_UINT32, NAN },
            { "n_routed_experts", LLM_KV_EXPERT_COUNT, GGUF_TYPE_UINT32, NAN },
            { "num_experts_per_tok", LLM_KV_EXPERT_USED_COUNT, GGUF_TYPE_UINT32, NAN },
            { "num_attention_heads", LLM_KV_ATTENTION_HEAD_COUNT, GGUF_TYPE_UINT32, NAN },
            { "num_key_value_heads", LLM_KV_ATTENTION_HEAD_COUNT_KV, GGUF_TYPE_UINT32, 1 },
            { "rope_scaling.original_max_position_embeddings", LLM_KV_CONTEXT_LENGTH, GGUF_TYPE_FLOAT32, NAN },
            { "rope_theta", LLM_KV_ROPE_FREQ_BASE, GGUF_TYPE_UINT32, 10000 },
            { "rope_scaling.factor", LLM_KV_ROPE_SCALING_FACTOR, GGUF_TYPE_FLOAT32, 1 },
            { "head_dim", LLM_KV_ATTENTION_KEY_LENGTH, GGUF_TYPE_UINT32, NAN },
            { "qk_rope_head_dim", LLM_KV_ROPE_DIMENSION_COUNT, GGUF_TYPE_UINT32, NAN },
            { "rms_norm_eps", LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, GGUF_TYPE_FLOAT32, NAN },
            { "q_lora_rank", LLM_KV_ATTENTION_Q_LORA_RANK, GGUF_TYPE_UINT32, NAN },
            { "sliding_window", LLM_KV_ATTENTION_SLIDING_WINDOW, GGUF_TYPE_UINT32, NAN },
            { "moe_intermediate_size", LLM_KV_EXPERT_FEED_FORWARD_LENGTH, GGUF_TYPE_UINT32, NAN },
            { "n_shared_experts", LLM_KV_EXPERT_SHARED_COUNT, GGUF_TYPE_UINT32, NAN },
            { "routed_scaling_factor", LLM_KV_EXPERT_WEIGHTS_SCALE, GGUF_TYPE_FLOAT32, 1 },
            { "norm_topk_prob", LLM_KV_EXPERT_WEIGHTS_NORM, GGUF_TYPE_BOOL, 1 },
            { "swiglu_limit", LLM_KV_SWIGLU_CLAMP_EXP, GGUF_TYPE_FLOAT32, NAN },
            { "index_n_heads", LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, GGUF_TYPE_UINT32, NAN },
            { "index_head_dim", LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, GGUF_TYPE_UINT32, NAN },
            { "index_topk", LLM_KV_ATTENTION_INDEXER_TOP_K, GGUF_TYPE_UINT32, NAN },
            { "o_groups", LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT, GGUF_TYPE_UINT32, NAN },
            { "o_lora_rank", LLM_KV_ATTENTION_OUTPUT_LORA_RANK, GGUF_TYPE_UINT32, NAN },
            { "hc_mult", LLM_KV_HYPER_CONNECTION_COUNT, GGUF_TYPE_UINT32, NAN },
            { "hc_sinkhorn_iters", LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, GGUF_TYPE_UINT32, NAN },
            { "hc_eps", LLM_KV_HYPER_CONNECTION_EPSILON, GGUF_TYPE_FLOAT32, NAN },
            { "compress_rope_theta", LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE, GGUF_TYPE_UINT32, NAN },
            { "rope_scaling.beta_fast", LLM_KV_ROPE_SCALING_YARN_BETA_FAST, GGUF_TYPE_FLOAT32, 32 },
            { "rope_scaling.beta_slow", LLM_KV_ROPE_SCALING_YARN_BETA_SLOW, GGUF_TYPE_FLOAT32, 1 },
        };
        for (const auto & r : renamed) {
            const std::string name = std::string("deepseek41.") + r.name;
            const double v = value(r.from, r.fallback);
            switch (r.type) {
                case GGUF_TYPE_UINT32:  gguf_set_val_u32 (c, name.c_str(), (uint32_t) v); break;
                case GGUF_TYPE_FLOAT32: gguf_set_val_f32 (c, name.c_str(), (float) v); break;
                default:                gguf_set_val_bool(c, name.c_str(), v != 0); break;
            }
        }
        const int64_t ratios = gguf_find_key(c, kv(LLM_KV_ATTENTION_COMPRESS_RATIOS).c_str());
        GGML_ASSERT(ratios >= 0);
        gguf_set_arr_data(c, "deepseek41.compress_ratios", gguf_get_arr_type(c, ratios), gguf_get_arr_data(c, ratios),
                          gguf_get_arr_n(c, ratios));
        gguf_set_val_str(c, "deepseek41.scoring_func", "sqrtsoftplus");

        const std::vector<uint32_t> primes32(primes.begin(), primes.end());
        const std::vector<uint32_t> map32(token_map.begin(), token_map.end());
        gguf_set_val_str (c, kv(LLM_KV_ENGRAM_ENCODING).c_str(), "e4m3_e8m0_32_row264");
        gguf_set_val_u32 (c, kv(LLM_KV_ENGRAM_COMPRESSED_VOCAB_SIZE).c_str(), compressed);
        gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_ROWS).c_str(), GGUF_TYPE_UINT32, rows.data(), rows.size());
        gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_PRIMES).c_str(), GGUF_TYPE_UINT32, primes32.data(), primes32.size());
        gguf_set_arr_data(c, kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(), GGUF_TYPE_UINT32, map32.data(), map32.size());
        return g;
    };

    // a prompt of two sequences' worth of positions; its predecessors are its own tokens
    const uint32_t n_tokens = 40;
    std::vector<llama_token> tokens(n_tokens);
    std::vector<llama_pos> pos(n_tokens);
    std::vector<llama_token> prev(n_tokens*(n_gram - 1));
    for (uint32_t i = 0; i < n_tokens; ++i) {
        tokens[i] = llama_token(gen() % vocab);
        pos[i]    = llama_pos(i < 25 ? i : i - 25);
        for (uint32_t s = 1; s < n_gram; ++s) {
            prev[i*(n_gram - 1) + (n_gram - 1 - s)] = pos[i] >= (llama_pos) s ? tokens[i - s] : LLAMA_TOKEN_NULL;
        }
    }

    const char * names[3] = { "engram.*", "ple.*", "e4m3_e8m0_32_row264" };
    std::vector<int32_t> found[3];
    int failures = 0;
    for (int which = 0; which < 3; ++which) {
        // the metadata read as a load reads it, up to the hyperparameters (as llama_ssd_model_facts does)
        gguf_context_ptr g = layout(which);
        std::vector<std::string> splits;
        llama_model_loader ml(g.get(), nullptr, nullptr, "", splits, nullptr, /* use_mmap */ false,
            /* use_direct_io */ false, /* check_tensors */ false, /* defer_experts */ false, /* no_alloc */ true,
            nullptr, nullptr);
        llama_model m(llama_model_default_params());
        try {
            m.load_arch(ml);
            m.load_hparams(ml);
        } catch (const std::exception & error) {
            printf("%s: the %s reader refused its metadata: %s\n", __func__, names[which], error.what());
            return 1;
        }
        const bool same = m.engram_n_layer == layers.size() && m.engram_pad_id == pad && m.engram_token_map == token_map &&
            m.engram_multipliers == mult && m.engram_primes == primes &&
            m.engram_offsets == (which == 1 ? global : offsets) &&
            m.hparams.engram_n_head == n_head && m.hparams.engram_key_length == key &&
            m.hparams.engram_max_ngram_size == n_gram;
        if (!same) {
            printf("%s: the %s reader's parameters differ\n", __func__, names[which]);
            ++failures;
        }
        for (uint32_t e = 0; e < m.engram_n_layer; ++e) {
            const llama_dsv41_engram_hash_params hp = {
                n_gram, n_head, m.engram_multipliers.data() + e*n_gram, m.engram_primes.data() + e*n_cols,
                m.engram_offsets.data() + e*n_cols, m.engram_token_map.data(), m.engram_token_map.size(), m.engram_pad_id,
            };
            std::vector<int32_t> out(n_tokens*n_cols);
            llama_dsv41_engram_hash(hp, n_tokens, tokens.data(), pos.data(), prev.data(), out.data());
            const uint64_t first = which == 1 ? global[e*n_cols] : 0; // ple.*: the rows of the layers before
            for (auto & row : out) {
                found[which].push_back(row - (int32_t) first);
            }
        }
    }
    for (int which = 1; which < 3; ++which) {
        if (found[which] != found[0]) {
            printf("%s: the %s rows differ from the engram.* rows\n", __func__, names[which]);
            ++failures;
        }
    }
    printf("%s: engram.*, ple.* and e4m3_e8m0_32_row264 readers: %s (%zu rows each)\n", __func__,
           failures ? "DIFFERENT" : "identical", found[0].size());
    return failures;
}

static int test_engram_layouts(const size_t seed, const ggml_log_level log_level) {
    const llm_arch arch = LLM_ARCH_DEEPSEEK41;
    const LLM_KV kv(arch);
    const size_t n_cols = (DSV41_ENGRAM_NGRAM - 1) * DSV41_ENGRAM_HEADS;

    dsv41_engram_layouts_data ud;
    ud.seed = seed;
    uint64_t n_rows = 0;
    for (size_t e = 0; e < DSV41_ENGRAM_LAYERS.size(); ++e) {
        n_rows += dsv41_engram_rows(e);
    }
    std::mt19937 gen(seed);
    ud.table.resize(n_rows*DSV41_ENGRAM_ROW_BYTES);
    for (size_t i = 0; i < ud.table.size(); ++i) {
        // E8M0 scales near 2^-6, E4M3 codes but the NaN ones
        ud.table[i] = i % 33 == 0 ? uint8_t(116 + gen() % 8) : uint8_t(gen() % 256);
        if (i % 33 != 0 && (ud.table[i] & 127) == 127) {
            ud.table[i] ^= 1;
        }
    }

    gguf_context_ptr per_layer = get_gguf_ctx(arch, moe_mandatory(arch));
    gguf_context_ptr one_table = get_gguf_ctx(arch, moe_mandatory(arch));
    for (const llm_kv key : { LLM_KV_ENGRAM_LAYER_IDS, LLM_KV_ENGRAM_HEAD_COUNT, LLM_KV_ENGRAM_KEY_LENGTH,
                              LLM_KV_ENGRAM_MAX_NGRAM_SIZE, LLM_KV_ENGRAM_PAD_ID, LLM_KV_ENGRAM_MULTIPLIERS,
                              LLM_KV_ENGRAM_PRIMES, LLM_KV_ENGRAM_OFFSETS }) {
        GGML_ASSERT(gguf_remove_key(one_table.get(), kv(key).c_str()) >= 0);
    }
    std::vector<uint64_t> offsets = DSV41_ENGRAM_OFFSETS;
    uint64_t base = 0;
    for (size_t e = 0; e < DSV41_ENGRAM_LAYERS.size(); base += dsv41_engram_rows(e++)) {
        for (size_t b = 0; b < n_cols; ++b) {
            offsets[e*n_cols + b] += base;
        }
    }
    gguf_context * ctx = one_table.get();
    gguf_set_arr_data(ctx, kv(LLM_KV_PLE_LAYERS).c_str(),            GGUF_TYPE_UINT32, DSV41_ENGRAM_LAYERS.data(), DSV41_ENGRAM_LAYERS.size());
    gguf_set_val_u32 (ctx, kv(LLM_KV_PLE_HEADS_PER_NGRAM).c_str(),        DSV41_ENGRAM_HEADS);
    gguf_set_val_u32 (ctx, kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER).c_str(), DSV41_ENGRAM_KEY_LENGTH);
    gguf_set_val_u32 (ctx, kv(LLM_KV_PLE_NGRAM_SIZE).c_str(),             DSV41_ENGRAM_NGRAM);
    // ple.* names the pad by a token whose compressed id is the engram.* pad id: 63 % 61 = 2
    gguf_set_val_u32 (ctx, kv(LLM_KV_ENGRAM_PAD_TOKEN_ID).c_str(),        63);
    gguf_set_arr_data(ctx, kv(LLM_KV_PLE_LAYER_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, DSV41_ENGRAM_MULTIPLIERS.data(), DSV41_ENGRAM_MULTIPLIERS.size());
    gguf_set_arr_data(ctx, kv(LLM_KV_PLE_HEAD_VOCAB_SIZES).c_str(),  GGUF_TYPE_UINT64, DSV41_ENGRAM_PRIMES.data(),      DSV41_ENGRAM_PRIMES.size());
    gguf_set_arr_data(ctx, kv(LLM_KV_PLE_HEAD_OFFSETS).c_str(),      GGUF_TYPE_UINT64, offsets.data(),                  offsets.size());
    {
        // the table's type: a model made from metadata alone takes each tensor's type from it
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type  = GGML_TYPE_MXFP8;
        t.ne[0] = DSV41_ENGRAM_KEY_LENGTH;
        t.ne[1] = (int64_t) n_rows;
        t.ne[2] = t.ne[3] = 1;
        t.nb[0] = ggml_type_size(t.type);
        t.nb[1] = DSV41_ENGRAM_ROW_BYTES;
        t.nb[2] = t.nb[3] = t.nb[1]*n_rows;
        ggml_set_name(&t, "per_layer_token_embd.weight");
        gguf_add_tensor(ctx, &t);
    }

    struct log_data_t {
        ggml_log_callback callback;
        void * user_data;
        ggml_log_level min_level;
    } ld;
    llama_log_get(&ld.callback, &ld.user_data);
    ld.min_level = log_level;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const auto * ld = (const log_data_t *) user_data;
        ld->callback(level >= ld->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ld->user_data);
    }, &ld);

    std::vector<ggml_backend_dev_t> devs = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    std::vector<float> logits[2];
    gguf_context * layouts[2] = { per_layer.get(), one_table.get() };
    for (int i = 0; i < 2; ++i) {
        llama_model_params model_params = llama_model_default_params();
        model_params.progress_callback = silent_model_load_progress;
        model_params.devices = devs.data();
        llama_model_ptr model(llama_model_init_from_user(layouts[i], set_engram_layouts_data, &ud, model_params));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            throw std::runtime_error("failed to create llama context");
        }
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        // the prompt crosses the tokens the map marks -1
        std::vector<llama_token> tokens = get_tokens(32, n_vocab, seed);
        tokens[4]  = DSV41_ENGRAM_DEAD_TOKENS[0];
        tokens[20] = DSV41_ENGRAM_DEAD_TOKENS[1];
        logits[i] = get_test_outputs(model.get(), lctx.get(), tokens);
        if (i == 1) {
            test_engram_files(model.get(), one_table.get(), model_params, ctx_params, tokens, logits[i]);
        }
    }
    const int readers = test_engram_readers(seed);
    llama_log_set(ld.callback, ld.user_data);

    const bool ok = logits[0] == logits[1];
    printf("%s: engram.* vs ple.* (MXFP8 table) layout: %s (nmse %.3g)\n", __func__,
           ok ? "identical" : "DIFFERENT", nmse(logits[0], logits[1]));
    return ok && readers == 0 ? 0 : 1;
}

static std::string describe_node_signature(const ggml_tensor * t) {
    char buf[512];
    std::string op_name = ggml_op_name(t->op);
    if (t->op == GGML_OP_UNARY) {
        op_name += ":";
        op_name += ggml_unary_op_name(ggml_get_unary_op(t));
    } else if (t->op == GGML_OP_GLU) {
        op_name += ":";
        op_name += ggml_glu_op_name(ggml_get_glu_op(t));
    } else if (t->op == GGML_OP_ROPE || t->op == GGML_OP_ROPE_BACK) {
        const int32_t mode = t->op_params[2];
        const int32_t offs = t->op_params[15];
        char extra[64];
        snprintf(extra, sizeof(extra), "(mode=%d,offs=%d)", mode, offs);
        op_name += extra;
    } else if (t->op == GGML_OP_CONCAT) {
        char extra[32];
        snprintf(extra, sizeof(extra), "(dim=%d)", t->op_params[0]);
        op_name += extra;
    } else if (t->op == GGML_OP_PAD) {
        char extra[64];
        snprintf(extra, sizeof(extra), "(lp=%d,%d,%d,%d,c=%d)",
            t->op_params[0], t->op_params[2],
            t->op_params[4], t->op_params[6],
            t->op_params[8]);
        op_name += extra;
    } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        char extra[64];
        snprintf(extra, sizeof(extra), "(dk=%" PRId64 ",dv=%" PRId64 ")",
            t->src[0] ? t->src[0]->ne[0] : 0, t->src[2] ? t->src[2]->ne[0] : 0);
        op_name += extra;
    } else if (t->op == GGML_OP_GATED_DELTA_NET) {
        char extra[64];
        snprintf(extra, sizeof(extra), "(Sv=%" PRId64 ",planes=%d)",
            t->src[2] ? t->src[2]->ne[0] : 0, t->src[6] != nullptr ? 1 : 0);
        op_name += extra;
    }

    std::string srcs;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (t->src[i] == nullptr) {
            continue;
        }
        if (!srcs.empty()) {
            srcs += ",";
        }
        const ggml_tensor * s = t->src[i];
        char sb[96];
        snprintf(sb, sizeof(sb), "%s[%c%c%c]",
            ggml_type_name(s->type),
            ggml_is_contiguous(s)      ? 'C' : '-',
            ggml_is_contiguous_rows(s) ? 'R' : '-',
            ggml_is_contiguous_1(s)    ? '1' : '-');
        srcs += sb;
    }

    snprintf(buf, sizeof(buf), "%s -> %s[%c%c%c] (%s)",
        op_name.c_str(),
        ggml_type_name(t->type),
        ggml_is_contiguous(t)      ? 'C' : '-',
        ggml_is_contiguous_rows(t) ? 'R' : '-',
        ggml_is_contiguous_1(t)    ? '1' : '-',
        srcs.c_str());
    return std::string(buf);
}

static bool is_compute_node(const ggml_tensor * t) {
    if (t == nullptr || ggml_is_empty(t)) {
        return false;
    }
    switch (t->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
        case GGML_OP_CUSTOM:
            return false;
        default:
            return true;
    }
}

static bool is_expected_cpu_node(const ggml_tensor * t) {
    // Model weights explicitly pinned to host memory (e.g. DeepSeek-V4.1 Engram tables)
    // legitimately run their GET_ROWS lookup on the CPU.
    if (t->op == GGML_OP_GET_ROWS && t->src[0] != nullptr &&
            t->src[0]->op == GGML_OP_NONE && t->src[0]->buffer != nullptr &&
            ggml_backend_buffer_is_host(t->src[0]->buffer)) {
        return true;
    }
    return false;
}

static std::vector<llm_arch> get_audit_archs(const llm_arch target_arch) {
    if (target_arch != LLM_ARCH_UNKNOWN) {
        return { target_arch };
    }
    return {
        LLM_ARCH_DEEPSEEK41,
        LLM_ARCH_QWEN4EXP,
        LLM_ARCH_QWEN35MOE,
        LLM_ARCH_MUSE_SPARK,
        LLM_ARCH_KIMI_K3,
        LLM_ARCH_DEEPSEEK2,
        LLM_ARCH_GLM_DSA,
        LLM_ARCH_QWEN3NEXT,
        LLM_ARCH_KIMI_LINEAR,
        LLM_ARCH_MISTRAL4,
        LLM_ARCH_LLAMA4,
        LLM_ARCH_MINIMAX_M2,
        LLM_ARCH_STEP35,
        LLM_ARCH_OPENAI_MOE,
    };
}

static int run_decode_batch(llama_context * lctx, const std::vector<llama_token> & tokens, const uint32_t pos0) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_batch_add(batch, tokens[i], (llama_pos) (pos0 + i), { 0 }, i + 1 == tokens.size());
    }
    const int rc = llama_decode(lctx, batch);
    llama_batch_free(batch);
    return rc;
}

static int test_gpu_splits(const llm_arch target_arch, const size_t seed, const ggml_log_level log_level, const bool dump_ops) {
    struct log_data_t {
        ggml_log_callback callback;
        void * user_data;
        ggml_log_level min_level;
    } ld;
    llama_log_get(&ld.callback, &ld.user_data);
    ld.min_level = log_level;
    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const auto * ld = (const log_data_t *) user_data;
        ld->callback(level >= ld->min_level ? level : GGML_LOG_LEVEL_DEBUG, text, ld->user_data);
    }, &ld);

    std::vector<ggml_backend_dev_t> devs;
    if (dump_ops) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu != nullptr) {
            devs.push_back(cpu);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto dtype = ggml_backend_dev_type(dev);
            if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                devs.push_back(dev);
            }
        }
        if (devs.empty()) {
            llama_log_set(ld.callback, ld.user_data);
            printf("%s: no GPU device available, skipping\n", __func__);
            return 0;
        }
    }

    const std::vector<llm_arch> archs = get_audit_archs(target_arch);
    const std::vector<llama_token> tokens = get_tokens(65, 128, seed);
    const std::vector<llama_token> pp_tokens(tokens.begin(), tokens.begin() + 64);
    const std::vector<llama_token> tg_tokens(tokens.begin() + 64, tokens.begin() + 65);

    struct audit_state {
        ggml_backend_dev_t gpu_dev = nullptr;
        bool active = false;
        bool dump_ops = false;
        bool saw_fa = false;
        size_t n_nodes = 0;
        size_t n_expected_cpu = 0;
        std::map<std::string, size_t> all_ops;
        std::map<std::string, size_t> unsupported_ops;
        std::map<std::string, size_t> unexpected_cpu_ops;
    };

    auto eval_cb = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
        auto * st = (audit_state *) user_data;
        if (!ask || !st->active || !is_compute_node(t)) {
            return false;
        }
        ++st->n_nodes;
        if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            st->saw_fa = true;
        }
        if (is_expected_cpu_node(t)) {
            ++st->n_expected_cpu;
            return false;
        }
        if (st->dump_ops) {
            ++st->all_ops[describe_node_signature(t)];
            return false;
        }
        if (!ggml_backend_dev_supports_op(st->gpu_dev, t)) {
            ++st->unsupported_ops[describe_node_signature(t)];
            return false;
        }
        if (t->buffer != nullptr) {
            ggml_backend_dev_t assigned = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if (assigned != nullptr && assigned != st->gpu_dev) {
                ++st->unexpected_cpu_ops[describe_node_signature(t)];
            }
        }
        return false;
    };

    bool all_ok = true;
    std::map<std::string, std::set<std::string>> global_ops;

    if (!dump_ops) {
        printf("|%14s|%28s|%4s|%4s|%6s|%6s|%6s|%6s|%6s|\n",
            "Arch", "Device", "FA", "Pass", "Nodes", "ExpCPU", "Unsup", "Split", "Status");
        printf("|--------------|----------------------------|----|----|------|------|------|------|------|\n");
    }

    // Use AUTO in GPU-split mode so synthetic fixtures whose shape intentionally falls outside
    // a backend's specialized Flash Attention kernel (e.g. CUDA MLA dk=576 with n_head=1)
    // resolve FA the same way production contexts do, while still auditing FA=on on all
    // supported shapes and FA=off everywhere.
    const std::array<llama_flash_attn_type, 2> fa_modes = dump_ops
        ? std::array<llama_flash_attn_type, 2>{ LLAMA_FLASH_ATTN_TYPE_ENABLED, LLAMA_FLASH_ATTN_TYPE_DISABLED }
        : std::array<llama_flash_attn_type, 2>{ LLAMA_FLASH_ATTN_TYPE_AUTO,    LLAMA_FLASH_ATTN_TYPE_DISABLED };

    for (ggml_backend_dev_t dev : devs) {
        for (const llm_arch arch : archs) {
            const bool moe = moe_mandatory(arch) ? true : moe_implemented(arch);
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, /* n_ctx = */ 128);

            for (const llama_flash_attn_type fa : fa_modes) {
                const char * fa_req = fa == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "off" :
                                      (fa == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" : "auto");

                llama_model_params model_params = llama_model_default_params();
                model_params.progress_callback = silent_model_load_progress;
                ggml_backend_dev_t model_devs[2] = { dev, nullptr };
                model_params.devices = model_devs;

                size_t tmp_seed = seed;
                llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tmp_seed, model_params));
                if (!model) {
                    fprintf(stderr, "%s: failed to create model for %s\n", __func__, llm_arch_name(arch));
                    all_ok = false;
                    continue;
                }

                audit_state st;
                st.gpu_dev  = dev;
                st.dump_ops = dump_ops;

                llama_context_params ctx_params = get_ctx_params(*model, /* encode = */ false);
                ctx_params.flash_attn_type   = fa;
                ctx_params.cb_eval           = eval_cb;
                ctx_params.cb_eval_user_data = &st;

                llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
                if (!lctx) {
                    fprintf(stderr, "%s: failed to create context for %s (fa=%s)\n", __func__, llm_arch_name(arch), fa_req);
                    all_ok = false;
                    continue;
                }

                for (int phase = 0; phase < 2; ++phase) {
                    const char * phase_str = phase == 0 ? "pp64" : "tg1";
                    st.saw_fa = false;
                    st.n_nodes = 0;
                    st.n_expected_cpu = 0;
                    st.all_ops.clear();
                    st.unsupported_ops.clear();
                    st.unexpected_cpu_ops.clear();
                    st.active = true;

                    const int rc = phase == 0
                        ? run_decode_batch(lctx.get(), pp_tokens, 0)
                        : run_decode_batch(lctx.get(), tg_tokens, 64);

                    st.active = false;
                    if (rc != 0) {
                        fprintf(stderr, "%s: decode failed for %s (fa=%s, %s)\n", __func__, llm_arch_name(arch), fa_req, phase_str);
                        all_ok = false;
                        break;
                    }

                    const char * fa_eff = fa == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "off" : (st.saw_fa ? "on" : "off*");
                    if (dump_ops) {
                        const std::string tag = std::string(llm_arch_name(arch)) + ":" + fa_req + ":" + phase_str;
                        for (const auto & kv : st.all_ops) {
                            global_ops[kv.first].insert(tag);
                        }
                    } else {
                        const bool fa_required = fa == LLAMA_FLASH_ATTN_TYPE_AUTO &&
                            (arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_QWEN4EXP);
                        const bool ok = st.unsupported_ops.empty() && st.unexpected_cpu_ops.empty() && (!fa_required || st.saw_fa);
                        if (!ok) {
                            all_ok = false;
                        }
                        printf("|%14s|%28s|%4s|%4s|%6zu|%6zu|%6zu|%6zu|%6s|\n",
                            llm_arch_name(arch),
                            ggml_backend_dev_description(dev),
                            fa_eff,
                            phase_str,
                            st.n_nodes,
                            st.n_expected_cpu,
                            st.unsupported_ops.size(),
                            st.unexpected_cpu_ops.size(),
                            ok ? "OK" : "FAIL");
                        if (fa_required && !st.saw_fa) {
                            printf("  FA_FALLBACK [%s %s]: AUTO unexpectedly disabled FLASH_ATTN_EXT\n",
                                llm_arch_name(arch), phase_str);
                        }
                        for (const auto & kv : st.unsupported_ops) {
                            printf("  UNSUPPORTED [%s fa=%s %s] x%zu: %s\n",
                                llm_arch_name(arch), fa_eff, phase_str, kv.second, kv.first.c_str());
                        }
                        for (const auto & kv : st.unexpected_cpu_ops) {
                            printf("  CPU_SPLIT   [%s fa=%s %s] x%zu: %s\n",
                                llm_arch_name(arch), fa_eff, phase_str, kv.second, kv.first.c_str());
                        }
                    }
                }
            }
        }
    }

    if (dump_ops) {
        for (const auto & kv : global_ops) {
            printf("OP\t%s\t", kv.first.c_str());
            bool first = true;
            for (const auto & tag : kv.second) {
                printf("%s%s", first ? "" : ",", tag.c_str());
                first = false;
            }
            printf("\n");
        }
    }

    llama_log_set(ld.callback, ld.user_data);
    return all_ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    // FIXME these tests are disabled in the CI for macOS-latest-cmake-arm64 because they are segfaulting
    common_init();
    std::random_device rd;

    llm_arch arch = LLM_ARCH_UNKNOWN;
    size_t seed = rd();
    ggml_log_level log_level = GGML_LOG_LEVEL_ERROR;
    std::string out;
    bool gemma4_shared_kv = false;
    bool kv_grow = false;
    bool nextn = false;
    bool engram_layouts = false;
    bool dense_ssd = false;
    bool file_ssd = false;
    bool seq_rm_startup = false;
    bool keep_at = false;
    bool keep_random = false;
    bool gpu_splits = false;
    bool dump_ops = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--gemma4-shared-kv") == 0) {
            gemma4_shared_kv = true;
            continue;
        }
        if (strcmp(argv[i], "--kv-grow") == 0) {
            kv_grow = true;
            continue;
        }
        if (strcmp(argv[i], "--nextn") == 0) {
            nextn = true;
            continue;
        }
        if (strcmp(argv[i], "--engram-layouts") == 0) {
            engram_layouts = true;
            continue;
        }
        if (strcmp(argv[i], "--file-ssd") == 0) {
            file_ssd = true;
            continue;
        }
        if (strcmp(argv[i], "--dense-ssd") == 0) {
            dense_ssd = true;
            continue;
        }
        if (strcmp(argv[i], "--seq-rm-startup") == 0) {
            seq_rm_startup = true;
            continue;
        }
        if (strcmp(argv[i], "--keep-at") == 0) {
            keep_at = true;
            continue;
        }
        if (strcmp(argv[i], "--keep-random") == 0) {
            keep_random = true;
            continue;
        }
        if (strcmp(argv[i], "--gpu-splits") == 0) {
            gpu_splits = true;
            continue;
        }
        if (strcmp(argv[i], "--dump-ops") == 0) {
            dump_ops = true;
            continue;
        }
        if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                arch = llm_arch_from_string(arch_name);
                if (arch == LLM_ARCH_UNKNOWN) {
                    LOG_ERR("%s: unkown LLM architecture: %s\n", __func__, arch_name.c_str());
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        }
        if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        }
        if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            log_level = GGML_LOG_LEVEL_INFO;
            continue;
        }
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        }
    }
    printf("%s: using seed %zu\n", __func__, seed);

    try {
        if (!out.empty()) {
            return save_models(arch, seed, log_level, out);
        }
        if (gemma4_shared_kv) {
            return test_gemma4_shared_kv(seed);
        }
        if (kv_grow) {
            return test_kv_grow(arch, seed, log_level);
        }
        if (nextn) {
            return test_nextn(arch, seed, log_level);
        }
        if (engram_layouts) {
            return test_engram_layouts(seed, log_level);
        }
        if (file_ssd) {
            return test_file_ssd(arch, seed);
        }
        if (dense_ssd) {
            return test_dense_ssd(seed, log_level);
        }
        if (seq_rm_startup) {
            return test_seq_rm_startup(seed);
        }
        if (keep_at) {
            return test_keep_at(seed, log_level);
        }
        if (keep_random) {
            return test_keep_random(log_level);
        }
        if (gpu_splits || dump_ops) {
            return test_gpu_splits(arch, seed, log_level, dump_ops);
        }
        return test_backends(arch, seed, log_level);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
