#include "llama.h"
#include "llama-arch.h"
#include "llama-context.h"
#include "llama-graph.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdio>
#include <memory>
#include <vector>

namespace {

void zero_init_tensor(ggml_tensor * t, void *) {
    if (!t || !t->buffer) {
        return;
    }
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes > 0) {
        std::vector<uint8_t> zeros(nbytes, 0);
        ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
    }
}

bool require(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
    return ok;
}

// F5a: Build a real DeepSeek2 model & graph from GGUF general.tensor_extra.{name,prec_a4}
// metadata without manually calling ggml_prec_set_src. Verify that blk.0.attn_q_a.weight
// (which models/deepseek2.cpp multiplies via direct ggml_mul_mat, bypassing build_lora_mm)
// and output.weight both receive GGML_PREC_Q8, while unmarked blk.0.ffn_gate.weight stays DEFAULT.
bool test_deepseek2_metadata_prec_propagation() {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK2, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_DEEPSEEK2));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(128));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(256));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(256));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,  uint32_t(256));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,         uint32_t(0));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,       uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,      uint32_t(64));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,        uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    const char * extra_names[2] = { "blk.0.attn_q_a.weight", "output.weight" };
    const int8_t extra_prec_a4[2] = { 0, 0 };
    gguf_set_arr_str(gguf.get(), "general.tensor_extra.name", extra_names, 2);
    gguf_set_arr_data(gguf.get(), "general.tensor_extra.prec_a4", GGUF_TYPE_BOOL, extra_prec_a4, 2);

    ggml_backend_dev_t cpu_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.devices = cpu_devs;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
        llama_model_free);
    bool ok = require(model != nullptr, "DeepSeek2 synthetic model loaded");
    if (!ok) {
        return false;
    }

    ok = require(model->layers.size() == 1 && model->layers[0].wq_a != nullptr &&
                 model->layers[0].ffn_gate != nullptr && model->output != nullptr,
                 "DeepSeek2 wq_a, ffn_gate, and output tensors created") && ok;
    if (!ok) {
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 64;
    cparams.n_batch         = 32;
    cparams.n_ubatch        = 32;
    cparams.n_threads       = 1;
    cparams.n_threads_batch = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> lctx(
        llama_init_from_model(model.get(), cparams),
        llama_free);
    ok = require(lctx != nullptr, "DeepSeek2 context created") && ok;
    if (!ok) {
        return false;
    }

    // Build a real 32-token DeepSeek2 graph through llama_context::graph_reserve -> llama_model::build_graph
    // with no manual ggml_prec_set_src calls.
    auto mctx = lctx->get_memory()->init_full();
    ggml_cgraph * gf = lctx->graph_reserve(32, 1, 1, mctx.get(), /*split_only=*/true);
    ok = require(gf != nullptr && ggml_graph_n_nodes(gf) > 0, "DeepSeek2 graph built") && ok;

    bool found_wq_a     = false;
    bool found_output   = false;
    bool found_ffn_gate = false;
    for (int i = 0; gf && i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        while (w && w->view_src) {
            w = w->view_src;
        }
        const ggml_prec prec = ggml_prec_get_src(node, 1);
        if (w == model->layers[0].wq_a) {
            found_wq_a = true;
            ok = require(prec == GGML_PREC_Q8,
                         "DeepSeek2 direct ggml_mul_mat(blk.0.attn_q_a.weight) propagated GGML_PREC_Q8") && ok;
        } else if (w == model->output) {
            found_output = true;
            ok = require(prec == GGML_PREC_Q8,
                         "DeepSeek2 output.weight propagated GGML_PREC_Q8") && ok;
        } else if (w == model->layers[0].ffn_gate) {
            found_ffn_gate = true;
            ok = require(prec == GGML_PREC_DEFAULT,
                         "DeepSeek2 unmarked blk.0.ffn_gate.weight stays GGML_PREC_DEFAULT") && ok;
        }
    }

    ok = require(found_wq_a,     "found MUL_MAT node for blk.0.attn_q_a.weight") && ok;
    ok = require(found_output,   "found MUL_MAT node for output.weight") && ok;
    ok = require(found_ffn_gate, "found MUL_MAT node for blk.0.ffn_gate.weight") && ok;

    return ok;
}

// F7: Verify ggml_prec_set_src enforces its supported scope (DEFAULT / Q8 / Q4 on idx == 1 of MUL_MAT/MUL_MAT_ID).
bool test_prec_set_src_scope() {
    ggml_init_params ip{ 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, 256, 32);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   256, 32);
    ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    ggml_tensor * add = ggml_add(ctx, b, b);

    bool ok = true;
    ok = require(ggml_prec_get_src(c, 1) == GGML_PREC_DEFAULT, "default prec_src1 is DEFAULT") && ok;
    ok = require(!ggml_prec_set_src(c, GGML_PREC_F32, 1),  "F32 rejected on src1") && ok;
    ok = require(!ggml_prec_set_src(c, GGML_PREC_BF16, 1), "BF16 rejected on src1") && ok;
    ok = require(!ggml_prec_set_src(c, GGML_PREC_F16, 1),  "F16 rejected on src1") && ok;
    ok = require(!ggml_prec_set_src(c, (ggml_prec) 99, 1), "unknown prec rejected on src1") && ok;
    ok = require(!ggml_prec_set_src(c, GGML_PREC_Q8, 0),   "idx=0 rejected") && ok;
    ok = require(!ggml_prec_set_src(add, GGML_PREC_Q8, 1), "non-MUL_MAT op rejected") && ok;
    ok = require(ggml_prec_get_src(c, 1) == GGML_PREC_DEFAULT, "rejected calls leave op_params unchanged") && ok;

    ok = require(ggml_prec_set_src(c, GGML_PREC_Q8, 1) && ggml_prec_get_src(c, 1) == GGML_PREC_Q8, "Q8 accepted") && ok;
    ok = require(ggml_prec_set_src(c, GGML_PREC_Q4, 1) && ggml_prec_get_src(c, 1) == GGML_PREC_Q4, "Q4 accepted") && ok;
    ok = require(ggml_prec_set_src(c, GGML_PREC_DEFAULT, 1) && ggml_prec_get_src(c, 1) == GGML_PREC_DEFAULT, "DEFAULT accepted") && ok;

    ggml_free(ctx);
    return ok;
}

} // namespace

int main() {
    llama_backend_init();
    bool ok = true;
    ok = test_prec_set_src_scope() && ok;
    ok = test_deepseek2_metadata_prec_propagation() && ok;
    llama_backend_free();
    if (ok) {
        std::printf("test-model-prec-src: ok\n");
    }
    return ok ? 0 : 1;
}
