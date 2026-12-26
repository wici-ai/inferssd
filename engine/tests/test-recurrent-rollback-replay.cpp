// End-to-end regression test for 1-plane strict-F32 GDN speculative rollback replay:
// verifies that when a backend exposes GGML_GDN_REPLAY_PROC (e.g. CUDA), Qwen4 recurrent
// memory allocates 1 live plane + 1 pre-step snapshot + per-token replay inputs instead of
// (1 + n_rs_seq) full planes, and matches exact ground-truth no-rollback decoding across:
//   1. Multi-sequence partial & deep speculative rollbacks (seq_rm)
//   2. Cumulative double seq_rm before next decode
//   3. Cross-sequence decode flushing another sequence's pending replay while keeping rs_max
//      for a subsequent deeper rollback on the same cell (F2)
//   4. seq_cp after pending rollback, plus seq_cp -> seq_keep -> seq_rm on the copy (F1)
//   5. state_seq_get_data / state_seq_set_data + state_seq_can_save_at after pending rollback
//   6. state_seq_keep_at during a multi-token ubatch in replay mode (no OOB plane writes)
//   7. Displaced idle cell swap in find_slot (no stale snapshot replay)

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-gdn-replay.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int32_t kVocab     = 64;
constexpr int32_t kEosToken  = 62;
constexpr int32_t kEmbd      = 64;
constexpr int32_t kHead      = 2;
constexpr int32_t kHeadKv    = 2;
constexpr int32_t kHeadK     = 32;
constexpr int32_t kExperts   = 4;
constexpr int32_t kExpertUse = 2;
constexpr int32_t kFfExp     = 32;
constexpr int32_t kFfShexp   = 32;
constexpr int32_t kSsmConv   = 4;
constexpr int32_t kSsmState  = 64;
constexpr int32_t kSsmGroups = 2;
constexpr int32_t kSsmDtRank = 4;
constexpr int32_t kHcMult    = 2;
constexpr int32_t kHcLowRank = 8;
constexpr int32_t kIdxHead   = 2;
constexpr int32_t kKPool     = 4;

struct gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x517cc1b727220a95ULL;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = { 64 * 1024 * 1024, nullptr, true };
        gctx = ggml_init(gp);
    }

    ~gguf_builder() {
        if (ctx) { gguf_free(ctx); }
        if (gctx) { ggml_free(gctx); }
    }

    float next_uniform() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t bits = (uint32_t) (rng >> 40);
        return (float) bits / (float) (1u << 24) * 2.0f - 1.0f;
    }

    void add_f32(const std::string & name, std::initializer_list<int64_t> dims, float scale, float offset = 0.0f) {
        int64_t ne[4] = { 1, 1, 1, 1 };
        int n_dims = 0;
        for (int64_t d : dims) { ne[n_dims++] = d; }
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, n_dims, ne);
        ggml_set_name(t, name.c_str());

        const size_t n = (size_t) ggml_nelements(t);
        storage.emplace_back(ggml_nbytes(t));
        auto * dst = reinterpret_cast<float *>(storage.back().data());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = offset + scale * next_uniform();
        }
        t->data = dst;
        gguf_add_tensor(ctx, t);
    }

    bool write(const std::filesystem::path & path) {
        return gguf_write_to_file(ctx, path.string().c_str(), false);
    }
};

bool write_qwen4exp_replay_gguf(const std::filesystem::path & path) {
    constexpr int32_t n_layer = 4; // 3 GDN layers (0,1,2) + 1 QSA layer (3)
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.ctx, "general.name", "tiny-qwen4exp-replay");
    gguf_set_val_u32(b.ctx, "qwen4exp.context_length", 256);
    gguf_set_val_u32(b.ctx, "qwen4exp.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.block_count", n_layer);
    gguf_set_val_u32(b.ctx, "qwen4exp.feed_forward_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_count", kExperts);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_used_count", kExpertUse);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_shared_feed_forward_length", kFfShexp);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "qwen4exp.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "qwen4exp.rope.dimension_count", kHeadK);
    const int32_t rope_sections[4] = { 8, 8, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.full_attention_interval", 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.conv_kernel", kSsmConv);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.inner_size", kSsmState * kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.state_size", kSsmState);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.time_step_rank", kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.group_count", kSsmGroups);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.count", kHcMult);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.low_rank", kHcLowRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.head_count", kIdxHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.key_length", 32);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.top_k", 8);
    const int32_t compress_ratios[n_layer] = { 0, 0, 0, kKPool };
    gguf_set_arr_data(b.ctx, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, compress_ratios, n_layer);

    std::vector<std::string> tok_storage;
    std::vector<const char *> tok_ptrs;
    std::vector<int32_t> tok_types;
    tok_storage.reserve(kVocab);
    tok_ptrs.reserve(kVocab);
    tok_types.reserve(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        tok_storage.push_back(i == kEosToken ? "<|im_end|>" : ("tok" + std::to_string(i)));
        tok_types.push_back(i == kEosToken ? 3 : 1);
    }
    for (const auto & s : tok_storage) {
        tok_ptrs.push_back(s.c_str());
    }
    const char * merges[] = { "t o" };
    gguf_set_val_str(b.ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(b.ctx, "tokenizer.ggml.pre", "qwen4");
    gguf_set_arr_str(b.ctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(b.ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
    gguf_set_arr_str(b.ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.eos_token_id", (uint32_t) kEosToken);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.padding_token_id", (uint32_t) kEosToken);
    gguf_set_val_bool(b.ctx, "tokenizer.ggml.add_bos_token", false);

    const int64_t hc_dim    = (int64_t) kHcMult * kEmbd;
    const int64_t key_dim   = (int64_t) kSsmState * kSsmGroups;
    const int64_t value_dim = (int64_t) kSsmState * kSsmDtRank;
    const int64_t conv_dim  = key_dim * 2 + value_dim;

    b.add_f32("token_embd.weight",     { kEmbd, kVocab },      0.25f);
    b.add_f32("output.weight",         { kEmbd, kVocab },      0.25f);
    b.add_f32("output_hc_norm.weight", { hc_dim },             0.02f, 1.0f);
    b.add_f32("output_hc_down.weight", { hc_dim, kHcLowRank }, 0.08f);
    b.add_f32("output_hc_up.weight",   { kHcLowRank, hc_dim }, 0.08f);

    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "hc_attn_norm.weight",   { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_attn_down.weight",   { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_attn_up.weight",     { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_attn_inject.weight", { hc_dim, kHcMult },    0.05f);
        b.add_f32(p + "hc_ffn_norm.weight",    { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_ffn_down.weight",    { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_ffn_up.weight",      { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_ffn_inject.weight",  { hc_dim, kHcMult },    0.05f);

        if ((il + 1) % 4 != 0) {
            b.add_f32(p + "attn_qkv.weight",   { kEmbd, conv_dim },    0.08f);
            b.add_f32(p + "attn_gate.weight",  { kEmbd, value_dim },   0.08f);
            b.add_f32(p + "ssm_conv1d.weight", { kSsmConv, conv_dim }, 0.10f);
            b.add_f32(p + "ssm_dt.bias",       { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_a",             { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_beta.weight",   { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_alpha.weight",  { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_norm.weight",   { kSsmState },          0.02f, 1.0f);
            b.add_f32(p + "ssm_out.weight",    { value_dim, kEmbd },   0.08f);
        } else {
            b.add_f32(p + "attn_q.weight",          { kEmbd, kHead * kHeadK * 2 }, 0.08f);
            b.add_f32(p + "attn_k.weight",          { kEmbd, kHeadKv * kHeadK },   0.08f);
            b.add_f32(p + "attn_v.weight",          { kEmbd, kHeadKv * kHeadK },   0.08f);
            b.add_f32(p + "attn_output.weight",     { kHead * kHeadK, kEmbd },     0.08f);
            b.add_f32(p + "attn_q_norm.weight",     { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "attn_k_norm.weight",     { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "indexer.q_proj.weight",  { kEmbd, kIdxHead * 32 },      0.08f);
            b.add_f32(p + "indexer.k_proj.weight",  { kEmbd, 32 },                 0.08f);
            b.add_f32(p + "indexer.q_norm.weight",  { 32 },                        0.02f, 1.0f);
            b.add_f32(p + "indexer.k_norm.weight",  { 32 },                        0.02f, 1.0f);
        }

        b.add_f32(p + "ffn_gate_inp.weight",       { kEmbd, kExperts },           0.08f);
        b.add_f32(p + "ffn_gate_exps.weight",      { kEmbd, kFfExp, kExperts },   0.08f);
        b.add_f32(p + "ffn_up_exps.weight",        { kEmbd, kFfExp, kExperts },   0.08f);
        b.add_f32(p + "ffn_down_exps.weight",      { kFfExp, kEmbd, kExperts },   0.08f);
        b.add_f32(p + "ffn_gate_inp_shexp.weight", { kEmbd },                     0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight",     { kEmbd, kFfShexp },           0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",       { kEmbd, kFfShexp },           0.08f);
        b.add_f32(p + "ffn_down_shexp.weight",     { kFfShexp, kEmbd },           0.08f);
    }

    return b.write(path);
}

struct replay_tensor_probe {
    int64_t   s_l0_rows    = -1;
    int64_t   s_prev_rows  = -1;
    ggml_type s_prev_type  = GGML_TYPE_COUNT;
    ggml_type rkv_type     = GGML_TYPE_COUNT;
    ggml_type rx_type      = GGML_TYPE_COUNT;

    void inspect_tensor(const ggml_tensor * t) {
        if (!t) { return; }
        std::string_view name(t->name);
        if (name == "cache_s_l0") { s_l0_rows = t->ne[1]; }
        if (name == "cache_s_prev_l0") { s_prev_rows = t->ne[1]; s_prev_type = t->type; }
        if (name == "cache_s_rkv_l0") { rkv_type = t->type; }
        if (name == "cache_r_rx_l0") { rx_type = t->type; }
    }
};

bool probe_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (ask && t) {
        auto * p = static_cast<replay_tensor_probe *>(user_data);
        p->inspect_tensor(t);
        if (t->view_src) { p->inspect_tensor(t->view_src); }
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            if (t->src[i]) {
                p->inspect_tensor(t->src[i]);
                if (t->src[i]->view_src) { p->inspect_tensor(t->src[i]->view_src); }
            }
        }
        return false;
    }
    return true;
}

std::vector<float> decode_one_seq(llama_context * ctx, llama_seq_id seq_id, const std::vector<llama_token> & toks, llama_pos pos0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i]     = toks[i];
        b.pos[i]       = pos0 + (llama_pos) i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = seq_id;
        b.logits[i]    = (i + 1 == toks.size()) ? 1 : 0;
    }
    b.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: llama_decode(seq=%d, n=%zu, pos0=%d) returned %d\n", seq_id, toks.size(), pos0, rc);
        std::exit(1);
    }
    const float * ptr = llama_get_logits_ith(ctx, (int32_t) toks.size() - 1);
    GGML_ASSERT(ptr != nullptr);
    return std::vector<float>(ptr, ptr + kVocab);
}

void decode_two_seqs_equal(
        llama_context * ctx,
        const std::vector<llama_token> & t0, llama_pos p0,
        const std::vector<llama_token> & t1, llama_pos p1) {
    GGML_ASSERT(t0.size() == t1.size());
    const size_t n = t0.size();
    llama_batch b = llama_batch_init((int32_t) (2 * n), 0, 1);
    for (size_t i = 0; i < n; ++i) {
        b.token[i]     = t0[i];
        b.pos[i]       = p0 + (llama_pos) i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = (i + 1 == n) ? 1 : 0;
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t idx = n + i;
        b.token[idx]     = t1[i];
        b.pos[idx]       = p1 + (llama_pos) i;
        b.n_seq_id[idx]  = 1;
        b.seq_id[idx][0] = 1;
        b.logits[idx]    = (i + 1 == n) ? 1 : 0;
    }
    b.n_tokens = (int32_t) (2 * n);
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: decode_two_seqs_equal(n=%zu) returned %d\n", n, rc);
        std::exit(1);
    }
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

int argmax_idx(const std::vector<float> & v) {
    return (int) (std::max_element(v.begin(), v.end()) - v.begin());
}

void assert_logits_match(const char * tag, const std::vector<float> & got, const std::vector<float> & want, float tol) {
    const float diff = max_abs_diff(got, want);
    const int ag = argmax_idx(got);
    const int aw = argmax_idx(want);
    if (!std::isfinite(diff) || diff > tol || ag != aw) {
        std::fprintf(stderr, "FAIL [%s]: max_abs_diff=%.6e (tol=%.1e), argmax=%d vs %d\n", tag, diff, tol, ag, aw);
        std::exit(1);
    }
    std::printf("PASS [%s]: max_abs_diff=%.3e, argmax=%d\n", tag, diff, ag);
}

// Advertise replay on the CPU for context construction only. A sizing probe must
// work even when a live context cannot acquire its descriptors at bind time.
void test_replay_prepare_on_bind(const std::filesystem::path & model_path) {
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto * reg = ggml_backend_dev_backend_reg(cpu);
    static const auto original = reg->iface.get_proc_address;
    static int prepare_calls = 0;
    reg->iface.get_proc_address = [](ggml_backend_reg_t r, const char * name) -> void * {
        if (std::strcmp(name, GGML_GDN_REPLAY_PROC) == 0) {
            ggml_gdn_replay_fn replay = [](ggml_backend_t, const ggml_gdn_replay_params *) { return false; };
            return reinterpret_cast<void *>(replay);
        }
        if (std::strcmp(name, GGML_GDN_REPLAY_PREPARE_PROC) == 0) {
            ggml_gdn_replay_prepare_fn prepare = [](ggml_backend_t backend) {
                GGML_ASSERT(ggml_backend_get_device(backend) == ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                ++prepare_calls;
                return false;
            };
            return reinterpret_cast<void *>(prepare);
        }
        return original(r, name);
    };

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    mp.use_mmap = false;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_rs_seq = 8;
    cp.offload_kqv = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    for (bool sizing : { true, false }) {
        mp.no_alloc = sizing;
        llama_model * model = llama_model_load_from_file(model_path.string().c_str(), mp);
        GGML_ASSERT(model != nullptr);
        llama_context * ctx = llama_init_from_model(model, cp);
        GGML_ASSERT(prepare_calls == (sizing ? 0 : 1));
        GGML_ASSERT((ctx != nullptr) == sizing);
        if (ctx) { llama_free(ctx); }
        llama_model_free(model);
    }
    reg->iface.get_proc_address = original;
    std::printf("PASS [replay-prepare-on-bind]: sizing skipped preparation and live bind propagated failure\n");
}

ggml_backend_dev_t find_replay_gpu_dev() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg && ggml_backend_reg_get_proc_address(reg, GGML_GDN_REPLAY_PROC) != nullptr) {
            return dev;
        }
    }
    return nullptr;
}

void run_rollback_suite(const std::filesystem::path & model_path, int32_t ngl, ggml_backend_dev_t pinned_dev, bool expect_replay_mode, const char * label) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    ggml_backend_dev_t pinned_devs[2] = { pinned_dev, nullptr };
    if (pinned_dev != nullptr) {
        mparams.devices = pinned_devs;
    }
    llama_model * model = llama_model_load_from_file(model_path.string().c_str(), mparams);
    GGML_ASSERT(model != nullptr);

    replay_tensor_probe probe;
    llama_context_params cp_replay = llama_context_default_params();
    cp_replay.n_ctx           = 256;
    cp_replay.n_batch         = 64;
    cp_replay.n_ubatch        = 64;
    cp_replay.n_seq_max       = 3;
    cp_replay.n_rs_seq        = 8;
    cp_replay.offload_kqv     = (ngl > 0);
    cp_replay.kv_unified      = true;
    cp_replay.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp_replay.cb_eval         = probe_cb;
    cp_replay.cb_eval_user_data = &probe;

    llama_context_params cp_ref = cp_replay;
    cp_ref.n_rs_seq          = 0;
    cp_ref.cb_eval           = nullptr;
    cp_ref.cb_eval_user_data = nullptr;

    llama_context * ctx_replay = llama_init_from_model(model, cp_replay);
    llama_context * ctx_ref    = llama_init_from_model(model, cp_ref);
    GGML_ASSERT(ctx_replay != nullptr && ctx_ref != nullptr);

    // Prefill 4 tokens on both seq 0 and seq 1.
    const std::vector<llama_token> p0_init = { 1, 5, 9, 13 };
    const std::vector<llama_token> p1_init = { 2, 6, 10, 14 };
    decode_two_seqs_equal(ctx_replay, p0_init, 0, p1_init, 0);
    decode_two_seqs_equal(ctx_ref,    p0_init, 0, p1_init, 0);

    // Verify constant-plane (1 full snapshot plane) allocation and strict-F32 replay buffers when expect_replay_mode is true.
    const int64_t exp_rows_1p = (int64_t) cp_replay.n_seq_max;
    const int64_t exp_rows_mp = (int64_t) ((1 + cp_replay.n_rs_seq) * cp_replay.n_seq_max);
    if (expect_replay_mode) {
        if (probe.s_l0_rows != exp_rows_1p || probe.s_prev_rows != exp_rows_1p ||
                probe.s_prev_type != GGML_TYPE_F32 ||
                probe.rkv_type != GGML_TYPE_F32 ||
                probe.rx_type != GGML_TYPE_F32) {
            std::fprintf(stderr, "FAIL [%s 1-plane-layout]: s_l0_rows=%lld s_prev_rows=%lld s_prev_type=%d rkv_type=%d rx_type=%d\n",
                    label, (long long) probe.s_l0_rows, (long long) probe.s_prev_rows,
                    (int) probe.s_prev_type, (int) probe.rkv_type, (int) probe.rx_type);
            std::exit(1);
        }
        std::printf("PASS [%s 1-plane-layout]: cache_s_l0 rows=%lld (1 plane vs %lld), strict F32 replay caches active\n",
                label, (long long) exp_rows_1p, (long long) (1 + cp_replay.n_rs_seq));
    } else {
        // Multi-plane fallback: (1 + n_rs_seq) * n_seq_max rows.
        GGML_ASSERT(probe.s_l0_rows == exp_rows_mp && probe.s_prev_rows == -1);
    }

    llama_memory_t mem_replay = llama_get_memory(ctx_replay);
    const float tol = (ngl == 0) ? 1e-4f : 2e-3f;

    // Case 1: Multi-sequence speculative verify (5 tokens each): seq 0 accepts 3 (rollback 2), seq 1 accepts 1 (rollback 4).
    const std::vector<llama_token> spec0 = { 17, 21, 25, 29, 33 };
    const std::vector<llama_token> spec1 = { 18, 22, 26, 30, 34 };
    decode_two_seqs_equal(ctx_replay, spec0, 4, spec1, 4);
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 0, 7, -1)); // keep pos 4..6 (k=3)
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 1, 5, -1)); // keep pos 4    (k=1)

    decode_one_seq(ctx_ref, 0, { 17, 21, 25 }, 4);
    decode_one_seq(ctx_ref, 1, { 18 },         4);

    const auto l0_r = decode_one_seq(ctx_replay, 0, { 41 }, 7);
    const auto l0_f = decode_one_seq(ctx_ref,    0, { 41 }, 7);
    assert_logits_match((std::string(label) + " multiseq-rollback-seq0").c_str(), l0_r, l0_f, tol);

    const auto l1_r = decode_one_seq(ctx_replay, 1, { 42 }, 5);
    const auto l1_f = decode_one_seq(ctx_ref,    1, { 42 }, 5);
    assert_logits_match((std::string(label) + " multiseq-rollback-seq1").c_str(), l1_r, l1_f, tol);

    // Case 2: Cumulative double seq_rm on seq 0 before next decode (5 tokens, back 1 then back 2 -> total back 3, k=2).
    decode_one_seq(ctx_replay, 0, { 3, 7, 11, 15, 19 }, 8);
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 0, 12, -1)); // back 1 (pos 11)
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 0, 10, -1)); // back 2 more (pos 9, k=2)
    decode_one_seq(ctx_ref, 0, { 3, 7 }, 8);

    const auto c2_r = decode_one_seq(ctx_replay, 0, { 45 }, 10);
    const auto c2_f = decode_one_seq(ctx_ref,    0, { 45 }, 10);
    assert_logits_match((std::string(label) + " cumulative-double-seq-rm").c_str(), c2_r, c2_f, tol);

    // Case 3 (F2): Remaining rollback depth survives BOTH a sibling decode and a sibling state query.
    // Seq 0 decodes 4 tokens (pos 11..14), trims back 1 (pos 13), then sibling seq 1 decodes and
    // is queried via llama_state_seq_get_size; a second trim on seq 0 (to pos 12) must still succeed
    // and continue identically to the accepted prefix.
    decode_one_seq(ctx_replay, 0, { 4, 8, 12, 16 }, 11);
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 0, 14, -1)); // keep pos 11..13 (k=3)
    const auto c3_s1_r = decode_one_seq(ctx_replay, 1, { 46 }, 6);
    const auto c3_s1_f = decode_one_seq(ctx_ref,    1, { 46 }, 6);
    assert_logits_match((std::string(label) + " cross-seq-flush-seq1").c_str(), c3_s1_r, c3_s1_f, tol);
    GGML_ASSERT(llama_state_seq_get_size(ctx_replay, 1) > 0);
    GGML_ASSERT(llama_state_seq_get_size(ctx_replay, 0) > 0);
    // Second trim after sibling decode + state queries must still succeed and match prefix {4, 8}.
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 0, 13, -1)); // keep pos 11..12 (k=2)
    decode_one_seq(ctx_ref, 0, { 4, 8 }, 11);
    const auto c3_s0_r = decode_one_seq(ctx_replay, 0, { 47 }, 13);
    const auto c3_s0_f = decode_one_seq(ctx_ref,    0, { 47 }, 13);
    assert_logits_match((std::string(label) + " cross-seq-second-trim-seq0").c_str(), c3_s0_r, c3_s0_f, tol);

    // Case 4a: seq_cp after pending rollback (must flush replay before sharing cell).
    decode_one_seq(ctx_replay, 0, { 5, 10, 15, 20 }, 14);
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 0, 16, -1)); // keep pos 14..15 (k=2)
    decode_one_seq(ctx_ref, 0, { 5, 10 }, 14);

    llama_memory_seq_cp(mem_replay, 0, 1, -1, -1);
    llama_memory_seq_cp(llama_get_memory(ctx_ref), 0, 1, -1, -1);
    const auto c4_r = decode_one_seq(ctx_replay, 1, { 48 }, 16);
    const auto c4_f = decode_one_seq(ctx_ref,    1, { 48 }, 16);
    assert_logits_match((std::string(label) + " seq-cp-after-rollback").c_str(), c4_r, c4_f, tol);

    // Case 4b (F1): seq_cp BEFORE rollback -> seq_keep(dst) -> seq_rm(dst) -> continue from dst.
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 1, -1, -1));
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_ref), 1, -1, -1));
    decode_one_seq(ctx_replay, 0, { 7, 14, 21, 28 }, 16);
    llama_memory_seq_cp(mem_replay, 0, 1, -1, -1);
    llama_memory_seq_keep(mem_replay, 1);
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 1, 19, -1)); // keep pos 16..18 (k=3) on copied seq 1
    decode_one_seq(ctx_ref, 0, { 7, 14, 21 }, 16);
    llama_memory_seq_cp(llama_get_memory(ctx_ref), 0, 1, -1, -1);
    llama_memory_seq_keep(llama_get_memory(ctx_ref), 1);
    const auto c4b_r = decode_one_seq(ctx_replay, 1, { 50 }, 19);
    const auto c4b_f = decode_one_seq(ctx_ref,    1, { 50 }, 19);
    assert_logits_match((std::string(label) + " seq-cp-keep-then-rollback").c_str(), c4b_r, c4b_f, tol);

    // Case 5: state_seq_get_data / state_seq_set_data after pending rollback.
    llama_memory_seq_cp(mem_replay, 1, 0, -1, -1);
    llama_memory_seq_keep(mem_replay, 0);
    llama_memory_seq_cp(llama_get_memory(ctx_ref), 1, 0, -1, -1);
    llama_memory_seq_keep(llama_get_memory(ctx_ref), 0);
    decode_one_seq(ctx_replay, 0, { 6, 12, 18, 24 }, 20);
    GGML_ASSERT(llama_memory_seq_rm(mem_replay, 0, 21, -1)); // keep pos 20 (k=1)
    decode_one_seq(ctx_ref, 0, { 6 }, 20);

    const size_t state_sz = llama_state_seq_get_size(ctx_replay, 0);
    GGML_ASSERT(state_sz > 0);
    std::vector<uint8_t> state_buf(state_sz);
    const size_t written = llama_state_seq_get_data(ctx_replay, state_buf.data(), state_buf.size(), 0);
    GGML_ASSERT(written > 0 && written <= state_buf.size());

    llama_memory_clear(mem_replay, true);
    const size_t read_n = llama_state_seq_set_data(ctx_replay, state_buf.data(), written, 0);
    GGML_ASSERT(read_n == written);

    const auto c5_r = decode_one_seq(ctx_replay, 0, { 49 }, 21);
    const auto c5_f = decode_one_seq(ctx_ref,    0, { 49 }, 21);
    assert_logits_match((std::string(label) + " state-save-restore-after-rollback").c_str(), c5_r, c5_f, tol);

    // Case 6: state_seq_keep_at inside a multi-token ubatch in replay mode (must not write OOB planes).
    if (expect_replay_mode) {
        GGML_ASSERT(llama_state_seq_keep_at(ctx_replay, 0, 24)); // keep state after pos 23 (24th token)
        const auto c6_r = decode_one_seq(ctx_replay, 0, { 2, 4, 6, 8 }, 22);
        const auto c6_f = decode_one_seq(ctx_ref,    0, { 2, 4, 6, 8 }, 22);
        assert_logits_match((std::string(label) + " keep-at-in-replay-mode").c_str(), c6_r, c6_f, tol);
        GGML_ASSERT(llama_state_seq_can_save_at(ctx_replay, 0, 24));
        const size_t partial_sz = llama_state_seq_get_size_ext(ctx_replay, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        GGML_ASSERT(partial_sz > 0);
    }

    // Case 7: Displaced idle cell in find_slot gather (rows 0 and 2 active, idle row 1 moved to row 2)
    // must clear displaced row's replay history so it cannot replay from another row's snapshot,
    // while continuing forward matches reference.
    {
        llama_memory_clear(mem_replay, true);
        llama_memory_clear(llama_get_memory(ctx_ref), true);
        decode_one_seq(ctx_replay, 0, { 1, 2, 3, 4 }, 0);
        decode_one_seq(ctx_replay, 1, { 5, 6, 7, 8 }, 0);
        decode_one_seq(ctx_replay, 2, { 9, 10, 11, 12 }, 0);
        decode_one_seq(ctx_ref, 0, { 1, 2, 3, 4 }, 0);
        decode_one_seq(ctx_ref, 1, { 5, 6, 7, 8 }, 0);
        decode_one_seq(ctx_ref, 2, { 9, 10, 11, 12 }, 0);

        // Decode seq 0 and seq 2 together -> gathers {0, 2} into rows {0, 1}, displacing idle seq 1 to row 2.
        llama_batch b02 = llama_batch_init(2, 0, 1);
        b02.n_tokens = 2;
        b02.token[0] = 20; b02.pos[0] = 4; b02.n_seq_id[0] = 1; b02.seq_id[0][0] = 0; b02.logits[0] = 1;
        b02.token[1] = 21; b02.pos[1] = 4; b02.n_seq_id[1] = 1; b02.seq_id[1][0] = 2; b02.logits[1] = 1;
        GGML_ASSERT(llama_decode(ctx_replay, b02) == 0);
        GGML_ASSERT(llama_decode(ctx_ref,    b02) == 0);
        llama_batch_free(b02);

        if (expect_replay_mode) {
            GGML_ASSERT(!llama_memory_seq_rm(mem_replay, 1, 3, -1));
        }
        const auto c7_r = decode_one_seq(ctx_replay, 1, { 33 }, 4);
        const auto c7_f = decode_one_seq(ctx_ref,    1, { 33 }, 4);
        assert_logits_match((std::string(label) + " displaced-idle-cell-swap").c_str(), c7_r, c7_f, tol);
    }

    llama_free(ctx_ref);
    llama_free(ctx_replay);
    llama_model_free(model);
}

} // namespace

int main() {
    llama_backend_init();

    const auto tmp = std::filesystem::temp_directory_path() / "inferssd-test-recurrent-rollback-replay";
    std::filesystem::create_directories(tmp);
    const auto model_path = tmp / "qwen4exp-replay.gguf";
    GGML_ASSERT(write_qwen4exp_replay_gguf(model_path));
    test_replay_prepare_on_bind(model_path);

    // Always verify CPU path remains on multi-plane fallback and passes all rollback cases.
    run_rollback_suite(model_path, /*ngl=*/0, /*pinned_dev=*/nullptr, /*expect_replay_mode=*/false, "cpu-fallback");

    if (ggml_backend_dev_t replay_dev = find_replay_gpu_dev()) {
        run_rollback_suite(model_path, /*ngl=*/99, replay_dev, /*expect_replay_mode=*/true, "gpu-replay");
    } else {
        std::printf("[gpu-replay] SKIP (no backend exposing %s)\n", GGML_GDN_REPLAY_PROC);
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    llama_backend_free();
    return 0;
}
