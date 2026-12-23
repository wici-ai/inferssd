// Regression tests for batched pure-greedy backend sampling across multi-row
// speculative verification, mixed greedy/non-greedy batches, and graph reuse.

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "sampling.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

constexpr int32_t kVocab = 64;
constexpr int32_t kEmbd  = 32;
constexpr int32_t kHead  = 1;
constexpr int32_t kFf    = 64;

struct temp_file_guard {
    std::filesystem::path path;
    ~temp_file_guard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

struct gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
        gctx = ggml_init(gp);
    }

    ~gguf_builder() {
        if (ctx)  { gguf_free(ctx); }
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
        for (int64_t d : dims) {
            ne[n_dims++] = d;
        }
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, n_dims, ne);
        ggml_set_name(t, name.c_str());

        const size_t n = (size_t) ggml_nelements(t);
        storage.emplace_back(n * sizeof(float));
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

void write_tiny_llama_gguf(const std::filesystem::path & path) {
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "llama");
    gguf_set_val_str(b.ctx, "general.name", "tiny-spec-batch-greedy");
    gguf_set_val_u32(b.ctx, "llama.context_length", 128);
    gguf_set_val_u32(b.ctx, "llama.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "llama.block_count", 1);
    gguf_set_val_u32(b.ctx, "llama.feed_forward_length", kFf);
    gguf_set_val_u32(b.ctx, "llama.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "llama.attention.head_count_kv", kHead);
    gguf_set_val_f32(b.ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(b.ctx, "llama.vocab_size", kVocab);

    gguf_set_val_str(b.ctx, "tokenizer.ggml.model", "llama");
    std::vector<float> tok_scores(kVocab, 0.0f);
    gguf_set_arr_data(b.ctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), kVocab);
    std::vector<std::string> tok_strs;
    std::vector<const char *> tok_ptrs;
    std::vector<int32_t> tok_types(kVocab, 1);
    tok_strs.reserve(kVocab);
    tok_ptrs.reserve(kVocab);
    for (int32_t i = 0; i < kVocab; ++i) {
        tok_strs.push_back("t" + std::to_string(i));
        tok_ptrs.push_back(tok_strs.back().c_str());
    }
    gguf_set_arr_str(b.ctx, "tokenizer.ggml.tokens", tok_ptrs.data(), kVocab);
    gguf_set_arr_data(b.ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), kVocab);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.eos_token_id", kVocab - 1);

    b.add_f32("token_embd.weight", { kEmbd, kVocab }, 0.35f);
    b.add_f32("output_norm.weight", { kEmbd }, 0.05f, 1.0f);
    b.add_f32("output.weight", { kEmbd, kVocab }, 0.35f);

    b.add_f32("blk.0.attn_norm.weight", { kEmbd }, 0.05f, 1.0f);
    b.add_f32("blk.0.attn_q.weight", { kEmbd, kEmbd }, 0.2f);
    b.add_f32("blk.0.attn_k.weight", { kEmbd, kEmbd }, 0.2f);
    b.add_f32("blk.0.attn_v.weight", { kEmbd, kEmbd }, 0.2f);
    b.add_f32("blk.0.attn_output.weight", { kEmbd, kEmbd }, 0.2f);
    b.add_f32("blk.0.ffn_norm.weight", { kEmbd }, 0.05f, 1.0f);
    b.add_f32("blk.0.ffn_gate.weight", { kEmbd, kFf }, 0.2f);
    b.add_f32("blk.0.ffn_up.weight", { kEmbd, kFf }, 0.2f);
    b.add_f32("blk.0.ffn_down.weight", { kFf, kEmbd }, 0.2f);

    GGML_ASSERT(b.write(path));
}

llama_sampler * make_greedy_chain() {
    auto params = llama_sampler_chain_default_params();
    params.no_perf = true;
    llama_sampler * chain = llama_sampler_chain_init(params);
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    return chain;
}

void run_suite_for_device(const std::filesystem::path & model_path, int32_t n_gpu_layers, const char * label) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.string().c_str(), mparams);
    GGML_ASSERT(model != nullptr);

    auto make_ctx = [&](bool unified = false) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx     = 128;
        cparams.n_batch   = 32;
        cparams.n_ubatch  = 32;
        cparams.n_seq_max = 4;
        cparams.kv_unified = unified;
        cparams.n_threads = 2;
        cparams.n_threads_batch = 2;
        llama_context * ctx = llama_init_from_model(model, cparams);
        GGML_ASSERT(ctx != nullptr);
        return ctx;
    };

    // Probe whether this device supports backend +greedy (e.g. paravirtual Metal VMs lack ARGMAX).
    {
        llama_context * ctx_probe = make_ctx();
        llama_sampler * greedy_probe = make_greedy_chain();
        GGML_ASSERT(llama_set_sampler(ctx_probe, 0, greedy_probe));
        const llama_sampler * elem = llama_sampler_chain_get(greedy_probe, 0);
        const std::string elem_name = (elem && llama_sampler_name(elem)) ? llama_sampler_name(elem) : "null";
        const bool supported = elem_name == "+greedy";
        llama_set_sampler(ctx_probe, 0, nullptr);
        llama_sampler_free(greedy_probe);
        llama_free(ctx_probe);
        if (!supported) {
            std::printf("[%s] SKIP (output device does not support backend +greedy ARGMAX; got '%s')\n",
                label, elem_name.c_str());
            llama_model_free(model);
            return;
        }
    }

    // 1. Multi-row speculative verification on a single sequence (8 output rows on seq_id=0).
    {
        llama_context * ctx_ref = make_ctx();
        llama_context * ctx_gpu = make_ctx();
        llama_sampler * greedy = make_greedy_chain();
        GGML_ASSERT(llama_set_sampler(ctx_gpu, 0, greedy));

        llama_batch batch = llama_batch_init(8, 0, 1);
        for (int32_t i = 0; i < 8; ++i) {
            common_batch_add(batch, (i * 7 + 3) % (kVocab - 2) + 1, i, { 0 }, true);
        }

        GGML_ASSERT(llama_decode(ctx_ref, batch) == 0);
        GGML_ASSERT(llama_decode(ctx_gpu, batch) == 0);

        for (int32_t i = 0; i < 8; ++i) {
            const float * ref_logits = llama_get_logits_ith(ctx_ref, i);
            GGML_ASSERT(ref_logits != nullptr);
            const llama_token ref_tok = common_sampler_argmax(ref_logits, kVocab);
            const llama_token got_tok = llama_get_sampled_token_ith(ctx_gpu, i);
            if (got_tok != ref_tok) {
                std::fprintf(stderr, "[%s] multi-row mismatch at row %d: got=%d ref=%d\n", label, i, got_tok, ref_tok);
                std::abort();
            }
        }

        llama_batch_free(batch);
        llama_set_sampler(ctx_gpu, 0, nullptr);
        llama_sampler_free(greedy);
        llama_free(ctx_gpu);
        llama_free(ctx_ref);
    }

    // 2. Mixed batch: seq 0 has 4 output rows with backend greedy, seq 1 has 2 output rows without backend sampler.
    {
        llama_context * ctx_ref = make_ctx();
        llama_context * ctx_mix = make_ctx();
        llama_sampler * greedy = make_greedy_chain();
        GGML_ASSERT(llama_set_sampler(ctx_mix, 0, greedy));

        llama_batch batch = llama_batch_init(6, 0, 1);
        for (int32_t i = 0; i < 4; ++i) {
            common_batch_add(batch, (i * 5 + 1) % (kVocab - 2) + 1, i, { 0 }, true);
        }
        for (int32_t i = 0; i < 2; ++i) {
            common_batch_add(batch, (i * 11 + 9) % (kVocab - 2) + 1, i, { 1 }, true);
        }

        GGML_ASSERT(llama_decode(ctx_ref, batch) == 0);
        GGML_ASSERT(llama_decode(ctx_mix, batch) == 0);

        for (int32_t i = 0; i < 4; ++i) {
            const llama_token ref_tok = common_sampler_argmax(llama_get_logits_ith(ctx_ref, i), kVocab);
            const llama_token got_tok = llama_get_sampled_token_ith(ctx_mix, i);
            GGML_ASSERT(got_tok == ref_tok);
        }
        for (int32_t i = 4; i < 6; ++i) {
            // Non-backend-sampled sequence must return LLAMA_TOKEN_NULL and valid raw logits.
            GGML_ASSERT(llama_get_sampled_token_ith(ctx_mix, i) == LLAMA_TOKEN_NULL);
            const float * mix_logits = llama_get_logits_ith(ctx_mix, i);
            const float * ref_logits = llama_get_logits_ith(ctx_ref, i);
            GGML_ASSERT(mix_logits != nullptr && ref_logits != nullptr);
            GGML_ASSERT(common_sampler_argmax(mix_logits, kVocab) == common_sampler_argmax(ref_logits, kVocab));
        }

        llama_batch_free(batch);
        llama_set_sampler(ctx_mix, 0, nullptr);
        llama_sampler_free(greedy);
        llama_free(ctx_mix);
        llama_free(ctx_ref);
    }

    // 3. Graph reuse transition across identical-shape batches: seq 0 (greedy) -> seq 1 (non-greedy) -> seq 0 (greedy).
    {
        llama_context * ctx_ref = make_ctx();
        llama_context * ctx     = make_ctx();
        llama_sampler * greedy  = make_greedy_chain();
        GGML_ASSERT(llama_set_sampler(ctx, 0, greedy));

        llama_batch b0 = llama_batch_init(4, 0, 1);
        llama_batch b1 = llama_batch_init(4, 0, 1);
        llama_batch b2 = llama_batch_init(4, 0, 1);
        for (int32_t i = 0; i < 4; ++i) {
            common_batch_add(b0, (i * 3 + 2) % (kVocab - 2) + 1, i, { 0 }, true);
            common_batch_add(b1, (i * 9 + 4) % (kVocab - 2) + 1, i, { 1 }, true);
            common_batch_add(b2, (i * 7 + 5) % (kVocab - 2) + 1, 4 + i, { 0 }, true);
        }

        GGML_ASSERT(llama_decode(ctx_ref, b0) == 0);
        GGML_ASSERT(llama_decode(ctx, b0) == 0);
        for (int32_t i = 0; i < 4; ++i) {
            GGML_ASSERT(llama_get_sampled_token_ith(ctx, i) == common_sampler_argmax(llama_get_logits_ith(ctx_ref, i), kVocab));
        }

        // Same shape (4 tokens, 4 outputs) and same samplers map ({0: +greedy}), now decoding seq 1.
        GGML_ASSERT(llama_decode(ctx_ref, b1) == 0);
        GGML_ASSERT(llama_decode(ctx, b1) == 0);
        for (int32_t i = 0; i < 4; ++i) {
            GGML_ASSERT(llama_get_sampled_token_ith(ctx, i) == LLAMA_TOKEN_NULL);
            GGML_ASSERT(common_sampler_argmax(llama_get_logits_ith(ctx, i), kVocab) ==
                        common_sampler_argmax(llama_get_logits_ith(ctx_ref, i), kVocab));
        }

        // Back to seq 0: compatible repeat must reuse the cached graph and return exact tokens.
        const int32_t reused_before = llama_perf_context(ctx).n_reused;
        GGML_ASSERT(llama_decode(ctx_ref, b2) == 0);
        GGML_ASSERT(llama_decode(ctx, b2) == 0);
        GGML_ASSERT(llama_perf_context(ctx).n_reused > reused_before);
        for (int32_t i = 0; i < 4; ++i) {
            GGML_ASSERT(llama_get_sampled_token_ith(ctx, i) == common_sampler_argmax(llama_get_logits_ith(ctx_ref, i), kVocab));
        }

        llama_batch_free(b0);
        llama_batch_free(b1);
        llama_batch_free(b2);
        llama_set_sampler(ctx, 0, nullptr);
        llama_sampler_free(greedy);
        llama_free(ctx);
        llama_free(ctx_ref);
    }

    // 4. Multi-slot multi-row greedy (seq 0 + seq 1), and non-greedy backend sampler still rejects >1 outputs/seq.
    {
        llama_context * ctx_ref = make_ctx();
        llama_context * ctx     = make_ctx();
        llama_sampler * greedy0 = make_greedy_chain();
        llama_sampler * greedy1 = make_greedy_chain();
        GGML_ASSERT(llama_set_sampler(ctx, 0, greedy0));
        GGML_ASSERT(llama_set_sampler(ctx, 1, greedy1));

        llama_batch batch = llama_batch_init(8, 0, 1);
        for (int32_t i = 0; i < 4; ++i) {
            common_batch_add(batch, (i * 5 + 6) % (kVocab - 2) + 1, i, { 0 }, true);
        }
        for (int32_t i = 0; i < 4; ++i) {
            common_batch_add(batch, (i * 7 + 2) % (kVocab - 2) + 1, i, { 1 }, true);
        }
        GGML_ASSERT(llama_decode(ctx_ref, batch) == 0);
        GGML_ASSERT(llama_decode(ctx, batch) == 0);
        for (int32_t i = 0; i < 8; ++i) {
            GGML_ASSERT(llama_get_sampled_token_ith(ctx, i) == common_sampler_argmax(llama_get_logits_ith(ctx_ref, i), kVocab));
        }

        auto sparams = llama_sampler_chain_default_params();
        sparams.no_perf = true;
        llama_sampler * dist_chain = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(dist_chain, llama_sampler_init_top_k(8));
        llama_sampler_chain_add(dist_chain, llama_sampler_init_dist(42));
        GGML_ASSERT(llama_set_sampler(ctx, 0, dist_chain));

        llama_batch batch2 = llama_batch_init(2, 0, 1);
        common_batch_add(batch2, 3, 4, { 0 }, true);
        common_batch_add(batch2, 4, 5, { 0 }, true);
        GGML_ASSERT(llama_decode(ctx, batch2) == -1);

        llama_batch_free(batch2);
        llama_batch_free(batch);
        llama_set_sampler(ctx, 0, nullptr);
        llama_set_sampler(ctx, 1, nullptr);
        llama_sampler_free(dist_chain);
        llama_sampler_free(greedy1);
        llama_sampler_free(greedy0);
        llama_free(ctx);
        llama_free(ctx_ref);
    }

    // 6. Concurrent pure +greedy multi-row slot alongside a non-greedy backend chain (temp + dist)
    // in BOTH attachment orders: greedy-only verification batch, combined multi-slot batch,
    // and strict 1-row rejection for the non-greedy sequence.
    for (int order = 0; order < 2; ++order) {
        llama_context * ctx_ref = make_ctx();
        llama_context * ctx_mix = make_ctx();
        llama_sampler * greedy = make_greedy_chain();

        auto make_temp_dist_chain = []() {
            auto cparams = llama_sampler_chain_default_params();
            llama_sampler * chain = llama_sampler_chain_init(cparams);
            llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(42));
            return chain;
        };
        llama_sampler * non_greedy     = make_temp_dist_chain();
        llama_sampler * non_greedy_ref = make_temp_dist_chain();

        if (order == 0) {
            GGML_ASSERT(llama_set_sampler(ctx_mix, 0, greedy));
            GGML_ASSERT(llama_set_sampler(ctx_mix, 1, non_greedy));
        } else {
            GGML_ASSERT(llama_set_sampler(ctx_mix, 1, non_greedy));
            GGML_ASSERT(llama_set_sampler(ctx_mix, 0, greedy));
        }

        // 6a. Greedy seq 0 verifies 4 speculative rows while non-greedy seq 1 has no rows in this batch.
        {
            llama_batch batch = llama_batch_init(4, 0, 1);
            for (int32_t i = 0; i < 4; ++i) {
                common_batch_add(batch, (i * 5 + 3) % (kVocab - 2) + 1, i, { 0 }, true);
            }
            GGML_ASSERT(llama_decode(ctx_ref, batch) == 0);
            GGML_ASSERT(llama_decode(ctx_mix, batch) == 0);
            for (int32_t i = 0; i < 4; ++i) {
                const llama_token ref_tok = common_sampler_argmax(llama_get_logits_ith(ctx_ref, i), kVocab);
                const llama_token got_tok = llama_get_sampled_token_ith(ctx_mix, i);
                GGML_ASSERT(got_tok == ref_tok);
            }
            llama_batch_free(batch);
        }

        // 6b. Combined batch: seq 0 has 3 greedy verification rows + seq 1 has 1 non-greedy row.
        {
            llama_batch batch = llama_batch_init(4, 0, 1);
            for (int32_t i = 0; i < 3; ++i) {
                common_batch_add(batch, (i * 7 + 2) % (kVocab - 2) + 1, 4 + i, { 0 }, true);
            }
            common_batch_add(batch, 11, 0, { 1 }, true);
            GGML_ASSERT(llama_decode(ctx_ref, batch) == 0);
            GGML_ASSERT(llama_decode(ctx_mix, batch) == 0);

            for (int32_t i = 0; i < 3; ++i) {
                const llama_token ref_tok = common_sampler_argmax(llama_get_logits_ith(ctx_ref, i), kVocab);
                const llama_token got_tok = llama_get_sampled_token_ith(ctx_mix, i);
                GGML_ASSERT(got_tok == ref_tok);
            }
            // Verify seq 1's non-greedy sampling matches reference sampler applied to reference logits
            // (whether offloaded on backend or left for CPU sampling).
            const llama_token got_s1 = llama_get_sampled_token_ith(ctx_mix, 3);
            const llama_token ref_s1 = llama_sampler_sample(non_greedy_ref, ctx_ref, 3);
            if (got_s1 != LLAMA_TOKEN_NULL) {
                GGML_ASSERT(got_s1 >= 0 && got_s1 < kVocab);
                GGML_ASSERT(got_s1 == ref_s1);
            } else {
                const llama_token cpu_s1 = llama_sampler_sample(non_greedy, ctx_mix, 3);
                GGML_ASSERT(cpu_s1 == ref_s1);
            }
            llama_batch_free(batch);
        }

        // 6c. Non-greedy seq 1 still rejects > 1 output rows.
        {
            llama_batch bad = llama_batch_init(2, 0, 1);
            common_batch_add(bad, 4, 1, { 1 }, true);
            common_batch_add(bad, 5, 2, { 1 }, true);
            GGML_ASSERT(llama_decode(ctx_mix, bad) != 0);
            llama_batch_free(bad);
        }

        llama_set_sampler(ctx_mix, 0, nullptr);
        llama_set_sampler(ctx_mix, 1, nullptr);
        llama_sampler_free(greedy);
        llama_sampler_free(non_greedy);
        llama_sampler_free(non_greedy_ref);
        llama_free(ctx_mix);
        llama_free(ctx_ref);
    }

    // 7. A shared prefix row uses its first sequence's sampler even when the other
    // sequence has a different backend chain and neither needs raw logits.
    {
        llama_context * ctx_ref = make_ctx(true);
        llama_context * ctx_mix = make_ctx(true);
        llama_sampler * greedy = make_greedy_chain();
        llama_sampler * dist = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(dist, llama_sampler_init_dist(42));
        GGML_ASSERT(llama_set_sampler(ctx_mix, 0, greedy));
        GGML_ASSERT(llama_set_sampler(ctx_mix, 1, dist));

        llama_batch batch = llama_batch_init(1, 0, 2);
        common_batch_add(batch, 11, 0, { 0, 1 }, true);
        GGML_ASSERT(llama_decode(ctx_ref, batch) == 0);
        GGML_ASSERT(llama_decode(ctx_mix, batch) == 0);
        GGML_ASSERT(llama_get_sampled_token_ith(ctx_mix, 0) ==
                    common_sampler_argmax(llama_get_logits_ith(ctx_ref, 0), kVocab));

        llama_batch_free(batch);
        llama_set_sampler(ctx_mix, 0, nullptr);
        llama_set_sampler(ctx_mix, 1, nullptr);
        llama_sampler_free(greedy);
        llama_sampler_free(dist);
        llama_free(ctx_mix);
        llama_free(ctx_ref);
    }

    llama_model_free(model);
    std::printf("[%s] PASS (multi-row, mixed-batch, graph-reuse, multi-slot-greedy, non-greedy-reject, mixed-chains, shared-row)\n", label);
}

} // namespace

int main() {
    llama_backend_init();

    temp_file_guard guard;
    guard.path = std::filesystem::temp_directory_path() / "test-spec-batch-greedy-tiny.gguf";
    write_tiny_llama_gguf(guard.path);

    run_suite_for_device(guard.path, 0, "cpu");

    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            has_gpu = true;
            break;
        }
    }
    if (has_gpu) {
        run_suite_for_device(guard.path, 99, "gpu");
    }

    llama_backend_free();
    return 0;
}
