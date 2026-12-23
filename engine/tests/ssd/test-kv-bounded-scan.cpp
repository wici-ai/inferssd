// Verify bounded KV-cache sequence scans and position-range early exits in llama_kv_cache:
// - seq_rm (specific seq and seq_id == -1), seq_cp (unified and cross-stream), seq_keep,
//   seq_add, and seq_div across non-zero used_min, disjoint ranges below smin / above smax,
//   empty sequences, inverted ranges (p0 >= p1), partial overlaps, and sparse large caches.
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

static void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

static void push_tokens(
        llama_kv_cache & kv, const llama_vocab & vocab, const llama_cparams & cp,
        llama_seq_id seq_id, llama_pos p0, int n_tok) {
    llama_batch batch = llama_batch_init(n_tok, 4, 1);
    batch.n_tokens = n_tok;
    for (int i = 0; i < n_tok; ++i) {
        batch.embd[4 * i] = 0.0f;
        batch.pos[i] = p0 + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i] = 0;
    }
    llama_batch_allocr balloc(1);
    require(balloc.init(batch, vocab, &kv, 4, cp.n_seq_max, false), "balloc.init failed");
    auto mctx = kv.init_batch(balloc, cp.n_ubatch, !cp.kv_unified);
    require(mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "init_batch failed");
    do {
        require(mctx->apply(), "apply failed");
    } while (mctx->next());
    llama_batch_free(batch);
}

static void init_tiny_model(llama_model & model, uint32_t kv_size) {
    auto & hp = model.hparams;
    hp.n_layer = 1;
    hp.n_embd = 4;
    hp.n_ctx_train = kv_size;
    hp.n_head_arr.fill(1);
    hp.n_head_kv_arr.fill(1);
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 4;
    hp.n_embd_head_k_swa  = hp.n_embd_head_v_swa  = 4;
    hp.swa_type = LLAMA_SWA_TYPE_NONE;
    hp.n_swa = 0;
}

static void test_unified_bounded_ops() {
    constexpr uint32_t kv_size = 4096;
    llama_model model{llama_model_default_params()};
    llama_vocab vocab;
    init_tiny_model(model, kv_size);

    llama_cparams cp{};
    cp.n_ctx = kv_size;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_seq_max = 8;
    cp.kv_unified = true;
    cp.flash_attn = true;
    cp.causal_attn = true;

    auto kv = std::make_unique<llama_kv_cache>(
        model, GGML_TYPE_F16, GGML_TYPE_F16, false, false,
        true, kv_size, cp.n_seq_max, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", 0);

    // Populate seq 0 at pos [10..41] and seq 1 at pos [50..65].
    push_tokens(*kv, vocab, cp, 0, 10, 32);
    push_tokens(*kv, vocab, cp, 1, 50, 16);

    // Trim prefix of seq 0 so used_min() > 0.
    require(kv->seq_rm(0, 10, 20), "seq_rm prefix");
    require(kv->seq_pos_min(0) == 20 && kv->seq_pos_max(0) == 41, "seq 0 after prefix rm");

    // Early-exit cases: empty seq, disjoint ranges below smin / above smax, inverted [p0, p1).
    require(kv->seq_rm(5, 0, -1), "seq_rm empty seq");
    require(kv->seq_rm(0, 0, 20), "seq_rm below smin");
    require(kv->seq_rm(0, 42, 100), "seq_rm above smax");
    require(kv->seq_rm(0, 35, 25), "seq_rm inverted range");
    require(kv->seq_pos_min(0) == 20 && kv->seq_pos_max(0) == 41, "seq 0 unchanged after no-op rms");

    // seq_cp: empty src, disjoint range, inverted range, then partial overlap.
    kv->seq_cp(5, 2, 0, -1);
    require(kv->seq_pos_min(2) == -1, "seq_cp empty src");
    kv->seq_cp(0, 2, 0, 20);
    kv->seq_cp(0, 2, 42, 100);
    kv->seq_cp(0, 2, 35, 25);
    require(kv->seq_pos_min(2) == -1, "seq_cp disjoint/inverted");
    kv->seq_cp(0, 2, 20, 30);
    require(kv->seq_pos_min(2) == 20 && kv->seq_pos_max(2) == 29, "seq_cp partial overlap");

    // seq_add / seq_div: disjoint & inverted early exits, then active range.
    kv->seq_add(2, 0, 20, 7);
    kv->seq_add(2, 30, 50, 7);
    kv->seq_add(2, 28, 22, 7);
    require(kv->seq_pos_min(2) == 20 && kv->seq_pos_max(2) == 29, "seq_add no-ops");
    kv->seq_add(2, 20, 30, 10);
    require(kv->seq_pos_min(2) == 30 && kv->seq_pos_max(2) == 39, "seq_add active");

    kv->seq_div(2, 0, 30, 2);
    kv->seq_div(2, 40, 60, 2);
    kv->seq_div(2, 38, 32, 2);
    require(kv->seq_pos_min(2) == 30 && kv->seq_pos_max(2) == 39, "seq_div no-ops");
    kv->seq_div(2, 30, 40, 2);
    require(kv->seq_pos_min(2) == 15 && kv->seq_pos_max(2) == 19, "seq_div active");

    // seq_keep: keeps seq 1 only, removes seq 0 and seq 2.
    kv->seq_keep(1);
    require(kv->seq_pos_min(0) == -1 && kv->seq_pos_min(2) == -1, "seq_keep cleared others");
    require(kv->seq_pos_min(1) == 50 && kv->seq_pos_max(1) == 65, "seq_keep preserved seq 1");

    // seq_rm with seq_id == -1 over partial then full range.
    require(kv->seq_rm(-1, 50, 55), "seq_rm(-1) prefix");
    require(kv->seq_pos_min(1) == 55 && kv->seq_pos_max(1) == 65, "seq 1 after seq_rm(-1) prefix");
    require(kv->seq_rm(-1, -1, -1), "seq_rm(-1) all");
    require(kv->seq_pos_min(1) == -1, "seq 1 cleared");
}

static void test_cross_stream_seq_cp() {
    constexpr uint32_t kv_size = 1024;
    llama_model model{llama_model_default_params()};
    llama_vocab vocab;
    init_tiny_model(model, kv_size);

    llama_cparams cp{};
    cp.n_ctx = kv_size;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_seq_max = 4;
    cp.kv_unified = false;
    cp.flash_attn = true;
    cp.causal_attn = true;

    auto kv = std::make_unique<llama_kv_cache>(
        model, GGML_TYPE_F16, GGML_TYPE_F16, false, false,
        false, kv_size, cp.n_seq_max, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", 0);

    push_tokens(*kv, vocab, cp, 0, 0, 32);
    require(kv->seq_rm(0, 0, 16), "cross-stream prefix rm");
    kv->seq_cp(0, 1, -1, -1);
    require(kv->seq_pos_min(1) == 16 && kv->seq_pos_max(1) == 31, "cross-stream seq_cp with used_min > 0");

    // Empty source stream copy produces empty dst stream.
    kv->seq_cp(2, 3, -1, -1);
    require(kv->seq_pos_min(3) == -1, "cross-stream seq_cp empty src");
}

int main() {
    test_unified_bounded_ops();
    test_cross_stream_seq_cp();
    std::printf("test-kv-bounded-scan: OK\n");
    return 0;
}
