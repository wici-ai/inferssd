#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "speculative-suffix.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <map>
#include <cinttypes>

static bool common_speculative_graph_reuse_enabled() {
    static const bool enabled = []() {
        const char * val = std::getenv("LLAMA_GRAPH_REUSE_DISABLE");
        return val == nullptr || std::atoi(val) == 0;
    }();
    return enabled;
}

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::vector<enum common_speculative_type> common_speculative_types = {
    COMMON_SPECULATIVE_TYPE_NONE,
    COMMON_SPECULATIVE_TYPE_DRAFT,
    COMMON_SPECULATIVE_TYPE_EAGLE3,
    COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
    COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,
    COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,
    COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,
    COMMON_SPECULATIVE_TYPE_SUFFIX,
};

const std::map<std::string, enum common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft",         COMMON_SPECULATIVE_TYPE_DRAFT},
    {"eagle3",        COMMON_SPECULATIVE_TYPE_EAGLE3},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_EAGLE3},
    {"ngram_simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram_map_k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram_map_k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram_mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram_cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"suffix",        COMMON_SPECULATIVE_TYPE_SUFFIX},
    {"draft_mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dflash2", COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
};

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const enum llama_vocab_type vocab_type_tgt_enum = llama_vocab_type(vocab_tgt);
    const enum llama_vocab_type vocab_type_dft_enum = llama_vocab_type(vocab_dft);
    if (vocab_type_tgt_enum == LLAMA_VOCAB_TYPE_NONE && vocab_type_dft_enum == LLAMA_VOCAB_TYPE_NONE) {
        return llama_vocab_n_tokens(vocab_tgt) == llama_vocab_n_tokens(vocab_dft);
    }

    const bool vocab_type_tgt = vocab_type_tgt_enum;
    LOG_DBG("%s: vocab_type tgt: %d\n", __func__, vocab_type_tgt);

    const bool vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("%s: vocab_type dft: %d\n", __func__, vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_WRN("%s: draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", __func__, vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        LOG_WRN("%s: draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        LOG_WRN("%s: draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_DBG("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_DBG("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_DBG("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_DBG("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_state
struct common_speculative_state {
    const enum common_speculative_type type;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    bool last_draft_graph_rebuilt   = false;
    bool last_process_graph_rebuilt = false;

    common_speculative_state(enum common_speculative_type type) : type(type) {}

    virtual ~common_speculative_state() = default;

    virtual void begin(const llama_tokens & prompt) = 0;

    virtual void clear() {}

    virtual void clear_seq(llama_seq_id seq_id) {
        GGML_UNUSED(seq_id);
        clear();
    }

    virtual bool process(const llama_batch & batch, llama_seq_id target_seq_id) {
        GGML_UNUSED(batch);
        GGML_UNUSED(target_seq_id);
        return true;
    }

    virtual bool process_batch(const llama_batch & batch) {
        GGML_UNUSED(batch);
        return true;
    }

    virtual bool draft_batch(
            const common_params_speculative & params,
            const std::vector<common_speculative_batch_req> & reqs,
            std::vector<llama_tokens> & results) {
        GGML_UNUSED(params);
        GGML_UNUSED(reqs);
        GGML_UNUSED(results);
        return false;
    }

    virtual void synchronize() {}

    virtual size_t ingested_tokens() const {
        return 0;
    }

    // pos0: the target's position of id_last (common_speculative_draft)
    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) = 0;

    virtual void accept(uint16_t n_accepted) = 0;

    virtual bool wants_zero_accept() const {
        return false;
    }

    virtual const common_suffix_drafter * hybrid_suffix() const {
        return nullptr;
    }

    virtual int32_t n_max(const common_params_speculative & params) const = 0;
    virtual int32_t n_min(const common_params_speculative & params) const = 0;
};

struct common_speculative_checkpoint {
    llama_pos pos_min  = 0;
    llama_pos pos_max  = 0;

    int64_t   n_tokens = 0;

    std::vector<uint8_t> data;

    size_t size() const {
        return data.size();
    }

    size_t ckpt_size   = 0;
};

struct common_speculative_state_draft : public common_speculative_state {
    llama_context * ctx_tgt; // only used for retokenizing from ctx_dft
    llama_context * ctx_dft;

    bool use_ckpt = false;
    struct common_speculative_checkpoint ckpt;

    common_sampler * smpl;

    llama_batch  batch;
    llama_tokens prompt_dft;

    bool vocab_cmpt = true; // whether retokenization is needed
    std::unordered_map<std::string, std::string> vocab_map;

    common_speculative_state_draft(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            llama_context * ctx_dft,
            const std::vector<std::pair<std::string, std::string>> & replacements,
            bool use_ckpt)
        : common_speculative_state(type)
        , ctx_tgt(ctx_tgt)
        , ctx_dft(ctx_dft)
        , use_ckpt(use_ckpt)
    {
        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);
        smpl = nullptr;

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }
        {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        }

        vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_WRN("the target and draft vocabs are not compatible - tokens will be translated between the two\n");

            for (const auto & pair : replacements) {
                vocab_map[pair.first] = pair.second;
            }
        }
    }

    ~common_speculative_state_draft() override {
        llama_perf_context_print(ctx_dft);

        llama_free(ctx_dft);

        common_sampler_free(smpl);

        llama_batch_free(batch);
    }

    void synchronize() override {
        if (ctx_dft) {
            llama_synchronize(ctx_dft);
        }
    }

    void begin(const llama_tokens & prompt) override {
        if (use_ckpt && ckpt.size() > 0) {
            // delete checkpoint
            LOG_DBG("%s: delete checkpoint, prompt.size=%zu, pos_min=%d, pos_max=%d, n_tokens=%" PRId64 ", size=%.3f MiB\n",
                    __func__, prompt.size(), ckpt.pos_min, ckpt.pos_max, ckpt.n_tokens, (float) ckpt.data.size() / 1024 / 1024);
            ckpt.pos_min   = 0;
            ckpt.pos_max   = 0;
            ckpt.n_tokens  = 0;
            ckpt.ckpt_size = 0;
            ckpt.data.clear();
        }
    }

    size_t draft_create_checkpoint(int n_tokens_prompt, int n_tokens_batch) {
        int slot_id = 0;
        const size_t checkpoint_size = llama_state_seq_get_size_ext(ctx_dft, slot_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        ckpt.pos_min  = llama_memory_seq_pos_min(llama_get_memory(ctx_dft), slot_id);
        ckpt.pos_max  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot_id);
        ckpt.n_tokens = n_tokens_prompt - n_tokens_batch;
        ckpt.data.resize(checkpoint_size);

        const size_t n = llama_state_seq_get_data_ext(ctx_dft, ckpt.data.data(), checkpoint_size, slot_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (n != checkpoint_size) {
            GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", checkpoint_size, n);
        }

        LOG_DBG("%s: pos_min = %d, pos_max = %d, size = %.3f MiB\n", __func__,
                ckpt.pos_min, ckpt.pos_max, (float) ckpt.data.size() / 1024 / 1024);
        return n;
    }

    size_t draft_restore_checkpoint(size_t ckpt_size_part_expected) {
        int slot_id = 0;
        LOG_DBG("%s: pos_min = %d, pos_max = %d\n", __func__, ckpt.pos_min, ckpt.pos_max);
        const size_t n = llama_state_seq_set_data_ext(ctx_dft, ckpt.data.data(), ckpt.size(), slot_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (n != ckpt_size_part_expected) {
            GGML_ABORT("%s: failed to restore context checkpoint (pos_min=%d, pos_max=%d, size=%zu, get_data_ext->%zu, set_data_ext->%zu",
                        __func__, ckpt.pos_min, ckpt.pos_max, ckpt.size(), ckpt_size_part_expected, n);
        }
        llama_memory_seq_rm(llama_get_memory(ctx_dft), slot_id, ckpt.pos_max + 1, -1);

        return n;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) override {
        // the draft model has a context and positions of its own
        GGML_UNUSED(pos0);

        const auto & sparams = params.draft;

        auto * spec = this;

        auto & batch      = spec->batch;
        auto & ctx_tgt    = spec->ctx_tgt;
        auto & ctx_dft    = spec->ctx_dft;
        auto & smpl       = spec->smpl;
        auto & prompt_dft = spec->prompt_dft;

        auto * mem_dft = llama_get_memory(ctx_dft);

        int reuse_i = 0; // index of part to be reused in prompt_dft
        int reuse_n = 0; // length of part to be reused in prompt_dft

        const int n_ctx = llama_n_ctx(ctx_dft) - sparams.n_max;

        llama_tokens prompt_cnv;
        if (!spec->vocab_cmpt) {
            std::string text;

            text = common_detokenize(ctx_tgt, prompt_tgt, true);
            text = replace_to_dft(text);

            LOG_DBG("%s: main->draft detokenized string: '%s'\n", __func__, text.c_str());

            prompt_cnv = common_tokenize(ctx_dft, text, false, true);

            // convert id_last to draft vocab. llama_detokenize is called directly to avoid an allocation
            const auto * model_tgt = llama_get_model(ctx_tgt);
            const auto * vocab_tgt = llama_model_get_vocab(model_tgt);

            int32_t n_chars = llama_detokenize(vocab_tgt, &id_last, 1, nullptr, 0, false, false);
            GGML_ASSERT(n_chars < 0 && "failed to detokenize id_last");

            text.resize(-n_chars);
            llama_detokenize(vocab_tgt, &id_last, 1, text.data(), text.size(), false, false);
            text = replace_to_dft(text);

            LOG_DBG("main->draft detokenized id_last(%d): '%s'\n", id_last, text.c_str());
            id_last = common_tokenize(ctx_dft, text, false, true)[0];
        }

        const llama_tokens & prompt_cur = spec->vocab_cmpt ? prompt_tgt : prompt_cnv;

        const int i_start = std::max<int>(0, (int) prompt_cur.size() - n_ctx);

        // reuse as much as possible from the old draft context
        // ideally, the draft context should be as big as the target context and we will always reuse the entire prompt
        for (int i = 0; i < (int) prompt_dft.size(); ++i) {
            int cur = 0;
            while (i_start + cur < (int) prompt_cur.size() &&
                    i       + cur < (int) prompt_dft.size() &&
                    prompt_cur[i_start + cur] == prompt_dft[i + cur]) {
                cur++;
            }

            if ((cur >= 256 || n_ctx >= (int) prompt_cur.size()) && cur > reuse_n) {
                reuse_i = i;
                reuse_n = cur;
            }
        }

        LOG_DBG("%s: reuse_i = %d, reuse_n = %d, #prompt_dft = %zu, #prompt_cur = %zu\n",
                __func__, reuse_i, reuse_n, prompt_dft.size(), prompt_cur.size());
        if (use_ckpt && ckpt.ckpt_size == 0 && reuse_n > 0) {
            LOG_DBG("%s: no checkpoint available, no reuse, (reuse_i=%d, reuse_n=%d) -> (0, 0)\n",
                    __func__, reuse_i, reuse_n);
            reuse_i = 0;
            reuse_n = 0;
        }

        result.clear();
        result.reserve(sparams.n_max);

        bool needs_ckpt = use_ckpt && prompt_dft.size() > 0;
        if (reuse_n == 0 || (use_ckpt && reuse_i > 0)) {
            llama_memory_clear(mem_dft, false);
            prompt_dft.clear();
        } else {
            // this happens when a previous draft has been discarded (for example, due to being too small), but the
            // target model agreed with it. in this case, we simply pass back the previous results to save compute
            if (reuse_i + reuse_n < (int64_t) prompt_dft.size() && prompt_dft[reuse_i + reuse_n] == id_last) {
                for (int i = reuse_i + reuse_n + 1; i < (int) prompt_dft.size(); ++i) {
                    result.push_back(prompt_dft[i]);

                    if (sparams.n_max <= (int) result.size()) {
                        break;
                    }
                }

                return;
            }

            bool do_restore = false;
            if (prompt_dft.size() > prompt_cur.size() && reuse_i + reuse_n < (int64_t) prompt_dft.size()) {
                // This can happen after a partial acceptance (speculative decoding with checkpoints)
                LOG_DBG("%s: #prompt_dft=%zu, #prompt_cur=%zu, shorten draft\n",
                        __func__, prompt_dft.size(), prompt_cur.size());
                prompt_dft.resize(prompt_cur.size());
                do_restore = true;
            }

            if (reuse_i > 0) {
                bool is_removed = llama_memory_seq_rm (mem_dft, 0, 0, reuse_i);
                if (!is_removed) {
                    LOG_ERR("%s: llama_memory_seq_rm failed, reuse_i=%d\n", __func__, reuse_i);
                }
                llama_memory_seq_add(mem_dft, 0, reuse_i, -1, -reuse_i);

                prompt_dft.erase(prompt_dft.begin(), prompt_dft.begin() + reuse_i);
            }

            if (reuse_n < (int) prompt_dft.size() || do_restore) {
                if (use_ckpt) {
                    if (ckpt.n_tokens > (int64_t) prompt_dft.size()) {
                        LOG_INF("%s: checkpoint is too large, prompt_tgt.size=%zu, ckpt.n_tokens=%" PRId64 ", reuse_n=%d, prompt_dft.size=%zu\n",
                                __func__, prompt_tgt.size(), ckpt.n_tokens, reuse_n, prompt_dft.size());
                    }
                    draft_restore_checkpoint(ckpt.ckpt_size);
                    reuse_n = ckpt.n_tokens;
                    prompt_dft.resize(reuse_n);
                    needs_ckpt = false;
                } else {
                    bool is_removed = llama_memory_seq_rm (mem_dft, 0, reuse_n, -1);
                    if (!is_removed) {
                        LOG_ERR("%s: llama_memory_seq_rm failed, reuse_n=%d, prompt_dft.size=%zu\n",
                                __func__, reuse_n, prompt_dft.size());
                    }
                    prompt_dft.erase(prompt_dft.begin() + reuse_n, prompt_dft.end());
                }
            }
        }

        if (needs_ckpt) {
            ckpt.ckpt_size = draft_create_checkpoint(prompt_dft.size(), batch.n_tokens);
        }

        // prepare a batch to evaluate any new tokens in the prompt
        common_batch_clear(batch);

        for (size_t i = i_start + reuse_n; i < prompt_cur.size(); ++i) {
            //LOG_DBG("i = %d, i_start = %d, reuse_n = %d, i - i_start = %d, id = %6d\n", i, i_start, reuse_n, i - i_start, prompt_cur[i]);
            common_batch_add(batch, prompt_cur[i], i - i_start, { 0 }, false);

            prompt_dft.push_back(prompt_cur[i]);
        }

        // we should rarely end-up here during normal decoding
        if (batch.n_tokens > 0) {
            //LOG_DBG("%s: draft prompt batch: %s\n", __func__, string_from(ctx, batch).c_str());

            int ret = llama_decode(ctx_dft, batch);
            if (ret != 0 && ret != 1) {
                LOG_WRN("%s: llama_decode returned %d, prompt_cur.size=%zu\n",
                        __func__, ret, prompt_cur.size());
            }
        }

        const llama_pos n_past = prompt_dft.size();

        LOG_DBG("%s: n_past = %d\n", __func__, n_past);

        common_batch_clear(batch);
        common_batch_add  (batch, id_last, n_past, { 0 }, true);

        prompt_dft.push_back(id_last);

        LOG_DBG("%s: draft prompt: %s\n", __func__, string_from(ctx_dft, prompt_dft).c_str());

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0 && ret != 1) {
            LOG_WRN("%s: llama_decode returned %d, prompt_cur.size=%zu, prompt_dft.size=%zu\n",
                    __func__, ret, prompt_cur.size(), prompt_dft.size());
        }

        common_sampler_reset(smpl);

        // sample n_draft tokens from the draft model
        for (int i = 0; i < sparams.n_max; ++i) {
            common_batch_clear(batch);

            common_sampler_sample(smpl, ctx_dft, 0, true);

            const auto * cur_p = common_sampler_get_candidates(smpl, true);

            for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                LOG_DBG(" - draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                        k, i, cur_p->data[k].id, cur_p->data[k].p, common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
            }

            // add drafted token for each sequence
            const llama_token id = cur_p->data[0].id;

            common_sampler_accept(smpl, id, true);

            result.push_back(id);

            if (sparams.n_max <= (int) result.size()) {
                break;
            }

            // only collect very high-confidence draft tokens
            if (cur_p->data[0].p < sparams.p_min) {
                break;
            }

            common_batch_add(batch, id, n_past + i + 1, { 0 }, true);

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                LOG_WRN("%s: llama_decode[%d] returned %d, prompt_cur.size=%zu, prompt_dft.size=%zu\n",
                        __func__, i, ret, prompt_cur.size(), prompt_dft.size());
            }

            prompt_dft.push_back(id);
        }

        if (!spec->vocab_cmpt) {
            std::string detokenized = common_detokenize(ctx_dft, result, true);
            detokenized = replace_to_tgt(detokenized);
            LOG_DBG("draft->main detokenized string: '%s'\n", detokenized.c_str());
            result = common_tokenize(ctx_tgt, detokenized, false, true);
            if (result.size() > (size_t) sparams.n_max) {
                result.resize(sparams.n_max);
            }
        }

        if (result.size() < (size_t) sparams.n_min) {
            result.clear();
        }
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.draft.n_max;
    }

    int32_t n_min(const common_params_speculative & params) const override {
        return params.draft.n_min;
    }

    std::string replace_to_dft(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.first);
            while (pos != std::string::npos) {
                result.replace(pos, pair.first.length(), pair.second);
                pos = result.find(pair.first, pos + pair.second.length());
            }
        }

        return result;
    }

    std::string replace_to_tgt(const std::string & input) const {
        std::string result = input;

        for (const auto & pair : this->vocab_map) {
            size_t pos = result.find(pair.second);
            while (pos != std::string::npos) {
                result.replace(pos, pair.second.length(), pair.first);
                pos = result.find(pair.second, pos + pair.first.length());
            }
        }

        return result;
    }
};

static int32_t common_model_n_pos_per_embd(const llama_model * model) {
    const llama_rope_type rt = llama_model_rope_type(model);
    return (rt == LLAMA_ROPE_TYPE_MROPE || rt == LLAMA_ROPE_TYPE_IMROPE) ? 4 : 1;
}

// Each server slot has a separate DFlash / DFlash2 / DSpark context; the target keeps its own cache.
struct common_speculative_state_dflash : public common_speculative_state {
    llama_context * target;
    std::unique_ptr<llama_context, decltype(&llama_free)> draft_context;
    std::vector<int32_t> taps;
    int32_t hidden;
    int32_t capacity;
    int32_t block_limit;
    int32_t n_pos_per_embd_tgt;
    int32_t n_pos_per_embd_dft;
    llama_token mask;
    int32_t selector_top_k;
    bool dspark;
    bool dspark_has_confidence;
    bool use_device_taps = false;
    int32_t first_draft;
    llama_batch inject = {};
    llama_pos * inject_pos_orig = nullptr;
    std::vector<llama_pos> inject_pos_buf;
    llama_batch inject_dev = {};
    llama_batch noise = {};
    common_sampler_ptr sampler;
    size_t n_ingest_tokens = 0;

    void ensure_host_inject_batch() {
        if (inject.embd != nullptr) {
            return;
        }
        inject = llama_batch_init(capacity, hidden * (int32_t) taps.size(), 1);
        if (n_pos_per_embd_dft > 1) {
            // M-RoPE embedding batches index batch.pos[j * batch.n_tokens + i] for j in [0, n_pos_per_embd_dft).
            inject_pos_orig = inject.pos;
            inject_pos_buf.resize((size_t) capacity * (size_t) n_pos_per_embd_dft, 0);
            inject.pos = inject_pos_buf.data();
        }
    }

    // Attempt same-device GPU tap ingestion for a single-sequence, identity-indexed 1D token batch.
    // Explicit M-RoPE embedding batches (!batch.token && batch.embd) keep 4D spatial coordinates on
    // the host inject path. Sets ingested=true on success; returns false only on a hard decode error.
    bool try_ingest_device_taps(
            const llama_batch          & batch,
            const std::vector<int32_t> & rows,
            llama_seq_id                 sid,
            llama_pos                    fallback_first_pos,
            bool                       & ingested) {
        ingested = false;
        const bool can_use_1d_pos = (n_pos_per_embd_dft == 1) || (batch.token != nullptr);
        if (!use_device_taps || !can_use_1d_pos ||
                (int32_t) rows.size() != batch.n_tokens || batch.n_tokens > capacity) {
            return true;
        }
        if (batch.pos == nullptr && fallback_first_pos < 0) {
            return true;
        }
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            if (rows[(size_t) i] != i) {
                return true;
            }
        }

        auto * ctx = draft_context.get();
        inject_dev.n_tokens = batch.n_tokens;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            inject_dev.token[i] = 0;
            inject_dev.pos[i] = batch.pos ? batch.pos[i] : (fallback_first_pos + (llama_pos) i);
            inject_dev.n_seq_id[i] = 1;
            inject_dev.seq_id[i][0] = sid;
            inject_dev.logits[i] = 0;
        }
        const bool track_reuse = common_speculative_graph_reuse_enabled();
        const int32_t n_reused_before = track_reuse ? llama_perf_context(ctx).n_reused : 0;
        const uint64_t captures_before = track_reuse ? llama_ssd_backend_graph_captures(ctx) : 0;
        const int32_t rc = llama_decode_dflash_device_taps(ctx, target, inject_dev, taps.data(), taps.size());
        if (rc == 0) {
            if (track_reuse && (llama_perf_context(ctx).n_reused == n_reused_before ||
                    llama_ssd_backend_graph_captures(ctx) != captures_before)) {
                last_process_graph_rebuilt = true;
            }
            n_ingest_tokens += (size_t) batch.n_tokens;
            ingested = true;
            return true;
        }
        return rc == -100;
    }

    common_speculative_state_dflash(
            llama_context * target,
            std::unique_ptr<llama_context, decltype(&llama_free)> draft_context,
            int32_t selector_top_k,
            common_speculative_type type,
            const common_params_speculative_draft & draft_params) :
            common_speculative_state(type),
            target(target),
            draft_context(std::move(draft_context)),
            selector_top_k(selector_top_k),
            dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
        auto * draft = this->draft_context.get();
        const auto * target_model = llama_get_model(target);
        const auto * draft_model  = llama_get_model(draft);
        const auto * target_vocab = llama_model_get_vocab(target_model);
        const auto * draft_vocab  = llama_model_get_vocab(draft_model);

        hidden = llama_model_n_embd(target_model);
        n_pos_per_embd_tgt = common_model_n_pos_per_embd(target_model);
        n_pos_per_embd_dft = common_model_n_pos_per_embd(draft_model);

        const auto count = llama_model_target_layer_ids_n(draft_model);
        const auto * ids = llama_model_target_layer_ids(draft_model);
        if (llama_model_n_embd(draft_model) != hidden || !ids || !count ||
                llama_vocab_n_tokens(target_vocab) != llama_vocab_n_tokens(draft_vocab) ||
                !common_speculative_are_compatible(target_model, draft_model)) {
            throw std::runtime_error("DFlash draft geometry or vocabulary does not match the target");
        }
        taps.assign(ids, ids + count);

        char target_arch[64] = {};
        llama_model_meta_val_str(target_model, "general.architecture", target_arch, sizeof(target_arch));
        const bool has_final_tap = std::strcmp(target_arch, "qwen4exp") == 0 ||
                std::strcmp(target_arch, "deepseek4") == 0 ||
                std::strcmp(target_arch, "deepseek41") == 0;
        const int32_t last_tap = llama_model_n_layer(target_model) - (has_final_tap ? 0 : 1);
        for (int32_t layer : taps) {
            if (layer < 0 || layer > last_tap) {
                throw std::runtime_error("DFlash target layer is outside the target model's captured inputs");
            }
        }

        if (dspark && llama_model_dspark_has_markov_context(draft_model)) {
            throw std::runtime_error("DSpark models with markov context (has_markov_context) are not yet supported");
        }

        mask = llama_vocab_mask(draft_vocab);
        if (mask < 0 || mask >= llama_vocab_n_tokens(draft_vocab)) {
            throw std::runtime_error("DFlash draft requires the matching mask token");
        }

        capacity = (int32_t) llama_n_ubatch(draft);
        const int32_t block_size = (int32_t) llama_model_dflash_block_size(draft_model);
        first_draft = dspark && llama_model_dspark_samples_anchor(draft_model) ? 0 : 1;
        block_limit = std::min(capacity, block_size) - first_draft;
        if (block_limit < 1) {
            throw std::runtime_error("DFlash draft context needs an ubatch with at least two tokens");
        }

        dspark_has_confidence = dspark && llama_model_dspark_has_confidence(draft_model);
        if (dspark && !dspark_has_confidence && draft_params.p_min_explicit && draft_params.p_min > 0.0f) {
            throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
        }

        if (selector_top_k || dspark) {
            llama_set_embeddings_nextn(draft, true, false);
        } else {
            common_params_sampling sample_params;
            sample_params.top_k = 10;
            sample_params.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            sampler.reset(common_sampler_init(draft_model, sample_params));
        }

        char causal[16] = {};
        const bool causal_block = llama_model_meta_val_str(draft_model, "dflash.attention.causal", causal, sizeof(causal)) >= 0 &&
                std::strcmp(causal, "true") == 0;
        llama_set_causal_attn(draft, causal_block);

        const int32_t max_noise_seqs = std::max<int32_t>(1, (int32_t) llama_n_seq_max(draft));
        const int32_t noise_cap = std::max<int32_t>(capacity, (block_limit + first_draft) * max_noise_seqs);
        noise = llama_batch_init(noise_cap, 0, 1);

        for (int32_t layer : taps) {
            llama_set_embeddings_layer_inp(target, layer, true);
        }

        use_device_taps = llama_dflash_can_use_device_taps(draft, target);
        if (use_device_taps) {
            llama_set_embeddings_layer_inp_lazy(target, true);
            llama_set_dflash_device_taps(draft, true);
            inject_dev = llama_batch_init(capacity, 0, 1);
        } else {
            ensure_host_inject_batch();
        }

        // Pre-reserve the draft context once after all draft-side flags (causal_attn, nextn,
        // device taps) are set so the first prompt avoids a cold load-deferred sched_reserve().
        llama_prepare_speculative(draft, 0);
    }

    ~common_speculative_state_dflash() override {
        if (inject_pos_orig) {
            inject.pos = inject_pos_orig;
        }
        if (inject.embd || inject.token || inject.pos) {
            llama_batch_free(inject);
        }
        if (inject_dev.token || inject_dev.pos) {
            llama_batch_free(inject_dev);
        }
        llama_batch_free(noise);
    }

    void begin(const llama_tokens &) override {}

    void clear() override {
        if (draft_context) {
            llama_memory_seq_rm(llama_get_memory(draft_context.get()), -1, -1, -1);
        }
        last_process_graph_rebuilt = false;
    }

    void clear_seq(llama_seq_id seq_id) override {
        if (draft_context) {
            llama_memory_seq_rm(llama_get_memory(draft_context.get()), seq_id, -1, -1);
        }
    }

    bool process_batch(const llama_batch & batch) override {
        last_process_graph_rebuilt = false;
        if (batch.n_tokens <= 0) {
            return true;
        }
        auto * ctx = draft_context.get();
        auto * mem = llama_get_memory(ctx);
        const int32_t max_seqs = (int32_t) llama_n_seq_max(ctx);

        std::vector<llama_pos> first_pos_by_seq(max_seqs, -1);
        std::vector<int32_t>   raw_rows;
        std::vector<llama_seq_id> raw_seqs;
        raw_rows.reserve(batch.n_tokens);
        raw_seqs.reserve(batch.n_tokens);

        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            const int32_t n_sid = batch.seq_id ? batch.n_seq_id[i] : 1;
            for (int32_t k = 0; k < n_sid; ++k) {
                const llama_seq_id sid = batch.seq_id ? batch.seq_id[i][k] : 0;
                if (sid < 0 || sid >= max_seqs) {
                    continue;
                }
                const llama_pos p0 = batch.pos ? batch.pos[i] : -1;
                if (p0 < 0) {
                    continue;
                }
                if (first_pos_by_seq[sid] < 0 || p0 < first_pos_by_seq[sid]) {
                    first_pos_by_seq[sid] = p0;
                }
                raw_rows.push_back(i);
                raw_seqs.push_back(sid);
            }
        }
        if (raw_rows.empty()) {
            return true;
        }

        std::vector<uint8_t> skip_seq(max_seqs, 0);
        for (int32_t sid = 0; sid < max_seqs; ++sid) {
            const llama_pos fp = first_pos_by_seq[sid];
            if (fp < 0) {
                continue;
            }
            const bool gap = fp > llama_memory_seq_pos_max(mem, sid) + 1;
            if (gap && !selector_top_k) {
                skip_seq[sid] = 1;
                continue;
            }
            if (!llama_memory_seq_rm(mem, sid, gap ? 0 : fp, -1)) {
                return false;
            }
        }

        std::vector<int32_t> rows;
        std::vector<llama_seq_id> row_seqs;
        rows.reserve(raw_rows.size());
        row_seqs.reserve(raw_seqs.size());
        for (size_t idx = 0; idx < raw_rows.size(); ++idx) {
            if (!skip_seq[raw_seqs[idx]]) {
                rows.push_back(raw_rows[idx]);
                row_seqs.push_back(raw_seqs[idx]);
            }
        }
        if (rows.empty()) {
            return true;
        }

        bool single_seq = !row_seqs.empty();
        const llama_seq_id first_sid = single_seq ? row_seqs.front() : 0;
        for (size_t i = 1; i < row_seqs.size() && single_seq; ++i) {
            if (row_seqs[i] != first_sid) {
                single_seq = false;
            }
        }
        if (single_seq && batch.pos != nullptr) {
            bool ingested = false;
            if (!try_ingest_device_taps(batch, rows, first_sid, -1, ingested)) {
                return false;
            }
            if (ingested) {
                return true;
            }
        }

        ensure_host_inject_batch();
        llama_synchronize(target);
        std::vector<const float *> layers;
        layers.reserve(taps.size());
        for (int32_t layer : taps) {
            const float * ptr = llama_get_embeddings_layer_inp(target, layer);
            if (!ptr) {
                return false;
            }
            layers.push_back(ptr);
        }

        for (size_t begin = 0; begin < rows.size();) {
            inject.n_tokens = (int32_t) std::min<size_t>(capacity, rows.size() - begin);
            for (int32_t i = 0; i < inject.n_tokens; ++i) {
                const int32_t row = rows[begin + i];
                const llama_seq_id sid = row_seqs[begin + i];
                const llama_pos p0 = batch.pos[row];
                if (n_pos_per_embd_dft > 1) {
                    if (!batch.token && batch.embd && batch.pos && n_pos_per_embd_tgt == n_pos_per_embd_dft) {
                        for (int32_t j = 0; j < n_pos_per_embd_dft; ++j) {
                            inject.pos[(size_t) j * inject.n_tokens + i] = batch.pos[(size_t) j * batch.n_tokens + row];
                        }
                    } else {
                        for (int32_t j = 0; j < n_pos_per_embd_dft; ++j) {
                            inject.pos[(size_t) j * inject.n_tokens + i] = p0;
                        }
                    }
                } else {
                    inject.pos[i] = p0;
                }
                inject.n_seq_id[i] = 1;
                inject.seq_id[i][0] = sid;
                inject.logits[i] = 0;
                for (size_t j = 0; j < layers.size(); ++j) {
                    std::memcpy(inject.embd + ((size_t) i * layers.size() + j) * hidden,
                            layers[j] + (size_t) row * hidden, (size_t) hidden * sizeof(float));
                }
            }
            const bool track_reuse = common_speculative_graph_reuse_enabled();
            const int32_t n_reused_before = track_reuse ? llama_perf_context(ctx).n_reused : 0;
            const uint64_t captures_before = track_reuse ? llama_ssd_backend_graph_captures(ctx) : 0;
            if (llama_decode(ctx, inject) != 0) {
                return false;
            }
            if (track_reuse && (llama_perf_context(ctx).n_reused == n_reused_before ||
                    llama_ssd_backend_graph_captures(ctx) != captures_before)) {
                last_process_graph_rebuilt = true;
            }
            n_ingest_tokens += (size_t) inject.n_tokens;
            begin += inject.n_tokens;
        }
        return true;
    }

    bool draft_batch(
            const common_params_speculative & params,
            const std::vector<common_speculative_batch_req> & reqs,
            std::vector<llama_tokens> & results) override {
        last_draft_graph_rebuilt = false;
        results.assign(reqs.size(), {});
        if (reqs.empty()) {
            return false;
        }
        auto * ctx = draft_context.get();
        auto * mem = llama_get_memory(ctx);
        const int32_t n_ctx_seq = (int32_t) llama_n_ctx_seq(ctx);

        const int32_t max_seqs = (int32_t) llama_n_seq_max(ctx);
        std::vector<uint8_t> seen_seq((size_t) std::max<int32_t>(1, max_seqs), 0);
        struct valid_item {
            size_t  idx;
            int32_t req_count;
            int32_t ctx_avail;
        };
        std::vector<valid_item> valid;
        valid.reserve(reqs.size());
        for (size_t r = 0; r < reqs.size(); ++r) {
            const auto & req = reqs[r];
            if (req.seq_id < 0 || req.seq_id >= max_seqs || seen_seq[req.seq_id]) {
                continue;
            }
            const llama_pos start = req.pos0;
            if (start <= 0 || llama_memory_seq_pos_max(mem, req.seq_id) < start - 1 ||
                    !llama_memory_seq_rm(mem, req.seq_id, start, -1)) {
                continue;
            }
            const int32_t req_max   = req.n_draft > 0 ? std::min<int32_t>(req.n_draft, block_limit) : n_max(params);
            const int32_t ctx_avail = std::min<int32_t>(block_limit, n_ctx_seq - start - first_draft);
            const int32_t req_count = std::min<int32_t>(req_max, ctx_avail);
            if (req_count < 1) {
                continue;
            }
            seen_seq[req.seq_id] = 1;
            valid.push_back({ r, req_count, ctx_avail });
        }
        if (valid.empty()) {
            return true;
        }

        const bool need_logits = !selector_top_k && !dspark;
        std::vector<uint8_t> done(valid.size(), 0);
        for (size_t start_i = 0; start_i < valid.size(); ++start_i) {
            if (done[start_i]) {
                continue;
            }
            int32_t group_count = valid[start_i].req_count;
            for (size_t j = start_i + 1; j < valid.size(); ++j) {
                if (!done[j] && valid[j].ctx_avail >= group_count && valid[j].req_count > group_count) {
                    if (valid[start_i].ctx_avail >= valid[j].req_count) {
                        group_count = valid[j].req_count;
                    }
                }
            }
            const int32_t noise_count = group_count + first_draft;
            const size_t max_seqs_per_pass = std::max<size_t>(1, (size_t) (capacity / noise_count));
            std::vector<valid_item> chunk;
            chunk.reserve(max_seqs_per_pass);
            for (size_t j = start_i; j < valid.size() && chunk.size() < max_seqs_per_pass; ++j) {
                if (!done[j] && valid[j].ctx_avail >= group_count && valid[j].req_count <= group_count) {
                    chunk.push_back(valid[j]);
                    done[j] = 1;
                }
            }
            if (chunk.empty()) {
                continue;
            }

            const size_t chunk_n = chunk.size();
            common_batch_clear(noise);
            for (size_t idx = 0; idx < chunk_n; ++idx) {
                const auto & req = reqs[chunk[idx].idx];
                for (int32_t i = 0; i < noise_count; ++i) {
                    common_batch_add(noise, i == 0 ? req.id_last : mask, req.pos0 + i, { req.seq_id },
                            need_logits && i != 0);
                }
            }

            const bool track_reuse = common_speculative_graph_reuse_enabled();
            const int32_t n_reused_before = track_reuse ? llama_perf_context(ctx).n_reused : 0;
            const uint64_t captures_before = track_reuse ? llama_ssd_backend_graph_captures(ctx) : 0;
            const int64_t t0 = ggml_time_us();
            const int rc = llama_decode(ctx, noise);
            if (rc == 0) {
                if (track_reuse && (llama_perf_context(ctx).n_reused == n_reused_before ||
                        llama_ssd_backend_graph_captures(ctx) != captures_before)) {
                    last_draft_graph_rebuilt = true;
                }
                llama_synchronize(ctx);
                if (dspark || selector_top_k) {
                    if (const float * lattice = llama_get_embeddings_nextn(ctx)) {
                        for (size_t idx = 0; idx < chunk_n; ++idx) {
                            const auto & item     = chunk[idx];
                            const auto & req      = reqs[item.idx];
                            auto & out            = results[item.idx];
                            const int32_t r_cnt   = item.req_count;
                            const float req_p_min = req.has_p_min ? req.p_min : params.draft.p_min;
                            const bool  req_p_exp = req.has_p_min ? req.p_min_explicit : params.draft.p_min_explicit;
                            const int32_t req_n_min = req.n_min >= 0 ? req.n_min : n_min(params);
                            const float * seq_lattice = lattice + idx * (size_t) noise_count * (size_t) hidden;
                            if (dspark) {
                                const float dp_min = dspark_has_confidence ? req_p_min : 0.0f;
                                for (int32_t i = first_draft; i < r_cnt + first_draft; ++i) {
                                    const float * row = seq_lattice + (size_t) i * hidden;
                                    if (dp_min > 0.0f && row[1] < dp_min) {
                                        break;
                                    }
                                    out.push_back((llama_token) row[0]);
                                }
                            } else {
                                const float sel_p_min = req_p_exp ? req_p_min : 0.0f;
                                int32_t predecessor = 0;
                                for (int32_t i = 1; i <= r_cnt; ++i) {
                                    const float * row    = seq_lattice + (size_t) i * hidden;
                                    const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;
                                    predecessor = (int32_t) (std::max_element(scores, scores + selector_top_k) - scores);
                                    if (sel_p_min > 0.0f) {
                                        float sum = 0.0f;
                                        for (int32_t k = 0; k < selector_top_k; ++k) {
                                            sum += std::exp(scores[k] - scores[predecessor]);
                                        }
                                        if (1.0f / sum < sel_p_min) {
                                            break;
                                        }
                                    }
                                    out.push_back((llama_token) row[predecessor]);
                                }
                            }
                            if (out.size() < (size_t) req_n_min) {
                                out.clear();
                            }
                            n_gen_drafts++;
                            n_gen_tokens += out.size();
                        }
                    }
                } else {
                    for (size_t idx = 0; idx < chunk_n; ++idx) {
                        const auto & item       = chunk[idx];
                        const auto & req        = reqs[item.idx];
                        auto & out              = results[item.idx];
                        const int32_t r_cnt     = item.req_count;
                        const float   req_p_min = req.has_p_min ? req.p_min : params.draft.p_min;
                        const int32_t req_n_min = req.n_min >= 0 ? req.n_min : n_min(params);
                        common_sampler_reset(sampler.get());
                        for (int32_t i = 1; i <= r_cnt; ++i) {
                            const int32_t row_idx = (int32_t) (idx * (size_t) noise_count) + i;
                            common_sampler_sample(sampler.get(), ctx, row_idx, true);
                            const auto * candidates = common_sampler_get_candidates(sampler.get(), true);
                            if (!candidates->size || candidates->data[0].p < req_p_min) {
                                break;
                            }
                            out.push_back(candidates->data[0].id);
                        }
                        if (out.size() < (size_t) req_n_min) {
                            out.clear();
                        }
                        n_gen_drafts++;
                        n_gen_tokens += out.size();
                    }
                }
            }
            n_call_draft++;
            t_draft_us += ggml_time_us() - t0;

            for (size_t idx = 0; idx < chunk_n; ++idx) {
                const auto & req = reqs[chunk[idx].idx];
                llama_memory_seq_rm(mem, req.seq_id, req.pos0, -1);
            }
        }
        return true;
    }

    bool process(const llama_batch & batch, llama_seq_id target_seq_id) override {
        last_process_graph_rebuilt = false;
        std::vector<int32_t> rows;
        for (int32_t i = 0; i < batch.n_tokens; ++i) {
            if (!batch.seq_id) {
                if (target_seq_id == 0) {
                    rows.push_back(i);
                }
            } else if (std::find(batch.seq_id[i], batch.seq_id[i] + batch.n_seq_id[i], target_seq_id) !=
                    batch.seq_id[i] + batch.n_seq_id[i]) {
                rows.push_back(i);
            }
        }
        if (rows.empty()) {
            return true;
        }

        auto * ctx = draft_context.get();
        auto * mem = llama_get_memory(ctx);
        const llama_pos first_pos = batch.pos
                ? batch.pos[rows.front()]
                : (llama_memory_seq_pos_max(llama_get_memory(target), target_seq_id) - (llama_pos) rows.size() + 1);
        if (first_pos < 0) {
            return true;
        }
        // A target-only restore can leave a gap in the draft cache. DFlash2 can propose
        // from the fresh suffix at its original positions. The full target verifies it.
        const bool gap = first_pos > llama_memory_seq_pos_max(mem, 0) + 1;
        if (gap && !selector_top_k) {
            return true;
        }
        if (!llama_memory_seq_rm(mem, 0, gap ? 0 : first_pos, -1)) {
            return false;
        }

        {
            bool ingested = false;
            if (!try_ingest_device_taps(batch, rows, 0, first_pos, ingested)) {
                return false;
            }
            if (ingested) {
                return true;
            }
        }

        ensure_host_inject_batch();
        llama_synchronize(target);
        std::vector<const float *> layers;
        layers.reserve(taps.size());
        for (int32_t layer : taps) {
            const float * ptr = llama_get_embeddings_layer_inp(target, layer);
            if (!ptr) {
                return false;
            }
            layers.push_back(ptr);
        }

        for (size_t begin = 0; begin < rows.size();) {
            inject.n_tokens = (int32_t) std::min<size_t>(capacity, rows.size() - begin);
            for (int32_t i = 0; i < inject.n_tokens; ++i) {
                const int32_t row = rows[begin + i];
                const llama_pos p0 = batch.pos ? batch.pos[row] : (first_pos + (llama_pos) (begin + i));
                if (n_pos_per_embd_dft > 1) {
                    if (!batch.token && batch.embd && batch.pos && n_pos_per_embd_tgt == n_pos_per_embd_dft) {
                        for (int32_t j = 0; j < n_pos_per_embd_dft; ++j) {
                            inject.pos[(size_t) j * inject.n_tokens + i] = batch.pos[(size_t) j * batch.n_tokens + row];
                        }
                    } else {
                        for (int32_t j = 0; j < n_pos_per_embd_dft; ++j) {
                            inject.pos[(size_t) j * inject.n_tokens + i] = p0;
                        }
                    }
                } else {
                    inject.pos[i] = p0;
                }
                inject.n_seq_id[i] = 1;
                inject.seq_id[i][0] = 0;
                inject.logits[i] = 0;
                for (size_t j = 0; j < layers.size(); ++j) {
                    std::memcpy(inject.embd + ((size_t) i * layers.size() + j) * hidden,
                            layers[j] + (size_t) row * hidden, (size_t) hidden * sizeof(float));
                }
            }
            const bool track_reuse = common_speculative_graph_reuse_enabled();
            const int32_t n_reused_before = track_reuse ? llama_perf_context(ctx).n_reused : 0;
            const uint64_t captures_before = track_reuse ? llama_ssd_backend_graph_captures(ctx) : 0;
            if (llama_decode(ctx, inject) != 0) {
                return false;
            }
            if (track_reuse && (llama_perf_context(ctx).n_reused == n_reused_before ||
                    llama_ssd_backend_graph_captures(ctx) != captures_before)) {
                last_process_graph_rebuilt = true;
            }
            n_ingest_tokens += (size_t) inject.n_tokens;
            begin += inject.n_tokens;
        }
        return true;
    }

    void synchronize() override {
        if (draft_context) {
            llama_synchronize(draft_context.get());
        }
    }

    size_t ingested_tokens() const override {
        return n_ingest_tokens;
    }

    void draft(const common_params_speculative & params, const llama_tokens & prompt,
            llama_token last, llama_pos pos0, llama_tokens & result) override {
        last_draft_graph_rebuilt = false;
        auto * ctx = draft_context.get();
        auto * mem = llama_get_memory(ctx);
        const llama_pos start = selector_top_k ? pos0 : (llama_pos) prompt.size();
        // Only draft when the injected rows reach the current target position.
        if (start <= 0 || llama_memory_seq_pos_max(mem, 0) < start - 1 || !llama_memory_seq_rm(mem, 0, start, -1)) {
            return;
        }
        const int32_t count = std::min<int32_t>(n_max(params), (int32_t) llama_n_ctx_seq(ctx) - start - first_draft);
        if (count < 1) {
            return;
        }
        const int32_t noise_count = count + first_draft;
        common_batch_clear(noise);
        for (int32_t i = 0; i < noise_count; ++i) {
            common_batch_add(noise, i == 0 ? last : mask, start + i, { 0 }, !selector_top_k && !dspark && i != 0);
        }

        const bool track_reuse = common_speculative_graph_reuse_enabled();
        const int32_t n_reused_before = track_reuse ? llama_perf_context(ctx).n_reused : 0;
        const uint64_t captures_before = track_reuse ? llama_ssd_backend_graph_captures(ctx) : 0;
        const int rc = llama_decode(ctx, noise);
        if (rc == 0) {
            if (track_reuse && (llama_perf_context(ctx).n_reused == n_reused_before ||
                    llama_ssd_backend_graph_captures(ctx) != captures_before)) {
                last_draft_graph_rebuilt = true;
            }
            llama_synchronize(ctx);
        }
        if (rc == 0 && dspark) {
            if (const float * selected = llama_get_embeddings_nextn(ctx)) {
                const float p_min = dspark_has_confidence ? params.draft.p_min : 0.0f;
                for (int32_t i = first_draft; i < count + first_draft; ++i) {
                    const float * row = selected + (size_t) i * hidden;
                    if (p_min > 0.0f && row[1] < p_min) {
                        break;
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) n_min(params)) {
                    result.clear();
                }
            }
        } else if (rc == 0 && selector_top_k) {
            if (const float * lattice = llama_get_embeddings_nextn(ctx)) {
                const float p_min = params.draft.p_min_explicit ? params.draft.p_min : 0.0f;
                int32_t predecessor = 0;
                for (int32_t i = 1; i <= count; ++i) {
                    const float * row    = lattice + (size_t) i * hidden;
                    const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;
                    predecessor = (int32_t) (std::max_element(scores, scores + selector_top_k) - scores);
                    if (p_min > 0.0f) {
                        float sum = 0.0f;
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            sum += std::exp(scores[k] - scores[predecessor]);
                        }
                        if (1.0f / sum < p_min) {
                            break;
                        }
                    }
                    result.push_back((llama_token) row[predecessor]);
                }
                if (result.size() < (size_t) n_min(params)) {
                    result.clear();
                }
            }
        } else if (rc == 0) {
            common_sampler_reset(sampler.get());
            for (int32_t i = 1; i <= count; ++i) {
                common_sampler_sample(sampler.get(), ctx, i, true);
                const auto * candidates = common_sampler_get_candidates(sampler.get(), true);
                if (!candidates->size || candidates->data[0].p < params.draft.p_min) {
                    break;
                }
                result.push_back(candidates->data[0].id);
            }
        }
        // The target will inject newly verified rows. Discard every provisional position.
        llama_memory_seq_rm(mem, 0, start, -1);
    }

    void accept(uint16_t) override {}
    int32_t n_max(const common_params_speculative & params) const override { return std::min(params.draft.n_max, block_limit); }
    int32_t n_min(const common_params_speculative & params) const override { return std::min(params.draft.n_min, block_limit); }
};

struct common_speculative_state_eagle3 : public common_speculative_state {
    llama_context * ctx_tgt = nullptr;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_dft;

    llama_batch batch     = {};
    llama_batch batch_enc = {};

    common_sampler_ptr smpl;

    int32_t n_embd_dec   = 0;
    int32_t n_embd_enc   = 0;
    int32_t n_embd_tgt   = 0;
    int32_t n_layer_tgt  = 0;
    int32_t n_ubatch_dft = 0;

    std::vector<int32_t> target_layer_ids;

    // Deferred boundary pair (g_P, pos P) waiting for token[P+1] from the next process() or draft() call.
    std::vector<float> pending_g_last;
    llama_pos          pending_pos_last = -1;

    // Snapshot of the most recent process()'s encoder output for rebasing pending_g_last in accept().
    std::vector<float>     verify_g;
    std::vector<llama_pos> verify_pos;
    int32_t                verify_g_rows = 0;

    std::vector<float>       features_buf;
    std::vector<float>       g_embd_buf;
    std::vector<llama_token> dec_tokens;
    std::vector<llama_pos>   dec_pos;
    std::vector<float>       dec_h_buf;

    size_t n_ingest_tokens = 0;

    common_speculative_state_eagle3(
            enum common_speculative_type type,
            llama_context * ctx_tgt,
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_dft) :
            common_speculative_state(type),
            ctx_tgt(ctx_tgt),
            ctx_dft(std::move(ctx_dft)) {
        GGML_ASSERT(this->ctx_tgt && this->ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        auto * draft = this->ctx_dft.get();
        const llama_model * model_dft = llama_get_model(draft);
        const llama_model * model_tgt = llama_get_model(this->ctx_tgt);

        const int32_t * ids   = llama_model_target_layer_ids(model_dft);
        const uint32_t  ids_n = llama_model_target_layer_ids_n(model_dft);
        if (!ids || ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 target layers, got " +
                    std::to_string(ids_n) + ")");
        }
        target_layer_ids.assign(ids, ids + ids_n);

        n_embd_tgt  = llama_model_n_embd(model_tgt);
        n_embd_dec  = llama_model_n_embd(model_dft);
        n_layer_tgt = llama_model_n_layer(model_tgt);
        if (n_embd_tgt <= 0 || n_embd_dec <= 0 ||
                (int64_t) llama_model_n_embd_inp_enc(model_dft) != (int64_t) ids_n * (int64_t) n_embd_tgt) {
            throw std::runtime_error("EAGLE3 draft hidden dimensions do not match the target model");
        }
        if (!common_speculative_are_compatible(model_tgt, model_dft)) {
            throw std::runtime_error("EAGLE3 draft vocabulary is not compatible with the target model");
        }
        for (int32_t lid : target_layer_ids) {
            if (lid < 0 || lid > n_layer_tgt) {
                throw std::runtime_error("EAGLE3 target layer id " + std::to_string(lid) +
                        " is outside [0, " + std::to_string(n_layer_tgt) + "]");
            }
        }

        n_embd_enc   = (int32_t) ids_n * n_embd_tgt;
        n_ubatch_dft = (int32_t) llama_n_ubatch(draft);
        if (n_ubatch_dft < 1) {
            throw std::runtime_error("EAGLE3 draft context requires n_ubatch >= 1");
        }

        batch     = llama_batch_init(n_ubatch_dft, 0, 1);
        batch_enc = llama_batch_init(n_ubatch_dft, n_embd_enc, 1);

        common_params_sampling sparams;
        sparams.no_perf  = false;
        sparams.top_k    = 10;
        sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
        smpl.reset(common_sampler_init(model_dft, sparams));

        for (int32_t lid : target_layer_ids) {
            if (lid < n_layer_tgt) {
                llama_set_embeddings_layer_inp(this->ctx_tgt, (uint32_t) lid, true);
            } else {
                llama_set_embeddings_nextn(this->ctx_tgt, true, /* masked */ false);
            }
        }
        llama_set_embeddings_nextn(draft, true, /* masked */ true);

        pending_g_last.assign((size_t) n_embd_dec, 0.0f);
    }

    ~common_speculative_state_eagle3() override {
        llama_batch_free(batch);
        llama_batch_free(batch_enc);
    }

    void begin(const llama_tokens & prompt) override {
        const int32_t n = (int32_t) prompt.size();
        if (n <= 0 || !ctx_dft) {
            return;
        }
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0);
        if (pos_max < n - 2) {
            LOG_WRN("%s: EAGLE3 ctx_dft pos_max=%d < N-2=%d; process() may have skipped prefill batches\n",
                    __func__, (int) pos_max, n - 2);
        }
    }

    void clear() override {
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1);
        }
        std::fill(pending_g_last.begin(), pending_g_last.end(), 0.0f);
        pending_pos_last = -1;
        verify_g.clear();
        verify_pos.clear();
        verify_g_rows = 0;
        if (smpl) {
            common_sampler_reset(smpl.get());
        }
        last_process_graph_rebuilt = false;
        last_draft_graph_rebuilt   = false;
    }

    void synchronize() override {
        if (ctx_dft) {
            llama_synchronize(ctx_dft.get());
        }
    }

    size_t ingested_tokens() const override {
        return n_ingest_tokens;
    }

    bool process(const llama_batch & batch_in, llama_seq_id target_seq_id) override {
        last_process_graph_rebuilt = false;
        if (batch_in.n_tokens <= 0 || !batch_in.token || batch_in.embd) {
            return true;
        }

        std::vector<int32_t> rows;
        rows.reserve((size_t) batch_in.n_tokens);
        for (int32_t i = 0; i < batch_in.n_tokens; ++i) {
            if (!batch_in.seq_id) {
                if (target_seq_id == 0) {
                    rows.push_back(i);
                }
            } else if (batch_in.n_seq_id && batch_in.n_seq_id[i] > 0 &&
                    std::find(batch_in.seq_id[i], batch_in.seq_id[i] + batch_in.n_seq_id[i], target_seq_id) !=
                    batch_in.seq_id[i] + batch_in.n_seq_id[i]) {
                rows.push_back(i);
            }
        }
        if (rows.empty()) {
            return true;
        }

        const int32_t n_rows = (int32_t) rows.size();
        features_buf.resize((size_t) n_rows * (size_t) n_embd_enc);

        llama_synchronize(ctx_tgt);
        for (size_t k = 0; k < target_layer_ids.size(); ++k) {
            const int32_t lid = target_layer_ids[k];
            const float * layer = lid < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) lid)
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                LOG_ERR("%s: EAGLE3 target layer %d input not extracted\n", __func__, lid);
                return false;
            }
            for (int32_t r = 0; r < n_rows; ++r) {
                float * dst = features_buf.data() + (size_t) r * (size_t) n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) rows[r] * (size_t) n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        auto * draft   = ctx_dft.get();
        auto * mem_dft = llama_get_memory(draft);
        g_embd_buf.resize((size_t) n_rows * (size_t) n_embd_dec);

        for (int32_t off = 0; off < n_rows; off += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_rows - off);
            const llama_pos base_pos = llama_memory_seq_pos_max(mem_dft, 0) + 1;
            batch_enc.n_tokens = n_chunk;
            std::memcpy(batch_enc.embd,
                    features_buf.data() + (size_t) off * (size_t) n_embd_enc,
                    (size_t) n_chunk * (size_t) n_embd_enc * sizeof(float));
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.pos[j]       = base_pos + j;
                batch_enc.n_seq_id[j]  = 1;
                batch_enc.seq_id[j][0] = 0;
                batch_enc.logits[j]    = 1;
            }
            const int32_t rc = llama_encode(draft, batch_enc);
            if (rc != 0) {
                LOG_ERR("%s: EAGLE3 llama_encode failed rc=%d (n_chunk=%d, offset=%d)\n",
                        __func__, rc, n_chunk, off);
                return false;
            }
            llama_synchronize(draft);
            const float * g_chunk = llama_get_embeddings_nextn(draft);
            if (!g_chunk) {
                LOG_ERR("%s: EAGLE3 encoder produced no output\n", __func__);
                return false;
            }
            std::memcpy(g_embd_buf.data() + (size_t) off * (size_t) n_embd_dec,
                    g_chunk,
                    (size_t) n_chunk * (size_t) n_embd_dec * sizeof(float));
        }

        dec_tokens.clear();
        dec_pos.clear();
        dec_h_buf.clear();
        auto push_dec = [&](llama_token tok, llama_pos pos, const float * g_row) {
            dec_tokens.push_back(tok);
            dec_pos.push_back(pos);
            dec_h_buf.insert(dec_h_buf.end(), g_row, g_row + n_embd_dec);
        };

        const llama_pos first_in_pos = batch_in.pos ? batch_in.pos[rows[0]] : 0;
        if (pending_pos_last >= 0 && pending_pos_last + 1 == first_in_pos) {
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, 0);
            if (pending_pos_last > dft_pos_max) {
                push_dec(batch_in.token[rows[0]], pending_pos_last, pending_g_last.data());
            }
        }
        for (int32_t r = 0; r + 1 < n_rows; ++r) {
            const llama_pos pos_r = batch_in.pos ? batch_in.pos[rows[r]] : (first_in_pos + r);
            push_dec(batch_in.token[rows[r + 1]], pos_r, g_embd_buf.data() + (size_t) r * (size_t) n_embd_dec);
        }

        if (!dec_tokens.empty()) {
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(mem_dft, 0);
            if (dec_pos.front() <= dft_pos_max) {
                llama_memory_seq_rm(mem_dft, 0, dec_pos.front(), -1);
            }
            const int32_t n_dec = (int32_t) dec_tokens.size();
            for (int32_t off = 0; off < n_dec; off += n_ubatch_dft) {
                const int32_t n_chunk = std::min(n_ubatch_dft, n_dec - off);
                common_batch_clear(batch);
                for (int32_t j = 0; j < n_chunk; ++j) {
                    common_batch_add(batch, dec_tokens[off + j], dec_pos[off + j], { 0 }, false);
                }
                const int32_t rc = llama_decode_mtp(draft, batch, dec_h_buf.data() + (size_t) off * (size_t) n_embd_dec);
                if (rc != 0) {
                    LOG_ERR("%s: EAGLE3 decoder catch-up failed rc=%d (n_chunk=%d, pos0=%d)\n",
                            __func__, rc, n_chunk, (int) dec_pos[off]);
                    return false;
                }
            }
        }

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);
        verify_pos.resize((size_t) n_rows);
        for (int32_t r = 0; r < n_rows; ++r) {
            verify_pos[r] = batch_in.pos ? batch_in.pos[rows[r]] : (first_in_pos + r);
        }
        pending_pos_last = verify_pos.back();
        verify_g_rows    = n_rows;
        verify_g.resize((size_t) n_rows * (size_t) n_embd_dec);
        std::memcpy(verify_g.data(), g_embd_buf.data(), row_bytes * (size_t) n_rows);
        std::memcpy(pending_g_last.data(), g_embd_buf.data() + (size_t) (n_rows - 1) * (size_t) n_embd_dec, row_bytes);
        n_ingest_tokens += (size_t) n_rows;
        return true;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & draft_tokens) override {
        GGML_UNUSED(prompt_tgt);
        last_draft_graph_rebuilt = false;
        if (!ctx_dft || pending_pos_last < 0 || params.draft.n_max <= 0) {
            return;
        }
        if (pos0 >= 0 && pending_pos_last != pos0 - 1) {
            LOG_DBG("%s: EAGLE3 pending_pos_last=%d does not match pos0-1=%d; skipping draft\n",
                    __func__, (int) pending_pos_last, (int) (pos0 - 1));
            return;
        }

        auto * draft = ctx_dft.get();
        common_sampler_reset(smpl.get());
        llama_memory_seq_rm(llama_get_memory(draft), 0, pending_pos_last, -1);

        dec_h_buf.assign(pending_g_last.begin(), pending_g_last.end());
        common_batch_clear(batch);
        common_batch_add(batch, id_last, pending_pos_last, { 0 }, true);

        int32_t rc = llama_decode_mtp(draft, batch, dec_h_buf.data());
        if (rc != 0) {
            LOG_ERR("%s: EAGLE3 seed decode failed rc=%d\n", __func__, rc);
            return;
        }

        for (int32_t i = 0; i < params.draft.n_max; ++i) {
            common_sampler_sample(smpl.get(), draft, 0, true);
            const float * prenorm = llama_get_embeddings_nextn_ith(draft, 0);
            const auto * cur_p = common_sampler_get_candidates(smpl.get(), true);
            if (!cur_p || cur_p->size == 0 || cur_p->data[0].p < params.draft.p_min) {
                break;
            }

            const llama_token id = cur_p->data[0].id;
            common_sampler_accept(smpl.get(), id, true);
            draft_tokens.push_back(id);

            if ((int32_t) draft_tokens.size() >= params.draft.n_max || !prenorm) {
                break;
            }

            dec_h_buf.assign(prenorm, prenorm + n_embd_dec);
            common_batch_clear(batch);
            common_batch_add(batch, id, pending_pos_last + (i + 1), { 0 }, true);
            rc = llama_decode_mtp(draft, batch, dec_h_buf.data());
            if (rc != 0) {
                LOG_ERR("%s: EAGLE3 draft decode[%d] failed rc=%d\n", __func__, i, rc);
                break;
            }
        }
    }

    bool wants_zero_accept() const override {
        return true;
    }

    void accept(uint16_t n_accepted) override {
        if (verify_g_rows <= 0) {
            return;
        }
        const int32_t i_g = std::min<int32_t>(n_accepted, verify_g_rows - 1);
        pending_pos_last = verify_pos[i_g];
        std::memcpy(pending_g_last.data(),
                verify_g.data() + (size_t) i_g * (size_t) n_embd_dec,
                (size_t) n_embd_dec * sizeof(float));
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.draft.n_max;
    }

    int32_t n_min(const common_params_speculative & params) const override {
        return params.draft.n_min;
    }
};

bool common_speculative_mtp_step(llama_context * ctx, llama_batch & batch, std::vector<float> & h, llama_token token,
        llama_pos pos, llama_seq_id seq_id, llama_token & best, double & p,
        bool need_prob, bool need_h_next) {
    common_batch_clear(batch);
    common_batch_add(batch, token, pos, { seq_id }, true);
    if (!need_prob) {
        if (llama_decode_mtp_argmax(ctx, batch, h.data(), &best) != 0) {
            LOG_WRN("%s: the MTP draft step at position %d failed\n", __func__, pos);
            return false;
        }
        p = 1.0;
    } else {
        if (llama_decode_mtp(ctx, batch, h.data()) != 0) {
            LOG_WRN("%s: the MTP draft step at position %d failed\n", __func__, pos);
            return false;
        }
        // greedy: the most likely token, and how sure the head is of it
        const float * logits = llama_get_logits_ith(ctx, 0);
        if (logits == nullptr) {
            return false;
        }
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        if (n_vocab <= 0) {
            return false;
        }
        int32_t best_id = 0;
        float   best_v  = logits[0];
        for (int32_t t = 1; t < n_vocab; ++t) {
            if (logits[t] > best_v) {
                best_v  = logits[t];
                best_id = t;
            }
        }
        best = (llama_token) best_id;
        // Single-precision expf accumulated in double; skip the negligible tail (< exp(-25) ≈ 1.4e-11)
        // to avoid redundant transcendental evaluations across large vocabularies.
        double sum = 0.0;
        for (int32_t t = 0; t < n_vocab; ++t) {
            const float d = logits[t] - best_v;
            if (d > -25.0f) {
                sum += (double) std::exp(d);
            }
        }
        p = sum > 0.0 ? 1.0 / sum : 0.0;
    }
    if (need_h_next) {
        const float * h_next = llama_get_embeddings_nextn_ith(ctx, 0);
        if (h_next == nullptr) {
            return false;
        }
        h.assign(h_next, h_next + h.size());
    }
    return true;
}

// MTP: the draft head published with the model (llama_model_params.mtp), run in the target's own context. The
// target's decodes leave the head's cache rows of their tokens and the hidden states of their output rows; a draft
// is the head's steps from the hidden state of the last position the target kept, each step reading the hidden
// state the one before it left. The steps' rows leave the head's cache again before the target verifies them.
struct common_speculative_state_draft_mtp : public common_speculative_state {
    llama_context * ctx;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_dft;
    llama_context * ctx_run;
    bool            is_mem_shared = false;
    llama_batch     batch;
    int32_t         n_embd_h;

    // the hidden states of the output rows of the target's last decode of the sequence, by position
    llama_seq_id           seq_id = 0;
    std::vector<llama_pos> h_pos;
    std::vector<float>     h_rows;

    std::vector<float> h_step; // the hidden state a step reads

    common_speculative_state_draft_mtp(
            enum common_speculative_type type,
            llama_context * ctx,
            std::unique_ptr<llama_context, decltype(&llama_free)> draft_ctx = { nullptr, llama_free })
        : common_speculative_state(type), ctx(ctx), ctx_dft(std::move(draft_ctx)) {
        ctx_run       = ctx_dft ? ctx_dft.get() : ctx;
        is_mem_shared = ctx_dft && llama_get_ctx_other(ctx_dft.get()) == ctx;
        const llama_model * model_run = llama_get_model(ctx_run);
        n_embd_h = llama_model_n_embd_h(model_run);
        batch    = llama_batch_init(1, 0, 1);
        llama_set_embeddings_nextn(ctx, true, /* masked */ true);
        if (ctx_dft) {
            llama_set_embeddings_nextn(ctx_dft.get(), true, /* masked */ true);
        }
    }

    ~common_speculative_state_draft_mtp() override {
        llama_batch_free(batch);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void clear() override {
        h_pos.clear();
        h_rows.clear();
        h_step.clear();
        if (ctx_dft && !is_mem_shared) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1);
        }
        last_draft_graph_rebuilt   = false;
        last_process_graph_rebuilt = false;
    }

    void synchronize() override {
        if (ctx_dft) {
            llama_synchronize(ctx_dft.get());
        }
    }

    bool process(const llama_batch & b, llama_seq_id target_seq_id) override {
        std::vector<int32_t> rows;
        bool has_seq = false;
        for (int32_t i = 0; i < b.n_tokens; ++i) {
            if (b.n_seq_id[i] > 0 && b.seq_id[i][0] == target_seq_id) {
                has_seq = true;
                if (b.logits && b.logits[i]) {
                    rows.push_back(i);
                }
            }
        }
        if (rows.empty()) {
            // a decode of the sequence without outputs (a prompt's earlier batches) moves it past the rows kept
            if (has_seq) {
                h_pos.clear();
            }
            return true;
        }
        seq_id = target_seq_id;
        h_pos.resize(rows.size());
        h_rows.resize(rows.size() * (size_t) n_embd_h);
        for (size_t k = 0; k < rows.size(); ++k) {
            const float * h = llama_get_embeddings_nextn_ith(ctx, rows[k]);
            if (h == nullptr) {
                h_pos.clear();
                return false;
            }
            h_pos[k] = b.pos[rows[k]];
            std::memcpy(h_rows.data() + k * (size_t) n_embd_h, h, (size_t) n_embd_h * sizeof(float));
        }
        return true;
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) override {
        last_draft_graph_rebuilt = false;
        // the target's last kept position: the head's first step reads its hidden state. It is the one before id_last's
        // (pos0), not the prompt's text tokens less one: an image's embeddings move the positions on by the image's
        // n_pos, which the text tokens do not count (and with M-RoPE an image's n_pos is not its token count either)
        const llama_pos pos_last = pos0 - 1;
        const auto it = std::find(h_pos.begin(), h_pos.end(), pos_last);
        if (it == h_pos.end()) {
            return;
        }
        const size_t row = (size_t) std::distance(h_pos.begin(), it);
        h_step.assign(h_rows.begin() + row * n_embd_h, h_rows.begin() + (row + 1) * n_embd_h);

        const float p_min = params.draft.p_min_explicit ? params.draft.p_min : 0.0f;
        const bool track_reuse = common_speculative_graph_reuse_enabled();
        llama_token ple_hist[16];
        size_t ple_hist_len = 0;
        if (!ctx_dft) {
            ple_hist_len = std::min<size_t>(prompt_tgt.size(), 15);
            if (ple_hist_len > 0) {
                std::memcpy(ple_hist, prompt_tgt.data() + (prompt_tgt.size() - ple_hist_len), ple_hist_len * sizeof(llama_token));
            }
            llama_ssd_prefetch_next_tokens(ctx, ple_hist, ple_hist_len, &id_last, 1);
            ple_hist[ple_hist_len++] = id_last;
        }
        llama_token tok = id_last;
        for (int32_t k = 0; k < params.draft.n_max; ++k) {
            // greedy; only compute softmax when an explicit p_min can gate drafting step k + 1.
            // Once step k has run, always keep its token and only use p < p_min to stop step k + 1.
            const bool need_h_next = k + 1 < params.draft.n_max;
            const bool need_prob   = p_min > 0.0f && need_h_next;
            const int32_t n_reused_before = track_reuse ? llama_perf_context(ctx_run).n_reused : 0;
            const uint64_t captures_before = track_reuse ? llama_ssd_backend_graph_captures(ctx_run) : 0;
            // With shared read-only target KV (e.g. Gemma 4 assistant), every draft token queries at pos0.
            const llama_pos step_pos = is_mem_shared ? (pos_last + 1) : (pos_last + 1 + k);
            llama_token best;
            double p = 1.0;
            if (!common_speculative_mtp_step(ctx_run, batch, h_step, tok, step_pos, seq_id, best, p, need_prob, need_h_next)) {
                break;
            }
            if (track_reuse && (llama_perf_context(ctx_run).n_reused == n_reused_before ||
                    llama_ssd_backend_graph_captures(ctx_run) != captures_before)) {
                last_draft_graph_rebuilt = true;
            }
            result.push_back(best);
            if (!ctx_dft) {
                llama_ssd_prefetch_next_tokens(ctx, ple_hist, ple_hist_len, &best, 1);
                if (ple_hist_len == 16) { std::memmove(ple_hist, ple_hist + 1, 15 * sizeof(llama_token)); ple_hist[15] = best; }
                else { ple_hist[ple_hist_len++] = best; }
            }
            tok = best;
            if (need_prob && p < p_min) {
                break;
            }
        }

        // the steps' rows leave the head's cache: the target's verification writes the rows of the tokens it keeps
        if (!is_mem_shared) {
            llama_memory_seq_rm(llama_get_memory(ctx_run), seq_id, pos_last + 1, -1);
        }
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.draft.n_max;
    }

    int32_t n_min(const common_params_speculative & params) const override {
        return params.draft.n_min;
    }
};

// Lightweight O(1)-amortized incremental 4-gram suffix drafter.
// Used either standalone (--spec-type suffix, guarded to fully GPU-homed trunk layers)
// or auto-chained ahead of draft-mtp within its verification and rollback limits.
struct common_speculative_state_suffix : public common_speculative_state {
    llama_context       * ctx_tgt        = nullptr;
    bool                  hybrid_replace = false;
    common_suffix_drafter matcher;

    common_speculative_state_suffix(
            enum common_speculative_type type,
            llama_context * ctx,
            bool hybrid)
        : common_speculative_state(type)
        , ctx_tgt(ctx)
        , hybrid_replace(hybrid) {}

    bool wants_zero_accept() const override {
        return true;
    }

    const common_suffix_drafter * hybrid_suffix() const override {
        return hybrid_replace ? &matcher : nullptr;
    }

    void begin(const llama_tokens & prompt) override {
        static_assert(sizeof(llama_token) == sizeof(int32_t), "llama_token must be 32-bit");
        matcher.begin(prompt.data(), prompt.size());
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) override {
        GGML_UNUSED(pos0);
        last_draft_graph_rebuilt = false;
        const int32_t target_len = params.draft.n_max;
        if (target_len <= 0 || target_len < n_min(params)) {
            return;
        }
        // Standalone suffix pauses automatically whenever any trunk routed expert layer is evicted to SSD.
        if (!hybrid_replace && ctx_tgt != nullptr) {
            llama_ssd_homes_status st {};
            if (llama_ssd_homes_status_get(ctx_tgt, &st) && st.target > 0 && st.held < st.target) {
                return;
            }
        }
        (void) matcher.draft(prompt_tgt.data(), prompt_tgt.size(), id_last, target_len, result);
    }

    void accept(uint16_t n_accepted) override {
        matcher.on_accept(n_accepted);
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.draft.n_max;
    }

    int32_t n_min(const common_params_speculative & params) const override {
        return hybrid_replace ? params.draft.n_min : std::max<int32_t>(1, params.draft.n_min);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_state_ngram_simple : public common_speculative_state {
    common_ngram_simple_config config;

    common_speculative_state_ngram_simple(
            enum common_speculative_type type,
            common_ngram_simple_config config)
        : common_speculative_state(type), config(config) {}

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) override {

        result = common_ngram_simple_draft(config, prompt_tgt, id_last);
        GGML_UNUSED(params);
        GGML_UNUSED(pos0);
    }

    void accept(uint16_t n_accepted) override {
        // noop
        GGML_UNUSED(n_accepted);
    }

    int32_t n_max(const common_params_speculative & /*params*/) const override {
        return config.size_mgram;
    }

    int32_t n_min(const common_params_speculative & /*params*/) const override {
        return config.size_mgram;
    }
};

struct common_speculative_state_ngram_map_k : public common_speculative_state {
    // draft ngram map for speculative decoding without draft model
    common_ngram_map config;

    common_speculative_state_ngram_map_k(
            enum common_speculative_type type,
            common_ngram_map config)
        : common_speculative_state(type), config(std::move(config)) {}

    void begin(const llama_tokens & prompt) override {
        common_ngram_map_begin(config, prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) override {
        common_ngram_map_draft(config, prompt_tgt, id_last, result);
        GGML_UNUSED(params);
        GGML_UNUSED(pos0);
    }

    void accept(uint16_t n_accepted) override {
        common_ngram_map_accept(config, n_accepted);
    }

    int32_t n_max(const common_params_speculative & /*params*/) const override {
        return config.size_value;
    }

    int32_t n_min(const common_params_speculative & /*params*/) const override {
        return config.size_value;
    }
};

struct common_speculative_state_ngram_mod : public common_speculative_state {
    common_ngram_mod & mod;

    // the last position in the prompt that was added to the ngram container
    size_t i_last = 0;

    // length of the last drafted n‑gram (number of tokens returned by draft)
    size_t n_draft_last = 0;

    // consecutive accept rounds with low acceptance fraction (< 0.5)
    int n_low = 0;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    common_speculative_state_ngram_mod(enum common_speculative_type type, common_ngram_mod & mod)
        : common_speculative_state(type), mod(mod), verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));
    }

    void begin(const llama_tokens & prompt) override {
        i_last = 0;

        n_draft_last = 0;

        const size_t n = mod.get_n();

        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        LOG_INF("%s: ngram_mod occupancy = %zu/%zu (%.2f)\n", __func__, mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            LOG_WRN("%s: ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", __func__, f, f_thold);

            mod.reset();
        }
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) override {
        GGML_UNUSED(pos0);

        const auto & sparams = params.ngram_mod;

        n_draft_last = 0;

        const size_t cur_len = prompt_tgt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (i_last + 32 < cur_len) {
            for (size_t i = i_last; i < cur_len - n; ++i) {
                mod.add(prompt_tgt.data() + i);
            }

            i_last = cur_len - n;
        }

        result.resize(n + sparams.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt_tgt[cur_len - n + 1 + i];
        }
        result[n - 1] = id_last;

        for (int i = 0; i < sparams.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < sparams.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n‑gram for later acceptance analysis
        n_draft_last = result.size();
    }

    void accept(uint16_t n_accepted) override {
        if (verbose) {
            LOG_INF("%s: accepted %d tokens from %zu drafted tokens\n", __func__, n_accepted, n_draft_last);
        }

        // compute acceptance fraction if we have a recorded draft length
        if (n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)n_draft_last;
            if (f_acc < 0.5) {
                n_low++;
                if (n_low >= 3) {
                    LOG_WRN("%s: low acceptance streak (%d) – resetting ngram_mod\n", __func__, n_low);

                    mod.reset();
                    n_low = 0;
                    i_last = 0;
                }
            } else {
                n_low = 0;
            }
        }
    }

    int32_t n_max(const common_params_speculative & params) const override {
        return params.ngram_mod.n_max;
    }

    int32_t n_min(const common_params_speculative & params) const override {
        return params.ngram_mod.n_min;
    }
};

struct common_speculative_state_ngram_cache : public common_speculative_state {
    uint16_t n_draft;
    bool save_dynamic;
    bool save_static;

    common_ngram_cache ngram_cache_context;
    common_ngram_cache ngram_cache_dynamic;
    common_ngram_cache ngram_cache_static;

    size_t cache_size = 0; // number of tokens in n-gram cache

    common_speculative_state_ngram_cache(
            const enum common_speculative_type type,
            const std::string & path_static,
            const std::string & path_dynamic,
            uint16_t            n_draft,
            bool                save_dynamic,
            bool                save_static)
        : common_speculative_state(type)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        if (!path_static.empty()) {
            try {
                ngram_cache_static = common_ngram_cache_load(path_static);
            } catch (...) {
                LOG_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);
            } catch (...) {
                LOG_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
    }

    void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_pos pos0,
            llama_tokens & result) override {
        GGML_UNUSED(params);
        GGML_UNUSED(pos0);

        if (cache_size < prompt_tgt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt_tgt.size() + 1 - cache_size);
            for (size_t j = cache_size; j < prompt_tgt.size(); ++j) {
                tokens_new.push_back(prompt_tgt[j]);
            }
            tokens_new.push_back(id_last); // add the last token

            // Update context ngram cache with new prompt_tgt:
            common_ngram_cache_update(ngram_cache_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            cache_size = prompt_tgt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt_tgt.size() + 1);
        for (size_t j = 0; j < prompt_tgt.size(); ++j) {
            inp.push_back(prompt_tgt[j]);
        }
        inp.push_back(id_last);

        result.push_back(id_last);

        common_ngram_cache_draft(inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                ngram_cache_context,
                ngram_cache_dynamic,
                ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    void accept(uint16_t n_accepted) override {
        // TODO: noop
        GGML_UNUSED(n_accepted);
    }

    int32_t n_max(const common_params_speculative & /*params*/) const override {
        return n_draft;
    }

    int32_t n_min(const common_params_speculative & /*params*/) const override {
        return 0;
    }
};

struct common_speculative {
    std::vector<std::shared_ptr<common_speculative_state>> impls; // list of implementations to use and their states

    common_speculative_state * curr_impl = nullptr; // current implementation in use (for stats)
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_state_ngram_cache create_state_ngram_cache(
        const std::string & path_static, const std::string & path_dynamic,
        const common_speculative_config & config) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_state_ngram_cache state(config.type, path_static, path_dynamic, n_draft, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str() {
    std::string result;
    for (size_t i = 0; i < common_speculative_types.size(); i++) {
        if (i > 0) {
            result += ", ";
        }
        result += common_speculative_type_to_str(common_speculative_types[i]);
    }
    return result;
}

std::string common_speculative_type_to_str(enum common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT:         return "draft";
        case COMMON_SPECULATIVE_TYPE_EAGLE3:        return "eagle3";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram_simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram_map_k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram_map_k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram_mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram_cache";
        case COMMON_SPECULATIVE_TYPE_SUFFIX:        return "suffix";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft_mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2: return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        default:                                    return "unknown";
    }
}

enum common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

enum common_speculative_type common_speculative_paired_type(const llama_model * model_dft) {
    if (!model_dft || llama_model_dflash_block_size(model_dft) == 0) {
        return COMMON_SPECULATIVE_TYPE_NONE;
    }
    if (llama_model_dflash_is_dspark(model_dft)) {
        return COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    }
    if (llama_model_dflash_selector_top_k(model_dft) > 0) {
        return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    }
    return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
}

bool common_speculative_is_paired(enum common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
           type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
}

bool common_speculative_has_paired(const common_speculative * spec) {
    if (!spec) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (common_speculative_is_paired(impl->type)) {
            return true;
        }
    }
    return false;
}

static bool common_speculative_type_is_adaptive(enum common_speculative_type type) {
    return type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || common_speculative_is_paired(type);
}

bool common_speculative_has_adaptive(const common_speculative * spec) {
    if (!spec) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (common_speculative_type_is_adaptive(impl->type)) {
            return true;
        }
    }
    return false;
}

bool common_speculative_curr_is_adaptive(const common_speculative * spec) {
    return spec && spec->curr_impl && common_speculative_type_is_adaptive(spec->curr_impl->type);
}

bool common_speculative_last_graph_rebuilt(const common_speculative * spec) {
    if (!spec) {
        return false;
    }
    if (spec->curr_impl && spec->curr_impl->last_draft_graph_rebuilt) {
        return true;
    }
    return common_speculative_last_process_graph_rebuilt(spec);
}

bool common_speculative_last_paired_draft_graph_rebuilt(const common_speculative * spec) {
    if (!spec) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (common_speculative_is_paired(impl->type)) {
            return impl->last_draft_graph_rebuilt;
        }
    }
    return false;
}

bool common_speculative_last_process_graph_rebuilt(const common_speculative * spec) {
    if (!spec) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (common_speculative_type_is_adaptive(impl->type) && impl->last_process_graph_rebuilt) {
            return true;
        }
    }
    return false;
}

llama_context_params common_speculative_paired_context(
        llama_context_params cparams,
        llama_context      * target) {
    cparams.n_seq_max = std::max<uint32_t>(1u, cparams.n_seq_max);
    cparams.ctx_other = target;
    cparams.ssd_options = nullptr;
    if (cparams.n_ctx == 0) {
        cparams.n_ctx = llama_n_ctx_seq(target);
    }
    if (cparams.n_ubatch == 0 || cparams.n_ubatch > cparams.n_ctx) {
        cparams.n_ubatch = std::min<uint32_t>(cparams.n_ctx, 512);
    }
    cparams.n_batch = std::min<uint32_t>(cparams.n_ctx, std::max<uint32_t>(cparams.n_batch, cparams.n_ubatch));
    return cparams;
}

static std::string common_speculative_model_arch(const llama_model * model) {
    if (!model) {
        return {};
    }
    char buf[64] = {};
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return {};
    }
    return std::string(buf);
}

// initialization of the speculative decoding system
//
static common_speculative * common_speculative_init_impl(
        common_params_speculative & params,
        llama_context             * ctx_tgt,
        common_speculative        * shared_paired_owner) {
    const common_speculative_type paired_type = common_speculative_paired_type(params.draft.model);
    const bool is_paired_model           = paired_type != COMMON_SPECULATIVE_TYPE_NONE;
    const bool want_paired               = common_speculative_is_paired(params.type);
    const std::string draft_arch         = common_speculative_model_arch(params.draft.model);
    const bool is_eagle3_model           = draft_arch == "eagle3";
    const bool is_gemma4_assistant_model = draft_arch == "gemma4-assistant";
    const llama_model * model_tgt        = ctx_tgt ? llama_get_model(ctx_tgt) : nullptr;

    if (want_paired) {
        if (!params.draft.model || !is_paired_model) {
            LOG_ERR("%s: %s requires a matching DFlash/DFlash2/DSpark draft GGUF\n",
                    __func__, common_speculative_type_to_str(params.type).c_str());
            return nullptr;
        }
        if ((params.type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK &&
                    paired_type != COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) ||
                (params.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 &&
                    paired_type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)) {
            LOG_ERR("%s: --spec-type %s does not match draft model variant (%s)\n",
                    __func__,
                    common_speculative_type_to_str(params.type).c_str(),
                    common_speculative_type_to_str(paired_type).c_str());
            return nullptr;
        }
    }

    if (is_paired_model) {
        char target_arch[64] = {};
        if (model_tgt) {
            llama_model_meta_val_str(model_tgt, "general.architecture", target_arch, sizeof(target_arch));
        }
        if (std::strcmp(target_arch, "qwen4exp") != 0 &&
                std::strcmp(target_arch, "muse-glimmer") != 0 &&
                std::strcmp(target_arch, "deepseek4") != 0 &&
                std::strcmp(target_arch, "deepseek41") != 0) {
            LOG_ERR("%s: %s is not supported for target architecture '%s'\n",
                    __func__, common_speculative_type_to_str(paired_type).c_str(), target_arch);
            return nullptr;
        }
        // Validate paired draft geometry, tap layers, vocabulary, and variant prerequisites
        // before creating a draft context so incompatible drafts fail once without touching
        // target device memory.
        const auto * draft_model  = params.draft.model;
        const auto * target_vocab = model_tgt ? llama_model_get_vocab(model_tgt) : nullptr;
        const auto * draft_vocab  = draft_model ? llama_model_get_vocab(draft_model) : nullptr;
        const uint32_t tap_count  = draft_model ? llama_model_target_layer_ids_n(draft_model) : 0;
        const int32_t * tap_ids   = draft_model ? llama_model_target_layer_ids(draft_model) : nullptr;
        if (!model_tgt || !draft_model || !target_vocab || !draft_vocab ||
                llama_model_n_embd(draft_model) != llama_model_n_embd(model_tgt) ||
                !tap_ids || tap_count == 0 ||
                llama_vocab_n_tokens(target_vocab) != llama_vocab_n_tokens(draft_vocab) ||
                !common_speculative_are_compatible(model_tgt, draft_model)) {
            LOG_ERR("%s: DFlash draft geometry or vocabulary does not match the target\n", __func__);
            return nullptr;
        }
        const bool has_final_tap = std::strcmp(target_arch, "qwen4exp") == 0 ||
                std::strcmp(target_arch, "deepseek4") == 0 ||
                std::strcmp(target_arch, "deepseek41") == 0;
        const int32_t last_tap = llama_model_n_layer(model_tgt) - (has_final_tap ? 0 : 1);
        for (uint32_t i = 0; i < tap_count; ++i) {
            if (tap_ids[i] < 0 || tap_ids[i] > last_tap) {
                LOG_ERR("%s: DFlash target layer is outside the target model's captured inputs\n", __func__);
                return nullptr;
            }
        }
        if (paired_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK &&
                llama_model_dspark_has_markov_context(draft_model)) {
            LOG_ERR("%s: DSpark models with markov context (has_markov_context) are not yet supported\n", __func__);
            return nullptr;
        }
        if (paired_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK &&
                !llama_model_dspark_has_confidence(draft_model) &&
                params.draft.p_min_explicit && params.draft.p_min > 0.0f) {
            LOG_ERR("%s: DSpark draft has no confidence head: please set --spec-draft-p-min 0\n", __func__);
            return nullptr;
        }
        const llama_token mask = llama_vocab_mask(draft_vocab);
        if (mask < 0 || mask >= llama_vocab_n_tokens(draft_vocab)) {
            LOG_ERR("%s: DFlash draft requires the matching mask token\n", __func__);
            return nullptr;
        }
    }

    if (params.type == COMMON_SPECULATIVE_TYPE_EAGLE3 && !is_eagle3_model) {
        LOG_ERR("%s: eagle3 requires an eagle3 draft GGUF (got '%s')\n", __func__, draft_arch.c_str());
        return nullptr;
    }

    if (is_gemma4_assistant_model) {
        const std::string target_arch = common_speculative_model_arch(model_tgt);
        if (!ctx_tgt || !model_tgt || target_arch != "gemma4" || llama_model_n_layer(model_tgt) < 2 ||
                llama_get_memory(ctx_tgt) == nullptr) {
            LOG_ERR("%s: gemma4-assistant requires a gemma4 target context with initialized ISWA KV memory\n", __func__);
            return nullptr;
        }
        if (llama_model_n_embd_out(params.draft.model) != llama_model_n_embd_out(model_tgt) ||
                llama_vocab_n_tokens(llama_model_get_vocab(params.draft.model)) !=
                llama_vocab_n_tokens(llama_model_get_vocab(model_tgt))) {
            LOG_ERR("%s: gemma4-assistant hidden width or vocabulary size does not match target\n", __func__);
            return nullptr;
        }
    }

    if (is_eagle3_model) {
        const int32_t * ids   = llama_model_target_layer_ids(params.draft.model);
        const uint32_t  ids_n = llama_model_target_layer_ids_n(params.draft.model);
        const int32_t   n_embd_tgt  = model_tgt ? llama_model_n_embd(model_tgt) : 0;
        const int32_t   n_layer_tgt = model_tgt ? llama_model_n_layer(model_tgt) : 0;
        bool ok = ctx_tgt != nullptr && model_tgt != nullptr && ids != nullptr && ids_n == 3 && n_embd_tgt > 0 &&
                (int64_t) llama_model_n_embd_inp_enc(params.draft.model) == (int64_t) ids_n * (int64_t) n_embd_tgt &&
                common_speculative_are_compatible(model_tgt, params.draft.model);
        for (uint32_t k = 0; ok && k < ids_n; ++k) {
            ok = ids[k] >= 0 && ids[k] <= n_layer_tgt;
        }
        if (!ok) {
            LOG_ERR("%s: eagle3 draft model is incompatible with the target model\n", __func__);
            return nullptr;
        }
    }

    const bool reuse_paired = shared_paired_owner != nullptr && is_paired_model;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_dft(nullptr, llama_free);
    if (!reuse_paired && params.draft.model) {
        if (is_paired_model || is_eagle3_model) {
            const auto cparams = common_speculative_paired_context(params.draft.cparams, ctx_tgt);
            ctx_dft.reset(llama_init_from_model(params.draft.model, cparams));
            if (!ctx_dft) {
                LOG_ERR("%s: failed to create %s draft context\n",
                        __func__, is_eagle3_model ? "eagle3" : "paired");
                return nullptr;
            }
        } else if (is_gemma4_assistant_model) {
            auto cparams = params.draft.cparams;
            cparams.ctx_other   = ctx_tgt;
            cparams.ssd_options = nullptr;
            cparams.n_seq_max   = llama_n_seq_max(ctx_tgt);
            if (cparams.n_ctx == 0) {
                cparams.n_ctx = llama_n_ctx_seq(ctx_tgt);
            }
            if (cparams.n_ubatch == 0 || cparams.n_ubatch > cparams.n_ctx) {
                cparams.n_ubatch = std::min<uint32_t>(cparams.n_ctx, 512);
            }
            cparams.n_batch = std::max<uint32_t>(cparams.n_batch, cparams.n_ubatch);
            ctx_dft.reset(llama_init_from_model(params.draft.model, cparams));
            if (!ctx_dft) {
                LOG_ERR("%s: failed to create gemma4-assistant draft context\n", __func__);
                return nullptr;
            }
        } else {
            auto cparams = params.draft.cparams;
            cparams.ctx_other = ctx_tgt;
            ctx_dft.reset(llama_init_from_model(params.draft.model, cparams));
            if (!ctx_dft) {
                LOG_ERR("%s", "failed to create draft context\n");
                return nullptr;
            }
        }
    }

    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        bool has_draft = (params.draft.model != nullptr || !params.draft.mparams.path.empty()) &&
                !is_eagle3_model && !is_gemma4_assistant_model;
        bool has_draft_eagle3 = is_eagle3_model && ctx_dft != nullptr;

        bool has_ngram_cache   = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);
        bool has_ngram_simple  = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        bool has_ngram_map_k   = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        bool has_ngram_map_k4v = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        bool has_ngram_mod     = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        bool has_suffix        = (params.type == COMMON_SPECULATIVE_TYPE_SUFFIX);
        bool has_draft_mtp     = (params.type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP) ||
                (is_gemma4_assistant_model && ctx_dft != nullptr);

        // In a more complex implementation we could use the same implementation but with different parameters.
        // This was initially used in PR-18471 but removed to simplify the code.
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            auto & sparams = params.ngram_mod;

            if (!sparams.obj) {
                sparams.obj = std::make_shared<common_ngram_mod>(sparams.n_match, 4*1024*1024);

                LOG_INF("%s: initialized ngram_mod with n_match=%d, size=%zu (%.3f MB)\n", __func__,
                        sparams.n_match, sparams.obj->size(), (float)(sparams.obj->size_bytes())/1024/1024);

                if (sparams.n_match < 16) {
                    LOG_WRN("%s: ngram_mod n_match=%d is too small - poor quality is possible, "
                            "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", __func__, sparams.n_match);
                }
            }

            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_suffix) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_SUFFIX, params));
        }
        if (has_draft_mtp) {
            if (is_gemma4_assistant_model && ctx_dft != nullptr) {
                configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
            } else if (llama_model_has_mtp(llama_get_model(ctx_tgt))) {
                configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
            } else {
                LOG_WRN("%s: the model has no MTP head to draft with\n", __func__);
            }
        }
        if (has_draft) {
            configs.push_back(common_speculative_config(
                    is_paired_model ? paired_type : COMMON_SPECULATIVE_TYPE_DRAFT, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_EAGLE3, params));
        }
    }

    std::vector<std::shared_ptr<common_speculative_state>> impls = {};

    for (const common_speculative_config & config : configs) {
        LOG_DBG("%s: adding implementation %s\n", __func__, common_speculative_type_to_str(config.type).c_str());
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT: {
                const bool use_ckpt = common_context_can_seq_rm(ctx_dft.get()) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                impls.push_back(std::make_unique<common_speculative_state_draft>(config.type,
                    /* .ctx_tgt      = */ ctx_tgt,
                    /* .ctx_dft      = */ ctx_dft.release(),
                    /* .replacements = */ params.draft.replacements,
                    /* .use_ckpt     = */ use_ckpt
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                if (reuse_paired) {
                    std::shared_ptr<common_speculative_state> shared_impl;
                    for (const auto & owner_impl : shared_paired_owner->impls) {
                        if (common_speculative_is_paired(owner_impl->type)) {
                            shared_impl = owner_impl;
                            break;
                        }
                    }
                    if (!shared_impl) {
                        LOG_ERR("%s: shared_paired_owner has no paired drafter implementation\n", __func__);
                        return nullptr;
                    }
                    impls.push_back(std::move(shared_impl));
                    break;
                }
                const int32_t selector_top_k = (int32_t) llama_model_dflash_selector_top_k(params.draft.model);
                try {
                    impls.push_back(std::make_shared<common_speculative_state_dflash>(
                            ctx_tgt, std::move(ctx_dft), selector_top_k, config.type, params.draft));
                    LOG_INF("%s: initialized native %s (block_limit=%d)\n",
                            __func__,
                            common_speculative_type_to_str(config.type).c_str(),
                            impls.back()->n_max(params));
                } catch (const std::exception & err) {
                    LOG_ERR("%s: %s\n", __func__, err.what());
                    return nullptr;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_EAGLE3: {
                try {
                    impls.push_back(std::make_unique<common_speculative_state_eagle3>(
                            config.type, ctx_tgt, std::move(ctx_dft)));
                    LOG_INF("%s: initialized native eagle3 draft driver\n", __func__);
                } catch (const std::exception & err) {
                    LOG_ERR("%s: %s\n", __func__, err.what());
                    return nullptr;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_SUFFIX: {
                impls.push_back(std::make_unique<common_speculative_state_suffix>(
                    config.type, ctx_tgt, /*hybrid=*/false));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                if (is_gemma4_assistant_model && ctx_dft != nullptr) {
                    impls.push_back(std::make_unique<common_speculative_state_draft_mtp>(
                            config.type, ctx_tgt, std::move(ctx_dft)));
                    LOG_INF("%s: initialized external draft-mtp driver (gemma4-assistant)\n", __func__);
                } else {
                    // Try a matching suffix before paying for MTP draft steps.
                    impls.push_back(std::make_unique<common_speculative_state_suffix>(
                        COMMON_SPECULATIVE_TYPE_SUFFIX, ctx_tgt, /*hybrid=*/true));
                    impls.push_back(std::make_unique<common_speculative_state_draft_mtp>(config.type, ctx_tgt));
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_state_ngram_simple>(
                    /* .type  = */ config.type,
                    /* .state = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(std::make_unique<common_speculative_state_ngram_map_k>(
                    (config.type),
                    get_common_ngram_map(config.type, config.params.ngram_map_k)
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                GGML_ASSERT(config.params.ngram_mod.obj);
                impls.push_back(std::make_unique<common_speculative_state_ngram_mod>(config.type, *config.params.ngram_mod.obj));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(params.ngram_cache.lookup_cache_static, params.ngram_cache.lookup_cache_dynamic, config);
                impls.push_back(std::make_unique<common_speculative_state_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        LOG_WRN("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .impls     = */ std::move(impls),
        /* .curr_impl = */ nullptr,
    };

    return result;
}

common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt) {
    return common_speculative_init_impl(params, ctx_tgt, nullptr);
}

common_speculative * common_speculative_init_shared_paired(
        common_params_speculative & params,
        llama_context             * ctx_tgt,
        common_speculative        * shared_paired_owner) {
    return common_speculative_init_impl(params, ctx_tgt, shared_paired_owner);
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

void common_speculative_begin(common_speculative * spec, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_clear(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->clear();
    }
}

void common_speculative_clear_seq(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->clear_seq(seq_id);
    }
}

bool common_speculative_process_batch(
        common_speculative * spec,
        const llama_batch & batch) {
    if (spec == nullptr) {
        return true;
    }

    for (auto & impl : spec->impls) {
        if (!impl->process_batch(batch)) {
            return false;
        }
    }
    return true;
}

bool common_speculative_process_non_paired(
        common_speculative * spec,
        const llama_batch & batch,
        llama_seq_id target_seq_id) {
    if (spec == nullptr) {
        return true;
    }

    bool result = true;
    for (auto & impl : spec->impls) {
        if (!common_speculative_is_paired(impl->type)) {
            result = result && impl->process(batch, target_seq_id);
        }
    }
    return result;
}

llama_tokens common_speculative_draft_non_paired(
        common_speculative * spec,
        const common_params_speculative & params,
        const llama_tokens & prompt_tgt,
        llama_token id_last,
        common_speculative_adapt * adapt,
        int32_t n_draft_cap,
        int * adapt_len,
        llama_pos pos0,
        int * out_paired_len,
        int32_t * out_paired_n_min,
        bool * out_try_paired) {
    llama_tokens result;
    if (adapt_len)        { *adapt_len        = -1; }
    if (out_paired_len)   { *out_paired_len   = 0; }
    if (out_paired_n_min) { *out_paired_n_min = 0; }
    if (out_try_paired)   { *out_try_paired   = false; }
    if (spec == nullptr) {
        return result;
    }

    if (pos0 < 0) {
        pos0 = (llama_pos) prompt_tgt.size();
    }

    spec->curr_impl = nullptr;

    for (auto & impl : spec->impls) {
        if (common_speculative_is_paired(impl->type)) {
            int32_t impl_max = impl->n_max(params);
            if (n_draft_cap >= 0) {
                impl_max = std::min(impl_max, n_draft_cap);
            }
            const int32_t impl_min = impl->n_min(params);
            const bool is_adaptive = adapt != nullptr && common_speculative_type_is_adaptive(impl->type);
            int target_len = impl_max;
            if (is_adaptive) {
                const int32_t adapt_min = std::min(impl_min, impl_max);
                target_len = impl_max > 0 ? adapt->choose(adapt_min, impl_max) : 0;
                if (adapt_len) {
                    *adapt_len = target_len;
                }
            }
            if (target_len > 0 && target_len >= impl_min) {
                if (out_paired_len)   { *out_paired_len   = target_len; }
                if (out_paired_n_min) { *out_paired_n_min = impl_min; }
                if (out_try_paired)   { *out_try_paired   = true; }
            }
            return result;
        }

        common_params_speculative impl_params = params;
        const bool is_adaptive = adapt != nullptr && common_speculative_type_is_adaptive(impl->type);
        int chosen_len = -1;

        if (is_adaptive) {
            int32_t impl_max = impl->n_max(params);
            if (n_draft_cap >= 0) {
                impl_max = std::min(impl_max, n_draft_cap);
            }
            const int32_t impl_min = std::min(impl->n_min(params), impl_max);
            chosen_len = impl_max > 0 ? adapt->choose(impl_min, impl_max) : 0;
            if (adapt_len) {
                *adapt_len = chosen_len;
            }
            if (chosen_len <= 0) {
                continue;
            }
            impl_params.draft.n_max = chosen_len;
        } else if (const auto * suffix = impl->hybrid_suffix()) {
            int32_t impl_max = impl->n_max(params);
            if (n_draft_cap >= 0) {
                impl_max = std::min(impl_max, n_draft_cap);
            }
            const int32_t impl_min = std::min(impl->n_min(params), impl_max);
            int target_len = impl_max;
            if (adapt != nullptr) {
                if (adapt->is_probing(impl_min, impl_max)) {
                    continue;
                }
                target_len = adapt->best_suffix(impl_min, impl_max, suffix->hybrid_acceptance());
            }
            if (target_len <= 0) {
                continue;
            }
            impl_params.draft.n_max = target_len;
        } else if (impl->type == COMMON_SPECULATIVE_TYPE_SUFFIX) {
            int32_t target_len = impl->n_max(params);
            if (n_draft_cap >= 0) {
                target_len = std::min(target_len, n_draft_cap);
            }
            if (target_len <= 0 || target_len < impl->n_min(params)) {
                continue;
            }
            impl_params.draft.n_max = target_len;
        } else if (n_draft_cap >= 0) {
            if (impl->type == COMMON_SPECULATIVE_TYPE_EAGLE3) {
                impl_params.draft.n_max = std::min(impl_params.draft.n_max, n_draft_cap);
            }
            if (impl->n_min(impl_params) > n_draft_cap) {
                continue;
            }
        }

        const int64_t t_start_us = ggml_time_us();
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(impl_params, prompt_tgt, id_last, pos0, result);
            impl->n_call_draft++;
        }
        const double impl_draft_ms = (ggml_time_us() - t_start_us) / 1e3;

        const int n_min = impl->n_min(impl_params);
        if (!result.empty() && (int) result.size() < n_min) {
            result.clear();
        }

        if (!result.empty()) {
            spec->curr_impl = impl.get();
            impl->n_gen_drafts++;
            impl->n_gen_tokens += result.size();
            if (adapt && !is_adaptive) {
                adapt->interrupt();
            }
            return result;
        }

        if (is_adaptive && chosen_len > 0) {
            adapt->on_empty(chosen_len, impl_draft_ms, impl->last_draft_graph_rebuilt);
        }
    }

    return result;
}

void common_speculative_select_paired_impl(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        if (common_speculative_is_paired(impl->type)) {
            spec->curr_impl = impl.get();
            return;
        }
    }
}

std::vector<llama_tokens> common_speculative_draft_batch(
                     common_speculative * spec,
        const common_params_speculative & params,
        const std::vector<common_speculative_batch_req> & reqs) {
    std::vector<llama_tokens> out(reqs.size());
    if (spec == nullptr || reqs.empty()) {
        return out;
    }

    for (auto & impl : spec->impls) {
        if (impl->draft_batch(params, reqs, out)) {
            return out;
        }
    }
    return out;
}

bool common_speculative_process(
        common_speculative * spec,
        const llama_batch & batch,
        llama_seq_id target_seq_id) {
    if (spec == nullptr) {
        return true;
    }

    bool result = true;
    for (auto & impl : spec->impls) {
        result = result && impl->process(batch, target_seq_id);
    }
    return result;
}

void common_speculative_synchronize(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->synchronize();
    }
}

size_t common_speculative_paired_ingested_tokens(const common_speculative * spec) {
    if (spec == nullptr) {
        return 0;
    }

    size_t total = 0;
    for (const auto & impl : spec->impls) {
        if (common_speculative_is_paired(impl->type)) {
            total += impl->ingested_tokens();
        }
    }
    return total;
}

llama_tokens common_speculative_draft(
        common_speculative * spec,
        const common_params_speculative & params,
        const llama_tokens & prompt_tgt, // specified in target model vocab
        llama_token id_last,
        common_speculative_adapt * adapt,
        int32_t n_draft_cap,
        int * adapt_len,
        llama_pos pos0) {
    llama_tokens result;

    if (pos0 < 0) {
        pos0 = (llama_pos) prompt_tgt.size(); // a text prompt's positions are its tokens'
    }

    spec->curr_impl = nullptr; // reset current implementation
    if (adapt_len) {
        *adapt_len = -1;
    }

    for (auto & impl : spec->impls) {
        common_params_speculative impl_params = params;
        const bool is_adaptive = adapt != nullptr && common_speculative_type_is_adaptive(impl->type);
        int chosen_len = -1;

        if (is_adaptive) {
            int32_t impl_max = impl->n_max(params);
            if (n_draft_cap >= 0) {
                impl_max = std::min(impl_max, n_draft_cap);
            }
            const int32_t impl_min = std::min(impl->n_min(params), impl_max);
            chosen_len = impl_max > 0 ? adapt->choose(impl_min, impl_max) : 0;
            if (adapt_len) {
                *adapt_len = chosen_len;
            }
            if (chosen_len <= 0) {
                continue;
            }
            impl_params.draft.n_max = chosen_len;
        } else if (const auto * suffix = impl->hybrid_suffix()) {
            int32_t impl_max = impl->n_max(params);
            if (n_draft_cap >= 0) {
                impl_max = std::min(impl_max, n_draft_cap);
            }
            const int32_t impl_min = std::min(impl->n_min(params), impl_max);
            int target_len = impl_max;
            if (adapt != nullptr) {
                // Never interrupt or starve spec_adapt warm-up or periodic re-probe bursts.
                if (adapt->is_probing(impl_min, impl_max)) {
                    continue;
                }
                target_len = adapt->best_suffix(impl_min, impl_max, suffix->hybrid_acceptance());
            }
            if (target_len <= 0) {
                continue;
            }
            impl_params.draft.n_max = target_len;
        } else if (impl->type == COMMON_SPECULATIVE_TYPE_SUFFIX) {
            int32_t target_len = impl->n_max(params);
            if (n_draft_cap >= 0) {
                target_len = std::min(target_len, n_draft_cap);
            }
            if (target_len <= 0 || target_len < impl->n_min(params)) {
                continue;
            }
            impl_params.draft.n_max = target_len;
        } else if (n_draft_cap >= 0) {
            if (impl->type == COMMON_SPECULATIVE_TYPE_EAGLE3) {
                impl_params.draft.n_max = std::min(impl_params.draft.n_max, n_draft_cap);
            }
            if (impl->n_min(impl_params) > n_draft_cap) {
                continue;
            }
        }

        const int64_t t_start_us = ggml_time_us();
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(impl_params, prompt_tgt, id_last, pos0, result);
            impl->n_call_draft++;
        }
        const double impl_draft_ms = (ggml_time_us() - t_start_us) / 1e3;

        {
            const int n_min = impl->n_min(impl_params);

            if (!result.empty() && (int) result.size() < n_min) {
                LOG_DBG("%s: ignoring small draft: %d < %d\n", __func__, (int) result.size(), n_min);
                result.clear();
            }
        }

        if (!result.empty()) {
            LOG_DBG("%s: called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n", __func__,
                    common_speculative_type_to_str(impl.get()->type).c_str(), prompt_tgt.size(),
                    impl.get()->n_call_draft, result.size());

            spec->curr_impl = impl.get(); // set current implementation for stats
            impl->n_gen_drafts++;
            impl->n_gen_tokens += result.size();
            if (adapt && !is_adaptive) {
                adapt->interrupt();
            }

            break; // we have a draft, so break out of the loop and return it.
        }

        if (is_adaptive && chosen_len > 0) {
            adapt->on_empty(chosen_len, impl_draft_ms, impl->last_draft_graph_rebuilt);
        }
    }

    return result;
}

void common_speculative_accept(common_speculative * spec, uint16_t n_accepted) {
    if (spec == nullptr) {
        return;
    }

    common_speculative_state * impl = spec->curr_impl;
    if (n_accepted == 0) {
        if (impl && impl->wants_zero_accept()) {
            common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
            impl->accept(0);
            impl->n_call_accept++;
        }
        return;
    }

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        impl->n_acc_drafts++;
        impl->n_acc_tokens += n_accepted;

        impl->accept(n_accepted);
        impl->n_call_accept++;
    }
}

int32_t common_speculative_n_max(const common_speculative * spec, const common_params_speculative & params) {
    if (spec == nullptr) {
        return 0;
    }

    int32_t n_max = 0;
    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, impl->n_max(params));
    }

    return n_max;
}

int32_t common_speculative_n_min(const common_speculative * spec, const common_params_speculative & params) {
    if (spec == nullptr || spec->impls.empty()) {
        return 0;
    }

    int32_t n_min = spec->impls.front()->n_min(params);
    for (size_t i = 1; i < spec->impls.size(); ++i) {
        n_min = std::min(n_min, spec->impls[i]->n_min(params));
    }

    return n_min;
}

int32_t common_speculative_curr_n_min(const common_speculative * spec, const common_params_speculative & params) {
    if (spec == nullptr || spec->curr_impl == nullptr) {
        return 0;
    }

    return spec->curr_impl->n_min(params);
}

static void common_speculative_adapt_add(
        common_speculative_adapt & a, int n, double ms, double tokens, bool graph_rebuilt, double verify_ms = 0.0) {
    const bool same_len = n == a.last;
    a.last = n;
    if (n < 0) {
        a.rebuild_skips = 0;
        return;
    }
    if (a.t_len.size() <= size_t(n)) {
        a.t_len.resize(n + 1, 0.0);
        a.verify_len.resize(n + 1, 0.0);
        a.n_len.resize(n + 1, 0.0);
        a.c_len.resize(n + 1, 0);
        a.cn_len.resize(n + 1, 0);
    }

    // Acceptance (tokens produced per step) is unaffected by length-switch or graph-rebuild latency,
    // so update n_len on every step (including step 0 of a burst) for full statistical power under temp > 0.
    // Use a smoother steady-state EWMA floor (token_rate) than timing (rate) so high-variance Bernoulli/geometric
    // acceptance streams do not transiently dip below zero-variance plain decode and get stuck waiting for re-probes.
    if (tokens > 0.0) {
        const double wn = std::max(common_speculative_adapt::token_rate, 1.0 / ++a.cn_len[n]);
        a.n_len[n] += wn * (tokens - a.n_len[n]);
    }

    if (!same_len) {
        a.rebuild_skips = 0;
        return;
    }
    if (graph_rebuilt) {
        if (a.rebuild_skips < common_speculative_adapt::max_rebuild_skips) {
            ++a.rebuild_skips;
            if (a.in_burst && a.held == n && a.burst_samples < common_speculative_adapt::burst - 1) {
                ++a.hold;
            }
            return;
        }
    } else {
        a.rebuild_skips = 0;
    }
    if (ms <= 0.0) {
        return;
    }
    // the mean of the first measurements, then the recent ones weigh more
    const double wt = std::max(common_speculative_adapt::rate, 1.0 / ++a.c_len[n]);
    a.t_len[n] += wt * (ms - a.t_len[n]);
    if (verify_ms > 0.0) {
        double & verify = a.verify_len[n];
        verify += (verify > 0.0 ? wt : 1.0) * (verify_ms - verify);
    }
    if (a.in_burst && a.held == n) {
        ++a.burst_samples;
    }
}

void common_speculative_adapt::on_plain(double ms, bool graph_rebuilt) {
    const int n = pending >= 0 ? pending : 0;
    const bool rebuilt = graph_rebuilt || (pending >= 0 && pending_rebuilt);
    common_speculative_adapt_add(*this, n, ms + (pending >= 0 ? pending_ms : 0.0), 1.0, rebuilt);
    pending = -1;
    pending_ms = 0.0;
    pending_rebuilt = false;
}

void common_speculative_adapt::on_empty(int n_len, double draft_ms, bool graph_rebuilt) {
    pending = n_len;
    pending_ms = draft_ms;
    pending_rebuilt = graph_rebuilt;
}

void common_speculative_adapt::on_block(int n_len, int n_accepted, double ms, bool graph_rebuilt, double verify_ms) {
    common_speculative_adapt_add(*this, n_len, ms, 1.0 + n_accepted, graph_rebuilt, verify_ms);
    pending = -1;
    pending_ms = 0.0;
    pending_rebuilt = false;
}

double common_speculative_adapt::rate_of(int n) const {
    if (n < 0 || size_t(n) >= t_len.size() || t_len[n] <= 0.0) {
        return 0.0;
    }
    return n_len[n] / t_len[n];
}

int common_speculative_adapt::best(int n_min, int n_max) const {
    int b = n_min;
    for (int n = n_min + 1; n <= n_max; ++n) {
        if (rate_of(n) > rate_of(b)) {
            b = n;
        }
    }
    return b;
}

int common_speculative_adapt::best_suffix(int n_min, int n_max, double acceptance) const {
    int b = best(n_min, n_max);
    if (b <= 0 || acceptance <= 0.0 || size_t(b) >= verify_len.size() || verify_len[b] <= 0.0) {
        return b;
    }
    // Both suffix widths avoid MTP. Compare one target token plus the expected
    // accepted prefix against measured verification time at each available width.
    const auto suffix_rate = [&](int n) { return (1.0 + acceptance * n) / verify_len[n]; };
    for (int n = b + 1; n <= n_max && size_t(n) < verify_len.size(); ++n) {
        if (verify_len[n] > 0.0 && suffix_rate(n) > suffix_rate(b)) {
            b = n;
        }
    }
    return b;
}

bool common_speculative_adapt::is_probing(int n_min, int n_max) const {
    if (n_max <= 0) {
        return false;
    }
    n_min = std::clamp(n_min, 0, n_max);
    if (n_min == n_max) {
        return false;
    }
    const int n_lens = n_max - n_min + 1;
    return in_burst || hold > 0 || n_warm < n_lens || n_best >= probe_every;
}

int common_speculative_adapt::choose(int n_min, int n_max) {
    if (n_max <= 0) {
        return 0;
    }
    n_min = std::clamp(n_min, 0, n_max);
    if (n_min == n_max) {
        return n_max;
    }
    const size_t need = size_t(n_max) + 1;
    if (probe_backoff.size() < need) {
        probe_backoff.resize(need, 0);
        probe_wait.resize(need, 0);
        probe_gen.resize(need, 0);
        warm_tries.resize(need, 0);
    }
    const auto finish_bracket_burst = [&](bool aborted_by_cap) {
        if (burst_len < 0) {
            return;
        }
        if (warm_tries.size() <= size_t(burst_len)) {
            warm_tries.resize(size_t(burst_len) + 1, 0);
        }
        if (probe_gen.size() <= size_t(burst_len)) {
            probe_gen.resize(size_t(burst_len) + 1, 0);
        }
        const bool timed = size_t(burst_len) < t_len.size() && t_len[burst_len] > 0.0;
        const bool had_feedback = size_t(burst_len) < cn_len.size() && cn_len[burst_len] > 0;
        if (timed) {
            probe_gen[burst_len]  = ++probe_clock;
            warm_tries[burst_len] = 2;
        } else if (!aborted_by_cap && !had_feedback) {
            // Silent choose() caller without timing callbacks: mark done without polluting probe_gen.
            warm_tries[burst_len] = 2;
        } else {
            // Capped or interrupted before recording a valid timing sample: allow one bounded retry
            // so a single short turn recovers on a longer next turn while repeated short turns exit
            // warm-up, and keep probe_gen=0 so untimed widths stay ahead for steady-state re-probing.
            warm_tries[burst_len] = std::min(warm_tries[burst_len] + 1, 2);
        }
    };
    const int n_lens = n_max - n_min + 1;
    if (hold > 0 && held >= 0) {
        const int clamped = std::clamp(held, n_min, n_max);
        if (in_burst && burst_is_bracket && clamped != held) {
            // A tighter cap ends the burst early. Keep any valid timing already collected
            // at the original width, or count an untimed attempt before returning the clamped width.
            finish_bracket_burst(/*aborted_by_cap=*/true);
            in_burst         = false;
            burst_is_bracket = false;
            burst_len        = -1;
            burst_samples    = 0;
            hold             = 0;
            return clamped;
        }
        --hold;
        return clamped;
    }

    // Finalize a completed burst; update exponential backoff only after re-probe bursts (never warm-up).
    if (in_burst) {
        in_burst = false;
        if (burst_is_bracket) {
            finish_bracket_burst(/*aborted_by_cap=*/false);
        }
        if (burst_is_reprobe && burst_len >= n_min && burst_len <= n_max) {
            const int    b   = best(n_min, n_max);
            const double r_b = rate_of(b);
            const double r_p = rate_of(burst_len);
            const int    cap = (b == 0 && burst_len == 1) ? 1 : max_backoff;
            const bool   ceiling_below_best =
                size_t(burst_len) < t_len.size() &&
                t_len[burst_len] > 0.0 &&
                r_b > 0.0 &&
                (1.0 + burst_len) / t_len[burst_len] < r_b;
            const bool hard_dominated = burst_len > 0 && ceiling_below_best;
            if (burst_len == b || (!hard_dominated && r_b > 0.0 && r_p >= dominate_ratio * r_b)) {
                probe_backoff[burst_len] = 0;
                probe_wait[burst_len]    = 0;
            } else if (ceiling_below_best) {
                probe_backoff[burst_len] = cap;
                probe_wait[burst_len]    = (1 << cap) - 1;
            } else {
                probe_backoff[burst_len] = std::min(probe_backoff[burst_len] + 1, cap);
                probe_wait[burst_len]    = (1 << probe_backoff[burst_len]) - 1;
            }
        }
        burst_is_reprobe = false;
        burst_is_bracket = false;
        burst_len        = -1;
        burst_samples    = 0;
    }

    if (n_warm < n_lens) {
        // When at least 3 lengths exist (e.g. 0..3), warm {n_max, n_max - 1} first and exit
        // warm-up early if n_max beats/ties n_max - 1 with healthy acceptance, avoiding extra
        // verify CUDA graph captures on cold decode. If shorter already outperforms longer
        // (r_lo > r_hi, e.g. SSD-streamed MoE where extra verify rows add expert misses), keep
        // descending so lower lengths (n_max - 2, ...) are measured immediately instead of
        // getting stuck at n_max - 1. Once n_max - 2 is measured (n_warm == 3) and loses to
        // n_max - 1 with healthy acceptance, exit early at the confirmed local peak n_max - 1.
        if (warm_high_first && n_lens >= 3 && n_warm == 2) {
            const int hi    = n_max;
            const int lo_hi = n_max - 1;
            const bool pair_measured =
                size_t(hi) < t_len.size() && t_len[hi] > 0.0 && cn_len[hi] > 0 &&
                size_t(lo_hi) < t_len.size() && t_len[lo_hi] > 0.0 && cn_len[lo_hi] > 0;
            if (pair_measured) {
                const double r_hi = rate_of(hi);
                const double r_lo = rate_of(lo_hi);
                const bool poor_acc =
                    n_len[lo_hi] < 1.0 + 0.35 * lo_hi &&
                    n_len[hi]    < 1.0 + 0.35 * hi;
                if (!poor_acc && r_hi >= r_lo) {
                    n_warm = n_lens;
                }
            }
        } else if (warm_high_first && n_lens >= 4 && n_warm == 3) {
            const int mid = n_max - 1;
            const int lo  = n_max - 2;
            const bool pair_measured =
                size_t(mid) < t_len.size() && t_len[mid] > 0.0 && cn_len[mid] > 0 &&
                size_t(lo)  < t_len.size() && t_len[lo]  > 0.0 && cn_len[lo]  > 0;
            if (pair_measured) {
                const bool healthy_mid = n_len[mid] >= 1.0 + 0.35 * mid;
                if (healthy_mid && rate_of(mid) >= rate_of(lo)) {
                    n_warm = n_lens;
                }
            }
        }
        if (!warm_high_first && n_lens > 4) {
            // Wide paired-draft bounds (n_lens > 4, i.e. strictly more widths than the 4-point
            // bracket+bisection budget, which also guarantees both halves [n_min, mid] and
            // [mid, n_max] have width >= 2 and strictly interior midpoints):
            //   1. n_max
            //   2. mid = n_min + (n_max - n_min) / 2
            //   3. n_min
            //   4. midpoint of the half containing best(n_min, n_max)
            // Track timing and attempts by width so anchors can resume when the cap changes.
            // After two untimed attempts, leave that width for steady-state re-probing.
            // Only timed anchors get a probe_gen stamp during warm-up.
            const int mid = n_min + (n_max - n_min) / 2;
            const auto is_seen = [&](int n) {
                return (size_t(n) < t_len.size() && t_len[n] > 0.0) ||
                       (size_t(n) < warm_tries.size() && warm_tries[n] >= 2);
            };
            bool hi_seen = false;
            const int hi_limit = int(std::max(t_len.size(), warm_tries.size()));
            for (int n = n_max; n < hi_limit; ++n) {
                if (is_seen(n)) {
                    hi_seen = true;
                    break;
                }
            }
            int next_warm = -1;
            if (!hi_seen) {
                next_warm = n_max;
            } else if (!is_seen(mid)) {
                next_warm = mid;
            } else if (!is_seen(n_min)) {
                next_warm = n_min;
            } else {
                const int b = best(n_min, n_max);
                int q = -1;
                if (b < mid) {
                    q = n_min + (mid - n_min) / 2;
                } else if (b > mid) {
                    q = mid + (n_max - mid) / 2;
                } else {
                    q = (rate_of(n_max) > rate_of(n_min))
                        ? (mid + (n_max - mid) / 2)
                        : (n_min + (mid - n_min) / 2);
                }
                if (q != n_min && q != mid && q != n_max && !is_seen(q)) {
                    next_warm = q;
                }
            }
            if (next_warm < 0) {
                n_warm = n_lens;
            } else {
                n_warm           = std::min(n_warm + 1, n_lens - 1);
                held             = next_warm;
                in_burst         = true;
                burst_len        = held;
                burst_is_reprobe = false;
                burst_is_bracket = true;
                burst_samples    = 0;
                if (size_t(held) < c_len.size()) {
                    c_len[held]  = 0;
                    cn_len[held] = 0;
                }
                hold = burst - 1;
                return std::clamp(held, n_min, n_max);
            }
        }
        if (n_warm < n_lens) {
            held             = (warm_high_first && n_lens >= 3) ? (n_max - n_warm++) : (n_min + n_warm++);
            in_burst         = true;
            burst_len        = held;
            burst_is_reprobe = false;
            burst_samples    = 0;
            if (size_t(held) < c_len.size()) {
                c_len[held]  = 0;
                cn_len[held] = 0;
            }
            hold = burst - 1;
            return std::clamp(held, n_min, n_max);
        }
    }

    const int    b   = best(n_min, n_max);
    const double r_b = rate_of(b);
    if (b != best_prev) {
        if (best_prev >= 0 && size_t(best_prev) < probe_gen.size()) {
            probe_gen[best_prev] = ++probe_clock;
        }
        best_prev     = b;
        best_ref_rate = r_b;
        std::fill(probe_backoff.begin(), probe_backoff.end(), 0);
        std::fill(probe_wait.begin(), probe_wait.end(), 0);
    } else if (best_ref_rate <= 0.0 && r_b > 0.0) {
        best_ref_rate = r_b;
    } else if (size_t(b) < c_len.size() &&
               c_len[b] >= 12 &&
               n_best >= probe_every / 3 &&
               best_ref_rate > 0.0 &&
               std::fabs(r_b - best_ref_rate) > 0.25 * best_ref_rate) {
        std::fill(probe_backoff.begin(), probe_backoff.end(), 0);
        std::fill(probe_wait.begin(), probe_wait.end(), 0);
        std::fill(probe_gen.begin(), probe_gen.end(), 0);
        best_ref_rate = r_b;
        n_best = std::max(n_best, probe_every - burst);
    }

    if (++n_best > probe_every) {
        n_best = 0;
        // Among eligible non-best lengths (probe_wait == 0), pick smallest probe_gen,
        // tie-breaking by smallest |n - b| (adjacent first), then highest rate_of(n).
        int pick = -1;
        for (int n = n_min; n <= n_max; ++n) {
            if (n == b || probe_wait[n] > 0) {
                continue;
            }
            if (pick < 0) {
                pick = n;
                continue;
            }
            if (probe_gen[n] != probe_gen[pick]) {
                if (probe_gen[n] < probe_gen[pick]) {
                    pick = n;
                }
            } else {
                const int d_n = std::abs(n - b);
                const int d_p = std::abs(pick - b);
                if (d_n != d_p) {
                    if (d_n < d_p) {
                        pick = n;
                    }
                } else if (rate_of(n) > rate_of(pick)) {
                    pick = n;
                }
            }
        }
        for (int n = n_min; n <= n_max; ++n) {
            if (n != b && probe_wait[n] > 0) {
                --probe_wait[n];
            }
        }
        if (pick >= 0) {
            held             = pick;
            in_burst         = true;
            burst_len        = held;
            burst_is_reprobe = true;
            burst_samples    = 0;
            probe_gen[held]  = ++probe_clock;
            ++n_probe;
            if (size_t(held) < c_len.size()) {
                c_len[held]  = std::min(c_len[held],  reprobe_prior_cap);
                cn_len[held] = std::min(cn_len[held], reprobe_prior_cap);
            }
            hold = burst - 1;
            return std::clamp(held, n_min, n_max);
        }
    }

    held = b;
    hold = 0;
    return held;
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        LOG_INF("statistics %s: #calls(b,g,a) = %zu %zu %zu, #gen drafts = %zu, #acc drafts = %zu, #gen tokens = %zu, #acc tokens = %zu%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_perf.c_str());
    }
}
