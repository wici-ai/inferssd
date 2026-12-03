#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <cinttypes>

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
    COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSISTANT,
    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
    COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,
    COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,
    COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR,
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
    {"draft_mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-gemma4-assistant", COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSISTANT},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dflash2", COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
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

    const bool vocab_type_tgt = llama_vocab_type(vocab_tgt);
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

    common_speculative_state(enum common_speculative_type type) : type(type) {}

    virtual ~common_speculative_state() = default;

    virtual void begin(const llama_tokens & prompt) = 0;

    virtual bool process(const llama_batch & batch, llama_seq_id target_seq_id) {
        GGML_UNUSED(batch);
        GGML_UNUSED(target_seq_id);
        return true;
    }

    virtual void draft(
            const common_params_speculative & params,
            const llama_tokens & prompt_tgt,
            llama_token id_last,
            llama_tokens & result) = 0;

    virtual void accept(uint16_t n_accepted) = 0;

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
            llama_tokens & result) override {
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

// Each server slot has a separate DFlash context; the target keeps its own cache.
struct common_speculative_state_dflash : public common_speculative_state {
    llama_context * target;
    std::unique_ptr<llama_context, decltype(&llama_free)> draft_context;
    std::vector<int32_t> taps;
    int32_t hidden;
    int32_t capacity;
    int32_t block_limit;
    llama_token mask;
    int32_t selector_top_k;
    bool dspark;
    bool dspark_context = false;
    int32_t first_draft;
    bool lilicorr;
    std::vector<llama_pos> anchor_positions;
    std::vector<float> anchors;
    std::vector<float> noise_anchors;
    llama_batch inject = {};
    llama_batch noise = {};
    common_sampler_ptr sampler;

    common_speculative_state_dflash(llama_context * target,
            std::unique_ptr<llama_context, decltype(&llama_free)> draft_context, int32_t selector_top_k,
            common_speculative_type type) :
            common_speculative_state(type), target(target),
            draft_context(std::move(draft_context)), selector_top_k(selector_top_k),
            dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK),
            lilicorr(type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) {
        auto * draft = this->draft_context.get();
        const auto * target_model = llama_get_model(target);
        const auto * draft_model = llama_get_model(draft);
        const auto * target_vocab = llama_model_get_vocab(target_model);
        const auto * draft_vocab = llama_model_get_vocab(draft_model);
        hidden = llama_model_n_embd(target_model);
        const auto count = llama_model_target_layer_ids_n(draft_model);
        const auto * ids = llama_model_target_layer_ids(draft_model);
        if (llama_model_n_embd(draft_model) != hidden || !ids || !count ||
                llama_vocab_n_tokens(target_vocab) != llama_vocab_n_tokens(draft_vocab) ||
                !common_speculative_are_compatible(target_model, draft_model)) {
            throw std::runtime_error("DFlash draft geometry or vocabulary does not match the target");
        }
        taps.assign(ids, ids + count);
        char target_arch[32] = {};
        llama_model_meta_val_str(target_model, "general.architecture", target_arch, sizeof(target_arch));
        const bool has_final_tap = lilicorr || std::strcmp(target_arch, "qwen3") == 0 || std::strcmp(target_arch, "ergo") == 0 ||
                std::strcmp(target_arch, "mistral-large4") == 0 || std::strcmp(target_arch, "deepseek4") == 0 ||
                std::strcmp(target_arch, "inkling2") == 0 ||
                std::strcmp(target_arch, "inkling2_loop") == 0 || std::strcmp(target_arch, "minimax-m3") == 0 ||
                std::strcmp(target_arch, "nemotron_h") == 0 || std::strcmp(target_arch, "nemotron_h_moe") == 0;
        const int32_t last_tap = llama_model_n_layer(target_model) - (has_final_tap ? 0 : 1);
        for (int32_t layer : taps) {
            if (layer < 0 || layer > last_tap) {
                throw std::runtime_error("DFlash target layer is outside the target model's captured inputs");
            }
        }
        mask = llama_vocab_mask(draft_vocab);
        if (mask < 0 || mask >= llama_vocab_n_tokens(draft_vocab)) {
            throw std::runtime_error("DFlash draft requires the matching mask token");
        }
        capacity = llama_n_ubatch(draft);
        char val[24] = "16";
        if (llama_model_meta_val_str(draft_model, "dflash.block_size", val, sizeof(val)) < 0) {
            std::strcpy(val, "16");
        }
        first_draft = dspark && llama_model_dspark_samples_anchor(draft_model) ? 0 : 1;
        const int32_t block_size = std::stoi(val);
        block_limit = std::min(capacity, block_size) - first_draft;
        char recurrent[8] = {};
        dspark_context = dspark && llama_model_meta_val_str(draft_model, "dflash.has_markov_context", recurrent, sizeof(recurrent)) >= 0 &&
            std::strcmp(recurrent, "true") == 0;
        if (lilicorr && capacity < block_size) {
            throw std::runtime_error("LiLiCorr draft context needs a complete block in one microbatch");
        }
        if (lilicorr || dspark_context) {
            anchor_positions.assign(block_size + 1, -1);
            anchors.resize((size_t) anchor_positions.size() * hidden);
            noise_anchors.resize((size_t) block_size * hidden);
        }
        if (block_limit < 1) {
            throw std::runtime_error("DFlash draft context needs an ubatch with at least two tokens");
        }
        common_params_sampling sample_params;
        sample_params.top_k = 10;
        sample_params.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
        if (selector_top_k || dspark) {
            llama_set_embeddings_nextn(draft, true, false);
        } else {
            sampler.reset(common_sampler_init(draft_model, sample_params));
        }
        char causal[16] = {};
        const bool causal_block = llama_model_meta_val_str(draft_model, "dflash.attention.causal", causal, sizeof(causal)) >= 0 &&
            std::strcmp(causal, "true") == 0;
        llama_set_causal_attn(draft, causal_block);
        inject = llama_batch_init(capacity, hidden * (int32_t) taps.size(), 1);
        noise = llama_batch_init(block_limit + first_draft, 0, 1);
        for (int32_t layer : taps) {
            llama_set_embeddings_layer_inp(target, layer, true);
        }
    }

    ~common_speculative_state_dflash() override {
        llama_batch_free(inject);
        noise.embd = nullptr; // borrows storage from noise_anchors
        llama_batch_free(noise);
    }

    void begin(const llama_tokens &) override {}

    bool process(const llama_batch & batch, llama_seq_id target_seq_id) override {
        // The target's captured hidden-state rows are in decode-batch order.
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
        if (batch.pos[rows.front()] > llama_memory_seq_pos_max(mem, 0) + 1) {
            // The target can restore a cached prefix for which we have no captured rows.
            return true;
        }
        if (!llama_memory_seq_rm(mem, 0, batch.pos[rows.front()], -1)) {
            return false;
        }
        std::vector<const float *> layers;
        layers.reserve(taps.size());
        for (int32_t layer : taps) {
            layers.push_back(llama_get_embeddings_layer_inp(target, layer));
        }
        for (size_t begin = 0; begin < rows.size();) {
            inject.n_tokens = (int32_t) std::min<size_t>(capacity, rows.size() - begin);
            for (int32_t i = 0; i < inject.n_tokens; ++i) {
                const int32_t row = rows[begin + i];
                inject.pos[i] = batch.pos[row];
                inject.n_seq_id[i] = 1;
                inject.seq_id[i][0] = 0;
                inject.logits[i] = 0;
                for (size_t j = 0; j < layers.size(); ++j) {
                    std::memcpy(inject.embd + (i * layers.size() + j)*hidden,
                            layers[j] + (size_t) row*hidden, (size_t) hidden*sizeof(float));
                }
            }
            if (llama_decode(ctx, inject) != 0) {
                return false;
            }
            if (lilicorr || dspark_context) {
                const float * projected = llama_get_embeddings_nextn(ctx);
                if (!projected) {
                    return false;
                }
                for (int32_t i = 0; i < inject.n_tokens; ++i) {
                    const llama_pos pos = inject.pos[i];
                    const auto slot = (size_t) pos % anchor_positions.size();
                    std::copy_n(projected + (size_t) i * hidden, hidden, anchors.data() + slot * hidden);
                    anchor_positions[slot] = pos;
                }
            }
            begin += inject.n_tokens;
        }
        return true;
    }

    void draft(const common_params_speculative & params, const llama_tokens & prompt,
            llama_token last, llama_tokens & result) override {
        auto * ctx = draft_context.get();
        auto * mem = llama_get_memory(ctx);
        const llama_pos start = (llama_pos) prompt.size();
        // A checkpoint restore may skip target prefill. Only draft with a matching injected prefix.
        if (llama_memory_seq_pos_max(mem, 0) < start - 1 || !llama_memory_seq_rm(mem, 0, start, -1)) {
            return;
        }
        const int32_t count = std::min<int32_t>(n_max(params), (int32_t) llama_n_ctx_seq(ctx) - start - first_draft);
        if (count < 1) {
            return;
        }
        const int32_t noise_count = (lilicorr ? block_limit : count) + first_draft;
        if (lilicorr || dspark_context) {
            if (start <= 0 || start + noise_count > (int32_t) llama_n_ctx_seq(ctx)) {
                return;
            }
            const auto slot = (size_t) (start - 1) % anchor_positions.size();
            if (anchor_positions[slot] != start - 1) {
                return;
            }
            const float * anchor = anchors.data() + slot * hidden;
            if (dspark_context) {
                // The anchor supplies f_rnn; zero temperature in the subsequent rows requests greedy draft proposals.
                std::copy_n(anchor, hidden, noise_anchors.data());
                std::fill_n(noise_anchors.data() + hidden, (size_t) (noise_count - 1)*hidden, 0.0f);
            } else {
                for (int32_t i = 0; i < noise_count; ++i) {
                    std::copy_n(anchor, hidden, noise_anchors.data() + (size_t) i * hidden);
                }
            }
        }
        common_batch_clear(noise);
        for (int32_t i = 0; i < noise_count; ++i) {
            common_batch_add(noise, i == 0 ? last : mask, start + i, {0}, !selector_top_k && !dspark && i != 0);
        }
        noise.embd = lilicorr || dspark_context ? noise_anchors.data() : nullptr;
        const int rc = noise.embd ? llama_decode_target_draft(ctx, noise) : llama_decode(ctx, noise);
        if (rc == 0 && dspark) {
            if (const float * selected = llama_get_embeddings_nextn(ctx)) {
                for (int32_t i = first_draft; i < count + first_draft; ++i) {
                    const float * row = selected + (size_t) i * hidden;
                    if (!dspark_context && row[1] < params.draft.p_min) {
                        break;
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) n_min(params)) {
                    result.clear();
                }
            }
        } else if (rc == 0 && selector_top_k) {
            const float * lattice = llama_get_embeddings_nextn(ctx);
            if (lattice) {
                int32_t predecessor = 0;
                for (int32_t i = 1; i <= count; ++i) {
                    const float * row = lattice + (size_t) i * hidden;
                    const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;
                    predecessor = (int32_t) (std::max_element(scores, scores + selector_top_k) - scores);
                    if (params.draft.p_min > 0.0f) {
                        float sum = 0.0f;
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            sum += std::exp(scores[k] - scores[predecessor]);
                        }
                        if (1.0f / sum < params.draft.p_min) {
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

// Each target slot has an independent draft KV cache. Cache position p pairs
// the token at p+1 with the fused target state at p.
static bool batch_includes_seq(const llama_batch & batch, int32_t row, llama_seq_id id) {
    if (!batch.seq_id) {
        return id == 0;
    }
    const auto * begin = batch.seq_id[row];
    const auto * end = begin + batch.n_seq_id[row];
    return std::find(begin, end, id) != end;
}

struct common_speculative_state_eagle3 : public common_speculative_state {
    llama_context * target;
    std::unique_ptr<llama_context, decltype(&llama_free)> draft_context;
    std::array<int32_t, 3> taps;
    int32_t target_width;
    int32_t draft_width;
    int32_t capacity;
    llama_batch features = {};
    llama_batch pairs = {};
    std::vector<llama_token> pair_tokens;
    common_sampler_ptr sampler;

    llama_pos pending = -1;
    llama_pos verified_first = -1;
    std::vector<float> pending_features;
    std::vector<float> verified_features;

    common_speculative_state_eagle3(llama_context * target,
            std::unique_ptr<llama_context, decltype(&llama_free)> sidecar) :
        common_speculative_state(COMMON_SPECULATIVE_TYPE_EAGLE3),
        target(target), draft_context(std::move(sidecar)) {
        auto * draft = draft_context.get();
        const auto * tm = llama_get_model(target);
        const auto * dm = llama_get_model(draft);
        target_width = llama_model_n_embd(tm);
        draft_width = llama_model_n_embd(dm);
        capacity = llama_n_ubatch(draft);
        const auto * ids = llama_model_target_layer_ids(dm);
        if (!ids || llama_model_target_layer_ids_n(dm) != taps.size() ||
                (int64_t) llama_model_n_embd_inp_enc(dm) != 3LL*target_width ||
                llama_vocab_n_tokens(llama_model_get_vocab(tm)) != llama_vocab_n_tokens(llama_model_get_vocab(dm)) ||
                !common_speculative_are_compatible(tm, dm)) {
            throw std::runtime_error("EAGLE3 draft geometry or vocabulary does not match the target");
        }
        std::copy(ids, ids + taps.size(), taps.begin());
        for (int32_t tap : taps) {
            if (tap < 0 || tap > llama_model_n_layer(tm)) {
                throw std::runtime_error("EAGLE3 target layer is outside the target model");
            }
        }

        common_params_sampling settings;
        settings.top_k = 10;
        settings.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
        sampler.reset(common_sampler_init(dm, settings));
        pair_tokens.resize(capacity);
        pending_features.resize(draft_width);
        features = llama_batch_init(capacity, 3*target_width, 1);
        pairs = llama_batch_init(capacity, draft_width, 1);
        pairs.token = pair_tokens.data();
        llama_set_embeddings_nextn(draft, true, false);
        for (int32_t tap : taps) {
            llama_set_embeddings_layer_inp(target, tap, true);
        }
    }

    ~common_speculative_state_eagle3() override {
        pairs.token = nullptr; // vector-owned, not a llama_batch allocation
        llama_batch_free(pairs);
        llama_batch_free(features);
    }

    void begin(const llama_tokens &) override {}

    void append_pair(llama_token token, llama_pos pos, const float * state, bool output) {
        const int32_t row = pairs.n_tokens;
        common_batch_add(pairs, token, pos, {0}, output);
        std::copy_n(state, draft_width, pairs.embd + size_t(row)*draft_width);
    }

    bool process(const llama_batch & batch, llama_seq_id target_seq_id) override {
        if (!batch.token || batch.embd) {
            return true;
        }
        std::vector<int32_t> rows;
        for (int32_t row = 0; row < batch.n_tokens; ++row) {
            if (batch_includes_seq(batch, row, target_seq_id)) {
                rows.push_back(row);
            }
        }
        if (rows.empty()) {
            return true;
        }

        auto * draft = draft_context.get();
        auto * mem = llama_get_memory(draft);
        const llama_pos first = batch.pos[rows.front()];
        if (first == 0) {
            pending = -1;
        }
        if (first != 0 && (pending != first - 1 || llama_memory_seq_pos_max(mem, 0) < first - 2)) {
            // A restored target prefix has no corresponding captured boundary.
            // Wait until a prompt starts at zero before proposing with this draft.
            return true;
        }
        if (!llama_memory_seq_rm(mem, 0, std::max(first - 1, 0), -1)) {
            return false;
        }

        std::array<const float *, 3> layers;
        for (size_t k = 0; k < taps.size(); ++k) {
            layers[k] = llama_get_embeddings_layer_inp(target, taps[k]);
            if (!layers[k]) {
                return false;
            }
        }
        verified_first = first;
        verified_features.resize(rows.size()*draft_width);

        // The fusion projection is per-token, so an arbitrarily long target
        // batch can be spliced into draft-sized encoder chunks.
        for (size_t start = 0; start < rows.size();) {
            features.n_tokens = std::min<size_t>(capacity, rows.size() - start);
            for (int32_t i = 0; i < features.n_tokens; ++i) {
                const int32_t row = rows[start + i];
                features.pos[i] = i;
                features.n_seq_id[i] = 1;
                features.seq_id[i][0] = 0;
                features.logits[i] = true;
                for (size_t k = 0; k < layers.size(); ++k) {
                    std::copy_n(layers[k] + size_t(row)*target_width, target_width,
                            features.embd + (size_t(i)*layers.size() + k)*target_width);
                }
            }
            if (llama_encode(draft, features) != 0) {
                return false;
            }
            const float * fused = llama_get_embeddings_nextn(draft);
            if (!fused) {
                return false;
            }
            std::copy_n(fused, size_t(features.n_tokens)*draft_width, verified_features.data() + start*draft_width);
            start += features.n_tokens;
        }

        common_batch_clear(pairs);
        if (first > 0) {
            append_pair(batch.token[rows.front()], pending, pending_features.data(), false);
        }
        for (size_t i = 0; i + 1 < rows.size(); ++i) {
            if (pairs.n_tokens == capacity) {
                if (llama_decode_target_draft(draft, pairs) != 0) {
                    return false;
                }
                common_batch_clear(pairs);
            }
            append_pair(batch.token[rows[i + 1]], batch.pos[rows[i]], verified_features.data() + i*draft_width, false);
        }
        if (pairs.n_tokens && llama_decode_target_draft(draft, pairs) != 0) {
            return false;
        }
        set_pending(rows.size() - 1);
        return true;
    }

    void draft(const common_params_speculative & params, const llama_tokens & prompt,
            llama_token last, llama_tokens & result) override {
        auto * draft = draft_context.get();
        auto * mem = llama_get_memory(draft);
        if (pending < 0 || size_t(pending + 1) != prompt.size() ||
                llama_memory_seq_pos_max(mem, 0) < pending - 1 ||
                !llama_memory_seq_rm(mem, 0, pending, -1)) {
            return;
        }
        const int32_t count = std::min(n_max(params), (int32_t) llama_n_ctx_seq(draft) - pending);
        common_sampler_reset(sampler.get());
        const float * state = pending_features.data();
        for (int32_t i = 0; i < count; ++i) {
            common_batch_clear(pairs);
            append_pair(last, pending + i, state, true);
            if (llama_decode_target_draft(draft, pairs) != 0) {
                break;
            }
            common_sampler_sample(sampler.get(), draft, 0, true);
            const auto * candidates = common_sampler_get_candidates(sampler.get(), true);
            state = llama_get_embeddings_nextn_ith(draft, 0);
            if (!state || !candidates->size || candidates->data[0].p < params.draft.p_min) {
                break;
            }
            last = candidates->data[0].id;
            LOG_DBG("%s: EAGLE3 candidate %d at position %d (p=%.9g)\n",
                    __func__, last, pending + i, double(candidates->data[0].p));
            common_sampler_accept(sampler.get(), last, true);
            result.push_back(last);
        }
        // Verification will install the target's actual states for this suffix.
        if (!llama_memory_seq_rm(mem, 0, pending, -1)) {
            result.clear();
        }
    }

    void set_pending(size_t row) {
        pending = verified_first + row;
        std::copy_n(verified_features.data() + row*draft_width, draft_width, pending_features.data());
    }

    void accept(uint16_t n_accepted) override {
        if (verified_features.empty()) {
            return;
        }
        set_pending(std::min<size_t>(n_accepted, verified_features.size()/draft_width - 1));
        llama_memory_seq_rm(llama_get_memory(draft_context.get()), 0, pending, -1);
    }

    int32_t n_max(const common_params_speculative & params) const override { return params.draft.n_max; }
    int32_t n_min(const common_params_speculative & params) const override { return params.draft.n_min; }
};

struct common_speculative_state_gemma4_assistant : public common_speculative_state {
    llama_context * target;
    std::unique_ptr<llama_context, decltype(&llama_free)> draft_context;
    common_sampler_ptr sampler;
    std::vector<float> verified;
    std::vector<llama_pos> verified_positions;
    std::vector<float> hidden;
    llama_pos pending_pos = -1;
    llama_seq_id sequence = 0;

    common_speculative_state_gemma4_assistant(llama_context * target,
            std::unique_ptr<llama_context, decltype(&llama_free)> draft_context) :
        common_speculative_state(COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSISTANT),
        target(target), draft_context(std::move(draft_context)) {
        auto * draft = this->draft_context.get();
        const auto * tm = llama_get_model(target);
        const auto * dm = llama_get_model(draft);
        if (llama_model_n_embd_h(tm) != llama_model_n_embd_h(dm) || !common_speculative_are_compatible(tm, dm)) {
            throw std::runtime_error("Gemma 4 assistant geometry or vocabulary does not match the target");
        }
        hidden.resize(llama_model_n_embd_h(tm));

        common_params_sampling settings;
        settings.top_k = 10;
        settings.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
        sampler.reset(common_sampler_init(dm, settings));
        llama_set_embeddings_nextn(target, true, true);
        llama_set_embeddings_nextn(draft, true, true);
    }

    void begin(const llama_tokens &) override {}

    bool process(const llama_batch & batch, llama_seq_id target_seq_id) override {
        if (!batch.pos || !batch.logits) {
            return true;
        }
        verified.clear();
        verified_positions.clear();
        sequence = target_seq_id;

        for (int32_t row = 0; row < batch.n_tokens; ++row) {
            if (!batch.logits[row] || !batch_includes_seq(batch, row, target_seq_id)) {
                continue;
            }
            const float * state = llama_get_embeddings_nextn_ith(target, row);
            if (!state) {
                return false;
            }
            verified.insert(verified.end(), state, state + hidden.size());
            verified_positions.push_back(batch.pos[row]);
        }

        if (!verified_positions.empty()) {
            keep(verified_positions.size() - 1);
        }
        return true;
    }

    void draft(const common_params_speculative & params, const llama_tokens & prompt,
            llama_token last, llama_tokens & result) override {
        if (pending_pos < 0 || size_t(pending_pos + 1) != prompt.size()) {
            return;
        }
        auto * ctx = draft_context.get();

        // Every tentative token queries the same committed target cache and
        // position. Only the token and the assistant's projected state change.
        llama_pos pos = pending_pos + 1;
        int32_t n_seq_id = 1;
        llama_seq_id seq = sequence;
        llama_seq_id * seq_ids = &seq;
        int8_t output = true;
        std::vector<float> state = hidden;
        llama_batch input{1, &last, state.data(), &pos, &n_seq_id, &seq_ids, &output};
        common_sampler_reset(sampler.get());

        for (int i = 0; i < n_max(params); ++i) {
            if (llama_decode_target_draft(ctx, input) != 0) {
                return;
            }
            common_sampler_sample(sampler.get(), ctx, 0, true);
            const auto * candidates = common_sampler_get_candidates(sampler.get(), true);
            const float * next = llama_get_embeddings_nextn_ith(ctx, 0);
            if (!next || !candidates->size || candidates->data[0].p < params.draft.p_min) {
                return;
            }
            last = candidates->data[0].id;
            result.push_back(last);
            std::copy_n(next, state.size(), state.data());
            common_sampler_accept(sampler.get(), last, true);
            LOG_DBG("%s: Gemma 4 assistant candidate %d at position %d (p=%.9g)\n",
                    __func__, last, pos, double(candidates->data[0].p));
        }
    }

    void accept(uint16_t n_accepted) override {
        if (!verified_positions.empty()) {
            keep(std::min<size_t>(n_accepted, verified_positions.size() - 1));
        }
    }

    void keep(size_t row) {
        pending_pos = verified_positions[row];
        std::copy_n(verified.data() + row*hidden.size(), hidden.size(), hidden.data());
    }

    int32_t n_max(const common_params_speculative & params) const override { return params.draft.n_max; }
    int32_t n_min(const common_params_speculative & params) const override { return params.draft.n_min; }
};

bool common_speculative_mtp_step(llama_context * ctx, llama_batch & batch, std::vector<float> & h, llama_token token,
        llama_pos pos, llama_seq_id seq_id, llama_token & best, double & p) {
    common_batch_clear(batch);
    common_batch_add(batch, token, pos, { seq_id }, true);
    if (llama_decode_mtp(ctx, batch, h.data()) != 0) {
        LOG_WRN("%s: the MTP draft step at position %d failed\n", __func__, pos);
        return false;
    }

    // greedy: the most likely token, and how sure the head is of it
    const float * logits = llama_get_logits_ith(ctx, 0);
    const float * h_next = llama_get_embeddings_nextn_ith(ctx, 0);
    if (logits == nullptr || h_next == nullptr) {
        return false;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    best = (llama_token) (std::max_element(logits, logits + n_vocab) - logits);
    double sum = 0.0;
    for (int32_t t = 0; t < n_vocab; ++t) {
        sum += std::exp((double) logits[t] - (double) logits[best]);
    }
    p = 1.0 / sum;
    h.assign(h_next, h_next + h.size());
    return true;
}

// MTP: the draft head published with the model (llama_model_params.mtp), run in the target's own context. The
// target's decodes leave the head's cache rows of their tokens and the hidden states of their output rows; a draft
// is the head's steps from the hidden state of the last position the target kept, each step reading the hidden
// state the one before it left. The steps' rows leave the head's cache again before the target verifies them.
struct common_speculative_state_draft_mtp : public common_speculative_state {
    llama_context * ctx;
    llama_batch     batch;
    int32_t         n_embd_h;

    // the hidden states of the output rows of the target's last decode of the sequence, by position
    llama_seq_id           seq_id = 0;
    std::vector<llama_pos> h_pos;
    std::vector<float>     h_rows;

    std::vector<float> h_step; // the hidden state a step reads

    common_speculative_state_draft_mtp(enum common_speculative_type type, llama_context * ctx)
        : common_speculative_state(type), ctx(ctx) {
        const llama_model * model = llama_get_model(ctx);
        n_embd_h = llama_model_n_embd_h(model);
        batch    = llama_batch_init(1, 0, 1);
        llama_set_embeddings_nextn(ctx, true, /* masked */ true);
    }

    ~common_speculative_state_draft_mtp() override {
        llama_batch_free(batch);
    }

    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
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
            llama_tokens & result) override {
        // the target's last kept position: the head's first step reads its hidden state
        const llama_pos pos_last = (llama_pos) prompt_tgt.size() - 1;
        const auto it = std::find(h_pos.begin(), h_pos.end(), pos_last);
        if (it == h_pos.end()) {
            return;
        }
        const size_t row = (size_t) std::distance(h_pos.begin(), it);
        h_step.assign(h_rows.begin() + row * n_embd_h, h_rows.begin() + (row + 1) * n_embd_h);

        llama_token tok = id_last;
        for (int32_t k = 0; k < params.draft.n_max; ++k) {
            // greedy, while the head is sure enough of its token
            llama_token best;
            double p;
            if (!common_speculative_mtp_step(ctx, batch, h_step, tok, pos_last + 1 + k, seq_id, best, p) ||
                    p < params.draft.p_min) {
                break;
            }
            result.push_back(best);
            tok = best;
        }

        // the steps' rows leave the head's cache: the target's verification writes the rows of the tokens it keeps
        llama_memory_seq_rm(llama_get_memory(ctx), seq_id, pos_last + 1, -1);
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
            llama_tokens & result) override {

        result = common_ngram_simple_draft(config, prompt_tgt, id_last);
        GGML_UNUSED(params);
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
            llama_tokens & result) override {
        common_ngram_map_draft(config, prompt_tgt, id_last, result);
        GGML_UNUSED(params);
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
            llama_tokens & result) override {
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
            llama_tokens & result) override {
        GGML_UNUSED(params);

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
    std::vector<std::unique_ptr<common_speculative_state>> impls; // list of implementations to use and their states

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
        case COMMON_SPECULATIVE_TYPE_EAGLE3:        return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram_simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram_map_k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram_map_k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram_mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram_cache";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft_mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSISTANT: return "draft-gemma4-assistant";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2: return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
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

// initialization of the speculative decoding system
//
llama_context_params common_speculative_paired_context(
        llama_context_params cparams, llama_context * target, bool gemma_assistant) {
    cparams.ctx_other = target;
    cparams.n_seq_max = 1;
    if (gemma_assistant) {
        // One query per step borrows the server slot's original sequence.
        cparams.n_batch = cparams.n_ubatch = 1;
        cparams.kv_unified = true;
    }
    return cparams;
}

common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt) {
    char draft_arch[32] = {};
    if (params.draft.model) {
        llama_model_meta_val_str(params.draft.model, "general.architecture", draft_arch, sizeof(draft_arch));
    }
    const bool dflash = std::strcmp(draft_arch, "dflash") == 0;
    const int32_t lilicorr_top_k = dflash ? (int32_t) llama_model_dflash_lilicorr_top_k(params.draft.model) : 0;
    const int32_t selector_top_k = dflash ? (int32_t) llama_model_dflash_selector_top_k(params.draft.model) : 0;
    const bool dspark = dflash && llama_model_dflash_is_dspark(params.draft.model);
    const bool eagle3 = std::strcmp(draft_arch, "eagle3") == 0;
    const bool gemma_assistant = std::strcmp(draft_arch, "gemma4-assistant") == 0;
    if (dflash || eagle3 || gemma_assistant || params.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
            params.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || params.type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
            params.type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
            params.type == COMMON_SPECULATIVE_TYPE_EAGLE3 || params.type == COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSISTANT) {
        char target_arch[32] = {};
        const auto * target_model = llama_get_model(ctx_tgt);
        llama_model_meta_val_str(target_model, "general.architecture", target_arch, sizeof(target_arch));
        const bool qwen3 = std::strcmp(target_arch, "qwen3") == 0;
        const bool lfm2 = (std::strcmp(target_arch, "lfm2") == 0 || std::strcmp(target_arch, "lfm2moe") == 0) &&
                llama_model_has_decoder(target_model);
        if (gemma_assistant || params.type == COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSISTANT) {
            if (!gemma_assistant || std::strcmp(target_arch, "gemma4") != 0) {
                LOG_ERR("%s: draft-gemma4-assistant requires a Gemma 4 target and its assistant GGUF\n", __func__);
                return nullptr;
            }
        } else if (eagle3 || params.type == COMMON_SPECULATIVE_TYPE_EAGLE3) {
            const bool supported_target = qwen3 || std::strcmp(target_arch, "llama") == 0 ||
                    std::strcmp(target_arch, "gpt-oss") == 0;
            if (!eagle3 || !supported_target) {
                LOG_ERR("%s: draft-eagle3 requires a compatible Qwen3, Llama or GPT-OSS target and an EAGLE3 draft GGUF\n", __func__);
                return nullptr;
            }
        } else {
            const bool supported_target = lilicorr_top_k
                    ? std::strcmp(target_arch, "nemotron_h") == 0 || std::strcmp(target_arch, "nemotron_h_moe") == 0
                    : qwen3 || (dspark && (std::strcmp(target_arch, "mistral-large4") == 0 ||
                            std::strcmp(target_arch, "deepseek4") == 0 || std::strcmp(target_arch, "deepseek41") == 0 ||
                            std::strcmp(target_arch, "gemma4") == 0 || std::strcmp(target_arch, "minimax-m3") == 0 ||
                            std::strcmp(target_arch, "bailingmoe3") == 0 || std::strcmp(target_arch, "nemotron_h") == 0 ||
                            std::strcmp(target_arch, "nemotron_h_moe") == 0 || std::strcmp(target_arch, "ergo") == 0 || lfm2)) ||
                        ((selector_top_k || dspark) &&
                        (std::strcmp(target_arch, "qwen35") == 0 || std::strcmp(target_arch, "qwen35moe") == 0 ||
                            std::strcmp(target_arch, "qwen4exp") == 0 || std::strcmp(target_arch, "inkling2") == 0 ||
                            std::strcmp(target_arch, "inkling2_loop") == 0));
            if (!dflash || !supported_target ||
                    (params.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 && !selector_top_k) ||
                    (params.type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && !dspark) ||
                    (params.type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR && !lilicorr_top_k)) {
                LOG_ERR("%s: %s requires a compatible target and matching DFlash draft GGUF\n",
                        __func__, common_speculative_type_to_str(params.type).c_str());
                return nullptr;
            }
            if (dspark && params.draft.p_min > 0.0f && !llama_model_dspark_has_confidence(params.draft.model)) {
                LOG_ERR("%s: DSpark draft has no confidence head, set --spec-draft-p-min 0\n", __func__);
                return nullptr;
            }
        }
        const auto cparams = common_speculative_paired_context(params.draft.cparams, ctx_tgt, gemma_assistant);
        std::unique_ptr<llama_context, decltype(&llama_free)> draft(llama_init_from_model(params.draft.model, cparams), llama_free);
        if (!draft) {
            return nullptr;
        }
        try {
            auto spec = std::make_unique<common_speculative>();
            if (gemma_assistant) {
                spec->impls.push_back(std::make_unique<common_speculative_state_gemma4_assistant>(ctx_tgt, std::move(draft)));
            } else if (eagle3) {
                spec->impls.push_back(std::make_unique<common_speculative_state_eagle3>(ctx_tgt, std::move(draft)));
            } else {
                const auto type = lilicorr_top_k ? COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR :
                        dspark ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK :
                        selector_top_k ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
                spec->impls.push_back(std::make_unique<common_speculative_state_dflash>(ctx_tgt, std::move(draft),
                        lilicorr_top_k ? lilicorr_top_k : selector_top_k, type));
            }
            LOG_INF("%s: initialized native %s\n", __func__, common_speculative_type_to_str(spec->impls.front()->type).c_str());
            return spec.release();
        } catch (const std::exception & err) {
            LOG_ERR("%s: %s\n", __func__, err.what());
            return nullptr;
        }
    }

    llama_context * ctx_dft = nullptr;
    if (params.draft.model) {
        params.draft.cparams.ctx_other = ctx_tgt;
        ctx_dft = llama_init_from_model(params.draft.model, params.draft.cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s", "failed to create draft context\n");
            return nullptr;
        }
    }

    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        bool has_draft = !params.draft.mparams.path.empty();

        bool has_ngram_cache   = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);
        bool has_ngram_simple  = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        bool has_ngram_map_k   = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        bool has_ngram_map_k4v = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        bool has_ngram_mod     = (params.type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        bool has_draft_mtp     = (params.type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP);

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
        if (has_draft_mtp) {
            if (llama_model_has_mtp(llama_get_model(ctx_tgt))) {
                configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
            } else {
                LOG_WRN("%s: the model has no MTP head to draft with\n", __func__);
            }
        }
        if (has_draft) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_state>> impls = {};

    for (const common_speculative_config & config : configs) {
        LOG_DBG("%s: adding implementation %s\n", __func__, common_speculative_type_to_str(config.type).c_str());
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT: {
                const bool use_ckpt = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                impls.push_back(std::make_unique<common_speculative_state_draft>(config.type,
                    /* .ctx_tgt      = */ ctx_tgt,
                    /* .ctx_dft      = */ ctx_dft,
                    /* .replacements = */ params.draft.replacements,
                    /* .use_ckpt     = */ use_ckpt
                ));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_state_draft_mtp>(config.type, ctx_tgt));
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

llama_tokens common_speculative_draft(
        common_speculative * spec,
        const common_params_speculative & params,
        const llama_tokens & prompt_tgt, // specified in target model vocab
        llama_token id_last) {
    llama_tokens result;

    spec->curr_impl = nullptr; // reset current implementation

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(params, prompt_tgt, id_last, result);
            impl->n_call_draft++;
        }

        {
            const int n_min = impl->n_min(params);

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

            break; // we have a draft, so break out of the loop and return it.
        }
    }

    return result;
}

void common_speculative_accept(common_speculative * spec, uint16_t n_accepted) {
    common_speculative_state * impl = spec->curr_impl;
    if (n_accepted == 0 && (!impl || (impl->type != COMMON_SPECULATIVE_TYPE_EAGLE3 &&
            impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSISTANT))) {
        return;
    }

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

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
    if (spec == nullptr) {
        return 0;
    }

    int32_t n_min = 0;
    for (const auto & impl : spec->impls) {
        n_min = std::max(n_min, impl->n_min(params));
    }

    return n_min;
}

static void common_speculative_adapt_add(common_speculative_adapt & a, int n, double ms, double tokens) {
    const bool measured = n == a.last;
    a.last = n;
    if (!measured || n < 0 || ms <= 0.0) {
        return;
    }
    if (a.t_len.size() <= size_t(n)) {
        a.t_len.resize(n + 1, 0.0);
        a.n_len.resize(n + 1, 0.0);
        a.c_len.resize(n + 1, 0);
    }
    // the mean of the first measurements, then the recent ones weigh more
    const double w = std::max(common_speculative_adapt::rate, 1.0 / ++a.c_len[n]);
    a.t_len[n] += w * (ms - a.t_len[n]);
    a.n_len[n] += w * (tokens - a.n_len[n]);
}

void common_speculative_adapt::on_plain(double ms) {
    const int n = pending >= 0 ? pending : 0;
    common_speculative_adapt_add(*this, n, ms + (pending >= 0 ? pending_ms : 0.0), 1.0);
    pending = -1;
    pending_ms = 0.0;
}

void common_speculative_adapt::on_empty(int n_len, double draft_ms) {
    pending = n_len;
    pending_ms = draft_ms;
}

void common_speculative_adapt::on_block(int n_len, int n_accepted, double ms) {
    common_speculative_adapt_add(*this, n_len, ms, 1.0 + n_accepted);
    pending = -1;
    pending_ms = 0.0;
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

int common_speculative_adapt::choose(int n_min, int n_max) {
    if (n_max <= 0) {
        return 0;
    }
    n_min = std::clamp(n_min, 0, n_max);
    if (n_min == n_max) {
        return n_max;
    }
    const int n_lens = n_max - n_min + 1;
    if (hold > 0 && held >= 0) {
        --hold;
        return std::clamp(held, n_min, n_max);
    }
    if (n_warm < n_lens) {
        held = n_min + n_warm++;
    } else if (++n_best > probe_every) {
        // the next length other than the best, for a burst
        const int b = best(n_min, n_max);
        held = n_min + (b - n_min + 1 + n_probe++ % (n_lens - 1)) % n_lens;
        n_best = 0;
    } else {
        held = best(n_min, n_max);
        hold = 0;
        return held;
    }
    // a burst of a length other than the best: its measurements start again, the burst's replacing the old ones
    if (size_t(held) < c_len.size()) {
        c_len[held] = 0;
    }
    hold = burst - 1;
    return std::clamp(held, n_min, n_max);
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
