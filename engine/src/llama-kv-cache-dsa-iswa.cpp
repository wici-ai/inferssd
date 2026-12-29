#include "llama-kv-cache-dsa-iswa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <unordered_map>

//
// llama_kv_cache_dsa_iswa
//

// Ported from ggml-org/llama.cpp src/llama-kv-cache-dsa-iswa.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).
// Fork adaptations are marked "fork:".

llama_kv_cache_dsa_iswa::llama_kv_cache_dsa_iswa(
        const llama_model & model,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
                 uint32_t   n_pad,
    const layer_filter_cb & filter_mla,
    const layer_filter_cb & filter_lid,
    const  layer_reuse_cb & reuse,
                 uint32_t   n_rs_seq) : unified(unified), swa_full(swa_full) {

    const auto & hparams = model.hparams;

    // chain filters
    const layer_filter_cb filter_dsa = [&](int32_t il) {
        if (filter_mla && !filter_mla(il)) {
            return false;
        }

        return !hparams.is_swa(il);
    };

    const layer_filter_cb filter_swa = [&](int32_t il) {
        if (filter_mla && !filter_mla(il)) {
            return false;
        }

        return hparams.is_swa(il);
    };

    const uint32_t size_dsa = kv_size;

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min(size_dsa, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = size_dsa;
    }

    LLAMA_LOG_INFO("%s: creating DSA KV cache, size = %u cells\n", __func__, size_dsa);

    kv_dsa = std::make_unique<llama_kv_cache_dsa>(
            model, type_k, type_v,
            v_trans, offload, unified, size_dsa, n_seq_max, n_pad,
            0, LLAMA_SWA_TYPE_NONE, filter_dsa, filter_lid, reuse);

    LLAMA_LOG_INFO("%s: creating SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = std::make_unique<llama_kv_cache>(
            model, hparams, type_k, type_v,
            v_trans, offload, unified, size_swa, n_seq_max, n_pad,
            hparams.n_swa, hparams.swa_type, filter_swa, reuse,
            "", llama_kv_cache::n_grow_default, nullptr, 1, swa_full);

    if (hparams.n_mtp > 0) {
        const layer_filter_cb filter_none = [](int32_t) { return false; };
        mem_mtp_h = std::make_unique<llama_memory_recurrent>(
                model, GGML_TYPE_F32, GGML_TYPE_F32, offload,
                std::max<uint32_t>(1u, n_seq_max), n_seq_max, n_rs_seq, filter_none);
    }
}

void llama_kv_cache_dsa_iswa::clear(bool data) {
    kv_dsa->clear(data);
    kv_swa->clear(data);
    if (mem_mtp_h) {
        mem_mtp_h->clear(data);
    }
}

bool llama_kv_cache_dsa_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Check the rolling MTP hidden state first so an unsupported partial removal leaves KV intact.
    if (mem_mtp_h && !mem_mtp_h->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    bool res = true;

    res = res & kv_dsa->seq_rm(seq_id, p0, p1);
    res = res & kv_swa->seq_rm(seq_id, p0, p1);

    return res;
}

void llama_kv_cache_dsa_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_dsa->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    if (mem_mtp_h) {
        mem_mtp_h->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_kv_cache_dsa_iswa::seq_keep(llama_seq_id seq_id) {
    kv_dsa->seq_keep(seq_id);
    kv_swa->seq_keep(seq_id);
    if (mem_mtp_h) {
        mem_mtp_h->seq_keep(seq_id);
    }
}

void llama_kv_cache_dsa_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_dsa->seq_add(seq_id, p0, p1, shift);
    kv_swa->seq_add(seq_id, p0, p1, shift);
    if (mem_mtp_h) {
        mem_mtp_h->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_kv_cache_dsa_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_dsa->seq_div(seq_id, p0, p1, d);
    kv_swa->seq_div(seq_id, p0, p1, d);
    if (mem_mtp_h) {
        mem_mtp_h->seq_div(seq_id, p0, p1, d);
    }
}

llama_pos llama_kv_cache_dsa_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the DSA cache is a superset of the SWA cache; when a rolling MTP hidden state is present,
    // the sequence cannot be truncated earlier than the recurrent hidden-state floor either
    llama_pos pos_min = kv_swa->seq_pos_min(seq_id);
    if (mem_mtp_h) {
        pos_min = std::max(pos_min, mem_mtp_h->seq_pos_min(seq_id));
    }
    return pos_min;
}

llama_pos llama_kv_cache_dsa_iswa::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos pos_max = kv_swa->seq_pos_max(seq_id);
    if (mem_mtp_h) {
        pos_max = std::min(pos_max, mem_mtp_h->seq_pos_max(seq_id));
    }
    return pos_max;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_dsa_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_dsa->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    if (mem_mtp_h) {
        for (const auto & buft_size : mem_mtp_h->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    return mb;
}

void llama_kv_cache_dsa_iswa::memory_initial_breakdown(
        bool dynamic_q8,
        uint32_t resident_cells,
        std::map<ggml_backend_buffer_type_t, size_t> & growable_out,
        std::map<ggml_backend_buffer_type_t, size_t> & fixed_out) const {
    kv_dsa->memory_initial_breakdown(dynamic_q8, resident_cells, growable_out, fixed_out);
    kv_swa->memory_initial_breakdown(dynamic_q8, resident_cells, growable_out, fixed_out);
    if (mem_mtp_h) {
        mem_mtp_h->memory_initial_breakdown(dynamic_q8, resident_cells, growable_out, fixed_out);
    }
}

void llama_kv_cache_dsa_iswa::set_commit(const commit_cb & commit) {
    kv_dsa->set_commit(commit);
    kv_swa->set_commit(commit);
    if (mem_mtp_h) {
        mem_mtp_h->set_commit(commit);
    }
}

void llama_kv_cache_dsa_iswa::set_sync(const sync_cb & cb) {
    kv_dsa->set_sync(cb);
    kv_swa->set_sync(cb);
}

bool llama_kv_cache_dsa_iswa::set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) {
    return kv_dsa->set_kv_spill(budget) &&
           kv_swa->set_kv_spill(std::move(budget));
}

std::map<ggml_backend_dev_t, size_t> llama_kv_cache_dsa_iswa::kv_stage_bytes() const {
    auto result = kv_dsa->kv_stage_bytes();
    for (const auto & [device, bytes] : kv_swa->kv_stage_bytes()) {
        result[device] = std::max(result[device], bytes);
    }
    return result;
}

uint32_t llama_kv_cache_dsa_iswa::max_context_cells() const {
    uint32_t limit = kv_dsa->max_context_cells();
    const uint32_t swa_limit = kv_swa->max_context_cells();
    if (swa_full || swa_limit < kv_swa->get_size_max()) {
        limit = std::min(limit, swa_limit);
    }
    return limit;
}

bool llama_kv_cache_dsa_iswa::can_spill() const {
    return kv_dsa->can_spill() && kv_swa->can_spill();
}

bool llama_kv_cache_dsa_iswa::spill_one_device_layer() {
    return kv_dsa->spill_one_device_layer() || kv_swa->spill_one_device_layer();
}

bool llama_kv_cache_dsa_iswa::cells_short(uint32_t n_tokens) const {
    return kv_dsa->cells_short(n_tokens) || kv_swa->cells_short(n_tokens);
}

bool llama_kv_cache_dsa_iswa::reserve_cells(uint32_t n_tokens) {
    return kv_dsa->reserve_cells(n_tokens) && kv_swa->reserve_cells(n_tokens);
}

bool llama_kv_cache_dsa_iswa::fit_cells(uint32_t n_tokens) {
    return kv_dsa->fit_cells(n_tokens) && kv_swa->fit_cells(n_tokens);
}

bool llama_kv_cache_dsa_iswa::get_can_grow() const {
    return kv_dsa->get_can_grow() && kv_swa->get_can_grow();
}

uint32_t llama_kv_cache_dsa_iswa::get_generation() const {
    return kv_dsa->get_generation() + kv_swa->get_generation();
}

llama_memory_context_ptr llama_kv_cache_dsa_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // first try simple split (only when no rolling MTP hidden state requires equal-seq ubatches)
    do {
        if (!unified || mem_mtp_h) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_mla = kv_dsa->get_mla()->prepare(ubatches);
        if (sinfos_mla.empty()) {
            break;
        }

        // fork: mirror MLA slot layout verbatim so cell indices stay aligned across both DSA caches
        auto sinfos_lid = sinfos_mla;

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_mla.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_dsa_iswa_context>(
                this, std::move(sinfos_mla), std::move(sinfos_lid), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            // fork: split_equal takes 2 args in this tree (no n_keep_tail parameter)
            auto ubatch = (mem_mtp_h && embd_all)
                ? balloc.split_seq_exact(n_ubatch)
                : balloc.split_equal(n_ubatch, !unified);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // Preserve each sequence's exclusive verification block in one ubatch when rollback planes are enabled:
        // unequal sequence lengths under split_equal can peel off early rows and overwrite rollback history.
        const uint32_t max_rollback = (mem_mtp_h && n_ubatch > 0)
            ? std::min<uint32_t>(mem_mtp_h->n_rs_seq, n_ubatch - 1)
            : 0;
        if (mem_mtp_h && !embd_all && max_rollback > 0 && ubatches.size() > 1) {
            std::unordered_map<llama_seq_id, uint32_t> total_toks;
            std::unordered_map<llama_seq_id, uint32_t> last_toks;
            for (const auto & ub : ubatches) {
                for (uint32_t s = 0; s < ub.n_seqs; ++s) {
                    const uint32_t i = s * ub.n_seq_tokens;
                    if (ub.n_seq_id[i] == 1) {
                        const llama_seq_id seq_id = ub.seq_id[i][0];
                        total_toks[seq_id] += ub.n_seq_tokens;
                        last_toks[seq_id]   = ub.n_seq_tokens;
                    } else {
                        // A shared prefix row cannot be rolled back; reset any earlier count for its sequences.
                        for (int32_t j = 0; j < ub.n_seq_id[i]; ++j) {
                            const llama_seq_id seq_id = ub.seq_id[i][j];
                            total_toks[seq_id] = 0;
                            last_toks[seq_id]  = 0;
                        }
                    }
                }
            }
            bool split_rollback = false;
            for (const auto & [seq_id, total] : total_toks) {
                const uint32_t need = std::min<uint32_t>(total, 1u + max_rollback);
                if (need >= 2 && last_toks[seq_id] < need) {
                    split_rollback = true;
                    break;
                }
            }
            if (split_rollback) {
                const auto saved_out_ids = balloc.get_out_ids();
                balloc.split_reset();
                std::vector<llama_ubatch> seq_ubatches;
                while (true) {
                    auto ub = balloc.split_seq_exact(n_ubatch);
                    if (ub.n_tokens == 0) {
                        break;
                    }
                    seq_ubatches.push_back(std::move(ub)); // NOLINT
                }
                if (balloc.get_n_used() == balloc.get_n_tokens() && mem_mtp_h->prepare(seq_ubatches)) {
                    ubatches = std::move(seq_ubatches);
                } else {
                    balloc.get_out_ids() = saved_out_ids;
                }
            }
        }

        if (mem_mtp_h && !mem_mtp_h->prepare(ubatches)) {
            break;
        }

        auto sinfos_mla = kv_dsa->get_mla()->prepare(ubatches);
        if (sinfos_mla.empty()) {
            break;
        }

        // fork: mirror MLA slot layout verbatim so cell indices stay aligned across both DSA caches
        auto sinfos_lid = sinfos_mla;

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_mla.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_dsa_iswa_context>(
                this, std::move(sinfos_mla), std::move(sinfos_lid), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_dsa_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_dsa_iswa::init_full() {
    return std::make_unique<llama_kv_cache_dsa_iswa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_dsa_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_dsa_iswa_context>(this, lctx, optimize);
}

llama_memory_i * llama_kv_cache_dsa_iswa::get_mem_mtp() {
    return mem_mtp_h ? kv_dsa.get() : nullptr;
}

bool llama_kv_cache_dsa_iswa::get_can_shift() const {
    return kv_dsa->get_can_shift() &&
           kv_swa->get_can_shift() &&
           (!mem_mtp_h || mem_mtp_h->get_can_shift()) &&
           kv_dsa->get_mla()->get_size_max() == kv_swa->get_size_max();
}

void llama_kv_cache_dsa_iswa::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        kv_dsa->state_check(io, flags);
    }
    kv_swa->state_check(io, flags);
    if (mem_mtp_h) {
        mem_mtp_h->state_check(io, flags);
    }
}

void llama_kv_cache_dsa_iswa::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    kv_dsa->state_admit(rows, dest);
    kv_swa->state_admit(rows, dest);
    if (mem_mtp_h) {
        mem_mtp_h->state_admit(rows, dest);
    }
}

void llama_kv_cache_dsa_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        kv_dsa->state_write(io, seq_id, flags);
    }
    kv_swa->state_write(io, seq_id, flags);
    if (mem_mtp_h) {
        mem_mtp_h->state_write(io, seq_id, flags);
    }
}

void llama_kv_cache_dsa_iswa::state_drop(llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (seq_id < 0) {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            kv_dsa->clear(true);
        }
        kv_swa->clear(true);
        if (mem_mtp_h) {
            mem_mtp_h->clear(true);
        }
        return;
    }
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        kv_dsa->seq_rm(seq_id, -1, -1);
    }
    kv_swa->seq_rm(seq_id, -1, -1);
    if (mem_mtp_h) {
        mem_mtp_h->seq_rm(seq_id, -1, -1);
    }
}

void llama_kv_cache_dsa_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    try {
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            kv_dsa->state_read(io, seq_id, flags);
        }
        kv_swa->state_read(io, seq_id, flags);
        if (mem_mtp_h) {
            mem_mtp_h->state_read(io, seq_id, flags);
        }
    } catch (...) {
        state_drop(seq_id, flags);
        throw;
    }
}

llama_pos llama_kv_cache_dsa_iswa::state_pos_min_at(llama_seq_id seq_id, llama_pos n_tokens) const {
    if (mem_mtp_h) {
        return mem_mtp_h->state_pos_min_at(seq_id, n_tokens);
    }
    if (seq_id >= 0 && n_tokens == seq_pos_max(seq_id) + 1) {
        return kv_swa->state_pos_min_at(seq_id, n_tokens);
    }
    return n_tokens - 1;
}

llama_kv_cache_dsa * llama_kv_cache_dsa_iswa::get_dsa() const {
    return kv_dsa.get();
}

llama_kv_cache * llama_kv_cache_dsa_iswa::get_swa() const {
    return kv_swa.get();
}

llama_memory_recurrent * llama_kv_cache_dsa_iswa::get_mtp_h() const {
    return mem_mtp_h.get();
}

//
// llama_kv_cache_dsa_iswa_context
//

llama_kv_cache_dsa_iswa_context::llama_kv_cache_dsa_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_dsa_iswa_context::llama_kv_cache_dsa_iswa_context(
        llama_kv_cache_dsa_iswa * kv) :
    ctx_dsa(kv->get_dsa()->init_full()),
    ctx_swa(kv->get_swa()->init_full()),
    ctx_mtp_h(kv->get_mtp_h() ? kv->get_mtp_h()->init_full() : nullptr),
    status(llama_memory_status_combine(
            llama_memory_status_combine(ctx_dsa->get_status(), ctx_swa->get_status()),
            ctx_mtp_h ? ctx_mtp_h->get_status() : LLAMA_MEMORY_STATUS_SUCCESS)) {
}

llama_kv_cache_dsa_iswa_context::llama_kv_cache_dsa_iswa_context(
        llama_kv_cache_dsa_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    ctx_dsa(kv->get_dsa()->init_update(lctx, optimize)),
    ctx_swa(kv->get_swa()->init_update(lctx, optimize)),
    ctx_mtp_h(kv->get_mtp_h() ? kv->get_mtp_h()->init_update(lctx, optimize) : nullptr),
    status(llama_memory_status_combine(
            llama_memory_status_combine(ctx_dsa->get_status(), ctx_swa->get_status()),
            ctx_mtp_h ? ctx_mtp_h->get_status() : LLAMA_MEMORY_STATUS_NO_UPDATE)) {
}

llama_kv_cache_dsa_iswa_context::llama_kv_cache_dsa_iswa_context(
        llama_kv_cache_dsa_iswa * kv,
        slot_info_vec_t sinfos_mla,
        slot_info_vec_t sinfos_lid,
        slot_info_vec_t sinfos_swa,
        std::vector<llama_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_dsa(new llama_kv_cache_dsa_context(kv->get_dsa(), std::move(sinfos_mla), std::move(sinfos_lid), this->ubatches)),
    ctx_swa(new llama_kv_cache_context(kv->get_swa(), std::move(sinfos_swa), this->ubatches)),
    ctx_mtp_h(kv->get_mtp_h() ? new llama_memory_recurrent_context(kv->get_mtp_h(), this->ubatches) : nullptr),
    status(llama_memory_status_combine(
            llama_memory_status_combine(ctx_dsa->get_status(), ctx_swa->get_status()),
            ctx_mtp_h ? ctx_mtp_h->get_status() : LLAMA_MEMORY_STATUS_SUCCESS)) {
}

llama_kv_cache_dsa_iswa_context::~llama_kv_cache_dsa_iswa_context() = default;

bool llama_kv_cache_dsa_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_dsa->next();
    ctx_swa->next();
    if (ctx_mtp_h) {
        ctx_mtp_h->next();
    }

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_dsa_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_dsa->apply();
    res = res & ctx_swa->apply();
    if (ctx_mtp_h) {
        res = res & ctx_mtp_h->apply();
    }

    return res;
}

bool llama_kv_cache_dsa_iswa_context::save_precompute() {
    const bool dsa = ctx_dsa->save_precompute();
    const bool swa = ctx_swa->save_precompute();
    const bool mtp = !ctx_mtp_h || ctx_mtp_h->save_precompute();
    return dsa && swa && mtp;
}

bool llama_kv_cache_dsa_iswa_context::restore_precompute() noexcept {
    const bool mtp = !ctx_mtp_h || ctx_mtp_h->restore_precompute();
    const bool swa = ctx_swa->restore_precompute();
    const bool dsa = ctx_dsa->restore_precompute();
    return dsa && swa && mtp;
}

void llama_kv_cache_dsa_iswa_context::discard_precompute() noexcept {
    if (ctx_mtp_h) {
        ctx_mtp_h->discard_precompute();
    }
    ctx_dsa->discard_precompute();
    ctx_swa->discard_precompute();
}

llama_memory_status llama_kv_cache_dsa_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_dsa_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

bool llama_kv_cache_dsa_iswa_context::is_kv_tensor_host_pinned(const ggml_tensor * t) const {
    return (ctx_dsa != nullptr && ctx_dsa->is_kv_tensor_host_pinned(t)) ||
           (ctx_swa != nullptr && ctx_swa->is_kv_tensor_host_pinned(t));
}

const llama_kv_cache_dsa_context * llama_kv_cache_dsa_iswa_context::get_dsa() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_dsa_context *>(ctx_dsa.get());
}

const llama_kv_cache_context * llama_kv_cache_dsa_iswa_context::get_swa() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa.get());
}

const llama_memory_recurrent_context * llama_kv_cache_dsa_iswa_context::get_mtp_h() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_memory_recurrent_context *>(ctx_mtp_h.get());
}
