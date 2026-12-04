// SPDX-License-Identifier: MIT
// Ported from llama.cpp 2e0d86bebc.
#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
                 uint32_t   n_rs_seq) :
    llama_memory_hybrid(
        model,
        type_k, type_v, v_trans, kv_size, n_pad, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, offload, unified,
        filter_attn, filter_recr, llama_kv_cache::n_grow_default, n_rs_seq),
    indexer(filter_idx ? std::make_unique<llama_kv_cache_kpool>(
        model, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max, n_pad, n_swa, swa_type,
        filter_idx, get_mem_attn()->get_can_grow() ? llama_kv_cache::n_grow_default : 0) : nullptr) {
    GGML_ASSERT(!get_mem_idx() || get_mem_idx()->get_size() >= get_mem_attn()->get_size());
}

void llama_memory_hybrid_idx::set_commit(const commit_cb & commit) {
    llama_memory_hybrid::set_commit(commit);
    if (get_mem_idx()) {
        get_mem_idx()->set_commit(commit);
    }
}

bool llama_memory_hybrid_idx::set_kv_spill(const std::string & directory, uint32_t resident,
                                          const std::function<void(bool)> & synchronize) {
    return llama_memory_hybrid::set_kv_spill(directory, resident, synchronize) &&
           (!get_mem_idx() || get_mem_idx()->set_kv_spill(directory, resident, synchronize));
}

std::map<ggml_backend_dev_t, size_t> llama_memory_hybrid_idx::kv_stage_bytes() const {
    auto result = llama_memory_hybrid::kv_stage_bytes();
    if (get_mem_idx()) {
        for (const auto & [device, bytes] : get_mem_idx()->kv_stage_bytes()) {
            result[device] += bytes;
        }
    }
    return result;
}

bool llama_memory_hybrid_idx::cells_short(uint32_t n_tokens) const {
    return llama_memory_hybrid::cells_short(n_tokens) || (get_mem_idx() && get_mem_idx()->cells_short(n_tokens));
}

bool llama_memory_hybrid_idx::reserve_cells(uint32_t n_tokens) {
    const bool attn = llama_memory_hybrid::reserve_cells(n_tokens);
    return idx_follow() && attn;
}

bool llama_memory_hybrid_idx::fit_cells(uint32_t n_tokens) {
    const bool attn = llama_memory_hybrid::fit_cells(n_tokens);
    return idx_follow() && attn;
}

bool llama_memory_hybrid_idx::get_can_grow() const {
    return llama_memory_hybrid::get_can_grow() && (!get_mem_idx() || get_mem_idx()->get_can_grow());
}

uint32_t llama_memory_hybrid_idx::get_generation() const {
    return llama_memory_hybrid::get_generation() + (get_mem_idx() ? get_mem_idx()->get_generation() : 0);
}

// The indexer holds the cells the attention cache holds, cell j one token in both: grown to them, and the ones past them
// given back. Without memory for its growth, the attention cache gives back the cells it just took, which hold nothing.
bool llama_memory_hybrid_idx::idx_follow() {
    return !indexer || indexer->follow(*get_mem_attn());
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    auto batch = prepare_batch(balloc, n_ubatch, embd_all);
    if (batch.ubatches.empty()) {
        return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    auto index_slots = indexer ? batch.attention : llama_kv_cache::slot_info_vec_t{};
    return std::make_unique<llama_memory_hybrid_idx_context>(
            this, std::move(batch.attention), std::move(index_slots), std::move(batch.ubatches));
}

llama_memory_i * llama_memory_hybrid_idx::get_mem_mtp() {
    return get_mem_attn();
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (indexer) {
        indexer->clear(data);
    }
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (indexer) {
        indexer->seq_rm(seq_id, p0, p1);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (indexer) {
        indexer->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (indexer) {
        indexer->seq_keep(seq_id);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (indexer) {
        indexer->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (indexer) {
        indexer->seq_div(seq_id, p0, p1, d);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (get_mem_idx()) {
        for (const auto & buft_size : get_mem_idx()->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    llama_memory_hybrid::state_admit(rows, dest);
    if (indexer) {
        indexer->state_admit(rows, *get_mem_attn());
    }
}

void llama_memory_hybrid_idx::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_check(io, flags);
    if (indexer) {
        indexer->state_check(io, flags);
    }
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    // The indexer mirrors the attention cache, so it uses the same PARTIAL_ONLY gate.
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        if (get_mem_idx()) {
            get_mem_idx()->state_write(io, seq_id, flags);
        }
    }

}

void llama_memory_hybrid_idx::state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const {
    llama_memory_hybrid::state_write_at(io, seq_id, flags, n_tokens);
    // The indexer suffix mirrors the attention cells included in the prefix.
    if (get_mem_idx() && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        get_mem_idx()->state_write_range(io, seq_id, flags, std::numeric_limits<llama_pos>::min(), n_tokens - 1);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_kv_cache::slot_info_vec_t attention_slots;
    try {
        state_read_sinfo(io, seq_id, flags, indexer ? &attention_slots : nullptr);
        if (indexer && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (!indexer->follow(*get_mem_attn(), true)) {
                throw llama_state_capacity_error("no memory for the indexer cache's cells");
            }
            indexer->state_read(io, seq_id, flags, attention_slots);
        }
    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->seq_rm(seq_id, -1, -1);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (indexer) {
        indexer->state_clear(seq_id);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return indexer ? indexer->get_cache() : nullptr;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem), kpool(mem->get_indexer()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem, llama_context * lctx, bool optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize), kpool(mem->get_indexer(), lctx, optimize) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem, slot_info_vec_t sinfos_attn, slot_info_vec_t sinfos_idx,
        std::vector<llama_ubatch> ubatches) :
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    kpool(mem->get_indexer(), std::move(sinfos_idx), std::move(ubatches)) {}

bool llama_memory_hybrid_idx_context::next() {
    kpool.next();
    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    return kpool.apply(llama_memory_hybrid_context::apply());
}

bool llama_memory_hybrid_idx_context::save_precompute() {
    const bool base = llama_memory_hybrid_context::save_precompute();
    const bool idx = kpool.save_precompute();
    return base && idx;
}

bool llama_memory_hybrid_idx_context::restore_precompute() noexcept {
    const bool idx = kpool.restore_precompute();
    const bool base = llama_memory_hybrid_context::restore_precompute();
    return base && idx;
}

void llama_memory_hybrid_idx_context::discard_precompute() noexcept {
    llama_memory_hybrid_context::discard_precompute();
    kpool.discard_precompute();
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const auto status = llama_memory_hybrid_context::get_status();
    return get_idx() ? llama_memory_status_combine(status, kpool.get_status()) : status;
}

void llama_memory_hybrid_idx_context::set_input_kpool(
        ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
        const llama_ubatch * ubatch) const {
    kpool.set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                          ubatch, new_pool_pos);
}
