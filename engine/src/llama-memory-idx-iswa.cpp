// SPDX-License-Identifier: MIT
// Ported from llama.cpp PR #32517.
#include "llama-memory-idx-iswa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <cassert>

//
// llama_memory_idx_iswa
//

llama_memory_idx_iswa::llama_memory_idx_iswa(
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
    const layer_filter_cb & filter,
    const layer_filter_cb & filter_idx) :
    mem_attn(new llama_kv_cache_iswa(
        model, type_k, type_v, v_trans, offload, swa_full, unified,
        kv_size, n_seq_max, n_ubatch, 1, filter, nullptr)),
    mem_idx([&] {
        // the indexer mirrors the base child, so a SWA layer has no cells of its own to index
        for (uint32_t il = 0; il < model.hparams.n_layer; ++il) {
            GGML_ASSERT(!(filter_idx(il) && model.hparams.is_swa(il)) && "an indexer layer cannot be a SWA layer");
        }

        return new llama_kv_cache_kpool(
            model, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, 1, 0, LLAMA_SWA_TYPE_NONE, filter_idx,
            mem_attn->get_base()->get_can_grow() ? llama_kv_cache::n_grow_default : 0);
    }()) {}

llama_memory_context_ptr llama_memory_idx_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    auto batch = mem_attn->prepare_batch(balloc, n_ubatch, embd_all);
    if (batch.ubatches.empty()) {
        return std::make_unique<llama_memory_idx_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    auto index_slots = batch.base;
    return std::make_unique<llama_memory_idx_iswa_context>(
            this, std::move(batch.base), std::move(batch.swa), std::move(index_slots), std::move(batch.ubatches));
}

llama_memory_context_ptr llama_memory_idx_iswa::init_full() {
    return std::make_unique<llama_memory_idx_iswa_context>(this);
}

llama_memory_context_ptr llama_memory_idx_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_idx_iswa_context>(this, lctx, optimize);
}

bool llama_memory_idx_iswa::get_can_shift() const {
    // the indexer holds raw keys, so a shift never has to rotate them: only attention can refuse one
    return mem_attn->get_can_shift();
}

void llama_memory_idx_iswa::clear(bool data) {
    mem_attn->clear(data);
    mem_idx ->clear(data);
}

bool llama_memory_idx_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & mem_attn->seq_rm(seq_id, p0, p1);
    res = res & mem_idx ->seq_rm(seq_id, p0, p1);

    return res;
}

void llama_memory_idx_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_idx ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_idx_iswa::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_idx ->seq_keep(seq_id);
}

void llama_memory_idx_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_idx ->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_idx_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_idx ->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_idx_iswa::seq_pos_min(llama_seq_id seq_id) const {
    return mem_attn->seq_pos_min(seq_id);
}

llama_pos llama_memory_idx_iswa::seq_pos_max(llama_seq_id seq_id) const {
    return mem_attn->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_idx_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();

    for (const auto & buft_size : mem_idx->get_cache()->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }

    return mb;
}

void llama_memory_idx_iswa::set_commit(const commit_cb & commit) {
    mem_attn->set_commit(commit);
    mem_idx->get_cache()->set_commit(commit);
}

bool llama_memory_idx_iswa::cells_short(uint32_t n_tokens) const {
    return mem_attn->cells_short(n_tokens) || mem_idx->get_cache()->cells_short(n_tokens);
}

bool llama_memory_idx_iswa::reserve_cells(uint32_t n_tokens) {
    const bool ok = mem_attn->reserve_cells(n_tokens);
    return mem_idx->follow(*mem_attn->get_base()) && ok;
}

bool llama_memory_idx_iswa::fit_cells(uint32_t n_tokens) {
    const bool ok = mem_attn->fit_cells(n_tokens);
    return mem_idx->follow(*mem_attn->get_base()) && ok;
}

bool llama_memory_idx_iswa::get_can_grow() const {
    return mem_attn->get_can_grow() && mem_idx->get_cache()->get_can_grow();
}

uint32_t llama_memory_idx_iswa::get_generation() const {
    return mem_attn->get_generation() + mem_idx->get_cache()->get_generation();
}

void llama_memory_idx_iswa::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    mem_attn->state_admit(rows, dest);
    mem_idx->state_admit(rows, *mem_attn->get_base());
}

void llama_memory_idx_iswa::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    mem_attn->state_check(io, flags);
    mem_idx->state_check(io, flags);
}

void llama_memory_idx_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    mem_attn->state_write(io, seq_id, flags);

    // the indexer section goes last, so it is a pure suffix: an iSWA-only reader stops early instead of misparsing it
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
        mem_idx->get_cache()->state_write(io, seq_id, flags);
    }
}

void llama_memory_idx_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_kv_cache::slot_info_vec_t sinfos_base;

    try {
        mem_attn->state_read_sinfo(io, seq_id, flags, &sinfos_base);
        if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0) {
            if (!mem_idx->follow(*mem_attn->get_base(), true)) {
                throw llama_state_capacity_error("no memory for the indexer cache's cells");
            }
            mem_idx->state_read(io, seq_id, flags, sinfos_base);
        }
    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from both of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_idx_iswa::state_drop(llama_seq_id seq_id) {
    if (seq_id < 0) {
        clear(true);

        return;
    }

    mem_attn->seq_rm(seq_id, 0, -1);
    mem_idx->state_clear(seq_id);
}

llama_kv_cache_iswa * llama_memory_idx_iswa::get_mem_attn() const {
    return mem_attn.get();
}

llama_kv_cache_kpool * llama_memory_idx_iswa::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_idx_iswa_context
//

llama_memory_idx_iswa_context::llama_memory_idx_iswa_context(llama_memory_status status) :
    llama_kv_cache_iswa_context(status), status(status) {}

llama_memory_idx_iswa_context::llama_memory_idx_iswa_context(llama_memory_idx_iswa * mem) :
    llama_kv_cache_iswa_context(mem->get_mem_attn()),
    kpool(mem->get_mem_idx()),
    status(llama_memory_status_combine(llama_kv_cache_iswa_context::get_status(), kpool.get_status())) {}

llama_memory_idx_iswa_context::llama_memory_idx_iswa_context(
        llama_memory_idx_iswa * mem,
                llama_context * lctx,
                         bool   optimize) :
    llama_kv_cache_iswa_context(mem->get_mem_attn(), lctx, optimize),
    kpool(mem->get_mem_idx(), lctx, optimize),
    status(llama_memory_status_combine(llama_kv_cache_iswa_context::get_status(), kpool.get_status())) {}

llama_memory_idx_iswa_context::llama_memory_idx_iswa_context(
        llama_memory_idx_iswa * mem,
              slot_info_vec_t   sinfos_base,
              slot_info_vec_t   sinfos_swa,
              slot_info_vec_t   sinfos_idx,
    std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; the indexer gets a copy of its own
    llama_kv_cache_iswa_context(mem->get_mem_attn(), std::move(sinfos_base), std::move(sinfos_swa), ubatches),
    kpool(mem->get_mem_idx(), std::move(sinfos_idx), std::move(ubatches)),
    status(llama_memory_status_combine(llama_kv_cache_iswa_context::get_status(), kpool.get_status())) {}

bool llama_memory_idx_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    kpool.next();

    return llama_kv_cache_iswa_context::next();
}

bool llama_memory_idx_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    const bool res = llama_kv_cache_iswa_context::apply();

    return kpool.apply(res);
}

bool llama_memory_idx_iswa_context::save_precompute() {
    const bool base = llama_kv_cache_iswa_context::save_precompute();
    const bool idx = kpool.save_precompute();
    return base && idx;
}

bool llama_memory_idx_iswa_context::restore_precompute() noexcept {
    const bool idx = kpool.restore_precompute();
    const bool base = llama_kv_cache_iswa_context::restore_precompute();
    return base && idx;
}

void llama_memory_idx_iswa_context::discard_precompute() noexcept {
    llama_kv_cache_iswa_context::discard_precompute();
    kpool.discard_precompute();
}

llama_memory_status llama_memory_idx_iswa_context::get_status() const {
    return status;
}
