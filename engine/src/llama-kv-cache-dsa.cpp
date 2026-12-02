// SPDX-License-Identifier: MIT
// The two-cache DSA contract follows llama.cpp b12900 (cacc386).
#include "llama-kv-cache-dsa.h"

#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
llama_hparams indexer_hparams(const llama_hparams & model) {
    const auto width = model.indexer_head_size;
    if (!model.is_mla() || width < 64 || (width & (width - 1))) {
        throw std::invalid_argument("DSA requires MLA and a power-of-two indexer width of at least 64");
    }
    auto result = model;
    std::fill(result.n_head_kv_arr.begin(), result.n_head_kv_arr.end(), 1);
    result.n_embd_head_k_full = model.indexer_head_size;
    result.n_embd_head_v_full = model.indexer_head_size;
    result.n_embd_head_k_mla_impl = model.indexer_head_size;
    result.n_embd_head_v_mla_impl = model.indexer_head_size;
    // The graph owns indexer-specific RoPE and Hadamard rotation. A normal
    // MLA shift graph cannot rotate these cached keys.
    result.rope_type = LLAMA_ROPE_TYPE_NONE;
    return result;
}
} // namespace

llama_kv_cache_dsa::llama_kv_cache_dsa(const llama_model & model, ggml_type type_k, ggml_type type_v,
        bool v_trans, bool offload, bool unified, uint32_t kv_size, uint32_t n_seq_max, uint32_t n_pad,
        const layer_filter_cb & mla_layers, uint32_t n_grow,
        const layer_filter_cb & indexer_layers, bool indexer_hadamard, const layer_reuse_cb & reuse_mla) :
    hparams_indexer(indexer_hparams(model.hparams)),
    mla(model, type_k, type_v, v_trans, offload, unified, kv_size, n_seq_max, n_pad,
        0, LLAMA_SWA_TYPE_NONE, mla_layers, reuse_mla, "", n_grow),
    indexer(model, hparams_indexer, type_k, type_k, false, offload, unified, kv_size, n_seq_max, n_pad,
        0, LLAMA_SWA_TYPE_NONE, indexer_layers ? indexer_layers : mla_layers,
        nullptr, "idx_", mla.get_can_grow() ? n_grow : 0) {
    GGML_ASSERT(mla.get_size() == indexer.get_size());
    if (indexer_hadamard) {
        indexer.enable_indexer_rotation();
    }
}

llama_memory_context_ptr llama_kv_cache_dsa::init_batch(
        llama_batch_allocr & balloc, uint32_t n_ubatch, bool) {
    balloc.split_reset();
    std::vector<llama_ubatch> ubatches;
    while (true) {
        auto batch = mla.get_n_stream() == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true);
        if (!batch.n_tokens) { break; }
        ubatches.push_back(std::move(batch));
    }
    if (ubatches.empty() || balloc.get_n_used() != balloc.get_n_tokens()) {
        return std::make_unique<llama_kv_cache_dsa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    GGML_ASSERT(mla.get_size() == indexer.get_size());
    auto slots = mla.prepare(ubatches);
    if (slots.empty()) {
        return std::make_unique<llama_kv_cache_dsa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    auto ctx_mla = std::make_unique<llama_kv_cache_context>(&mla, slots, ubatches);
    auto ctx_indexer = std::make_unique<llama_kv_cache_context>(&indexer, std::move(slots), std::move(ubatches));
    return std::make_unique<llama_kv_cache_dsa_context>(std::move(ctx_mla), std::move(ctx_indexer));
}

llama_memory_context_ptr llama_kv_cache_dsa::init_full() {
    return std::make_unique<llama_kv_cache_dsa_context>(mla.init_full(), indexer.init_full());
}

llama_memory_context_ptr llama_kv_cache_dsa::init_update(llama_context * ctx, bool optimize) {
    if (mla.get_has_shift() || indexer.get_has_shift()) {
        return std::make_unique<llama_kv_cache_dsa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    return std::make_unique<llama_kv_cache_dsa_context>(mla.init_update(ctx, optimize), indexer.init_update(ctx, optimize));
}

void llama_kv_cache_dsa::clear(bool data) {
    mla.clear(data);
    indexer.clear(data);
}

bool llama_kv_cache_dsa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    const bool removed = mla.seq_rm(seq_id, p0, p1);
    const bool index_removed = indexer.seq_rm(seq_id, p0, p1);
    GGML_ASSERT(removed == index_removed);
    return removed;
}

void llama_kv_cache_dsa::seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    mla.seq_cp(src, dst, p0, p1);
    indexer.seq_cp(src, dst, p0, p1);
}

void llama_kv_cache_dsa::seq_keep(llama_seq_id seq_id) {
    mla.seq_keep(seq_id);
    indexer.seq_keep(seq_id);
}

void llama_kv_cache_dsa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mla.seq_add(seq_id, p0, p1, shift);
    indexer.seq_add(seq_id, p0, p1, shift);
}

void llama_kv_cache_dsa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int divisor) {
    mla.seq_div(seq_id, p0, p1, divisor);
    indexer.seq_div(seq_id, p0, p1, divisor);
}

llama_pos llama_kv_cache_dsa::seq_pos_min(llama_seq_id seq_id) const { return mla.seq_pos_min(seq_id); }
llama_pos llama_kv_cache_dsa::seq_pos_max(llama_seq_id seq_id) const { return mla.seq_pos_max(seq_id); }

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_dsa::memory_breakdown() const {
    auto result = mla.memory_breakdown();
    for (const auto & [type, bytes] : indexer.memory_breakdown()) { result[type] += bytes; }
    return result;
}

void llama_kv_cache_dsa::set_commit(const commit_cb & commit) {
    mla.set_commit(commit);
    indexer.set_commit(commit);
}

bool llama_kv_cache_dsa::set_kv_spill(const std::string & directory, uint32_t resident,
        const std::function<void(bool)> & synchronize) {
    if (resident >= mla.get_size_max()) { return true; }
    if (!can_spill() || resident < mla.get_size() || resident < indexer.get_size()) { return false; }
    return mla.set_kv_spill(directory, resident, synchronize) &&
           indexer.set_kv_spill(directory, resident, synchronize);
}

bool llama_kv_cache_dsa::can_spill() const { return mla.can_spill() && indexer.can_spill(); }

std::map<ggml_backend_dev_t, size_t> llama_kv_cache_dsa::kv_stage_bytes() const {
    auto result = mla.kv_stage_bytes();
    for (const auto & [device, bytes] : indexer.kv_stage_bytes()) { result[device] += bytes; }
    return result;
}

bool llama_kv_cache_dsa::get_can_grow() const { return mla.get_can_grow() && indexer.get_can_grow(); }

bool llama_kv_cache_dsa::cells_short(uint32_t n_tokens) const {
    return mla.cells_short(n_tokens) || indexer.cells_short(n_tokens);
}

bool llama_kv_cache_dsa::reserve_cells(uint32_t n_tokens) {
    const bool reserved = mla.reserve_cells(n_tokens);
    return indexer_follow() && reserved;
}

bool llama_kv_cache_dsa::fit_cells(uint32_t n_tokens) {
    const bool fitted = mla.fit_cells(n_tokens);
    return indexer_follow() && fitted;
}

uint32_t llama_kv_cache_dsa::get_generation() const { return mla.get_generation() + indexer.get_generation(); }

bool llama_kv_cache_dsa::indexer_follow() {
    const auto target = mla.get_size();
    indexer.trim_cells(target);
    if (indexer.grow_cells(target)) {
        GGML_ASSERT(indexer.get_size() == target);
        return true;
    }
    // Newly reserved slots contain no rows. During a state restore the
    // caller drops the affected sequence before finalizing this rollback.
    mla.trim_cells(indexer.get_size());
    return false;
}

void llama_kv_cache_dsa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    mla.state_write(io, seq_id, flags);
    indexer.state_write(io, seq_id, flags);
}

void llama_kv_cache_dsa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_kv_cache::slot_info_vec_t slots;
    try {
        mla.state_read_sinfo(io, seq_id, flags, &slots, nullptr);
        if (!indexer_follow()) {
            throw std::runtime_error("could not grow DSA indexer to the restored MLA slots");
        }
        indexer.state_read_sinfo(io, seq_id, flags, nullptr, &slots);
    } catch (...) {
        if (seq_id < 0) {
            clear(true);
        } else {
            seq_rm(seq_id, -1, -1);
        }
        mla.trim_cells(indexer.get_size());
        throw;
    }
}

bool llama_kv_cache_dsa::state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const {
    if (seq_id < 0 || static_cast<uint32_t>(seq_id) >= mla.get_n_seq_max() || n_tokens < 0) {
        return false;
    }
    const auto end = n_tokens - 1;
    const auto max = seq_pos_max(seq_id);
    return end == max || (end < max && mla.seq_has_range(seq_id, 0, end) && indexer.seq_has_range(seq_id, 0, end));
}

void llama_kv_cache_dsa::state_write_at(llama_io_write_i & io, llama_seq_id seq_id,
        llama_state_seq_flags flags, llama_pos n_tokens) const {
    if (!state_can_write_at(seq_id, n_tokens)) {
        throw std::runtime_error("the DSA cache cannot save this earlier sequence state");
    }
    const auto first = std::numeric_limits<llama_pos>::min();
    mla.state_write_range(io, seq_id, flags, first, n_tokens - 1);
    indexer.state_write_range(io, seq_id, flags, first, n_tokens - 1);
}

llama_pos llama_kv_cache_dsa::state_pos_min_at(llama_seq_id seq_id, llama_pos n_tokens) const {
    return n_tokens ? (n_tokens - 1 == seq_pos_max(seq_id) ? seq_pos_min(seq_id) : 0) : -1;
}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(llama_memory_context_ptr a, llama_memory_context_ptr b) :
    mla(std::move(a)), indexer(std::move(b)), status(llama_memory_status_combine(mla->get_status(), indexer->get_status())) {}

bool llama_kv_cache_dsa_context::next() {
    const bool more = mla->next();
    const bool more_index = indexer->next();
    GGML_ASSERT(more == more_index);
    return more;
}

bool llama_kv_cache_dsa_context::apply() {
    const bool applied = mla->apply();
    const bool index_applied = indexer->apply();
    return applied && index_applied;
}

bool llama_kv_cache_dsa_context::save_precompute() {
    const bool saved = mla->save_precompute();
    const bool index_saved = indexer->save_precompute();
    GGML_ASSERT(saved == index_saved);
    return saved;
}

bool llama_kv_cache_dsa_context::restore_precompute() noexcept {
    const bool index_restored = indexer->restore_precompute();
    const bool restored = mla->restore_precompute();
    return index_restored && restored;
}

void llama_kv_cache_dsa_context::discard_precompute() noexcept {
    if (mla) { mla->discard_precompute(); }
    if (indexer) { indexer->discard_precompute(); }
}

const llama_ubatch & llama_kv_cache_dsa_context::get_ubatch() const { return mla->get_ubatch(); }

const llama_kv_cache_context * llama_kv_cache_dsa_context::get_mla() const {
    return static_cast<const llama_kv_cache_context *>(mla.get());
}

const llama_kv_cache_context * llama_kv_cache_dsa_context::get_indexer() const {
    return static_cast<const llama_kv_cache_context *>(indexer.get());
}
