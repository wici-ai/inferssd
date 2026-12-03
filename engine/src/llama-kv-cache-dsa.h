// SPDX-License-Identifier: MIT
#pragma once

#include "llama-hparams.h"
#include "llama-kv-cache.h"

#include <optional>

// DSA keeps independent MLA and Lightning key tensors at matching sequence
// cells. The MLA cache owns placement; the indexer mirrors its slot layout.
class llama_kv_cache_dsa final : public llama_memory_i {
public:
    struct sliding_window {
        uint32_t n_ubatch;
        bool full;
    };

    llama_kv_cache_dsa(const llama_model & model, ggml_type type_k, ggml_type type_v,
        bool v_trans, bool offload, bool unified, uint32_t kv_size, uint32_t n_seq_max, uint32_t n_pad,
        const layer_filter_cb & trunk, uint32_t n_grow = llama_kv_cache::n_grow_default,
        const layer_filter_cb & indexer_layers = {}, bool indexer_hadamard = true,
        const layer_reuse_cb & reuse_mla = {}, std::optional<sliding_window> window = std::nullopt);

    llama_memory_context_ptr init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override;
    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_update(llama_context * ctx, bool optimize) override;

    bool get_can_shift() const override { return false; }
    void clear(bool data) override;
    llama_seq_rm_tail get_seq_rm_tail() const override { return llama_seq_rm_tail::partial; }
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;
    void seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int divisor) override;
    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    void set_commit(const commit_cb & commit) override;
    bool set_kv_spill(const std::string & directory, uint32_t resident_cells,
        const std::function<void(bool)> & synchronize) override;
    bool can_spill() const override;
    std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const override;
    bool get_can_grow() const override;
    bool cells_short(uint32_t n_tokens) const override;
    bool reserve_cells(uint32_t n_tokens) override;
    bool fit_cells(uint32_t n_tokens) override;
    uint32_t get_generation() const override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const override;
    void state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) override;
    uint32_t state_write_at_align() const override;
    bool state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const override;
    void state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags,
        llama_pos n_tokens) const override;
    llama_pos state_pos_min_at(llama_seq_id seq_id, llama_pos n_tokens) const override;

    const llama_kv_cache & get_mla() const { return mla; }
    const llama_kv_cache & get_indexer() const { return indexer; }
    const llama_kv_cache * get_swa() const { return swa.get(); }

private:
    bool indexer_follow();
    llama_pos window_start(llama_pos n_tokens) const;

    const llama_hparams & hparams;
    const llama_hparams hparams_indexer;
    llama_kv_cache mla;
    llama_kv_cache indexer;
    std::unique_ptr<llama_kv_cache> swa;
};

class llama_kv_cache_dsa_context final : public llama_memory_context_i {
public:
    explicit llama_kv_cache_dsa_context(llama_memory_status status);
    llama_kv_cache_dsa_context(llama_memory_context_ptr mla, llama_memory_context_ptr indexer,
            llama_memory_context_ptr swa = nullptr);

    bool next() override;
    bool apply() override;
    bool save_precompute() override;
    bool restore_precompute() noexcept override;
    void discard_precompute() noexcept override;
    llama_memory_status get_status() const override { return status; }
    const llama_ubatch & get_ubatch() const override;

    const llama_kv_cache_context * get_mla() const;
    const llama_kv_cache_context * get_indexer() const;
    const llama_kv_cache_context * get_swa() const;

private:
    llama_memory_context_ptr mla;
    llama_memory_context_ptr indexer;
    llama_memory_context_ptr swa;
    llama_memory_status status;
};
