// SPDX-License-Identifier: MIT
// Ported from llama.cpp 2e0d86bebc.
#pragma once

#include "llama-memory-hybrid.h"

#include "llama-kv-cache-kpool.h"

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer row per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both
// a row holds the token's raw indexer key and, in the last cell of a pool, the pool's pooled key

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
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
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* the states a sequence can roll back by (llama_memory_recurrent) */
                 uint32_t   n_rs_seq = 0);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    // the MTP head's block is a layer of the attention cache (and has no indexer rows)
    llama_memory_i * get_mem_mtp() override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // the attention cache's cells, and the indexer's with them (idx_follow)
    void set_commit(const commit_cb & commit) override;
    bool set_kv_spill(const std::string & directory, uint32_t resident,
                      const std::function<void(bool)> & synchronize) override;
    std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const override;
    bool can_spill() const override {
        return llama_memory_hybrid::can_spill() && (!get_mem_idx() || get_mem_idx()->can_spill());
    }
    bool cells_short(uint32_t n_tokens) const override;
    bool reserve_cells(uint32_t n_tokens) override;
    bool fit_cells(uint32_t n_tokens) override;
    bool get_can_grow() const override;
    uint32_t get_generation() const override;

    // state write/load

    void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const override;
    void state_admit(const llama_state_rows & rows, llama_seq_id dest) override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    void state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    llama_kv_cache_kpool * get_indexer() const { return indexer.get(); }

private:
    // the indexer cache's cells set to the attention cache's; false (the attention cache back to the indexer's) when
    // there is no memory for them
    bool idx_follow();

    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    const std::unique_ptr<llama_kv_cache_kpool> indexer;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    using kpool_access = llama_kv_cache_kpool_context::kpool_access;
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;
    llama_memory_status get_status() const override;

    bool save_precompute() override;
    bool restore_precompute() noexcept override;
    void discard_precompute() noexcept override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer. Update contexts carry pending copies but build no sparse graph.
    const llama_kv_cache_context * get_idx() const { return kpool.get_idx(); }

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const { return kpool.get_n_stream(); }

    // complete pools of kpool cells per sequence, scored as whole pools (qwen4exp QSA)
    uint32_t get_n_kpool    () const { return kpool.get_n_kpool(); } // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const { return kpool.get_n_kpool_new(); } // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const {
        return kpool.get_kpool_access(ctx, il, n_embd);
    }
    //   pool_cells    I32 [n_pool]         cell caching each pool's pooled key
    //   pool_idxs     I32 [kpool, n_pool]  member cells per pool, the n_kv sentinel for padded pools
    //   pool_mask     F16 [n_pool, n_tokens]
    //   tail_idxs     I32 [kpool - 1, n_tokens] the incomplete tail of each token, the n_kv sentinel for missing cells
    //   new_pool_idxs I32 [kpool*n_new]    members of the pools to re-pool this ubatch, kpool per pool
    //   new_pool_rep  I64 [n_new]          cell to write each new pooled key into
    //   new_pool_pos  I32 [4*n_new]        M-RoPE position of each new pool's first member
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
                         const llama_ubatch * ubatch) const;

private:
    llama_kv_cache_kpool_context kpool;
};
