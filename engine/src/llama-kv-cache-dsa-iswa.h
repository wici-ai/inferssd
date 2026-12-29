#pragma once

#include "llama-kv-cache-dsa.h"
#include "llama-memory-recurrent.h"

#include <memory>
#include <vector>

//
// llama_kv_cache_dsa_iswa
//

// Ported from ggml-org/llama.cpp src/llama-kv-cache-dsa-iswa.h (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).
// Utilizes two child memories: llama_kv_cache_dsa for the full-attention (DSA) layers and llama_kv_cache for the SWA layers.

class llama_kv_cache_dsa_iswa : public llama_memory_i {
public:
    llama_kv_cache_dsa_iswa(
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
                     uint32_t   n_rs_seq = 0);

    ~llama_kv_cache_dsa_iswa() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    // fork: the MTP head's block lives in the DSA cache (MLA + indexer), leaving SWA and h_prev untouched
    llama_memory_i * get_mem_mtp() override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    void memory_initial_breakdown(
            bool dynamic_q8,
            uint32_t resident_cells,
            std::map<ggml_backend_buffer_type_t, size_t> & growable_out,
            std::map<ggml_backend_buffer_type_t, size_t> & fixed_out) const override;

    // fork: forward dynamic KV growth and spill hooks to both child caches
    void set_commit(const commit_cb & commit) override;
    void set_sync(const sync_cb & cb) override;
    bool set_kv_spill(std::shared_ptr<llama_kv_spill_budget> budget) override;
    std::map<ggml_backend_dev_t, size_t> kv_stage_bytes() const override;
    uint32_t max_context_cells() const override;
    bool can_spill() const override;
    bool spill_one_device_layer() override;
    bool cells_short(uint32_t n_tokens) const override;
    bool reserve_cells(uint32_t n_tokens) override;
    bool fit_cells(uint32_t n_tokens) override;
    bool get_can_grow() const override;
    uint32_t get_generation() const override;

    // state write/load

    void state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const override;
    void state_admit(const llama_state_rows & rows, llama_seq_id dest) override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;
    llama_pos state_pos_min_at(llama_seq_id seq_id, llama_pos n_tokens) const override;

    //
    // llama_kv_cache_dsa_iswa specific API
    //

    llama_kv_cache_dsa     * get_dsa()   const;
    llama_kv_cache         * get_swa()   const;
    llama_memory_recurrent * get_mtp_h() const;

private:
    void state_drop(llama_seq_id seq_id, llama_state_seq_flags flags);

    const bool unified;
    const bool swa_full;

    std::unique_ptr<llama_kv_cache_dsa>     kv_dsa;
    std::unique_ptr<llama_kv_cache>         kv_swa;
    // fork: rolling previous-token hidden state for embedded MTP blocks (hy_v4_flash), allocated only when n_mtp > 0
    std::unique_ptr<llama_memory_recurrent> mem_mtp_h;
};

class llama_kv_cache_dsa_iswa_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_kv_cache_dsa_iswa_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_kv_cache_dsa_iswa_context(llama_kv_cache_dsa_iswa * kv);

    // used to create an update context
    llama_kv_cache_dsa_iswa_context(
            llama_kv_cache_dsa_iswa * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_dsa_iswa_context(
            llama_kv_cache_dsa_iswa * kv,
            slot_info_vec_t sinfos_mla,
            slot_info_vec_t sinfos_lid,
            slot_info_vec_t sinfos_swa,
            std::vector<llama_ubatch> ubatches);

    ~llama_kv_cache_dsa_iswa_context() override;

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    bool save_precompute() override;
    bool restore_precompute() noexcept override;
    void discard_precompute() noexcept override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;
    bool                 is_kv_tensor_host_pinned(const ggml_tensor * t) const override;

    //
    // llama_kv_cache_dsa_iswa_context specific API
    //

    const llama_kv_cache_dsa_context     * get_dsa()   const;
    const llama_kv_cache_context         * get_swa()   const;
    const llama_memory_recurrent_context * get_mtp_h() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const llama_memory_context_ptr ctx_dsa;
    const llama_memory_context_ptr ctx_swa;
    const llama_memory_context_ptr ctx_mtp_h;

    const llama_memory_status status;
};
