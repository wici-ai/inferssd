#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP

#include "llama.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ssd { struct runtime_services; }

struct llama_ssd_device_shortfall {
    ggml_backend_dev_t device = nullptr;
    uint64_t free_bytes = 0;
};

// Return a typed device admission failure from this load, after tokenizer and mappings are live.
LLAMA_API llama_model * llama_model_load_paths(const std::vector<std::string> & paths,
        llama_model_params params, llama_ssd_device_shortfall * shortfall = nullptr);
LLAMA_API llama_model * llama_model_load_paths_shared_weights(const std::vector<std::string> & paths,
        llama_model_params params, llama_ssd_device_shortfall * shortfall, const struct ggml_ssd_weights * shared_weights);

// Borrowed by the native projector. Its context must be freed before this one.
LLAMA_API const ssd::runtime_services * llama_ssd_context_services(const llama_context * ctx);

// Preserve SSD policy for a separate auxiliary model that owns its own experts and has
// no separate telemetry file. Free the snapshot with llama_ssd_options_free.
LLAMA_API llama_ssd_options * llama_ssd_options_for_auxiliary_context(const llama_ssd_options * options);
LLAMA_API bool llama_ssd_options_can_infer_experts(const llama_ssd_options * options);
// Resolve the CLI alias on the fresh snapshot. Returns false if it already selects expert sources.
LLAMA_API bool llama_ssd_options_make_empty_expert_source_explicit(llama_ssd_options & options, const char * option);
LLAMA_API llama_ssd_options * llama_ssd_options_with_expert_sources(const llama_ssd_options * options,
        const std::vector<std::string> & paths);
LLAMA_API std::vector<std::string> llama_ssd_grouped_expert_sources(const std::vector<std::string> & paths,
        const llama_model_params & params);

// Device capability and live host room are independent observations.
LLAMA_API bool llama_ssd_device_shares_host_memory(ggml_backend_dev_t device);
LLAMA_API bool llama_ssd_host_room(uint64_t & available);
LLAMA_API bool llama_ssd_host_room_after_device_fit(uint64_t & available, uint64_t planned_device_commit,
        uint64_t * device_shortage = nullptr);
// Preferred placements preserve the shared ledger's floor and reserve. Hard room also admits indispensable work.
// The shortage measures outstanding host work and pending device commit without deducting work from either room.
struct llama_ssd_host_fit_limits { uint64_t preferred, hard, preferred_shortage; };
LLAMA_API llama_ssd_host_fit_limits llama_ssd_host_fit(const llama_ssd_options * options,
        uint64_t planned_device_commit, uint64_t caller_cap, uint64_t host_work = 0);
LLAMA_API uint32_t llama_prefill_ubatch_search(uint32_t target, uint32_t granularity,
        const std::function<bool(uint32_t)> & reserve);
LLAMA_API bool llama_ssd_device_charges_host_commit(ggml_backend_dev_t device);
// Device admission headroom before loading the context, after its unallocated work.
LLAMA_API uint64_t llama_ssd_device_commit_room(const llama_ssd_options * options, uint64_t pending_bytes);
LLAMA_API uint64_t llama_model_ssd_deferred_bytes(const llama_model * model);
enum class llama_seq_rm_tail {
    unknown,
    partial,
    full_only,
};

// Classify removal of a populated sequence's proper tail. Unknown requires a runtime probe.
LLAMA_API llama_seq_rm_tail llama_context_seq_rm_tail(const llama_context * ctx);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// Draft-model staging APIs. These remain in llama-ext until the speculative API stabilizes.
LLAMA_API void llama_set_embeddings_nextn(
        struct llama_context * ctx, bool value, bool masked);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// The draft head of a model loaded with llama_model_params.mtp: whether it has one, and the width of the hidden
// states it reads (llama_get_embeddings_nextn_ith rows).
LLAMA_API bool    llama_model_has_mtp (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_embd_h(const struct llama_model * model);

// A draft step of the model's MTP head: the batch's tokens, each with the hidden state of the position before it in h
// (llama_model_n_embd_h floats a token, in batch order), the model's or an earlier step's. The step enters the
// head's attention cache alone, so llama_memory_seq_rm takes its positions back out; its logits and hidden states
// are the outputs as a decode's are. Returns as llama_decode.
// Decode paired target-conditioned inputs for a standalone draft.

LLAMA_API int32_t llama_decode_mtp(struct llama_context * ctx, struct llama_batch batch, const float * h);

LLAMA_API void llama_set_embeddings_layer_inp(
        struct llama_context * ctx, uint32_t lid, bool value);
// Only for graph implementations that gather their selected output rows at every requested layer.
LLAMA_API float * llama_get_embeddings_layer_inp(
        struct llama_context * ctx, uint32_t lid);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

LLAMA_API const int32_t * llama_model_target_layer_ids(const struct llama_model * model);
LLAMA_API uint32_t llama_model_target_layer_ids_n(const struct llama_model * model);
LLAMA_API struct ggml_ssd_weights * llama_model_ssd_weights(const struct llama_model * model);
