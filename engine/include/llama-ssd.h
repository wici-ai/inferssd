#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// Immutable launch options. Creation copies the file, overrides and path;
// context creation copies the options again. The caller can then free them.
struct llama_ssd_options;
struct llama_ssd_override {
    const char * key;
    const char * value;
};

LLAMA_API struct llama_ssd_options * llama_ssd_options_create(
    const char * settings_file, const struct llama_ssd_override * overrides,
    size_t count, const char * telemetry_file, char * error, size_t error_size);
// Whether the executors publish an event for each layer and each prompt graph to the telemetry file (the
// default), or the file holds the settings and the contract line alone. Call before a context is created.
LLAMA_API void llama_ssd_options_set_layer_events(struct llama_ssd_options * options, bool enabled);
// Probe mode (--ssd-decode-probe): disables the dynamic per-expert VRAM tier while still
// allowing whole-layer native GPU homing when all routed layers fit on the GPU (unless vram.budget is 0).
LLAMA_API void llama_ssd_options_set_probe(struct llama_ssd_options * options, bool enabled);
// Record a standalone draft model loaded before context creation so elastic GPU homing
// accounts for its device weight footprint when reporting plain_target_fits (NULL clears).
LLAMA_API void llama_ssd_options_set_draft_model(
    struct llama_ssd_options * options, const struct llama_model * draft_model);
LLAMA_API void llama_ssd_options_free(struct llama_ssd_options * options);
// Whether the launch will construct a routed expert executor (also accepts NULL).
LLAMA_API bool llama_ssd_options_has_experts(const struct llama_ssd_options * options);
// Startup guard, including callers which did not request SSD execution.
LLAMA_API bool llama_ssd_check_environment(char * error, size_t error_size);

// Returns required bytes including NUL, or zero on failure. A small output
// buffer is left empty; callers can first query with (NULL, 0).
LLAMA_API size_t llama_ssd_schema_json(char * output, size_t output_size);

// The facts of the model the N_PATHS PATHS name, as the engine would load it, from its files' headers alone: no weight
// is read and no backend starts. PATHS[0] is a GGUF file or a split model's first shard and the rest are its extra
// shards, as llama_model_load_from_splits takes them (--shard/--ple). MTP is llama_model_params.mtp: the model as it
// loads to draft with its MTP head (--spec-type draft-mtp), the head's file among the extra shards. One JSON object goes
// to WRITE: its files, the metadata of the model and its architecture, every tensor it loads (type, shape, file, offset,
// bytes), for a model with routed experts their layout, and draft_layers, the layers it loads only to draft with (the
// head's block, after its own layers), 0 without a head. False leaves WRITE uncalled and says why in ERROR.
LLAMA_API bool llama_ssd_model_facts(const char * const * paths, size_t n_paths, bool mtp,
    void (*write)(const char * text, size_t size, void * user), void * user, char * error, size_t error_size);

// Request lifecycle transition; counts are tokens after prompt-cache reuse.
// Failure is reported without allowing C++ exceptions across the C boundary.
LLAMA_API bool llama_ssd_prefill_phase(struct llama_context * ctx, bool active,
    uint32_t prompt_tokens, uint32_t prefill_tokens);

// Begin a splittable text batch after prefix reuse. prefill_tokens is the remaining prompt length,
// max_batch_tokens is the number of rows the caller can submit before its next boundary.
// Returns the submission limit, or zero on failure.
// If llama_decode returns 1 and llama_n_ubatch has fallen below the submitted size, no rows
// were submitted. Retry at the same offset with at most the new llama_n_ubatch rows.
LLAMA_API uint32_t llama_ssd_prefill_begin_batch(struct llama_context * ctx, uint32_t prompt_tokens,
    uint32_t prefill_tokens, uint32_t max_batch_tokens);

// Token count of the physical ubatch currently running inside llama_decode (including after
// prefill_refit shrinks n_ubatch mid-call), or 0 when no ubatch is executing.
LLAMA_API uint32_t llama_ssd_active_ubatch_tokens(const struct llama_context * ctx);

// Coarse intra-batch progress snapshot of an in-flight llama_decode() call, intended to be
// queried from the abort callback without enabling per-node eval callbacks.
struct llama_ssd_decode_progress {
    uint32_t tokens_done;    // tokens completed in prior ubatches of the active llama_decode()
    uint32_t ubatch_tokens;  // tokens in the currently executing ubatch (0 when idle)
    uint32_t tokens_total;   // total tokens in the active llama_decode() (0 when idle)
    int32_t  cur_split;      // current scheduler split index within the active ubatch
    int32_t  n_splits;       // total scheduler splits in the active ubatch
};
LLAMA_API struct llama_ssd_decode_progress llama_ssd_decode_progress_get(const struct llama_context * ctx);
// Per-sequence intra-batch progress for seq_id (tokens completed/active in this llama_decode() for seq_id).
LLAMA_API struct llama_ssd_decode_progress llama_ssd_decode_progress_get_seq(
    const struct llama_context * ctx, llama_seq_id seq_id);

// KV storage refused while importing saved states since the context was created. A cache can compare before and
// after a failed read to distinguish a temporary resource limit from unusable file contents.
LLAMA_API uint64_t llama_ssd_state_resource_refusals(const struct llama_context * ctx);

enum llama_ssd_state_admission {
    LLAMA_SSD_STATE_INVALID,
    LLAMA_SSD_STATE_REFUSED,
    LLAMA_SSD_STATE_ADMITTED,
};

// Preallocate rows for one native section without changing sequence membership or tensors.
// Supply a bounded byte buffer or a file positioned at the start of the validated section.
LLAMA_API enum llama_ssd_state_admission llama_ssd_state_admit(
    struct llama_context * ctx, llama_seq_id dest, FILE * file, const uint8_t * bytes, size_t size,
    llama_state_seq_flags flags);

// A single KV reader admits replacement rows before changing its destination.
LLAMA_API bool llama_ssd_state_admits_before_replace(const struct llama_context * ctx);

// Once the load's passes are done and before any request: the expert caches filled from the drive (the GPU tier's
// empty slots, and the RAM cache's empty or redundant VRAM-backup slots with experts not held in VRAM), each routed
// layer's experts taken in their order, since no request has named one. What no request uses is as good as an empty
// slot to what allocates later. A context without SSD experts returns true and does nothing; false reports a failure,
// after which the caches fill as requests run.
LLAMA_API bool llama_ssd_preload(struct llama_context * ctx);

// The wall time in microseconds the context's CPU expert sink has spent in its calls since the context was created:
// the routed experts its graphs ran on the CPU, the reads of those no cache held included. The time of a decode less
// the sink's part of it is the time of its other work. 0 for a context without an SSD expert executor.
LLAMA_API double llama_ssd_sink_time_us(const struct llama_context * ctx);

// Snapshot of deferred routed-expert GPU homing state for --ssd-decode-probe.
struct llama_ssd_homes_status {
    uint32_t held;              // routed layers currently homed natively on GPU
    uint32_t target;            // total target routed layers (il < n_layer)
    uint32_t total;             // total routed layers including any loaded draft layers
    bool     plain_target_fits; // true on a discrete GPU tier when all target routed layers would fit without draft layers
};

// Populates *out when the context has deferred routed experts; returns false otherwise.
LLAMA_API bool llama_ssd_homes_status_get(
    const struct llama_context * ctx, struct llama_ssd_homes_status * out);

// Between graph submissions, release compute buffers and graph caches, then GPU tier
// storage, elastic expert or dense homes (targeting `bytes`), and finally device KV
// through the configured compression/spill policy. The next decode re-reserves as needed.
// Returns true if storage was released; callers may repeat until allocation succeeds or false.
LLAMA_API bool llama_ssd_reclaim_device_homes(
    struct llama_context * ctx, size_t bytes);

// Keep this reservation alive until allocation and first touch finish. NULL
// means refusal. A context without the Linux SSD executor returns a valid no-op
// handle. Finish exactly once before destroying the context; false cancels an
// unmaterialized allocation.
struct llama_ssd_host_reservation;
LLAMA_API struct llama_ssd_host_reservation * llama_ssd_host_reserve(
    struct llama_context * ctx, size_t bytes, char * error, size_t error_size);
LLAMA_API void llama_ssd_host_reservation_finish(
    struct llama_ssd_host_reservation * reservation, bool materialized);
// A known external free/replacement invalidates the current memory-learning
// interval. Contexts without a Linux SSD registration treat this as a no-op.
LLAMA_API void llama_ssd_host_note_memory_change(struct llama_context * ctx);

// Monotonic count of backend device graph capture / instantiate / update events across the context's
// backends (returns 0 on backends without device graph capture, such as CPU or Metal).
LLAMA_API uint64_t llama_ssd_backend_graph_captures(const struct llama_context * ctx);

// Hints the context to begin asynchronous cold PLE direct-I/O row reads for
// `n_next` upcoming sequential decode tokens immediately following `prev_tokens`
// (oldest-first trailing context; only the last n_gram - 1 entries are read).
// Safe no-op when the model has no lazy per-layer embedding table.
LLAMA_API void llama_ssd_prefetch_next_tokens(
    struct llama_context * ctx,
    const llama_token    * prev_tokens,
    size_t                 n_prev,
    const llama_token    * next_tokens,
    size_t                 n_next);

#ifdef __cplusplus
}
#endif
