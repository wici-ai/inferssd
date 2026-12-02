// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-ssd/store/index.h"
#include "ggml-ssd/store/expert-layout.h"
#include "ggml-backend.h"

#include <memory>
#include <string>
#include <vector>

struct llama_ssd_context;
struct llama_ssd_options;
struct llama_ssd_executor_group;
struct llama_ssd_admitted_tensor_set;
struct llama_ssd_cpu_sink_runtime;

// The original Preview transformer, not the Qwen encoder or AV decoders.
// Header declarations are raw Safetensors row-major shapes. Expert metadata
// tensors below instead describe the shared runtime's logical input-inner shape.
struct llama_magi2_preview_schema {
    std::vector<ssd::store::safetensor_expert_tensor> experts;
    std::vector<ssd::store::safetensor_resident_tensor> resident;
    std::vector<size_t> block_ends;
    uint64_t resident_bytes = 0;
    uint64_t largest_block_bytes = 0;
    uint64_t adapter_bytes = 0;
};

const llama_magi2_preview_schema & llama_magi2_preview_tensor_schema();

// Model-load phase for the native engine. This is intentionally not an alternate
// inference/session executor: graph construction and request dispatch must use
// llama_context and its existing SSD scheduler, runtime and host admission.
// The caller owns the backends and destroys all contexts/graphs before weights.
class llama_magi2_preview_model {
public:
    // Validates the pinned Preview geometry in the real manifest/shards and
    // creates metadata-only expert tensors. No expert or resident payload read.
    static std::unique_ptr<llama_magi2_preview_model> open(const std::string & manifest);
    ~llama_magi2_preview_model();

    llama_magi2_preview_model(const llama_magi2_preview_model &) = delete;
    llama_magi2_preview_model & operator=(const llama_magi2_preview_model &) = delete;

    // Use at the existing llama_context SSD-owner construction boundary, not
    // alongside another runtime. It owns a reference to the same validated
    // source index, even if context initialization fails midway.
    std::unique_ptr<llama_ssd_context> make_runtime(const llama_ssd_options & options) const;
    // Call once at the existing native context's expert-group construction
    // boundary, after backend attachment. All 36 layers share one executor
    // and its cache/read-ring lifetime across every denoising graph/step.
    void bind_experts(llama_ssd_context & runtime, llama_ssd_executor_group & group, uint64_t epoch) const;
    const std::vector<ssd::store::expert_layout::routed_layer> & routed_layers() const noexcept { return routed_; }
    ssd::store::source_view source() const noexcept { return source_->view(); }

    // Allocate and first-touch real resident weights under the existing context
    // host ledger. Call after attaching the context's target backend, before
    // graph allocation or requests. No payload is loaded for the expert roles.
    // On Windows CUDA, dense blocks that cannot remain resident are read from
    // the validated source and materialized on the requested GPU per graph.
    void materialize(llama_ssd_context & runtime, ggml_backend_t cpu,
            ggml_backend_buffer_type_t resident_type, uint64_t device_budget = 0, uint64_t request_bytes = 0);
    bool materialized() const noexcept;
    bool device_workspace_fits(uint64_t bytes) const noexcept {
        return !device_budget_ || bytes <= device_budget_ - retained_device_bytes_;
    }
    bool streams_block(int32_t layer) const noexcept { return first_streamed_ >= 0 && layer >= first_streamed_; }
    llama_ssd_admitted_tensor_set stage_block(int32_t layer, llama_ssd_cpu_sink_runtime & runtime,
            uint64_t active_workspace) const;
    ggml_tensor * resident(const char * name) const noexcept;

private:
    llama_magi2_preview_model();
    std::string manifest_;
    std::shared_ptr<ssd::store::source_index> source_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> expert_ctx_;
    std::vector<ssd::store::expert_layout::routed_layer> routed_;
    std::vector<llama_ssd_admitted_tensor_set> resident_;
    ggml_backend_buffer_type_t resident_type_ = nullptr;
    int32_t first_streamed_ = -1;
    uint64_t retained_device_bytes_ = 0;
    uint64_t device_budget_ = 0;
};
