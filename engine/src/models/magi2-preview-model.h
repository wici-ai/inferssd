// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-ssd/store/index.h"
#include "ggml-ssd/store/expert-layout.h"
#include "ggml-backend.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

struct llama_ssd_context;
struct llama_ssd_options;
struct llama_ssd_executor_group;
struct llama_ssd_admitted_tensor_set;
struct llama_ssd_cpu_sink_runtime;
struct ggml_ssd_weights;
class llama_dense_homes;
namespace ssd { struct runtime_services; namespace stream { class runtime; } }
namespace ssd { namespace gpu { struct stream_totals; } }
namespace ssd { namespace host { class context_client; struct room; } }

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
    uint64_t always_resident_bytes = 0;
    uint64_t largest_streamed_matrix_bytes = 0;
};

const llama_magi2_preview_schema & llama_magi2_preview_tensor_schema();
size_t llama_magi2_preview_resident_bytes(ggml_backend_buffer_type_t buft, bool mandatory_only = false);
size_t llama_magi2_preview_cpu_weight_budget(const ssd::host::room & room, uint64_t resident_request,
        uint64_t matrix_bytes);
uint64_t llama_magi2_preview_stream_workspace(uint64_t request_bytes, unsigned ring_weights);
unsigned llama_magi2_preview_ring_weights(uint64_t device_budget, uint64_t mandatory_bytes, uint64_t request_bytes);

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
    // CPU matrix operands use the shared direct reader, with reclaimable caching after graph admission.
    // A device with dense transport can keep a subset of the matrices and serve
    // the rest directly from the verified file through the shared scheduler.
    void materialize(llama_ssd_context & runtime, ggml_backend_t cpu,
            ggml_backend_buffer_type_t resident_type, uint64_t device_budget = 0, uint64_t request_bytes = 0);
    bool materialized() const noexcept;
    uint64_t device_workspace_room() const noexcept {
        return !device_budget_ ? UINT64_MAX : device_budget_ - std::min(device_budget_, retained_device_bytes_);
    }
    bool device_workspace_fits(uint64_t bytes) const noexcept {
        return bytes <= device_workspace_room();
    }
    bool needs_dense_placement() const noexcept { return dense_homes_ && !dense_placed_; }
    void set_dense_reserve_only(bool enabled) noexcept;
    void hold_dense(uint64_t workspace, uint64_t pending_device, uint64_t pending_host,
            const ssd::runtime_services & services);
    // Between completed graphs, send optional device copies back to their verified file homes.
    size_t give_back_dense(size_t bytes);
    struct commit_reclaim { uint64_t shortage; size_t released; };
    commit_reclaim reclaim_dense_commit(const ssd::runtime_services & services);
    bool streams_block(int32_t layer) const noexcept;
    bool is_streamed_weight(const ggml_tensor * tensor) const noexcept;
    size_t pin_dense(ssd::host::context_client * host);
    unsigned stream_ring_weights() const noexcept;
    uint64_t stream_ring_bytes() const noexcept;
    uint64_t release_stream_ring() noexcept;
    bool shrink_stream_ring() noexcept;
    ssd::gpu::stream_totals copy_sources() const noexcept;
    ggml_tensor * resident(const char * name) const noexcept;

private:
    llama_magi2_preview_model();
    void bind_cpu_matrix_extents(size_t budget, ssd::host::context_client & host);
    uint64_t dense_ring_requirement() const;
    std::string manifest_;
    std::shared_ptr<ssd::store::source_index> source_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> expert_ctx_;
    std::vector<ssd::store::expert_layout::routed_layer> routed_;
    std::vector<llama_ssd_admitted_tensor_set> resident_;
    struct mapped_shard;
    std::vector<std::unique_ptr<mapped_shard>> mapped_shards_;
    std::shared_ptr<ggml_ssd_weights> cpu_weights_;
    std::vector<std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>> cpu_weight_buffers_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> streamed_ctx_{nullptr, ggml_free};
    std::unique_ptr<llama_dense_homes> dense_homes_;
    std::vector<ggml_tensor *> layer_matrices_;
    ssd::stream::runtime * stream_ = nullptr;
    ssd::host::context_client * shared_dense_room_ = nullptr;
    uint64_t retained_device_bytes_ = 0;
    uint64_t device_budget_ = 0;
    bool dense_placed_ = false;
};
