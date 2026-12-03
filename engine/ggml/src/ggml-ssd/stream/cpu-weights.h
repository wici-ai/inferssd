// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_ssd_weights;
struct ggml_ssd_weights * ggml_ssd_weights_create(size_t budget);
struct ggml_ssd_weights * ggml_ssd_weights_share(const struct ggml_ssd_weights * weights);
size_t ggml_ssd_weights_budget(const struct ggml_ssd_weights * weights);
// Staging and cache capacity still unmaterialized, beyond the bytes already charged to the host.
size_t ggml_ssd_weights_unallocated_bytes(const struct ggml_ssd_weights * weights);
void ggml_ssd_weights_free(struct ggml_ssd_weights * weights);
void ggml_ssd_weights_reclaim(struct ggml_ssd_weights * weights, uint64_t bytes);
size_t ggml_ssd_payload_budget(const struct ggml_tensor * operation);
bool ggml_ssd_graph_has_weights(const struct ggml_cgraph * graph);
bool ggml_ssd_tensor_is_weight(const struct ggml_tensor * tensor);
bool ggml_ssd_node_fits(const struct ggml_tensor * node);
bool ggml_ssd_node_staging_room(const struct ggml_tensor * node, size_t * workspace_room);

// Register a read-only byte range in a GGUF file. The returned host buffer's
// addresses identify file offsets. The addresses do not map weight data.
ggml_backend_buffer_t ggml_ssd_buffer_open(struct ggml_ssd_weights * weights, const char * utf8_path,
        int indexed_fd, uint64_t offset, size_t bytes);
bool ggml_ssd_buffer_is_weight(ggml_backend_buffer_t buffer);
int ggml_ssd_weight_fd(ggml_backend_buffer_t buffer);
bool ggml_ssd_tensor_upload(const struct ggml_tensor * src, struct ggml_tensor * dst, void * host);

struct ggml_ssd_node;
struct ggml_cplan;

enum {
    GGML_SSD_STAGED_DEVICE = 1 << 12,
    GGML_SSD_STAGED_BLAS   = 1 << 13,
    // A scheduled CPU operation must not inherit the direct backend's BLAS binding.
    GGML_SSD_STAGED_CPU    = 1 << 14,
    GGML_SSD_STAGED_MASK   = GGML_SSD_STAGED_DEVICE | GGML_SSD_STAGED_BLAS | GGML_SSD_STAGED_CPU,
};
// Select one staged provider for each file-backed matmul. On refusal the CPU
// split still owns the staged rows and can complete the entire operation.
typedef bool (*ggml_ssd_staged_supports_fn)(ggml_backend_t, const struct ggml_tensor *, bool prefill, bool cpu_arithmetic);
typedef bool (*ggml_ssd_staged_eligible_fn)(ggml_backend_t cpu, const struct ggml_tensor *,
        ggml_backend_t provider, int32_t executor);
GGML_API void ggml_backend_sched_set_ssd_staged_backends(ggml_backend_sched_t sched,
        ggml_backend_t device, ggml_backend_t blas, bool cpu_arithmetic);
GGML_API void ggml_backend_sched_set_ssd_staged_prefill(ggml_backend_sched_t sched, bool prefill);
struct ggml_ssd_blas {
    ggml_backend_t backend;
    // SIZE_MAX means the resident BLAS provider does not accept these dimensions/types.
    size_t (*workspace)(const struct ggml_tensor * op);
    void (*compute)(ggml_backend_t backend, struct ggml_tensor * op, void * workspace);
};
typedef const struct ggml_ssd_blas * (*ggml_ssd_get_blas_fn)(ggml_backend_t backend);
typedef void (*ggml_ssd_set_blas_fn)(ggml_backend_t cpu, const struct ggml_ssd_blas * blas);

// An optional accelerator may borrow a CPU staging arena only while this call
// runs. It must finish reading it before returning. False runs the CPU kernel
// on the same already-staged inputs and overwrites the complete result.
typedef bool (*ggml_ssd_batch_fn)(ggml_backend_t, struct ggml_tensor *, const void *, size_t, void *, uint64_t);
struct ggml_ssd_batch {
    ggml_backend_t backend;
    ggml_ssd_batch_fn compute;
    uint64_t device_reserve;
};
typedef void (*ggml_ssd_set_batch_fn)(ggml_backend_t cpu, const struct ggml_ssd_batch * batch);

struct ggml_ssd_node * ggml_ssd_node_create(const struct ggml_cgraph * graph, void * host);
GGML_BACKEND_API enum ggml_status ggml_graph_compute_with_ssd_host(
        struct ggml_cgraph * graph, struct ggml_cplan * plan, void * host);
enum ggml_status ggml_graph_compute_with_ssd_accel(struct ggml_cgraph * graph, struct ggml_cplan * plan,
        void * host, const struct ggml_ssd_blas * blas, const struct ggml_ssd_batch * batch);
void ggml_ssd_node_free(struct ggml_ssd_node * node);
enum ggml_ssd_node_status {
    GGML_SSD_NODE_ADMISSION_DENIED = -2,
    GGML_SSD_NODE_FAILED          = -1,
    GGML_SSD_NODE_UNCHANGED       =  0,
    GGML_SSD_NODE_READY          =  1,
};
// A ready binding requires ggml_ssd_node_tensor(). An admission denial is
// reported separately so callers can reduce the size of an unread operand.
enum ggml_ssd_node_status ggml_ssd_node_prepare(struct ggml_ssd_node * node, struct ggml_tensor * original);
struct ggml_tensor * ggml_ssd_node_tensor(struct ggml_ssd_node * node);
bool ggml_ssd_node_try_batch(struct ggml_ssd_node * stage, struct ggml_tensor * bound, const struct ggml_ssd_batch * batch);
// Operation-local scratch shares the file-backed weight budget and host admission.
void * ggml_ssd_node_blas_workspace(struct ggml_ssd_node * node, size_t bytes);
bool ggml_ssd_node_pack_channels(struct ggml_ssd_node * node, const struct ggml_tensor * source,
        struct ggml_tensor * packed, int axis, int64_t first, int64_t count);
enum { GGML_SSD_EXPERT_BATCH_SIZE = 4 };
int ggml_ssd_expert_batch_limit(const struct ggml_tensor * operation);
void ggml_ssd_experts_read(struct ggml_ssd_node * node, const struct ggml_tensor * tensor,
        const int * experts, int count, int64_t first_row, int64_t rows);
const void * ggml_ssd_expert_data(const struct ggml_ssd_node * node, int index);
bool ggml_ssd_node_failed(struct ggml_ssd_node * node);

#ifdef __cplusplus
}

namespace ssd { namespace store { struct source_view; } }
// The model owns the verified index until the GGUF weight buffers are released.
bool ggml_ssd_bind_expert_source(const ggml_tensor * tensor, const ssd::store::source_view & source);
void ggml_ssd_require_expert_source(ggml_backend_buffer_t buffer);
#endif
