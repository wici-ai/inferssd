// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_ssd_weights;
size_t ggml_ssd_weights_minimum_budget(void);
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

// Register a read-only byte range in a GGUF file. The returned host buffer's
// addresses identify file offsets. The addresses do not map weight data.
ggml_backend_buffer_t ggml_ssd_buffer_open(struct ggml_ssd_weights * weights, const char * utf8_path,
        int indexed_fd, uint64_t offset, size_t bytes);
// Same file-backed weight representation, sharing the identity and direct mode of an already verified file.
ggml_backend_buffer_t ggml_ssd_buffer_from_direct(struct ggml_ssd_weights * weights, int direct_fd,
        uint64_t offset, size_t bytes);
bool ggml_ssd_buffer_is_weight(ggml_backend_buffer_t buffer);
int ggml_ssd_weight_fd(ggml_backend_buffer_t buffer);
bool ggml_ssd_tensor_upload(const struct ggml_tensor * src, struct ggml_tensor * dst, void * host);

struct ggml_ssd_node;
struct ggml_cplan;
struct ggml_ssd_node * ggml_ssd_node_create(const struct ggml_cgraph * graph, void * host);
enum ggml_status ggml_graph_compute_with_ssd_host(struct ggml_cgraph * graph, struct ggml_cplan * plan, void * host);
void ggml_ssd_node_free(struct ggml_ssd_node * node);
// -1: read or allocation failed, 0: unchanged, 1: use ggml_ssd_node_tensor().
int ggml_ssd_node_prepare(struct ggml_ssd_node * node, struct ggml_tensor * original);
struct ggml_tensor * ggml_ssd_node_tensor(struct ggml_ssd_node * node);
bool ggml_ssd_node_pack_channels(struct ggml_ssd_node * node, const struct ggml_tensor * source,
        struct ggml_tensor * packed, int axis, int64_t first, int64_t count);
void ggml_ssd_expert_read(struct ggml_ssd_node * node, const struct ggml_tensor * tensor,
        int64_t expert, int64_t first_row, int64_t rows);
const void * ggml_ssd_expert_data(struct ggml_ssd_node * node);
bool ggml_ssd_node_failed(struct ggml_ssd_node * node);

#ifdef __cplusplus
}
#endif
