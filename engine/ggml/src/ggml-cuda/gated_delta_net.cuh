#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Strict-F32 Gated Delta Net speculative rollback replay parameters.
// Replays `h_k_steps[s]` accepted steps (including k == 0 pure restore) from pre-step
// snapshots (`h_s_prev`, `h_r_prev`) and per-token F32 replay buffers (`h_kv_buf`, `h_gb_buf`,
// `h_rx_buf`) back into live state tensors (`h_s_live`, `h_r_live`), plus optional tiny
// non-GDN rollback plane copies.
struct ggml_cuda_gdn_replay_params {
    int32_t         n_layers;
    int32_t         n_seqs_replay;
    const int32_t * h_cell_ids;
    const int32_t * h_k_steps;
    int32_t         n_rs_seq;
    int32_t         S_v;
    int32_t         H_v;
    int32_t         H_k;
    int32_t         conv_cols;
    int32_t         conv_channels;
    float * const *       h_s_live;
    const float * const * h_s_prev;
    const float * const * h_kv_buf;
    const float * const * h_gb_buf;
    float * const *       h_r_live;
    const float * const * h_r_prev;
    const float * const * h_rx_buf;
    int32_t               n_tiny_tensors;
    int32_t               tiny_plane_stride;
    const uint32_t *      h_tiny_planes;
    void * const *        h_tiny_ptrs;
    const size_t *        h_tiny_row_bytes;
    int32_t               sync;
};

bool ggml_cuda_gdn_replay_layers(int device, const ggml_cuda_gdn_replay_params * p);
void ggml_cuda_gdn_replay_register_stream(int device, cudaStream_t stream);
void ggml_cuda_gdn_replay_unregister_stream(int device, cudaStream_t stream);
void ggml_cuda_gdn_replay_wait_stream(int device, cudaStream_t stream);
void ggml_cuda_gdn_replay_sync_if_overlaps(int device, const void * ptr, size_t size);
void ggml_cuda_gdn_replay_sync_stream(int device, cudaStream_t stream);
