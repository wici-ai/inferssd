#pragma once

#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>

// Optional backend operation: strict-F32 Gated Delta Net speculative rollback replay.
// Replays `h_k_steps[s]` accepted prefix tokens (including k == 0 pure restore) from
// pre-step F32 snapshots (`h_s_prev`, `h_r_prev`) and per-token F32 replay buffers
// (`h_kv_buf`, `h_gb_buf`, `h_rx_buf`) back into live state tensors (`h_s_live`, `h_r_live`),
// plus optional tiny non-GDN rollback plane copies.
//
// Bound to the owning ggml_backend_t so kernels launch on that backend's compute stream.
// Host arrays are copied during submission. With sync == 0, keep device storage alive
// until the backend finishes the replay. Nonzero sync waits for completion before returning.
// Each backend owns two descriptor slots (reclaimable allocation path for device
// memory, pinned host staging, one completion event per slot) until backend teardown.
// Callers may invoke GGML_GDN_REPLAY_PREPARE_PROC at context setup so descriptor
// allocation does not happen lazily on the first rollback under VRAM pressure.
#define GGML_GDN_REPLAY_PROC         "ggml_backend_cuda_gdn_replay_v1"
#define GGML_GDN_REPLAY_PREPARE_PROC "ggml_backend_cuda_gdn_replay_prepare_v1"
#define GGML_GDN_REPLAY_MAX_LAYERS   128
#define GGML_GDN_REPLAY_MAX_SEQS     128
#define GGML_GDN_REPLAY_MAX_TINY     16

struct ggml_gdn_replay_params {
    int32_t               n_layers;
    int32_t               n_seqs_replay;
    const int32_t *       h_cell_ids;
    const int32_t *       h_k_steps;
    int32_t               n_rs_seq;
    int32_t               S_v;
    int32_t               H_v;
    int32_t               H_k;
    int32_t               conv_cols;
    int32_t               conv_channels;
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

typedef bool (*ggml_gdn_replay_fn)(ggml_backend_t backend, const struct ggml_gdn_replay_params * params);
typedef bool (*ggml_gdn_replay_prepare_fn)(ggml_backend_t backend);
