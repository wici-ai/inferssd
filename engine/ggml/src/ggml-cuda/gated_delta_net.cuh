#include "common.cuh"
#include "ggml.h"
#include "ggml-gdn-replay.h"

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_gdn_replay_prepare(ggml_backend_cuda_context & ctx);
bool ggml_cuda_gdn_replay_layers(ggml_backend_cuda_context & ctx, const ggml_gdn_replay_params * p);
void ggml_cuda_gdn_replay_free_ctx(ggml_backend_cuda_context & ctx);
void ggml_cuda_gdn_replay_wait_stream(int device, cudaStream_t stream);
void ggml_cuda_gdn_replay_sync_if_overlaps(int device, const void * ptr, size_t size);
void ggml_cuda_gdn_replay_sync_stream(int device, cudaStream_t stream);
