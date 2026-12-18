#pragma once

#include "ggml-backend.h"

// Optional backend operation. Pack full-width rows in plan order, preserving
// the bit pattern. Each source is a host row or -1 for a resident cache hit.
// Finish all host reads before returning to the scheduler.
#define GGML_KV_GATHER_PROC "ggml_backend_kv_gather_v1"
typedef bool (*ggml_kv_gather_fn)(
        ggml_backend_t backend, const ggml_tensor * k, const ggml_tensor * v,
        ggml_tensor * hot_k, ggml_tensor * hot_v, ggml_tensor * out_k, ggml_tensor * out_v,
        ggml_tensor * indices, const int32_t * plan, int32_t count);
