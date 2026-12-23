#pragma once
#include "common.cuh"
#include "concat-dispatch.h"

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
