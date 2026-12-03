// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mtmd.h"

struct ggml_ssd_weights;

MTMD_API llama_model * mtmd_voxcpm2_load_residual(const char * path, llama_model_params placement,
        ggml_ssd_weights * weights);
