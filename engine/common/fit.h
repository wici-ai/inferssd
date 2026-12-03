#pragma once

#include "ggml.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

enum common_params_fit_status {
    COMMON_PARAMS_FIT_STATUS_SUCCESS = 0, // found allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_FAILURE = 1, // could not find allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_ERROR   = 2, // a hard error occurred, e.g. because no model could be found at the specified path
};

constexpr uint64_t COMMON_SSD_MIN_STAGING_BYTES = 2 << 20;

inline uint64_t common_ssd_weight_room(uint64_t available, uint64_t working = 0, uint64_t shared = 0) {
    available -= std::min(available, working);
    return available - std::min(available, shared);
}

inline uint64_t common_ssd_staging_bytes(uint64_t preferred, uint64_t hard) {
    return hard < COMMON_SSD_MIN_STAGING_BYTES ? 0 : std::max(preferred, COMMON_SSD_MIN_STAGING_BYTES);
}

inline bool common_ssd_weights_spill(uint64_t room, uint64_t model, uint64_t projector) {
    return model > room || projector > room - std::min(room, model);
}

// fits mparams and cparams to free device memory, also using live host room for an automatic host limit
//   - returns true if the parameters could be successfully modified to fit device memory
//   - this function is NOT thread safe because it modifies the global llama logger state
//   - only parameters that have the same value as in llama_default_model_params are modified
//     with the exception of the context size which is modified if and only if equal to 0
enum common_params_fit_status common_fit_params(
    const std::vector<std::string>          & paths_model,
                struct llama_model_params   * mparams,
                struct llama_context_params * cparams,
                                      float * tensor_split,          // writable buffer for tensor split, needs at least llama_max_devices elements
    struct llama_model_tensor_buft_override * tensor_buft_overrides, // writable buffer for overrides, needs at least llama_max_tensor_buft_overrides elements
                                     size_t * margins,               // margins of memory to leave per device in bytes
                                   uint32_t   n_ctx_min,             // minimum context size to set when trying to reduce memory use
                        enum ggml_log_level   log_level,             // minimum log level to print during fitting, lower levels go to debug log
                   std::optional<uint64_t>   auto_host_limit = std::nullopt);

// Size the file-backed staging cache for the already fitted params. No model data is read.
uint64_t common_auto_weight_budget(const struct common_params & params,
    const struct llama_model_params & mparams, const struct llama_context_params & cparams);

// print estimated memory to stdout
void common_fit_print(
    const std::vector<std::string>          & paths_model,
                struct llama_model_params   * mparams,
                struct llama_context_params * cparams);

void common_memory_breakdown_print(const struct llama_context * ctx);
