#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

enum common_params_fit_status {
    COMMON_PARAMS_FIT_STATUS_SUCCESS = 0, // found allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_FAILURE = 1, // could not find allocations that are projected to fit
    COMMON_PARAMS_FIT_STATUS_ERROR   = 2, // a hard error occurred, e.g. because no model could be found at the specified path
};

constexpr uint64_t COMMON_SSD_MIN_STAGING_BYTES = 2 << 20;

// Only a stricter live ceiling can change the fit. Never increase a previously measured ceiling.
inline bool common_ssd_refit_device(std::map<ggml_backend_dev_t, uint64_t> & limits,
        ggml_backend_dev_t device, uint64_t available) {
    auto inserted = limits.emplace(device, available);
    if (inserted.second) {
        return true;
    }
    if (available >= inserted.first->second) {
        return false;
    }
    inserted.first->second = available;
    return true;
}

struct common_ssd_batch { uint32_t logical, physical; };

// Reduce the physical batch first to keep the logical batch when there is room.
template<class Search, class Fits>
bool common_ssd_refit_batch(common_ssd_batch requested, bool logical_fixed, bool physical_fixed,
        Search search, const Fits & fits) {
    if (!requested.logical) {
        return false;
    }
    const auto physical = requested.physical ? std::min(requested.logical, requested.physical) : requested.logical;
    if (!physical_fixed && physical > 1 && search(physical - 1, 1, [&](uint32_t value) {
            return fits({requested.logical, value});
        })) {
        return true;
    }
    const auto min_logical = physical_fixed ? physical : 1;
    if (logical_fixed || min_logical >= requested.logical) {
        return false;
    }
    const auto logical_offset = min_logical - 1;
    const auto fitted = search(requested.logical - min_logical, 1, [&](uint32_t value) {
        return fits({value + logical_offset, physical_fixed ? requested.physical : 1});
    });
    if (!fitted || physical_fixed) {
        return fitted != 0;
    }
    const auto logical = fitted + logical_offset;
    return search(std::min(physical, logical), 1, [&](uint32_t value) {
        return fits({logical, value});
    }) != 0;
}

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

// Account device weights and work buffers that consume the same DRAM as CPU staging.
bool common_ssd_charge_shared_device(ggml_backend_dev_t device, const struct llama_memory_breakdown_data & usage,
        uint64_t & weights, uint64_t & working);

// fits mparams and cparams to free device memory (assumes system memory is unlimited)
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
                                  std::optional<uint64_t>   auto_host_limit = std::nullopt,
        const std::map<ggml_backend_dev_t, uint64_t> & load_limits = {});

struct common_ssd_wddm_startup {
    ggml_backend_dev_t device = nullptr;
    uint64_t device_fit_bytes = 0;
    uint64_t device_work_bytes = 0;
    uint64_t host_work_bytes = 0;
    uint64_t device_margin_bytes = 0;

    uint64_t device_room_after_shortage(uint64_t missing) const {
        // The fitter subtracts its VRAM margin from the available-room ceiling.
        const uint64_t used = common_ssd_weight_room(device_fit_bytes, missing);
        return used + std::min(device_margin_bytes, UINT64_MAX - used);
    }
};

struct common_ssd_weight_plan {
    uint64_t staging_bytes;
    bool stream;
    bool expert_pressure;
    common_ssd_wddm_startup wddm_startup;
};

// Size the file-backed staging cache for the already fitted params. No model data is read.
common_ssd_weight_plan common_auto_weight_plan(const struct common_params & params,
    const struct llama_model_params & mparams, const struct llama_context_params & cparams,
    uint64_t companion_weight_bytes = 0);

// print estimated memory to stdout
void common_fit_print(
    const std::vector<std::string>          & paths_model,
                struct llama_model_params   * mparams,
                struct llama_context_params * cparams);

void common_memory_breakdown_print(const struct llama_context * ctx);
