// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>

#include "common.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "../../src/llama-ext.h"

inline void mtmd_configure_ssd_projector_fit(common_params & params, bool generation = false) {
    if (!params.ssd_weight_auto_host_bytes || params.mmproj.path.empty() || !params.mmproj_use_gpu) {
        return;
    }
    params.ssd_projector_fit = [path = params.mmproj.path, margin = params.fit_params_target[0],
            generation, speaker = !params.vocoder.speaker_file.empty()](
            const std::vector<common_ssd_device_room> & devices) -> std::optional<common_ssd_projector_placement> {
        const auto preferred = devices.empty() ? nullptr : devices.front().device;
        const auto selected = mtmd_projector_device(preferred);
        uint64_t shared_room;
        if (!selected || ggml_backend_dev_type(selected) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                llama_ssd_shared_device_room(selected, shared_room)) {
            return std::nullopt;
        }
        size_t available = 0;
        const auto fitted = std::find_if(devices.begin(), devices.end(),
            [selected](const auto & room) { return room.device == selected; });
        if (fitted != devices.end()) {
            available = size_t(fitted->bytes);
        } else {
            // The projector may use a different device from the text model.
            size_t total;
            ggml_backend_dev_memory(selected, &available, &total);
            available -= std::min(available, margin);
        }
        mtmd_projector_placement placement {};
        if (!mtmd_projector_fit(path.c_str(), selected, available, generation, speaker, &placement)) {
            return std::nullopt;
        }
        const bool wddm = llama_ssd_device_charges_host_commit(selected);
        return common_ssd_projector_placement{placement.tensor_bytes, placement.resident_bytes,
            wddm ? placement.allocation_bytes : 0};
    };
}
