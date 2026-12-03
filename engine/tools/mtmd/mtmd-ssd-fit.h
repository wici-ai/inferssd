// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "../../src/llama-ext.h"

inline void mtmd_configure_ssd_projector_fit(common_params & params) {
    if (!params.ssd_weight_auto_host_bytes || params.mmproj.path.empty() || !params.mmproj_use_gpu) {
        return;
    }
    params.ssd_projector_gpu_bytes = [path = params.mmproj.path, margin = params.fit_params_target[0]](
            const std::vector<common_ssd_device_room> & devices) -> std::optional<uint64_t> {
        const auto preferred = devices.empty() ? nullptr : devices.front().device;
        const auto selected = mtmd_projector_device(preferred);
        uint64_t shared_room;
        if (!selected || ggml_backend_dev_type(selected) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                llama_ssd_shared_device_room(selected, shared_room)) {
            return std::nullopt;
        }
        for (const auto & room : devices) {
            if (room.device == selected) {
                return mtmd_projector_gpu_bytes(path.c_str(), selected, size_t(room.bytes));
            }
        }
        // The projector can use a device that was not selected for the text model.
        size_t free, total;
        ggml_backend_dev_memory(selected, &free, &total);
        return mtmd_projector_gpu_bytes(path.c_str(), selected, free - std::min(free, margin));
    };
}
