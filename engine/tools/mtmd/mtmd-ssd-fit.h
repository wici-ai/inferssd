// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>

#include "common.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "../../src/llama-ext.h"
#include "../../src/llama-gguf-shards.h"

inline void mtmd_configure_ssd_projector_fit(common_params & params) {
    if (!params.ssd_weight_auto_host_bytes || params.mmproj.path.empty()) {
        return;
    }
    params.ssd_projector_fit = [path = params.mmproj.path, margin = params.fit_params_target[0],
            use_gpu = params.mmproj_use_gpu](
            const std::vector<common_ssd_device_room> & devices,
            uint64_t device_commit_room) -> std::optional<common_ssd_projector_placement> {
        const auto model_device = devices.empty() ? nullptr : devices.front().device;
        const auto selected = use_gpu ? mtmd_projector_device(model_device) : nullptr;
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
            size_t total;
            ggml_backend_dev_memory(selected, &available, &total);
            available -= std::min(available, margin);
        }
        const bool wddm = llama_ssd_device_charges_host_commit(selected);
        if (wddm) {
            available = std::min<uint64_t>(available, device_commit_room);
        }
        mtmd_projector_placement placement {};
        if (!mtmd_projector_fit(path.c_str(), selected, available, &placement)) {
            return std::nullopt;
        }
        const auto manifest_bytes = llama_gguf_weight_bytes(path);
        common_ssd_projector_placement result {};
        result.host_bytes = manifest_bytes - std::min<uint64_t>(manifest_bytes, placement.resident_bytes);
        result.device_commit_bytes = wddm ? placement.allocation_bytes + placement.streaming_bytes : 0;
        result.requires_streaming = placement.resident_bytes < placement.tensor_bytes;
        return result;
    };
}
