// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>

#include "common.h"
#include "ggml-backend.h"
#include "clip.h"
#include "../../src/llama-ext.h"
#include "../../src/llama-gguf-shards.h"

enum class mtmd_ssd_projector_mode { encoder, generator, pockettts };

inline void mtmd_configure_ssd_projector_fit(common_params & params,
        mtmd_ssd_projector_mode mode = mtmd_ssd_projector_mode::encoder) {
    if (!params.ssd_weight_auto_host_bytes || params.mmproj.path.empty()) {
        return;
    }
    params.ssd_projector_fit = [path = params.mmproj.path, margin = params.fit_params_target[0],
            mode, speaker = !params.vocoder.speaker_file.empty(), use_gpu = params.mmproj_use_gpu,
            n_gpu_layers = params.n_gpu_layers, meta_device = params.devices.empty() ? nullptr : params.devices.front()](
            const std::vector<common_ssd_device_room> & devices) -> std::optional<common_ssd_projector_placement> {
        const bool pockettts = mode == mtmd_ssd_projector_mode::pockettts;
        clip_context_params projector{};
        projector.use_gpu = use_gpu;
        projector.preferred_device = devices.empty() ? nullptr : devices.front().device;
        const bool has_meta_device = projector.preferred_device &&
            ggml_backend_dev_type(projector.preferred_device) == GGML_BACKEND_DEVICE_TYPE_META;
        if (pockettts) {
            clip_set_generator_device(projector, use_gpu, n_gpu_layers, projector.preferred_device, meta_device);
        }
        const auto selected = projector.use_gpu ? mtmd_projector_device(projector.preferred_device) : nullptr;
        uint64_t shared_room;
        const bool discrete = selected && ggml_backend_dev_type(selected) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            !llama_ssd_shared_device_room(selected, shared_room);
        if (!discrete && !pockettts) {
            return std::nullopt;
        }
        size_t available = 0;
        if (discrete) {
            const auto fitted = std::find_if(devices.begin(), devices.end(),
                [selected](const auto & room) { return room.device == selected; });
            if (fitted != devices.end()) {
                available = size_t(fitted->bytes);
            } else if (!pockettts || !has_meta_device) {
                // Independent devices can use their live room. A Meta device gives no per-child fitted room.
                size_t total;
                ggml_backend_dev_memory(selected, &available, &total);
                available -= std::min(available, margin);
            }
        }
        mtmd_projector_placement placement {};
        if (!mtmd_projector_fit(path.c_str(), selected, available, mode != mtmd_ssd_projector_mode::encoder,
                speaker, &placement)) {
            return std::nullopt;
        }
        const bool wddm = discrete && llama_ssd_device_charges_host_commit(selected);
        uint64_t host = placement.tensor_bytes - placement.resident_bytes;
        if (!pockettts) {
            // Keep the full sidecar envelope for the other pipelines, including possible separate loads.
            const auto manifest_bytes = llama_gguf_weight_bytes(path);
            const auto nonresident = manifest_bytes - std::min<uint64_t>(manifest_bytes, placement.resident_bytes);
            host = nonresident - std::min<uint64_t>(nonresident, placement.companion_bytes);
        }
        return common_ssd_projector_placement{host, placement.companion_bytes,
            wddm ? placement.allocation_bytes : 0, discrete && placement.resident_bytes < placement.tensor_bytes};
    };
}
