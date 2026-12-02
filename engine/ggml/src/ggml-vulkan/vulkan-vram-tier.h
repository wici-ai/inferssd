// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-backend.h"
#include "gpu/provider.h"

#include <cstddef>

namespace ssd { namespace gpu {

// Return codes for Vulkan OOM reclaimer callbacks (matching CUDA's convention):
//   > 0: freed *freed_bytes, retry allocation
//     0: nothing could be freed
//   < 0: reclaimer error / poisoned
using vk_oom_reclaimer_fn = int (*)(void * userdata, size_t requested_bytes, size_t * freed_bytes);

bool vk_oom_reclaimer_register(int device, vk_oom_reclaimer_fn callback, void * userdata);
bool vk_oom_reclaimer_unregister(int device, vk_oom_reclaimer_fn callback, void * userdata);
// Suppresses invoking the OOM reclaimer on the calling thread while the tier itself allocates blocks.
struct vk_oom_reclaimer_suppress {
    bool prev;
    vk_oom_reclaimer_suppress();
    ~vk_oom_reclaimer_suppress();
    vk_oom_reclaimer_suppress(const vk_oom_reclaimer_suppress &) = delete;
    vk_oom_reclaimer_suppress & operator=(const vk_oom_reclaimer_suppress &) = delete;
};

int vk_backend_device_index(ggml_backend_t backend);
ggml_backend_dev_t vk_device_from_index(int index);
bool vk_device_is_rebar(int index);

// Resident VRAM tier provider for discrete Vulkan GPUs.
const provider_v1 * vulkan_vram_tier_provider();

}} // namespace ssd::gpu
