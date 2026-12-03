// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml-backend.h"
#include "vram-tier-api.h"
#include "transport.h"
#include "../gpu-tier-settings.h"
#include "../testing/tier.h"

namespace ssd { namespace gpu {
// Same-build L1 contract. L3 borrows the immutable table from the normal backend
// registry, retains that registry, and attaches context-owned services before use.
struct provider_v1 {
    uint32_t version; // 2: no cache-location view
    size_t size;
    const ssd_vram_tier_api * api;
    const ssd_vram_residency_api * residency;
    const ssd_vram_format_api * format;
    const ssd_vram_prefill_api * prefill;
    const ssd_vram_elastic_api * elastic;
    const ssd_vram_deferred_api * deferred;
    const ssd_vram_host_api * host;
    const ssd_vram_policy_api * policy;
    const settings_api * settings;
    const testing::api * testing;
    const transport_v2 * transport;
    bool (*device_is_unified)(int);
    int (*device_ordinal)(ggml_backend_t);
    bool (*attach_services)(ggml_backend_t, const runtime_services *, char *, size_t) noexcept;
    void * (*stream)(ggml_backend_t);
};
using get_provider_v1 = const provider_v1 * (*)();
using get_dev_provider_v1 = const provider_v1 * (*)(ggml_backend_dev_t);

inline const provider_v1 * provider_for_device(ggml_backend_dev_t dev) {
    const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) { return nullptr; }
    const auto get_dev = reinterpret_cast<get_dev_provider_v1>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_dev_provider_v1"));
    if (get_dev) { return get_dev(dev); }
    const auto get = reinterpret_cast<get_provider_v1>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_ssd_provider_v1"));
    return get ? get() : nullptr;
}

inline const transport_v2 * dense_transport(const provider_v1 * provider) {
    if (!provider || provider->version != 2 || provider->size != sizeof(*provider) ||
            !provider->device_ordinal || !provider->attach_services || !provider->stream) {
        return nullptr;
    }
    const auto * transport = provider->transport;
    return transport && transport->version == transport_version && transport->size == sizeof(*transport) &&
        transport->runtime_services_size == sizeof(runtime_services) && transport->create &&
        transport->quiesce && transport->destroy && transport->stream_plan && transport->stream_use &&
        transport->stream_release && transport->stream_files && transport->stream_wait_stats ? transport : nullptr;
}

}} // namespace ssd::gpu
