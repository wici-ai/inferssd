#pragma once

#include "llama-ssd.h"
#include "telemetry.h"
#include "ggml-ssd/settings/settings.h"
#include "ggml-ssd/telemetry/telemetry.h"
#include "ggml-ssd/runtime-services.h"
#include "ggml-ssd/store/source.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/stream/runtime.h"

#include <memory>
#include <map>
#include <vector>

struct llama_ssd_options {
    ssd::settings::snapshot settings;
    ssd::telemetry::debug_channels debug;
    std::string telemetry_file;
    // The executors' events for each layer and each prompt graph go to the telemetry file. Without them the file
    // holds the settings and the contract line alone.
    bool layer_events = true;
    // Decode-probe mode: disables the dynamic per-expert VRAM tier while permitting full-fit GPU expert homing.
    bool probe_mode = false;
};

struct llama_ssd_source_delete {
    void (*close)(void *) noexcept = nullptr;
    void operator()(void * source) const noexcept { if (source) { close(source); } }
};

// Declare this owner before executors in llama_context. Reverse destruction
// then joins every borrowed publisher before closing the event stream, also
// when construction of a later member throws.
struct llama_ssd_context {
    const ssd::settings::snapshot settings;
    const ssd::telemetry::debug_channels debug;
    const bool probe_mode = false;
    std::shared_ptr<ssd::host::process_arbiter> host_owner;
    std::unique_ptr<ssd::host::context_client> host;
    std::unique_ptr<void, llama_ssd_source_delete> source_owner;
    ssd::store::source_view sources;
    std::unique_ptr<ssd::telemetry::writer> events;
    llama_ssd_telemetry diagnostics;
    ssd::runtime_services services;
    ggml_backend_dev_t primary_device = nullptr;
    std::unique_ptr<void, llama_ssd_source_delete> gpu_transport;
    ssd::stream::runtime stream;

    explicit llama_ssd_context(const llama_ssd_options & options, const std::string & mtp_path = {}, int32_t mtp_layer = -1);
    struct device_binding {
        std::unique_ptr<ssd::host::context_client> host;
        ssd::runtime_services services;
        std::unique_ptr<void, llama_ssd_source_delete> transport;
    };
    enum class backend_role {
        model,
        expert_peer,
    };
    std::map<ggml_backend_dev_t, device_binding> additional_devices;
    void attach_backend(ggml_backend_t backend, llama_split_mode mode, bool dense_streaming = true,
            backend_role role = backend_role::model);
    const ssd::runtime_services & services_for(ggml_backend_dev_t device) const;
    const ssd::runtime_services * bound_services_for(ggml_backend_dev_t device) const;
    ggml_backend_dev_t device_for(const ssd::runtime_services & target) const;
};

struct llama_ssd_host_reservation {
    ssd::host::allocation_ticket ticket;
};

// Check whether `backend_name` is in the comma-separated backend set declared for `key`
// in `ssd::settings::registry()` (true when the setting declares no backend restriction).
bool llama_ssd_setting_allows_backend(const char * key, const char * backend_name);

// Select `ep_size - 1` distinct discrete peer GPUs matching `primary_dev`'s backend registry,
// preserving the order in `eligible_devices`. Throws if the backend is outside `expert.parallel`'s
// declared backend set or fewer eligible peers are available.
std::vector<ggml_backend_dev_t> llama_ssd_select_ep_peers(
        ggml_backend_dev_t primary_dev,
        const std::vector<ggml_backend_dev_t> & eligible_devices,
        uint64_t ep_size);
