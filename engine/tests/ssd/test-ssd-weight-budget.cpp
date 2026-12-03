// SPDX-License-Identifier: Apache-2.0
#include "fit.h"
#include "arg.h"
#include "common.h"
#include "inferssd/options.h"
#include "../../src/llama-ext.h"
#include "../../ggml/src/ggml-backend-impl.h"
#include "../../ggml/src/ggml-ssd/host/room.h"
#if defined(__linux__)
#include "../../ggml/src/ggml-ssd/host/ledger.h"
#endif

#include <cstring>

static void shared_device_fit() {
    constexpr uint64_t gib = uint64_t{1} << 30;
    bool unified = true;
    bool discrete = false;
    ggml_backend_reg registry{};
    registry.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
        if (std::strcmp(name, "ggml_backend_ssd_dev_shares_host_memory") != 0) { return nullptr; }
        auto shares = +[](ggml_backend_dev_t dev) { return *static_cast<const bool *>(dev->context); };
        return reinterpret_cast<void *>(shares);
    };
    ggml_backend_device gpu{};
    gpu.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    gpu.reg = &registry;

    const llama_memory_breakdown_data usage{2 * gib, gib / 2, gib / 4};
    uint64_t weights = 0;
    uint64_t working = gib / 4; // CPU work already in the host budget.
    gpu.context = &unified;
    GGML_ASSERT(llama_ssd_device_shares_host_memory(&gpu));
    GGML_ASSERT(common_ssd_charge_shared_device(&gpu, usage, weights, working));
    GGML_ASSERT(weights == 2 * gib && working == gib);

    const ssd::host::ledger_terms ledger;
    const auto uncapped = ledger.fit_room(16 * gib, 8 * gib, UINT64_MAX);
    GGML_ASSERT(common_ssd_weight_room(uncapped.preferred, working, weights) == 4 * gib + gib / 2);
    const auto capped = ledger.fit_room(16 * gib, 8 * gib, 4 * gib);
    const auto shared_room = common_ssd_weight_room(capped.hard, working, weights);
    GGML_ASSERT(shared_room == gib);
    GGML_ASSERT(common_ssd_weights_spill(shared_room, 2 * gib, 0));

    gpu.context = &discrete;
    weights = 0;
    working = gib / 4;
    GGML_ASSERT(!llama_ssd_device_shares_host_memory(&gpu));
    GGML_ASSERT(!common_ssd_charge_shared_device(&gpu, usage, weights, working));
    GGML_ASSERT(weights == 0 && working == gib / 4);
    GGML_ASSERT(!common_ssd_weights_spill(common_ssd_weight_room(capped.hard, working, weights), 2 * gib, 0));

    ggml_backend_device igpu{};
    igpu.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; };
    GGML_ASSERT(llama_ssd_device_shares_host_memory(&igpu));
    gpu.reg = nullptr;
    GGML_ASSERT(!llama_ssd_device_shares_host_memory(&gpu));
    GGML_ASSERT(!llama_ssd_device_shares_host_memory(nullptr));
}

#if defined(__linux__)
static void linux_native_host_fit() {
    const std::map<std::string, std::string> files{
        {"/proc/self/cgroup", "0::/fixture\n"},
        {"/proc/meminfo", "MemAvailable: 16777216 kB\n"},
        {"/sys/fs/cgroup/fixture/memory.max", "10737418240\n"},
        {"/sys/fs/cgroup/fixture/memory.current", "3221225472\n"},
        {"/sys/fs/cgroup/fixture/memory.stat", "active_file 0\ninactive_file 1073741824\n"},
    };
    ssd::host::room measured;
    GGML_ASSERT(ssd_host_ledger::placement_terms(measured, [&](const std::string & path, std::string & text) {
        const auto found = files.find(path);
        if (found == files.end()) { return false; }
        text = found->second;
        return true;
    }));
    GGML_ASSERT(measured.available == (uint64_t{16} << 30) && measured.surplus() == (uint64_t{8} << 30));

    // Also check the ordinary native entry point on hosts with readable placement accounting.
    if (ssd_host_ledger::placement_terms(measured)) {
        uint64_t available = 0;
        GGML_ASSERT(llama_ssd_host_room(available));
        common_params automatic;
        common_ssd_enable_auto_host_limit(automatic);
        GGML_ASSERT(automatic.ssd_enabled && automatic.ssd_weight_auto_host_bytes.has_value());
    }
    common_params explicit_cap;
    explicit_cap.ssd_weight_auto_host_bytes = uint64_t{4} << 30;
    common_ssd_enable_auto_host_limit(explicit_cap);
    GGML_ASSERT(explicit_cap.ssd_weight_auto_host_bytes == (uint64_t{4} << 30));
    common_params explicit_staging;
    explicit_staging.ssd_weight_budget = 2 << 20;
    common_ssd_enable_auto_host_limit(explicit_staging);
    GGML_ASSERT(!explicit_staging.ssd_weight_auto_host_bytes);
}
#endif

int main() {
    shared_device_fit();
    common_params locked;
    locked.use_mlock = true;
    common_ssd_enable_auto_host_limit(locked);
    GGML_ASSERT(!locked.ssd_weight_auto_host_bytes && !locked.ssd_enabled);
#if defined(__linux__)
    linux_native_host_fit();
#endif
    constexpr uint64_t mib = 1 << 20;
    common_params arguments;
    char program[] = "weight-budget";
    char model_option[] = "-m";
    char model[] = "model.gguf";
    char batch_option[] = "-b";
    char ubatch_option[] = "-ub";
    auto batch = std::to_string(arguments.n_batch);
    auto ubatch = std::to_string(arguments.n_ubatch);
    char * argv[] = {program, model_option, model, batch_option, batch.data(), ubatch_option, ubatch.data(), nullptr};
    GGML_ASSERT(common_params_parse(sizeof(argv) / sizeof(*argv) - 1, argv, arguments, LLAMA_EXAMPLE_COMMON));
    GGML_ASSERT(arguments.batch_explicit && arguments.ubatch_explicit);
    // Metadata-only fitting saw 3448 MiB on the T4. Once the complete Ergo
    // tokenizer and mappings were live, only 2091 MiB remained for weights.
    std::map<ggml_backend_dev_t, uint64_t> limits;
    ggml_backend_dev_t first = reinterpret_cast<ggml_backend_dev_t>(1);
    ggml_backend_dev_t second = reinterpret_cast<ggml_backend_dev_t>(2);
    GGML_ASSERT(common_ssd_refit_device(limits, first, 2091 * mib));
    GGML_ASSERT(limits.at(first) == 2091 * mib);
    GGML_ASSERT(common_ssd_refit_device(limits, second, 0));
    GGML_ASSERT(common_ssd_refit_device(limits, first, 1950 * mib));
    GGML_ASSERT(limits.at(first) == 1950 * mib && limits.at(second) == 0);
    GGML_ASSERT(!common_ssd_refit_device(limits, first, 1950 * mib));
    GGML_ASSERT(!common_ssd_refit_device(limits, first, 4096 * mib));
    GGML_ASSERT(!common_ssd_refit_device(limits, second, 512 * mib));

    // On WDDM, observe the resident weights once, then admit only the pending context work.
    const common_ssd_wddm_startup startup{first, 9109 * mib, 322 * mib, 54 * mib, 1024 * mib};
    const ssd::host::ledger_terms startup_ledger;
    const auto shortage_after_weights = [&](uint64_t commit) {
        const auto after_device_work = common_ssd_weight_room(commit, startup.device_work_bytes);
        const auto missing_device = common_ssd_weight_room(startup.device_work_bytes, commit);
        return startup_ledger.fit_room(after_device_work, UINT64_MAX, UINT64_MAX,
            startup.host_work_bytes + COMMON_SSD_MIN_STAGING_BYTES, missing_device).preferred_shortage;
    };
    GGML_ASSERT(shortage_after_weights(332 * mib) == 558 * mib);
    GGML_ASSERT(shortage_after_weights(890 * mib - 1) == 1);
    GGML_ASSERT(shortage_after_weights(890 * mib) == 0);
    GGML_ASSERT(shortage_after_weights(1097 * mib) == 0);
    GGML_ASSERT(shortage_after_weights(18 * mib) == 872 * mib);
    GGML_ASSERT(startup.device_room_after_shortage(shortage_after_weights(18 * mib)) == (9109 + 1024 - 872) * mib);
    GGML_ASSERT(startup.device_room_after_shortage(9999 * mib) == 1024 * mib);

    constexpr uint64_t gib = 1024 * mib;
    ssd::host::ledger_terms ledger;
    ledger.margin = 8 * gib;

    const auto host = ledger.fit_room(16 * gib, UINT64_MAX, UINT64_MAX);
    GGML_ASSERT(host.preferred == 8 * gib && host.hard == 16 * gib);
    GGML_ASSERT(common_ssd_weights_spill(host.preferred, 10 * gib, 0));
    GGML_ASSERT(!common_ssd_weights_spill(host.preferred, 3 * gib, 1 * gib));

    // Work buffers and unified-device allocations are due in both budgets.
    GGML_ASSERT(common_ssd_weight_room(host.preferred, 2 * gib, 1 * gib) == 5 * gib);
    GGML_ASSERT(common_ssd_weight_room(host.hard, 2 * gib, 1 * gib) == 13 * gib);
    GGML_ASSERT(common_ssd_weights_spill(5 * gib, 4 * gib, 2 * gib));
    GGML_ASSERT(!common_ssd_weights_spill(5 * gib, 4 * gib, 1 * gib));

    // A configured system floor does not shrink the separately bounded envelope or caller cap.
    const auto envelope = ledger.fit_room(16 * gib, 6 * gib, UINT64_MAX);
    GGML_ASSERT(envelope.preferred == 6 * gib - ledger.reserve && envelope.hard == 6 * gib);
    const auto capped = ledger.fit_room(16 * gib, 10 * gib, 4 * gib);
    GGML_ASSERT(capped.preferred == 4 * gib && capped.hard == 4 * gib);
    GGML_ASSERT(ledger.fit_room(16 * gib, 10 * gib, 4 * gib, 4 * gib + 1).preferred_shortage == 1);
    GGML_ASSERT(ledger.fit_room(16 * gib, 0, UINT64_MAX, 3 * mib, 0, 4 * mib).preferred_shortage == 519 * mib);

    // Leave the system floor intact when possible, but admit the indispensable ring within the hard room.
    const auto tight = ledger.fit_room(2 * gib + 3 * mib, UINT64_MAX, UINT64_MAX);
    const auto ring_room = common_ssd_weight_room(tight.hard, 2 * gib, 0);
    GGML_ASSERT(tight.preferred == 0 && ring_room == 3 * mib);
    GGML_ASSERT(common_ssd_staging_bytes(tight.preferred, ring_room) == COMMON_SSD_MIN_STAGING_BYTES);
    GGML_ASSERT(common_ssd_staging_bytes(0, COMMON_SSD_MIN_STAGING_BYTES - 1) == 0);
    GGML_ASSERT(common_ssd_staging_bytes(3 * mib, 4 * mib) == 3 * mib);

    // A speech sidecar in params.mmproj.path consumes a single projector share.
    const uint64_t text = 2390 * mib;
    const uint64_t sidecar = 1951 * mib;
    const uint64_t speech_room = text + sidecar;
    GGML_ASSERT(!common_ssd_weights_spill(speech_room, text, sidecar));
    GGML_ASSERT(common_ssd_weights_spill(speech_room - 1, text, sidecar));
    GGML_ASSERT(common_ssd_weights_spill(speech_room, text, 2 * sidecar));
    common_ssd_batch held{};
    auto fits = [&](common_ssd_batch candidate) {
        held = candidate;
        return candidate.logical <= 700 && candidate.physical <= 190;
    };
    // Preserving a logical maximum needn't pin the physical batch.
    GGML_ASSERT(common_ssd_refit_batch({640, 512}, true, false, llama_prefill_ubatch_search, fits));
    GGML_ASSERT(held.logical == 640 && held.physical == 190);
    // The explicitly requested physical batch must still be effective at the new logical limit.
    GGML_ASSERT(common_ssd_refit_batch({900, 190}, false, true, llama_prefill_ubatch_search, fits));
    GGML_ASSERT(held.logical == 700 && held.physical == 190);
    auto fits_small = [&](common_ssd_batch candidate) {
        held = candidate;
        return candidate.logical == 6 && candidate.physical == 6;
    };
    GGML_ASSERT(common_ssd_refit_batch({8, 6}, false, true, llama_prefill_ubatch_search, fits_small));
    GGML_ASSERT(held.logical == 6 && held.physical == 6);
    GGML_ASSERT(common_ssd_refit_batch({900, 512}, false, false, llama_prefill_ubatch_search, fits));
    GGML_ASSERT(held.logical == 700 && held.physical == 190);
    GGML_ASSERT(!common_ssd_refit_batch({900, 512}, true, true, llama_prefill_ubatch_search, fits));
    GGML_ASSERT(!common_ssd_refit_batch({900, 512}, false, true, llama_prefill_ubatch_search, fits));
}
