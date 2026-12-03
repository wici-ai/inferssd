// SPDX-License-Identifier: Apache-2.0
#include "fit.h"
#include "arg.h"
#include "common.h"
#include "../../src/llama-ext.h"
#include "../../ggml/src/ggml-ssd/host/room.h"

int main() {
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
