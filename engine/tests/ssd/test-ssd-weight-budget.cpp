// SPDX-License-Identifier: Apache-2.0
#include "fit.h"
#include "../../ggml/src/ggml-ssd/host/room.h"

int main() {
    constexpr uint64_t mib = 1 << 20;
    // Metadata-only fitting saw 3448 MiB on the T4. Once the complete Ergo
    // tokenizer and mappings were live, only 2091 MiB remained for weights.
    std::map<ggml_backend_dev_t, uint64_t> limits;
    ggml_backend_dev_t first = reinterpret_cast<ggml_backend_dev_t>(1);
    ggml_backend_dev_t second = reinterpret_cast<ggml_backend_dev_t>(2);
    GGML_ASSERT(common_ssd_refit_device(limits, first, 2091 * mib));
    GGML_ASSERT(limits.at(first) == 2091 * mib);
    GGML_ASSERT(common_ssd_refit_device(limits, second, 0));
    GGML_ASSERT(common_ssd_refit_device(limits, first, 1950 * mib));
    GGML_ASSERT(limits.at(first) == 0 && limits.at(second) == 0);
    GGML_ASSERT(!common_ssd_refit_device(limits, first, 4096 * mib));
    GGML_ASSERT(!common_ssd_refit_device(limits, second, 512 * mib));

    // On WDDM, observe the resident weights once, then admit only the pending context work.
    const common_ssd_wddm_startup startup{first, 9109 * mib, 322 * mib, 54 * mib};
    const ssd::host::ledger_terms startup_ledger;
    const auto room_after_weights = [&](uint64_t commit) {
        const auto after_device_work = common_ssd_weight_room(commit, startup.device_work_bytes);
        return startup_ledger.fit_room(after_device_work, UINT64_MAX, UINT64_MAX).preferred;
    };
    GGML_ASSERT(!startup.fits(room_after_weights(332 * mib)));
    GGML_ASSERT(!startup.fits(room_after_weights(890 * mib - 1)));
    GGML_ASSERT(startup.fits(room_after_weights(890 * mib)));
    GGML_ASSERT(startup.fits(room_after_weights(1097 * mib)));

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
    GGML_ASSERT(common_ssd_refit_ubatch(512, 512) == 128);
    GGML_ASSERT(common_ssd_refit_ubatch(256, 128) == 32);
    GGML_ASSERT(common_ssd_refit_ubatch(64, 512) == 32);
    GGML_ASSERT(common_ssd_refit_ubatch(32, 32) == 0);
    GGML_ASSERT(common_ssd_refit_ubatch(8, 512) == 0);
}
