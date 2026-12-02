// SPDX-License-Identifier: Apache-2.0
#include "fit.h"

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

    const uint64_t room = common_ssd_weight_room(640 * mib, 96 * mib);
    GGML_ASSERT(room == 384 * mib);
    // 448 MiB of model weights, no discrete GPU room.
    GGML_ASSERT(common_ssd_weights_spill(room, 448 * mib, 0));
    // The same model fits once the 8 GiB discrete GPU takes the 416 MiB it can run.
    GGML_ASSERT(!common_ssd_weights_spill(room, 32 * mib, 0));
    // An MTP candidate and a projector are priced as additional resident bytes.
    GGML_ASSERT(common_ssd_weights_spill(room, (32 + 300) * mib, 80 * mib));
    GGML_ASSERT(!common_ssd_weights_spill(room, (32 + 300) * mib, 32 * mib));
    // A speech sidecar in params.mmproj.path consumes a single projector share.
    const uint64_t text = 2390 * mib;
    const uint64_t sidecar = 1951 * mib;
    const uint64_t speech_room = text + sidecar;
    GGML_ASSERT(!common_ssd_weights_spill(speech_room, text, sidecar));
    GGML_ASSERT(common_ssd_weights_spill(speech_room - 1, text, sidecar));
    GGML_ASSERT(common_ssd_weights_spill(speech_room, text, 2 * sidecar));
    // A GPU allocation in unified memory consumes the same host allowance as CPU weights.
    GGML_ASSERT(common_ssd_weight_room(640 * mib, 96 * mib, 320 * mib) == 64 * mib);
    GGML_ASSERT(common_ssd_weights_spill(64 * mib, 80 * mib, 0));
    GGML_ASSERT(common_ssd_weight_room(640 * mib, 576 * mib) == 64 * mib);
    GGML_ASSERT(common_ssd_refit_ubatch(512, 512) == 128);
    GGML_ASSERT(common_ssd_refit_ubatch(256, 128) == 32);
    GGML_ASSERT(common_ssd_refit_ubatch(64, 512) == 32);
    GGML_ASSERT(common_ssd_refit_ubatch(32, 32) == 0);
    GGML_ASSERT(common_ssd_refit_ubatch(8, 512) == 0);
}
