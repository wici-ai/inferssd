// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

// Read at most max_samples of mono PCM at sample_rate.
std::vector<float> mtmd_read_audio_file(const std::string & path, int sample_rate, size_t max_samples);

bool mtmd_read_audio_chunks(const std::string & path, int rate, size_t chunk_samples,
        const std::function<bool(const float *, size_t)> & consume);
