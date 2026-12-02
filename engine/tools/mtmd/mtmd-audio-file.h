#pragma once

#include <cstddef>
#include <string>
#include <vector>

// Read at most max_samples of mono PCM at sample_rate.
std::vector<float> mtmd_read_audio_file(const std::string & path, int sample_rate, size_t max_samples);
