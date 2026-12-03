// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "clip.h"

// The YuE2 stereo codec and each MiniMax Music3 audio channel share this decoder layout.
// Inputs and outputs are frame-major with the channel dimension contiguous.
std::vector<float> mtmd_music_vae_decode(clip_ctx * clip, int threads, int channels,
        const std::vector<float> & latents);
