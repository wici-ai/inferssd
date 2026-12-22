#pragma once

#include "mtmd-image.h"

// the clip_ctx of the tests that compile mtmd-image.cpp: the preprocessors only read its hparams, through the
// clip_get_hparams stub in test-nemochonk-support-vision.cpp
struct clip_ctx {
    clip_hparams hparams;
};
