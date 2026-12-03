// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

struct ssd_cpu_sink;

struct inkling_resident_layer {
    int      id, experts, type[3], columns[3], rows[3];
    void *   base;
    size_t   bytes, stride, role_offset[3];
    uint32_t prefix[3], step[3];
};

using inkling_acquire_fn = bool (*)(ssd_cpu_sink *, inkling_resident_layer *, size_t);
using inkling_release_fn = void (*)(ssd_cpu_sink *);
extern "C" bool inkling_resident_acquire(ssd_cpu_sink *, inkling_resident_layer *, size_t);
extern "C" void inkling_resident_release(ssd_cpu_sink *);

using inkling_map_fn = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, size_t);
using inkling_get_buffer_fn =
    ggml_backend_buffer_t (*)(ssd_cpu_sink *, ggml_backend_dev_t, void *, size_t, inkling_map_fn);
extern "C" ggml_backend_buffer_t inkling_resident_get_buffer(ssd_cpu_sink *,
                                                             ggml_backend_dev_t,
                                                             void *,
                                                             size_t,
                                                             inkling_map_fn);
