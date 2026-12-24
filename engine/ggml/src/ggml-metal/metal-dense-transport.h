#pragma once

#include "ggml-backend.h"
#include "ggml-metal-device.h"
#include "ggml-ssd/gpu/transport.h"

namespace ssd { namespace gpu {

bool metal_dense_stream_attach_services(ggml_backend_t backend, const runtime_services * services,
        char * error, size_t error_size) noexcept;

bool metal_dense_stream_buffer_is_shared(ggml_backend_buffer_t buf) noexcept;

// Context-owned dense weight streaming transport for Apple Silicon Metal (UMA shared buffers).
const transport_v2 * metal_dense_transport_v2();

}} // namespace ssd::gpu
