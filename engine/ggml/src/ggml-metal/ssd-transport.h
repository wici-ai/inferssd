// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ssd { namespace gpu {
struct transport_v2;

// Dense copies into the CPU-addressable default buffers of a shared Metal device.
const transport_v2 & metal_shared_transport();
}}
