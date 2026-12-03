// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// The alignment of direct expert reads, unless the file needs a larger sector.
#define SSD_EXPERT_READ_UNIT 4096u

struct ssd_expert_read { uint64_t offset, bytes, data_offset; };

// The smallest aligned read covering the logical payload.
static inline struct ssd_expert_read ssd_expert_read_aligned(uint64_t offset, uint64_t bytes, uint64_t alignment) {
    struct ssd_expert_read r;
    r.data_offset = offset % alignment;
    r.offset = offset - r.data_offset;
    r.bytes = (r.data_offset + bytes + alignment - 1) / alignment * alignment;
    return r;
}

static inline struct ssd_expert_read ssd_expert_read_of(uint64_t offset, uint64_t bytes) {
    return ssd_expert_read_aligned(offset, bytes, SSD_EXPERT_READ_UNIT);
}
