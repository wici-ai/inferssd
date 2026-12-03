// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "inkling-resident.h"

#include <vector>

// The cache owns buffer metadata for its current arena. The backend borrows
// the weight pages and the submitting graph holds the cache lock until its fence.
struct inkling_buffer_pool {
    struct span {
        void *                address;
        size_t                bytes;
        ggml_backend_buffer_t buffer;
    };

    uint64_t           generation = 0;
    uint64_t           imports    = 0;
    uint64_t           hits       = 0;
    ggml_backend_dev_t device     = nullptr;
    std::vector<span>  spans;

    void clear() {
        for (const auto & item : spans) {
            ggml_backend_buffer_free(item.buffer);
        }
        spans.clear();
    }

    ~inkling_buffer_pool() { clear(); }

    ggml_backend_buffer_t get(uint64_t           current_generation,
                              ggml_backend_dev_t dev,
                              void *             address,
                              size_t             bytes,
                              inkling_map_fn     map) {
        if (generation != current_generation || device != dev) {
            clear();
            generation = current_generation;
            device     = dev;
        }
        for (const auto & item : spans) {
            if (item.address == address) {
                if (item.bytes == bytes) {
                    ++hits;
                    return item.buffer;
                }
                clear();
                break;
            }
        }
        auto * buffer = map(dev, address, bytes, bytes);
        if (!buffer) {
            clear();
            return nullptr;
        }
        try {
            spans.push_back({ address, bytes, buffer });
        } catch (...) {
            ggml_backend_buffer_free(buffer);
            clear();
            return nullptr;
        }
        ++imports;
        return buffer;
    }
};
