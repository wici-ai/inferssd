#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <vector>

// A bounded directory for a device copy of selected host KV rows. As in
// BasinKV, pin the entire selection before letting CLOCK recycle any slot.
// Row numbers are physical cache cells. Writes must invalidate even when
// their logical sequence position did not change (e.g. prefix rollback).
class llama_kv_clock {
    struct entry {
        int32_t row = -1;
        int32_t next = -1;
        bool referenced = false;
        bool pinned = false;
    };
    std::vector<entry> slots;
    // Chaining keeps the directory proportional to the hot set even at 1M
    // context. Never allocate or rehash while a CPU graph node is running.
    std::vector<int32_t> heads;
    size_t hand = 0;

    int32_t * find(size_t row) {
        auto * link = &heads[row % heads.size()];
        while (*link >= 0 && size_t(slots[*link].row) != row) {
            link = &slots[*link].next;
        }
        return link;
    }

public:
    explicit llama_kv_clock(size_t capacity) : slots(capacity), heads(2*capacity + 1, -1) {}

    void clear() {
        std::fill(heads.begin(), heads.end(), -1);
        std::fill(slots.begin(), slots.end(), entry{});
        hand = 0;
    }

    void invalidate(size_t row) {
        auto * link = find(row);
        if (*link >= 0) {
            auto & slot = slots[*link];
            *link = slot.next;
            slot = {};
        }
    }

    // The caller supplies valid cells in attention order. Only the first
    // occurrence of a cold row counts as a miss. Later occurrences get the
    // same slot and a negative source, which the caller resolves before launch.
    size_t plan(const int32_t * rows, size_t count, int32_t * sources, int32_t * destinations) {
        GGML_ASSERT(count <= slots.size());
        for (size_t i = 0; i < count; ++i) {
            const auto slot = *find(rows[i]);
            if (slot >= 0) {
                slots[slot].pinned = true;
            }
        }

        size_t misses = 0;
        for (size_t i = 0; i < count; ++i) {
            int32_t slot = *find(rows[i]);
            sources[i] = -1;
            if (slot < 0) {
                for (;;) {
                    const size_t victim = hand;
                    hand = (hand + 1) % slots.size();
                    auto & e = slots[victim];
                    if (e.pinned) {
                        continue;
                    }
                    if (e.referenced) {
                        e.referenced = false;
                        continue;
                    }
                    if (e.row >= 0) {
                        invalidate(e.row);
                    }
                    slot = int32_t(victim);
                    e.row = sources[i] = rows[i];
                    auto & head = heads[rows[i] % heads.size()];
                    e.next = head;
                    head = slot;
                    ++misses;
                    break;
                }
            }
            slots[slot].pinned = slots[slot].referenced = true;
            destinations[i] = slot;
        }
        for (size_t i = 0; i < count; ++i) {
            slots[destinations[i]].pinned = false;
        }
        return misses;
    }
};
