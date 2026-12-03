// SPDX-License-Identifier: Apache-2.0
// One submission exclusively owns the cache's current generation. No payload is copied.
// Reject partial, reordered, inflight and non-affine slots before exposing any pointers.
extern "C" bool inkling_resident_acquire(ssd_cpu_sink * sink, inkling_resident_layer * layers, size_t count) {
    if (!sink || !layers || !count || count != size_t(sink->layout.n_layers)) {
        return false;
    }
    std::unique_lock<sink_run_mutex> lock(sink->run_mutex, std::try_to_lock);
    if (!lock || sink->inkling_resident_locked.load()) {
        return false;
    }
    sink->prefetch_drain();
    auto & cache = sink->cache;
    if (!cache.active || cache.paused || !cache.arena || cache.layers.size() != count) {
        return false;
    }
    if (cache.check_room(0, nullptr, nullptr, true) != cache.room_ok) {
        sink->resident_buffers.clear();
        return false;
    }
    for (size_t l = 0; l < count; ++l) {
        auto &       out      = layers[l];
        const auto & physical = cache.layers[l];
        const int    index    = sink->index_of(physical.id);
        if (index < 0 || physical.count < size_t(sink->layout.experts)) {
            return false;
        }
        const auto & format = sink->layout.formats[sink->layout.layers[index].format];
        out                 = {};
        out.id              = physical.id;
        out.experts         = sink->layout.experts;
        out.base            = cache.arena + cache.offsets[physical.begin];
        out.bytes           = cache.offsets[physical.begin + out.experts] - cache.offsets[physical.begin];
        out.stride          = cache.slot_bytes(physical.begin);
        for (int e = 0; e < out.experts; ++e) {
            const size_t at    = physical.begin + e;
            const auto & entry = cache.entries[at];
            if (!entry.valid || !entry.resident || !entry.enabled || entry.reserved || entry.inflight || entry.lent ||
                entry.leases || entry.generation != cache.generation || entry.layer_index != l || entry.id != e ||
                cache.slot_bytes(at) != out.stride) {
                return false;
            }
            for (int r = 0; r < 3; ++r) {
                ssd_cpu_sink_source src{};
                if (!sink->source_of(index, e, r, &src) || !src.payload_nbytes ||
                    !(entry.source[r] == cache.key(src))) {
                    return false;
                }
                const size_t pos = size_t(cache.data(int(at), r) - static_cast<char *>(out.base));
                if (!e) {
                    out.role_offset[r] = pos;
                    out.prefix[r]      = uint32_t(src.data_offset);
                    out.type[r]        = format.role[r].type;
                    out.columns[r]     = format.role[r].columns;
                    out.rows[r]        = format.role[r].rows;
                }
                if (e == 1) {
                    out.step[r] = (uint32_t(src.data_offset) + 4096 - out.prefix[r]) % 4096;
                }
                if (pos != out.role_offset[r] + e * out.stride ||
                    src.data_offset != (out.prefix[r] + uint64_t(e) * out.step[r]) % 4096 ||
                    pos + src.data_offset + src.payload_nbytes > out.bytes) {
                    return false;
                }
            }
        }
    }
    if (!cache.before_logical_evict) {
        cache.before_logical_evict = [](void * opaque) {
            static_cast<ssd_cpu_sink *>(opaque)->resident_buffers.clear();
        };
        cache.evict_arg = sink;
    }
    sink->inkling_resident_locked = true;
    lock.release();  // Only inkling_resident_release, on this thread after the graph's fence, unlocks it.
    return true;
}

extern "C" ggml_backend_buffer_t inkling_resident_get_buffer(ssd_cpu_sink *     sink,
                                                             ggml_backend_dev_t dev,
                                                             void *             address,
                                                             size_t             size,
                                                             inkling_map_fn     map) {
    if (!sink || !sink->run_mutex.held() || !sink->inkling_resident_locked.load() || !map) {
        return nullptr;
    }
    return sink->resident_buffers.get(sink->cache.generation, dev, address, size, map);
}

extern "C" void inkling_resident_release(ssd_cpu_sink * sink) {
    GGML_ASSERT(sink && sink->run_mutex.held() && sink->inkling_resident_locked.exchange(false));
    sink->run_mutex.unlock();
}
