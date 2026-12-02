// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../runtime-services.h"
#include <array>
#include <cstddef>
#include <cstdint>

namespace ssd { namespace gpu {
inline constexpr uint32_t transport_version = 6;

// A streamed weight's bytes in host memory, copied into its place in a device ring for each graph. Its place is
// `device`; `start` is where it begins in the ring's virtual order: a graph's items follow each other at increasing
// starts, never across a multiple of the ring's bytes, and the next graph's begin a pass (the pass bytes, a multiple
// of the ring's bytes) later, so an item lands at the same place every graph.
struct stream_item {
    const char * name;
    const void * host;
    size_t bytes;
    void * device;
    uint64_t start;
    bool pinned = false;
    // GGUF SSD buffers identify the file extent without exposing readable host data.
    bool require_file = false;
};

// A model file the context maps at `base` (its first `bytes`), and a descriptor of it that reads around the page
// cache (platform::open_direct): an item whose bytes lie in the mapping is read from the drive instead.
struct stream_file {
    const void * base;
    uint64_t bytes;
    int fd;
};

enum class stream_source : size_t {
    host, pinned, mapped, direct, count,
};

constexpr stream_source select_stream_source(bool pinned, bool mapped, bool direct_slots) noexcept {
    return pinned ? stream_source::pinned :
        !mapped ? stream_source::host :
        direct_slots ? stream_source::direct : stream_source::mapped;
}

struct stream_io {
    uint64_t read_bytes = 0;
    uint64_t reads = 0;
    const char * backend = nullptr;
    stream_source source = stream_source::host;
};

struct stream_totals {
    std::array<uint64_t, size_t(stream_source::count)> copy_bytes{};
    stream_io direct;

    uint64_t from(stream_source source) const noexcept { return copy_bytes[size_t(source)]; }
};

// The context's GPU transport. CUDA pointers are opaque here; L1 owns no CUDA resources. stream_plan: the items of the
// graphs to come, in the order their copies are used, in a ring of ring_bytes whose passes are pass_bytes, after the
// work queued on the stream (no items: the transport finishes its copies and keeps none); a plan equal to the current
// one keeps the copies already made. With repeat disabled, copies stop at the end of the current graph.
// stream_use: the item's bytes are in place before the work queued on the stream next (ahead: whether its copy was
// issued before); its copies follow the plan's order, wrapping into the next graph's. stream_release: the work that
// reads the item's place is queued on the stream. stream_files: the files the context maps; the transport owns their
// descriptors from then on (it keeps those it can read around the page cache, and closes the others).
// An item read from the drive whose read fails fails its use: its mapping is not read instead.
struct transport_v2 {
    uint32_t version;
    size_t size;
    size_t runtime_services_size;
    void * (*create)(const runtime_services *, int device, char *, size_t) noexcept;
    void (*quiesce)(void *) noexcept;
    void (*destroy)(void *) noexcept;
    bool (*stream_plan)(void *, const stream_item *, size_t, uint64_t ring_bytes, uint64_t pass_bytes, bool repeat,
                        void * stream) noexcept;
    bool (*stream_use)(void *, size_t, void * stream, bool * ahead, stream_io *) noexcept;
    bool (*stream_release)(void *, size_t, void * stream) noexcept;
    bool (*stream_files)(void *, const stream_file *, size_t) noexcept;
};
}} // namespace ssd::gpu
