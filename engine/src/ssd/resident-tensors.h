// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-ssd/store/index.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/settings/result.h"

#ifdef _WIN32
#include "ggml-ssd/io/read-ring.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/platform/memory.h"
#endif

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using llama_ssd_reserve_bytes = std::function<ssd::result<ssd::host::allocation_ticket>(uint64_t, uint64_t)>;

// A requested placement can be retried before it has read any model payload.
class llama_ssd_resident_allocation_error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct llama_ssd_admitted_tensor_set {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    ggml_tensor * get(const char * name) const { return ctx && name ? ggml_get_tensor(ctx.get(), name) : nullptr; }
    uint64_t logical_read_bytes = 0, direct_read_bytes = 0, direct_reads = 0;
    const char * read_backend = nullptr;
};

#ifdef _WIN32
class llama_ssd_resident_direct_reader {
public:
    static constexpr size_t alignment = 64u << 10;
    static constexpr size_t chunk = 4u << 20;
    static constexpr size_t reserved_bytes = chunk + 2 * alignment;

    llama_ssd_resident_direct_reader() : staging_(ssd::platform::aligned_alloc_bytes(alignment, reserved_bytes),
            ssd::platform::aligned_free) {
        if (!staging_) { throw std::runtime_error("resident direct-read staging allocation"); }
        check(ring_.init(1, false));
    }
    void read(const ssd::store::source_index & source, ggml_tensor * tensor, llama_ssd_admitted_tensor_set & stats) {
        const size_t size = ggml_nbytes(tensor);
        int fd = -1;
        uint64_t base = 0;
        if (!source.resident_direct_extent(ggml_get_name(tensor), size, fd, base)) {
            throw std::runtime_error(std::string("verified direct resident extent unavailable: ") + ggml_get_name(tensor));
        }
        const size_t granule = std::max<size_t>(4096, ssd::platform::direct_alignment(fd));
        if (granule > alignment || (granule & (granule - 1)) != 0) {
            throw std::runtime_error("resident direct-read alignment exceeds the staging buffer");
        }
        for (size_t offset = 0; offset < size; ) {
            const uint64_t pos = base + offset;
            const size_t prefix = pos % granule;
            // Except at the tensor end, stop on a sector boundary so the
            // next chunk does not read the last sector a second time.
            const size_t logical = std::min(size - offset, chunk - prefix);
            const size_t padded = (prefix + logical + granule - 1) & ~(granule - 1);
            check(ring_.queue({fd, pos - prefix, padded}, staging_.get(), 0, false));
            check(ring_.submit(1));
            ssd::io::completion completion{};
            for (;;) {
                auto found = ring_.pop(completion);
                if (!found) { throw std::runtime_error("resident direct read completion: " + found.error); }
                if (found.value) { break; }
                check(ring_.wait());
            }
            // A short read of the sector-rounded request is valid at EOF
            // only if it still includes the whole verified tensor range.
            if (completion.res < 0 || size_t(completion.res) < prefix + logical || completion.user_data != 0) {
                throw std::runtime_error(std::string("resident direct read failed: ") + ggml_get_name(tensor));
            }
            stats.logical_read_bytes += logical;
            stats.direct_read_bytes += size_t(completion.res);
            ++stats.direct_reads;
            ggml_backend_tensor_set(tensor, static_cast<const uint8_t *>(staging_.get()) + prefix, offset, logical);
            offset += logical;
        }
        stats.read_backend = ring_.backend_name();
    }
private:
    static void check(const ssd::result<void> & result) {
        if (!result) { throw std::runtime_error("resident direct read ring: " + result.error); }
    }
    std::unique_ptr<void, decltype(&ssd::platform::aligned_free)> staging_;
    ssd::io::read_ring ring_; // drain before releasing the borrowed address
};
#endif

// Shared resident intake: a verified source_index, existing context's room
// callback and one existing buffer type. No new source reader, ledger or
// scheduling. The caller owns the context and keeps this set alive until
// all backend consumers have synchronized.
inline llama_ssd_admitted_tensor_set llama_ssd_materialize_resident_set(
        const ssd::store::source_index & source,
        const std::vector<ssd::store::safetensor_resident_tensor> & specs,
        ggml_backend_buffer_type_t buft, const llama_ssd_reserve_bytes & reserve,
        const std::function<void()> & note_memory_change, bool direct = false) {
    if (!buft || !reserve || specs.empty()) { throw std::invalid_argument("invalid resident tensor set"); }
    llama_ssd_admitted_tensor_set out;
    out.ctx.reset(ggml_init({ggml_tensor_overhead()*(specs.size()+1), nullptr, true}));
    if (!out.ctx) { throw std::runtime_error("resident tensor metadata allocation"); }
    for (const auto & spec : specs) {
        if (spec.shape.empty() || spec.shape.size() > GGML_MAX_DIMS || spec.name.empty() ||
                spec.name.size() >= GGML_MAX_NAME ||
                std::any_of(spec.shape.begin(), spec.shape.end(), [](uint32_t d) { return d == 0; })) { throw std::invalid_argument("resident tensor shape/name"); }
        int64_t ne[GGML_MAX_DIMS] = {1,1,1,1};
        std::reverse_copy(spec.shape.begin(), spec.shape.end(), ne);
        ggml_type type;
        if (spec.dtype == "F32") { type = GGML_TYPE_F32; }
        else if (spec.dtype == "BF16") { type = GGML_TYPE_BF16; }
        else if (spec.dtype == "F16") { type = GGML_TYPE_F16; }
        else { throw std::invalid_argument("unsupported resident tensor dtype"); }
        ggml_set_name(ggml_new_tensor(out.ctx.get(), type, int(spec.shape.size()), ne), spec.name.c_str());
    }
    const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(out.ctx.get(), buft);
    const bool host = ggml_backend_buft_is_host(buft);
    uint64_t staging_bytes = 4u << 20;
#ifdef _WIN32
    if (direct) { staging_bytes = llama_ssd_resident_direct_reader::reserved_bytes; }
#else
    (void) direct;
#endif
    if (host && bytes > std::numeric_limits<uint64_t>::max() - staging_bytes) {
        throw std::runtime_error("resident weights and staging exceed the host byte range");
    }
    // Hold one ticket through first touch. A second admission after the backend
    // allocates can count those bytes both in live memory and in the first ticket.
    auto room = reserve(staging_bytes + (host ? bytes : 0), host ? 0 : bytes);
    if (!room) { throw llama_ssd_resident_allocation_error("resident weight admission: " + room.error); }
    if (!host) {
        auto * dev = ggml_backend_buft_get_device(buft);
        size_t free = 0, total = 0;
        if (!dev) { throw std::runtime_error("resident device unavailable"); }
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0 && bytes > free) { throw llama_ssd_resident_allocation_error("resident weight working set exceeds device memory"); }
    }
    out.buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(out.ctx.get(), buft));
    if (!out.buffer) { throw llama_ssd_resident_allocation_error("resident tensor buffer allocation"); }
    ggml_backend_buffer_set_usage(out.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
#ifdef _WIN32
    if (direct) {
        llama_ssd_resident_direct_reader reader;
        for (auto * t = ggml_get_first_tensor(out.ctx.get()); t; t = ggml_get_next_tensor(out.ctx.get(), t)) {
            reader.read(source, t, out);
        }
    } else
#endif
    {
        std::vector<uint8_t> staging(staging_bytes);
        for (auto * t = ggml_get_first_tensor(out.ctx.get()); t; t = ggml_get_next_tensor(out.ctx.get(), t)) {
            const size_t n = ggml_nbytes(t);
            for (size_t off = 0; off < n; ) {
                const size_t take = std::min(staging.size(), n-off);
                if (!source.read_resident(ggml_get_name(t), n, off, staging.data(), take)) {
                    throw std::runtime_error(std::string("verified resident read failed: ") + ggml_get_name(t));
                }
                ggml_backend_tensor_set(t, staging.data(), off, take);
                off += take;
            }
        }
    }
    room.value.commit();
    if (note_memory_change) { note_memory_change(); }
    return out;
}
