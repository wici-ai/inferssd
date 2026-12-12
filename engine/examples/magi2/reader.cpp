// SPDX-License-Identifier: Apache-2.0
#include "io/read-ring.h"
#include "host/expert-cache.h"
#include "platform/memory.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <numeric>
#include <tuple>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
constexpr size_t alignment = 4096; // InferSSD's Linux O_DIRECT granularity.
constexpr size_t depth = 32;

void check(const ssd::result<void> & result) {
    if (!result) { throw std::runtime_error("InferSSD read ring: " + result.error); }
}

using matrix = std::tuple<int, uint64_t, size_t>; // fd, first local row's byte offset, bytes per row
using matrices = std::array<matrix, 3>;
using buffers = std::array<py::bytearray, 3>;
using host_cache = ssd::host::expert_cache;

struct read_staging {
    std::unique_ptr<char, decltype(&ssd::platform::aligned_free)> data{nullptr, &ssd::platform::aligned_free};
    size_t capacity = 0;

    char * reserve(size_t bytes) {
        if (bytes > capacity) {
            auto * block = static_cast<char *>(ssd::platform::aligned_alloc_bytes(alignment, bytes));
            if (!block) { throw std::bad_alloc(); }
            data.reset(block);
            capacity = bytes;
        }
        return data.get();
    }
};

py::bytearray new_buffer(Py_ssize_t bytes) {
    auto buffer = py::reinterpret_steal<py::bytearray>(PyByteArray_FromStringAndSize(nullptr, bytes));
    if (!buffer) { throw py::error_already_set(); }
    return buffer;
}

std::shared_ptr<ssd::host::process_arbiter> host_owner() {
    static auto owner = std::make_shared<ssd::host::process_arbiter>();
    return owner;
}

class reader {
    ssd::io::read_ring ring;
    const bool reuse_packed;
    const bool reuse_staging;
    const size_t read_run;
    buffers packed;
    read_staging staging_buffer;
    std::unique_ptr<ssd::host::context_client> client;
    std::unique_ptr<host_cache> host;
    size_t total_rows = 0, partition_rows = 0, local_ranks = 1;
    uint64_t host_budget = 0;
    bool direct_host_cache = false;
    ssd::host::allocation_ticket direct_ticket;
    uint64_t batch = 0, host_hits = 0, ssd_rows = 0, ssd_bytes = 0;
    uint64_t read_ops = 0, read_bytes_requested = 0;
    std::array<uint64_t, 3> max_bytes = {};

public:
    reader(bool reuse_packed, bool reuse_staging, size_t read_run)
        : reuse_packed(reuse_packed), reuse_staging(reuse_staging), read_run(read_run) {
        if (read_run < 1 || read_run > depth) { throw std::invalid_argument("read_run must be in [1, 32]"); }
        check(ring.init(depth, false));
    }

    // The caller owns the O_DIRECT file and a verified BF16 tensor extent.
    // All offsets are file offsets, including the unaligned safetensors header.
    py::bytearray rows(int fd, uint64_t base, size_t row_bytes, const std::vector<size_t> & ids) {
        if (ids.empty() || row_bytes == 0 || row_bytes > INT_MAX - 2 * alignment ||
            ids.size() > size_t(PY_SSIZE_T_MAX) / row_bytes) {
            throw std::invalid_argument("invalid expert batch size");
        }
        auto output = new_buffer(Py_ssize_t(ids.size() * row_bytes));
        read_into(fd, base, row_bytes, ids, PyByteArray_AsString(output.ptr()), {});
        return output;
    }

private:
    py::bytearray batch_buffer(size_t role, Py_ssize_t bytes) {
        if (!reuse_packed) { return new_buffer(bytes); }
        auto & buffer = packed[role];
        // A caller or torch.frombuffer may still own the previous result.
        // Keep that batch intact. All reader methods hold the GIL.
        if (buffer.ref_count() != 1) {
            buffer = new_buffer(bytes);
        } else if (PyByteArray_Size(buffer.ptr()) != bytes && PyByteArray_Resize(buffer.ptr(), bytes) < 0) {
            throw py::error_already_set();
        }
        return buffer;
    }

    // Positions scatter the completed disk reads into the caller's packed batch.
    void read_into(int fd, uint64_t base, size_t row_bytes, const std::vector<size_t> & ids,
                   char * dest, const std::vector<size_t> & positions) {
        const size_t stride = (row_bytes + 2 * alignment - 2) / alignment * alignment;
        const size_t slots = std::min(depth, ids.size());
        if (stride > SIZE_MAX / slots) { throw std::overflow_error("staging size overflow"); }
        read_staging temporary;
        char * staging = (reuse_staging ? staging_buffer : temporary).reserve(slots * stride);
        // Completions have signed 32-bit byte counts, including alignment padding.
        const size_t run_limit = std::min(read_run, (INT_MAX - 2 * alignment) / row_bytes);

        for (size_t first = 0; first < ids.size(); first += slots) {
            const size_t n = std::min(slots, ids.size() - first);
            struct span {
                size_t first_slot, output_slot, rows;
                uint64_t offset;
            };
            span spans[depth];
            size_t count = 0;
            int results[depth] = {};
            for (size_t i = 0; i < n; ++i) {
                const size_t index = first + i;
                const size_t slot = positions.empty() ? index : positions[index];
                if (base > INT64_MAX || ids[index] > (INT64_MAX - base) / row_bytes) {
                    throw std::overflow_error("expert offset overflow");
                }
                const uint64_t offset = base + ids[index] * row_bytes;
                if (count && spans[count - 1].rows < run_limit &&
                    offset == spans[count - 1].offset + spans[count - 1].rows * row_bytes &&
                    slot == spans[count - 1].output_slot + spans[count - 1].rows) {
                    ++spans[count - 1].rows;
                } else {
                    spans[count++] = {i, slot, 1, offset};
                }
            }
            ssd::result<void> queued;
            for (size_t i = 0; i < count; ++i) {
                const auto & run = spans[i];
                const size_t skip = run.offset % alignment;
                const size_t bytes = (skip + run.rows * row_bytes + alignment - 1) / alignment * alignment;
                queued = ring.queue({fd, run.offset - skip, bytes}, staging + run.first_slot * stride, i, false);
                if (!queued) { break; }
                ++read_ops;
                read_bytes_requested += bytes;
            }
            // drain also submits any queued reads, including after a partial queue failure.
            const auto receive = [](void * counts, const ssd::io::completion & c) {
                static_cast<int *>(counts)[c.user_data] = c.res;
            };
            const auto drained = ring.drain(results, receive);
            if (!drained && ring.pending()) {
                // The OS still owns staging. Match the sink's fatal handling if
                // recovery cannot establish that it is safe to release.
                if (auto recovery = ring.drain(results, receive); !recovery) {
                    std::fprintf(stderr, "cannot drain expert reads: %s\n", recovery.error.c_str());
                    std::abort();
                }
            }
            check(drained);
            check(queued);
            for (size_t i = 0; i < count; ++i) {
                // The final aligned read may end at EOF, after the full payload.
                const auto & run = spans[i];
                const size_t skip = run.offset % alignment;
                const size_t payload = run.rows * row_bytes;
                if (results[i] < 0) { throw std::runtime_error(std::strerror(-results[i])); }
                if (size_t(results[i]) < skip + payload) { throw std::runtime_error("short expert read"); }
                std::memcpy(dest + run.output_slot * row_bytes, staging + run.first_slot * stride + skip, payload);
            }
        }
        ssd_rows += ids.size();
        ssd_bytes += ids.size() * row_bytes;
    }

    void start_host_cache() {
        auto client_result = host_owner()->make_client();
        if (!client_result) { throw std::runtime_error(client_result.error); }
        client = std::move(client_result.value);
        ssd::host::expert_cache_options options;
        options.host = client.get();
        options.cache_policy = "lru";
        // PyTorch staging allocations are outside the native host ledger.
        options.budget.reserve_bytes = options.budget.margin_bytes = 2ull << 30;
        auto cache = std::make_unique<host_cache>(options);
        uint64_t budget = host_budget;
        if (budget == host_cache::auto_budget && local_ranks > 1) {
            auto room = client->measure(0);
            if (!room) { throw std::runtime_error(room.error); }
            budget = room.value.cgroup == ssd::host::room_ok ? room.value.surplus() / local_ranks : 0;
        }
        // Give DRAM priority from the end of the model; the GPU pins from its beginning.
        std::vector<int32_t> priority((total_rows + partition_rows - 1) / partition_rows);
        std::iota(priority.rbegin(), priority.rend(), 0);
        cache->configure(budget, priority.data(), int(priority.size()), int(partition_rows), max_bytes.data(), int(partition_rows));
        host = std::move(cache);
    }

public:
    void configure(size_t count, const std::array<uint64_t, 3> & sizes, uint64_t budget, size_t ranks) {
        if (total_rows || !ranks || !count || count > 256 * 896 ||
            std::any_of(sizes.begin(), sizes.end(), [](uint64_t n) { return !n || n > INT_MAX - 2 * alignment; })) {
            throw std::invalid_argument("invalid MAGI-2 host cache geometry");
        }
        total_rows = count;
        max_bytes = sizes;
        host_budget = budget;
        local_ranks = ranks;
        // Rank-local (layer, head, expert) IDs fit the native cache's 256 partitions of up to 896 slots.
        partition_rows = std::min(count, std::max<size_t>(512, (count + 255) / 256));
    }

    void clear() {
        direct_ticket.cancel();
        direct_host_cache = false;
        host.reset();
        client.reset();
        packed = {};
        staging_buffer = {};
        read_ops = read_bytes_requested = 0;
        batch = host_hits = ssd_rows = ssd_bytes = 0;
    }

    // Size caller-owned pinned storage with the same policy as the row cache.
    // Only one cache may consume this budget within a request.
    uint64_t use_direct_host_cache() {
        if (direct_host_cache || host || batch) {
            throw std::logic_error("select direct cache before the first expert read");
        }
        uint64_t capacity = 0;
        if (host_budget) {
            start_host_cache();
            host.reset();
            auto room = client->measure(0);
            if (!room) { throw std::runtime_error(room.error); }
            if (room.value.cgroup == ssd::host::room_ok) {
                const uint64_t available = room.value.surplus();
                capacity = host_budget == host_cache::auto_budget ? available / local_ranks :
                           std::min(host_budget, available);
            }
        }
        direct_host_cache = true;
        return capacity;
    }

    bool reserve_pinned(uint64_t bytes) {
        if (!direct_host_cache || !client || direct_ticket || !bytes) {
            throw std::logic_error("invalid pinned cache reservation");
        }
        auto grant = client->take(bytes, 0, ssd::host::requester::ram_cache, true,
                                  ssd::host::allocation_class::tracked);
        if (!grant) { return false; }
        direct_ticket = std::move(grant.value);
        return true;
    }

    void finish_pinned(bool allocated) {
        if (allocated) { direct_ticket.commit(); } else { direct_ticket.cancel(); }
    }

    py::dict stats() const {
        py::dict result;
        result["host_hits"] = host_hits;
        result["ssd_matrix_rows"] = ssd_rows;
        result["ssd_payload_bytes"] = ssd_bytes;
        result["ssd_read_requests"] = read_ops;
        result["ssd_requested_bytes"] = read_bytes_requested;
        result["retained_staging_bytes"] = staging_buffer.capacity;
        result["host_resident_bytes"] = host ? host->stats.committed_bytes : 0;
        result["host_capacity_bytes"] = host ? host->stats.capacity_bytes : 0;
        return result;
    }

    buffers experts(size_t first, const matrices & sources, const std::vector<size_t> & ids) {
        buffers output;
        fill_experts(first, sources, ids, [&](int k, Py_ssize_t bytes) {
            output[k] = batch_buffer(k, bytes);
            return PyByteArray_AsString(output[k].ptr());
        });
        return output;
    }

    void experts_into(size_t first, const matrices & sources, const std::vector<size_t> & ids,
                      const std::array<py::buffer, 3> & output) {
        std::array<py::buffer_info, 3> views;
        fill_experts(first, sources, ids, [&](int k, Py_ssize_t bytes) {
            views[k] = output[k].request(true);
            const auto & v = views[k];
            if (v.ndim != 1 || v.itemsize != 1 || v.strides[0] != 1 || v.size != bytes) {
                throw std::invalid_argument("expected a contiguous writable byte buffer of the expert batch size");
            }
            return static_cast<char *>(v.ptr);
        });
    }

private:
    template<typename Destination>
    void fill_experts(size_t first, const matrices & sources, const std::vector<size_t> & ids,
                      Destination destination) {
        if (ids.empty() || first >= total_rows || !std::is_sorted(ids.begin(), ids.end()) ||
            std::adjacent_find(ids.begin(), ids.end()) != ids.end() || ids.back() >= total_rows - first) {
            throw std::invalid_argument("invalid MAGI-2 host cache expert ids");
        }
        if (host_budget && !host && !direct_host_cache) { start_host_cache(); }
        std::array<ssd::platform::file_identity, 3> files;
        for (int k = 0; k < 3; ++k) {
            const auto [fd, offset, bytes] = sources[k];
            if (!bytes || bytes > max_bytes[k] || bytes > size_t(PY_SSIZE_T_MAX) / ids.size() ||
                offset > INT64_MAX || ids.back() > (INT64_MAX - offset) / bytes) {
                throw std::invalid_argument("invalid MAGI-2 host cache matrix extent");
            }
            if (host && !ssd::platform::identity(fd, files[k])) { throw std::runtime_error("cannot identify expert shard"); }
        }
        std::array<char *, 3> output;
        for (int k = 0; k < 3; ++k) {
            output[k] = destination(k, Py_ssize_t(ids.size() * std::get<2>(sources[k])));
        }
        for (int k = 0; k < 3; ++k) {
            const auto [fd, offset, bytes] = sources[k];
            if (!host) { read_into(fd, offset, bytes, ids, output[k], {}); }
        }
        if (!host) { return; }
        for (size_t start = 0; start < ids.size();) {
            const size_t partition = (first + ids[start]) / partition_rows;
            size_t end = start + 1;
            while (end < ids.size() && (first + ids[end]) / partition_rows == partition) { ++end; }
            std::vector<ssd::host::expert_request> requests(end - start);
            for (size_t i = start; i < end; ++i) {
                auto & request = requests[i - start];
                request.id = int32_t((first + ids[i]) % partition_rows);
                for (int k = 0; k < 3; ++k) {
                    const auto [fd, offset, bytes] = sources[k];
                    request.role[k] = {fd, offset + ids[i] * bytes, bytes, 0, bytes, files[k]};
                }
            }
            ssd_cpu_sink_stats current = {};
            try {
                host->begin(0, ++batch, true);
                host->prepare(requests, int32_t(partition), current);
                std::vector<size_t> missing, positions;
                for (size_t i = start; i < end; ++i) {
                    if (requests[i - start].cache_hit < 0) {
                        missing.push_back(ids[i]);
                        positions.push_back(i);
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    const auto [fd, offset, bytes] = sources[k];
                    char * output_data = output[k];
                    if (!missing.empty()) { read_into(fd, offset, bytes, missing, output_data, positions); }
                    char * dest = output_data + start * bytes;
                    for (const auto & request : requests) {
                        if (request.cache_hit >= 0) {
                            std::memcpy(dest, host->data(request.cache_hit, k), bytes);
                        } else if (request.cache_admit >= 0) {
                            std::memcpy(host->data(request.cache_admit, k), dest, bytes);
                        }
                        dest += bytes;
                    }
                }
                // A slot is published only after all three BF16 matrices are complete.
                for (const auto & request : requests) { host->admit(request, current); }
                host_hits += current.cache_hits;
            } catch (...) {
                host->release();
                throw;
            }
            start = end;
        }
    }
};
} // namespace

PYBIND11_MODULE(_magi2_ssd, mod) {
    py::class_<reader>(mod, "Reader")
        .def(py::init<bool, bool, size_t>(), py::arg("reuse_packed") = false,
             py::arg("reuse_staging") = false, py::arg("read_run") = 1)
        .def("rows", &reader::rows)
        .def("configure", &reader::configure).def("experts", &reader::experts)
        .def("experts_into", &reader::experts_into)
        .def("use_direct_host_cache", &reader::use_direct_host_cache)
        .def("reserve_pinned", &reader::reserve_pinned)
        .def("finish_pinned", &reader::finish_pinned)
        .def("clear", &reader::clear).def_property_readonly("stats", &reader::stats);
}
