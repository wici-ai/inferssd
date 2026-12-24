#include "transport-core.h"

#include "host/arbiter.h"
#include "io/read-ring.h"
#include "platform/file.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ssd { namespace gpu {
namespace {

constexpr size_t drive_chunk = size_t(16) << 20;
constexpr size_t drive_slots = 8;

[[noreturn]] void fatal(const char * prefix, const char * reason) noexcept {
    std::fprintf(stderr, "%s cannot drain owned work: %s\n", prefix ? prefix : "[ssd.transport]", reason);
    std::abort();
}

// A position counts uses across passes. A copy waits for the last released position
// whose bytes it overwrites in the device ring. Compute waits for the copy, then
// records the release after queuing the last split that reads those bytes.
struct stream_item_state {
    std::string name;
    const void * host = nullptr;
    size_t bytes = 0;
    size_t device_bytes = 0;
    void * device = nullptr;
    uint64_t start = 0;
    void * device_buffer = nullptr;
    uint64_t device_offset = 0;
    uint64_t ready_token = 0;
    uint64_t release_token = 0;
    uint64_t release_seq = 0;
    int64_t used = -1;
    bool pinned = true;
    int file = -1;
    uint64_t file_offset = 0;
    int64_t copied = -1;

    bool worker_managed() const noexcept { return file >= 0 || !pinned; }

    stream_item to_item() const noexcept {
        return { name.c_str(), host, bytes, device, start, device_buffer, device_offset, device_bytes };
    }
};

struct stream_state {
    std::vector<stream_item_state> items;
    uint64_t ring_bytes = 0, pass_bytes = 0;
    uint64_t plan_barrier_token = 0;
    uint64_t release_seq = 0;
    int64_t used = 0;
    int64_t issued = 0;
    int64_t released = -1;
    std::vector<int64_t> released_at;
    bool worker_needed = false;
};

struct drive_file {
    const char * base = nullptr;
    uint64_t bytes = 0;
    int fd = -1;
    uint64_t size = 0;
    size_t align = 0;
};

struct transfer_stage {
    struct slot {
        char * host = nullptr;
        uint64_t copy_token = 0;
        bool reading = false;
    };
    std::vector<slot> slots;
    size_t slot_bytes = 0;
    size_t align = 0;
    size_t chunk_bytes = 0;
    std::unique_ptr<ssd::io::read_ring> ring;
    bool allocated = false;
    bool failed = false;
    bool ring_failed = false;
};

struct transport_owner {
    const stream_transport_ops * ops = nullptr;
    void * backend = nullptr;
    ssd::host::context_client * host = nullptr;
    std::mutex mutex;
    std::condition_variable changed;
    std::atomic<bool> closed{ false };
    stream_state stream;
    std::vector<drive_file> files;
    transfer_stage stage;
    std::thread worker;
    bool stop = false;
    bool busy = false;
    bool failed = false;
    int64_t worker_next = 0;

    transport_owner(const runtime_services & services, const stream_transport_ops * table, void * backend_ctx)
        : ops(table), backend(backend_ctx), host(services.host) {}
};

uint64_t align_up(uint64_t value, uint64_t a) { return (value + a - 1) / a * a; }

bool bind_thread(transport_owner & owner) noexcept {
    return !owner.ops->bind_thread || owner.ops->bind_thread(owner.backend);
}

uint64_t virtual_start(const stream_state & s, int64_t position) {
    const size_t n = s.items.size();
    return uint64_t(position / int64_t(n)) * s.pass_bytes + s.items[size_t(position % int64_t(n))].start;
}

int64_t overwritten(const stream_state & s, int64_t position) {
    const auto & item = s.items[size_t(position % int64_t(s.items.size()))];
    const uint64_t end = virtual_start(s, position) + item.device_bytes;
    if (end <= s.ring_bytes) {
        return -1;
    }
    const uint64_t limit = end - s.ring_bytes;
    for (int64_t r = position - 1; r >= 0; --r) {
        if (virtual_start(s, r) < limit) {
            return r;
        }
    }
    return -1;
}

void resolve_wait_release(const stream_state & s, int64_t position, int64_t & out_item, uint64_t & out_token) {
    out_item = -1;
    out_token = s.plan_barrier_token;
    const int64_t before = overwritten(s, position);
    if (before < 0 || s.ring_bytes == 0) {
        return;
    }
    const size_t n = s.items.size();
    const auto & cur = s.items[size_t(position % int64_t(n))];
    const uint64_t p_off = cur.start % s.ring_bytes;
    const uint64_t p_end = p_off + cur.device_bytes;
    // Wait for the latest compute-stream release across every earlier position whose physical ring
    // device range [start % ring, start % ring + device_bytes) overlaps [p_off, p_end) (including
    // backend-cleared padding beyond payload bytes). Any position older than position - n was already
    // superseded in the same physical slice by position r + n within [position - n, position - 1].
    const int64_t first_r = std::max<int64_t>(0, position - int64_t(n));
    uint64_t latest_seq = 0;
    for (int64_t r = before; r >= first_r; --r) {
        const size_t idx = size_t(r % int64_t(n));
        const auto & prev = s.items[idx];
        const uint64_t r_off = prev.start % s.ring_bytes;
        const uint64_t r_end = r_off + prev.device_bytes;
        if (r_off >= p_end || p_off >= r_end) {
            continue;
        }
        if (s.released_at[idx] == r) {
            if (prev.release_seq > latest_seq) {
                latest_seq = prev.release_seq;
                out_item = int64_t(idx);
            }
            out_token = std::max(out_token, prev.release_token);
        }
    }
}

bool stage_allocate(transport_owner & owner, size_t req_align, bool need_read_ring) {
    transfer_stage & st = owner.stage;
    const size_t eff_align = owner.ops->stage_unpinned_host ? std::max<size_t>(req_align, 4096) : req_align;
    if (st.allocated) {
        if (eff_align == 0 || st.align % eff_align != 0) {
            return false;
        }
        if (need_read_ring && !st.ring) {
            if (st.ring_failed) {
                return false;
            }
            st.ring.reset(new ssd::io::read_ring);
            if (!st.ring->init(unsigned(st.slots.size()), false)) {
                st.ring.reset();
                st.ring_failed = true;
                return false;
            }
        }
        return true;
    }
    if (st.failed || (need_read_ring && st.ring_failed) || !owner.host || !owner.backend || eff_align == 0) {
        return false;
    }

    const size_t n_slots = drive_slots;
    const size_t chunk = drive_chunk;
    const size_t slot_bytes = size_t(align_up(chunk + 2 * eff_align, eff_align));
    std::vector<void *> ptrs(n_slots, nullptr);
    if (!owner.ops->stage_alloc(owner.backend, owner.host, n_slots, slot_bytes, eff_align, ptrs.data())) {
        if (need_read_ring) {
            st.ring_failed = true;
        } else {
            st.failed = true;
        }
        return false;
    }
    if (need_read_ring) {
        st.ring.reset(new ssd::io::read_ring);
        if (!st.ring->init(unsigned(n_slots), false)) {
            st.ring.reset();
            (void) owner.ops->stage_free(owner.backend);
            (void) owner.host->note_known_memory_change();
            st.ring_failed = true;
            return false;
        }
    }
    st.slots.resize(n_slots);
    for (size_t i = 0; i < n_slots; ++i) {
        st.slots[i].host = static_cast<char *>(ptrs[i]);
        st.slots[i].copy_token = 0;
        st.slots[i].reading = false;
    }
    st.slot_bytes = slot_bytes;
    st.align = eff_align;
    st.chunk_bytes = chunk;
    st.allocated = true;
    return true;
}

void stage_release(transport_owner & owner) noexcept {
    transfer_stage & st = owner.stage;
    const bool was_allocated = st.allocated;
    if (st.ring && !st.ring->drain(nullptr, [](void *, const ssd::io::completion &) {})) {
        fatal(owner.ops->log_prefix, "drive reads");
    }
    st.ring.reset();
    if (owner.backend) {
        for (size_t i = 0; i < st.slots.size(); ++i) {
            if (st.slots[i].copy_token != 0 &&
                    !owner.ops->wait_stage_slot(owner.backend, i, st.slots[i].copy_token)) {
                fatal(owner.ops->log_prefix, "stage copy");
            }
            st.slots[i].copy_token = 0;
        }
        if (!owner.ops->stage_free(owner.backend)) {
            fatal(owner.ops->log_prefix, "stage release");
        }
    }
    st.slots.clear();
    st.slot_bytes = 0;
    st.align = 0;
    st.chunk_bytes = 0;
    st.allocated = false;
    if (was_allocated && owner.host) {
        (void) owner.host->note_known_memory_change();
    }
}

struct worker_job {
    int64_t position = 0;
    size_t index = 0;
    stream_item item{};
    bool from_drive = false;
    drive_file file;
    const char * host_src = nullptr;
    size_t total_bytes = 0;
    uint64_t offset = 0, first = 0, end = 0;
    int64_t wait_release_item = -1;
    uint64_t wait_release_token = 0;
    uint64_t ready_token = 0;
    bool release_waited = false;
    size_t n_chunks = 0, issued = 0, done = 0;
};

bool worker_due(transport_owner & owner) {
    stream_state & s = owner.stream;
    const int64_t n = int64_t(s.items.size());
    if (!s.worker_needed || owner.failed || n == 0) {
        return false;
    }
    if (owner.worker_next < s.used) {
        owner.worker_next = s.used;
    }
    while (owner.worker_next < s.used + n) {
        if (!s.items[size_t(owner.worker_next % n)].worker_managed()) {
            ++owner.worker_next;
            continue;
        }
        return overwritten(s, owner.worker_next) <= s.released;
    }
    return false;
}

void copy_worker(transport_owner & owner) {
    if (!bind_thread(owner)) {
        std::lock_guard<std::mutex> lock(owner.mutex);
        owner.failed = true;
        owner.changed.notify_all();
        return;
    }
    transfer_stage & st = owner.stage;
    std::vector<worker_job> jobs;
    std::vector<std::pair<int64_t, size_t>> slot_chunk;
    std::unique_lock<std::mutex> lock(owner.mutex);

    for (;;) {
        if (jobs.empty()) {
            owner.changed.wait(lock, [&] { return owner.stop || worker_due(owner); });
        }
        if (owner.stop) {
            return;
        }
        stream_state & s = owner.stream;
        while (!owner.failed && jobs.size() < st.slots.size() && worker_due(owner)) {
            const int64_t n = int64_t(s.items.size());
            worker_job job;
            job.position = owner.worker_next++;
            job.index = size_t(job.position % n);
            const auto & item = s.items[job.index];
            job.item = item.to_item();
            resolve_wait_release(s, job.position, job.wait_release_item, job.wait_release_token);
            job.total_bytes = item.bytes;
            if (item.file >= 0) {
                job.from_drive = true;
                job.file = owner.files[size_t(item.file)];
                job.offset = item.file_offset;
                job.first = job.offset / job.file.align * job.file.align;
                job.end = job.offset + item.bytes;
                const size_t payload = st.slot_bytes - job.file.align;
                job.n_chunks = size_t((job.end - job.first + payload - 1) / payload);
            } else {
                job.from_drive = false;
                job.host_src = static_cast<const char *>(item.host);
                const size_t payload = st.chunk_bytes;
                job.n_chunks = item.bytes ? size_t((item.bytes + payload - 1) / payload) : 1;
            }
            jobs.push_back(job);
        }
        owner.busy = !jobs.empty();
        if (jobs.empty()) {
            continue;
        }
        lock.unlock();

        if (slot_chunk.size() != st.slots.size()) {
            slot_chunk.assign(st.slots.size(), { -1, 0 });
        }
        bool ok = true;
        unsigned queued_reads = 0;

        for (auto & job : jobs) {
            if (!ok) {
                break;
            }
            if (job.from_drive) {
                const size_t payload = st.slot_bytes - job.file.align;
                for (size_t i = 0; ok && i < st.slots.size() && job.issued < job.n_chunks; ++i) {
                    auto & slot = st.slots[i];
                    if (slot.reading) {
                        continue;
                    }
                    if (slot.copy_token != 0) {
                        if (!owner.ops->wait_stage_slot(owner.backend, i, slot.copy_token)) {
                            ok = false;
                            break;
                        }
                        slot.copy_token = 0;
                    }
                    const uint64_t at = job.first + uint64_t(job.issued) * payload;
                    const uint64_t length = align_up(std::min<uint64_t>(at + payload, job.end) - at, job.file.align);
                    if (!st.ring || !st.ring->queue({ job.file.fd, at, size_t(length) }, slot.host, i, false)) {
                        ok = false;
                        break;
                    }
                    slot.reading = true;
                    slot_chunk[i] = { job.position, job.issued++ };
                    ++queued_reads;
                }
            } else {
                const size_t payload = st.chunk_bytes;
                for (size_t i = 0; ok && i < st.slots.size() && job.issued < job.n_chunks; ++i) {
                    auto & slot = st.slots[i];
                    if (slot.reading) {
                        continue;
                    }
                    if (slot.copy_token != 0) {
                        if (!owner.ops->wait_stage_slot(owner.backend, i, slot.copy_token)) {
                            ok = false;
                            break;
                        }
                        slot.copy_token = 0;
                    }
                    const size_t off = job.issued * payload;
                    const size_t len = std::min(payload, job.total_bytes - off);
                    if (len > 0) {
                        std::memcpy(slot.host, job.host_src + off, len);
                    }
                    const bool first_chunk = !job.release_waited;
                    uint64_t slot_token = 0;
                    if (!owner.ops->copy_stage_chunk(owner.backend, job.index, job.item,
                            i, 0, off, len, first_chunk,
                            job.wait_release_item, job.wait_release_token,
                            &job.ready_token, &slot_token)) {
                        ok = false;
                        break;
                    }
                    job.release_waited = true;
                    slot.copy_token = slot_token;
                    ++job.issued;
                    ++job.done;
                }
            }
        }

        if (ok && queued_reads && !st.ring->submit(queued_reads)) {
            ok = false;
        }

        bool reading = false;
        for (const auto & slot : st.slots) {
            reading = reading || slot.reading;
        }
        if (ok && reading) {
            ssd::io::completion c{};
            for (;;) {
                const auto popped = st.ring->pop(c);
                if (!popped) {
                    ok = false;
                    break;
                }
                if (popped.value) {
                    break;
                }
                if (!st.ring->wait()) {
                    ok = false;
                    break;
                }
            }
            const size_t i = size_t(c.user_data);
            worker_job * job = nullptr;
            if (ok && i < st.slots.size()) {
                for (auto & j : jobs) {
                    if (j.position == slot_chunk[i].first) {
                        job = &j;
                        break;
                    }
                }
            }
            if (ok && job) {
                auto & slot = st.slots[i];
                slot.reading = false;
                const size_t payload = st.slot_bytes - job->file.align;
                const uint64_t at = job->first + uint64_t(slot_chunk[i].second) * payload;
                const uint64_t from = std::max(at, job->offset);
                const uint64_t to = std::min(at + payload, job->end);
                const bool first_chunk = !job->release_waited;
                uint64_t slot_token = 0;
                if (c.res < 0 || at + uint64_t(c.res) < to ||
                        !owner.ops->copy_stage_chunk(owner.backend, job->index, job->item,
                            i, size_t(from - at), size_t(from - job->offset), size_t(to - from),
                            first_chunk, job->wait_release_item, job->wait_release_token,
                            &job->ready_token, &slot_token)) {
                    ok = false;
                } else {
                    job->release_waited = true;
                    slot.copy_token = slot_token;
                    ++job->done;
                }
            } else if (ok) {
                ok = false;
            }
        }

        std::vector<std::pair<int64_t, uint64_t>> finished;
        for (auto & job : jobs) {
            if (ok && job.done == job.n_chunks) {
                if (owner.ops->finish_staged_item &&
                        !owner.ops->finish_staged_item(owner.backend, job.index, &job.ready_token)) {
                    ok = false;
                    break;
                }
                finished.emplace_back(job.position, job.ready_token);
            }
        }
        if (!ok) {
            if (st.ring && !st.ring->drain(nullptr, [](void *, const ssd::io::completion &) {})) {
                fatal(owner.ops->log_prefix, "drive reads");
            }
            for (auto & slot : st.slots) {
                slot.reading = false;
            }
        }

        lock.lock();
        stream_state & now = owner.stream;
        for (const auto & done_pos : finished) {
            for (size_t k = 0; k < jobs.size(); ++k) {
                if (jobs[k].position != done_pos.first) {
                    continue;
                }
                now.items[jobs[k].index].ready_token = done_pos.second;
                now.items[jobs[k].index].copied = done_pos.first;
                jobs.erase(jobs.begin() + ptrdiff_t(k));
                break;
            }
        }
        if (!ok) {
            std::fprintf(stderr, "%s a drive read of %zu positions from %lld failed\n",
                         owner.ops->log_prefix, jobs.size(),
                         jobs.empty() ? -1LL : static_cast<long long>(jobs.front().position));
            jobs.clear();
            owner.failed = true;
        }
        owner.busy = !jobs.empty();
        owner.changed.notify_all();
    }
}

void worker_hold(std::unique_lock<std::mutex> & lock, transport_owner & owner) {
    owner.changed.wait(lock, [&] { return !owner.busy; });
}

bool stream_drop(transport_owner & owner) noexcept {
    stream_state & s = owner.stream;
    const bool ok = !owner.backend || owner.ops->plan_drop(owner.backend);
    s.items.clear();
    s.released_at.clear();
    s.used = s.issued = 0;
    s.released = -1;
    s.ring_bytes = s.pass_bytes = 0;
    s.plan_barrier_token = 0;
    s.release_seq = 0;
    s.worker_needed = false;
    return ok;
}

bool stream_issue(transport_owner & owner) {
    stream_state & s = owner.stream;
    const int64_t position = s.issued;
    const size_t n = s.items.size();
    const size_t idx = size_t(position % int64_t(n));
    auto & item = s.items[idx];
    if (item.worker_managed()) {
        ++s.issued;
        return true;
    }
    const int64_t before = overwritten(s, position);
    if (before > s.released) {
        return false;
    }
    int64_t wait_item = -1;
    uint64_t wait_token = 0;
    resolve_wait_release(s, position, wait_item, wait_token);
    uint64_t ready_token = 0;
    if (!owner.ops->copy_host_async(owner.backend, idx, item.to_item(), wait_item, wait_token, &ready_token)) {
        return false;
    }
    item.ready_token = ready_token;
    ++s.issued;
    return true;
}

void stream_ahead(transport_owner & owner) {
    stream_state & s = owner.stream;
    const int64_t n = int64_t(s.items.size());
    while (s.issued < s.used + n) {
        const bool worker_item = s.items[size_t(s.issued % n)].worker_managed();
        if (!worker_item && overwritten(s, s.issued) > s.released) {
            break;
        }
        if (!stream_issue(owner)) {
            return;
        }
    }
}

bool stream_plan_impl(transport_owner & owner, const stream_item * items, size_t n,
        uint64_t ring_bytes, uint64_t pass_bytes, void * compute_stream) {
    std::unique_lock<std::mutex> lock(owner.mutex);
    if (owner.closed || !owner.backend || !bind_thread(owner)) {
        return false;
    }
    stream_state & s = owner.stream;
    bool same = n == s.items.size() && ring_bytes == s.ring_bytes && pass_bytes == s.pass_bytes;
    for (size_t i = 0; same && i < n; ++i) {
        const auto & a = s.items[i];
        const size_t dev_bytes = items[i].device_bytes ? items[i].device_bytes : items[i].bytes;
        same = a.name == items[i].name && a.host == items[i].host && a.bytes == items[i].bytes &&
               a.device_bytes == dev_bytes && a.device == items[i].device && a.start == items[i].start &&
               a.device_buffer == items[i].device_buffer && a.device_offset == items[i].device_offset;
    }
    if (same) {
        return true;
    }
    worker_hold(lock, owner);
    if (!stream_drop(owner)) {
        fatal(owner.ops->log_prefix, "stream copies");
    }
    owner.failed = false;
    owner.worker_next = 0;
    if (n == 0) {
        return true;
    }

    uint64_t barrier_token = 0;
    if (!owner.ops->plan_begin(owner.backend, items, n, compute_stream, &barrier_token)) {
        if (!stream_drop(owner)) {
            fatal(owner.ops->log_prefix, "stream copies");
        }
        return false;
    }
    s.plan_barrier_token = barrier_token;
    s.items.resize(n);
    s.released_at.assign(n, -1);

    for (size_t i = 0; i < n; ++i) {
        auto & item = s.items[i];
        item.name = items[i].name;
        item.host = items[i].host;
        item.bytes = items[i].bytes;
        item.device_bytes = items[i].device_bytes ? items[i].device_bytes : items[i].bytes;
        item.device = items[i].device;
        item.start = items[i].start;
        item.device_buffer = items[i].device_buffer;
        item.device_offset = items[i].device_offset;

        const char * at = static_cast<const char *>(item.host);
        for (size_t f = 0; f < owner.files.size(); ++f) {
            const auto & file = owner.files[f];
            if (at >= file.base && at + item.bytes <= file.base + file.bytes &&
                    uint64_t(at - file.base) + item.bytes <= file.size &&
                    stage_allocate(owner, file.align, /*need_read_ring=*/true)) {
                item.file = int(f);
                item.file_offset = uint64_t(at - file.base);
                s.worker_needed = true;
                break;
            }
        }
        if (item.file < 0 && owner.ops->stage_unpinned_host) {
            item.pinned = owner.ops->is_pinned_host &&
                owner.ops->is_pinned_host(owner.backend, item.host, item.bytes);
            if (!item.pinned) {
                if (!stage_allocate(owner, 4096, /*need_read_ring=*/false)) {
                    if (!stream_drop(owner)) {
                        fatal(owner.ops->log_prefix, "stream copies");
                    }
                    return false;
                }
                s.worker_needed = true;
            }
        }
    }
    s.ring_bytes = ring_bytes;
    s.pass_bytes = pass_bytes;

    size_t mapped = 0, drive = 0;
    for (const auto & item : s.items) {
        const char * at = static_cast<const char *>(item.host);
        for (const auto & file : owner.files) {
            if (at >= file.base && at + item.bytes <= file.base + file.bytes) {
                ++mapped;
                break;
            }
        }
        drive += item.file >= 0 ? 1 : 0;
    }
    if (mapped != drive) {
        std::fprintf(stderr,
            "%s %zu of %zu streamed weights in a mapped file read through the mapping: "
            "no pinned slots for drive reads\n",
            owner.ops->log_prefix, mapped - drive, mapped);
    }
    owner.changed.notify_all();
    return true;
}

bool stream_use_impl(transport_owner & owner, size_t index, void * stream_ptr, bool * ahead) {
    std::unique_lock<std::mutex> lock(owner.mutex);
    if (owner.closed || !owner.backend || !bind_thread(owner)) {
        return false;
    }
    stream_state & s = owner.stream;
    const int64_t n = int64_t(s.items.size());
    if (index >= s.items.size()) {
        return false;
    }
    if (s.used % n != int64_t(index)) {
        worker_hold(lock, owner);
        uint64_t barrier_token = 0;
        if (!owner.ops->plan_resync(owner.backend, index, stream_ptr, &barrier_token)) {
            return false;
        }
        const int64_t position = (s.used / n + 1) * n + int64_t(index);
        s.plan_barrier_token = barrier_token;
        s.used = s.issued = position;
        s.released = position - 1;
        for (auto & it : s.items) {
            it.used = -1;
            it.copied = -1;
            it.ready_token = 0;
            it.release_token = 0;
            it.release_seq = 0;
        }
        for (auto & at : s.released_at) {
            at = -1;
        }
        owner.worker_next = position;
    }
    const int64_t position = s.used;
    auto & item = s.items[index];
    if (item.worker_managed()) {
        if (ahead) {
            *ahead = item.copied == position;
        }
        owner.changed.notify_all();
        owner.changed.wait(lock, [&] { return item.copied == position || owner.failed || owner.closed; });
        if (item.copied != position) {
            return false;
        }
    } else {
        if (ahead) {
            *ahead = s.issued > position;
        }
        while (s.issued <= position) {
            if (!stream_issue(owner)) {
                return false;
            }
        }
    }
    if (!owner.ops->wait_ready(owner.backend, index, item.ready_token, stream_ptr)) {
        return false;
    }
    item.used = position;
    s.used = position + 1;
    stream_ahead(owner);
    owner.changed.notify_all();
    return true;
}

bool stream_release_impl(transport_owner & owner, size_t index, void * stream_ptr) {
    std::lock_guard<std::mutex> lock(owner.mutex);
    if (owner.closed || !owner.backend || !bind_thread(owner)) {
        return false;
    }
    stream_state & s = owner.stream;
    if (index >= s.items.size()) {
        return false;
    }
    auto & item = s.items[index];
    if (item.used < 0) {
        return true;
    }
    uint64_t rel_token = 0;
    if (!owner.ops->record_release(owner.backend, index, stream_ptr, &rel_token)) {
        return false;
    }
    item.release_token = rel_token;
    item.release_seq = ++s.release_seq;
    s.released_at[index] = item.used;
    const int64_t n = int64_t(s.items.size());
    while (s.released + 1 < s.used && s.released_at[size_t((s.released + 1) % n)] == s.released + 1) {
        ++s.released;
    }
    stream_ahead(owner);
    owner.changed.notify_all();
    return true;
}

bool stream_files_impl(transport_owner & owner, const stream_file * files, size_t n) {
    std::unique_lock<std::mutex> lock(owner.mutex);
    for (size_t i = 0; i < n; ++i) {
        drive_file file;
        file.base = static_cast<const char *>(files[i].base);
        file.bytes = files[i].bytes;
        file.fd = files[i].fd;
        if (file.fd < 0 || !ssd::platform::is_direct(file.fd) || !ssd::platform::file_size(file.fd, file.size) ||
                (file.align = ssd::platform::direct_alignment(file.fd)) == 0 || drive_chunk % file.align != 0) {
            std::fprintf(stderr, "%s file %zu: not read from the drive (fd %d, direct %d, granule %zu)\n",
                         owner.ops->log_prefix, i, file.fd,
                         file.fd >= 0 && ssd::platform::is_direct(file.fd), file.align);
            if (file.fd >= 0) {
                ssd::platform::close_fd(file.fd);
            }
            continue;
        }
        owner.files.push_back(file);
    }
    return true;
}

} // namespace

void * stream_transport_create(const runtime_services * services,
                               const stream_transport_ops * ops,
                               void * backend_ctx,
                               char * error,
                               size_t error_size) noexcept {
    // Keep ownership through both owner construction and worker startup.
    const auto destroy = [ops](void * ctx) noexcept {
        if (ops && ops->destroy_backend) {
            ops->destroy_backend(ctx);
        }
    };
    std::unique_ptr<void, decltype(destroy)> backend(backend_ctx, destroy);
    if (!services || !ops || !backend_ctx) {
        if (error && error_size) {
            std::snprintf(error, error_size, "invalid context transport services");
        }
        return nullptr;
    }
    try {
        auto owner = std::make_unique<transport_owner>(*services, ops, backend.get());
        owner->worker = std::thread(copy_worker, std::ref(*owner));
        backend.release();
        return owner.release();
    } catch (const std::exception & failure) {
        if (error && error_size) {
            std::snprintf(error, error_size, "%s", failure.what());
        }
        return nullptr;
    } catch (...) {
        if (error && error_size) {
            std::snprintf(error, error_size, "transport construction failed");
        }
        return nullptr;
    }
}

ssd::host::allocation_ticket stream_transport_admit_stage(
        ssd::host::context_client * host, size_t bytes) noexcept {
    if (!host) {
        return {};
    }
    auto admitted = host->try_take_free(
        bytes, 0, ssd::host::requester::outside, false, ssd::host::allocation_class::external);
    if (!admitted) {
        return {};
    }
    return std::move(admitted.value);
}

void stream_transport_quiesce(void * handle) noexcept {
    if (!handle) {
        return;
    }
    auto & owner = *static_cast<transport_owner *>(handle);
    {
        std::lock_guard<std::mutex> lock(owner.mutex);
        if (owner.closed) {
            return;
        }
        owner.closed = true;
        owner.stop = true;
        owner.changed.notify_all();
    }
    if (owner.worker.joinable()) {
        owner.worker.join();
    }
    std::lock_guard<std::mutex> lock(owner.mutex);
    if (!bind_thread(owner)) {
        fatal(owner.ops->log_prefix, "device selection");
    }
    if (!stream_drop(owner)) {
        fatal(owner.ops->log_prefix, "stream copies");
    }
    stage_release(owner);
    if (owner.backend && owner.ops->destroy_backend) {
        owner.ops->destroy_backend(owner.backend);
        owner.backend = nullptr;
    }
    for (auto & file : owner.files) {
        ssd::platform::close_fd(file.fd);
    }
    owner.files.clear();
}

void stream_transport_destroy(void * handle) noexcept {
    if (!handle) {
        return;
    }
    stream_transport_quiesce(handle);
    delete static_cast<transport_owner *>(handle);
}

bool stream_transport_plan(void * handle, const stream_item * items, size_t n,
                           uint64_t ring_bytes, uint64_t pass_bytes, void * stream) noexcept {
    if (!handle || (n && (!items || !stream))) {
        return false;
    }
    try {
        return stream_plan_impl(*static_cast<transport_owner *>(handle), items, n, ring_bytes, pass_bytes, stream);
    } catch (...) {
        stream_transport_quiesce(handle);
        return false;
    }
}

bool stream_transport_use(void * handle, size_t index, void * stream, bool * ahead) noexcept {
    if (!handle || !stream) {
        return false;
    }
    try {
        return stream_use_impl(*static_cast<transport_owner *>(handle), index, stream, ahead);
    } catch (...) {
        stream_transport_quiesce(handle);
        return false;
    }
}

bool stream_transport_release(void * handle, size_t index, void * stream) noexcept {
    if (!handle || !stream) {
        return false;
    }
    try {
        return stream_release_impl(*static_cast<transport_owner *>(handle), index, stream);
    } catch (...) {
        stream_transport_quiesce(handle);
        return false;
    }
}

bool stream_transport_files(void * handle, const stream_file * files, size_t n) noexcept {
    if (!handle || (n && !files)) {
        for (size_t i = 0; files && i < n; ++i) {
            ssd::platform::close_fd(files[i].fd);
        }
        return false;
    }
    try {
        return stream_files_impl(*static_cast<transport_owner *>(handle), files, n);
    } catch (...) {
        stream_transport_quiesce(handle);
        return false;
    }
}

}} // namespace ssd::gpu
