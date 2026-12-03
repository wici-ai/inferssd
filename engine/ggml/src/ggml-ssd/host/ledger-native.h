// SPDX-License-Identifier: Apache-2.0
#pragma once
// Host-memory ledger on macOS and Windows: the two terms and the limits of room.h from native budget sources, as
// ledger.h measures them on Linux, so the arbiter and everything it admits run the same logic on every OS.
//
// Room for `extra` more bytes is the smaller of two terms.
//  - envelope, reported in the arbiter's cgroup fields: every finite limit on this process's memory keeps the
//    reserve free after `extra`. The model's file mapping is use on neither OS.
//      Windows: the limits the process's job sets in its LimitFlags (a job alone is no limit: OpenSSH and
//      terminals run processes in jobs without one): JOB_OBJECT_LIMIT_JOB_MEMORY against the job's commit,
//      JOB_OBJECT_LIMIT_PROCESS_MEMORY against the process's PrivateUsage. The kernel holds both against commit,
//      which on a discrete GPU includes the device memory the process allocates: WDDM charges a device-local
//      allocation to commit without taking host memory. So the video memory the process may still allocate on its
//      discrete adapters counts as used too. Only the immediate job is visible; a limit set on the parent of a
//      nested job is not.
//      Both OSes: host.budget_mib against the process's host use: on Windows PrivateUsage less the video memory
//      the process holds in the local segments of discrete adapters (D3DKMTQueryVideoMemoryInfo), on macOS
//      phys_footprint, which on unified memory rightly counts the GPU's allocations. It applies beside a job
//      limit, the tighter binding.
//    With host.budget_mib 0 (the default) and no job limit, the limit is the machine's physical memory, the
//    budget the framework passes by default, against the same use.
//    A failed OS query leaves the term unreadable, and the RAM cache then admits nothing. The same limits, holding
//    `extra` with no reserve beside it, are the limits of room.h.
//  - system: memory available to a new allocation, less the floor and the open prefill's pages.
//      Windows: min(ullAvailPhys, ullAvailPageFile plus what the paging files may still grow by, less the video
//      memory the process may still allocate on its discrete adapters), as commit is a hard limit there, a
//      system-managed paging file grows on demand, and WDDM charges the GPU's later allocations to the same commit:
//      the RAM cache sized at load must leave them their commit.
//      macOS: what a new allocation takes before the kernel compresses or swaps anyone's anonymous memory, by its
//      own live thresholds (sysctl): the free pages above its free target, the file-backed pages above its file
//      cache minimum (vm_page_filecache_min, which it keeps), and the purgeable pages; not the reusable ones, which
//      stay resident while it compresses. The counterpart of MemAvailable, which keeps the zones' watermarks back
//      the same way.
// floor = margin + explicit reserves, as on Linux.
//
// How the Linux-specific parts carry over:
//  - file_reserve keeps a unified-memory CUDA tier off the server's page cache and grows with the kernel's
//    refault counter; neither OS has that tier or counter, so update_file_reserve() never grows it.
//  - The open prefill's file pages (weight rows read by index) are held in the system term, as on Linux, since it
//    counts cached file pages as available: on macOS those above the file cache minimum, on Windows the standby
//    list. A row still in the working set is not on that list, so Windows holds it twice until the first decode
//    token, which errs safe. The envelope does not hold them: neither commit nor phys_footprint is charged for a
//    read-only mapping's file pages, so they never take its room.
//  - There is no watermark boost: memory_available_at_full_boost() keeps nothing back.
#include "room.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ssd { namespace host {

// One finite limit on this process's memory and the use the OS counts against it.
struct envelope {
    const char * source; // "job", "job process", "budget" or "machine"
    uint64_t limit, used;
    bool charges_device_commit = false;
};
struct envelopes {
    envelope item[3];
    size_t count = 0;
    void push(const envelope & e) { if (count < 3) { item[count++] = e; } }
    uint64_t placement_room(uint64_t pending_device_commit, uint64_t * device_shortage = nullptr) const {
        uint64_t available = UINT64_MAX;
        for (size_t i = 0; i < count; ++i) {
            const auto & e = item[i];
            const uint64_t used = add(e.used, e.charges_device_commit ? pending_device_commit : 0);
            available = std::min(available, e.limit - std::min(e.limit, used));
            if (device_shortage) { *device_shortage = std::max(*device_shortage, used - std::min(used, e.limit)); }
        }
        return available;
    }

    // A Job counts WDDM commit, while a host-only envelope does not. Each
    // applies its own reserve to the same outstanding device work.
    optional_device_commit bound_device_commit(optional_device_commit budget, uint64_t envelope_reserve,
            uint64_t future_device, uint64_t required_ring, uint64_t allocated_ring) const {
        for (size_t i = 0; i < count; ++i) {
            const auto & e = item[i];
            if (e.charges_device_commit) {
                const auto job = dense_device_commit_budget(e.limit, add(e.used, envelope_reserve),
                    future_device, required_ring, allocated_ring);
                budget.spare = std::min(budget.spare, job.spare);
                budget.shortage = std::max(budget.shortage, job.shortage);
            }
        }
        return budget;
    }
};

namespace native {
// `gpus`: the GPUs the process uses (gpu_set); Windows reads the video memory of those discrete adapters only.
// This process's host memory: Windows PrivateUsage less device_commit, macOS phys_footprint.
bool process_use(uint64_t & bytes, const gpu_set & gpus = gpu_set::all());
#if defined(_WIN32)
// The process's commit (PrivateUsage), which the kernel holds against a job's memory limits.
bool commit_use(uint64_t & bytes);
// The OS currently available commit without assuming pagefile growth.
bool commit_available(uint64_t & bytes);
// The video memory the process holds in the local segments of discrete adapters, which WDDM charges to its
// commit. An adapter is discrete when it also has a non-local segment group and is not an indirect display adapter,
// which reports the memory of the adapter it renders on; 0 without one.
bool device_commit(uint64_t & bytes, const gpu_set & gpus = gpu_set::all());
// The video memory the process may still allocate in the local segments of the discrete adapters it holds memory on
// (each one's budget less its usage), which WDDM will charge to its commit when it does; 0 without one.
bool device_claimable(uint64_t & bytes, const gpu_set & gpus = gpu_set::all());
// Placement room on one matched discrete WDDM device, including a selected device with no local usage yet.
// False means the PCI identity or WDDM query was unavailable. True with 0 bytes means a budget is exhausted.
bool device_placement_room(uint64_t & bytes, const char * pci_bus_id);
// Host room after charging an exact, additional device allocation plan to WDDM commit.
bool available_after_device_fit(uint64_t & bytes, uint64_t pending_commit, uint64_t * device_shortage = nullptr);
// As available(), also returning the input terms from that exact measurement.
bool available(uint64_t & bytes, const gpu_set & gpus, wddm_commit_sample & sample);

constexpr uint64_t device_placement_room(uint64_t budget, uint64_t usage, uint64_t commit_room) noexcept {
    return std::min(budget > usage ? budget - usage : uint64_t{0}, commit_room);
}

constexpr uint64_t host_placement_room(uint64_t physical_room, uint64_t commit_room,
        uint64_t pending_device_commit) noexcept {
    return std::min(physical_room, commit_room > pending_device_commit ? commit_room - pending_device_commit : 0);
}

#endif
#if defined(__APPLE__)
// True while the kernel asks processes to relieve memory pressure, or the pressure level is unavailable.
// Only optional retained weights consult this signal. Required streaming uses the measured byte limits.
bool retention_pressure();
#endif
// Memory available to a new allocation (the system term before the floor).
bool available(uint64_t & bytes, const gpu_set & gpus = gpu_set::all());
// The machine's physical memory.
bool physical(uint64_t & bytes);
// Windows: appends the memory limits of the process's job; true with none outside a job. Elsewhere true, none.
bool job_limits(envelopes & out, const gpu_set & gpus = gpu_set::all(), bool reserve_claimable = true);
} // namespace native

// reclaimable_file and the file counters of ledger_terms stay inert here.
struct native_ledger : ledger_terms {
    std::string cgroup; // always empty: there is no cgroup to walk
    uint64_t budget = 0;  // host.budget_mib in bytes; 0 leaves the machine's memory as the limit
    uint64_t machine = 0; // the machine's physical memory, read at creation; 0 when unreadable then

    native_ledger() {
        uint64_t bytes = 0;
        if (native::physical(bytes)) { machine = bytes; }
    }

    // There is always a limit (a job's, host.budget_mib or the machine's memory), so an unreadable envelope is a
    // failed query, never the absence of one.
    bool unbounded() const { return false; }

    // The finite envelopes in force; false when one that applies cannot be read.
    bool limits(envelopes & out, bool reserve_claimable = true) const {
        out.count = 0;
        if (!native::job_limits(out, gpus, reserve_claimable)) { return false; }
        if (!budget && out.count) { return true; }
        uint64_t used = 0;
        if (!native::process_use(used, gpus)) { return false; }
        if (budget) { out.push({"budget", budget, used}); }
        else if (machine) { out.push({"machine", machine, used}); }
        else { return false; }
        return true;
    }
    bool memory_available(uint64_t & bytes) const { return native::available(bytes, gpus); }
    bool memory_available_at_full_boost(uint64_t & bytes, uint64_t & headroom) const {
        headroom = 0;
        return native::available(bytes, gpus);
    }
    bool update_file_reserve() { return false; }

    // Every envelope must keep the reserve free after `extra`; the tightest one binds, as the cgroup ancestors do.
    // The limits must hold `extra` alone.
    void envelope_term(uint64_t extra, room & r) const {
        envelopes found;
        if (!limits(found)) { return; }
        uint64_t missing = 0, spare = UINT64_MAX, lacking = 0;
        for (size_t i = 0; i < found.count; ++i) {
            const envelope & e = found.item[i];
            bound(e.limit, e.used, add(reserve, extra), missing, spare);
            lacking = std::max(lacking, lack(e.limit, e.used, extra));
        }
        set_envelope(missing, spare, r);
        set_limits(lacking, r);
    }
    room measure(uint64_t extra, bool full_boost = false) const {
        room r;
        envelope_term(extra, r);
        uint64_t available = 0, headroom = 0;
#if defined(_WIN32)
        (void) full_boost; // Windows has no watermark boost.
        if (native::available(available, gpus, r.wddm)) {
#else
        if (full_boost ? memory_available_at_full_boost(available, headroom) : memory_available(available)) {
#endif
            system_term(available, headroom, extra, r);
        }
        return r;
    }
};

}} // namespace ssd::host
