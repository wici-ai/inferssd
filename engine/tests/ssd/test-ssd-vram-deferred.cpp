#include "explicit-fixture-inputs.h"
// CUDA lifecycle test of deferred VRAM uploads (the tier's deferred_upload). A borrowed upload
// outlives finish, keeps its slot out of every eviction, is published only by collect, and release waits for it. One
// whose slot went with the storage comes back from collect as aborted, unless cancel took its source back.
// A hook on the upload thread holds a copy in flight or makes it fail, independently of GPU/CPU speed.
#include "gpu-services.h"
#include "vram-tier.cpp"
#include "test-ssd-vram-format-fixture.h"
#include <future>

namespace {
std::mutex gate_mutex;
std::condition_variable gate_cv;
bool held = false, entered = false, fail_next = false;
bool upload_gate(void *) {
    std::unique_lock<std::mutex> lock(gate_mutex);
    entered = true; gate_cv.notify_all();
    gate_cv.wait(lock, [] { return !held; });
    if (fail_next) { fail_next = false; return false; }
    return true;
}
void hold(bool fail = false) { std::lock_guard<std::mutex> lock(gate_mutex); held = true; entered = false; fail_next = fail; }
void open_gate() { std::lock_guard<std::mutex> lock(gate_mutex); held = false; gate_cv.notify_all(); }
bool copy_started() {
    std::unique_lock<std::mutex> lock(gate_mutex);
    return gate_cv.wait_for(lock, std::chrono::seconds(5), [] { return entered; });
}
bool done_within(std::future<void> & f, int ms) { return f.wait_for(std::chrono::milliseconds(ms)) == std::future_status::ready; }
int assertions = 0;
void require(bool ok, const char * what) { ++assertions; if (!ok) throw std::runtime_error(what); }
const size_t role = lifecycle_role_bytes(), stride = 3 * role;
ssd_vram_request key(int layer, int expert) {
    ssd_vram_request r = {}; r.layer = layer; r.expert = expert; r.weight = .5f;
    for (int i = 0; i < 3; ++i) { r.role[i] = {1, 2, 100000000, uint64_t(layer * 1000 + expert * 3 + i) * role, role, 3, 4, 5, 6}; }
    return r;
}
void cancel(tier & t) {
    char error[256] = {};
    if (api_cancel(&t, error, sizeof(error))) { throw std::runtime_error(error); }
}
}

int main() {
    fixture_inputs inputs; inputs.set_runtime_services(test_gpu_services()); try {
    inputs.set("vram_async", "1");
    inputs.set("vram_deferred", "1");
    inputs.set("tier.policy", "lru");
    inputs.set("tier.min_count", "0");
    inputs.set("tier.global", "1");
    std::vector<unsigned char> payload(stride);
    for (size_t i = 0; i < payload.size(); ++i) { payload[i] = uint8_t(i * 131 + 7); }
    const void * data[] = {payload.data(), payload.data() + role, payload.data() + 2 * role};
    std::vector<float> out(256);
    int slots[2] = {}, queued = 0, count = -1;
    ssd_vram_request collected[4] = {};
    int32_t aborted[4] = {};
    struct cleanup { ~cleanup() { open_gate(); } } cleanup_on_error;
    tier t(2 * stride, inputs.tier_policy()); // two slots, one global pool for every layer
    t.deferred_hook = upload_gate;

    // The upload outlives finish; its slot is reserved, not ready, and collect does not publish it.
    const auto a = key(1, 0);
    hold();
    t.begin(31, 1, true);
    lifecycle_prepare(t,&a, 1,slots);
    require(slots[0] < 0 && t.table->admissions[0] >= 0, "first request was not an admission");
    const int slot_a = t.table->admissions[0];
    t.admit_deferred(a, data, &queued);
    require(queued == 1 && copy_started(), "borrowed upload was not deferred to the upload thread");
    t.finish(out.data(), 256);
    require(t.table->slots[slot_a].uploading && !t.table->slots[slot_a].valid, "finish published or dropped an unfinished upload");
    t.collect(-2, collected, aborted, 4, &count);
    require(count == 0, "collect published an upload still in flight");

    // Another layer cannot evict the uploading slot: of two candidates only one is admitted, into the free slot.
    const ssd_vram_request bc[2] = {key(2, 1), key(2, 2)};
    lifecycle_prepare(t,bc, 2,slots);
    require(t.table->admissions[0] != slot_a && t.table->admissions[1] != slot_a, "an uploading slot was chosen as a victim");
    require((t.table->admissions[0] >= 0) != (t.table->admissions[1] >= 0), "expected exactly one admission into the free slot");
    t.finish(out.data(), 256);

    // collect(layer) waits for that layer's copy, then publishes the borrowed bytes.
    auto waiter = std::async(std::launch::async, [&] { t.collect(1, collected, aborted, 4, &count); });
    require(!done_within(waiter, 150), "collect(layer) returned while its upload was held");
    open_gate();
    require(done_within(waiter, 5000), "collect(layer) did not return after the upload completed");
    waiter.get();
    require(count == 1 && !aborted[0] && vram_slot_table::same(collected[0], a), "collect did not return the completed upload");
    require(t.table->slots[slot_a].valid && !t.table->slots[slot_a].uploading, "collect did not publish the slot");
    std::vector<unsigned char> copied(stride);
    cuda_check(cudaMemcpy(copied.data(), t.slot_base(size_t(slot_a)), stride, cudaMemcpyDeviceToHost));
    require(!std::memcmp(copied.data(), payload.data(), stride), "deferred upload corrupted the borrowed payload");
    t.begin(31, 2, true);
    lifecycle_prepare(t,&a, 1,slots);
    require(slots[0] == slot_a, "published upload did not serve a hit");
    {
        char error[256] = {}; int c = 1;
        require(deferred_collect(&t, SSD_VRAM_COLLECT_IF_IDLE, collected, aborted, 4, &c, error, sizeof(error)) == 0 && c == 0 && t.table,
                "a reclaimer's collect inside a layer did not leave the layer alone");
    }
    {
        char error[256] = {}; int c = 0;
        require(deferred_collect(&t, SSD_VRAM_COLLECT_NONE, collected, aborted, 4, &c, error, sizeof(error)) != 0, "collect accepted inside a layer");
        require(!t.table && !t.arena, "refused collect did not release the tier");
    }

    // cancel waits for an in-flight deferred upload before freeing the arena, and leaves collect nothing to return.
    const auto d = key(3, 5);
    hold();
    t.begin(31, 3, true);
    lifecycle_prepare(t,&d, 1,slots);
    t.admit_deferred(d, data, &queued);
    require(queued == 1 && copy_started(), "deferred upload before cancel did not start");
    t.finish(out.data(), 256);
    auto canceller = std::async(std::launch::async, [&] { cancel(t); });
    require(!done_within(canceller, 150), "cancel returned while a deferred upload was in flight");
    open_gate();
    require(done_within(canceller, 5000), "cancel did not return after the upload completed");
    canceller.get();
    require(!t.arena && t.blocks.empty() && !t.table && t.deferred.empty(), "cancel left deferred work or the arena");

    // A decode token whose epoch is not the arena's gives the arena back. The epoch the caller names has not changed,
    // so it collected without waiting and still leases the source of the upload in flight: collect must return it.
    hold();
    t.begin(31, 3, true);
    lifecycle_prepare(t,&d, 1,slots);
    t.admit_deferred(d, data, &queued);
    require(queued == 1 && copy_started(), "deferred upload before the arena's release did not start");
    t.finish(out.data(), 256);
    t.collect(SSD_VRAM_COLLECT_NONE, collected, aborted, 4, &count);
    require(count == 0, "collect returned an upload still in flight");
    t.arena_epoch = 0; // as storage made outside decode has it until a decode token adopts it
    auto beginner = std::async(std::launch::async, [&] { t.begin(31, 4, true); });
    require(!done_within(beginner, 150), "begin gave the arena back under an upload in flight");
    open_gate();
    require(done_within(beginner, 5000), "begin did not return after the upload completed");
    beginner.get();
    require(!t.arena && !t.table, "begin kept the arena of another epoch");
    t.collect(SSD_VRAM_COLLECT_NONE, collected, aborted, 4, &count);
    require(count == 1 && aborted[0] == 1 && vram_slot_table::same(collected[0], d),
            "an upload in flight at the arena's release never came back from collect");
    t.collect(SSD_VRAM_COLLECT_ALL, collected, aborted, 4, &count);
    require(count == 0 && t.deferred.empty(), "collect returned an aborted upload twice");

    // A failing copy surfaces at the next collect, which releases the tier.
    hold(true);
    t.begin(31, 5, true);
    lifecycle_prepare(t,&d, 1,slots);
    t.admit_deferred(d, data, &queued);
    require(queued == 1 && copy_started(), "failing upload did not start");
    t.finish(out.data(), 256);
    open_gate();
    {
        char error[256] = {}; int c = 0;
        require(deferred_collect(&t, SSD_VRAM_COLLECT_ALL, collected, aborted, 4, &c, error, sizeof(error)) != 0 &&
                std::strstr(error, "injected deferred VRAM upload error"), "deferred upload failure was hidden");
        require(!t.arena && t.blocks.empty() && !t.table && t.deferred.empty(), "upload failure left deferred work or the arena");
    }

    // Capacity: with one in-flight place, the second admission waits for the first copy.
    t.deferred_capacity = 1;
    const ssd_vram_request ef[2] = {key(4, 6), key(4, 7)};
    hold();
    t.begin(31, 6, true);
    lifecycle_prepare(t,ef, 2,slots);
    t.admit_deferred(ef[0], data, &queued);
    require(queued == 1 && copy_started(), "first capacity upload did not start");
    int queued_second = 0;
    auto second = std::async(std::launch::async, [&] { t.admit_deferred(ef[1], data, &queued_second); });
    require(!done_within(second, 150), "admission exceeded the deferred upload capacity");
    open_gate();
    require(done_within(second, 5000), "capacity wait did not end");
    second.get();
    require(queued_second == 1 && t.deferred_capacity_waits == 1, "second upload was not deferred after the capacity wait");
    t.finish(out.data(), 256);
    t.collect(-1, collected, aborted, 4, &count);
    require(count == 2, "collect(-1) did not publish both uploads");

    // On discrete GPUs, deferred decode evictions chain D2H victim rescue onto deferred_stream before
    // H2D overwrites the slot, avoiding synchronous D2H stalls in prepare() while preserving rescued bytes.
    if (!t.unified) {
        tier td(stride, inputs.tier_policy()); // 1 slot so the 2nd admission evicts the 1st
        td.deferred_hook = upload_gate;
        std::vector<unsigned char> victim_bytes(stride), promoted_bytes(stride), rescued_bytes(stride, 0);
        for (size_t i = 0; i < stride; ++i) {
            victim_bytes[i] = uint8_t(i * 73 + 19);
            promoted_bytes[i] = uint8_t(i * 29 + 101);
        }
        const void * v_data[] = {victim_bytes.data(), victim_bytes.data() + role, victim_bytes.data() + 2 * role};
        const void * p_data[] = {promoted_bytes.data(), promoted_bytes.data() + role, promoted_bytes.data() + 2 * role};
        struct async_state {
            int sync_calls = 0, begin_calls = 0, end_calls = 0, end_ok = 0;
            uint64_t last_token = 0;
            unsigned char * dst = nullptr;
        } st;
        st.dst = rescued_bytes.data();
        policy_set_ram_demote(&td, [](void * p, const ssd_vram_request *, const ssd_vram_request *,
                ssd_vram_copy_d2h_fn, void *) -> int { ++static_cast<async_state *>(p)->sync_calls; return 0; }, &st);
        policy_set_ram_demote_async(&td,
            [](void * p, const ssd_vram_request *, void * dst_out[3]) -> uint64_t {
                auto * s = static_cast<async_state *>(p);
                ++s->begin_calls;
                dst_out[0] = s->dst;
                dst_out[1] = s->dst + role;
                dst_out[2] = s->dst + 2 * role;
                return ++s->last_token;
            },
            [](void * p, uint64_t, int ok) {
                auto * s = static_cast<async_state *>(p);
                ++s->end_calls;
                if (ok) { ++s->end_ok; }
            }, &st);
        // Populate slot 0 with victim.
        const auto v_key = key(5, 1);
        const auto p_key = key(5, 2);
        td.begin(33, 1, true);
        lifecycle_prepare(td, &v_key, 1, slots);
        td.admit_deferred(v_key, v_data, &queued);
        require(queued == 1, "async-demote setup upload did not queue");
        td.finish(out.data(), 256);
        td.collect(-1, collected, aborted, 4, &count);
        require(count == 1 && !aborted[0], "async-demote setup upload did not collect");
        // Next token evicts v_key with p_key: prepare() must not invoke sync demote; D2H runs on upload_thread.
        hold();
        td.begin(33, 2, true);
        lifecycle_prepare(td, &p_key, 1, slots);
        require(st.sync_calls == 0 && st.begin_calls == 0, "prepare() ran synchronous or premature demotion");
        td.admit_deferred(p_key, p_data, &queued);
        require(queued == 1 && st.begin_calls == 1 && st.end_calls == 0 && copy_started(),
                "admit_deferred did not start async demotion");
        td.finish(out.data(), 256);
        open_gate();
        td.collect(-1, collected, aborted, 4, &count);
        require(count == 1 && !aborted[0] && st.sync_calls == 0 && st.end_calls == 1 && st.end_ok == 1,
                "collect() did not finalize async demotion cleanly");
        require(!std::memcmp(rescued_bytes.data(), victim_bytes.data(), stride),
                "async D2H demotion corrupted rescued victim bytes");
        std::vector<unsigned char> vram_now(stride);
        cuda_check(cudaMemcpy(vram_now.data(), td.slot_base(0), stride, cudaMemcpyDeviceToHost));
        require(!std::memcmp(vram_now.data(), promoted_bytes.data(), stride),
                "promoted H2D bytes did not overwrite VRAM slot after async D2H");
        // Verify cancel() rolls back an uncollected async demotion cleanly (end_ok unchanged).
        const auto r_key = key(5, 3);
        hold();
        td.begin(33, 3, true);
        lifecycle_prepare(td, &r_key, 1, slots);
        td.admit_deferred(r_key, v_data, &queued);
        require(queued == 1 && st.begin_calls == 2 && copy_started(), "cancel-rollback async demote did not start");
        td.finish(out.data(), 256);
        open_gate();
        cancel(td);
        require(st.end_calls == 2 && st.end_ok == 1, "cancel() did not roll back uncollected async demote token");
        // An arena given back under an async demotion keeps the rescue: collect publishes it with the aborted upload.
        td.begin(33, 4, true);
        lifecycle_prepare(td, &v_key, 1, slots);
        td.admit_deferred(v_key, v_data, &queued);
        td.finish(out.data(), 256);
        td.collect(-1, collected, aborted, 4, &count);
        require(count == 1 && !aborted[0], "async-demote refill did not collect");
        std::fill(rescued_bytes.begin(), rescued_bytes.end(), uint8_t(0));
        td.begin(33, 5, true);
        lifecycle_prepare(td, &p_key, 1, slots);
        td.admit_deferred(p_key, p_data, &queued);
        require(queued == 1 && st.begin_calls == 3, "async demote before the arena's release did not start");
        td.finish(out.data(), 256);
        td.arena_epoch = 0;
        td.begin(33, 6, true);
        require(!td.table && st.end_calls == 2, "the arena's release ended an async demotion before collect");
        td.collect(-1, collected, aborted, 4, &count);
        require(count == 1 && aborted[0] == 1 && st.end_calls == 3 && st.end_ok == 2 &&
                !std::memcmp(rescued_bytes.data(), victim_bytes.data(), stride),
                "collect did not publish the rescue of an aborted upload");
        std::printf("case=deferred_async_demote status=PASS\n");
    }

    // Normal server shutdown can race the final collect: the copy is allowed
    // to finish while its table entry is still reserved as uploading. The
    // destructor must wait, abort that unpublished reservation, and free the
    // elastic blocks without treating the live tail as corruption.
    {
        auto * pending = new tier(2 * stride, inputs.tier_policy());
        pending->deferred_hook = upload_gate;
        hold();
        pending->begin(32, 1, true);
        lifecycle_prepare(*pending, &a, 1, slots);
        pending->admit_deferred(a, data, &queued);
        require(queued == 1 && copy_started(), "shutdown upload did not start");
        pending->finish(out.data(), 256);
        auto destroyer = std::async(std::launch::async, [&] { delete pending; });
        require(!done_within(destroyer, 150), "destructor returned while its deferred upload was in flight");
        open_gate();
        require(done_within(destroyer, 5000), "destructor did not drain an uncollected deferred upload");
        destroyer.get();
    }
    std::printf("REAL_CUDA_DEFERRED_UPLOAD_PASS assertions=%d uploads=%llu published=%llu\n", assertions,
        (unsigned long long) t.deferred_uploads, (unsigned long long) t.deferred_published);
    return 0;
} catch (const std::exception & e) { open_gate(); std::fprintf(stderr, "DEFERRED_UPLOAD_FAIL: %s\n", e.what()); return 1; } }
