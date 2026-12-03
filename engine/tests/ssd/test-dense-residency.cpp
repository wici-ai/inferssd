// SPDX-License-Identifier: Apache-2.0
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ssd/dense-homes.h"

#include <algorithm>
#include <cstring>
#include <vector>

static ggml_context_ptr make_tensors() {
    ggml_context_ptr ctx(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
    GGML_ASSERT(ctx);
    ggml_set_name(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 256, 64), "large");
    for (int i = 0; i < 16; ++i) {
        ggml_format_name(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 13), "bias.%d", i);
    }
    ggml_set_name(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, 32, 3), "streamable");
    return ctx;
}

static llama_dense_residency_plan admit_projector(const ggml_context * tensors, ggml_backend_buffer_type_t buft,
        size_t budget, bool can_stream, size_t resident_limit = SIZE_MAX) {
    const auto groups = llama_dense_homes::size_ordered_groups(tensors, buft, can_stream);
    return llama_dense_homes::admit(groups, buft, {budget, resident_limit, 0, {}, {}, true});
}

static void check_grouped_text(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    const auto ctx = make_tensors();
    ggml_backend_buffer_ptr source(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    GGML_ASSERT(source);
    const auto one = ggml_get_tensor(ctx.get(), "bias.0");
    const auto two = ggml_get_tensor(ctx.get(), "bias.1");
    const auto three = ggml_get_tensor(ctx.get(), "bias.2");
    const auto large = ggml_get_tensor(ctx.get(), "large");
    llama_dense_homes homes;
    homes.add(0, device, one);
    homes.add(0, device, two);
    homes.add(1, device, large);
    homes.add(2, device, three);
    homes.finish();

    const auto slot = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, one), ggml_backend_buft_get_alignment(buft));
    const llama_dense_stream_work work{512, 256};
    const auto available = size_t(3 * slot + work.bytes());
    const auto estimate = homes.admit({available, SIZE_MAX, 0, work});
    const std::vector<ggml_tensor *> ordered{one, two, three}; // the bit-reversed order is 0, 2, 1
    GGML_ASSERT(estimate.resident == ordered && estimate.allocation_bytes == 3 * slot && estimate.stream.empty());
    GGML_ASSERT(estimate.work.bytes() == work.bytes() && estimate.device_work_bytes == work.bytes());
    GGML_ASSERT(estimate.commit.future_device == work.workspace_bytes && estimate.commit.required_ring == work.ring_bytes);

    const auto partial_group = homes.admit({size_t(2 * slot + work.bytes() - 1), SIZE_MAX, 0, work});
    GGML_ASSERT(!partial_group.allocation_bytes && partial_group.resident.empty());
    const auto constrained = homes.admit({available, 2 * slot, 0, work});
    GGML_ASSERT(constrained.resident.size() == 2 && constrained.allocation_bytes == 2 * slot);

    // The VRAM measurement already charges the live ring. Its reserve is the
    // same before and after allocation without charging the same bytes twice.
    const auto live = homes.admit({available - 384, SIZE_MAX, 384, work, {nullptr, 32, 0, 384}});
    GGML_ASSERT(live.resident == estimate.resident && live.allocation_bytes == estimate.allocation_bytes);
    GGML_ASSERT(live.device_work_bytes == work.bytes() - 384 && live.remaining(0, true) == 3 * slot);
    GGML_ASSERT(live.commit.future_device == 32 + work.workspace_bytes && live.commit.allocated_ring == 384);
    GGML_ASSERT(homes.hold(live, nullptr) == live.allocation_bytes);
    GGML_ASSERT(one->buffer != source.get() && one->buffer == two->buffer);
    GGML_ASSERT(three->buffer != source.get() && three->buffer != one->buffer);
    GGML_ASSERT(large->buffer == source.get());
}

static void check_denied_promotion(ggml_backend_buffer_type_t buft, size_t budget) {
    const auto live = make_tensors();
    ggml_backend_buffer_ptr source(ggml_backend_alloc_ctx_tensors_from_buft(live.get(), buft));
    GGML_ASSERT(source);
    const auto estimated = admit_projector(live.get(), buft, budget, true);
    GGML_ASSERT(estimated.resident.size() == 18 && estimated.stream.empty());
    std::vector<void *> source_data;
    for (auto * tensor : estimated.resident) {
        source_data.push_back(tensor->data);
        std::memset(tensor->data, 0x3c, ggml_nbytes(tensor));
    }

    auto failing = *buft;
    ggml_backend_device device{};
    device.context = &failing;
    device.iface.get_buffer_type = [](ggml_backend_dev_t dev) {
        return static_cast<ggml_backend_buffer_type_t>(dev->context);
    };
    llama_dense_homes homes;
    for (auto * tensor : estimated.resident) {
        homes.add(0, &device, tensor);
    }
    homes.finish();
    failing.iface.alloc_buffer = [](ggml_backend_buffer_type_t, size_t) -> ggml_backend_buffer_t { return nullptr; };
    GGML_ASSERT(homes.hold(estimated, nullptr) == 0);

    // Let the first tensor be copied, then fail the second tensor's placement.
    // The allocated buffer and the first copy must both be abandoned.
    static int initialized = 0;
    initialized = 0;
    failing.iface.alloc_buffer = [](ggml_backend_buffer_type_t, size_t bytes) {
        auto * copy = ggml_backend_buft_alloc_buffer(
                ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)), bytes);
        GGML_ASSERT(copy);
        copy->iface.init_tensor = [](ggml_backend_buffer_t, ggml_tensor *) {
            return ++initialized == 2 ? GGML_STATUS_ALLOC_FAILED : GGML_STATUS_SUCCESS;
        };
        return copy;
    };
    const auto held = homes.hold(estimated, nullptr);
    GGML_ASSERT(held == 0 && initialized == 2);
    for (size_t i = 0; i < estimated.resident.size(); ++i) {
        const auto * tensor = estimated.resident[i];
        GGML_ASSERT(tensor->buffer == source.get() && tensor->data == source_data[i]);
        const auto * bytes = static_cast<const unsigned char *>(tensor->data);
        GGML_ASSERT(std::all_of(bytes, bytes + ggml_nbytes(tensor), [](unsigned char b) { return b == 0x3c; }));
    }

    const auto transport = admit_projector(live.get(), buft, budget, true, held);
    GGML_ASSERT(transport.resident.empty() && transport.allocation_bytes == 0);
    GGML_ASSERT(transport.stream.size() == 1 && std::strcmp(transport.stream[0]->name, "streamable") == 0);
    GGML_ASSERT(transport.work.bytes() <= budget);
}

static void check_commit_limited_fit(ggml_backend_buffer_type_t buft) {
    constexpr uint64_t gib = uint64_t(1) << 30;
    ggml_context_ptr meta(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    GGML_ASSERT(meta);
    for (int i = 0; i < 3; ++i) {
        ggml_new_tensor_2d(meta.get(), GGML_TYPE_F16, 32768, 5 * gib / 65536);
    }
    const auto vram = 18 * gib;
    GGML_ASSERT(admit_projector(meta.get(), buft, vram, true).allocation_bytes == 15 * gib);

    // Before text startup, the ledger sees 19 GiB system commit and 7 GiB
    // pending text work. At loading, the live sample already includes it.
    const auto pending = ssd::host::dense_device_commit_budget(19 * gib, gib, 8 * gib, 0, 0);
    const auto allocated = ssd::host::dense_device_commit_budget(12 * gib, gib, gib, 0, 0);
    for (const auto room : {pending.spare, allocated.spare}) {
        const auto plan = admit_projector(meta.get(), buft, std::min(vram, room), true);
        GGML_ASSERT(plan.allocation_bytes == 10 * gib && plan.resident.size() == 2 && plan.stream.empty());
    }
}

int main() {
    ggml_backend_load_all();
    const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu);
    const auto buft = ggml_backend_dev_buffer_type(cpu);
    const auto native_align = ggml_backend_buft_get_alignment(buft);

    check_grouped_text(cpu, buft);
    check_commit_limited_fit(buft);
    const auto meta = make_tensors();
    const auto sized = [&](const char * name) {
        const auto * tensor = ggml_get_tensor(meta.get(), name);
        return GGML_PAD(ggml_backend_buft_get_alloc_size(buft, tensor), native_align);
    };
    const size_t bias_bytes = sized("bias.0");
    const size_t streamable = sized("streamable");
    const size_t large = sized("large");
    const size_t total = 16 * bias_bytes + streamable + large;
    const auto full = admit_projector(meta.get(), buft, total, true);
    GGML_ASSERT(full.resident.size() == 18 && full.allocation_bytes == total &&
            full.stream.empty() && full.work.bytes() == 0);
    check_denied_promotion(buft, total);

    const auto odd = admit_projector(meta.get(), buft, 2 * bias_bytes - 1, true);
    GGML_ASSERT(odd.resident.size() == 1 && odd.allocation_bytes == bias_bytes &&
            odd.stream.empty() && std::strcmp(odd.resident[0]->name, "bias.0") == 0);

    // The smallest matrix fits the ring alongside the resident prefix. The larger spill stays file-backed for CPU.
    const size_t budget = 16 * bias_bytes;
    const auto packed = admit_projector(meta.get(), buft, budget, true);
    GGML_ASSERT(packed.stream.size() == 1 && std::strcmp(packed.stream[0]->name, "streamable") == 0);
    GGML_ASSERT(packed.allocation_bytes + packed.work.bytes() <= budget);
    GGML_ASSERT(packed.allocation_bytes + packed.work.bytes() + bias_bytes > budget);
    GGML_ASSERT(packed.work.workspace_bytes == 2 * 32 * 3);
    // A sibling encoder sees the same cap with the first encoder's ring
    // pending or already allocated. Measuring only active allocations could
    // otherwise admit more resident weights before warmup.
    const size_t sibling_room = packed.remaining(packed.allocation_bytes, true);
    const size_t before_warmup = budget - packed.allocation_bytes;
    const size_t after_warmup = budget - packed.allocation_bytes - packed.work.bytes();
    GGML_ASSERT(sibling_room == after_warmup && sibling_room < before_warmup);
    ggml_context_ptr sibling_meta(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
    GGML_ASSERT(sibling_meta);
    ggml_new_tensor_1d(sibling_meta.get(), GGML_TYPE_F32, 13);
    GGML_ASSERT(admit_projector(sibling_meta.get(), buft, before_warmup, true).allocation_bytes > sibling_room);
    for (const auto live_room : {before_warmup, after_warmup}) {
        const auto sibling = admit_projector(sibling_meta.get(), buft, std::min(live_room, sibling_room), true);
        GGML_ASSERT(sibling.allocation_bytes == 0 && sibling.stream.empty());
    }
    const auto cpu_spill = admit_projector(meta.get(), buft, budget, false);
    GGML_ASSERT(cpu_spill.resident.size() == 16 && cpu_spill.allocation_bytes == budget &&
            cpu_spill.stream.empty() && cpu_spill.work.bytes() == 0);

    auto padded = *buft;
    padded.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(64); };
    padded.iface.get_alloc_size = [](ggml_backend_buffer_type_t, const ggml_tensor * tensor) {
        return ggml_nbytes(tensor) + 17;
    };
    padded.iface.get_max_size = [](ggml_backend_buffer_type_t) { return size_t(255); };
    const auto capped = admit_projector(meta.get(), &padded, total, true);
    GGML_ASSERT(capped.resident.size() == 1 && capped.allocation_bytes == 128 && capped.stream.empty());

    // The metadata-only estimate and the live allocator choose the same groups and account exactly the same alignment.
    const auto live = make_tensors();
    ggml_backend_buffer_ptr source(ggml_backend_alloc_ctx_tensors_from_buft(live.get(), buft));
    GGML_ASSERT(source);
    const auto load = admit_projector(live.get(), buft, budget, true);
    GGML_ASSERT(load.resident.size() == packed.resident.size() && load.allocation_bytes == packed.allocation_bytes &&
            load.stream.size() == packed.stream.size() && load.work.bytes() == packed.work.bytes());
    llama_dense_homes homes;
    for (size_t i = 0; i < load.resident.size(); ++i) {
        auto * tensor = load.resident[i];
        GGML_ASSERT(std::strcmp(tensor->name, packed.resident[i]->name) == 0);
        std::memset(tensor->data, int(i + 1), ggml_nbytes(tensor));
        homes.add(0, cpu, tensor);
    }
    homes.finish();
    GGML_ASSERT(homes.hold(load, nullptr) == load.allocation_bytes);
    for (size_t i = 0; i < load.resident.size(); ++i) {
        const auto * tensor = load.resident[i];
        GGML_ASSERT(tensor->buffer != source.get());
        const auto * bytes = static_cast<const unsigned char *>(tensor->data);
        GGML_ASSERT(std::all_of(bytes, bytes + ggml_nbytes(tensor), [i](unsigned char b) { return b == i + 1; }));
    }
    for (auto * tensor = ggml_get_first_tensor(live.get()); tensor; tensor = ggml_get_next_tensor(live.get(), tensor)) {
        if (std::find(load.resident.begin(), load.resident.end(), tensor) == load.resident.end()) {
            GGML_ASSERT(tensor->buffer == source.get());
        }
    }
}
