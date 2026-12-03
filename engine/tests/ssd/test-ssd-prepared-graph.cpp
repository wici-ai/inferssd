// SPDX-License-Identifier: Apache-2.0
// Exercise real scheduler copies/allocator and CPU math across incompatible
// memory domains. The second domain is host-backed; this is not a GPU gate.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend-impl.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/stream/runtime.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

static void require(bool ok, const char * message) { if (!ok) { throw std::runtime_error(message); } }

struct separate_domain {
    ggml_backend_buffer_type type = {};
    ggml_backend_device device = {};
    ggml_backend backend = {};
    unsigned allocations = 0, scratch_reserves = 0;
    bool fail_allocation = false, fail_scratch = false;

    separate_domain() {
        type.context = this;
        type.device = &device;
        type.iface.get_name = [](ggml_backend_buffer_type_t) { return "separate_domain"; };
        type.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(64); };
        type.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
        type.iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t size) -> ggml_backend_buffer_t {
            auto & domain = *static_cast<separate_domain *>(type->context);
            if (domain.fail_allocation) { return nullptr; }
            void * data = ::operator new(size ? size : 64, std::align_val_t(64), std::nothrow);
            if (!data) { return nullptr; }
            ++domain.allocations;
            ggml_backend_buffer_i methods = {};
            methods.get_base = [](ggml_backend_buffer_t buffer) { return buffer->context; };
            methods.free_buffer = [](ggml_backend_buffer_t buffer) { ::operator delete(buffer->context, std::align_val_t(64)); };
            methods.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t bytes) {
                std::memcpy(static_cast<char *>(tensor->data) + offset, data, bytes);
            };
            methods.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t bytes) {
                std::memcpy(data, static_cast<const char *>(tensor->data) + offset, bytes);
            };
            return ggml_backend_buffer_init(type, methods, data, size);
        };
        device.context = this;
        device.iface.get_memory = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = 1024; *total = 4096; };
        device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        device.iface.get_buffer_type = [](ggml_backend_dev_t device) { return &static_cast<separate_domain *>(device->context)->type; };
        device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * tensor) { return tensor->op != GGML_OP_CUSTOM; };
        device.iface.supports_buft = [](ggml_backend_dev_t device, ggml_backend_buffer_type_t type) {
            return type == &static_cast<separate_domain *>(device->context)->type;
        };
        backend.device = &device;
        backend.context = this;
        backend.iface.get_name = [](ggml_backend_t) { return "separate_domain"; };
        backend.iface.graph_reserve = [](ggml_backend_t backend, ggml_cgraph * const *, int) {
            auto & domain = *static_cast<separate_domain *>(backend->context);
            ++domain.scratch_reserves;
            return !domain.fail_scratch;
        };
        backend.iface.graph_compute = [](ggml_backend_t, ggml_cgraph * graph) {
            auto * context = ggml_init({1 << 20, nullptr, false});
            const auto status = ggml_graph_compute_with_ctx(context, graph, 1);
            ggml_free(context);
            return status;
        };
    }
};

using scheduler_ptr = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;
struct executor {
    separate_domain domain;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu {ggml_backend_cpu_init(), &ggml_backend_free};
    scheduler_ptr scheduler {nullptr, &ggml_backend_sched_free};
    explicit executor(bool parallel = false) {
        ggml_backend_t backends[] = {&domain.backend, cpu.get()};
        scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, 128, parallel, false));
        require(bool(cpu) && bool(scheduler), "backend startup failed");
        ggml_backend_sched_set_auto_reserve(scheduler.get(), false);
    }
};

struct graph_case {
    ggml_context * context = ggml_init({1 << 20, nullptr, true});
    ggml_backend_buffer_t weight_buffer = nullptr;
    ggml_tensor * x = nullptr, * a = nullptr, * b = nullptr, * output = nullptr;
    ggml_cgraph * graph = nullptr;
    explicit graph_case(executor & executor, bool explicit_placement = true) {
        require(context, "metadata allocation failed");
        x = ggml_new_tensor_1d(context, GGML_TYPE_F32, 16);
        ggml_set_name(x, "input"); ggml_set_input(x);
        auto * weight = ggml_new_tensor_1d(context, GGML_TYPE_F32, 16);
        ggml_set_name(weight, "weight");
        weight_buffer = ggml_backend_buft_alloc_buffer(&executor.domain.type, 64);
        require(weight_buffer, "weight allocation failed");
        ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_alloc(weight_buffer, weight, ggml_backend_buffer_get_base(weight_buffer));
        const std::array<float, 16> ones {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        ggml_backend_tensor_set(weight, ones.data(), 0, sizeof(ones));
        a = ggml_add(context, weight, x); ggml_set_name(a, "domain_add");
        ggml_tensor * args[] = {a};
        auto twice = +[](ggml_tensor * dst, int ith, int, void *) {
            if (ith) { return; }
            for (int i = 0; i < 16; ++i) { static_cast<float *>(dst->data)[i] = 2 * static_cast<const float *>(dst->src[0]->data)[i]; }
        };
        b = ggml_custom_4d(context, GGML_TYPE_F32, 16, 1, 1, 1, args, 1, twice, 1, nullptr);
        ggml_set_name(b, "cpu_custom");
        output = ggml_add(context, weight, b); ggml_set_name(output, "output"); ggml_set_output(output);
        graph = ggml_new_graph_custom(context, 128, false); ggml_build_forward_expand(graph, output);
        if (explicit_placement) {
            // Assignments make is_reset=false, but do not create split metadata.
            ggml_backend_sched_set_tensor_backend(executor.scheduler.get(), x, executor.cpu.get());
            ggml_backend_sched_set_tensor_backend(executor.scheduler.get(), a, &executor.domain.backend);
            ggml_backend_sched_set_tensor_backend(executor.scheduler.get(), b, executor.cpu.get());
            ggml_backend_sched_set_tensor_backend(executor.scheduler.get(), output, &executor.domain.backend);
        }
    }
    ~graph_case() { ggml_backend_buffer_free(weight_buffer); ggml_free(context); }
    std::array<ggml_tensor *, 3> copies() const { return {a->src[1], b->src[0], output->src[1]}; }
    void compute(executor & executor) {
        std::array<float, 16> input, result;
        input.fill(1);
        ggml_backend_tensor_set(x, input.data(), 0, sizeof(input));
        require(ggml_backend_sched_graph_compute(executor.scheduler.get(), graph) == GGML_STATUS_SUCCESS, "cross-domain compute failed");
        require(ggml_backend_sched_get_n_splits(executor.scheduler.get()) == 3, "graph lost a memory-domain crossing");
        ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
        for (const float value : result) { require(value == 5, "cross-domain copies lost input data (expected 5)"); }
    }
};

static void numerical(bool parallel, bool explicit_placement = true) {
    executor executor(parallel);
    // Preparation synchronizes (preserving the scheduler's stable copy-0
    // policy), but all configured parallel input-copy metadata must survive.
    require(ggml_backend_sched_get_n_copies(executor.scheduler.get()) == (parallel ? 4 : 1), "parallel copies were not configured");
    for (int iteration = 0; iteration < 2; ++iteration) {
        ggml_backend_sched_reset(executor.scheduler.get());
        graph_case graph(executor, explicit_placement);
        size_t sizes[2] = {};
        const unsigned allocations = executor.domain.allocations;
        require(ggml_backend_sched_prepare_graph(executor.scheduler.get(), graph.graph, sizes), "explicit assignments prevented preparation");
        require(sizes[0] && sizes[1] && executor.domain.allocations == allocations, "probe allocated storage or lost a domain");
        auto * sched = executor.scheduler.get();
        require(ggml_backend_sched_get_tensor_backend(sched, graph.a) == &executor.domain.backend &&
                ggml_backend_sched_get_tensor_backend(sched, graph.b) == executor.cpu.get() &&
                ggml_backend_sched_get_tensor_backend(sched, graph.output) == &executor.domain.backend,
                "the unsupported operation did not split into the CPU domain");
        require(ggml_backend_sched_ssd_streams_ready(sched), "a graph without streams cannot have a stream refusal");
        const auto copies = graph.copies();
        require(ggml_backend_sched_reserve_prepared(executor.scheduler.get(), graph.graph), "prepared reservation failed");
        require(copies == graph.copies(), "reservation rewrote copy metadata");
        require(ggml_backend_sched_alloc_prepared(executor.scheduler.get(), graph.graph), "prepared allocation failed");
        require(copies == graph.copies(), "allocation rewrote copy metadata");
        graph.compute(executor);
        ggml_backend_sched_reset(executor.scheduler.get());
    }
    require(executor.domain.scratch_reserves == 2, "backend scratch was not reserved once per graph");
}

// The graph assigns its output to the GPU, but the caller has already bound that output to host storage.
static void incompatible_output() {
    executor executor;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host(
        ggml_backend_alloc_buffer(executor.cpu.get(), 256), &ggml_backend_buffer_free);
    require(bool(host), "host output allocation failed");
    {
        graph_case graph(executor);
        ggml_backend_tensor_alloc(host.get(), graph.output, ggml_backend_buffer_get_base(host.get()));
        size_t sizes[2] = {};
        require(ggml_backend_sched_prepare_graph(executor.scheduler.get(), graph.graph, sizes), "graph preparation failed");
        require(ggml_backend_sched_reserve_prepared(executor.scheduler.get(), graph.graph), "graph reservation failed");
        require(!ggml_backend_sched_alloc_prepared(executor.scheduler.get(), graph.graph), "GPU accepted an output in host storage");
    }
    graph_case retry(executor);
    size_t sizes[2] = {};
    require(ggml_backend_sched_prepare_graph(executor.scheduler.get(), retry.graph, sizes) &&
            ggml_backend_sched_reserve_prepared(executor.scheduler.get(), retry.graph) &&
            ggml_backend_sched_alloc_prepared(executor.scheduler.get(), retry.graph), "could not retry after placement refusal");
    retry.compute(executor);
}

static void invalidation_and_failure() {
    for (int mode = 0; mode < 4; ++mode) {
        executor executor;
        graph_case graph(executor);
        size_t sizes[2] = {};
        require(ggml_backend_sched_prepare_graph(executor.scheduler.get(), graph.graph, sizes), "failure case preparation failed");
        if (mode == 0) {
            ggml_backend_sched_reset(executor.scheduler.get());
        } else if (mode == 1) {
            require(!ggml_backend_sched_alloc_prepared(executor.scheduler.get(), graph.graph), "allocation bypassed resource reservation");
        } else {
            executor.domain.fail_allocation = mode == 2;
            executor.domain.fail_scratch = mode == 3;
            require(!ggml_backend_sched_reserve_prepared(executor.scheduler.get(), graph.graph), "injected storage/scratch failure was accepted");
        }
        require(!ggml_backend_sched_reserve_prepared(executor.scheduler.get(), graph.graph), "cancelled transaction remained reservable");
        require(!ggml_backend_sched_alloc_prepared(executor.scheduler.get(), graph.graph), "cancelled transaction remained executable");
        if (mode == 3) {
            auto * sched = executor.scheduler.get();
            const size_t device = ggml_backend_sched_get_buffer_size(sched, &executor.domain.backend);
            const size_t host = ggml_backend_sched_get_buffer_size(sched, executor.cpu.get());
            require(device && host, "refused scratch reservation did not retain both compute arenas");
            require(ggml_backend_sched_release_compute_buffers(sched) == device + host,
                "the retry did not report all retained graph workspace");
            require(!ggml_backend_sched_get_buffer_size(sched, &executor.domain.backend) &&
                    !ggml_backend_sched_get_buffer_size(sched, executor.cpu.get()), "abandoned compute arenas survived release");
            require(!ggml_backend_sched_release_compute_buffers(sched), "empty scheduler reported released workspace");
            executor.domain.fail_scratch = false;
            graph_case retry(executor);
            require(ggml_backend_sched_prepare_graph(sched, retry.graph, sizes) &&
                    ggml_backend_sched_reserve_prepared(sched, retry.graph) &&
                    ggml_backend_sched_alloc_prepared(sched, retry.graph), "new allocator could not prepare a retry graph");
            retry.compute(executor);
        }
    }
}

static void stream_reservation_only() {
    using namespace ssd::gpu;
    constexpr unsigned weight_count = 5;
    constexpr size_t weight_bytes = 16 * 16 * sizeof(float);
    struct source_state {
        std::vector<stream_item> items;
        std::array<bool, weight_count> live{};
        unsigned plans = 0, reads = 0, releases = 0;
    } source;
    transport_v2 transport = {};
    transport.stream_plan = [](void * state, const stream_item * items, size_t n, uint64_t, uint64_t, bool, void *) noexcept {
        auto & file = *static_cast<source_state *>(state);
        file.items.clear();
        file.live.fill(false);
        if (n) {
            if (n > file.live.size()) { return false; }
            file.items.assign(items, items + n);
            ++file.plans;
        }
        return true;
    };
    transport.stream_use = [](void * state, size_t i, void *, bool * ahead, stream_io * io) noexcept {
        auto & file = *static_cast<source_state *>(state);
        if (i >= file.items.size()) { return false; }
        const auto & item = file.items[i];
        const auto offset = reinterpret_cast<uintptr_t>(item.device);
        for (size_t prior = 0; prior < i; ++prior) {
            const auto & old = file.items[prior];
            const auto begin = reinterpret_cast<uintptr_t>(old.device);
            if (file.live[prior] && offset < begin + old.bytes && begin < offset + item.bytes) { return false; }
        }
        std::memcpy(item.device, item.host, item.bytes);
        file.live[i] = true;
        ++file.reads;
        *ahead = false;
        io->source = stream_source::direct;
        return true;
    };
    transport.stream_release = [](void * state, size_t i, void *) noexcept {
        auto & file = *static_cast<source_state *>(state);
        if (i >= file.items.size() || !file.live[i]) { return false; }
        file.live[i] = false;
        ++file.releases;
        return true;
    };
    provider_v1 gpu = {};
    gpu.transport = &transport;
    gpu.device_ordinal = [](ggml_backend_t) { return 0; };
    gpu.stream = [](ggml_backend_t backend) -> void * { return backend; };
    ssd::runtime_services services = {};
    services.gpu = &gpu;
    services.gpu_device = 0;
    services.gpu_transport = &source;
    executor executor;
    ssd::stream::runtime stream(services);
    auto * sched = executor.scheduler.get();
    stream.attach(sched);

    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> weights(
        ggml_backend_alloc_buffer(executor.cpu.get(), weight_count * weight_bytes), ggml_backend_buffer_free);
    require(bool(weights), "streamed fixture weight allocation");
    ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const auto run = [&](unsigned width, bool sizing, bool repeated) {
        ggml_backend_sched_reset(sched);
        stream.set_ring_weights(width);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1 << 20, nullptr, true}), ggml_free);
        require(bool(ctx), "streamed fixture metadata allocation");
        auto * graph = ggml_new_graph_custom(ctx.get(), 128, false);
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 2);
        ggml_set_input(x);
        auto * y = x;
        std::array<ggml_tensor *, weight_count> matrices{};
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(weights.get()));
        const unsigned count = repeated ? 2 : weight_count;
        for (unsigned i = 0; i < count; ++i) {
            auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 16, 16);
            require(ggml_backend_tensor_alloc(weights.get(), w, base + i * weight_bytes) ==
                GGML_STATUS_SUCCESS, "streamed fixture weight placement");
            std::array<float, 16 * 16> matrix{};
            for (unsigned d = 0; d < 16; ++d) { matrix[17 * d] = float(i + 2); }
            ggml_backend_tensor_set(w, matrix.data(), 0, sizeof(matrix));
            matrices[i] = w;
            y = ggml_mul_mat(ctx.get(), w, y);
            ggml_backend_sched_set_tensor_backend(sched, y, &executor.domain.backend);
        }
        if (repeated) {
            y = ggml_mul_mat(ctx.get(), matrices[0], y);
            ggml_backend_sched_set_tensor_backend(sched, y, &executor.domain.backend);
        }
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
        stream.set_reserve_only(sizing);
        const unsigned prior_plans = source.plans, prior_reads = source.reads, prior_releases = source.releases;
        size_t sizes[2] = {};
        require(ggml_backend_sched_prepare_graph(sched, graph, sizes), "could not prepare streamed graph");
        if (repeated && width == 1) {
            require(!ggml_backend_sched_ssd_streams_ready(sched) &&
                ggml_backend_sched_ssd_prepared_streams(sched) == 0 && !stream.ring_bytes() &&
                source.plans == prior_plans && source.reads == prior_reads, "overlapping live weights started reading");
        } else {
            require(ggml_backend_sched_ssd_streams_ready(sched) &&
                ggml_backend_sched_ssd_prepared_streams(sched) == int(count) &&
                ggml_backend_sched_reserve_prepared(sched, graph), "could not reserve streamed graph");
            require(stream.ring_weights() == width && stream.ring_bytes() == std::min(width, count) * weight_bytes,
                "preparation allocated a ring with a different width");
            if (sizing) {
                require(source.items.empty() && source.plans == prior_plans && source.reads == prior_reads,
                    "reserve-only graph submitted a source read");
            } else {
                require(source.plans == prior_plans + 1 && ggml_backend_sched_alloc_prepared(sched, graph),
                    "real graph could not submit its source plan");
                std::array<float, 32> input;
                input.fill(3);
                ggml_backend_tensor_set(x, input.data(), 0, sizeof(input));
                require(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS &&
                    source.reads == prior_reads + count && source.releases == prior_releases + count,
                    "real graph did not finish every weight lease");
                std::array<float, 32> result;
                ggml_backend_tensor_get(y, result.data(), 0, sizeof(result));
                for (const auto value : result) {
                    require(value == (repeated ? 36 : 2160), "streamed product changed");
                }
            }
        }
        ggml_backend_sched_reset(sched);
    };
    for (unsigned width : {4, 2, 1, 4}) {
        run(width, true, false);
        run(width, false, false);
    }
    run(1, false, true);
    run(2, false, true);
}

int main() {
    try {
        numerical(false); numerical(true); numerical(false, false); invalidation_and_failure(); incompatible_output();
        stream_reservation_only();
        std::cout << "prepared graph: three real copy splits, CPU custom math, parallel copies, reset/storage/scratch refusal passed\n";
        std::cout << "SSD ring: width changes, reserve-only sizing, real graph reads and overlapping lifetimes passed\n";
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
