// SPDX-License-Identifier: Apache-2.0
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/host/arbiter.h"
#include "ggml-ssd/runtime-services.h"
#include "ggml-ssd/stream/cpu-weights.h"
#include "ggml-ssd/stream/runtime.h"
#include "test-resources.h"

#include <algorithm>
#include <cinttypes>
#include <memory>
#include <vector>

namespace {

constexpr size_t budget = 2 << 20;
constexpr int width = 512;
constexpr int rows = 1089;

struct mock_device {
    ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
    ggml_backend_device device;
    ggml_backend backend;
    decltype(ggml_backend_i::graph_compute) compute;
    int submissions = 0;

    explicit mock_device(ggml_backend_t cpu)
        : device(*ggml_backend_get_device(cpu)), backend(*cpu), compute(cpu->iface.graph_compute) {
        buft.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
        device.context = this;
        device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        device.iface.get_buffer_type = [](ggml_backend_dev_t dev) {
            return &static_cast<mock_device *>(dev->context)->buft;
        };
        device.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t type) {
            return type == &static_cast<mock_device *>(dev->context)->buft;
        };
        backend.device = &device;
        backend.iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * graph) {
            auto & self = *static_cast<mock_device *>(b->device->context);
            ++self.submissions;
            return self.compute(b, graph);
        };
    }
};

struct file_weights {
    const std::string path = test_resources::temp_file("ssd-stream-refusal");
    std::vector<float> reference = std::vector<float>(width * rows, 2.0f);
    int fd = -1;

    file_weights() {
        try {
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char *>(reference.data()), bytes());
            file.close();
            GGML_ASSERT(file.good());
            ssd::platform::close_fd(test_resources::open_direct(path));
            fd = ssd::platform::open_buffered(path.c_str());
            GGML_ASSERT(fd >= 0);
        } catch (...) {
            test_resources::remove_file(path);
            throw;
        }
    }
    ~file_weights() {
        ssd::platform::close_fd(fd);
        test_resources::remove_file(path);
    }
    size_t bytes() const { return reference.size() * sizeof(float); }
};

struct observations {
    int placements = 0;
    ggml_backend_t placed_backend = nullptr;
    uint64_t bytes = 0;
    uint64_t calls = 0;
    size_t peak = 0;
};

const ggml_backend_sched_ssd_hooks reject_stream{
    2, sizeof(ggml_backend_sched_ssd_hooks),
    [](void *, const ggml_tensor * t) {
        return ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT;
    },
    [](void * user, ggml_backend_t backend, const ggml_tensor * const * src, ggml_tensor * const * copies, int count) {
        auto & observed = *static_cast<observations *>(user);
        ++observed.placements;
        observed.placed_backend = backend;
        GGML_ASSERT(count > 0 && ggml_nbytes(src[0]) > budget);
        // Simulate refusal after one destination binding has been written.
        copies[0]->data = src[0]->data;
        copies[0]->buffer = src[0]->buffer;
        return false;
    },
    [](void *, ggml_backend_t, int) {
        GGML_ABORT("a refused stream must never copy");
        return false;
    },
    [](void *, ggml_backend_t, int) {},
    [](void *, int) {},
    [](void *, ggml_backend_sched_ssd_copy_stats *) {},
    [](void *) {},
};

void record(ggml_log_level, const char * message, void * userdata) {
    auto & observed = *static_cast<observations *>(userdata);
    if (std::sscanf(message, "InferSSD SSD I/O {\"direct_read_calls\":%" SCNu64
            ",\"direct_read_bytes\":%" SCNu64, &observed.calls, &observed.bytes) != 2) {
        return;
    }
    const auto * peak = std::strstr(message, "\"peak_weight_bytes\":");
    GGML_ASSERT(peak && std::sscanf(peak, "\"peak_weight_bytes\":%zu", &observed.peak) == 1);
}

enum class variant {
    rejected, pipeline, two_devices, pinned_file_product,
    fixed_cpu_output, shared_cpu_output, pinned_incompatible_output, fixed_second_gpu_output
};

void verify(ggml_backend_t cpu, const file_weights & source, variant mode) {
    mock_device first(cpu), second(cpu);
    if (mode == variant::shared_cpu_output) {
        first.device.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t type) {
            return type == ggml_backend_cpu_buffer_type() || type == &static_cast<mock_device *>(dev->context)->buft;
        };
    }
    ggml_backend_t backends[] = { &first.backend, &second.backend, cpu };
    const bool two = mode == variant::two_devices;
    const bool second_output = mode == variant::fixed_second_gpu_output;
    if (!two && !second_output) { backends[1] = cpu; }
    const size_t n_backends = two || second_output ? 3 : 2;
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
        ggml_backend_sched_new(backends, nullptr, n_backends, 128, mode == variant::pipeline, true),
        ggml_backend_sched_free);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
    std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> store(
        ggml_ssd_weights_create(budget), ggml_ssd_weights_free);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> file(
        ggml_ssd_buffer_open(store.get(), source.path.c_str(), source.fd, 0, source.bytes()), ggml_backend_buffer_free);
    GGML_ASSERT(file && ggml_backend_tensor_alloc(file.get(), weight, ggml_backend_buffer_get_base(file.get())) == GGML_STATUS_SUCCESS);

    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 2);
    ggml_set_input(x);
    auto * y = ggml_mul_mat(ctx.get(), weight, x);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> destination(nullptr, ggml_backend_buffer_free);
    const bool fixed_cpu = mode == variant::fixed_cpu_output || mode == variant::pinned_incompatible_output;
    if (fixed_cpu || second_output || mode == variant::shared_cpu_output) {
        auto * buft = second_output ? &second.buft : ggml_backend_cpu_buffer_type();
        destination.reset(ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(y)));
        GGML_ASSERT(destination && ggml_backend_tensor_alloc(destination.get(), y,
            ggml_backend_buffer_get_base(destination.get())) == GGML_STATUS_SUCCESS);
    }
    auto * out = ggml_scale(ctx.get(), y, 2.0f);
    ggml_backend_sched_set_tensor_backend(sched.get(), out, &first.backend);
    ggml_tensor * x2 = nullptr;
    ggml_tensor * y2 = nullptr;
    if (two) {
        x2 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 2);
        ggml_set_input(x2);
        ggml_backend_sched_set_tensor_backend(sched.get(), x2, &second.backend);
        y2 = ggml_mul_mat(ctx.get(), weight, x2);
    }
    if (mode == variant::pinned_file_product || mode == variant::pinned_incompatible_output) {
        ggml_backend_sched_set_tensor_backend(sched.get(), y, &first.backend);
    }

    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, out);
    if (two) {
        ggml_set_output(out);
        ggml_build_forward_expand(graph, y2);
    }
    observations io;
    ggml_backend_sched_set_ssd_runtime(sched.get(), &reject_stream, &io);
    size_t sizes[3] = {};
    const bool prepared = ggml_backend_sched_prepare_graph(sched.get(), graph, sizes);
    GGML_ASSERT(first.submissions == 0 && second.submissions == 0);
    GGML_ASSERT(y->src[0] == weight);
    const int expected_placements = two || fixed_cpu || mode == variant::pipeline ? 0 : 1;
    GGML_ASSERT(io.placements == expected_placements);
    if (io.placements) { GGML_ASSERT(io.placed_backend == (second_output ? &second.backend : &first.backend)); }
    if (mode == variant::pinned_file_product || mode == variant::pinned_incompatible_output || second_output) {
        GGML_ASSERT(!prepared);
        return;
    }
    GGML_ASSERT(prepared);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), y) == cpu);
    GGML_ASSERT(!two || (ggml_backend_sched_get_tensor_backend(sched.get(), y2) == cpu && y2->src[0] == weight));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(), out) == &first.backend);
    GGML_ASSERT(ggml_backend_sched_reserve_prepared(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_alloc_prepared(sched.get(), graph));

    const std::vector<float> input(width * 2, 0.25f);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    if (two) { ggml_backend_tensor_set(x2, input.data(), 0, ggml_nbytes(x2)); }
    ggml_log_set(record, &io);
    const auto status = ggml_backend_sched_graph_compute(sched.get(), graph);
    ggml_log_set(nullptr, nullptr);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && first.submissions > 0 && second.submissions == 0);
    GGML_ASSERT(io.calls > 1 && io.bytes >= source.bytes() && io.peak > 0 && io.peak <= budget);
    std::vector<float> output(rows * 2);
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    GGML_ASSERT(std::all_of(output.begin(), output.end(), [](float v) { return v == width; }));
    if (two) {
        ggml_backend_tensor_get(y2, output.data(), 0, ggml_nbytes(y2));
        GGML_ASSERT(std::all_of(output.begin(), output.end(), [](float v) { return v == width / 2; }));
    }
    std::printf("mode=%d placements=%d direct_calls=%" PRIu64 " direct_bytes=%" PRIu64 " peak=%zu of %zu\n",
        int(mode), io.placements, io.calls, io.bytes, io.peak, budget);
}

// The runtime owns the real buffer lifecycle. The transport retains provisional
// pointers even when it refuses, so the allocator can verify drain-before-free.
struct transport_probe {
    bool reject_file = false;
    bool reject_clear = false;
    bool reject_binding = false;
    size_t allocations = 0, frees = 0, plans = 0, clears = 0, quiesces = 0, same_ring = 0;
    std::vector<ssd::gpu::stream_item> items;
    decltype(ggml_backend_buffer_i::free_buffer) free_native = nullptr;
};

const ssd::gpu::transport_v2 test_transport{
    ssd::gpu::transport_version, sizeof(ssd::gpu::transport_v2), sizeof(ssd::runtime_services), nullptr,
    [](void * p) noexcept {
        auto & probe = *static_cast<transport_probe *>(p);
        ++probe.quiesces;
        probe.items.clear();
    },
    nullptr,
    [](void * p, const ssd::gpu::stream_item * items, size_t n, uint64_t, uint64_t, void *) noexcept {
        auto & probe = *static_cast<transport_probe *>(p);
        if (!n) {
            ++probe.clears;
            if (probe.reject_clear) { return false; }
            probe.items.clear();
            return true;
        }
        ++probe.plans;
        if (!probe.items.empty() && probe.items.front().device == items[0].device) { ++probe.same_ring; }
        probe.items.assign(items, items + n);
        return !probe.reject_file || std::none_of(probe.items.begin(), probe.items.end(),
            [](const auto & item) { return item.require_file; });
    },
    nullptr, nullptr, nullptr, nullptr,
};

void verify_ring_lifecycle(ggml_backend_t cpu, const file_weights & source, ssd::host::context_client * host) {
    mock_device gpu(cpu);
    transport_probe state;
    gpu.buft.context = &state;
    gpu.buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t bytes) {
        auto & probe = *static_cast<transport_probe *>(type->context);
        ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_type()->iface.alloc_buffer(type, bytes);
        GGML_ASSERT(buffer);
        ++probe.allocations;
        probe.free_native = buffer->iface.free_buffer;
        buffer->iface.free_buffer = [](ggml_backend_buffer_t b) {
            auto & probe = *static_cast<transport_probe *>(b->buft->context);
            const auto begin = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(b));
            for (const auto & item : probe.items) {
                const auto address = reinterpret_cast<uintptr_t>(item.device);
                GGML_ASSERT(address < begin || address - begin >= ggml_backend_buffer_get_size(b));
            }
            ++probe.frees;
            probe.free_native(b);
        };
        buffer->iface.init_tensor = [](ggml_backend_buffer_t b, ggml_tensor *) {
            auto & probe = *static_cast<transport_probe *>(b->buft->context);
            if (probe.reject_binding) {
                probe.reject_binding = false;
                return GGML_STATUS_FAILED;
            }
            return GGML_STATUS_SUCCESS;
        };
        return buffer;
    };

    ssd::gpu::provider_v1 provider{};
    provider.transport = &test_transport;
    provider.device_ordinal = [](ggml_backend_t) { return 0; };
    provider.stream = [](ggml_backend_t backend) { return backend->device->context; };
    ssd::runtime_services services{};
    services.host = host;
    services.gpu = &provider;
    services.gpu_transport = &state;
    ssd::stream::runtime stream(services);
    stream.use_file_weights();

    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights_ctx(
        ggml_init({2 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto * weight = ggml_new_tensor_2d(weights_ctx.get(), GGML_TYPE_F32, width, rows);
    auto * ordinary = ggml_new_tensor_2d(weights_ctx.get(), GGML_TYPE_F32, width, 2);
    std::unique_ptr<ggml_ssd_weights, decltype(&ggml_ssd_weights_free)> store(
        ggml_ssd_weights_create(budget), ggml_ssd_weights_free);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> file(
        ggml_ssd_buffer_open(store.get(), source.path.c_str(), source.fd, 0, source.bytes()), ggml_backend_buffer_free);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> resident(
        ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(ordinary)), ggml_backend_buffer_free);
    GGML_ASSERT(file && resident);
    ggml_backend_buffer_set_usage(resident.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    GGML_ASSERT(ggml_backend_tensor_alloc(file.get(), weight, ggml_backend_buffer_get_base(file.get())) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_tensor_alloc(resident.get(), ordinary, ggml_backend_buffer_get_base(resident.get())) ==
                GGML_STATUS_SUCCESS);

    ggml_backend_t backends[] = { &gpu.backend, cpu };
    const auto place = [&](ssd::stream::runtime & runtime, bool with_file, bool with_resident, ggml_backend_t file_backend) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(8, false), nullptr, true}), ggml_free);
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 2);
        ggml_set_input(input);
        auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
        auto * file_product = with_file ? ggml_mul_mat(ctx.get(), weight, input) : nullptr;
        auto * ordinary_product = with_resident ? ggml_mul_mat(ctx.get(), ordinary, input) : nullptr;
        if (file_product) { ggml_build_forward_expand(graph, file_product); }
        if (ordinary_product) { ggml_build_forward_expand(graph, ordinary_product); }
        std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
            ggml_backend_sched_new(backends, nullptr, 2, 32, false, true), ggml_backend_sched_free);
        if (ordinary_product) { ggml_backend_sched_set_tensor_backend(sched.get(), ordinary_product, &gpu.backend); }
        runtime.attach(sched.get());
        size_t sizes[2] = {};
        GGML_ASSERT(ggml_backend_sched_prepare_graph(sched.get(), graph, sizes));
        GGML_ASSERT(!file_product || ggml_backend_sched_get_tensor_backend(sched.get(), file_product) == file_backend);
        GGML_ASSERT(!ordinary_product ||
            ggml_backend_sched_get_tensor_backend(sched.get(), ordinary_product) == &gpu.backend);
        GGML_ASSERT(gpu.submissions == 0);
    };

    state.reject_file = true;
    place(stream, true, false, cpu);
    GGML_ASSERT(state.plans == 1 && state.clears == 1 && state.allocations == state.frees && stream.ring_bytes() == 0);

    state.reject_file = false;
    place(stream, true, false, &gpu.backend);
    const auto allocated = state.allocations;
    place(stream, true, false, &gpu.backend);
    GGML_ASSERT(state.allocations == allocated && state.same_ring == 1 && stream.ring_bytes() >= source.bytes());
    state.reject_file = true;
    place(stream, true, false, cpu);
    GGML_ASSERT(state.same_ring == 2 && state.allocations == state.frees && state.items.empty() && stream.ring_bytes() == 0);

    place(stream, false, true, nullptr);
    const auto frees_before_growth = state.frees;
    place(stream, true, true, cpu);
    GGML_ASSERT(state.frees == frees_before_growth + 2 && state.allocations == state.frees + 1);
    GGML_ASSERT(state.items.size() == 1 && !state.items[0].require_file && stream.ring_bytes() == ggml_nbytes(ordinary));

    state.reject_binding = true;
    const auto plans_before_binding = state.plans;
    place(stream, true, true, cpu);
    GGML_ASSERT(state.plans == plans_before_binding + 1 && state.allocations == state.frees + 1);
    GGML_ASSERT(state.items.size() == 1 && !state.items[0].require_file);
    stream.release_ring();
    GGML_ASSERT(state.items.empty() && state.allocations == state.frees);

    state.reject_file = false;
    const auto clears_before_destruction = state.clears;
    {
        ssd::stream::runtime destructing(services);
        destructing.use_file_weights();
        place(destructing, true, false, &gpu.backend);
        GGML_ASSERT(state.allocations == state.frees + 1 && destructing.ring_bytes() >= source.bytes());
    }
    GGML_ASSERT(state.clears == clears_before_destruction + 1 && state.items.empty() && state.allocations == state.frees);

    place(stream, true, false, &gpu.backend);
    state.reject_clear = true;
    state.reject_file = true;
    place(stream, true, false, cpu);
    const auto plans_after_quiesce = state.plans;
    place(stream, true, false, cpu);
    GGML_ASSERT(state.plans == plans_after_quiesce && state.quiesces == 1 &&
                state.allocations == state.frees && stream.ring_bytes() == 0);
    std::printf("runtime stream rings: %zu allocated, %zu freed, %zu cleared, %zu quiesced\n",
        state.allocations, state.frees, state.clears, state.quiesces);
}

} // namespace

int main() {
    try {
        test_resources::io_ring();
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
        ggml_backend_cpu_set_n_threads(cpu.get(), 2);
        auto owner = std::make_shared<ssd::host::process_arbiter>();
        auto client = owner->make_client();
        GGML_ASSERT(client && client.value->configure({}));
        ssd::runtime_services services{};
        services.host = client.value.get();
        using attach_fn = bool (*)(ggml_backend_t, const ssd::runtime_services *);
        auto attach = reinterpret_cast<attach_fn>(ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(),
            "ggml_backend_cpu_set_ssd_runtime_services"));
        GGML_ASSERT(attach && attach(cpu.get(), &services));

        const file_weights source;
        verify(cpu.get(), source, variant::rejected);
        verify(cpu.get(), source, variant::pipeline);
        verify(cpu.get(), source, variant::two_devices);
        verify(cpu.get(), source, variant::pinned_file_product);
        verify(cpu.get(), source, variant::fixed_cpu_output);
        verify(cpu.get(), source, variant::shared_cpu_output);
        verify(cpu.get(), source, variant::pinned_incompatible_output);
        verify(cpu.get(), source, variant::fixed_second_gpu_output);
        verify_ring_lifecycle(cpu.get(), source, client.value.get());
        return 0;
    } catch (const std::exception & error) {
        return test_resources::report("SSD_STREAM_REFUSAL", error);
    }
}
