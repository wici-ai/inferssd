// SPDX-License-Identifier: Apache-2.0
#include "magi2-preview-model.h"
// The CPU file buffer and GPU transport share the source index but own distinct read lifetimes.
#include "ggml-ssd/stream/cpu-weights.h"

#if defined(LLAMA_SSD_STORE)
#include "llama-impl.h"
#include "ssd/options.h"
#include "ssd/dense-homes.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/platform/file.h"
#include "ssd/resident-tensors.h"
#include "magi2-transformer.h"
#include "ssd/cpu-runtime.h"
#include "ggml-cpu/ssd/api.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {
constexpr uint32_t width = llama_magi2::preview_hidden;
constexpr int layer_count = llama_magi2::preview_layers, routed_first = 2, routed_end = layer_count - 2;

uint64_t payload_bytes(const char * dtype, const std::vector<uint32_t> & shape) {
    uint64_t bytes = std::strcmp(dtype, "F32") == 0 ? 4 : 2;
    for (uint32_t n : shape) { bytes *= n; }
    return bytes;
}

bool streams_matrix(const ssd::store::safetensor_resident_tensor & spec) {
    // The block declaration uses BF16 matrices for the standard matmuls. The
    // fused hyper-connection parameters, router weights and norms stay resident.
    return spec.dtype == "BF16" && spec.shape.size() == 2;
}

llama_magi2_preview_schema make_schema() {
    llama_magi2_preview_schema result;
    const auto add = [&](std::string name, const char * dtype, std::initializer_list<uint32_t> shape) {
        uint64_t bytes = std::string(dtype) == "F32" ? 4 : 2;
        for (auto n : shape) { bytes *= n; }
        result.resident_bytes += bytes;
        result.adapter_bytes += bytes;
        result.always_resident_bytes += bytes;
        result.resident.push_back({std::move(name), shape, dtype});
    };
    for (int layer = 0; layer < layer_count; ++layer) {
        // Use the block builder's exact source declarations; the resident
        // loader must never maintain a second schema for these operators.
        auto block = llama_magi2::preview_block_parameter_specs(layer);
        uint64_t block_bytes = 0;
        for (auto & spec : block) {
            const auto bytes = payload_bytes(spec.dtype.c_str(), spec.shape);
            block_bytes += bytes;
            if (streams_matrix(spec)) {
                result.largest_streamed_matrix_bytes = std::max(result.largest_streamed_matrix_bytes, bytes);
            } else {
                result.always_resident_bytes += bytes;
            }
            result.resident.push_back(std::move(spec));
        }
        result.resident_bytes += block_bytes;
        result.largest_block_bytes = std::max(result.largest_block_bytes, block_bytes);
        result.block_ends.push_back(result.resident.size());
        auto experts = llama_magi2::preview_block_expert_specs(layer);
        if (experts.empty()) { continue; }
        // Runtime ABI is UP, GATE, DOWN, independent of checkpoint order.
        const auto stem = "block.layers." + std::to_string(layer) + ".mlp.moe_mlp.";
        for (const char * role : {"W_up", "W_gate", "W_down"}) {
            const auto it = std::find_if(experts.begin(), experts.end(),
                [&](const auto & spec) { return spec.name == stem + role; });
            if (it == experts.end()) { throw std::runtime_error("MAGI-2 missing block expert declaration"); }
            result.experts.push_back(std::move(*it));
        }
    }
    for (const auto & modality : {std::pair<const char *, uint32_t>{"video", 48},
            {"audio", 64}, {"text", 5120}}) {
        const auto p = "pre_adapter." + std::string(modality.first) + "_embedder";
        add(p + ".weight", "F32", {4 * width, modality.second});
        add(p + ".bias", "F32", {4 * width});
    }
    add("pre_adapter.rope.bands", "F32", {16});
    for (const auto & modality : {std::pair<const char *, uint32_t>{"video", 48}, {"audio", 64}}) {
        add("post_adapter.final_linear_" + std::string(modality.first) + ".weight", "F32", {modality.second, 4 * width});
        add("post_adapter.final_norm_" + std::string(modality.first) + ".weight", "F32", {4 * width});
    }
    return result;
}

ggml_context * metadata_context(size_t n) {
    auto * ctx = ggml_init({ggml_tensor_overhead() * (n + 1), nullptr, true});
    if (!ctx) { throw std::runtime_error("MAGI-2 tensor metadata allocation failed"); }
    return ctx;
}

std::vector<ssd::store::safetensor_resident_tensor> block_tensors(
        const llama_magi2_preview_schema & schema, int32_t layer) {
    const size_t first = layer == 0 ? 0 : schema.block_ends.at(size_t(layer - 1));
    const size_t end = schema.block_ends.at(size_t(layer));
    return {schema.resident.begin() + first, schema.resident.begin() + end};
}


} // namespace

const llama_magi2_preview_schema & llama_magi2_preview_tensor_schema() {
    static const auto schema = make_schema();
    return schema;
}

size_t llama_magi2_preview_resident_bytes(ggml_backend_buffer_type_t buft, bool mandatory_only) {
    const auto & schema = llama_magi2_preview_tensor_schema();
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(metadata_context(schema.resident.size()), ggml_free);
    for (const auto & tensor : schema.resident) {
        if (!mandatory_only || !streams_matrix(tensor)) {
            llama_ssd_resident_tensor_metadata(ctx.get(), tensor);
        }
    }
    return ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
}

size_t llama_magi2_preview_cpu_weight_budget(const ssd::host::room & room, uint64_t resident_request,
        uint64_t matrix_bytes) {
    const uint64_t minimum = ggml_ssd_weights_minimum_budget();
    const uint64_t available = room.system || room.cgroup != ssd::host::room_unreadable ? room.surplus() : 0;
    const uint64_t optional = available - std::min(available, resident_request);
    const uint64_t maximum = std::min<uint64_t>(SIZE_MAX, ssd::host::add(matrix_bytes, minimum));
    return size_t(std::clamp(optional, minimum, maximum));
}

uint64_t llama_magi2_preview_stream_workspace(uint64_t request_bytes, unsigned ring_weights) {
    const auto & schema = llama_magi2_preview_tensor_schema();
    const auto matrix = schema.largest_streamed_matrix_bytes;
    const auto ring_workspace = ssd::stream::runtime::ring_bytes_for(matrix, ring_weights) + matrix;
    return schema.largest_block_bytes + ring_workspace + request_bytes;
}

unsigned llama_magi2_preview_ring_weights(uint64_t device_budget, uint64_t mandatory_bytes, uint64_t request_bytes) {
    constexpr unsigned preferred = ssd::stream::runtime::default_ring_weights;
    if (!device_budget) { return preferred; }
    if (device_budget < mandatory_bytes) { return 0; }
    for (unsigned weights = preferred; weights > 0; weights /= 2) {
        if (llama_magi2_preview_stream_workspace(request_bytes, weights) <= device_budget - mandatory_bytes) {
            return weights;
        }
    }
    return 0;
}

struct llama_magi2_preview_model::mapped_shard {
    mapped_shard(int buffered, int direct, size_t bytes, bool require_direct)
        : direct(direct), bytes(bytes), base(ssd::platform::map_readonly(buffered, bytes)),
          buffer(base ? ggml_backend_cpu_buffer_from_ptr(base, bytes) : nullptr, ggml_backend_buffer_free) {
        if (buffer) {
            ggml_backend_buffer_set_usage(buffer.get(), require_direct ?
                GGML_BACKEND_BUFFER_USAGE_SSD_WEIGHT : GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
    }
    ~mapped_shard() {
        buffer.reset();
        if (base) { (void) ssd::platform::unmap_view(base, bytes); }
    }
    const int direct;
    const size_t bytes;
    void * const base;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer;
};

llama_magi2_preview_model::llama_magi2_preview_model()
    : expert_ctx_(nullptr, ggml_free) {}
llama_magi2_preview_model::~llama_magi2_preview_model() = default;

std::unique_ptr<llama_magi2_preview_model> llama_magi2_preview_model::open(const std::string & manifest) {
    const auto & schema = llama_magi2_preview_tensor_schema();
    auto opened = ssd::store::source_index::open_safetensors(manifest, schema.experts, schema.resident,
            /*allow_nvfp4=*/true);
    if (!opened) { throw std::runtime_error("MAGI-2 Preview model source: " + opened.error); }

    auto model = std::unique_ptr<llama_magi2_preview_model>(new llama_magi2_preview_model());
    model->manifest_ = manifest;
    model->source_ = std::move(opened.value);
    model->expert_ctx_.reset(metadata_context(schema.experts.size()));
    for (int layer = routed_first; layer < routed_end; ++layer) {
        ssd::store::expert_layout::routed_layer record{layer, {}, (1u << SSD_EXPERT_ROLES) - 1u};
        for (int role = 0; role < SSD_EXPERT_ROLES; ++role) {
            const auto & spec = schema.experts[size_t(layer - routed_first) * SSD_EXPERT_ROLES + size_t(role)];
            if (spec.name.size() >= GGML_MAX_NAME) { throw std::runtime_error("MAGI-2 expert tensor name too long"); }
            // Logical ggml geometry, not raw Safetensors orientation. All roles
            // declare output-inner original storage in the shared expert layout.
            auto * tensor = ggml_new_tensor_3d(model->expert_ctx_.get(), GGML_TYPE_BF16,
                    spec.first, spec.second, spec.experts);
            record.role[role] = ggml_set_name(tensor, spec.name.c_str());
        }
        model->routed_.push_back(record);
    }
    return model;
}

std::unique_ptr<llama_ssd_context> llama_magi2_preview_model::make_runtime(const llama_ssd_options & options) const {
    return std::make_unique<llama_ssd_context>(options, source_, manifest_);
}

void llama_magi2_preview_model::bind_experts(llama_ssd_context & runtime, llama_ssd_executor_group & group,
        uint64_t epoch) const {
    if (runtime.source_owner.get() != source_.get() || !group.executors.empty() ||
            !runtime.additional_devices.empty()) {
        throw std::runtime_error("MAGI-2 Preview needs one context-owned expert group and source");
    }
    group.add(epoch, routed_, runtime.settings, runtime.services, runtime.sources);
}

void llama_magi2_preview_model::bind_cpu_matrix_extents(size_t budget, ssd::host::context_client & host) {
    const auto & schema = llama_magi2_preview_tensor_schema();
    auto weights = std::shared_ptr<ggml_ssd_weights>(ggml_ssd_weights_create(budget), ggml_ssd_weights_free);
    if (!weights) { throw std::runtime_error("cannot create the MAGI-2 CPU SSD weight reader"); }
    std::map<int, ggml_backend_buffer_t> opened;
    uint64_t streamed_bytes = 0;
    for (const auto & spec : schema.resident) {
        if (!streams_matrix(spec)) { continue; }
        auto * tensor = llama_ssd_resident_tensor_metadata(streamed_ctx_.get(), spec);
        const size_t bytes = ggml_nbytes(tensor);
        int buffered = -1, direct = -1;
        uint64_t offset = 0;
        if (!source_->resident_file_extent(spec.name.c_str(), bytes, buffered, direct, offset)) {
            throw std::runtime_error("missing verified MAGI-2 CPU matrix extent: " + spec.name);
        }
        auto & buffer = opened[direct];
        if (!buffer) {
            uint64_t extent = 0;
            if (!ssd::platform::file_size(buffered, extent) || !extent || extent > SIZE_MAX) {
                throw std::runtime_error("invalid size of a verified MAGI-2 CPU shard");
            }
            buffer = ggml_ssd_buffer_from_direct(weights.get(), direct, 0, size_t(extent));
            if (!buffer) { throw std::runtime_error("cannot open the verified MAGI-2 CPU SSD weight buffer"); }
            cpu_weight_buffers_.emplace_back(buffer, ggml_backend_buffer_free);
        }
        const size_t extent = ggml_backend_buffer_get_size(buffer);
        if (offset > extent || bytes > extent - offset || ggml_backend_tensor_alloc(buffer, tensor,
                static_cast<char *>(ggml_backend_buffer_get_base(buffer)) + offset) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("invalid direct MAGI-2 CPU SSD matrix extent: " + spec.name);
        }
        streamed_bytes += bytes;
    }
    const auto reclaim = host.set_file_weight_reclaimer([file = std::weak_ptr<ggml_ssd_weights>(weights)](uint64_t bytes) {
        if (auto active = file.lock()) { ggml_ssd_weights_reclaim(active.get(), bytes); }
    });
    if (!reclaim) { throw std::runtime_error(reclaim.error); }
    cpu_weights_ = std::move(weights);
    LLAMA_LOG_INFO("MAGI-2 native CPU dense SSD placement: %llu matrix bytes, %zu-byte reader budget\n",
        (unsigned long long) streamed_bytes, budget);
}

void llama_magi2_preview_model::materialize(llama_ssd_context & runtime, ggml_backend_t cpu,
        ggml_backend_buffer_type_t resident_type, uint64_t device_budget, uint64_t request_bytes) {
    if (materialized() || runtime.source_owner.get() != source_.get() || !cpu || !resident_type) {
        throw std::runtime_error("MAGI-2 materialization needs its model's native SSD context and one resident buffer type");
    }
    const auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    const auto get = reinterpret_cast<ssd::cpu::get_api_v2>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_cpu_ssd_api_v2"));
    const auto * api = get ? get() : nullptr;
    if (!ssd::cpu::valid(api)) { throw std::runtime_error("MAGI-2 needs the shared CPU SSD admission API"); }

    const auto & schema = llama_magi2_preview_tensor_schema();
    const bool host = ggml_backend_buft_is_host(resident_type);
    auto * dev = ggml_backend_buft_get_device(resident_type);
    const auto & services = runtime.services_for(dev);
    if (!host && (!dev || !services.gpu)) {
        throw std::runtime_error("attach the resident GPU to the native SSD context before MAGI-2 materialization");
    }
    const auto reserve = [&](uint64_t host_bytes, uint64_t device_bytes) {
        auto room = api->take_room(nullptr, &runtime.settings, &services, host_bytes, device_bytes, UINT64_MAX);
        if (!room) {
            const auto & observed = room.value.observation();
            LLAMA_LOG_INFO("MAGI-2 resident admission: %llu host bytes, %llu device bytes, %llu available system bytes, "
                    "%llu bytes short of the allocation limit\n", (unsigned long long) host_bytes,
                    (unsigned long long) device_bytes, (unsigned long long) observed.available,
                    (unsigned long long) observed.limits_shortage);
        }
        return room;
    };
    const auto note = [&] { if (services.host) { (void) services.host->note_known_memory_change(); } };
    const auto load = [&](const std::vector<ssd::store::safetensor_resident_tensor> & tensors) {
        return llama_ssd_materialize_resident_set(*source_, tensors, resident_type, reserve, note);
    };
    const bool can_stream = !host && services.gpu_transport && llama_ssd_device_streams(dev);
    if (device_budget && !can_stream) {
        throw std::invalid_argument("MAGI-2 device streaming requires a native dense weight transport");
    }
    if (!host && !can_stream) {
        resident_.push_back(load(schema.resident));
        return;
    }

    std::vector<ssd::store::safetensor_resident_tensor> always_resident;
    for (const auto & spec : schema.resident) {
        if (!streams_matrix(spec)) { always_resident.push_back(spec); }
    }
    size_t cpu_budget = 0;
    if (host) {
        if (!services.host || !api->attach_services(cpu, &services)) {
            throw std::runtime_error("cannot attach MAGI-2 CPU SSD host admission");
        }
        if (!api->cache_make_room(nullptr, &runtime.settings, &services, 0, 0)) {
            throw std::runtime_error("cannot configure MAGI-2 CPU host admission");
        }
        const auto current = services.host->measure(0, true);
        const uint64_t resident_request = ssd::host::add(llama_magi2_preview_resident_bytes(resident_type, true), request_bytes);
        // File-backed matrices allocate only on execution, when the request graph
        // and expert scratch already hold their tickets. Optional cache entries
        // remain reclaimable even when the whole set would fit at session open.
        cpu_budget = llama_magi2_preview_cpu_weight_budget(current ? current.value : ssd::host::room{},
            resident_request, schema.resident_bytes - schema.always_resident_bytes);
    }
    auto auxiliary = load(always_resident);
    const auto auxiliary_bytes = ggml_backend_buffer_get_size(auxiliary.buffer.get());
    if (device_budget && (auxiliary_bytes >= device_budget || request_bytes > device_budget - auxiliary_bytes)) {
        throw std::runtime_error("MAGI-2 device budget cannot hold the aligned resident parameters and request tensors");
    }
    // Direct native callers can probe a smaller budget than the catalog's
    // conservative floor. The real scheduler still has to admit a full graph.
    const unsigned ring_weights = std::max(1u,
        llama_magi2_preview_ring_weights(device_budget, auxiliary_bytes, request_bytes));

    streamed_ctx_.reset(metadata_context(schema.resident.size() - always_resident.size()));
    if (host) {
        bind_cpu_matrix_extents(cpu_budget, *services.host);
        resident_.push_back(std::move(auxiliary));
        return;
    }
    dense_homes_ = std::make_unique<llama_dense_homes>();
    using shared_dense = bool (*)(ggml_backend_dev_t);
    const auto shared = reinterpret_cast<shared_dense>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_ssd_dev_shared_dense"));
    const bool require_direct = shared && shared(dev);
    if (require_direct) {
        dense_homes_->set_resident_loader([source = source_](ggml_tensor * tensor) {
            const size_t bytes = ggml_nbytes(tensor);
            int buffered = -1, direct = -1;
            uint64_t offset = 0;
            return source->resident_file_extent(ggml_get_name(tensor), bytes, buffered, direct, offset) &&
                ssd::platform::pread_exact(direct, tensor->data, bytes, offset);
        });
    }
    layer_matrices_.resize(layer_count, nullptr);
    std::map<int, mapped_shard *> opened;
    for (int32_t layer = 0; layer < layer_count; ++layer) {
        for (const auto & spec : block_tensors(schema, layer)) {
            if (!streams_matrix(spec)) { continue; }
            auto * tensor = llama_ssd_resident_tensor_metadata(streamed_ctx_.get(), spec);
            const size_t bytes = ggml_nbytes(tensor);
            uint64_t offset = 0;
            int buffered = -1, direct = -1;
            if (!source_->resident_file_extent(spec.name.c_str(), bytes, buffered, direct, offset)) {
                throw std::runtime_error("missing verified MAGI-2 matrix extent: " + spec.name);
            }
            auto found = opened.find(direct);
            if (found == opened.end()) {
                uint64_t length = 0;
                if (!ssd::platform::file_size(buffered, length) || !length || length > SIZE_MAX) {
                    throw std::runtime_error("invalid size of a verified MAGI-2 shard");
                }
                auto shard = std::make_unique<mapped_shard>(buffered, direct, length, require_direct);
                if (!shard->buffer) { throw std::runtime_error("cannot map verified MAGI-2 shard"); }
                found = opened.emplace(direct, shard.get()).first;
                mapped_shards_.push_back(std::move(shard));
            }
            auto * shard = found->second;
            if (offset > shard->bytes || bytes > shard->bytes - offset ||
                    ggml_backend_tensor_alloc(shard->buffer.get(), tensor,
                        static_cast<char *>(shard->base) + offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("invalid mapped MAGI-2 matrix extent: " + spec.name);
            }
            dense_homes_->add(layer, dev, tensor);
            layer_matrices_[layer] = tensor;
        }
    }
    dense_homes_->finish();

    std::vector<ssd::gpu::stream_file> files;
    files.reserve(mapped_shards_.size());
    for (const auto & shard : mapped_shards_) {
        const int fd = ssd::platform::duplicate_fd(shard->direct);
        if (fd < 0) {
            for (const auto & file : files) { ssd::platform::close_fd(file.fd); }
            throw std::runtime_error("cannot retain verified MAGI-2 shard for the shared direct transport");
        }
        files.push_back({shard->base, shard->bytes, fd});
    }
    if (!runtime.stream.stream_files(files.data(), files.size())) {
        throw std::runtime_error("cannot register MAGI-2 file extents with the shared dense transport");
    }
    runtime.stream.set_repeat_graphs(false);
    runtime.stream.set_ring_weights(ring_weights);
    if (require_direct) { runtime.stream.use_file_weights(); }
    stream_ = &runtime.stream;
    if (services.gpu->device_is_unified(services.gpu_device)) { shared_dense_room_ = services.host; }
    resident_.push_back(std::move(auxiliary));
    device_budget_ = device_budget;
    retained_device_bytes_ = auxiliary_bytes;
}

uint64_t llama_magi2_preview_model::dense_ring_requirement() const {
    if (!dense_homes_ || !stream_) { return 0; }
    // The measured graph templates have established the largest live ring.
    // If it was released during a retry, price the selected width until its next reservation.
    if (const auto allocated = stream_->ring_bytes()) { return allocated; }
    const auto buft = ggml_backend_dev_buffer_type(dense_homes_->device());
    const auto alignment = ggml_backend_buft_get_alignment(buft);
    const auto matrix = (dense_homes_->largest() + alignment - 1) / alignment * alignment;
    return std::min(llama_magi2_preview_tensor_schema().largest_block_bytes,
        ssd::stream::runtime::ring_bytes_for(matrix, stream_->ring_weights()));
}

void llama_magi2_preview_model::hold_dense(uint64_t workspace, uint64_t pending_device, uint64_t pending_host,
        const ssd::runtime_services & services) {
    if (!needs_dense_placement()) { return; }
    if (!device_workspace_fits(workspace)) {
        throw std::runtime_error("MAGI-2 graph cannot fit the configured device budget");
    }
    auto * dev = dense_homes_->device();
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    const auto future_device = ssd::host::add(pending_device, services.gpu_reserve_bytes);
    const auto future_commit = ssd::host::add(future_device, pending_host);
    const auto commit = dense_homes_->commit_request(services.host, future_commit,
        dense_ring_requirement(), stream_ring_bytes());
    uint64_t room = free > future_device ? free - future_device : 0;
    if (device_budget_) { room = std::min(room, device_budget_ - retained_device_bytes_ - workspace); }
    ssd::host::allocation_ticket deferred_pass;
    if (shared_dense_room_ && (pending_device || pending_host)) {
        // Hold both parts of the future pass in the shared host ledger while
        // every optional layer asks for room. The provider will obtain its own
        // ticket when the buffers are actually allocated.
        auto reservation = shared_dense_room_->take(pending_host, pending_device, ssd::host::requester::pass);
        if (reservation) { deferred_pass = std::move(reservation.value); }
        else { room = 0; }
    }
    retained_device_bytes_ += dense_homes_->hold(size_t(room), nullptr, shared_dense_room_, commit);
    dense_placed_ = true;
    LLAMA_LOG_INFO("MAGI-2 shared dense placement on %s: %.2f MiB resident, %.2f MiB streamed\n",
        ggml_backend_dev_name(dev), retained_device_bytes_ / 1048576.0, dense_homes_->streamed_bytes() / 1048576.0);
}

size_t llama_magi2_preview_model::give_back_dense(size_t bytes) {
    if (!dense_placed_) { return 0; }
    const size_t released = dense_homes_->give_back(bytes);
    retained_device_bytes_ -= released;
    return released;
}

llama_magi2_preview_model::commit_reclaim llama_magi2_preview_model::reclaim_dense_commit(
        const ssd::runtime_services & services) {
    if (!dense_homes_) { return {}; }
    const auto request = dense_homes_->commit_request(services.host, services.gpu_reserve_bytes,
        dense_ring_requirement(), stream_ring_bytes());
    const auto room = dense_homes_->commit_room(request);
    if (!room || !room->shortage) { return {}; }
    return {room->shortage, give_back_dense(size_t(std::min<uint64_t>(room->shortage, SIZE_MAX)))};
}

bool llama_magi2_preview_model::materialized() const noexcept { return !resident_.empty(); }

bool llama_magi2_preview_model::streams_block(int32_t layer) const noexcept {
    if (layer < 0 || size_t(layer) >= layer_matrices_.size()) { return false; }
    const auto * matrix = layer_matrices_[layer];
    return matrix && ggml_backend_buffer_is_host(matrix->buffer);
}

bool llama_magi2_preview_model::is_streamed_weight(const ggml_tensor * tensor) const noexcept {
    if (!tensor) { return false; }
    const auto * base = tensor->view_src ? tensor->view_src : tensor;
    return streamed_ctx_ && base->buffer && ggml_backend_buffer_is_host(base->buffer) &&
        ggml_get_tensor(streamed_ctx_.get(), ggml_get_name(base)) == base;
}

size_t llama_magi2_preview_model::pin_dense(ssd::host::context_client * host) {
    return dense_homes_ && host && !shared_dense_room_ ? dense_homes_->pin_available(*host) : 0;
}

unsigned llama_magi2_preview_model::stream_ring_weights() const noexcept {
    return stream_ ? stream_->ring_weights() : 0;
}

uint64_t llama_magi2_preview_model::stream_ring_bytes() const noexcept {
    return stream_ ? stream_->ring_bytes() : 0;
}

uint64_t llama_magi2_preview_model::release_stream_ring() noexcept {
    const uint64_t released = stream_ring_bytes();
    if (released) { stream_->release_ring(); }
    return released;
}

bool llama_magi2_preview_model::shrink_stream_ring() noexcept {
    const unsigned weights = stream_ring_weights();
    if (weights <= 1) { return false; }
    stream_->set_ring_weights(weights / 2);
    return true;
}

void llama_magi2_preview_model::set_dense_reserve_only(bool enabled) noexcept {
    if (stream_) { stream_->set_reserve_only(enabled); }
}

ssd::gpu::stream_totals llama_magi2_preview_model::copy_sources() const noexcept {
    return stream_ ? stream_->copy_sources() : ssd::gpu::stream_totals{};
}

ggml_tensor * llama_magi2_preview_model::resident(const char * name) const noexcept {
    for (const auto & group : resident_) {
        if (auto * tensor = group.get(name)) { return tensor; }
    }
    return streamed_ctx_ ? ggml_get_tensor(streamed_ctx_.get(), name) : nullptr;
}
#endif // LLAMA_SSD_STORE
