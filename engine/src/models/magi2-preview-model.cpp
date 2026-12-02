// SPDX-License-Identifier: Apache-2.0
#include "magi2-preview-model.h"

#if defined(LLAMA_SSD_STORE)
#include "llama-impl.h"
#include "ssd/options.h"
#include "ssd/resident-tensors.h"
#include "magi2-transformer.h"
#include "ssd/cpu-runtime.h"
#include "ggml-cpu/ssd/api.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cstring>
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

llama_magi2_preview_schema make_schema() {
    llama_magi2_preview_schema result;
    const auto add = [&](std::string name, const char * dtype, std::initializer_list<uint32_t> shape) {
        uint64_t bytes = std::string(dtype) == "F32" ? 4 : 2;
        for (auto n : shape) { bytes *= n; }
        result.resident_bytes += bytes;
        result.adapter_bytes += bytes;
        result.resident.push_back({std::move(name), shape, dtype});
    };
    for (int layer = 0; layer < layer_count; ++layer) {
        // Use the block builder's exact source declarations; the resident
        // loader must never maintain a second schema for these operators.
        auto block = llama_magi2::preview_block_parameter_specs(layer);
        uint64_t block_bytes = 0;
        for (auto & spec : block) {
            block_bytes += payload_bytes(spec.dtype.c_str(), spec.shape);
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

uint64_t device_tensor_bytes(const std::vector<ssd::store::safetensor_resident_tensor> & tensors,
        ggml_backend_buffer_type_t type) {
    uint64_t bytes = 0;
    const auto alignment = ggml_backend_buft_get_alignment(type);
    for (const auto & tensor : tensors) {
        bytes += GGML_PAD(payload_bytes(tensor.dtype.c_str(), tensor.shape), alignment);
    }
    return bytes;
}

} // namespace

const llama_magi2_preview_schema & llama_magi2_preview_tensor_schema() {
    static const auto schema = make_schema();
    return schema;
}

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
        return api->take_room(nullptr, &runtime.settings, &services, host_bytes, device_bytes, UINT64_MAX);
    };
    const auto note = [&] { if (services.host) { (void) services.host->note_known_memory_change(); } };
    const auto load = [&](const std::vector<ssd::store::safetensor_resident_tensor> & tensors,
            ggml_backend_buffer_type_t type, bool direct = false) {
        return llama_ssd_materialize_resident_set(*source_, tensors, type, reserve, note, direct);
    };
#ifdef _WIN32
    const bool can_stream = !host && std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
#else
    constexpr bool can_stream = false;
    (void) request_bytes;
#endif
    if (device_budget && !can_stream) {
        throw std::invalid_argument("MAGI-2 staged device budget requires Windows CUDA");
    }
    if (!device_budget) {
        try {
            resident_.push_back(load(schema.resident, resident_type));
            return;
        } catch (const llama_ssd_resident_allocation_error &) {
            if (!can_stream || !request_bytes) { throw; }
        }
    }
#ifdef _WIN32
    // Keep space for the directly staged block and its graph
    // scratch under the driver's real allocation cap. A logical VRAM reserve
    // relies on the same advertised free count that overstated it here.
    const auto workspace_bytes = 2 * schema.largest_block_bytes + request_bytes;
    if (device_budget && (workspace_bytes >= device_budget || schema.adapter_bytes > device_budget - workspace_bytes)) {
        throw std::runtime_error("MAGI-2 staged CUDA budget cannot hold the adapters and request workspace");
    }
    const auto resident_limit = device_budget ? device_budget - workspace_bytes : UINT64_MAX;
    auto room = reserve(0, workspace_bytes);
    if (!room) { throw std::runtime_error("MAGI-2 Windows CUDA graph workspace admission: " + room.error); }
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> workspace(
        ggml_backend_buft_alloc_buffer(resident_type, workspace_bytes), ggml_backend_buffer_free);
    if (!workspace) { throw std::runtime_error("MAGI-2 Windows CUDA graph workspace allocation failed"); }
    ggml_backend_buffer_clear(workspace.get(), 0);
    room.value.commit();
    note();
    std::vector<llama_ssd_admitted_tensor_set> groups;
    uint64_t retained_bytes = 0;
    const auto retain = [&](const std::vector<ssd::store::safetensor_resident_tensor> & tensors) {
        if (device_tensor_bytes(tensors, resident_type) > resident_limit - retained_bytes) { return false; }
        auto set = load(tensors, resident_type, true);
        const auto bytes = ggml_backend_buffer_get_size(set.buffer.get());
        if (bytes > resident_limit - retained_bytes) { return false; }
        retained_bytes += bytes;
        groups.push_back(std::move(set));
        return true;
    };
    if (!retain({schema.resident.begin() + schema.block_ends.back(), schema.resident.end()})) {
        throw std::runtime_error("MAGI-2 staged CUDA budget cannot hold the aligned adapter weights");
    }
    int32_t first_streamed = -1;
    for (int32_t layer = 0; layer < layer_count; ++layer) {
        try {
            if (retain(block_tensors(schema, layer))) { continue; }
        } catch (const llama_ssd_resident_allocation_error &) {
            // The driver's rejection arrives before this block's first SSD read.
        }
        first_streamed = layer;
        break;
    }
    workspace.reset();
    note();
    resident_ = std::move(groups);
    resident_type_ = resident_type;
    first_streamed_ = first_streamed;
    device_budget_ = device_budget;
    retained_device_bytes_ = retained_bytes;
    const auto streamed = first_streamed < 0 ? 0 : layer_count - first_streamed;
    LLAMA_LOG_INFO("MAGI-2 Windows CUDA resident placement: %d retained blocks, %d SSD-staged blocks, %.2f MiB reserved for staging and graphs\n",
        layer_count - streamed, streamed, workspace_bytes / 1048576.0);
#endif
}

bool llama_magi2_preview_model::materialized() const noexcept { return !resident_.empty(); }

llama_ssd_admitted_tensor_set llama_magi2_preview_model::stage_block(
        int32_t layer, llama_ssd_cpu_sink_runtime & runtime, uint64_t active_workspace) const {
    if (!streams_block(layer)) { return {}; }
    const auto & schema = llama_magi2_preview_tensor_schema();
    const auto tensors = block_tensors(schema, layer);
    if (!device_workspace_fits(active_workspace + device_tensor_bytes(tensors, resident_type_))) {
        throw std::runtime_error("MAGI-2 staged block and live graphs exceed the configured CUDA device budget");
    }
    return llama_ssd_materialize_resident_set(*source_, tensors, resident_type_,
        [&](uint64_t host_bytes, uint64_t device_bytes) { return runtime.take_room(host_bytes, device_bytes); },
        [&] { if (runtime.services.host) { (void) runtime.services.host->note_known_memory_change(); } }, true);
}

ggml_tensor * llama_magi2_preview_model::resident(const char * name) const noexcept {
    for (const auto & group : resident_) {
        if (auto * tensor = group.get(name)) { return tensor; }
    }
    return nullptr;
}
#endif // LLAMA_SSD_STORE
