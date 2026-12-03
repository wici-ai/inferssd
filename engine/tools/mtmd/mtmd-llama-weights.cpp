#include "mtmd-llama-weights.h"

#include "ggml-backend.h"
#include "ggml/src/ggml-ssd/platform/file.h"
#include "ggml/src/ggml-ssd/stream/cpu-weights.h"

#include <stdexcept>

mtmd_llama_weights::mtmd_llama_weights(const char * path) : shards(llama_gguf_open_shards(path, true)) {
    files.reserve(shards.size());
    for (size_t i = 0; i < shards.size(); ++i) {
        const auto & shard = shards[i];
        const int fd = ssd::platform::stream_fd(shard.file.get());
        uint64_t size;
        if (!ssd::platform::file_size(fd, size) || size > SIZE_MAX) {
            throw std::runtime_error("unable to determine projector length: " + shard.path);
        }
        files.push_back({shard.path.c_str(), size_t(size), fd});
        const size_t data = gguf_get_data_offset(shard.header.get());
        for (int64_t t = 0; t < gguf_get_n_tensors(shard.header.get()); ++t) {
            const char * name = gguf_get_tensor_name(shard.header.get(), t);
            const auto * source = ggml_get_tensor(shard.tensors.get(), name);
            const size_t offset = gguf_get_tensor_offset(shard.header.get(), t);
            if (!source || data > size || offset > size - data || ggml_nbytes(source) > size - data - offset) {
                throw std::runtime_error("invalid projector tensor: " + shard.path + ": " + name);
            }
            if (!extents.emplace(name, extent{source, i, data + offset}).second) {
                throw std::runtime_error(std::string("duplicate projector tensor: ") + name);
            }
        }
    }
}

const gguf_context * mtmd_llama_weights::metadata() const {
    return shards.front().header.get();
}

const ggml_tensor * mtmd_llama_weights::tensor(const std::string & name) const {
    const auto it = extents.find(name);
    return it == extents.end() ? nullptr : it->second.tensor;
}

bool mtmd_llama_weights::is_stack_tensor(const std::string & local_name) {
    return local_name.rfind("blk.", 0) == 0 || local_name.rfind("output_norm.", 0) == 0;
}

llama_model * mtmd_llama_weights::load(gguf_context * model, const std::string & prefix, size_t n_tensors,
        llama_model_params placement, ggml_ssd_weights * weights) {
    selected.clear();
    for (auto it = extents.lower_bound(prefix); it != extents.end() && it->first.rfind(prefix, 0) == 0; ++it) {
        auto copy = *it->second.tensor;
        const std::string name = it->first.substr(prefix.size());
        if (!is_stack_tensor(name)) {
            continue;
        }
        ggml_set_name(&copy, name.c_str());
        gguf_add_tensor(model, &copy);
        selected.emplace(name, it->second);
    }
    if (selected.size() != n_tensors) {
        throw std::runtime_error("unexpected tensor count for projector stack " + prefix);
    }

    placement.use_mmap = false;
    placement.ssd_weight_budget = weights ? ggml_ssd_weights_budget(weights) : 0;
    llama_model * result;
    if (weights) {
        const llama_model_ssd_index indexed{files.data(), files.size(), locate, this, weights};
        result = llama_model_init_from_user_ssd_index(model, read, this, placement, indexed);
    } else {
        result = llama_model_init_from_user(model, read, this, placement);
    }
    if (!result) {
        throw std::runtime_error("unable to initialize projector stack " + prefix);
    }
    return result;
}

bool mtmd_llama_weights::locate(const ggml_tensor * tensor, void * userdata, size_t * file, size_t * offset) {
    const auto & self = *static_cast<mtmd_llama_weights *>(userdata);
    const auto it = self.selected.find(tensor->name);
    if (it == self.selected.end()) {
        return false;
    }
    if (ggml_nbytes(it->second.tensor) != ggml_nbytes(tensor)) {
        throw std::runtime_error(std::string("wrong projector stack tensor size: ") + tensor->name);
    }
    *file = it->second.file;
    *offset = it->second.offset;
    return true;
}

void mtmd_llama_weights::read(ggml_tensor * tensor, void * userdata) {
    const auto & self = *static_cast<mtmd_llama_weights *>(userdata);
    const size_t bytes = ggml_nbytes(tensor);
    size_t file = 0, offset = 0;
    if (locate(tensor, userdata, &file, &offset)) {
        std::vector<uint8_t> data(bytes);
        if (!ssd::platform::pread_exact(self.files[file].indexed_fd, data.data(), bytes, offset)) {
            throw std::runtime_error(std::string("unable to read projector stack tensor: ") + tensor->name);
        }
        ggml_backend_tensor_set(tensor, data.data(), 0, bytes);
        return;
    }

    // These stacks consume embedding rows and return hidden states.
    const std::string name = tensor->name;
    const auto ends_with = [&name](const std::string & suffix) {
        return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    const bool unit = ends_with(".scale") || ends_with(".input_scale") || name == "rope_freqs.weight";
    const bool bias = ends_with(".bias");
    if (tensor->type != GGML_TYPE_F32 || (!unit && !bias && name != "cls.output.weight" && name != "token_embd.weight" && name != "output.weight")) {
        throw std::runtime_error("projector stack is missing tensor " + name);
    }
    if (unit) {
        const std::vector<float> ones(ggml_nelements(tensor), 1.0f);
        ggml_backend_tensor_set(tensor, ones.data(), 0, bytes);
    } else {
        ggml_backend_tensor_memset(tensor, 0, 0, bytes);
    }
}
