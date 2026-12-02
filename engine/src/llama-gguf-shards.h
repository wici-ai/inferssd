// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// GGUF sidecars use the same numbered paths as the backbone. Only the first
// shard has to carry the model metadata, even if another shard opens the set.
struct llama_gguf_shard {
    std::string path;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file;
    gguf_context_ptr header;
    ggml_context_ptr tensors;

    llama_gguf_shard(std::string path, bool tensor_metadata)
        : path(std::move(path)), file(ggml_fopen(this->path.c_str(), "rb"), std::fclose) {
        ggml_context * meta = nullptr;
        if (file) {
            header.reset(gguf_init_from_file_ptr(file.get(), {true, tensor_metadata ? &meta : nullptr}));
            tensors.reset(meta);
        }
        if (!header) {
            throw std::runtime_error("cannot read GGUF header: " + this->path);
        }
    }

    uint16_t split_key(const char * key, uint16_t absent) const {
        const auto id = gguf_find_key(header.get(), key);
        if (id < 0) {
            return absent;
        }
        if (gguf_get_kv_type(header.get(), id) != GGUF_TYPE_UINT16) {
            throw std::runtime_error(std::string("invalid GGUF ") + key + ": " + path);
        }
        return gguf_get_val_u16(header.get(), id);
    }

    int32_t declared_tensors() const {
        const auto id = gguf_find_key(header.get(), "split.tensors.count");
        if (id < 0 || gguf_get_kv_type(header.get(), id) != GGUF_TYPE_INT32) {
            throw std::runtime_error("invalid GGUF split.tensors.count: " + path);
        }
        return gguf_get_val_i32(header.get(), id);
    }
};

inline std::vector<llama_gguf_shard> llama_gguf_open_shards(const std::string & path, bool tensor_metadata) {
    llama_gguf_shard supplied(path, tensor_metadata);
    const auto count = supplied.split_key("split.count", 0);
    const auto index = supplied.split_key("split.no", count > 1 ? UINT16_MAX : 0);
    std::vector<llama_gguf_shard> shards;
    if (count <= 1 && index == 0) {
        shards.push_back(std::move(supplied));
        return shards;
    }
    std::vector<char> name(path.size() + 1);
    if (index >= count || !llama_split_prefix(name.data(), name.size(), path.c_str(), index, count)) {
        throw std::runtime_error("invalid GGUF shard path or index: " + path);
    }
    const std::string prefix(name.data());
    shards.reserve(count);
    for (uint16_t i = 0; i < count; ++i) {
        if (i == index) {
            shards.push_back(std::move(supplied));
        } else {
            if (!llama_split_path(name.data(), name.size(), prefix.c_str(), i, count)) {
                throw std::runtime_error("cannot form GGUF shard path: " + path);
            }
            shards.emplace_back(name.data(), tensor_metadata);
        }
    }
    int64_t total = 0;
    const auto declared = shards.front().declared_tensors();
    for (size_t i = 0; i < shards.size(); ++i) {
        const auto & shard = shards[i];
        const auto n_tensors = gguf_get_n_tensors(shard.header.get());
        if (shard.split_key("split.count", 0) != count || shard.split_key("split.no", UINT16_MAX) != i ||
                shard.declared_tensors() != declared || n_tensors > declared - total) {
            throw std::runtime_error("inconsistent GGUF shard metadata: " + shard.path);
        }
        total += n_tensors;
    }
    if (total != declared) {
        throw std::runtime_error("wrong GGUF shard tensor count: " + path);
    }
    return shards;
}

inline uint64_t llama_gguf_weight_bytes(const std::string & path) {
    uint64_t total = 0;
    for (const auto & shard : llama_gguf_open_shards(path, false)) {
        const auto * header = shard.header.get();
        for (int64_t i = 0; i < gguf_get_n_tensors(header); ++i) {
            const auto bytes = gguf_get_tensor_size(header, i);
            if (bytes > UINT64_MAX - total) {
                throw std::runtime_error("GGUF weights exceed the supported size range: " + path);
            }
            total += bytes;
        }
    }
    return total;
}
