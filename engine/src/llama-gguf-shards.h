// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

inline uint16_t llama_gguf_split_key(const gguf_context * header, const std::string & path, const char * key, uint16_t absent) {
    const auto id = gguf_find_key(header, key);
    if (id < 0) {
        return absent;
    }
    if (gguf_get_kv_type(header, id) != GGUF_TYPE_UINT16) {
        throw std::runtime_error(std::string("invalid GGUF ") + key + ": " + path);
    }
    return gguf_get_val_u16(header, id);
}

// An empty list means the supplied path has no matching numbered suffix. The
// backbone can still use explicitly listed paths for a renamed split.
inline std::vector<std::string> llama_gguf_numbered_paths(const std::string & path, uint16_t index, uint16_t count) {
    std::vector<char> name(path.size() + 1);
    if (index >= count || !llama_split_prefix(name.data(), name.size(), path.c_str(), index, count)) {
        return {};
    }
    const std::string prefix(name.data());
    std::vector<std::string> paths;
    paths.reserve(count);
    for (uint16_t i = 0; i < count; ++i) {
        if (!llama_split_path(name.data(), name.size(), prefix.c_str(), i, count)) {
            throw std::runtime_error("cannot form GGUF shard path: " + path);
        }
        paths.emplace_back(name.data());
    }
    return paths;
}

inline void llama_gguf_validate_shard(const gguf_context * header, const std::string & path, uint16_t index, uint16_t count) {
    if (llama_gguf_split_key(header, path, "split.no", UINT16_MAX) != index ||
            llama_gguf_split_key(header, path, "split.count", count) != count) {
        throw std::runtime_error("inconsistent GGUF shard metadata: " + path);
    }
}

// The first numbered shard owns the total, even when a later shard was supplied.
inline void llama_gguf_validate_tensor_total(const gguf_context * first, const std::string & path,
        int64_t observed, bool required) {
    const auto id = gguf_find_key(first, "split.tensors.count");
    if (id < 0 && !required) {
        return;
    }
    if (id < 0 || gguf_get_kv_type(first, id) != GGUF_TYPE_INT32) {
        throw std::runtime_error("invalid GGUF split.tensors.count: " + path);
    }
    const auto declared = gguf_get_val_i32(first, id);
    if (declared < 0 || observed != declared) {
        throw std::runtime_error("wrong GGUF shard tensor count: " + path + " (" +
                std::to_string(observed) + " found, " + std::to_string(declared) + " declared)");
    }
}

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
};

inline std::vector<llama_gguf_shard> llama_gguf_open_shards(const std::string & path, bool tensor_metadata) {
    llama_gguf_shard supplied(path, tensor_metadata);
    const auto count = llama_gguf_split_key(supplied.header.get(), path, "split.count", 0);
    const auto index = llama_gguf_split_key(supplied.header.get(), path, "split.no", count > 1 ? UINT16_MAX : 0);
    std::vector<llama_gguf_shard> shards;
    if (count <= 1 && index == 0) {
        shards.push_back(std::move(supplied));
        return shards;
    }

    const auto paths = llama_gguf_numbered_paths(path, index, count);
    if (paths.empty()) {
        throw std::runtime_error("invalid GGUF shard path or index: " + path);
    }
    int64_t total = 0;
    shards.reserve(count);
    for (uint16_t i = 0; i < count; ++i) {
        if (i == index) {
            shards.push_back(std::move(supplied));
        } else {
            shards.emplace_back(paths[i], tensor_metadata);
        }
        const auto & shard = shards.back();
        llama_gguf_validate_shard(shard.header.get(), shard.path, i, count);
        total += gguf_get_n_tensors(shard.header.get());
    }
    llama_gguf_validate_tensor_total(shards.front().header.get(), shards.front().path, total, true);
    return shards;
}

struct llama_gguf_weights {
    std::vector<std::string> files;
    uint64_t tensor_bytes = 0;
};

inline llama_gguf_weights llama_gguf_weight_facts(const std::string & path) {
    llama_gguf_weights facts;
    std::unordered_set<std::string> names;
    for (const auto & shard : llama_gguf_open_shards(path, false)) {
        facts.files.push_back(shard.path);
        const auto * header = shard.header.get();
        const auto size = std::filesystem::file_size(std::filesystem::u8path(shard.path));
        const auto data_offset = gguf_get_data_offset(header);
        if (data_offset > size) {
            throw std::runtime_error("invalid GGUF shard extent: " + shard.path);
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(header); ++i) {
            const auto name = gguf_get_tensor_name(header, i);
            const auto offset = gguf_get_tensor_offset(header, i);
            const auto bytes = gguf_get_tensor_size(header, i);
            if (offset > size - data_offset || bytes > size - data_offset - offset ||
                    bytes > UINT64_MAX - facts.tensor_bytes) {
                throw std::runtime_error(std::string("invalid GGUF tensor extent: ") + shard.path + ": " + name);
            }
            if (!names.emplace(name).second) {
                throw std::runtime_error(std::string("duplicate GGUF tensor: ") + name);
            }
            facts.tensor_bytes += bytes;
        }
    }
    return facts;
}

inline uint64_t llama_gguf_weight_bytes(const std::string & path) {
    return llama_gguf_weight_facts(path).tensor_bytes;
}
