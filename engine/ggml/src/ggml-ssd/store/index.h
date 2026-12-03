// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "source.h"
#include "../settings/result.h"
#include <memory>
#include <string>
#include <vector>

namespace ssd { namespace store {
// Adapter declares eligible named tensors and the raw row-major dimensions [experts, first, second].
// Source indexing verifies checkpoint headers rather than accepting byte offsets from the caller.
struct safetensor_expert_tensor {
    std::string name;
    uint32_t experts, first, second;
};
// Full, not split into experts. Resident parameters use the same verified file namespace; no separate reader.
struct safetensor_resident_tensor {
    std::string name;
    std::vector<uint32_t> shape;
    std::string dtype;
    // Optional same-shaped checkpoint replacement, published under name. A missing or differently shaped
    // replacement leaves the required target as-is (e.g. an inference EMA parameter paired to EMA model weights).
    std::string preferred_if_same_shape = {};
};

// Physical tensors selected by the verified model schema. Shapes use Safetensors order.
struct safetensor_layout {
    struct tensor {
        std::string name, type;
        std::vector<uint32_t> shape;
        size_t file;
        uint64_t offset, bytes;
        bool routed;
    };
    std::vector<std::string> files;
    std::vector<tensor> tensors;
};

class source_index {
public:
    [[nodiscard]] static result<std::unique_ptr<source_index>> open(const std::vector<std::string> & paths) noexcept;
    [[nodiscard]] static result<std::unique_ptr<source_index>> open_safetensors(const std::string & manifest,
        const std::vector<safetensor_expert_tensor> & tensors,
        const std::vector<safetensor_resident_tensor> & resident = {}) noexcept;
    [[nodiscard]] static result<std::unique_ptr<source_index>> open_safetensors(const std::string & manifest,
        const std::vector<safetensor_expert_tensor> & tensors,
        const std::vector<safetensor_resident_tensor> & resident, bool allow_nvfp4) noexcept;
    ~source_index();
    source_index(const source_index &) = delete;
    source_index & operator=(const source_index &) = delete;
    source_view view() noexcept;
    const safetensor_layout & safetensors() const noexcept;
    // One-time model intake: copy a subrange of a declared resident tensor from the
    // verified shard, never an expert. No file reopen, padding, or separate index.
    // The caller owns admission, destination/staging lifetime, and backend upload.
    [[nodiscard]] bool read_resident(const std::string & name, size_t tensor_bytes,
        size_t offset, void * destination, size_t bytes) const noexcept;
    // Resolve an entire declared resident tensor to the indexed byte offset and
    // its identity-matched buffered and direct descriptors. Borrowed descriptors
    // stay valid until the index is destroyed. Outputs change only on success.
    [[nodiscard]] bool resident_file_extent(const char * name, size_t bytes,
        int & buffered_fd, int & direct_fd, uint64_t & offset) const noexcept;
    // Resolve a verified resident tensor into the source's borrowed direct
    // handle. The caller pads and aligns reads at the platform boundary.
    [[nodiscard]] bool resident_direct_extent(const char * name, size_t bytes,
        int & fd, uint64_t & offset) const noexcept;
private:
    struct implementation;
    static result<std::unique_ptr<source_index>> from_parsed(std::unique_ptr<implementation> state);
    explicit source_index(std::unique_ptr<implementation> state);
    std::unique_ptr<implementation> state_;
};
} }
