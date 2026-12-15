#pragma once
#include "source.h"
#include "../settings/result.h"
#include <memory>
#include <string>
#include <vector>

namespace ssd { namespace store {
class source_index {
public:
    // A loader-validated replacement head supplies every routed expert of its block.
    [[nodiscard]] static result<std::unique_ptr<source_index>> open(const std::vector<std::string> & paths,
            const std::string & mtp_path = {}, int32_t mtp_layer = -1) noexcept;
    ~source_index();
    source_index(const source_index &) = delete;
    source_index & operator=(const source_index &) = delete;
    source_view view() noexcept;
private:
    struct implementation;
    explicit source_index(std::unique_ptr<implementation> state);
    std::unique_ptr<implementation> state_;
};
} }
