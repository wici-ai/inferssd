#pragma once

#include "llama.h"
#include "src/llama-ext.h"
#include "src/llama-gguf-shards.h"

#include <map>
#include <string>
#include <vector>

// A model assembled from named tensors already present in an original projector.
class mtmd_llama_weights {
public:
    explicit mtmd_llama_weights(const char * path);

    const gguf_context * metadata() const;
    const ggml_tensor * tensor(const std::string & name) const;
    static bool is_stack_tensor(const std::string & local_name);
    llama_model * load(gguf_context * model, const std::string & prefix, size_t n_tensors,
            llama_model_params placement, ggml_ssd_weights * weights);

private:
    struct extent {
        const ggml_tensor * tensor;
        size_t file;
        size_t offset;
    };
    std::vector<llama_gguf_shard> shards;
    std::vector<llama_model_ssd_index::file> files;
    std::map<std::string, extent> extents;
    std::map<std::string, extent> selected;

    static bool locate(const ggml_tensor * tensor, void * userdata, size_t * file, size_t * offset);
    static void read(ggml_tensor * tensor, void * userdata);
};
