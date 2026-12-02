#pragma once

#include "clip-graph.h"

#include <map>

struct mtmd_audio_causal_graph : clip_graph {
    using clip_graph::clip_graph;

protected:
    // state_in holds the previous waveform window, keyed by state slot name.
    std::map<std::string, ggml_tensor *> state_in;
    // state_out: this call's state to persist, added to the graph outputs by build()
    mutable std::vector<std::pair<std::string, ggml_tensor *>> state_out;

    // stateful conv ops: read/update their state via state_in/state_out[state_name]
    ggml_tensor * causal_conv1d(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int dilation, const std::string & state_name) const;
    ggml_tensor * causal_conv1d_dw(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, const std::string & state_name, int dilation = 1) const;
    ggml_tensor * causal_conv_transpose1d(ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, const std::string & state_name) const;
    ggml_tensor * snake(ggml_tensor * x, ggml_tensor * alpha, ggml_tensor * beta) const;
};
