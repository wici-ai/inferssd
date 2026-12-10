// SPDX-License-Identifier: MIT
#include "models.h"

#include <vector>

// Ported from ggml-org/llama.cpp src/models/inkling2-loop.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).
// Looped core variant of Inkling2: physical layers in [inkling2_core_start, inkling2_core_end)
// execute for inkling2_n_passes passes with dedicated KV/conv cache slots and gated cross-pass message mixing.

llm_build_inkling2_loop::llm_build_inkling2_loop(const llama_model & model, const llm_graph_params & params) :
    llm_build_inkling2(model, params, no_build{}) {
    const int start = (int) model.inkling2_core_start;
    const int end   = (int) model.inkling2_core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;

    // target features are indexed by layer visit, not by cache slot
    int visit = 0;

    for (int il = 0; il < start; ++il) {
        if ((size_t) visit < res->t_layer_inp.size()) {
            res->t_layer_inp[visit] = cur;
        }
        ++visit;
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < model.inkling2_n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : model.inkling2_n_phys + (int) (pass - 1)*(end - start) + (ip - start);
            if ((size_t) visit < res->t_layer_inp.size()) {
                res->t_layer_inp[visit] = cur;
            }
            ++visit;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = model.inkling2_loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
        }
    }

    for (int il = end; il < model.inkling2_n_phys; ++il) {
        if ((size_t) visit < res->t_layer_inp.size()) {
            res->t_layer_inp[visit] = cur;
        }
        ++visit;
        cur = build_layer(il, il, cur, blocks);
    }
    GGML_ASSERT(visit == n_layer);
    build_output(cur, blocks);
}
