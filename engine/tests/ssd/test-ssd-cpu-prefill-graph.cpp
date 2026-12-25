// Build the actual MoE frontend graphs using tiny metadata. No model is loaded,
// no graph is executed, and only the CPU backend is initialized.
#include "llama-graph.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "../../src/ssd/cpu-runtime.h"
#include "../../src/ssd/model-source.h"
#include "../../src/ssd/options.h"
#include "ggml-ssd/gpu/transport.h"
#include "ggml-ssd/host/arbiter.h"
#if !defined(__linux__)
#include "ggml-ssd/host/ledger-native.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

static std::set<const ggml_tensor *> graph_dependencies(ggml_cgraph * graph) {
    std::vector<const ggml_tensor *> pending;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) { pending.push_back(ggml_graph_node(graph, i)); }
    std::set<const ggml_tensor *> visited;
    while (!pending.empty()) {
        const ggml_tensor * tensor = pending.back(); pending.pop_back();
        if (!tensor || !visited.insert(tensor).second) { continue; }
        for (const auto * source : tensor->src) { if (source) { pending.push_back(source); } }
        if (tensor->view_src) { pending.push_back(tensor->view_src); }
    }
    return visited;
}

// gate_type: the gate's type where it is not weight_type
static void graph_case(ggml_backend_t cpu, int ntokens, bool prefill, bool decode, const char * label,
        ggml_type weight_type = GGML_TYPE_MXFP4, llm_arch arch = LLM_ARCH_DEEPSEEK41, ggml_type gate_type = GGML_TYPE_COUNT,
        int ep_shards = 1) {
    constexpr int latent = 256, hidden = 512, experts = 20, slots = 8;
    // Metadata-only runtimes: no pool, ring or cache is initialized. Their layout of routed layer 0 places each expert
    // in a file no case reads.
    const auto configured = ssd::settings::parse("", "");
    require(bool(configured), "metadata fixture settings rejected");
    const ssd::runtime_services services;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({ ggml_tensor_overhead() * 3, nullptr, true }), ggml_free);
    require(bool(meta), "metadata context failed");
    ggml_tensor * meta_roles[3] = {
        ggml_new_tensor_3d(meta.get(), weight_type, latent, hidden, experts),
        ggml_new_tensor_3d(meta.get(), gate_type == GGML_TYPE_COUNT ? weight_type : gate_type, latent, hidden, experts),
        ggml_new_tensor_3d(meta.get(), weight_type, hidden, latent, experts) };
    ggml_set_name(meta_roles[0], "blk.0.ffn_up_exps.weight");
    ggml_set_name(meta_roles[1], "blk.0.ffn_gate_exps.weight");
    ggml_set_name(meta_roles[2], "blk.0.ffn_down_exps.weight");
    ssd::store::source_view unread;
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept { *fd = 0; *offset = uint64_t(expert) * bytes; *logical = bytes; return true; };
    const std::vector<ssd::store::expert_layout::routed_layer> routed = { { 0, { meta_roles[0], meta_roles[1], meta_roles[2] } } };
    llama_ssd_executor_group runtime;
    for (int rank = 0; rank < ep_shards; ++rank) {
        runtime.add(1, routed, configured.value, services, unread, false, nullptr, rank, ep_shards);
        if (rank > 0) { runtime.primary().ep_peers.push_back(runtime.executors.back().get()); }
    }
    require(runtime.primary().full_experts() == experts, "full_experts must reflect unsharded expert count");
    require(ep_shards == 1 || runtime.primary().layout.abi()->experts < experts, "EP layout must shard experts");
    llama_ssd_executor_group other_runtime;
    other_runtime.add(2, routed, configured.value, services, unread);
    llm_graph_result result(2048);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_buffer_type_t buffer_types[] = { ggml_backend_cpu_buffer_type() };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(
        ggml_backend_sched_new(backends, buffer_types, 1, 2048, false, false), ggml_backend_sched_free);
    require(bool(scheduler), "CPU scheduler allocation failed");
    llama_adapter_loras loras;
    llm_graph_params params = {};
    params.arch = arch;
    params.hparams.n_embd = latent;
    params.hparams.n_layer = 1;
    params.hparams.n_expert = experts;
    params.hparams.n_expert_used = slots;
    params.hparams.n_head_arr.fill(1);
    params.hparams.n_head_kv_arr.fill(1);
    params.hparams.n_embd_head_k_full = latent;
    params.hparams.n_embd_head_v_full = latent;
    params.hparams.swiglu_clamp_exp.fill(7.0f);
    params.cparams.n_ctx = params.cparams.n_ctx_seq = 128;
    params.cparams.n_batch = params.cparams.n_ubatch = 64;
    params.cparams.n_seq_max = 1;
    params.cparams.causal_attn = true;
    params.ubatch.b_equal_seqs = 1;
    params.ubatch.n_tokens = params.ubatch.n_seq_tokens = ntokens;
    params.ubatch.n_seqs = params.ubatch.n_seqs_unq = 1;
    params.ubatch.data = std::make_shared<llama_ubatch::data_t>();
    params.ubatch.data->seq_id_unq.push_back(0);
    params.ubatch.seq_id_unq = params.ubatch.data->seq_id_unq.data();
    params.gtype = LLM_GRAPH_TYPE_DEFAULT;
    params.sched = scheduler.get();
    params.backend_cpu = cpu;
    params.loras = &loras;
    params.n_outputs = 1;
    params.cpu_sink_prefill = prefill;
    params.cpu_sink_decode = decode;
    params.cpu_sink_runtime = &runtime;
    params.res = &result;

    require(params.allow_reuse(params), "identical graph parameters must reuse");
    auto changed = params;
    changed.cpu_sink_prefill = !changed.cpu_sink_prefill;
    require(!params.allow_reuse(changed), "prefill phase change must reject graph reuse");
    changed = params;
    changed.cpu_sink_decode = !changed.cpu_sink_decode;
    require(!params.allow_reuse(changed), "decode phase change must reject graph reuse");
    changed = params;
    changed.cpu_sink_runtime = &other_runtime;
    require(!params.allow_reuse(changed), "context runtime change must reject graph reuse");
    changed = params;
    ++changed.ubatch.n_tokens;
    require(!params.allow_reuse(changed), "token count change must reject graph reuse");

    llm_graph_context context(params);
    ggml_context * ctx = result.get_ctx();
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, ntokens);
    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, experts, ntokens);
    ggml_tensor * up = ggml_new_tensor_3d(ctx, weight_type, latent, hidden, experts);
    ggml_tensor * gate = ggml_new_tensor_3d(ctx, gate_type == GGML_TYPE_COUNT ? weight_type : gate_type, latent, hidden,
        experts);
    ggml_tensor * down = ggml_new_tensor_3d(ctx, weight_type, hidden, latent, experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    // The Qwen routers read the stream as it is, with no norm of their own: the next layer's router predicts from it.
    const bool qwen = arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_QWEN35MOE;
    const bool predicted = qwen && decode;
    if (predicted) {
        ggml_tensor * next_router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, experts);
        context.cpu_sink_prefetch_hint = context.build_moe_prefetch_hint(input, nullptr, next_router, nullptr,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, experts, 0);
        require(context.cpu_sink_prefetch_hint, "a router without a norm must still predict the next experts");
    }
    ggml_tensor * output = context.build_moe_ffn(input, nullptr, up, gate, down, nullptr,
        experts, slots, LLM_FFN_SILU, true, 1.0f, qwen ? LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX :
        LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, 0, logits);
    ggml_build_forward_expand(result.get_gf(), output);
    require(output->type == GGML_TYPE_F32 && output->ne[0] == latent && output->ne[1] == ntokens &&
            output->ne[2] == 1 && output->ne[3] == 1, "MoE output shape mismatch");
    if (ntokens == 0) {
        require(ggml_nelements(output) == 0 && result.cpu_sink_nodes.empty(),
                "empty output pruning must not construct an expert executor");
        const auto dependencies = graph_dependencies(result.get_gf());
        require(!dependencies.count(up) && !dependencies.count(gate) && !dependencies.count(down),
                "empty FFN retained expert payload dependencies");
        std::printf("case=%s tokens=0 cpu_custom=0 status=PASS\n", label);
        return;
    }
    // a decode ubatch of several rows (a draft to verify) runs through the sink's decode, as one run of its rows
    const bool use_sink = prefill || decode;
    const auto dependencies = graph_dependencies(result.get_gf());
    if (use_sink) {
        require(output->op == GGML_OP_CUSTOM && result.cpu_sink_nodes.size() == 1, "missing CPU custom node");
        const auto & descriptor = *result.cpu_sink_nodes[0];
        require(descriptor.runtime == &runtime.primary() && descriptor.prefill == prefill,
                "custom node lost its context runtime or execution phase");
        require(qwen ? descriptor.activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU :
                descriptor.activation.kind == SSD_CPU_SINK_ACTIVATION_SWIGLU_CLAMP && descriptor.activation.swiglu_limit == 7.0f,
                "custom node carries another activation than the model's");
        require(descriptor.layer == 0, "custom node names another layer than its routed layer");
        // a prompt pass's CPU workspace is reserved for this many routes a token (reserve_pass)
        require(descriptor.slots == slots, "custom node carries another route count than its expert IDs");
        require(ggml_backend_sched_get_tensor_backend(scheduler.get(), output) == cpu, "custom node not assigned to CPU");
        require(bool(output->src[4]) == predicted, "the custom node must carry the prediction it was given");
        if (predicted) {
            require(output->src[4]->type == GGML_TYPE_I32 && output->src[4]->ne[0] == slots &&
                    output->src[4]->ne[1] == ntokens, "the prediction must rank as many experts as the router selects, a row each");
        }
        require(output->src[0] && output->src[1] && output->src[2] && !output->src[3], "custom node source count mismatch");
        for (int source = 0; source < 3; ++source) {
            require(ggml_is_contiguous(output->src[source]), "custom node input must be contiguous");
        }
        require(output->src[0]->type == GGML_TYPE_F32 && output->src[0]->ne[0] == latent &&
                ggml_nelements(output->src[0]) == latent * ntokens, "latent input shape mismatch");
        require(output->src[1]->type == GGML_TYPE_I32 && output->src[1]->ne[0] == slots &&
                output->src[1]->ne[1] == ntokens, "token-major expert IDs shape mismatch");
        require(output->src[2]->type == GGML_TYPE_F32 && output->src[2]->ne[0] == 1 &&
                output->src[2]->ne[1] == slots && output->src[2]->ne[2] == ntokens, "token-major weights shape mismatch");
        require(!dependencies.count(up) && !dependencies.count(gate) && !dependencies.count(down),
                "expert payload leaked into CPU sink graph dependencies");
    } else {
        require(result.cpu_sink_nodes.empty() && output->op != GGML_OP_CUSTOM, "a disabled sink built a CPU sink node");
        require(dependencies.count(up) && dependencies.count(gate) && dependencies.count(down),
                "legacy expert graph dependencies are missing");
    }
    require(!runtime.primary().sink && !runtime.primary().prefill.context && !other_runtime.primary().sink,
            "graph construction unexpectedly initialized an executor");
    if (ep_shards == 1) {
        const std::vector<ssd::store::expert_layout::routed_layer> remaining = {
            { 1, { meta_roles[0], meta_roles[1], meta_roles[2] } },
            { 2, { meta_roles[0], meta_roles[1], meta_roles[2] } },
        };
        runtime.add(1, remaining, configured.value, services, unread);
        require(runtime.by_layer[0] != runtime.by_layer[1] && runtime.by_layer[1] == runtime.by_layer[2],
                "a routed layer must borrow the executor that owns it");
        require(!runtime.can_prefetch_after(0) && runtime.can_prefetch_after(1),
                "read-ahead must stay on the owning device");

        // The shard-local ID used by a GPU and its CPU/disk fallback resolves to
        // the very same bytes as the router's original global expert ID.
        for (int shards : { 2, 3 }) {
            for (int rank = 0; rank < shards; ++rank) {
                const auto partition = ssd::store::expert_layout::build(routed, unread, rank, shards);
                const auto & local = *partition.abi();
                const auto & full = *runtime.primary().layout.abi();
                require(local.experts == 1 + (full.experts - 1 - rank) / shards, "incorrect expert shard size");
                for (int expert = 0; expert < local.experts; ++expert) {
                    for (int role = 0; role < SSD_EXPERT_ROLES; ++role) {
                        const auto & a = local.layers[0].extents[expert * SSD_EXPERT_ROLES + role];
                        const auto & b = full.layers[0].extents[(expert * shards + rank) * SSD_EXPERT_ROLES + role];
                        require(a.fd == b.fd && a.offset == b.offset, "sharding changed expert weight location");
                    }
                }
            }
        }
    }

    std::printf("case=%s tokens=%d cpu_custom=%d nodes=%d status=PASS\n",
        label, ntokens, use_sink ? 1 : 0, ggml_graph_n_nodes(result.get_gf()));
}

static void grovemoe_chexps_separation_case(ggml_backend_t cpu, uint32_t group_experts, bool prefill) {
    constexpr int latent = 64, hidden = 64, experts = 8, slots = 2;
    const int chunk_experts = experts / int(group_experts);
    const int chunk_hidden = group_experts == 1 ? hidden : 32;
    const int ntokens = prefill ? 4 : 1;
    const auto configured = ssd::settings::parse("", "");
    require(bool(configured), "grovemoe fixture settings rejected");
    const ssd::runtime_services services;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({ ggml_tensor_overhead() * 6, nullptr, true }), ggml_free);
    require(bool(meta), "grovemoe metadata context failed");
    ggml_tensor * up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, latent, hidden, experts);
    ggml_tensor * gate = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, latent, hidden, experts);
    ggml_tensor * down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, hidden, latent, experts);
    ggml_tensor * ch_up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, latent, chunk_hidden, chunk_experts);
    ggml_tensor * ch_gate = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, latent, chunk_hidden, chunk_experts);
    ggml_tensor * ch_down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, chunk_hidden, latent, chunk_experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    ggml_set_name(ch_up, "blk.0.ffn_up_chexps.weight");
    ggml_set_name(ch_gate, "blk.0.ffn_gate_chexps.weight");
    ggml_set_name(ch_down, "blk.0.ffn_down_chexps.weight");

    uint32_t parsed_layer = 99;
    require(llama_is_expert_tensor_name("blk.0.ffn_up_exps.weight", parsed_layer) && parsed_layer == 0,
        "primary ffn_up_exps must stay classified as deferred expert tensor");
    require(!llama_is_expert_tensor_name("blk.0.ffn_up_chexps.weight", parsed_layer) &&
        !llama_is_expert_tensor_name("blk.0.ffn_gate_chexps.weight", parsed_layer) &&
        !llama_is_expert_tensor_name("blk.0.ffn_down_chexps.weight", parsed_layer),
        "grovemoe ffn_*_chexps must remain resident (not deferred expert tensors)");

    ssd::store::source_view unread;
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept { *fd = 0; *offset = uint64_t(expert) * bytes; *logical = bytes; return true; };
    llama_ssd_executor_group runtime;
    runtime.add(1, { { 0, { up, gate, down } } }, configured.value, services, unread);
    require(runtime.matches_layer_tensor(0, up) && !runtime.matches_layer_tensor(0, ch_up),
        "executor group tensor identity guard failed for grovemoe chexps");

    llm_graph_result result(2048);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_buffer_type_t buffer_types[] = { ggml_backend_cpu_buffer_type() };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(
        ggml_backend_sched_new(backends, buffer_types, 1, 2048, false, false), ggml_backend_sched_free);
    llama_adapter_loras loras;
    llm_graph_params params = {};
    params.arch = LLM_ARCH_GROVEMOE;
    params.hparams.n_embd = latent;
    params.hparams.n_layer = 1;
    params.hparams.n_expert = experts;
    params.hparams.n_expert_used = slots;
    params.hparams.n_group_experts = group_experts;
    params.hparams.n_ff_exp = hidden;
    params.hparams.n_ff_chexp = chunk_hidden;
    params.hparams.n_head_arr.fill(1);
    params.hparams.n_head_kv_arr.fill(1);
    params.hparams.n_embd_head_k_full = latent;
    params.hparams.n_embd_head_v_full = latent;
    params.cparams.n_ctx = params.cparams.n_ctx_seq = 128;
    params.cparams.n_batch = params.cparams.n_ubatch = 64;
    params.cparams.n_seq_max = 1;
    params.cparams.causal_attn = true;
    params.ubatch.b_equal_seqs = 1;
    params.ubatch.n_tokens = params.ubatch.n_seq_tokens = ntokens;
    params.ubatch.n_seqs = params.ubatch.n_seqs_unq = 1;
    params.ubatch.data = std::make_shared<llama_ubatch::data_t>();
    params.ubatch.data->seq_id_unq.push_back(0);
    params.ubatch.seq_id_unq = params.ubatch.data->seq_id_unq.data();
    params.gtype = LLM_GRAPH_TYPE_DEFAULT;
    params.sched = scheduler.get();
    params.backend_cpu = cpu;
    params.loras = &loras;
    params.n_outputs = 1;
    params.cpu_sink_prefill = prefill;
    params.cpu_sink_decode = !prefill;
    params.cpu_sink_runtime = &runtime;
    params.res = &result;

    llm_graph_context context(params);
    ggml_context * ctx = result.get_ctx();
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, ntokens);
    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, experts, ntokens);
    ggml_tensor * primary_out = context.build_moe_ffn(input, nullptr, up, gate, down, nullptr,
        experts, slots, LLM_FFN_SILU, true, 1.0f, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, 0, logits);
    require(primary_out->op == GGML_OP_CUSTOM && result.cpu_sink_nodes.size() == 1,
        "grovemoe primary ffn_*_exps did not enter the SSD CPU sink");
    ggml_tensor * chunk_out = context.build_moe_ffn(primary_out, nullptr, ch_up, ch_gate, ch_down, nullptr,
        chunk_experts, std::min(slots, chunk_experts), LLM_FFN_SILU, true, 1.0f,
        LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, 0, logits);
    ggml_build_forward_expand(result.get_gf(), chunk_out);
    require(chunk_out->op != GGML_OP_CUSTOM && result.cpu_sink_nodes.size() == 1,
        "grovemoe secondary ffn_*_chexps must bypass the SSD CPU sink");
    const auto deps = graph_dependencies(result.get_gf());
    require(!deps.count(up) && !deps.count(gate) && !deps.count(down),
        "grovemoe primary expert tensors leaked into graph dependencies");
    require(deps.count(ch_up) && deps.count(ch_gate) && deps.count(ch_down),
        "grovemoe resident chexps tensors missing from graph dependencies");
    std::printf("case=grovemoe_g%u_%s status=PASS\n", group_experts, prefill ? "prefill" : "decode");
}

static void metis16_looped_latent_case(ggml_backend_t cpu) {
    constexpr int model_embd = 64, moe_latent = 32, hidden = 32, experts = 4, slots = 2;
    const auto configured = ssd::settings::parse("", "");
    require(bool(configured), "metis16 fixture settings rejected");
    const ssd::runtime_services services;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({ ggml_tensor_overhead() * 2, nullptr, true }), ggml_free);
    require(bool(meta), "metis16 metadata context failed");
    ggml_tensor * gate_up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, moe_latent, hidden * 2, experts);
    ggml_tensor * down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, hidden, moe_latent, experts);
    ggml_set_name(gate_up, "blk.0.ffn_gate_up_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    ssd::store::source_view unread;
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept { *fd = 0; *offset = uint64_t(expert) * bytes; *logical = bytes; return true; };
    llama_ssd_executor_group runtime;
    runtime.layer_map = { 0, 0 };
    runtime.add(1, { { 0, { nullptr, nullptr, down }, false, gate_up } }, configured.value, services, unread);

    llm_graph_result result(2048);
    ggml_backend_t backends[] = { cpu };
    ggml_backend_buffer_type_t buffer_types[] = { ggml_backend_cpu_buffer_type() };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(
        ggml_backend_sched_new(backends, buffer_types, 1, 2048, false, false), ggml_backend_sched_free);
    llama_adapter_loras loras;
    llm_graph_params params = {};
    params.arch = LLM_ARCH_METIS16;
    params.hparams.n_embd = model_embd;
    params.hparams.moe_latent_size = moe_latent;
    params.hparams.n_layer = 2;
    params.hparams.metis_n_pass = 2;
    params.hparams.n_expert = experts;
    params.hparams.n_expert_used = slots;
    params.hparams.n_ff_exp = hidden;
    params.hparams.n_ff_exp_arr[0] = hidden;
    params.hparams.n_head_arr.fill(1);
    params.hparams.n_head_kv_arr.fill(1);
    params.hparams.n_embd_head_k_full = model_embd;
    params.hparams.n_embd_head_v_full = model_embd;
    params.cparams.n_ctx = params.cparams.n_ctx_seq = 128;
    params.cparams.n_batch = params.cparams.n_ubatch = 64;
    params.cparams.n_seq_max = 1;
    params.cparams.causal_attn = true;
    params.ubatch.b_equal_seqs = 1;
    params.ubatch.n_tokens = params.ubatch.n_seq_tokens = 1;
    params.ubatch.n_seqs = params.ubatch.n_seqs_unq = 1;
    params.ubatch.data = std::make_shared<llama_ubatch::data_t>();
    params.ubatch.data->seq_id_unq.push_back(0);
    params.ubatch.seq_id_unq = params.ubatch.data->seq_id_unq.data();
    params.gtype = LLM_GRAPH_TYPE_DEFAULT;
    params.sched = scheduler.get();
    params.backend_cpu = cpu;
    params.loras = &loras;
    params.n_outputs = 1;
    params.cpu_sink_decode = true;
    params.cpu_sink_runtime = &runtime;
    params.res = &result;

    llm_graph_context context(params);
    ggml_context * ctx = result.get_ctx();
    ggml_tensor * latent_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, moe_latent, 1);
    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, experts, 1);
    ggml_tensor * selected = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, 1);
    // Pass 0 uses physical index 0 directly (as metis16.cpp does); pass 1 also verifies virtual layer_map remapping.
    for (int il : { 0, 1 }) {
        ggml_tensor * out = context.build_moe_ffn(latent_in, nullptr, nullptr, nullptr, down, nullptr,
            experts, slots, LLM_FFN_SILU, false, 0.0f, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT, il,
            logits, gate_up, nullptr, nullptr, nullptr, 0, 0.0f, 0, nullptr, 1e-5f, selected);
        require(out->op == GGML_OP_CUSTOM && out->ne[0] == moe_latent, "metis16 sink node latent shape mismatch");
        ggml_build_forward_expand(result.get_gf(), out);
    }
    require(result.cpu_sink_nodes.size() == 2 &&
        result.cpu_sink_nodes[0]->layer == 0 && result.cpu_sink_nodes[1]->layer == 0,
        "metis16 repeated passes must both target physical layer 0");
    std::printf("case=metis16_looped_latent status=PASS\n");
}

static void multi_chunk_prefill_rearm_and_tier_avail_cases() {
    constexpr int latent = 64, hidden = 64, experts = 8;
    const auto configured = ssd::settings::parse("", "");
    require(bool(configured), "tier lifecycle fixture settings rejected");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({ ggml_tensor_overhead() * 3, nullptr, true }), ggml_free);
    require(bool(meta), "tier lifecycle metadata context failed");
    ggml_tensor * up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, latent, hidden, experts);
    ggml_tensor * gate = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, latent, hidden, experts);
    ggml_tensor * down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, hidden, latent, experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    ssd::store::source_view unread;
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept { *fd = 0; *offset = uint64_t(expert) * bytes; *logical = bytes; return true; };
    const std::vector<ssd::store::expert_layout::routed_layer> routed = { { 0, { up, gate, down } } };

    struct mock_sink_state {
        bool     vram_prefill_open       = false;
        bool     prompt_open             = false;
        bool     reclaimer_armed         = false;
        int      prompt_count            = 0;
        int      seeds_released          = 0;
        int      tier_begin_prefill_calls = 0;
        uint64_t device_bytes            = 0;
    };

    auto apply_vram_begin = [](mock_sink_state & st, bool decode, bool request) {
        // Mirrors cpu-sink-vram.inc::begin() + vram-tier.cpp::begin().
        if (st.vram_prefill_open && !decode && !request) {
            return;
        }
        const bool new_prompt = !decode && !st.prompt_open;
        if (new_prompt) {
            ++st.prompt_count;
            ++st.seeds_released;
        }
        st.prompt_open = !decode;
        st.vram_prefill_open = !decode;
        if (!decode) {
            st.reclaimer_armed = true;
            ++st.tier_begin_prefill_calls;
        }
    };

    static auto * s_apply = &apply_vram_begin;
    static const auto mock_cache_begin = [](ssd_cpu_sink * p, uint64_t, uint64_t, bool decode, char *, size_t) -> bool {
        (*s_apply)(*reinterpret_cast<mock_sink_state *>(p), decode, false);
        return true;
    };
    static const auto mock_request_begin = [](ssd_cpu_sink * p, uint64_t, char *, size_t) -> bool {
        (*s_apply)(*reinterpret_cast<mock_sink_state *>(p), false, true);
        return true;
    };
    static const auto mock_phase_complete = [](ssd_cpu_sink * p, bool decode, char *, size_t) -> bool {
        auto & st = *reinterpret_cast<mock_sink_state *>(p);
        if (decode) {
            st.vram_prefill_open = false;
            st.prompt_open = false;
        }
        st.reclaimer_armed = false;
        return true;
    };
    static const auto mock_get_stats = [](ssd_cpu_sink *, ssd_cpu_sink_cache_stats * out) {
        if (out) { *out = {}; }
    };
    static const auto mock_destroy = [](ssd_cpu_sink *) {};
    static const auto mock_device_bytes = [](ssd_cpu_sink * p) -> uint64_t {
        return reinterpret_cast<const mock_sink_state *>(p)->device_bytes;
    };

    ssd::cpu::api_v2 mock_cpu_api = {};
    mock_cpu_api.vram_device_bytes = mock_device_bytes;

    static const ssd_vram_residency_api dummy_residency = { 3, sizeof(ssd_vram_residency_api), nullptr };
    static const ssd_vram_elastic_api dummy_elastic = { 9, sizeof(ssd_vram_elastic_api), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    auto make_provider = [&](bool has_residency, bool has_elastic, bool unified) {
        ssd::gpu::provider_v1 p = {};
        p.version = 2;
        p.size = sizeof(p);
        p.residency = has_residency ? &dummy_residency : nullptr;
        p.elastic = has_elastic ? &dummy_elastic : nullptr;
        p.device_is_unified = unified
            ? +[](int) { return true; }
            : +[](int) { return false; };
        return p;
    };

    auto attach_mock = [&](llama_ssd_cpu_sink_runtime & rt, mock_sink_state & st) {
        rt.sink = reinterpret_cast<ssd_cpu_sink *>(&st);
        rt.cpu_api = &mock_cpu_api;
        rt.cache_begin = mock_cache_begin;
        rt.request_begin = mock_request_begin;
        rt.vram_phase_complete = mock_phase_complete;
        rt.cache_get_stats = mock_get_stats;
        rt.destroy = mock_destroy;
    };

    // Multi-chunk prefill re-arming: Chunk 1 completes graph reserve via phase_complete(false)
    // (disarming reclaimer_armed while prompt_open stays true). Mid-graph per-layer cache_begin(false)
    // stays disarmed, while Chunk 2's reserve_with_tier begin(nullptr, 0, false) MUST re-arm the
    // elastic reclaimer without double-counting prompts or releasing seeds.
    {
        const auto discrete_provider = make_provider(/*residency=*/true, /*elastic=*/true, /*unified=*/false);
        ssd::runtime_services services;
        services.gpu = &discrete_provider;
        services.gpu_device = 0;

        llama_ssd_executor_group runtime;
        runtime.add(1, routed, configured.value, services, unread);
        mock_sink_state st;
        st.device_bytes = 10ULL << 30;
        attach_mock(runtime.primary(), st);

        // Chunk 1: request start arms reclaimer; duplicate begin(false) inside reserve_with_tier skips.
        runtime.begin_request();
        require(st.reclaimer_armed && st.prompt_open && st.prompt_count == 1 &&
                st.seeds_released == 1 && st.tier_begin_prefill_calls == 1,
                "chunk 1 begin_request must arm reclaimer and open prompt 1");
        runtime.begin(nullptr, 0, false);
        require(st.reclaimer_armed && st.tier_begin_prefill_calls == 1,
                "duplicate begin(false) while already armed must not redundantly re-arm");

        // Chunk 1 graph reserve finishes: phase_complete(false) disarms reclaimer, prompt stays open.
        require(runtime.phase_complete(false), "chunk 1 phase_complete(false) failed");
        require(!st.reclaimer_armed && st.prompt_open,
                "chunk 1 phase_complete(false) must disarm reclaimer while keeping prompt open");

        // Mid-graph per-layer cache_begin(false) must NOT re-arm OOM reclamation.
        char err[64] = {};
        require(runtime.primary().cache_begin(runtime.primary().sink, 1, 0, false, err, sizeof(err)),
                "per-layer cache_begin(false) failed");
        require(!st.reclaimer_armed && st.tier_begin_prefill_calls == 1,
                "mid-graph per-layer cache_begin(false) must not re-arm reclaimer");

        // Chunk 2 reserve_with_tier calls begin(nullptr, 0, false): MUST re-arm without new prompt/seed release.
        runtime.begin(nullptr, 0, false);
        require(st.reclaimer_armed,
                "chunk 2 reserve_with_tier begin(false) must re-arm elastic tier reclaimer");
        require(st.prompt_open && st.prompt_count == 1 && st.seeds_released == 1 &&
                st.tier_begin_prefill_calls == 2,
                "chunk 2 re-arm must not double-count prompts or release unused seeds");

        // Chunk 2 graph reserve finishes, then decode closes the prompt cleanly.
        require(runtime.phase_complete(false), "chunk 2 phase_complete(false) failed");
        require(!st.reclaimer_armed && st.prompt_open, "chunk 2 phase_complete(false) must disarm");
        require(runtime.phase_complete(true), "decode phase_complete(true) failed");
        require(!st.reclaimer_armed && !st.prompt_open, "decode phase_complete(true) must close prompt");

        // Next request opens prompt 2 and releases unused seeds from prompt 1.
        runtime.begin_request();
        require(st.reclaimer_armed && st.prompt_open && st.prompt_count == 2 && st.seeds_released == 2,
                "next request must open prompt 2 cleanly");

        // Reclaimable elastic tier device-bytes query (discrete elastic residency tier vs unrelated service).
        ssd::runtime_services other_services;
        require(runtime.reclaimable_tier_device_bytes_for(&services) == (10ULL << 30),
                "discrete elastic residency tier must report reclaimable device bytes");
        require(runtime.reclaimable_tier_device_bytes_for(&other_services) == 0,
                "reclaimable tier query must not attribute bytes to an unrelated device service");
    }

    // Lazy-init Chunk 1 -> Chunk 2 edge case: sink initialized after begin_request(), so layer 0
    // opened vram_prefill_open while runtime.prefill_open stayed false. Chunk 2 begin(false) must still re-arm.
    {
        const auto discrete_provider = make_provider(/*residency=*/true, /*elastic=*/true, /*unified=*/false);
        ssd::runtime_services services;
        services.gpu = &discrete_provider;
        services.gpu_device = 0;

        llama_ssd_executor_group runtime;
        runtime.add(1, routed, configured.value, services, unread);
        mock_sink_state st;
        st.vram_prefill_open = true;
        st.prompt_open = true;
        st.prompt_count = 1;
        st.reclaimer_armed = false;
        attach_mock(runtime.primary(), st);

        runtime.begin(nullptr, 0, false);
        require(st.reclaimer_armed && st.prompt_count == 1 && st.seeds_released == 0,
                "lazy-init chunk 2 begin(false) must re-arm even when vram.prefill_open was already open");
    }

    // Non-reclaimable configurations must report 0 reclaimable tier bytes:
    // unified memory, non-elastic provider, non-residency provider, and probe/zero budget.
    {
        const auto uma_provider = make_provider(/*residency=*/true, /*elastic=*/true, /*unified=*/true);
        const auto non_elastic_provider = make_provider(/*residency=*/true, /*elastic=*/false, /*unified=*/false);
        const auto non_residency_provider = make_provider(/*residency=*/false, /*elastic=*/true, /*unified=*/false);
        const auto discrete_provider = make_provider(/*residency=*/true, /*elastic=*/true, /*unified=*/false);

        const struct {
            const ssd::gpu::provider_v1 * provider;
            bool probe_mode;
            const char * label;
        } cases[] = {
            { &uma_provider,           false, "unified memory tier must report 0 discrete reclaimable bytes" },
            { &non_elastic_provider,   false, "non-elastic provider must report 0 reclaimable bytes" },
            { &non_residency_provider, false, "non-residency provider must report 0 reclaimable bytes" },
            { &discrete_provider,      true,  "zero/probe vram budget must report 0 reclaimable bytes" },
        };
        for (const auto & c : cases) {
            ssd::runtime_services services;
            services.gpu = c.provider;
            services.gpu_device = 0;
            llama_ssd_executor_group runtime;
            runtime.add(1, routed, configured.value, services, unread, c.probe_mode);
            mock_sink_state st;
            st.device_bytes = 8ULL << 30;
            attach_mock(runtime.primary(), st);
            require(runtime.reclaimable_tier_device_bytes_for(&services) == 0, c.label);
        }
    }

    std::printf("case=multi_chunk_prefill_rearm_and_tier_avail status=PASS\n");
}

static void expert_parallel_device_selection_cases() {
    auto make_reg = [](const char * name) {
        ggml_backend_reg reg{};
        reg.api_version = GGML_BACKEND_API_VERSION;
        reg.iface.get_name = [](ggml_backend_reg_t r) { return static_cast<const char *>(r->context); };
        reg.context = const_cast<char *>(name);
        return reg;
    };
    ggml_backend_reg cuda_reg = make_reg("CUDA");
    ggml_backend_reg rocm_reg = make_reg("ROCm");
    ggml_backend_reg vulkan_reg = make_reg("Vulkan");

    struct mock_dev {
        ggml_backend_device dev{};
        const char * name = "";
        enum ggml_backend_dev_type type = GGML_BACKEND_DEVICE_TYPE_GPU;
        mock_dev(ggml_backend_reg_t reg, const char * n, enum ggml_backend_dev_type t = GGML_BACKEND_DEVICE_TYPE_GPU)
            : name(n), type(t) {
            dev.reg = reg;
            dev.context = this;
            dev.iface.get_name = [](ggml_backend_dev_t d) { return static_cast<mock_dev *>(d->context)->name; };
            dev.iface.get_type = [](ggml_backend_dev_t d) { return static_cast<mock_dev *>(d->context)->type; };
        }
    };
    mock_dev cuda0(&cuda_reg, "CUDA0");
    mock_dev cuda1(&cuda_reg, "CUDA1");
    mock_dev cuda2(&cuda_reg, "CUDA2");
    mock_dev igpu(&cuda_reg, "iGPU0", GGML_BACKEND_DEVICE_TYPE_IGPU);
    mock_dev rocm0(&rocm_reg, "ROCm0");
    mock_dev rocm1(&rocm_reg, "ROCm1");
    mock_dev vk0(&vulkan_reg, "Vulkan0");
    mock_dev vk1(&vulkan_reg, "Vulkan1");

    // Restricted list (--device CUDA0,CUDA2 --main-gpu 0): must select CUDA2 and never touch CUDA1.
    const std::vector<ggml_backend_dev_t> restricted = { &cuda0.dev, &cuda2.dev };
    const auto p_restricted = llama_ssd_select_ep_peers(&cuda0.dev, restricted, 2);
    require(p_restricted.size() == 1 && p_restricted[0] == &cuda2.dev,
        "restricted eligible device list must select CUDA2 and skip CUDA1");

    // Restricted list with ep_size=3 must refuse (only 2 eligible discrete GPUs).
    bool refused = false;
    try {
        (void) llama_ssd_select_ep_peers(&cuda0.dev, restricted, 3);
    } catch (const std::runtime_error & e) {
        refused = std::string(e.what()).find("found 2") != std::string::npos;
    }
    require(refused, "restricted eligible device list must refuse ep_size exceeding eligible count");

    // Reordered list (--device CUDA2,CUDA0,CUDA1): respect explicit order for main-gpu 0 and main-gpu 1.
    const std::vector<ggml_backend_dev_t> reordered = { &cuda2.dev, &cuda0.dev, &cuda1.dev };
    const auto p_reord_m0 = llama_ssd_select_ep_peers(&cuda2.dev, reordered, 2);
    require(p_reord_m0.size() == 1 && p_reord_m0[0] == &cuda0.dev,
        "reordered device list (main=CUDA2) must select CUDA0 first");
    const auto p_reord_m1 = llama_ssd_select_ep_peers(&cuda0.dev, reordered, 2);
    require(p_reord_m1.size() == 1 && p_reord_m1[0] == &cuda2.dev,
        "reordered device list (main=CUDA0) must select CUDA2 first");
    const auto p_reord_3 = llama_ssd_select_ep_peers(&cuda2.dev, reordered, 3);
    require(p_reord_3.size() == 2 && p_reord_3[0] == &cuda0.dev && p_reord_3[1] == &cuda1.dev,
        "reordered 3-way device list must preserve eligible order");

    // Duplicates, iGPUs, and foreign-backend GPUs are ignored without double-counting.
    const std::vector<ggml_backend_dev_t> mixed = { &cuda0.dev, &igpu.dev, &rocm0.dev, &cuda2.dev, &cuda2.dev };
    const auto p_mixed = llama_ssd_select_ep_peers(&cuda0.dev, mixed, 2);
    require(p_mixed.size() == 1 && p_mixed[0] == &cuda2.dev, "mixed eligible list must skip non-matching devices");
    bool refused_dup = false;
    try {
        (void) llama_ssd_select_ep_peers(&cuda0.dev, mixed, 3);
    } catch (const std::runtime_error & e) {
        refused_dup = std::string(e.what()).find("found 2") != std::string::npos;
    }
    require(refused_dup, "duplicate eligible device must not satisfy extra EP rank");

    // Backend contract (F7): ROCm pair is allowed (in registry.def CUDA,ROCm), Vulkan pair is refused.
    const std::vector<ggml_backend_dev_t> rocm_pair = { &rocm0.dev, &rocm1.dev };
    const auto p_rocm = llama_ssd_select_ep_peers(&rocm0.dev, rocm_pair, 2);
    require(p_rocm.size() == 1 && p_rocm[0] == &rocm1.dev, "ROCm eligible device pair must be accepted");

    const std::vector<ggml_backend_dev_t> vk_pair = { &vk0.dev, &vk1.dev };
    bool refused_vk = false;
    try {
        (void) llama_ssd_select_ep_peers(&vk0.dev, vk_pair, 2);
    } catch (const std::runtime_error & e) {
        refused_vk = std::string(e.what()).find("Vulkan") != std::string::npos;
    }
    require(refused_vk, "Vulkan discrete pair must be refused outside expert.parallel declared backends");

    std::printf("case=expert_parallel_device_selection status=PASS\n");
}

static void expert_parallel_attach_backend_cases() {
    struct mock_provider_state {
        int attach_calls = 0;
        int transport_creates = 0;
        int transport_destroys = 0;
        bool unified_dev2 = false;
    };
    static mock_provider_state * active_state = nullptr;
    mock_provider_state state;
    active_state = &state;

    static ssd::gpu::transport_v2 transport_tbl = {
        3,
        sizeof(ssd::gpu::transport_v2),
        sizeof(ssd::runtime_services),
        [](const ssd::runtime_services *, int, char *, size_t) noexcept -> void * {
            ++active_state->transport_creates;
            return active_state;
        },
        [](void *) noexcept {},
        [](void *) noexcept { ++active_state->transport_destroys; },
        [](void *, const ssd::gpu::stream_item *, size_t, uint64_t, uint64_t, void *) noexcept { return true; },
        [](void *, size_t, void *, bool *) noexcept { return true; },
        [](void *, size_t, void *) noexcept { return true; },
        [](void *, const ssd::gpu::stream_file *, size_t) noexcept { return true; },
    };
    static ssd_vram_residency_api dummy_residency = {};
    auto make_provider = [](const ssd::gpu::transport_v2 * tr) {
        ssd::gpu::provider_v1 p{};
        p.version = 2;
        p.size = sizeof(ssd::gpu::provider_v1);
        p.residency = &dummy_residency;
        p.transport = tr;
        p.device_is_unified = [](int ord) noexcept { return ord == 2 && active_state->unified_dev2; };
        p.device_ordinal = [](ggml_backend_t b) noexcept {
            return *static_cast<const int *>(b->context);
        };
        p.attach_services = [](ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept {
            ++active_state->attach_calls;
            return true;
        };
        p.stream = [](ggml_backend_t) noexcept -> void * { return nullptr; };
        return p;
    };
    static ssd::gpu::provider_v1 main_provider = make_provider(&transport_tbl);
    static ssd::gpu::provider_v1 other_provider = make_provider(&transport_tbl);
    static ssd::gpu::provider_v1 rocm_provider = make_provider(&transport_tbl);
    static ssd::gpu::provider_v1 vulkan_provider = make_provider(&transport_tbl);

    auto make_reg = [](const char * name) {
        ggml_backend_reg reg{};
        reg.api_version = GGML_BACKEND_API_VERSION;
        reg.iface.get_name = [](ggml_backend_reg_t r) { return static_cast<const char *>(r->context); };
        reg.iface.get_proc_address = [](ggml_backend_reg_t r, const char * sym) -> void * {
            if (std::strcmp(sym, "ggml_backend_ssd_provider_v1") == 0) {
                const char * reg_name = r->context ? static_cast<const char *>(r->context) : "";
                ssd::gpu::get_provider_v1 fn = []() -> const ssd::gpu::provider_v1 * { return &other_provider; };
                if (std::strcmp(reg_name, "CUDA") == 0) {
                    fn = []() -> const ssd::gpu::provider_v1 * { return &main_provider; };
                } else if (std::strcmp(reg_name, "ROCm") == 0) {
                    fn = []() -> const ssd::gpu::provider_v1 * { return &rocm_provider; };
                } else if (std::strcmp(reg_name, "Vulkan") == 0) {
                    fn = []() -> const ssd::gpu::provider_v1 * { return &vulkan_provider; };
                }
                return reinterpret_cast<void *>(fn);
            }
            return nullptr;
        };
        reg.context = const_cast<char *>(name);
        return reg;
    };
    ggml_backend_reg cuda_reg = make_reg("CUDA");
    ggml_backend_reg rocm_reg = make_reg("ROCm");
    ggml_backend_reg vulkan_reg = make_reg("Vulkan");
    ggml_backend_reg other_reg = make_reg("OTHER");

    struct mock_gpu_backend {
        ggml_backend_device dev{};
        ggml_backend backend{};
        const char * name;
        const char * id;
        int ordinal;
        mock_gpu_backend(ggml_backend_reg_t reg, const char * n, const char * dev_id, int ord)
            : name(n), id(dev_id), ordinal(ord) {
            dev.reg = reg;
            dev.context = this;
            dev.iface.get_name = [](ggml_backend_dev_t d) { return static_cast<mock_gpu_backend *>(d->context)->name; };
            dev.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
            dev.iface.get_props = [](ggml_backend_dev_t d, ggml_backend_dev_props * p) {
                const auto & g = *static_cast<mock_gpu_backend *>(d->context);
                p->name = p->description = g.name;
                p->device_id = g.id;
                p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
            };
            backend.device = &dev;
            backend.context = &ordinal;
        }
    };
    mock_gpu_backend g0(&cuda_reg, "CUDA0", "0000:01:00.0", 0);
    mock_gpu_backend g1(&cuda_reg, "CUDA1", "0000:02:00.0", 1);
    mock_gpu_backend g2_uni(&cuda_reg, "CUDA2", "0000:03:00.0", 2);
    mock_gpu_backend g_other(&other_reg, "OTHER0", "0000:04:00.0", 0);

    const auto parsed = ssd::settings::parse("", "");
    require(bool(parsed), "default settings failed");
    llama_ssd_options opts{ parsed.value, {}, "" };
    llama_ssd_context ssd_ctx(opts);
    ssd_ctx.sources.resolve = [](void *, const char *, int, size_t, int64_t, int *, uint64_t *, size_t *) noexcept {
        return true;
    };

    // Primary model GPU attaches under LLAMA_SPLIT_MODE_NONE.
    ssd_ctx.attach_backend(&g0.backend, LLAMA_SPLIT_MODE_NONE, /*dense_streaming=*/false);
    require(ssd_ctx.primary_device == &g0.dev && state.attach_calls == 1 && state.transport_creates == 1,
        "primary GPU attach failed");

    auto must_throw = [](auto && fn, const char * msg) {
        bool threw = false;
        try { fn(); } catch (const std::runtime_error &) { threw = true; }
        require(threw, msg);
    };

    // Ordinary model role under LLAMA_SPLIT_MODE_NONE must still be refused (layer-split guard preserved).
    must_throw([&] {
        ssd_ctx.attach_backend(&g1.backend, LLAMA_SPLIT_MODE_NONE, false, llama_ssd_context::backend_role::model);
    }, "ordinary second model GPU under SPLIT_MODE_NONE must remain refused");

    // Expert peer under LLAMA_SPLIT_MODE_LAYER must be refused (must use actual SPLIT_MODE_NONE).
    must_throw([&] {
        ssd_ctx.attach_backend(&g1.backend, LLAMA_SPLIT_MODE_LAYER, false, llama_ssd_context::backend_role::expert_peer);
    }, "expert peer under SPLIT_MODE_LAYER must be refused");

    // Duplicate primary device as expert peer must be refused.
    must_throw([&] {
        ssd_ctx.attach_backend(&g0.backend, LLAMA_SPLIT_MODE_NONE, false, llama_ssd_context::backend_role::expert_peer);
    }, "duplicate primary device as expert peer must be refused");

    // Unified device and foreign provider as expert peer must be refused.
    state.unified_dev2 = true;
    must_throw([&] {
        ssd_ctx.attach_backend(&g2_uni.backend, LLAMA_SPLIT_MODE_NONE, false, llama_ssd_context::backend_role::expert_peer);
    }, "unified device as expert peer must be refused");
    state.unified_dev2 = false;
    must_throw([&] {
        ssd_ctx.attach_backend(&g_other.backend, LLAMA_SPLIT_MODE_NONE, false, llama_ssd_context::backend_role::expert_peer);
    }, "foreign provider as expert peer must be refused");

    // Valid discrete expert peer under actual LLAMA_SPLIT_MODE_NONE is admitted with its own host client and transport.
    ssd_ctx.attach_backend(&g1.backend, LLAMA_SPLIT_MODE_NONE, false, llama_ssd_context::backend_role::expert_peer);
    require(ssd_ctx.additional_devices.count(&g1.dev) == 1, "expert peer missing from additional_devices");
    const auto & peer_svc = ssd_ctx.services_for(&g1.dev);
    require(peer_svc.gpu == &main_provider && peer_svc.gpu_device == 1 && peer_svc.gpu_transport != nullptr &&
        peer_svc.host != nullptr && peer_svc.host != ssd_ctx.services.host,
        "expert peer must receive shared provider, dedicated host client, and transport");
    require(state.attach_calls == 2 && state.transport_creates == 2, "expert peer must create transport and attach services");

    // Same-registry discrete Vulkan pair with residency + transport must be refused for expert_peer (F7).
    mock_gpu_backend vk0(&vulkan_reg, "Vulkan0", "0000:05:00.0", 0);
    mock_gpu_backend vk1(&vulkan_reg, "Vulkan1", "0000:06:00.0", 1);
    llama_ssd_context vk_ctx(opts);
    vk_ctx.sources.resolve = ssd_ctx.sources.resolve;
    vk_ctx.attach_backend(&vk0.backend, LLAMA_SPLIT_MODE_NONE, false);
    must_throw([&] {
        vk_ctx.attach_backend(&vk1.backend, LLAMA_SPLIT_MODE_NONE, false, llama_ssd_context::backend_role::expert_peer);
    }, "same-registry discrete Vulkan pair with residency+transport must be refused as EP peer");

    // Same-registry discrete ROCm pair with residency + transport must be admitted as EP peer.
    mock_gpu_backend rocm0(&rocm_reg, "ROCm0", "0000:07:00.0", 0);
    mock_gpu_backend rocm1(&rocm_reg, "ROCm1", "0000:08:00.0", 1);
    llama_ssd_context rocm_ctx(opts);
    rocm_ctx.sources.resolve = ssd_ctx.sources.resolve;
    rocm_ctx.attach_backend(&rocm0.backend, LLAMA_SPLIT_MODE_NONE, false);
    rocm_ctx.attach_backend(&rocm1.backend, LLAMA_SPLIT_MODE_NONE, false, llama_ssd_context::backend_role::expert_peer);
    require(rocm_ctx.additional_devices.count(&rocm1.dev) == 1, "ROCm expert peer must be admitted");

    std::printf("case=expert_parallel_attach_backend status=PASS\n");
}

static void expert_parallel_workspace_admission_cases(ggml_backend_t cpu) {
    constexpr int latent = 1024, hidden = 1024, full_experts = 8, slots = 4;
    const auto configured = ssd::settings::parse("", "");
    require(bool(configured), "EP workspace settings failed");

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }), ggml_free);
    require(bool(meta), "EP workspace meta ctx failed");
    ggml_tensor * up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, latent, hidden, full_experts);
    ggml_tensor * down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_Q8_0, hidden, latent, full_experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    ssd::store::source_view unread;
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept { *fd = 0; *offset = uint64_t(expert) * bytes; *logical = bytes; return true; };
    const std::vector<ssd::store::expert_layout::routed_layer> routed = { { 0, { up, nullptr, down }, true, nullptr } };

    // Build a bounded process_arbiter with 12 MiB free below the hard cgroup/budget limit:
    // - Decode (4 tokens, 3 ranks) uses < 1 MiB total and fits cleanly across all 3 ranks.
    // - Large batch (8192 tokens, 3 ranks): rank 0 (no ep_partial, < 2 MiB) admits and allocates real VM pages,
    //   then rank 1 (32 MiB ep_partial) exceeds the remaining 12 MiB and is refused by the real arbiter,
    //   verifying cross-rank rollback and structured host deficit propagation.
    constexpr uint64_t MiB = 1ull << 20;
#if defined(__linux__)
    const uint64_t cgroup_limit_bytes = 532 * MiB;
    const uint64_t cgroup_used_bytes = 520 * MiB;
    auto owner = std::make_shared<ssd::host::process_arbiter>(
        [cgroup_limit_bytes, cgroup_used_bytes](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/ep-ws-test\n"; return true; }
            if (path == "/sys/fs/cgroup/ep-ws-test/memory.max") { out = std::to_string(cgroup_limit_bytes) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/ep-ws-test/memory.current") { out = std::to_string(cgroup_used_bytes) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/ep-ws-test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
            if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
            if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
            if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
            if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
            return false;
        });
    const auto & budget_settings = configured.value;
#else
#if defined(__APPLE__)
    constexpr const char * native_platform = "darwin";
#elif defined(_WIN32)
    constexpr const char * native_platform = "windows";
#else
    constexpr const char * native_platform = "linux";
#endif
    auto owner = std::make_shared<ssd::host::process_arbiter>();
    uint64_t used = 0;
    require(ssd::host::native::process_use(used, {}), "process_use failed");
    const uint64_t budget_mib = (used + 12 * MiB + MiB - 1) / MiB;
    const auto tight_cfg = ssd::settings::parse(
        "inferssd-settings 1\nhost.budget_mib = " + std::to_string(budget_mib) + "\n",
        "ep-ws.ssd", {}, native_platform);
    require(bool(tight_cfg), "non-Linux constrained budget settings failed");
    const auto & budget_settings = tight_cfg.value;
#endif

    std::vector<std::unique_ptr<ssd::host::context_client>> clients;
    std::vector<ssd::runtime_services> svcs(3);
    for (int r = 0; r < 3; ++r) {
        auto made = owner->make_client();
        require(bool(made), "arbiter make_client failed");
        clients.push_back(std::move(made.value));
        svcs[size_t(r)].host = clients.back().get();
    }

    llama_ssd_executor_group group;
    for (int r = 0; r < 3; ++r) {
        group.add(1, routed, budget_settings, svcs[size_t(r)], unread, false, nullptr, r, 3);
        if (r > 0) { group.primary().ep_peers.push_back(group.executors.back().get()); }
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    for (auto & exec : group.executors) { exec->bind_provider(cpu_reg); }

    std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> nodes;
    auto n0 = std::make_unique<llama_ssd_cpu_sink_node>();
    n0->runtime = &group.primary();
    n0->activation.kind = SSD_CPU_SINK_ACTIVATION_RELU_SQR;
    n0->layer = 0;
    n0->slots = slots;
    n0->hint_slots = slots;
    n0->post_exp_norm = true;
    n0->up_bias = true;
    n0->down_bias = true;
    n0->up_scale = true;
    n0->down_scale = true;
    n0->prefill = false; // decode node!
    nodes.push_back(std::move(n0));

    // 1) Decode EP workspace admission (prefill_tokens=0, ep_tokens=4) succeeds and reserves exact VM scratch.
    ssd_reserve_failure ws_fail = {};
    require(group.reserve_workspace(0, 4, true, nodes, &ws_fail), "decode EP workspace admission failed");
    require(group.executors[0]->ep_partial.capacity() == 0, "rank 0 must not allocate ep_partial");
    require(group.executors[1]->ep_partial.capacity() == 4 * latent &&
            group.executors[2]->ep_partial.capacity() == 4 * latent,
        "peer ranks must reserve ep_partial for decode tokens");
    for (const auto & exec : group.executors) {
        require(exec->ep_ids.capacity() == 4 * slots && exec->ep_hint.capacity() == 4 * slots,
            "all EP ranks must reserve route and hint scratch");
        require(exec->ep_workspace_bytes() > 0, "EP workspace byte accounting must be non-zero");
    }

    // 2) release_workspace() must release every EP VM buffer back to 0 across all ranks.
    group.release_workspace();
    for (const auto & exec : group.executors) {
        require(exec->ep_workspace_bytes() == 0 && exec->ep_ids.capacity() == 0 && exec->ep_hint.capacity() == 0 &&
                exec->ep_partial.capacity() == 0 && exec->ep_post_norm.capacity() == 0 &&
                exec->ep_up_bias.capacity() == 0 && exec->ep_down_bias.capacity() == 0 &&
                exec->ep_scales.capacity() == 0,
            "release_workspace must free all EP scratch buffers");
    }

    // 3) Constrained budget refusal on real process_arbiter: rank 0 (< 2 MiB) admits, rank 1 (> 32 MiB including
    //    32 MiB ep_partial) exceeds the 12 MiB surplus, and reserve_workspace rolls back ALL ranks cleanly.
    ws_fail = {};
    const bool admitted_tight = group.reserve_workspace(0, 8192, true, nodes, &ws_fail);
    require(!admitted_tight, "constrained budget must refuse rank 1 EP workspace");
    require(ws_fail.host_pool && ws_fail.cause == SSD_RESERVE_FAIL_RESOURCE &&
            ws_fail.has_deficit && ws_fail.deficit_bytes > 0,
        "EP workspace refusal must propagate host resource deficit");
    for (const auto & exec : group.executors) {
        require(exec->ep_workspace_bytes() == 0 && exec->ep_ids.capacity() == 0 && exec->ep_partial.capacity() == 0 &&
                exec->ep_up_bias.capacity() == 0 && exec->ep_scales.capacity() == 0,
            "failed EP workspace reservation must roll back all ranks cleanly");
    }

    // 4) Subsequent smaller decode reservation succeeds cleanly after rollback, and cached-plan reuse (F5)
    //    growing back up to 4 rows succeeds while growing to 8192 rows refuses and rolls back all ranks.
    require(group.reserve_workspace(0, 1, false, nodes, &ws_fail),
        "decode EP workspace must succeed after constrained-budget rollback");
    require(group.reserve_workspace(0, 4, false, nodes, &ws_fail),
        "decode EP workspace reuse must grow from 1 to 4 rows");
    require(group.executors[1]->ep_partial.capacity() >= 4 * latent,
        "peer rank must cover grown 4-row decode plan");
    ws_fail = {};
    require(!group.reserve_workspace(0, 8192, false, nodes, &ws_fail),
        "cached-plan reuse exceeding budget must be refused");
    for (const auto & exec : group.executors) {
        require(exec->ep_workspace_bytes() == 0 && exec->ep_ids.capacity() == 0 && exec->ep_partial.capacity() == 0,
            "failed cached-plan EP reuse must roll back all ranks cleanly");
    }
    group.release_workspace();

    std::printf("case=expert_parallel_workspace_admission status=PASS\n");
}

static void expert_parallel_compute_cases(ggml_backend_t cpu) {
    constexpr int latent = 4, hidden = 4, full_experts = 7, slots = 3;
    const auto configured = ssd::settings::parse("inferssd-settings 1\n", "ep-unit.ssd");
    require(bool(configured), "EP unit settings rejected");
    ssd::runtime_services services;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(
        ggml_init({ ggml_tensor_overhead() * 16 + 4096, nullptr, false }), ggml_free);
    require(bool(meta), "EP unit metadata context failed");
    ggml_tensor * up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, latent, hidden, full_experts);
    ggml_tensor * down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, hidden, latent, full_experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");

    ssd::store::source_view unread = {};
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept {
        *fd = 7;
        *offset = uint64_t(expert) * uint64_t(bytes);
        *logical = bytes;
        return true;
    };
    const std::vector<ssd::store::expert_layout::routed_layer> routed = {
        { 0, { up, nullptr, down }, true, nullptr },
    };

    struct mock_ep_sink {
        int rank = 0;
        int shards = 1;
        int local_experts = 0;
        int runs = 0;
        int joined = 0;
        int expected_workers = 0;
        std::vector<int32_t> hint_ids;
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
    };

    static const auto mock_call_open = [](ssd_cpu_sink * p, int nth, char *, size_t) -> bool {
        auto & st = *reinterpret_cast<mock_ep_sink *>(p);
        std::lock_guard<std::mutex> lock(st.mu);
        st.expected_workers = nth - 1;
        st.joined = 0;
        st.open = true;
        st.cv.notify_all();
        return true;
    };
    static const auto mock_call_join = [](ssd_cpu_sink * p, int, int) {
        auto & st = *reinterpret_cast<mock_ep_sink *>(p);
        std::unique_lock<std::mutex> lock(st.mu);
        st.cv.wait(lock, [&] { return st.open; });
        ++st.joined;
        st.cv.notify_all();
        st.cv.wait(lock, [&] { return !st.open; });
    };
    static const auto mock_call_close = [](ssd_cpu_sink * p) {
        auto & st = *reinterpret_cast<mock_ep_sink *>(p);
        std::unique_lock<std::mutex> lock(st.mu);
        st.cv.wait(lock, [&] { return st.joined >= st.expected_workers; });
        st.open = false;
        st.cv.notify_all();
    };
    static const auto mock_prefetch_hint = [](ssd_cpu_sink * p, int32_t, const int32_t * ids, int count) {
        auto & st = *reinterpret_cast<mock_ep_sink *>(p);
        st.hint_ids.assign(ids, ids + count);
    };
    static const auto mock_run_activation = [](ssd_cpu_sink * p, int32_t, const float * input, const int32_t * ids,
            const float * weights, int nslots, const ssd_cpu_sink_activation * act, float * output,
            ssd_cpu_sink_stats * stats, char *, size_t) -> bool {
        auto & st = *reinterpret_cast<mock_ep_sink *>(p);
        ++st.runs;
        std::fill(output, output + latent, 0.0f);
        for (int s = 0; s < nslots; ++s) {
            const int32_t local_e = ids[s];
            if (local_e < 0) { continue; }
            require(local_e < st.local_experts, "EP local expert id out of shard bounds");
            const float up_b = act->up_bias[size_t(local_e) * hidden];
            const float dn_b = act->down_bias[size_t(local_e) * latent];
            const float up_s = act->up_scale[size_t(local_e)];
            const float dn_s = act->down_scale[size_t(local_e)];
            const float norm0 = act->post_exp_norm[size_t(local_e) * latent];
            for (int c = 0; c < latent; ++c) {
                output[c] += weights[s] * (input[c] + up_b * up_s + dn_b * dn_s + norm0);
            }
        }
        if (stats) { *stats = {}; }
        return true;
    };
    static const auto mock_destroy = [](ssd_cpu_sink *) {};
    static const auto mock_get_stats = [](ssd_cpu_sink *, ssd_cpu_sink_cache_stats * out) { if (out) { *out = {}; } };

    ssd::cpu::api_v2 mock_api = {};
    mock_api.call_open = mock_call_open;
    mock_api.call_join = mock_call_join;
    mock_api.call_close = mock_call_close;

    ggml_tensor * input = ggml_new_tensor_1d(meta.get(), GGML_TYPE_F32, latent);
    ggml_tensor * ids = ggml_new_tensor_2d(meta.get(), GGML_TYPE_I32, slots, 1);
    ggml_tensor * weights = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, slots, 1);
    ggml_tensor * norm = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, latent, full_experts);
    ggml_tensor * hint = ggml_new_tensor_2d(meta.get(), GGML_TYPE_I32, slots, 1);
    ggml_tensor * up_bias = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, hidden, full_experts);
    ggml_tensor * down_bias = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, latent, full_experts);
    ggml_tensor * scales = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, full_experts, 2);
    ggml_tensor * dst = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, latent, 1);

    for (int c = 0; c < latent; ++c) { static_cast<float *>(input->data)[c] = 0.25f * float(c + 1); }
    for (int e = 0; e < full_experts; ++e) {
        for (int h = 0; h < hidden; ++h) {
            static_cast<float *>(up_bias->data)[size_t(e) * hidden + h] = float(e + 1) * 10.0f;
        }
        for (int c = 0; c < latent; ++c) {
            static_cast<float *>(down_bias->data)[size_t(e) * latent + c] = float(e + 1) * 100.0f;
            static_cast<float *>(norm->data)[size_t(e) * latent + c] = float(e + 1) * 1000.0f;
        }
        static_cast<float *>(scales->data)[size_t(e)] = 1.0f + 0.1f * float(e);
        static_cast<float *>(scales->data)[size_t(full_experts + e)] = 2.0f + 0.1f * float(e);
    }

    dst->src[0] = input;
    dst->src[1] = ids;
    dst->src[2] = weights;
    dst->src[3] = norm;
    dst->src[4] = hint;
    dst->src[5] = up_bias;
    dst->src[6] = nullptr;
    dst->src[7] = down_bias;
    dst->src[8] = scales;

    auto run_ep_case = [&](int shards, int nth, const std::array<int32_t, slots> & route_ids,
            const std::array<float, slots> & route_w, const std::array<int32_t, slots> & hint_ids) {
        std::copy(route_ids.begin(), route_ids.end(), static_cast<int32_t *>(ids->data));
        std::copy(route_w.begin(), route_w.end(), static_cast<float *>(weights->data));
        std::copy(hint_ids.begin(), hint_ids.end(), static_cast<int32_t *>(hint->data));
        std::fill_n(static_cast<float *>(dst->data), latent, -999.0f);

        static auto mock_take_room = [](ssd_cpu_sink *, const ssd::settings::snapshot *,
                const ssd::runtime_services *, uint64_t, uint64_t, uint64_t) noexcept
                -> ssd::result<ssd::host::allocation_ticket> {
            return { ssd::host::allocation_ticket(), ssd::status::ok, {} };
        };
        mock_api.take_room = mock_take_room;
        (void) cpu;

        llama_ssd_executor_group group;
        std::vector<std::unique_ptr<mock_ep_sink>> states;
        for (int r = 0; r < shards; ++r) {
            group.add(1, routed, configured.value, services, unread, false, nullptr, r, shards);
            auto & exec = *group.executors.back();
            auto st = std::make_unique<mock_ep_sink>();
            st->rank = r;
            st->shards = shards;
            st->local_experts = exec.layout.abi()->experts;
            exec.sink = reinterpret_cast<ssd_cpu_sink *>(st.get());
            exec.cpu_api = &mock_api;
            exec.run_activation = mock_run_activation;
            exec.prefetch_hint = mock_prefetch_hint;
            exec.cache_get_stats = mock_get_stats;
            exec.destroy = mock_destroy;
            if (r > 0) { group.primary().ep_peers.push_back(&exec); }
            states.push_back(std::move(st));
        }
        require(group.slots_for(0, slots, 1) == nullptr, "EP must not enable mapped RAM slots");

        std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> nodes;
        auto node_ptr = std::make_unique<llama_ssd_cpu_sink_node>();
        auto & node = *node_ptr;
        node.runtime = &group.primary();
        node.activation.kind = SSD_CPU_SINK_ACTIVATION_RELU_SQR;
        node.layer = 0;
        node.slots = slots;
        node.hint_slots = slots;
        node.post_exp_norm = true;
        node.post_exp_norm_eps = 1e-6f;
        node.up_bias = true;
        node.down_bias = true;
        node.up_scale = true;
        node.down_scale = true;
        node.prefill = false;
        nodes.push_back(std::move(node_ptr));

        ssd_reserve_failure ws_fail = {};
        require(group.reserve_workspace(0, 1, true, nodes, &ws_fail),
            "EP scratch must be admitted before compute callback");

        std::vector<std::thread> workers;
        for (int ith = 1; ith < nth; ++ith) {
            workers.emplace_back([&, ith] { llama_ssd_cpu_sink_compute(dst, ith, nth, &node); });
        }
        llama_ssd_cpu_sink_compute(dst, 0, nth, &node);
        for (auto & t : workers) { t.join(); }

        for (int c = 0; c < latent; ++c) {
            float expected = 0.0f;
            for (int s = 0; s < slots; ++s) {
                const int e = route_ids[size_t(s)];
                const float up_b = float(e + 1) * 10.0f;
                const float dn_b = float(e + 1) * 100.0f;
                const float up_s = 1.0f + 0.1f * float(e);
                const float dn_s = 2.0f + 0.1f * float(e);
                const float norm0 = float(e + 1) * 1000.0f;
                expected += route_w[size_t(s)] * (0.25f * float(c + 1) + up_b * up_s + dn_b * dn_s + norm0);
            }
            const float actual = static_cast<const float *>(dst->data)[c];
            require(std::fabs(actual - expected) <= 1e-3f, "EP sharded output mismatch against reference");
        }
        for (int r = 0; r < shards; ++r) {
            const bool had_route = std::any_of(route_ids.begin(), route_ids.end(),
                [&](int32_t e) { return e % shards == r; });
            require(states[size_t(r)]->runs == (had_route ? 1 : 0), "EP zero-route rank must skip sink execution");
            if (had_route) {
                for (int32_t h : states[size_t(r)]->hint_ids) {
                    require(h >= 0 && h < states[size_t(r)]->local_experts, "EP prefetch hint out of shard bounds");
                }
            }
        }
        group.release_workspace();
        for (const auto & exec : group.executors) {
            require(exec->ep_workspace_bytes() == 0, "release_workspace must clear EP scratch after compute");
        }
    };

    // 2-way parallel (nth=4), 2-way sequential fallback (nth=1), 2-way zero-route peer (all even), 3-way mixed (nth=2)
    run_ep_case(2, 4, { 0, 3, 6 }, { 0.5f, 0.3f, 0.2f }, { 1, 2, 5 });
    run_ep_case(2, 1, { 1, 4, 5 }, { 0.4f, 0.4f, 0.2f }, { 0, 3, 6 });
    run_ep_case(2, 4, { 0, 2, 4 }, { 0.5f, 0.25f, 0.25f }, { 0, 2, 6 });
    run_ep_case(3, 2, { 0, 1, 5 }, { 0.2f, 0.5f, 0.3f }, { 2, 4, 6 });

    std::printf("case=expert_parallel_compute status=PASS\n");
}

// F5: Decode 4 -> 1 -> 4 rows hitting a cached scheduler plan must keep / re-admit EP scratch
// covering all 4 * slots routes before compute without asserting.
static void expert_parallel_cached_plan_reuse_cases(ggml_backend_t cpu) {
    constexpr int latent = 4, hidden = 4, full_experts = 16, slots = 8;
    const auto configured = ssd::settings::parse("inferssd-settings 1\n", "ep-cache.ssd");
    require(bool(configured), "EP cache settings rejected");
    ssd::runtime_services services;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(
        ggml_init({ ggml_tensor_overhead() * 16 + 4096, nullptr, true }), ggml_free);
    require(bool(meta), "EP cache metadata context failed");
    ggml_tensor * up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, latent, hidden, full_experts);
    ggml_tensor * gate = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, latent, hidden, full_experts);
    ggml_tensor * down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, hidden, latent, full_experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(gate, "blk.0.ffn_gate_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    ssd::store::source_view unread = {};
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept {
        *fd = 0; *offset = uint64_t(expert) * uint64_t(bytes); *logical = bytes; return true;
    };
    const std::vector<ssd::store::expert_layout::routed_layer> routed = { { 0, { up, gate, down } } };

    struct simple_sink { int rank = 0; int calls = 0; };
    static auto take_ok = [](ssd_cpu_sink *, const ssd::settings::snapshot *, const ssd::runtime_services *,
            uint64_t, uint64_t, uint64_t) noexcept -> ssd::result<ssd::host::allocation_ticket> {
        return { ssd::host::allocation_ticket(), ssd::status::ok, {} };
    };
    static ssd::cpu::api_v2 mock_api = {};
    mock_api.call_open = [](ssd_cpu_sink *, int, char *, size_t) -> bool { return true; };
    mock_api.call_join = [](ssd_cpu_sink *, int, int) {};
    mock_api.call_close = [](ssd_cpu_sink *) {};
    mock_api.take_room = take_ok;

    llama_ssd_executor_group group;
    simple_sink s0{ 0, 0 }, s1{ 1, 0 };
    simple_sink * sinks[2] = { &s0, &s1 };
    for (int r = 0; r < 2; ++r) {
        group.add(1, routed, configured.value, services, unread, false, nullptr, r, 2);
        auto & exec = *group.executors.back();
        exec.sink = reinterpret_cast<ssd_cpu_sink *>(sinks[r]);
        exec.cpu_api = &mock_api;
        exec.run_rows = [](ssd_cpu_sink * p, int32_t, const float * input, const int32_t * ids,
                const float * weights, int nslots, int rows, const ssd_cpu_sink_activation *, float * output,
                ssd_cpu_sink_stats * stats, char *, size_t) -> bool {
            auto & st = *reinterpret_cast<simple_sink *>(p);
            ++st.calls;
            std::fill(output, output + size_t(rows) * latent, 0.0f);
            for (int t = 0; t < rows; ++t) {
                for (int s = 0; s < nslots; ++s) {
                    const int32_t id = ids[t * nslots + s];
                    if (id < 0) { continue; }
                    const float tag = float(id * 2 + st.rank + 1);
                    for (int c = 0; c < latent; ++c) {
                        output[t * latent + c] += weights[t * nslots + s] * (input[t * latent + c] + tag);
                    }
                }
            }
            if (stats) { *stats = {}; }
            return true;
        };
        exec.run_activation = [](ssd_cpu_sink * p, int32_t, const float * input, const int32_t * ids,
                const float * weights, int nslots, const ssd_cpu_sink_activation *, float * output,
                ssd_cpu_sink_stats * stats, char *, size_t) -> bool {
            auto & st = *reinterpret_cast<simple_sink *>(p);
            ++st.calls;
            std::fill(output, output + latent, 0.0f);
            for (int s = 0; s < nslots; ++s) {
                if (ids[s] < 0) { continue; }
                const float tag = float(ids[s] * 2 + st.rank + 1);
                for (int c = 0; c < latent; ++c) { output[c] += weights[s] * (input[c] + tag); }
            }
            if (stats) { *stats = {}; }
            return true;
        };
        exec.cache_get_stats = [](ssd_cpu_sink *, ssd_cpu_sink_cache_stats * out) { if (out) { *out = {}; } };
        exec.destroy = [](ssd_cpu_sink *) {};
        if (r > 0) { group.primary().ep_peers.push_back(&exec); }
    }

    // Build two real MoE decode graphs (4 rows and 1 row) on one scheduler and detach/swap the 4-row plan.
    ggml_backend_t backends[] = { cpu };
    ggml_backend_buffer_type_t bufts[] = { ggml_backend_cpu_buffer_type() };
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
        ggml_backend_sched_new(backends, bufts, 1, 2048, false, false), ggml_backend_sched_free);
    require(bool(sched), "EP cache scheduler creation failed");
    llama_adapter_loras loras;

    std::vector<float> inp4_buf(4 * latent, 0.0f);
    std::vector<float> logits4_buf(4 * full_experts, 0.0f);
    std::vector<float> inp1_buf(1 * latent, 0.0f);
    std::vector<float> logits1_buf(1 * full_experts, 0.0f);

    auto build_decode_plan = [&](llm_graph_result & res, int ntokens, std::vector<float> & inp_buf,
            std::vector<float> & logits_buf, ggml_tensor *& out_sink) {
        llm_graph_params params = {};
        params.arch = LLM_ARCH_DEEPSEEK41;
        params.hparams.n_embd = latent;
        params.hparams.n_layer = 1;
        params.hparams.n_expert = full_experts;
        params.hparams.n_expert_used = slots;
        params.hparams.n_head_arr.fill(1);
        params.hparams.n_head_kv_arr.fill(1);
        params.hparams.n_embd_head_k_full = latent;
        params.hparams.n_embd_head_v_full = latent;
        params.hparams.swiglu_clamp_exp.fill(7.0f);
        params.cparams.n_ctx = params.cparams.n_ctx_seq = 128;
        params.cparams.n_batch = params.cparams.n_ubatch = 64;
        params.cparams.n_seq_max = 1;
        params.cparams.causal_attn = true;
        params.ubatch.b_equal_seqs = 1;
        params.ubatch.n_tokens = params.ubatch.n_seq_tokens = ntokens;
        params.ubatch.n_seqs = params.ubatch.n_seqs_unq = 1;
        params.ubatch.data = std::make_shared<llama_ubatch::data_t>();
        params.ubatch.data->seq_id_unq.push_back(0);
        params.ubatch.seq_id_unq = params.ubatch.data->seq_id_unq.data();
        params.gtype = LLM_GRAPH_TYPE_DEFAULT;
        params.sched = sched.get();
        params.backend_cpu = cpu;
        params.loras = &loras;
        params.n_outputs = 1;
        params.cpu_sink_prefill = false;
        params.cpu_sink_decode = true;
        params.cpu_sink_runtime = &group;
        params.res = &res;

        llm_graph_context gctx(params);
        ggml_context * ctx = res.get_ctx();
        ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, latent, ntokens);
        ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, full_experts, ntokens);
        inp->data = inp_buf.data();
        logits->data = logits_buf.data();
        ggml_tensor * u = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, latent, hidden, full_experts);
        ggml_tensor * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, latent, hidden, full_experts);
        ggml_tensor * d = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, latent, full_experts);
        ggml_set_name(u, "blk.0.ffn_up_exps.weight");
        ggml_set_name(g, "blk.0.ffn_gate_exps.weight");
        ggml_set_name(d, "blk.0.ffn_down_exps.weight");
        out_sink = gctx.build_moe_ffn(inp, nullptr, u, g, d, nullptr,
            full_experts, slots, LLM_FFN_SILU, true, 1.0f, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, 0, logits);
        ggml_build_forward_expand(res.get_gf(), out_sink);
        require(res.cpu_sink_nodes.size() == 1, "decode plan must emit one CPU sink node");
    };

    llm_graph_result res4(2048);
    ggml_tensor * sink4 = nullptr;
    build_decode_plan(res4, 4, inp4_buf, logits4_buf, sink4);
    ssd_reserve_failure ws_fail = {};
    require(group.reserve_workspace(0, 4, false, res4.cpu_sink_nodes, &ws_fail), "4-row EP reserve failed");
    require(ggml_backend_sched_alloc_graph(sched.get(), res4.get_gf()), "4-row sched alloc failed");
    ggml_backend_sched_plan_t cached_plan4 = ggml_backend_sched_plan_detach(sched.get());
    require(cached_plan4 != nullptr, "detach 4-row cached plan failed");

    // 1-row build with ep_exact=false must keep >= 4-row capacity.
    llm_graph_result res1(2048);
    ggml_tensor * sink1 = nullptr;
    ggml_backend_sched_reset(sched.get());
    build_decode_plan(res1, 1, inp1_buf, logits1_buf, sink1);
    require(group.reserve_workspace(0, 1, false, res1.cpu_sink_nodes, &ws_fail), "1-row EP reserve failed");
    require(group.executors[0]->ep_ids.capacity() >= 4 * slots &&
            group.executors[1]->ep_partial.capacity() >= 4 * latent,
        "1-row decode must not shrink cached 4-row EP scratch");
    require(ggml_backend_sched_alloc_graph(sched.get(), res1.get_gf()), "1-row sched alloc failed");

    // Explicitly force shrinkage to 1-row (reproducing exact F5 shrinkage) AND full release,
    // then swap the cached 4-row plan back in and verify reuse re-admission + 4-row compute succeed.
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) {
            require(group.reserve_workspace(0, 1, true, res1.cpu_sink_nodes, &ws_fail), "exact 1-row shrink failed");
            require(group.executors[0]->ep_ids.capacity() == 1 * slots, "expected 1-row shrunk capacity");
        } else {
            group.release_workspace();
            require(group.executors[0]->ep_ids.capacity() == 0, "expected cleared capacity");
        }
        require(ggml_backend_sched_plan_swap(sched.get(), cached_plan4), "swap back 4-row cached plan failed");
        require(group.reserve_workspace(0, 4, false, res4.cpu_sink_nodes, &ws_fail),
            "cached 4-row plan reuse must re-admit 32-ID EP scratch");
        require(group.executors[0]->ep_ids.capacity() >= 4 * slots &&
                group.executors[1]->ep_ids.capacity() >= 4 * slots &&
                group.executors[1]->ep_partial.capacity() >= 4 * latent,
            "re-admitted EP scratch must cover all 4 cached rows");

        // Populate sink4 inputs (4 rows x 8 slots = 32 routes) and execute EP compute callback directly.
        auto * in_data = static_cast<float *>(sink4->src[0]->data);
        auto * id_data = static_cast<int32_t *>(sink4->src[1]->data);
        auto * wt_data = static_cast<float *>(sink4->src[2]->data);
        auto * out_data = static_cast<float *>(sink4->data);
        for (int t = 0; t < 4; ++t) {
            for (int c = 0; c < latent; ++c) { in_data[t * latent + c] = 0.5f * float(t + c + 1); }
            for (int s = 0; s < slots; ++s) {
                id_data[t * slots + s] = (t * slots + s) % full_experts;
                wt_data[t * slots + s] = 0.125f;
            }
        }
        std::fill_n(out_data, 4 * latent, -1.0f);
        std::thread t1([&] { llama_ssd_cpu_sink_compute(sink4, 1, 2, res4.cpu_sink_nodes[0].get()); });
        llama_ssd_cpu_sink_compute(sink4, 0, 2, res4.cpu_sink_nodes[0].get());
        t1.join();
        for (int t = 0; t < 4; ++t) {
            for (int c = 0; c < latent; ++c) {
                float expected = 0.0f;
                for (int s = 0; s < slots; ++s) {
                    const int e = (t * slots + s) % full_experts;
                    expected += 0.125f * (0.5f * float(t + c + 1) + float(e + 1));
                }
                require(std::fabs(out_data[t * latent + c] - expected) <= 1e-4f,
                    "cached 4-row EP decode output mismatch");
            }
        }
        // Swap cached_plan4 back out so cached_plan4 remains valid for the next iteration / cleanup.
        require(ggml_backend_sched_plan_swap(sched.get(), cached_plan4), "restore 1-row plan failed");
    }
    ggml_backend_sched_plan_free(cached_plan4);
    group.release_workspace();
    std::printf("case=expert_parallel_cached_plan_reuse status=PASS\n");
}

// F6 (EP coordinator partitioning + undersized attached pool validation) & F8 (non-double-counted elapsed wall time + retained per-rank metrics).
static void expert_parallel_participants_and_timing_cases(ggml_backend_t cpu) {
    constexpr int latent = 4, hidden = 4, full_experts = 6, slots = 3;
    ssd::runtime_services services;

    std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(
        ggml_init({ ggml_tensor_overhead() * 8 + 2048, nullptr, false }), ggml_free);
    require(bool(meta), "EP timing meta failed");
    ggml_tensor * up = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, latent, hidden, full_experts);
    ggml_tensor * down = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, hidden, latent, full_experts);
    ggml_set_name(up, "blk.0.ffn_up_exps.weight");
    ggml_set_name(down, "blk.0.ffn_down_exps.weight");
    ssd::store::source_view unread = {};
    unread.resolve = [](void *, const char *, int expert, size_t bytes, int64_t, int * fd, uint64_t * offset,
            size_t * logical) noexcept {
        *fd = 0; *offset = uint64_t(expert) * uint64_t(bytes); *logical = bytes; return true;
    };
    const std::vector<ssd::store::expert_layout::routed_layer> routed = { { 0, { up, nullptr, down }, true, nullptr } };

    ggml_tensor * inp = ggml_new_tensor_1d(meta.get(), GGML_TYPE_F32, latent);
    ggml_tensor * ids = ggml_new_tensor_2d(meta.get(), GGML_TYPE_I32, slots, 1);
    ggml_tensor * wts = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, slots, 1);
    ggml_tensor * dst = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, latent, 1);
    for (int c = 0; c < latent; ++c) { static_cast<float *>(inp->data)[c] = 1.0f; }
    int32_t rids[slots] = { 0, 1, 2 };
    float rwts[slots] = { 0.5f, 0.3f, 0.2f };
    std::copy_n(rids, slots, static_cast<int32_t *>(ids->data));
    std::copy_n(rwts, slots, static_cast<float *>(wts->data));
    dst->src[0] = inp; dst->src[1] = ids; dst->src[2] = wts;

    struct timing_sink {
        int rank = 0;
        int last_nth = 0;
        int joined = 0;
        int expected_workers = 0;
        int sleep_ms = 0;
        std::atomic<int> * overlap_barrier = nullptr;
        int overlap_target = 0;
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
    };
    static ssd::cpu::api_v2 mock_api = {};
    mock_api.call_open = [](ssd_cpu_sink * p, int nth, char *, size_t) -> bool {
        auto & st = *reinterpret_cast<timing_sink *>(p);
        std::lock_guard<std::mutex> lock(st.mu);
        st.last_nth = nth;
        st.expected_workers = nth - 1;
        st.joined = 0;
        st.open = true;
        st.cv.notify_all();
        return true;
    };
    mock_api.call_join = [](ssd_cpu_sink * p, int, int) {
        auto & st = *reinterpret_cast<timing_sink *>(p);
        std::unique_lock<std::mutex> lock(st.mu);
        st.cv.wait(lock, [&] { return st.open; });
        ++st.joined;
        st.cv.notify_all();
        st.cv.wait(lock, [&] { return !st.open; });
    };
    mock_api.call_close = [](ssd_cpu_sink * p) {
        auto & st = *reinterpret_cast<timing_sink *>(p);
        std::unique_lock<std::mutex> lock(st.mu);
        st.cv.wait(lock, [&] { return st.joined >= st.expected_workers; });
        st.open = false;
        st.cv.notify_all();
    };
    mock_api.take_room = [](ssd_cpu_sink *, const ssd::settings::snapshot *, const ssd::runtime_services *,
            uint64_t, uint64_t, uint64_t) noexcept -> ssd::result<ssd::host::allocation_ticket> {
        return { ssd::host::allocation_ticket(), ssd::status::ok, {} };
    };

    auto run_case = [&](int shards, int nth, int fixed_participants, int sleep_ms, bool sync_overlap,
            const std::vector<int> & expected_rank_nth) -> std::pair<double, std::vector<double>> {
        const auto cfg = ssd::settings::parse(
            "inferssd-settings 1\ncpu.decode_participants = " + std::to_string(fixed_participants) + "\n",
            "ep-part.ssd");
        require(bool(cfg), "EP participants settings rejected");

        llama_ssd_executor_group group;
        std::vector<std::unique_ptr<timing_sink>> states;
        std::atomic<int> arrived{ 0 };
        for (int r = 0; r < shards; ++r) {
            group.add(1, routed, cfg.value, services, unread, false, nullptr, r, shards);
            auto & exec = *group.executors.back();
            auto st = std::make_unique<timing_sink>();
            st->rank = r;
            st->sleep_ms = sleep_ms;
            if (sync_overlap) {
                st->overlap_barrier = &arrived;
                st->overlap_target = shards;
            }
            exec.sink = reinterpret_cast<ssd_cpu_sink *>(st.get());
            exec.cpu_api = &mock_api;
            exec.run_activation = [](ssd_cpu_sink * p, int32_t, const float *, const int32_t *, const float *, int,
                    const ssd_cpu_sink_activation *, float * output, ssd_cpu_sink_stats * stats, char *, size_t) -> bool {
                auto & st = *reinterpret_cast<timing_sink *>(p);
                if (st.overlap_barrier) {
                    st.overlap_barrier->fetch_add(1, std::memory_order_acq_rel);
                    while (st.overlap_barrier->load(std::memory_order_acquire) < st.overlap_target) {
                        std::this_thread::yield();
                    }
                }
                if (st.sleep_ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(st.sleep_ms));
                }
                std::fill(output, output + latent, float(st.rank + 1));
                if (stats) {
                    *stats = {};
                    stats->total_us = double(st.sleep_ms) * 1000.0;
                }
                return true;
            };
            exec.cache_get_stats = [](ssd_cpu_sink *, ssd_cpu_sink_cache_stats * out) { if (out) { *out = {}; } };
            exec.destroy = [](ssd_cpu_sink *) {};
            if (r > 0) { group.primary().ep_peers.push_back(&exec); }
            states.push_back(std::move(st));
        }

        std::string err;
        require(group.validate_decode_threads(nth, &err), "valid fixed decode_participants must pass pre-check");
        if (fixed_participants > 1) {
            std::string bad_err;
            require(!group.validate_decode_threads(fixed_participants - 1, &bad_err) && !bad_err.empty(),
                "fixed decode_participants > nth must be refused before execution");
        }

        std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> nodes;
        auto node_ptr = std::make_unique<llama_ssd_cpu_sink_node>();
        node_ptr->runtime = &group.primary();
        node_ptr->activation.kind = SSD_CPU_SINK_ACTIVATION_RELU_SQR;
        node_ptr->layer = 0;
        node_ptr->slots = slots;
        node_ptr->prefill = false;
        nodes.push_back(std::move(node_ptr));
        ssd_reserve_failure ws_fail = {};
        require(group.reserve_workspace(0, 1, false, nodes, &ws_fail), "EP participants reserve failed");

        std::vector<std::thread> workers;
        for (int ith = 1; ith < nth; ++ith) {
            workers.emplace_back([&, ith] { llama_ssd_cpu_sink_compute(dst, ith, nth, nodes[0].get()); });
        }
        llama_ssd_cpu_sink_compute(dst, 0, nth, nodes[0].get());
        for (auto & t : workers) { t.join(); }

        for (int r = 0; r < shards; ++r) {
            require(states[size_t(r)]->last_nth == expected_rank_nth[size_t(r)],
                "unexpected EP rank team thread count under cpu.decode_participants");
        }
        std::vector<double> rank_us;
        for (const auto & exec : group.executors) { rank_us.push_back(exec->total_us); }
        const double wall_us = group.total_us();
        group.release_workspace();
        return { wall_us, rank_us };
    };

    // F6: even teams (ep=2, nth=4, fixed=4 -> 2+2), uneven subset (ep=2, nth=5, fixed=3 -> 2+1),
    // sequential peer (ep=2, nth=4, fixed=1 -> 1+1), mixed parallel+sequential (ep=3, nth=2, fixed=2 -> 1+1+1).
    (void) run_case(2, 4, 4, 0, false, { 2, 2 });
    (void) run_case(2, 5, 3, 0, false, { 2, 1 });
    (void) run_case(2, 4, 1, 0, false, { 1, 1 });
    (void) run_case(3, 2, 2, 0, false, { 1, 1, 1 });

    // F6 attached undersized ggml_threadpool regression: requested n_threads=4 with cpu.decode_participants=4
    // and ep=2, but an attached 2-thread ggml_threadpool reduces effective CPU threads to 2.
    // Validation against effective_cpu_threads must refuse BEFORE graph execution (no GGML_ABORT),
    // while an attached 4-thread pool succeeds and runs through real ggml_graph_compute.
    {
        const auto cfg = ssd::settings::parse(
            "inferssd-settings 1\ncpu.decode_participants = 4\n", "ep-tp-attach.ssd");
        require(bool(cfg), "EP attached pool settings rejected");
        llama_ssd_executor_group group;
        std::vector<std::unique_ptr<timing_sink>> states;
        for (int r = 0; r < 2; ++r) {
            group.add(1, routed, cfg.value, services, unread, false, nullptr, r, 2);
            auto & exec = *group.executors.back();
            auto st = std::make_unique<timing_sink>();
            st->rank = r;
            exec.sink = reinterpret_cast<ssd_cpu_sink *>(st.get());
            exec.cpu_api = &mock_api;
            exec.run_activation = [](ssd_cpu_sink * p, int32_t, const float *, const int32_t *, const float *, int,
                    const ssd_cpu_sink_activation *, float * output, ssd_cpu_sink_stats * stats, char *, size_t) -> bool {
                auto & st = *reinterpret_cast<timing_sink *>(p);
                std::fill(output, output + latent, float(st.rank + 1));
                if (stats) { *stats = {}; }
                return true;
            };
            exec.cache_get_stats = [](ssd_cpu_sink *, ssd_cpu_sink_cache_stats * out) { if (out) { *out = {}; } };
            exec.destroy = [](ssd_cpu_sink *) {};
            if (r > 0) { group.primary().ep_peers.push_back(&exec); }
            states.push_back(std::move(st));
        }

        ggml_threadpool_params p2 = ggml_threadpool_params_default(2);
        std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool2(
            ggml_threadpool_new(&p2), ggml_threadpool_free);
        require(bool(pool2), "2-thread ggml_threadpool_new failed");
        require(ggml_threadpool_get_n_threads(pool2.get()) == 2, "ggml_threadpool_get_n_threads(pool2) must be 2");

        ggml_backend_cpu_set_threadpool(cpu, pool2.get());
        const int eff_undersized = llama_ssd_executor_group::effective_cpu_threads(cpu, pool2.get(), 4);
        require(eff_undersized == 2, "undersized 2-thread attached pool must clamp effective threads from 4 to 2");
        std::string tp_err;
        require(!group.validate_decode_threads(eff_undersized, &tp_err) &&
                tp_err.find("exceeds the call's 2 decode threads") != std::string::npos,
            "undersized attached pool must fail pre-execution validation instead of aborting in callback");

        ggml_threadpool_params p4 = ggml_threadpool_params_default(4);
        std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool4(
            ggml_threadpool_new(&p4), ggml_threadpool_free);
        require(bool(pool4), "4-thread ggml_threadpool_new failed");
        require(llama_ssd_executor_group::effective_cpu_threads(cpu, pool4.get(), 4) == 4 &&
                llama_ssd_executor_group::effective_cpu_threads(cpu, nullptr, 4) == 4,
            "4-thread or null pool must preserve requested 4 threads");
        require(group.validate_decode_threads(
                llama_ssd_executor_group::effective_cpu_threads(cpu, pool4.get(), 4), &tp_err),
            "4-thread attached pool must pass validation for decode_participants=4");

        // Execute EP custom node through real ggml_graph_compute on the attached 4-thread pool.
        std::vector<std::unique_ptr<llama_ssd_cpu_sink_node>> nodes;
        auto node_ptr = std::make_unique<llama_ssd_cpu_sink_node>();
        node_ptr->runtime = &group.primary();
        node_ptr->activation.kind = SSD_CPU_SINK_ACTIVATION_RELU_SQR;
        node_ptr->layer = 0;
        node_ptr->slots = slots;
        node_ptr->prefill = false;
        nodes.push_back(std::move(node_ptr));
        ssd_reserve_failure ws_fail = {};
        require(group.reserve_workspace(0, 1, false, nodes, &ws_fail), "EP attached-pool reserve failed");

        std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx(
            ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 4096, nullptr, false }), ggml_free);
        require(bool(gctx), "EP attached-pool graph ctx failed");
        ggml_tensor * args[3] = { inp, ids, wts };
        ggml_tensor * out_t = ggml_custom_4d(gctx.get(), GGML_TYPE_F32, latent, 1, 1, 1, args, 3,
            llama_ssd_cpu_sink_compute, GGML_N_TASKS_MAX, nodes[0].get());
        ggml_cgraph * gf = ggml_new_graph(gctx.get());
        ggml_build_forward_expand(gf, out_t);
        ggml_cplan plan = ggml_graph_plan(gf, 4, pool4.get());
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        require(ggml_graph_compute(gf, &plan) == GGML_STATUS_SUCCESS, "EP attached-pool ggml_graph_compute failed");
        require(states[0]->last_nth == 2 && states[1]->last_nth == 2,
            "EP 4-thread attached pool must assign 2 threads per rank");
        for (int c = 0; c < latent; ++c) {
            require(std::fabs(static_cast<const float *>(out_t->data)[c] - 3.0f) <= 1e-4f,
                "EP attached-pool output sum mismatch");
        }
        ggml_backend_cpu_set_threadpool(cpu, nullptr);
        group.release_workspace();
    }

    // F8 concurrent: two overlapping 25 ms ranks must report ~25 ms elapsed (not 50 ms), while each rank keeps 25 ms.
    const auto t_par_start = ggml_time_us();
    const auto [par_us, par_ranks] = run_case(2, 4, 0, 25, true, { 2, 2 });
    const double par_outer_us = double(ggml_time_us() - t_par_start);
    require(par_ranks.size() == 2 && par_ranks[0] == 25000.0 && par_ranks[1] == 25000.0,
        "concurrent EP must retain separate per-rank total_us");
    require(par_us >= 20000.0 && par_us < 45000.0 && par_us <= par_outer_us + 2000.0,
        "concurrent EP group.total_us() must account overlapping wall time once per node");

    // F8 sequential: two 15 ms ranks running sequentially on nth=1 must report ~30 ms elapsed (both ranks).
    const auto t_seq_start = ggml_time_us();
    const auto [seq_us, seq_ranks] = run_case(2, 1, 0, 15, false, { 1, 1 });
    const double seq_outer_us = double(ggml_time_us() - t_seq_start);
    require(seq_ranks.size() == 2 && seq_ranks[0] == 15000.0 && seq_ranks[1] == 15000.0,
        "sequential EP must retain separate per-rank total_us");
    require(seq_us >= 27000.0 && seq_us <= seq_outer_us + 2000.0,
        "sequential EP group.total_us() must cover all sequential ranks through combination");

    std::printf("case=expert_parallel_participants_and_timing status=PASS\n");
}

int main() {
    try {
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);
        require(bool(cpu), "CPU backend initialization failed");
        graph_case(cpu.get(), 0, true, false, "prefill_empty_output");
        graph_case(cpu.get(), 25, true, false, "prefill_ub25");
        graph_case(cpu.get(), 64, true, false, "prefill_ub64");
        graph_case(cpu.get(), 1, true, false, "prefill_single_token_tail");
        graph_case(cpu.get(), 1, false, true, "decode_one");
        graph_case(cpu.get(), 2, false, false, "disabled_two");
        graph_case(cpu.get(), 2, false, true, "decode_two_rows");
        graph_case(cpu.get(), 64, true, false, "qwen4exp_prefill_ub64", GGML_TYPE_Q8_0, LLM_ARCH_QWEN4EXP);
        graph_case(cpu.get(), 1, false, true, "qwen4exp_decode_one", GGML_TYPE_Q8_0, LLM_ARCH_QWEN4EXP);
        graph_case(cpu.get(), 2, false, true, "qwen4exp_decode_two_rows", GGML_TYPE_Q8_0, LLM_ARCH_QWEN4EXP);
        graph_case(cpu.get(), 64, true, false, "qwen35moe_prefill_ub64", GGML_TYPE_Q8_0, LLM_ARCH_QWEN35MOE);
        graph_case(cpu.get(), 1, false, true, "qwen35moe_decode_one", GGML_TYPE_Q8_0, LLM_ARCH_QWEN35MOE);
        // up and gate of different types, as Qwen3.8-Flash-Next UD-IQ1_S's layer 18 (an IQ2_XXS up beside an IQ2_S
        // gate): the graph hands them to the sink like any other, whose executors check the types
        graph_case(cpu.get(), 64, true, false, "qwen4exp_mixed_up_gate_prefill_ub64", GGML_TYPE_IQ2_XXS, LLM_ARCH_QWEN4EXP,
            GGML_TYPE_IQ2_S);
        graph_case(cpu.get(), 1, false, true, "qwen4exp_mixed_up_gate_decode_one", GGML_TYPE_IQ2_XXS, LLM_ARCH_QWEN4EXP,
            GGML_TYPE_IQ2_S);
        graph_case(cpu.get(), 64, true, false, "ep2_prefill_ub64", GGML_TYPE_MXFP4, LLM_ARCH_DEEPSEEK41,
            GGML_TYPE_COUNT, 2);
        graph_case(cpu.get(), 1, false, true, "ep2_decode_one", GGML_TYPE_MXFP4, LLM_ARCH_DEEPSEEK41,
            GGML_TYPE_COUNT, 2);
        graph_case(cpu.get(), 1, false, true, "ep3_decode_one", GGML_TYPE_Q8_0, LLM_ARCH_QWEN35MOE,
            GGML_TYPE_COUNT, 3);
        grovemoe_chexps_separation_case(cpu.get(), 4, false);
        grovemoe_chexps_separation_case(cpu.get(), 4, true);
        grovemoe_chexps_separation_case(cpu.get(), 1, false);
        grovemoe_chexps_separation_case(cpu.get(), 1, true);
        metis16_looped_latent_case(cpu.get());
        multi_chunk_prefill_rearm_and_tier_avail_cases();
        expert_parallel_device_selection_cases();
        expert_parallel_attach_backend_cases();
        expert_parallel_workspace_admission_cases(cpu.get());
        expert_parallel_compute_cases(cpu.get());
        expert_parallel_cached_plan_reuse_cases(cpu.get());
        expert_parallel_participants_and_timing_cases(cpu.get());
        std::printf("CPU_PREFILL_GRAPH_OK execution=not_run kda_validation=not_run\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "CPU_PREFILL_GRAPH_FAILED: %s\n", e.what());
        return 1;
    }
}
