// Build the actual MoE frontend graphs using tiny metadata. No model is loaded,
// no graph is executed, and only the CPU backend is initialized.
#include "llama-graph.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../../src/ssd/cpu-runtime.h"
#include "../../src/ssd/model-source.h"
#include "ggml-ssd/host/arbiter.h"
#include "test-resources.h"

#include <cstdio>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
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
        ggml_type weight_type = GGML_TYPE_MXFP4, llm_arch arch = LLM_ARCH_DEEPSEEK41, ggml_type gate_type = GGML_TYPE_COUNT) {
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
    runtime.add(1, routed, configured.value, services, unread);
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
    const std::vector<ssd::store::expert_layout::routed_layer> remaining = {
        { 1, { meta_roles[0], meta_roles[1], meta_roles[2] } },
        { 2, { meta_roles[0], meta_roles[1], meta_roles[2] } },
    };
    runtime.add(1, remaining, configured.value, services, unread);
    require(runtime.by_layer[0] != runtime.by_layer[1] && runtime.by_layer[1] == runtime.by_layer[2],
            "a routed layer must borrow the executor that owns it");
    require(!runtime.can_prefetch_after(0) && runtime.can_prefetch_after(1),
            "read-ahead must stay on the owning device");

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

    // Production CPU sink with services.probe_mode = true and vram.budget = auto must suppress
    // dynamic VRAM tier creation (never calling gpu->api->create or gpu->settings->create).
    {
        static int vram_create_calls = 0;
        vram_create_calls = 0;
        static const ssd_vram_tier_api probe_api = {
            3, sizeof(ssd_vram_tier_api),
            [](uint64_t, char *, size_t) -> void * {
                ++vram_create_calls;
                return nullptr;
            },
            [](void *) {},
            [](void *, const ssd_expert_layout *, char *, size_t) -> int { return 0; },
            [](void *, uint64_t, uint64_t, int, char *, size_t) -> int { return 0; },
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int, char *, size_t) -> int { return 0; },
            [](void *, float *, size_t, char *, size_t) -> int { return 0; },
            [](void *, char *, size_t) -> int { return 0; },
        };
        static ssd_vram_prefill_api probe_prefill = {};
        probe_prefill.version = 12;
        probe_prefill.size = sizeof(probe_prefill);
        static const ssd::gpu::settings_api probe_settings = {
            3, sizeof(ssd::gpu::settings_api), sizeof(ssd::runtime_services),
            [](const ssd::settings::snapshot *, const ssd::runtime_services *, char *, size_t) noexcept -> void * {
                ++vram_create_calls;
                return nullptr;
            },
        };

        ssd::gpu::provider_v1 uma_probe_provider = make_provider(/*residency=*/true, /*elastic=*/true, /*unified=*/true);
        uma_probe_provider.api = &probe_api;
        uma_probe_provider.prefill = &probe_prefill;
        uma_probe_provider.settings = &probe_settings;
        uma_probe_provider.stream = [](ggml_backend_t) -> void * { return nullptr; };
        uma_probe_provider.device_ordinal = [](ggml_backend_t) { return 0; };
        uma_probe_provider.attach_services = [](ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept {
            return true;
        };

        const std::string probe_path = test_resources::temp_file("ssd-probe-mode");
        const size_t role_bytes = std::max<size_t>(
            ggml_nbytes(up) / size_t(experts),
            std::max<size_t>(ggml_nbytes(gate) / size_t(experts), ggml_nbytes(down) / size_t(experts)));
        const size_t file_bytes = (role_bytes + 4095) / 4096 * 4096;
        {
            std::vector<char> zeros(file_bytes, 0);
            std::ofstream out(probe_path, std::ios::binary | std::ios::trunc);
            out.write(zeros.data(), std::streamsize(zeros.size()));
            require(bool(out), "probe_mode direct temp file write failed");
        }
        const int direct_fd = test_resources::open_direct(probe_path);
        struct direct_guard {
            int fd;
            std::string path;
            ~direct_guard() {
                if (fd >= 0) { test_resources::fd_close(fd); }
                test_resources::remove_file(path);
            }
        } probe_file_guard { direct_fd, probe_path };
        require(direct_fd >= 0, "probe_mode direct temp file open failed");

        ssd::store::source_view direct_source;
        direct_source.userdata = const_cast<int *>(&direct_fd);
        direct_source.resolve = [](void * ud, const char *, int, size_t bytes, int64_t, int * fd, uint64_t * offset,
                size_t * logical) noexcept {
            *fd = *static_cast<const int *>(ud);
            *offset = 0;
            *logical = bytes;
            return true;
        };

        auto arbiter = std::make_shared<ssd::host::process_arbiter>();
        auto client = arbiter->make_client();
        require(bool(client), "probe_mode host client creation failed");

        ssd::runtime_services services;
        services.host = client.value.get();
        services.source = &direct_source;
        services.gpu = &uma_probe_provider;
        services.gpu_device = 0;
        services.device_shares_host_memory = true;
        services.probe_mode = true;

        auto layout = ssd::store::expert_layout::build(routed, direct_source);
        auto * reg = ggml_backend_reg_by_name("CPU");
        require(reg != nullptr, "CPU backend registry missing");
        const auto get_api = reinterpret_cast<ssd::cpu::get_api_v2>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_ssd_api_v2"));
        const auto * api = get_api ? get_api() : nullptr;
        require(ssd::cpu::valid(api), "CPU SSD executor API missing");

        char err[512] = {};
        ssd_cpu_sink * sink = api->create(&configured.value, &services, layout.abi(), err, sizeof(err));
        if (sink == nullptr) {
            throw std::runtime_error(std::string("probe_mode production sink creation failed: ") + err);
        }
        require(vram_create_calls == 0, "probe_mode must suppress dynamic VRAM tier creation in production sink");
        api->destroy(sink);
    }

    std::printf("case=multi_chunk_prefill_rearm_and_tier_avail status=PASS\n");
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
        grovemoe_chexps_separation_case(cpu.get(), 4, false);
        grovemoe_chexps_separation_case(cpu.get(), 4, true);
        grovemoe_chexps_separation_case(cpu.get(), 1, false);
        grovemoe_chexps_separation_case(cpu.get(), 1, true);
        metis16_looped_latent_case(cpu.get());
        multi_chunk_prefill_rearm_and_tier_avail_cases();
        std::printf("CPU_PREFILL_GRAPH_OK execution=not_run kda_validation=not_run\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "CPU_PREFILL_GRAPH_FAILED: %s\n", e.what());
        return 1;
    }
}
