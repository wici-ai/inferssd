// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "magi2-preview-pipeline.h"
#include "ggml-backend.h"
#include "../../ggml/src/ggml-ssd/host/arbiter.h"

#include <functional>

class llama_magi2_preview_model;
struct llama_ssd_cpu_sink_runtime;

namespace llama_magi2 {
constexpr size_t preview_graph_nodes = 4096;
struct preview_replay_inputs {
    // Contiguous F32, in GGML row order. Sizes must match the declared layout.
    const float * video = nullptr;
    const float * audio = nullptr;
    const float * cond_text = nullptr;
    const float * uncond_text = nullptr;
    size_t video_elements = 0, audio_elements = 0, cond_elements = 0, uncond_elements = 0;
};

struct preview_denoise_outputs {
    float * video = nullptr;
    float * audio = nullptr;
    size_t video_elements = 0, audio_elements = 0;
};

struct preview_denoise_stats {
    uint64_t expert_calls = 0, expert_reads = 0, expert_read_bytes = 0; // runtime-accounted, not device counters
    uint64_t preparation_us = 0, denoise_us = 0;
    size_t peak_device_workspace_bytes = 0; // request buffers + peak GGML reservation, excludes weights and sink
};
using preview_block_progress = std::function<void(size_t step, int32_t layer, uint64_t wall_us)>;

// Uses the same persistent tensor declarations as the actual request.
size_t preview_request_bytes(const preview_t2v_layout & layout, int32_t steps, ggml_backend_buffer_type_t buft);

// Reserve the production graph and expert workspaces using placeholder model
// weights. Return the resident device footprint for this request, including
// shared host work when the device uses the same memory.
uint64_t preview_resident_working_bytes(
        llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps);

// On growth, try the previous request's workspace first, then return only
// the optional dense layers needed by the newly measured request.
bool preview_reclaim_workspace(const std::function<uint64_t()> & shortage,
        const std::function<void()> & release_workspace,
        const std::function<bool(uint64_t)> & return_dense);

ssd::result<ssd::host::allocation_ticket> preview_admit_workspace(
        const std::function<ssd::result<ssd::host::allocation_ticket>()> & acquire,
        const std::function<void()> & release_workspace,
        const std::function<bool(uint64_t)> & return_dense);

// One denoiser request on the caller's existing native graph scheduler,
// SSD context, and device. The materialized model and the same sink survive
// all steps (and may survive this request). Does not encode text or media.
// Output buffers are distinct and caller-owned; no synthetic condition is
// quietly substituted when replaying a reference request.
preview_denoise_stats run_preview_denoiser(
        llama_magi2_preview_model & model, llama_ssd_cpu_sink_runtime & runtime,
        ggml_backend_sched_t sched, ggml_backend_t cpu, ggml_backend_t target,
        const preview_t2v_layout & layout, int32_t steps,
        const preview_replay_inputs & input, const preview_denoise_outputs & output,
        const preview_block_progress & progress = {});
} // namespace llama_magi2
