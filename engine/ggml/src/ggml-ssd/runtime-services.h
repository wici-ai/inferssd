#pragma once

#include <cstddef>

namespace ssd {
namespace store { struct source_view; }
namespace gpu { struct provider_v1; }
namespace host { class context_client; }
namespace telemetry {
class writer;
struct debug_channels;
}

// The runtime owns these services. Executors copy the debug selection and borrow
// the writer only until their workers and publishers have all joined.
struct runtime_services {
    telemetry::writer * events = nullptr;
    const telemetry::debug_channels * debug = nullptr;
    host::context_client * host = nullptr;
    const gpu::provider_v1 * gpu = nullptr;
    int gpu_device = 0;
    const store::source_view * source = nullptr;
    void * gpu_transport = nullptr;
    size_t gpu_reserve_bytes = 0;
    // Actual memory topology of any attached GPU/iGPU backend (e.g. Apple Silicon Metal or
    // integrated Vulkan), carried independently of SSD provider or transport availability so
    // host admission prices device buffers on shared-memory GPUs against the host budget.
    bool device_shares_host_memory = false;
    bool gpu_ungated_relu_sqr = false; // the bound prefill lane implements both projections and expert RMS
    bool gpu_ungated_relu_sqr_decode = false; // the bound resident/host decode lane returns the expert's raw down row
    // Decode-probe mode (--ssd-decode-probe): suppress the dynamic per-expert VRAM tier inside the CPU sink
    // while preserving vram.budget in settings for whole-layer full-fit GPU expert homing.
    bool probe_mode = false;
    // Microseconds on the clock a GPU lane times its batches with; null is the steady clock. The lane fits its
    // costs to those times, so a caller whose device produces the durations itself (a test's synthetic device)
    // supplies its clock and the fits see exactly those durations.
    double (*clock_us)() = nullptr;
};
}  // namespace ssd
