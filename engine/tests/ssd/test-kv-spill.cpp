// Tests layer-wise three-tier KV cache spill (RESIDENT -> HOST -> SSD -> HOST -> RESIDENT):
// 1. Partial CPU -> SSD layer-wise spill and incremental restoration.
// 2. Discrete GPU three-tier progression (VRAM -> growable Host RAM -> SSD) and promotion back.
// 3. Automatic discrete GPU -> Host RAM spill without an SSD directory.
// 4. Reactive layer spill when live commit() refuses device growth.
// 5. Shared/reused KV layers (reuse_count > 1) stay resident ahead of unshared layers.
// 6. Scheduler graph execution over mixed resident + host-spilled + SSD-spilled layers.
// 7. Shared spill budget across two sub-caches (hot indexer + bulky attention) and teardown accounting.
// 8. Real discrete GPU hardware path (when a growable non-host GPU backend such as CUDA is present).
// 9. End-to-end fit_context SSD spill admission when transient system surplus is 0 (!fits(8192)).
// 10. DeepSeek-V4 / V4.1 llama_kv_cache_dsv4 3-tier KV spill and fit_context admission.
// 11. ssd::kv_backing Direct I/O (O_DIRECT / F_NOCACHE), mixed mmap + Direct I/O coherency,
//     partial head/tail RMW preservation, and OS page-cache eviction via mincore().
// 12. llama_kv_cache disjoint OS-page SSD slot layout, Direct I/O spill/update/evict/restore,
//     clear(true) zeroing, and budget-wide SSD page eviction.

#include "llama-context.h"
#include "llama-ext.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "llama-ssd.h"
#include "llama.h"
#include "ggml-ssd/gpu/provider.h"
#include "ssd/dense-homes.h"
#include "ssd/kv-backing.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kv-gather.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu/ssd/api.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#if defined(__linux__)
#include <fcntl.h>
#include <linux/falloc.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/vfs.h>
#endif

namespace {

constexpr uint32_t n_layer  = 4;
constexpr uint32_t n_head   = 4;
constexpr uint32_t head_dim = 8;
constexpr uint32_t row      = n_head * head_dim; // 32 floats = 128 B for K (and 128 B for V -> 256 B/cell/layer)
constexpr size_t   row_bytes = 2 * row * sizeof(float);
constexpr uint32_t grow     = 16;
constexpr uint32_t size     = 64;

bool require(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); }
    return ok;
}

float value(int kind, uint32_t il, uint32_t cell, uint32_t i) {
    return float(kind * 100000 + il * 10000 + cell * 10 + i);
}

ggml_tensor * view(ggml_context * ctx, const llama_kv_cache & kv, int kind, uint32_t il, uint32_t n) {
    const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
    return kind == 0 ? kv.get_k(ctx, int32_t(il), n, sinfo) : kv.get_v(ctx, int32_t(il), n, sinfo);
}

void write_cells(ggml_context * ctx, const llama_kv_cache & kv, uint32_t layers_count, uint32_t from, uint32_t to) {
    for (int kind = 0; kind < 2; ++kind) {
        for (uint32_t il = 0; il < layers_count; ++il) {
            ggml_tensor * t = view(ctx, kv, kind, il, to);
            std::vector<float> buf((to - from) * row);
            for (uint32_t cell = from; cell < to; ++cell) {
                for (uint32_t i = 0; i < row; ++i) {
                    buf[(cell - from) * row + i] = value(kind, il, cell, i);
                }
            }
            ggml_backend_tensor_set(t, buf.data(), from * row * sizeof(float), buf.size() * sizeof(float));
        }
    }
}

bool check_values(ggml_context * ctx, const llama_kv_cache & kv, uint32_t layers_count, uint32_t n, const char * when) {
    bool ok = true;
    std::vector<float> buf(n * row);
    for (int kind = 0; kind < 2; ++kind) {
        for (uint32_t il = 0; il < layers_count; ++il) {
            ggml_tensor * t = view(ctx, kv, kind, il, n);
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
            for (uint32_t cell = 0; cell < n && ok; ++cell) {
                for (uint32_t i = 0; i < row; ++i) {
                    const float want = value(kind, il, cell, i);
                    if (buf[cell * row + i] != want) {
                        std::fprintf(stderr, "FAIL: %s: layer %u %s cell %u value %u is %g (expected %g)\n",
                            when, il, kind ? "V" : "K", cell, i, buf[cell * row + i], want);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    return ok;
}

bool check_tiers(ggml_context * ctx, const llama_kv_cache & kv, const std::vector<llama_kv_cache::kv_tier> & want,
                 uint32_t n, const char * when, bool has_v = true) {
    bool ok = true;
    for (uint32_t il = 0; il < want.size(); ++il) {
        const auto actual = kv.get_layer_tier(int32_t(il));
        if (actual != want[il]) {
            std::fprintf(stderr, "FAIL: %s: layer %u tier is %d (expected %d)\n",
                when, il, int(actual), int(want[il]));
            ok = false;
        }
        const bool want_ssd_kv = want[il] != llama_kv_cache::kv_tier::RESIDENT;
        for (int kind = 0; kind < (has_v ? 2 : 1); ++kind) {
            ggml_tensor * t = view(ctx, kv, kind, il, n);
            if (ggml_backend_tensor_is_ssd_kv(t) != want_ssd_kv) {
                std::fprintf(stderr, "FAIL: %s: layer %u %s ssd_kv flag is %d (expected %d)\n",
                    when, il, kind ? "V" : "K", int(ggml_backend_tensor_is_ssd_kv(t)), int(want_ssd_kv));
                ok = false;
            }
        }
    }
    return ok;
}

// A fake discrete GPU backed by CPU growable buffers behind its own GPU device & registry,
// so tests can exercise discrete VRAM -> Host RAM -> SSD spill and ggml_backend_sched staging on CPU CI.
struct fake_gpu_growable {
    ggml_backend_buffer_type buft;
    ggml_backend_buffer_type growable_buft;
    ggml_backend_reg reg;
    ggml_backend_device device;
    ggml_backend backend;

    static ggml_backend_buffer_type * s_buft;
    static ggml_backend_buffer_type * s_growable_buft;
    static ggml_backend_buffer_type_t s_cpu_growable;
    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * buft_name(ggml_backend_buffer_type_t) { return "FakeGPU0"; }
    static const char * growable_buft_name(ggml_backend_buffer_type_t) { return "FakeGPU0_Growable"; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return s_buft; }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static const char * dev_name(ggml_backend_dev_t) { return "FakeGPU0"; }
    static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
        return b == s_buft || b == s_growable_buft;
    }
    static ggml_backend_buffer_type_t get_growable(ggml_backend_dev_t) { return s_growable_buft; }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        return s_cpu_set_committed(buf, bytes);
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed(buf);
    }
    static void * get_proc_address(ggml_backend_reg_t, const char * name) {
        if (std::strcmp(name, GGML_KV_GATHER_PROC) == 0) {
            // The placement test only probes support, it never runs the graph.
            static ggml_kv_gather_fn probe = [](ggml_backend_t, const ggml_tensor *, const ggml_tensor *,
                    ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
                    const int32_t * plan, int32_t) { return plan == nullptr; };
            return reinterpret_cast<void *>(probe);
        }
        if (std::strcmp(name, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable);
        }
        if (std::strcmp(name, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(name, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        return nullptr;
    }

    explicit fake_gpu_growable(ggml_backend_t cpu) {
        ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        s_cpu_growable = llama_kv_growable_buft(cpu_dev);
        s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
        s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.get_name = buft_name;
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *s_cpu_growable;
        growable_buft.iface.get_name = growable_buft_name;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_proc_address = get_proc_address;

        device = *cpu_dev;
        device.reg = &reg;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_buffer_type = get_buft;
        device.iface.supports_buft = supports_buft;

        backend = *cpu;
        backend.device = &device;

        s_buft = &buft;
        s_growable_buft = &growable_buft;
    }
};

ggml_backend_buffer_type * fake_gpu_growable::s_buft = nullptr;
ggml_backend_buffer_type * fake_gpu_growable::s_growable_buft = nullptr;
ggml_backend_buffer_type_t fake_gpu_growable::s_cpu_growable = nullptr;
bool (*fake_gpu_growable::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_gpu_growable::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;

std::unique_ptr<llama_model> make_model(uint32_t layers_count = n_layer) {
    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer = layers_count;
    model->hparams.n_embd_head_k_full = head_dim;
    model->hparams.n_embd_head_v_full = head_dim;
    for (uint32_t il = 0; il < layers_count; ++il) {
        model->hparams.n_head_kv_arr[il] = n_head;
    }
    return model;
}

// Test 1: Partial layer-wise CPU -> SSD spill and incremental restoration.
bool test_cpu_partial_ssd_spill(const std::filesystem::path & directory) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);
    if (!kv.can_spill()) {
        std::printf("kv_spill: skipped, the CPU's cache does not grow here\n");
        return true;
    }

    int32_t spilled_count = 0;
    int sync_calls = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->resident_cells  = grow;
    // Fits all 4 layers at 16 cells (16,384 B), 2 layers at 32 cells (16,384 + 128 mask <= 17,408),
    // and 1 layer at 64 cells (16,384 + 256 mask <= 17,408).
    budget->host_limit = 4 * grow * row_bytes + 1024;
    budget->synchronize = [&](int32_t delta) {
        spilled_count += delta;
        ++sync_calls;
    };

    bool ok = require(kv.set_kv_spill(budget), "cpu partial spill budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "cpu initial") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0, "no SSD backing before spill") && ok;

        // Grow 16 -> 32: only layers 2, 3 spill; layers 0, 1 stay resident.
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "cpu grew to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::SSD, T::SSD}, 2 * grow, "cpu partial 32") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 2 && budget->total_spilled_layers == 2,
            "2 layers spilled to SSD at 32") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "cpu preserved 0..16 after partial spill") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "cpu wrote 16..32 across mixed tiers") && ok;

        // Grow 32 -> 64: layer 1 spills too; layer 0 stays resident.
        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "cpu grew to 64") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::SSD, T::SSD, T::SSD}, 4 * grow, "cpu partial 64") && ok;
        ok = require(spilled_count == 3 && budget->total_spilled_layers == 3, "3 layers spilled at 64") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "cpu preserved 0..32 after second spill") && ok;
        write_cells(ctx, kv, n_layer, 2 * grow, 4 * grow);
        ok = check_values(ctx, kv, n_layer, 4 * grow, "cpu wrote 32..64") && ok;

        // Trim 64 -> 32: layer 1 promotes back to RESIDENT; layers 2, 3 remain on SSD.
        kv.trim_cells(2 * grow);
        ok = require(kv.get_size() == 2 * grow, "cpu trimmed to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::SSD, T::SSD}, 2 * grow, "cpu restore 32") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 2 && budget->total_spilled_layers == 2,
            "layer 1 promoted back to resident at 32") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "cpu values intact after partial restore") && ok;

        // Trim 32 -> 16: layers 2, 3 promote back; SSD backing released.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow, "cpu trimmed to 16") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "cpu restore 16") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0 && budget->total_spilled_layers == 0 && sync_calls >= 4,
            "all layers restored and SSD backing released") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "cpu values intact after full restore") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 2: Discrete GPU three-tier progression (VRAM -> Host RAM -> SSD -> Host RAM -> VRAM).
bool test_discrete_three_tier_spill(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
    if (!kv.can_spill()) {
        return false;
    }

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // VRAM limit: 25,600 B
    //  - n=16: 4 layers = 16,384 B <= 25,600 -> 4 RESIDENT
    //  - n=32: stage = 8,192 + 128 = 8,320 -> cap = 17,280 -> 2 RESIDENT (16,384 B), 2 spill
    //  - n=64: stage = 16,384 + 256 = 16,640 -> cap = 8,960 -> 0 RESIDENT, 4 spill
    budget->device_limit[&gpu.device]  = 25600;
    budget->device_shared[&gpu.device] = false;
    // Host limit: 20,000 B
    //  - n=32: 2 spilled layers = 16,384 + 128 mask = 16,512 <= 20,000 -> 2 HOST, 0 SSD!
    //  - n=64: 1 spilled layer = 16,384 + 256 mask = 16,640 <= 20,000 -> 1 HOST, 3 SSD!
    budget->host_limit = 20000;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "three-tier spill budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "3tier initial") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0, "3tier starts resident in VRAM") && ok;

        // Grow 16 -> 32: layers 0,1 stay in VRAM; layers 2,3 spill to Host RAM (no SSD file!).
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "3tier grew to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "3tier 32 VRAM+HOST") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 2 && budget->device_spilled_layers[&gpu.device] == 2,
            "3tier 32 uses Host RAM with zero SSD") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "3tier preserved 0..16 after VRAM->HOST") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "3tier wrote 16..32 across VRAM+HOST") && ok;

        // Grow 32 -> 64: VRAM full, Host holds layer 0, layers 1..3 move to SSD monotonically.
        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "3tier grew to 64") && ok;
        ok = check_tiers(ctx, kv, {T::HOST, T::SSD, T::SSD, T::SSD}, 4 * grow, "3tier 64 HOST+SSD") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 4,
            "3tier 64 keeps layer 0 in HOST and layers 1..3 in SSD") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "3tier preserved 0..32 after HOST/VRAM->SSD") && ok;
        write_cells(ctx, kv, n_layer, 2 * grow, 4 * grow);
        ok = check_values(ctx, kv, n_layer, 4 * grow, "3tier wrote 32..64 across HOST+SSD") && ok;

        // Trim 64 -> 32: 2 layers return to VRAM, 2 live in Host RAM, SSD backing freed!
        kv.trim_cells(2 * grow);
        ok = require(kv.get_size() == 2 * grow, "3tier trimmed to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "3tier trim 32 VRAM+HOST") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 2, "3tier trim 32 released SSD backing") && ok;
        ok = check_values(ctx, kv, n_layer, 2 * grow, "3tier values intact after SSD->HOST/VRAM") && ok;

        // Trim 32 -> 16: all 4 layers return to VRAM.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow, "3tier trimmed to 16") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "3tier trim 16 VRAM") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0 && budget->host_used == 0,
            "3tier trim 16 restored all layers to VRAM and freed Host RAM") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "3tier values intact after full VRAM restore") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 3: Automatic discrete GPU -> Host RAM spill with NO spill_directory configured.
bool test_host_only_spill(ggml_backend_t cpu, fake_gpu_growable & gpu) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->host_spill = true;
    budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells = grow;
    budget->device_limit[&gpu.device]  = 25600;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 64 * 1024;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "host-only spill accepted with empty spill_directory");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "host-only grew to 32") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "host-only 32") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 2, "host-only spilled 2 layers to Host RAM") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "host-only values at 32") && ok;

        kv.trim_cells(grow);
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "host-only restored 16") && ok;
        ok = require(spilled_count == 0, "host-only restored all layers") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "host-only values after restore") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 4: Reactive spill fallback when commit() refuses a device allocation below static budget.
bool test_reactive_spill_on_commit_refusal(ggml_backend_t cpu, fake_gpu_growable & gpu) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    // Live VRAM cap allows at most 2 layers growing by 16 cells (8,192 B additional device bytes),
    // even though the static budget thinks all 4 layers fit.
    const size_t live_vram_delta_cap = 2 * grow * row_bytes;
    int refusals = 0;
    kv.set_commit([&](size_t /*host_bytes*/, size_t device_bytes, bool /*restoring*/, const std::function<bool()> & alloc) {
        if (device_bytes > live_vram_delta_cap) {
            ++refusals;
            return false;
        }
        return alloc();
    });

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->host_spill = true;
    budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells = grow;
    budget->device_limit[&gpu.device]  = 1024 * 1024; // generous static limit
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 1024 * 1024;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "reactive spill budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "reactive spill rescued growth to 32") && ok;
        ok = require(refusals >= 1 && spilled_count == 2, "reactive spill demoted 2 layers after commit refusal") && ok;
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::HOST}, 2 * grow, "reactive 32") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "reactive spill preserved 0..16 values") && ok;
        write_cells(ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(ctx, kv, n_layer, 2 * grow, "reactive spill wrote 16..32 values") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 5: Shared/reused KV layers (reuse_count > 1) are evicted after unshared layers.
bool test_reused_layer_priority(const std::filesystem::path & directory) {
    auto model = make_model(n_layer + 1); // layer 4 reuses layer 3
    auto filter = [](int32_t il) { return il < int32_t(n_layer); };
    auto reuse  = [](int32_t il) { return il == int32_t(n_layer) ? int32_t(n_layer - 1) : -1; };
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, filter, reuse, "", grow);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->resident_cells  = grow;
    // Fits 3 layers at 32 cells (24,576 + 128 mask <= 25,600) so exactly 1 layer must spill.
    budget->host_limit = 25600;
    budget->synchronize = [](int32_t) {};

    bool ok = require(kv.set_kv_spill(budget), "reuse priority budget accepted");
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "reuse test grew to 32") && ok;
        // Layer 3 is shared by layer 4 (reuse_count == 2), so unshared layer 2 must spill first.
        ok = check_tiers(ctx, kv, {T::RESIDENT, T::RESIDENT, T::SSD, T::RESIDENT}, 2 * grow, "reused layer stays resident") && ok;
        ok = check_values(ctx, kv, n_layer, grow, "reuse test preserved values") && ok;
    }

    ggml_free(ctx);
    return ok;
}

// Test 6: Real ggml_backend_sched execution over mixed RESIDENT + HOST + SSD layers matches reference bitwise.
bool test_mixed_tier_scheduler_graph(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // At n=32: VRAM fits 2 layers (layers 0,1 RESIDENT), Host fits 1 layer (layer 2 HOST), 1 spills to SSD (layer 3 SSD)!
    budget->device_limit[&gpu.device]  = 25600;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 10000; // 8,192 + 128 mask = 8,320 <= 10,000 -> 1 HOST, 1 SSD
    budget->synchronize = [](int32_t) {};

    bool ok = require(kv.set_kv_spill(budget), "mixed-tier graph budget accepted");
    ggml_context * view_ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(view_ctx, kv, n_layer, 0, grow);
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "mixed-tier graph grew to 32") && ok;
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::SSD}, 2 * grow, "mixed 2 VRAM + 1 HOST + 1 SSD") && ok;
        write_cells(view_ctx, kv, n_layer, grow, 2 * grow);

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
        });

        ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(ids);

        const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> reads;
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), 2 * grow, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, row, 2 * grow);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            reads.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
        ggml_build_forward_expand(gf, acc);

        // Pin all layer reads & adds to the GPU, matching llama_context::graph_get_cb.
        for (ggml_tensor * r : reads) {
            ggml_backend_sched_set_tensor_backend(sched, r, &gpu.backend);
        }
        ggml_backend_sched_set_tensor_backend(sched, acc, &gpu.backend);

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "mixed-tier graph placed and allocated") && ok;
        if (ok) {
            // Resident layers 0,1 read directly; spilled layers 2 (HOST), 3 (SSD) are staged on GPU.
            ok = require(ggml_backend_buffer_get_type(reads[0]->src[0]->view_src->buffer) == &gpu.growable_buft,
                "layer 0 stays on resident GPU buffer") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[1]->src[0]->view_src->buffer) == &gpu.growable_buft,
                "layer 1 stays on resident GPU buffer") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[2]->src[0]->buffer) == &gpu.buft,
                "HOST-spilled layer 2 was staged onto GPU buffer") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[3]->src[0]->buffer) == &gpu.buft,
                "SSD-spilled layer 3 was staged onto GPU buffer") && ok;

            const int32_t cell = 25; // in the grown [16..32) region
            ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                "mixed-tier graph computed") && ok;
            std::vector<float> out(row);
            ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            for (uint32_t i = 0; i < row && ok; ++i) {
                float want = 0.0f;
                for (uint32_t il = 0; il < n_layer; ++il) {
                    want += value(0, il, uint32_t(cell), i);
                }
                if (out[i] != want) {
                    std::fprintf(stderr, "FAIL: mixed-tier graph out[%u] is %g (expected %g)\n", i, out[i], want);
                    ok = false;
                }
            }
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    }

    ggml_free(view_ctx);
    return ok;
}

// Test 7: Shared spill budget across two sub-caches (simulating hybrid attention + hot indexer).
bool test_shared_multi_cache_budget(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    auto attn_model = make_model(n_layer);
    auto idx_model  = make_model(n_layer);
    idx_model->hparams.n_embd_head_k_full = head_dim / 2;
    idx_model->hparams.n_embd_head_v_full = head_dim / 2;
    for (uint32_t il = 0; il < n_layer; ++il) {
        idx_model->hparams.n_head_kv_arr[il] = n_head / 2; // 1/4 row_bytes of attn_kv (64 B vs 256 B)
    }

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // At n=32:
    //  - idx_kv  = 4 * 32 * 64  =  8,192 B (stays 100% RESIDENT when grown first!)
    //  - attn_kv = 4 * 32 * 256 = 32,768 B (8,192 B per layer)
    //  - stage_row_bytes[gpu] = max(64, 256) = 256 -> stage_res = 8,192 + 128 = 8,320 B
    //  - device_limit = 34,000 -> cap = 34,000 - 8,320 = 25,680 B
    //  - idx_kv (8,192) + 2 attn layers (16,384) = 24,576 <= 25,680 -> 2 attn layers RESIDENT, 2 HOST!
    budget->device_limit[&gpu.device]  = 34000;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit = 32768;
    int32_t spilled_count = 0;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = true;
    {
        llama_kv_cache idx_kv(*idx_model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
            /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        llama_kv_cache attn_kv(*attn_model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
            /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        ok = require(idx_kv.set_kv_spill(budget) && attn_kv.set_kv_spill(budget), "shared budget accepted by both caches") && ok;
        ok = require(budget->stage_row_bytes[&gpu.device] == row_bytes, "stage_row_bytes tracks max across sub-caches") && ok;

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        using T = llama_kv_cache::kv_tier;
        if (ok) {
            write_cells(ctx, attn_kv, n_layer, 0, grow);

            // Grow hot indexer first, then bulky attention cache (matching llama_memory_hybrid_idx).
            ok = require(idx_kv.grow_cells(2 * grow) && attn_kv.grow_cells(2 * grow), "shared budget grew both to 32") && ok;
            ok = check_tiers(ctx, idx_kv,  {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, 2 * grow, "hot indexer stays resident") && ok;
            ok = check_tiers(ctx, attn_kv, {T::RESIDENT, T::RESIDENT, T::HOST,     T::HOST},     2 * grow, "attn spills only overflow layers") && ok;
            ok = require(spilled_count == 2 && budget->total_spilled_layers == 2, "shared budget counts 2 spilled attn layers") && ok;
            ok = check_values(ctx, attn_kv, n_layer, grow, "shared budget preserved attn values") && ok;

            // Trim both back to 16: attn restores cleanly to VRAM.
            idx_kv.trim_cells(grow);
            attn_kv.trim_cells(grow);
            idx_kv.trim_cells(grow);
            ok = check_tiers(ctx, attn_kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "shared budget restored attn to VRAM") && ok;
            ok = require(spilled_count == 0 && budget->host_used == 0, "shared budget released host memory on trim") && ok;
        }
        ggml_free(ctx);
    }
    // After both caches are destroyed, budget accounting must return cleanly to zero.
    ok = require(budget->device_used[&gpu.device] == 0 && budget->host_used == 0 && budget->total_spilled_layers == 0,
        "shared budget unregistered cleanly on cache destruction") && ok;
    return ok;
}

// The indexer and attention share a device limit. It fits the next bucket exactly
// with two resident attention layers, one indexer layer and the staging reserve.
bool test_hot_rows_growth(ggml_backend_t cpu, fake_gpu_growable & gpu) {
    using T = llama_kv_cache::kv_tier;
    constexpr uint32_t step = 256, before = 8 * step, after = before + step;
    constexpr size_t bytes = 2 * row * sizeof(ggml_fp16_t);
    auto attn_model = make_model(4);
    auto idx_model = make_model(1);
    attn_model->hparams.indexer_top_k = step;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->host_spill = true;
    budget->host_buft = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->driver_host_buft = ggml_backend_cpu_buffer_type();
    budget->dynamic_q8 = false;
    budget->host_limit = SIZE_MAX;
    budget->device_limit[&gpu.device] = after * (3 * bytes + bytes + sizeof(float));
    auto & used = budget->device_used[&gpu.device];
    size_t at_sync = 0;
    budget->synchronize = [&](int32_t) { if (!at_sync) { at_sync = used; } };
    ggml_backend_t backends[] = { &gpu.backend, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 128, false, false));
    bool ok = true;
    {
        llama_kv_cache idx(*idx_model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true,
                           after, 1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", step, &gpu.device);
        llama_kv_cache attn(*attn_model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true,
                            after, 1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", step, &gpu.device);
        if (!require(idx.set_kv_spill(budget) && attn.set_kv_spill(budget) &&
                    idx.grow_cells(before) && attn.grow_cells(before) &&
                    attn.get_n_layers_in_tier(T::HOST) == 2 && used == before * 3 * bytes,
                    "two pinned layers before mirror allocation")) {
            return false;
        }
        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 32, nullptr, true }));
        auto mirror = [&](uint32_t n) {
            auto * k = view(ctx.get(), attn, 0, 3, n);
            auto * v = view(ctx.get(), attn, 1, 3, n);
            auto * sel = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, step);
            return attn.build_hot_rows(ctx.get(), sched.get(), 3, k, v, sel);
        };
        ok = require(mirror(before) && used > before * 3 * bytes, "charge the optional mirror") && ok;
        const size_t charged = used;
        at_sync = 0;
        ok = require(idx.grow_cells(before) && used == charged && !at_sync, "no-op growth retains the mirror") && ok;
        ok = require(idx.grow_cells(after) && at_sync == charged && idx.get_layer_tier(0) == T::RESIDENT &&
                     used == (after + 2 * before) * bytes, "reclaim before indexer placement") && ok;
        ok = require(attn.grow_cells(after) && attn.get_n_layers_in_tier(T::RESIDENT) == 2 &&
                     budget->total_spilled_layers == 2 && budget->host_used == after * 2 * bytes &&
                     used == after * 3 * bytes, "attention growth keeps both resident layers") && ok;
        ok = require(!mirror(after) && used == after * 3 * bytes, "reserve staging before readmitting a mirror") && ok;
        idx.trim_cells(before);
        attn.trim_cells(before);
        ok = require(mirror(before) && used == charged, "readmit from space released by trim") && ok;
    }
    return require(!used && !budget->host_used && !budget->total_spilled_layers, "mirror teardown balanced") && ok;
}

// Test 8: Real discrete GPU hardware VMM -> Host RAM -> SSD -> VMM + real GPU scheduler graph execution.
bool test_real_gpu_three_tier_and_graph(ggml_backend_t cpu, ggml_backend_dev_t gpu_dev, const std::filesystem::path & directory) {
    ggml_backend_buffer_type_t dev_grow = llama_kv_growable_buft(gpu_dev);
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(gpu_dev);
    if (!dev_grow || ggml_backend_buft_is_host(dev_grow)) {
        return true;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!gpu) {
        return require(false, "real GPU backend initialized");
    }

    auto model = make_model();
    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans*/ false, /*offload*/ false, /*unified*/ true, size,
        /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, gpu_dev);

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = grow;
    // At n=32: VRAM fits 2 layers (0, 1 RESIDENT), Host fits 1 layer (2 HOST), 1 spills to SSD (3 SSD).
    budget->device_limit[gpu_dev]  = 25600;
    budget->device_shared[gpu_dev] = false;
    budget->host_limit = 10000;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    bool ok = require(kv.set_kv_spill(budget), "real GPU three-tier budget accepted");
    ggml_context * view_ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    using T = llama_kv_cache::kv_tier;
    if (ok) {
        write_cells(view_ctx, kv, n_layer, 0, grow);
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "real GPU initial") && ok;

        // Grow 16 -> 32: layers 0,1 stay on real GPU VMM; layer 2 moves GPU -> Host RAM; layer 3 moves GPU -> SSD.
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "real GPU grew to 32") && ok;
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::HOST, T::SSD}, 2 * grow, "real GPU 32 mixed") && ok;
        ok = require(kv.has_ssd_backing() && spilled_count == 2, "real GPU spilled 1 HOST + 1 SSD") && ok;
        ok = check_values(view_ctx, kv, n_layer, grow, "real GPU preserved 0..16 after VMM->HOST/SSD") && ok;
        write_cells(view_ctx, kv, n_layer, grow, 2 * grow);
        ok = check_values(view_ctx, kv, n_layer, 2 * grow, "real GPU wrote 16..32 across VMM+HOST+SSD") && ok;

        // Execute a real GPU scheduler graph combining all 3 tiers.
        ggml_backend_t backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
        const auto direct_reader = llama_kv_cache::make_kv_direct_reader(budget.get());
        ggml_backend_sched_set_kv_direct_reader(sched, &direct_reader);
        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
        });

        ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(ids);

        const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> reads;
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), 2 * grow, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, row, 2 * grow);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            reads.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
        ggml_build_forward_expand(gf, acc);

        for (ggml_tensor * r : reads) {
            ggml_backend_sched_set_tensor_backend(sched, r, gpu);
        }
        ggml_backend_sched_set_tensor_backend(sched, acc, gpu);

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "real GPU mixed-tier graph allocated") && ok;
        if (ok) {
            ok = require(ggml_backend_buffer_get_type(reads[0]->src[0]->view_src->buffer) == dev_grow,
                "real GPU layer 0 stays in hardware growable VRAM") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[1]->src[0]->view_src->buffer) == dev_grow,
                "real GPU layer 1 stays in hardware growable VRAM") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[2]->src[0]->buffer) == dev_buft,
                "real GPU HOST layer 2 staged onto hardware GPU") && ok;
            ok = require(ggml_backend_buffer_get_type(reads[3]->src[0]->buffer) == dev_buft,
                "real GPU SSD layer 3 staged onto hardware GPU") && ok;

            const int32_t cell = 27;
            ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                "real GPU mixed-tier graph computed") && ok;
            std::vector<float> out(row);
            ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            for (uint32_t i = 0; i < row && ok; ++i) {
                float want = 0.0f;
                for (uint32_t il = 0; il < n_layer; ++il) {
                    want += value(0, il, uint32_t(cell), i);
                }
                if (out[i] != want) {
                    std::fprintf(stderr, "FAIL: real GPU mixed-tier graph out[%u] is %g (expected %g)\n", i, out[i], want);
                    ok = false;
                }
            }
        }
        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);

        // Trim 32 -> 16: restore layers 2 (HOST) and 3 (SSD) back into real GPU VMM buffers.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow, "real GPU trimmed to 16") && ok;
        ok = check_tiers(view_ctx, kv, {T::RESIDENT, T::RESIDENT, T::RESIDENT, T::RESIDENT}, grow, "real GPU restored 16") && ok;
        ok = require(!kv.has_ssd_backing() && spilled_count == 0 && budget->host_used == 0,
            "real GPU restored all layers to VMM and freed Host/SSD") && ok;
        ok = check_values(view_ctx, kv, n_layer, grow, "real GPU values intact after full VMM restore") && ok;
    }

    ggml_free(view_ctx);
    ggml_backend_free(gpu);
    return ok;
}

// A fake GPU device (either unified IGPU or discrete GPU) backed by CPU execution and growable buffers,
// with configurable reported free VRAM for end-to-end llama_context::fit_context tests.
struct fake_fit_gpu {
    std::string name;
    std::string growable_name;
    enum ggml_backend_dev_type type = GGML_BACKEND_DEVICE_TYPE_IGPU;
    size_t free_vram  = size_t(256) << 20;
    size_t total_vram = size_t(256) << 20;
    bool   enforce_vram_limit = false;
    size_t committed_vram     = 0;
    bool   supports_flash_attn = true;
    bool   caps_async_events   = false;

    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};

    ggml_backend_dev_t cpu_dev = nullptr;
    ggml_backend_reg_t cpu_reg = nullptr;

    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);
    static ggml_backend_buffer_t (*s_cpu_growable_alloc)(ggml_backend_buffer_type_t, size_t);
    static void (*s_cpu_growable_free)(ggml_backend_buffer_t);

    static fake_fit_gpu * from_dev(ggml_backend_dev_t dev) { return static_cast<fake_fit_gpu *>(dev->context); }
    static fake_fit_gpu * from_reg(ggml_backend_reg_t reg) { return static_cast<fake_fit_gpu *>(reg->context); }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * buft_name(ggml_backend_buffer_type_t b) {
        auto * self = b && b->device ? from_dev(b->device) : nullptr;
        return self ? self->name.c_str() : "FakeFitGPU";
    }
    static const char * growable_buft_name(ggml_backend_buffer_type_t b) {
        auto * self = b && b->device ? from_dev(b->device) : nullptr;
        return self ? self->growable_name.c_str() : "FakeFitGPU_Growable";
    }
    static const char * dev_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static const char * dev_desc(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t dev) { return from_dev(dev)->type; }
    static void dev_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        auto * self = from_dev(dev);
        *free  = self->free_vram;
        *total = self->total_vram;
    }
    static void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        auto * self = from_dev(dev);
        *props = {};
        props->name        = dev_name(dev);
        props->description = dev_desc(dev);
        props->type        = dev_type(dev);
        props->caps.async  = self->caps_async_events;
        props->caps.events = self->caps_async_events;
        dev_memory(dev, &props->memory_free, &props->memory_total);
    }
    static ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
        ggml_backend_t b = ggml_backend_cpu_init();
        if (b) { b->device = dev; }
        return b;
    }
    static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t dev) { return &from_dev(dev)->buft; }
    static bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        auto * self = from_dev(dev);
        return b == &self->buft || b == &self->growable_buft;
    }
    static bool dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
        auto * self = from_dev(dev);
        if (!self->supports_flash_attn && op && op->op == GGML_OP_FLASH_ATTN_EXT) {
            return false;
        }
        return self->cpu_dev->iface.supports_op(self->cpu_dev, op);
    }
    static bool dev_offload_op(ggml_backend_dev_t, const ggml_tensor *) { return true; }
    static size_t reg_dev_count(ggml_backend_reg_t) { return 1; }
    static ggml_backend_dev_t reg_dev_get(ggml_backend_reg_t reg, size_t idx) {
        return idx == 0 ? &from_reg(reg)->device : nullptr;
    }
    static const char * reg_name(ggml_backend_reg_t reg) { return from_reg(reg)->name.c_str(); }
    static ggml_backend_buffer_type_t get_growable_buft(ggml_backend_dev_t dev) {
        return &from_dev(dev)->growable_buft;
    }
    static size_t cpu_get_committed_wrapped(ggml_backend_buffer_t buf) {
        if (!buf || !s_cpu_get_committed) { return 0; }
        const bool wrapped = buf->iface.free_buffer == free_growable_buffer;
        if (wrapped) { buf->iface.free_buffer = s_cpu_growable_free; }
        const size_t res = s_cpu_get_committed(buf);
        if (wrapped) { buf->iface.free_buffer = free_growable_buffer; }
        return res;
    }
    static bool cpu_set_committed_wrapped(ggml_backend_buffer_t buf, size_t bytes) {
        if (!buf || !s_cpu_set_committed) { return false; }
        const bool wrapped = buf->iface.free_buffer == free_growable_buffer;
        if (wrapped) { buf->iface.free_buffer = s_cpu_growable_free; }
        const bool ok = s_cpu_set_committed(buf, bytes);
        if (wrapped) { buf->iface.free_buffer = free_growable_buffer; }
        return ok;
    }
    static void free_growable_buffer(ggml_backend_buffer_t buf) {
        if (buf && buf->buft && buf->buft->device) {
            auto * self = from_dev(buf->buft->device);
            if (self && self->enforce_vram_limit) {
                const size_t cur = cpu_get_committed_wrapped(buf);
                self->committed_vram = self->committed_vram > cur ? self->committed_vram - cur : 0;
            }
        }
        if (s_cpu_growable_free) {
            buf->iface.free_buffer = s_cpu_growable_free;
            s_cpu_growable_free(buf);
        }
    }
    static ggml_backend_buffer_t alloc_growable_buffer(ggml_backend_buffer_type_t buft, size_t size) {
        ggml_backend_buffer_t buf = s_cpu_growable_alloc ? s_cpu_growable_alloc(buft, size) : nullptr;
        if (buf) {
            buf->buft = buft;
            if (!s_cpu_growable_free) {
                s_cpu_growable_free = buf->iface.free_buffer;
            }
            buf->iface.free_buffer = free_growable_buffer;
        }
        return buf;
    }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        auto * dev  = buf && buf->buft ? buf->buft->device : nullptr;
        auto * self = dev ? from_dev(dev) : nullptr;
        if (self && self->enforce_vram_limit) {
            const size_t prev = cpu_get_committed_wrapped(buf);
            if (bytes > prev && bytes - prev > self->free_vram - self->committed_vram) {
                return false;
            }
            if (!cpu_set_committed_wrapped(buf, bytes)) {
                return false;
            }
            const size_t next = cpu_get_committed_wrapped(buf);
            self->committed_vram = self->committed_vram - prev + next;
            return true;
        }
        return cpu_set_committed_wrapped(buf, bytes);
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return cpu_get_committed_wrapped(buf);
    }
    static void * reg_get_proc_address(ggml_backend_reg_t, const char * proc) {
        if (std::strcmp(proc, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable_buft);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        return nullptr;
    }

    fake_fit_gpu(std::string dev_name_in, enum ggml_backend_dev_type dev_type_in, size_t free_bytes, size_t total_bytes)
        : name(std::move(dev_name_in)), growable_name(name + "_Growable"), type(dev_type_in), free_vram(free_bytes), total_vram(total_bytes) {
        cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        ggml_backend_buffer_type_t cpu_growable = llama_kv_growable_buft(cpu_dev);
        if (cpu_growable && !s_cpu_set_committed) {
            s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
            s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
                ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));
        }

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.get_name = buft_name;
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *cpu_growable;
        if (!s_cpu_growable_alloc) {
            s_cpu_growable_alloc = cpu_growable->iface.alloc_buffer;
        }
        growable_buft.iface.alloc_buffer = alloc_growable_buffer;
        growable_buft.iface.get_name = growable_buft_name;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_name         = reg_name;
        reg.iface.get_device_count = reg_dev_count;
        reg.iface.get_device       = reg_dev_get;
        reg.iface.get_proc_address = reg_get_proc_address;
        reg.context = this;

        device = *cpu_dev;
        device.reg                   = &reg;
        device.context               = this;
        device.iface.get_name        = dev_name;
        device.iface.get_description = dev_desc;
        device.iface.get_memory      = dev_memory;
        device.iface.get_type        = dev_type;
        device.iface.get_props       = dev_props;
        device.iface.init_backend    = dev_init_backend;
        device.iface.get_buffer_type = dev_get_buft;
        device.iface.supports_buft   = dev_supports_buft;
        device.iface.supports_op     = dev_supports_op;
        device.iface.offload_op      = dev_offload_op;
    }
};

bool (*fake_fit_gpu::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_fit_gpu::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;
ggml_backend_buffer_t (*fake_fit_gpu::s_cpu_growable_alloc)(ggml_backend_buffer_type_t, size_t) = nullptr;
void (*fake_fit_gpu::s_cpu_growable_free)(ggml_backend_buffer_t) = nullptr;

void zero_init_tensor(ggml_tensor * t, void *) {
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> zeros(nbytes, 0);
    ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_llama(
        ggml_backend_dev_t dev, uint32_t layers_count, uint32_t n_ctx_train) {
    // n_head_kv=2, head_dim=64, F16 K+V -> 512 B/cell/layer (16 MiB/layer at 32768 cells).
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 layers_count);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;

    return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
        llama_model_free);
}

// Test 9: End-to-end fit_context SSD KV spill admission when transient system surplus is 0 (!fits(8192)).
bool test_fit_context_ssd_spill_under_system_pressure(const std::filesystem::path & directory) {
    constexpr uint32_t n_train = 32768;
    bool ok = true;

    auto make_opts = [&](bool with_spill, bool force_zero_surplus) {
        char err[256] = {};
        std::string spill_json = "[\"" + directory.u8string() + "\"]";
        std::vector<llama_ssd_override> ovs;
        if (with_spill) {
            ovs.push_back({ "kv.spill_directory", spill_json.c_str() });
        }
        if (force_zero_surplus) {
            // Setting host.headroom_mib to 1 TiB pushes the system term's floor above available memory so
            // measured.surplus() == 0 (!fits(8192)), while leaving the process envelope reserve unchanged.
            ovs.push_back({ "host.headroom_mib", "1048576" });
        }
        return std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)>(
            llama_ssd_options_create(nullptr, ovs.empty() ? nullptr : ovs.data(), ovs.size(), nullptr, err, sizeof(err)),
            llama_ssd_options_free);
    };

    auto base_cparams = [](const llama_ssd_options * opts) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;
        return cp;
    };

    // 9a. Unified-memory GPU + transient system_surplus == 0 + kv.spill_directory:
    //     must admit full n_ctx_train (32768) via SSD KV spill instead of clamping to 8192,
    //     and growing past 8192 must spill cleanly to SSD with host_limit == 0.
    {
        fake_fit_gpu igpu("FakeUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(256) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
        ok = require(model != nullptr && opts != nullptr, "9a: unified model and SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9a: context created under system_surplus == 0 with spill dir") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == n_train,
                             "9a: fit_context admitted full trained context (32768) via SSD spill") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr, "9a: context memory is llama_kv_cache") && ok;
                if (kv) {
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "9a: KV cache grew past 8192 cells") && ok;
                    ok = require(kv->has_ssd_backing() &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 4,
                                 "9a: all layers spilled to SSD when host_limit == 0") && ok;
                }
            }
        }
    }

    // 9b. Same unified-memory GPU + transient system_surplus == 0 WITHOUT kv.spill_directory:
    //     must still clamp conservatively to 8192.
    {
        fake_fit_gpu igpu("FakeUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(256) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        auto opts  = make_opts(/*with_spill=*/false, /*force_zero_surplus=*/true);
        ok = require(model != nullptr && opts != nullptr, "9b: unified model and no-spill SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9b: context created without spill dir") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == 8192,
                             "9b: without spill dir, fit_context still clamps to 8192") && ok;
            }
        }
    }

    // 9c. Unified-memory GPU + transient system_surplus == 0 + kv.spill_directory + tight device staging room:
    //     12 MiB fits single-layer staging + mask at 16384 (~8.06 MiB) but NOT at 32768 (~16.13 MiB).
    {
        fake_fit_gpu igpu("FakeTightUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(12) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
        ok = require(model != nullptr && opts != nullptr, "9c: tight unified model and SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9c: context created with tight device staging room") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == 16384,
                             "9c: device staging room still caps logical context at 16384") && ok;
            }
        }
    }

    // 9d. Discrete GPU where device_room (24 MiB) < all 8 layers at 8192 cells (32 MiB, so !fits(8192) on device),
    //     yet holds 1-layer staging + mask at 32768 cells (~16.13 MiB), with kv.spill_directory:
    //     must still admit 32768 via SSD KV spill instead of skipping spill on !fits(8192).
    {
        fake_fit_gpu dgpu("FakeTightDiscreteGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&dgpu.device, 8, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/false);
        ok = require(model != nullptr && opts != nullptr, "9d: discrete model and SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9d: discrete context created when !fits(8192) on device") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == n_train,
                             "9d: discrete GPU with tight VRAM still admits 32768 via SSD spill") && ok;
            }
        }
    }

    // 9e. A CPU-only context may spill KV for host pressure, but doing so cannot
    // make room for a separate encoder's device allocation.
    {
        auto model = make_real_tiny_llama(nullptr, 4, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/false);
        ok = require(model != nullptr && opts != nullptr, "9e: CPU model and SSD options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "9e: CPU context created with spill directory") && ok;
            if (ctx) {
                ok = require(!llama_ssd_reclaim_device_homes(ctx.get(), 1),
                             "9e: device reclaim must leave host KV resident") && ok;
            }
        }
    }

    // 9f. Unified multi-sequence context (n_seq_max=2, kv_unified=true) with kv.spill_directory:
    //     admits full trained context under system_surplus == 0, spills to sparse SSD backing,
    //     preserves explicit unified n_ctx > n_train without clamping, and keeps non-unified
    //     multi-sequence contexts rejected.
    {
        // Use 131072 cells (32 MiB per K/V slot) so APFS 16 MiB hole-rounding still leaves measurable holes.
        constexpr uint32_t multi_train = 131072;
        fake_fit_gpu igpu("FakeUnifiedMultiGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(512) << 20, size_t(512) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, multi_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
        ok = require(model != nullptr && opts != nullptr, "9f: unified multi-seq model and SSD options created") && ok;
        if (model && opts) {
            // 9f-1: fit_requested (n_ctx == 0), n_seq_max == 2, kv_unified == true -> admits multi_train & spills sparsely.
            llama_context_params cp = base_cparams(opts.get());
            cp.n_seq_max  = 2;
            cp.kv_unified = true;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "9f-1: unified 2-seq context created with kv.spill_directory") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == multi_train,
                             "9f-1: fit_context admitted full trained context (131072) for unified 2-seq") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr, "9f-1: context memory is llama_kv_cache") && ok;
                if (kv) {
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "9f-1: unified 2-seq KV cache grew past 8192 cells") && ok;
                    ok = require(kv->has_ssd_backing() &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 4,
                                 "9f-1: all layers spilled to SSD when host_limit == 0") && ok;
                    ok = require(kv->ssd_backing_is_sparse(),
                                 "9f-1: unified 2-seq context selected sparse SSD backing") && ok;
                    ok = require(kv->ssd_backing_allocated_bytes() < kv->ssd_backing_size_bytes(),
                                 "9f-1: sparse physical allocation stays below virtual backing size") && ok;
                    std::printf("kv_context_unified2[fit]: n_ctx=%u size=%zu sparse=%d alloc=%zu\n",
                                llama_n_ctx(ctx.get()), kv->ssd_backing_size_bytes(),
                                kv->ssd_backing_is_sparse() ? 1 : 0, kv->ssd_backing_allocated_bytes());
                }
            }

            // 9f-2: explicit unified multi-seq n_ctx > multi_train is preserved without clamping and spills sparsely.
            llama_context_params cp_explicit = base_cparams(opts.get());
            cp_explicit.n_ctx      = multi_train * 2;
            cp_explicit.n_seq_max  = 2;
            cp_explicit.kv_unified = true;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_exp(
                llama_init_from_model(model.get(), cp_explicit), llama_free);
            ok = require(ctx_exp != nullptr, "9f-2: explicit 2x n_train unified 2-seq context created") && ok;
            if (ctx_exp) {
                ok = require(llama_n_ctx(ctx_exp.get()) == multi_train * 2,
                             "9f-2: explicit unified multi-seq n_ctx preserved without clamping") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx_exp->get_memory());
                ok = require(kv != nullptr && kv->grow_cells(16384) && kv->has_ssd_backing() &&
                             kv->ssd_backing_is_sparse() &&
                             kv->ssd_backing_allocated_bytes() < kv->ssd_backing_size_bytes(),
                             "9f-2: explicit unified 2-seq context grows and spills sparsely") && ok;
            }

            // 9f-3: non-unified multi-seq (kv_unified == false, n_seq_max == 2) with kv.spill_directory remains rejected.
            llama_context_params cp_non_unified = base_cparams(opts.get());
            cp_non_unified.n_ctx      = 32768;
            cp_non_unified.n_seq_max  = 2;
            cp_non_unified.kv_unified = false;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_rej(
                llama_init_from_model(model.get(), cp_non_unified), llama_free);
            ok = require(ctx_rej == nullptr,
                         "9f-3: non-unified multi-sequence context still rejects kv.spill_directory") && ok;
        }
    }

    return ok;
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_dsv41(
        ggml_backend_dev_t dev, uint32_t layers_count, uint32_t n_ctx_train,
        const std::vector<uint32_t> & compress_ratios,
        uint32_t key_length, uint32_t indexer_key_length, bool no_alloc = false) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK41, gguf.get());
    const uint32_t n_vocab = 64;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,                llm_arch_name(LLM_ARCH_DEEPSEEK41));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                          n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                      n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,                    uint32_t(256));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                         layers_count);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,           uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,                 uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,                uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,             uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,                key_length);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,              key_length);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,                uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,               uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,          uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,            uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,           compress_ratios);
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,   160000.0f);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        indexer_key_length);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,             uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,         1e-5f);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,              uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,            1e-6f);
    ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                    uint32_t(0));
    ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                    10.0f);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,          uint32_t(512));
    ms.add_kv(LLM_KV_EXPERT_COUNT,                        uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                   uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,                 uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                  uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                1.0f);
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                 true);
    {
        const LLM_KV kv(LLM_ARCH_DEEPSEEK41);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) { token_map[i] = int32_t(i % 31); }
        const std::vector<uint64_t> mults   = { 76632096046245ull, 4839876093313ull, 35959672319349ull };
        const std::vector<uint64_t> primes  = { 101, 103, 107, 109 };
        const std::vector<uint64_t> offsets = { 0, 101, 204, 311 };
        ms.add_kv(LLM_KV_ENGRAM_LAYER_IDS,      std::vector<uint32_t>{1});
        ms.add_kv(LLM_KV_ENGRAM_HEAD_COUNT,     uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_KEY_LENGTH,     uint32_t(64));
        ms.add_kv(LLM_KV_ENGRAM_MAX_NGRAM_SIZE, uint32_t(3));
        ms.add_kv(LLM_KV_ENGRAM_PAD_ID,         uint32_t(2));
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_MULTIPLIERS).c_str(), GGUF_TYPE_UINT64, mults.data(),     mults.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_PRIMES).c_str(),      GGUF_TYPE_UINT64, primes.data(),    primes.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_OFFSETS).c_str(),     GGUF_TYPE_UINT64, offsets.data(),   offsets.size());
        gguf_set_arr_data(ms.gguf_ctx, kv(LLM_KV_ENGRAM_TOKEN_MAP).c_str(),   GGUF_TYPE_INT32,  token_map.data(), token_map.size());
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,                     "no_vocab");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;
    mparams.no_alloc = no_alloc;

    return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_init_from_user(gguf.get(), no_alloc ? [](ggml_tensor *, void *) {} : zero_init_tensor, nullptr, mparams),
        llama_model_free);
}

// Test 10: DeepSeek-V4 / V4.1 llama_kv_cache_dsv4 3-tier KV spill (VRAM -> Host RAM -> SSD -> VRAM),
// cell_ratio accounting across compressed sub-caches, rollback on refusal, and end-to-end fit_context admission.
bool test_dsv4_three_tier_spill(ggml_backend_t cpu, const std::filesystem::path & directory) {
    bool ok = true;
    using T = llama_kv_cache::kv_tier;

    // 10a. Direct llama_kv_cache_dsv4 3-tier progression on a discrete fake GPU:
    //      4 compressed layers (il = 2, 3, 4, 5), ratio = 16:
    //        - kv_csa: key_length=512 F16 -> 1024 B/comp-cell (initial 256 cells = 256 KiB/layer, 1024 KiB total)
    //        - kv_lid: idx_length=128 F16 ->  256 B/comp-cell (initial 256 cells =  64 KiB/layer,  256 KiB total)
    //        - kv_raw: fixed SWA window (512 <= 8192) stays resident
    {
        fake_fit_gpu dgpu("FakeDSV4GPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(64) << 20, size_t(256) << 20);
        auto model = make_real_tiny_dsv41(&dgpu.device, /*layers=*/6, /*n_train=*/32768,
            {0, 0, 16, 16, 16, 16}, /*key_len=*/512, /*idx_len=*/128, /*no_alloc=*/false);
        ok = require(model != nullptr, "10a: synthetic DSV4.1 model created") && ok;
        if (!model) {
            return false;
        }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        int32_t spilled_count = 0;
        {
            llama_kv_cache_dsv4 dsv4(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                /*swa_full=*/false, /*unified=*/false, /*kv_size=*/32768, /*n_seq_max=*/1,
                /*n_ubatch=*/128, /*n_pad=*/1, nullptr, nullptr);

            ok = require(dsv4.can_spill(), "10a: DSV4 cache reports can_spill() == true") && ok;
            ok = require(dsv4.memory_breakdown_dynamic_q8().empty(),
                         "10a: DSV4 cache keeps dynamic Q8_0 disabled (K-only compressed latent)") && ok;
            ok = require(!dsv4.has_compressible_device_f16_layers() && !dsv4.compress_one_device_f16_layer(),
                         "10a: DSV4 cache reports no dynamic-Q8 compressible layers") && ok;

            // kv_stage_bytes must reflect 1 full CSA layer (2048 comp cells * 1024 B = 2 MiB),
            // without adding fixed-size kv_raw (size_max = 512 <= 8192).
            const auto stage = dsv4.kv_stage_bytes();
            ok = require(stage.count(&dgpu.device) == 1 && stage.at(&dgpu.device) == size_t(2048) * 1024,
                         "10a: DSV4 kv_stage_bytes equals 1 compressed CSA layer") && ok;

            budget->spill_directory = directory.u8string();
            budget->host_spill      = true;
            budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
            budget->dynamic_q8      = true; // must remain a no-op on DSV4
            budget->resident_cells  = 8192;
            // Device limit 2600 KiB:
            //  - Initial 256 comp cells: 4 CSA (1024 KiB) + 4 LID (256 KiB) = 1280 KiB -> all RESIDENT.
            //  - Grow to 768 comp cells (reserve_cells(1) -> n_pos=8192 -> 513 -> pad 768):
            //    4 LID (768 KiB) grow first (all RESIDENT); stage_res at 768*16=12288 logical cells = 816 KiB
            //    -> cap = 1784 KiB -> 1 CSA layer (768 KiB) stays RESIDENT, 3 CSA layers spill to HOST!
            //  - Grow to 1792 comp cells (reserve_cells(16385) -> n_pos=24576 -> 1537 -> pad 1792):
            //    4 LID (1792 KiB), 4 CSA (7168 KiB total -> 1792 KiB each):
            //    with host_limit = 3800 KiB, CSA layers span HOST + SSD while LID stays protected!
            budget->device_limit[&dgpu.device]  = 2600 * 1024;
            budget->device_shared[&dgpu.device] = false;
            budget->host_limit                  = 3800 * 1024;
            budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

            ok = require(dsv4.set_kv_spill(budget), "10a: DSV4 set_kv_spill accepted") && ok;
            ok = require(budget->device_used[&dgpu.device] == size_t(1280) * 1024 &&
                         budget->stage_row_bytes[&dgpu.device] == 64 &&
                         budget->active_cells == 256 * 16,
                         "10a: cell_ratio-scaled initial device_used, stage_row_bytes, and active_cells exact") && ok;

            // Write deterministic FP16 patterns into cells 0..255 of all 4 CSA and 4 LID layers.
            auto write_k_layer = [](llama_kv_cache * kv, int32_t il, uint32_t n_cells, uint32_t seed_base) {
                ggml_tensor * t = kv->get_k_storage(il);
                const size_t ne0 = size_t(t->ne[0]);
                std::vector<ggml_fp16_t> buf(ne0 * n_cells);
                for (uint32_t c = 0; c < n_cells; ++c) {
                    for (size_t j = 0; j < ne0; ++j) {
                        buf[c * ne0 + j] = ggml_fp32_to_fp16(float(((seed_base + c * 17 + j * 3) % 251) - 125) * 0.25f);
                    }
                }
                ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
            };
            auto check_k_layer = [&](llama_kv_cache * kv, int32_t il, uint32_t n_cells, uint32_t seed_base, const char * label) {
                ggml_tensor * t = kv->get_k_storage(il);
                const size_t ne0 = size_t(t->ne[0]);
                std::vector<ggml_fp16_t> buf(ne0 * n_cells);
                ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
                for (uint32_t c = 0; c < n_cells; ++c) {
                    for (size_t j = 0; j < ne0; ++j) {
                        const ggml_fp16_t want = ggml_fp32_to_fp16(float(((seed_base + c * 17 + j * 3) % 251) - 125) * 0.25f);
                        if (buf[c * ne0 + j] != want) {
                            std::fprintf(stderr, "FAIL: 10a %s il=%d cell=%u idx=%zu mismatch\n", label, il, c, j);
                            ok = false;
                            return;
                        }
                    }
                }
            };

            for (int32_t il = 2; il <= 5; ++il) {
                write_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100));
                write_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100));
            }

            // Step 1: Grow to 768 comp cells -> all 4 LID stay RESIDENT, CSA spills partially to HOST.
            ok = require(dsv4.reserve_cells(1) && dsv4.get_csa()->get_size() == 768 && dsv4.get_lid()->get_size() == 768,
                         "10a: grew compressed caches 256 -> 768") && ok;
            ok = require(dsv4.get_lid()->get_n_layers_in_tier(T::RESIDENT) == 4,
                         "10a: all 4 hot LID layers stayed RESIDENT ahead of bulky CSA") && ok;
            ok = require(dsv4.get_csa()->get_layer_tier(2) == T::RESIDENT &&
                         dsv4.get_csa()->get_layer_tier(3) == T::HOST &&
                         dsv4.get_csa()->get_layer_tier(4) == T::HOST &&
                         dsv4.get_csa()->get_layer_tier(5) == T::HOST &&
                         dsv4.get_csa()->get_n_layers_quantized() == 0 &&
                         !dsv4.get_csa()->has_ssd_backing() && spilled_count == 3,
                         "10a: 3 bulky CSA layers spilled VRAM -> HOST losslessly (0 Q8, 0 SSD)") && ok;
            for (int32_t il = 2; il <= 5; ++il) {
                check_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100), "after VRAM->HOST CSA");
                check_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100), "after VRAM->HOST LID");
            }

            // Step 2: Grow further to 1792 comp cells -> CSA spills to HOST + SSD, bit-exact preserved.
            ok = require(dsv4.reserve_cells(16385) && dsv4.get_csa()->get_size() == 1792 && dsv4.get_lid()->get_size() == 1792,
                         "10a: grew compressed caches 768 -> 1792") && ok;
            ok = require(dsv4.get_csa()->has_ssd_backing() &&
                         dsv4.get_csa()->get_n_layers_in_tier(T::SSD) > 0 &&
                         dsv4.get_csa()->get_n_layers_in_tier(T::HOST) > 0 &&
                         dsv4.get_csa()->get_n_layers_quantized() == 0,
                         "10a: CSA spans HOST + SSD tiers at 1792 comp cells with 0 Q8") && ok;
            for (int32_t il = 2; il <= 5; ++il) {
                check_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100), "after HOST->SSD CSA");
                check_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100), "after HOST->SSD LID");
            }

            // Step 3: fit_cells(0) trims back to 256 comp cells -> promotes all layers back to RESIDENT & releases SSD.
            ok = require(dsv4.fit_cells(0) && dsv4.get_csa()->get_size() == 256 && dsv4.get_lid()->get_size() == 256,
                         "10a: fit_cells(0) trimmed compressed caches back to 256") && ok;
            ok = require(dsv4.get_csa()->get_n_layers_in_tier(T::RESIDENT) == 4 &&
                         dsv4.get_lid()->get_n_layers_in_tier(T::RESIDENT) == 4 &&
                         !dsv4.get_csa()->has_ssd_backing() && !dsv4.get_lid()->has_ssd_backing() &&
                         spilled_count == 0 && budget->total_spilled_layers == 0 && budget->host_used == 0,
                         "10a: all CSA and LID layers promoted back to RESIDENT and SSD released") && ok;
            for (int32_t il = 2; il <= 5; ++il) {
                check_k_layer(dsv4.get_csa(), il, 256, uint32_t(1000 + il * 100), "after full promote CSA");
                check_k_layer(dsv4.get_lid(), il, 256, uint32_t(2000 + il * 100), "after full promote LID");
            }

            // Step 4: spill_one_device_layer() spills CSA before touching LID.
            ok = require(dsv4.spill_one_device_layer(), "10a: spill_one_device_layer succeeded") && ok;
            ok = require(dsv4.get_csa()->get_n_layers_in_tier(T::HOST) == 1 &&
                         dsv4.get_lid()->get_n_layers_in_tier(T::RESIDENT) == 4,
                         "10a: spill_one_device_layer evicted CSA ahead of LID") && ok;
            ok = require(dsv4.fit_cells(0) && dsv4.get_csa()->get_n_layers_in_tier(T::RESIDENT) == 4,
                         "10a: promoted CSA back after spill_one_device_layer") && ok;

            // Step 5: Rollback when a later sub-cache refuses growth (allow LID's 256 KiB, refuse CSA's larger delta).
            dsv4.set_commit([](size_t /*h*/, size_t d, bool /*r*/, const std::function<bool()> & alloc) {
                if (d > size_t(600) * 1024) {
                    return false;
                }
                return alloc();
            });
            // Disable spill paths temporarily so refusal propagates cleanly to rollback.
            budget->host_spill = false;
            budget->spill_directory.clear();
            ok = require(!dsv4.reserve_cells(1), "10a: reserve_cells returns false on refused CSA growth") && ok;
            ok = require(dsv4.get_lid()->get_size() == 256 && dsv4.get_csa()->get_size() == 256,
                         "10a: rollback restored LID back to 256 after CSA refused") && ok;
        }
        ok = require(budget->device_used[&dgpu.device] == 0 && budget->host_used == 0 && budget->total_spilled_layers == 0,
                     "10a: DSV4 destructor returned all shared budget bytes") && ok;

        // 10a-2. Compact SWA sub-cache (size_max=512 <= n_grow_default) with resident_cells == 0:
        //        must stay resident without charging device_used or raising stage_row_bytes above CSA's 64 B/cell.
        {
            llama_kv_cache_dsv4 dsv4(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                /*swa_full=*/false, /*unified=*/false, /*kv_size=*/32768, /*n_seq_max=*/1,
                /*n_ubatch=*/128, /*n_pad=*/1, nullptr, nullptr);
            auto zero_res_budget = std::make_shared<llama_kv_spill_budget>();
            zero_res_budget->host_spill                  = true;
            zero_res_budget->host_buft                   = llama_kv_growable_buft(ggml_backend_get_device(cpu));
            zero_res_budget->resident_cells              = 0;
            zero_res_budget->device_limit[&dgpu.device]  = size_t(11) << 20;
            zero_res_budget->device_shared[&dgpu.device] = false;
            zero_res_budget->host_limit                  = size_t(64) << 20;

            ok = require(dsv4.set_kv_spill(zero_res_budget),
                         "10a-2: DSV4 set_kv_spill accepted with resident_cells=0") && ok;
            ok = require(zero_res_budget->device_used[&dgpu.device] == size_t(1280) * 1024 &&
                         zero_res_budget->stage_row_bytes[&dgpu.device] == 64,
                         "10a-2: compact SWA kv_raw was not charged to spill budget or stage_row_bytes") && ok;
            ok = require(dsv4.reserve_cells(24577) &&
                         dsv4.get_csa()->get_n_layers_in_tier(T::RESIDENT) == 4 &&
                         dsv4.get_csa()->get_n_layers_in_tier(T::HOST) == 0,
                         "10a-2: 4 CSA layers stayed resident in 11 MiB budget without spurious spill") && ok;
        }
    }

    // 10b. High compression ratio (ratio = 64 -> initial 256 * 64 = 16384 logical cells > resident_cells = 8192):
    //      set_kv_spill must still succeed because cell_ratio > 1 chunks span more than one 8192-token step.
    {
        fake_fit_gpu dgpu("FakeDSV4Ratio64", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(64) << 20, size_t(256) << 20);
        auto model = make_real_tiny_dsv41(&dgpu.device, /*layers=*/6, /*n_train=*/65536,
            {0, 0, 64, 64, 64, 64}, /*key_len=*/512, /*idx_len=*/128, /*no_alloc=*/false);
        ok = require(model != nullptr, "10b: ratio-64 DSV4.1 model created") && ok;
        if (model) {
            llama_kv_cache_dsv4 dsv4(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                /*swa_full=*/false, /*unified=*/false, /*kv_size=*/65536, /*n_seq_max=*/1,
                /*n_ubatch=*/128, /*n_pad=*/1, nullptr, nullptr);
            auto budget = std::make_shared<llama_kv_spill_budget>();
            budget->host_spill = true;
            budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
            budget->resident_cells = 8192;
            budget->device_limit[&dgpu.device]  = 1600 * 1024;
            budget->device_shared[&dgpu.device] = false;
            budget->host_limit                  = size_t(64) << 20;
            ok = require(dsv4.set_kv_spill(budget),
                         "10b: set_kv_spill accepted when ratio=64 initial logical_size (16384) > resident_cells (8192)") && ok;
            ok = require(dsv4.reserve_cells(32768) && dsv4.get_csa()->get_n_layers_in_tier(T::HOST) > 0,
                         "10b: ratio-64 DSV4 spilled CSA layers to HOST on growth") && ok;
        }
    }

    // 10c. End-to-end llama_context::fit_context with synthetic LLM_ARCH_DEEPSEEK41:
    //      8 compressed layers (key_len=512 F16 -> 1 KiB/comp-cell, ratio=16):
    //      at 65536 tokens (4096 comp cells), 8 CSA = 32 MiB + 8 LID = 8 MiB > 22 MiB VRAM,
    //      while 1-layer staging (4 MiB) + fixed kv_raw (~5 MiB) + mask fits comfortably in 22 MiB VRAM.
    //      Verify discrete GPU admits full 65536 via Host-RAM spill, and unified GPU under
    //      zero system surplus admits full 65536 via SSD spill!
    {
        constexpr uint32_t n_train = 65536;
        const std::vector<uint32_t> ratios = {0, 0, 16, 16, 16, 16, 16, 16, 16, 16};
        auto make_opts = [&](bool with_spill, bool force_zero_surplus) {
            char err[256] = {};
            std::string spill_json = "[\"" + directory.u8string() + "\"]";
            std::vector<llama_ssd_override> ovs;
            if (with_spill) {
                ovs.push_back({ "kv.spill_directory", spill_json.c_str() });
            }
            if (force_zero_surplus) {
                ovs.push_back({ "host.headroom_mib", "1048576" });
            }
            return std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)>(
                llama_ssd_options_create(nullptr, ovs.empty() ? nullptr : ovs.data(), ovs.size(), nullptr, err, sizeof(err)),
                llama_ssd_options_free);
        };
        auto base_cparams = [](const llama_ssd_options * opts, bool swa_full = false) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 256;
            cp.n_ubatch        = 256;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.swa_full        = swa_full;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;
            return cp;
        };

        // Discrete GPU without spill_directory -> admits 65536 via Host-RAM spill.
        {
            fake_fit_gpu dgpu("FakeDSV4FitDiscrete", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(256) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&dgpu.device, 10, n_train, ratios, 512, 128);
            dgpu.free_vram = size_t(22) << 20;
            auto opts  = make_opts(/*with_spill=*/false, /*force_zero_surplus=*/false);
            ok = require(model != nullptr && opts != nullptr, "10c-disc: DSV4.1 model and opts created") && ok;
            if (model && opts) {
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
                ok = require(ctx != nullptr, "10c-disc: DSV4.1 context created") && ok;
                if (ctx) {
                    ok = require(llama_n_ctx(ctx.get()) == n_train,
                                 "10c-disc: fit_context admitted full 65536 DSV4 context via Host-RAM spill") && ok;
                    auto * dsv4 = dynamic_cast<llama_kv_cache_dsv4 *>(ctx->get_memory());
                    ok = require(dsv4 != nullptr && dsv4->can_spill(), "10c-disc: context memory is spillable DSV4") && ok;
                    if (dsv4) {
                        ok = require(dsv4->reserve_cells(49152) &&
                                     dsv4->get_csa()->get_n_layers_in_tier(T::HOST) > 0 &&
                                     dsv4->get_csa()->get_n_layers_quantized() == 0,
                                     "10c-disc: DSV4 growth spilled CSA layers to Host RAM without Q8") && ok;
                    }
                }
            }
        }

        // Unified GPU under zero system surplus + spill_directory -> admits 65536 via SSD spill
        // (with fixed SWA window, swa_full=false).
        {
            fake_fit_gpu igpu("FakeDSV4FitUnified", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(256) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&igpu.device, 10, n_train, ratios, 512, 128);
            igpu.free_vram = size_t(64) << 20;
            auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
            ok = require(model != nullptr && opts != nullptr, "10c-uma: DSV4.1 model and SSD opts created") && ok;
            if (model && opts) {
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), base_cparams(opts.get(), /*swa_full=*/false)), llama_free);
                ok = require(ctx != nullptr, "10c-uma: DSV4.1 context created with SSD spill dir") && ok;
                if (ctx) {
                    ok = require(llama_n_ctx(ctx.get()) == n_train,
                                 "10c-uma: fit_context admitted full 65536 DSV4 context via SSD spill") && ok;
                    auto * dsv4 = dynamic_cast<llama_kv_cache_dsv4 *>(ctx->get_memory());
                    ok = require(dsv4 != nullptr, "10c-uma: context memory is DSV4") && ok;
                    if (dsv4) {
                        ok = require(dsv4->reserve_cells(16384) &&
                                     dsv4->get_csa()->has_ssd_backing() &&
                                     dsv4->get_csa()->get_n_layers_in_tier(T::SSD) == 8,
                                     "10c-uma: DSV4 growth spilled all 8 CSA layers to SSD when host_limit == 0") && ok;
                    }
                }
            }
        }

        // Unified GPU with swa_full=true: kv_stage_bytes accounts for simultaneous raw + compressed
        // staging (at 65536: 64 MiB raw + 4 MiB CSA > 64 MiB), capping safely at 57344 and spilling
        // kv_raw, kv_lid, and kv_csa cleanly to SSD.
        {
            fake_fit_gpu igpu("FakeDSV4FitSwaFull", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(256) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&igpu.device, 10, n_train, ratios, 512, 128);
            igpu.free_vram = size_t(64) << 20;
            auto opts  = make_opts(/*with_spill=*/true, /*force_zero_surplus=*/true);
            ok = require(model != nullptr && opts != nullptr, "10c-swafull: DSV4.1 model and SSD opts created") && ok;
            if (model && opts) {
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), base_cparams(opts.get(), /*swa_full=*/true)), llama_free);
                ok = require(ctx != nullptr, "10c-swafull: DSV4.1 context created") && ok;
                if (ctx) {
                    ok = require(llama_n_ctx(ctx.get()) == 57344,
                                 "10c-swafull: fit_context capped at 57344 for simultaneous raw+CSA staging") && ok;
                    auto * dsv4 = dynamic_cast<llama_kv_cache_dsv4 *>(ctx->get_memory());
                    ok = require(dsv4 != nullptr, "10c-swafull: context memory is DSV4") && ok;
                    if (dsv4) {
                        ok = require(dsv4->reserve_cells(16384) &&
                                     dsv4->get_raw()->get_swa()->get_n_layers_in_tier(T::SSD) == 10 &&
                                     dsv4->get_lid()->get_n_layers_in_tier(T::SSD) == 8 &&
                                     dsv4->get_csa()->get_n_layers_in_tier(T::SSD) == 8,
                                     "10c-swafull: raw, lid, and csa all spilled cleanly to SSD") && ok;
                    }
                }
            }
        }
    }

    return ok;
}

#if defined(__linux__) || defined(__APPLE__)
bool count_resident_pages(const void * base, size_t bytes, size_t page, size_t & resident_out) {
    const size_t n_pages = (bytes + page - 1) / page;
    std::vector<uint8_t> vec(n_pages, 0);
#if defined(__APPLE__)
    if (mincore(reinterpret_cast<caddr_t>(const_cast<void *>(base)), bytes,
                reinterpret_cast<char *>(vec.data())) != 0) {
        return false;
    }
#else
    if (mincore(const_cast<void *>(base), bytes, vec.data()) != 0) {
        return false;
    }
#endif
    size_t cnt = 0;
    for (uint8_t state : vec) {
#if defined(__APPLE__)
        if ((state & MINCORE_INCORE) != 0) { ++cnt; }
#else
        if ((state & 1u) != 0) { ++cnt; }
#endif
    }
    resident_out = cnt;
    return true;
}
#endif

#if defined(__linux__)
bool is_linux_ram_fs(const std::filesystem::path & dir) {
    struct statfs sf{};
    if (statfs(dir.c_str(), &sf) != 0) {
        return false;
    }
    // TMPFS_MAGIC = 0x01021994, RAMFS_MAGIC = 0x858458f6
    return sf.f_type == 0x01021994L || sf.f_type == 0x858458f6L;
}
#endif

// Test 11b: ssd::kv_backing sparse vs eager physical allocation, Direct I/O + mmap coherency, and hole reads.
bool test_kv_backing_sparse_virtual(const std::filesystem::path & directory) {
    bool ok = true;
    const size_t eager_bytes = size_t(16) << 20;  // 16 MiB eager control
    const size_t virt_bytes  = size_t(256) << 20; // 256 MiB sparse virtual extent
    const size_t chunk       = 65536;
    const size_t far_off     = size_t(200) << 20;
    const size_t mid_off     = size_t(100) << 20;

    // Eager control: full physical allocation before any write.
    {
        ssd::kv_backing eager(directory, eager_bytes, /*allow_sparse=*/false);
        ok = require(!eager.is_sparse(), "eager control: is_sparse() is false") && ok;
        ok = require(eager.allocated_bytes() >= eager_bytes,
                     "eager control: reserves full physical allocation upfront") && ok;
    }

    ssd::kv_backing backing(directory, virt_bytes, /*allow_sparse=*/true);
    ok = require(backing.data() != nullptr && backing.size() == virt_bytes,
                 "sparse: backing created with exact virtual size") && ok;
    const size_t alloc_before = backing.allocated_bytes();
    if (backing.is_sparse()) {
        ok = require(alloc_before < virt_bytes / 4,
                     "sparse: initial physical allocation stays far below virtual size") && ok;
    }

    std::vector<uint8_t> pat0(chunk), pat1(chunk), got(chunk);
    for (size_t i = 0; i < chunk; ++i) {
        pat0[i] = uint8_t((i * 131 + 7) & 0xFF);
        pat1[i] = uint8_t((i * 197 + 31) & 0xFF);
    }

    ok = require(backing.write_direct(0, pat0.data(), chunk), "sparse: write_direct at offset 0") && ok;
    ok = require(backing.write_direct(far_off, pat1.data(), chunk), "sparse: write_direct at far offset") && ok;

    const size_t alloc_after = backing.allocated_bytes();
    if (backing.is_sparse()) {
        ok = require(alloc_after >= 2 * chunk && alloc_after < virt_bytes / 4,
                     "sparse: physical allocation reflects only written extents") && ok;
    }
    std::printf("kv_backing_sparse: virt=%zu is_sparse=%d alloc_before=%zu alloc_after=%zu\n",
                virt_bytes, backing.is_sparse() ? 1 : 0, alloc_before, alloc_after);

    ok = require(backing.read_direct(0, got.data(), chunk) && got == pat0, "sparse: read_direct offset 0 matches") && ok;
    ok = require(backing.read_direct(far_off, got.data(), chunk) && got == pat1, "sparse: read_direct far offset matches") && ok;

    std::fill(got.begin(), got.end(), 0xAA);
    ok = require(backing.read_direct(mid_off, got.data(), chunk), "sparse: read_direct unwritten hole succeeds") && ok;
    bool all_zero = true;
    for (uint8_t b : got) {
        if (b != 0) { all_zero = false; break; }
    }
    ok = require(all_zero, "sparse: unwritten hole reads as zero via direct I/O") && ok;

    const auto * mapped = static_cast<const uint8_t *>(backing.data());
    ok = require(std::memcmp(mapped, pat0.data(), chunk) == 0, "sparse: mmap offset 0 matches") && ok;
    ok = require(std::memcmp(mapped + far_off, pat1.data(), chunk) == 0, "sparse: mmap far offset matches") && ok;
    bool mmap_zero = true;
    for (size_t i = 0; i < chunk; ++i) {
        if (mapped[mid_off + i] != 0) { mmap_zero = false; break; }
    }
    ok = require(mmap_zero, "sparse: unwritten hole reads as zero via mmap") && ok;

    // Verify reserve_range() bounds checks, data preservation, and physical extent reservation.
    ok = require(!backing.reserve_range(virt_bytes, 4096), "sparse: reserve_range rejects offset at EOF") && ok;
    ok = require(!backing.reserve_range(virt_bytes - 4096, 8192), "sparse: reserve_range rejects range past EOF") && ok;
    ok = require(!backing.reserve_range(std::numeric_limits<size_t>::max() - 16, 64), "sparse: reserve_range rejects overflow") && ok;
    const size_t res_off = size_t(64) << 20;
    const size_t res_len = size_t(1) << 20;
    ok = require(backing.reserve_range(0, chunk), "sparse: reserve_range over existing data succeeds") && ok;
    ok = require(std::memcmp(mapped, pat0.data(), chunk) == 0, "sparse: reserve_range preserves existing bytes") && ok;
    ok = require(backing.reserve_range(res_off, res_len), "sparse: reserve_range over hole succeeds") && ok;
#if defined(__linux__)
    if (backing.is_sparse()) {
        const size_t alloc_reserved = backing.allocated_bytes();
        ok = require(alloc_reserved >= alloc_after + res_len && alloc_reserved < virt_bytes / 4,
                     "sparse: Linux reserve_range commits physical extents without allocating full file") && ok;
    }
#endif
    return ok;
}

// Test 11c: unified multi-sequence llama_kv_cache selects sparse SSD backing vs eager single-sequence control.
bool test_kv_cache_unified_sparse_backing(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    // APFS can fill holes up to 16 MiB on a small write. Space the eight K/V
    // writes 32 MiB apart in both caches to leave measurable holes in sparse mode.
    constexpr uint32_t large_size = (32u << 20) / (row * sizeof(float));
    const uint32_t small_grow = 16;

    auto make_budget = [&]() {
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->resident_cells  = small_grow;
        budget->device_limit[&gpu.device]  = 16384;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        budget->synchronize = [](int32_t) {};
        return budget;
    };

    // Single-sequence control: eager preallocation.
    {
        auto model = make_model();
        llama_kv_cache kv_single(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            large_size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", small_grow, &gpu.device);
        auto budget = make_budget();
        ok = require(kv_single.set_kv_spill(budget), "11c single: budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (ok) {
            write_cells(ctx, kv_single, n_layer, 0, small_grow);
            ok = require(kv_single.grow_cells(2 * small_grow) && kv_single.has_ssd_backing(),
                         "11c single: spilled layers to SSD") && ok;
            ok = require(!kv_single.ssd_backing_is_sparse(),
                         "11c single: uses eager SSD backing") && ok;
            ok = require(kv_single.ssd_backing_allocated_bytes() >= kv_single.ssd_backing_size_bytes(),
                         "11c single: reserves full physical allocation") && ok;
            std::printf("kv_cache_ssd_mode[single]: size=%zu sparse=%d alloc=%zu\n",
                        kv_single.ssd_backing_size_bytes(), kv_single.ssd_backing_is_sparse() ? 1 : 0,
                        kv_single.ssd_backing_allocated_bytes());
        }
        ggml_free(ctx);
    }

    // Unified two-sequence cache: sparse on-demand allocation.
    {
        auto model = make_model();
        llama_kv_cache kv_multi(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            large_size, /*n_seq_max=*/2, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", small_grow, &gpu.device);
        auto budget = make_budget();
        ok = require(kv_multi.set_kv_spill(budget), "11c unified2: budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (ok) {
            write_cells(ctx, kv_multi, n_layer, 0, small_grow);
            ok = require(kv_multi.grow_cells(2 * small_grow) && kv_multi.has_ssd_backing(),
                         "11c unified2: spilled layers to SSD") && ok;
            ok = require(check_values(ctx, kv_multi, n_layer, small_grow,
                         "11c unified2: preserved initial spilled cells"), "11c unified2: data intact") && ok;
#if !defined(_WIN32)
            ok = require(kv_multi.ssd_backing_is_sparse(),
                         "11c unified2: selects sparse SSD backing on POSIX") && ok;
#endif
            if (kv_multi.ssd_backing_is_sparse()) {
                const size_t allocated = kv_multi.ssd_backing_allocated_bytes();
                ok = require(allocated > 0 && allocated < kv_multi.ssd_backing_size_bytes() / 2,
                             "11c unified2: spilled data occupies less than half the backing file") && ok;
            }
            std::printf("kv_cache_ssd_mode[unified2]: size=%zu sparse=%d alloc=%zu\n",
                        kv_multi.ssd_backing_size_bytes(), kv_multi.ssd_backing_is_sparse() ? 1 : 0,
                        kv_multi.ssd_backing_allocated_bytes());
        }
        ggml_free(ctx);
    }
    return ok;
}


// Test 11d (F1): sparse multi-range capacity accounting rejects growth when each range fits
// individually but their sum exceeds available volume space (both standalone kv_backing and
// 4-layer SSD llama_kv_cache growth).
bool test_sparse_multi_range_sum_limit(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;

    // 11d-a: standalone kv_backing with 8 x 2 MiB ranges (16 MiB total) against 3 MiB free space.
    {
        constexpr size_t range_sz   = size_t(2) << 20;  // 2 MiB per range (fits individually in 3 MiB)
        constexpr size_t free_cap   = size_t(3) << 20;  // 3 MiB volume headroom
        constexpr size_t virt_bytes = size_t(64) << 20;
        ssd::kv_backing backing(directory, virt_bytes, /*allow_sparse=*/true);
        if (backing.is_sparse()) {
            const size_t base_alloc = backing.allocated_bytes();
            backing.set_sparse_avail_space_query([&](uint64_t & avail) {
                const size_t cur_alloc = backing.allocated_bytes();
                const size_t consumed  = cur_alloc > base_alloc ? (cur_alloc - base_alloc) : 0;
                avail = (free_cap > consumed) ? uint64_t(free_cap - consumed) : 0;
                return true;
            });

            std::vector<ssd::kv_backing::byte_range> batch;
            for (size_t i = 0; i < 8; ++i) {
                batch.push_back({ i * (size_t(4) << 20), range_sz });
            }
            // Sum (16 MiB) exceeds 3 MiB even though each 2 MiB range fits alone.
            ok = require(!backing.reserve_ranges(batch.data(), batch.size()),
                         "11d-a: reserve_ranges rejects 8x2 MiB batch against 3 MiB free") && ok;
            // Rollback left no partial reservation behind: a single 2 MiB range still succeeds.
            ok = require(backing.reserve_range(batch[0].offset, batch[0].bytes),
                         "11d-a: first 2 MiB range fits after atomic batch refusal") && ok;
            // Re-reserving the already-reserved range is idempotent (no double counting).
            ok = require(backing.reserve_range(batch[0].offset, batch[0].bytes),
                         "11d-a: re-reserving already-reserved range succeeds") && ok;
            // A second 2 MiB range pushes cumulative demand to 4 MiB > 3 MiB and must fail.
            ok = require(!backing.reserve_range(batch[1].offset, batch[1].bytes),
                         "11d-a: second 2 MiB range rejected once cumulative demand reaches 4 MiB > 3 MiB") && ok;
        }
    }

    // 11d-b: 4 SSD layers with 256-byte rows growing 8,192 -> 16,384 cells (8 x 2 MiB = 16 MiB)
    // against 3 MiB free headroom must refuse growth cleanly without exposing unbacked holes.
    {
        constexpr uint32_t layers_cnt = 4;
        constexpr uint32_t heads_cnt  = 4;
        constexpr uint32_t hdim       = 16; // 64 floats = 256 B/row
        constexpr uint32_t row_elems  = heads_cnt * hdim;
        constexpr uint32_t g_step     = 8192;
        constexpr uint32_t max_cells  = 32768;

        auto model = std::make_unique<llama_model>(llama_model_default_params());
        model->hparams = {};
        model->arch = LLM_ARCH_LLAMA;
        model->hparams.n_layer = layers_cnt;
        model->hparams.n_embd_head_k_full = hdim;
        model->hparams.n_embd_head_v_full = hdim;
        for (uint32_t il = 0; il < layers_cnt; ++il) {
            model->hparams.n_head_kv_arr[il] = heads_cnt;
        }

        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            max_cells, /*n_seq_max=*/2, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);
        uint64_t avail_cap   = uint64_t(128) << 20;
        size_t   alloc_floor = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        budget->synchronize                = [](int32_t) {};
        budget->ssd_sparse_avail_space     = [&](uint64_t & avail) {
            const size_t cur = kv.ssd_backing_allocated_bytes();
            const size_t used = cur > alloc_floor ? (cur - alloc_floor) : 0;
            avail = (avail_cap > used) ? (avail_cap - used) : 0;
            return true;
        };

        ok = require(kv.set_kv_spill(budget), "11d-b: budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (ok) {
            // Grow 8,192 -> 16,384 cells to spill all 4 layers to sparse SSD backing.
            const uint32_t spilled_cells = 2 * g_step;
            ok = require(kv.grow_cells(spilled_cells) && kv.get_size() == spilled_cells &&
                         kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == layers_cnt,
                         "11d-b: all 4 layers spilled to SSD at 16,384 cells") && ok;
            // Write sentinel values to cells [0, 8).
            std::vector<float> sentinel(8 * row_elems);
            for (uint32_t il = 0; il < layers_cnt; ++il) {
                for (int kind = 0; kind < 2; ++kind) {
                    ggml_tensor * t = view(ctx, kv, kind, il, spilled_cells);
                    for (size_t i = 0; i < sentinel.size(); ++i) {
                        sentinel[i] = float(kind * 100000 + il * 10000 + i);
                    }
                    ggml_backend_tensor_set(t, sentinel.data(), 0, sentinel.size() * sizeof(float));
                }
            }
            if (kv.ssd_backing_is_sparse()) {
                // Tighten remaining headroom to 3 MiB: growing 16,384 -> 24,576 adds 8,192 cells
                // per K/V store (8 x 2 MiB = 16 MiB total > 3 MiB, while each 2 MiB range fits alone).
                alloc_floor = kv.ssd_backing_allocated_bytes();
                avail_cap   = uint64_t(3) << 20;
                ok = require(!kv.grow_cells(3 * g_step),
                             "11d-b: grow_cells(24576) refused when 4-layer sum (16 MiB) exceeds 3 MiB free") && ok;
                ok = require(kv.get_size() == spilled_cells,
                             "11d-b: cache size remains 16,384 after refused growth") && ok;
                // Verify all previously written sentinel rows remain intact and readable.
                std::vector<float> got(8 * row_elems);
                for (uint32_t il = 0; il < layers_cnt; ++il) {
                    for (int kind = 0; kind < 2; ++kind) {
                        ggml_tensor * t = view(ctx, kv, kind, il, spilled_cells);
                        ggml_backend_tensor_get(t, got.data(), 0, got.size() * sizeof(float));
                        for (size_t i = 0; i < got.size(); ++i) {
                            const float want = float(kind * 100000 + il * 10000 + i);
                            if (got[i] != want) {
                                ok = require(false, "11d-b: sentinel row corrupted after refused growth") && ok;
                                break;
                            }
                        }
                    }
                }
            }
        }
        ggml_free(ctx);
    }
    return ok;
}

// Test 11e (F2): moving a RESIDENT layer to sparse SSD must be atomic on both capacity refusal
// (K+V rejected together before mutating either store) and direct V-write refusal after K succeeds
// (leaving original resident K/V stores, tier state, budget accounting, and live rows intact).
bool test_sparse_kv_move_atomic_on_v_refusal(
        ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t layers_cnt = 2;
    constexpr uint32_t heads_cnt  = 2;
    constexpr uint32_t hdim       = 32; // 64 F32 elems = 256 B/row/store
    constexpr uint32_t row_elems  = heads_cnt * hdim;
    constexpr uint32_t g_step     = 256; // 256 * 256 B = 65,536 B per store; K+V = 131,072 B
    constexpr uint32_t max_cells  = 1024;
    constexpr size_t   store_bytes = size_t(g_step) * size_t(row_elems) * sizeof(float); // 65,536 B
    constexpr size_t   two_layer_bytes = size_t(layers_cnt) * store_bytes * 2;          // 262,144 B

    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer = layers_cnt;
    model->hparams.n_embd_head_k_full = hdim;
    model->hparams.n_embd_head_v_full = hdim;
    for (uint32_t il = 0; il < layers_cnt; ++il) {
        model->hparams.n_head_kv_arr[il] = heads_cnt;
    }

    auto write_cells = [&](ggml_context * ctx, llama_kv_cache & kv, uint32_t n_layers, uint32_t c0, uint32_t c1) {
        std::vector<float> buf(size_t(c1 - c0) * row_elems);
        for (uint32_t il = 0; il < n_layers; ++il) {
            for (int kind = 0; kind < 2; ++kind) {
                ggml_tensor * t = view(ctx, kv, kind, il, c1);
                for (uint32_t c = c0; c < c1; ++c) {
                    for (uint32_t i = 0; i < row_elems; ++i) {
                        buf[size_t(c - c0) * row_elems + i] = float(kind * 100000 + il * 10000 + c * 100 + i);
                    }
                }
                ggml_backend_tensor_set(t, buf.data(), size_t(c0) * row_elems * sizeof(float), buf.size() * sizeof(float));
            }
        }
    };
    auto check_values = [&](ggml_context * ctx, llama_kv_cache & kv, uint32_t n_layers, uint32_t n_cells, const char * tag) -> bool {
        std::vector<float> got(size_t(n_cells) * row_elems);
        for (uint32_t il = 0; il < n_layers; ++il) {
            for (int kind = 0; kind < 2; ++kind) {
                ggml_tensor * t = view(ctx, kv, kind, il, n_cells);
                ggml_backend_tensor_get(t, got.data(), 0, got.size() * sizeof(float));
                for (uint32_t c = 0; c < n_cells; ++c) {
                    for (uint32_t i = 0; i < row_elems; ++i) {
                        const float expected = float(kind * 100000 + il * 10000 + c * 100 + i);
                        if (got[size_t(c) * row_elems + i] != expected) {
                            std::fprintf(stderr, "FAIL: %s: layer %u kind %d cell %u elem %u corrupted (got %g expected %g)\n",
                                         tag, il, kind, c, i, got[size_t(c) * row_elems + i], expected);
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    };

    // 11e-1: Atomic K+V capacity refusal in both CACHED and DIRECT modes (headroom fits K alone
    // = 64 KiB, but refuses K+V = 128 KiB together before mutating either store).
    for (int mode = 0; mode < 2; ++mode) {
        const bool cached_mode = (mode == 0);
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            max_cells, /*n_seq_max=*/2, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);
        kv.set_commit([&](size_t /*host_bytes*/, size_t device_bytes, bool /*restoring*/, const std::function<bool()> & alloc) {
            if (device_bytes > size_t(g_step) * size_t(row_elems) * sizeof(float) * 2) {
                return false;
            }
            return alloc();
        });

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = false;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = g_step;
        budget->device_limit[&gpu.device]  = two_layer_bytes + 8192;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        budget->should_enable_ssd_page_cache = [cached_mode](uint64_t) { return cached_mode; };
        budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };
        // Enough for K alone (64 KiB) + 16 KiB slack, but strictly less than K+V (128 KiB).
        budget->ssd_sparse_avail_space     = [&](uint64_t & avail) {
            avail = store_bytes + (size_t(16) << 10);
            return true;
        };

        const bool budget_ok = require(kv.set_kv_spill(budget), "11e-1: budget accepted");
        ok = budget_ok && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (budget_ok) {
            write_cells(ctx, kv, layers_cnt, 0, g_step);
            const bool grew = kv.grow_cells(2 * g_step);
            const char * mode_tag = cached_mode ? "11e-1[cached]" : "11e-1[direct]";
            ok = require(!grew && kv.get_size() == g_step,
                         cached_mode ? "11e-1[cached]: growth refused atomically when K+V exceeds headroom"
                                     : "11e-1[direct]: growth refused atomically when K+V exceeds headroom") && ok;
            ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 0 &&
                         kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == layers_cnt,
                         cached_mode ? "11e-1[cached]: failed layer stays RESIDENT"
                                     : "11e-1[direct]: failed layer stays RESIDENT") && ok;
            ok = require(spilled_count == 0 && budget->total_spilled_layers == 0,
                         cached_mode ? "11e-1[cached]: spilled layer accounting stays consistent (0)"
                                     : "11e-1[direct]: spilled layer accounting stays consistent (0)") && ok;
            ok = check_values(ctx, kv, layers_cnt, g_step, mode_tag) && ok;
        }
        ggml_free(ctx);
    }

    // 11e-2: Direct-I/O V write failure AFTER K write succeeded on an existing sparse SSD backing
    // leaves the moving layer RESIDENT with bit-exact K/V rows and consistent spilled accounting.
    {
        constexpr uint32_t layers_3 = 3;
        auto model3 = std::make_unique<llama_model>(llama_model_default_params());
        model3->hparams = {};
        model3->arch = LLM_ARCH_LLAMA;
        model3->hparams.n_layer = layers_3;
        model3->hparams.n_embd_head_k_full = hdim;
        model3->hparams.n_embd_head_v_full = hdim;
        for (uint32_t il = 0; il < layers_3; ++il) {
            model3->hparams.n_head_kv_arr[il] = heads_cnt;
        }
        llama_kv_cache kv(*model3, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            max_cells, /*n_seq_max=*/2, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);
        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = false;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = g_step;
        // 3 layers at 512 cells need 768 KiB; 528 KiB fits 1 RESIDENT (256 KiB) + 1 stage (256 KiB),
        // spilling 2 layers to sparse SSD while keeping layer 0 RESIDENT.
        budget->device_limit[&gpu.device]  = 2 * two_layer_bytes + 16384;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        budget->should_enable_ssd_page_cache = [](uint64_t) { return false; };
        budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };

        const bool budget_ok = require(kv.set_kv_spill(budget), "11e-2: budget accepted");
        ok = budget_ok && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (budget_ok) {
            write_cells(ctx, kv, layers_3, 0, g_step);
            ok = require(kv.grow_cells(2 * g_step) &&
                         kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 2 &&
                         kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 1 &&
                         spilled_count == 2,
                         "11e-2: initial growth spilled 2 layers to sparse SSD and kept layer 0 RESIDENT") && ok;
            write_cells(ctx, kv, layers_3, g_step, 2 * g_step);

            // Fail the 2nd write_direct call (V of layer 0 after K of layer 0 succeeds).
            int write_calls = 0;
            kv.set_ssd_write_fail_hook_for_test([&](size_t /*off*/, size_t /*bytes*/) -> bool {
                ++write_calls;
                return write_calls >= 2;
            });
            kv.set_commit([&](size_t /*host_bytes*/, size_t device_bytes, bool /*restoring*/, const std::function<bool()> & alloc) {
                if (device_bytes > 0) {
                    return false;
                }
                return alloc();
            });
            const bool grew2 = kv.grow_cells(3 * g_step);
            kv.set_ssd_write_fail_hook_for_test({});

            ok = require(write_calls >= 2, "11e-2: reached V write failure after K write succeeded") && ok;
            ok = require(!grew2 && kv.get_size() == 2 * g_step,
                         "11e-2: growth refused cleanly after V write failure") && ok;
            ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 2 &&
                         kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 1 &&
                         spilled_count == 2 && budget->total_spilled_layers == 2,
                         "11e-2: layer 0 remained RESIDENT with consistent spilled accounting (2)") && ok;
            ok = check_values(ctx, kv, layers_3, 2 * g_step, "11e-2") && ok;
        }
        ggml_free(ctx);
    }
    return ok;
}

// Test 11f (F3): reactive Q8_0 SSD fallback during grow_cells() must not publish or prefault
// new cells when the growth tail [n_old, n) cannot be reserved on sparse SSD backing.
bool test_reactive_q8_ssd_fallback_tail_reservation_failure(
        ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t layers_cnt = 2;
    constexpr uint32_t heads_cnt  = 4;
    constexpr uint32_t hdim       = 64; // 256 F16 elems -> 512 B F16, 272 B Q8_0
    constexpr uint32_t row_elems  = heads_cnt * hdim;
    constexpr uint32_t g_step     = 256; // 256 * 272 B = 69,632 B/store (5 x 16 KiB pages = 80 KiB; K+V = 160 KiB)
    // 65,536 cells * 512 B F16 = 32 MiB/store (> 16 MiB) so macOS APFS keeps disjoint K/V slots sparse.
    constexpr uint32_t max_cells  = 65536;

    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer = layers_cnt;
    model->hparams.n_embd_head_k_full = hdim;
    model->hparams.n_embd_head_v_full = hdim;
    for (uint32_t il = 0; il < layers_cnt; ++il) {
        model->hparams.n_head_kv_arr[il] = heads_cnt;
    }

    // Intercept FakeGPU0 growable alloc_buffer while fail_dev_alloc is armed so
    // compress_layers_to_q8's in-place device Q8_0 allocation fails and falls back to SSD.
    static bool s_fail_dev_alloc = false;
    static ggml_backend_buffer_t (*s_orig_alloc)(ggml_backend_buffer_type_t, size_t) = nullptr;
    s_orig_alloc = gpu.growable_buft.iface.alloc_buffer;
    s_fail_dev_alloc = false;
    auto orig_restore = [&]() {
        s_fail_dev_alloc = false;
        gpu.growable_buft.iface.alloc_buffer = s_orig_alloc;
    };
    struct alloc_guard {
        std::function<void()> fn;
        ~alloc_guard() { fn(); }
    } guard{ orig_restore };

    gpu.growable_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t sz) -> ggml_backend_buffer_t {
        if (s_fail_dev_alloc) {
            return nullptr;
        }
        return s_orig_alloc(buft, sz);
    };

    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
        max_cells, /*n_seq_max=*/2, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);

    // Trigger reactive spill on the first grow_cells(512) commit; once 1 layer demotes to SSD,
    // allow the remaining single resident layer's commit to succeed so grow_cells reaches the
    // final pre-publish SSD validation check!
    int commit_refusals = 0;
    kv.set_commit([&](size_t /*host_bytes*/, size_t device_bytes, bool /*restoring*/, const std::function<bool()> & alloc) {
        if (device_bytes > size_t(g_step) * size_t(row_elems) * sizeof(ggml_fp16_t) * 2) {
            ++commit_refusals;
            return false;
        }
        return alloc();
    });

    // Align-safe budget: [0, 256) Q8_0 K+V needs <= 160 KiB (at 16 KiB align) or <= 144 KiB (at 4 KiB align);
    // [0, 512) Q8_0 K+V needs >= 272 KiB. So 200 KiB fits live [0, 256) while refusing the [256, 512) tail!
    constexpr uint64_t live_only_cap = uint64_t(200) << 10;
    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory            = directory.u8string();
    budget->host_spill                 = false;
    budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->dynamic_q8                 = true;
    budget->resident_cells             = g_step;
    budget->device_limit[&gpu.device]  = size_t(64) << 20; // generous static limit -> no proactive spill
    budget->device_shared[&gpu.device] = false;
    budget->host_limit                 = 0;
    budget->ssd_page_cache_allowed.store(true, std::memory_order_release);
    budget->should_enable_ssd_page_cache = [](uint64_t) { return true; }; // exercise cached prefault guard too
    budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };
    budget->ssd_sparse_avail_space     = [&](uint64_t & avail) {
        const size_t used = kv.ssd_backing_allocated_bytes();
        avail = (live_only_cap > used) ? (live_only_cap - used) : 0;
        return true;
    };

    ok = require(kv.set_kv_spill(budget), "11f: budget accepted") && ok;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
    if (ok) {
        // Populate F16 rows [0, g_step) with non-zero values.
        std::vector<ggml_fp16_t> f16_in(size_t(g_step) * row_elems);
        for (uint32_t il = 0; il < layers_cnt; ++il) {
            for (int kind = 0; kind < 2; ++kind) {
                ggml_tensor * t = view(ctx, kv, kind, il, g_step);
                for (uint32_t c = 0; c < g_step; ++c) {
                    for (uint32_t i = 0; i < row_elems; ++i) {
                        f16_in[size_t(c) * row_elems + i] = ggml_fp32_to_fp16(float(1 + (c % 7) + (i % 5) * 0.25f));
                    }
                }
                ggml_backend_tensor_set(t, f16_in.data(), 0, f16_in.size() * sizeof(ggml_fp16_t));
            }
        }

        // Arm device reallocation failure so reactive compress_layers_to_q8 falls back to SSD.
        s_fail_dev_alloc = true;
        const bool grew = kv.grow_cells(2 * g_step);
        s_fail_dev_alloc = false;

        ok = require(commit_refusals >= 1, "11f: commit refusal triggered reactive spill") && ok;
        ok = require(!grew, "11f: grow_cells(512) refused when reactively demoted SSD layer tail cannot be reserved") && ok;
        ok = require(kv.get_size() == g_step, "11f: cache size stays at 256 (new cells not published)") && ok;
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 1 &&
                     kv.get_n_layers_quantized() == 1 && spilled_count == 1,
                     "11f: victim layer preserved as quantized Q8_0 on SSD without throwing") && ok;
        // Verify the preserved Q8_0 rows on SSD are readable and non-zero.
        ggml_tensor * k1 = view(ctx, kv, 0, 1, g_step);
        ggml_tensor * v1 = view(ctx, kv, 1, 1, g_step);
        ok = require(k1->type == GGML_TYPE_Q8_0 && v1->type == GGML_TYPE_Q8_0,
                     "11f: demoted layer K and V views rebound to Q8_0") && ok;
        std::vector<uint8_t> raw_k(ggml_row_size(GGML_TYPE_Q8_0, row_elems) * g_step);
        std::vector<uint8_t> raw_v(ggml_row_size(GGML_TYPE_Q8_0, row_elems) * g_step);
        ggml_backend_tensor_get(k1, raw_k.data(), 0, raw_k.size());
        ggml_backend_tensor_get(v1, raw_v.data(), 0, raw_v.size());
        const bool any_k = std::any_of(raw_k.begin(), raw_k.end(), [](uint8_t b) { return b != 0; });
        const bool any_v = std::any_of(raw_v.begin(), raw_v.end(), [](uint8_t b) { return b != 0; });
        ok = require(kv.ssd_backing_page_cache_allowed(), "11f: exercised cached SSD page-cache mode") && ok;
        ok = require(any_k && any_v, "11f: preserved Q8_0 K and V rows on SSD remain readable") && ok;
    }
    ggml_free(ctx);
    return ok;
}


// Test 11g (F1a + F1b + F4):
//  - F1a: Shared sparse_space_ledger across two kv_backing files (iSWA base + SWA) enforces
//         combined volume headroom (two 4 MiB reservations cannot both pass against 6 MiB free).
//  - F1b: Disjoint reservations after prior writes at 0 and 16 MiB never credit earlier physical
//         allocations or APFS hole-filling toward disjoint offsets 64/80/96/112 MiB.
//  - F4 (Linux): Partial fallocate(2) failure midway through the first uncovered interval punches
//         the partial prefix back to a hole while preserving prior live data bit-for-bit.
bool test_sparse_shared_ledger_disjoint_and_partial_rollback(const std::filesystem::path & directory) {
    bool ok = true;

    // 11g-1 (F1a): Two sparse backings sharing one ledger against 6 MiB total free space.
    {
        constexpr size_t virt_bytes = size_t(32) << 20;
        constexpr size_t tail_sz    = size_t(4) << 20;
        constexpr size_t free_cap   = size_t(6) << 20;
        ssd::kv_backing b_base(directory, virt_bytes, /*allow_sparse=*/true);
        ssd::kv_backing b_swa(directory, virt_bytes, /*allow_sparse=*/true);
        if (b_base.is_sparse() && b_swa.is_sparse()) {
            auto ledger = ssd::kv_backing::make_sparse_space_ledger();
            b_base.set_sparse_space_ledger(ledger);
            b_swa.set_sparse_space_ledger(ledger);
            const size_t floor_alloc = b_base.allocated_bytes() + b_swa.allocated_bytes();
            b_base.set_sparse_avail_space_query([&](uint64_t & avail) {
                const size_t cur  = b_base.allocated_bytes() + b_swa.allocated_bytes();
                const size_t used = cur > floor_alloc ? (cur - floor_alloc) : 0;
                avail = (free_cap > used) ? uint64_t(free_cap - used) : 0;
                return true;
            });

            ok = require(b_base.reserve_range(0, tail_sz),
                         "11g-1: first iSWA backing reserves 4 MiB against 6 MiB shared headroom") && ok;
            // Without any separate write between the two calls, the second backing must see <= 2 MiB
            // remaining and refuse a 4 MiB tail (cannot expose 8 MiB against 6 MiB free).
            ok = require(!b_swa.reserve_range(0, tail_sz),
                         "11g-1: second iSWA backing refuses 4 MiB against remaining 2 MiB shared headroom") && ok;
            ok = require(b_swa.reserve_range(0, size_t(1) << 20),
                         "11g-1: second iSWA backing admits 1 MiB within remaining 2 MiB shared headroom") && ok;
        }
    }

    // 11g-2 (F1b): Disjoint offsets (0, 16, 64, 80, 96, 112 MiB) in a 128 MiB sparse file.
    // Prior allocated blocks (including macOS APFS 18 MiB hole-fill from 0 & 16 MiB) must never
    // grant phantom credit to disjoint 4 MiB batches against 5 MiB simulated headroom.
    {
        constexpr size_t virt_bytes = size_t(128) << 20;
        constexpr size_t seg_sz     = size_t(2) << 20;
        ssd::kv_backing backing(directory, virt_bytes, /*allow_sparse=*/true);
        if (backing.is_sparse()) {
            const ssd::kv_backing::byte_range init_r[2] = {
                { size_t(0) << 20,  seg_sz },
                { size_t(16) << 20, seg_sz },
            };
            ok = require(backing.reserve_ranges(init_r, 2),
                         "11g-2: initial 2 MiB ranges at 0 and 16 MiB reserved") && ok;
            auto * ptr = static_cast<uint8_t *>(backing.data());
            std::memset(ptr + (size_t(0) << 20),  0xA5, seg_sz);
            std::memset(ptr + (size_t(16) << 20), 0x5A, seg_sz);
            backing.evict_pages(size_t(0) << 20,  seg_sz, /*dirty=*/true);
            backing.evict_pages(size_t(16) << 20, seg_sz, /*dirty=*/true);
            backing.finalize_dirty_evict();

            const size_t baseline_alloc = backing.allocated_bytes();
            constexpr uint64_t sim_headroom = uint64_t(5) << 20;
            backing.set_sparse_avail_space_query([&](uint64_t & avail) {
                const size_t cur  = backing.allocated_bytes();
                const size_t used = cur > baseline_alloc ? (cur - baseline_alloc) : 0;
                avail = (sim_headroom > used) ? (sim_headroom - used) : 0;
                return true;
            });

            const ssd::kv_backing::byte_range batch_a[2] = {
                { size_t(64) << 20, seg_sz },
                { size_t(80) << 20, seg_sz },
            };
            const ssd::kv_backing::byte_range batch_b[2] = {
                { size_t(96) << 20,  seg_sz },
                { size_t(112) << 20, seg_sz },
            };
            const bool a_ok = backing.reserve_ranges(batch_a, 2);
            const bool b_ok = backing.reserve_ranges(batch_b, 2);
            // Both 4 MiB disjoint batches together (8 MiB > 5 MiB) must NEVER both be accepted;
            // on macOS APFS, even batch_a is rejected and rolled back if hole-filling exceeds 5 MiB.
            ok = require(!(a_ok && b_ok),
                         "11g-2: disjoint 4 MiB batches at 64/80 and 96/112 MiB cannot both fit in 5 MiB") && ok;
            const size_t after_alloc = backing.allocated_bytes();
            const size_t growth = after_alloc > baseline_alloc ? (after_alloc - baseline_alloc) : 0;
            ok = require(growth <= size_t(sim_headroom),
                         "11g-2: physical allocation growth after disjoint batches never exceeds 5 MiB headroom") && ok;
            // Verify earlier live ranges at 0 and 16 MiB stayed bit-for-bit intact after any rollback.
            ok = require(ptr[0] == 0xA5 && ptr[(size_t(0) << 20) + seg_sz - 1] == 0xA5 &&
                         ptr[size_t(16) << 20] == 0x5A && ptr[(size_t(16) << 20) + seg_sz - 1] == 0x5A,
                         "11g-2: prior live data at 0 and 16 MiB preserved bit-for-bit") && ok;
        }
    }

#if defined(__linux__)
    // 11g-3 (F4): Simulate ext4 partial allocation failure (allocating a prefix of uncovered[0]
    // then returning ENOSPC) and verify rollback punches the partial prefix back to baseline while
    // leaving prior live data intact.
    {
        constexpr size_t virt_bytes = size_t(16) << 20;
        constexpr size_t live_sz    = size_t(64) << 10;
        constexpr size_t fail_off   = size_t(1) << 20;
        constexpr size_t fail_len   = size_t(2) << 20;
        ssd::kv_backing backing(directory, virt_bytes, /*allow_sparse=*/true);
        if (backing.is_sparse()) {
            ok = require(backing.reserve_range(0, live_sz), "11g-3: reserve live sentinel range") && ok;
            std::vector<uint8_t> sentinel(live_sz);
            for (size_t i = 0; i < live_sz; ++i) {
                sentinel[i] = uint8_t((i * 37 + 11) & 0xFF);
            }
            ok = require(backing.write_direct(0, sentinel.data(), sentinel.size()),
                         "11g-3: write live sentinel range") && ok;
            const size_t alloc_before = backing.allocated_bytes();
            bool hook_ran = false;
            backing.set_sparse_alloc_hook_for_test([&](int fd, size_t off, size_t len) -> int {
                hook_ran = true;
                // Allocate the first half via real fallocate(2), then fail with ENOSPC (simulating ext4).
                const size_t prefix = len / 2;
                if (prefix > 0) {
                    (void) fallocate(fd, 0, off_t(off), off_t(prefix));
                }
                return ENOSPC;
            });
            ok = require(!backing.reserve_range(fail_off, fail_len),
                         "11g-3: partial fallocate ENOSPC returns false") && ok;
            backing.set_sparse_alloc_hook_for_test({});
            ok = require(hook_ran, "11g-3: partial fallocate fault-injection hook ran") && ok;
            const size_t alloc_after = backing.allocated_bytes();
            ok = require(alloc_after <= alloc_before,
                         "11g-3: rollback punched partial prefix back to baseline physical usage") && ok;
            // Verify prior live sentinel data is untouched bit-for-bit.
            std::vector<uint8_t> readback(live_sz, 0);
            ok = require(backing.read_direct(0, readback.data(), readback.size()) && readback == sentinel,
                         "11g-3: prior live sentinel data preserved bit-for-bit after partial rollback") && ok;
        }
    }
#endif


    // 11g-4 (F7): Reserving inside an already-allocated gap (e.g. [2, 4) MiB after APFS hole-fill
    // from 0 & 16 MiB allocated 18 MiB) must NOT charge phantom debt that blocks a subsequent fresh
    // extent [18, 20) MiB within remaining free space.
    {
        constexpr size_t virt_bytes = size_t(128) << 20;
        constexpr size_t seg_sz     = size_t(2) << 20;
        ssd::kv_backing backing(directory, virt_bytes, /*allow_sparse=*/true);
        if (backing.is_sparse()) {
            const ssd::kv_backing::byte_range init_r[2] = {
                { size_t(0) << 20,  seg_sz },
                { size_t(16) << 20, seg_sz },
            };
            ok = require(backing.reserve_ranges(init_r, 2), "11g-4: init 0 & 16 MiB reserved") && ok;
            auto * ptr = static_cast<uint8_t *>(backing.data());
            std::memset(ptr + (size_t(0) << 20),  0x33, seg_sz);
            std::memset(ptr + (size_t(16) << 20), 0x44, seg_sz);
            backing.evict_pages(size_t(0) << 20,  seg_sz, /*dirty=*/true);
            backing.evict_pages(size_t(16) << 20, seg_sz, /*dirty=*/true);
            backing.finalize_dirty_evict();

            const size_t base_alloc = backing.allocated_bytes();
            // On macOS APFS base_alloc is 18 MiB -> cap 21 MiB (3 MiB free);
            // on Linux ext4/tmpfs base_alloc is 4 MiB -> cap 9 MiB (5 MiB free so [2,4) + [18,20) = 4 MiB fits, [20,22) fails).
            const size_t cap = (base_alloc >= (size_t(16) << 20))
                ? (base_alloc + (size_t(3) << 20))
                : (base_alloc + (size_t(5) << 20));
            backing.set_sparse_avail_space_query([&](uint64_t & avail) {
                const size_t cur = backing.allocated_bytes();
                avail = (cap > cur) ? uint64_t(cap - cur) : 0;
                return true;
            });

            ok = require(backing.reserve_range(size_t(2) << 20, seg_sz),
                         "11g-4: reserve [2, 4) MiB inside gap succeeds") && ok;
            ok = require(backing.reserve_range(size_t(18) << 20, seg_sz),
                         "11g-4: fresh [18, 20) MiB succeeds without phantom debt from [2, 4) MiB") && ok;
            ok = require(!backing.reserve_range(size_t(20) << 20, seg_sz),
                         "11g-4: next [20, 22) MiB exceeds remaining headroom and is refused") && ok;
        }
    }

    return ok;
}

// Test 11g-5 (F6): K-only (MLA-style, v_store uninitialized with GGML_TYPE_COUNT) unified
// multi-sequence sparse SSD spill must skip V without asserting and preserve live K rows.
bool test_sparse_k_only_mla_spill(
        ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t layers_cnt = 2;
    constexpr uint32_t heads_cnt  = 2;
    constexpr uint32_t hdim_k     = 32; // 64 F32 elems = 256 B/row
    constexpr uint32_t row_elems  = heads_cnt * hdim_k;
    constexpr uint32_t g_step     = 64;
    constexpr uint32_t max_cells  = 512;

    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_DEEPSEEK2;
    model->hparams.n_layer = layers_cnt;
    model->hparams.n_lora_kv = 32;
    model->hparams.n_embd_head_k_full = hdim_k;
    model->hparams.n_embd_head_v_full = hdim_k;
    model->hparams.n_embd_head_k_mla_impl = 64;
    model->hparams.n_embd_head_v_mla_impl = 32; // enables hparams.is_mla() -> K-only cache (v_store.buf == nullptr, type == GGML_TYPE_COUNT)
    for (uint32_t il = 0; il < layers_cnt; ++il) {
        model->hparams.n_head_kv_arr[il] = heads_cnt;
    }

    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
        max_cells, /*n_seq_max=*/2, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory            = directory.u8string();
    budget->host_spill                 = false;
    budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->dynamic_q8                 = false;
    budget->resident_cells             = 0;
    budget->device_limit[&gpu.device]  = 0; // force all K-only layers onto sparse SSD
    budget->device_shared[&gpu.device] = false;
    budget->host_limit                 = 0;
    budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };

    ok = require(kv.set_kv_spill(budget), "11g-5: K-only MLA budget accepted") && ok;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
    if (ok) {
        std::vector<std::vector<float>> ref_k(layers_cnt, std::vector<float>(size_t(g_step) * row_elems));
        for (uint32_t il = 0; il < layers_cnt; ++il) {
            for (size_t i = 0; i < ref_k[il].size(); ++i) {
                ref_k[il][i] = float(il * 10000 + i) * 0.125f + 1.0f;
            }
            ggml_tensor * tk = view(ctx, kv, 0, il, g_step);
            ggml_backend_tensor_set(tk, ref_k[il].data(), 0, ref_k[il].size() * sizeof(float));
        }
        ok = require(kv.grow_cells(2 * g_step), "11g-5: K-only MLA grew and spilled to sparse SSD") && ok;
        ok = require(kv.ssd_backing_is_sparse() &&
                     kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == layers_cnt &&
                     spilled_count == int32_t(layers_cnt),
                     "11g-5: all K-only MLA layers moved to sparse SSD") && ok;
        for (uint32_t il = 0; il < layers_cnt && ok; ++il) {
            ggml_tensor * tk = view(ctx, kv, 0, il, 2 * g_step);
            std::vector<float> got(size_t(g_step) * row_elems);
            ggml_backend_tensor_get(tk, got.data(), 0, got.size() * sizeof(float));
            ok = require(got == ref_k[il], "11g-5: K-only MLA live rows preserved bit-for-bit on sparse SSD") && ok;
        }
    }
    ggml_free(ctx);
    return ok;
}

// Test 11h (F2a): Reactive Q8_0 SSD fallback with insufficient space even for live rows (128 KiB)
// or V write failure after K must NOT throw or drop original stores; both F16 layers stay RESIDENT
// with bit-exact live rows and consistent accounting.
bool test_reactive_q8_ssd_fallback_live_row_preservation(
        ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t layers_cnt = 2;
    constexpr uint32_t heads_cnt  = 4;
    constexpr uint32_t hdim       = 64;
    constexpr uint32_t row_elems  = heads_cnt * hdim;
    constexpr uint32_t g_step     = 256;
    constexpr uint32_t max_cells  = 1024;

    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer = layers_cnt;
    model->hparams.n_embd_head_k_full = hdim;
    model->hparams.n_embd_head_v_full = hdim;
    for (uint32_t il = 0; il < layers_cnt; ++il) {
        model->hparams.n_head_kv_arr[il] = heads_cnt;
    }

    static bool s_fail_dev_alloc_11h = false;
    static ggml_backend_buffer_t (*s_orig_alloc_11h)(ggml_backend_buffer_type_t, size_t) = nullptr;
    s_orig_alloc_11h = gpu.growable_buft.iface.alloc_buffer;
    s_fail_dev_alloc_11h = false;
    struct alloc_guard {
        std::function<void()> fn;
        ~alloc_guard() { fn(); }
    } guard{ [&]() {
        s_fail_dev_alloc_11h = false;
        gpu.growable_buft.iface.alloc_buffer = s_orig_alloc_11h;
    } };
    gpu.growable_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t sz) -> ggml_backend_buffer_t {
        if (s_fail_dev_alloc_11h) {
            return nullptr;
        }
        return s_orig_alloc_11h(buft, sz);
    };

    static bool s_fail_dev_commit_11h = false;
    static bool (*s_orig_commit_11h)(ggml_backend_buffer_t, size_t) = nullptr;
    s_orig_commit_11h = fake_gpu_growable::s_cpu_set_committed;
    s_fail_dev_commit_11h = false;
    struct commit_guard {
        std::function<void()> fn;
        ~commit_guard() { fn(); }
    } cguard{ [&]() {
        s_fail_dev_commit_11h = false;
        fake_gpu_growable::s_cpu_set_committed = s_orig_commit_11h;
    } };
    fake_gpu_growable::s_cpu_set_committed = [](ggml_backend_buffer_t buf, size_t bytes) -> bool {
        if (s_fail_dev_commit_11h) {
            return false;
        }
        return s_orig_commit_11h(buf, bytes);
    };

    // Case 11h-0: 128 KiB available in CACHED mode + virtual alloc refusal.
    // Case 11h-1: 128 KiB available in DIRECT mode + virtual alloc refusal.
    // Case 11h-2 (F2-B): virtual alloc SUCCEEDS while physical set_committed REFUSES + no fallback (128 KiB SSD).
    for (int sub = 0; sub < 4; ++sub) {
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            max_cells, /*n_seq_max=*/2, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);

        kv.set_commit([&](size_t /*host_bytes*/, size_t device_bytes, bool /*restoring*/, const std::function<bool()> & alloc) {
            if (device_bytes > size_t(g_step) * size_t(row_elems) * sizeof(ggml_fp16_t) * 2) {
                return false;
            }
            return alloc();
        });

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = (sub == 3) ? std::string() : directory.u8string();
        budget->host_spill                 = false;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = true;
        budget->resident_cells             = g_step;
        budget->device_limit[&gpu.device]  = size_t(64) << 20;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        const bool want_cached = (sub == 0);
        budget->ssd_page_cache_allowed.store(want_cached, std::memory_order_release);
        budget->should_enable_ssd_page_cache = [want_cached](uint64_t) { return want_cached; };
        budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };
        constexpr uint64_t tiny_cap = uint64_t(128) << 10; // < 136 KiB (4 KiB pages) / 160 KiB (16 KiB pages)
        budget->ssd_sparse_avail_space     = [&](uint64_t & avail) {
            if (sub == 0) {
                const size_t used = kv.ssd_backing_allocated_bytes();
                avail = (tiny_cap > used) ? (tiny_cap - used) : 0;
                return true;
            }
            // sub == 1: enough for K+V reservation, but fail direct write on V below (or 0 headroom on 2nd write)
            avail = uint64_t(1) << 20;
            return true;
        };

        ok = require(kv.set_kv_spill(budget), "11h: budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (ok) {
            std::vector<std::vector<ggml_fp16_t>> expected(layers_cnt * 2, std::vector<ggml_fp16_t>(size_t(g_step) * row_elems));
            for (uint32_t il = 0; il < layers_cnt; ++il) {
                for (int kind = 0; kind < 2; ++kind) {
                    auto & buf = expected[il * 2 + kind];
                    for (uint32_t c = 0; c < g_step; ++c) {
                        for (uint32_t i = 0; i < row_elems; ++i) {
                            buf[size_t(c) * row_elems + i] = ggml_fp32_to_fp16(
                                float(1 + int(il * 3 + kind) + int((c + i) % 11) * 0.25f));
                        }
                    }
                    ggml_tensor * t = view(ctx, kv, kind, il, g_step);
                    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
                }
            }

            budget->ssd_sparse_avail_space = [&](uint64_t & avail) {
                const size_t used = kv.ssd_backing_allocated_bytes();
                avail = (tiny_cap > used) ? (tiny_cap - used) : 0;
                return true;
            };

            bool threw = false;
            bool grew  = false;
            if (sub >= 2) {
                // Virtual alloc_buffer succeeds; only physical set_committed fails (CUDA VMM commit OOM).
                s_fail_dev_commit_11h = true;
            } else {
                s_fail_dev_alloc_11h = true;
            }
            try {
                grew = kv.grow_cells(2 * g_step);
            } catch (...) {
                threw = true;
            }
            s_fail_dev_alloc_11h  = false;
            s_fail_dev_commit_11h = false;

            ok = require(!threw, "11h: reactive Q8_0 refusal did NOT throw") && ok;
            if (kv.has_ssd_backing()) {
                ok = require(kv.ssd_backing_page_cache_allowed() == want_cached,
                             "11h: SSD backing honored requested cached vs direct mode") && ok;
            }
            if (sub == 3) {
                // No spill directory & no host_spill, virtual alloc succeeded, physical commit failed:
                // emergency host Q8_0 preservation keeps every layer usable without throwing.
                ok = require(grew && kv.get_size() == 2 * g_step,
                             "11h-3: emergency host Q8_0 preservation kept cache live without throwing") && ok;
                // No spill directory & no host_spill, virtual alloc succeeded, physical commit failed:
                // emergency host Q8_0 preservation keeps every layer usable without throwing.
                ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) >= 1 &&
                             kv.get_n_layers_quantized() >= 1 &&
                             spilled_count == int32_t(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST)),
                             "11h-3: physical commit refusal preserved usable Q8_0 pair in host RAM with consistent accounting") && ok;
                for (uint32_t il = 0; il < layers_cnt && ok; ++il) {
                    for (int kind = 0; kind < 2 && ok; ++kind) {
                        ggml_tensor * t = view(ctx, kv, kind, il, g_step);
                        ok = require(t != nullptr && t->data != nullptr, "11h-3: live layer store remains valid") && ok;
                        if (t && t->type == GGML_TYPE_Q8_0) {
                            std::vector<uint8_t> raw(ggml_row_size(GGML_TYPE_Q8_0, row_elems) * g_step);
                            ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                            ok = require(std::any_of(raw.begin(), raw.end(), [](uint8_t b) { return b != 0; }),
                                         "11h-3: preserved Q8_0 rows are readable and non-zero") && ok;
                        }
                    }
                }
            } else {
                ok = require(!grew, "11h: grow_cells(512) cleanly returned false") && ok;
                ok = require(kv.get_size() == g_step, "11h: size remained 256") && ok;
                ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == layers_cnt &&
                             kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 0 &&
                             kv.get_n_layers_quantized() == 0 && spilled_count == 0,
                             "11h: all layers remained RESIDENT F16 with consistent accounting") && ok;

                for (uint32_t il = 0; il < layers_cnt && ok; ++il) {
                    for (int kind = 0; kind < 2 && ok; ++kind) {
                        ggml_tensor * t = view(ctx, kv, kind, il, g_step);
                        ok = require(t != nullptr && t->type == GGML_TYPE_F16,
                                     "11h: live layer store remains valid F16") && ok;
                        if (t) {
                            std::vector<ggml_fp16_t> got(size_t(g_step) * row_elems);
                            ggml_backend_tensor_get(t, got.data(), 0, got.size() * sizeof(ggml_fp16_t));
                            ok = require(got == expected[il * 2 + kind],
                                         "11h: live F16 rows preserved bit-for-bit after refusal") && ok;
                        }
                    }
                }
            }
        }
        ggml_free(ctx);
    }
    return ok;
}

// Test 11: ssd::kv_backing Direct I/O, mixed mmap + Direct I/O coherency, partial RMW, and mincore() eviction.
bool test_kv_backing_direct_io_and_coherency(const std::filesystem::path & directory, const char * tag) {
    bool ok = true;
    const size_t align = ssd::kv_backing::alignment();
#if defined(__linux__) || defined(__APPLE__)
    const long ps_long = sysconf(_SC_PAGESIZE);
    ok = require(ps_long > 0 && align >= size_t(ps_long) && align >= 4096,
                 "11: kv_backing::alignment >= OS page size and 4096") && ok;
#else
    ok = require(align >= 4096 && (align & (align - 1)) == 0,
                 "11: kv_backing::alignment is power-of-two >= 4096") && ok;
#endif

    // Use 2 MiB-aligned blocks so Linux 6.x large page-cache folios (up to 2 MiB) evict cleanly.
    const size_t block = std::max<size_t>(size_t(2) << 20, align);
    // Intentionally add an unaligned tail (+ 12345 B) to verify backing file padding & bounds checks.
    const size_t total_bytes = 3 * block + 12345;
    ssd::kv_backing backing(directory, total_bytes);
    const size_t ps = backing.page_alignment();

    ok = require(backing.data() != nullptr && backing.size() == total_bytes, "11: backing created with exact logical size") && ok;
    ok = require(ps >= align && (ps & (ps - 1)) == 0, "11: page_alignment is power-of-two >= alignment") && ok;

    std::printf("kv_backing[%s]: direct_io=%d nocache=%d page_align=%zu\n",
                tag, backing.is_direct_io() ? 1 : 0, backing.is_nocache() ? 1 : 0, ps);

#if defined(__APPLE__)
    ok = require(backing.is_nocache() && backing.is_direct_io(),
                 "11: macOS kv_backing enables F_NOCACHE direct I/O") && ok;
#elif defined(__linux__)
    const bool on_ram_fs = is_linux_ram_fs(directory);
    if (!on_ram_fs) {
        ok = require(backing.is_direct_io() && backing.is_nocache(),
                     "11: Linux disk kv_backing enables O_DIRECT") && ok;
    }
#endif

    // 11a: write_direct (unaligned source pointer) -> mincore() residency == 0 -> mmap read-back -> evict -> read_direct.
    {
        std::vector<uint8_t> src_storage(block + 64);
        uint8_t * src = src_storage.data() + 13; // intentionally unaligned src pointer
        for (size_t i = 0; i < block; ++i) {
            src[i] = uint8_t((i * 131 + (i >> 8) * 17 + 7) & 0xFF);
        }
        ok = require(backing.write_direct(0, src, block), "11a: write_direct(0, 2 MiB) succeeded") && ok;

#if defined(__APPLE__)
        size_t res_write = 999;
        ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_write) && res_write == 0,
                     "11a: macOS write_direct bypassed UBC (0 resident pages)") && ok;
#elif defined(__linux__)
        size_t res_write = 999;
        if (backing.is_direct_io()) {
            ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_write) && res_write == 0,
                         "11a: Linux O_DIRECT write_direct bypassed page cache (0 resident pages)") && ok;
        }
#endif

        // Read back through mmap view -> must match write_direct byte-for-byte.
        ok = require(std::memcmp(backing.data(), src, block) == 0,
                     "11a: mmap read-back matches write_direct byte-for-byte") && ok;

#if defined(__linux__) || defined(__APPLE__)
        size_t res_before = 0;
        size_t res_after = 999;
        {
            const size_t os_ps = size_t(ps_long);
            ok = require(count_resident_pages(backing.data(), block, os_ps, res_before) && res_before > 0,
                         "11a: mmap read faulted pages into OS cache") && ok;
            backing.evict_pages(0, block, /*dirty=*/false);
#if defined(__APPLE__)
            ok = require(count_resident_pages(backing.data(), block, os_ps, res_after) && res_after == 0,
                         "11a: macOS evict_pages dropped UBC residency to 0") && ok;
#elif defined(__linux__)
            if (!on_ram_fs) {
                ok = require(count_resident_pages(backing.data(), block, os_ps, res_after) && res_after == 0,
                             "11a: Linux evict_pages dropped page-cache residency to 0") && ok;
            }
#endif
        }
#endif

        // Direct read back into unaligned destination buffer must match byte-for-byte without repopulating cache.
        std::vector<uint8_t> dst_storage(block + 64, 0xA5);
        uint8_t * dst = dst_storage.data() + 19;
        ok = require(backing.read_direct(0, dst, block), "11a: read_direct(0, 2 MiB) succeeded") && ok;
        ok = require(std::memcmp(dst, src, block) == 0, "11a: read_direct matches write_direct byte-for-byte") && ok;
#if defined(__APPLE__)
        {
            size_t res_read = 999;
            ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_read) && res_read == 0,
                         "11a: macOS read_direct kept UBC residency at 0") && ok;
            std::printf("kv_backing[%s] mincore(2MiB/%zuB): after_write=%zu after_mmap=%zu after_evict=%zu after_read=%zu\n",
                        tag, size_t(ps_long), res_write, res_before, res_after, res_read);
        }
#elif defined(__linux__)
        if (backing.is_direct_io()) {
            size_t res_read = 999;
            ok = require(count_resident_pages(backing.data(), block, size_t(ps_long), res_read) && res_read == 0,
                         "11a: Linux O_DIRECT read_direct kept page-cache residency at 0") && ok;
            std::printf("kv_backing[%s] mincore(2MiB/%zuB): after_write=%zu after_mmap=%zu after_evict=%zu after_read=%zu\n",
                        tag, size_t(ps_long), res_write, res_before, res_after, res_read);
        }
#endif
    }

    // 11b: CRITICAL mixed mmap-write + read_direct coherency (simulating single-token KV append on SSD layer).
    {
        const size_t off = block;
        std::vector<uint8_t> expected(block);
        for (size_t i = 0; i < block; ++i) {
            expected[i] = uint8_t((i * 29 + 3) & 0xFF);
        }
        ok = require(backing.write_direct(off, expected.data(), block), "11b: initial write_direct succeeded") && ok;

        // Mutate scattered rows directly through mmap (making those pages DIRTY in OS page cache).
        auto * mapped = static_cast<uint8_t *>(backing.data()) + off;
        for (size_t k = 0; k < 64; ++k) {
            const size_t pos = (k * 31337) % (block - 256);
            for (size_t j = 0; j < 256; ++j) {
                const uint8_t v = uint8_t((k * 19 + j * 7 + 113) & 0xFF);
                mapped[pos + j]   = v;
                expected[pos + j] = v;
            }
        }

        // evict_pages(..., dirty=false) MUST NEVER discard dirty mmap writes!
        backing.evict_pages(off, block, /*dirty=*/false);

        // read_direct MUST flush dirty mmap pages first and return the exact latest bytes!
        std::vector<uint8_t> got_storage(block + 64, 0x5A);
        uint8_t * got = got_storage.data() + 17;
        ok = require(backing.read_direct(off, got, block), "11b: read_direct after mmap writes succeeded") && ok;
        ok = require(std::memcmp(got, expected.data(), block) == 0,
                     "11b: read_direct sees all recent in-place mmap writes coherently") && ok;

        // Overwrite entire block via mmap again (dirty), then evict_pages(..., dirty=true):
        // must flush cleanly, drop OS page cache to 0, and preserve every byte for both read_direct and mmap!
        for (size_t i = 0; i < block; ++i) {
            const uint8_t v = uint8_t((i * 73 + (i >> 10) * 11 + 41) & 0xFF);
            mapped[i]   = v;
            expected[i] = v;
        }
        backing.evict_pages(off, block, /*dirty=*/true);
#if defined(__APPLE__)
        {
            size_t res = 999;
            ok = require(count_resident_pages(mapped, block, size_t(ps_long), res) && res == 0,
                         "11b: macOS evict_pages(dirty=true) flushed and evicted UBC to 0") && ok;
        }
#elif defined(__linux__)
        if (!on_ram_fs) {
            size_t res = 999;
            ok = require(count_resident_pages(mapped, block, size_t(ps_long), res) && res == 0,
                         "11b: Linux evict_pages(dirty=true) flushed and evicted page cache to 0") && ok;
        }
#endif
        std::fill(got, got + block, 0);
        ok = require(backing.read_direct(off, got, block) && std::memcmp(got, expected.data(), block) == 0,
                     "11b: read_direct after evict_pages(dirty=true) matches byte-for-byte") && ok;
        ok = require(std::memcmp(mapped, expected.data(), block) == 0,
                     "11b: mmap read-back after evict_pages(dirty=true) matches byte-for-byte") && ok;
    }

    // 11c: Partial head/tail unaligned write_direct & read_direct RMW preservation + tail bounds checks.
    {
        const size_t base_off = 2 * block;
        const size_t span     = 4 * ps;
        std::vector<uint8_t> expected(span);
        auto * mapped = static_cast<uint8_t *>(backing.data()) + base_off;
        // Seed via mmap (dirty!) so partial-block RMW must also preserve dirty untouched neighbor bytes!
        for (size_t i = 0; i < span; ++i) {
            expected[i] = uint8_t((i * 17 + 99) & 0xFF);
            mapped[i]   = expected[i];
        }

        // Cross-page unaligned write starting mid-page 0 and ending mid-page 2.
        const size_t patch_off = 137;
        const size_t patch_len = 2 * ps - 311;
        std::vector<uint8_t> patch(patch_len);
        for (size_t i = 0; i < patch_len; ++i) {
            patch[i] = uint8_t((i * 53 + 21) & 0xFF);
            expected[patch_off + i] = patch[i];
        }
        ok = require(backing.write_direct(base_off + patch_off, patch.data(), patch_len),
                     "11c: cross-page unaligned write_direct succeeded") && ok;

        // Tiny intra-page unaligned write inside page 3 (both head and tail in same block).
        const size_t tiny_off = 3 * ps + 500;
        const size_t tiny_len = 123;
        std::vector<uint8_t> tiny(tiny_len);
        for (size_t i = 0; i < tiny_len; ++i) {
            tiny[i] = uint8_t((i * 97 + 5) & 0xFF);
            expected[tiny_off + i] = tiny[i];
        }
        ok = require(backing.write_direct(base_off + tiny_off, tiny.data(), tiny_len),
                     "11c: intra-page unaligned write_direct succeeded") && ok;

        // Verify via BOTH read_direct and mmap that neighbor bytes were preserved intact.
        std::vector<uint8_t> check(span, 0);
        ok = require(backing.read_direct(base_off, check.data(), span) &&
                     std::memcmp(check.data(), expected.data(), span) == 0,
                     "11c: read_direct confirms partial-block RMW preserved untouched dirty neighbors") && ok;
        ok = require(std::memcmp(mapped, expected.data(), span) == 0,
                     "11c: mmap confirms partial-block RMW preserved untouched neighbors") && ok;

        // Unaligned sub-range read_direct spanning page boundaries.
        const size_t sub_off = 73;
        const size_t sub_len = 3 * ps - 91;
        std::vector<uint8_t> sub_got(sub_len, 0);
        ok = require(backing.read_direct(base_off + sub_off, sub_got.data(), sub_len) &&
                     std::memcmp(sub_got.data(), expected.data() + sub_off, sub_len) == 0,
                     "11c: unaligned cross-page read_direct succeeded byte-for-byte") && ok;

        // Unaligned tail at the very end of logical_bytes (testing padded alloc_bytes).
        const size_t tail_off = total_bytes - 777;
        std::vector<uint8_t> tail_src(777), tail_got(777, 0);
        for (size_t i = 0; i < tail_src.size(); ++i) { tail_src[i] = uint8_t((i * 41 + 9) & 0xFF); }
        ok = require(backing.write_direct(tail_off, tail_src.data(), tail_src.size()) &&
                     backing.read_direct(tail_off, tail_got.data(), tail_got.size()) &&
                     std::memcmp(tail_got.data(), tail_src.data(), tail_src.size()) == 0,
                     "11c: tail write_direct/read_direct at logical_bytes boundary succeeded") && ok;

        // Out-of-bounds write_direct / read_direct must cleanly return false.
        uint8_t dummy = 0;
        ok = require(!backing.write_direct(total_bytes, &dummy, 1), "11c: OOB write_direct returns false") && ok;
        ok = require(!backing.read_direct(total_bytes, &dummy, 1), "11c: OOB read_direct returns false") && ok;
    }

    return ok;
}

// Test 12: End-to-end llama_kv_cache Tier-3 SSD Direct I/O layout, disjoint OS pages, evict, clear(true), and restore.
bool test_kv_cache_ssd_direct_io_lifecycle(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    using T = llama_kv_cache::kv_tier;

    // 12a: F32 3-tier cache: verify every SSD layer's K and V occupy strictly disjoint OS pages,
    //      mmap updates while spilled survive evict_ssd_pages(true) + read_direct restore, and clear(true) zeroes cleanly.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true, size,
            /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->resident_cells  = grow;
        budget->device_limit[&gpu.device]  = 16384;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0; // force all overflow straight to Tier-3 SSD!
        budget->synchronize = [](int32_t) {};

        ok = require(kv.set_kv_spill(budget), "12a: budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        if (ok) {
            write_cells(ctx, kv, n_layer, 0, grow);
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing(), "12a: spilled layers to SSD") && ok;
            ok = require(llama_kv_cache::has_ssd_backing_for_budget(budget.get()),
                         "12a: budget registry reports active SSD backing") && ok;

            const size_t align = ssd::kv_backing::alignment();
            ok = require(kv.ssd_backing_alignment() >= align, "12a: SSD alignment >= OS page size") && ok;

            // Verify every SSD-backed K and V tensor starts on an OS-page boundary and occupies disjoint pages.
            std::vector<uintptr_t> addrs;
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (kv.get_layer_tier(int32_t(il)) != T::SSD) {
                    continue;
                }
                ggml_tensor * tk = view(ctx, kv, 0, il, 2 * grow);
                ggml_tensor * tv = view(ctx, kv, 1, il, 2 * grow);
                const uintptr_t ak = reinterpret_cast<uintptr_t>(tk->data);
                const uintptr_t av = reinterpret_cast<uintptr_t>(tv->data);
                ok = require((ak % align) == 0 && (av % align) == 0,
                             "12a: SSD K/V tensor data pointers are OS-page aligned") && ok;
                addrs.push_back(ak);
                addrs.push_back(av);
            }
            ok = require(addrs.size() == 2 * size_t(n_layer), "12a: all 4 layers (8 K/V tensors) placed on SSD") && ok;
            std::sort(addrs.begin(), addrs.end());
            for (size_t i = 1; i < addrs.size(); ++i) {
                ok = require(addrs[i] - addrs[i - 1] >= align,
                             "12a: adjacent SSD K/V tensors occupy strictly disjoint OS pages") && ok;
            }

            // Verify spilled 0..16 data survived Direct I/O write, then append 16..32 via mmap,
            // flush+evict via budget hook, and restore all layers back to RESIDENT via read_direct!
            ok = check_values(ctx, kv, n_layer, grow, "12a: initial spill preserved 0..16 via write_direct") && ok;
            write_cells(ctx, kv, n_layer, grow, 2 * grow);
            llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
            ok = check_values(ctx, kv, n_layer, 2 * grow, "12a: post-evict_ssd_pages preserved 0..32") && ok;

            // Trim back to grow -> promotes SSD layers back to RESIDENT via read_direct!
            kv.trim_cells(grow);
            ok = require(!kv.has_ssd_backing() && !llama_kv_cache::has_ssd_backing_for_budget(budget.get()),
                         "12a: trim restored all SSD layers and released backing") && ok;
            ok = check_values(ctx, kv, n_layer, grow, "12a: read_direct restore preserved 0..16 bit-exact") && ok;

            // Re-spill to SSD, then test clear(true) zeroes SSD layers cleanly via write_direct!
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing(), "12a: re-spilled to SSD") && ok;
            kv.clear(/*data=*/true);
            for (uint32_t il = 0; il < n_layer && ok; ++il) {
                if (kv.get_layer_tier(int32_t(il)) != T::SSD) { continue; }
                for (int kind = 0; kind < 2 && ok; ++kind) {
                    ggml_tensor * t = view(ctx, kv, kind, il, 2 * grow);
                    std::vector<float> buf(2 * grow * row, 1.0f);
                    ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
                    for (float v : buf) {
                        if (v != 0.0f) {
                            ok = require(false, "12a: clear(true) zeroed all SSD cells");
                            break;
                        }
                    }
                }
            }
        }
        ggml_free(ctx);
    }

    // 12b: F16 -> dynamic Q8_0 Direct I/O spill to SSD, post-evict bit-exact restore, and SSD F16 clear(true).
    {
        auto model = std::make_unique<llama_model>(llama_model_default_params());
        model->hparams = {};
        model->arch = LLM_ARCH_LLAMA;
        model->hparams.n_layer = 2;
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        model->hparams.n_head_kv_arr[0] = 2;
        model->hparams.n_head_kv_arr[1] = 2;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false, /*unified=*/true, size,
            /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->resident_cells  = grow;
        // 128 elems F16 = 256 B K + 256 B V = 512 B/cell/layer -> 2 layers * 16 cells = 16384 B.
        budget->device_limit[&gpu.device]  = 16384;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0; // force direct F16 -> Q8_0 SSD write_direct!
        budget->synchronize = [](int32_t) {};

        ok = require(kv.set_kv_spill(budget), "12b: dynamic Q8 SSD budget accepted") && ok;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        if (ok) {
            for (int kind = 0; kind < 2; ++kind) {
                for (uint32_t il = 0; il < 2; ++il) {
                    ggml_tensor * t = view(ctx, kv, kind, il, grow);
                    std::vector<ggml_fp16_t> buf(grow * 128);
                    for (size_t i = 0; i < buf.size(); ++i) {
                        buf[i] = ggml_fp32_to_fp16(float(((int(i * 13 + il * 7 + kind * 31) % 101) - 50)) * 0.125f);
                    }
                    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(ggml_fp16_t));
                }
            }
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing() && kv.get_n_layers_quantized() == 2 &&
                         kv.get_n_layers_in_tier(T::SSD) == 2,
                         "12b: F16 -> Q8_0 chunked write_direct spilled both layers to SSD") && ok;

            // Snapshot exact Q8_0 bytes while spilled on SSD, evict pages, then trim to restore via read_direct.
            std::vector<std::vector<uint8_t>> snap(4);
            const size_t q8_bytes = ggml_row_size(GGML_TYPE_Q8_0, 128) * grow;
            for (int kind = 0; kind < 2; ++kind) {
                for (uint32_t il = 0; il < 2; ++il) {
                    auto & s = snap[size_t(kind) * 2 + il];
                    s.resize(q8_bytes);
                    ggml_backend_tensor_get(view(ctx, kv, kind, il, 2 * grow), s.data(), 0, q8_bytes);
                }
            }
            kv.evict_ssd_pages(/*flush_dirty=*/true);
            kv.trim_cells(grow);
            ok = require(!kv.has_ssd_backing() && kv.get_n_layers_in_tier(T::RESIDENT) == 2 &&
                         kv.get_n_layers_quantized() == 2,
                         "12b: restored both Q8_0 layers from SSD via read_direct") && ok;
            for (int kind = 0; kind < 2 && ok; ++kind) {
                for (uint32_t il = 0; il < 2 && ok; ++il) {
                    std::vector<uint8_t> got(q8_bytes, 0xCC);
                    ggml_backend_tensor_get(view(ctx, kv, kind, il, grow), got.data(), 0, q8_bytes);
                    ok = require(got == snap[size_t(kind) * 2 + il],
                                 "12b: restored Q8_0 bytes match SSD snapshot bit-for-bit") && ok;
                }
            }

            // Re-spill Q8_0 to SSD and invoke clear(true) at 2 * grow -> SSD layers remain Q8_0
            // (avoiding F16 staging inflation while still spilled) and clear(true) zeroes the Q8_0 bytes.
            // Subsequent trim_cells(grow) promotes both SSD Q8_0 layers directly back to RESIDENT F16.
            ok = require(kv.grow_cells(2 * grow) && kv.has_ssd_backing(), "12b: re-spilled Q8_0 to SSD") && ok;
            kv.clear(/*data=*/true);
            ok = require(kv.get_n_layers_quantized() == 2 && kv.get_n_layers_in_tier(T::SSD) == 2,
                         "12b: clear(true) kept unpromotable SSD layers Q8_0") && ok;
            const size_t q8_all_bytes = ggml_row_size(GGML_TYPE_Q8_0, 128) * 2 * grow;
            for (int kind = 0; kind < 2 && ok; ++kind) {
                for (uint32_t il = 0; il < 2 && ok; ++il) {
                    std::vector<uint8_t> got(q8_all_bytes, 0xFF);
                    ggml_backend_tensor_get(view(ctx, kv, kind, il, 2 * grow), got.data(), 0, q8_all_bytes);
                    for (uint8_t b : got) {
                        if (b != 0) {
                            ok = require(false, "12b: clear(true) zeroed SSD Q8_0 bytes via zero_direct");
                            break;
                        }
                    }
                }
            }
            kv.trim_cells(grow);
            ok = require(!kv.has_ssd_backing() && kv.get_n_layers_in_tier(T::RESIDENT) == 2 &&
                         kv.get_n_layers_quantized() == 0,
                         "12b: trim_cells(grow) promoted cleared SSD Q8_0 layers back to RESIDENT F16") && ok;
        }
        ggml_free(ctx);
    }

    return ok;
}

struct test_aligned_buf {
    void * ptr = nullptr;
    size_t cap = 0;

    ~test_aligned_buf() { reset(); }
    void reset() noexcept {
        if (!ptr) { return; }
#ifdef _WIN32
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        cap = 0;
    }
    bool alloc(size_t bytes, size_t align = 65536) noexcept {
        reset();
        const size_t a = std::max<size_t>(align, size_t(4096));
        const size_t padded = (bytes + a - 1) & ~(a - 1);
#ifdef _WIN32
        ptr = _aligned_malloc(padded, a);
        if (!ptr) { return false; }
#else
        if (posix_memalign(&ptr, a, padded) != 0 || !ptr) {
            ptr = nullptr;
            return false;
        }
#endif
        cap = padded;
        return true;
    }
    uint8_t * u8() const noexcept { return static_cast<uint8_t *>(ptr); }
};

// Test 13: Parallel ssd::io::read_ring read_direct (>= 8 MiB), concurrent async begin/wait_read_direct,
// unaligned fallback, flush_for_direct_read batching, contains(), and zero_direct().
bool test_kv_backing_async_read_ring_and_zero_direct(const std::filesystem::path & directory, const char * tag) {
    bool ok = true;
    const size_t align = ssd::kv_backing::alignment();
#if defined(__linux__) || defined(__APPLE__)
    const size_t os_ps = size_t(sysconf(_SC_PAGESIZE));
#endif
#if defined(__linux__)
    const bool on_ram_fs = is_linux_ram_fs(directory);
#endif

    // 20 MiB backing + unaligned tail to exercise parallel multi-MiB ring batches & two concurrent 8 MiB reads.
    const size_t region = size_t(8) << 20;
    const size_t total_bytes = 2 * region + (size_t(4) << 20) + 4321;
    ssd::kv_backing backing(directory, total_bytes);
    const size_t ps = backing.page_alignment();

    // 13a: contains() boundary checks (including empty/end/before/wraparound).
    {
        auto * base = static_cast<uint8_t *>(backing.data());
        size_t off = 12345;
        ok = require(backing.contains(base, 1, &off) && off == 0, "13a: contains(base, 1)") && ok;
        ok = require(backing.contains(base + 4096, total_bytes - 4096, &off) && off == 4096, "13a: contains(mid..end)") && ok;
        ok = require(!backing.contains(base + total_bytes, 0, &off), "13a: contains(end, 0) is false") && ok;
        ok = require(!backing.contains(base + total_bytes - 10, 11, &off), "13a: contains OOB end is false") && ok;
        ok = require(!backing.contains(base + 16, SIZE_MAX, &off), "13a: contains wraparound is false") && ok;
        ok = require(!backing.contains(nullptr, 1, &off), "13a: contains(nullptr) is false") && ok;
        uint8_t stack_byte = 0;
        ok = require(!backing.contains(&stack_byte, 1, &off), "13a: contains(unrelated) is false") && ok;
    }

    // Seed two 8 MiB aligned regions via write_direct.
    test_aligned_buf src_a, src_b, dst_a, dst_b;
    ok = require(src_a.alloc(region, 65536) && src_b.alloc(region, 65536) &&
                 dst_a.alloc(region, 65536) && dst_b.alloc(region, 65536),
                 "13: allocated 64 KiB aligned 8 MiB buffers") && ok;
    if (!ok) {
        return false;
    }
    for (size_t i = 0; i < region; ++i) {
        src_a.u8()[i] = uint8_t((i * 131 + (i >> 12) * 19 + 7) & 0xFF);
        src_b.u8()[i] = uint8_t((i * 73 + (i >> 11) * 41 + 91) & 0xFF);
    }

    ok = require(backing.write_direct(0, src_a.ptr, region), "13b: write_direct region A (8 MiB)") && ok;
    ok = require(backing.write_direct(region, src_b.ptr, region), "13b: write_direct region B (8 MiB)") && ok;

    // 13b: Parallel sync read_direct (8 MiB >= 2 MiB threshold -> triggers ssd::io::read_ring).
    std::memset(dst_a.ptr, 0xCC, region);
    ok = require(backing.read_direct(0, dst_a.ptr, region), "13b: parallel sync read_direct (8 MiB)") && ok;
    ok = require(std::memcmp(dst_a.ptr, src_a.ptr, region) == 0, "13b: parallel read_direct byte parity") && ok;
    const std::string backend_name = backing.async_backend_name();
    std::printf("kv_backing_async[%s]: direct_io=%d backend=%s\n",
                tag, backing.is_direct_io() ? 1 : 0, backend_name.c_str());
#if defined(__APPLE__)
    ok = require(backend_name == "pool_ring", "13b: macOS initializes pool_ring") && ok;
    {
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), region, os_ps, res) && res == 0,
                     "13b: macOS parallel pool_ring read_direct keeps UBC residency at 0") && ok;
    }
#elif defined(__linux__)
    if (backing.is_direct_io()) {
        ok = require(backend_name == "io_uring" || backend_name == "pool_ring",
                     "13b: Linux initializes io_uring or pool_ring fallback") && ok;
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), region, os_ps, res) && res == 0,
                     "13b: Linux O_DIRECT read_ring keeps page-cache residency at 0") && ok;
    }
#elif defined(_WIN32)
    if (backing.is_direct_io()) {
        ok = require(backend_name == "ioring" || backend_name == "overlapped",
                     "13b: Windows initializes ioring or overlapped") && ok;
    }
#endif

    // 13c: Two overlapping async begin_read_direct calls drained out of order (t2 then t1).
    std::memset(dst_a.ptr, 0x33, region);
    std::memset(dst_b.ptr, 0x55, region);
    const uint64_t t1 = backing.begin_read_direct(0, dst_a.ptr, region);
    const uint64_t t2 = backing.begin_read_direct(region, dst_b.ptr, region);
    ok = require(t1 != 0 && t2 != 0 && t1 != t2, "13c: overlapping async tokens are distinct and non-zero") && ok;
    ok = require(backing.wait_read_direct(t2), "13c: wait_read_direct(t2) succeeded") && ok;
    ok = require(backing.wait_read_direct(t1), "13c: wait_read_direct(t1) succeeded") && ok;
    ok = require(!backing.wait_read_direct(t1), "13c: duplicate wait_read_direct returns false") && ok;
    ok = require(std::memcmp(dst_a.ptr, src_a.ptr, region) == 0 &&
                 std::memcmp(dst_b.ptr, src_b.ptr, region) == 0,
                 "13c: overlapping async reads match byte-for-byte") && ok;
    const uint64_t t0 = backing.begin_read_direct(0, dst_a.ptr, 0);
    ok = require(t0 != 0 && backing.wait_read_direct(t0), "13c: zero-length async read succeeds") && ok;
    ok = require(backing.begin_read_direct(total_bytes, dst_a.ptr, 1) == 0, "13c: OOB async read returns 0") && ok;
    ok = require(backing.begin_read_direct(0, nullptr, 4096) == 0, "13c: null dst async read returns 0") && ok;
#if defined(__APPLE__)
    {
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), 2 * region, os_ps, res) && res == 0,
                     "13c: macOS overlapping async pool_ring keeps UBC residency at 0") && ok;
    }
#elif defined(__linux__)
    if (backing.is_direct_io()) {
        size_t res = 999;
        ok = require(count_resident_pages(backing.data(), 2 * region, os_ps, res) && res == 0,
                     "13c: Linux overlapping async read_ring keeps page-cache residency at 0") && ok;
    }
#endif

    // 13d: Unaligned offset, unaligned length, and unaligned dst via async begin/wait_read_direct.
    {
        const size_t u_off = 197;
        const size_t u_len = 3 * ps + 513;
        std::vector<uint8_t> u_storage(u_len + 64, 0xEE);
        uint8_t * u_dst = u_storage.data() + 23;
        const uint64_t tu = backing.begin_read_direct(u_off, u_dst, u_len);
        ok = require(tu != 0 && backing.wait_read_direct(tu), "13d: unaligned async read succeeded") && ok;
        ok = require(std::memcmp(u_dst, src_a.u8() + u_off, u_len) == 0, "13d: unaligned async read byte parity") && ok;
    }

    // 13e: Dirty mmap writes + single flush_for_direct_read + chunked already_flushed=true reads (Windows batching).
    {
        auto * mapped = static_cast<uint8_t *>(backing.data());
        for (size_t k = 0; k < 32; ++k) {
            const size_t pos = k * (size_t(256) << 10) + 128;
            for (size_t j = 0; j < 256; ++j) {
                const uint8_t v = uint8_t((k * 37 + j * 13 + 5) & 0xFF);
                mapped[pos + j]  = v;
                src_a.u8()[pos + j] = v;
            }
        }
        const bool flushed = backing.flush_for_direct_read(0, region);
        ok = require(flushed, "13e: flush_for_direct_read succeeded") && ok;
        std::memset(dst_a.ptr, 0, region);
        const size_t half = region / 2;
        const uint64_t th = backing.begin_read_direct(0, dst_a.u8(), half, /*already_flushed=*/true);
        ok = require(th != 0 && backing.wait_read_direct(th), "13e: already_flushed async read 1st half") && ok;
        ok = require(backing.read_direct(half, dst_a.u8() + half, half, /*already_flushed=*/true),
                     "13e: already_flushed sync read 2nd half") && ok;
        ok = require(std::memcmp(dst_a.ptr, src_a.ptr, region) == 0,
                     "13e: single flush_for_direct_read made dirty mmap writes coherent across chunks") && ok;
    }

    // 13f: zero_direct() aligned multi-MiB + unaligned head/tail preserving dirty neighbor bytes + mincore() == 0.
    {
        const size_t z_base = 2 * region;
        const size_t z_span = size_t(4) << 20;
        auto * mapped = static_cast<uint8_t *>(backing.data()) + z_base;
        std::vector<uint8_t> expected(z_span);
        for (size_t i = 0; i < z_span; ++i) {
            const uint8_t v = uint8_t((i * 59 + 17) & 0xFF);
            mapped[i]   = v; // dirty mmap pages!
            expected[i] = v;
        }
        // Zero an unaligned interior spanning multiple OS pages (2 MiB + unaligned head/tail).
        const size_t z_off = 317;
        const size_t z_len = (size_t(2) << 20) + 3 * ps - 521;
        std::fill(expected.begin() + static_cast<std::ptrdiff_t>(z_off),
                  expected.begin() + static_cast<std::ptrdiff_t>(z_off + z_len), uint8_t(0));
        ok = require(backing.zero_direct(z_base + z_off, z_len), "13f: unaligned multi-MiB zero_direct succeeded") && ok;

#if defined(__APPLE__)
        {
            size_t res = 999;
            ok = require(count_resident_pages(mapped + align, size_t(2) << 20, os_ps, res) && res == 0,
                         "13f: macOS zero_direct left UBC residency at 0") && ok;
        }
#elif defined(__linux__)
        if (!on_ram_fs) {
            size_t res = 999;
            ok = require(count_resident_pages(mapped + align, size_t(2) << 20, os_ps, res) && res == 0,
                         "13f: Linux zero_direct left page-cache residency at 0") && ok;
        }
#endif
        test_aligned_buf z_got;
        ok = require(z_got.alloc(z_span, 65536), "13f: alloc z_got") && ok;
        ok = require(backing.read_direct(z_base, z_got.ptr, z_span) &&
                     std::memcmp(z_got.ptr, expected.data(), z_span) == 0,
                     "13f: read_direct confirms zero_direct cleared interior and preserved dirty neighbors") && ok;
        ok = require(std::memcmp(mapped, expected.data(), z_span) == 0,
                     "13f: mmap confirms zero_direct cleared interior and preserved dirty neighbors") && ok;

        // Multi-chunk write_direct(..., already_flushed=true) after single evict_pages(..., dirty=true).
        backing.evict_pages(z_base, z_span, /*dirty=*/true);
        const size_t chunk_sz = size_t(2) << 20;
        ok = require(backing.write_direct(z_base, src_a.u8(), chunk_sz, /*already_flushed=*/true) &&
                     backing.write_direct(z_base + chunk_sz, src_b.u8(), chunk_sz, /*already_flushed=*/true),
                     "13f: multi-chunk write_direct(already_flushed=true) succeeded") && ok;
        ok = require(backing.read_direct(z_base, z_got.ptr, z_span) &&
                     std::memcmp(z_got.u8(), src_a.u8(), chunk_sz) == 0 &&
                     std::memcmp(z_got.u8() + chunk_sz, src_b.u8(), chunk_sz) == 0,
                     "13f: multi-chunk write_direct(already_flushed=true) byte parity") && ok;
    }

    (void) align;
    return ok;
}

// Fake GPU backend exposing ggml_backend_kv_stream_v1 (configurable HOST_DIRECT flag) for testing
// ggml_sched_kv_worker_loop's ggml_backend_kv_direct_reader hook without needing hardware GPU drivers.
struct fake_gpu_kv_stream {
    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};
    ggml_backend             backend       = {};

    ggml_backend_kv_stream_i stream_api = {};
    std::atomic<uint64_t> copy_h2d_calls{0};
    std::atomic<uint64_t> patch_h2d_calls{0};
    std::atomic<uint64_t> wait_host_read_calls{0};
    std::atomic<uint64_t> pin_calls{0};
    std::atomic<uint64_t> unpin_calls{0};
    std::atomic<uint64_t> next_tok{1};

    static fake_gpu_kv_stream * s_active;
    static ggml_backend_buffer_type_t s_cpu_growable;
    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * buft_name(ggml_backend_buffer_type_t) { return "FakeKVStreamGPU"; }
    static const char * growable_buft_name(ggml_backend_buffer_type_t) { return "FakeKVStreamGPU_Growable"; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return &s_active->buft; }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static const char * dev_name(ggml_backend_dev_t) { return "FakeKVStreamGPU"; }
    static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
        return b == &s_active->buft || b == &s_active->growable_buft;
    }
    static ggml_backend_buffer_type_t get_growable(ggml_backend_dev_t) { return &s_active->growable_buft; }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) { return s_cpu_set_committed(buf, bytes); }
    static size_t get_committed(ggml_backend_buffer_t buf) { return s_cpu_get_committed(buf); }

    static void * kv_create(ggml_backend_t, ggml_backend_buffer_type_t) { return s_active; }
    static void   kv_destroy(void *) {}
    static uint64_t kv_record_release(void * ctx, ggml_backend_t) {
        return static_cast<fake_gpu_kv_stream *>(ctx)->next_tok.fetch_add(1, std::memory_order_relaxed);
    }
    static bool kv_wait_release(void *, uint64_t) { return true; }
    static bool kv_copy_h2d(void * ctx, struct ggml_tensor * dst, size_t dst_off, const void * src, size_t nbytes) {
        if (!dst || !dst->data || !src) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst->data) + dst_off, src, nbytes);
        static_cast<fake_gpu_kv_stream *>(ctx)->copy_h2d_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static uint64_t kv_record_ready(void * ctx) {
        return static_cast<fake_gpu_kv_stream *>(ctx)->next_tok.fetch_add(1, std::memory_order_relaxed);
    }
    static bool kv_wait_ready(void *, ggml_backend_t, uint64_t) { return true; }
    static bool kv_wait_host_read(void * ctx, uint64_t) {
        static_cast<fake_gpu_kv_stream *>(ctx)->wait_host_read_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static bool kv_pin_host_rw(ggml_backend_dev_t, void * buf, size_t size) {
        if (!buf || size == 0 || !s_active) { return false; }
        s_active->pin_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static void kv_unpin_host_rw(ggml_backend_dev_t, void * buf) {
        if (!buf || !s_active) { return; }
        s_active->unpin_calls.fetch_add(1, std::memory_order_relaxed);
    }
    static bool kv_patch_h2d(void * ctx, ggml_backend_t, struct ggml_tensor * dst, size_t dst_off,
                             const void * src, size_t nbytes) {
        if (!dst || !dst->data || !src) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst->data) + dst_off, src, nbytes);
        static_cast<fake_gpu_kv_stream *>(ctx)->patch_h2d_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static void kv_synchronize(void *) {}
    static const struct ggml_backend_kv_stream_i * get_kv_stream_v1() { return &s_active->stream_api; }

    static void * get_proc_address(ggml_backend_reg_t, const char * name) {
        if (std::strcmp(name, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable);
        }
        if (std::strcmp(name, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(name, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        if (std::strcmp(name, GGML_BACKEND_KV_STREAM_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_kv_stream_v1);
        }
        if (std::strcmp(name, GGML_BACKEND_KV_PIN_HOST_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&kv_pin_host_rw);
        }
        if (std::strcmp(name, GGML_BACKEND_KV_UNPIN_HOST_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&kv_unpin_host_rw);
        }
        return nullptr;
    }

    fake_gpu_kv_stream(ggml_backend_t cpu, bool host_direct) {
        ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        s_cpu_growable = llama_kv_growable_buft(cpu_dev);
        s_cpu_set_committed = reinterpret_cast<bool (*)(ggml_backend_buffer_t, size_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_set_committed"));
        s_cpu_get_committed = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_buffer_get_committed"));

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.get_name = buft_name;
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *s_cpu_growable;
        growable_buft.iface.get_name = growable_buft_name;
        growable_buft.iface.is_host = is_host_false;
        growable_buft.device = &device;

        reg = *cpu_reg;
        reg.iface.get_proc_address = get_proc_address;

        device = *cpu_dev;
        device.reg = &reg;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_buffer_type = get_buft;
        device.iface.supports_buft = supports_buft;

        backend = *cpu;
        backend.device = &device;

        stream_api.version        = GGML_BACKEND_KV_STREAM_VERSION;
        stream_api.size           = sizeof(stream_api);
        stream_api.flags          = host_direct ? GGML_BACKEND_KV_STREAM_FLAG_HOST_DIRECT : 0u;
        stream_api.create         = kv_create;
        stream_api.destroy        = kv_destroy;
        stream_api.record_release = kv_record_release;
        stream_api.wait_release   = kv_wait_release;
        stream_api.copy_h2d       = kv_copy_h2d;
        stream_api.record_ready   = kv_record_ready;
        stream_api.wait_ready     = kv_wait_ready;
        stream_api.wait_host_read = kv_wait_host_read;
        stream_api.patch_h2d      = kv_patch_h2d;
        stream_api.synchronize    = kv_synchronize;

        s_active = this;
    }
    ~fake_gpu_kv_stream() { s_active = nullptr; }
};

fake_gpu_kv_stream * fake_gpu_kv_stream::s_active = nullptr;
ggml_backend_buffer_type_t fake_gpu_kv_stream::s_cpu_growable = nullptr;
bool (*fake_gpu_kv_stream::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_gpu_kv_stream::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;

// Test 14: End-to-end ggml_backend_sched kv_direct_reader hook (staged ping-pong & HOST_DIRECT),
// verifying MADV_WILLNEED bypass, begin_prefetch/wait_prefetch, SET_ROWS patch coherency,
// clean drain on detach/free, and mincore() == 0 across SSD backing pages.
bool test_scheduler_kv_direct_reader(ggml_backend_t cpu, const std::filesystem::path & directory,
                                     const char * tag, bool host_direct) {
    bool ok = true;
    fake_gpu_kv_stream gpu(cpu, host_direct);

    // 4 layers, 256 floats (1024 B) per K/V row, 128 grown cells -> 128 KiB per tensor (multiple OS pages).
    constexpr uint32_t nl = 4;
    constexpr uint32_t nh = 8;
    constexpr uint32_t hd = 32;
    constexpr uint32_t rw = nh * hd; // 256 floats = 1024 B/row
    constexpr uint32_t g_step = 64;
    constexpr uint32_t max_c  = 128;

    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer = nl;
    model->hparams.n_embd_head_k_full = hd;
    model->hparams.n_embd_head_v_full = hd;
    for (uint32_t il = 0; il < nl; ++il) {
        model->hparams.n_head_kv_arr[il] = nh;
    }

    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
        max_c, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", g_step, &gpu.device);
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->resident_cells  = g_step;
    budget->device_limit[&gpu.device]  = 0; // force ALL 4 layers to SSD on growth!
    budget->device_shared[&gpu.device] = host_direct;
    budget->host_limit                 = 0;
    budget->synchronize = [](int32_t) {};

    ok = require(kv.set_kv_spill(budget), "14: spill budget accepted") && ok;
    ggml_context * vctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });

    auto cell_val = [](uint32_t il, uint32_t c, uint32_t i) -> float {
        return float(il * 100000 + c * 300 + i);
    };

    const llama_kv_cache::slot_info sinfo = {0, 0, {0}, {{}}};
    for (uint32_t il = 0; il < nl; ++il) {
        ggml_tensor * tk = kv.get_k(vctx, int32_t(il), g_step, sinfo);
        std::vector<float> buf(g_step * rw);
        for (uint32_t c = 0; c < g_step; ++c) {
            for (uint32_t i = 0; i < rw; ++i) {
                buf[c * rw + i] = cell_val(il, c, i);
            }
        }
        ggml_backend_tensor_set(tk, buf.data(), 0, buf.size() * sizeof(float));
    }

    ok = require(kv.grow_cells(max_c) && kv.has_ssd_backing() &&
                 kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == nl,
                 "14: all 4 layers spilled to SSD") && ok;

    // Fill cells [g_step..max_c) via mmap, then flush & evict all SSD pages.
    for (uint32_t il = 0; il < nl; ++il) {
        ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
        std::vector<float> buf((max_c - g_step) * rw);
        for (uint32_t c = g_step; c < max_c; ++c) {
            for (uint32_t i = 0; i < rw; ++i) {
                buf[(c - g_step) * rw + i] = cell_val(il, c, i);
            }
        }
        ggml_backend_tensor_set(tk, buf.data(), g_step * rw * sizeof(float), buf.size() * sizeof(float));
    }
    llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);

#if defined(__linux__) || defined(__APPLE__)
    const size_t os_ps = size_t(sysconf(_SC_PAGESIZE));
    auto sum_k_resident = [&]() -> size_t {
        size_t total = 0;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
            size_t r = 0;
            if (count_resident_pages(tk->data, ggml_nbytes(tk), os_ps, r)) {
                total += r;
            }
        }
        return total;
    };
#endif

    // Counting wrapper around llama_kv_cache::make_kv_direct_reader.
    struct counting_ctx {
        ggml_backend_kv_direct_reader inner;
        std::atomic<uint64_t> owns_true{0};
        std::atomic<uint64_t> read_calls{0};
        std::atomic<uint64_t> begin_calls{0};
        std::atomic<uint64_t> begin_already_flushed{0};
        std::atomic<uint64_t> wait_calls{0};
        std::atomic<uint64_t> flush_range_calls{0};
        std::atomic<uint64_t> flush_range_bytes{0};
        std::atomic<uint64_t> flush_all_calls{0};
        std::atomic<int64_t>  inflight{0};
    } cctx{};
    cctx.inner = llama_kv_cache::make_kv_direct_reader(budget.get());

    ggml_backend_kv_direct_reader hook{};
    hook.ctx = &cctx;
    hook.owns_range = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        const bool yes = c->inner.owns_range(c->inner.ctx, ptr, nbytes);
        if (yes) { c->owns_true.fetch_add(1, std::memory_order_relaxed); }
        return yes;
    };
    hook.is_direct_io = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        return c->inner.is_direct_io ? c->inner.is_direct_io(c->inner.ctx, ptr, nbytes) : true;
    };
    hook.read_range = [](void * ctx, const void * src, void * dst, size_t nbytes, bool already_flushed) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->read_calls.fetch_add(1, std::memory_order_relaxed);
        return c->inner.read_range(c->inner.ctx, src, dst, nbytes, already_flushed);
    };
    hook.begin_prefetch = [](void * ctx, const void * src, void * dst, size_t nbytes, bool already_flushed) -> uint64_t {
        auto * c = static_cast<counting_ctx *>(ctx);
        const uint64_t tok = c->inner.begin_prefetch(c->inner.ctx, src, dst, nbytes, already_flushed);
        if (tok != 0) {
            c->begin_calls.fetch_add(1, std::memory_order_relaxed);
            if (already_flushed) {
                c->begin_already_flushed.fetch_add(1, std::memory_order_relaxed);
            }
            c->inflight.fetch_add(1, std::memory_order_relaxed);
        }
        return tok;
    };
    hook.wait_prefetch = [](void * ctx, uint64_t tok) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->wait_calls.fetch_add(1, std::memory_order_relaxed);
        c->inflight.fetch_sub(1, std::memory_order_relaxed);
        return c->inner.wait_prefetch(c->inner.ctx, tok);
    };
    hook.flush_ranges = [](void * ctx, const void * const * ptrs, const size_t * sizes, size_t count, bool evict) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->flush_range_calls.fetch_add(1, std::memory_order_relaxed);
        uint64_t sum = 0;
        for (size_t i = 0; i < count; ++i) { sum += sizes[i]; }
        c->flush_range_bytes.fetch_add(sum, std::memory_order_relaxed);
        return c->inner.flush_ranges(c->inner.ctx, ptrs, sizes, count, evict);
    };
    hook.flush_all_dirty = [](void * ctx, bool force) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        c->flush_all_calls.fetch_add(1, std::memory_order_relaxed);
        return c->inner.flush_all_dirty(c->inner.ctx, force);
    };
    hook.is_page_cache_allowed = [](void * ctx, const void * ptr, size_t nbytes) -> bool {
        auto * c = static_cast<counting_ctx *>(ctx);
        return c->inner.is_page_cache_allowed && c->inner.is_page_cache_allowed(c->inner.ctx, ptr, nbytes);
    };

    // 14a: Pure read pass across 4 separate GPU splits (interleaved with CPU adds so each layer is its own group).
    {
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
        });
        ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(ids);

        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> gpu_ops, cpu_ops;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            gpu_ops.push_back(r);
            if (acc) {
                ggml_tensor * s = ggml_add(gctx, acc, r);
                cpu_ops.push_back(s);
                acc = s;
            } else {
                ggml_tensor * s = ggml_scale(gctx, r, 1.0f);
                cpu_ops.push_back(s);
                acc = s;
            }
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 128, false);
        ggml_build_forward_expand(gf, acc);
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14a: graph allocated") && ok;
        const int32_t cell = 99;
        ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14a: graph computed") && ok;

        std::vector<float> out(rw);
        ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) { want += cell_val(il, uint32_t(cell), i); }
            if (out[i] != want) {
                std::fprintf(stderr, "FAIL: 14a[%s,hd=%d] out[%u]=%g want=%g\n", tag, int(host_direct), i, out[i], want);
                ok = false;
            }
        }
        ok = require(cctx.owns_true.load() >= nl, "14a: direct reader owned SSD KV layers") && ok;
        ok = require(cctx.begin_calls.load() >= nl, "14a: async begin_prefetch used for all 4 layers") && ok;
        ok = require(cctx.wait_calls.load() == cctx.begin_calls.load() && cctx.inflight.load() == 0,
                     "14a: all async prefetches drained cleanly") && ok;
        ok = require(cctx.begin_already_flushed.load() >= nl,
                     "14a: pure read pass streamed with already_flushed=true (zero per-tensor fsync)") && ok;
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched),
                     "14a: pure read pass finished cleanly with no full-layer sweep") && ok;
        if (host_direct) {
            // Group 0 is read straight into input_cpy->data without copy_h2d!
            ok = require(gpu.copy_h2d_calls.load() < nl,
                         "14a: HOST_DIRECT skipped intermediate copy_h2d on direct-into-shared-memory reads") && ok;
            ok = require(gpu.pin_calls.load() == 0,
                         "14a: HOST_DIRECT did not pin host staging buffers") && ok;
        } else {
            ok = require(gpu.pin_calls.load() >= 1 && gpu.wait_host_read_calls.load() >= 1,
                         "14a: discrete GPU pinned direct_stage and waited host read before reuse") && ok;
        }
#if defined(__APPLE__)
        {
            const size_t res = sum_k_resident();
            ok = require(res == 0, "14a: macOS scheduler direct reader kept UBC residency at 0 (MADV_WILLNEED skipped)") && ok;
        }
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            const size_t res = sum_k_resident();
            ok = require(res == 0, "14a: Linux scheduler direct reader kept page-cache residency at 0 (MADV_WILLNEED skipped)") && ok;
        }
#endif
        std::printf("kv_sched_reader[%s,hd=%d]: owns=%llu begin=%llu wait=%llu read=%llu copy_h2d=%llu\n",
                    tag, int(host_direct),
                    (unsigned long long) cctx.owns_true.load(),
                    (unsigned long long) cctx.begin_calls.load(),
                    (unsigned long long) cctx.wait_calls.load(),
                    (unsigned long long) cctx.read_calls.load(),
                    (unsigned long long) gpu.copy_h2d_calls.load());

        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14a: all pinned direct_stage buffers unpinned cleanly on detach/free") && ok;
    }

    // 14b: SET_ROWS patch coherency (CPU updates row 105 on every SSD layer; GPU reads BOTH row 20 and row 105),
    // followed by post-decode evict_ssd_pages_for_budget(..., true) and a pure direct-read verification pass.
    {
        const int32_t old_cell = 20;
        const int32_t new_cell = 105;
        auto patch_val = [](uint32_t il, uint32_t i) -> float {
            return float(7000000 + il * 1000 + i);
        };

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 192 + ggml_graph_overhead_custom(192, false), nullptr, true,
        });
        ggml_tensor * write_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, 1);
        ggml_set_input(write_idx);
        ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 2);
        ggml_set_input(read_ids);

        std::vector<ggml_tensor *> write_vals;
        std::vector<ggml_tensor *> gpu_ops, cpu_ops;
        ggml_tensor * acc = nullptr;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * wval = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(wval);
            write_vals.push_back(wval);

            ggml_tensor * k_store = kv.get_k_storage(int32_t(il));
            ggml_tensor * k_dst   = ggml_view_2d(gctx, k_store, rw, max_c, k_store->nb[1], 0);
            ggml_tensor * sw      = ggml_set_rows(gctx, k_dst, wval, write_idx);
            cpu_ops.push_back(sw);

            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 192, false);
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_build_forward_expand(gf, cpu_ops[il]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2 + 1]);
        }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14b: SET_ROWS+GET_ROWS graph allocated") && ok;
        const int64_t widx = new_cell;
        const int32_t rids[2] = { old_cell, new_cell };
        ggml_backend_tensor_set(write_idx, &widx, 0, sizeof(widx));
        ggml_backend_tensor_set(read_ids, rids, 0, sizeof(rids));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> wbuf(rw);
            for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = patch_val(il, i); }
            ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14b: SET_ROWS graph computed") && ok;

        std::vector<float> out(2 * rw);
        ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want_old = 0.0f;
            float want_new = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                want_old += cell_val(il, uint32_t(old_cell), i);
                want_new += patch_val(il, i);
            }
            if (out[i] != want_old || out[rw + i] != want_new) {
                std::fprintf(stderr, "FAIL: 14b[%s,hd=%d] i=%u old=%g(%g) new=%g(%g)\n",
                             tag, int(host_direct), i, out[i], want_old, out[rw + i], want_new);
                ok = false;
            }
        }
        ok = require(cctx.inflight.load() == 0, "14b: zero inflight prefetches after SET_ROWS pass") && ok;
        ok = require(gpu.patch_h2d_calls.load() > 0, "14b: interleaved SET_ROWS triggered live patch_h2d over prefetched SSD KV") && ok;

        // Simulate post-1-token-decode eviction and confirm mincore() == 0 AND persisted rows via Direct I/O read.
        llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14b: macOS post-decode evict dropped UBC to 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14b: Linux post-decode evict dropped page cache to 0") && ok;
        }
#endif
        for (uint32_t il = 0; il < nl && ok; ++il) {
            ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
            test_aligned_buf verify_buf;
            ok = require(verify_buf.alloc(ggml_nbytes(tk), 65536), "14b: alloc verify_buf") && ok;
            ok = require(cctx.inner.read_range(cctx.inner.ctx, tk->data, verify_buf.ptr, ggml_nbytes(tk), /*already_flushed=*/false),
                         "14b: direct read after post-decode evict succeeded") && ok;
            const float * f = reinterpret_cast<const float *>(verify_buf.ptr);
            for (uint32_t i = 0; i < rw && ok; ++i) {
                if (f[size_t(new_cell) * rw + i] != patch_val(il, i) ||
                    f[size_t(old_cell) * rw + i] != cell_val(il, uint32_t(old_cell), i)) {
                    ok = require(false, "14b: direct read matches flushed SET_ROWS and old SSD rows");
                    break;
                }
            }
        }
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14b: macOS direct read left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14b: Linux direct read left page cache at 0") && ok;
        }
#endif
        // Intentionally free scheduler WITHOUT explicit nullptr detach to confirm sched_free drains safely.
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(cctx.inflight.load() == 0, "14b: zero inflight prefetches after sched_free") && ok;
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14b: all pinned direct_stage buffers unpinned cleanly on sched_free") && ok;
    }

    // 14c: Multi-token decode simulation verifying surgical dirty-page flush/evict, single batched
    // file sync per pass (<= 1 instead of nl), already_flushed=true across tokens, and mincore()==0.
    {
        const int32_t old_cell = 20;
        const int32_t r1_cell  = 106;
        const int32_t r2_cell  = 107;
        auto tok_val = [](uint32_t tok_id, uint32_t il, uint32_t i) -> float {
            return float(tok_id * 1000000 + il * 1000 + i);
        };

        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 192 + ggml_graph_overhead_custom(192, false), nullptr, true,
        });
        ggml_tensor * write_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, 1);
        ggml_set_input(write_idx);
        ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 3);
        ggml_set_input(read_ids);

        std::vector<ggml_tensor *> write_vals, gpu_ops, cpu_ops;
        ggml_tensor * acc = nullptr;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * wval = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(wval);
            write_vals.push_back(wval);

            ggml_tensor * k_store = kv.get_k_storage(int32_t(il));
            ggml_tensor * k_dst   = ggml_view_2d(gctx, k_store, rw, max_c, k_store->nb[1], 0);
            ggml_tensor * sw      = ggml_set_rows(gctx, k_dst, wval, write_idx);
            cpu_ops.push_back(sw);

            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 192, false);
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_build_forward_expand(gf, cpu_ops[il]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2 + 1]);
        }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14c: decode graph allocated") && ok;

        const size_t full_k_bytes = size_t(nl) * max_c * rw * sizeof(float);
        const size_t page_align   = kv.ssd_backing_alignment();

        // Token 1: append r1 on a freshly attached scheduler over an already-clean backing.
        // Confirm re-attaching a scheduler does NOT force a redundant full-backing flush.
        const auto st_before_tok1 = kv.ssd_backing_stats();
        const int64_t w1 = r1_cell;
        const int32_t r1_ids[3] = { old_cell, r1_cell, old_cell };
        ggml_backend_tensor_set(write_idx, &w1, 0, sizeof(w1));
        ggml_backend_tensor_set(read_ids, r1_ids, 0, sizeof(r1_ids));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> wbuf(rw);
            for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = tok_val(8, il, i); }
            ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14c: token 1 computed") && ok;
        const auto st_before_fin1 = kv.ssd_backing_stats();
        ok = require(st_before_fin1.flush_bytes == st_before_tok1.flush_bytes &&
                     st_before_fin1.file_syncs == st_before_tok1.file_syncs,
                     "14c: new scheduler on already-clean backing skipped redundant initial full flush") && ok;
        const uint64_t fr_bytes_before1 = cctx.flush_range_bytes.load();
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched), "14c: token 1 used surgical flush_ranges") && ok;
        const auto st_after_fin1 = kv.ssd_backing_stats();
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched),
                     "14c: repeated finish_ssd_pass with no new compute pass is idempotent") && ok;
        const auto st_after_fin1_dup = kv.ssd_backing_stats();
        ok = require(st_after_fin1_dup.flush_bytes == st_after_fin1.flush_bytes &&
                     st_after_fin1_dup.file_syncs == st_after_fin1.file_syncs,
                     "14c: repeated finish_ssd_pass issued zero extra flushes or syncs") && ok;
        const uint64_t fr_bytes_tok1 = cctx.flush_range_bytes.load() - fr_bytes_before1;
        ok = require(fr_bytes_tok1 == size_t(nl) * rw * sizeof(float) && fr_bytes_tok1 < full_k_bytes / 16,
                     "14c: token 1 surgical flush_ranges bytes << full backing size") && ok;
        ok = require(st_after_fin1.flush_bytes - st_before_fin1.flush_bytes <= size_t(nl) * page_align,
                     "14c: token 1 flushed at most 1 OS page per SSD tensor") && ok;
        ok = require(st_after_fin1.file_syncs - st_before_fin1.file_syncs <= 1,
                     "14c: token 1 issued at most 1 batched file sync (not per tensor)") && ok;
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14c: macOS token 1 surgical evict left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14c: Linux token 1 surgical evict left page cache at 0") && ok;
        }
#endif

        // Token 2: append r2 while GPU reads old_cell, r1 (persisted by token 1), and r2 (live patched).
        const auto st_before_tok2 = kv.ssd_backing_stats();
        const uint64_t af_before_tok2 = cctx.begin_already_flushed.load();
        const uint64_t fr_bytes_before2 = cctx.flush_range_bytes.load();
        const int64_t w2 = r2_cell;
        const int32_t r2_ids[3] = { old_cell, r1_cell, r2_cell };
        ggml_backend_tensor_set(write_idx, &w2, 0, sizeof(w2));
        ggml_backend_tensor_set(read_ids, r2_ids, 0, sizeof(r2_ids));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> wbuf(rw);
            for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = tok_val(9, il, i); }
            ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14c: token 2 computed") && ok;
        const auto st_after_cmp2 = kv.ssd_backing_stats();
        ok = require(st_after_cmp2.file_syncs == st_before_tok2.file_syncs,
                     "14c: token 2 begin_pass + prefetch performed ZERO file syncs") && ok;
        ok = require(cctx.begin_already_flushed.load() - af_before_tok2 >= nl,
                     "14c: token 2 prefetched all layers with already_flushed=true") && ok;

        std::vector<float> out2(3 * rw);
        ggml_backend_tensor_get(acc, out2.data(), 0, out2.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want_old = 0.0f, want_r1 = 0.0f, want_r2 = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                want_old += cell_val(il, uint32_t(old_cell), i);
                want_r1  += tok_val(8, il, i);
                want_r2  += tok_val(9, il, i);
            }
            if (out2[i] != want_old || out2[rw + i] != want_r1 || out2[2 * rw + i] != want_r2) {
                std::fprintf(stderr, "FAIL: 14c[%s,hd=%d] i=%u old=%g(%g) r1=%g(%g) r2=%g(%g)\n",
                             tag, int(host_direct), i,
                             out2[i], want_old, out2[rw + i], want_r1, out2[2 * rw + i], want_r2);
                ok = false;
            }
        }
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched), "14c: token 2 used surgical flush_ranges") && ok;
        const auto st_after_fin2 = kv.ssd_backing_stats();
        const uint64_t fr_bytes_tok2 = cctx.flush_range_bytes.load() - fr_bytes_before2;
        ok = require(fr_bytes_tok2 == size_t(nl) * rw * sizeof(float) &&
                     st_after_fin2.flush_bytes - st_before_tok2.flush_bytes <= size_t(nl) * page_align,
                     "14c: token 2 total flushed bytes <= 1 OS page per SSD tensor") && ok;
        ok = require(st_after_fin2.file_syncs - st_before_tok2.file_syncs <= 1,
                     "14c: entire token 2 decode pass issued at most 1 file sync total") && ok;
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14c: macOS token 2 surgical evict left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14c: Linux token 2 surgical evict left page cache at 0") && ok;
        }
#endif
        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14c: all pinned direct_stage buffers unpinned cleanly") && ok;
    }

    // 14d: Safety fallbacks: (i) non-SET_ROWS CPU write and (ii) CPU GET_ROWS read on SSD tensor
    // both cause finish_ssd_pass() to return false so caller runs full-layer eviction (mincore()==0).
    {
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        // (i) Non-SET_ROWS CPU write (ggml_cpy into layer 0 SSD row 5).
        {
            ggml_context * gctx = ggml_init({
                ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
            });
            ggml_tensor * src = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, rw);
            ggml_set_input(src);
            ggml_tensor * k_store = kv.get_k_storage(0);
            ggml_tensor * row5 = ggml_view_1d(gctx, k_store, rw, 5 * k_store->nb[1]);
            ggml_tensor * cp = ggml_cpy(gctx, src, row5);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
            ggml_build_forward_expand(gf, cp);
            ggml_backend_sched_set_tensor_backend(sched, cp, cpu);
            ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14d(i): alloc") && ok;
            std::vector<float> vals(rw, 12345.5f);
            ggml_backend_tensor_set(src, vals.data(), 0, vals.size() * sizeof(float));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14d(i): compute") && ok;
            ok = require(!ggml_backend_sched_kv_finish_ssd_pass(sched),
                         "14d(i): non-SET_ROWS CPU write triggered full-evict safety fallback") && ok;
            llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
#if defined(__APPLE__)
            ok = require(sum_k_resident() == 0, "14d(i): macOS fallback evict left UBC at 0") && ok;
#elif defined(__linux__)
            if (kv.ssd_backing_direct_io()) {
                ok = require(sum_k_resident() == 0, "14d(i): Linux fallback evict left page cache at 0") && ok;
            }
#endif
            ggml_tensor * tk0 = kv.get_k(vctx, 0, max_c, sinfo);
            test_aligned_buf vb;
            ok = require(vb.alloc(ggml_nbytes(tk0), 65536), "14d(i): alloc verify") && ok;
            ok = require(cctx.inner.read_range(cctx.inner.ctx, tk0->data, vb.ptr, ggml_nbytes(tk0), /*already_flushed=*/true),
                         "14d(i): direct read with already_flushed=true sees fallback-flushed ggml_cpy") && ok;
            const float * f = reinterpret_cast<const float *>(vb.ptr);
            ok = require(f[5 * rw] == 12345.5f && f[5 * rw + rw - 1] == 12345.5f,
                         "14d(i): ggml_cpy row persisted cleanly") && ok;
            ggml_free(gctx);
        }

        // (ii) CPU GET_ROWS read directly from layer 1 SSD tensor.
        {
            ggml_backend_sched_reset(sched);
            ggml_context * gctx = ggml_init({
                ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false), nullptr, true,
            });
            ggml_tensor * ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
            ggml_set_input(ids);
            ggml_tensor * k4 = kv.get_k(gctx, 1, max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, ids);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);
            ggml_build_forward_expand(gf, r);
            ggml_backend_sched_set_tensor_backend(sched, r, cpu);
            ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14d(ii): alloc") && ok;
            const int32_t cell = 12;
            ggml_backend_tensor_set(ids, &cell, 0, sizeof(cell));
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "14d(ii): compute") && ok;
            ok = require(!ggml_backend_sched_kv_finish_ssd_pass(sched),
                         "14d(ii): CPU GET_ROWS read triggered full-evict safety fallback") && ok;
            llama_kv_cache::evict_ssd_pages_for_budget(budget.get(), /*flush_dirty=*/true);
#if defined(__APPLE__)
            ok = require(sum_k_resident() == 0, "14d(ii): macOS fallback evict left UBC at 0") && ok;
#elif defined(__linux__)
            if (kv.ssd_backing_direct_io()) {
                ok = require(sum_k_resident() == 0, "14d(ii): Linux fallback evict left page cache at 0") && ok;
            }
#endif
            ggml_free(gctx);
        }

        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
    }

    // 14e: Standalone kv_backing::read_direct(..., already_flushed=false) stays 100% coherent
    // after raw mmap writes even when clean_for_direct_read is true.
    {
        const size_t sz = size_t(256) << 10;
        ssd::kv_backing raw(directory, sz);
        ok = require(raw.is_clean_for_direct_read(), "14e: fresh preallocated backing starts clean") && ok;
        auto * mapped = static_cast<uint8_t *>(raw.data());
        constexpr uint32_t sentinel = 0xCAFEBABEu;
        const size_t off = 65536 + 128;
        std::memcpy(mapped + off, &sentinel, sizeof(sentinel));
        test_aligned_buf dst;
        ok = require(dst.alloc(65536, 65536), "14e: alloc dst") && ok;
        ok = require(raw.read_direct(65536, dst.ptr, 65536), "14e: standalone read_direct succeeded") && ok;
        uint32_t got = 0;
        std::memcpy(&got, static_cast<const uint8_t *>(dst.ptr) + 128, sizeof(got));
        ok = require(got == sentinel, "14e: standalone read_direct saw raw mmap write while clean flag was true") && ok;
    }

    // 14f: Bounded deferred dirty-tail coalescing across multi-token 1-token decode passes:
    // deferred passes skip per-token file syncs, preserve exact byte parity via patch_h2d overlay
    // (including across non-Windows tail-trimmed direct reads), flush automatically when exceeding
    // max_defer_bytes or on explicit finish_ssd_pass(sched), and return mincore() to 0.
    {
        kv.evict_ssd_pages(/*flush_dirty=*/true);
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(sched, &hook);

        auto tok_val = [](uint32_t tok_id, uint32_t il, uint32_t i) -> float {
            return float(tok_id * 1000000 + il * 1000 + i);
        };
        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 192 + ggml_graph_overhead_custom(192, false), nullptr, true,
        });
        ggml_tensor * write_idx = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, 1);
        ggml_set_input(write_idx);
        ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 4);
        ggml_set_input(read_ids);
        std::vector<ggml_tensor *> write_vals, gpu_ops, cpu_ops;
        ggml_tensor * acc = nullptr;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * wval = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(wval);
            write_vals.push_back(wval);

            ggml_tensor * k_store = kv.get_k_storage(int32_t(il));
            ggml_tensor * k_dst   = ggml_view_2d(gctx, k_store, rw, max_c, k_store->nb[1], 0);
            ggml_tensor * sw      = ggml_set_rows(gctx, k_dst, wval, write_idx);
            cpu_ops.push_back(sw);

            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 192, false);
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_build_forward_expand(gf, cpu_ops[il]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2]);
            ggml_build_forward_expand(gf, gpu_ops[size_t(il) * 2 + 1]);
        }
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(sched, t, &gpu.backend); }
        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "14f: alloc graph") && ok;

        const size_t page_align = kv.ssd_backing_alignment();
        const int32_t old_cell = 20;
        const int32_t d1_cell  = int32_t(max_c - 3);
        const int32_t d2_cell  = int32_t(max_c - 2);
        const int32_t d3_cell  = int32_t(max_c - 1);
        const size_t generous_defer = size_t(2) << 20;

        auto run_tok = [&](uint32_t tok_tag, int64_t wcell, const int32_t rids[4], size_t defer_cap, const char * lbl) {
            ggml_backend_tensor_set(write_idx, &wcell, 0, sizeof(wcell));
            ggml_backend_tensor_set(read_ids, rids, 0, 4 * sizeof(int32_t));
            for (uint32_t il = 0; il < nl; ++il) {
                std::vector<float> wbuf(rw);
                for (uint32_t i = 0; i < rw; ++i) { wbuf[i] = tok_val(tok_tag, il, i); }
                ggml_backend_tensor_set(write_vals[il], wbuf.data(), 0, wbuf.size() * sizeof(float));
            }
            ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, lbl) && ok;
            ok = require(ggml_backend_sched_kv_finish_ssd_pass_deferred(sched, defer_cap), lbl) && ok;
        };

        const auto st0 = kv.ssd_backing_stats();
        const int32_t ids1[4] = { old_cell, d1_cell, old_cell, d1_cell };
        run_tok(21, d1_cell, ids1, generous_defer, "14f: deferred tok 1");
        const int32_t ids2[4] = { old_cell, d1_cell, d2_cell, d1_cell };
        run_tok(22, d2_cell, ids2, generous_defer, "14f: deferred tok 2");
        const int32_t ids3[4] = { old_cell, d1_cell, d2_cell, d3_cell };
        run_tok(23, d3_cell, ids3, generous_defer, "14f: deferred tok 3");

        const auto st_def = kv.ssd_backing_stats();
        ok = require(st_def.file_syncs == st0.file_syncs && st_def.flush_batches == st0.flush_batches,
                     "14f: 3 consecutive deferred tail tokens issued ZERO file syncs") && ok;

        std::vector<float> out3(4 * rw);
        ggml_backend_tensor_get(acc, out3.data(), 0, out3.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float w_old = 0.0f, w_d1 = 0.0f, w_d2 = 0.0f, w_d3 = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                w_old += cell_val(il, uint32_t(old_cell), i);
                w_d1  += tok_val(21, il, i);
                w_d2  += tok_val(22, il, i);
                w_d3  += tok_val(23, il, i);
            }
            if (out3[i] != w_old || out3[rw + i] != w_d1 || out3[2 * rw + i] != w_d2 || out3[3 * rw + i] != w_d3) {
                std::fprintf(stderr, "FAIL: 14f[%s,hd=%d] i=%u old=%g(%g) d1=%g(%g) d2=%g(%g) d3=%g(%g)\n",
                             tag, int(host_direct), i,
                             out3[i], w_old, out3[rw + i], w_d1, out3[2 * rw + i], w_d2, out3[3 * rw + i], w_d3);
                ok = false;
            }
        }

        // Explicit immediate finish_ssd_pass(sched) with no new compute pass MUST drain deferred spans.
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(sched), "14f: immediate finish drained deferred spans") && ok;
        const auto st_flushed = kv.ssd_backing_stats();
        ok = require(st_flushed.file_syncs == st0.file_syncs + 1 && st_flushed.flush_batches == st0.flush_batches + 1,
                     "14f: single batched flush committed all 3 deferred tokens") && ok;
        ok = require(st_flushed.flush_bytes - st0.flush_bytes <= size_t(nl) * 4 * page_align,
                     "14f: coalesced flush remained bounded to dirty tail pages") && ok;
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14f: macOS drained deferred spans left UBC at 0") && ok;
#elif defined(__linux__)
        if (kv.ssd_backing_direct_io()) {
            ok = require(sum_k_resident() == 0, "14f: Linux drained deferred spans left page cache at 0") && ok;
        }
#endif
        // Verify direct read with already_flushed=true sees all 3 persisted rows on disk.
        for (uint32_t il = 0; il < nl && ok; ++il) {
            ggml_tensor * tk = kv.get_k(vctx, int32_t(il), max_c, sinfo);
            test_aligned_buf vb;
            ok = require(vb.alloc(ggml_nbytes(tk), 65536), "14f: alloc verify") && ok;
            ok = require(cctx.inner.read_range(cctx.inner.ctx, tk->data, vb.ptr, ggml_nbytes(tk), /*already_flushed=*/true),
                         "14f: direct read after deferred drain succeeded") && ok;
            const float * f = reinterpret_cast<const float *>(vb.ptr);
            ok = require(f[size_t(d1_cell) * rw] == tok_val(21, il, 0) &&
                         f[size_t(d2_cell) * rw] == tok_val(22, il, 0) &&
                         f[size_t(d3_cell) * rw] == tok_val(23, il, 0),
                         "14f: all 3 deferred rows persisted verbatim") && ok;
        }

        // Verify tiny max_defer_bytes (1 byte) triggers automatic flush at end of pass.
        const auto st_cap0 = kv.ssd_backing_stats();
        run_tok(24, d3_cell, ids3, /*defer_cap=*/1, "14f: cap-exceeded auto-flush");
        const auto st_cap1 = kv.ssd_backing_stats();
        ok = require(st_cap1.file_syncs == st_cap0.file_syncs + 1,
                     "14f: exceeding max_defer_bytes flushed automatically") && ok;

        // Verify non-tail deferred write (cell 0) stays coherent on subsequent pass (flushed on POSIX,
        // overlaid directly on Windows).
        const int32_t ids_nt1[4] = { 0, d1_cell, d2_cell, d3_cell };
        run_tok(25, 0, ids_nt1, generous_defer, "14f: non-tail deferred tok");
        run_tok(26, d3_cell, ids_nt1, /*defer_cap=*/0, "14f: follow-up after non-tail");
        ggml_backend_tensor_get(acc, out3.data(), 0, out3.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float w_c0 = 0.0f, w_d3 = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) {
                w_c0 += tok_val(25, il, i);
                w_d3 += tok_val(26, il, i);
            }
            if (out3[i] != w_c0 || out3[3 * rw + i] != w_d3) {
                ok = false;
            }
        }
        ok = require(ok, "14f: non-tail deferred write remained byte-exact") && ok;

        ggml_backend_sched_set_kv_direct_reader(sched, nullptr);
        ggml_backend_sched_free(sched);
        ggml_free(gctx);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14f: all triple-buffered pinned direct_stage buffers unpinned cleanly") && ok;
    }

    // 14g: Cross-scheduler direct_stage reuse via ggml_backend_kv_stage_cache: dropping and
    // rebuilding sched retains allocated/pinned staging slots with zero redundant pin/unpin churn,
    // preserves exact output parity on the replacement scheduler, and unpins all slots on cache free.
    if (!host_direct) {
        ggml_backend_kv_stage_cache_t stage_cache = ggml_backend_kv_stage_cache_new();
        ok = require(stage_cache != nullptr, "14g: stage cache allocated") && ok;
        const int pins_before   = gpu.pin_calls.load();
        const int unpins_before = gpu.unpin_calls.load();

        auto run_with_fresh_sched = [&](std::vector<float> & out, const char * lbl) -> bool {
            ggml_backend_t backends[2] = { &gpu.backend, cpu };
            ggml_backend_sched_t s = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);
            ggml_backend_sched_set_kv_stage_cache(s, stage_cache);
            ggml_backend_sched_set_kv_direct_reader(s, &hook);

            ggml_context * gctx = ggml_init({
                ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
            });
            ggml_tensor * read_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 2);
            ggml_set_input(read_ids);
            ggml_tensor * acc = nullptr;
            std::vector<ggml_tensor *> gpu_ops;
            for (uint32_t il = 0; il < nl; ++il) {
                ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
                ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
                ggml_tensor * r  = ggml_get_rows(gctx, k2, read_ids);
                gpu_ops.push_back(r);
                acc = acc ? ggml_add(gctx, acc, r) : r;
                gpu_ops.push_back(acc);
            }
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 128, false);
            ggml_build_forward_expand(gf, acc);
            for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(s, t, &gpu.backend); }
            bool step_ok = require(ggml_backend_sched_alloc_graph(s, gf), lbl);
            const int32_t ids[2] = { 0, int32_t(max_c - 1) };
            ggml_backend_tensor_set(read_ids, ids, 0, sizeof(ids));
            step_ok = require(ggml_backend_sched_graph_compute(s, gf) == GGML_STATUS_SUCCESS, lbl) && step_ok;
            step_ok = require(ggml_backend_sched_kv_finish_ssd_pass(s), lbl) && step_ok;
            out.resize(2 * rw);
            ggml_backend_tensor_get(acc, out.data(), 0, out.size() * sizeof(float));
            // Simulate drop_scheduler(keep_kv_stage=true): stash staging slots instead of freeing.
            ggml_backend_sched_set_kv_direct_reader(s, nullptr);
            ggml_backend_sched_free(s);
            ggml_free(gctx);
            return step_ok;
        };

        std::vector<float> out1, out2;
        ok = run_with_fresh_sched(out1, "14g: sched1 pass") && ok;
        const int pins_after_s1   = gpu.pin_calls.load();
        const int unpins_after_s1 = gpu.unpin_calls.load();
#if !defined(_WIN32)
        ok = require(pins_after_s1 > pins_before && unpins_after_s1 == unpins_before,
                     "14g: sched1 pinned direct_stage and stashed without unpinning") && ok;
#else
        (void) pins_before;
        (void) unpins_before;
        (void) pins_after_s1;
        (void) unpins_after_s1;
#endif
        ok = run_with_fresh_sched(out2, "14g: sched2 reused pass") && ok;
        ok = require(out1 == out2, "14g: reused direct_stage produced byte-identical output") && ok;
#if !defined(_WIN32)
        ok = require(gpu.pin_calls.load() == pins_after_s1 && gpu.unpin_calls.load() == unpins_after_s1,
                     "14g: sched2 reused cached pinned direct_stage with zero new pin/unpin calls") && ok;
#endif
        ggml_backend_kv_stage_cache_free(stage_cache);
        ok = require(gpu.pin_calls.load() == gpu.unpin_calls.load(),
                     "14g: stage cache free unpinned all retained direct_stage buffers") && ok;
    }

    // 14h: Adaptive Tier-3 OS page-cache mode round-trip (DIRECT -> CACHED -> SET_ROWS + copy_h2d -> DIRECT flush/evict).
    {
        const bool hw_dio = kv.ssd_backing_direct_io();
        ggml_backend_t backends[2] = { &gpu.backend, cpu };
        ggml_backend_sched_t s = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(s, &hook);

        ggml_context * gctx = ggml_init({
            ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
        });
        ggml_tensor * k0_probe = kv.get_k(gctx, 0, max_c, sinfo);
        if (hw_dio) {
            ok = require(ggml_backend_sched_kv_has_direct_stream(s, k0_probe),
                         "14h: DIRECT mode advertises direct stream") && ok;
        }
        ok = require(llama_kv_cache::ssd_active_bytes_for_budget(budget.get()) > 0,
                     "14h: ssd_active_bytes_for_budget reports non-zero active SSD bytes") && ok;

        // Transition DIRECT -> CACHED.
        ok = require(llama_kv_cache::set_ssd_page_cache_allowed_for_budget(budget.get(), true, false),
                     "14h: transitioned DIRECT -> CACHED") && ok;
        ok = require(kv.ssd_backing_page_cache_allowed() && !kv.ssd_backing_direct_io() &&
                     !ggml_backend_sched_kv_has_direct_stream(s, k0_probe),
                     "14h: CACHED mode disables direct stream routing (unlocks CPU-native decode)") && ok;

        const uint64_t begin_before = cctx.begin_calls.load();
        const uint64_t read_before  = cctx.read_calls.load();
        const int      h2d_before   = gpu.copy_h2d_calls.load();
        const auto     st_before    = kv.ssd_backing_stats();

        // Update cell 5 across all layers via CPU SET_ROWS and read it on GPU via cached copy_h2d.
        const int32_t target_cell = 5;
        ggml_tensor * write_id = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(write_id);
        ggml_tensor * read_id  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        ggml_set_input(read_id);
        ggml_tensor * acc = nullptr;
        std::vector<ggml_tensor *> w_srcs, gpu_ops, cpu_ops;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx, k4, rw, max_c);
            ggml_tensor * ws = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, rw, 1);
            ggml_set_input(ws);
            w_srcs.push_back(ws);
            ggml_tensor * wr = ggml_set_rows(gctx, k2, ws, write_id);
            cpu_ops.push_back(wr);
            ggml_tensor * r  = ggml_get_rows(gctx, wr, read_id);
            gpu_ops.push_back(r);
            acc = acc ? ggml_add(gctx, acc, r) : r;
            gpu_ops.push_back(acc);
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 128, false);
        ggml_build_forward_expand(gf, acc);
        for (ggml_tensor * t : cpu_ops) { ggml_backend_sched_set_tensor_backend(s, t, cpu); }
        for (ggml_tensor * t : gpu_ops) { ggml_backend_sched_set_tensor_backend(s, t, &gpu.backend); }
        ok = require(ggml_backend_sched_alloc_graph(s, gf), "14h: alloc cached write+read graph") && ok;
        ggml_backend_tensor_set(write_id, &target_cell, 0, sizeof(target_cell));
        ggml_backend_tensor_set(read_id,  &target_cell, 0, sizeof(target_cell));
        for (uint32_t il = 0; il < nl; ++il) {
            std::vector<float> row_vals(rw);
            for (uint32_t i = 0; i < rw; ++i) { row_vals[i] = float((il + 1) * 1000 + i) * 0.25f; }
            ggml_backend_tensor_set(w_srcs[il], row_vals.data(), 0, row_vals.size() * sizeof(float));
        }
        ok = require(ggml_backend_sched_graph_compute(s, gf) == GGML_STATUS_SUCCESS, "14h: cached pass computed") && ok;
        ok = require(ggml_backend_sched_kv_finish_ssd_pass(s), "14h: finish_ssd_pass succeeded in CACHED mode") && ok;
        const auto st_cached = kv.ssd_backing_stats();
        ok = require(cctx.begin_calls.load() == begin_before && cctx.read_calls.load() == read_before,
                     "14h: CACHED mode issued zero direct SSD reads") && ok;
        ok = require(gpu.copy_h2d_calls.load() > h2d_before,
                     "14h: CACHED mode streamed directly via copy_h2d from mmap") && ok;
        ok = require(st_cached.flush_batches == st_before.flush_batches &&
                     st_cached.file_syncs == st_before.file_syncs,
                     "14h: CACHED mode issued zero per-pass flushes/syncs") && ok;

        std::vector<float> out_cached(rw);
        ggml_backend_tensor_get(acc, out_cached.data(), 0, out_cached.size() * sizeof(float));
        for (uint32_t i = 0; i < rw && ok; ++i) {
            float want = 0.0f;
            for (uint32_t il = 0; il < nl; ++il) { want += float((il + 1) * 1000 + i) * 0.25f; }
            if (out_cached[i] != want) {
                ok = require(false, "14h: CACHED pass output matched SET_ROWS write");
                break;
            }
        }

        // Thread-safe clean-page drop must preserve unflushed dirty mmap writes.
        llama_kv_cache::evict_ssd_clean_pages_threadsafe_for_budget(budget.get());

        // Transition CACHED -> DIRECT: flushes dirty writes and evicts OS page cache coherently.
        ok = require(llama_kv_cache::set_ssd_page_cache_allowed_for_budget(budget.get(), false, true),
                     "14h: transitioned CACHED -> DIRECT") && ok;
        ok = require(!kv.ssd_backing_page_cache_allowed() && kv.ssd_backing_direct_io() == hw_dio,
                     "14h: DIRECT mode restored hardware direct_io state") && ok;
        if (hw_dio) {
            ok = require(ggml_backend_sched_kv_has_direct_stream(s, k0_probe),
                         "14h: DIRECT mode re-enabled direct stream routing") && ok;
        }
#if defined(__APPLE__)
        ok = require(sum_k_resident() == 0, "14h: CACHED -> DIRECT cleared macOS UBC residency to 0") && ok;
#elif defined(__linux__)
        if (hw_dio) {
            ok = require(sum_k_resident() == 0, "14h: CACHED -> DIRECT cleared Linux page-cache residency to 0") && ok;
        }
#endif
        ggml_backend_sched_set_kv_direct_reader(s, nullptr);
        ggml_backend_sched_free(s);
        ggml_free(gctx);

        // Fresh DIRECT read pass must observe exact bytes written while in CACHED mode!
        ggml_backend_sched_t s2 = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);
        ggml_backend_sched_set_kv_direct_reader(s2, &hook);
        ggml_context * gctx2 = ggml_init({
            ggml_tensor_overhead() * 128 + ggml_graph_overhead_custom(128, false), nullptr, true,
        });
        ggml_tensor * rid2 = ggml_new_tensor_1d(gctx2, GGML_TYPE_I32, 1);
        ggml_set_input(rid2);
        ggml_tensor * acc2 = nullptr;
        std::vector<ggml_tensor *> gpu2;
        for (uint32_t il = 0; il < nl; ++il) {
            ggml_tensor * k4 = kv.get_k(gctx2, int32_t(il), max_c, sinfo);
            ggml_tensor * k2 = ggml_reshape_2d(gctx2, k4, rw, max_c);
            ggml_tensor * r  = ggml_get_rows(gctx2, k2, rid2);
            gpu2.push_back(r);
            acc2 = acc2 ? ggml_add(gctx2, acc2, r) : r;
            gpu2.push_back(acc2);
        }
        ggml_cgraph * gf2 = ggml_new_graph_custom(gctx2, 128, false);
        ggml_build_forward_expand(gf2, acc2);
        for (ggml_tensor * t : gpu2) { ggml_backend_sched_set_tensor_backend(s2, t, &gpu.backend); }
        const uint64_t begin_dir = cctx.begin_calls.load();
        ok = require(ggml_backend_sched_alloc_graph(s2, gf2), "14h: alloc post-switch DIRECT read") && ok;
        ggml_backend_tensor_set(rid2, &target_cell, 0, sizeof(target_cell));
        ok = require(ggml_backend_sched_graph_compute(s2, gf2) == GGML_STATUS_SUCCESS, "14h: DIRECT read computed") && ok;
        ok = require(cctx.begin_calls.load() >= begin_dir + nl,
                     "14h: post-switch DIRECT pass resumed async begin_prefetch") && ok;
        std::vector<float> out_direct(rw);
        ggml_backend_tensor_get(acc2, out_direct.data(), 0, out_direct.size() * sizeof(float));
        ok = require(out_direct == out_cached,
                     "14h: post-switch DIRECT read matched CACHED SET_ROWS bytes bit-for-bit") && ok;
        ggml_backend_sched_set_kv_direct_reader(s2, nullptr);
        ggml_backend_sched_free(s2);
        ggml_free(gctx2);
    }

    ggml_free(vctx);
    return ok;
}

bool test_adaptive_kv_page_cache_policy() {
    bool ok = true;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    llama_ssd_kv_page_cache_input base{};
    base.is_discrete_host = true;
    base.room_fits        = true;
    base.ssd_active_bytes = 256 * MiB;
    base.surplus_bytes    = 4 * GiB;
    base.available_bytes  = 4 * GiB + 512 * MiB;
    base.floor_bytes      = 512 * MiB;
    base.reclaimable_file = UINT64_MAX; // Windows worst-case standby accounting

    // Spare host RAM with no streaming contention enters CACHED.
    auto d = llama_ssd_kv_eval_page_cache_policy(base);
    ok = require(d.allow && std::string(d.reason) == "surplus", "policy: spare RAM allows CACHED") && ok;

    // Empty SSD bytes stays DIRECT.
    auto in = base; in.ssd_active_bytes = 0;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "empty", "policy: empty stays DIRECT") && ok;

    // Active MoE/dense SSD weight streaming always forces DIRECT even with huge surplus.
    in = base; in.surplus_bytes = 32 * GiB; in.available_bytes = 32 * GiB; in.weights_streaming = true;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "weight_streaming", "policy: weight streaming forces DIRECT") && ok;
    in.currently_cached = true;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "weight_streaming", "policy: weight streaming evicts CACHED") && ok;

    // Shortage (!room_fits) forces DIRECT.
    in = base; in.currently_cached = true; in.room_fits = false;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "pressure", "policy: !room_fits forces DIRECT") && ok;

    // Tight host.headroom_mib (surplus 200 MiB despite 12 GiB raw available) respects floor -> DIRECT.
    in = base; in.available_bytes = 12 * GiB; in.floor_bytes = 12 * GiB - 200 * MiB; in.surplus_bytes = 200 * MiB;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "headroom", "policy: tight host.headroom_mib stays DIRECT") && ok;

    // Cooldown suppresses re-entry while DIRECT.
    in = base; in.in_cooldown = true;
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "cooldown", "policy: cooldown suppresses re-entry") && ok;

    // Hysteresis: entering at exact threshold and then dropping surplus by 1x ssd_active_bytes
    // (dirty / working-set fault-in on Windows) must STAY cached without ping-ponging.
    in = base;
    in.ssd_active_bytes = 600 * MiB;
    in.surplus_bytes    = (1200 + 128 + 512) * MiB; // exact enter threshold for 600 MiB
    in.available_bytes  = 2 * GiB;
    ok = require(llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: enters at exact 600 MiB threshold") && ok;
    in.currently_cached = true;
    in.surplus_bytes   -= 600 * MiB; // after faulting 600 MiB dirty/WS pages
    in.available_bytes -= 600 * MiB;
    ok = require(llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: hysteresis holds after 1x WS drop") && ok;
    in.surplus_bytes    = (600 + 511) * MiB; // dips below counted + exit_margin
    d = llama_ssd_kv_eval_page_cache_policy(in);
    ok = require(!d.allow && std::string(d.reason) == "pressure", "policy: exits cleanly below exit margin") && ok;

    // Unified/UMA host clamps exit_margin to floor_bytes (preserves macOS/iGPU headroom).
    in = base; in.is_discrete_host = false; in.floor_bytes = 2 * GiB;
    in.surplus_bytes = 2 * GiB + 256 * MiB;
    ok = require(!llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: UMA respects floor-clamped margin") && ok;
    in.surplus_bytes = 4 * GiB;
    ok = require(llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: UMA allows CACHED with ample surplus") && ok;

    // Coexisting PLE page-cache consumer is deducted via min(other, reclaimable_file).
    in = base; in.other_page_cache = 3 * GiB; in.reclaimable_file = 3 * GiB;
    in.surplus_bytes = 3 * GiB + 512 * MiB;
    ok = require(!llama_ssd_kv_eval_page_cache_policy(in).allow, "policy: deducts coexisting page-cache held") && ok;

    return ok;
}

bool test_dynamic_kv_host_limit_policy_and_fast_promote(
        ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint64_t MiB = 1024ull << 10;
    constexpr uint64_t GiB = 1024ull << 20;

    // Part 1: Pure policy evaluator invariants.
    llama_ssd_kv_host_limit_input base{};
    base.current_limit     = size_t(100 * MiB);
    base.initial_limit     = size_t(100 * MiB);
    base.host_used         = 0;
    base.room_fits         = true;
    base.is_discrete_host  = true;
    base.weights_streaming = false;
    base.in_cooldown       = false;
    base.surplus_bytes     = 8 * GiB;
    base.available_bytes   = 10 * GiB;
    base.floor_bytes       = 1536 * MiB;
    base.page_cache_held   = 0;
    base.reclaimable_file  = UINT64_MAX;

    // Unlimited sentinel stays unchanged.
    auto in = base; in.current_limit = SIZE_MAX;
    ok = require(llama_ssd_kv_eval_host_limit(in) == SIZE_MAX, "host_limit: SIZE_MAX untouched") && ok;

    // Abundant surplus expands to host_used + min(avail - 2 GiB, net_surplus - 1 GiB) = 7 GiB.
    in = base;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(7 * GiB),
                 "host_limit: abundant surplus expands leaving 1 GiB reserve") && ok;

    // Blocked during active SSD weight streaming, cooldown, or low raw available (< 2 GiB).
    in = base; in.weights_streaming = true;
    ok = require(llama_ssd_kv_eval_host_limit(in) == base.current_limit,
                 "host_limit: no expansion while weights stream") && ok;
    in = base; in.in_cooldown = true;
    ok = require(llama_ssd_kv_eval_host_limit(in) == base.current_limit,
                 "host_limit: no expansion during cooldown") && ok;
    in = base; in.available_bytes = 1800 * MiB;
    ok = require(llama_ssd_kv_eval_host_limit(in) == base.current_limit,
                 "host_limit: no expansion below 2 GiB available") && ok;

    // Deducts self-accounted page cache held clamped to reclaimable_file.
    in = base; in.page_cache_held = 3 * GiB; in.reclaimable_file = 2 * GiB;
    // net_surplus = 6 GiB -> 6 - 1 = 5 GiB (< avail - 2 = 8 GiB).
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(5 * GiB),
                 "host_limit: deducts min(page_cache_held, reclaimable_file)") && ok;

    // Preserves startup initial_limit on tight-but-fitting Tier-2 baseline (e.g. 700 MiB).
    in = base;
    in.current_limit = size_t(700 * MiB);
    in.initial_limit = size_t(700 * MiB);
    in.surplus_bytes = 773 * MiB;
    in.available_bytes = 1285 * MiB;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(700 * MiB),
                 "host_limit: preserves startup Tier-2 initial_limit") && ok;

    // Previously expanded limit clamps smoothly back toward initial_limit when surplus narrows.
    in = base;
    in.current_limit = size_t(7 * GiB);
    in.initial_limit = size_t(100 * MiB);
    in.host_used     = size_t(256 * MiB);
    in.available_bytes = 1700 * MiB;
    in.surplus_bytes   = 200 * MiB;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(256 * MiB),
                 "host_limit: clamps expanded limit to max(initial, host_used) when avail <= 2 GiB") && ok;

    // Over-envelope (!room_fits) immediately caps at host_used even below initial_limit.
    in = base;
    in.current_limit = size_t(700 * MiB);
    in.initial_limit = size_t(700 * MiB);
    in.host_used     = size_t(128 * MiB);
    in.room_fits     = false;
    ok = require(llama_ssd_kv_eval_host_limit(in) == size_t(128 * MiB),
                 "host_limit: !room_fits caps immediately at host_used") && ok;

    // 32 MiB deadband suppresses tiny updates.
    in = base;
    in.current_limit = size_t(7 * GiB - 16 * MiB);
    ok = require(llama_ssd_kv_eval_host_limit(in) == in.current_limit,
                 "host_limit: 32 MiB deadband suppresses churn") && ok;

    // Part 2 (Test 14i): SSD -> HOST promotion fast paths (CACHED live memcpy & emptied zero-copy).
    const uint32_t n_layer = 2;
    const uint32_t grow    = 16;
    const uint32_t size    = 32;
    const uint32_t head_d  = 64;
    const uint32_t n_hkv   = 2;
    const size_t   row_f   = head_d * n_hkv;
    const size_t   layer_b = row_f * sizeof(float) * 2 * size; // K+V at 32 cells

    auto make_model = [&]() {
        auto m = std::make_unique<llama_model>(llama_model_default_params());
        m->hparams = {};
        m->arch = LLM_ARCH_LLAMA;
        m->hparams.n_layer = n_layer;
        m->hparams.n_embd_head_k_full = head_d;
        m->hparams.n_embd_head_v_full = head_d;
        for (uint32_t i = 0; i < n_layer; ++i) {
            m->hparams.n_head_kv_arr[i] = n_hkv;
        }
        return m;
    };

    // 14i-a: CACHED mode live SSD -> HOST promotion skips flush/read_direct and preserves data bit-exact.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0; // force all layers to SSD first
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        ok = require(kv.grow_cells(size) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == n_layer,
                     "14i-a: spilled both layers to SSD") && ok;
        ok = require(llama_kv_cache::set_ssd_page_cache_allowed_for_budget(budget.get(), true, false),
                     "14i-a: enabled CACHED mode") && ok;
        write_cells(ctx, kv, n_layer, 0, size);

        const auto st_before = kv.ssd_backing_stats();
        // Raise host_limit enough for 1 layer (keep backing alive so we can read stats after promotion!).
        budget->host_limit = layer_b + layer_b / 2;
        kv.trim_cells(size);
        const auto st_after = kv.ssd_backing_stats();
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 1 &&
                     kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD)  == 1,
                     "14i-a: promoted 1 SSD layer to HOST at same cell count") && ok;
        ok = require(st_after.flush_batches == st_before.flush_batches &&
                     st_after.flush_ranges  == st_before.flush_ranges &&
                     st_after.file_syncs    == st_before.file_syncs &&
                     st_after.async_reads   == st_before.async_reads &&
                     st_after.ring_sync_reads == st_before.ring_sync_reads &&
                     st_after.fallback_reads  == st_before.fallback_reads,
                     "14i-a: CACHED promotion used memcpy with 0 flushes/syncs/direct reads") && ok;
        ok = check_values(ctx, kv, n_layer, size, "14i-a: live rows bit-exact after CACHED SSD->HOST") && ok;

        // Promote remaining layer and verify backing is released.
        budget->host_limit = 4 * layer_b;
        kv.trim_cells(size);
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer && !kv.has_ssd_backing(),
                     "14i-a: promoted all SSD layers and released backing") && ok;
        ok = check_values(ctx, kv, n_layer, size, "14i-a: all rows bit-exact after full release") && ok;
        ggml_free(ctx);
    }

    // 14i-b: Emptied cache (clear(false)) in DIRECT mode skips direct reads and zeroes promoted HOST layer.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        ok = require(kv.grow_cells(size) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == n_layer,
                     "14i-b: spilled both layers to SSD in DIRECT mode") && ok;
        write_cells(ctx, kv, n_layer, 0, size);
        kv.clear(/*data=*/false); // marks cache emptied without rewriting SSD

        const auto st_before = kv.ssd_backing_stats();
        budget->host_limit = layer_b + layer_b / 2;
        kv.trim_cells(size);
        const auto st_after = kv.ssd_backing_stats();
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 1 &&
                     kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD)  == 1,
                     "14i-b: promoted 1 emptied SSD layer to HOST") && ok;
        ok = require(st_after.flush_batches == st_before.flush_batches &&
                     st_after.flush_ranges  == st_before.flush_ranges &&
                     st_after.file_syncs    == st_before.file_syncs &&
                     st_after.async_reads   == st_before.async_reads &&
                     st_after.ring_sync_reads == st_before.ring_sync_reads &&
                     st_after.fallback_reads  == st_before.fallback_reads,
                     "14i-b: emptied DIRECT promotion performed 0 flushes/syncs/direct reads") && ok;
        ggml_tensor * tk0 = view(ctx, kv, 0, 0, size);
        std::vector<float> buf(size * row_f, 1.0f);
        ggml_backend_tensor_get(tk0, buf.data(), 0, buf.size() * sizeof(float));
        bool all_zero = true;
        for (float v : buf) { if (v != 0.0f) { all_zero = false; break; } }
        ok = require(all_zero, "14i-b: promoted emptied HOST layer is zero-initialized") && ok;
        ggml_free(ctx);
    }

    return ok;
}

bool test_driver_pinned_host_store_lifecycle(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    const uint32_t n_layer = 2;
    const uint32_t grow    = 8;
    const uint32_t size    = 64;
    const uint32_t head_d  = 64;
    const uint32_t n_hkv   = 2;
    const size_t   row_f   = head_d * n_hkv;
    const size_t   layer_b = row_f * sizeof(float) * 2 * size;

    auto make_model = [&]() {
        auto m = std::make_unique<llama_model>(llama_model_default_params());
        m->hparams = {};
        m->arch = LLM_ARCH_LLAMA;
        m->hparams.n_layer = n_layer;
        m->hparams.n_embd_head_k_full = head_d;
        m->hparams.n_embd_head_v_full = head_d;
        for (uint32_t i = 0; i < n_layer; ++i) {
            m->hparams.n_head_kv_arr[i] = n_hkv;
        }
        return m;
    };

    // 14j-a: Non-growable driver_host_buft (ggml_backend_cpu_buffer_type has device == nullptr, so
    // any stray llama_kv_set_committed() call would assert): spill -> grow -> trim -> SSD -> HOST.
    {
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        int sync_calls = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->driver_host_buft           = ggml_backend_cpu_buffer_type();
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 4 * layer_b;
        budget->synchronize                = [&](int32_t) { ++sync_calls; };
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        ok = require(kv.grow_cells(16) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer,
                     "14j-a: spilled both layers to driver_host_buft HOST tier") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 16 && kv.get_k_storage(1)->ne[1] == 16,
                     "14j-a: driver-pinned tensors are sized to n_cells (16), not size_max (64)") && ok;
        ok = require(kv.is_tensor_host_pinned(kv.get_k_storage(0)) && kv.is_tensor_host_pinned(kv.get_k_storage(1)),
                     "14j-a: driver-pinned HOST tensors report pinned=true") && ok;
        write_cells(ctx, kv, n_layer, 0, 16);

        // Grow 16 -> 32: must sync, reallocate to 32 cells, preserve [0, 16), and zero [16, 32).
        const int sync_before_grow = sync_calls;
        ok = require(kv.grow_cells(32), "14j-a: grew driver-pinned HOST cache 16 -> 32") && ok;
        ok = require(sync_calls > sync_before_grow, "14j-a: synced before swapping driver-pinned HOST buffers") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 32 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: grown tensor resized to 32 cells and remains driver-pinned") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) preserved across driver-pinned grow") && ok;
        {
            ggml_tensor * full_k = view(ctx, kv, 0, 0, 32);
            std::vector<float> tail(16 * row_f, 1.0f);
            ggml_backend_tensor_get(full_k, tail.data(), 16 * row_f * sizeof(float), tail.size() * sizeof(float));
            bool zero_ok = true;
            for (float v : tail) { if (v != 0.0f) { zero_ok = false; break; } }
            ok = require(zero_ok, "14j-a: grown tail [16, 32) zero-initialized") && ok;
        }

        // Shrink 32 -> 16: must sync, shrink back to 16 cells, and preserve [0, 16).
        const int sync_before_trim = sync_calls;
        kv.trim_cells(16);
        ok = require(sync_calls > sync_before_trim, "14j-a: synced before shrinking driver-pinned HOST buffers") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 16 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: shrunk tensor resized to 16 cells and remains driver-pinned") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) preserved across driver-pinned trim") && ok;

        // Unquantized HOST (ne[1]=16) -> SSD must rebuild tensor geometry back to size_max (64).
        budget->host_limit = 0;
        ok = require(kv.grow_cells(32) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == n_layer,
                     "14j-a: demoted driver-pinned HOST layers to SSD") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == size && !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: demoted SSD tensor restored ne[1]=size_max (64) and pinned=false") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) preserved across HOST->SSD geometry rebuild") && ok;

        // Promote SSD -> driver-pinned HOST at 32 cells and verify data + backing release.
        budget->host_limit = 4 * layer_b;
        kv.trim_cells(32);
        ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer && !kv.has_ssd_backing(),
                     "14j-a: promoted SSD layers back into driver-pinned HOST and released backing") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == 32 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-a: re-promoted tensor sized to 32 cells and pinned=true") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-a: rows [0, 16) bit-exact after SSD->HOST round-trip") && ok;
        ggml_free(ctx);
    }

    // 14j-b: Silent wrong-buft return (simulating CUDA_Host falling back to pageable CPU on OOM)
    // is rejected cleanly and routed to the unpinned growable host_buft without pinning or asserting.
    {
        ggml_backend_buffer_type fake_mismatch_buft = *ggml_backend_cpu_buffer_type();
        fake_mismatch_buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "FakeFallbackPinned"; };
        fake_mismatch_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t, size_t nbytes) {
            return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), nbytes);
        };
        auto model = make_model();
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->driver_host_buft           = &fake_mismatch_buft;
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 4 * layer_b;
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
        ok = require(kv.grow_cells(16) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer,
                     "14j-b: silent buft mismatch fell back cleanly to growable HOST tier") && ok;
        ok = require(kv.get_k_storage(0)->ne[1] == size && !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                     "14j-b: fallback HOST tensor uses size_max growable store and reports pinned=false") && ok;
        write_cells(ctx, kv, n_layer, 0, 16);
        ok = require(kv.grow_cells(32), "14j-b: growable fallback resizes cleanly 16 -> 32") && ok;
        ok = check_values(ctx, kv, n_layer, 16, "14j-b: rows [0, 16) preserved on fallback grow") && ok;
        ggml_free(ctx);
    }

    // 14j-c: driver_host_headroom proactively guards WDDM non-local shared GPU memory:
    // tight or unreadable headroom skips the driver allocator entirely and falls back to unpinned
    // growable host RAM; trim_cells shrink ignores the growth reserve as long as the smaller
    // replacement itself fits, and retains the existing pinned store when even the replacement does not.
    {
        static int alloc_calls = 0;
        alloc_calls = 0;
        ggml_backend_buffer_type fake_counted_buft = *ggml_backend_cpu_buffer_type();
        fake_counted_buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "FakeCountedPinned"; };
        fake_counted_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t nbytes) {
            ++alloc_calls;
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), nbytes);
            if (b) {
                b->buft = buft;
            }
            return b;
        };
        const uint64_t tensor_16_b = uint64_t(row_f) * sizeof(float) * 16;
        const uint64_t reserve_b   = tensor_16_b * 4;
        bool     hr_ok      = true;
        uint64_t hr_avail   = reserve_b + tensor_16_b - 1;
        uint64_t hr_reserve = reserve_b;

        auto make_budget = [&]() {
            auto budget = std::make_shared<llama_kv_spill_budget>();
            budget->spill_directory            = directory.u8string();
            budget->host_spill                 = true;
            budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
            budget->driver_host_buft           = &fake_counted_buft;
            budget->driver_host_headroom       = [&](uint64_t & avail, uint64_t & reserve) {
                avail   = hr_avail;
                reserve = hr_reserve;
                return hr_ok;
            };
            budget->dynamic_q8                 = false;
            budget->resident_cells             = 0;
            budget->device_limit[&gpu.device]  = 0;
            budget->device_shared[&gpu.device] = false;
            budget->host_limit                 = 4 * layer_b;
            return budget;
        };

        // 1) Insufficient headroom (avail - reserve == tensor_16_b - 1): skip driver allocator completely.
        {
            auto model = make_model();
            llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
            kv.set_kv_spill(make_budget());
            ok = require(kv.grow_cells(16) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == n_layer,
                         "14j-c: tight non-local headroom fell back to HOST tier") && ok;
            ok = require(alloc_calls == 0 && kv.get_k_storage(0)->ne[1] == size &&
                         !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: tight non-local headroom skipped driver allocator and stayed unpinned growable") && ok;
        }

        // 2) Unreadable headroom (callback returns false): skip driver allocator completely.
        {
            hr_ok = false;
            auto model = make_model();
            llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
            kv.set_kv_spill(make_budget());
            ok = require(kv.grow_cells(16) && alloc_calls == 0 && !kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: unreadable non-local headroom skipped driver allocator safely") && ok;
        }

        // 3) Sufficient headroom to allocate at 32 cells; shrink to 16 cells allowed with avail < reserve
        //    (as long as avail >= tensor_16_b); shrink to 8 cells rejected without losing pinned 16-cell store.
        {
            hr_ok    = true;
            hr_avail = reserve_b + 4 * layer_b;
            auto model = make_model();
            llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
            kv.set_kv_spill(make_budget());
            ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
            ok = require(kv.grow_cells(32) && alloc_calls > 0 && kv.get_k_storage(0)->ne[1] == 32 &&
                         kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: ample non-local headroom allocated compact 32-cell driver-pinned store") && ok;
            write_cells(ctx, kv, n_layer, 0, 16);

            hr_avail = tensor_16_b; // below reserve_b, enough for temporary replacement
            kv.trim_cells(16);
            ok = require(kv.get_k_storage(0)->ne[1] == 16 && kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: trim_cells shrank 32 -> 16 when replacement fit even below reserve") && ok;
            ok = check_values(ctx, kv, n_layer, 16, "14j-c: rows [0, 16) preserved across guarded shrink") && ok;

            const int calls_before_blocked_trim = alloc_calls;
            hr_avail = 1;
            kv.trim_cells(8);
            ok = require(alloc_calls == calls_before_blocked_trim && kv.get_k_storage(0)->ne[1] == 16 &&
                         kv.is_tensor_host_pinned(kv.get_k_storage(0)),
                         "14j-c: trim_cells kept existing 16-cell pinned store when replacement exceeded non-local avail") && ok;
            ggml_free(ctx);
        }
    }

    return ok;
}

} // namespace

// 14k: kv_backing::prefault_ranges() contract (DIRECT no-op, unaligned writable boundary safety,
// read-only preservation, parallel multi-range dirty marking) and direct CACHED backing initialization.
bool test_ssd_kv_cached_prefault_and_direct_init(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    const size_t align = ssd::kv_backing::alignment();
    const size_t span  = std::max<size_t>(align * 64, size_t(512) << 10);
    const size_t total = span * 4;

    // 14k-a: kv_backing::prefault_ranges() semantics.
    {
        ssd::kv_backing backing(directory, total);
        auto * bytes = static_cast<uint8_t *>(backing.data());
        const size_t prefix_len = align + 137; // intentionally mid-page boundary
        std::vector<uint8_t> pattern(prefix_len);
        for (size_t i = 0; i < prefix_len; ++i) {
            pattern[i] = uint8_t((i * 37u + 11u) & 0xffu);
        }
        std::memcpy(bytes, pattern.data(), pattern.size());
        const ssd::kv_backing::byte_range full[4] = {
            { 0 * span, span },
            { 1 * span, span },
            { 2 * span, span },
            { 3 * span, span },
        };
        ok = require(backing.flush_ranges(full, 4, /*evict=*/true, /*mark_clean=*/true),
                     "14k-a: flushed initial backing clean") && ok;
        ok = require(backing.is_clean_for_direct_read(), "14k-a: clean before DIRECT prefault") && ok;

        // Strict no-op while page cache is disallowed (must keep clean_for_direct_read true and preserve bytes).
        const ssd::kv_backing::byte_range unaligned_ranges[4] = {
            { prefix_len, span - prefix_len },
            { 1 * span, span },
            { 2 * span, span },
            { 3 * span, span },
        };
        backing.prefault_ranges(unaligned_ranges, 4, /*writable=*/true);
        ok = require(backing.is_clean_for_direct_read(), "14k-a: DIRECT prefault_ranges is a strict no-op") && ok;
        ok = require(std::memcmp(bytes, pattern.data(), pattern.size()) == 0,
                     "14k-a: DIRECT prefault_ranges preserved bytes") && ok;

        // Enable CACHED mode and re-mark clean via flush_ranges(evict=false, mark_clean=true) to test dirtying.
        ok = require(backing.set_page_cache_allowed(true), "14k-a: enabled page cache mode") && ok;
        ok = require(backing.flush_ranges(full, 4, /*evict=*/false, /*mark_clean=*/true),
                     "14k-a: marked clean in CACHED mode") && ok;

        // Read-only prefault preserves live pattern and does not dirty the mapping.
        backing.prefault_ranges(full, 1, /*writable=*/false);
        ok = require(backing.is_clean_for_direct_read(),
                     "14k-a: read-only prefault_ranges does not mark mmap dirty") && ok;
        ok = require(std::memcmp(bytes, pattern.data(), pattern.size()) == 0,
                     "14k-a: read-only prefault_ranges preserved live bytes") && ok;

        // Fill tail of the shared partial page at [prefix_len, 2 * align) with sentinel 0xA5;
        // writable prefault starting at prefix_len must align inward to 2 * align and leave it intact.
        const size_t next_page = align * 2;
        std::memset(bytes + prefix_len, 0xA5, next_page - prefix_len);
        ok = require(backing.flush_ranges(full, 1, /*evict=*/false, /*mark_clean=*/true),
                     "14k-a: flushed sentinel partial page") && ok;
        backing.prefault_ranges(unaligned_ranges, 4, /*writable=*/true);
        ok = require(!backing.is_clean_for_direct_read(),
                     "14k-a: writable prefault_ranges marks mmap dirty") && ok;
        ok = require(std::memcmp(bytes, pattern.data(), pattern.size()) == 0,
                     "14k-a: writable prefault_ranges preserved live prefix before mid-page boundary") && ok;
        bool partial_ok = true;
        for (size_t i = prefix_len; i < next_page; ++i) {
            if (bytes[i] != 0xA5) {
                partial_ok = false;
                break;
            }
        }
        ok = require(partial_ok, "14k-a: writable prefault_ranges did not overwrite shared partial boundary page") && ok;
        ok = require(bytes[next_page] == 0 && bytes[span] == 0 && bytes[3 * span] == 0,
                     "14k-a: writable prefault_ranges touched aligned interior whole pages as zero") && ok;
    }

    // 14k-b: should_enable_ssd_page_cache initializes a fresh SSD backing directly in CACHED mode
    // and preserves live prefix bytes across spill, grow, and DIRECT -> CACHED transition.
    {
        const uint32_t n_layer = 2;
        const uint32_t grow    = 8;
        const uint32_t size    = 64;
        const uint32_t head_d  = 64;
        const uint32_t n_hkv   = 2;
        const size_t   row_f   = head_d * n_hkv;
        const size_t   row_b   = row_f * sizeof(float) * 2;

        auto model = std::make_unique<llama_model>(llama_model_default_params());
        model->hparams = {};
        model->arch = LLM_ARCH_LLAMA;
        model->hparams.n_layer = n_layer;
        model->hparams.n_embd_head_k_full = head_d;
        model->hparams.n_embd_head_v_full = head_d;
        for (uint32_t i = 0; i < n_layer; ++i) {
            model->hparams.n_head_kv_arr[i] = n_hkv;
        }

        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        int query_calls = 0;
        uint64_t queried_bytes = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = false;
        budget->resident_cells             = 0;
        budget->device_limit[&gpu.device]  = n_layer * row_b * 8;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        budget->should_enable_ssd_page_cache = [&](uint64_t ssd_active_bytes) {
            ++query_calls;
            queried_bytes = ssd_active_bytes;
            return true;
        };
        kv.set_kv_spill(budget);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 128, nullptr, true });
        ok = require(kv.grow_cells(8) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == n_layer,
                     "14k-b: initial 8 cells stay resident before spill") && ok;
        write_cells(ctx, kv, n_layer, 0, 8);

        // Grow 8 -> 24 spills layers to SSD; backing must start directly in CACHED mode with rows [0, 8) intact.
        ok = require(kv.grow_cells(24) && kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) > 0,
                     "14k-b: grew 8 -> 24 and spilled to SSD") && ok;
        ok = require(query_calls == 1 && queried_bytes > 0,
                     "14k-b: queried should_enable_ssd_page_cache once with positive planned bytes") && ok;
        ok = require(kv.ssd_backing_page_cache_allowed() && budget->ssd_page_cache_allowed.load(),
                     "14k-b: new SSD backing initialized directly in CACHED mode") && ok;
        ok = check_values(ctx, kv, n_layer, 8, "14k-b: rows [0, 8) preserved on direct-CACHED spill") && ok;

        // Grow 24 -> 48 while already in CACHED mode (exercises grow_cells tail prefault) and toggle DIRECT -> CACHED.
        write_cells(ctx, kv, n_layer, 8, 24);
        ok = require(kv.grow_cells(48), "14k-b: grew 24 -> 48 in CACHED mode") && ok;
        ok = check_values(ctx, kv, n_layer, 24, "14k-b: rows [0, 24) preserved across CACHED grow_cells") && ok;

        kv.set_ssd_page_cache_allowed(false, /*evict_on_disable=*/true);
        ok = require(!kv.ssd_backing_page_cache_allowed(), "14k-b: switched backing to DIRECT mode") && ok;
        kv.set_ssd_page_cache_allowed(true, /*evict_on_disable=*/false);
        ok = require(kv.ssd_backing_page_cache_allowed(), "14k-b: switched backing back to CACHED mode") && ok;
        ok = check_values(ctx, kv, n_layer, 24, "14k-b: rows [0, 24) preserved across DIRECT -> CACHED prefault") && ok;

        // 14k-c: when policy denies initial caching, backing remains in DIRECT mode.
        llama_kv_cache kv_direct(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);
        auto budget_direct = std::make_shared<llama_kv_spill_budget>();
        budget_direct->spill_directory            = directory.u8string();
        budget_direct->host_spill                 = true;
        budget_direct->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget_direct->dynamic_q8                 = false;
        budget_direct->resident_cells             = 0;
        budget_direct->device_limit[&gpu.device]  = 0;
        budget_direct->device_shared[&gpu.device] = false;
        budget_direct->host_limit                 = 0;
        budget_direct->should_enable_ssd_page_cache = [](uint64_t) { return false; };
        kv_direct.set_kv_spill(budget_direct);
        ok = require(kv_direct.grow_cells(16) && kv_direct.has_ssd_backing() &&
                     !kv_direct.ssd_backing_page_cache_allowed() && !budget_direct->ssd_page_cache_allowed.load(),
                     "14k-c: backing stays in DIRECT mode when should_enable_ssd_page_cache returns false") && ok;

        ggml_free(ctx);
    }

    return ok;
}

// Test 15: Multi-GPU dense layer/row split with ssd_homes=true must safely disable single-GPU
// home_layer_matrices, construct an SSD context across two transport-capable GPUs without throwing,
// and complete llama_decode().
static bool test_multi_gpu_dense_homes_guard(const std::filesystem::path & directory) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    // Transport-capable streaming fake GPU matching provider_v1 (v2) + transport_v2 (v3) so both
    // llama_ssd_device_streams() and llama_ssd_context::attach_backend() execute their real paths,
    // recording per-device service attachment, VRAM reserve registration, transport creation, and cleanup.
    struct streaming_fake_gpu : fake_fit_gpu {
        int ordinal = 0;
        int attach_count = 0;
        int detach_count = 0;
        int attached_ordinal = -1;
        size_t attached_reserve_bytes = 0;
        size_t active_reserve_bytes = 0;
        bool attached_has_transport = false;
        const ssd::runtime_services * attached_services = nullptr;

        static int & transport_create_counter() {
            static int count = 0;
            return count;
        }
        static void (*& orig_backend_free())(ggml_backend_t) {
            static void (*fn)(ggml_backend_t) = nullptr;
            return fn;
        }

        void reset_observations() {
            attach_count = 0;
            detach_count = 0;
            attached_ordinal = -1;
            attached_reserve_bytes = 0;
            active_reserve_bytes = 0;
            attached_has_transport = false;
            attached_services = nullptr;
        }

        struct dummy_transport_state {
            std::vector<ssd::gpu::stream_item> items;
        };
        static void * transport_create(const ssd::runtime_services *, int, char *, size_t) noexcept {
            ++transport_create_counter();
            return new (std::nothrow) dummy_transport_state();
        }
        static void transport_quiesce(void *) noexcept {}
        static void transport_destroy(void * ptr) noexcept {
            delete static_cast<dummy_transport_state *>(ptr);
        }
        static bool transport_stream_plan(
                void * ptr, const ssd::gpu::stream_item * items, size_t n, uint64_t, uint64_t, void *) noexcept {
            auto * st = static_cast<dummy_transport_state *>(ptr);
            st->items.assign(items, items + n);
            return true;
        }
        static bool transport_stream_use(void * ptr, size_t idx, void *, bool * ahead) noexcept {
            auto * st = static_cast<dummy_transport_state *>(ptr);
            if (idx >= st->items.size()) {
                return false;
            }
            const auto & item = st->items[idx];
            if (item.device && item.host && item.bytes > 0) {
                std::memcpy(item.device, item.host, item.bytes);
            }
            if (ahead) {
                *ahead = false;
            }
            return true;
        }
        static bool transport_stream_release(void *, size_t, void *) noexcept { return true; }
        static bool transport_stream_files(void *, const ssd::gpu::stream_file *, size_t) noexcept { return true; }

        static bool provider_is_unified(int) { return false; }
        static int provider_ordinal(ggml_backend_t b) {
            if (!b || !b->device || !b->device->context) {
                return -1;
            }
            return static_cast<streaming_fake_gpu *>(b->device->context)->ordinal;
        }
        static bool provider_attach_services(
                ggml_backend_t b, const ssd::runtime_services * services, char *, size_t) noexcept {
            if (!b || !b->device || !b->device->context || !services || !services->gpu) {
                return false;
            }
            auto * self = static_cast<streaming_fake_gpu *>(b->device->context);
            if (services->gpu_device != self->ordinal) {
                return false;
            }
            ++self->attach_count;
            self->attached_ordinal = services->gpu_device;
            self->attached_reserve_bytes = services->gpu_reserve_bytes;
            self->active_reserve_bytes = services->gpu_reserve_bytes;
            self->attached_has_transport = services->gpu_transport != nullptr;
            self->attached_services = services;
            return true;
        }
        static void * provider_stream(ggml_backend_t) { return nullptr; }

        static void wrapped_backend_free(ggml_backend_t b) {
            if (b && b->device && b->device->context) {
                auto * self = static_cast<streaming_fake_gpu *>(b->device->context);
                if (self->attached_services) {
                    if (self->attached_services->gpu_transport && self->attached_services->gpu &&
                            self->attached_services->gpu->transport) {
                        self->attached_services->gpu->transport->quiesce(self->attached_services->gpu_transport);
                    }
                    self->active_reserve_bytes = 0;
                    self->attached_services = nullptr;
                    ++self->detach_count;
                }
            }
            if (orig_backend_free()) {
                orig_backend_free()(b);
            }
        }
        static ggml_backend_t streaming_init_backend(ggml_backend_dev_t dev, const char * params) {
            ggml_backend_t b = fake_fit_gpu::dev_init_backend(dev, params);
            if (b) {
                if (!orig_backend_free()) {
                    orig_backend_free() = b->iface.free;
                }
                b->iface.free = wrapped_backend_free;
            }
            return b;
        }

        static const ssd::gpu::provider_v1 * get_provider() {
            static const ssd::gpu::transport_v2 dummy_transport = []() {
                ssd::gpu::transport_v2 t = {};
                t.version               = 3;
                t.size                  = sizeof(t);
                t.runtime_services_size = sizeof(ssd::runtime_services);
                t.create                = transport_create;
                t.quiesce               = transport_quiesce;
                t.destroy               = transport_destroy;
                t.stream_plan           = transport_stream_plan;
                t.stream_use            = transport_stream_use;
                t.stream_release        = transport_stream_release;
                t.stream_files          = transport_stream_files;
                return t;
            }();
            static const ssd_vram_tier_api dummy_api = {};
            static const ssd_vram_residency_api dummy_residency = {};
            static const ssd_vram_prefill_api dummy_prefill = {};
            static const ssd::gpu::settings_api dummy_settings = {};
            static const ssd::gpu::provider_v1 provider = []() {
                ssd::gpu::provider_v1 p = {};
                p.version           = 2;
                p.size              = sizeof(p);
                p.api               = &dummy_api;
                p.residency         = &dummy_residency;
                p.prefill           = &dummy_prefill;
                p.settings          = &dummy_settings;
                p.transport         = &dummy_transport;
                p.device_is_unified = provider_is_unified;
                p.device_ordinal    = provider_ordinal;
                p.attach_services   = provider_attach_services;
                p.stream            = provider_stream;
                return p;
            }();
            return &provider;
        }
        static const char * buft_name(ggml_backend_buffer_type_t b) {
            return static_cast<streaming_fake_gpu *>(b->device->context)->name.c_str();
        }
        static const char * growable_buft_name(ggml_backend_buffer_type_t b) {
            return static_cast<streaming_fake_gpu *>(b->device->context)->growable_name.c_str();
        }
        static void * streaming_proc_address(ggml_backend_reg_t reg, const char * proc) {
            if (std::strcmp(proc, "ggml_backend_ssd_provider_v1") == 0) {
                return reinterpret_cast<void *>(&get_provider);
            }
            return fake_fit_gpu::reg_get_proc_address(reg, proc);
        }
        std::string growable_name;
        streaming_fake_gpu(std::string dev_name_in, int ordinal_in, size_t free_bytes, size_t total_bytes)
            : fake_fit_gpu(std::move(dev_name_in), GGML_BACKEND_DEVICE_TYPE_GPU, free_bytes, total_bytes),
              ordinal(ordinal_in),
              growable_name(name + "_Growable") {
            buft.iface.get_name          = buft_name;
            growable_buft.iface.get_name = growable_buft_name;
            reg.iface.get_proc_address   = streaming_proc_address;
            device.iface.init_backend    = streaming_init_backend;
        }
    };

    streaming_fake_gpu dgpu0("FakeDenseStreamGPU0", 0, 64 * MiB, 256 * MiB);
    streaming_fake_gpu dgpu1("FakeDenseStreamGPU1", 1, 64 * MiB, 256 * MiB);
    ok = require(llama_ssd_device_streams(&dgpu0.device) && llama_ssd_device_streams(&dgpu1.device),
                 "15: streaming fake GPUs advertise llama_ssd_device_streams() == true") && ok;

    constexpr size_t reserve_bytes = size_t(1024) * MiB;
    char err[256] = {};
    std::string spill_json = "[\"" + directory.u8string() + "\"]";
    llama_ssd_override ovs[] = {
        { "kv.spill_directory", spill_json.c_str() },
        { "vram.reserve_mib",   "1024" },
    };
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, ovs, 2, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    ok = require(opts != nullptr, "15: created dense SSD options with vram.reserve_mib=1024") && ok;

    auto make_dense_gguf = []() {
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(512));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
        return gguf;
    };

    auto run_ssd_decode = [&](llama_model * model, const char * tag, bool expect_streaming, bool expect_gpu1) -> bool {
        if (!model || !opts) {
            return false;
        }
        dgpu0.reset_observations();
        dgpu1.reset_observations();
        streaming_fake_gpu::transport_create_counter() = 0;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts.get();
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model, cp), llama_free);
        bool local_ok = require(ctx != nullptr, (std::string(tag) + ": SSD context initialized cleanly").c_str());
        if (!local_ok) {
            return false;
        }
        local_ok = require(
            dgpu0.attach_count == 1 && dgpu0.attached_ordinal == 0 &&
            dgpu0.attached_reserve_bytes == reserve_bytes && dgpu0.active_reserve_bytes == reserve_bytes &&
            dgpu0.attached_has_transport == expect_streaming,
            (std::string(tag) + ": GPU0 attached with ordinal 0, nonzero reserve, and expected streaming mode").c_str()) && local_ok;
        if (expect_gpu1) {
            local_ok = require(
                dgpu1.attach_count == 1 && dgpu1.attached_ordinal == 1 &&
                dgpu1.attached_reserve_bytes == reserve_bytes && dgpu1.active_reserve_bytes == reserve_bytes &&
                !dgpu1.attached_has_transport,
                (std::string(tag) + ": GPU1 attached with ordinal 1, nonzero reserve, and streaming off").c_str()) && local_ok;
        }
        const int expected_transports = expect_streaming ? 1 : 0;
        local_ok = require(
            streaming_fake_gpu::transport_create_counter() == expected_transports,
            (std::string(tag) + ": transport creation count matches streaming expectation").c_str()) && local_ok;

        llama_token toks[4] = { 1, 2, 3, 4 };
        llama_batch batch = llama_batch_get_one(toks, 4);
        const int rc = llama_decode(ctx.get(), batch);
        local_ok = require(rc == 0, (std::string(tag) + ": llama_decode succeeded on SSD context").c_str()) && local_ok;

        ctx.reset();
        local_ok = require(
            dgpu0.detach_count == 1 && dgpu0.active_reserve_bytes == 0,
            (std::string(tag) + ": GPU0 reserve unregistered cleanly on context teardown").c_str()) && local_ok;
        if (expect_gpu1) {
            local_ok = require(
                dgpu1.detach_count == 1 && dgpu1.active_reserve_bytes == 0,
                (std::string(tag) + ": GPU1 reserve unregistered cleanly on context teardown").c_str()) && local_ok;
        }
        return local_ok;
    };

    // Control 15a: single streaming GPU with ssd_homes=true MUST populate dense_homes, stream, and decode cleanly.
    {
        auto gguf = make_dense_gguf();
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &dgpu0.device, nullptr };
        mparams.devices      = devs;
        mparams.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mparams.n_gpu_layers = 999;
        mparams.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
            llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "15a: single streaming GPU with ssd_homes=true populates dense_homes") && ok;
        ok = run_ssd_decode(model.get(), "15a", /*expect_streaming=*/true, /*expect_gpu1=*/false) && ok;
    }

    // Control 15a-no-homes: single streaming GPU with empty dense_homes still enables single-GPU streaming
    // even when CPU accelerator backends (e.g. BLAS) are present.
    {
        auto gguf = make_dense_gguf();
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &dgpu0.device, nullptr };
        mparams.devices      = devs;
        mparams.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mparams.n_gpu_layers = 999;
        mparams.ssd_homes    = false;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
            llama_model_free);
        ok = require(model != nullptr && (model->dense_homes() == nullptr || model->dense_homes()->empty()),
                     "15a-no-homes: ssd_homes=false leaves dense_homes empty") && ok;
        ok = run_ssd_decode(model.get(), "15a-no-homes", /*expect_streaming=*/true, /*expect_gpu1=*/false) && ok;
    }

    // 15b: Layer split across two transport-capable GPUs: must disable single-GPU dense_homes,
    // register reserves on both cards without streaming transport, and complete llama_decode().
    {
        auto gguf = make_dense_gguf();
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
        const float splits[2] = { 0.5f, 0.5f };
        mparams.devices      = devs;
        mparams.tensor_split = splits;
        mparams.split_mode   = LLAMA_SPLIT_MODE_LAYER;
        mparams.n_gpu_layers = 999;
        mparams.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
            llama_model_free);
        ok = require(model != nullptr,
                     "15b: multi-GPU dense layer split loaded with ssd_homes=true without throwing") && ok;
        if (model) {
            const llama_dense_homes * dhomes = model->dense_homes();
            ok = require(dhomes == nullptr || dhomes->empty(),
                         "15b: single-GPU dense_homes safely disabled across multi-GPU layer split") && ok;
            ok = run_ssd_decode(model.get(), "15b", /*expect_streaming=*/false, /*expect_gpu1=*/true) && ok;
        }
    }

    // 15b-out: Output-only layer split ({4.0, 1.0} puts all 4 repeating layers on GPU0 and only output on GPU1):
    // must still detect the two-GPU placement, disable single-GPU dense_homes, register reserves on both cards,
    // keep streaming off, and complete llama_decode().
    {
        auto gguf = make_dense_gguf();
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
        const float splits[2] = { 4.0f, 1.0f };
        mparams.devices      = devs;
        mparams.tensor_split = splits;
        mparams.split_mode   = LLAMA_SPLIT_MODE_LAYER;
        mparams.n_gpu_layers = 999;
        mparams.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
            llama_model_free);
        ok = require(model != nullptr,
                     "15b-out: output-only split loaded with ssd_homes=true without throwing") && ok;
        if (model) {
            bool repeating_on_gpu0 = true;
            for (uint32_t il = 0; il < 4; ++il) {
                repeating_on_gpu0 = repeating_on_gpu0 && (model->dev_layer(int(il)) == &dgpu0.device);
            }
            ok = require(repeating_on_gpu0 && model->dev_output() == &dgpu1.device,
                         "15b-out: repeating layers placed on GPU0 and output placed on GPU1") && ok;
            const llama_dense_homes * dhomes = model->dense_homes();
            ok = require(dhomes == nullptr || dhomes->empty(),
                         "15b-out: single-GPU dense_homes disabled when output lives on second GPU") && ok;
            ok = run_ssd_decode(model.get(), "15b-out", /*expect_streaming=*/false, /*expect_gpu1=*/true) && ok;
        }
    }

    // 15c: Row split across two transport-capable GPUs: must also disable single-GPU dense_homes,
    // register reserves on both cards without streaming transport, and complete llama_decode().
    {
        auto gguf = make_dense_gguf();
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
        const float splits[2] = { 0.5f, 0.5f };
        mparams.devices      = devs;
        mparams.tensor_split = splits;
        mparams.split_mode   = LLAMA_SPLIT_MODE_ROW;
        mparams.n_gpu_layers = 999;
        mparams.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams),
            llama_model_free);
        ok = require(model != nullptr,
                     "15c: multi-GPU dense row split loaded with ssd_homes=true without throwing") && ok;
        if (model) {
            const llama_dense_homes * dhomes = model->dense_homes();
            ok = require(dhomes == nullptr || dhomes->empty(),
                         "15c: single-GPU dense_homes safely disabled across multi-GPU row split") && ok;
            ok = run_ssd_decode(model.get(), "15c", /*expect_streaming=*/false, /*expect_gpu1=*/true) && ok;
        }
    }

    return ok;
}

// Test 15: End-to-end dense SSD governance regressions (F4–F16, N1–N4):
// gov-a (F4): Shared-memory KV growth and SSD->RESIDENT moves pass disjoint (host, device) bytes
//             so unified admission does not double-charge, while preserving real realloc overlap.
// gov-b (F5 + N1): Transport-less shared-memory GPU configures unified host admission (enforcing
//                  host budget on device-only growth) while discrete GPU prices device-only growth at 0,
//                  and cancelled probes do not inflate committed_grants.
// gov-c (F6): CPU split followed by streamed GPU weights under host pressure reserves CPU scratch
//             at the safe pre-execution boundary and protects the active graph during execution.
// gov-d (F7 + F16 + N4): Two live contexts sharing one model with llama_dense_homes: destroying A
//             preserves B's held weights, peer mutation invalidates B's cached graph via dense_homes_gen,
//             async sole-consumer drain blocks late-attaching peers, overlapping reclaim + decode stays
//             synchronized, and destroying the last consumer frees all held/pinned copies.
// gov-e (F8): Refused hold_dense_layers() promotion after ring release invalidates cached graphs so
//             an immediate same-shape decode rebuilds its stream ring cleanly.
// gov-f / gov-g (F11 / F13): Failed context construction rollback and publisher handoff.
// gov-h (F15): Partial-offload Dense SSD with a host ACCEL (BLAS-like min_batch=32) backend allows
//              host-assigned layers to move to ACCEL/CPU at bs>=32 while still refusing genuine
//              GPU-layer fallback on GPU-assigned layers.
static bool test_dense_ssd_governance_context_paths(ggml_backend_t cpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    // --- gov-a (F4): Disjoint physical (host, device) KV admission on shared-memory GPU ---
    {
        auto make_shared_kv_model = []() {
            auto m = std::make_unique<llama_model>(llama_model_default_params());
            m->hparams = {};
            m->arch = LLM_ARCH_LLAMA;
            m->hparams.n_layer = 1;
            m->hparams.n_embd_head_k_full = head_dim;
            m->hparams.n_embd_head_v_full = head_dim;
            m->hparams.n_head_kv_arr[0] = n_head;
            return m;
        };
        const size_t delta_bytes = row_bytes * grow; // 16 * 256 = 4,096 B
        const size_t limit_1_5x  = delta_bytes + delta_bytes / 2; // 6,144 B: fits 1x, rejects 2x!

        // gov-a-1: Growable shared-memory GPU (in-place VMM growth) + SSD->RESIDENT move.
        fake_fit_gpu shared_vmm("FakeSharedVMM", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 64 * MiB);
        auto m1 = make_shared_kv_model();
        llama_kv_cache kv(*m1, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &shared_vmm.device);

        size_t commit_limit = limit_1_5x;
        size_t last_host = SIZE_MAX, last_dev = SIZE_MAX;
        kv.set_commit([&](size_t host_b, size_t dev_b, bool, const std::function<bool()> & alloc) {
            last_host = host_b;
            last_dev  = dev_b;
            if (host_b + dev_b > commit_limit) {
                return false;
            }
            return alloc();
        });

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = false;
        budget->dynamic_q8      = false;
        budget->resident_cells  = grow;
        budget->device_limit[&shared_vmm.device]  = delta_bytes * 2; // fits 32 cells
        budget->device_shared[&shared_vmm.device] = true;
        budget->host_limit = SIZE_MAX;
        budget->synchronize = [](int32_t) {};
        ok = require(kv.set_kv_spill(budget), "gov-a-1: shared VMM spill budget accepted") && ok;

        // Grow 16 -> 32: physical delta is 4,096 B; limit is 6,144 B (1.5x). Must NOT double-charge!
        ok = require(kv.grow_cells(2 * grow) && last_host == 0 && last_dev == delta_bytes,
                     "gov-a-1: shared KV grow passed disjoint (0, delta) and succeeded under 1.5x limit") && ok;

        // Force spill to SSD at 48 cells (exceeds device_limit = 32 cells), then trim back to 16 cells
        // (moves layer SSD -> RESIDENT, requiring 4,096 B under 6,144 B limit).
        budget->device_limit[&shared_vmm.device] = delta_bytes; // only 16 cells fit resident
        ok = require(kv.grow_cells(3 * grow) && kv.get_layer_tier(0) == llama_kv_cache::kv_tier::SSD,
                     "gov-a-1: shared KV spilled layer to SSD when resident limit exceeded") && ok;
        last_host = SIZE_MAX;
        last_dev  = SIZE_MAX;
        kv.trim_cells(grow);
        ok = require(kv.get_layer_tier(0) == llama_kv_cache::kv_tier::RESIDENT &&
                     last_host == 0 && last_dev == delta_bytes,
                     "gov-a-1: shared KV SSD->RESIDENT move passed disjoint (0, layer) and succeeded under 1.5x limit") && ok;

        // gov-a-2: Realloc-backed shared-memory GPU (no growable buft) MUST preserve real reallocation overlap!
        struct fake_realloc_shared_gpu : fake_fit_gpu {
            static void * no_growable_proc(ggml_backend_reg_t, const char *) { return nullptr; }
            fake_realloc_shared_gpu()
                : fake_fit_gpu("FakeSharedRealloc", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 64 * MiB) {
                reg.iface.get_proc_address = no_growable_proc;
            }
        } shared_realloc;

        auto m2 = make_shared_kv_model();
        llama_kv_cache kv_re(*m2, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            size, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &shared_realloc.device);
        size_t re_limit = limit_1_5x;
        size_t re_host = SIZE_MAX, re_dev = SIZE_MAX;
        kv_re.set_commit([&](size_t host_b, size_t dev_b, bool, const std::function<bool()> & alloc) {
            re_host = host_b;
            re_dev  = dev_b;
            if (host_b + dev_b > re_limit) {
                return false;
            }
            return alloc();
        });
        // Realloc 16 -> 32 holds old 16-cell buffer (4,096 B) while allocating new 32-cell buffer (8,192 B),
        // so peak = 4,096 delta + 4,096 old = 8,192 B: must refuse under 1.5x (6,144 B) and succeed under 2.5x!
        ok = require(!kv_re.grow_cells(2 * grow) && re_host == 0 && re_dev == 2 * delta_bytes,
                     "gov-a-2: realloc shared KV preserves overlap (2x peak) and refuses under 1.5x limit") && ok;
        re_limit = 2 * delta_bytes + delta_bytes / 2;
        ok = require(kv_re.grow_cells(2 * grow) && kv_re.get_size() == 2 * grow,
                     "gov-a-2: realloc shared KV succeeds once limit covers real overlap (2.5x)") && ok;
    }

    // --- gov-b (F5 + N1): Transport-less shared-memory GPU carries unified topology into host admission ---
    {
        fake_fit_gpu shared_no_transport("FakeSharedNoTransport", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 64 * MiB);
        fake_fit_gpu discrete_no_transport("FakeDiscreteNoTransport", GGML_BACKEND_DEVICE_TYPE_GPU, 64 * MiB, 64 * MiB);

        char err[256] = {};
        llama_ssd_override ovs[] = {
            { "host.headroom_mib", "512" },
        };
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
            llama_ssd_options_create(nullptr, ovs, 1, nullptr, err, sizeof(err)),
            llama_ssd_options_free);
        ok = require(opts != nullptr, "gov-b: created SSD options with host.headroom_mib") && ok;

        size_t cpu_free = 0, cpu_total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(cpu), &cpu_free, &cpu_total);
        const uint64_t oversized_device_bytes = uint64_t(cpu_total > 0 ? cpu_total : (size_t(64) << 30)) + (size_t(512) * MiB);

        auto * cpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        const auto get_api = reinterpret_cast<ssd::cpu::get_api_v2>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_ssd_api_v2"));
        const auto * api = get_api ? get_api() : nullptr;
        ok = require(ssd::cpu::valid(api), "gov-b: valid CPU SSD API table") && ok;

        if (opts && ssd::cpu::valid(api)) {
            // Shared-memory GPU without transport: device-only growth MUST be priced against host budget.
            {
                llama_ssd_context sctx(*opts);
                ggml_backend_ptr b(ggml_backend_dev_init(&shared_no_transport.device, nullptr));
                sctx.attach_backend(b.get(), LLAMA_SPLIT_MODE_NONE);
                ok = require(sctx.services.device_shares_host_memory && !sctx.services.gpu_transport,
                             "gov-b: transport-less IGPU records device_shares_host_memory without transport") && ok;
                ok = require(api->cache_make_room(nullptr, &sctx.settings, &sctx.services, 0, 0),
                             "gov-b: configured host budget for transport-less IGPU") && ok;
                const auto st = sctx.host->state();
                ok = require(st && st.value.configured && st.value.unified,
                             "gov-b: host client configured as unified for transport-less IGPU") && ok;
                const auto dram = sctx.host->dram_bytes(0, oversized_device_bytes);
                ok = require(dram && dram.value == oversized_device_bytes,
                             "gov-b: transport-less IGPU prices device-only growth into host DRAM") && ok;
                {
                    const auto refused = sctx.host->try_take_free(0, oversized_device_bytes, ssd::host::requester::gpu_tier);
                    ok = require(!refused,
                                 "gov-b: oversized device-only growth refused against host budget on transport-less IGPU") && ok;
                }
                // N1: compatibility probe does not inflate granted counter.
                const uint64_t grants_before = sctx.host->state().value.granted;
                ok = require(api->cache_make_room(nullptr, &sctx.settings, &sctx.services, 16 * MiB, 0),
                             "gov-b (N1): compatibility probe succeeded") && ok;
                const auto st_after = sctx.host->state();
                ok = require(st_after && st_after.value.granted == grants_before,
                             "gov-b (N1): compatibility probe does not inflate granted counter") && ok;
            }
            // Discrete GPU control without transport: device-only growth is NOT charged to host budget.
            {
                llama_ssd_context sctx(*opts);
                ggml_backend_ptr b(ggml_backend_dev_init(&discrete_no_transport.device, nullptr));
                sctx.attach_backend(b.get(), LLAMA_SPLIT_MODE_NONE);
                ok = require(!sctx.services.device_shares_host_memory && !sctx.services.gpu_transport,
                             "gov-b control: transport-less discrete GPU does not set device_shares_host_memory") && ok;
                ok = require(api->cache_make_room(nullptr, &sctx.settings, &sctx.services, 0, 0),
                             "gov-b control: configured host budget for discrete GPU") && ok;
                const auto st = sctx.host->state();
                ok = require(st && st.value.configured && !st.value.unified,
                             "gov-b control: host client configured as non-unified for discrete GPU") && ok;
                const auto dram = sctx.host->dram_bytes(0, oversized_device_bytes);
                ok = require(dram && dram.value == 0,
                             "gov-b control: discrete GPU prices device-only growth at 0 in host DRAM") && ok;
                auto admitted = sctx.host->try_take_free(0, oversized_device_bytes, ssd::host::requester::gpu_tier);
                ok = require(bool(admitted), "gov-b control: discrete GPU device-only growth admitted at 0 host cost") && ok;
            }
        }
    }

    // Shared streaming fake GPU helper for gov-c..gov-g.
    struct gov_streaming_gpu : fake_fit_gpu {
        int ordinal = 0;
        bool unified_flag = false;
        bool has_host_buft_flag = false;
        bool has_split_buft_flag = false;
        bool fail_empty_stream_use = true;
        std::atomic<int> stream_use_calls{ 0 };
        std::atomic<int> stream_use_empty_failures{ 0 };
        std::atomic<int> stream_plan_nonempty_calls{ 0 };
        std::function<void(size_t & free_bytes)> on_memory_query;
        std::function<bool(const ggml_tensor * op)> on_supports_op;
        std::function<bool(const ggml_tensor * op)> on_offload_op;
        std::function<bool(size_t size)> on_alloc_buffer;
        std::function<bool(size_t bytes)> on_set_committed;
        ggml_backend_buffer_type pin_buft{};
        ggml_backend_buffer_type split_buft{};

        struct async_compute_ctrl {
            std::mutex mtx;
            std::condition_variable cv;
            bool armed = false;
            bool worker_started = false;
            bool sync_joining = false;
            bool release_worker = false;
            std::function<void()> on_worker_resume;
        };
        async_compute_ctrl * async_ctrl = nullptr;

        struct async_backend_state {
            gov_streaming_gpu * owner = nullptr;
            ggml_backend_t inner = nullptr;
            std::mutex work_mtx;
            std::thread worker;
            ggml_status last_status = GGML_STATUS_SUCCESS;

            void join_worker(bool notify_sync) {
                std::thread t;
                {
                    std::lock_guard<std::mutex> lk(work_mtx);
                    t = std::move(worker);
                }
                if (t.joinable()) {
                    if (notify_sync && owner->async_ctrl) {
                        std::lock_guard<std::mutex> lk(owner->async_ctrl->mtx);
                        owner->async_ctrl->sync_joining = true;
                        owner->async_ctrl->cv.notify_all();
                    }
                    t.join();
                }
            }
        };
        static const char * async_get_name(ggml_backend_t b) {
            auto * st = static_cast<async_backend_state *>(b->context);
            return st->owner->name.c_str();
        }
        static void async_free(ggml_backend_t b) {
            auto * st = static_cast<async_backend_state *>(b->context);
            st->join_worker(/*notify_sync=*/false);
            ggml_backend_free(st->inner);
            delete st;
            delete b;
        }
        static void async_synchronize(ggml_backend_t b) {
            auto * st = static_cast<async_backend_state *>(b->context);
            st->join_worker(/*notify_sync=*/true);
            ggml_backend_synchronize(st->inner);
        }
        static enum ggml_status async_graph_compute(ggml_backend_t b, struct ggml_cgraph * cgraph) {
            auto * st = static_cast<async_backend_state *>(b->context);
            st->join_worker(/*notify_sync=*/false);
            auto * ctrl = st->owner->async_ctrl;
            bool run_async = false;
            if (ctrl) {
                std::lock_guard<std::mutex> lk(ctrl->mtx);
                if (ctrl->armed) {
                    ctrl->armed = false;
                    run_async = true;
                }
            }
            if (!run_async) {
                return ggml_backend_graph_compute(st->inner, cgraph);
            }
            std::lock_guard<std::mutex> lk(st->work_mtx);
            st->worker = std::thread([st, ctrl, cgraph]() {
                {
                    std::unique_lock<std::mutex> clk(ctrl->mtx);
                    ctrl->worker_started = true;
                    ctrl->cv.notify_all();
                    ctrl->cv.wait(clk, [&]() { return ctrl->release_worker; });
                }
                if (ctrl->on_worker_resume) {
                    ctrl->on_worker_resume();
                }
                st->last_status = ggml_backend_graph_compute(st->inner, cgraph);
            });
            return GGML_STATUS_SUCCESS;
        }
        static ggml_backend_t dev_init_backend_hook(ggml_backend_dev_t dev, const char * params) {
            auto * self = static_cast<gov_streaming_gpu *>(dev->context);
            if (!self->async_ctrl) {
                return fake_fit_gpu::dev_init_backend(dev, params);
            }
            ggml_backend_t inner = ggml_backend_cpu_init();
            if (!inner) { return nullptr; }
            auto * st = new async_backend_state();
            st->owner = self;
            st->inner = inner;
            auto * b = new ggml_backend{};
            b->guid = inner->guid;
            b->device = dev;
            b->context = st;
            b->iface.get_name = async_get_name;
            b->iface.free = async_free;
            b->iface.synchronize = async_synchronize;
            b->iface.graph_compute = async_graph_compute;
            return b;
        }
        static ggml_backend_buffer_type_t dev_get_host_buft_hook(ggml_backend_dev_t dev) {
            auto * self = static_cast<gov_streaming_gpu *>(dev->context);
            return self->has_host_buft_flag ? &self->pin_buft : nullptr;
        }

        struct dummy_transport_state {
            gov_streaming_gpu * owner = nullptr;
            std::vector<ssd::gpu::stream_item> items;
        };
        static gov_streaming_gpu *& active_owner() {
            static gov_streaming_gpu * p = nullptr;
            return p;
        }
        static void * transport_create(const ssd::runtime_services *, int, char *, size_t) noexcept {
            auto * st = new (std::nothrow) dummy_transport_state();
            if (st) { st->owner = active_owner(); }
            return st;
        }
        static void transport_quiesce(void *) noexcept {}
        static void transport_destroy(void * ptr) noexcept {
            delete static_cast<dummy_transport_state *>(ptr);
        }
        static bool transport_stream_plan(
                void * ptr, const ssd::gpu::stream_item * items, size_t n, uint64_t, uint64_t, void *) noexcept {
            auto * st = static_cast<dummy_transport_state *>(ptr);
            if (n > 0 && st->owner) {
                st->owner->stream_plan_nonempty_calls.fetch_add(1, std::memory_order_relaxed);
            }
            st->items.assign(items, items + n);
            return true;
        }
        static bool transport_stream_use(void * ptr, size_t idx, void *, bool * ahead) noexcept {
            auto * st = static_cast<dummy_transport_state *>(ptr);
            if (st->owner) { st->owner->stream_use_calls.fetch_add(1, std::memory_order_relaxed); }
            if (idx >= st->items.size()) {
                if (st->owner) { st->owner->stream_use_empty_failures.fetch_add(1, std::memory_order_relaxed); }
                return false;
            }
            const auto & item = st->items[idx];
            if (item.device && item.host && item.bytes > 0) {
                std::memcpy(item.device, item.host, item.bytes);
            }
            if (ahead) { *ahead = false; }
            return true;
        }
        static bool transport_stream_release(void *, size_t, void *) noexcept { return true; }
        static bool transport_stream_files(void *, const ssd::gpu::stream_file *, size_t) noexcept { return true; }

        static bool provider_is_unified(int) {
            return active_owner() ? active_owner()->unified_flag : false;
        }
        static int provider_ordinal(ggml_backend_t b) {
            if (!b || !b->device || !b->device->context) { return -1; }
            return static_cast<gov_streaming_gpu *>(b->device->context)->ordinal;
        }
        static bool provider_attach_services(ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept {
            return true;
        }
        static void * provider_stream(ggml_backend_t) { return nullptr; }
        static const ssd::gpu::provider_v1 * get_provider() {
            static const ssd::gpu::transport_v2 t = []() {
                ssd::gpu::transport_v2 x = {};
                x.version               = 3;
                x.size                  = sizeof(x);
                x.runtime_services_size = sizeof(ssd::runtime_services);
                x.create                = transport_create;
                x.quiesce               = transport_quiesce;
                x.destroy               = transport_destroy;
                x.stream_plan           = transport_stream_plan;
                x.stream_use            = transport_stream_use;
                x.stream_release        = transport_stream_release;
                x.stream_files          = transport_stream_files;
                return x;
            }();
            static const ssd_vram_tier_api api = {};
            static const ssd_vram_residency_api res = {};
            static const ssd_vram_prefill_api pre = {};
            static const ssd::gpu::settings_api set = {};
            static const ssd::gpu::provider_v1 p = []() {
                ssd::gpu::provider_v1 x = {};
                x.version           = 2;
                x.size              = sizeof(x);
                x.api               = &api;
                x.residency         = &res;
                x.prefill           = &pre;
                x.settings          = &set;
                x.transport         = &t;
                x.device_is_unified = provider_is_unified;
                x.device_ordinal    = provider_ordinal;
                x.attach_services   = provider_attach_services;
                x.stream            = provider_stream;
                return x;
            }();
            return &p;
        }
        static const char * buft_name(ggml_backend_buffer_type_t b) {
            return static_cast<gov_streaming_gpu *>(b->device->context)->name.c_str();
        }
        static const char * growable_buft_name(ggml_backend_buffer_type_t b) {
            return static_cast<gov_streaming_gpu *>(b->device->context)->growable_name.c_str();
        }
        static const char * split_buft_name(ggml_backend_buffer_type_t b) {
            return static_cast<gov_streaming_gpu *>(b->device->context)->split_name.c_str();
        }
        static ggml_backend_buffer_type_t split_buffer_type_hook(int, const float *) {
            auto * self = active_owner();
            return (self && self->has_split_buft_flag) ? &self->split_buft : nullptr;
        }
        static bool dev_supports_buft_hook(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
            auto * self = static_cast<gov_streaming_gpu *>(dev->context);
            return fake_fit_gpu::dev_supports_buft(dev, b) ||
                   (self->has_split_buft_flag && b == &self->split_buft);
        }
        static void dev_memory_hook(ggml_backend_dev_t dev, size_t * free, size_t * total) {
            auto * self = static_cast<gov_streaming_gpu *>(dev->context);
            *free  = self->free_vram;
            *total = self->total_vram;
            if (self->on_memory_query) {
                self->on_memory_query(*free);
            }
        }
        static bool dev_shares_host_memory(ggml_backend_dev_t dev) {
            return dev && dev->context && static_cast<gov_streaming_gpu *>(dev->context)->unified_flag;
        }
        static bool gov_set_committed(ggml_backend_buffer_t buf, size_t bytes) {
            if (buf && buf->buft && buf->buft->device && buf->buft->device->context) {
                auto * self = static_cast<gov_streaming_gpu *>(buf->buft->device->context);
                if (self->on_set_committed && !self->on_set_committed(bytes)) {
                    return false;
                }
            }
            return fake_fit_gpu::set_committed(buf, bytes);
        }
        static void * gov_proc_address(ggml_backend_reg_t reg, const char * proc) {
            if (std::strcmp(proc, "ggml_backend_ssd_provider_v1") == 0) {
                return reinterpret_cast<void *>(&get_provider);
            }
            if (std::strcmp(proc, "ggml_backend_ssd_dev_shares_host_memory") == 0) {
                return reinterpret_cast<void *>(&dev_shares_host_memory);
            }
            if (std::strcmp(proc, "ggml_backend_buffer_set_committed") == 0) {
                return reinterpret_cast<void *>(&gov_set_committed);
            }
            if (std::strcmp(proc, "ggml_backend_split_buffer_type") == 0) {
                auto * self = active_owner();
                return (self && self->has_split_buft_flag)
                    ? reinterpret_cast<void *>(&split_buffer_type_hook)
                    : nullptr;
            }
            return fake_fit_gpu::reg_get_proc_address(reg, proc);
        }
        static bool dev_supports_op_hook(ggml_backend_dev_t dev, const ggml_tensor * op) {
            auto * self = static_cast<gov_streaming_gpu *>(dev->context);
            if (self->on_supports_op) {
                return self->on_supports_op(op);
            }
            return fake_fit_gpu::dev_supports_op(dev, op);
        }
        static bool dev_offload_op_hook(ggml_backend_dev_t dev, const ggml_tensor * op) {
            auto * self = static_cast<gov_streaming_gpu *>(dev->context);
            if (self->on_offload_op) {
                return self->on_offload_op(op);
            }
            return fake_fit_gpu::dev_offload_op(dev, op);
        }
        static ggml_backend_buffer_t buft_alloc_hook(ggml_backend_buffer_type_t b, size_t size) {
            auto * self = static_cast<gov_streaming_gpu *>(b->device->context);
            if (self && self->on_alloc_buffer && !self->on_alloc_buffer(size)) {
                return nullptr;
            }
            return ggml_backend_cpu_buffer_type()->iface.alloc_buffer(b, size);
        }
        std::string growable_name;
        std::string split_name;
        gov_streaming_gpu(std::string dev_name_in, bool is_unified, size_t free_bytes, size_t total_bytes, bool has_host_buft = false, bool has_split_buft = false)
            : fake_fit_gpu(std::move(dev_name_in), GGML_BACKEND_DEVICE_TYPE_GPU, free_bytes, total_bytes),
              unified_flag(is_unified),
              has_host_buft_flag(has_host_buft),
              has_split_buft_flag(has_split_buft),
              growable_name(name + "_Growable"),
              split_name(name + "_Split") {
            buft.iface.get_name             = buft_name;
            buft.iface.alloc_buffer         = buft_alloc_hook;
            growable_buft.iface.get_name    = growable_buft_name;
            split_buft                      = buft;
            split_buft.iface.get_name       = split_buft_name;
            pin_buft                        = *ggml_backend_cpu_buffer_type();
            reg.iface.get_proc_address      = gov_proc_address;
            device.iface.get_memory         = dev_memory_hook;
            device.iface.supports_buft      = dev_supports_buft_hook;
            device.iface.supports_op        = dev_supports_op_hook;
            device.iface.offload_op         = dev_offload_op_hook;
            device.iface.init_backend       = dev_init_backend_hook;
            device.iface.get_host_buffer_type = dev_get_host_buft_hook;
            active_owner() = this;
        }
    };

    auto make_dense_gguf = [](llm_arch arch = LLM_ARCH_LLAMA) {
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(arch, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(arch));
        if (arch == LLM_ARCH_MUSE_GLIMMER) {
            ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, uint32_t(128));
            ms.add_kv(LLM_KV_LOGIT_SCALE, 1.0f);
        }
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(512));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
        return gguf;
    };

    char err[256] = {};
    std::string spill_json = "[\"" + directory.u8string() + "\"]";
    llama_ssd_override base_ovs[] = {
        { "kv.spill_directory", spill_json.c_str() },
    };
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, base_ovs, 1, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    ok = require(opts != nullptr, "gov: created SSD options for dense governance tests") && ok;

    // --- gov-c (F6): CPU split followed by streamed GPU weights under host pressure ---
    if (opts) {
        // Discrete streaming GPU with 0 free VRAM so all GPU layers stream via stream ring;
        // layer 0 stays on CPU (n_gpu_layers = 4 out of 5 => layer 0 CPU, layers 1..3 + output GPU)
        // so every decode graph executes a CPU split followed by streamed GPU weight splits!
        gov_streaming_gpu sgpu("FakeGovStreamF6", /*is_unified=*/false, 512 * 1024, 256 * MiB);
        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 4; // layer 0 on CPU, layers 1..3 + output on GPU
        mp.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-c: model loaded with CPU layer 0 and streamed GPU layers 1..3") && ok;

        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "gov-c: SSD context created for mixed CPU + streamed GPU graph") && ok;
            if (ctx) {
                // First pass at 1 thread, then grow thread count (growing CPU scratch via
                // ggml_backend_sched_reserve_cpu_work at the safe boundary) and decode again.
                llama_token t1[4] = { 1, 2, 3, 4 };
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(t1, 4)) == 0 &&
                             sgpu.stream_use_calls.load(std::memory_order_acquire) > 0 &&
                             sgpu.stream_use_empty_failures.load(std::memory_order_acquire) == 0,
                             "gov-c: initial CPU split + streamed GPU weights decode succeeded") && ok;

                llama_set_n_threads(ctx.get(), 4, 4);
                const int uses_before = sgpu.stream_use_calls.load(std::memory_order_acquire);
                llama_token t2[4] = { 5, 6, 7, 8 };
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(t2, 4)) == 0 &&
                             sgpu.stream_use_calls.load(std::memory_order_acquire) > uses_before &&
                             sgpu.stream_use_empty_failures.load(std::memory_order_acquire) == 0,
                             "gov-c: subsequent decode with grown CPU threads reserved scratch safely before streamed splits") && ok;
            }
        }
    }

    // --- gov-c-grown (F6): Dense reclaim on early CPU split of a GROWN graph with another CPU split remaining ---
    // Build a 4-layer dense model with Q4_K FFN weights (n_embd=256, n_ff=256), placing layer 0 and
    // layer 2 on CPU (2 separate CPU splits with non-zero cplan.work_size) and layers 1 and 3 held on
    // a unified streaming GPU. Attach a deep backend sampler chain so the graph genuinely exceeds
    // max_nodes (1024) and ggml_graph_grow() allocates extra slabs in ctx_compute. Raising a 1 TiB
    // host reserve and growing threads 1 -> 16 triggers give_dense_layers() synchronously inside CPU
    // split 0's host->take() while CPU split 1 is still pending in ggml_backend_sched_reserve_cpu_work();
    // deferred invalidation must keep gf_res_prev's extra slabs alive until traversal exits, then rebuild cleanly.
    {
        gov_streaming_gpu sgpu("FakeGovStreamF6Grown", /*is_unified=*/true, 64 * MiB, 256 * MiB);
        gguf_context_ptr gguf_q4k(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_LLAMA, gguf_q4k.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(512));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(256));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

        const auto q4k_path = directory / "dense-f6-grown-q4k.gguf";
        {
            constexpr uint32_t n_embd = 256, n_ff = 256, n_vocab = 64, n_layer = 4;
            std::unique_ptr<ggml_context, decltype(&ggml_free)> w(
                ggml_init({ size_t(32) << 20, nullptr, false }), ggml_free);
            auto add1 = [&](const std::string & nm, int64_t ne0) {
                auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
                ggml_set_name(t, nm.c_str());
                std::fill_n(static_cast<float *>(t->data), ne0, 1.0f);
                gguf_add_tensor(gguf_q4k.get(), t);
            };
            auto add2 = [&](const std::string & nm, int64_t ne0, int64_t ne1, ggml_type tp) {
                auto * t = ggml_new_tensor_2d(w.get(), tp, ne0, ne1);
                ggml_set_name(t, nm.c_str());
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(gguf_q4k.get(), t);
            };
            add2("token_embd.weight", n_embd, n_vocab, GGML_TYPE_F32);
            add1("output_norm.weight", n_embd);
            add2("output.weight", n_embd, n_vocab, GGML_TYPE_F32);
            for (uint32_t il = 0; il < n_layer; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                add1(p + "attn_norm.weight", n_embd);
                add1(p + "ffn_norm.weight", n_embd);
                add2(p + "attn_q.weight", n_embd, n_embd, GGML_TYPE_F32);
                add2(p + "attn_k.weight", n_embd, n_embd, GGML_TYPE_F32);
                add2(p + "attn_v.weight", n_embd, n_embd, GGML_TYPE_F32);
                add2(p + "attn_output.weight", n_embd, n_embd, GGML_TYPE_F32);
                add2(p + "ffn_gate.weight", n_embd, n_ff, GGML_TYPE_Q4_K);
                add2(p + "ffn_up.weight", n_embd, n_ff, GGML_TYPE_Q4_K);
                add2(p + "ffn_down.weight", n_ff, n_embd, GGML_TYPE_Q4_K);
            }
            ok = require(gguf_write_to_file(gguf_q4k.get(), q4k_path.string().c_str(), false),
                         "gov-c-grown: wrote 4-layer Q4_K dense GGUF") && ok;
        }

        char gerr[256] = {};
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> plain_opts(
            llama_ssd_options_create(nullptr, nullptr, 0, nullptr, gerr, sizeof(gerr)),
            llama_ssd_options_free);

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes    = true;
        // Put blk.0.ffn_down and blk.2.ffn_down on CPU -> 2 disjoint Q4_K CPU splits separated by
        // GPU-homed layers 1 and 3.
        const llama_model_tensor_buft_override cpu_ovs[] = {
            { "blk\\.(0|2)\\.ffn_down\\.weight", ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr },
        };
        mp.tensor_buft_overrides = cpu_ovs;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(q4k_path.string().c_str(), mp), llama_model_free);
        ok = require(model != nullptr && plain_opts != nullptr &&
                     model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-c-grown: loaded 4-layer Q4_K model with 2 CPU splits + unified GPU dense_homes") && ok;
        if (model && plain_opts) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = plain_opts.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr && model->dense_homes()->held_bytes() > 0,
                         "gov-c-grown: context initialized with unified dense layers held") && ok;
            if (ctx) {
                // Attach a backend sampler chain with 1200 temp stages + greedy so gf->n_nodes
                // exceeds max_nodes (1024) and forces ggml_graph_grow() onto extra slabs.
                std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> smpl(
                    llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
                for (int i = 0; i < 1200; ++i) {
                    llama_sampler_chain_add(smpl.get(), llama_sampler_init_temp(0.999f));
                }
                llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());
                ok = require(llama_set_sampler(ctx.get(), 0, smpl.get()),
                             "gov-c-grown: attached backend sampler chain to grow graph beyond max_nodes") && ok;

                auto run_tok = [&](llama_token tok, llama_pos pos) -> int {
                    llama_batch batch = llama_batch_init(1, 0, 1);
                    batch.token[0]     = tok;
                    batch.pos[0]       = pos;
                    batch.n_seq_id[0]  = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0]    = 1;
                    batch.n_tokens     = 1;
                    const int rc = llama_decode(ctx.get(), batch);
                    llama_batch_free(batch);
                    return rc;
                };
                // First pass builds and caches the grown graph (>1024 nodes -> extra slabs).
                ok = require(run_tok(1, 0) == 0, "gov-c-grown: initial grown graph decoded at 1 thread") && ok;
                auto * prev = ctx->get_gf_res_prev();
                ok = require(prev != nullptr && prev->get_gf() != nullptr && prev->get_ctx() != nullptr &&
                             ggml_graph_n_nodes(prev->get_gf()) > prev->get_max_nodes() &&
                             ggml_get_total_mem_size(prev->get_ctx()) > ggml_get_mem_size(prev->get_ctx()),
                             "gov-c-grown: cached graph genuinely grew onto extra slabs in ctx_compute") && ok;

                // Raise host pressure on the shared unified arbiter so growing threads 1 -> 16
                // triggers give_dense_layers() inside CPU split 0 while CPU split 1 is still pending.
                {
                    llama_ssd_context pressure_peer(*plain_opts);
                    ssd::host::client_config pcfg;
                    pcfg.unified       = true;
                    pcfg.reserve_bytes = 1024ull << 30;
                    ok = require(bool(pressure_peer.host->configure(pcfg)),
                                 "gov-c-grown: configured 1 TiB host-pressure peer") && ok;

                    llama_set_n_threads(ctx.get(), 16, 16);
                    const int uses_before = sgpu.stream_use_calls.load(std::memory_order_acquire);
                    ok = require(run_tok(2, 1) == 0 && model->dense_homes()->held_bytes() == 0 &&
                                 sgpu.stream_use_calls.load(std::memory_order_acquire) > uses_before &&
                                 sgpu.stream_use_empty_failures.load(std::memory_order_acquire) == 0,
                                 "gov-c-grown (F6): early-split dense reclaim deferred reset until traversal exited and rebuilt cleanly") && ok;
                }
                llama_set_sampler(ctx.get(), 0, nullptr);
                llama_set_n_threads(ctx.get(), 1, 1);
            }
        }
    }

    // --- gov-d (F7): Two live contexts sharing one llama_model with llama_dense_homes ---
    if (opts) {
        gov_streaming_gpu sgpu("FakeGovStreamF7", /*is_unified=*/false, 64 * MiB, 256 * MiB);
        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-d: model loaded with dense_homes for multi-context test") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_a(
                llama_init_from_model(model.get(), cp), llama_free);
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_b(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx_a != nullptr && ctx_b != nullptr &&
                         model->dense_homes()->held_bytes() > 0 &&
                         model->dense_homes()->consumer_count() == 2,
                         "gov-d: both contexts attached while dense_homes holds GPU weights") && ok;
            if (ctx_a && ctx_b) {
                llama_token toks[4] = { 1, 2, 3, 4 };
                ok = require(llama_decode(ctx_b.get(), llama_batch_get_one(toks, 4)) == 0,
                             "gov-d: context B initial decode succeeded with GPU-held weights") && ok;

                // Destroy context A while context B stays alive!
                ctx_a.reset();
                ok = require(model->dense_homes()->held_bytes() > 0 &&
                             model->dense_homes()->consumer_count() == 1,
                             "gov-d: destroying context A preserved held weights for surviving context B") && ok;

                // Same-shape decode on surviving context B must succeed cleanly.
                llama_token toks2[4] = { 5, 6, 7, 8 };
                ok = require(llama_decode(ctx_b.get(), llama_batch_get_one(toks2, 4)) == 0,
                             "gov-d: context B continued decoding cleanly after context A teardown") && ok;

                // Simulate peer eviction mutating dense_homes while B holds a cached graph:
                // scoped_mutate invalidates B and dense_homes_gen prevents stale GPU reuse!
                {
                    llama_dense_homes::scoped_mutate guard(model->dense_homes(), 0);
                    ok = require(model->dense_homes()->give_back(SIZE_MAX) > 0 &&
                                 model->dense_homes()->held_bytes() == 0,
                                 "gov-d: evicted dense_homes while context B remained live") && ok;
                }
                const int uses_before = sgpu.stream_use_calls.load(std::memory_order_acquire);
                llama_token toks3[4] = { 9, 10, 11, 12 };
                ok = require(llama_decode(ctx_b.get(), llama_batch_get_one(toks3, 4)) == 0 &&
                             sgpu.stream_use_calls.load(std::memory_order_acquire) > uses_before &&
                             sgpu.stream_use_empty_failures.load(std::memory_order_acquire) == 0,
                             "gov-d: context B invalidated cached graph via dense_homes_gen and streamed cleanly") && ok;

                // Destroying the last consumer frees all held/pinned copies.
                ctx_b.reset();
                ok = require(model->dense_homes()->consumer_count() == 0 &&
                             model->dense_homes()->held_bytes() == 0 &&
                             model->dense_homes()->pinned_bytes() == 0,
                             "gov-d: destroying last context freed all dense_homes copies") && ok;
            }
        }
    }

    // --- gov-d-prep & gov-d-attach (F7): Real-context preparation & late-attach interleavings ---
    if (opts) {
        gov_streaming_gpu sgpu("FakeGovStreamF7Real", /*is_unified=*/false, 64 * MiB, 256 * MiB);
        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-d-real: model loaded with dense_homes") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();

            // gov-d-prep: Pause context A inside ggml_backend_sched_split_graph (supports_op on a
            // weight-backed MUL_MAT) while peer B attempts scoped_mutate + give_back(SIZE_MAX).
            // B MUST block until A finishes preparation + compute so tensor->buffer is never freed mid-prep.
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_a(
                llama_init_from_model(model.get(), cp), llama_free);
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_b(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx_a != nullptr && ctx_b != nullptr && model->dense_homes()->held_bytes() > 0,
                         "gov-d-prep: two contexts live with held GPU weights") && ok;
            if (ctx_a && ctx_b) {
                std::mutex pmtx;
                std::condition_variable pcv;
                bool pause_armed = true;
                bool in_prep = false;
                bool release_prep = false;
                const std::thread::id main_tid = std::this_thread::get_id();

                sgpu.on_supports_op = [&](const ggml_tensor * op) -> bool {
                    if (std::this_thread::get_id() != main_tid &&
                            op && op->op == GGML_OP_MUL_MAT && op->src[0] && op->src[0]->buffer) {
                        std::unique_lock<std::mutex> lk(pmtx);
                        if (pause_armed) {
                            pause_armed = false;
                            in_prep = true;
                            pcv.notify_all();
                            pcv.wait(lk, [&]() { return release_prep; });
                        }
                    }
                    return fake_fit_gpu::dev_supports_op(&sgpu.device, op);
                };

                std::atomic<int> rc_a{ -1 };
                std::thread thread_a([&]() {
                    llama_token toks[4] = { 1, 2, 3, 4 };
                    rc_a.store(llama_decode(ctx_a.get(), llama_batch_get_one(toks, 4)), std::memory_order_release);
                });
                {
                    std::unique_lock<std::mutex> lk(pmtx);
                    pcv.wait(lk, [&]() { return in_prep; });
                }

                std::atomic<bool> b_mutated{ false };
                std::thread thread_b([&]() {
                    llama_dense_homes::scoped_mutate guard(model->dense_homes(), 0);
                    (void) model->dense_homes()->give_back(SIZE_MAX);
                    b_mutated.store(true, std::memory_order_release);
                });

                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                ok = require(!b_mutated.load(std::memory_order_acquire) && model->dense_homes()->held_bytes() > 0,
                             "gov-d-prep (F7): peer mutator blocked while context A was paused mid-preparation") && ok;

                {
                    std::lock_guard<std::mutex> lk(pmtx);
                    release_prep = true;
                    pcv.notify_all();
                }
                thread_a.join();
                thread_b.join();
                sgpu.on_supports_op = nullptr;
                ok = require(rc_a.load() == 0 && b_mutated.load() && model->dense_homes()->held_bytes() == 0,
                             "gov-d-prep (F7): context A finished cleanly, then peer B evicted held weights") && ok;

                // Subsequent decode on A rebuilds and streams cleanly.
                llama_token toks2[4] = { 5, 6, 7, 8 };
                ok = require(llama_decode(ctx_a.get(), llama_batch_get_one(toks2, 4)) == 0,
                             "gov-d-prep (F7): context A decoded cleanly after peer eviction") && ok;
            }
            ctx_b.reset();
            ctx_a.reset();

            // gov-d-attach: Real asynchronous GPU backend with outstanding device work.
            // Sole consumer A submits a no-logits batch (n_outputs == 0, so decode() does NOT
            // synchronize for output readback). async_graph_compute returns GGML_STATUS_SUCCESS
            // immediately while its background worker is still paused mid-kernel. While the
            // worker is in flight, a brand-new peer context C attaches (consumer_count 1 -> 2)
            // and attempts scoped_mutate + give_back(SIZE_MAX). graph_compute() MUST drain the
            // async backend via ggml_backend_sched_synchronize() BEFORE releasing scoped_use so
            // C cannot free held weights while A's GPU worker still executes.
            gov_streaming_gpu::async_compute_ctrl actrl;
            sgpu.async_ctrl = &actrl;

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_solo(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx_solo != nullptr && model->dense_homes()->consumer_count() == 1 &&
                         model->dense_homes()->held_bytes() > 0,
                         "gov-d-attach: sole context A initialized on async GPU backend with held weights") && ok;
            if (ctx_solo) {
                std::atomic<size_t> worker_observed_held{ 0 };
                actrl.on_worker_resume = [&]() {
                    worker_observed_held.store(model->dense_homes()->held_bytes(), std::memory_order_release);
                };
                {
                    std::lock_guard<std::mutex> lk(actrl.mtx);
                    actrl.armed = true;
                }
                std::atomic<int> rc_solo{ -1 };
                std::thread t_solo([&]() {
                    llama_batch b = llama_batch_init(4, 0, 1);
                    b.n_tokens = 4;
                    for (int32_t i = 0; i < 4; ++i) {
                        b.token[i]     = llama_token(i + 1);
                        b.pos[i]       = i;
                        b.n_seq_id[i]  = 1;
                        b.seq_id[i][0] = 0;
                        b.logits[i]    = 0; // no output readback -> only graph_compute() drains async work!
                    }
                    rc_solo.store(llama_decode(ctx_solo.get(), b), std::memory_order_release);
                    llama_batch_free(b);
                });
                {
                    std::unique_lock<std::mutex> lk(actrl.mtx);
                    actrl.cv.wait(lk, [&]() { return actrl.worker_started; });
                }

                // While async GPU work is still executing AFTER graph_compute_async returned,
                // attach brand-new peer C and try to evict dense_homes!
                std::mutex attach_mtx;
                std::condition_variable attach_cv;
                bool peer_attached_done = false;
                std::atomic<bool> peer_attached_ok{ false };
                std::atomic<bool> peer_evicted{ false };
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx_late(nullptr, llama_free);
                std::thread t_late([&]() {
                    // Use non-SSD peer context so constructor attaches immediately while A is in flight.
                    llama_context_params cp_late = cp;
                    cp_late.ssd_options = nullptr;
                    ctx_late.reset(llama_init_from_model(model.get(), cp_late));
                    peer_attached_ok.store(ctx_late != nullptr, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> lk(attach_mtx);
                        peer_attached_done = true;
                        attach_cv.notify_all();
                    }
                    llama_dense_homes::scoped_mutate guard(model->dense_homes(), 0);
                    (void) model->dense_homes()->give_back(SIZE_MAX);
                    peer_evicted.store(true, std::memory_order_release);
                });

                {
                    std::unique_lock<std::mutex> lk(attach_mtx);
                    attach_cv.wait(lk, [&]() { return peer_attached_done; });
                }
                bool sync_seen = false;
                {
                    std::unique_lock<std::mutex> lk(actrl.mtx);
                    sync_seen = actrl.cv.wait_for(lk, std::chrono::seconds(5), [&]() { return actrl.sync_joining; });
                }
                ok = require(peer_attached_ok.load(std::memory_order_acquire) &&
                             model->dense_homes()->consumer_count() == 2 &&
                             sync_seen &&
                             !peer_evicted.load(std::memory_order_acquire) &&
                             model->dense_homes()->held_bytes() > 0,
                             "gov-d-attach (F7): sole consumer drained outstanding async GPU work before late peer could free weights") && ok;

                {
                    std::lock_guard<std::mutex> lk(actrl.mtx);
                    actrl.release_worker = true;
                    actrl.cv.notify_all();
                }
                t_solo.join();
                t_late.join();
                ctx_late.reset();
                ok = require(rc_solo.load() == 0 &&
                             worker_observed_held.load(std::memory_order_acquire) > 0 &&
                             peer_evicted.load() &&
                             model->dense_homes()->held_bytes() == 0,
                             "gov-d-attach (F7): async GPU worker completed with live held weights before peer C evicted") && ok;
            }
            ctx_solo.reset();
            sgpu.async_ctrl = nullptr;
        }
    }

    // A discrete GPU reclaims pinned dense weights through reclaim_cache during lazy tap
    // admission. The graph must survive until the copy finishes, then be invalidated.
    {
        gov_streaming_gpu sgpu("FakeDenseTap", false, 512 * 1024, 256 * MiB, /*has_host_buft=*/true);
        auto gguf = make_dense_gguf(LLM_ARCH_MUSE_GLIMMER);
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[] = { &sgpu.device, nullptr };
        mp.devices = devs;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        if (!require(model && model->dense_homes(), "dense tap: loaded streaming model")) { return false; }
        // Give token 1 a nonzero residual so a cleared host buffer cannot pass the comparison.
        const float signal = 1.0f;
        ggml_backend_tensor_set(model->tok_embd, &signal, model->tok_embd->nb[1], sizeof(signal));

        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> plain_opts(
            llama_ssd_options_create(nullptr, nullptr, 0, nullptr, err, sizeof(err)), llama_ssd_options_free);
        if (!require(bool(plain_opts), "dense tap: created SSD options")) { return false; }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = cp.n_ubatch = 64;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.ssd_options = plain_opts.get();
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "dense tap: created context")) { return false; }
        llama_set_embeddings_layer_inp(ctx.get(), 1, true);
        llama_set_embeddings_layer_inp_lazy(ctx.get(), true);
        {
            llama_dense_homes::scoped_mutate guard(model->dense_homes(), 0);
            while (model->dense_homes()->pin_next()) {}
        }
        llama_token token = 1;
        if (!require(llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) == 0,
                     "dense tap: decoded token")) { return false; }
        llama_synchronize(ctx.get());
        const size_t pinned = model->dense_homes()->pinned_bytes();
        auto * tap = ctx->get_gf_res_prev()->get_layer_inp(1);
        if (!require(pinned && tap && tap->buffer && !ggml_backend_buffer_is_host(tap->buffer),
                     "dense tap: live device tap with pinned weights")) { return false; }
        std::vector<float> expected(ggml_nelements(tap));
        ggml_backend_tensor_get(tap, expected.data(), 0, ggml_nbytes(tap));
        ok = require(expected.front() != 0.0f, "dense tap: residual signal reached layer 1") && ok;
        {
            llama_ssd_context pressure_peer(*plain_opts);
            ssd::host::client_config pcfg;
            pcfg.reserve_bytes = 1024ull << 30;
            ok = require(bool(pressure_peer.host->configure(pcfg)), "dense tap: configured pressure peer") && ok;
            const float * got = llama_get_embeddings_layer_inp(ctx.get(), 1);
            ok = require(got && std::memcmp(got, expected.data(), expected.size() * sizeof(float)) == 0 &&
                         model->dense_homes()->pinned_bytes() < pinned &&
                         ctx->get_gf_res_prev()->get_layer_inp(1) == nullptr,
                         "dense tap: copied before graph reset on unpin") && ok;
        }
        ok = require(llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) == 0,
                     "dense tap: rebuilt after unpin") && ok;
    }

    // --- gov-d-overlap (F7): Concurrent pinned-layer reclaim + decode across two shared contexts ---
    if (opts) {
        // Discrete streaming GPU with pinned host buffer type and tight VRAM so layers stream
        // through pinned host copies (pinned_bytes() > 0).
        gov_streaming_gpu sgpu("FakeGovStreamF7Overlap", /*is_unified=*/false, 512 * 1024, 256 * MiB, /*has_host_buft=*/true);
        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-d-overlap: discrete streaming model with pinned host buft loaded") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_a(
                llama_init_from_model(model.get(), cp), llama_free);
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_b(
                llama_init_from_model(model.get(), cp), llama_free);
            if (ctx_a && ctx_b) {
                // Pin all streamed layers into host pinned memory so concurrent host-pressure
                // reclamation enters unpin_dense_layers() -> pinned_bytes() / unpin() on both contexts.
                llama_dense_homes::scoped_mutate g(model->dense_homes(), 0);
                while (model->dense_homes()->pin_next()) {}
            }
            ok = require(ctx_a != nullptr && ctx_b != nullptr &&
                         model->dense_homes()->pinned_bytes() > 0 &&
                         model->dense_homes()->consumer_count() == 2,
                         "gov-d-overlap: two contexts share discrete model with pinned streamed layers") && ok;
            if (ctx_a && ctx_b) {
                std::atomic<bool> start{ false };
                std::atomic<bool> ok_a{ true };
                std::atomic<bool> ok_b{ true };

                // Overlap concurrent host-pressure reclaim (entering unpin_dense_layers -> pinned_bytes()
                // + unpin()) and concurrent decode (reading generation() in graph_params() + graph build/compute).
                std::thread t_a([&]() {
                    while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
                    for (int iter = 0; iter < 6; ++iter) {
                        (void) llama_host_reserve(ctx_a.get(), 1024ull << 30);
                        llama_memory_clear(llama_get_memory(ctx_a.get()), true);
                        llama_token toks[4] = { 1, 2, 3, 4 };
                        if (llama_decode(ctx_a.get(), llama_batch_get_one(toks, 4)) != 0) {
                            ok_a.store(false, std::memory_order_release);
                            break;
                        }
                        if (iter % 2 == 0) {
                            llama_dense_homes::scoped_mutate g(model->dense_homes(), 0);
                            (void) model->dense_homes()->pin_next();
                        }
                    }
                });
                std::thread t_b([&]() {
                    while (!start.load(std::memory_order_acquire)) { std::this_thread::yield(); }
                    for (int iter = 0; iter < 6; ++iter) {
                        (void) llama_host_reserve(ctx_b.get(), 1024ull << 30);
                        llama_memory_clear(llama_get_memory(ctx_b.get()), true);
                        llama_token toks[4] = { 5, 6, 7, 8 };
                        if (llama_decode(ctx_b.get(), llama_batch_get_one(toks, 4)) != 0) {
                            ok_b.store(false, std::memory_order_release);
                            break;
                        }
                    }
                });
                start.store(true, std::memory_order_release);
                t_a.join();
                t_b.join();
                ok = require(ok_a.load() && ok_b.load(),
                             "gov-d-overlap (F7): overlapping pinned reclaim and decode across two shared contexts succeeded cleanly") && ok;
            }
        }
    }

    // --- gov-e (F8): Refused promotion after ring release followed by same-shape reuse ---
    if (opts) {
        // Unified streaming GPU starting with 512 KiB free VRAM (> 0.2 MiB compute, < keep + 1 layer) so all layers stream through the ring.
        gov_streaming_gpu sgpu("FakeGovStreamF8", /*is_unified=*/true, 512 * 1024, 256 * MiB);
        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-e: model loaded on unified streaming GPU for F8 test") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr && model->dense_homes()->held_bytes() == 0,
                         "gov-e: context initialized with all layers streamed via ring") && ok;
            if (ctx) {
                llama_token t1[4] = { 1, 2, 3, 4 };
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(t1, 4)) == 0 &&
                             sgpu.stream_use_calls.load(std::memory_order_acquire) > 0 &&
                             sgpu.stream_use_empty_failures.load(std::memory_order_acquire) == 0,
                             "gov-e: initial decode allocated stream ring and cached graph") && ok;

                // Trigger hold_dense_layers() via llama_ssd_prefill_phase(true, 1) -> fit_prefill_cells():
                // first dev_memory query sees 64 MiB free (passes pre-check and releases the stream ring),
                // second dev_memory query after ring release sees 0 free (promotion refused / planned == 0).
                int query_idx = 0;
                sgpu.on_memory_query = [&](size_t & free_out) {
                    ++query_idx;
                    free_out = (query_idx == 1) ? (64 * MiB) : 0;
                };
                ok = require(llama_ssd_prefill_phase(ctx.get(), true, 1, 1),
                             "gov-e: prefill phase invoked hold_dense_layers() with ring release + refusal") && ok;
                sgpu.on_memory_query = nullptr;
                ok = require(query_idx >= 2 && model->dense_homes()->held_bytes() == 0,
                             "gov-e: hold_dense_layers() released ring then returned refused with 0 held") && ok;

                // Immediately run same-shape decode: must NOT reuse the ringless graph; must rebuild ring!
                const int uses_before = sgpu.stream_use_calls.load(std::memory_order_acquire);
                llama_token t2[4] = { 5, 6, 7, 8 };
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(t2, 4)) == 0 &&
                             sgpu.stream_use_calls.load(std::memory_order_acquire) > uses_before &&
                             sgpu.stream_use_empty_failures.load(std::memory_order_acquire) == 0,
                             "gov-e: same-shape decode after refused promotion rebuilt stream ring cleanly") && ok;
            }
        }
    }

    // --- gov-f (F11): Failed context construction rolls back dense_homes callbacks & ownership ---
    if (opts) {
        gov_streaming_gpu sgpu("FakeGovStreamF11", /*is_unified=*/true, 64 * MiB, 256 * MiB);
        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-f: model loaded for failed-ctor rollback test") && ok;
        if (model) {
            // Trigger a post-hold placement failure inside hold_dense_layers() -> sched_reserve():
            // once dense_homes->held_bytes() > 0 (meaning attach_consumer() AND hold_dense_layers()
            // already ran!), refuse GGML_OP_SET_ROWS so reserve_with_recovery() breaks on placement
            // WITHOUT evicting dense_homes and sched_reserve() throws with consumer_count == 1 AND
            // held_bytes() > 0. Without ctor_rollback this leaves dangling callbacks & leaked GPU layers.
            bool observed_held = false;
            sgpu.on_supports_op = [&](const ggml_tensor * op) -> bool {
                if (model->dense_homes()->held_bytes() > 0) {
                    observed_held = true;
                    if (op && op->op == GGML_OP_SET_ROWS) {
                        return false;
                    }
                }
                return fake_fit_gpu::dev_supports_op(&sgpu.device, op);
            };
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> failed_ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            sgpu.on_supports_op = nullptr;
            ok = require(observed_held && failed_ctx == nullptr,
                         "gov-f: constructor reached post-hold reserve (held_bytes > 0) before throwing") && ok;
            ok = require(model->dense_homes()->consumer_count() == 0 &&
                         model->dense_homes()->held_bytes() == 0,
                         "gov-f: failed ctor rolled back consumer callbacks and released held layers") && ok;

            // Reuse the exact same llama_model: new context attaches, holds, evicts, and decodes
            // with zero dangling callbacks from the aborted first context.
            std::unique_ptr<llama_context, decltype(&llama_free)> ok_ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ok_ctx != nullptr && model->dense_homes()->consumer_count() == 1 &&
                         model->dense_homes()->held_bytes() > 0,
                         "gov-f: subsequent context on same model initialized and held dense layers cleanly") && ok;
            if (ok_ctx) {
                {
                    llama_dense_homes::scoped_mutate guard(model->dense_homes(), 0);
                    (void) model->dense_homes()->give_back(SIZE_MAX);
                }
                llama_token toks[4] = { 1, 2, 3, 4 };
                ok = require(llama_decode(ok_ctx.get(), llama_batch_get_one(toks, 4)) == 0,
                             "gov-f: subsequent context survived dense_homes mutation and decoded cleanly") && ok;
            }
        }
    }

    // --- gov-g (F9): Mixed non-SSD + SSD contexts sharing one model on unified GPU ---
    if (opts) {
        gov_streaming_gpu sgpu("FakeGovStreamF9Mixed", /*is_unified=*/true, 64 * MiB, 256 * MiB);
        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = 999;
        mp.ssd_homes    = true;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                     "gov-g: model loaded for mixed non-SSD + SSD consumer test") && ok;
        if (model) {
            // Context A: created WITHOUT ssd_options FIRST. Must not claim publisher role.
            llama_context_params cp_plain = llama_context_default_params();
            cp_plain.n_ctx           = 256;
            cp_plain.n_batch         = 64;
            cp_plain.n_ubatch        = 64;
            cp_plain.n_threads       = 1;
            cp_plain.n_threads_batch = 1;
            cp_plain.ssd_options     = nullptr;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_plain(
                llama_init_from_model(model.get(), cp_plain), llama_free);
            ok = require(ctx_plain != nullptr && model->dense_homes()->consumer_count() == 1,
                         "gov-g: non-SSD context A attached first") && ok;

            // Context B: created WITH ssd_options SECOND. Must become publisher and publish held
            // unified bytes into the process arbiter!
            llama_context_params cp_ssd = cp_plain;
            cp_ssd.ssd_options = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_ssd(
                llama_init_from_model(model.get(), cp_ssd), llama_free);
            ok = require(ctx_ssd != nullptr && model->dense_homes()->consumer_count() == 2 &&
                         model->dense_homes()->held_unified_bytes() > 0,
                         "gov-g: SSD context B attached second and held unified dense layers") && ok;
            if (ctx_plain && ctx_ssd) {
                // Verify peer host client sees exact unified accounting from B via all_device_held.
                const uint64_t held_before = uint64_t(model->dense_homes()->held_unified_bytes());
                llama_ssd_context peer(*opts);
                ssd::host::client_config pcfg;
                pcfg.unified = true;
                const auto pconf = peer.host->configure(pcfg);
                const auto st_before = pconf ? peer.host->state() : decltype(peer.host->state()){};
                ok = require(bool(pconf) && bool(st_before) &&
                             st_before.value.all_device_held >= held_before,
                             "gov-g: peer unified host client observed B's held_unified_bytes in all_device_held") && ok;
                // Tear down sole SSD context B while non-SSD context A stays alive: unified copies
                // must be freed while B still holds publisher debit so no unaccounted unified holds remain.
                ctx_ssd.reset();
                const auto st_after = pconf ? peer.host->state() : decltype(peer.host->state()){};
                ok = require(model->dense_homes()->consumer_count() == 1 &&
                             model->dense_homes()->held_unified_bytes() == 0 &&
                             bool(st_after) && st_after.value.all_device_held == 0,
                             "gov-g: tearing down sole SSD publisher freed unified copies and cleared all_device_held") && ok;

                // Non-SSD context A continues decoding cleanly from host buffers.
                llama_token toks[4] = { 1, 2, 3, 4 };
                ok = require(llama_decode(ctx_plain.get(), llama_batch_get_one(toks, 4)) == 0,
                             "gov-g: surviving non-SSD context A decoded cleanly after SSD peer detached") && ok;
            }
        }
    }

    // --- gov-h: Partial-offload Dense SSD with a host ACCEL (BLAS-like min_batch=32) backend ---
    // Reproduces macOS Apple Accelerate BLAS + partial GPU offload on every OS: CPU layers 0..1
    // may run via GPU op_offload at bs=1 while the ACCEL backend claims their host-mapped MUL_MATs
    // at bs>=32. record_decode_gpu_nodes() must NOT treat host-assigned layers moving to ACCEL/CPU
    // as a GPU fallback, while still refusing genuine GPU-layer fallback on GPU-assigned layers 2..3.
    if (opts) {
        struct mock_blas_accel {
            std::string name = "FakeGovBLAS";
            ggml_backend_dev_t cpu_dev = nullptr;
            ggml_backend_reg_t cpu_reg = nullptr;
            ggml_backend_reg reg{};
            ggml_backend_device device{};
            std::atomic<int> mul_mat_supported_hits{ 0 };

            static mock_blas_accel * from_dev(ggml_backend_dev_t d) { return static_cast<mock_blas_accel *>(d->context); }
            static mock_blas_accel * from_reg(ggml_backend_reg_t r) { return static_cast<mock_blas_accel *>(r->context); }
            static const char * dev_name(ggml_backend_dev_t d) { return from_dev(d)->name.c_str(); }
            static const char * dev_desc(ggml_backend_dev_t d) { return from_dev(d)->name.c_str(); }
            static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
            static void dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = 0; *total = 0; }
            static void dev_props(ggml_backend_dev_t d, ggml_backend_dev_props * p) {
                *p = {};
                p->name = dev_name(d);
                p->description = dev_desc(d);
                p->type = dev_type(d);
            }
            static ggml_backend_t dev_init_backend(ggml_backend_dev_t d, const char *) {
                ggml_backend_t b = ggml_backend_cpu_init();
                if (b) { b->device = d; }
                return b;
            }
            static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t) {
                return ggml_backend_cpu_buffer_type();
            }
            static bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
                return ggml_backend_buft_is_host(b);
            }
            static bool dev_supports_op(ggml_backend_dev_t d, const ggml_tensor * op) {
                auto * self = from_dev(d);
                if (op->op == GGML_OP_MUL_MAT && op->ne[1] >= 32) {
                    self->mul_mat_supported_hits.fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                return false;
            }
            static size_t reg_dev_count(ggml_backend_reg_t) { return 1; }
            static ggml_backend_dev_t reg_dev_get(ggml_backend_reg_t r, size_t idx) {
                return idx == 0 ? &from_reg(r)->device : nullptr;
            }
            static const char * reg_name(ggml_backend_reg_t r) { return from_reg(r)->name.c_str(); }
            static void * reg_get_proc_address(ggml_backend_reg_t, const char *) { return nullptr; }

            mock_blas_accel() {
                cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
                reg = *cpu_reg;
                reg.iface.get_name         = reg_name;
                reg.iface.get_device_count = reg_dev_count;
                reg.iface.get_device       = reg_dev_get;
                reg.iface.get_proc_address = reg_get_proc_address;
                reg.context                = this;

                device = *cpu_dev;
                device.reg                        = &reg;
                device.context                    = this;
                device.iface.get_name             = dev_name;
                device.iface.get_description      = dev_desc;
                device.iface.get_memory           = dev_memory;
                device.iface.get_type             = dev_type;
                device.iface.get_props            = dev_props;
                device.iface.init_backend         = dev_init_backend;
                device.iface.get_buffer_type      = dev_get_buft;
                device.iface.get_host_buffer_type = nullptr;
                device.iface.supports_buft        = dev_supports_buft;
                device.iface.supports_op          = dev_supports_op;
                device.iface.offload_op           = nullptr;
                ggml_backend_register(&reg);
            }
            ~mock_blas_accel() {
                ggml_backend_unload(&reg);
            }
        };
        const bool had_native_accel = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_ACCEL) != nullptr;
        mock_blas_accel accel;

        struct non_stream_hook_gpu : fake_fit_gpu {
            std::function<bool(const ggml_tensor *)> on_supports_op;
            static bool supports_op_hook(ggml_backend_dev_t dev, const ggml_tensor * op) {
                auto * self = static_cast<non_stream_hook_gpu *>(dev->context);
                if (self->on_supports_op) {
                    return self->on_supports_op(op);
                }
                return fake_fit_gpu::dev_supports_op(dev, op);
            }
            non_stream_hook_gpu(std::string nm, size_t free_b, size_t total_b)
                : fake_fit_gpu(std::move(nm), GGML_BACKEND_DEVICE_TYPE_GPU, free_b, total_b) {
                device.iface.supports_op = supports_op_hook;
            }
        } gpu("FakeGovPartialAccelGPU", 64 * MiB, 256 * MiB);

        auto gguf = make_dense_gguf();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &gpu.device, nullptr };
        mp.devices      = devs;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu     = 0;
        mp.n_gpu_layers = 3; // layers 0..1 on CPU, layers 2..3 + output on GPU
        mp.ssd_homes    = false;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr, "gov-h: partial-offload model loaded with GPU + ACCEL + CPU") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr && (had_native_accel || accel.mul_mat_supported_hits.load(std::memory_order_relaxed) > 0),
                         "gov-h: partial-offload Dense SSD context initialized cleanly with ACCEL claiming bs>=32 host layers") && ok;
            if (ctx) {
                std::vector<llama_token> prompt32(32, 1);
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(prompt32.data(), 32)) == 0,
                             "gov-h: 32-token prompt decoded cleanly across ACCEL host layers and GPU layers") && ok;

                // Now verify a genuine GPU-layer fallback (GPU refusing MUL_MAT on GPU-assigned
                // layer 2 at bs>=32) IS caught and refused by reserve_compute_graph():
                // 1) On a splittable causal prompt, dense_prefill_refit() recovers by shrinking
                //    the active dense ubatch below 32 so layer 2 stays on GPU without CPU fallback.
                // 2) On a non-splittable (non-causal) prompt, the refusal cannot refit and fails.
                std::atomic<int> layer2_refused_hits{ 0 };
                std::atomic<int> layer2_gpu_small_hits{ 0 };
                gpu.on_supports_op = [&](const ggml_tensor * op) -> bool {
                    if (op && op->op == GGML_OP_MUL_MAT &&
                            op->name[0] != '\0' && std::strstr(op->name, "-2") != nullptr) {
                        if (op->ne[1] >= 32) {
                            layer2_refused_hits.fetch_add(1, std::memory_order_relaxed);
                            return false;
                        }
                        if (op->ne[1] > 1) {
                            layer2_gpu_small_hits.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    return fake_fit_gpu::dev_supports_op(&gpu.device, op);
                };
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                std::vector<llama_token> prompt40(40, 2);
                const int rc_refit = llama_decode(ctx.get(), llama_batch_get_one(prompt40.data(), 40));
                ok = require(rc_refit == 0 &&
                             layer2_refused_hits.load(std::memory_order_relaxed) > 0 &&
                             layer2_gpu_small_hits.load(std::memory_order_relaxed) > 0 &&
                             llama_n_ubatch(ctx.get()) == 64,
                             "gov-h: causal GPU-layer fallback at bs>=32 refused by reserve_compute_graph() and refit below 32 on GPU") && ok;

                gpu.on_supports_op = nullptr;
                llama_context_params cp_nc = cp;
                cp_nc.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx_nc(
                    llama_init_from_model(model.get(), cp_nc), llama_free);
                ok = require(ctx_nc != nullptr, "gov-h: non-causal partial-offload context initialized cleanly") && ok;
                if (ctx_nc) {
                    gpu.on_supports_op = [&](const ggml_tensor * op) -> bool {
                        if (op && op->op == GGML_OP_MUL_MAT && op->ne[1] >= 32 &&
                                op->name[0] != '\0' && std::strstr(op->name, "-2") != nullptr) {
                            return false;
                        }
                        return fake_fit_gpu::dev_supports_op(&gpu.device, op);
                    };
                    const int rc_fallback = llama_decode(ctx_nc.get(), llama_batch_get_one(prompt40.data(), 40));
                    gpu.on_supports_op = nullptr;
                    ok = require(rc_fallback != 0,
                                 "gov-h: non-splittable GPU-layer fallback to CPU/ACCEL during prompt is still refused") && ok;
                }
            }
        }
    }

    // --- gov-i: Resident Dense startup (zero throwaway ring), zero-ring full-residency + dynamic KV budget,
    //            partial-offload ring accounting (F2), peer invalidation barrier (F3), KV growth limit
    //            re-planning (F4), and fragmentation rollback guard ---
    if (opts) {
        // gov-i-1: Resident Dense startup holds layers before initial sched_reserve() so no throwaway
        // stream ring is ever planned or allocated.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI1", /*is_unified=*/false, 64 * MiB, 256 * MiB);
            sgpu.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
            auto gguf = make_dense_gguf();
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                         "gov-i-1: dense model loaded for zero-throwaway-ring test") && ok;
            if (model) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx           = 256;
                cp.n_batch         = 64;
                cp.n_ubatch        = 64;
                cp.n_threads       = 1;
                cp.n_threads_batch = 1;
                cp.ssd_options     = opts.get();
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                ok = require(ctx != nullptr &&
                             model->dense_homes()->held_bytes() > 0 &&
                             model->dense_homes()->streamed_bytes() == 0 &&
                             sgpu.stream_plan_nonempty_calls.load(std::memory_order_acquire) == 0,
                             "gov-i-1: resident Dense startup held all layers before sched_reserve() with zero stream ring plans") && ok;
                if (ctx) {
                    llama_token toks[4] = { 1, 2, 3, 4 };
                    ok = require(llama_decode(ctx.get(), llama_batch_get_one(toks, 4)) == 0 &&
                                 sgpu.stream_plan_nonempty_calls.load(std::memory_order_acquire) == 0 &&
                                 sgpu.stream_use_calls.load(std::memory_order_acquire) == 0,
                                 "gov-i-1: resident Dense decode ran with zero stream plans or copies") && ok;
                }
            }
        }

        // gov-i-2: Near-fit Dense model promotes 100% resident without holding back ring_bytes_for(largest),
        // keeps full ring_bytes in kv_spill_budget->device_limit while resident, deducts ring_bytes on
        // transition to streaming, and symmetrically restores device_limit upon re-promotion.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI2", /*is_unified=*/false, 64 * MiB, 256 * MiB);
            sgpu.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
            gguf_context_ptr gguf(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(16384));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                         "gov-i-2: 16K-context dense model loaded for zero-ring KV budget test") && ok;
            if (model) {
                const size_t rem_all   = model->dense_homes()->plan_hold(SIZE_MAX);
                const size_t ring_sz   = size_t(ssd::stream::runtime::ring_bytes_for(model->dense_homes()->largest()));
                const size_t f16_sz    = model->dense_homes()->largest_f16();
                // est_comp for n_ubatch=64, n_embd=128, n_ff=192 is 128 KiB, actual compute is ~210 KiB,
                // and ring_sz is 384 KiB. free_vram = rem_all + f16_sz + 300 KiB fits all 4 layers under
                // keep_resident (both pre- and post-reserve), yet is strictly < rem_all + keep_streaming!
                sgpu.free_vram = rem_all + f16_sz + 300 * 1024;

                llama_context_params cp = llama_context_default_params();
                cp.n_ctx           = 256;
                cp.n_batch         = 64;
                cp.n_ubatch        = 64;
                cp.n_threads       = 1;
                cp.n_threads_batch = 1;
                cp.ssd_options     = opts.get();
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                const size_t limit_resident = ctx ? ctx->kv_device_limit_for_test(&sgpu.device) : SIZE_MAX;
                ok = require(ctx != nullptr &&
                             model->dense_homes()->streamed_bytes() == 0 &&
                             sgpu.stream_plan_nonempty_calls.load(std::memory_order_acquire) == 0 &&
                             ctx->kv_dense_ring_deducted_for_test() == 0 &&
                             limit_resident != SIZE_MAX && limit_resident > ring_sz,
                             "gov-i-2: near-fit Dense model achieved 100% residency without ring holdback and preserved full KV device_limit") && ok;
                if (ctx && limit_resident != SIZE_MAX && limit_resident > ring_sz) {
                    // Evict layers so model transitions 0 -> >0 streamed_bytes, then decode to sync KV budget.
                    {
                        llama_dense_homes::scoped_mutate guard(model->dense_homes(), 0);
                        (void) model->dense_homes()->give_back(SIZE_MAX);
                    }
                    llama_token t1[4] = { 1, 2, 3, 4 };
                    ok = require(llama_decode(ctx.get(), llama_batch_get_one(t1, 4)) == 0 &&
                                 model->dense_homes()->streamed_bytes() > 0 &&
                                 ctx->kv_dense_ring_deducted_for_test() == ring_sz &&
                                 ctx->kv_device_limit_for_test(&sgpu.device) == limit_resident - ring_sz,
                                 "gov-i-2: transition to streaming deducted ring_bytes from KV device_limit") && ok;

                    // Re-promote via prefill phase with the exact same near-fit VRAM (< rem_all + keep_streaming):
                    // must return to 100% residency and restore KV device_limit symmetrically.
                    llama_memory_clear(llama_get_memory(ctx.get()), true);
                    ok = require(llama_ssd_prefill_phase(ctx.get(), true, 1, 1) &&
                                 model->dense_homes()->streamed_bytes() == 0 &&
                                 ctx->kv_dense_ring_deducted_for_test() == 0 &&
                                 ctx->kv_device_limit_for_test(&sgpu.device) == limit_resident,
                                 "gov-i-2: re-promotion under near-fit VRAM returned to 100% residency and restored KV device_limit") && ok;
                }
            }

            // gov-i-2b (F2): Partial offload (n_gpu_layers = 4 on a 4-layer model leaves layer 0 host-assigned
            // outside homed_matrices). Even with all tracked homed layers held (streamed_bytes() == 0), layer 0
            // still streams through a live ring, so both KV device_limit and hold_dense_layers() must charge it.
            {
                gov_streaming_gpu sgpu_p("FakeGovStreamI2Partial", /*is_unified=*/false, 64 * MiB, 256 * MiB);
                sgpu_p.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
                llama_model_params mp_p = llama_model_default_params();
                ggml_backend_dev_t devs_p[2] = { &sgpu_p.device, nullptr };
                mp_p.devices      = devs_p;
                mp_p.split_mode   = LLAMA_SPLIT_MODE_NONE;
                mp_p.n_gpu_layers = 4; // output + layers 1..3 on GPU; layer 0 stays host-assigned
                mp_p.ssd_homes    = true;

                std::unique_ptr<llama_model, decltype(&llama_model_free)> model_p(
                    llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp_p), llama_model_free);
                ok = require(model_p != nullptr && model_p->dense_homes() != nullptr &&
                             !model_p->dense_homes()->empty() &&
                             model_p->dense_homes()->unhomed_stream_largest() > 0,
                             "gov-i-2b (F2): partial-offload model recorded unhomed host MUL_MAT stream demand") && ok;
                if (model_p) {
                    const size_t ring_unhomed = size_t(ssd::stream::runtime::ring_bytes_for(
                        model_p->dense_homes()->unhomed_stream_largest()));
                    const size_t rem_all_p = model_p->dense_homes()->plan_hold(SIZE_MAX);
                    const size_t f16_p     = std::max(model_p->dense_homes()->largest_f16(),
                                                      model_p->dense_homes()->unhomed_stream_largest_f16());

                    // 1) Ample VRAM: all tracked layers held (streamed_bytes() == 0), yet layer 0 streams
                    //    via a nonempty plan and ring_unhomed remains deducted from KV device_limit.
                    llama_context_params cp_p = llama_context_default_params();
                    cp_p.n_ctx = 256; cp_p.n_batch = 64; cp_p.n_ubatch = 64;
                    cp_p.n_threads = 1; cp_p.n_threads_batch = 1; cp_p.ssd_options = opts.get();
                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_p(
                        llama_init_from_model(model_p.get(), cp_p), llama_free);
                    ok = require(ctx_p != nullptr &&
                                 model_p->dense_homes()->streamed_bytes() == 0 &&
                                 sgpu_p.stream_plan_nonempty_calls.load(std::memory_order_acquire) > 0 &&
                                 ctx_p->kv_dense_ring_deducted_for_test() == ring_unhomed,
                                 "gov-i-2b (F2): partial offload charged live stream ring in KV hard limit even when homed streamed_bytes() == 0") && ok;
                    ctx_p.reset();

                    // 2) Tight VRAM (< rem_all_p + f16_p + ring_unhomed + compute): hold_dense_layers() must
                    //    NOT spend layer 0's live ring bytes on promoting all tracked layers.
                    {
                        llama_dense_homes::scoped_mutate guard(model_p->dense_homes(), 0);
                        (void) model_p->dense_homes()->give_back(SIZE_MAX);
                    }
                    const size_t tight_free_p = rem_all_p + f16_p + 300 * 1024;
                    sgpu_p.on_memory_query = [&](size_t & free_out) {
                        const size_t used = model_p->dense_homes()->held_bytes();
                        free_out = tight_free_p > used ? (tight_free_p - used) : 0;
                    };
                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_pt(
                        llama_init_from_model(model_p.get(), cp_p), llama_free);
                    sgpu_p.on_memory_query = nullptr;
                    ok = require(ctx_pt != nullptr &&
                                 model_p->dense_homes()->held_bytes() < rem_all_p &&
                                 ctx_pt->kv_dense_ring_deducted_for_test() >= ring_unhomed,
                                 "gov-i-2b (F2): partial-offload promotion preserved live ring headroom instead of zero-ring over-promotion") && ok;
                }
            }
        }

        // gov-i-5 (F3): Two-context peer invalidation with a barrier between before_mutate notification
        // and give_back(): peer decoding an already-allocated batch must wait for the writer's mutation
        // under the homes reader protocol and reconcile its KV device_limit before continuing, and
        // fit_prefill_cells() must likewise reconcile before KV admission.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI5Peer", /*is_unified=*/false, 64 * MiB, 256 * MiB);
            sgpu.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
            gguf_context_ptr gguf(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(16384));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices = devs; mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999; mp.ssd_homes = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                         "gov-i-5: model loaded for peer invalidation barrier test") && ok;
            if (model) {
                const size_t ring_sz = size_t(ssd::stream::runtime::ring_bytes_for(model->dense_homes()->largest()));
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64;
                cp.n_threads = 1; cp.n_threads_batch = 1; cp.ssd_options = opts.get();

                std::unique_ptr<llama_context, decltype(&llama_free)> ctx_a(
                    llama_init_from_model(model.get(), cp), llama_free);
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx_b(
                    llama_init_from_model(model.get(), cp), llama_free);
                const size_t limit_b_res = ctx_b ? ctx_b->kv_device_limit_for_test(&sgpu.device) : SIZE_MAX;
                ok = require(ctx_a != nullptr && ctx_b != nullptr &&
                             model->dense_homes()->streamed_bytes() == 0 &&
                             ctx_b->kv_dense_ring_deducted_for_test() == 0 &&
                             limit_b_res != SIZE_MAX && limit_b_res > ring_sz,
                             "gov-i-5: both contexts initialized 100% resident with zero KV ring deduction") && ok;
                if (ctx_a && ctx_b && limit_b_res != SIZE_MAX) {
                    // Warm up ctx_b so it has an already-allocated cached graph.
                    llama_token warm[4] = { 1, 2, 3, 4 };
                    ok = require(llama_decode(ctx_b.get(), llama_batch_get_one(warm, 4)) == 0,
                                 "gov-i-5: peer B initial warmup decode succeeded") && ok;

                    // Pause writer AFTER acquiring scoped_mutate (which fires peer B's before_mutate)
                    // and BEFORE calling give_back(SIZE_MAX).
                    std::mutex bmtx;
                    std::condition_variable bcv;
                    bool writer_notified = false;
                    bool release_writer  = false;
                    std::atomic<bool> peer_b_done{ false };
                    std::atomic<int>  peer_b_rc{ -1 };

                    std::thread t_writer([&]() {
                        llama_dense_homes::scoped_mutate guard(model->dense_homes(), 0);
                        {
                            std::lock_guard<std::mutex> lk(bmtx);
                            writer_notified = true;
                            bcv.notify_all();
                        }
                        {
                            std::unique_lock<std::mutex> lk(bmtx);
                            bcv.wait(lk, [&]() { return release_writer; });
                        }
                        (void) model->dense_homes()->give_back(SIZE_MAX);
                    });
                    {
                        std::unique_lock<std::mutex> lk(bmtx);
                        bcv.wait(lk, [&]() { return writer_notified; });
                    }

                    std::thread t_peer_b([&]() {
                        llama_token toks[4] = { 5, 6, 7, 8 };
                        peer_b_rc.store(llama_decode(ctx_b.get(), llama_batch_get_one(toks, 4)),
                                        std::memory_order_release);
                        peer_b_done.store(true, std::memory_order_release);
                    });

                    // Peer B must stay blocked under the reader protocol until writer finishes give_back().
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    ok = require(!peer_b_done.load(std::memory_order_acquire) &&
                                 model->dense_homes()->streamed_bytes() == 0,
                                 "gov-i-5 (F3): peer B blocked between before_mutate notification and give_back()") && ok;
                    {
                        std::lock_guard<std::mutex> lk(bmtx);
                        release_writer = true;
                        bcv.notify_all();
                    }
                    t_writer.join();
                    t_peer_b.join();

                    ok = require(peer_b_rc.load(std::memory_order_acquire) == 0 &&
                                 model->dense_homes()->streamed_bytes() > 0 &&
                                 ctx_b->kv_dense_ring_deducted_for_test() == ring_sz &&
                                 ctx_b->kv_device_limit_for_test(&sgpu.device) == limit_b_res - ring_sz,
                                 "gov-i-5 (F3): peer B reconciled post-give_back KV device_limit and streamed cleanly") && ok;

                    // Also verify fit_prefill_cells() reconciles before KV admission when peer A re-promotes.
                    llama_memory_clear(llama_get_memory(ctx_a.get()), true);
                    ok = require(llama_ssd_prefill_phase(ctx_a.get(), true, 1, 1) &&
                                 model->dense_homes()->streamed_bytes() == 0,
                                 "gov-i-5: peer A re-promoted model to 100% resident") && ok;
                    llama_memory_clear(llama_get_memory(ctx_b.get()), true);
                    ok = require(llama_ssd_prefill_phase(ctx_b.get(), true, 128, 1) &&
                                 ctx_b->kv_dense_ring_deducted_for_test() == 0 &&
                                 ctx_b->kv_device_limit_for_test(&sgpu.device) == limit_b_res,
                                 "gov-i-5 (F3): fit_prefill_cells() reconciled peer B KV device_limit before admission") && ok;
                }
            }
        }

        // gov-i-6 (F4): KV growth across the device_limit reduction boundary with dynamic Q8 disabled
        // and the stream ring initially absent: when growth triggers the first dense-layer eviction,
        // lowering device_limit below the pending allocation, grow_cells() must invalidate the stale
        // plan, re-plan spills/staging against the lowered limit, and never commit over budget.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI6Limit", /*is_unified=*/false, 64 * MiB, 256 * MiB);
            sgpu.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
            gguf_context_ptr gguf(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(32768));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(2048));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices = devs; mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999; mp.ssd_homes = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                         "gov-i-6: 4-layer model loaded for KV limit-reduction re-plan test") && ok;
            if (model) {
                // n_grow_default is 8192 cells; with 4 layers * Q8_0 (128 dim), 8192 cells = 8.50 MiB
                // and 16384 cells = 17.00 MiB. largest matrix is 128*2048*4 = 1 MiB -> ring_sz = 4 MiB.
                // Choose free_vram so the measured resident limit_res brackets 17.00 MiB across the
                // ring deduction boundary: limit_res - ring_sz < 17.00 MiB <= limit_res.
                const size_t ring_sz = size_t(ssd::stream::runtime::ring_bytes_for(model->dense_homes()->largest()));
                const size_t f16_sz  = model->dense_homes()->largest_f16();
                const size_t rem_all = model->dense_homes()->plan_hold(SIZE_MAX);
                sgpu.free_vram = rem_all + f16_sz + 7 * MiB;

                llama_context_params cp = llama_context_default_params();
                cp.n_ctx           = 32768;
                cp.n_batch         = 256;
                cp.n_ubatch        = 64;
                cp.type_k          = GGML_TYPE_Q8_0; // disables dynamic F16->Q8_0 while keeping growable KV
                cp.type_v          = GGML_TYPE_Q8_0;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.n_threads       = 1;
                cp.n_threads_batch = 1;
                cp.ssd_options     = opts.get();

                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                const size_t limit_res = ctx ? ctx->kv_device_limit_for_test(&sgpu.device) : SIZE_MAX;
                const uint32_t target_cells = 2 * llama_kv_cache::n_grow_default; // 16384 cells
                const size_t bytes_per_cell = 4 * 2 * ggml_row_size(GGML_TYPE_Q8_0, 128);
                const size_t full_kv_bytes  = size_t(target_cells) * bytes_per_cell; // 17.00 MiB
                const size_t initial_tensor_bytes = size_t(llama_kv_cache::n_grow_default) * ggml_row_size(GGML_TYPE_Q8_0, 128);
                ok = require(ctx != nullptr &&
                             model->dense_homes()->streamed_bytes() == 0 &&
                             ctx->kv_dense_ring_deducted_for_test() == 0 &&
                             limit_res != SIZE_MAX && limit_res > ring_sz &&
                             full_kv_bytes <= limit_res &&
                             full_kv_bytes > limit_res - ring_sz,
                             "gov-i-6: initial resident KV limit brackets target growth across ring deduction boundary") && ok;
                if (ctx && limit_res != SIZE_MAX && full_kv_bytes <= limit_res && full_kv_bytes > limit_res - ring_sz) {
                    // Fail the first 16384-cell KV commit while dense_homes has 0 streamed bytes so
                    // commit() invokes give_dense_layers(), turning on the ring and lowering device_limit.
                    // Track live held weights + resident KV in free_vram so post-growth hold_dense_layers()
                    // sees true remaining VRAM and does not over-promote all layers back on top of KV.
                    const size_t base_free = sgpu.free_vram;
                    sgpu.on_memory_query = [&](size_t & free_out) {
                        const size_t used = model->dense_homes()->held_bytes() +
                            ctx->kv_device_used_for_test(&sgpu.device);
                        free_out = base_free > used ? (base_free - used) : 0;
                    };
                    sgpu.on_set_committed = [&](size_t bytes) -> bool {
                        if (model->dense_homes()->streamed_bytes() == 0 && bytes > initial_tensor_bytes) {
                            return false;
                        }
                        return true;
                    };
                    const bool prefill_ok = llama_ssd_prefill_phase(ctx.get(), true, target_cells, target_cells);
                    sgpu.on_set_committed = nullptr;
                    sgpu.on_memory_query  = nullptr;

                    const size_t limit_after   = ctx->kv_device_limit_for_test(&sgpu.device);
                    const size_t used_after    = ctx->kv_device_used_for_test(&sgpu.device);
                    const size_t stage_after   = ctx->kv_device_stage_reserve_for_test(&sgpu.device, target_cells);
                    const uint32_t spilled_cnt = ctx->kv_device_spilled_layers_for_test(&sgpu.device);
                    llama_token toks[4] = { 1, 2, 3, 4 };
                    const int rc = llama_decode(ctx.get(), llama_batch_get_one(toks, 4));
                    ok = require(prefill_ok && rc == 0 &&
                                 model->dense_homes()->streamed_bytes() > 0 &&
                                 ctx->kv_dense_ring_deducted_for_test() == ring_sz &&
                                 limit_after == limit_res - ring_sz &&
                                 spilled_cnt > 0 &&
                                 stage_after > 0 &&
                                 used_after + stage_after <= limit_after,
                                 "gov-i-6 (F4): KV growth invalidated stale plan after ring reduced device_limit, spilled, and kept resident + staging+mask within lowered hard limit") && ok;
                }
            }

            // gov-i-6b (F4 partial spill + cross-call retry + recovery): Same dimensions with host
            // spill only (no SSD spill) and host room for only 1 of the 2 required layer moves.
            // After 1 layer moves to host, 3 resident layers (12.75 MiB) + staging+mask (4.3125 MiB)
            // = 17.0625 MiB still exceeds limit_res - ring_sz. Both the initial admission and an
            // immediate retry while the host cap persists must refuse safely and preserve 8192 cells;
            // once host capacity returns, retrying the same target_cells must spill the 2nd layer and
            // commit within budget.
            {
                char err_no_ssd[256] = {};
                std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts_no_ssd(
                    llama_ssd_options_create(nullptr, nullptr, 0, nullptr, err_no_ssd, sizeof(err_no_ssd)),
                    llama_ssd_options_free);
                gov_streaming_gpu sgpu_p("FakeGovStreamI6Partial", /*is_unified=*/false, 64 * MiB, 256 * MiB);
                sgpu_p.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
                llama_model_params mp_p = llama_model_default_params();
                ggml_backend_dev_t devs_p[2] = { &sgpu_p.device, nullptr };
                mp_p.devices = devs_p; mp_p.split_mode = LLAMA_SPLIT_MODE_NONE;
                mp_p.n_gpu_layers = 999; mp_p.ssd_homes = true;

                std::unique_ptr<llama_model, decltype(&llama_model_free)> model_p(
                    opts_no_ssd ? llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp_p) : nullptr,
                    llama_model_free);
                ok = require(opts_no_ssd != nullptr && model_p != nullptr && model_p->dense_homes() != nullptr,
                             "gov-i-6b: model loaded for partial-spill refusal test") && ok;
                if (model_p) {
                    const size_t ring_sz = size_t(ssd::stream::runtime::ring_bytes_for(model_p->dense_homes()->largest()));
                    const size_t f16_sz  = model_p->dense_homes()->largest_f16();
                    const size_t rem_all = model_p->dense_homes()->plan_hold(SIZE_MAX);
                    sgpu_p.free_vram = rem_all + f16_sz + 7 * MiB;

                    llama_context_params cp_p = llama_context_default_params();
                    cp_p.n_ctx           = 32768;
                    cp_p.n_batch         = 256;
                    cp_p.n_ubatch        = 64;
                    cp_p.type_k          = GGML_TYPE_Q8_0;
                    cp_p.type_v          = GGML_TYPE_Q8_0;
                    cp_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp_p.n_threads       = 1;
                    cp_p.n_threads_batch = 1;
                    cp_p.ssd_options     = opts_no_ssd.get();

                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_p(
                        llama_init_from_model(model_p.get(), cp_p), llama_free);
                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_peer(
                        llama_init_from_model(model_p.get(), cp_p), llama_free);
                    const size_t limit_res = ctx_p ? ctx_p->kv_device_limit_for_test(&sgpu_p.device) : SIZE_MAX;
                    const size_t peer_limit_res = ctx_peer ? ctx_peer->kv_device_limit_for_test(&sgpu_p.device) : SIZE_MAX;
                    const uint32_t target_cells = 2 * llama_kv_cache::n_grow_default; // 16384
                    const size_t bytes_per_cell = 4 * 2 * ggml_row_size(GGML_TYPE_Q8_0, 128);
                    const size_t full_kv_bytes  = size_t(target_cells) * bytes_per_cell; // 17.00 MiB
                    const size_t initial_tensor_bytes = size_t(llama_kv_cache::n_grow_default) * ggml_row_size(GGML_TYPE_Q8_0, 128);
                    ok = require(ctx_p != nullptr && ctx_peer != nullptr &&
                                 limit_res != SIZE_MAX && limit_res > ring_sz &&
                                 peer_limit_res == limit_res &&
                                 full_kv_bytes <= limit_res &&
                                 full_kv_bytes > limit_res - ring_sz,
                                 "gov-i-6b: host-only context limit brackets target growth across ring deduction boundary") && ok;
                    if (ctx_p && ctx_peer && limit_res != SIZE_MAX && full_kv_bytes <= limit_res && full_kv_bytes > limit_res - ring_sz) {
                        // Wrap spill_budget->host_buft so plan_and_apply_spills() requests 2 host layer
                        // moves, but apply_layer_moves() only succeeds on 1 (2 buffers: K + V) and fails
                        // the 2nd (leaving 3 resident layers 12.75 MiB + staging+mask 4.3125 MiB = 17.0625 MiB
                        // above the measured limit_res - ring_sz).
                        struct capped_host_buft_state {
                            ggml_backend_buffer_type_t inner = nullptr;
                            int remaining_allocs = 2; // 1 layer (K + V)
                        };
                        capped_host_buft_state cap_state;
                        ggml_backend_buffer_type orig_buft = {};
                        ggml_backend_buffer_type_t prev_host_buft = ctx_p->kv_swap_host_buft_for_test(nullptr);
                        ok = require(prev_host_buft != nullptr, "gov-i-6b: context armed host spill buft") && ok;
                        if (prev_host_buft) {
                            cap_state.inner = prev_host_buft;
                            orig_buft = *prev_host_buft;
                            orig_buft.context = &cap_state;
                            orig_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t bt, size_t sz) -> ggml_backend_buffer_t {
                                auto * st = static_cast<capped_host_buft_state *>(bt->context);
                                if (st->remaining_allocs <= 0) {
                                    return nullptr;
                                }
                                --st->remaining_allocs;
                                return st->inner->iface.alloc_buffer(st->inner, sz);
                            };
                            ctx_p->kv_swap_host_buft_for_test(&orig_buft);
                        }
                        const size_t base_free = sgpu_p.free_vram;
                        sgpu_p.on_memory_query = [&](size_t & free_out) {
                            const size_t used = model_p->dense_homes()->held_bytes() +
                                ctx_p->kv_device_used_for_test(&sgpu_p.device);
                            free_out = base_free > used ? (base_free - used) : 0;
                        };
                        sgpu_p.on_set_committed = [&](size_t bytes) -> bool {
                            if (model_p->dense_homes()->streamed_bytes() == 0 && bytes > initial_tensor_bytes) {
                                return false;
                            }
                            return true;
                        };
                        const bool prefill_ok = llama_ssd_prefill_phase(ctx_p.get(), true, target_cells, target_cells);
                        auto * kv_p = dynamic_cast<llama_kv_cache *>(ctx_p->get_memory());
                        // Immediate retry while the host cap still blocks the 2nd host move must
                        // still keep the ring-adjusted limit binding and refuse safely.
                        const bool retry_capped_ok = kv_p ? kv_p->reserve_cells(target_cells) : true;
                        const uint32_t spilled_after_retry = ctx_p->kv_device_spilled_layers_for_test(&sgpu_p.device);
                        const bool retry_prefill_capped_ok = llama_ssd_prefill_phase(ctx_p.get(), true, target_cells, target_cells);
                        const uint32_t size_while_capped = kv_p ? kv_p->get_size() : 0;
                        const size_t limit_after = ctx_p->kv_device_limit_for_test(&sgpu_p.device);
                        const size_t used_capped = ctx_p->kv_device_used_for_test(&sgpu_p.device);
                        const size_t stage_at_old = ctx_p->kv_device_stage_reserve_for_test(&sgpu_p.device, llama_kv_cache::n_grow_default);

                        ok = require(!prefill_ok && !retry_capped_ok && !retry_prefill_capped_ok &&
                                     kv_p != nullptr && size_while_capped == llama_kv_cache::n_grow_default &&
                                     model_p->dense_homes()->streamed_bytes() > 0 &&
                                     limit_after == limit_res - ring_sz &&
                                     spilled_after_retry == 1 &&
                                     used_capped + stage_at_old <= limit_after,
                                     "gov-i-6b (F4): partial host spill kept ring-adjusted limit binding across retries and preserved 8192 cells") && ok;

                        // Peer context whose ring deduction arrives via peer reconciliation BEFORE its
                        // own grow_cells() call must also keep the ring-adjusted limit binding when
                        // host capacity can only move 1 layer, and succeed once capacity returns.
                        capped_host_buft_state peer_cap_state;
                        ggml_backend_buffer_type peer_orig_buft = {};
                        ggml_backend_buffer_type_t peer_prev_host_buft = ctx_peer->kv_swap_host_buft_for_test(nullptr);
                        if (peer_prev_host_buft) {
                            peer_cap_state.inner = peer_prev_host_buft;
                            peer_orig_buft = *peer_prev_host_buft;
                            peer_orig_buft.context = &peer_cap_state;
                            peer_orig_buft.iface.alloc_buffer = [](ggml_backend_buffer_type_t bt, size_t sz) -> ggml_backend_buffer_t {
                                auto * st = static_cast<capped_host_buft_state *>(bt->context);
                                if (st->remaining_allocs <= 0) {
                                    return nullptr;
                                }
                                --st->remaining_allocs;
                                return st->inner->iface.alloc_buffer(st->inner, sz);
                            };
                            ctx_peer->kv_swap_host_buft_for_test(&peer_orig_buft);
                        }
                        auto * kv_peer = dynamic_cast<llama_kv_cache *>(ctx_peer->get_memory());
                        const bool peer_first_capped_ok = llama_ssd_prefill_phase(ctx_peer.get(), true, target_cells, target_cells);
                        const bool peer_retry_capped_ok = kv_peer ? kv_peer->reserve_cells(target_cells) : true;
                        const size_t peer_limit_after   = ctx_peer->kv_device_limit_for_test(&sgpu_p.device);
                        const size_t peer_used_capped   = ctx_peer->kv_device_used_for_test(&sgpu_p.device);
                        const size_t peer_stage_old     = ctx_peer->kv_device_stage_reserve_for_test(&sgpu_p.device, llama_kv_cache::n_grow_default);
                        const uint32_t peer_spilled_cap = ctx_peer->kv_device_spilled_layers_for_test(&sgpu_p.device);
                        ok = require(!peer_first_capped_ok && !peer_retry_capped_ok &&
                                     kv_peer != nullptr && kv_peer->get_size() == llama_kv_cache::n_grow_default &&
                                     peer_limit_after == peer_limit_res - ring_sz &&
                                     peer_spilled_cap == 1 &&
                                     peer_used_capped + peer_stage_old <= peer_limit_after,
                                     "gov-i-6b (F4 peer): peer-triggered ring deduction remained binding on initial growth and retry") && ok;
                        if (peer_prev_host_buft) {
                            ctx_peer->kv_swap_host_buft_for_test(peer_prev_host_buft);
                        }
                        const bool peer_recovered_ok   = llama_ssd_prefill_phase(ctx_peer.get(), true, target_cells, target_cells);
                        const size_t peer_used_rec     = ctx_peer->kv_device_used_for_test(&sgpu_p.device);
                        const size_t peer_stage_rec    = ctx_peer->kv_device_stage_reserve_for_test(&sgpu_p.device, target_cells);
                        const uint32_t peer_spilled_rec = ctx_peer->kv_device_spilled_layers_for_test(&sgpu_p.device);
                        ok = require(peer_recovered_ok &&
                                     kv_peer != nullptr && kv_peer->get_size() == target_cells &&
                                     peer_spilled_rec >= 2 &&
                                     peer_used_rec + peer_stage_rec <= peer_limit_after,
                                     "gov-i-6b (F4 peer): peer growth succeeded within budget once host capacity returned") && ok;

                        // Restore host capacity on ctx_p: retrying the same target_cells request must now
                        // spill the 2nd layer and grow cleanly within the ring-adjusted limit.
                        if (prev_host_buft) {
                            ctx_p->kv_swap_host_buft_for_test(prev_host_buft);
                        }
                        const bool recovered_ok = llama_ssd_prefill_phase(ctx_p.get(), true, target_cells, target_cells);
                        sgpu_p.on_set_committed = nullptr;
                        sgpu_p.on_memory_query  = nullptr;

                        const size_t used_recovered  = ctx_p->kv_device_used_for_test(&sgpu_p.device);
                        const size_t stage_recovered = ctx_p->kv_device_stage_reserve_for_test(&sgpu_p.device, target_cells);
                        const uint32_t spilled_rec   = ctx_p->kv_device_spilled_layers_for_test(&sgpu_p.device);
                        llama_token toks[4] = { 1, 2, 3, 4 };
                        const int rc = llama_decode(ctx_p.get(), llama_batch_get_one(toks, 4));
                        ok = require(recovered_ok && rc == 0 &&
                                     kv_p != nullptr && kv_p->get_size() == target_cells &&
                                     spilled_rec >= 2 &&
                                     used_recovered + stage_recovered <= limit_after,
                                     "gov-i-6b (F4): once host capacity returns, the same request spills and commits within the ring-adjusted limit") && ok;
                    }
                }
            }

            // gov-i-5b (F3): Writer arriving AFTER peer B enters KV admission blocks until B finishes
            // admission (preventing mid-admission eviction), and a writer already holding scoped_mutate
            // before B enters KV growth forces B to reconcile and spill against the lowered limit.
            {
                gov_streaming_gpu sgpu_w("FakeGovStreamI5Race", /*is_unified=*/false, 64 * MiB, 256 * MiB);
                sgpu_w.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
                llama_model_params mp_w = llama_model_default_params();
                ggml_backend_dev_t devs_w[2] = { &sgpu_w.device, nullptr };
                mp_w.devices = devs_w; mp_w.split_mode = LLAMA_SPLIT_MODE_NONE;
                mp_w.n_gpu_layers = 999; mp_w.ssd_homes = true;

                std::unique_ptr<llama_model, decltype(&llama_model_free)> model_w(
                    llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp_w), llama_model_free);
                ok = require(model_w != nullptr && model_w->dense_homes() != nullptr,
                             "gov-i-5b: model loaded for mid-admission peer race test") && ok;
                if (model_w) {
                    const size_t ring_sz = size_t(ssd::stream::runtime::ring_bytes_for(model_w->dense_homes()->largest()));
                    const size_t f16_sz  = model_w->dense_homes()->largest_f16();
                    const size_t rem_all = model_w->dense_homes()->plan_hold(SIZE_MAX);
                    sgpu_w.free_vram = rem_all + f16_sz + 7 * MiB;

                    llama_context_params cp_w = llama_context_default_params();
                    cp_w.n_ctx = 32768; cp_w.n_batch = 256; cp_w.n_ubatch = 64;
                    cp_w.type_k = GGML_TYPE_Q8_0; cp_w.type_v = GGML_TYPE_Q8_0;
                    cp_w.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp_w.n_threads = 1; cp_w.n_threads_batch = 1; cp_w.ssd_options = opts.get();

                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_a(
                        llama_init_from_model(model_w.get(), cp_w), llama_free);
                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_b(
                        llama_init_from_model(model_w.get(), cp_w), llama_free);
                    const uint32_t target_cells = 2 * llama_kv_cache::n_grow_default;
                    const size_t initial_tensor_bytes = size_t(llama_kv_cache::n_grow_default) * ggml_row_size(GGML_TYPE_Q8_0, 128);
                    const size_t limit_b_res = ctx_b ? ctx_b->kv_device_limit_for_test(&sgpu_w.device) : SIZE_MAX;
                    ok = require(ctx_a != nullptr && ctx_b != nullptr && limit_b_res != SIZE_MAX,
                                 "gov-i-5b: both contexts initialized 100% resident") && ok;
                    if (ctx_a && ctx_b && limit_b_res != SIZE_MAX) {
                        // Part 1: Writer A arrives AFTER peer B passed reconciliation and is committing
                        // 16384-cell growth. Because B holds scoped_use across fit_cells(), writer A must
                        // block until B finishes admission instead of evicting weights underneath B.
                        std::atomic<bool> writer_started{ false };
                        std::atomic<bool> writer_entered_mutate{ false };
                        std::atomic<bool> writer_blocked_during_commit{ false };
                        std::thread t_writer;
                        sgpu_w.on_set_committed = [&](size_t bytes) -> bool {
                            if (!writer_started.load(std::memory_order_acquire) && bytes > initial_tensor_bytes) {
                                writer_started.store(true, std::memory_order_release);
                                t_writer = std::thread([&]() {
                                    llama_dense_homes::scoped_mutate guard(model_w->dense_homes(), 0);
                                    writer_entered_mutate.store(true, std::memory_order_release);
                                    (void) model_w->dense_homes()->give_back(SIZE_MAX);
                                });
                                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                                writer_blocked_during_commit.store(
                                    !writer_entered_mutate.load(std::memory_order_acquire) &&
                                    model_w->dense_homes()->streamed_bytes() == 0,
                                    std::memory_order_release);
                            }
                            return true;
                        };
                        const bool prefill_b = llama_ssd_prefill_phase(ctx_b.get(), true, target_cells, target_cells);
                        sgpu_w.on_set_committed = nullptr;
                        if (t_writer.joinable()) { t_writer.join(); }
                        ok = require(prefill_b &&
                                     writer_started.load(std::memory_order_acquire) &&
                                     writer_blocked_during_commit.load(std::memory_order_acquire) &&
                                     writer_entered_mutate.load(std::memory_order_acquire),
                                     "gov-i-5b (F3): writer arriving after B's check blocked until B finished KV admission") && ok;

                        // Part 2: Writer A already evicted weights (after B released scoped_use); create
                        // a fresh resident peer C? Wait: model_w is now streamed after t_writer gave back.
                        // Re-promote via ctx_a, create fresh ctx_c (100% resident), then pause writer A
                        // inside scoped_mutate before ctx_c enters fit_prefill_cells(16384): ctx_c must
                        // wait for give_back(), lower device_limit before planning, and spill cleanly!
                        llama_memory_clear(llama_get_memory(ctx_a.get()), true);
                        ok = require(llama_ssd_prefill_phase(ctx_a.get(), true, 1, 1) &&
                                     model_w->dense_homes()->streamed_bytes() == 0,
                                     "gov-i-5b: re-promoted model_w to 100% resident") && ok;
                        std::unique_ptr<llama_context, decltype(&llama_free)> ctx_c(
                            llama_init_from_model(model_w.get(), cp_w), llama_free);
                        const size_t limit_c_res = ctx_c ? ctx_c->kv_device_limit_for_test(&sgpu_w.device) : SIZE_MAX;
                        if (ctx_c && limit_c_res != SIZE_MAX) {
                            const size_t base_free = sgpu_w.free_vram;
                            sgpu_w.on_memory_query = [&](size_t & free_out) {
                                const size_t used = model_w->dense_homes()->held_bytes() +
                                    ctx_c->kv_device_used_for_test(&sgpu_w.device);
                                free_out = base_free > used ? (base_free - used) : 0;
                            };
                            std::mutex bmtx;
                            std::condition_variable bcv;
                            bool w_ready = false, w_go = false;
                            std::atomic<bool> c_done{ false };
                            std::atomic<bool> c_ok{ false };
                            std::thread t_w2([&]() {
                                llama_dense_homes::scoped_mutate guard(model_w->dense_homes(), 0);
                                { std::lock_guard<std::mutex> lk(bmtx); w_ready = true; bcv.notify_all(); }
                                { std::unique_lock<std::mutex> lk(bmtx); bcv.wait(lk, [&]() { return w_go; }); }
                                (void) model_w->dense_homes()->give_back(SIZE_MAX);
                            });
                            { std::unique_lock<std::mutex> lk(bmtx); bcv.wait(lk, [&]() { return w_ready; }); }
                            std::thread t_c([&]() {
                                c_ok.store(llama_ssd_prefill_phase(ctx_c.get(), true, target_cells, target_cells),
                                           std::memory_order_release);
                                c_done.store(true, std::memory_order_release);
                            });
                            std::this_thread::sleep_for(std::chrono::milliseconds(15));
                            ok = require(!c_done.load(std::memory_order_acquire),
                                         "gov-i-5b (F3): peer C KV growth blocked until writer completed give_back()") && ok;
                            { std::lock_guard<std::mutex> lk(bmtx); w_go = true; bcv.notify_all(); }
                            t_w2.join();
                            t_c.join();
                            sgpu_w.on_memory_query = nullptr;

                            const size_t limit_c_after = ctx_c->kv_device_limit_for_test(&sgpu_w.device);
                            const size_t used_c_after  = ctx_c->kv_device_used_for_test(&sgpu_w.device);
                            const size_t stage_c_after = ctx_c->kv_device_stage_reserve_for_test(&sgpu_w.device, target_cells);
                            const uint32_t spilled_c   = ctx_c->kv_device_spilled_layers_for_test(&sgpu_w.device);
                            ok = require(c_ok.load(std::memory_order_acquire) &&
                                         limit_c_after == limit_c_res - ring_sz &&
                                         spilled_c > 0 &&
                                         used_c_after + stage_c_after <= limit_c_after,
                                         "gov-i-5b (F3): peer C reconciled lowered device_limit before planning KV growth and spilled within budget") && ok;
                        }
                    }
                }
            }
        }

        // gov-i-5c (F3 sequential restore): Immediately after peer A evicts dense weights, restoring a
        // saved state into peer B (via both llama_state_set_data and llama_state_seq_set_data) without
        // any intervening decode must reconcile the lowered device_limit before grow_cells() plans.
        {
            gguf_context_ptr gguf_r(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_LLAMA, gguf_r.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(32768));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(64));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(1536));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(1));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(1));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            // Capture valid full-state and sequence-state snapshots with 8193 cells (> n_grow_default=8192)
            // so restoring triggers grow_cells(16384, /*restoring=*/true).
            std::vector<uint8_t> saved_full;
            std::vector<uint8_t> saved_seq;
            {
                gov_streaming_gpu sgpu_src("FakeGovStreamI5Src", /*is_unified=*/false, 64 * MiB, 256 * MiB);
                sgpu_src.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
                llama_model_params mp_s = llama_model_default_params();
                ggml_backend_dev_t devs_s[2] = { &sgpu_src.device, nullptr };
                mp_s.devices = devs_s; mp_s.split_mode = LLAMA_SPLIT_MODE_NONE;
                mp_s.n_gpu_layers = 999; mp_s.ssd_homes = true;
                std::unique_ptr<llama_model, decltype(&llama_model_free)> model_s(
                    llama_model_init_from_user(gguf_r.get(), zero_init_tensor, nullptr, mp_s), llama_model_free);
                llama_context_params cp_s = llama_context_default_params();
                cp_s.n_ctx = 32768; cp_s.n_batch = 512; cp_s.n_ubatch = 512;
                cp_s.type_k = GGML_TYPE_Q8_0; cp_s.type_v = GGML_TYPE_Q8_0;
                cp_s.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp_s.n_threads = 4; cp_s.n_threads_batch = 4; cp_s.ssd_options = opts.get();
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx_s(
                    model_s ? llama_init_from_model(model_s.get(), cp_s) : nullptr, llama_free);
                bool seeded = (ctx_s != nullptr);
                if (ctx_s) {
                    const uint32_t n_seed = llama_kv_cache::n_grow_default + 1; // 8193 tokens
                    std::vector<llama_token> chunk(512, 1);
                    for (uint32_t done = 0; done < n_seed && seeded; ) {
                        const uint32_t take = std::min<uint32_t>(512, n_seed - done);
                        seeded = (llama_decode(ctx_s.get(), llama_batch_get_one(chunk.data(), int32_t(take))) == 0);
                        done += take;
                    }
                    if (seeded) {
                        saved_full.resize(llama_state_get_size(ctx_s.get()));
                        const size_t nf = llama_state_get_data(ctx_s.get(), saved_full.data(), saved_full.size());
                        saved_full.resize(nf);
                        saved_seq.resize(llama_state_seq_get_size(ctx_s.get(), 0));
                        const size_t ns = llama_state_seq_get_data(ctx_s.get(), saved_seq.data(), saved_seq.size(), 0);
                        saved_seq.resize(ns);
                    }
                }
                ok = require(seeded && !saved_full.empty() && !saved_seq.empty(),
                             "gov-i-5c: captured 8193-cell full and sequence states") && ok;
            }

            if (!saved_full.empty() && !saved_seq.empty()) {
                gov_streaming_gpu sgpu_r("FakeGovStreamI5Restore", /*is_unified=*/false, 64 * MiB, 256 * MiB);
                sgpu_r.on_offload_op = [](const ggml_tensor * op) { return op && op->op != GGML_OP_GET_ROWS; };
                llama_model_params mp_r = llama_model_default_params();
                ggml_backend_dev_t devs_r[2] = { &sgpu_r.device, nullptr };
                mp_r.devices = devs_r; mp_r.split_mode = LLAMA_SPLIT_MODE_NONE;
                mp_r.n_gpu_layers = 999; mp_r.ssd_homes = true;

                std::unique_ptr<llama_model, decltype(&llama_model_free)> model_r(
                    llama_model_init_from_user(gguf_r.get(), zero_init_tensor, nullptr, mp_r), llama_model_free);
                ok = require(model_r != nullptr && model_r->dense_homes() != nullptr,
                             "gov-i-5c: target model loaded for post-eviction restore test") && ok;
                if (model_r) {
                    const size_t ring_sz = size_t(ssd::stream::runtime::ring_bytes_for(model_r->dense_homes()->largest()));
                    const size_t f16_sz  = model_r->dense_homes()->largest_f16();
                    const size_t rem_all = model_r->dense_homes()->plan_hold(SIZE_MAX);
                    // 16384 cells of 4 layers * Q8_0 (64 dim) = 8.50 MiB; ring_sz = 1.50 MiB.
                    // Choose free_vram so limit_res (~9.1 MiB) >= 8.50 MiB while limit_res - ring_sz (~7.6 MiB) < 8.50 MiB.
                    sgpu_r.free_vram = rem_all + f16_sz + 5 * MiB + 512 * 1024;

                    llama_context_params cp_r = llama_context_default_params();
                    cp_r.n_ctx = 32768; cp_r.n_batch = 256; cp_r.n_ubatch = 64;
                    cp_r.type_k = GGML_TYPE_Q8_0; cp_r.type_v = GGML_TYPE_Q8_0;
                    cp_r.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp_r.n_threads = 1; cp_r.n_threads_batch = 1; cp_r.ssd_options = opts.get();

                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_a(
                        llama_init_from_model(model_r.get(), cp_r), llama_free);
                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_full(
                        llama_init_from_model(model_r.get(), cp_r), llama_free);
                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_seq(
                        llama_init_from_model(model_r.get(), cp_r), llama_free);
                    const uint32_t target_cells = 2 * llama_kv_cache::n_grow_default;
                    const size_t full_kv_bytes = size_t(target_cells) * 4 * 2 * ggml_row_size(GGML_TYPE_Q8_0, 64);
                    const size_t limit_res = ctx_full ? ctx_full->kv_device_limit_for_test(&sgpu_r.device) : SIZE_MAX;
                    ok = require(ctx_a != nullptr && ctx_full != nullptr && ctx_seq != nullptr &&
                                 model_r->dense_homes()->streamed_bytes() == 0 &&
                                 limit_res != SIZE_MAX && limit_res > ring_sz &&
                                 full_kv_bytes <= limit_res &&
                                 full_kv_bytes > limit_res - ring_sz,
                                 "gov-i-5c: peer restore limits bracket 16384-cell restore across ring deduction") && ok;
                    if (ctx_a && ctx_full && ctx_seq && limit_res != SIZE_MAX &&
                            full_kv_bytes <= limit_res && full_kv_bytes > limit_res - ring_sz) {
                        // Peer A evicts dense weights; immediately restore into ctx_full and ctx_seq
                        // WITHOUT any intervening decode or prefill_phase call.
                        {
                            llama_dense_homes::scoped_mutate guard(model_r->dense_homes(), 0);
                            (void) model_r->dense_homes()->give_back(SIZE_MAX);
                        }
                        const size_t rf = llama_state_set_data(ctx_full.get(), saved_full.data(), saved_full.size());
                        const size_t lim_f   = ctx_full->kv_device_limit_for_test(&sgpu_r.device);
                        const size_t used_f  = ctx_full->kv_device_used_for_test(&sgpu_r.device);
                        const size_t stage_f = ctx_full->kv_device_stage_reserve_for_test(&sgpu_r.device, target_cells);
                        const uint32_t sp_f  = ctx_full->kv_device_spilled_layers_for_test(&sgpu_r.device);
                        ok = require(rf > 0 &&
                                     ctx_full->kv_dense_ring_deducted_for_test() == ring_sz &&
                                     lim_f == limit_res - ring_sz &&
                                     sp_f > 0 &&
                                     used_f + stage_f <= lim_f,
                                     "gov-i-5c (F3): llama_state_set_data immediately after peer eviction reconciled lowered limit and spilled within budget") && ok;

                        const size_t rs = llama_state_seq_set_data(ctx_seq.get(), saved_seq.data(), saved_seq.size(), 0);
                        const size_t lim_s   = ctx_seq->kv_device_limit_for_test(&sgpu_r.device);
                        const size_t used_s  = ctx_seq->kv_device_used_for_test(&sgpu_r.device);
                        const size_t stage_s = ctx_seq->kv_device_stage_reserve_for_test(&sgpu_r.device, target_cells);
                        const uint32_t sp_s  = ctx_seq->kv_device_spilled_layers_for_test(&sgpu_r.device);
                        ok = require(rs > 0 &&
                                     ctx_seq->kv_dense_ring_deducted_for_test() == ring_sz &&
                                     lim_s == limit_res - ring_sz &&
                                     sp_s > 0 &&
                                     used_s + stage_s <= lim_s,
                                     "gov-i-5c (F3): llama_state_seq_set_data immediately after peer eviction reconciled lowered limit and spilled within budget") && ok;
                    }
                }
            }
        }

        // gov-i-4: Fragmentation rollback guard when zero-ring full-residency stops mid-hold:
        // gives back newly-held layers so keep_streaming remains free for the stream ring.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI4Frag", /*is_unified=*/false, 64 * MiB, 256 * MiB);
            auto gguf = make_dense_gguf();
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty(),
                         "gov-i-4: dense model loaded for fragmentation rollback test") && ok;
            if (model) {
                const size_t rem_all   = model->dense_homes()->plan_hold(SIZE_MAX);
                const size_t one_layer = model->dense_homes()->next_bytes();
                const size_t ring_sz   = size_t(ssd::stream::runtime::ring_bytes_for(model->dense_homes()->largest()));
                const size_t f16_sz    = model->dense_homes()->largest_f16();
                // Model live free VRAM decreasing by held_bytes(), plus a 300 KiB fragmentation penalty
                // when the 4th layer fails so free_after drops below keep_streaming and triggers rollback.
                const size_t start_free = rem_all + f16_sz + 200 * 1024;
                int layer_allocs = 0;
                bool post_hold_frag = false;
                sgpu.on_memory_query = [&](size_t & free_out) {
                    const size_t used = model->dense_homes()->held_bytes();
                    const size_t extra = (post_hold_frag && used > 0) ? (300 * 1024) : 0;
                    free_out = start_free > (used + extra) ? (start_free - used - extra) : 0;
                };
                sgpu.on_alloc_buffer = [&](size_t size) -> bool {
                    if (size >= one_layer) {
                        ++layer_allocs;
                        if (layer_allocs >= 4) {
                            post_hold_frag = true;
                            return false; // 4th layer fails -> 3 layers held, streamed_bytes() > 0!
                        }
                    }
                    return true;
                };

                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64;
                cp.n_threads = 1; cp.n_threads_batch = 1; cp.ssd_options = opts.get();
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                size_t final_free = 0, final_total = 0;
                sgpu.dev_memory_hook(&sgpu.device, &final_free, &final_total);
                sgpu.on_alloc_buffer = nullptr;
                sgpu.on_memory_query = nullptr;

                // Rollback guard must have popped at least 1 of the 3 held layers (< 3 * one_layer)
                // so free VRAM stayed >= f16_sz + ring_sz for the stream ring, and decode streams cleanly!
                ok = require(ctx != nullptr &&
                             layer_allocs >= 4 &&
                             model->dense_homes()->streamed_bytes() > 0 &&
                             model->dense_homes()->held_bytes() < 3 * one_layer &&
                             final_free >= f16_sz + ring_sz,
                             "gov-i-4: fragmentation mid-full-residency rolled back held layers to preserve stream ring headroom") && ok;
                if (ctx) {
                    llama_token toks[4] = { 1, 2, 3, 4 };
                    ok = require(llama_decode(ctx.get(), llama_batch_get_one(toks, 4)) == 0 &&
                                 sgpu.stream_use_calls.load(std::memory_order_acquire) > 0 &&
                                 sgpu.stream_use_empty_failures.load(std::memory_order_acquire) == 0,
                                 "gov-i-4: streaming decode succeeded cleanly after fragmentation rollback") && ok;
                }
            }
        }
    }

    // gov-i-3: Elastic GPU tok_embd placement for single-GPU Dense models (ssd_homes=true):
    // tied embeddings share output on GPU0 at zero extra VRAM even on modest VRAM;
    // untied embeddings stay on CPU on tight VRAM and promote to GPU0 with >= 4 GiB spare.
    if (opts) {
        auto write_embd_gguf = [&](const std::filesystem::path & path, bool include_output) {
            gguf_context_ptr g(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_LLAMA, g.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(512));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            std::unique_ptr<ggml_context, decltype(&ggml_free)> w(
                ggml_init({ size_t(16) << 20, nullptr, false }), ggml_free);
            auto add1 = [&](const std::string & nm, int64_t ne0) {
                auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
                ggml_set_name(t, nm.c_str());
                std::fill_n(static_cast<float *>(t->data), ne0, 1.0f);
                gguf_add_tensor(g.get(), t);
            };
            auto add2 = [&](const std::string & nm, int64_t ne0, int64_t ne1) {
                auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
                ggml_set_name(t, nm.c_str());
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(g.get(), t);
            };
            add2("token_embd.weight", 128, 64);
            add1("output_norm.weight", 128);
            if (include_output) {
                add2("output.weight", 128, 64);
            }
            for (int il = 0; il < 2; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                add1(p + "attn_norm.weight", 128);
                add1(p + "ffn_norm.weight", 128);
                add2(p + "attn_q.weight", 128, 128);
                add2(p + "attn_k.weight", 128, 128);
                add2(p + "attn_v.weight", 128, 128);
                add2(p + "attn_output.weight", 128, 128);
                add2(p + "ffn_gate.weight", 128, 192);
                add2(p + "ffn_up.weight", 128, 192);
                add2(p + "ffn_down.weight", 192, 128);
            }
            return gguf_write_to_file(g.get(), path.string().c_str(), false);
        };

        const auto tied_path   = directory / "dense-gov-i-tied.gguf";
        const auto untied_path = directory / "dense-gov-i-untied.gguf";
        ok = require(write_embd_gguf(tied_path, /*include_output=*/false) &&
                     write_embd_gguf(untied_path, /*include_output=*/true),
                     "gov-i-3: wrote tied and untied Dense GGUFs") && ok;

        // 3a: Tied embeddings on modest VRAM (64 MiB) share GPU0 output buffer at zero extra VRAM.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI3Tied", /*is_unified=*/false, 64 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(tied_path.string().c_str(), mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty() &&
                         model->tok_embd != nullptr && model->output != nullptr &&
                         model->tok_embd == model->output &&
                         model->tok_embd->buffer != nullptr &&
                         !ggml_backend_buffer_is_host(model->tok_embd->buffer),
                         "gov-i-3a: tied Dense tok_embd shared GPU0 output buffer under ssd_homes=true") && ok;
            if (model) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64;
                cp.n_threads = 1; cp.n_threads_batch = 1; cp.ssd_options = opts.get();
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                llama_token toks[4] = { 1, 2, 3, 4 };
                ok = require(ctx != nullptr && llama_decode(ctx.get(), llama_batch_get_one(toks, 4)) == 0,
                             "gov-i-3a: tied GPU0 tok_embd Dense context decoded cleanly") && ok;
            }
        }

        // 3b: Untied embeddings on tight VRAM (64 MiB < 4 GiB) stay on CPU.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI3Tight", /*is_unified=*/false, 64 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(untied_path.string().c_str(), mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty() &&
                         model->tok_embd != nullptr && model->output != nullptr &&
                         model->tok_embd != model->output &&
                         model->tok_embd->buffer != nullptr &&
                         ggml_backend_buffer_is_host(model->tok_embd->buffer),
                         "gov-i-3b: untied Dense tok_embd stayed on CPU on tight VRAM") && ok;
        }

        // 3c: Untied embeddings on spacious VRAM (16 GiB) promote to GPU0.
        {
            gov_streaming_gpu sgpu("FakeGovStreamI3Wide", /*is_unified=*/false, size_t(16) << 30, size_t(16) << 30);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(untied_path.string().c_str(), mp), llama_model_free);
            ok = require(model != nullptr && model->dense_homes() != nullptr && !model->dense_homes()->empty() &&
                         model->tok_embd != nullptr && model->output != nullptr &&
                         model->tok_embd != model->output &&
                         model->tok_embd->buffer != nullptr &&
                         !ggml_backend_buffer_is_host(model->tok_embd->buffer),
                         "gov-i-3c: untied Dense tok_embd promoted to GPU0 with >= 4 GiB headroom") && ok;
            if (model) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64;
                cp.n_threads = 1; cp.n_threads_batch = 1; cp.ssd_options = opts.get();
                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                llama_token toks[4] = { 1, 2, 3, 4 };
                ok = require(ctx != nullptr && llama_decode(ctx.get(), llama_batch_get_one(toks, 4)) == 0,
                             "gov-i-3c: untied GPU0 tok_embd Dense context decoded cleanly") && ok;
            }
        }

        // 3d (F1a): Encoder-only BERT has no output.weight and creates no tied output.
        // Under ssd_homes=true with tight VRAM (2 MiB < 4 MiB token_embd.weight), BERT must
        // NOT take the tied zero-cost bypass and must keep token_embd on CPU so load succeeds.
        {
            const std::filesystem::path bert_path = directory / "gov_i3_bert.gguf";
            gguf_context_ptr g(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_BERT, g.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_BERT));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                    uint32_t(8192)); // 128 x 8192 F32 = 4 MiB
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,                uint32_t(128));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                   uint32_t(2));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,       1e-5f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");
            ms.add_kv(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT,    uint32_t(2));

            std::unique_ptr<ggml_context, decltype(&ggml_free)> w(
                ggml_init({ size_t(16) << 20, nullptr, false }), ggml_free);
            auto add1 = [&](const std::string & nm, int64_t ne0) {
                auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
                ggml_set_name(t, nm.c_str());
                std::fill_n(static_cast<float *>(t->data), ne0, 1.0f);
                gguf_add_tensor(g.get(), t);
            };
            auto add2 = [&](const std::string & nm, int64_t ne0, int64_t ne1) {
                auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
                ggml_set_name(t, nm.c_str());
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(g.get(), t);
            };
            add2("token_embd.weight",     128, 8192);
            add2("token_types.weight",    128, 2);
            add2("position_embd.weight",  128, 128);
            add1("token_embd_norm.weight", 128);
            add1("token_embd_norm.bias",   128);
            for (int il = 0; il < 2; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                add2(p + "attn_q.weight",          128, 128);
                add2(p + "attn_k.weight",          128, 128);
                add2(p + "attn_v.weight",          128, 128);
                add2(p + "attn_output.weight",     128, 128);
                add1(p + "attn_output_norm.weight", 128);
                add1(p + "attn_output_norm.bias",   128);
                add2(p + "ffn_up.weight",          128, 192);
                add2(p + "ffn_down.weight",        192, 128);
                add1(p + "layer_output_norm.weight", 128);
                add1(p + "layer_output_norm.bias",   128);
            }
            const bool wrote_bert = gguf_write_to_file(g.get(), bert_path.string().c_str(), false);
            ok = require(wrote_bert, "gov-i-3d: wrote synthetic BERT GGUF") && ok;

            gov_streaming_gpu sgpu("FakeGovStreamI3Bert", /*is_unified=*/false, 2 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(bert_path.string().c_str(), mp), llama_model_free);
            ok = require(model != nullptr &&
                         model->output == nullptr &&
                         model->tok_embd != nullptr &&
                         model->tok_embd->buffer != nullptr &&
                         ggml_backend_buffer_is_host(model->tok_embd->buffer),
                         "gov-i-3d: encoder-only BERT kept token_embd on CPU under tight VRAM") && ok;
        }

        // 3e (F1b): Single-GPU LLAMA_SPLIT_MODE_ROW where split_buft accepts MUL_MAT (output)
        // but rejects GET_ROWS (tok_embd). Because output and tok_embd resolve to different buffer
        // types, promoting tok_embd would allocate a second 2 MiB copy on GPU0 (4 MiB > 3 MiB free).
        // Under tight VRAM, tok_embd must stay on CPU while output uses split_buft.
        {
            const std::filesystem::path row_tied_path = directory / "gov_i3_row_tied.gguf";
            gguf_context_ptr g(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_LLAMA, g.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(4096)); // 128 x 4096 F32 = 2 MiB
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(512));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            std::unique_ptr<ggml_context, decltype(&ggml_free)> w(
                ggml_init({ size_t(16) << 20, nullptr, false }), ggml_free);
            auto add1 = [&](const std::string & nm, int64_t ne0) {
                auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
                ggml_set_name(t, nm.c_str());
                std::fill_n(static_cast<float *>(t->data), ne0, 1.0f);
                gguf_add_tensor(g.get(), t);
            };
            auto add2 = [&](const std::string & nm, int64_t ne0, int64_t ne1) {
                auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
                ggml_set_name(t, nm.c_str());
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(g.get(), t);
            };
            add2("token_embd.weight", 128, 4096);
            add1("output_norm.weight", 128);
            for (int il = 0; il < 2; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                add1(p + "attn_norm.weight",   128);
                add1(p + "ffn_norm.weight",    128);
                add2(p + "attn_q.weight",      128, 128);
                add2(p + "attn_k.weight",      128, 128);
                add2(p + "attn_v.weight",      128, 128);
                add2(p + "attn_output.weight", 128, 128);
                add2(p + "ffn_gate.weight",    128, 192);
                add2(p + "ffn_up.weight",      128, 192);
                add2(p + "ffn_down.weight",    192, 128);
            }
            const bool wrote_row = gguf_write_to_file(g.get(), row_tied_path.string().c_str(), false);
            ok = require(wrote_row, "gov-i-3e: wrote tied Llama GGUF for split-buft check") && ok;

            gov_streaming_gpu sgpu("FakeGovStreamI3Row", /*is_unified=*/false, 3 * MiB, 256 * MiB,
                                   /*has_host_buft=*/false, /*has_split_buft=*/true);
            sgpu.on_supports_op = [&](const ggml_tensor * op) {
                if (op->op == GGML_OP_GET_ROWS && op->src[0] && op->src[0]->buffer &&
                        ggml_backend_buffer_get_type(op->src[0]->buffer) == &sgpu.split_buft) {
                    return false;
                }
                return fake_fit_gpu::dev_supports_op(&sgpu.device, op);
            };
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_ROW;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(row_tied_path.string().c_str(), mp), llama_model_free);
            ok = require(model != nullptr &&
                         model->output != nullptr &&
                         model->tok_embd != nullptr &&
                         model->tok_embd != model->output &&
                         model->output->buffer != nullptr &&
                         ggml_backend_buffer_get_type(model->output->buffer) == &sgpu.split_buft &&
                         model->tok_embd->buffer != nullptr &&
                         ggml_backend_buffer_is_host(model->tok_embd->buffer),
                         "gov-i-3e: split-buft mismatch under LLAMA_SPLIT_MODE_ROW kept tok_embd on CPU") && ok;
        }

        // 3f (F2): Tied GPT-2 with a separate 4 MiB learned position_embd.weight and only 2 MiB
        // free VRAM (room for the 1 MiB tied output + norms, not for position_embd). Tied promotion
        // must share token_embd with output on GPU0 while keeping position_embd.weight on CPU.
        {
            const std::filesystem::path gpt2_path = directory / "gov_i3_gpt2.gguf";
            gguf_context_ptr g(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_GPT2, g.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,    llm_arch_name(LLM_ARCH_GPT2));
            ms.add_kv(LLM_KV_VOCAB_SIZE,              uint32_t(2048)); // 128 x 2048 F32 = 1 MiB
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,          uint32_t(8192)); // 128 x 8192 F32 = 4 MiB position_embd
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,        uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,             uint32_t(2));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,     uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,    uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS, 1e-5f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "no_vocab");

            std::unique_ptr<ggml_context, decltype(&ggml_free)> w(
                ggml_init({ size_t(16) << 20, nullptr, false }), ggml_free);
            auto add1 = [&](const std::string & nm, int64_t ne0) {
                auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
                ggml_set_name(t, nm.c_str());
                std::fill_n(static_cast<float *>(t->data), ne0, 1.0f);
                gguf_add_tensor(g.get(), t);
            };
            auto add2 = [&](const std::string & nm, int64_t ne0, int64_t ne1) {
                auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
                ggml_set_name(t, nm.c_str());
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(g.get(), t);
            };
            add2("token_embd.weight",    128, 2048);
            add2("position_embd.weight", 128, 8192);
            add1("output_norm.weight",   128);
            add1("output_norm.bias",     128);
            for (int il = 0; il < 2; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                add1(p + "attn_norm.weight",   128);
                add1(p + "attn_norm.bias",     128);
                add2(p + "attn_qkv.weight",    128, 384);
                add1(p + "attn_qkv.bias",      384);
                add2(p + "attn_output.weight", 128, 128);
                add1(p + "attn_output.bias",   128);
                add1(p + "ffn_norm.weight",    128);
                add1(p + "ffn_norm.bias",      128);
                add2(p + "ffn_down.weight",    192, 128);
                add1(p + "ffn_down.bias",      128);
                add2(p + "ffn_up.weight",      128, 192);
                add1(p + "ffn_up.bias",        192);
            }
            const bool wrote_gpt2 = gguf_write_to_file(g.get(), gpt2_path.string().c_str(), false);
            ok = require(wrote_gpt2, "gov-i-3f: wrote tied GPT-2 GGUF with 4 MiB position_embd") && ok;

            gov_streaming_gpu sgpu("FakeGovStreamI3Gpt2", /*is_unified=*/false, 2 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(gpt2_path.string().c_str(), mp), llama_model_free);
            ok = require(model != nullptr &&
                         model->tok_embd != nullptr &&
                         model->output != nullptr &&
                         model->tok_embd == model->output &&
                         model->tok_embd->buffer != nullptr &&
                         !ggml_backend_buffer_is_host(model->tok_embd->buffer) &&
                         model->pos_embd != nullptr &&
                         model->pos_embd->buffer != nullptr &&
                         ggml_backend_buffer_is_host(model->pos_embd->buffer),
                         "gov-i-3f: tied GPT-2 shared token_embd on GPU0 while keeping position_embd on CPU") && ok;
        }

        // 3g (F1 metadata loader): llama_model_init_from_user (ml.files.empty()) synthesizes
        // missing optional weights as F32 and never shares TENSOR_DUPLICATED allocations. With
        // only a 128 x 8192 F16 token_embd.weight (2 MiB) in metadata and 5 MiB free VRAM, the
        // synthesized 4 MiB F32 output fits on GPU0 only if token_embd stays on CPU.
        {
            gguf_context_ptr g(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_LLAMA, g.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(8192)); // F16 tok_embd = 2 MiB, synthesized F32 output = 4 MiB
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(512));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

            std::unique_ptr<ggml_context, decltype(&ggml_free)> w(
                ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }), ggml_free);
            auto * tok_meta = ggml_new_tensor_2d(w.get(), GGML_TYPE_F16, 128, 8192);
            ggml_set_name(tok_meta, "token_embd.weight");
            gguf_add_tensor(g.get(), tok_meta);

            gov_streaming_gpu sgpu("FakeGovStreamI3UserMeta", /*is_unified=*/false, 5 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices      = devs;
            mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes    = true;

            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(g.get(), zero_init_tensor, nullptr, mp), llama_model_free);
            ok = require(model != nullptr &&
                         model->output != nullptr &&
                         model->tok_embd != nullptr &&
                         model->tok_embd != model->output &&
                         model->output->buffer != nullptr &&
                         !ggml_backend_buffer_is_host(model->output->buffer) &&
                         model->tok_embd->buffer != nullptr &&
                         ggml_backend_buffer_is_host(model->tok_embd->buffer),
                         "gov-i-3g: llama_model_init_from_user kept tok_embd on CPU instead of assuming tied sharing") && ok;
        }
    }

    return ok;
}

// Test 16: Dense-only prefill ubatch refit (PR #894) covering:
// - 16a: core refit under working-set pressure without mutating llama_n_ubatch(), plus KV-shrink restore
// - 16b (F1): causal pooled MEAN embeddings never split (reclaim homes to succeed whole-sequence, or refuse before submission)
// - 16c (F2): later-ubatch output growth after n_tokens_prev != 0 keeps normal reclaim recovery, and pre-submit output growth refits cleanly
// - 16d (F3): text refit followed by a 256-token non-causal image without any KV resize
// - 16e (F4): causal MTP draft batches with distinct hidden states never split across dense ubatches
// - 16f (F5): memory-backed non-causal context with n_ctx < n_ubatch reuses scheduler without repeated rebuilds
static bool test_dense_prefill_refit(const std::filesystem::path & directory) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    // Deterministic non-zero tensor initializer so token 1 and token 2 produce distinct hidden
    // states, MEAN embeddings, and logits across both held and evicted/streamed layers.
    auto distinct_init_tensor = [](ggml_tensor * t, void *) {
        const size_t nbytes = ggml_nbytes(t);
        if (t->type != GGML_TYPE_F32) {
            std::vector<uint8_t> zeros(nbytes, 0);
            ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
            return;
        }
        const size_t ne = nbytes / sizeof(float);
        std::vector<float> vals(ne, 0.0f);
        const char * name = t->name;
        if (std::strstr(name, "norm.weight") != nullptr ||
                std::strstr(name, "rope_freqs") != nullptr) {
            std::fill(vals.begin(), vals.end(), 1.0f);
        } else if (std::strcmp(name, "token_embd.weight") == 0) {
            const int64_t n_embd  = t->ne[0];
            const int64_t n_vocab = t->ne[1];
            for (int64_t v = 0; v < n_vocab; ++v) {
                for (int64_t e = 0; e < n_embd; ++e) {
                    if (v == 1) {
                        vals[size_t(v * n_embd + e)] = (e % 2 == 0) ? 1.0f : 0.0f;
                    } else if (v == 2) {
                        vals[size_t(v * n_embd + e)] = (e % 2 == 1) ? 1.0f : 0.0f;
                    } else {
                        vals[size_t(v * n_embd + e)] = 0.25f * float((v + e) % 5);
                    }
                }
            }
        } else if (std::strcmp(name, "output.weight") == 0) {
            const int64_t n_embd  = t->ne[0];
            const int64_t n_vocab = t->ne[1];
            for (int64_t v = 0; v < n_vocab; ++v) {
                for (int64_t e = 0; e < n_embd; ++e) {
                    vals[size_t(v * n_embd + e)] = float(((v * 3 + e) % 17) - 8) * 0.01f;
                }
            }
        }
        ggml_backend_tensor_set(t, vals.data(), 0, nbytes);
    };

    // Streaming fake GPU with dynamic free_vram callback so evicting held llama_dense_homes layers
    // visibly returns VRAM to the scheduler during reserve recovery.
    struct refit_streaming_gpu : fake_fit_gpu {
        int ordinal = 0;
        bool unified_flag = false;
        std::function<void(size_t & free_bytes)> on_memory_query;

        struct transport_state {
            std::vector<ssd::gpu::stream_item> items;
        };
        static refit_streaming_gpu *& active_owner() {
            static refit_streaming_gpu * p = nullptr;
            return p;
        }
        static void * transport_create(const ssd::runtime_services *, int, char *, size_t) noexcept {
            return new (std::nothrow) transport_state();
        }
        static void transport_quiesce(void *) noexcept {}
        static void transport_destroy(void * ptr) noexcept {
            delete static_cast<transport_state *>(ptr);
        }
        static bool transport_stream_plan(
                void * ptr, const ssd::gpu::stream_item * items, size_t n, uint64_t, uint64_t, void *) noexcept {
            auto * st = static_cast<transport_state *>(ptr);
            st->items.assign(items, items + n);
            return true;
        }
        static bool transport_stream_use(void * ptr, size_t idx, void *, bool * ahead) noexcept {
            auto * st = static_cast<transport_state *>(ptr);
            if (idx >= st->items.size()) { return false; }
            const auto & item = st->items[idx];
            if (item.device && item.host && item.bytes > 0) {
                std::memcpy(item.device, item.host, item.bytes);
            }
            if (ahead) { *ahead = false; }
            return true;
        }
        static bool transport_stream_release(void *, size_t, void *) noexcept { return true; }
        static bool transport_stream_files(void *, const ssd::gpu::stream_file *, size_t) noexcept { return true; }
        static bool provider_is_unified(int) { return active_owner() ? active_owner()->unified_flag : false; }
        static int provider_ordinal(ggml_backend_t b) {
            return (b && b->device && b->device->context)
                ? static_cast<refit_streaming_gpu *>(b->device->context)->ordinal : -1;
        }
        static bool provider_attach_services(ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept {
            return true;
        }
        static void * provider_stream(ggml_backend_t) { return nullptr; }
        static const ssd::gpu::provider_v1 * get_provider() {
            static const ssd::gpu::transport_v2 t = []() {
                ssd::gpu::transport_v2 x = {};
                x.version               = 3;
                x.size                  = sizeof(x);
                x.runtime_services_size = sizeof(ssd::runtime_services);
                x.create                = transport_create;
                x.quiesce               = transport_quiesce;
                x.destroy               = transport_destroy;
                x.stream_plan           = transport_stream_plan;
                x.stream_use            = transport_stream_use;
                x.stream_release        = transport_stream_release;
                x.stream_files          = transport_stream_files;
                return x;
            }();
            static const ssd_vram_tier_api api = {};
            static const ssd_vram_residency_api res = {};
            static const ssd_vram_prefill_api pre = {};
            static const ssd::gpu::settings_api set = {};
            static const ssd::gpu::provider_v1 p = []() {
                ssd::gpu::provider_v1 x = {};
                x.version           = 2;
                x.size              = sizeof(x);
                x.api               = &api;
                x.residency         = &res;
                x.prefill           = &pre;
                x.settings          = &set;
                x.transport         = &t;
                x.device_is_unified = provider_is_unified;
                x.device_ordinal    = provider_ordinal;
                x.attach_services   = provider_attach_services;
                x.stream            = provider_stream;
                return x;
            }();
            return &p;
        }
        static const char * buft_name(ggml_backend_buffer_type_t b) {
            return static_cast<refit_streaming_gpu *>(b->device->context)->name.c_str();
        }
        static const char * growable_buft_name(ggml_backend_buffer_type_t b) {
            return static_cast<refit_streaming_gpu *>(b->device->context)->growable_name.c_str();
        }
        static void dev_memory_hook(ggml_backend_dev_t dev, size_t * free, size_t * total) {
            auto * self = static_cast<refit_streaming_gpu *>(dev->context);
            *free  = self->free_vram;
            *total = self->total_vram;
            if (self->on_memory_query) {
                self->on_memory_query(*free);
            }
        }
        static bool dev_shares_host_memory(ggml_backend_dev_t dev) {
            return dev && dev->context && static_cast<refit_streaming_gpu *>(dev->context)->unified_flag;
        }
        static void * proc_address(ggml_backend_reg_t reg, const char * proc) {
            if (std::strcmp(proc, "ggml_backend_ssd_provider_v1") == 0) {
                return reinterpret_cast<void *>(&get_provider);
            }
            if (std::strcmp(proc, "ggml_backend_ssd_dev_shares_host_memory") == 0) {
                return reinterpret_cast<void *>(&dev_shares_host_memory);
            }
            return fake_fit_gpu::reg_get_proc_address(reg, proc);
        }
        std::string growable_name;
        refit_streaming_gpu(std::string dev_name_in, bool is_unified, size_t free_bytes, size_t total_bytes)
            : fake_fit_gpu(std::move(dev_name_in), GGML_BACKEND_DEVICE_TYPE_GPU, free_bytes, total_bytes),
              unified_flag(is_unified),
              growable_name(name + "_Growable") {
            buft.iface.get_name          = buft_name;
            growable_buft.iface.get_name = growable_buft_name;
            reg.iface.get_proc_address   = proc_address;
            device.iface.get_memory      = dev_memory_hook;
            active_owner() = this;
        }
    };

    auto make_refit_gguf = [](uint32_t n_vocab, uint32_t n_ctx_train, uint32_t n_embd, uint32_t n_ff) {
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(4));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
        return gguf;
    };

    char err[256] = {};
    std::string spill_json = "[\"" + directory.u8string() + "\"]";
    llama_ssd_override ovs[] = {
        { "kv.spill_directory", spill_json.c_str() },
    };
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, ovs, 1, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    ok = require(opts != nullptr, "16: SSD options created") && ok;
    if (!opts) {
        return ok;
    }

    // --- 16a: Core dense refit under working-set pressure + separate configured capacity ---
    {
        fake_fit_gpu igpu("FakeDenseRefitGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
        auto model = make_real_tiny_llama(&igpu.device, 4, 16384);
        ok = require(model != nullptr, "16a: dense model created") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 2048;
            cp.n_ubatch        = 512;
            cp.type_k          = GGML_TYPE_Q8_0;
            cp.type_v          = GGML_TYPE_Q8_0;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr && llama_n_ubatch(ctx.get()) == 512 &&
                         ctx->dense_active_ubatch() == 512,
                         "16a: dense context initialized with configured & active ubatch == 512") && ok;
            if (ctx) {
                ok = require(llama_ssd_prefill_phase(ctx.get(), true, 10000, 10000),
                             "16a: grew KV to 16384 cells via prefill phase") && ok;
                (void) llama_ssd_prefill_phase(ctx.get(), false, 0, 0);

                igpu.free_vram = 1 * MiB;
                std::vector<llama_token> tokens(1200, 1);
                llama_batch batch = llama_batch_get_one(tokens.data(), int32_t(tokens.size()));
                const int rc = llama_decode(ctx.get(), batch);
                ok = require(rc == 0, "16a: dense prompt decode succeeded after dense_prefill_refit") && ok;
                ok = require(llama_n_ubatch(ctx.get()) == 512,
                             "16a: configured llama_n_ubatch() stayed 512 after text refit") && ok;
                ok = require(ctx->dense_active_ubatch() < 512 && ctx->dense_active_ubatch() >= 1,
                             "16a: dense_active_ubatch() shrank below 512 under pressure") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr && kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 0,
                             "16a: dense_prefill_refit preserved resident KV with zero SSD spill") && ok;

                // Restore free VRAM, clear KV, and shrink KV cells: active ubatch restores to 512.
                igpu.free_vram = 64 * MiB;
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                const bool phase_ok = llama_ssd_prefill_phase(ctx.get(), true, 16, 16);
                ok = require(phase_ok && ctx->dense_active_ubatch() == 512 && llama_n_ubatch(ctx.get()) == 512,
                             "16a: fit_prefill_cells restored active dense ubatch to 512") && ok;
                (void) llama_ssd_prefill_phase(ctx.get(), false, 0, 0);
            }
        }
    }

    // --- 16b (F1): Causal pooled MEAN embeddings must execute single-pass or refuse cleanly ---
    {
        constexpr uint32_t k_embd  = 128;
        constexpr uint32_t k_vocab = 64;
        std::vector<llama_token> mixed_512(512, 1);
        for (size_t i = 256; i < 512; ++i) { mixed_512[i] = 2; }
        std::vector<llama_token> second_256(256, 2);

        // Compute unpressured whole-sequence reference MEAN embedding and second-half-only MEAN.
        std::vector<float> ref_full(k_embd, 0.0f);
        std::vector<float> ref_half(k_embd, 0.0f);
        {
            fake_fit_gpu ref_gpu("FakeDenseMeanRef", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
            auto gguf = make_refit_gguf(k_vocab, 1024, k_embd, 256);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &ref_gpu.device, nullptr };
            mp.devices = devs;
            mp.n_gpu_layers = 999;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), distinct_init_tensor, nullptr, mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 1024;
            cp.n_batch         = 512;
            cp.n_ubatch        = 512;
            cp.embeddings      = true;
            cp.pooling_type    = LLAMA_POOLING_TYPE_MEAN;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr, "16b: reference MEAN context created") && ok;
            if (ctx) {
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(mixed_512.data(), 512)) == 0,
                             "16b: reference full-512 MEAN decode succeeded") && ok;
                const float * e_full = llama_get_embeddings_seq(ctx.get(), 0);
                ok = require(e_full != nullptr, "16b: reference full-512 embedding present") && ok;
                if (e_full) { ref_full.assign(e_full, e_full + k_embd); }

                llama_memory_clear(llama_get_memory(ctx.get()), true);
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(second_256.data(), 256)) == 0,
                             "16b: reference second-half-256 MEAN decode succeeded") && ok;
                const float * e_half = llama_get_embeddings_seq(ctx.get(), 0);
                ok = require(e_half != nullptr, "16b: reference second-half-256 embedding present") && ok;
                if (e_half) { ref_half.assign(e_half, e_half + k_embd); }

                float max_sep = 0.0f;
                for (uint32_t i = 0; i < k_embd; ++i) {
                    max_sep = std::max(max_sep, std::fabs(ref_full[i] - ref_half[i]));
                }
                ok = require(max_sep > 0.25f,
                             "16b: whole-sequence MEAN differs strongly from second-half MEAN") && ok;
            }
        }

        // 16b-1: Under reclaimable dense_homes pressure, causal MEAN must NOT split: eviction
        // protection is disabled, homes evict so 512 tokens run single-pass, matching ref_full.
        {
            refit_streaming_gpu sgpu("FakeDenseMeanF1Homes", /*is_unified=*/true, 128 * MiB, 256 * MiB);
            auto gguf = make_refit_gguf(k_vocab, 1024, k_embd, 256);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices = devs;
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), distinct_init_tensor, nullptr, mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 1024;
            cp.n_batch         = 512;
            cp.n_ubatch        = 512;
            cp.embeddings      = true;
            cp.pooling_type    = LLAMA_POOLING_TYPE_MEAN;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr && model->dense_homes() != nullptr &&
                         model->dense_homes()->held_bytes() > 0,
                         "16b-1: streaming MEAN context initialized with held dense_homes") && ok;
            if (ctx) {
                const size_t initial_held = model->dense_homes()->held_bytes();
                // Trigger fresh re-reserve under tight free VRAM (512 KiB) where 512-token MEAN
                // cannot fit while all homes are held, but fits as soon as dense_homes evicts.
                ctx->set_embeddings(false);
                ctx->set_embeddings(true);
                sgpu.on_memory_query = [&](size_t & free_out) {
                    const size_t cur_held = model->dense_homes()->held_bytes();
                    const size_t freed = initial_held > cur_held ? (initial_held - cur_held) : 0;
                    free_out = 512 * 1024 + (freed > 0 ? 32 * MiB : 0);
                };
                const int rc = llama_decode(ctx.get(), llama_batch_get_one(mixed_512.data(), 512));
                sgpu.on_memory_query = nullptr;
                ok = require(rc == 0,
                             "16b-1: causal MEAN decoded whole sequence via home eviction instead of splitting") && ok;
                ok = require(model->dense_homes()->held_bytes() < initial_held &&
                             ctx->dense_active_ubatch() == 512 && llama_n_ubatch(ctx.get()) == 512,
                             "16b-1: homes evicted and active ubatch stayed 512 for causal MEAN") && ok;
                const float * got = llama_get_embeddings_seq(ctx.get(), 0);
                ok = require(got != nullptr, "16b-1: pooled MEAN embedding returned") && ok;
                if (got) {
                    float max_err_full = 0.0f;
                    float max_err_half = 0.0f;
                    for (uint32_t i = 0; i < k_embd; ++i) {
                        max_err_full = std::max(max_err_full, std::fabs(got[i] - ref_full[i]));
                        max_err_half = std::max(max_err_half, std::fabs(got[i] - ref_half[i]));
                    }
                    ok = require(max_err_full < 1e-4f && max_err_half > 0.25f,
                                 "16b-1: causal MEAN matched whole-sequence reference (not second-half chunk)") && ok;
                }
            }
        }

        // 16b-2: With no reclaimable homes and insufficient VRAM for 512 tokens, causal MEAN must
        // refuse cleanly before submission with zero KV positions committed and ubatch unchanged.
        {
            fake_fit_gpu igpu("FakeDenseMeanF1Refuse", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
            auto gguf = make_refit_gguf(k_vocab, 1024, k_embd, 256);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
            mp.devices = devs;
            mp.n_gpu_layers = 999;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), distinct_init_tensor, nullptr, mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 1024;
            cp.n_batch         = 512;
            cp.n_ubatch        = 512;
            cp.embeddings      = true;
            cp.pooling_type    = LLAMA_POOLING_TYPE_MEAN;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr, "16b-2: unpressured MEAN context initialized") && ok;
            if (ctx) {
                ctx->set_embeddings(false);
                ctx->set_embeddings(true);
                igpu.free_vram = 512 * 1024; // cannot fit 512-token MEAN graph
                const int rc = llama_decode(ctx.get(), llama_batch_get_one(mixed_512.data(), 512));
                ok = require(rc != 0,
                             "16b-2: causal MEAN refused cleanly when single-pass 512-token graph cannot fit") && ok;
                ok = require(ctx->get_memory()->seq_pos_max(0) == -1 &&
                             ctx->dense_active_ubatch() == 512 && llama_n_ubatch(ctx.get()) == 512,
                             "16b-2: refusal committed zero KV positions and left ubatch at 512") && ok;
            }
        }
    }

    // --- 16c (F2): Output growth on later ubatch (n_tokens_prev != 0) & first ubatch (== 0) ---
    {
        constexpr uint32_t k_vocab = 2048;
        constexpr uint32_t k_embd  = 128;
        constexpr uint32_t k_ff    = 256;
        // 1,024-token batch = two 512-token ubatches:
        // ubatch 1 requests 1 logit row (row 0); ubatch 2 requests all 512 logit rows (512..1023).
        auto make_two_ubatch_1024 = []() {
            llama_batch b = llama_batch_init(1024, 0, 1);
            b.n_tokens = 1024;
            for (int32_t i = 0; i < 1024; ++i) {
                b.token[i]    = (i % 2 == 0) ? 1 : 2;
                b.pos[i]      = i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i]   = (i == 0 || i >= 512) ? 1 : 0;
            }
            return b;
        };

        // Reference logits on unpressured context.
        std::vector<float> ref_logit_0(k_vocab, 0.0f);
        std::vector<float> ref_logit_512(k_vocab, 0.0f);
        std::vector<float> ref_logit_1023(k_vocab, 0.0f);
        {
            fake_fit_gpu ref_gpu("FakeDenseF2Ref", GGML_BACKEND_DEVICE_TYPE_IGPU, 128 * MiB, 256 * MiB);
            auto gguf = make_refit_gguf(k_vocab, 2048, k_embd, k_ff);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &ref_gpu.device, nullptr };
            mp.devices = devs;
            mp.n_gpu_layers = 999;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), distinct_init_tensor, nullptr, mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 2048;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 512;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            llama_batch b = make_two_ubatch_1024();
            ok = require(ctx != nullptr && llama_decode(ctx.get(), b) == 0,
                         "16c: reference 1024-token two-ubatch decode succeeded") && ok;
            if (ctx) {
                const float * l0    = llama_get_logits_ith(ctx.get(), 0);
                const float * l512  = llama_get_logits_ith(ctx.get(), 512);
                const float * l1023 = llama_get_logits_ith(ctx.get(), 1023);
                ok = require(l0 && l512 && l1023, "16c: reference logits rows 0, 512, 1023 present") && ok;
                if (l0 && l512 && l1023) {
                    ref_logit_0.assign(l0, l0 + k_vocab);
                    ref_logit_512.assign(l512, l512 + k_vocab);
                    ref_logit_1023.assign(l1023, l1023 + k_vocab);
                }
            }
            llama_batch_free(b);
        }

        // 16c-1: Streaming GPU with reclaimable dense_homes:
        // free_vram fits ubatch 1 (512 tokens, 1 output) while homes stay held, fails ubatch 2
        // (512 tokens, 512 outputs = +4 MiB logits) until dense_homes evicts. Because
        // n_tokens_prev == 512 != 0 on ubatch 2, dense eviction suppression must be OFF so normal
        // home eviction runs and all 513 requested logits + 1,024 KV positions succeed.
        {
            refit_streaming_gpu sgpu("FakeDenseF2Stream", /*is_unified=*/true, 128 * MiB, 256 * MiB);
            auto gguf = make_refit_gguf(k_vocab, 2048, k_embd, k_ff);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices = devs;
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), distinct_init_tensor, nullptr, mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 2048;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 512;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr && model->dense_homes() != nullptr &&
                         model->dense_homes()->held_bytes() > 0,
                         "16c-1: streaming context initialized with held dense_homes") && ok;
            if (ctx) {
                const size_t initial_held = model->dense_homes()->held_bytes();
                // Measure exact 1-output GPU compute buffer size; 512 outputs adds >= 4 MiB.
                const size_t compute_1out = ctx->get_sched()
                    ? ggml_backend_sched_get_buffer_size(ctx->get_sched(), ctx->get_sched() ? ggml_backend_sched_get_backend(ctx->get_sched(), 0) : nullptr)
                    : 2 * MiB;
                const size_t tight_free = compute_1out + 1 * MiB;
                sgpu.on_memory_query = [&](size_t & free_out) {
                    const size_t cur_held = model->dense_homes()->held_bytes();
                    const size_t freed = initial_held > cur_held ? (initial_held - cur_held) : 0;
                    free_out = tight_free + (freed > 0 ? 32 * MiB : 0);
                };
                llama_batch b = make_two_ubatch_1024();
                const int rc = llama_decode(ctx.get(), b);
                sgpu.on_memory_query = nullptr;
                llama_batch_free(b);

                ok = require(rc == 0,
                             "16c-1: later-ubatch output growth succeeded via normal home eviction (did not return -2)") && ok;
                ok = require(model->dense_homes()->held_bytes() < initial_held,
                             "16c-1: reclaimable dense_homes evicted during second ubatch output growth") && ok;
                ok = require(ctx->get_memory()->seq_pos_max(0) == 1023,
                             "16c-1: all 1024 KV positions committed") && ok;
                bool all_rows_present = true;
                for (int32_t i = 512; i < 1024; ++i) {
                    const float * row = llama_get_logits_ith(ctx.get(), i);
                    if (!row || !std::isfinite(row[0])) {
                        all_rows_present = false;
                        break;
                    }
                }
                const float * got_0    = llama_get_logits_ith(ctx.get(), 0);
                const float * got_512  = llama_get_logits_ith(ctx.get(), 512);
                const float * got_1023 = llama_get_logits_ith(ctx.get(), 1023);
                float max_diff = 0.0f;
                if (got_0 && got_512 && got_1023) {
                    for (uint32_t v = 0; v < k_vocab; ++v) {
                        max_diff = std::max(max_diff, std::fabs(got_0[v]    - ref_logit_0[v]));
                        max_diff = std::max(max_diff, std::fabs(got_512[v]  - ref_logit_512[v]));
                        max_diff = std::max(max_diff, std::fabs(got_1023[v] - ref_logit_1023[v]));
                    }
                }
                ok = require(all_rows_present && got_0 && got_512 && got_1023 && max_diff < 1e-4f,
                             "16c-1: all 513 requested logits present and match unpressured reference") && ok;
            }
        }

        // 16c-2: Output growth on ubatch 1 (n_tokens_prev == 0) with no reclaimable homes:
        // dense_prefill_refit() must account for all outputs, shrink dense_text_ubatch, re-split
        // cleanly via refit=true (never executing oversized 512-row ubatch), and return all 512 logits.
        {
            fake_fit_gpu igpu("FakeDenseF2First", GGML_BACKEND_DEVICE_TYPE_IGPU, 128 * MiB, 256 * MiB);
            auto gguf = make_refit_gguf(k_vocab, 2048, k_embd, k_ff);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
            mp.devices = devs;
            mp.n_gpu_layers = 999;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_init_from_user(gguf.get(), distinct_init_tensor, nullptr, mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 2048;
            cp.n_batch         = 512;
            cp.n_ubatch        = 512;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr, "16c-2: first-ubatch output-growth context initialized") && ok;
            if (ctx) {
                // 512 outputs needs >= 4 MiB logits + compute; 128 outputs needs ~1 MiB logits + compute.
                igpu.free_vram = 4 * MiB;
                llama_batch b = llama_batch_init(512, 0, 1);
                b.n_tokens = 512;
                for (int32_t i = 0; i < 512; ++i) {
                    b.token[i]     = (i % 2 == 0) ? 1 : 2;
                    b.pos[i]       = i;
                    b.n_seq_id[i]  = 1;
                    b.seq_id[i][0] = 0;
                    b.logits[i]    = 1;
                }
                const int rc = llama_decode(ctx.get(), b);
                llama_batch_free(b);
                ok = require(rc == 0 && ctx->dense_active_ubatch() < 512 && llama_n_ubatch(ctx.get()) == 512 &&
                             ctx->get_memory()->seq_pos_max(0) == 511,
                             "16c-2: pre-submit output growth refit & re-split cleanly with llama_n_ubatch == 512") && ok;
                bool all_512_finite = true;
                for (int32_t i = 0; i < 512; ++i) {
                    const float * row = llama_get_logits_ith(ctx.get(), i);
                    if (!row || !std::isfinite(row[0])) {
                        all_512_finite = false;
                        break;
                    }
                }
                ok = require(all_512_finite, "16c-2: all 512 requested output logits finite after refit") && ok;
            }
        }
    }

    // --- 16d (F3): Text refit followed by 256-token non-causal image WITHOUT KV resize ---
    {
        fake_fit_gpu igpu("FakeDenseF3Image", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
        auto model = make_real_tiny_llama(&igpu.device, 4, 8192);
        ok = require(model != nullptr, "16d: dense model created for text->image test") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 2048;
            cp.n_ubatch        = 512;
            cp.type_k          = GGML_TYPE_Q8_0;
            cp.type_v          = GGML_TYPE_Q8_0;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr && llama_n_ubatch(ctx.get()) == 512,
                         "16d: initialized with configured n_ubatch == 512") && ok;
            if (ctx) {
                // Step 1: Refit a 600-token causal text prompt (> initial 512 reserve horizon so
                // sched_reserve() runs under tight 640 KiB VRAM, below the ~850 KiB 256-token
                // graph) -> active ubatch shrinks <= 128 while configured llama_n_ubatch() stays 512.
                igpu.free_vram = 640 * 1024;
                std::vector<llama_token> text_600(600, 1);
                const int rc_text = llama_decode(ctx.get(), llama_batch_get_one(text_600.data(), 600));
                ok = require(rc_text == 0 && ctx->dense_active_ubatch() <= 128 &&
                             llama_n_ubatch(ctx.get()) == 512,
                             "16d: text refit shrank active ubatch <= 128 while keeping llama_n_ubatch == 512") && ok;

                // Step 2: Restore free VRAM WITHOUT clearing or resizing KV, then submit a
                // 256-token non-causal image chunk (matching mtmd-helper.cpp:284-295).
                const uint32_t mem_gen_before = ctx->get_memory()->get_generation();
                igpu.free_vram = 64 * MiB;
                ok = require(llama_n_ubatch(ctx.get()) >= 256,
                             "16d: mtmd-helper admission check llama_n_ubatch() >= 256 passes") && ok;
                llama_set_causal_attn(ctx.get(), false);
                llama_batch img = llama_batch_init(256, 0, 1);
                img.n_tokens = 256;
                for (int32_t i = 0; i < 256; ++i) {
                    img.token[i]     = 2;
                    img.pos[i]       = 600 + i;
                    img.n_seq_id[i]  = 1;
                    img.seq_id[i][0] = 0;
                    img.logits[i]    = (i == 255) ? 1 : 0;
                }
                const int rc_img = llama_decode(ctx.get(), img);
                llama_batch_free(img);
                llama_set_causal_attn(ctx.get(), true);

                ok = require(rc_img == 0,
                             "16d: 256-token non-causal image decoded cleanly after text refit without KV resize") && ok;
                ok = require(ctx->get_memory()->get_generation() == mem_gen_before &&
                             ctx->get_memory()->seq_pos_max(0) == 855,
                             "16d: image ran within the exact same KV allocation (no KV resize)") && ok;
                ok = require(ctx->dense_active_ubatch() == 512 && llama_n_ubatch(ctx.get()) == 512,
                             "16d: full 512-token capacity restored once full reserve succeeded") && ok;

                // Follow-up causal text token continues cleanly.
                llama_token next_tok = 1;
                llama_batch tail = llama_batch_init(1, 0, 1);
                tail.n_tokens = 1;
                tail.token[0] = next_tok;
                tail.pos[0] = 856;
                tail.n_seq_id[0] = 1;
                tail.seq_id[0][0] = 0;
                tail.logits[0] = 1;
                ok = require(llama_decode(ctx.get(), tail) == 0 && ctx->get_memory()->seq_pos_max(0) == 856,
                             "16d: follow-up causal decode succeeded after image") && ok;
                llama_batch_free(tail);
            }
        }
    }

    // --- 16e (F4): Causal MTP draft batches with distinct hidden states must never split ---
    {
        constexpr uint32_t k_vocab = 64;
        constexpr uint32_t k_embd  = 128;
        constexpr uint32_t k_ff    = 256;
        constexpr uint32_t k_head  = 2;
        const auto eagle3_path = directory / "dense-f4-eagle3.gguf";
        {
            gguf_context_ptr gguf(gguf_init_empty());
            llama_model_saver ms(LLM_ARCH_EAGLE3, gguf.get());
            ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_EAGLE3));
            ms.add_kv(LLM_KV_VOCAB_SIZE,                  k_vocab);
            ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(1024));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            k_embd);
            ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(1));
            ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         k_ff);
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        k_head);
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     k_head);
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        k_embd / k_head);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      k_embd / k_head);
            ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
            ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
            const int32_t target_layers[3] = { 0, 1, 2 };
            gguf_set_arr_data(gguf.get(), LLM_KV(LLM_ARCH_EAGLE3)(LLM_KV_TARGET_LAYERS).c_str(),
                GGUF_TYPE_INT32, target_layers, 3);
            ms.add_kv(LLM_KV_TARGET_HIDDEN_SIZE,          k_embd);
            ms.add_kv(LLM_KV_NORM_BEFORE_RESIDUAL,        false);
            ms.add_kv(LLM_KV_NORM_BEFORE_FC,              false);

            std::unique_ptr<ggml_context, decltype(&ggml_free)> w(
                ggml_init({ size_t(16) << 20, nullptr, false }), ggml_free);
            auto add1 = [&](const std::string & nm, int64_t ne0, float val) {
                auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
                ggml_set_name(t, nm.c_str());
                std::fill_n(static_cast<float *>(t->data), ne0, val);
                gguf_add_tensor(gguf.get(), t);
            };
            auto add2_zero = [&](const std::string & nm, int64_t ne0, int64_t ne1) {
                auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
                ggml_set_name(t, nm.c_str());
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(gguf.get(), t);
            };
            auto add2_pattern = [&](const std::string & nm, int64_t ne0, int64_t ne1) {
                auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
                ggml_set_name(t, nm.c_str());
                float * dst = static_cast<float *>(t->data);
                for (int64_t r = 0; r < ne1; ++r) {
                    for (int64_t c = 0; c < ne0; ++c) {
                        dst[size_t(r * ne0 + c)] = float(((r * 3 + c) % 17) - 8) * 0.02f;
                    }
                }
                gguf_add_tensor(gguf.get(), t);
            };
            add2_pattern("token_embd.weight", k_embd, k_vocab);
            add1("output_norm.weight", k_embd, 1.0f);
            add2_pattern("output.weight", k_embd, k_vocab);
            add2_zero("fc.weight", 3 * k_embd, k_embd);
            add1("blk.0.attn_norm.weight",   k_embd, 1.0f);
            add1("blk.0.attn_norm_2.weight", k_embd, 1.0f);
            add2_zero("blk.0.attn_q.weight",      2 * k_embd, k_embd);
            add2_zero("blk.0.attn_k.weight",      2 * k_embd, k_embd);
            add2_zero("blk.0.attn_v.weight",      2 * k_embd, k_embd);
            add2_zero("blk.0.attn_output.weight", k_embd, k_embd);
            add1("blk.0.ffn_norm.weight",    k_embd, 1.0f);
            add2_zero("blk.0.ffn_gate.weight", k_embd, k_ff);
            add2_zero("blk.0.ffn_up.weight",   k_embd, k_ff);
            add2_zero("blk.0.ffn_down.weight", k_ff, k_embd);
            ok = require(gguf_write_to_file(gguf.get(), eagle3_path.string().c_str(), false),
                         "16e: wrote synthetic EAGLE3 MTP draft GGUF") && ok;
        }

        auto make_mtp_batch_256 = []() {
            llama_batch b = llama_batch_init(256, 0, 1);
            b.n_tokens = 256;
            for (int32_t i = 0; i < 256; ++i) {
                b.token[i]     = llama_token((i % 8) + 1);
                b.pos[i]       = i;
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = 0;
                b.logits[i]    = (i == 255) ? 1 : 0;
            }
            return b;
        };
        // Distinct hidden states: rows 0..127 put +1 on even dims, rows 128..255 put +1 on odd dims.
        std::vector<float> h_distinct(size_t(256) * k_embd, 0.0f);
        std::vector<float> h_dup_first(size_t(256) * k_embd, 0.0f);
        for (size_t r = 0; r < 256; ++r) {
            for (size_t e = 0; e < k_embd; ++e) {
                const float pat_a = (e % 2 == 0) ? 1.0f : 0.0f;
                const float pat_b = (e % 2 == 1) ? 1.0f : 0.0f;
                h_distinct[r * k_embd + e]  = (r < 128) ? pat_a : pat_b;
                h_dup_first[r * k_embd + e] = pat_a;
            }
        }

        // Compute unpressured unsplit 256-row reference vs duplicated-first-half corrupted reference.
        std::vector<float> ref_logits(k_vocab, 0.0f);
        std::vector<float> dup_logits(k_vocab, 0.0f);
        std::vector<float> ref_hnext(k_embd, 0.0f);
        std::vector<float> dup_hnext(k_embd, 0.0f);
        {
            fake_fit_gpu ref_gpu("FakeDenseF4Ref", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &ref_gpu.device, nullptr };
            mp.devices = devs;
            mp.n_gpu_layers = 999;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(eagle3_path.string().c_str(), mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx              = 1024;
            cp.n_batch            = 512;
            cp.n_ubatch           = 512;
            cp.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads          = 1;
            cp.n_threads_batch    = 1;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr, "16e: reference EAGLE3 context created") && ok;
            if (ctx) {
                llama_set_embeddings_nextn(ctx.get(), true, false);
                llama_batch b = make_mtp_batch_256();
                ok = require(llama_decode_mtp(ctx.get(), b, h_distinct.data()) == 0,
                             "16e: reference unsplit 256-row MTP draft succeeded") && ok;
                const float * rl = llama_get_logits_ith(ctx.get(), 255);
                const float * rh = llama_get_embeddings_nextn_ith(ctx.get(), 255);
                ok = require(rl != nullptr && rh != nullptr, "16e: reference row-255 outputs present") && ok;
                if (rl && rh) {
                    ref_logits.assign(rl, rl + k_vocab);
                    ref_hnext.assign(rh, rh + k_embd);
                }

                llama_memory_clear(llama_get_memory(ctx.get()), true);
                ok = require(llama_decode_mtp(ctx.get(), b, h_dup_first.data()) == 0,
                             "16e: duplicated-first-half 256-row MTP draft succeeded") && ok;
                const float * dl = llama_get_logits_ith(ctx.get(), 255);
                const float * dh = llama_get_embeddings_nextn_ith(ctx.get(), 255);
                if (dl && dh) {
                    dup_logits.assign(dl, dl + k_vocab);
                    dup_hnext.assign(dh, dh + k_embd);
                }
                llama_batch_free(b);

                float sep_l = 0.0f, sep_h = 0.0f;
                for (uint32_t i = 0; i < k_vocab; ++i) { sep_l = std::max(sep_l, std::fabs(ref_logits[i] - dup_logits[i])); }
                for (uint32_t i = 0; i < k_embd;  ++i) { sep_h = std::max(sep_h, std::fabs(ref_hnext[i]  - dup_hnext[i])); }
                ok = require(sep_l > 0.05f && sep_h > 0.5f,
                             "16e: distinct second-half hidden states separate strongly from duplicated first half") && ok;
            }
        }

        // 16e-1: Under reclaimable dense_homes pressure, 256-row llama_decode_mtp must NOT shrink
        // dense_active_ubatch or split: it evicts homes, runs unsplit, and matches ref_logits/ref_hnext.
        {
            refit_streaming_gpu sgpu("FakeDenseF4Homes", /*is_unified=*/true, 128 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &sgpu.device, nullptr };
            mp.devices = devs;
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.n_gpu_layers = 999;
            mp.ssd_homes = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(eagle3_path.string().c_str(), mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx              = 1024;
            cp.n_batch            = 512;
            cp.n_ubatch           = 512;
            cp.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads          = 1;
            cp.n_threads_batch    = 1;
            cp.ssd_options        = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr && model->dense_homes() != nullptr &&
                         model->dense_homes()->held_bytes() > 0,
                         "16e-1: streaming EAGLE3 context initialized with held dense_homes") && ok;
            if (ctx) {
                llama_set_embeddings_nextn(ctx.get(), true, false);
                const size_t initial_held = model->dense_homes()->held_bytes();
                const size_t compute_512 = ctx->get_sched()
                    ? ggml_backend_sched_get_buffer_size(ctx->get_sched(), ggml_backend_sched_get_backend(ctx->get_sched(), 0))
                    : 2 * MiB;
                // Force fresh re-reserve with VRAM tight enough that 512 fails (while 128 would fit)
                // until dense_homes evicts.
                ctx->set_embeddings(true);
                ctx->set_embeddings(false);
                const size_t tight_free = compute_512 / 2;
                sgpu.on_memory_query = [&](size_t & free_out) {
                    const size_t cur_held = model->dense_homes()->held_bytes();
                    const size_t freed = initial_held > cur_held ? (initial_held - cur_held) : 0;
                    free_out = tight_free + (freed > 0 ? 32 * MiB : 0);
                };
                llama_batch b = make_mtp_batch_256();
                const int rc = llama_decode_mtp(ctx.get(), b, h_distinct.data());
                sgpu.on_memory_query = nullptr;
                llama_batch_free(b);

                ok = require(rc == 0 && model->dense_homes()->held_bytes() < initial_held &&
                             ctx->dense_active_ubatch() == 512 && llama_n_ubatch(ctx.get()) == 512,
                             "16e-1: llama_decode_mtp evicted homes and stayed unsplit at ubatch == 512") && ok;
                const float * gl = llama_get_logits_ith(ctx.get(), 255);
                const float * gh = llama_get_embeddings_nextn_ith(ctx.get(), 255);
                ok = require(gl != nullptr && gh != nullptr, "16e-1: row-255 MTP outputs returned") && ok;
                if (gl && gh) {
                    float err_ref_l = 0.0f, err_dup_l = 0.0f, err_ref_h = 0.0f, err_dup_h = 0.0f;
                    for (uint32_t i = 0; i < k_vocab; ++i) {
                        err_ref_l = std::max(err_ref_l, std::fabs(gl[i] - ref_logits[i]));
                        err_dup_l = std::max(err_dup_l, std::fabs(gl[i] - dup_logits[i]));
                    }
                    for (uint32_t i = 0; i < k_embd; ++i) {
                        err_ref_h = std::max(err_ref_h, std::fabs(gh[i] - ref_hnext[i]));
                        err_dup_h = std::max(err_dup_h, std::fabs(gh[i] - dup_hnext[i]));
                    }
                    ok = require(err_ref_l < 1e-4f && err_ref_h < 1e-4f &&
                                 err_dup_l > 0.05f && err_dup_h > 0.5f,
                                 "16e-1: unsplit MTP draft matched reference hidden states (never duplicated rows 0..127)") && ok;
                }
            }
        }

        // 16e-2: With no reclaimable homes and VRAM too tight for 512 tokens, llama_decode_mtp
        // must refuse cleanly rather than splitting with corrupted hidden states.
        {
            fake_fit_gpu igpu("FakeDenseF4Refuse", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
            mp.devices = devs;
            mp.n_gpu_layers = 999;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(eagle3_path.string().c_str(), mp), llama_model_free);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx              = 1024;
            cp.n_batch            = 512;
            cp.n_ubatch           = 512;
            cp.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads          = 1;
            cp.n_threads_batch    = 1;
            cp.ssd_options        = opts.get();
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                model ? llama_init_from_model(model.get(), cp) : nullptr, llama_free);
            ok = require(ctx != nullptr, "16e-2: unpressured EAGLE3 context initialized") && ok;
            if (ctx) {
                llama_set_embeddings_nextn(ctx.get(), true, false);
                const size_t compute_512 = ctx->get_sched()
                    ? ggml_backend_sched_get_buffer_size(ctx->get_sched(), ggml_backend_sched_get_backend(ctx->get_sched(), 0))
                    : 2 * MiB;
                ctx->set_embeddings(true);
                ctx->set_embeddings(false);
                igpu.free_vram = compute_512 / 2;
                llama_batch b = make_mtp_batch_256();
                const int rc = llama_decode_mtp(ctx.get(), b, h_distinct.data());
                llama_batch_free(b);
                ok = require(rc != 0 && ctx->get_memory()->seq_pos_max(0) == -1 &&
                             ctx->dense_active_ubatch() == 512 && llama_n_ubatch(ctx.get()) == 512,
                             "16e-2: llama_decode_mtp refused cleanly without splitting or committing KV") && ok;
            }
        }
    }

    // --- 16f (F5): Non-causal memory-backed context with n_ctx < n_ubatch must reuse scheduler ---
    {
        fake_fit_gpu igpu("FakeDenseF5Reuse", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
        auto gguf = make_refit_gguf(64, 512, 128, 256);
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices = devs;
        mp.n_gpu_layers = 999;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), distinct_init_tensor, nullptr, mp), llama_model_free);
        ok = require(model != nullptr, "16f: dense model loaded for non-causal n_ctx < n_ubatch test") && ok;
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 256;
            cp.n_batch         = 512;
            cp.n_ubatch        = 512;
            cp.attention_type  = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = nullptr; // non-SSD path must also avoid repeated rebuilds

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr && ctx->get_sched() != nullptr &&
                         llama_n_ctx(ctx.get()) == 256 && llama_n_ubatch(ctx.get()) == 512,
                         "16f: non-causal context initialized with n_ctx=256 < n_ubatch=512") && ok;
            if (ctx) {
                const ggml_backend_sched_t sched0 = ctx->get_sched();
                std::vector<llama_token> short_16(16, 1);

                ok = require(llama_decode(ctx.get(), llama_batch_get_one(short_16.data(), 16)) == 0 &&
                             ctx->get_sched() == sched0,
                             "16f: first short non-causal decode reused initial scheduler") && ok;

                const int32_t reused_before = llama_perf_context(ctx.get()).n_reused;
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                ok = require(llama_decode(ctx.get(), llama_batch_get_one(short_16.data(), 16)) == 0 &&
                             ctx->get_sched() == sched0 &&
                             llama_perf_context(ctx.get()).n_reused == reused_before + 1,
                             "16f: second short non-causal decode reused scheduler and cached graph without rebuild") && ok;
            }
        }
    }

    return ok;
}

// Test 9g: Initial KV cache creation applies spill budget when even one growth step (8192 cells)
// exceeds tight discrete VRAM (including multi-cache iSWA sharing one budget and live OOM fallback).
static bool test_initial_kv_spill_under_tight_vram(ggml_backend_t cpu, const std::filesystem::path & directory) {
    constexpr uint32_t n_train = 32768;
    bool ok = true;

    auto make_opts = [&](bool with_spill, bool force_zero_host) {
        char err[256] = {};
        std::string spill_json = "[\"" + directory.u8string() + "\"]";
        std::vector<llama_ssd_override> ovs;
        if (with_spill) {
            ovs.push_back({ "kv.spill_directory", spill_json.c_str() });
        }
        if (force_zero_host) {
            ovs.push_back({ "host.headroom_mib", "1048576" });
        }
        return std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)>(
            llama_ssd_options_create(nullptr, ovs.empty() ? nullptr : ovs.data(), ovs.size(), nullptr, err, sizeof(err)),
            llama_ssd_options_free);
    };

    auto base_cparams = [](const llama_ssd_options * opts) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;
        return cp;
    };

    // 1a. Tight discrete VRAM (20 MiB hard cap) vs 8 layers x 4 MiB F16 = 32 MiB at 8192 cells:
    //     shared planner compresses eligible F16 layers to Q8_0 at creation (~17 MiB <= 20 MiB) without
    //     falsely reserving a 4 MiB spill staging layer, keeping all 8 layers RESIDENT in VRAM with zero OOM.
    {
        fake_fit_gpu dgpu("FakeStrictTightQ8GPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(20) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model = make_real_tiny_llama(&dgpu.device, 8, n_train);
        auto opts  = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 1a: model and options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "init_spill 1a: context created under strict tight VRAM via startup Q8_0") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == n_train, "init_spill 1a: admitted full trained context") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr, "init_spill 1a: memory is llama_kv_cache") && ok;
                if (kv) {
                    const uint32_t n_res = kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
                    const uint32_t n_q8  = kv->get_n_layers_quantized();
                    ok = require(n_res == 8 && n_q8 > 0 && dgpu.committed_vram <= (size_t(20) << 20),
                                 "init_spill 1a: startup Q8_0 keeps all 8 layers RESIDENT within 20 MiB VRAM") && ok;
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "init_spill 1a: cache grows cleanly past initial step") && ok;
                }
            }
        }
    }

    // 1b. Tight discrete VRAM (24 MiB hard cap) vs 16 layers x 4 MiB F16 = 64 MiB (34 MiB even in Q8_0):
    //     must spill overflow layers to HOST RAM during create_memory() instead of failing OOM.
    {
        fake_fit_gpu dgpu("FakeStrictTightHostGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model = make_real_tiny_llama(&dgpu.device, 16, n_train);
        auto opts  = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 1b: model and options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "init_spill 1b: context created under strict tight VRAM via initial HOST spill") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == n_train, "init_spill 1b: admitted full trained context") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr, "init_spill 1b: memory is llama_kv_cache") && ok;
                if (kv) {
                    const uint32_t n_res  = kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
                    const uint32_t n_host = kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST);
                    ok = require(n_res > 0 && n_host > 0 && n_res + n_host == 16,
                                 "init_spill 1b: layers split across RESIDENT VRAM and HOST RAM at creation") && ok;
                    ok = require(dgpu.committed_vram <= (size_t(20) << 20),
                                 "init_spill 1b: initial VRAM usage kept below limit minus staging reserve") && ok;
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "init_spill 1b: cache with initially host-spilled layers grows cleanly") && ok;
                }
            }
        }
    }

    // 2. Tight discrete VRAM (24 MiB hard cap) + host_limit == 0 + kv.spill_directory (16 layers):
    //    must keep fitting layers RESIDENT and place overflow layers directly on SSD at creation.
    {
        fake_fit_gpu dgpu("FakeStrictTightSsdGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model = make_real_tiny_llama(&dgpu.device, 16, n_train);
        auto opts  = make_opts(/*with_spill=*/true, /*force_zero_host=*/true);
        ok = require(model != nullptr && opts != nullptr, "init_spill 2: model and options created") && ok;
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "init_spill 2: context created under strict tight VRAM + zero host via SSD spill") && ok;
            if (ctx) {
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr, "init_spill 2: memory is llama_kv_cache") && ok;
                if (kv) {
                    const uint32_t n_res = kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
                    const uint32_t n_ssd = kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD);
                    ok = require(kv->has_ssd_backing() && n_res > 0 && n_ssd > 0 && n_res + n_ssd == 16,
                                 "init_spill 2: layers split across RESIDENT VRAM and SSD at creation") && ok;
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "init_spill 2: cache with initially SSD-spilled layers grows cleanly") && ok;
                }
            }
        }
    }

    // 3. Multi-cache shared initial budget (like iSWA base + SWA) with strict VRAM cap + idempotent set_kv_spill:
    //    kv_base (2 layers = 8 MiB) fits in VRAM; kv_swa (6 layers = 24 MiB) keeps what fits after staging reserve
    //    and spills overflow to HOST RAM; subsequent set_kv_spill() does not double-account.
    {
        fake_fit_gpu dgpu("FakeStrictIswaGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model_base = make_model(2);
        model_base->hparams.n_embd_head_k_full = 64;
        model_base->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 2; ++il) { model_base->hparams.n_head_kv_arr[il] = 2; }

        auto model_swa = make_model(6);
        model_swa->hparams.n_embd_head_k_full = 64;
        model_swa->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 6; ++il) { model_swa->hparams.n_head_kv_arr[il] = 2; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                         = true;
        budget->dynamic_q8                         = false;
        budget->host_buft                          = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->host_limit                         = size_t(128) << 20;
        budget->device_limit[&dgpu.device]         = size_t(24) << 20;
        budget->device_shared[&dgpu.device]        = false;
        budget->device_initial_spill[&dgpu.device] = true;
        budget->stage_row_bytes[&dgpu.device]      = 512; // 4 MiB at 8192 cells

        {
            llama_kv_cache::scoped_initial_spill_budget guard(budget);
            llama_kv_cache kv_base(*model_base, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, n_train,
                1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "base_", 8192, &dgpu.device);
            llama_kv_cache kv_swa(*model_swa, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, n_train,
                1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "swa_", 8192, &dgpu.device);

            const uint32_t base_res  = kv_base.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
            const uint32_t swa_res   = kv_swa.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
            const uint32_t swa_host  = kv_swa.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST);
            const size_t   used_dev  = budget->device_used[&dgpu.device];
            const size_t   used_host = budget->host_used;
            const uint32_t tot_sp    = budget->total_spilled_layers;

            ok = require(base_res == 2 && swa_res > 0 && swa_host > 0 && swa_res + swa_host == 6,
                         "init_spill 3: shared iSWA budget keeps kv_base resident and spills kv_swa overflow to HOST") && ok;
            ok = require(dgpu.committed_vram <= (size_t(20) << 20),
                         "init_spill 3: combined VRAM across both sub-caches respects limit minus staging") && ok;
            ok = require(tot_sp == swa_host,
                         "init_spill 3: total_spilled_layers tracks initially spilled SWA layers") && ok;
            ok = require(kv_base.set_kv_spill(budget) && kv_swa.set_kv_spill(budget),
                         "init_spill 3: follow-up set_kv_spill succeeds") && ok;
            ok = require(budget->device_used[&dgpu.device] == used_dev &&
                         budget->host_used == used_host &&
                         budget->total_spilled_layers == tot_sp,
                         "init_spill 3: follow-up set_kv_spill is idempotent with no double-accounting") && ok;
        }
        ok = require(budget->device_used[&dgpu.device] == 0 &&
                     budget->host_used == 0 &&
                     budget->total_spilled_layers == 0,
                     "init_spill 3: destroying sub-caches returns all initial spill accounting to zero") && ok;
    }

    // 4. Live OOM fallback when actual free VRAM dips below static device_limit during initial allocation.
    {
        fake_fit_gpu dgpu("FakeLiveOomGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(12) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model = make_model(6);
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 6; ++il) { model->hparams.n_head_kv_arr[il] = 2; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                  = true;
        budget->dynamic_q8                  = false;
        budget->host_buft                   = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->host_limit                  = size_t(128) << 20;
        budget->device_limit[&dgpu.device]  = size_t(64) << 20; // stale overestimate vs 12 MiB live VRAM
        budget->device_shared[&dgpu.device] = false;

        llama_kv_cache::scoped_initial_spill_budget guard(budget);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, n_train,
            1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "oom_", 8192, &dgpu.device);
        const uint32_t n_res  = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
        const uint32_t n_host = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST);
        ok = require(n_res == 3 && n_host == 3,
                     "init_spill 4: live VRAM OOM mid-construction falls back to HOST for remaining layers") && ok;
    }

    // 5. All-fit shared-memory GPU cache with SSD enabled (2 x 64 MiB = 128 MiB in 160 MiB host budget):
    //    shared planner projects total usage once (128 <= 160) and keeps BOTH layers RESIDENT with zero SSD backing.
    {
        fake_fit_gpu igpu("FakeSharedAllFitGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(512) << 20, size_t(512) << 20);
        auto model = make_model(2);
        // n_head_kv=16, head_dim=256, F16 K+V -> 16 KiB/cell/layer -> 64 MiB/layer at 4096 cells (or 8192 bytes/cell at 8192 cells = 64 MiB).
        model->hparams.n_embd_head_k_full = 256;
        model->hparams.n_embd_head_v_full = 256;
        for (uint32_t il = 0; il < 2; ++il) { model->hparams.n_head_kv_arr[il] = 8; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory             = directory.u8string();
        budget->host_spill                  = false;
        budget->dynamic_q8                  = false;
        budget->host_limit                  = size_t(160) << 20;
        budget->device_limit[&igpu.device]  = size_t(512) << 20;
        budget->device_shared[&igpu.device] = true;

        llama_kv_cache::scoped_initial_spill_budget guard(budget);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, n_train,
            1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "shared_", 8192, &igpu.device);
        const uint32_t n_res = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
        ok = require(n_res == 2 && !kv.has_ssd_backing() &&
                     budget->total_spilled_layers == 0 &&
                     budget->host_used == (size_t(128) << 20),
                     "init_spill 5: all-fit shared-memory GPU with SSD enabled keeps both 64 MiB layers RESIDENT") && ok;
    }

    // 6. F2: Automatic Flash Attention with initially spilled Q8_0 HOST layers (>2 MiB CPU decode threshold)
    //    and unmeasured bandwidth: must keep FA enabled (not mistake deliberate CPU decode for missing FA),
    //    and when a GPU genuinely lacks FA support, must leave zero dynamic Q8_0 V layers after FA disables.
    auto run_prefill_and_decode = [](llama_context * ctx) -> bool {
        llama_token toks_pf[4] = { 1, 2, 3, 4 };
        llama_batch b_pf = llama_batch_get_one(toks_pf, 4);
        if (llama_decode(ctx, b_pf) != 0) {
            return false;
        }
        llama_token tok_dec[1] = { 5 };
        llama_batch b_dec = llama_batch_get_one(tok_dec, 1);
        return llama_decode(ctx, b_dec) == 0;
    };
    {
        fake_fit_gpu dgpu("FakeAutoFaSpillGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model = make_real_tiny_llama(&dgpu.device, 16, n_train);
        auto opts  = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 6a-auto: model and options created") && ok;
        if (model && opts) {
            llama_context_params cp = base_cparams(opts.get());
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "init_spill 6a-auto: context created with AUTO FA and >2 MiB Q8 HOST layers") && ok;
            if (ctx) {
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(ctx->get_cparams().flash_attn,
                             "init_spill 6a-auto: AUTO FA stayed enabled despite >2 MiB spilled HOST layers") && ok;
                ok = require(kv != nullptr &&
                             kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) > 0 &&
                             kv->get_n_layers_quantized() > 0,
                             "init_spill 6a-auto: Q8 HOST layers active under AUTO FA") && ok;
                ok = require(run_prefill_and_decode(ctx.get()),
                             "init_spill 6a-auto: prefill and decode succeeded under AUTO FA") && ok;
            }
        }
        ok = require(dgpu.committed_vram == 0,
                     "init_spill 6a-auto: destroying context returns tracked fake GPU VRAM to zero") && ok;
    }
    {
        fake_fit_gpu dgpu("FakeNoFaAutoGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(20) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit  = true;
        dgpu.supports_flash_attn = false;
        auto model = make_real_tiny_llama(&dgpu.device, 8, n_train);
        auto opts  = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 6b-nofa: model and options created") && ok;
        if (model && opts) {
            llama_context_params cp = base_cparams(opts.get());
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "init_spill 6b-nofa: context created when GPU genuinely lacks FA") && ok;
            if (ctx) {
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(!ctx->get_cparams().flash_attn,
                             "init_spill 6b-nofa: AUTO FA disabled when GPU rejects FLASH_ATTN_EXT") && ok;
                ok = require(kv != nullptr &&
                             kv->get_n_layers_quantized() == 0 &&
                             kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) > 0,
                             "init_spill 6b-nofa: genuine FA disable left zero Q8 V layers and spilled F16 overflow to HOST") && ok;
                ok = require(run_prefill_and_decode(ctx.get()),
                             "init_spill 6b-nofa: non-FA prefill and decode succeeded with uncompressed F16 V") && ok;
            }
        }
        ok = require(dgpu.committed_vram == 0,
                     "init_spill 6b-nofa: destroying context returns tracked fake GPU VRAM to zero") && ok;
    }

    // 7. F3: Cross-sub-cache budget reservation for iSWA (5 base + 3 full-size SWA layers x 4 MiB = 32 MiB F16,
    //    17 MiB Q8 in 20 MiB strict VRAM): base must leave room for SWA by compressing to Q8 so ALL 8 layers
    //    stay RESIDENT with zero spills.
    {
        fake_fit_gpu dgpu("FakeIswaFiveBaseThreeSwaGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(20) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_COHERE2, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_COHERE2));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_train);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(8));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    uint32_t(512));
        ms.add_kv(LLM_KV_LOGIT_SCALE,                 1.0f);
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &dgpu.device, nullptr };
        mparams.devices      = devs;
        mparams.n_gpu_layers = 999;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams), llama_model_free);
        if (model) {
            for (uint32_t il = 0; il < 8; ++il) {
                model->hparams.swa_layers[il] = (il >= 5) ? 1u : 0u;
            }
        }
        auto opts = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 7-iswa: 5-base + 3-SWA model created") && ok;
        if (model && opts) {
            llama_context_params cp = base_cparams(opts.get());
            cp.swa_full = true;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "init_spill 7-iswa: iSWA context created in 20 MiB VRAM") && ok;
            if (ctx) {
                auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(ctx->get_memory());
                ok = require(iswa != nullptr && iswa->get_base() != nullptr && iswa->get_swa() != nullptr,
                             "init_spill 7-iswa: memory is llama_kv_cache_iswa") && ok;
                if (iswa && iswa->get_base() && iswa->get_swa()) {
                    const uint32_t b_res = iswa->get_base()->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
                    const uint32_t s_res = iswa->get_swa()->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
                    const uint32_t b_sp  = iswa->get_base()->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) +
                                           iswa->get_base()->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD);
                    const uint32_t s_sp  = iswa->get_swa()->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) +
                                           iswa->get_swa()->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD);
                    ok = require(b_res == 5 && s_res == 3 && b_sp == 0 && s_sp == 0 &&
                                 dgpu.committed_vram <= (size_t(20) << 20),
                                 "init_spill 7-iswa: all 5 base + 3 full-size SWA layers stayed RESIDENT with zero spills") && ok;
                }
            }
        }
        ok = require(dgpu.committed_vram == 0,
                     "init_spill 7-iswa: destroying iSWA context returns tracked fake GPU VRAM to zero") && ok;
    }

    // 7b. F3: Capped, growable SWA cache (swa_full=false, n_swa=16384 -> size_swa=16896 < n_train=32768)
    //     in 26 MiB strict VRAM: initial fixed/growable breakdown must neither double-count the SWA
    //     cap intercept as fixed overhead nor under-reserve SWA's 6.375 MiB Q8 initial footprint;
    //     all 5 base + 3 capped SWA layers stay RESIDENT with zero spills.
    {
        fake_fit_gpu dgpu("FakeIswaCappedSwaGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(26) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_COHERE2, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_COHERE2));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_train);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(8));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    uint32_t(16384));
        ms.add_kv(LLM_KV_LOGIT_SCALE,                 1.0f);
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &dgpu.device, nullptr };
        mparams.devices      = devs;
        mparams.n_gpu_layers = 999;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams), llama_model_free);
        if (model) {
            for (uint32_t il = 0; il < 8; ++il) {
                model->hparams.swa_layers[il] = (il >= 5) ? 1u : 0u;
            }
        }
        auto opts = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 7b-iswa-capped: 5-base + 3-capped-SWA model created") && ok;
        if (model && opts) {
            llama_context_params cp = base_cparams(opts.get());
            cp.swa_full = false;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "init_spill 7b-iswa-capped: capped-SWA context created in 26 MiB VRAM") && ok;
            if (ctx) {
                auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(ctx->get_memory());
                ok = require(iswa != nullptr && iswa->get_base() != nullptr && iswa->get_swa() != nullptr,
                             "init_spill 7b-iswa-capped: memory is llama_kv_cache_iswa") && ok;
                if (iswa && iswa->get_base() && iswa->get_swa()) {
                    const uint32_t b_res = iswa->get_base()->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
                    const uint32_t s_res = iswa->get_swa()->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
                    const uint32_t b_sp  = iswa->get_base()->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) +
                                           iswa->get_base()->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD);
                    const uint32_t s_sp  = iswa->get_swa()->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) +
                                           iswa->get_swa()->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD);
                    ok = require(iswa->get_swa()->get_size_max() == 16896 &&
                                 b_res == 5 && s_res == 3 && b_sp == 0 && s_sp == 0 &&
                                 dgpu.committed_vram <= (size_t(26) << 20),
                                 "init_spill 7b-iswa-capped: all 5 base + 3 capped-SWA layers stayed RESIDENT with zero spills") && ok;
                }
            }
        }
        ok = require(dgpu.committed_vram == 0,
                     "init_spill 7b-iswa-capped: destroying capped-SWA context returns tracked fake GPU VRAM to zero") && ok;
    }

    // 7c. F8: Capped growable SWA cache bypassed by resident_cells >= size_max (n_swa=8192, n_ubatch=512
    //     -> size_swa=8704 <= resident_cells=16384 in a 64 MiB KV allowance with 32 MiB extra live VRAM
    //     headroom simulating a 32 MiB reserve on 96 MiB free VRAM):
    //     the bypassed SWA cache's full 12.75 MiB non-spillable capacity must be reserved once in device_limit
    //     (not stranded in initial_pending_dev), so growing base to 24576 and 32768 compresses base layers
    //     and keeps combined base+SWA VRAM within the 64 MiB allowance (preserving the 32 MiB reserve).
    {
        fake_fit_gpu dgpu("FakeIswaBypassedGrowthGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(64) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_COHERE2, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_COHERE2));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_train);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(8));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    uint32_t(8192));
        ms.add_kv(LLM_KV_LOGIT_SCALE,                 1.0f);
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &dgpu.device, nullptr };
        mparams.devices      = devs;
        mparams.n_gpu_layers = 999;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams), llama_model_free);
        if (model) {
            for (uint32_t il = 0; il < 8; ++il) {
                model->hparams.swa_layers[il] = (il >= 5) ? 1u : 0u;
            }
        }
        auto opts = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 7c-iswa-bypassed-growth: model created") && ok;
        if (model && opts) {
            llama_context_params cp = base_cparams(opts.get());
            cp.swa_full = false;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx != nullptr, "init_spill 7c-iswa-bypassed-growth: context created") && ok;
            if (ctx) {
                auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(ctx->get_memory());
                ok = require(iswa != nullptr && iswa->get_base() != nullptr && iswa->get_swa() != nullptr,
                             "init_spill 7c-iswa-bypassed-growth: memory is llama_kv_cache_iswa") && ok;
                if (iswa && iswa->get_base() && iswa->get_swa()) {
                    auto b = iswa->get_base()->get_spill_budget();
                    const size_t swa_full_cap = size_t(3) * 8704 * 512; // 12.75 MiB
                    ok = require(b != nullptr &&
                                 iswa->get_swa()->get_size_max() == 8704 &&
                                 iswa->get_swa()->get_spill_budget() == nullptr &&
                                 b->resident_cells == 16384 &&
                                 b->initial_pending_dev[&dgpu.device] == 0 &&
                                 b->device_limit[&dgpu.device] <= (size_t(64) << 20) - swa_full_cap,
                                 "init_spill 7c-iswa-bypassed-growth: bypassed SWA reserved 12.75 MiB once with 0 pending") && ok;
                    // Give 32 MiB extra live VRAM headroom (96 MiB total vs 64 MiB KV allowance) so growth
                    // enforces the budget limit rather than hitting live OOM.
                    dgpu.free_vram = size_t(96) << 20;
                    ok = require(iswa->get_swa()->grow_cells(8704) &&
                                 iswa->get_base()->grow_cells(24576),
                                 "init_spill 7c-iswa-bypassed-growth: grew SWA to 8704 and base to 24576") && ok;
                    ok = require(iswa->get_base()->get_n_layers_quantized() > 0 &&
                                 dgpu.committed_vram <= (size_t(64) << 20),
                                 "init_spill 7c-iswa-bypassed-growth: base compressed at 24576 and combined VRAM <= 64 MiB") && ok;
                    ok = require(iswa->get_base()->grow_cells(32768) &&
                                 dgpu.committed_vram <= (size_t(64) << 20),
                                 "init_spill 7c-iswa-bypassed-growth: combined base+SWA VRAM stayed <= 64 MiB at 32768") && ok;
                }
            }
        }
        ok = require(dgpu.committed_vram == 0,
                     "init_spill 7c-iswa-bypassed-growth: teardown returned tracked fake GPU VRAM to zero") && ok;
    }

    // 8. F4: K-only (MLA) cache constructed with initial spill budget attached preserves per-stream null
    //    v_stream entries and round-trips a nonempty sequence through state_write / state_read.
    {
        fake_fit_gpu dgpu("FakeMlaStateGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(64) << 20, size_t(256) << 20);
        auto model = std::make_unique<llama_model>(llama_model_default_params());
        model->hparams = {};
        model->arch = LLM_ARCH_DEEPSEEK2;
        model->hparams.n_layer = 2;
        model->hparams.n_lora_kv = 32;
        model->hparams.n_embd_head_k_full = 32;
        model->hparams.n_embd_head_v_full = 32;
        model->hparams.n_embd_head_k_mla_impl = 64;
        model->hparams.n_embd_head_v_mla_impl = 32;
        for (uint32_t il = 0; il < 2; ++il) { model->hparams.n_head_kv_arr[il] = 2; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                  = true;
        budget->dynamic_q8                  = false;
        budget->host_buft                   = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->host_limit                  = size_t(64) << 20;
        budget->device_limit[&dgpu.device]  = size_t(64) << 20;
        budget->device_shared[&dgpu.device] = false;

        struct mla_io_write final : llama_io_write_i {
            std::vector<uint8_t> data;
            void write(const void * src, size_t size) override {
                const auto * p = static_cast<const uint8_t *>(src);
                data.insert(data.end(), p, p + size);
            }
            void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
                std::vector<uint8_t> tmp(size);
                ggml_backend_tensor_get(tensor, tmp.data(), offset, size);
                write(tmp.data(), size);
            }
            size_t n_bytes() override { return data.size(); }
        };
        struct mla_io_read final : llama_io_read_i {
            const std::vector<uint8_t> & data;
            size_t pos = 0;
            explicit mla_io_read(const std::vector<uint8_t> & d) : data(d) {}
            const uint8_t * read(size_t size) override {
                const uint8_t * p = data.data() + pos;
                pos += size;
                return p;
            }
            void read_to(void * dst, size_t size) override { std::memcpy(dst, read(size), size); }
            size_t n_bytes() override { return pos; }
        };

        llama_kv_cache::scoped_initial_spill_budget guard(budget);
        llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32, /*v_trans=*/false, /*offload=*/true, /*unified=*/false,
            512, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, {}, {}, "mla_init_", 64, &dgpu.device);
        std::vector<float> embd(4 * 4, 0.0f);
        std::vector<llama_pos> pos = { 0, 1, 2, 3 };
        std::vector<int32_t> n_seq_id(4, 1);
        llama_seq_id seq0 = 0;
        std::vector<llama_seq_id *> seq_id(5, &seq0);
        seq_id[4] = nullptr;
        std::vector<int8_t> output(4, 0);
        llama_batch batch = { 4, nullptr, embd.data(), pos.data(), n_seq_id.data(), seq_id.data(), output.data() };
        llama_batch_allocr balloc(1);
        const bool balloc_ok = balloc.init(batch, model->vocab, &kv, 4, 1, false);
        const auto mctx_write = balloc_ok ? kv.init_batch(balloc, 4, false) : nullptr;
        ok = require(mctx_write != nullptr && mctx_write->get_status() == LLAMA_MEMORY_STATUS_SUCCESS && mctx_write->apply(),
                     "init_spill 8-mla: allocated 4 K-only sequence cells") && ok;
        std::vector<float> k_ref(4 * 64);
        for (size_t i = 0; i < k_ref.size(); ++i) { k_ref[i] = float(i + 1) * 0.25f; }
        for (int32_t il = 0; il < 2; ++il) {
            ggml_init_params gp { ggml_tensor_overhead() * 8, nullptr, true };
            ggml_context_ptr gctx(ggml_init(gp));
            const auto full = kv.init_full();
            auto * kctx = dynamic_cast<llama_kv_cache_context *>(full.get());
            ggml_tensor * k_t = kctx->get_k(gctx.get(), il);
            ggml_backend_tensor_set(k_t, k_ref.data(), 0, k_ref.size() * sizeof(float));
        }
        mla_io_write writer;
        kv.state_write(writer, 0);
        ok = require(!writer.data.empty(), "init_spill 8-mla: state_write succeeded on K-only cache with initial spill") && ok;
        kv.clear(true);
        mla_io_read reader(writer.data);
        kv.state_read(reader, 0);
        bool k_match = (reader.pos == writer.data.size() && kv.seq_pos_max(0) == 3);
        for (int32_t il = 0; il < 2 && k_match; ++il) {
            ggml_init_params gp { ggml_tensor_overhead() * 8, nullptr, true };
            ggml_context_ptr gctx(ggml_init(gp));
            const auto full = kv.init_full();
            auto * kctx = dynamic_cast<llama_kv_cache_context *>(full.get());
            ggml_tensor * k_t = kctx->get_k(gctx.get(), il);
            std::vector<float> k_got(k_ref.size(), -1.0f);
            ggml_backend_tensor_get(k_t, k_got.data(), 0, k_got.size() * sizeof(float));
            if (k_got != k_ref) { k_match = false; }
        }
        ok = require(k_match, "init_spill 8-mla: K-only state_read restored exact K rows") && ok;
    }

    // 9. F5: Multi-GPU layer-split with async+events keeps pipeline_parallel disabled at startup while
    //    initial spills exist, then restores it once the last spilled layer promotes back to RESIDENT.
    {
        fake_fit_gpu dgpu0("FakePipeGPU0", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        fake_fit_gpu dgpu1("FakePipeGPU1", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(24) << 20, size_t(256) << 20);
        dgpu0.enforce_vram_limit = dgpu1.enforce_vram_limit = true;
        dgpu0.caps_async_events  = dgpu1.caps_async_events  = true;

        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_train);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(24));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
        mparams.devices      = devs;
        mparams.split_mode   = LLAMA_SPLIT_MODE_LAYER;
        mparams.n_gpu_layers = 999;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_init_from_user(gguf.get(), zero_init_tensor, nullptr, mparams), llama_model_free);
        auto opts = make_opts(/*with_spill=*/false, /*force_zero_host=*/false);
        ok = require(model != nullptr && opts != nullptr, "init_spill 9-pp: 2-GPU layer-split model created") && ok;
        // Determine the hardware pipeline_parallel default for this exact backend set:
        // llama_context requires caps.async && caps.events on every non-CPU backend (including
        // system ACCEL backends such as macOS Accelerate BLAS).
        bool expected_default_pp = true;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                continue;
            }
            ggml_backend_dev_props props = {};
            ggml_backend_dev_get_props(dev, &props);
            if (!props.caps.async || !props.caps.events) {
                expected_default_pp = false;
                break;
            }
        }
        if (model && opts) {
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), base_cparams(opts.get())), llama_free);
            ok = require(ctx != nullptr, "init_spill 9-pp: 2-GPU context created with initial spills") && ok;
            if (ctx) {
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr && kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) > 0,
                             "init_spill 9-pp: initial HOST spills occurred on 2-GPU setup") && ok;
                ok = require(!ctx->get_cparams().pipeline_parallel,
                             "init_spill 9-pp: pipeline_parallel kept disabled at startup while initial spills exist") && ok;
                if (kv && kv->get_spill_budget()) {
                    dgpu0.free_vram = size_t(128) << 20;
                    dgpu1.free_vram = size_t(128) << 20;
                    auto b = kv->get_spill_budget();
                    b->device_limit[&dgpu0.device] = size_t(128) << 20;
                    b->device_limit[&dgpu1.device] = size_t(128) << 20;
                    ok = require(kv->fit_cells(0) && kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0,
                                 "init_spill 9-pp: promoting last spilled layers restored full residency") && ok;
                    ok = require(ctx->get_cparams().pipeline_parallel == expected_default_pp,
                                 "init_spill 9-pp: pipeline_parallel matched hardware default after promoting last spill") && ok;
                }
            }
        }
        ok = require(dgpu0.committed_vram == 0 && dgpu1.committed_vram == 0,
                     "init_spill 9-pp: destroying 2-GPU context returned tracked VRAM to zero") && ok;
    }

    // 10. F6: Live VRAM and live HOST allocation refusals reconcile remaining capacity/staging and route
    //     further overflow to SSD instead of exceeding host_limit or throwing.
    {
        // 10a: 6 x 4 MiB layers, SSD enabled, Q8 off, device_limit=20 MiB, host_limit=13 MiB, live VRAM=8 MiB:
        //      plan keeps 3 RESIDENT + 3 HOST; live VRAM admits 2 RESIDENT -> extra layer falls to HOST,
        //      3 total layers fit in 13 MiB host budget (12 MiB <= 13 MiB - 32 KiB), and the 6th routes to SSD.
        fake_fit_gpu dgpu("FakeReconcileVramOomGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(8) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model = make_model(6);
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 6; ++il) { model->hparams.n_head_kv_arr[il] = 2; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory             = directory.u8string();
        budget->host_spill                  = true;
        budget->dynamic_q8                  = false;
        budget->host_buft                   = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->host_limit                  = size_t(13) << 20;
        budget->device_limit[&dgpu.device]  = size_t(20) << 20;
        budget->device_shared[&dgpu.device] = false;

        {
            llama_kv_cache::scoped_initial_spill_budget guard(budget);
            llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, n_train,
                1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "f6a_", 8192, &dgpu.device);
            const uint32_t n_res  = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
            const uint32_t n_host = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST);
            const uint32_t n_ssd  = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD);
            ok = require(n_res == 2 && n_host == 3 && n_ssd == 1 &&
                         budget->host_used == (size_t(12) << 20) &&
                         budget->host_used <= budget->host_limit,
                         "init_spill 10a: live VRAM refusal reconciled host cap (2 RESIDENT, 3 HOST <= 13 MiB, 1 SSD)") && ok;
        }
        ok = require(dgpu.committed_vram == 0 && budget->host_used == 0 && budget->total_spilled_layers == 0,
                     "init_spill 10a: destructor returned all VRAM and host accounting to zero") && ok;
    }
    {
        // 10b: Live HOST refusal mid-construction (capped fake host growable buft refuses after 4 MiB) with SSD
        //      enabled: first planned HOST layer succeeds, second fails HOST -> SSD (setting host_oom=true),
        //      and third planned HOST layer also routes cleanly to SSD instead of throwing.
        fake_fit_gpu dgpu("FakeReconcileHostOomGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(12) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        fake_fit_gpu host_cap("FakeCappedHost", GGML_BACKEND_DEVICE_TYPE_CPU, size_t(4) << 20, size_t(64) << 20);
        host_cap.enforce_vram_limit = true;
        host_cap.growable_buft.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };

        auto model = make_model(6);
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 6; ++il) { model->hparams.n_head_kv_arr[il] = 2; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory             = directory.u8string();
        budget->host_spill                  = true;
        budget->dynamic_q8                  = false;
        budget->host_buft                   = &host_cap.growable_buft;
        budget->host_limit                  = size_t(64) << 20;
        budget->device_limit[&dgpu.device]  = size_t(16) << 20; // plans 2..3 RESIDENT, remaining HOST
        budget->device_shared[&dgpu.device] = false;

        {
            llama_kv_cache::scoped_initial_spill_budget guard(budget);
            llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, n_train,
                1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "f6b_", 8192, &dgpu.device);
            const uint32_t n_res  = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
            const uint32_t n_host = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST);
            const uint32_t n_ssd  = kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD);
            ok = require(n_res == 2 && n_host == 1 && n_ssd == 3 && kv.has_ssd_backing(),
                         "init_spill 10b: live HOST OOM routes both failing and subsequent planned HOST layers to SSD") && ok;
        }
        ok = require(dgpu.committed_vram == 0 && host_cap.committed_vram == 0 && budget->total_spilled_layers == 0,
                     "init_spill 10b: destructor returned all VRAM and capped host accounting to zero") && ok;
    }
    {
        // 10c: F6 without SSD (no spill_directory): HOST admission must still enforce host_limit - host_oh
        //      both during AUTO FA fallback (disable_dynamic_q8_for_budget) and after live VRAM refusals,
        //      failing cleanly instead of committing past host_limit.
        fake_fit_gpu dgpu("FakeNoSsdHostCapGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(20) << 20, size_t(256) << 20);
        dgpu.enforce_vram_limit = true;
        auto model = make_model(8);
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 8; ++il) { model->hparams.n_head_kv_arr[il] = 2; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                  = true;
        budget->dynamic_q8                  = true;
        budget->host_buft                   = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->host_limit                  = size_t(18) << 20;
        budget->device_limit[&dgpu.device]  = size_t(20) << 20;
        budget->device_shared[&dgpu.device] = false;

        {
            llama_kv_cache::scoped_initial_spill_budget guard(budget);
            llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, 12288,
                1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "f6c_", 8192, &dgpu.device);
            ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                         kv.get_n_layers_quantized() > 0 && budget->host_used == 0,
                         "init_spill 10c: Q8 startup fits all 8 layers RESIDENT in 20 MiB VRAM") && ok;
            // Disabling dynamic Q8 (e.g. AUTO FA rejected) needs 3 RESIDENT (12 MiB) + 5 HOST (20 MiB > 18 MiB)
            // with no SSD fallback -> must refuse cleanly without exceeding host_limit.
            const bool decomp_ok = llama_kv_cache::disable_dynamic_q8_for_budget(budget);
            ok = require(!decomp_ok && budget->host_used <= budget->host_limit,
                         "init_spill 10c: disable_dynamic_q8_for_budget enforced 18 MiB host_limit with no SSD") && ok;
        }
        ok = require(dgpu.committed_vram == 0 && budget->host_used == 0 && budget->total_spilled_layers == 0,
                     "init_spill 10c: teardown returned all VRAM and host accounting to zero after refusal") && ok;

        // Also check direct initial allocation when live VRAM refusal pushes HOST overflow past host_limit without SSD.
        fake_fit_gpu dgpu2("FakeNoSsdLiveOomGPU", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(8) << 20, size_t(256) << 20);
        dgpu2.enforce_vram_limit = true;
        auto model6 = make_model(6);
        model6->hparams.n_embd_head_k_full = 64;
        model6->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 6; ++il) { model6->hparams.n_head_kv_arr[il] = 2; }

        auto budget2 = std::make_shared<llama_kv_spill_budget>();
        budget2->host_spill                   = true;
        budget2->dynamic_q8                   = false;
        budget2->host_buft                    = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget2->host_limit                   = size_t(13) << 20;
        budget2->device_limit[&dgpu2.device]  = size_t(20) << 20;
        budget2->device_shared[&dgpu2.device] = false;

        bool threw = false;
        try {
            llama_kv_cache::scoped_initial_spill_budget guard(budget2);
            llama_kv_cache kv(*model6, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, n_train,
                1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "f6c2_", 8192, &dgpu2.device);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        ok = require(threw && dgpu2.committed_vram == 0 &&
                     budget2->host_used == 0 && budget2->total_spilled_layers == 0,
                     "init_spill 10c2: live VRAM refusal without SSD rejected 16 MiB > 13 MiB host_limit and rolled back") && ok;
    }
    // 10d. Either the host or the shared GPU limits KV to 27 MiB, with 64 MiB physically available.
    // Three Q8_0 layers bring startup to 26.375 MiB. Without SSD, the 32 MiB F16 rebuild must fail
    // and roll back even though the live allocator would accept it.
    for (bool cap_device : { false, true }) {
        fake_fit_gpu igpu("FakeSharedNoFaGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(64) << 20, size_t(256) << 20);
        igpu.enforce_vram_limit = true;
        auto model = make_model(8);
        model->hparams.n_embd_head_k_full = 64;
        model->hparams.n_embd_head_v_full = 64;
        for (uint32_t il = 0; il < 8; ++il) { model->hparams.n_head_kv_arr[il] = 2; }

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                  = false;
        budget->dynamic_q8                  = true;
        budget->host_limit                  = size_t(cap_device ? 64 : 27) << 20;
        budget->device_limit[&igpu.device]  = size_t(cap_device ? 27 : 64) << 20;
        budget->device_shared[&igpu.device] = true;

        {
            llama_kv_cache::scoped_initial_spill_budget guard(budget);
            llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, 12288,
                1, 1, 0, LLAMA_SWA_TYPE_NONE, {}, {}, "f9_", 8192, &igpu.device);
            ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                         kv.get_n_layers_quantized() == 3 &&
                         budget->host_used <= budget->host_limit &&
                         budget->device_used[&igpu.device] <= budget->device_limit[&igpu.device] &&
                         budget->total_spilled_layers == 0,
                         "init_spill 10d-shared-nofa: Q8 startup compressed 3 layers within both limits") && ok;
            const bool decomp_ok = llama_kv_cache::disable_dynamic_q8_for_budget(budget);
            ok = require(!decomp_ok &&
                         igpu.committed_vram == 0 &&
                         budget->device_used[&igpu.device] == 0 &&
                         budget->host_used == 0 &&
                         budget->total_spilled_layers == 0 &&
                         budget->initial_pending_host == 0,
                         cap_device ? "init_spill 10d-shared-nofa: refused F16 above device_limit and rolled back"
                                    : "init_spill 10d-shared-nofa: refused F16 above host_limit and rolled back") && ok;
        }
        ok = require(igpu.committed_vram == 0 &&
                     budget->device_used[&igpu.device] == 0 &&
                     budget->host_used == 0 &&
                     budget->total_spilled_layers == 0,
                     "init_spill 10d-shared-nofa: teardown left all shared VRAM and host accounting at zero") && ok;
    }

    return ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!llama_kv_growable_buft(ggml_backend_get_device(cpu))) {
        std::printf("kv_spill: skipped, the CPU's cache does not grow here\n");
        ggml_backend_free(cpu);
        return 0;
    }

    std::error_code error;
    const auto directory = std::filesystem::temp_directory_path() /
        ("inferssd-kv-spill-test-" + std::to_string(std::rand()));
    std::filesystem::create_directories(directory, error);

    fake_gpu_growable gpu(cpu);

    bool ok = require(!error, "the spill directory was created");
    if (ok) {
        ok = test_cpu_partial_ssd_spill(directory) && ok;
        ok = test_discrete_three_tier_spill(cpu, gpu, directory) && ok;
        ok = test_host_only_spill(cpu, gpu) && ok;
        ok = test_reactive_spill_on_commit_refusal(cpu, gpu) && ok;
        ok = test_reused_layer_priority(directory) && ok;
        ok = test_mixed_tier_scheduler_graph(cpu, gpu, directory) && ok;
        ok = test_shared_multi_cache_budget(cpu, gpu, directory) && ok;
        ok = test_hot_rows_growth(cpu, gpu) && ok;
        ok = test_fit_context_ssd_spill_under_system_pressure(directory) && ok;
        ok = test_initial_kv_spill_under_tight_vram(cpu, directory) && ok;
        ok = test_multi_gpu_dense_homes_guard(directory) && ok;
        ok = test_dsv4_three_tier_spill(cpu, directory) && ok;
        ok = test_kv_backing_direct_io_and_coherency(directory, "tempdir") && ok;
        ok = test_kv_backing_sparse_virtual(directory) && ok;
        ok = test_kv_cache_unified_sparse_backing(cpu, gpu, directory) && ok;
        ok = test_sparse_multi_range_sum_limit(cpu, gpu, directory) && ok;
        ok = test_sparse_kv_move_atomic_on_v_refusal(cpu, gpu, directory) && ok;
        ok = test_reactive_q8_ssd_fallback_tail_reservation_failure(cpu, gpu, directory) && ok;
        ok = test_sparse_shared_ledger_disjoint_and_partial_rollback(directory) && ok;
        ok = test_sparse_k_only_mla_spill(cpu, gpu, directory) && ok;
        ok = test_reactive_q8_ssd_fallback_live_row_preservation(cpu, gpu, directory) && ok;
        ok = test_kv_cache_ssd_direct_io_lifecycle(cpu, gpu, directory) && ok;
        ok = test_kv_backing_async_read_ring_and_zero_direct(directory, "tempdir") && ok;
        ok = test_adaptive_kv_page_cache_policy() && ok;
        ok = test_dynamic_kv_host_limit_policy_and_fast_promote(cpu, gpu, directory) && ok;
        ok = test_driver_pinned_host_store_lifecycle(cpu, gpu, directory) && ok;
        ok = test_ssd_kv_cached_prefault_and_direct_init(cpu, gpu, directory) && ok;
        ok = test_dense_ssd_governance_context_paths(cpu, directory) && ok;
        ok = test_dense_prefill_refit(directory) && ok;
        ok = test_scheduler_kv_direct_reader(cpu, directory, "tempdir", /*host_direct=*/false) && ok;
        ok = test_scheduler_kv_direct_reader(cpu, directory, "tempdir", /*host_direct=*/true) && ok;
#if defined(__linux__)
        // If temp_directory_path() is on tmpfs, also test on a local disk directory under cwd
        // so O_DIRECT + mincore() page-cache eviction are always exercised on real disk too.
        if (is_linux_ram_fs(directory)) {
            std::error_code cwd_err;
            const auto disk_dir = std::filesystem::current_path(cwd_err) /
                ("inferssd-kv-dio-test-" + std::to_string(std::rand()));
            if (!cwd_err && !is_linux_ram_fs(std::filesystem::current_path(cwd_err))) {
                std::filesystem::create_directories(disk_dir, cwd_err);
                if (!cwd_err) {
                    ok = test_kv_backing_direct_io_and_coherency(disk_dir, "disk") && ok;
                    ok = test_kv_cache_ssd_direct_io_lifecycle(cpu, gpu, disk_dir) && ok;
                    ok = test_kv_backing_async_read_ring_and_zero_direct(disk_dir, "disk") && ok;
                    ok = test_scheduler_kv_direct_reader(cpu, disk_dir, "disk", /*host_direct=*/false) && ok;
                    ok = test_scheduler_kv_direct_reader(cpu, disk_dir, "disk", /*host_direct=*/true) && ok;
                    std::filesystem::remove_all(disk_dir, cwd_err);
                }
            }
        }
#endif
        for (size_t i = 0; i < ggml_backend_dev_count() && ok; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ok = test_real_gpu_three_tier_and_graph(cpu, dev, directory) && ok;
            }
        }
    }

    std::filesystem::remove_all(directory, error);
    ggml_backend_free(cpu);
    if (ok) { std::printf("kv_spill: ok\n"); }
    return ok ? 0 : 1;
}
