// SPDX-License-Identifier: Apache-2.0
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

#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "llama-ssd.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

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
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *s_cpu_growable;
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
    enum ggml_backend_dev_type type = GGML_BACKEND_DEVICE_TYPE_IGPU;
    size_t free_vram  = size_t(256) << 20;
    size_t total_vram = size_t(256) << 20;

    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};

    ggml_backend_dev_t cpu_dev = nullptr;
    ggml_backend_reg_t cpu_reg = nullptr;

    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);

    static fake_fit_gpu * from_dev(ggml_backend_dev_t dev) { return static_cast<fake_fit_gpu *>(dev->context); }
    static fake_fit_gpu * from_reg(ggml_backend_reg_t reg) { return static_cast<fake_fit_gpu *>(reg->context); }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * dev_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static const char * dev_desc(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t dev) { return from_dev(dev)->type; }
    static void dev_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        auto * self = from_dev(dev);
        *free  = self->free_vram;
        *total = self->total_vram;
    }
    static void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name        = dev_name(dev);
        props->description = dev_desc(dev);
        props->type        = dev_type(dev);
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
        return from_dev(dev)->cpu_dev->iface.supports_op(from_dev(dev)->cpu_dev, op);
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
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        return s_cpu_set_committed ? s_cpu_set_committed(buf, bytes) : false;
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed ? s_cpu_get_committed(buf) : 0;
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
        : name(std::move(dev_name_in)), type(dev_type_in), free_vram(free_bytes), total_vram(total_bytes) {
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
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        growable_buft = *cpu_growable;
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
            fake_fit_gpu dgpu("FakeDSV4FitDiscrete", GGML_BACKEND_DEVICE_TYPE_GPU, size_t(22) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&dgpu.device, 10, n_train, ratios, 512, 128);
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
            fake_fit_gpu igpu("FakeDSV4FitUnified", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(64) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&igpu.device, 10, n_train, ratios, 512, 128);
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
            fake_fit_gpu igpu("FakeDSV4FitSwaFull", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(64) << 20, size_t(256) << 20);
            auto model = make_real_tiny_dsv41(&igpu.device, 10, n_train, ratios, 512, 128);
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

} // namespace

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
        ok = test_fit_context_ssd_spill_under_system_pressure(directory) && ok;
        ok = test_dsv4_three_tier_spill(cpu, directory) && ok;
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
