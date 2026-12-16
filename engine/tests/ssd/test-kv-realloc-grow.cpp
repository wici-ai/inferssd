// Tests reallocation-based growable KV cache for devices without VMM growable buffers (e.g. ROCm/HIP):
// 1. Non-VMM device reports can_grow() == true and can_spill() == true; initial allocation holds n_grow
//    cells (not size_max), while no_alloc sizing reports full size_max bytes.
// 2. Multi-step grow_cells() invokes sync_cb, bumps generation, preserves existing KV rows bit-for-bit,
//    and zero-initializes newly grown rows.
// 3. trim_cells() shrinks backing allocations back down, fires sync_cb, updates memory_breakdown(),
//    and preserves live KV rows.
// 4. Mid-growth allocation failure rolls back previously grown layers, preserves KV rows, leaves
//    get_size() unchanged, and still increments generation when backing pointers changed.
// 5. Dynamic Q8_0 compression, Host-RAM spill, SSD spill, and clear()+trim_cells() restoration back to
//    RESIDENT F16 on a non-VMM discrete GPU.
// 6. End-to-end llama_context with n_ctx_train = 65536 (> 32768) on a non-VMM GPU: auto-fit exceeds
//    32768 without hitting the non-growable cap, and real llama_decode across a growth boundary matches
//    a fixed-cache reference bit-for-bit.

#include "llama-batch.h"
#include "llama-context.h"
#include "llama-cpp.h"
#include "llama-kv-cache.h"
#include "llama-model-saver.h"
#include "llama-model.h"
#include "llama-ssd.h"
#include "llama.h"

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

bool require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return ok;
}

// A fake discrete GPU device backed by CPU execution/memory that exposes NO VMM growable buffer type
// (mirroring ROCm/HIP with GGML_HIP_NO_VMM=ON). Supports injecting allocation failures for OOM rollback tests.
struct fake_non_vmm_gpu {
    std::string name;
    int         fail_after_allocs = -1; // when >= 0, fail alloc_buffer once count reaches this value
    int         alloc_count       = 0;

    ggml_backend_buffer_type buft   = {};
    ggml_backend_reg         reg    = {};
    ggml_backend_device      device = {};

    ggml_backend_dev_t         cpu_dev  = nullptr;
    ggml_backend_buffer_type_t cpu_buft = nullptr;

    static fake_non_vmm_gpu * from_dev(ggml_backend_dev_t dev) {
        return static_cast<fake_non_vmm_gpu *>(dev->context);
    }
    static fake_non_vmm_gpu * from_reg(ggml_backend_reg_t reg) {
        return static_cast<fake_non_vmm_gpu *>(reg->context);
    }
    static fake_non_vmm_gpu * from_buft(ggml_backend_buffer_type_t b) {
        return static_cast<fake_non_vmm_gpu *>(b->context);
    }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }

    static ggml_backend_buffer_t buft_alloc(ggml_backend_buffer_type_t b, size_t size) {
        auto * self = from_buft(b);
        if (size > 0) {
            if (self->fail_after_allocs >= 0 && self->alloc_count >= self->fail_after_allocs) {
                return nullptr;
            }
            ++self->alloc_count;
        }
        ggml_backend_buffer_t buf = self->cpu_buft->iface.alloc_buffer(self->cpu_buft, size);
        if (buf) {
            buf->buft = b;
        }
        return buf;
    }

    static const char * dev_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static const char * dev_desc(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static void dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
        *free  = size_t(16) << 30;
        *total = size_t(16) << 30;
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
        if (b) {
            b->device = dev;
        }
        return b;
    }
    static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t dev) {
        return &from_dev(dev)->buft;
    }
    static bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        return b == &from_dev(dev)->buft;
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
    static void * reg_get_proc_address(ggml_backend_reg_t, const char *) {
        // Deliberately expose NO growable buffer type proc.
        return nullptr;
    }

    explicit fake_non_vmm_gpu(std::string dev_name_in) : name(std::move(dev_name_in)) {
        cpu_dev  = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        cpu_buft = ggml_backend_cpu_buffer_type();

        buft                    = *cpu_buft;
        buft.context            = this;
        buft.device             = &device;
        buft.iface.is_host      = is_host_false;
        buft.iface.alloc_buffer = buft_alloc;

        reg.api_version            = GGML_BACKEND_API_VERSION;
        reg.context                = this;
        reg.iface.get_name         = reg_name;
        reg.iface.get_device_count = reg_dev_count;
        reg.iface.get_device       = reg_dev_get;
        reg.iface.get_proc_address = reg_get_proc_address;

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

std::unique_ptr<llama_model> make_stub_model(uint32_t n_layer, uint32_t n_head_kv, uint32_t head_dim) {
    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer            = n_layer;
    model->hparams.n_embd             = n_head_kv * head_dim;
    model->hparams.n_ctx_train        = 65536;
    model->hparams.n_embd_head_k_full = head_dim;
    model->hparams.n_embd_head_v_full = head_dim;
    for (uint32_t il = 0; il < n_layer; ++il) {
        model->hparams.n_head_arr[il]    = n_head_kv;
        model->hparams.n_head_kv_arr[il] = n_head_kv;
    }
    return model;
}

void det_init_tensor(ggml_tensor * t, void *) {
    const size_t nbytes = ggml_nbytes(t);
    if (t->type == GGML_TYPE_F32) {
        const int64_t n = ggml_nelements(t);
        std::vector<float> vals(static_cast<size_t>(n));
        uint64_t seed = 0x9e3779b97f4a7c15ULL;
        for (const char * p = t->name; *p; ++p) {
            seed = seed * 1315423911ULL + uint8_t(*p);
        }
        const bool is_norm = std::strstr(t->name, "norm") != nullptr;
        for (int64_t i = 0; i < n; ++i) {
            if (is_norm) {
                vals[size_t(i)] = 1.0f;
            } else {
                uint64_t x = seed + uint64_t(i) * 6364136223846793005ULL;
                x ^= x >> 33;
                vals[size_t(i)] = (float(x & 0xFFFFu) / 32767.5f - 1.0f) * 0.05f;
            }
        }
        ggml_backend_tensor_set(t, vals.data(), 0, nbytes);
    } else {
        std::vector<uint8_t> zeros(nbytes, 0);
        ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
    }
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_llama(
        ggml_backend_dev_t dev, uint32_t n_ctx_train) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mparams.devices = devs;
    mparams.n_gpu_layers = 999;

    return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_init_from_user(gguf.get(), det_init_tensor, nullptr, mparams),
        llama_model_free);
}

std::vector<ggml_fp16_t> make_pattern_rows(uint32_t layer, uint32_t kind, uint32_t rows, int64_t ne0) {
    std::vector<ggml_fp16_t> out(size_t(rows) * size_t(ne0));
    for (uint32_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < ne0; ++c) {
            const float val = float(((layer * 17u + kind * 5u + r * 3u + uint32_t(c)) % 97u)) * 0.03125f - 1.5f;
            out[size_t(r) * size_t(ne0) + size_t(c)] = ggml_fp32_to_fp16(val);
        }
    }
    return out;
}

bool test_grow_trim_and_data_preservation() {
    bool ok = true;
    fake_non_vmm_gpu gpu("FakeROCm");
    ok = require(llama_kv_growable_buft(&gpu.device) == nullptr,
                 "1: fake non-VMM GPU exposes no growable buffer type") && ok;

    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  ne0      = int64_t(n_head) * head_dim;
    constexpr uint32_t n_grow   = 256;
    constexpr uint32_t size_max = 1024;
    const size_t row_bytes      = ggml_row_size(GGML_TYPE_F16, ne0);

    // 1a: no_alloc sizing reports can_grow() == true and full size_max bytes for fit_context.
    {
        auto model = make_stub_model(n_layer, n_head, head_dim);
        model->hparams.no_alloc = true;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                          /*unified=*/true, size_max, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
                          LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", n_grow, &gpu.device);
        ok = require(kv.get_can_grow(), "1a: no_alloc non-VMM cache reports get_can_grow() == true") && ok;
        ok = require(kv.can_spill(), "1a: no_alloc non-VMM cache reports can_spill() == true") && ok;
        const auto mb = kv.memory_breakdown();
        const size_t expected_full = size_t(n_layer) * 2u * row_bytes * size_max;
        ok = require(mb.count(&gpu.buft) == 1 && mb.at(&gpu.buft) >= expected_full,
                     "1a: no_alloc breakdown reports full size_max bytes") && ok;
    }

    // 1b: live allocation starts at n_grow cells, grows in steps, preserves data, trims back.
    auto model = make_stub_model(n_layer, n_head, head_dim);
    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                      /*unified=*/true, size_max, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
                      LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", n_grow, &gpu.device);
    int sync_calls = 0;
    kv.set_sync([&]() { ++sync_calls; });

    ok = require(kv.get_can_grow(), "1b: live non-VMM cache reports get_can_grow() == true") && ok;
    ok = require(kv.get_size() == n_grow, "1b: initial get_size() equals n_grow") && ok;
    ok = require(kv.get_size_max() == size_max, "1b: get_size_max() equals size_max") && ok;
    {
        const auto mb = kv.memory_breakdown();
        const size_t expected_init = size_t(n_layer) * 2u * row_bytes * n_grow;
        const size_t full_bytes    = size_t(n_layer) * 2u * row_bytes * size_max;
        ok = require(mb.count(&gpu.buft) == 1 && mb.at(&gpu.buft) >= expected_init && mb.at(&gpu.buft) < full_bytes,
                     "1b: initial allocation is n_grow bytes, not full size_max") && ok;
    }

    // Seed K and V rows in [0, n_grow) on all layers.
    std::vector<std::vector<ggml_fp16_t>> ref_k(n_layer), ref_v(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        ref_k[il] = make_pattern_rows(il, 0, n_grow, ne0);
        ref_v[il] = make_pattern_rows(il, 1, n_grow, ne0);
        ggml_tensor * kt = kv.get_k_storage(int32_t(il));
        ggml_tensor * vt = kv.get_v_storage(int32_t(il));
        ok = require(kt->ne[1] == n_grow && vt->ne[1] == n_grow, "1b: initial backing tensors sized to n_grow") && ok;
        ggml_backend_tensor_set(kt, ref_k[il].data(), 0, ref_k[il].size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(vt, ref_v[il].data(), 0, ref_v[il].size() * sizeof(ggml_fp16_t));
    }

    // Grow 256 -> 512 -> 1024.
    const uint32_t gen0 = kv.get_generation();
    ok = require(kv.grow_cells(n_grow + 1), "2: grow_cells(257) succeeds") && ok;
    ok = require(kv.get_size() == n_grow * 2, "2: get_size() grew to 512") && ok;
    ok = require(kv.get_generation() > gen0, "2: generation bumped after grow") && ok;
    ok = require(sync_calls == 1, "2: sync_cb called before realloc growth") && ok;

    const uint32_t gen1 = kv.get_generation();
    ok = require(kv.grow_cells(size_max), "2: grow_cells(1024) succeeds") && ok;
    ok = require(kv.get_size() == size_max, "2: get_size() grew to 1024") && ok;
    ok = require(kv.get_generation() > gen1, "2: generation bumped on second grow") && ok;
    ok = require(sync_calls == 2, "2: sync_cb called on second realloc growth") && ok;

    for (uint32_t il = 0; il < n_layer; ++il) {
        ggml_tensor * kt = kv.get_k_storage(int32_t(il));
        ggml_tensor * vt = kv.get_v_storage(int32_t(il));
        ok = require(kt->ne[1] == size_max && vt->ne[1] == size_max, "2: backing tensors resized to 1024") && ok;
        std::vector<ggml_fp16_t> got_k(size_t(size_max) * size_t(ne0));
        std::vector<ggml_fp16_t> got_v(size_t(size_max) * size_t(ne0));
        ggml_backend_tensor_get(kt, got_k.data(), 0, got_k.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_get(vt, got_v.data(), 0, got_v.size() * sizeof(ggml_fp16_t));
        ok = require(std::memcmp(got_k.data(), ref_k[il].data(), ref_k[il].size() * sizeof(ggml_fp16_t)) == 0,
                     "2: K prefix preserved bit-for-bit across two realloc grows") && ok;
        ok = require(std::memcmp(got_v.data(), ref_v[il].data(), ref_v[il].size() * sizeof(ggml_fp16_t)) == 0,
                     "2: V prefix preserved bit-for-bit across two realloc grows") && ok;
        bool tail_zero = true;
        for (size_t idx = ref_k[il].size(); idx < got_k.size(); ++idx) {
            if (got_k[idx] != 0 || got_v[idx] != 0) {
                tail_zero = false;
                break;
            }
        }
        ok = require(tail_zero, "2: newly grown KV tail rows are zero-initialized") && ok;
    }

    // Trim back 1024 -> 256.
    const uint32_t gen2 = kv.get_generation();
    kv.trim_cells(n_grow);
    ok = require(kv.get_size() == n_grow, "3: trim_cells(256) shrank get_size() back to 256") && ok;
    ok = require(kv.get_generation() > gen2, "3: generation bumped on trim") && ok;
    ok = require(sync_calls == 3, "3: sync_cb called before realloc shrink") && ok;
    {
        const auto mb = kv.memory_breakdown();
        const size_t full_bytes = size_t(n_layer) * 2u * row_bytes * size_max;
        ok = require(mb.at(&gpu.buft) < full_bytes / 2, "3: memory_breakdown() shrank after trim_cells()") && ok;
    }
    for (uint32_t il = 0; il < n_layer; ++il) {
        ggml_tensor * kt = kv.get_k_storage(int32_t(il));
        ggml_tensor * vt = kv.get_v_storage(int32_t(il));
        ok = require(kt->ne[1] == n_grow && vt->ne[1] == n_grow, "3: backing tensors shrunk back to 256") && ok;
        std::vector<ggml_fp16_t> got_k(ref_k[il].size());
        std::vector<ggml_fp16_t> got_v(ref_v[il].size());
        ggml_backend_tensor_get(kt, got_k.data(), 0, got_k.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_get(vt, got_v.data(), 0, got_v.size() * sizeof(ggml_fp16_t));
        ok = require(std::memcmp(got_k.data(), ref_k[il].data(), ref_k[il].size() * sizeof(ggml_fp16_t)) == 0 &&
                     std::memcmp(got_v.data(), ref_v[il].data(), ref_v[il].size() * sizeof(ggml_fp16_t)) == 0,
                     "3: KV rows preserved bit-for-bit after trim_cells()") && ok;
    }
    return ok;
}

bool test_oom_rollback() {
    bool ok = true;
    fake_non_vmm_gpu gpu("FakeROCmOOM");
    constexpr uint32_t n_layer  = 2;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  ne0      = int64_t(n_head) * head_dim;
    constexpr uint32_t n_grow   = 256;
    constexpr uint32_t size_max = 1024;

    auto model = make_stub_model(n_layer, n_head, head_dim);
    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                      /*unified=*/true, size_max, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
                      LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", n_grow, &gpu.device);

    const auto ref_k0 = make_pattern_rows(0, 0, n_grow, ne0);
    const auto ref_v0 = make_pattern_rows(0, 1, n_grow, ne0);
    ggml_backend_tensor_set(kv.get_k_storage(0), ref_k0.data(), 0, ref_k0.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(kv.get_v_storage(0), ref_v0.data(), 0, ref_v0.size() * sizeof(ggml_fp16_t));

    // Allow layer 0 K & V to grow (2 allocs), fail on layer 1 K (3rd alloc), then allow rollback allocs?
    // Set fail_after_allocs so layer 0 grows, layer 1 fails, and layer 0 keeps either rolled-back or grown
    // buffer safely without losing data or corrupting size.
    const int base_allocs = gpu.alloc_count;
    gpu.fail_after_allocs = base_allocs + 2; // fail on layer 1 K; rollback allocs also fail unless lifted, wait:
    // Let layer 1 fail cleanly: layer 0 K (alloc +0) + V (alloc +1) succeed; layer 1 K (alloc +2) fails.
    const uint32_t gen_before = kv.get_generation();
    const bool grew = kv.grow_cells(n_grow * 2);
    ok = require(!grew, "4: grow_cells() returns false when layer 1 allocation fails") && ok;
    ok = require(kv.get_size() == n_grow, "4: get_size() remains at n_grow after failed growth") && ok;
    ok = require(kv.get_generation() > gen_before, "4: generation bumps when layer 0 pointer changed during failed grow") && ok;

    // Lift failure limit and verify layer 0 data is intact and subsequent growth succeeds.
    gpu.fail_after_allocs = -1;
    std::vector<ggml_fp16_t> got_k0(ref_k0.size()), got_v0(ref_v0.size());
    ggml_backend_tensor_get(kv.get_k_storage(0), got_k0.data(), 0, got_k0.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_get(kv.get_v_storage(0), got_v0.data(), 0, got_v0.size() * sizeof(ggml_fp16_t));
    ok = require(std::memcmp(got_k0.data(), ref_k0.data(), ref_k0.size() * sizeof(ggml_fp16_t)) == 0 &&
                 std::memcmp(got_v0.data(), ref_v0.data(), ref_v0.size() * sizeof(ggml_fp16_t)) == 0,
                 "4: layer 0 KV rows preserved bit-for-bit after mid-growth OOM") && ok;
    ok = require(kv.grow_cells(n_grow * 2) && kv.get_size() == n_grow * 2,
                 "4: subsequent grow_cells() recovers cleanly once memory is available") && ok;
    return ok;
}

bool test_dynamic_q8_host_and_ssd_spill() {
    bool ok = true;
    fake_non_vmm_gpu gpu("FakeROCmSpill");
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  ne0      = int64_t(n_head) * head_dim;
    constexpr uint32_t n_grow   = 256;
    constexpr uint32_t size_max = 1024;
    const size_t f16_layer_row  = 2u * ggml_row_size(GGML_TYPE_F16, ne0);
    const size_t q8_layer_row   = 2u * ggml_row_size(GGML_TYPE_Q8_0, ne0);

    const std::filesystem::path spill_dir =
        std::filesystem::temp_directory_path() / "inferssd_test_kv_realloc_spill";
    std::error_code ec;
    std::filesystem::remove_all(spill_dir, ec);
    std::filesystem::create_directories(spill_dir, ec);

    auto model = make_stub_model(n_layer, n_head, head_dim);
    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/true,
                      /*unified=*/true, size_max, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
                      LLAMA_SWA_TYPE_NONE, nullptr, nullptr, "", n_grow, &gpu.device);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = spill_dir.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    budget->dynamic_q8      = true;
    budget->resident_cells  = n_grow;
    // Allow 4 layers of F16 at n_grow, then force Q8_0 -> HOST -> SSD as cells grow to 1024.
    budget->device_limit[&gpu.device] = f16_layer_row * n_grow * n_layer + q8_layer_row * 64;
    budget->host_limit                = q8_layer_row * size_max * 2;
    budget->device_shared[&gpu.device] = false;
    budget->synchronize = [](int32_t) {};

    ok = require(kv.set_kv_spill(budget), "5: set_kv_spill() succeeds on non-VMM realloc KV cache") && ok;

    // Seed initial rows before growing across compression/host/SSD tiers.
    for (uint32_t il = 0; il < n_layer; ++il) {
        auto rk = make_pattern_rows(il, 0, n_grow, ne0);
        auto rv = make_pattern_rows(il, 1, n_grow, ne0);
        ggml_backend_tensor_set(kv.get_k_storage(int32_t(il)), rk.data(), 0, rk.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(kv.get_v_storage(int32_t(il)), rv.data(), 0, rv.size() * sizeof(ggml_fp16_t));
    }

    // Grow to 512 (triggers dynamic Q8_0 compression on non-VMM RESIDENT stores).
    ok = require(kv.grow_cells(n_grow * 2), "5: grow_cells(512) with dynamic Q8_0 succeeds") && ok;
    ok = require(kv.get_n_layers_quantized() > 0, "5: layers compressed to Q8_0 on non-VMM GPU") && ok;

    // Grow to 1024 (triggers HOST and/or SSD spill on non-VMM GPU — exercises SSD slot sizing!).
    ok = require(kv.grow_cells(size_max), "5: grow_cells(1024) with HOST/SSD spill succeeds") && ok;
    ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) > 0 ||
                 kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) > 0,
                 "5: overflow layers spilled to HOST/SSD") && ok;

    // Clear and trim back to n_grow -> layers must promote back to RESIDENT F16 cleanly.
    kv.clear(true);
    kv.trim_cells(n_grow);
    ok = require(kv.get_size() == n_grow, "5: trim_cells(256) after spill shrinks to 256") && ok;
    ok = require(kv.get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == n_layer,
                 "5: all layers promoted back to RESIDENT after clear + trim") && ok;
    ok = require(kv.get_n_layers_quantized() == 0,
                 "5: all layers restored back to F16 after clear + trim") && ok;

    // Verify re-growth still works on the restored realloc-backed RESIDENT F16 stores.
    ok = require(kv.grow_cells(n_grow * 2) && kv.get_size() == n_grow * 2,
                 "5: re-growth after RESIDENT F16 restoration succeeds") && ok;

    std::filesystem::remove_all(spill_dir, ec);
    return ok;
}

bool test_end_to_end_context_above_32768() {
    bool ok = true;
    fake_non_vmm_gpu gpu("FakeROCmE2E");
    constexpr uint32_t n_ctx_train = 65536;

    auto model = make_real_tiny_llama(&gpu.device, n_ctx_train);
    ok = require(model != nullptr, "6: tiny real Llama model created on non-VMM GPU") && ok;
    if (!model) {
        return false;
    }

    char err[256] = {};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, nullptr, 0, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    ok = require(opts != nullptr, "6: SSD options created") && ok;
    if (!opts) {
        return false;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 0;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    cp.ssd_options     = opts.get();

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    ok = require(ctx != nullptr, "6: llama_init_from_model succeeded on non-VMM GPU") && ok;
    if (!ctx) {
        return false;
    }
    const uint32_t fitted_ctx = llama_n_ctx(ctx.get());
    ok = require(fitted_ctx > 32768 && fitted_ctx == n_ctx_train,
                 "6: auto-fitted n_ctx on non-VMM GPU exceeds 32768 cap (reached 65536)") && ok;
    ok = require(ctx->get_memory()->get_can_grow(), "6: context memory reports get_can_grow() == true") && ok;

    // Decode a short prompt, then grow past n_grow_default (8192 -> 16384), then decode another token
    // and compare logits bit-for-bit against a fixed non-growing CPU reference context!
    const std::vector<llama_token> prompt = { 1, 5, 11, 17, 23, 29, 31, 37 };
    const llama_token next_tok = 41;

    auto decode_tokens = [](llama_context * c, const std::vector<llama_token> & toks, int32_t pos0) {
        llama_batch b = llama_batch_init(int32_t(toks.size()), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            b.token[i]     = toks[i];
            b.pos[i]       = pos0 + int32_t(i);
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (i + 1 == toks.size()) ? 1 : 0;
        }
        b.n_tokens = int32_t(toks.size());
        const int rc = llama_decode(c, b);
        llama_batch_free(b);
        return rc == 0;
    };

    ok = require(decode_tokens(ctx.get(), prompt, 0), "6: prompt decode succeeded before KV growth") && ok;
    // Force a real reallocation growth step (8192 -> 16384) while KV holds live prompt cells!
    ok = require(ctx->get_memory()->reserve_cells(9000), "6: reserve_cells(9000) grew KV across 8192 boundary") && ok;
    ok = require(decode_tokens(ctx.get(), { next_tok }, int32_t(prompt.size())),
                 "6: post-growth decode succeeded after KV reallocation") && ok;
    const float * got_logits = llama_get_logits_ith(ctx.get(), 0);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    ok = require(got_logits != nullptr && n_vocab == 64, "6: post-growth logits readable") && ok;

    // Fixed non-growing reference context on the same non-VMM GPU (n_ctx = 1024 <= n_grow_default).
    llama_context_params ref_cp = llama_context_default_params();
    ref_cp.n_ctx           = 1024;
    ref_cp.n_batch         = 512;
    ref_cp.n_ubatch        = 512;
    ref_cp.type_k          = GGML_TYPE_F16;
    ref_cp.type_v          = GGML_TYPE_F16;
    ref_cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    ref_cp.n_threads       = 1;
    ref_cp.n_threads_batch = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> ref_ctx(
        llama_init_from_model(model.get(), ref_cp), llama_free);
    ok = require(ref_ctx != nullptr &&
                 decode_tokens(ref_ctx.get(), prompt, 0) &&
                 decode_tokens(ref_ctx.get(), { next_tok }, int32_t(prompt.size())),
                 "6: fixed-cache reference decode succeeded") && ok;
    if (ref_ctx && got_logits) {
        const float * ref_logits = llama_get_logits_ith(ref_ctx.get(), 0);
        float max_diff = 0.0f;
        for (int i = 0; i < n_vocab; ++i) {
            max_diff = std::max(max_diff, std::fabs(got_logits[i] - ref_logits[i]));
        }
        std::printf("test_end_to_end_context_above_32768: fitted_ctx=%u max_diff=%g\n", fitted_ctx, max_diff);
        ok = require(max_diff == 0.0f, "6: post-growth logits match fixed-cache reference bit-for-bit") && ok;
    }

    return ok;
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    bool ok = true;
    ok = test_grow_trim_and_data_preservation() && ok;
    ok = test_oom_rollback() && ok;
    ok = test_dynamic_q8_host_and_ssd_spill() && ok;
    ok = test_end_to_end_context_above_32768() && ok;

    llama_backend_free();
    if (!ok) {
        return 1;
    }
    std::printf("PASS: test-kv-realloc-grow\n");
    return 0;
}
