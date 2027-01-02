// Tests runtime dynamic VRAM F16 -> VRAM Q8_0 (+Hadamard) KV cache compression and 4-tier hierarchy:
// 1. Exact mathematical equivalence between dynamic F16 -> Hadamard -> Q8_0 conversion and
//    ggml_gen_hadamard + ggml_mul_mat + ggml_cpy(Q8_0) across head_dim = 64, 128, 256.
// 2. Mixed-layer state (layer 0 = F16 with null rot, layer 1 = Q8_0 with non-null rot) and
//    end-to-end ggml_flash_attn_ext output accuracy vs pure F16 reference.
// 3. Full 4-tier progression on a discrete GPU (VRAM F16 -> VRAM Q8_0 -> Host RAM Q8_0 -> SSD Q8_0),
//    verifying ~47% VRAM savings before any Host/SSD spill, Q8_0 Host/SSD transfer size, promotion
//    back, and reactive compression on commit() refusal / spill_one_device_layer().
// 4. clear() and seq_rm() + trim_cells() restore dynamically compressed layers cleanly back to F16,
//    release attn_rot, restore exact budget accounting, and bump generation.
// 5. state_write() / state_check() / state_read() checkpoint round-trips across F16 <-> Q8_0 layers.
// 6. Eligibility guards (head_dim != 64/128/256, non-square heads, MLA, v_trans, already quantized,
//    LLAMA_KV_DYNAMIC_Q8=0, LLAMA_ATTN_ROT_DISABLE=1, budget->dynamic_q8=false) and end-to-end
//    llama_context::fit_context dynamic Q8_0 admission + numeric 4096 unaffected check.
// 11. A model with a fused QKV projection, whose Q, K and V are strided views, decodes with a rotated Q8_0 cache.

#include "llama-batch.h"
#include "llama-cpp.h"
#include "llama-context.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-model-saver.h"
#include "llama-ssd.h"
#include "ssd/expert-homes.h"
#include "llama-vocab.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cpu/ssd/api.h"
#include "ggml-cuda/ssd/reserve-budget.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-vulkan/vulkan-admission.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace {

bool require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return ok;
}

void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct scoped_env {
    std::string key;
    bool        had_prev = false;
    std::string prev;

    scoped_env(const char * k, const char * val) : key(k) {
        if (const char * cur = std::getenv(k)) {
            had_prev = true;
            prev     = cur;
        }
        set_env_var(k, val);
    }

    ~scoped_env() {
        set_env_var(key.c_str(), had_prev ? prev.c_str() : nullptr);
    }
};

// Deterministic pseudo-random signal with realistic scale plus occasional channel outliers so
// Hadamard rotation is exercised meaningfully.
float det_signal(int64_t idx) {
    uint64_t x = static_cast<uint64_t>(idx) * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33;
    float v = (static_cast<float>(x & 0xFFFFu) / 32767.5f) - 1.0f;
    if ((idx % 29) == 0) {
        v *= 6.0f;
    }
    return v;
}

std::unique_ptr<llama_model> make_model(uint32_t layers_count, uint32_t n_head_kv, uint32_t head_dim_k, uint32_t head_dim_v) {
    auto model = std::make_unique<llama_model>(llama_model_default_params());
    model->hparams = {};
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.n_layer            = layers_count;
    model->hparams.n_embd             = n_head_kv * head_dim_k;
    model->hparams.n_ctx_train        = 4096;
    model->hparams.n_embd_head_k_full = head_dim_k;
    model->hparams.n_embd_head_v_full = head_dim_v;
    for (uint32_t il = 0; il < layers_count; ++il) {
        model->hparams.n_head_arr[il]    = n_head_kv;
        model->hparams.n_head_kv_arr[il] = n_head_kv;
    }
    return model;
}

ggml_tensor * mul_mat_aux(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur) / n);
    res = ggml_mul_mat(ctx, rot, res);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
    return res;
}

void fwht_orthonormal_ref(float * x, int64_t n) {
    for (int64_t len = 1; len < n; len <<= 1) {
        const int64_t step = len << 1;
        for (int64_t i = 0; i < n; i += step) {
            for (int64_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(float(n));
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

std::vector<float> dequant_layer_to_unrotated_f32(
        const llama_kv_cache & kv, int kind, int32_t il, uint32_t n_cells, int64_t row_ne0) {
    ggml_context_ptr vctx(ggml_init({ ggml_tensor_overhead() * 16, nullptr, true }));
    const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
    ggml_tensor * t = kind == 0 ? kv.get_k(vctx.get(), il, n_cells, sinfo)
                                : kv.get_v(vctx.get(), il, n_cells, sinfo);

    std::vector<float> out(size_t(row_ne0) * n_cells, 0.0f);
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> raw(size_t(row_ne0) * n_cells);
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size() * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(raw.data(), out.data(), int64_t(raw.size()));
        return out;
    }

    const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, row_ne0);
    std::vector<uint8_t> raw(q8_row * n_cells);
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    ggml_tensor * rot = kind == 0 ? kv.get_k_rot(il) : kv.get_v_rot(il);
    const int64_t nrot = rot ? rot->ne[0] : 0;

    for (uint32_t c = 0; c < n_cells; ++c) {
        float * dst = out.data() + size_t(c) * size_t(row_ne0);
        traits->to_float(raw.data() + size_t(c) * q8_row, dst, row_ne0);
        if (nrot > 0) {
            for (int64_t off = 0; off < row_ne0; off += nrot) {
                fwht_orthonormal_ref(dst + off, nrot);
            }
        }
    }
    return out;
}

void write_f16_layer_rows(
        const llama_kv_cache & kv, int kind, int32_t il, uint32_t from, uint32_t to,
        int64_t row_ne0, const std::vector<ggml_fp16_t> & data) {
    ggml_context_ptr vctx(ggml_init({ ggml_tensor_overhead() * 16, nullptr, true }));
    const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
    ggml_tensor * t = kind == 0 ? kv.get_k(vctx.get(), il, to, sinfo)
                                : kv.get_v(vctx.get(), il, to, sinfo);
    const size_t row_bytes = size_t(row_ne0) * sizeof(ggml_fp16_t);
    ggml_backend_tensor_set(t, data.data(), size_t(from) * row_bytes, size_t(to - from) * row_bytes);
}

struct io_vector final : llama_io_write_i {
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

struct io_reader final : llama_io_read_i {
    const std::vector<uint8_t> & data;
    size_t pos = 0;
    explicit io_reader(const std::vector<uint8_t> & data) : data(data) {}
    const uint8_t * read(size_t size) override {
        if (pos + size > data.size()) {
            throw std::runtime_error("state read past end");
        }
        const uint8_t * p = data.data() + pos;
        pos += size;
        return p;
    }
    void read_to(void * dst, size_t size) override {
        std::memcpy(dst, read(size), size);
    }
    size_t n_bytes() override { return pos; }
};

// Fake discrete GPU backed by CPU growable buffers, matching test-kv-spill.cpp.
struct fake_gpu_growable {
    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};
    ggml_backend             backend       = {};

    static ggml_backend_buffer_type * s_buft;
    static ggml_backend_buffer_type * s_growable_buft;
    static ggml_backend_buffer_type_t s_cpu_growable;
    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);
    static size_t (*s_cpu_get_commit_granularity)(ggml_backend_buffer_t);
    static void (*s_cpu_get_memory)(ggml_backend_dev_t, size_t *, size_t *);
    static bool   s_fail_commit;
    static int    s_commit_calls;
    static bool   s_use_mock_mem;
    static size_t s_mock_free;
    static size_t s_mock_total;

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t) { return s_buft; }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
    static const char * dev_name(ggml_backend_dev_t) { return "FakeDynQ8GPU"; }
    static const char * buft_name(ggml_backend_buffer_type_t) { return "FakeDynQ8GPU"; }
    static const char * growable_buft_name(ggml_backend_buffer_type_t) { return "FakeDynQ8GPU_Growable"; }
    static void dev_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        if (s_use_mock_mem) {
            *free  = s_mock_free;
            *total = s_mock_total;
            return;
        }
        s_cpu_get_memory(dev, free, total);
    }
    static bool supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) {
        return b == s_buft || b == s_growable_buft;
    }
    static ggml_backend_buffer_type_t get_growable(ggml_backend_dev_t) { return s_growable_buft; }
    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        ++s_commit_calls;
        if (s_fail_commit && bytes > 0) {
            return false;
        }
        return s_cpu_set_committed(buf, bytes);
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        return s_cpu_get_committed(buf);
    }
    static size_t get_commit_granularity(ggml_backend_buffer_t buf) {
        return s_cpu_get_commit_granularity ? s_cpu_get_commit_granularity(buf) : size_t(1);
    }
    static size_t get_alloc_granularity(ggml_backend_buffer_type_t) {
        return size_t(1);
    }
    static bool get_admission_headroom(ggml_backend_dev_t dev, size_t * out_free, size_t * out_overage) {
        if (!dev || !out_free || !out_overage) {
            return false;
        }
        size_t total = 0;
        dev_get_memory(dev, out_free, &total);
        *out_overage = 0;
        return true;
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
        if (std::strcmp(name, GGML_BACKEND_BUFFER_GET_COMMIT_GRANULARITY_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_commit_granularity);
        }
        if (std::strcmp(name, GGML_BACKEND_BUFT_GET_ALLOC_GRANULARITY_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_alloc_granularity);
        }
        if (std::strcmp(name, GGML_BACKEND_DEV_GET_ADMISSION_HEADROOM_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_admission_headroom);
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
        s_cpu_get_commit_granularity = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
            ggml_backend_reg_get_proc_address(cpu_reg, GGML_BACKEND_BUFFER_GET_COMMIT_GRANULARITY_PROC_NAME));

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
        s_cpu_get_memory = cpu_dev->iface.get_memory;
        device.reg = &reg;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_memory = dev_get_memory;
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
size_t (*fake_gpu_growable::s_cpu_get_commit_granularity)(ggml_backend_buffer_t) = nullptr;
void (*fake_gpu_growable::s_cpu_get_memory)(ggml_backend_dev_t, size_t *, size_t *) = nullptr;
bool   fake_gpu_growable::s_fail_commit  = false;
int    fake_gpu_growable::s_commit_calls = 0;
bool   fake_gpu_growable::s_use_mock_mem = false;
size_t fake_gpu_growable::s_mock_free    = 0;
size_t fake_gpu_growable::s_mock_total   = 0;

// Fake unified GPU device for end-to-end llama_context::fit_context dynamic Q8_0 tests.
struct fake_fit_gpu {
    std::string name;
    std::string growable_name;
    enum ggml_backend_dev_type type = GGML_BACKEND_DEVICE_TYPE_IGPU;
    size_t free_vram  = size_t(26) << 20;
    size_t total_vram = size_t(256) << 20;
    int64_t max_mul_mat_tokens  = 0;
    int64_t max_set_rows_tokens = 0;
    bool track_allocations        = false;
    bool fail_alloc_over_free     = false;
    bool buft_report_last_failure = true;
    bool buft_fail_unknown_deficit = false;
    bool buft_fail_non_memory      = false;
    size_t admission_reserve_bytes   = 0;
    size_t commit_granularity_bytes  = 0;
    size_t alloc_granularity_bytes   = 0;
    size_t buft_alignment_bytes      = 0;
    int64_t quantized_row_padding    = 0;
    bool   enable_growable_buft        = true;
    bool   strict_heap_admission       = false;
    bool   strict_kv_admission         = false;
    bool   enforce_reserve_on_commit   = false;
    bool   charge_shared_kv_staging    = false;
    bool   shares_host_memory_override = false;
    size_t strict_heap_min_alloc       = 0;
    size_t fail_alloc_min_size         = 0;
    size_t shared_staging_held         = 0;
    int    pending_shared_q8_sets      = 0;
    int    strict_alloc_refusals       = 0;
    bool   report_commit_granularity   = true;
    bool   report_admission_headroom = true;
    bool   report_admission_includes_host = true;
    bool   has_last_buft_alloc_fail  = false;
    ggml_backend_alloc_failure_info last_buft_alloc_fail = {};
    bool   enable_ssd_vram_provider   = false;
    bool   enable_slot_mapping        = false;
    size_t slot_map_charge_bytes      = 0;
    int    slot_maps_created          = 0;
    int    slot_maps_freed            = 0;
    int    ssd_device_ordinal         = -1;
    size_t pass_vram_required_bytes   = 0;
    size_t pass_vram_held_bytes       = 0;
    size_t pass_fixed_scratch_bytes   = 0;
    bool   pass_fixed_scratch_held    = false;
    int    pass_reserve_calls         = 0;
    bool   pass_fail_unknown_deficit  = false;
    bool   pass_fail_non_resource     = false;
    bool   pass_fail_pinned_host      = false;
    // Optional Vulkan heap-budget overage & gather-enabled prefill pass modeling (uses exact production helpers).
    bool     pass_vk_heap_mode        = false;
    uint64_t pass_vk_heap_budget      = 0;
    uint64_t pass_vk_heap_usage       = 0;
    bool     pass_vk_gather_mode      = false;
    size_t   pass_vk_work_need        = 0;
    size_t   pass_vk_out_need         = 0;
    size_t   pass_vk_x_need           = 0;
    size_t   pass_vk_idx_need         = 0;
    size_t   pass_vk_in_need          = 0;
    size_t   pass_vk_w_need           = 0;
    size_t   pass_vk_norm_need        = 0;
    ssd_reserve_failure last_pass_fail = {};

    bool    enable_scratch_reserve      = false;
    bool    scratch_report_last_failure = true;
    size_t  scratch_required_bytes      = 0;
    int64_t scratch_min_tokens          = 512;
    bool    scratch_fail_unknown_size   = false;
    bool    scratch_fail_non_memory     = false;
    int     scratch_reserve_calls       = 0;
    bool    has_last_scratch_fail       = false;
    ggml_backend_alloc_failure_info last_scratch_fail = {};

    static fake_fit_gpu * s_ssd_devices[4];

    static const ssd::gpu::provider_v1 * get_ssd_provider_v1() {
        static const ssd_vram_tier_api tier_api = {
            3, sizeof(ssd_vram_tier_api),
            [](uint64_t, char *, size_t) -> void * { return nullptr; },
            [](void *) {},
            [](void *, const ssd_expert_layout *, char *, size_t) { return 0; },
            [](void *, uint64_t, uint64_t, int, char *, size_t) { return 0; },
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int, char *, size_t) { return 0; },
            [](void *, float *, size_t, char *, size_t) { return 0; },
            [](void *, char *, size_t) { return 0; },
        };
        static const ssd_vram_residency_api residency_api = {
            3, sizeof(ssd_vram_residency_api),
            [](void *, int32_t, const int32_t *, int count, uint8_t * out) {
                if (out && count > 0) { std::memset(out, 0, size_t(count)); }
            },
        };
        static const ssd_vram_format_api format_api = {
            5, sizeof(ssd_vram_format_api),
            [](void *, const ssd_vram_request *, int count, int * slots, char *, size_t) {
                for (int i = 0; i < count; ++i) { slots[i] = -1; }
                return 0;
            },
            [](void *, const void *, size_t, const ssd_vram_activation *, char *, size_t) { return 0; },
            [](void *, const ssd_vram_request *, int count, int, int * slots, char *, size_t) {
                for (int i = 0; i < count; ++i) { slots[i] = -1; }
                return 0;
            },
            [](void *, const void *, size_t, const int32_t *, const int32_t *, const float *, int,
               const ssd_vram_activation *, char *, size_t) { return 0; },
        };
        static const ssd_vram_prefill_api prefill_api = {
            12, sizeof(ssd_vram_prefill_api),
            [](void *, const ssd_vram_request *, int count, int * slots, char *, size_t) {
                for (int i = 0; i < count; ++i) { slots[i] = -1; }
                return 0;
            },
            [](void *) { return 0; },
            [](void *, const void *, size_t, const int32_t *, const float *, int, int,
               const ssd_vram_prefill_transient *, int, const ssd_vram_prefill_launch *, char *, size_t) { return 0; },
            [](void *, float *, size_t, ssd_vram_prefill_stats * st, char *, size_t) {
                if (st) { *st = {}; }
                return 0;
            },
            [](void *, char *, size_t) { return 0; },
            [](void *) { return 0; },
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int * admitted, char *, size_t) {
                if (admitted) { *admitted = 0; }
                return 0;
            },
            [](void *, ssd_vram_prefill_lane * lane) {
                if (lane) { *lane = {}; }
            },
            [](void *, const int32_t *, int, char *, size_t) { return 0; },
            [](void *, int32_t, const void *, const void *, const void *, char *, size_t) { return 0; },
            [](void *, int32_t, char *, size_t) { return 0; },
        };
        static const ssd_vram_deferred_api deferred_api = {
            3, sizeof(ssd_vram_deferred_api),
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int * queued, char *, size_t) {
                if (queued) { *queued = 0; }
                return 0;
            },
            [](void *, int32_t, ssd_vram_request *, int32_t *, int, int * count, char *, size_t) {
                if (count) { *count = 0; }
                return 0;
            },
            [](void *, char *, size_t) { return 0; },
        };
        static const ssd_vram_elastic_api elastic_api = {
            9, sizeof(ssd_vram_elastic_api),
            [](void *, int, char *, size_t) { return 0; },
            [](void *, int, char *, size_t) { return 0; },
            [](void *, char *, size_t) { return 0; },
            [](void *, int * slots, char *, size_t) {
                if (slots) { *slots = 0; }
                return 0;
            },
            [](void *, const ssd_vram_request *, const void *, const void *, const void *, int * copied, char *, size_t) {
                if (copied) { *copied = 0; }
                return 0;
            },
            [](void * ctx, int tokens, char * err, size_t err_sz) {
                auto * self = static_cast<fake_fit_gpu *>(ctx);
                if (!self) { return 0; }
                std::lock_guard<std::mutex> lk(self->alloc_mtx);
                self->last_pass_fail = {};
                if (tokens == 0) {
                    if (self->pass_vram_held_bytes > 0) {
                        self->adjust_free_locked(self->pass_vram_held_bytes, 0);
                        self->pass_vram_held_bytes = 0;
                    }
                    if (self->pass_fixed_scratch_held && self->pass_fixed_scratch_bytes > 0) {
                        self->adjust_free_locked(self->pass_fixed_scratch_bytes, 0);
                        self->pass_fixed_scratch_held = false;
                    }
                    return 0;
                }
                const size_t want = tokens > 512 ? self->pass_vram_required_bytes : 0;
                if (tokens > 0) {
                    ++self->pass_reserve_calls;
                }
                if (want > 0 && self->pass_fail_non_resource) {
                    self->last_pass_fail = { SSD_RESERVE_FAIL_OTHER, false, 0, false };
                    if (err && err_sz > 0) {
                        std::snprintf(err, err_sz, "simulated non-resource pass error on %s", self->name.c_str());
                    }
                    return 1;
                }
                if (want > 0 && self->pass_vk_heap_mode) {
                    const size_t def = ssd::gpu::vk_heap_budget_deficit(
                        self->pass_vk_heap_budget, self->pass_vk_heap_usage, want);
                    if (def > 0) {
                        const ggml_backend_alloc_failure_info alloc_fail = { true, false, true, def };
                        self->last_pass_fail = ssd::gpu::vk_prefill_pass_failure(alloc_fail, true, true, 0);
                        if (err && err_sz > 0) {
                            std::snprintf(err, err_sz, "Vulkan heap budget deficit on %s", self->name.c_str());
                        }
                        return 1;
                    }
                    self->adjust_free_locked(0, want);
                    self->pass_vram_held_bytes = want;
                    return 0;
                }
                if (tokens > 512 && self->pass_vk_gather_mode) {
                    if (self->pass_vram_held_bytes > 0) {
                        self->adjust_free_locked(self->pass_vram_held_bytes, 0);
                        self->pass_vram_held_bytes = 0;
                    }
                    ggml_backend_alloc_failure_info local_fail = {};
                    bool have_local_fail = false;
                    auto fake_alloc = [&](size_t bytes) -> size_t {
                        have_local_fail = false;
                        local_fail = {};
                        if (bytes == 0) {
                            return 0;
                        }
                        if (bytes > self->free_vram) {
                            have_local_fail = true;
                            local_fail = { true, false, true, bytes - self->free_vram };
                            return 0;
                        }
                        self->adjust_free_locked(0, bytes);
                        return bytes;
                    };
                    auto fake_free = [&](size_t bytes) {
                        if (bytes > 0) {
                            self->adjust_free_locked(bytes, 0);
                        }
                    };
                    auto fake_last_fail = [&](ggml_backend_alloc_failure_info * out) -> bool {
                        if (!have_local_fail || !out) {
                            return false;
                        }
                        *out = local_fail;
                        return true;
                    };
                    const size_t work_need = self->pass_vk_work_need > 0 ? self->pass_vk_work_need : size_t(4096);
                    const ssd::gpu::vk_prefill_mandatory_spec spec = {
                        /*gpu_gather_ok=*/true, tokens, /*x_rows=*/tokens,
                        work_need, self->pass_vk_out_need, self->pass_vk_x_need,
                        self->pass_vk_idx_need, self->pass_vk_in_need, /*buft_max_size=*/0,
                    };
                    ssd::gpu::vk_prefill_mandatory_allocs<size_t> mandatory = {};
                    bool failed_input = false;
                    if (!ssd::gpu::vk_reserve_prefill_mandatory_buffers(
                            spec, fake_alloc, fake_free, fake_last_fail,
                            mandatory, self->last_pass_fail, &failed_input)) {
                        if (err && err_sz > 0) {
                            std::snprintf(err, err_sz, "%s on %s",
                                failed_input ? "Vulkan prefill input allocation failed"
                                             : "Vulkan prefill working allocation failed",
                                self->name.c_str());
                        }
                        return 1;
                    }
                    size_t held = mandatory.work + mandatory.out + mandatory.x + mandatory.idx + mandatory.in;
                    // Best-effort metadata buffers allocated strictly AFTER the mandatory input path.
                    if (mandatory.idx == 0 && self->pass_vk_idx_need > 0) {
                        held += fake_alloc(self->pass_vk_idx_need);
                    }
                    if (self->pass_vk_w_need > 0) {
                        held += fake_alloc(self->pass_vk_w_need);
                    }
                    if (self->pass_vk_norm_need > 0) {
                        held += fake_alloc(self->pass_vk_norm_need);
                    }
                    self->pass_vram_held_bytes = held;
                    return 0;
                }
                // Model group-compute-adapter.cu: acquire fixed scratch first and keep it retained
                // even when a subsequent pass buffer or pinned host allocation fails.
                if (want > 0 && self->pass_fixed_scratch_bytes > 0 && !self->pass_fixed_scratch_held) {
                    const size_t fixed_target = self->pass_fixed_scratch_bytes > SIZE_MAX - self->admission_reserve_bytes
                        ? SIZE_MAX
                        : self->pass_fixed_scratch_bytes + self->admission_reserve_bytes;
                    if (fixed_target > self->free_vram) {
                        const bool is_host = self->type == GGML_BACKEND_DEVICE_TYPE_IGPU;
                        const size_t def = (fixed_target - self->free_vram) + want;
                        self->last_pass_fail = self->pass_fail_unknown_deficit
                            ? ssd_reserve_failure{ SSD_RESERVE_FAIL_RESOURCE, false, 0, is_host }
                            : ssd_reserve_failure{ SSD_RESERVE_FAIL_RESOURCE, true, uint64_t(def), is_host };
                        if (err && err_sz > 0) {
                            std::snprintf(err, err_sz, "insufficient free VRAM for fixed scratch on %s", self->name.c_str());
                        }
                        return 1;
                    }
                    self->adjust_free_locked(0, self->pass_fixed_scratch_bytes);
                    self->pass_fixed_scratch_held = true;
                }
                if (want > self->pass_vram_held_bytes) {
                    // Free previous pass buffers before allocating the grown pass (keeping fixed scratch retained).
                    if (self->pass_vram_held_bytes > 0) {
                        self->adjust_free_locked(self->pass_vram_held_bytes, 0);
                        self->pass_vram_held_bytes = 0;
                    }
                    const size_t target = want > SIZE_MAX - self->admission_reserve_bytes
                        ? SIZE_MAX
                        : want + self->admission_reserve_bytes;
                    if (target > self->free_vram) {
                        const bool is_host = self->type == GGML_BACKEND_DEVICE_TYPE_IGPU;
                        if (self->pass_fail_unknown_deficit) {
                            self->last_pass_fail = { SSD_RESERVE_FAIL_RESOURCE, false, 0, is_host };
                        } else {
                            self->last_pass_fail = {
                                SSD_RESERVE_FAIL_RESOURCE, true, uint64_t(target - self->free_vram), is_host
                            };
                        }
                        if (err && err_sz > 0) {
                            std::snprintf(err, err_sz, "insufficient free VRAM for pass on %s", self->name.c_str());
                        }
                        return 1;
                    }
                    if (self->pass_fail_pinned_host) {
                        // Simulate cudaMallocHost OOM after device pass buffers succeeded: pass buffers
                        // are released while fixed scratch stays retained, and host_pool=true is reported.
                        self->last_pass_fail = { SSD_RESERVE_FAIL_RESOURCE, false, 0, true };
                        if (err && err_sz > 0) {
                            std::snprintf(err, err_sz, "cudaMallocHost grouped input: out of memory");
                        }
                        return 1;
                    }
                    self->adjust_free_locked(0, want);
                    self->pass_vram_held_bytes = want;
                } else if (want < self->pass_vram_held_bytes) {
                    self->adjust_free_locked(self->pass_vram_held_bytes - want, 0);
                    self->pass_vram_held_bytes = want;
                }
                return 0;
            },
            [](void * ctx, ssd_reserve_failure * out) {
                if (!out) { return; }
                *out = {};
                if (auto * self = static_cast<fake_fit_gpu *>(ctx)) {
                    std::lock_guard<std::mutex> lk(self->alloc_mtx);
                    *out = self->last_pass_fail;
                }
            },
        };
        static const ssd::gpu::settings_api settings_api = {
            2, sizeof(ssd::gpu::settings_api), sizeof(ssd::runtime_services),
            [](const ssd::settings::snapshot *, const ssd::runtime_services * svc, char * err, size_t err_sz) noexcept -> void * {
                const int ord = svc ? svc->gpu_device : -1;
                if (ord >= 0 && ord < 4 && s_ssd_devices[ord]) {
                    return s_ssd_devices[ord];
                }
                if (err && err_sz > 0) { std::snprintf(err, err_sz, "unknown fake GPU ordinal %d", ord); }
                return nullptr;
            },
        };
        static const ssd::gpu::transport_v2 transport_api = {
            3, sizeof(ssd::gpu::transport_v2), sizeof(ssd::runtime_services),
            [](const ssd::runtime_services *, int ord, char *, size_t) noexcept -> void * {
                return (ord >= 0 && ord < 4 && s_ssd_devices[ord]) ? static_cast<void *>(s_ssd_devices[ord]) : nullptr;
            },
            [](void *) noexcept {},
            [](void *) noexcept {},
            [](void *, const ssd::gpu::stream_item *, size_t, uint64_t, uint64_t, void *) noexcept { return true; },
            [](void *, size_t, void *, bool * ahead) noexcept {
                if (ahead) { *ahead = false; }
                return true;
            },
            [](void *, size_t, void *) noexcept { return true; },
            [](void *, const ssd::gpu::stream_file *, size_t) noexcept { return true; },
        };
        static const ssd::gpu::provider_v1 provider = {
            2, sizeof(ssd::gpu::provider_v1),
            &tier_api, &residency_api, &format_api, &prefill_api, &elastic_api, &deferred_api,
            nullptr, nullptr, &settings_api, nullptr, &transport_api,
            [](int) { return false; },
            [](ggml_backend_t backend) -> int {
                auto * self = backend && backend->device ? from_dev(backend->device) : nullptr;
                return self ? self->ssd_device_ordinal : -1;
            },
            [](ggml_backend_t, const ssd::runtime_services *, char *, size_t) noexcept { return true; },
            [](ggml_backend_t) -> void * { return nullptr; },
        };
        return &provider;
    }
    static const ssd::gpu::provider_v1 * get_ssd_slot_provider_v1() {
        static const ssd::gpu::provider_v1 provider = [] {
            ssd::gpu::provider_v1 p = *get_ssd_provider_v1();
            p.residency = nullptr;
            p.device_is_unified = [](int) { return true; };
            return p;
        }();
        return &provider;
    }
    static const ssd::gpu::provider_v1 * get_ssd_dev_provider_v1(ggml_backend_dev_t dev) {
        auto * self = dev ? from_dev(dev) : nullptr;
        if (!self || !self->enable_ssd_vram_provider) { return nullptr; }
        return self->enable_slot_mapping ? get_ssd_slot_provider_v1() : get_ssd_provider_v1();
    }

    std::mutex alloc_mtx;
    std::unordered_map<ggml_backend_buffer_t, size_t> regular_allocs;
    std::unordered_map<ggml_backend_buffer_t, size_t> host_ptr_charges;
    std::unordered_map<ggml_backend_buffer_t, uint8_t *> aligned_raw_allocs;
    std::unordered_map<ggml_backend_buffer_t, size_t> growable_committed;
    std::unordered_map<ggml_backend_buffer_t, void (*)(ggml_backend_buffer_t)> orig_free_fn;
    std::unordered_map<ggml_backend_buffer_t, void (*)(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t)> orig_get_tensor_fn;
    std::unordered_map<ggml_backend_buffer_t, void (*)(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t)> orig_set_tensor_fn;
    ggml_backend_buffer_t (*orig_buft_alloc)(ggml_backend_buffer_type_t, size_t)     = nullptr;
    ggml_backend_buffer_t (*orig_growable_alloc)(ggml_backend_buffer_type_t, size_t) = nullptr;

    ggml_backend_buffer_type buft          = {};
    ggml_backend_buffer_type growable_buft = {};
    ggml_backend_reg         reg           = {};
    ggml_backend_device      device        = {};

    ggml_backend_dev_t cpu_dev = nullptr;
    ggml_backend_reg_t cpu_reg = nullptr;

    static bool (*s_cpu_set_committed)(ggml_backend_buffer_t, size_t);
    static size_t (*s_cpu_get_committed)(ggml_backend_buffer_t);
    static size_t (*s_cpu_get_commit_granularity)(ggml_backend_buffer_t);

    static fake_fit_gpu * from_dev(ggml_backend_dev_t dev) { return static_cast<fake_fit_gpu *>(dev->context); }
    static fake_fit_gpu * from_reg(ggml_backend_reg_t reg) { return static_cast<fake_fit_gpu *>(reg->context); }

    size_t round_commit_locked(size_t bytes) const {
        if (bytes == 0 || commit_granularity_bytes <= 1) {
            return bytes;
        }
        const size_t rem = bytes % commit_granularity_bytes;
        return rem == 0 ? bytes : bytes + (commit_granularity_bytes - rem);
    }

    size_t round_alloc_locked(size_t bytes) const {
        if (bytes == 0 || alloc_granularity_bytes <= 1) {
            return bytes;
        }
        const size_t rem = bytes % alloc_granularity_bytes;
        return rem == 0 ? bytes : bytes + (alloc_granularity_bytes - rem);
    }

    void adjust_free_locked(size_t freed, size_t taken) {
        if (pass_vk_heap_mode || strict_heap_admission) {
            pass_vk_heap_usage = pass_vk_heap_usage > freed ? pass_vk_heap_usage - freed : 0;
            pass_vk_heap_usage += taken;
            free_vram = pass_vk_heap_usage < pass_vk_heap_budget
                ? static_cast<size_t>(std::min<uint64_t>(pass_vk_heap_budget - pass_vk_heap_usage, total_vram))
                : 0;
            return;
        }
        size_t cur = free_vram;
        if (freed > 0) {
            cur = cur > total_vram - std::min(freed, total_vram) ? total_vram : cur + freed;
        }
        cur = cur > taken ? cur - taken : 0;
        free_vram = std::min(cur, total_vram);
    }

    static void regular_free_buffer(ggml_backend_buffer_t buf) {
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        void (*orig_free)(ggml_backend_buffer_t) = nullptr;
        uint8_t * aligned_raw = nullptr;
        if (self) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            if (auto it = self->regular_allocs.find(buf); it != self->regular_allocs.end()) {
                if (self->track_allocations) {
                    self->adjust_free_locked(it->second, 0);
                }
                self->regular_allocs.erase(it);
            }
            if (auto it = self->aligned_raw_allocs.find(buf); it != self->aligned_raw_allocs.end()) {
                aligned_raw = it->second;
                self->aligned_raw_allocs.erase(it);
            }
            if (auto it = self->orig_free_fn.find(buf); it != self->orig_free_fn.end()) {
                orig_free = it->second;
                self->orig_free_fn.erase(it);
            }
        }
        if (orig_free) {
            orig_free(buf);
        }
        if (aligned_raw) {
            delete[] aligned_raw;
        }
    }

    static bool fake_buft_get_last_alloc_failure(
            ggml_backend_buffer_type_t btype,
            struct ggml_backend_alloc_failure_info * out) {
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        if (!self || !out || btype != &self->buft) {
            return false;
        }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        if (!self->has_last_buft_alloc_fail) {
            return false;
        }
        *out = self->last_buft_alloc_fail;
        return true;
    }

    static ggml_backend_buffer_t regular_alloc_buffer(ggml_backend_buffer_type_t btype, size_t size) {
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        if (!self || !self->orig_buft_alloc) {
            return nullptr;
        }
        size_t charged = size;
        {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            self->has_last_buft_alloc_fail = false;
            self->last_buft_alloc_fail     = {};
            charged = self->round_alloc_locked(size);
            if (self->strict_heap_admission && size >= self->strict_heap_min_alloc) {
                const size_t def = ssd::gpu::vk_heap_budget_deficit(
                    self->pass_vk_heap_budget, self->pass_vk_heap_usage, charged);
                if (def > 0) {
                    ++self->strict_alloc_refusals;
                    self->has_last_buft_alloc_fail = true;
                    self->last_buft_alloc_fail     = { true, false, true, def };
                    return nullptr;
                }
            }
            const size_t target = charged > SIZE_MAX - self->admission_reserve_bytes
                ? SIZE_MAX
                : charged + self->admission_reserve_bytes;
            if ((self->fail_alloc_over_free || self->enforce_reserve_on_commit) &&
                    size >= self->fail_alloc_min_size && target > self->free_vram) {
                ++self->strict_alloc_refusals;
                self->has_last_buft_alloc_fail = true;
                if (self->buft_fail_non_memory) {
                    self->last_buft_alloc_fail = { false, false, false, 0 };
                } else if (self->buft_fail_unknown_deficit) {
                    self->last_buft_alloc_fail = { true, false, false, 0 };
                } else {
                    self->last_buft_alloc_fail = { true, false, true, target - self->free_vram };
                }
                return nullptr;
            }
        }
        ggml_backend_buffer_t buf = nullptr;
        uint8_t * aligned_raw = nullptr;
        if (self->buft_alignment_bytes > 0) {
            const size_t align = self->buft_alignment_bytes;
            aligned_raw = new (std::nothrow) uint8_t[size + align];
            if (aligned_raw) {
                const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(aligned_raw);
                const uintptr_t aligned_addr = (raw_addr + align - 1) & ~(uintptr_t(align) - 1);
                buf = ggml_backend_cpu_buffer_from_ptr(reinterpret_cast<void *>(aligned_addr), size);
                if (buf) {
                    buf->buft = btype;
                } else {
                    delete[] aligned_raw;
                    aligned_raw = nullptr;
                }
            }
        } else {
            buf = self->orig_buft_alloc(btype, size);
        }
        if (buf && (self->track_allocations || aligned_raw != nullptr)) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            self->orig_free_fn[buf] = buf->iface.free_buffer;
            if (aligned_raw != nullptr) {
                self->aligned_raw_allocs[buf] = aligned_raw;
            }
            if (self->track_allocations) {
                self->regular_allocs[buf] = charged;
                self->adjust_free_locked(0, charged);
            }
            buf->iface.free_buffer = regular_free_buffer;
        }
        return buf;
    }

    static size_t regular_buft_get_alignment(ggml_backend_buffer_type_t btype) {
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        if (self && self->buft_alignment_bytes > 0) {
            return self->buft_alignment_bytes;
        }
        return ggml_backend_cpu_buffer_type()->iface.get_alignment(ggml_backend_cpu_buffer_type());
    }

    static size_t regular_buft_get_alloc_size(ggml_backend_buffer_type_t btype, const ggml_tensor * tensor) {
        size_t size = ggml_nbytes(tensor);
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        if (self && self->quantized_row_padding > 0 && ggml_is_quantized(tensor->type)) {
            const int64_t ne0 = tensor->ne[0];
            if (ne0 % self->quantized_row_padding != 0) {
                size += ggml_row_size(tensor->type, self->quantized_row_padding - ne0 % self->quantized_row_padding);
            }
        }
        return size;
    }

    static void growable_get_tensor(ggml_backend_buffer_t buf, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        void (*orig_get)(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t) = nullptr;
        if (self) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            if (auto it = self->orig_get_tensor_fn.find(buf); it != self->orig_get_tensor_fn.end()) {
                orig_get = it->second;
            }
        }
        if (orig_get) {
            orig_get(buf, tensor, data, offset, size);
        }
        if (self && tensor && tensor->type == GGML_TYPE_F16 && offset == 0 && size > 0) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            if (self->charge_shared_kv_staging) {
                const size_t f16_row = ggml_row_size(GGML_TYPE_F16, tensor->ne[0]);
                const size_t n_rows  = f16_row > 0 ? size / f16_row : 0;
                const size_t q8_stage = ggml_row_size(GGML_TYPE_Q8_0, tensor->ne[0]) * n_rows;
                self->adjust_free_locked(0, q8_stage);
                self->shared_staging_held += q8_stage;
                ++self->pending_shared_q8_sets;
            }
        }
    }

    static void growable_set_tensor(ggml_backend_buffer_t buf, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        void (*orig_set)(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) = nullptr;
        if (self) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            if (auto it = self->orig_set_tensor_fn.find(buf); it != self->orig_set_tensor_fn.end()) {
                orig_set = it->second;
            }
        }
        if (orig_set) {
            orig_set(buf, tensor, data, offset, size);
        }
        if (self && tensor && tensor->type == GGML_TYPE_Q8_0 && offset == 0 && size > 0) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            if (self->charge_shared_kv_staging && self->pending_shared_q8_sets > 0) {
                --self->pending_shared_q8_sets;
                if (self->pending_shared_q8_sets == 0 && self->shared_staging_held > 0) {
                    self->adjust_free_locked(self->shared_staging_held, 0);
                    self->shared_staging_held = 0;
                }
            }
        }
    }

    static void growable_free_buffer(ggml_backend_buffer_t buf) {
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        void (*orig_free)(ggml_backend_buffer_t) = nullptr;
        if (self) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            if (auto it = self->growable_committed.find(buf); it != self->growable_committed.end()) {
                if (self->track_allocations) {
                    self->adjust_free_locked(it->second, 0);
                }
                self->growable_committed.erase(it);
            }
            if (auto it = self->orig_free_fn.find(buf); it != self->orig_free_fn.end()) {
                orig_free = it->second;
                self->orig_free_fn.erase(it);
            }
            self->orig_get_tensor_fn.erase(buf);
            self->orig_set_tensor_fn.erase(buf);
        }
        if (orig_free) {
            orig_free(buf);
        }
    }

    static ggml_backend_buffer_t growable_alloc_buffer(ggml_backend_buffer_type_t btype, size_t size) {
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        if (!self || !self->orig_growable_alloc) {
            return nullptr;
        }
        ggml_backend_buffer_t buf = self->orig_growable_alloc(btype, size);
        if (buf && self->track_allocations) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            self->orig_free_fn[buf]       = buf->iface.free_buffer;
            self->growable_committed[buf] = 0;
            buf->iface.free_buffer        = growable_free_buffer;
            if (self->charge_shared_kv_staging) {
                self->orig_get_tensor_fn[buf] = buf->iface.get_tensor;
                self->orig_set_tensor_fn[buf] = buf->iface.set_tensor;
                buf->iface.get_tensor         = growable_get_tensor;
                buf->iface.set_tensor         = growable_set_tensor;
            }
        }
        return buf;
    }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * buft_name(ggml_backend_buffer_type_t btype) {
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        return self ? self->name.c_str() : "FakeGPU";
    }
    static const char * growable_buft_name(ggml_backend_buffer_type_t btype) {
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        return self ? self->growable_name.c_str() : "FakeGPU_Growable";
    }
    static const char * dev_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static const char * dev_desc(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t dev) { return from_dev(dev)->type; }
    static void dev_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        auto * self = from_dev(dev);
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        *free  = self->free_vram;
        *total = self->total_vram;
    }
    static void host_ptr_free_buffer(ggml_backend_buffer_t buf) {
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        if (!self) { return; }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        if (auto it = self->host_ptr_charges.find(buf); it != self->host_ptr_charges.end()) {
            self->adjust_free_locked(it->second, 0);
            self->host_ptr_charges.erase(it);
        }
        ++self->slot_maps_freed;
    }
    static ggml_backend_buffer_t dev_buffer_from_host_ptr(
            ggml_backend_dev_t dev, void * ptr, size_t size, size_t /*max_tensor_size*/) {
        auto * self = dev ? from_dev(dev) : nullptr;
        if (!self || !self->enable_slot_mapping || !ptr || size == 0) {
            return nullptr;
        }
        static const ggml_backend_buffer_i iface = {
            /* .free_buffer   = */ host_ptr_free_buffer,
            /* .get_base      = */ [](ggml_backend_buffer_t b) { return b->context; },
            /* .init_tensor   = */ nullptr,
            /* .memset_tensor = */ [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t offs, size_t sz) {
                std::memset(static_cast<char *>(t->data) + offs, v, sz);
            },
            /* .set_tensor    = */ [](ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t offs, size_t sz) {
                std::memcpy(static_cast<char *>(t->data) + offs, d, sz);
            },
            /* .get_tensor    = */ [](ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t offs, size_t sz) {
                std::memcpy(d, static_cast<const char *>(t->data) + offs, sz);
            },
            /* .set_tensor_2d = */ nullptr,
            /* .get_tensor_2d = */ nullptr,
            /* .cpy_tensor    = */ [](ggml_backend_buffer_t, const ggml_tensor * s, ggml_tensor * d) {
                std::memcpy(d->data, s->data, ggml_nbytes(s));
                return true;
            },
            /* .clear         = */ [](ggml_backend_buffer_t b, uint8_t v) { std::memset(b->context, v, b->size); },
            /* .reset         = */ nullptr,
            /* .set_usage     = */ nullptr,
        };
        ggml_backend_buffer_t buf = ggml_backend_buffer_init(&self->buft, iface, ptr, size);
        if (!buf) { return nullptr; }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        const size_t charge = self->slot_map_charge_bytes > 0 ? self->slot_map_charge_bytes : size;
        self->adjust_free_locked(0, charge);
        self->host_ptr_charges[buf] = charge;
        ++self->slot_maps_created;
        return buf;
    }
    static void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        *props = {};
        props->name        = dev_name(dev);
        props->description = dev_desc(dev);
        props->type        = dev_type(dev);
        dev_memory(dev, &props->memory_free, &props->memory_total);
        auto * self = dev ? from_dev(dev) : nullptr;
        props->caps.buffer_from_host_ptr = self && self->enable_slot_mapping;
    }
    static bool fake_graph_reserve(ggml_backend_t backend, ggml_cgraph * const * graphs, int n_graphs) {
        auto * self = backend && backend->device ? from_dev(backend->device) : nullptr;
        if (!self) { return true; }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        self->has_last_scratch_fail = false;
        self->last_scratch_fail     = {};
        if (self->scratch_required_bytes == 0) {
            return true;
        }
        bool over_min = false;
        for (int g = 0; g < n_graphs && !over_min; ++g) {
            if (!graphs[g]) { continue; }
            const int n_nodes = ggml_graph_n_nodes(graphs[g]);
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(graphs[g], i);
                if (node && node->op == GGML_OP_RMS_NORM && node->ne[1] > self->scratch_min_tokens) {
                    over_min = true;
                    break;
                }
            }
        }
        if (!over_min) {
            return true;
        }
        ++self->scratch_reserve_calls;
        if (self->scratch_fail_non_memory) {
            self->has_last_scratch_fail = true;
            self->last_scratch_fail     = { false, false, false, 0 };
            return false;
        }
        const size_t target = self->scratch_required_bytes > SIZE_MAX - self->admission_reserve_bytes
            ? SIZE_MAX
            : self->scratch_required_bytes + self->admission_reserve_bytes;
        if (target > self->free_vram) {
            self->has_last_scratch_fail = true;
            if (self->scratch_fail_unknown_size) {
                self->last_scratch_fail = { true, false, false, 0 };
            } else {
                self->last_scratch_fail = { true, false, true, target - self->free_vram };
            }
            return false;
        }
        return true;
    }
    static bool fake_get_last_reserve_failure(
            ggml_backend_t backend,
            struct ggml_backend_alloc_failure_info * out) {
        auto * self = backend && backend->device ? from_dev(backend->device) : nullptr;
        if (!self || !out) { return false; }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        if (!self->has_last_scratch_fail) {
            return false;
        }
        *out = self->last_scratch_fail;
        return true;
    }
    static ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
        ggml_backend_t b = ggml_backend_cpu_init();
        if (b) {
            ggml_backend_cpu_set_n_threads(b, 1);
            b->device = dev;
            auto * self = from_dev(dev);
            if (self && self->enable_scratch_reserve) {
                b->iface.graph_reserve = fake_graph_reserve;
            }
        }
        return b;
    }
    static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t dev) { return &from_dev(dev)->buft; }
    static bool dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        auto * self = from_dev(dev);
        return b == &self->buft || b == &self->growable_buft;
    }
    static bool dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
        auto * self = from_dev(dev);
        if (self->max_mul_mat_tokens > 0 && op->op == GGML_OP_MUL_MAT &&
                op->src[1] && op->src[1]->ne[1] > self->max_mul_mat_tokens) {
            return false;
        }
        if (self->max_set_rows_tokens > 0 && op->op == GGML_OP_SET_ROWS &&
                op->src[1] && op->src[1]->ne[0] > self->max_set_rows_tokens) {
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
        auto * self = from_dev(dev);
        return self->enable_growable_buft ? &self->growable_buft : nullptr;
    }
    size_t cpu_get_committed_locked(ggml_backend_buffer_t buf) {
        if (!s_cpu_get_committed) {
            return 0;
        }
        auto it = orig_free_fn.find(buf);
        if (it != orig_free_fn.end() && buf->iface.free_buffer == growable_free_buffer) {
            buf->iface.free_buffer = it->second;
            const size_t res = s_cpu_get_committed(buf);
            buf->iface.free_buffer = growable_free_buffer;
            return res;
        }
        return s_cpu_get_committed(buf);
    }

    bool cpu_set_committed_locked(ggml_backend_buffer_t buf, size_t bytes) {
        if (!s_cpu_set_committed) {
            return false;
        }
        auto it = orig_free_fn.find(buf);
        if (it != orig_free_fn.end() && buf->iface.free_buffer == growable_free_buffer) {
            buf->iface.free_buffer = it->second;
            const bool res = s_cpu_set_committed(buf, bytes);
            buf->iface.free_buffer = growable_free_buffer;
            return res;
        }
        return s_cpu_set_committed(buf, bytes);
    }

    size_t cpu_get_commit_granularity_locked(ggml_backend_buffer_t buf) {
        if (!s_cpu_get_commit_granularity) {
            return 1;
        }
        auto it = orig_free_fn.find(buf);
        if (it != orig_free_fn.end() && buf->iface.free_buffer == growable_free_buffer) {
            buf->iface.free_buffer = it->second;
            const size_t res = s_cpu_get_commit_granularity(buf);
            buf->iface.free_buffer = growable_free_buffer;
            return res;
        }
        return s_cpu_get_commit_granularity(buf);
    }

    static bool set_committed(ggml_backend_buffer_t buf, size_t bytes) {
        if (!s_cpu_set_committed) {
            return false;
        }
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        if (self && (self->track_allocations || self->commit_granularity_bytes > 0)) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            const auto it = self->growable_committed.find(buf);
            const size_t prev = it != self->growable_committed.end()
                ? it->second
                : self->cpu_get_committed_locked(buf);
            const size_t next_rounded = self->commit_granularity_bytes > 0
                ? self->round_commit_locked(bytes)
                : 0;
            const size_t want_delta = self->commit_granularity_bytes > 0
                ? (next_rounded > prev ? next_rounded - prev : 0)
                : (bytes > prev ? bytes - prev : 0);
            if ((self->strict_heap_admission || self->strict_kv_admission) && want_delta > 0 &&
                    ssd::gpu::vk_heap_budget_deficit(
                        self->pass_vk_heap_budget, self->pass_vk_heap_usage, want_delta) > 0) {
                return false;
            }
            if (self->enforce_reserve_on_commit && want_delta > 0 &&
                    ssd::gpu::reserve_admission_deficit(
                        want_delta, self->free_vram, self->admission_reserve_bytes) > 0) {
                return false;
            }
            if (self->fail_alloc_over_free && want_delta > self->free_vram) {
                return false;
            }
            if (!self->cpu_set_committed_locked(buf, bytes)) {
                return false;
            }
            const size_t next = self->commit_granularity_bytes > 0
                ? next_rounded
                : self->cpu_get_committed_locked(buf);
            self->growable_committed[buf] = next;
            if (self->track_allocations) {
                if (next >= prev) {
                    self->adjust_free_locked(0, next - prev);
                } else {
                    self->adjust_free_locked(prev - next, 0);
                }
            }
            return true;
        }
        return s_cpu_set_committed(buf, bytes);
    }
    static size_t get_committed(ggml_backend_buffer_t buf) {
        if (!s_cpu_get_committed) {
            return 0;
        }
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        if (self && (self->track_allocations || self->commit_granularity_bytes > 0)) {
            std::lock_guard<std::mutex> lk(self->alloc_mtx);
            if (auto it = self->growable_committed.find(buf); it != self->growable_committed.end()) {
                return it->second;
            }
            return self->cpu_get_committed_locked(buf);
        }
        return s_cpu_get_committed(buf);
    }
    static size_t get_commit_granularity(ggml_backend_buffer_t buf) {
        auto * self = buf && buf->buft && buf->buft->device ? from_dev(buf->buft->device) : nullptr;
        if (!self) {
            return 1;
        }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        if (buf->buft == &self->growable_buft) {
            if (self->commit_granularity_bytes > 0) {
                return self->commit_granularity_bytes;
            }
            return self->cpu_get_commit_granularity_locked(buf);
        }
        return self->alloc_granularity_bytes > 0 ? self->alloc_granularity_bytes : size_t(1);
    }
    static size_t get_alloc_granularity(ggml_backend_buffer_type_t btype) {
        auto * self = btype && btype->device ? from_dev(btype->device) : nullptr;
        if (!self) {
            return 1;
        }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        if (btype == &self->growable_buft) {
            return self->commit_granularity_bytes > 0 ? self->commit_granularity_bytes : size_t(1);
        }
        return self->alloc_granularity_bytes > 0 ? self->alloc_granularity_bytes : size_t(1);
    }
    static bool get_admission_headroom(ggml_backend_dev_t dev, size_t * out_free, size_t * out_overage) {
        auto * self = dev ? from_dev(dev) : nullptr;
        if (!self || !out_free || !out_overage) {
            return false;
        }
        std::lock_guard<std::mutex> lk(self->alloc_mtx);
        if (!self->report_admission_headroom) {
            return false;
        }
        if (self->pass_vk_heap_mode || self->strict_heap_admission) {
            if (self->pass_vk_heap_usage <= self->pass_vk_heap_budget) {
                *out_free    = static_cast<size_t>(std::min<uint64_t>(
                    self->pass_vk_heap_budget - self->pass_vk_heap_usage, SIZE_MAX));
                *out_overage = 0;
            } else {
                *out_free    = 0;
                *out_overage = static_cast<size_t>(std::min<uint64_t>(
                    self->pass_vk_heap_usage - self->pass_vk_heap_budget, SIZE_MAX));
            }
            return true;
        }
        const bool is_unified = (self->type == GGML_BACKEND_DEVICE_TYPE_IGPU || self->shares_host_memory_override);
        ssd::gpu::reserve_budget dummy_budget;
        ssd::gpu::cuda_admission_headroom(
            is_unified, dummy_budget, self->free_vram, self->admission_reserve_bytes, 0, out_free, out_overage);
        return true;
    }
    static bool dev_admission_includes_host(ggml_backend_dev_t dev) {
        auto * self = dev ? from_dev(dev) : nullptr;
        return self && self->charge_shared_kv_staging;
    }
    static bool dev_shares_host_memory(ggml_backend_dev_t dev) {
        auto * self = dev ? from_dev(dev) : nullptr;
        return self && (self->type == GGML_BACKEND_DEVICE_TYPE_IGPU || self->shares_host_memory_override);
    }
    static void * reg_get_proc_address(ggml_backend_reg_t reg, const char * proc) {
        if (std::strcmp(proc, "ggml_backend_dev_buffer_type_growable") == 0) {
            return reinterpret_cast<void *>(&get_growable_buft);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_set_committed") == 0) {
            return reinterpret_cast<void *>(&set_committed);
        }
        if (std::strcmp(proc, "ggml_backend_buffer_get_committed") == 0) {
            return reinterpret_cast<void *>(&get_committed);
        }
        auto * self = reg ? from_reg(reg) : nullptr;
        if (self && self->shares_host_memory_override &&
                std::strcmp(proc, "ggml_backend_ssd_dev_shares_host_memory") == 0) {
            return reinterpret_cast<void *>(&dev_shares_host_memory);
        }
        if (self && self->report_commit_granularity &&
                std::strcmp(proc, GGML_BACKEND_BUFFER_GET_COMMIT_GRANULARITY_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_commit_granularity);
        }
        if (self && self->report_commit_granularity &&
                std::strcmp(proc, GGML_BACKEND_BUFT_GET_ALLOC_GRANULARITY_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_alloc_granularity);
        }
        if (self && std::strcmp(proc, GGML_BACKEND_DEV_GET_ADMISSION_HEADROOM_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_admission_headroom);
        }
        if (self && self->report_admission_includes_host &&
                std::strcmp(proc, GGML_BACKEND_DEV_ADMISSION_INCLUDES_HOST_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&dev_admission_includes_host);
        }
        if (self && self->enable_scratch_reserve && self->scratch_report_last_failure &&
                std::strcmp(proc, GGML_BACKEND_GET_LAST_RESERVE_FAILURE_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&fake_get_last_reserve_failure);
        }
        if (self && self->buft_report_last_failure &&
                std::strcmp(proc, GGML_BACKEND_BUFT_GET_LAST_ALLOC_FAILURE_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&fake_buft_get_last_alloc_failure);
        }
        if (self && self->cpu_reg && std::strcmp(proc, "ggml_backend_set_n_threads") == 0) {
            return ggml_backend_reg_get_proc_address(self->cpu_reg, proc);
        }
        if (self && self->enable_ssd_vram_provider) {
            if (std::strcmp(proc, "ggml_backend_ssd_dev_provider_v1") == 0) {
                return reinterpret_cast<void *>(&get_ssd_dev_provider_v1);
            }
            if (std::strcmp(proc, "ggml_backend_ssd_provider_v1") == 0) {
                return reinterpret_cast<void *>(&get_ssd_provider_v1);
            }
        }
        return nullptr;
    }

    void enable_ssd_provider(int ordinal) {
        enable_ssd_vram_provider = true;
        ssd_device_ordinal       = ordinal;
        if (ordinal >= 0 && ordinal < 4) {
            s_ssd_devices[ordinal] = this;
        }
    }

    ~fake_fit_gpu() {
        if (ssd_device_ordinal >= 0 && ssd_device_ordinal < 4 && s_ssd_devices[ssd_device_ordinal] == this) {
            s_ssd_devices[ssd_device_ordinal] = nullptr;
        }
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
            s_cpu_get_commit_granularity = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(
                ggml_backend_reg_get_proc_address(cpu_reg, GGML_BACKEND_BUFFER_GET_COMMIT_GRANULARITY_PROC_NAME));
        }

        buft = *ggml_backend_cpu_buffer_type();
        orig_buft_alloc           = buft.iface.alloc_buffer;
        buft.iface.get_name       = buft_name;
        buft.iface.alloc_buffer   = regular_alloc_buffer;
        buft.iface.get_alignment  = regular_buft_get_alignment;
        buft.iface.get_alloc_size = regular_buft_get_alloc_size;
        buft.iface.is_host        = is_host_false;
        buft.device               = &device;

        growable_buft = *cpu_growable;
        orig_growable_alloc              = growable_buft.iface.alloc_buffer;
        growable_buft.iface.get_name     = growable_buft_name;
        growable_buft.iface.alloc_buffer = growable_alloc_buffer;
        growable_buft.iface.is_host      = is_host_false;
        growable_buft.device             = &device;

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
        device.iface.buffer_from_host_ptr = dev_buffer_from_host_ptr;
    }
};

bool (*fake_fit_gpu::s_cpu_set_committed)(ggml_backend_buffer_t, size_t) = nullptr;
size_t (*fake_fit_gpu::s_cpu_get_committed)(ggml_backend_buffer_t) = nullptr;
size_t (*fake_fit_gpu::s_cpu_get_commit_granularity)(ggml_backend_buffer_t) = nullptr;
fake_fit_gpu * fake_fit_gpu::s_ssd_devices[4] = {};

void zero_init_tensor(ggml_tensor * t, void *) {
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> zeros(nbytes, 0);
    ggml_backend_tensor_set(t, zeros.data(), 0, nbytes);
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> make_real_tiny_llama(
        ggml_backend_dev_t dev, uint32_t layers_count, uint32_t n_ctx_train) {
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

// Commit tokens [p0, p0 + n_tokens) into a single stream via init_batch/apply.
bool apply_tokens(llama_memory_i & memory, const llama_vocab & vocab, uint32_t n_embd, llama_pos p0, int32_t n_tokens) {
    std::vector<float> embd(size_t(n_tokens) * n_embd, 0.0f);
    std::vector<llama_pos> pos(static_cast<size_t>(n_tokens));
    std::vector<int32_t> n_seq_id(size_t(n_tokens), 1);
    llama_seq_id seq0 = 0;
    std::vector<llama_seq_id *> seq_id(size_t(n_tokens) + 1, &seq0);
    seq_id[size_t(n_tokens)] = nullptr;
    std::vector<int8_t> output(size_t(n_tokens), 0);
    for (int32_t i = 0; i < n_tokens; ++i) {
        pos[size_t(i)] = p0 + i;
    }
    llama_batch batch = { n_tokens, nullptr, embd.data(), pos.data(), n_seq_id.data(), seq_id.data(), output.data() };
    llama_batch_allocr balloc(1);
    if (!balloc.init(batch, vocab, &memory, int32_t(n_embd), 1, false)) {
        return false;
    }
    auto mctx = memory.init_batch(balloc, uint32_t(n_tokens), false);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return false;
    }
    do {
        if (!mctx->apply()) {
            return false;
        }
    } while (mctx->next());
    return true;
}

// Test 1: Exact mathematical equivalence between dynamic F16 -> FWHT -> Q8_0 conversion and
// ggml_gen_hadamard + ggml_mul_mat + ggml_cpy(Q8_0) for head_dim = 64, 128, 256.
bool test_hadamard_conversion_equivalence(ggml_backend_t cpu) {
    bool ok = true;
    constexpr uint32_t n_layer = 2;
    constexpr uint32_t n_head  = 2;
    constexpr uint32_t grow    = 16;
    constexpr uint32_t kv_size = 32;

    for (uint32_t head_dim : { 64u, 128u, 256u }) {
        const int64_t row = int64_t(n_head) * int64_t(head_dim);
        const size_t f16_layer_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
        const size_t q8_layer_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);

        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->dynamic_q8 = true;
        // At n=32: 2 F16 layers exceed host_limit, while 1 F16 + 1 Q8_0 layer fits cleanly -> only layer 1 compresses.
        budget->host_limit = (f16_layer_row + q8_layer_row) * (2 * grow) + 256;
        budget->synchronize = [](int32_t) {};

        ok = require(kv.set_kv_spill(budget), "eq: budget accepted") && ok;
        ok = require(kv.get_can_dynamic_q8(), "eq: dynamic Q8 eligible") && ok;
        ok = require(kv.get_k_rot(0) == nullptr && kv.get_k_rot(1) == nullptr,
                     "eq: no rotation tensors before dynamic compression") && ok;

        std::vector<ggml_fp16_t> orig_k(size_t(row) * grow);
        std::vector<ggml_fp16_t> orig_v(size_t(row) * grow);
        for (size_t i = 0; i < orig_k.size(); ++i) {
            orig_k[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + int64_t(head_dim) * 101));
            orig_v[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + int64_t(head_dim) * 307 + 19));
        }
        write_f16_layer_rows(kv, 0, 0, 0, grow, row, orig_k);
        write_f16_layer_rows(kv, 1, 0, 0, grow, row, orig_v);
        write_f16_layer_rows(kv, 0, 1, 0, grow, row, orig_k);
        write_f16_layer_rows(kv, 1, 1, 0, grow, row, orig_v);

        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "eq: grew to 32") && ok;
        ok = require(!kv.is_layer_quantized(0) && kv.is_layer_quantized(1),
                     "eq: layer 0 stayed F16, layer 1 compressed to Q8_0") && ok;
        ok = require(kv.get_layer_type_k(0) == GGML_TYPE_F16 && kv.get_layer_type_v(0) == GGML_TYPE_F16,
                     "eq: layer 0 types remain F16") && ok;
        ok = require(kv.get_layer_type_k(1) == GGML_TYPE_Q8_0 && kv.get_layer_type_v(1) == GGML_TYPE_Q8_0,
                     "eq: layer 1 types transitioned to Q8_0") && ok;
        ok = require(kv.get_k_rot(0) == nullptr && kv.get_v_rot(0) == nullptr,
                     "eq: F16 layer 0 returns null rotation tensors") && ok;

        ggml_tensor * k_rot = kv.get_k_rot(1);
        ggml_tensor * v_rot = kv.get_v_rot(1);
        ok = require(k_rot != nullptr && k_rot->ne[0] == int64_t(head_dim),
                     "eq: Q8_0 layer 1 k_rot has expected block size") && ok;
        ok = require(v_rot != nullptr && v_rot->ne[0] == 64,
                     "eq: Q8_0 layer 1 v_rot has block size 64") && ok;

        if (!ok) {
            return false;
        }

        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, row);

        for (int kind = 0; kind < 2; ++kind) {
            const auto & orig_f16 = kind == 0 ? orig_k : orig_v;
            ggml_tensor * rot_src = kind == 0 ? k_rot : v_rot;
            const int64_t nrot    = rot_src->ne[0];

            // Reference graph: F16 -> cast(F32) -> mul_mat(ggml_gen_hadamard) -> cpy(Q8_0).
            ggml_context_ptr gctx(ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
            ggml_tensor * in_f16  = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F16, row, grow);
            ggml_tensor * rot_t   = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_F32, nrot, nrot);
            ggml_tensor * out_q8  = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_Q8_0, row, grow);
            ggml_tensor * in_f32  = ggml_cast(gctx.get(), in_f16, GGML_TYPE_F32);
            ggml_tensor * rot_f32 = mul_mat_aux(gctx.get(), in_f32, rot_t);
            ggml_tensor * cpy     = ggml_cpy(gctx.get(), rot_f32, out_q8);
            ggml_cgraph * gf      = ggml_new_graph(gctx.get());
            ggml_build_forward_expand(gf, cpy);

            ggml_backend_buffer_ptr gbuf(ggml_backend_alloc_ctx_tensors(gctx.get(), cpu));
            ok = require(gbuf != nullptr, "eq: reference graph buffer allocated") && ok;

            std::vector<float> rot_data(size_t(nrot) * size_t(nrot));
            ggml_backend_tensor_get(rot_src, rot_data.data(), 0, rot_data.size() * sizeof(float));
            ggml_backend_tensor_set(rot_t, rot_data.data(), 0, ggml_nbytes(rot_t));
            ggml_backend_tensor_set(in_f16, orig_f16.data(), 0, ggml_nbytes(in_f16));
            ok = require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS,
                         "eq: reference Hadamard+Q8_0 graph computed") && ok;

            // First verify pure FP32 FWHT equivalence vs ggml_mul_mat(ggml_gen_hadamard) (< 1e-5f).
            std::vector<float> ref_rot_f32(size_t(row) * grow);
            ggml_backend_tensor_get(rot_f32, ref_rot_f32.data(), 0, ggml_nbytes(rot_f32));
            std::vector<float> fwht_f32(size_t(row) * grow);
            ggml_fp16_to_fp32_row(orig_f16.data(), fwht_f32.data(), int64_t(orig_f16.size()));
            for (uint32_t c = 0; c < grow; ++c) {
                for (int64_t off = 0; off < row; off += nrot) {
                    fwht_orthonormal_ref(fwht_f32.data() + size_t(c) * size_t(row) + size_t(off), nrot);
                }
            }
            float max_fp32_diff = 0.0f;
            for (size_t i = 0; i < ref_rot_f32.size(); ++i) {
                max_fp32_diff = std::max(max_fp32_diff, std::fabs(ref_rot_f32[i] - fwht_f32[i]));
            }
            if (max_fp32_diff >= 1e-5f) {
                std::fprintf(stderr, "FAIL: eq head_dim=%u %s FP32 Hadamard max_diff=%g (>= 1e-5)\n",
                        head_dim, kind == 0 ? "K" : "V", max_fp32_diff);
                ok = false;
            }

            std::vector<uint8_t> ref_q8(q8_row_bytes * grow);
            ggml_backend_tensor_get(out_q8, ref_q8.data(), 0, ref_q8.size());

            // Read live dynamically compressed Q8_0 data from layer 1.
            ggml_context_ptr vctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
            const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
            ggml_tensor * live_t = kind == 0 ? kv.get_k(vctx.get(), 1, grow, sinfo)
                                             : kv.get_v(vctx.get(), 1, grow, sinfo);
            std::vector<uint8_t> live_q8(q8_row_bytes * grow);
            ggml_backend_tensor_get(live_t, live_q8.data(), 0, live_q8.size());

            std::vector<float> ref_f32(size_t(row) * grow);
            std::vector<float> live_f32(size_t(row) * grow);
            for (uint32_t c = 0; c < grow; ++c) {
                traits->to_float(ref_q8.data()  + size_t(c) * q8_row_bytes, ref_f32.data()  + size_t(c) * size_t(row), row);
                traits->to_float(live_q8.data() + size_t(c) * q8_row_bytes, live_f32.data() + size_t(c) * size_t(row), row);
            }

            // Two independent FMA/butterfly FP32 reductions before Q8_0 rounding agree bit-for-bit
            // everywhere except possible +/-1 int8 step on an exact half-integer tie.
            double sum_sq = 0.0;
            size_t n_exact = 0;
            float max_diff = 0.0f;
            for (size_t i = 0; i < ref_f32.size(); ++i) {
                const float d = std::fabs(ref_f32[i] - live_f32[i]);
                max_diff = std::max(max_diff, d);
                sum_sq += double(d) * double(d);
                if (d < 1e-4f) {
                    ++n_exact;
                }
            }
            const double rms_diff = std::sqrt(sum_sq / double(ref_f32.size()));
            const double exact_frac = double(n_exact) / double(ref_f32.size());
            if (exact_frac < 0.995 || rms_diff >= 2e-3 || max_diff >= 0.05f) {
                std::fprintf(stderr, "FAIL: eq head_dim=%u %s exact=%.4f rms=%g max_diff=%g\n",
                        head_dim, kind == 0 ? "K" : "V", exact_frac, rms_diff, max_diff);
                ok = false;
            }
        }
    }
    return ok;
}

// Test 2: Mixed-layer state (layer 0 = F16, layer 1 = Q8_0+Hadamard) and end-to-end
// ggml_flash_attn_ext accuracy vs pure F16 reference across both converted and newly appended tokens.
bool test_mixed_layer_attention_accuracy(ggml_backend_t cpu) {
    bool ok = true;
    constexpr uint32_t n_layer  = 2;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 128;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 32;
    constexpr uint32_t n_append = 8;
    constexpr uint32_t n_used   = grow + n_append;
    constexpr uint32_t n_q      = 4;

    const size_t f16_layer_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    const size_t q8_layer_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);

    auto model = make_model(n_layer, n_head, head_dim, head_dim);
    llama_kv_cache kv_ref(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);
    llama_kv_cache kv_mix(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->dynamic_q8 = true;
    budget->host_limit = (f16_layer_row + q8_layer_row) * kv_size + 256;
    budget->synchronize = [](int32_t) {};
    ok = require(kv_mix.set_kv_spill(budget), "mix: budget accepted") && ok;

    // Populate prefix [0..grow) identically in both caches.
    for (int32_t il = 0; il < int32_t(n_layer); ++il) {
        std::vector<ggml_fp16_t> k_data(size_t(row) * grow);
        std::vector<ggml_fp16_t> v_data(size_t(row) * grow);
        for (size_t i = 0; i < k_data.size(); ++i) {
            k_data[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 100003 + 11) * 0.4f);
            v_data[i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 200003 + 37) * 0.4f);
        }
        write_f16_layer_rows(kv_ref, 0, il, 0, grow, row, k_data);
        write_f16_layer_rows(kv_ref, 1, il, 0, grow, row, v_data);
        write_f16_layer_rows(kv_mix, 0, il, 0, grow, row, k_data);
        write_f16_layer_rows(kv_mix, 1, il, 0, grow, row, v_data);
    }

    // Grow both to 32: kv_ref stays F16/F16, kv_mix becomes layer 0 = F16, layer 1 = Q8_0+Hadamard.
    ok = require(kv_ref.grow_cells(kv_size) && kv_mix.grow_cells(kv_size), "mix: both caches grew to 32") && ok;
    ok = require(!kv_mix.is_layer_quantized(0) && kv_mix.is_layer_quantized(1),
                 "mix: layer 0 F16, layer 1 Q8_0") && ok;
    ok = require(kv_mix.get_k_rot(0) == nullptr && kv_mix.get_v_rot(0) == nullptr &&
                 kv_mix.get_k_rot(1) != nullptr && kv_mix.get_v_rot(1) != nullptr,
                 "mix: per-layer rotation pointers match layer quantization state") && ok;

    // Append new tokens [grow..n_used) via cpy_k/cpy_v (with per-layer Hadamard rotation in kv_mix),
    // mirroring llama-graph.cpp:build_attn for post-compression decoding.
    auto append_tokens = [&](const llama_kv_cache & kv, int32_t il,
                             const std::vector<float> & k_new, const std::vector<float> & v_new) {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 128, false, false);
        ggml_context_ptr ctx(ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));

        ggml_tensor * k_cur = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim, n_head, n_append);
        ggml_tensor * v_cur = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim, n_head, n_append);
        ggml_tensor * idxs  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, n_append);
        ggml_set_input(k_cur);
        ggml_set_input(v_cur);
        ggml_set_input(idxs);

        ggml_tensor * k_in = k_cur;
        ggml_tensor * v_in = v_cur;
        if (ggml_tensor * kr = kv.get_k_rot(il)) {
            k_in = mul_mat_aux(ctx.get(), k_in, kr);
        }
        if (ggml_tensor * vr = kv.get_v_rot(il)) {
            v_in = mul_mat_aux(ctx.get(), v_in, vr);
        }

        const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
        ggml_tensor * ck = kv.cpy_k(ctx.get(), k_in, idxs, il, sinfo);
        ggml_tensor * cv = kv.cpy_v(ctx.get(), v_in, idxs, il, sinfo);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, ck);
        ggml_build_forward_expand(gf, cv);

        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "mix: append graph allocated") && ok;
        std::vector<int64_t> idx_vals(n_append);
        for (uint32_t i = 0; i < n_append; ++i) {
            idx_vals[i] = int64_t(grow + i);
        }
        ggml_backend_tensor_set(k_cur, k_new.data(), 0, ggml_nbytes(k_cur));
        ggml_backend_tensor_set(v_cur, v_new.data(), 0, ggml_nbytes(v_cur));
        ggml_backend_tensor_set(idxs,  idx_vals.data(), 0, ggml_nbytes(idxs));
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                     "mix: append graph computed") && ok;
        ggml_backend_sched_free(sched);
    };

    for (int32_t il = 0; il < int32_t(n_layer); ++il) {
        std::vector<float> k_new(size_t(row) * n_append);
        std::vector<float> v_new(size_t(row) * n_append);
        for (size_t i = 0; i < k_new.size(); ++i) {
            k_new[i] = det_signal(int64_t(i) + il * 300007 + 71) * 0.4f;
            v_new[i] = det_signal(int64_t(i) + il * 400009 + 97) * 0.4f;
        }
        append_tokens(kv_ref, il, k_new, v_new);
        append_tokens(kv_mix, il, k_new, v_new);
    }

    // Run ggml_flash_attn_ext over [0..n_used) for each layer in both kv_ref and kv_mix.
    const float kq_scale = 1.0f / std::sqrt(float(head_dim));
    std::vector<ggml_fp16_t> mask_data(size_t(kv_size) * n_q, ggml_fp32_to_fp16(-INFINITY));
    for (uint32_t q_i = 0; q_i < n_q; ++q_i) {
        for (uint32_t c = 0; c < n_used; ++c) {
            mask_data[size_t(q_i) * kv_size + c] = ggml_fp32_to_fp16(0.0f);
        }
    }

    auto eval_layer_attn = [&](const llama_kv_cache & kv, int32_t il,
                               const std::vector<float> & q_data) -> std::vector<float> {
        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 128, false, false);
        ggml_context_ptr ctx(ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));

        ggml_tensor * q_in = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head_dim, n_head, n_q, 1);
        ggml_tensor * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, kv_size, n_q, 1, 1);
        ggml_set_input(q_in);
        ggml_set_input(mask);

        ggml_tensor * q = q_in;
        if (ggml_tensor * kr = kv.get_k_rot(il)) {
            q = mul_mat_aux(ctx.get(), q, kr);
        }
        const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
        ggml_tensor * k = kv.get_k(ctx.get(), il, kv_size, sinfo);
        ggml_tensor * v = kv.get_v(ctx.get(), il, kv_size, sinfo);

        q = ggml_permute(ctx.get(), q, 0, 2, 1, 3);
        k = ggml_permute(ctx.get(), k, 0, 2, 1, 3);
        v = ggml_permute(ctx.get(), v, 0, 2, 1, 3);

        ggml_tensor * cur = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx.get(), cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        if (ggml_tensor * vr = kv.get_v_rot(il)) {
            cur = mul_mat_aux(ctx.get(), cur, vr);
        }
        ggml_set_output(cur);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, cur);
        ok = require(ggml_backend_sched_alloc_graph(sched, gf), "mix: FA graph allocated") && ok;

        ggml_backend_tensor_set(q_in, q_data.data(), 0, ggml_nbytes(q_in));
        ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
                     "mix: FA graph computed") && ok;

        std::vector<float> out(size_t(row) * n_q);
        ggml_backend_tensor_get(cur, out.data(), 0, ggml_nbytes(cur));
        ggml_backend_sched_free(sched);
        return out;
    };

    for (int32_t il = 0; il < int32_t(n_layer); ++il) {
        std::vector<float> q_data(size_t(row) * n_q);
        for (size_t i = 0; i < q_data.size(); ++i) {
            q_data[i] = det_signal(int64_t(i) + il * 500009 + 131) * 0.5f;
        }
        const auto ref_out = eval_layer_attn(kv_ref, il, q_data);
        const auto mix_out = eval_layer_attn(kv_mix, il, q_data);

        float max_diff = 0.0f;
        double dot = 0.0, n_ref = 0.0, n_mix = 0.0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref_out[i] - mix_out[i]));
            dot   += double(ref_out[i]) * double(mix_out[i]);
            n_ref += double(ref_out[i]) * double(ref_out[i]);
            n_mix += double(mix_out[i]) * double(mix_out[i]);
        }
        const double cosine = dot / (std::sqrt(n_ref) * std::sqrt(n_mix));
        if (il == 0) {
            if (max_diff != 0.0f) {
                std::fprintf(stderr, "FAIL: mix layer 0 (F16) max_diff=%g (expected 0)\n", max_diff);
                ok = false;
            }
        } else {
            if (max_diff >= 1.5e-2f || cosine <= 0.999) {
                std::fprintf(stderr, "FAIL: mix layer 1 (Q8_0+Hadamard) max_diff=%g cosine=%.8f\n",
                        max_diff, cosine);
                ok = false;
            }
        }
    }
    return ok;
}

// Test 3: Full 4-tier progression (VRAM F16 -> VRAM Q8_0 -> Host RAM Q8_0 -> SSD Q8_0 -> VRAM Q8_0)
// plus reactive dynamic Q8_0 compression on commit() refusal and spill_one_device_layer().
bool test_four_tier_progression(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim); // 128
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);  // 512 B/cell/layer
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row); // 272 B/cell/layer (~53.1% of F16)

    using T = llama_kv_cache::kv_tier;

    // 3a. Budget-driven 4-tier progression.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->resident_cells  = grow;
        // VRAM limit = 40,960 B:
        //  - n=16: 4 F16 = 32,768 B <= 40,960 -> 4 RESIDENT F16 (0 Q8_0, 0 spilled)
        //  - n=32: 4 F16 = 65,536 B > 40,960, 4 Q8_0 = 34,816 B <= 40,960 -> 4 RESIDENT Q8_0 (0 spilled!)
        //  - n=64: stage_res = 33,024 -> cap = 7,936 < 17,408 -> all 4 Q8_0 layers spill off VRAM
        budget->device_limit[&gpu.device]  = 40960;
        budget->device_shared[&gpu.device] = false;
        // Host limit = 38,000 B:
        //  - n=64: mask = 256 -> cap = 37,744 -> 2 Q8_0 layers (34,816 B) fit in HOST, 2 Q8_0 layers in SSD!
        //    (F16 layers at 32,768 B each could only fit 1 in HOST.)
        budget->host_limit  = 38000;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "4tier: budget accepted") && ok;
        ok = require(budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                     "4tier: initial VRAM matches 4 F16 layers") && ok;

        std::vector<std::vector<ggml_fp16_t>> orig_k(n_layer, std::vector<ggml_fp16_t>(size_t(row) * grow));
        std::vector<std::vector<ggml_fp16_t>> orig_v(n_layer, std::vector<ggml_fp16_t>(size_t(row) * grow));
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (size_t i = 0; i < orig_k[il].size(); ++i) {
                orig_k[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 40009 + 3));
                orig_v[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 50021 + 7));
            }
            write_f16_layer_rows(kv, 0, int32_t(il), 0, grow, row, orig_k[il]);
            write_f16_layer_rows(kv, 1, int32_t(il), 0, grow, row, orig_v[il]);
        }

        // Tier 1 -> Tier 2: grow 16 -> 32 compresses VRAM F16 -> VRAM Q8_0 with ZERO Host/SSD spill.
        const uint32_t gen0 = kv.get_generation();
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "4tier: grew 16 -> 32") && ok;
        ok = require(kv.get_generation() > gen0, "4tier: generation bumped on F16 -> Q8_0") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing(),
                     "4tier: all 4 layers stayed RESIDENT on GPU in Q8_0 with zero Host/SSD spill") && ok;
        ok = require(budget->device_used[&gpu.device] == n_layer * (2 * grow) * q8_row,
                     "4tier: VRAM accounting dropped ~47% to exact Q8_0 bytes") && ok;

        auto verify_prefix_values = [&](const char * label) {
            for (uint32_t il = 0; il < n_layer; ++il) {
                const auto k_rec = dequant_layer_to_unrotated_f32(kv, 0, int32_t(il), grow, row);
                const auto v_rec = dequant_layer_to_unrotated_f32(kv, 1, int32_t(il), grow, row);
                float max_err = 0.0f;
                for (size_t i = 0; i < k_rec.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(k_rec[i] - ggml_fp16_to_fp32(orig_k[il][i])));
                    max_err = std::max(max_err, std::fabs(v_rec[i] - ggml_fp16_to_fp32(orig_v[il][i])));
                }
                if (max_err >= 0.05f) {
                    std::fprintf(stderr, "FAIL: 4tier %s layer %u max_err=%g\n", label, il, max_err);
                    ok = false;
                }
            }
        };
        verify_prefix_values("after VRAM F16->Q8_0");

        // Tier 2 -> Tier 3 & 4: grow 32 -> 64 spills Q8_0 layers to Host RAM (2 layers) and SSD (2 layers).
        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "4tier: grew 32 -> 64") && ok;
        ok = require(kv.get_layer_tier(0) == T::HOST && kv.get_layer_tier(1) == T::HOST &&
                     kv.get_layer_tier(2) == T::SSD  && kv.get_layer_tier(3) == T::SSD,
                     "4tier: monotonic HOST(0,1) + SSD(2,3) tier placement") && ok;
        ok = require(kv.get_n_layers_quantized() == n_layer &&
                     kv.get_layer_type_k(0) == GGML_TYPE_Q8_0 && kv.get_layer_type_k(3) == GGML_TYPE_Q8_0,
                     "4tier: HOST and SSD layers stay Q8_0") && ok;
        ok = require(budget->device_used[&gpu.device] == 0 &&
                     budget->host_used == 2 * (4 * grow) * q8_row &&
                     kv.has_ssd_backing() && spilled_count == int32_t(n_layer),
                     "4tier: HOST uses Q8_0 bytes and SSD backing active") && ok;
        verify_prefix_values("after Q8_0 -> HOST/SSD");

        // Trim 64 -> 32: all 4 Q8_0 layers promote back to RESIDENT on GPU, SSD backing released.
        kv.trim_cells(2 * grow);
        ok = require(kv.get_size() == 2 * grow &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing(),
                     "4tier: trim 64 -> 32 promoted all 4 Q8_0 layers back to VRAM and released SSD") && ok;
        ok = require(budget->device_used[&gpu.device] == n_layer * (2 * grow) * q8_row,
                     "4tier: VRAM accounting accurate after promotion") && ok;
        verify_prefix_values("after trim 64->32 promote");
    }

    // 3b. Reactive dynamic Q8_0 compression on commit() refusal and spill_one_device_layer()
    //     compresses RESIDENT F16 -> RESIDENT Q8_0 BEFORE spilling any layer to Host RAM.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        // Live commit cap allows 4 Q8_0 layers growing by 16 cells (4 * 16 * 272 = 17,408 B),
        // but refuses 4 F16 layers growing by 16 cells (4 * 16 * 512 = 32,768 B).
        const size_t live_delta_cap = n_layer * grow * q8_row + 512;
        int refusals = 0;
        kv.set_commit([&](size_t /*host_b*/, size_t dev_b, bool /*restoring*/, const std::function<bool()> & alloc) {
            if (dev_b > live_delta_cap) {
                ++refusals;
                return false;
            }
            return alloc();
        });

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill = true;
        budget->host_buft  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8 = true;
        budget->device_limit[&gpu.device]  = size_t(1) << 20;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit = size_t(1) << 20;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "reactive: budget accepted") && ok;
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow,
                     "reactive: growth rescued by dynamic Q8_0 compression") && ok;
        ok = require(refusals >= 1 && kv.get_n_layers_quantized() == n_layer &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer && spilled_count == 0,
                     "reactive: compressed all 4 layers to RESIDENT Q8_0 without spilling to Host") && ok;

        // Now all 4 layers are already Q8_0 -> spill_one_device_layer() spills layer 3 to HOST Q8_0.
        ok = require(kv.spill_one_device_layer(), "reactive: spill_one_device_layer succeeded") && ok;
        ok = require(kv.get_layer_tier(3) == T::HOST && kv.is_layer_quantized(3) && spilled_count == 1,
                     "reactive: spill_one_device_layer spilled Q8_0 layer 3 to HOST") && ok;
    }

    return ok;
}

// Test 4: clear() and seq_rm() + trim_cells() restore dynamically compressed layers cleanly to F16.
bool test_clear_and_seq_rm_restore(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    using T = llama_kv_cache::kv_tier;

    auto model = make_model(n_layer, n_head, head_dim, head_dim);
    llama_vocab vocab;
    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

    int32_t spilled_count = 0;
    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->spill_directory = directory.u8string();
    budget->host_spill      = true;
    budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
    budget->dynamic_q8      = true;
    budget->device_limit[&gpu.device]  = 40960;
    budget->device_shared[&gpu.device] = false;
    budget->host_limit  = 38000;
    budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

    ok = require(kv.set_kv_spill(budget), "restore: budget accepted") && ok;

    // Part A: grow to 64 (HOST+SSD Q8_0), call clear(true), then trim_cells(grow).
    ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "restore A: applied initial tokens") && ok;
    ok = require(kv.grow_cells(4 * grow), "restore A: grew to 64 (HOST+SSD Q8_0)") && ok;
    ok = require(kv.get_n_layers_quantized() == n_layer, "restore A: all 4 layers quantized") && ok;

    const uint32_t gen_before_clear = kv.get_generation();
    kv.clear(true);
    // clear() must never shrink get_size() (keeps trim_cells explicit for prefill/hybrid-idx sync).
    ok = require(kv.get_size() == 4 * grow, "restore A: clear() preserved cell capacity before trim_cells") && ok;
    kv.trim_cells(grow);
    ok = require(kv.get_size() == grow &&
                 kv.get_n_layers_quantized() == 0 &&
                 kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                 spilled_count == 0 && !kv.has_ssd_backing(),
                 "restore A: clear() + trim_cells() restored all 4 layers to RESIDENT F16") && ok;
    ok = require(kv.get_generation() > gen_before_clear, "restore A: generation bumped") && ok;
    ok = require(budget->device_used[&gpu.device] == n_layer * grow * f16_row && budget->host_used == 0,
                 "restore A: budget accounting matches 4 F16 layers at grow") && ok;
    for (uint32_t il = 0; il < n_layer; ++il) {
        ok = require(kv.get_layer_type_k(int32_t(il)) == GGML_TYPE_F16 &&
                     kv.get_layer_type_v(int32_t(il)) == GGML_TYPE_F16 &&
                     kv.get_k_rot(int32_t(il)) == nullptr && kv.get_v_rot(int32_t(il)) == nullptr,
                     "restore A: layer restored to F16 with null rotation tensors") && ok;
    }

    // Part B: direct clear(true) when cur_n fits F16 immediately (e.g., trim_cells first or generous room).
    ok = require(kv.grow_cells(2 * grow) && kv.get_n_layers_quantized() == n_layer,
                 "restore B: grew to 32 (RESIDENT Q8_0)") && ok;
    kv.trim_cells(grow); // still Q8_0 because cache was not cleared yet (cells_emptied == false)
    ok = require(kv.get_n_layers_quantized() == n_layer,
                 "restore B: trim_cells without clear keeps Q8_0 intact") && ok;
    const uint32_t gen_b = kv.get_generation();
    kv.clear(true);
    ok = require(kv.get_n_layers_quantized() == 0 && kv.get_generation() > gen_b &&
                 kv.get_k_rot(0) == nullptr && kv.get_v_rot(0) == nullptr &&
                 budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                 "restore B: clear(true) at grow immediately restored all layers to RESIDENT F16") && ok;

    // Part C: llama-server slot reuse flow (apply_tokens -> grow -> seq_rm(0, -1, -1) -> trim_cells).
    ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "restore C: applied tokens") && ok;
    ok = require(kv.grow_cells(2 * grow) && kv.get_n_layers_quantized() == n_layer,
                 "restore C: compressed to RESIDENT Q8_0 at 32") && ok;
    ok = require(kv.seq_rm(0, -1, -1), "restore C: seq_rm emptied sequence") && ok;
    kv.trim_cells(grow);
    ok = require(kv.get_size() == grow && kv.get_n_layers_quantized() == 0 &&
                 kv.get_k_rot(0) == nullptr && kv.get_v_rot(0) == nullptr &&
                 budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                 "restore C: seq_rm to empty + trim_cells restored all layers to RESIDENT F16") && ok;

    return ok;
}

// Test 5: state_write / state_check / state_read checkpoint round-trips across dynamic Q8_0 <-> F16.
bool test_state_checkpoint_roundtrip() {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 128;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 32;
    constexpr uint32_t n_tokens = 12;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);

    auto model = make_model(n_layer, n_head, head_dim, head_dim);
    llama_vocab vocab;
    llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
            LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);

    auto budget = std::make_shared<llama_kv_spill_budget>();
    budget->dynamic_q8 = true;
    // At n=32: 2 F16 + 2 Q8_0 layers fit -> layers 0,1 stay F16, layers 2,3 compress to Q8_0!
    budget->host_limit = (2 * f16_row + 2 * q8_row) * kv_size + 512;
    budget->synchronize = [](int32_t) {};
    ok = require(kv.set_kv_spill(budget), "state: budget accepted") && ok;

    ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(n_tokens)), "state: applied 12 tokens") && ok;

    std::vector<std::vector<ggml_fp16_t>> orig_k(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_tokens));
    std::vector<std::vector<ggml_fp16_t>> orig_v(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_tokens));
    for (uint32_t il = 0; il < n_layer; ++il) {
        for (size_t i = 0; i < orig_k[il].size(); ++i) {
            orig_k[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 70001 + 5));
            orig_v[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 80021 + 9));
        }
        write_f16_layer_rows(kv, 0, int32_t(il), 0, n_tokens, row, orig_k[il]);
        write_f16_layer_rows(kv, 1, int32_t(il), 0, n_tokens, row, orig_v[il]);
    }

    // Save pure-F16 checkpoint first.
    io_vector saved_f16;
    kv.state_write(saved_f16, 0, 0);

    // Grow to 32 -> layers 0,1 stay F16, layers 2,3 become Q8_0+Hadamard.
    ok = require(kv.grow_cells(kv_size), "state: grew to 32") && ok;
    ok = require(!kv.is_layer_quantized(0) && !kv.is_layer_quantized(1) &&
                 kv.is_layer_quantized(2)  && kv.is_layer_quantized(3),
                 "state: mixed 2 F16 + 2 Q8_0 layers") && ok;

    // Save mixed F16+Q8_0 checkpoint.
    io_vector saved_mixed;
    kv.state_write(saved_mixed, 0, 0);
    ok = require(saved_mixed.data.size() < saved_f16.data.size(),
                 "state: mixed Q8_0 checkpoint is smaller than pure F16 checkpoint") && ok;

    // Direction A: clear + trim back to pure F16, then state_check + state_read the mixed checkpoint!
    kv.clear(true);
    kv.trim_cells(grow);
    ok = require(kv.get_n_layers_quantized() == 0, "state A: cache restored to pure F16") && ok;

    {
        llama_state_rows rows;
        llama_state_format_reader checker(nullptr, saved_mixed.data.size(), saved_mixed.data.data(), &rows);
        kv.state_check(checker, 0);
        ok = require(checker.n_bytes() == saved_mixed.data.size() && rows[&kv] == n_tokens,
                     "state A: state_check accepted mixed checkpoint into pure F16 cache") && ok;
    }
    {
        io_reader reader(saved_mixed.data);
        kv.state_read(reader, 0, 0);
        ok = require(reader.n_bytes() == saved_mixed.data.size(), "state A: consumed entire mixed checkpoint") && ok;
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto k_rec = dequant_layer_to_unrotated_f32(kv, 0, int32_t(il), n_tokens, row);
        const auto v_rec = dequant_layer_to_unrotated_f32(kv, 1, int32_t(il), n_tokens, row);
        float max_err = 0.0f;
        for (size_t i = 0; i < k_rec.size(); ++i) {
            max_err = std::max(max_err, std::fabs(k_rec[i] - ggml_fp16_to_fp32(orig_k[il][i])));
            max_err = std::max(max_err, std::fabs(v_rec[i] - ggml_fp16_to_fp32(orig_v[il][i])));
        }
        if (il < 2) {
            ok = require(max_err == 0.0f, "state A: F16 layers round-tripped bitwise") && ok;
        } else if (max_err >= 0.05f) {
            std::fprintf(stderr, "FAIL: state A layer %u Q8_0->F16 max_err=%g\n", il, max_err);
            ok = false;
        }
    }

    // Direction B: grow to 32 (now mixed 2 F16 + 2 Q8_0), then state_check + state_read the pure F16 checkpoint!
    ok = require(kv.grow_cells(kv_size) && kv.get_n_layers_quantized() == 2,
                 "state B: cache in mixed 2 F16 + 2 Q8_0 state") && ok;
    {
        llama_state_rows rows;
        llama_state_format_reader checker(nullptr, saved_f16.data.size(), saved_f16.data.data(), &rows);
        kv.state_check(checker, 0);
        ok = require(checker.n_bytes() == saved_f16.data.size() && rows[&kv] == n_tokens,
                     "state B: state_check accepted pure F16 checkpoint into mixed cache") && ok;
    }
    {
        io_reader reader(saved_f16.data);
        kv.state_read(reader, 0, 0);
        ok = require(reader.n_bytes() == saved_f16.data.size(), "state B: consumed entire F16 checkpoint") && ok;
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto k_rec = dequant_layer_to_unrotated_f32(kv, 0, int32_t(il), n_tokens, row);
        const auto v_rec = dequant_layer_to_unrotated_f32(kv, 1, int32_t(il), n_tokens, row);
        float max_err = 0.0f;
        for (size_t i = 0; i < k_rec.size(); ++i) {
            max_err = std::max(max_err, std::fabs(k_rec[i] - ggml_fp16_to_fp32(orig_k[il][i])));
            max_err = std::max(max_err, std::fabs(v_rec[i] - ggml_fp16_to_fp32(orig_v[il][i])));
        }
        if (il < 2) {
            ok = require(max_err == 0.0f, "state B: F16 layers exact") && ok;
        } else if (max_err >= 0.05f) {
            std::fprintf(stderr, "FAIL: state B layer %u F16->Q8_0 max_err=%g\n", il, max_err);
            ok = false;
        }
    }

    return ok;
}

// Test 6: Conservative eligibility guards, opt-out knobs, memory_breakdown_dynamic_q8,
// and end-to-end llama_context::fit_context dynamic Q8_0 admission + numeric 4096 unaffected check.
// The fake GPUs set the admission boundaries. The host beside them is the fixture's machine (ledger_terms::machine_room)
// for every context made while this lives, matching the case's discrete or unified memory: what the real machine has
// free cannot shrink a context before the case sets its device pressure.
struct host_fixture {
    std::unique_ptr<llama_ssd_context> ctx;
    bool ok = false;
    host_fixture(const llama_ssd_options * opts, bool unified) {
        if (!opts) { return; }
        ctx = std::make_unique<llama_ssd_context>(*opts);
        ssd::host::client_config host_config;
        host_config.unified = unified;
        host_config.machine_room_bytes = 8ull << 30;
        ok = require(bool(ctx->host->configure(host_config)),
                     unified ? "configure the unified shared host fixture"
                             : "configure the discrete shared host fixture");
    }
};

bool test_ineligible_caches_and_fit_context() {
    bool ok = true;
    constexpr uint32_t grow    = 16;
    constexpr uint32_t kv_size = 32;

    auto make_budget = [](bool dyn_q8 = true) {
        auto b = std::make_shared<llama_kv_spill_budget>();
        b->dynamic_q8 = dyn_q8;
        b->host_limit = 1024;
        b->synchronize = [](int32_t) {};
        return b;
    };

    auto check_ineligible = [&](const char * label, uint32_t hdk, uint32_t hdv,
                                ggml_type tk, ggml_type tv, bool v_trans, bool is_mla,
                                bool budget_dyn_q8 = true) {
        auto model = make_model(2, 2, hdk, hdv);
        if (is_mla) {
            model->hparams.n_embd_head_k_mla_impl = hdk;
            model->hparams.n_embd_head_v_mla_impl = hdv;
        }
        llama_kv_cache kv(*model, tk, tv, v_trans, /*offload*/ false, /*unified*/ true,
                kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0, LLAMA_SWA_TYPE_NONE, {}, {}, "", grow);
        auto b = make_budget(budget_dyn_q8);
        (void) kv.set_kv_spill(b);
        if (kv.get_can_dynamic_q8()) {
            std::fprintf(stderr, "FAIL: ineligible case '%s' reported get_can_dynamic_q8() == true\n", label);
            ok = false;
        }
        if (budget_dyn_q8 && !kv.memory_breakdown_dynamic_q8().empty()) {
            std::fprintf(stderr, "FAIL: ineligible case '%s' returned non-empty memory_breakdown_dynamic_q8\n", label);
            ok = false;
        }
    };

    check_ineligible("head_dim=80 (not multiple of 64)",  80,  80, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false);
    check_ineligible("head_dim=192 (unsupported CUDA FA)", 192, 192, GGML_TYPE_F16, GGML_TYPE_F16, false, false);
    check_ineligible("head_dim=512 (> 256)",             512, 512, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false);
    check_ineligible("non-square head_dim (128 vs 64)",  128,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false);
    check_ineligible("v_trans=true (non-FA)",             64,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  true,  false);
    check_ineligible("already quantized Q8_0",            64,  64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false);
    check_ineligible("F32 KV cache",                      64,  64, GGML_TYPE_F32,  GGML_TYPE_F32,  false, false);
    check_ineligible("MLA (no V store)",                  64,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  false, true);
    check_ineligible("budget->dynamic_q8=false",          64,  64, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false, false);

    // Env opt-out: LLAMA_KV_DYNAMIC_Q8=0.
    {
        scoped_env env("LLAMA_KV_DYNAMIC_Q8", "0");
        check_ineligible("LLAMA_KV_DYNAMIC_Q8=0", 64, 64, GGML_TYPE_F16, GGML_TYPE_F16, false, false);
    }

    // Env opt-out: LLAMA_ATTN_ROT_DISABLE=1.
    {
        scoped_env env("LLAMA_ATTN_ROT_DISABLE", "1");
        check_ineligible("LLAMA_ATTN_ROT_DISABLE=1", 64, 64, GGML_TYPE_F16, GGML_TYPE_F16, false, false);
    }

    // Eligible cache returns ~53% size in memory_breakdown_dynamic_q8().
    // Use 256 cells (128 KiB F16 per store) so committed sizes match exact tensor sizes on 4/16/64 KiB OS pages.
    {
        auto model = make_model(2, 2, 128, 128);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, /*kv_size*/ 256, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", /*n_grow*/ 256);
        const auto mb_f16 = kv.memory_breakdown();
        const auto mb_q8  = kv.memory_breakdown_dynamic_q8();
        size_t sum_f16 = 0, sum_q8 = 0;
        for (const auto & [b, s] : mb_f16) { (void) b; sum_f16 += s; }
        for (const auto & [b, s] : mb_q8)  { (void) b; sum_q8  += s; }
        ok = require(sum_q8 > 0 && sum_q8 * 100 < sum_f16 * 56 && sum_q8 * 100 > sum_f16 * 50,
                     "elig: memory_breakdown_dynamic_q8 is ~53% of F16") && ok;
    }

    // End-to-end llama_context::fit_context with fake unified GPU (24 MiB free):
    //   - 4 layers, head_dim=64, n_head_kv=2, F16:
    //     8192 F16 = 16 MiB (fits), 16384 F16 = 32 MiB (does NOT fit),
    //     16384 Q8_0 = 17 MiB (fits!), 24576 Q8_0 = 25.5 MiB (does NOT fit).
    //   - With n_ctx=0 and NO spill_directory: fit_context must admit 16384 via dynamic Q8_0,
    //     start 100% lossless in F16 at 4096 cells, and compress to RESIDENT Q8_0 when grown to 16384.
    //   - With explicit n_ctx=4096 (numeric benchmark case): stays 100% lossless F16 with no spill budget.
    {
        constexpr uint32_t n_train = 32768;
        fake_fit_gpu igpu("FakeDynQ8UnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(24) << 20, size_t(256) << 20);
        auto model = make_real_tiny_llama(&igpu.device, 4, n_train);
        char err[256] = {};
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
            llama_ssd_options_create(nullptr, nullptr, 0, nullptr, err, sizeof(err)),
            llama_ssd_options_free);
        host_fixture fixture(opts.get(), /*unified=*/true);

        ok = require(model != nullptr && opts != nullptr, "fit: tiny llama and SSD options created") && ok;
        ok = fixture.ok && ok;
        if (model && fixture.ok) {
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
            ok = require(ctx != nullptr, "fit: context created for dynamic Q8_0 admission") && ok;
            if (ctx) {
                ok = require(llama_n_ctx(ctx.get()) == 16384,
                             "fit: admitted 16384 cells (2x F16 capacity) purely via dynamic Q8_0") && ok;
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx->get_memory());
                ok = require(kv != nullptr && kv->get_can_dynamic_q8() && kv->get_n_layers_quantized() == 0,
                             "fit: starts 100% lossless F16 before exceeding VRAM F16 capacity") && ok;
                if (kv) {
                    ok = require(kv->grow_cells(16384) && kv->get_size() == 16384,
                                 "fit: grew to 16384 cells") && ok;
                    ok = require(kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 4 &&
                                 kv->get_n_layers_quantized() > 0 && !kv->has_ssd_backing(),
                                 "fit: dynamically compressed layers in-place to RESIDENT Q8_0 with zero spill") && ok;
                }
            }

            // Short context (4096, numeric benchmark): completely unaffected, no spill budget armed.
            cp.n_ctx = 4096;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx_short(
                llama_init_from_model(model.get(), cp), llama_free);
            ok = require(ctx_short != nullptr, "fit: 4096 context created") && ok;
            if (ctx_short) {
                auto * kv = dynamic_cast<llama_kv_cache *>(ctx_short->get_memory());
                ok = require(kv != nullptr && !kv->get_can_dynamic_q8() && kv->get_n_layers_quantized() == 0,
                             "fit: 4096 context stays pure F16 with dynamic Q8_0 un-armed") && ok;
            }
        }
    }

    return ok;
}

// Test 7: KV <-> expert-cache VRAM/host quota coordination:
//   7a. llama_kv_soft_q8_limit formula invariants (dense, full-fit, partial-fit, tight held, monotonicity).
//   7b. Proactive device_q8_limit on discrete GPU compresses F16 -> Q8_0 in-place with zero premature spill.
//   7c. Proactive host_q8_limit on shared-memory / UMA GPU compresses F16 -> Q8_0 before cannibalizing RAM cache.
//   7d. compress_one_device_f16_layer() and defer_homes_evict protocol protect homed experts before eviction.
bool test_quota_coordination_and_proactive_q8(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;

    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);  // 512 B/cell/layer
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row); // 272 B/cell/layer
    using T = llama_kv_cache::kv_tier;

    // 7a. Formula invariants for llama_kv_soft_q8_limit and llama_shared_gpu_runtime_headroom.
    {
        constexpr size_t MiB = size_t(1) << 20;
        constexpr size_t GiB = size_t(1) << 30;
        ok = require(llama_shared_gpu_runtime_headroom(0) == 0 &&
                     llama_shared_gpu_runtime_headroom(256 * MiB) == 16 * MiB &&
                     llama_shared_gpu_runtime_headroom(18 * GiB) == 512 * MiB,
                     "7a: shared GPU runtime_headroom matches min(512 MiB, total / 16)") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 0, 0) == SIZE_MAX,
                     "7a: dense non-streaming (demand=0, held=0) returns SIZE_MAX") && ok;
        ok = require(llama_kv_soft_q8_limit(SIZE_MAX, 40 * GiB, 10 * GiB) == SIZE_MAX,
                     "7a: unlimited hard_limit returns SIZE_MAX") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 8 * GiB, 8 * GiB) == 8 * GiB,
                     "7a: full-fit surplus protects all 8 GiB held") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 40 * GiB, 0) == 4 * GiB,
                     "7a: partial-fit MoE protects 75% (12 GiB) for vram-tier/cache, leaving 4 GiB soft F16 cap") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 14 * GiB, 14 * GiB) == 2 * GiB,
                     "7a: tight full-fit held weights protect all 14 GiB held (> 75%)") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 20 * GiB, 18 * GiB) == 0,
                     "7a: held > hard clamps safely to 0 without underflow") && ok;

        // Prefill headroom invariants: deducts runtime_headroom + prefill compute first before splitting.
        const size_t rt_18g = size_t(llama_shared_gpu_runtime_headroom(18 * GiB)); // 512 MiB
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 9 * GiB, 9 * GiB, rt_18g + 768 * MiB) ==
                     16 * GiB - (rt_18g + 768 * MiB) - 9 * GiB,
                     "7a: full-fit homed experts preserve both held bytes and prefill headroom") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 40 * GiB, 0, 1 * GiB) ==
                     (15 * GiB) - ((15 * GiB) / 4) * 3,
                     "7a: partial-fit reserves prefill headroom before 75% elastic protection") && ok;
        ok = require(llama_kv_soft_q8_limit(16 * GiB, 0, 0, rt_18g) == 16 * GiB - rt_18g,
                     "7a: non-zero prefill headroom without elastic weights still caps F16 KV below hard") && ok;
        ok = require(llama_kv_soft_q8_limit(512 * MiB, 1 * GiB, 1 * GiB, 1 * GiB) == 0,
                     "7a: prefill headroom > hard clamps safely to 0 without underflow") && ok;

        // Monotonically non-increasing in demand (at fixed held=0), held (at fixed demand=10 GiB),
        // and prefill_headroom (at fixed demand=10 GiB, held=8 GiB).
        size_t prev = 16 * GiB;
        for (size_t d = 1; d <= 32; ++d) {
            const size_t cur = llama_kv_soft_q8_limit(16 * GiB, d * GiB, 0);
            ok = require(cur <= prev, "7a: soft limit monotonically non-increasing in demand") && ok;
            prev = cur;
        }
        prev = 16 * GiB;
        for (size_t h = 0; h <= 20; ++h) {
            const size_t cur = llama_kv_soft_q8_limit(16 * GiB, 10 * GiB, h * GiB);
            ok = require(cur <= prev, "7a: soft limit monotonically non-increasing in held") && ok;
            prev = cur;
        }
        prev = 16 * GiB;
        for (size_t p = 0; p <= 20; ++p) {
            const size_t cur = llama_kv_soft_q8_limit(16 * GiB, 10 * GiB, 8 * GiB, p * GiB);
            ok = require(cur <= prev, "7a: soft limit monotonically non-increasing in prefill_headroom") && ok;
            prev = cur;
        }
    }

    // 7b. Proactive device_q8_limit on discrete GPU:
    //     hard device_limit = 80,000 B; soft device_q8_limit = 40,000 B (protecting 40,000 B for hot experts).
    //     - n=16: 4 F16 = 32,768 <= 40,000 -> lossless F16.
    //     - n=32: 4 F16 = 65,536 > 40,000 (yet <= 80,000 hard) -> proactive VRAM F16 -> VRAM Q8_0 (34,816 B), 0 spill!
    //     - n=64: 4 Q8  = 69,632 > 40,000 (yet <= 80,000 hard) -> stays 100% RESIDENT Q8_0, 0 premature HOST/SSD spill!
    //     - clear() at n=64: 131,072 > 40,000 -> no thrash back to F16; trim_cells(16) -> restores lossless F16!
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->device_limit[&gpu.device]    = 80000;
        budget->device_q8_limit[&gpu.device] = 40000;
        budget->device_shared[&gpu.device]   = false;
        budget->host_limit                   = 200000;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "7b: discrete soft-quota budget accepted") && ok;
        ok = require(kv.get_n_layers_quantized() == 0, "7b: starts pure F16 at n=16 <= soft") && ok;

        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "7b: grew 16 -> 32") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing() &&
                     budget->device_used[&gpu.device] == n_layer * (2 * grow) * q8_row,
                     "7b: soft quota proactively compressed F16 -> Q8_0 in-place with zero spill") && ok;

        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "7b: grew 32 -> 64") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == n_layer &&
                     spilled_count == 0 && budget->host_used == 0 && !kv.has_ssd_backing(),
                     "7b: above soft but <= hard stays RESIDENT Q8_0 with zero premature Host/SSD spill") && ok;

        kv.clear(true);
        ok = require(kv.get_n_layers_quantized() == n_layer,
                     "7b: clear() at n=64 does not thrash back to F16 above soft limit") && ok;
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow && kv.get_n_layers_quantized() == 0 &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     budget->device_used[&gpu.device] == n_layer * grow * f16_row,
                     "7b: trim_cells(16) restored lossless RESIDENT F16 once below soft limit") && ok;
    }

    // 7c. Proactive host_q8_limit on shared-memory / UMA GPU (device_limit == SIZE_MAX).
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = false;
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = SIZE_MAX;
        budget->device_shared[&gpu.device] = true;
        budget->host_limit                 = 80000;
        budget->host_q8_limit              = 40000;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "7c: UMA soft-quota budget accepted") && ok;
        ok = require(kv.grow_cells(2 * grow) && kv.get_n_layers_quantized() == n_layer &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer && spilled_count == 0 && !kv.has_ssd_backing(),
                     "7c: UMA host_q8_limit compressed F16 -> Q8_0 in-place with zero SSD spill") && ok;
        ok = require(kv.grow_cells(4 * grow) && kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     spilled_count == 0 && !kv.has_ssd_backing(),
                     "7c: UMA above host_q8_limit but <= host_limit stays RESIDENT Q8_0") && ok;
        kv.clear(true);
        ok = require(kv.get_n_layers_quantized() == n_layer, "7c: UMA clear() at n=64 does not thrash F16") && ok;
        kv.trim_cells(grow);
        ok = require(kv.get_n_layers_quantized() == 0 && budget->host_used == n_layer * grow * f16_row,
                     "7c: UMA trim_cells(16) cleanly restored lossless F16") && ok;
    }

    // 7d. compress_one_device_f16_layer() order and defer_homes_evict protocol.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = size_t(1) << 20;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = size_t(1) << 20;
        budget->synchronize = [&](int32_t delta) { spilled_count += delta; };

        ok = require(kv.set_kv_spill(budget), "7d: budget accepted") && ok;
        ok = require(kv.has_compressible_device_f16_layers(), "7d: has compressible F16 layers") && ok;
        for (int32_t expected_il = int32_t(n_layer) - 1; expected_il >= 0; --expected_il) {
            ok = require(kv.compress_one_device_f16_layer(), "7d: compress_one_device_f16_layer succeeded") && ok;
            ok = require(kv.is_layer_quantized(expected_il) && kv.get_layer_tier(expected_il) == T::RESIDENT,
                         "7d: compressed highest-index F16 layer in-place") && ok;
        }
        ok = require(!kv.has_compressible_device_f16_layers() && !kv.compress_one_device_f16_layer() && spilled_count == 0,
                     "7d: stops cleanly when 0 F16 layers remain without spilling off GPU") && ok;
    }

    {
        // Simulate commit_cb with GPU-homed experts: grow 16->32 fails under F16 delta (32,768 B)
        // when live_cap = 20,000 B; commit_cb checks budget->defer_homes_evict and refuses WITHOUT
        // evicting homed experts -> grow_cells compresses to Q8_0 (17,408 B <= 20,000 B) with 0 evictions!
        // Then grow 32->64 (34,816 B > 20,000 B): defer_homes_evict is false (0 F16 left), so commit_cb
        // evicts one homed expert layer (raising live_cap by 20,000 B) and growth succeeds!
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->host_spill                 = true;
        budget->host_buft                  = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = size_t(1) << 20;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = size_t(1) << 20;

        size_t live_cap = 20000;
        int homed_experts = 2;
        int deferred_calls = 0;
        kv.set_commit([&](size_t /*h*/, size_t d, bool /*r*/, const std::function<bool()> & alloc) {
            if (d <= live_cap) {
                return alloc();
            }
            if (d > 0 && budget->defer_homes_evict) {
                ++deferred_calls;
                return false;
            }
            while (homed_experts > 0 && d > live_cap) {
                --homed_experts;
                live_cap += 20000;
            }
            return d <= live_cap ? alloc() : false;
        });

        ok = require(kv.set_kv_spill(budget), "7d-defer: budget accepted") && ok;
        ok = require(kv.grow_cells(2 * grow) && kv.get_size() == 2 * grow, "7d-defer: grew 16 -> 32") && ok;
        ok = require(deferred_calls >= 1 && homed_experts == 2 && !budget->defer_homes_evict &&
                     kv.get_n_layers_quantized() == n_layer && kv.get_n_layers_in_tier(T::RESIDENT) == n_layer,
                     "7d-defer: compressed KV to Q8_0 with ZERO homed expert evictions") && ok;

        ok = require(kv.grow_cells(4 * grow) && kv.get_size() == 4 * grow, "7d-defer: grew 32 -> 64") && ok;
        ok = require(homed_experts == 1 && !budget->defer_homes_evict &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer,
                     "7d-defer: once 0 F16 layers remain, evicted 1 homed expert to keep Q8_0 KV resident") && ok;
    }

    return ok;
}

// Test 8: Back-to-back SSD Q8_0 retention across empty-cache reset, in-place spilled F16 -> Q8_0
// compression during growth and recovery, and spill_one_device_layer() stopping at RESIDENT == 0.
bool test_ssd_q8_retention_and_recovery(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    constexpr uint32_t n_layer  = 4;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;
    using T = llama_kv_cache::kv_tier;

    // 8a + 8d: seq_rm + fit_cells(same size) and clear(true) at large cur_n keep SSD layers Q8_0,
    // and spill_one_device_layer() does not churn HOST -> SSD once RESIDENT == 0.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        budget->device_limit[&gpu.device]  = 40960;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 38000;
        ok = require(kv.set_kv_spill(budget), "8a: budget accepted") && ok;

        ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "8a: applied tokens") && ok;
        ok = require(kv.grow_cells(4 * grow), "8a: grew to 64 (HOST+SSD Q8_0)") && ok;
        ok = require(kv.get_n_layers_in_tier(T::RESIDENT) == 0 &&
                     kv.get_n_layers_in_tier(T::HOST) == 2 &&
                     kv.get_n_layers_in_tier(T::SSD) == 2 &&
                     kv.get_n_layers_quantized() == n_layer,
                     "8a: expected 0/2/2 Q8_0 tiers at 64") && ok;

        // 8d: spill_one_device_layer() must return false when RESIDENT == 0 instead of evicting HOST -> SSD.
        ok = require(!kv.spill_one_device_layer(), "8d: spill_one_device_layer returns false at RESIDENT==0") && ok;
        ok = require(kv.get_n_layers_in_tier(T::HOST) == 2 && kv.get_n_layers_in_tier(T::SSD) == 2,
                     "8d: HOST layers untouched when RESIDENT==0") && ok;

        // Back-to-back large prompt (cache_prompt=false): seq_rm [0, end) + fit_cells(64).
        ok = require(kv.seq_rm(0, -1, -1), "8a: seq_rm emptied") && ok;
        ok = require(kv.fit_cells(4 * grow), "8a: fit_cells(64) succeeded") && ok;
        ok = require(kv.get_n_layers_in_tier(T::SSD) == 2 && kv.get_n_layers_quantized() == n_layer,
                     "8a: SSD and HOST layers remained Q8_0 on same-size fit_cells (no F16 staging inflation)") && ok;

        // clear(true) at 64 also must not decompress SSD layers back to F16.
        kv.clear(true);
        ok = require(kv.get_n_layers_in_tier(T::SSD) == 2 && kv.get_n_layers_quantized() == n_layer,
                     "8a: clear(true) at 64 kept SSD layers Q8_0") && ok;

        // Shrinking to 16 promotes all layers (including SSD Q8_0) cleanly back to RESIDENT F16.
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow &&
                     kv.get_n_layers_in_tier(T::RESIDENT) == n_layer &&
                     kv.get_n_layers_quantized() == 0 &&
                     !kv.has_ssd_backing(),
                     "8a: trim_cells(16) promoted SSD Q8_0 directly to RESIDENT F16") && ok;
    }

    // 8b: Partial trim_cells where lower layers restore to RESIDENT F16 and remaining SSD layers stay Q8_0.
    {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        const size_t f16_layer_16 = grow * 2 * ggml_row_size(GGML_TYPE_F16, row); // 8192 B
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = true;
        // At n=16: room for 2 RESIDENT F16 (16384 B); 2 remaining layers must stay SSD Q8_0.
        budget->device_limit[&gpu.device]  = 2 * f16_layer_16;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        ok = require(kv.set_kv_spill(budget), "8b: budget accepted") && ok;

        ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(grow)), "8b: applied tokens") && ok;
        ok = require(kv.grow_cells(4 * grow), "8b: grew to 64") && ok;
        ok = require(kv.get_n_layers_quantized() == n_layer, "8b: all Q8_0 at 64") && ok;

        ok = require(kv.seq_rm(0, -1, -1), "8b: seq_rm emptied") && ok;
        kv.trim_cells(grow);
        ok = require(kv.get_size() == grow && kv.get_n_layers_in_tier(T::SSD) > 0, "8b: partial SSD remains at 16") && ok;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (kv.get_layer_tier(int32_t(il)) == T::SSD) {
                ok = require(kv.is_layer_quantized(int32_t(il)),
                             "8b: unpromoted SSD layer remained Q8_0 after partial trim") && ok;
            }
        }
        // Re-grow to 64 (r3_933 -> r4_27k_after_933 sequence): zero F16 stragglers.
        ok = require(kv.grow_cells(4 * grow), "8b: re-grew to 64") && ok;
        ok = require(kv.get_n_layers_quantized() == n_layer,
                     "8b: all layers Q8_0 after partial trim + re-grow") && ok;
    }

    // 8c: Pre-existing SSD F16 and HOST F16 layers compress in place with live data preserved via both
    // plan_and_apply_spills() and compress_one_device_f16_layer().
    for (int mode = 0; mode < 2; ++mode) {
        auto model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device);

        const size_t f16_layer_32 = (2 * grow) * 2 * ggml_row_size(GGML_TYPE_F16, row); // 16384 B
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = true;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = false; // seed F16 spilled layers first
        budget->device_limit[&gpu.device]  = 2 * f16_layer_32; // at n=32: 1 RESIDENT + 1 stage -> spills 3
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = f16_layer_32 + 1024; // 1 HOST F16 + 2 SSD F16
        ok = require(kv.set_kv_spill(budget), "8c: budget accepted") && ok;

        constexpr uint32_t n_live = 12;
        std::vector<std::vector<ggml_fp16_t>> ref_k(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_live));
        std::vector<std::vector<ggml_fp16_t>> ref_v(n_layer, std::vector<ggml_fp16_t>(size_t(row) * n_live));
        ok = require(apply_tokens(kv, vocab, uint32_t(row), 0, int32_t(n_live)), "8c: applied live tokens") && ok;
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (size_t i = 0; i < ref_k[il].size(); ++i) {
                ref_k[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 13001 + mode * 97 + 3));
                ref_v[il][i] = ggml_fp32_to_fp16(det_signal(int64_t(i) + il * 29009 + mode * 53 + 7));
            }
            write_f16_layer_rows(kv, 0, int32_t(il), 0, n_live, row, ref_k[il]);
            write_f16_layer_rows(kv, 1, int32_t(il), 0, n_live, row, ref_v[il]);
        }

        ok = require(kv.grow_cells(2 * grow), "8c: grew to 32 with F16 spills") && ok;
        ok = require(kv.get_n_layers_in_tier(T::SSD) >= 1 &&
                     kv.get_n_layers_in_tier(T::HOST) >= 1 &&
                     kv.get_n_layers_quantized() == 0,
                     "8c: seeded uncompressed HOST+SSD F16 layers") && ok;

        budget->dynamic_q8 = true;
        if (mode == 0) {
            ok = require(kv.grow_cells(4 * grow), "8c-grow: grew to 64 with dynamic_q8") && ok;
            ok = require(kv.get_n_layers_quantized() == n_layer,
                         "8c-grow: plan_and_apply_spills compressed pre-existing HOST/SSD F16 layers to Q8_0") && ok;
        } else {
            uint32_t compressed = 0;
            while (kv.compress_one_device_f16_layer()) {
                ++compressed;
                if (compressed > n_layer) {
                    break;
                }
            }
            ok = require(compressed == n_layer && kv.get_n_layers_quantized() == n_layer,
                         "8c-recover: compress_one_device_f16_layer compressed RESIDENT, SSD, and HOST F16 layers") && ok;
        }

        for (uint32_t il = 0; il < n_layer && ok; ++il) {
            for (int kind = 0; kind < 2 && ok; ++kind) {
                const auto got = dequant_layer_to_unrotated_f32(kv, kind, int32_t(il), n_live, row);
                const auto & ref = (kind == 0) ? ref_k[il] : ref_v[il];
                float max_err = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(got[i] - ggml_fp16_to_fp32(ref[i])));
                }
                if (max_err > 0.15f) {
                    std::fprintf(stderr, "FAIL: 8c[mode=%d] layer=%u kind=%d max_err=%g\n",
                                 mode, il, kind, max_err);
                    ok = false;
                }
            }
        }
    }

    // 8c-sparse (F2a/F2b): Live multi-chunk SSD-to-SSD F16 -> Q8_0 conversion on a unified
    // multi-sequence sparse cache (32,768 cells x 128 elems => 4,456,448 B Q8_0/store = 2 chunks
    // per store = 4 direct writes total). Verify BOTH:
    //   - fail_write == 2 (chunk 2 of K, after chunk 1 overwrote ~4 MiB of K in place)
    //   - fail_write == 4 (chunk 2 of V, after K finished and chunk 1 overwrote ~4 MiB of V in place)
    // restore BOTH K and V bit-for-bit as F16 with clean refusal and unchanged accounting.
    for (int fail_write : { 2, 4 }) {
        constexpr uint32_t mc_layers  = 1;
        constexpr uint32_t mc_heads   = 2;
        constexpr uint32_t mc_hdim    = 64;  // row = 128 elems -> 256 B F16, 136 B Q8_0
        constexpr int64_t  mc_row     = mc_heads * mc_hdim;
        constexpr uint32_t mc_cells   = 32768; // 32768 * 136 B = 4,456,448 B > 4 MiB chunk => 2 chunks/store
        constexpr uint32_t mc_grow    = 16384;
        constexpr uint32_t mc_max     = 65536;

        auto model = make_model(mc_layers, mc_heads, mc_hdim, mc_hdim);
        llama_kv_cache kv(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
                /*unified*/ true, mc_max, /*n_seq_max*/ 2, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", mc_grow, &gpu.device);

        int32_t spilled_count = 0;
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory = directory.u8string();
        budget->host_spill      = false;
        budget->host_buft       = llama_kv_growable_buft(ggml_backend_get_device(cpu));
        budget->dynamic_q8      = false; // seed F16 sparse SSD layer first
        budget->device_limit[&gpu.device]  = 0;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = 0;
        budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };
        ok = require(kv.set_kv_spill(budget), "8c-sparse: budget accepted") && ok;

        // Grow to 32,768 cells so the single layer spills to sparse SSD as F16, then mark live cells
        // and write deterministic non-zero F16 rows across BOTH chunk 1 and chunk 2!
        ok = require(kv.grow_cells(mc_cells), "8c-sparse: grew to 32,768 cells on sparse SSD") && ok;
        ok = require(kv.ssd_backing_is_sparse() && kv.get_n_layers_in_tier(T::SSD) == mc_layers &&
                     kv.get_n_layers_quantized() == 0 && spilled_count == 1,
                     "8c-sparse: seeded uncompressed sparse SSD F16 layer") && ok;

        // Mark cell mc_cells - 1 as used via a small synthetic batch? Even cleaner: write all mc_cells
        // rows (checking chunk 1 prefix AND chunk 2 tail!) and call compress_one_device_f16_layer()
        // which copies copy_cells = get_size() = 32,768!
        std::vector<ggml_fp16_t> ref_k(size_t(mc_row) * mc_cells);
        std::vector<ggml_fp16_t> ref_v(size_t(mc_row) * mc_cells);
        for (size_t i = 0; i < ref_k.size(); ++i) {
            ref_k[i] = ggml_fp32_to_fp16(float(1 + int((i * 7 + fail_write) % 19)) * 0.25f);
            ref_v[i] = ggml_fp32_to_fp16(float(1 + int((i * 11 + fail_write * 3) % 23)) * 0.25f);
        }
        write_f16_layer_rows(kv, 0, 0, 0, mc_cells, mc_row, ref_k);
        write_f16_layer_rows(kv, 1, 0, 0, mc_cells, mc_row, ref_v);

        // Also seed 1 used cell so max_stream_used() > 0 (disabling the empty-layer zero_ssd_range shortcut!).
        llama_vocab vocab;
        ok = require(apply_tokens(kv, vocab, uint32_t(mc_row), 0, 1), "8c-sparse: marked cache non-empty") && ok;
        // Re-write cell 0 with exact ref_k / ref_v sentinel so the full 32,768-row compare is exact.
        write_f16_layer_rows(kv, 0, 0, 0, 1, mc_row, std::vector<ggml_fp16_t>(ref_k.begin(), ref_k.begin() + mc_row));
        write_f16_layer_rows(kv, 1, 0, 0, 1, mc_row, std::vector<ggml_fp16_t>(ref_v.begin(), ref_v.begin() + mc_row));

        int write_calls = 0;
        kv.set_ssd_write_fail_hook_for_test([&](size_t /*off*/, size_t /*bytes*/) -> bool {
            ++write_calls;
            return write_calls == fail_write;
        });

        budget->dynamic_q8 = true;
        const bool compressed = kv.compress_one_device_f16_layer();
        kv.set_ssd_write_fail_hook_for_test({});

        ok = require(write_calls >= fail_write,
                     fail_write == 2 ? "8c-sparse[K-chunk2]: reached 2nd K write before failure"
                                     : "8c-sparse[V-chunk2]: reached 2nd V write after K + V chunk 1") && ok;
        ok = require(!compressed,
                     fail_write == 2 ? "8c-sparse[K-chunk2]: refused cleanly on K chunk 2 failure"
                                     : "8c-sparse[V-chunk2]: refused cleanly on V chunk 2 failure") && ok;
        ok = require(kv.get_n_layers_in_tier(T::SSD) == mc_layers &&
                     kv.get_n_layers_quantized() == 0 && spilled_count == 1,
                     "8c-sparse: layer remained uncompressed F16 on SSD with unchanged accounting") && ok;

        ggml_context * vctx = ggml_init({ ggml_tensor_overhead() * 32, nullptr, true });
        const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
        ggml_tensor * tk = kv.get_k(vctx, 0, mc_cells, sinfo);
        ggml_tensor * tv = kv.get_v(vctx, 0, mc_cells, sinfo);
        ok = require(tk != nullptr && tk->type == GGML_TYPE_F16 &&
                     tv != nullptr && tv->type == GGML_TYPE_F16,
                     "8c-sparse: K and V views remained F16 after partial chunk rollback") && ok;
        if (tk && tv) {
            std::vector<ggml_fp16_t> got_k(size_t(mc_row) * mc_cells);
            std::vector<ggml_fp16_t> got_v(size_t(mc_row) * mc_cells);
            ggml_backend_tensor_get(tk, got_k.data(), 0, got_k.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_get(tv, got_v.data(), 0, got_v.size() * sizeof(ggml_fp16_t));
            ok = require(got_k == ref_k && got_v == ref_v,
                         fail_write == 2 ? "8c-sparse[K-chunk2]: all 32,768 K and V rows bit-exact F16 after K chunk-2 rollback"
                                         : "8c-sparse[V-chunk2]: all 32,768 K and V rows bit-exact F16 after V chunk-2 rollback") && ok;
        }
        ggml_free(vctx);
    }
    return ok;
}

// A routed prompt should be admitted a physical pass at a time. Use the same generated
// GGUF on the CPU so admission observes real growable KV without reserving a device.
bool test_prefill_pass_kv(const std::filesystem::path & model_path, const llama_ssd_options * opts) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t devs[] = { nullptr };
    mp.devices = devs;
    llama_model_ptr model(llama_model_load_from_file(model_path.string().c_str(), mp));
    if (!require(bool(model), "load CPU model for prompt admission")) { return false; }

    const uint32_t prompt = 16384;
    bool ok = true;
    for (uint32_t pass : {512u, prompt}) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 32768;
        cp.n_batch = prompt;
        cp.n_ubatch = pass;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.ssd_options = opts;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!require(bool(ctx), "create growable CPU context for prompt admission")) { return false; }
        auto * memory = ctx->get_memory();
        if (!require(memory && memory->cells_short(prompt), "fixture must start below 16384 committed cells")) {
            return false;
        }
        const uint32_t admitted = llama_ssd_prefill_begin_batch(ctx.get(), prompt, prompt, prompt);
        ok = require(admitted == pass, "admit the configured pass, including one larger than the KV increment") && ok;
        ok = require(!memory->cells_short(pass), "commit the KV for the admitted pass") && ok;
        ok = require(memory->cells_short(prompt) == (pass < prompt),
                "a short physical pass must leave the rest of the logical prompt uncommitted") && ok;
        if (pass == 512) {
            // Leave sixteen free rows after prefix reuse, then refuse the next KV commitment.
            // A fitting append must reuse those rows, a larger append must refit to them.
            constexpr uint32_t prefix = 8192 - 16;
            if (!require(llama_ssd_prefill_phase(ctx.get(), false, 0, 0) &&
                        apply_tokens(*memory, model->vocab, model->hparams.n_embd, 0, prefix),
                        "prepare a cached prefix for pass admission")) { return false; }
            unsigned refused = 0;
            memory->set_commit([&](size_t, size_t, bool, const std::function<bool()> &) {
                ++refused;
                return false;
            });
            ok = require(llama_ssd_prefill_begin_batch(ctx.get(), prefix + 16, 16, 16) == 16 && !refused,
                    "a cached prefix must not be charged again when the append already fits") && ok;
            ok = require(llama_ssd_prefill_phase(ctx.get(), false, 0, 0), "end the fitting append") && ok;
            const uint32_t smaller = llama_ssd_prefill_begin_batch(ctx.get(), prefix + 32, 32, 32);
            memory->set_commit({});
            ok = require(refused > 0 && smaller > 0 && smaller <= 16 && !memory->cells_short(smaller),
                    "a refused KV growth must retry a physical pass that fits") && ok;
            ok = require(memory->seq_pos_max(0) == prefix - 1, "refit must preserve the cached prefix") && ok;
        }
    }
    return ok;
}

bool test_cpu_fallback_guard_survives_kv_q8(const std::filesystem::path & moe_path, const llama_ssd_options * opts);
bool test_prefill_q8_before_ubatch_refit(const std::filesystem::path & moe_path, const llama_ssd_options * opts);
bool test_partial_residency_short_prompt_shortfall(const std::filesystem::path & directory);
bool test_workspace_and_scratch_shortfall_gating(const std::filesystem::path & moe_path, const std::filesystem::path & directory, const llama_ssd_options * opts);
bool test_vulkan_admission_and_vmm_rounding(
        const std::filesystem::path & moe_path,
        const std::filesystem::path & directory,
        const llama_ssd_options * opts);
bool test_soft_q8_limit_preserves_prefill_headroom(const std::filesystem::path & moe_path, const llama_ssd_options * opts);
bool test_mapped_slots_release_rebuilds_decode_graph(const std::filesystem::path & moe_path, const llama_ssd_options * opts);
bool test_retained_sched_survives_cpu_scratch_reclaim(const std::filesystem::path & directory);
bool test_retained_sched_survives_layer_inp_host_reclaim(const std::filesystem::path & directory);

bool write_tiny_moe_gguf(const std::filesystem::path & path, uint32_t n_expert, uint32_t n_layer = 4, bool shexp_q4k = false) {
    constexpr uint32_t n_embd   = 256;
    constexpr uint32_t n_ff     = 256;
    constexpr uint32_t n_head   = 4;
    constexpr uint32_t n_kv     = 2;
    constexpr uint32_t head_dim = n_embd / n_head; // 64 (multiple of 64 for dynamic Q8_0)
    constexpr uint32_t n_used   = 1;
    constexpr uint32_t n_vocab  = 64;
    constexpr uint32_t n_train  = 32768;
    const int32_t rope_sections[4] = { 11, 11, 10, 0 };

    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", "qwen35moe");
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "no_vocab");
    gguf_set_val_u32(gguf.get(), "qwen35moe.vocab_size", n_vocab);
    gguf_set_val_u32(gguf.get(), "qwen35moe.context_length", n_train);
    gguf_set_val_u32(gguf.get(), "qwen35moe.embedding_length", n_embd);
    gguf_set_val_u32(gguf.get(), "qwen35moe.block_count", n_layer);
    gguf_set_val_u32(gguf.get(), "qwen35moe.feed_forward_length", n_ff);
    gguf_set_val_u32(gguf.get(), "qwen35moe.expert_feed_forward_length", n_ff);
    gguf_set_val_u32(gguf.get(), "qwen35moe.expert_shared_feed_forward_length", n_ff);
    gguf_set_val_u32(gguf.get(), "qwen35moe.attention.head_count", n_head);
    gguf_set_val_u32(gguf.get(), "qwen35moe.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gguf.get(), "qwen35moe.attention.key_length", head_dim);
    gguf_set_val_u32(gguf.get(), "qwen35moe.attention.value_length", head_dim);
    gguf_set_val_f32(gguf.get(), "qwen35moe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "qwen35moe.rope.dimension_count", head_dim);
    gguf_set_arr_data(gguf.get(), "qwen35moe.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(gguf.get(), "qwen35moe.expert_count", n_expert);
    gguf_set_val_u32(gguf.get(), "qwen35moe.expert_used_count", n_used);
    gguf_set_val_u32(gguf.get(), "qwen35moe.full_attention_interval", 2);
    gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.conv_kernel", 4);
    gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.inner_size", n_embd);
    gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.state_size", head_dim);
    gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.time_step_rank", n_head);
    gguf_set_val_u32(gguf.get(), "qwen35moe.ssm.group_count", n_kv);

    const size_t ctx_bytes = (size_t(32) << 20) + size_t(n_expert) * (size_t(1) << 20);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> w(ggml_init({ ctx_bytes, nullptr, false }), ggml_free);
    if (!require(w != nullptr, "8: alloc tiny moe ggml context")) {
        return false;
    }
    const auto add1 = [&](const std::string & name, int64_t ne0) {
        auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
    };
    const auto add2 = [&](const std::string & name, int64_t ne0, int64_t ne1) {
        auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
    };
    const auto add2_q4k = [&](const std::string & name, int64_t ne0, int64_t ne1) {
        auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_Q4_K, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
    };
    const auto add3_q4k = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2) {
        auto * t = ggml_new_tensor_3d(w.get(), GGML_TYPE_Q4_K, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
    };
    add2("token_embd.weight", n_embd, n_vocab);
    add1("output_norm.weight", n_embd);
    add2("output.weight", n_embd, n_vocab);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add1(p + "attn_norm.weight", n_embd);
        add1(p + "post_attention_norm.weight", n_embd);
        if (il % 2 == 0) {
            const int64_t conv_dim = 2 * n_kv * head_dim + n_embd;
            add2(p + "attn_qkv.weight", n_embd, conv_dim);
            add2(p + "attn_gate.weight", n_embd, n_embd);
            add2(p + "ssm_conv1d.weight", 4, conv_dim);
            add1(p + "ssm_dt.bias", n_head);
            add1(p + "ssm_a", n_head);
            add2(p + "ssm_beta.weight", n_embd, n_head);
            add2(p + "ssm_alpha.weight", n_embd, n_head);
            add1(p + "ssm_norm.weight", head_dim);
            add2(p + "ssm_out.weight", n_embd, n_embd);
        } else {
            add2(p + "attn_q.weight", n_embd, head_dim * n_head * 2);
            add2(p + "attn_k.weight", n_embd, n_kv * head_dim);
            add2(p + "attn_v.weight", n_embd, n_kv * head_dim);
            add2(p + "attn_output.weight", head_dim * n_head, n_embd);
            add1(p + "attn_q_norm.weight", head_dim);
            add1(p + "attn_k_norm.weight", head_dim);
        }
        add2(p + "ffn_gate_inp.weight", n_embd, n_expert);
        add3_q4k(p + "ffn_gate_exps.weight", n_embd, n_ff, n_expert);
        add3_q4k(p + "ffn_up_exps.weight", n_embd, n_ff, n_expert);
        add3_q4k(p + "ffn_down_exps.weight", n_ff, n_embd, n_expert);
        add1(p + "ffn_gate_inp_shexp.weight", n_embd);
        add2(p + "ffn_gate_shexp.weight", n_embd, n_ff);
        add2(p + "ffn_up_shexp.weight", n_embd, n_ff);
        if (shexp_q4k) {
            add2_q4k(p + "ffn_down_shexp.weight", n_ff, n_embd);
        } else {
            add2(p + "ffn_down_shexp.weight", n_ff, n_embd);
        }
    }
    return require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "8: write tiny moe gguf");
}

bool test_ssd_moe_admission(const std::filesystem::path & directory) {
    const auto moe_path = directory / "tiny-moe-refit.gguf";
    if (!write_tiny_moe_gguf(moe_path, /*n_expert=*/2)) {
        return false;
    }

    std::string escaped;
    for (char c : moe_path.string()) {
        if (c == '\\' || c == '"') { escaped.push_back('\\'); }
        escaped.push_back(c);
    }
    const std::string expert_src = "[\"" + escaped + "\"]";
    const llama_ssd_override ovs[] = {
        { "expert.source", expert_src.c_str() },
    };
    char err[256] = {};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, ovs, 1, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    if (!require(bool(opts), "SSD options with expert source created")) { return false; }
    bool ok = true;
    {
        host_fixture fixture(opts.get(), /*unified=*/false);
        ok = fixture.ok && test_prefill_pass_kv(moe_path, opts.get()) && ok;
    }
    {
        host_fixture fixture(opts.get(), /*unified=*/true);
        ok = fixture.ok && test_cpu_fallback_guard_survives_kv_q8(moe_path, opts.get()) && ok;
    }
    ok = test_prefill_q8_before_ubatch_refit(moe_path, opts.get()) && ok;
    ok = test_partial_residency_short_prompt_shortfall(directory) && ok;
    ok = test_workspace_and_scratch_shortfall_gating(moe_path, directory, opts.get()) && ok;
    ok = test_vulkan_admission_and_vmm_rounding(moe_path, directory, opts.get()) && ok;
    {
        host_fixture fixture(opts.get(), /*unified=*/true);
        ok = fixture.ok && test_soft_q8_limit_preserves_prefill_headroom(moe_path, opts.get()) && ok;
    }
    {
        host_fixture fixture(opts.get(), /*unified=*/true);
        ok = fixture.ok && test_mapped_slots_release_rebuilds_decode_graph(moe_path, opts.get()) && ok;
    }
    ok = test_retained_sched_survives_cpu_scratch_reclaim(directory) && ok;
    ok = test_retained_sched_survives_layer_inp_host_reclaim(directory) && ok;
    return ok;
}

// Test 9: Regression for report c45b7fc3 (Root Cause B):
//   When a prompt graph moves decode-GPU ops onto the CPU (e.g. Vulkan storage-buffer/op limit at large ubatch),
//   reserve_with_recovery() must NOT invoke compress_one_device_f16_layer() (which clears decode_gpu_nodes via
//   spill_budget->synchronize and previously masked the CPU-fallback guard). Even after an independent KV Q8
//   compression clears decode_gpu_nodes, the next prompt graph_reserve() must refresh decode_gpu_nodes from a
//   split-only decode graph and still refuse the CPU-fallback ubatch while accepting a GPU-clean ubatch.
bool test_cpu_fallback_guard_survives_kv_q8(const std::filesystem::path & moe_path, const llama_ssd_options * opts) {
    bool ok = true;
    fake_fit_gpu igpu("FakeRefitUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, size_t(24) << 20, size_t(256) << 20);
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
    mp.devices      = devs;
    mp.n_gpu_layers = 999;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
    ok = require(model != nullptr, "8: loaded tiny moe model on fake unified GPU") && ok;
    if (!model) { return false; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 0;
    cp.n_batch         = 64;
    cp.n_ubatch        = 16;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    cp.ssd_options     = opts;

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    ok = require(ctx != nullptr, "8: created SSD MoE context with dynamic Q8 KV") && ok;
    if (!ctx) { return false; }

    auto * mem = ctx->get_memory();
    auto * kv  = dynamic_cast<llama_kv_cache *>(mem);
    if (!kv) {
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
            kv = hyb->get_mem_attn();
        }
    }
    ok = require(kv != nullptr && kv->get_can_dynamic_q8() && kv->get_n_layers_quantized() == 0,
                 "8: dynamic Q8 KV armed and initially pure F16") && ok;
    if (!kv) { return false; }

    // Simulate backend op limit above 16 tokens: decode (bs=1) and prompt (bs<=16) stay on GPU,
    // while prompt bs=32 pushes MUL_MAT ops onto CPU.
    igpu.max_mul_mat_tokens = 16;
    ok = require(ctx->reserve_graph_ubatch(16, 256),
                 "8: GPU-clean ubatch=16 succeeds") && ok;
    ok = require(!ctx->reserve_graph_ubatch(32, 256),
                 "8: CPU-fallback ubatch=32 must be refused instead of bypassed via KV Q8 compression") && ok;
    ok = require(kv->get_n_layers_quantized() == 0,
                 "8: CPU-fallback refusal must not compress any F16 KV layer to Q8_0") && ok;

    // Force an independent KV Q8 compression (clearing decode_gpu_nodes via spill_budget->synchronize)
    // and verify the very next prompt reserve refreshes decode_gpu_nodes and still refuses ubatch=32.
    ok = require(kv->compress_one_device_f16_layer() && kv->get_n_layers_quantized() == 1,
                 "8: manual compress_one_device_f16_layer quantized 1 layer (invalidated decode_gpu_nodes)") && ok;
    ok = require(!ctx->reserve_graph_ubatch(32, 256),
                 "8: after decode_gpu_nodes invalidation, ubatch=32 is still refused via split-only tg refresh") && ok;
    ok = require(kv->get_n_layers_quantized() == 1,
                 "8: refused ubatch=32 after invalidation did not trigger cascading KV Q8 compressions") && ok;
    ok = require(!ctx->reserve_graph_ubatch(16, 256) && kv->get_n_layers_quantized() == 1,
                 "8: post-Q8 ubatch=16 catches newly-introduced v_rot MUL_MAT (n_head*16=64 > 16) without extra Q8") && ok;
    ok = require(ctx->reserve_graph_ubatch(4, 256),
                 "8: GPU-clean ubatch=4 (n_head*4=16 <= 16) succeeds after KV Q8 compression") && ok;

    // The op limit refuses the actual 32-row graph. The caller must be able to retry
    // at the same position and all smaller submissions must reuse the four-row prefix.
    ctx.reset();
    cp.n_ubatch = 32;
    ctx.reset(llama_init_from_model(model.get(), cp));
    if (!require(bool(ctx), "create context for an actual prompt graph refusal")) { return false; }
    constexpr int prefix = 4, append = 32;
    std::vector<llama_token> tokens(prefix + append, 1);
    std::vector<llama_pos> positions(tokens.size());
    std::iota(positions.begin(), positions.end(), 0);
    const auto decode = [&](int offset, int count, bool auto_position = false) {
        auto batch = llama_batch_get_one(tokens.data() + offset, count);
        batch.pos = auto_position ? nullptr : positions.data() + offset;
        return llama_decode(ctx.get(), batch);
    };

    if (!require(llama_ssd_prefill_begin_batch(ctx.get(), prefix, prefix, prefix) == prefix && decode(0, prefix) == 0 &&
                llama_ssd_prefill_phase(ctx.get(), false, 0, 0), "evaluate the prefix before a graph refusal")) {
        return false;
    }
    const int baseline = llama_perf_context(ctx.get()).n_p_eval;
    if (!require(llama_ssd_prefill_begin_batch(ctx.get(), prefix + append, append, append) == append,
                "initial KV pass should admit all 32 new rows")) { return false; }
    const int rc = decode(prefix, append);
    const uint32_t limit = llama_n_ubatch(ctx.get());
    if (!require(rc == 1 && limit > 0 && limit <= 16 &&
                llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == prefix - 1,
                "a refused prompt graph must leave the prefix and all new rows available for retry")) {
        return false;
    }
    ok = require(llama_perf_context(ctx.get()).n_p_eval == baseline,
            "a refused prompt graph must not be counted as evaluated") && ok;
    for (int offset = 0; offset < append; ) {
        const auto n = std::min<int>(limit, append - offset);
        // Native callers can continue from memory with implicit positions after a retry.
        if (!require(decode(prefix + offset, n, offset != 0) == 0, "retry each admitted prompt graph")) { return false; }
        offset += n;
    }
    llama_synchronize(ctx.get());
    ok = require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == prefix + append - 1 &&
                llama_perf_context(ctx.get()).n_p_eval == baseline + append,
                "split retries must publish and count the 32 appended rows once") && ok;
    return ok;
}

struct take_room_status_guard {
    static inline decltype(ggml_backend_reg_i::get_proc_address)            s_orig_get_proc             = nullptr;
    static inline ssd::cpu::get_api_v2                                      s_orig_get_api              = nullptr;
    static inline ssd::cpu::api_v2                                          s_wrapped_api               = {};
    static inline decltype(ssd::cpu::api_v2::take_room)                     s_orig_take_room            = nullptr;
    static inline decltype(ssd::cpu::api_v2::prefill_reserve)               s_orig_prefill_reserve      = nullptr;
    static inline decltype(ssd::cpu::api_v2::prefill_last_reserve_failure)  s_orig_prefill_last_failure = nullptr;
    static inline bool        s_active      = false;
    static inline ssd::status s_status      = ssd::status::ok;
    static inline uint64_t    s_deficit     = 0;
    static inline int         s_countdown   = 0;
    static inline int         s_intercepted = 0;

    static inline bool                 s_ws_active       = false;
    static inline int                  s_ws_min_tokens   = 512;
    static inline ssd_reserve_failure  s_ws_fail         = {};
    static inline llama_context *      s_ws_credit_ctx   = nullptr;
    static inline ggml_backend_dev_t   s_ws_credit_dev   = nullptr;
    static inline size_t               s_ws_reclaim_base = 0;
    static inline int                  s_ws_intercepted  = 0;
    static inline ssd_reserve_failure  s_ws_last_fail    = {};

    static ssd::result<ssd::host::allocation_ticket> make_measured_resource_refusal(uint64_t deficit_bytes) {
        constexpr uint64_t MiB = 1ull << 20;
#if defined(__linux__)
        const uint64_t limit = 600 * MiB;
        const uint64_t used  = 598 * MiB;
        auto owner = std::make_shared<ssd::host::process_arbiter>([limit, used](const std::string & path, std::string & out) -> bool {
            if (path == "/proc/self/cgroup") { out = "0::/test\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.max") { out = std::to_string(limit) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.current") { out = std::to_string(used) + "\n"; return true; }
            if (path == "/sys/fs/cgroup/test/memory.stat") { out = "file 0\ninactive_file 0\nactive_file 0\n"; return true; }
            if (path == "/sys/fs/cgroup/memory.max") { out = "max\n"; return true; }
            if (path == "/proc/meminfo") { out = "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"; return true; }
            if (path == "/proc/sys/vm/watermark_boost_factor") { out = "0\n"; return true; }
            if (path == "/proc/zoneinfo") { out = "Node 0, zone Normal\n  pages high 100\n"; return true; }
            return false;
        });
        auto made = owner->make_client();
        if (made) {
            ssd::host::client_config cfg = {};
            if (made.value->configure(cfg)) {
                return made.value->take((limit - used) + deficit_bytes, 0, ssd::host::requester::outside);
            }
        }
#else
        auto probe_owner = std::make_shared<ssd::host::process_arbiter>();
        if (auto probe_made = probe_owner->make_client()) {
            ssd::host::client_config pcfg = {};
            pcfg.budget_bytes = 64ull << 30;
            if (probe_made.value->configure(pcfg)) {
                if (auto m = probe_made.value->measure(0); m && m.value.cgroup != ssd::host::room_unreadable) {
                    const uint64_t avail_plus_res = m.value.cgroup_surplus + pcfg.reserve_bytes;
                    const uint64_t used = pcfg.budget_bytes > avail_plus_res
                        ? pcfg.budget_bytes - avail_plus_res
                        : 0;
                    auto owner = std::make_shared<ssd::host::process_arbiter>();
                    if (auto made = owner->make_client()) {
                        ssd::host::client_config cfg = {};
                        cfg.budget_bytes = used + 16 * MiB;
                        if (made.value->configure(cfg)) {
                            return made.value->take(16 * MiB + deficit_bytes, 0, ssd::host::requester::outside);
                        }
                    }
                }
            }
        }
#endif
        return { ssd::host::allocation_ticket{}, ssd::status::resource,
                 "host budget refused: simulated host resource shortage" };
    }

    static ssd::result<ssd::host::allocation_ticket> wrapped_take_room(
            ssd_cpu_sink * sink, const ssd::settings::snapshot * input,
            const ssd::runtime_services * services,
            uint64_t host_bytes, uint64_t device_bytes, uint64_t pages) noexcept {
        if (s_active && s_countdown != 0) {
            if (s_countdown > 0) {
                --s_countdown;
            }
            ++s_intercepted;
            try {
                if (s_status == ssd::status::resource && s_deficit > 0) {
                    return make_measured_resource_refusal(s_deficit);
                }
                return { ssd::host::allocation_ticket{}, s_status,
                         s_status == ssd::status::io
                             ? "host budget refused: unreadable bounded cgroup usage"
                             : "host budget refused: simulated host resource shortage" };
            } catch (...) {
                return { ssd::host::allocation_ticket{}, s_status, {} };
            }
        }
        return s_orig_take_room(sink, input, services, host_bytes, device_bytes, pages);
    }

    static bool wrapped_prefill_reserve(
            struct ssd_cpu_prefill * prefill, int ntokens, int nslots, bool swiglu, bool post_exp_norm,
            uint64_t * held_bytes, char * error, size_t error_size) {
        s_ws_last_fail = {};
        if (s_ws_active && ntokens > s_ws_min_tokens) {
            ssd_reserve_failure f = s_ws_fail;
            if (f.cause == SSD_RESERVE_FAIL_RESOURCE && f.has_deficit && s_ws_credit_ctx && s_ws_credit_ctx->get_memory()) {
                const size_t now_reclaim = s_ws_credit_ctx->get_memory()->reclaimable_device_f16_bytes(s_ws_credit_dev);
                const size_t freed = s_ws_reclaim_base > now_reclaim ? s_ws_reclaim_base - now_reclaim : 0;
                if (uint64_t(freed) >= f.deficit_bytes) {
                    return s_orig_prefill_reserve(prefill, ntokens, nslots, swiglu, post_exp_norm, held_bytes, error, error_size);
                }
                f.deficit_bytes -= uint64_t(freed);
            }
            ++s_ws_intercepted;
            s_ws_last_fail = f;
            if (held_bytes) { *held_bytes = 0; }
            if (error && error_size > 0) {
                std::snprintf(error, error_size, "simulated workspace refusal (tokens=%d)", ntokens);
            }
            return false;
        }
        return s_orig_prefill_reserve(prefill, ntokens, nslots, swiglu, post_exp_norm, held_bytes, error, error_size);
    }

    static void wrapped_prefill_last_failure(struct ssd_cpu_prefill * prefill, struct ssd_reserve_failure * out) {
        if (!out) { return; }
        if (s_ws_last_fail.cause != SSD_RESERVE_FAIL_NONE) {
            *out = s_ws_last_fail;
            return;
        }
        s_orig_prefill_last_failure(prefill, out);
    }

    static const ssd::cpu::api_v2 * wrapped_get_api() {
        const ssd::cpu::api_v2 * orig = s_orig_get_api();
        if (!orig) { return nullptr; }
        s_wrapped_api                              = *orig;
        s_orig_take_room                           = orig->take_room;
        s_orig_prefill_reserve                     = orig->prefill_reserve;
        s_orig_prefill_last_failure                = orig->prefill_last_reserve_failure;
        s_wrapped_api.take_room                    = wrapped_take_room;
        s_wrapped_api.prefill_reserve              = wrapped_prefill_reserve;
        s_wrapped_api.prefill_last_reserve_failure = wrapped_prefill_last_failure;
        return &s_wrapped_api;
    }

    static void * wrapped_get_proc(ggml_backend_reg_t reg, const char * name) {
        if (std::strcmp(name, "ggml_backend_cpu_ssd_api_v2") == 0) {
            return reinterpret_cast<void *>(&wrapped_get_api);
        }
        return s_orig_get_proc(reg, name);
    }

    ggml_backend_reg_t reg;
    explicit take_room_status_guard(ggml_backend_reg_t r) : reg(r) {
        s_orig_get_proc = reg->iface.get_proc_address;
        s_orig_get_api  = reinterpret_cast<ssd::cpu::get_api_v2>(
            s_orig_get_proc(reg, "ggml_backend_cpu_ssd_api_v2"));
        s_active          = false;
        s_deficit         = 0;
        s_countdown       = 0;
        s_intercepted     = 0;
        s_ws_active       = false;
        s_ws_min_tokens   = 512;
        s_ws_fail         = {};
        s_ws_credit_ctx   = nullptr;
        s_ws_credit_dev   = nullptr;
        s_ws_reclaim_base = 0;
        s_ws_intercepted  = 0;
        s_ws_last_fail    = {};
        reg->iface.get_proc_address = wrapped_get_proc;
    }
    ~take_room_status_guard() {
        s_active        = false;
        s_countdown     = 0;
        s_ws_active     = false;
        s_ws_credit_ctx = nullptr;
        s_ws_credit_dev = nullptr;
        s_ws_last_fail  = {};
        reg->iface.get_proc_address = s_orig_get_proc;
    }
};

// Test 10: Under refit_before_evict (prompt ubatch > LLAMA_PREFILL_REFIT_HOMES_FLOOR with homed experts),
//   in-place F16 -> Q8_0 KV compression must reclaim device VRAM BEFORE refusing/shrinking ubatch via
//   prefill_refit() — on both the unified-memory shared_bytes refusal path in reserve_compute_graph()
//   and the sched_reserve() / reserve_with_recovery() path — with zero homed expert evictions and zero
//   off-device KV spills.
bool test_prefill_q8_before_ubatch_refit(const std::filesystem::path & moe_path, const llama_ssd_options * opts) {
    bool ok = true;

    auto get_kv = [](llama_context * ctx) -> llama_kv_cache * {
        auto * mem = ctx->get_memory();
        if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) { return kv; }
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) { return hyb->get_mem_attn(); }
        return nullptr;
    };

    // 10a. Unified-memory iGPU shared_bytes refusal in reserve_compute_graph() during llama_decode()
    //      with ubatch = 1024 (> LLAMA_PREFILL_REFIT_HOMES_FLOOR = 512) and homed experts.
    {
        host_fixture fixture(opts, /*unified=*/true);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        fake_fit_gpu igpu("FakePrefillQ8UnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
        igpu.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10a: loaded tiny moe model on fake unified GPU")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10a: created SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0,
                     "10a: dynamic Q8 KV armed and routed experts homed on unified GPU") && ok;
        if (!kv || homes_before == 0) { return false; }

        // Open prefill phase with 16384 cells (~16 MiB F16 across 2 attention layers) so compressing
        // in-place to Q8_0 reclaims ~7.5 MiB while staying 100% F16 before tightening free VRAM.
        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10a: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10a: KV grew to >=16384 cells still 100% uncompressed F16") && ok;

        // Tighten live free VRAM to runtime_headroom (16 MiB) + 2 MiB: too tight for the
        // 1024-token prompt graph (~7-8 MiB) before Q8 compression, yet ample (~9.5 MiB avail)
        // once the 2 F16 KV layers compress in-place to Q8_0 (+7.5 MiB net).
        const size_t rt_headroom = size_t(llama_shared_gpu_runtime_headroom(igpu.total_vram));
        {
            std::lock_guard<std::mutex> lk(igpu.alloc_mtx);
            igpu.free_vram = rt_headroom + 2 * MiB;
        }

        std::vector<llama_token> tokens(1024, 1);
        llama_batch batch = llama_batch_get_one(tokens.data(), int32_t(tokens.size()));
        const int rc = llama_decode(ctx.get(), batch);
        llama_synchronize(ctx.get());
        const size_t homes_after = ehomes ? ehomes->held_bytes() : 0;
        ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == 1024,
                     "10a: ubatch=1024 prompt succeeded without refit shrink after in-place KV Q8 compression") && ok;
        ok = require(kv->get_n_layers_quantized() > 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "10a: F16 KV compressed in-place to RESIDENT Q8_0 with zero off-device spill") && ok;
        ok = require(homes_after == homes_before,
                     "10a: zero homed expert layers evicted") && ok;
    }

    // 10b. Discrete GPU allocation failure under refit_before_evict via reserve_graph_ubatch() ->
    //      sched_reserve() -> reserve_with_recovery() / reserve_compute_graph().
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        fake_fit_gpu dgpu("FakePrefillQ8DiscreteGPU", GGML_BACKEND_DEVICE_TYPE_GPU, 64 * MiB, 256 * MiB);
        dgpu.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &dgpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10b: loaded tiny moe model on fake discrete GPU")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10b: created SSD MoE context on fake discrete GPU")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0,
                     "10b: dynamic Q8 KV armed and routed experts homed on discrete GPU") && ok;
        if (!kv || homes_before == 0) { return false; }

        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10b: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10b: KV grew to >=16384 cells still 100% uncompressed F16") && ok;

        // Enforce allocation cap at 2 MiB free VRAM: fails initial 1024-token compute buffer
        // allocation (~7 MiB) until in-place F16 -> Q8_0 KV compression reclaims +7.5 MiB net.
        {
            std::lock_guard<std::mutex> lk(dgpu.alloc_mtx);
            dgpu.free_vram            = 2 * MiB;
            dgpu.fail_alloc_over_free = true;
        }
        const bool reserved = ctx->reserve_graph_ubatch(1024, 16384);
        {
            std::lock_guard<std::mutex> lk(dgpu.alloc_mtx);
            dgpu.fail_alloc_over_free = false;
            if (!reserved) {
                dgpu.free_vram = 64 * MiB;
            }
        }
        if (!reserved) {
            (void) ctx->reserve_graph_ubatch(16, 16384);
        }
        const size_t homes_after = ehomes ? ehomes->held_bytes() : 0;
        ok = require(reserved && llama_n_ubatch(ctx.get()) == 1024,
                     "10b: reserve_graph_ubatch(1024) succeeded under refit_before_evict via KV Q8 compression") && ok;
        ok = require(kv->get_n_layers_quantized() > 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "10b: discrete F16 KV compressed in-place to RESIDENT Q8_0 with zero off-device spill") && ok;
        ok = require(homes_after == homes_before,
                     "10b: zero homed expert layers evicted on discrete GPU") && ok;
    }

    // 10c. Placement refusal (ggml_backend_sched_prepare_graph fails on an unplaceable GPU state
    //      write op at large ubatch) under refit_before_evict must refit directly WITHOUT
    //      compressing any F16 KV layer to Q8_0 (q8 == 0) or evicting homed experts.
    {
        host_fixture fixture(opts, /*unified=*/true);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        fake_fit_gpu igpu("FakePlacementRefusalGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
        igpu.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10c: loaded tiny moe model")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10c: created SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0,
                     "10c: dynamic Q8 KV armed and routed experts homed") && ok;
        if (!kv || homes_before == 0) { return false; }

        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10c: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10c: KV starts 100% uncompressed F16") && ok;

        // Refuse SET_ROWS into GPU KV cache above 512 tokens -> ggml_backend_sched_prepare_graph()
        // rejects the 1024-token graph on placement before allocator probing.
        igpu.max_set_rows_tokens = 512;
        const bool refused_1024 = !ctx->reserve_graph_ubatch(1024, 16384);
        const size_t homes_after_refusal = ehomes ? ehomes->held_bytes() : 0;
        ok = require(refused_1024,
                     "10c: unplaceable ubatch=1024 prompt graph is refused") && ok;
        ok = require(kv->get_n_layers_quantized() == 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "10c: placement refusal preserved 100% uncompressed F16 KV (q8 == 0)") && ok;
        ok = require(homes_after_refusal == homes_before,
                     "10c: placement refusal evicted zero homed expert layers") && ok;
        // Smaller ubatch <= 512 stays placeable and succeeds cleanly with 0 Q8 compression.
        ok = require(ctx->reserve_graph_ubatch(512, 16384) && kv->get_n_layers_quantized() == 0,
                     "10c: refitted ubatch=512 succeeds cleanly with F16 KV intact") && ok;
    }

    // 10d. Targeted memory refusal across two discrete GPUs: attention layer 1 lives on dgpu0 and
    //      attention layer 3 lives on dgpu1. Constraining ONLY dgpu0 must compress ONLY layer 1
    //      (dgpu0) while preserving layer 3 (dgpu1) as uncompressed F16 — both when dgpu0 succeeds
    //      after compression and when dgpu0 subsequently fails with 0 F16 layers remaining.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        fake_fit_gpu dgpu0("FakeTargetedGPU0", GGML_BACKEND_DEVICE_TYPE_GPU, 64 * MiB, 256 * MiB);
        fake_fit_gpu dgpu1("FakeTargetedGPU1", GGML_BACKEND_DEVICE_TYPE_GPU, 64 * MiB, 256 * MiB);
        dgpu0.track_allocations = true;
        dgpu1.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
        mp.devices       = devs;
        mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10d: loaded 2-GPU tiny moe model")) { return false; }

        // Verify attention layers are actually split across dgpu0 (layer 1) and dgpu1 (layer 3).
        ok = require(model->dev_layer(1) == &dgpu0.device && model->dev_layer(3) == &dgpu1.device,
                     "10d: attention layers split across dgpu0 (layer 1) and dgpu1 (layer 3)") && ok;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10d: created 2-GPU SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0,
                     "10d: dynamic Q8 KV armed and routed experts homed across 2 GPUs") && ok;
        if (!kv || homes_before == 0) { return false; }

        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10d: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10d: both GPUs start 100% uncompressed F16") && ok;

        // Constrain ONLY dgpu0 (holding layer 1); leave dgpu1 (holding layer 3 — higher index!) ample.
        // At 4.5 MiB free (+~0.56 MiB from dropping the prior 16-token buffer = ~5.06 MiB), dgpu0's
        // 1024-token compute buffer (~6.6 MiB) fails; compressing layer 1 on dgpu0 reclaims +3.75 MiB
        // net (~8.8 MiB free) and satisfies the ~7.3 MiB post-Q8 buffer without touching dgpu1.
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            dgpu0.free_vram            = (4 * MiB) + (512ull << 10);
            dgpu0.fail_alloc_over_free = true;
        }
        const bool reserved_1 = ctx->reserve_graph_ubatch(1024, 16384);
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            dgpu0.fail_alloc_over_free = false;
        }
        const size_t homes_after_1 = ehomes ? ehomes->held_bytes() : 0;
        ok = require(reserved_1 && llama_n_ubatch(ctx.get()) == 1024,
                     "10d: reserve_graph_ubatch(1024) succeeded by compressing constrained dgpu0") && ok;
        ok = require(kv->is_layer_quantized(1) && !kv->is_layer_quantized(3) &&
                     kv->get_n_layers_quantized() == 1,
                     "10d: ONLY constrained dgpu0 (layer 1) compressed; unconstrained dgpu1 (layer 3) stayed F16") && ok;
        ok = require(homes_after_1 == homes_before,
                     "10d: zero homed expert layers evicted") && ok;

        // Now dgpu0 has 0 compressible F16 layers left. Shrink the retained 1024-token compute
        // buffer first so drop_scheduler() cannot hand back 7+ MiB, then constrain dgpu0 again so
        // reserve_graph_ubatch(1024) MUST fail: neither reserve_compute_graph() nor
        // reserve_with_recovery() may fall back to compressing unrelated dgpu1!
        ok = require(ctx->reserve_graph_ubatch(16, 16384),
                     "10d: shrank retained compute buffer before exhausted-dgpu0 probe") && ok;
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            dgpu0.free_vram            = 64ull << 10;
            dgpu0.fail_alloc_over_free = true;
        }
        const bool reserved_2 = ctx->reserve_graph_ubatch(1024, 16384);
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            dgpu0.fail_alloc_over_free = false;
            dgpu0.free_vram            = 64 * MiB;
        }
        ok = require(!reserved_2,
                     "10d: exhausted dgpu0 cleanly refuses reserve_graph_ubatch(1024)") && ok;
        ok = require(!kv->is_layer_quantized(3) && kv->get_n_layers_quantized() == 1,
                     "10d: failed reserve on dgpu0 never compressed unrelated dgpu1 (layer 3 stayed F16)") && ok;
        if (!reserved_2) {
            (void) ctx->reserve_graph_ubatch(16, 16384);
        }
    }

    // 10d (part 2): Second GPU fails AFTER first GPU allocates successfully and leaves post-alloc
    //      free VRAM below its own original request (~3.4 MiB left after taking ~6.6 MiB from 10 MiB).
    //      Exact buffer-failure propagation must compress ONLY dgpu1 (layer 3) and leave dgpu0
    //      (layer 1) 100% F16 — never re-comparing dgpu0's post-alloc free against its original request.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        fake_fit_gpu dgpu0("FakePostAllocGPU0", GGML_BACKEND_DEVICE_TYPE_GPU, 64 * MiB, 256 * MiB);
        fake_fit_gpu dgpu1("FakePostAllocGPU1", GGML_BACKEND_DEVICE_TYPE_GPU, 64 * MiB, 256 * MiB);
        dgpu0.track_allocations = true;
        dgpu1.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
        mp.devices       = devs;
        mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10d-gpu1: loaded 2-GPU tiny moe model")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10d-gpu1: created 2-GPU SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0,
                     "10d-gpu1: dynamic Q8 KV armed and routed experts homed") && ok;
        if (!kv || homes_before == 0) { return false; }

        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10d-gpu1: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10d-gpu1: both GPUs start 100% uncompressed F16") && ok;

        // First: insufficient savings on dgpu1 with F16 still present (64 KiB free + ~0.5 MiB old
        // -> ~5.0 MiB shortfall > 3.75 MiB reclaimable on dgpu1). Neither GPU may quantize!
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.free_vram            = 10 * MiB;
            dgpu0.fail_alloc_over_free = true;
            dgpu1.free_vram            = 64ull << 10;
            dgpu1.fail_alloc_over_free = true;
        }
        const bool reserved_0 = ctx->reserve_graph_ubatch(1024, 16384);
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.fail_alloc_over_free = false;
            dgpu1.fail_alloc_over_free = false;
        }
        ok = require(!reserved_0 && kv->get_n_layers_quantized() == 0 && ehomes->held_bytes() == homes_before,
                     "10d-gpu1: insufficient savings on dgpu1 skipped futile conversion (0/2 layers quantized)") && ok;
        ok = require(ctx->reserve_graph_ubatch(16, 16384) && kv->get_n_layers_quantized() == 0,
                     "10d-gpu1: reset to small ubatch with 100% F16 intact before recoverable probe") && ok;

        // dgpu0 has 10 MiB free -> allocates ~6.6 MiB cleanly, leaving ~3.4 MiB (< 6.6 MiB!).
        // dgpu1 has 3.5 MiB free (+0.5 MiB old = 4.0 MiB < 5.5 MiB) -> fails until layer 3 compresses
        // (+3.75 MiB net -> ~7.75 MiB > ~6.25 MiB post-Q8).
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.free_vram            = 10 * MiB;
            dgpu0.fail_alloc_over_free = true;
            dgpu1.free_vram            = (3 * MiB) + (512ull << 10);
            dgpu1.fail_alloc_over_free = true;
        }
        const bool reserved_1 = ctx->reserve_graph_ubatch(1024, 16384);
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.fail_alloc_over_free = false;
            dgpu1.fail_alloc_over_free = false;
        }
        const size_t homes_after_1 = ehomes ? ehomes->held_bytes() : 0;
        ok = require(reserved_1 && llama_n_ubatch(ctx.get()) == 1024,
                     "10d-gpu1: reserve_graph_ubatch(1024) succeeded after compressing failing dgpu1") && ok;
        ok = require(!kv->is_layer_quantized(1) && kv->is_layer_quantized(3) &&
                     kv->get_n_layers_quantized() == 1,
                     "10d-gpu1: dgpu0 (succeeded, post-alloc free < request) stayed F16; ONLY dgpu1 compressed") && ok;
        ok = require(homes_after_1 == homes_before,
                     "10d-gpu1: zero homed expert layers evicted") && ok;

        // Exhausted dgpu1 refusal after dgpu0 succeeds (again leaving post-alloc free < request):
        // dgpu0 must STILL stay 100% F16.
        ok = require(ctx->reserve_graph_ubatch(16, 16384),
                     "10d-gpu1: shrank retained compute buffer before exhausted-dgpu1 probe") && ok;
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.free_vram            = 10 * MiB;
            dgpu0.fail_alloc_over_free = true;
            dgpu1.free_vram            = 64ull << 10;
            dgpu1.fail_alloc_over_free = true;
        }
        const bool reserved_2 = ctx->reserve_graph_ubatch(1024, 16384);
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.fail_alloc_over_free = false;
            dgpu1.fail_alloc_over_free = false;
            dgpu0.free_vram            = 64 * MiB;
            dgpu1.free_vram            = 64 * MiB;
        }
        ok = require(!reserved_2,
                     "10d-gpu1: exhausted dgpu1 cleanly refuses reserve_graph_ubatch(1024)") && ok;
        ok = require(!kv->is_layer_quantized(1) && kv->get_n_layers_quantized() == 1,
                     "10d-gpu1: failed reserve on dgpu1 never compressed dgpu0 (layer 1 stayed F16)") && ok;
        if (!reserved_2) {
            (void) ctx->reserve_graph_ubatch(16, 16384);
        }
    }

    // 10d-unknown & 10d-two-reserve: Graph buffer allocation failures on dgpu1 across refit:
    //   - Unmeasured / non-OOM buffer failures (missing proc lookup, has_deficit=false, and
    //     is_memory_pressure=false) must leave F16 intact across refit (1024 -> 512) even when
    //     reclaimable KV would have been sufficient if measured.
    //   - Two-reserve buffer admission (effective device reserve > single context's reserve, so
    //     raw free >> request) must use the owner's admission deficit: refit with 0 conversions
    //     when deficit > reclaimable, and recover 1024 when deficit <= reclaimable.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        auto run_buft_subcase = [&](const char * tag,
                                    uint32_t kv_cells,
                                    bool report_proc,
                                    bool unknown_deficit,
                                    bool non_memory,
                                    size_t admission_reserve,
                                    size_t init_free_vram,
                                    uint32_t expected_ubatch,
                                    uint32_t expected_q8_layers) -> bool {
            constexpr size_t MiB = size_t(1) << 20;
            fake_fit_gpu dgpu0(std::string("FakeBuftGPU0_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
            fake_fit_gpu dgpu1(std::string("FakeBuftGPU1_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU,  64 * MiB, 1024 * MiB);
            dgpu0.track_allocations        = true;
            dgpu1.track_allocations        = true;
            dgpu1.buft_report_last_failure = report_proc;

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
            const float split[2] = { 0.5f, 0.5f };
            mp.devices       = devs;
            mp.tensor_split  = split;
            mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded 2-GPU tiny moe model").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created 2-GPU SSD MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            const auto * ehomes = model->expert_homes();
            const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0 &&
                         model->dev_layer(1) == &dgpu0.device && model->dev_layer(3) == &dgpu1.device &&
                         llama_ssd_prefill_phase(ctx.get(), true, kv_cells, kv_cells) &&
                         kv->get_size() >= kv_cells && kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared F16 KV across dgpu0 (1) and dgpu1 (3)").c_str())) {
                return false;
            }
            {
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu1.free_vram                 = init_free_vram;
                dgpu1.admission_reserve_bytes   = admission_reserve;
                dgpu1.buft_fail_unknown_deficit = unknown_deficit;
                dgpu1.buft_fail_non_memory      = non_memory;
                dgpu1.fail_alloc_over_free      = true;
            }
            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            const int rc = llama_decode(ctx.get(), batch);
            llama_synchronize(ctx.get());
            {
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu1.fail_alloc_over_free      = false;
                dgpu1.admission_reserve_bytes   = 0;
                dgpu1.buft_fail_unknown_deficit = false;
                dgpu1.buft_fail_non_memory      = false;
            }

            bool sub_ok = true;
            const uint32_t got_ubatch = llama_n_ubatch(ctx.get());
            const bool ubatch_ok = expected_ubatch == 1024
                ? (got_ubatch == 1024)
                : (got_ubatch >= 512 && got_ubatch < 1024);
            sub_ok = require(rc == 0 && ubatch_ok &&
                             llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023,
                             (std::string(tag) + ": decoded all 1024 tokens at expected ubatch").c_str()) && sub_ok;
            sub_ok = require(!kv->is_layer_quantized(1) &&
                             kv->get_n_layers_quantized() == expected_q8_layers &&
                             (expected_q8_layers == 0 || kv->is_layer_quantized(3)) &&
                             ehomes->held_bytes() == homes_before,
                             (std::string(tag) + ": matched expected per-GPU KV quantization with zero expert evictions").c_str()) && sub_ok;
            return sub_ok;
        };

        constexpr size_t MiB = size_t(1) << 20;
        // 10d-unknown-a: backend omits buft_get_last_alloc_failure proc -> unmeasured -> 0 conversions through refit.
        ok = run_buft_subcase("10d-unknown-a", 16384, /*proc=*/false, false, false, 0,
                              (3 * MiB) + (512ull << 10), 512, 0) && ok;
        // 10d-unknown-b: backend reports OOM with has_deficit=false (e.g. Vulkan without memory-budget) -> 0 conversions.
        ok = run_buft_subcase("10d-unknown-b", 16384, /*proc=*/true, /*unknown=*/true, false, 0,
                              (3 * MiB) + (512ull << 10), 512, 0) && ok;
        // 10d-unknown-c: backend reports non-OOM vk::SystemError (is_memory_pressure=false) -> 0 conversions.
        ok = run_buft_subcase("10d-unknown-c", 16384, /*proc=*/true, false, /*non_mem=*/true, 0,
                              (3 * MiB) + (512ull << 10), 512, 0) && ok;
        // 10d-two-reserve: 24 MiB device reserve, 26.0 MiB free (>> 6.04 MiB buffer so raw-free would
        //                  compute 0), actual deficit ~4.04 MiB > 1.875 MiB reclaimable at 8192 cells ->
        //                  1024 refuses with 0/2 quantized while smaller 256-token fallback (~1.51 MiB <= 2.0 MiB)
        //                  fits cleanly with 0/2 quantized.
        {
            fake_fit_gpu dgpu0("FakeBuftGPU0_10d-two-reserve", GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
            fake_fit_gpu dgpu1("FakeBuftGPU1_10d-two-reserve", GGML_BACKEND_DEVICE_TYPE_GPU,  64 * MiB, 1024 * MiB);
            dgpu0.track_allocations = true;
            dgpu1.track_allocations = true;

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
            const float split[2] = { 0.5f, 0.5f };
            mp.devices       = devs;
            mp.tensor_split  = split;
            mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), "10d-two-reserve: loaded 2-GPU tiny moe model")) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), "10d-two-reserve: created 2-GPU SSD MoE context")) { return false; }

            auto * kv = get_kv(ctx.get());
            const auto * ehomes = model->expert_homes();
            const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0 &&
                         llama_ssd_prefill_phase(ctx.get(), true, 8192, 8192) &&
                         kv->get_size() >= 8192 && kv->get_n_layers_quantized() == 0,
                         "10d-two-reserve: prepared 8192-cell F16 KV")) {
                return false;
            }
            {
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu1.free_vram               = 26 * MiB;
                dgpu1.admission_reserve_bytes = 24 * MiB;
                dgpu1.fail_alloc_over_free    = true;
            }
            const bool res_1024 = ctx->reserve_graph_ubatch(1024, 8192);
            const bool res_256  = ctx->reserve_graph_ubatch(256, 8192);
            {
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu1.fail_alloc_over_free    = false;
                dgpu1.admission_reserve_bytes = 0;
            }
            ok = require(!res_1024 && res_256 && llama_n_ubatch(ctx.get()) == 256,
                         "10d-two-reserve: 1024 refused on admission reserve deficit while 256 fallback fit") && ok;
            ok = require(kv->get_n_layers_quantized() == 0 && ehomes->held_bytes() == homes_before,
                         "10d-two-reserve: 0/2 KV layers quantized and zero experts evicted") && ok;
        }
        // 10d-two-reserve-ok: same 24 MiB reserve & 27.3 MiB free with 3.75 MiB reclaimable (16384 cells) -> recovers 1024.
        ok = run_buft_subcase("10d-two-reserve-ok", 16384, /*proc=*/true, false, false, 24 * MiB,
                              (27 * MiB) + (300ull << 10), 1024, 1) && ok;
    }

    // 10e. Second-executor refusal on the reserve_pass() path across two discrete GPUs with
    //      SSD residency providers: executor 0 (dgpu0, layer 1) succeeds while executor 1
    //      (dgpu1, layer 3) refuses reserve_pass(1024). Only executor 1's device (dgpu1) may
    //      compress F16 -> Q8_0; executor 0's dgpu0 must stay 100% F16 on both recovery and
    //      subsequent exhausted refusal.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        // dgpu0 (512 MiB free > driver margin) homes layers 0-2 -> refit_before_evict = true;
        // dgpu1 (64 MiB free < driver margin) routes layer 3 via cpu_sink -> want_pass = true.
        fake_fit_gpu dgpu0("FakePassExecGPU0", GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
        fake_fit_gpu dgpu1("FakePassExecGPU1", GGML_BACKEND_DEVICE_TYPE_GPU,  64 * MiB, 1024 * MiB);
        dgpu0.track_allocations = true;
        dgpu1.track_allocations = true;
        dgpu0.enable_ssd_provider(0);
        dgpu1.enable_ssd_provider(1);

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
        const float split[2] = { 0.5f, 0.5f };
        mp.devices       = devs;
        mp.tensor_split  = split;
        mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10e: loaded 2-GPU tiny moe model with SSD providers")) { return false; }
        ok = require(model->dev_layer(1) == &dgpu0.device && model->dev_layer(3) == &dgpu1.device,
                     "10e: attention layers split across dgpu0 (layer 1) and dgpu1 (layer 3)") && ok;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10e: created 2-GPU SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && ehomes != nullptr && ehomes->held_bytes() > 0,
                     "10e: dynamic Q8 KV armed and partial-fit routed experts homed on dgpu0") && ok;
        if (!kv || !ehomes || ehomes->held_bytes() == 0) { return false; }

        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10e: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10e: both GPUs start 100% uncompressed F16") && ok;
        const size_t homes_before = ehomes->held_bytes();

        // 10e-1: Insufficient savings on executor 1 with F16 still present (12 MiB requested with
        //        4.5 MiB free -> 7.5 MiB deficit > 3.75 MiB reclaimable on dgpu1). Refitting
        //        1024 -> 512 must complete cleanly with ZERO KV conversions on either GPU.
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.pass_reserve_calls        = 0;
            dgpu1.pass_reserve_calls        = 0;
            dgpu0.pass_vram_required_bytes  = 2 * MiB;
            dgpu1.free_vram                 = (4 * MiB) + (512ull << 10);
            dgpu1.pass_vram_required_bytes  = 12 * MiB;
            dgpu1.pass_fail_unknown_deficit = false;
            dgpu1.pass_fail_non_resource    = false;
        }
        {
            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            const int rc_refit = llama_decode(ctx.get(), batch);
            llama_synchronize(ctx.get());
            ok = require(rc_refit == 0 && llama_n_ubatch(ctx.get()) == 512 &&
                         llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023,
                         "10e-1: unrecoverable pass shortfall (12 MiB vs 4.5 MiB free) refitted cleanly to 512") && ok;
            ok = require(kv->get_n_layers_quantized() == 0 &&
                         !kv->is_layer_quantized(1) && !kv->is_layer_quantized(3) &&
                         ehomes->held_bytes() == homes_before,
                         "10e-1: insufficient pass savings converted ZERO KV layers through refit (0/2 quantized)") && ok;
            {
                std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu0.pass_vram_required_bytes = 0;
                dgpu1.pass_vram_required_bytes = 0;
                dgpu1.free_vram                = 64 * MiB;
            }
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384) &&
                         ctx->reserve_graph_ubatch(16, 16384) &&
                         kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                         "10e-1: reset KV to 16384 F16 cells and tiny compute buffer for follow-up pass checks") && ok;
        }

        // 10e-2: Unknown deficit (has_deficit=false) and non-resource pass error (SSD_RESERVE_FAIL_OTHER)
        //        must both refuse without speculative KV conversion.
        {
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu1.free_vram                 = (4 * MiB) + (512ull << 10);
            dgpu1.pass_vram_required_bytes  = (6 * MiB) + (512ull << 10);
            dgpu1.pass_fail_unknown_deficit = true;
            dgpu1.pass_fail_non_resource    = false;
        }
        ok = require(!ctx->reserve_graph_ubatch(1024, 16384) && kv->get_n_layers_quantized() == 0,
                     "10e-2: unknown pass deficit (has_deficit=false) refused with zero KV conversions") && ok;
        {
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu1.pass_fail_unknown_deficit = false;
            dgpu1.pass_fail_non_resource    = true;
        }
        ok = require(!ctx->reserve_graph_ubatch(1024, 16384) && kv->get_n_layers_quantized() == 0,
                     "10e-2: non-resource pass failure refused with zero KV conversions") && ok;

        // 10e-3: Recoverable control — executor 0 (dgpu0) easily passes reserve_pass(1024);
        //        executor 1 (dgpu1) needs 6.5 MiB with 4.5 MiB free (deficit 2.0 MiB <= 3.75 MiB)
        //        until layer 3 compresses (+3.75 MiB -> 8.25 MiB >= 6.5 MiB).
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.pass_reserve_calls        = 0;
            dgpu1.pass_reserve_calls        = 0;
            dgpu0.pass_vram_required_bytes  = 2 * MiB;
            dgpu1.free_vram                 = (4 * MiB) + (512ull << 10);
            dgpu1.pass_vram_required_bytes  = (6 * MiB) + (512ull << 10);
            dgpu1.pass_fail_unknown_deficit = false;
            dgpu1.pass_fail_non_resource    = false;
        }
        const bool reserved_1 = ctx->reserve_graph_ubatch(1024, 16384);
        ok = require(dgpu0.pass_reserve_calls > 0 && dgpu1.pass_reserve_calls > 0,
                     "10e: both executors ran reserve_pass") && ok;
        ok = require(reserved_1 && llama_n_ubatch(ctx.get()) == 1024,
                     "10e: reserve_graph_ubatch(1024) succeeded after compressing failing executor 1 (dgpu1)") && ok;
        ok = require(!kv->is_layer_quantized(1) && kv->is_layer_quantized(3) &&
                     kv->get_n_layers_quantized() == 1,
                     "10e: ONLY failing executor 1 (dgpu1, layer 3) compressed; executor 0 (dgpu0, layer 1) stayed F16") && ok;
        ok = require(ehomes->held_bytes() == homes_before,
                     "10e: zero homed expert layers evicted") && ok;

        // Now dgpu1 has 0 F16 layers left and executor 1 refuses again: executor 0 (dgpu0) must
        // NEVER be compressed!
        ok = require(ctx->reserve_graph_ubatch(16, 16384),
                     "10e: shrank retained compute buffer before unrecoverable executor-1 refusal") && ok;
        {
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu1.pass_vram_required_bytes = 128 * MiB;
        }
        const bool reserved_2 = ctx->reserve_graph_ubatch(1024, 16384);
        {
            std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
            std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
            dgpu0.pass_vram_required_bytes = 0;
            dgpu1.pass_vram_required_bytes = 0;
            dgpu1.free_vram                = 64 * MiB;
        }
        ok = require(!reserved_2,
                     "10e: exhausted executor 1 cleanly refuses reserve_graph_ubatch(1024)") && ok;
        ok = require(!kv->is_layer_quantized(1) && kv->get_n_layers_quantized() == 1,
                     "10e: unrecoverable executor-1 refusal preserved executor-0 F16 KV (layer 1 stayed F16)") && ok;
        if (!reserved_2) {
            (void) ctx->reserve_graph_ubatch(16, 16384);
        }
    }

    // 10e-4 & 10e-5: Pass owner attribution (pinned host failure vs device) and single-counted
    //                retained fixed scratch across refit on discrete GPUs.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        auto run_pass_owner_subcase = [&](const char * tag,
                                          size_t init_free_vram,
                                          size_t fixed_scratch_bytes,
                                          size_t pass_req_bytes,
                                          bool fail_pinned_host,
                                          uint32_t expected_ubatch,
                                          uint32_t expected_q8_layers) -> bool {
            constexpr size_t MiB = size_t(1) << 20;
            fake_fit_gpu dgpu0(std::string("FakePassOwnerGPU0_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
            fake_fit_gpu dgpu1(std::string("FakePassOwnerGPU1_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU,  64 * MiB, 1024 * MiB);
            dgpu0.track_allocations = true;
            dgpu1.track_allocations = true;
            dgpu0.enable_ssd_provider(0);
            dgpu1.enable_ssd_provider(1);

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
            const float split[2] = { 0.5f, 0.5f };
            mp.devices       = devs;
            mp.tensor_split  = split;
            mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded 2-GPU tiny moe model").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created 2-GPU SSD MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            const auto * ehomes = model->expert_homes();
            const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0 &&
                         model->dev_layer(1) == &dgpu0.device && model->dev_layer(3) == &dgpu1.device &&
                         llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384) &&
                         kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared 16384-cell F16 KV across dgpu0 and dgpu1").c_str())) {
                return false;
            }
            {
                std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu0.pass_vram_required_bytes = 2 * MiB;
                dgpu1.free_vram                = init_free_vram;
                dgpu1.pass_fixed_scratch_bytes = fixed_scratch_bytes;
                dgpu1.pass_fixed_scratch_held  = false;
                dgpu1.pass_vram_required_bytes = pass_req_bytes;
                dgpu1.pass_fail_pinned_host    = fail_pinned_host;
                dgpu1.pass_reserve_calls       = 0;
            }
            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            const int rc = llama_decode(ctx.get(), batch);
            llama_synchronize(ctx.get());
            {
                std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu0.pass_vram_required_bytes = 0;
                dgpu1.pass_vram_required_bytes = 0;
                dgpu1.pass_fixed_scratch_bytes = 0;
                dgpu1.pass_fail_pinned_host    = false;
            }

            bool sub_ok = true;
            sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                             llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023 &&
                             dgpu1.pass_reserve_calls > 0,
                             (std::string(tag) + ": decoded all 1024 tokens at expected ubatch").c_str()) && sub_ok;
            sub_ok = require(!kv->is_layer_quantized(1) &&
                             kv->get_n_layers_quantized() == expected_q8_layers &&
                             (expected_q8_layers == 0 || kv->is_layer_quantized(3)) &&
                             ehomes->held_bytes() == homes_before,
                             (std::string(tag) + ": matched expected per-GPU KV quantization with zero expert evictions").c_str()) && sub_ok;
            return sub_ok;
        };

        constexpr size_t MiB = size_t(1) << 20;
        // 10e-4: Pinned-host failure (cudaMallocHost OOM after fixed scratch + device pass buffers fit)
        //        on discrete dgpu1 reports host_pool=true -> 0 discrete GPU KV conversions through refit.
        ok = run_pass_owner_subcase("10e-4", 64 * MiB, 4 * MiB, 6 * MiB, /*pinned_host=*/true, 512, 0) && ok;
        // 10e-5a: Reacquiring 4 MiB fixed scratch from 8.5 MiB leaves 4.5 MiB free; 10 MiB pass buffer has
        //         single-counted deficit 5.5 MiB > 3.75 MiB reclaimable -> 0 conversions through refit.
        ok = run_pass_owner_subcase("10e-5a", (8 * MiB) + (512ull << 10), 4 * MiB, 10 * MiB, false, 512, 0) && ok;
        // 10e-5b: Reacquiring 4 MiB fixed scratch from 10.5 MiB leaves 6.5 MiB free; 8.5 MiB pass buffer has
        //         single-counted deficit 2.0 MiB <= 3.75 MiB reclaimable (double-counting fixed scratch would
        //         report 6.0 MiB > 3.75 MiB and refuse) -> compresses ONLY dgpu1 and preserves 1024.
        ok = run_pass_owner_subcase("10e-5b", (10 * MiB) + (512ull << 10), 4 * MiB,
                                    (8 * MiB) + (512ull << 10), false, 1024, 1) && ok;
    }

    // 10f. Host buffer allocation failure inside ggml_gallocr_commit_buffers() WITH discrete GPU
    //      growth (and GPU post-alloc free < original request): exact buffer-failure propagation
    //      identifies the host buffer type and refuses WITHOUT compressing discrete GPU F16 KV.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        fake_fit_gpu dgpu("FakeHostFailGPU", GGML_BACKEND_DEVICE_TYPE_GPU, 64 * MiB, 256 * MiB);
        dgpu.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &dgpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10f: loaded tiny moe model on fake discrete GPU")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10f: created SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0,
                     "10f: dynamic Q8 KV armed and routed experts homed") && ok;
        if (!kv || homes_before == 0) { return false; }

        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10f: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10f: KV starts 100% uncompressed F16") && ok;

        // Let discrete GPU grow and succeed from 10 MiB free (leaving ~3 MiB < ~7 MiB request!),
        // while failing the CPU host compute buffer allocation (> 64 KiB).
        static ggml_backend_buffer_t (*s_orig_cpu_alloc)(ggml_backend_buffer_type_t, size_t) = nullptr;
        static size_t s_cpu_fail_above   = 0;
        static int    s_cpu_alloc_failed = 0;
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        struct cpu_alloc_guard {
            ggml_backend_buffer_type_t buft;
            ggml_backend_buffer_t (*orig)(ggml_backend_buffer_type_t, size_t);
            explicit cpu_alloc_guard(ggml_backend_buffer_type_t b, size_t cap) : buft(b), orig(b->iface.alloc_buffer) {
                s_orig_cpu_alloc   = orig;
                s_cpu_fail_above   = cap;
                s_cpu_alloc_failed = 0;
                buft->iface.alloc_buffer = [](ggml_backend_buffer_type_t bt, size_t sz) -> ggml_backend_buffer_t {
                    if (s_cpu_fail_above > 0 && sz > s_cpu_fail_above) {
                        ++s_cpu_alloc_failed;
                        return nullptr;
                    }
                    return s_orig_cpu_alloc(bt, sz);
                };
            }
            ~cpu_alloc_guard() {
                buft->iface.alloc_buffer = orig;
                s_cpu_fail_above = 0;
            }
        };

        {
            std::lock_guard<std::mutex> lk(dgpu.alloc_mtx);
            dgpu.free_vram            = 10 * MiB;
            dgpu.fail_alloc_over_free = true;
        }
        bool reserved_host_fail = true;
        {
            cpu_alloc_guard guard(cpu_buft, 64ull << 10);
            reserved_host_fail = ctx->reserve_graph_ubatch(1024, 16384);
        }
        {
            std::lock_guard<std::mutex> lk(dgpu.alloc_mtx);
            dgpu.fail_alloc_over_free = false;
            dgpu.free_vram            = 64 * MiB;
        }
        ok = require(s_cpu_alloc_failed > 0,
                     "10f: CPU host compute buffer allocation actually failed after GPU grew") && ok;
        ok = require(!reserved_host_fail,
                     "10f: host buffer failure cleanly refuses reserve_graph_ubatch(1024)") && ok;
        ok = require(kv->get_n_layers_quantized() == 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "10f: host failure with discrete GPU growth compressed ZERO GPU KV layers (q8 == 0)") && ok;
        ok = require(ehomes->held_bytes() == homes_before,
                     "10f: host failure evicted zero homed expert layers") && ok;
        ok = require(ctx->reserve_graph_ubatch(1024, 16384) && kv->get_n_layers_quantized() == 0,
                     "10f: once host allocation succeeds, ubatch=1024 succeeds with F16 KV intact") && ok;
    }

    // 10g. Unreadable host limit (take_room returns ssd::status::io, e.g. missing bounded cgroup
    //      memory.current) on a shared-memory GPU must preserve live F16 KV without quantizing,
    //      spilling, evicting homed experts, or retrying — both with refit_before_evict=true
    //      (ubatch=1024) and refit_before_evict=false (ubatch=512). Confirmed resource pressure
    //      (ssd::status::resource) still compresses shared-GPU F16 KV and retries cleanly.
    {
        host_fixture fixture(opts, /*unified=*/true);
        ok = fixture.ok && ok;
        constexpr size_t MiB = size_t(1) << 20;
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        take_room_status_guard api_guard(cpu_reg);

        fake_fit_gpu igpu("FakeUnreadableHostGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
        igpu.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10g: loaded tiny moe model on fake unified GPU")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10g: created SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0,
                     "10g: dynamic Q8 KV armed and routed experts homed") && ok;
        if (!kv || homes_before == 0) { return false; }

        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384),
                     "10g: opened prefill phase for 16384 cells") && ok;
        ok = require(kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10g: KV starts 100% uncompressed F16") && ok;

        // 10g-1: status::io under refit_before_evict=true (ubatch=1024).
        take_room_status_guard::s_status      = ssd::status::io;
        take_room_status_guard::s_countdown   = -1;
        take_room_status_guard::s_intercepted = 0;
        take_room_status_guard::s_active      = true;
        const bool reserved_io_1024 = ctx->reserve_graph_ubatch(1024, 16384);
        take_room_status_guard::s_active = false;
        ok = require(!reserved_io_1024 && take_room_status_guard::s_intercepted == 1,
                     "10g: unreadable host limit (status::io) failed once without retry at ubatch=1024") && ok;
        ok = require(kv->get_n_layers_quantized() == 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing() && ehomes->held_bytes() == homes_before,
                     "10g: status::io at ubatch=1024 left F16 KV and homed experts 100% intact") && ok;

        // 10g-2: status::io under refit_before_evict=false (ubatch=512).
        take_room_status_guard::s_status      = ssd::status::io;
        take_room_status_guard::s_countdown   = -1;
        take_room_status_guard::s_intercepted = 0;
        take_room_status_guard::s_active      = true;
        const bool reserved_io_512 = ctx->reserve_graph_ubatch(512, 16384);
        take_room_status_guard::s_active = false;
        ok = require(!reserved_io_512 && take_room_status_guard::s_intercepted == 1,
                     "10g: unreadable host limit (status::io) failed once without retry at ubatch=512") && ok;
        ok = require(kv->get_n_layers_quantized() == 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing() && ehomes->held_bytes() == homes_before,
                     "10g: status::io at ubatch=512 did not quantize/spill KV or evict homed experts") && ok;

        // 10g-3: Confirmed status::resource with insufficient savings (96 MiB > 7.5 MiB reclaimable)
        //        or unknown deficit (0) must NOT convert F16 KV.
        take_room_status_guard::s_status      = ssd::status::resource;
        take_room_status_guard::s_deficit     = 96 * MiB;
        take_room_status_guard::s_countdown   = -1;
        take_room_status_guard::s_intercepted = 0;
        take_room_status_guard::s_active      = true;
        const bool reserved_unrec = ctx->reserve_graph_ubatch(1024, 16384);
        take_room_status_guard::s_active = false;
        ok = require(!reserved_unrec && take_room_status_guard::s_intercepted == 1 &&
                     kv->get_n_layers_quantized() == 0 && ehomes->held_bytes() == homes_before,
                     "10g-3: unrecoverable host resource shortage (96 MiB > 7.5 MiB) preserved 100% F16 KV") && ok;

        // 10g-4: Confirmed status::resource with recoverable measured shortage (2 MiB <= 7.5 MiB)
        //        DOES compress 1 shared-GPU F16 KV layer and retry cleanly.
        take_room_status_guard::s_status      = ssd::status::resource;
        take_room_status_guard::s_deficit     = 2 * MiB;
        take_room_status_guard::s_countdown   = 1;
        take_room_status_guard::s_intercepted = 0;
        take_room_status_guard::s_active      = true;
        const bool reserved_res = ctx->reserve_graph_ubatch(1024, 16384);
        take_room_status_guard::s_active = false;
        ok = require(reserved_res && take_room_status_guard::s_intercepted == 1 &&
                     kv->get_n_layers_quantized() == 1 && ehomes->held_bytes() == homes_before,
                     "10g-4: recoverable host resource shortage (2 MiB <= 7.5 MiB) compressed 1 shared KV layer and succeeded") && ok;
        if (!reserved_res) {
            (void) ctx->reserve_graph_ubatch(16, 16384);
        }
    }

    return ok;
}

// Test 10h: Partially resident MoE trunk with context-sized configured maximum (32768) and a
//   short 557-token prompt on a shared-memory GPU:
//   - 10h-1: Soft KV quota prices the actual 557-token pass (not 32768), keeping grow_cells(16384)
//     (16 MiB F16) in lossless F16. When live free VRAM falls below reserved runtime headroom so
//     the full shortfall (graph_growth + keep - free = ~9.45 MiB) exceeds all reclaimable KV
//     (7.5 MiB) — even though `graph_growth - avail` (~3.45 MiB) alone looks smaller than 7.5 MiB —
//     futile KV conversion is skipped across both reservation and refit probes, 0 layers quantize,
//     and the batch still reaches the 512-token fallback cleanly.
//   - 10h-2: When the full shortfall (~1.95 MiB) IS within reclaimable KV (7.5 MiB), targeted
//     compression runs in-place and preserves the full 557-token batch with zero expert evictions.
bool test_partial_residency_short_prompt_shortfall(const std::filesystem::path & directory) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    // 192 experts -> ~20.25 MiB/layer (~81 MiB across 4 layers). On an 84 MiB free / 128 MiB total
    // shared-memory GPU (rt_headroom = safety = 8 MiB), hold_expert_layers() natively holds 2 of 4
    // trunk routed layers (~40.5 MiB), leaving 2 unheld trunk layers (partial residency) with no
    // explicit vram.budget override.
    const auto partial_path = directory / "tiny-moe-partial.gguf";
    if (!write_tiny_moe_gguf(partial_path, /*n_expert=*/192)) {
        return false;
    }

    std::string escaped;
    for (char c : partial_path.string()) {
        if (c == '\\' || c == '"') { escaped.push_back('\\'); }
        escaped.push_back(c);
    }
    const std::string expert_src = "[\"" + escaped + "\"]";
    const llama_ssd_override ovs[] = {
        { "expert.source", expert_src.c_str() },
    };
    char err[256] = {};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, ovs, 1, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    if (!require(bool(opts), "10h: created partial-residency SSD options")) { return false; }
    host_fixture fixture(opts.get(), /*unified=*/true);
    ok = fixture.ok && ok;

    auto get_kv = [](llama_context * ctx) -> llama_kv_cache * {
        auto * mem = ctx->get_memory();
        if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) { return kv; }
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) { return hyb->get_mem_attn(); }
        return nullptr;
    };

    // 10h-1: Short 557-token prompt with context-sized max (32768) and unrecoverable full shortfall.
    {
        fake_fit_gpu igpu("FakePartialUnrecoverableGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 84 * MiB, 128 * MiB);
        igpu.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(partial_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10h-1: loaded partial-fit tiny moe model")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 32768;
        cp.n_ubatch        = 32768;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts.get();

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10h-1: created context-sized partial-residency SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        ok = require(llama_n_ctx(ctx.get()) == 32768 && ehomes != nullptr &&
                     ehomes->total_layers_before(4) == 4 &&
                     ehomes->held_layers_before(4) == 2 && ehomes->held_bytes() > 38 * MiB,
                     "10h-1: partial residency holds 2/4 trunk routed layers with n_ctx=32768") && ok;
        if (!require(kv != nullptr && kv->get_can_dynamic_q8(), "10h-1: dynamic Q8 KV armed")) { return false; }

        constexpr int n_prompt = 557;
        ok = require(llama_ssd_prefill_phase(ctx.get(), true, n_prompt, n_prompt) &&
                     llama_n_ubatch(ctx.get()) == uint32_t(n_prompt) &&
                     kv->get_n_layers_quantized() == 0,
                     "10h-1: short 557-token pass admitted in F16 despite 32768 configured max") && ok;
        // Growing from 8192 -> 16384 cells (16 MiB F16) must stay 100% F16 because soft_q8_limit
        // prices the actual 557-token pass (~1.7 MiB -> soft ~16.6 MiB) rather than the 32768-token
        // configured maximum (~96 MiB -> soft = 0).
        ok = require(kv->grow_cells(16384) && kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "10h-1: growing to 16 MiB F16 KV stays lossless F16 under actual-pass soft quota") && ok;
        const size_t reclaimable = ctx->get_memory()->reclaimable_device_f16_bytes(&igpu.device);
        const size_t expected_reclaimable = 2 * (512 - 272) * size_t(kv->get_size()) - (16ull << 10); // 7.5 MiB - 16 KiB rot
        ok = require(reclaimable == expected_reclaimable,
                     "10h-1: reclaimable_device_f16_bytes reports exact net savings (7.5 MiB - 16 KiB rot)") && ok;

        // Place free VRAM at 2.0 MiB (< rt_headroom = 8 MiB):
        //   - 557-token graph growth (~3.45 MiB) + 8 MiB keep - 2.0 MiB free = ~9.45 MiB > 7.5 MiB reclaimable!
        //     (Ignoring keep - free would look like 3.45 MiB <= 7.5 MiB and falsely quantize!)
        //   - 512-token fallback (~3.17 MiB) has ~9.17 MiB shortfall > 7.5 MiB reclaimable; evicting 1 homed
        //     expert layer (+20.25 MiB -> 22.25 MiB free, 14.25 MiB avail >= 3.17 MiB) fits 512 cleanly in F16.
        {
            std::lock_guard<std::mutex> lk(igpu.alloc_mtx);
            igpu.free_vram = 2 * MiB;
        }

        std::vector<llama_token> tokens(n_prompt, 1);
        llama_batch batch = llama_batch_get_one(tokens.data(), n_prompt);
        const int rc = llama_decode(ctx.get(), batch);
        llama_synchronize(ctx.get());
        const uint32_t fallback = llama_n_ubatch(ctx.get());
        ok = require(rc == 0 && fallback == 512 &&
                     llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == n_prompt - 1,
                     "10h-1: unrecoverable 557-token pass refitted to 512 fallback and evaluated all 557 tokens") && ok;
        ok = require(kv->get_n_layers_quantized() == 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "10h-1: futile conversion skipped across reservation and refit probes (0/2 layers quantized)") && ok;
    }

    // 10h-2: Recoverable shortfall (<= 7.5 MiB reclaimable) preserves the full 557-token batch
    //        with zero homed expert evictions.
    {
        fake_fit_gpu igpu("FakePartialRecoverableGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 84 * MiB, 128 * MiB);
        igpu.track_allocations = true;

        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(partial_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "10h-2: loaded partial-fit tiny moe model")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 32768;
        cp.n_ubatch        = 32768;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts.get();

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "10h-2: created partial-residency SSD MoE context")) { return false; }

        auto * kv = get_kv(ctx.get());
        const auto * ehomes = model->expert_homes();
        const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
        ok = require(ehomes != nullptr && ehomes->held_layers_before(4) == 2 && homes_before > 38 * MiB,
                     "10h-2: partial residency holds 2/4 trunk routed layers") && ok;
        if (!require(kv != nullptr && kv->get_can_dynamic_q8(), "10h-2: dynamic Q8 KV armed")) { return false; }

        constexpr int n_prompt = 557;
        ok = require(llama_ssd_prefill_begin_batch(ctx.get(), n_prompt, n_prompt, n_prompt) == uint32_t(n_prompt) &&
                     kv->grow_cells(16384) && kv->get_n_layers_quantized() == 0,
                     "10h-2: 16 MiB F16 KV starts 100% uncompressed for 557-token pass") && ok;

        // Free VRAM = 9.5 MiB -> avail = 1.5 MiB, growth ~3.45 MiB -> full shortfall ~1.95 MiB <= 7.5 MiB reclaimable!
        {
            std::lock_guard<std::mutex> lk(igpu.alloc_mtx);
            igpu.free_vram = (9 * MiB) + (512ull << 10);
        }

        std::vector<llama_token> tokens(n_prompt, 1);
        llama_batch batch = llama_batch_get_one(tokens.data(), n_prompt);
        const int rc = llama_decode(ctx.get(), batch);
        llama_synchronize(ctx.get());
        ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == uint32_t(n_prompt),
                     "10h-2: recoverable shortfall preserved the full 557-token batch without refit") && ok;
        ok = require(kv->get_n_layers_quantized() > 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "10h-2: recoverable shortfall compressed F16 KV in-place to RESIDENT Q8_0") && ok;
        ok = require(ehomes->held_bytes() == homes_before,
                     "10h-2: zero homed expert layers evicted on recoverable batch") && ok;
    }

    return ok;
}

// Test 10i & 10j: Propagated cause and full deficit gating on CPU workspace (reserve_workspace)
//   and backend scratch (ggml_backend_i::graph_reserve) paths:
//   - 10i: CPU workspace refusal on a partial-residency unified GPU where host->measure(0) reports
//          zero shortage once the refused workspace is gone. Insufficient savings (96 MiB > 7.5 MiB),
//          unknown deficit (has_deficit=false), and non-resource errors (status::io) must retain
//          100% F16 across refit (1024 -> 512), while a recoverable deficit (3 MiB <= 7.5 MiB)
//          compresses in-place and preserves the full 1024-token batch with zero expert evictions.
//   - 10j: Backend scratch refusal across two discrete GPUs: unknown scratch deficit (both missing
//          get_last_reserve_failure proc and has_deficit=false), known scratch deficit with
//          insufficient savings (12 MiB vs 4.5 MiB free -> 7.5 MiB > 3.75 MiB), non-memory failure
//          (is_memory_pressure=false), and two-reserve admission (24 MiB reserve > context's own
//          reserve) must retain 100% F16 across refit (1024 -> 512), while recoverable deficits
//          compress ONLY the failing GPU and preserve 1024.
bool test_workspace_and_scratch_shortfall_gating(
        const std::filesystem::path & moe_path,
        const std::filesystem::path & directory,
        const llama_ssd_options * opts) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    auto get_kv = [](llama_context * ctx) -> llama_kv_cache * {
        auto * mem = ctx->get_memory();
        if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) { return kv; }
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) { return hyb->get_mem_attn(); }
        return nullptr;
    };

    // 10i: CPU workspace shortfall gating on partial-residency unified GPU.
    {
        host_fixture fixture(opts, /*unified=*/true);
        ok = fixture.ok && ok;
        const auto partial_path = directory / "tiny-moe-partial.gguf";
        if (!std::filesystem::exists(partial_path)) {
            write_tiny_moe_gguf(partial_path, /*n_expert=*/192);
        }
        std::string escaped;
        for (char c : partial_path.string()) {
            if (c == '\\' || c == '"') { escaped.push_back('\\'); }
            escaped.push_back(c);
        }
        const std::string expert_src = "[\"" + escaped + "\"]";
        const llama_ssd_override ovs[] = {
            { "expert.source", expert_src.c_str() },
        };
        char err[256] = {};
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> partial_opts(
            llama_ssd_options_create(nullptr, ovs, 1, nullptr, err, sizeof(err)),
            llama_ssd_options_free);
        if (!require(bool(partial_opts), "10i: created partial-residency SSD options")) { return false; }

        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        take_room_status_guard api_guard(cpu_reg);

        // Helper: create a clean partial-residency context (2/4 trunk layers homed, 2 on cpu_sink)
        // with 16 MiB (7.5 MiB reclaimable) uncompressed F16 KV.
        auto run_ws_subcase = [&](const char * tag,
                                  const ssd_reserve_failure & ws_fail,
                                  bool credit_freed_kv,
                                  uint32_t expected_ubatch,
                                  uint32_t expected_q8_layers) -> bool {
            fake_fit_gpu igpu(std::string("FakeWorkspaceGPU_") + tag,
                              GGML_BACKEND_DEVICE_TYPE_IGPU, 84 * MiB, 128 * MiB);
            igpu.track_allocations = true;

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
            mp.devices       = devs;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(partial_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded partial-fit tiny moe model").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = partial_opts.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created partial-residency SSD MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            const auto * ehomes = model->expert_homes();
            const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() &&
                         ehomes != nullptr && ehomes->held_layers_before(4) == 2 && homes_before > 38 * MiB,
                         (std::string(tag) + ": dynamic Q8 KV armed with 2/4 trunk layers homed").c_str())) {
                return false;
            }
            if (!require(llama_ssd_prefill_phase(ctx.get(), true, 1024, 1024) &&
                         kv->grow_cells(16384) && kv->get_size() >= 16384 &&
                         kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared 16 MiB (7.5 MiB reclaimable) F16 KV").c_str())) {
                return false;
            }

            take_room_status_guard::s_ws_min_tokens   = 512;
            take_room_status_guard::s_ws_fail         = ws_fail;
            take_room_status_guard::s_ws_credit_ctx   = credit_freed_kv ? ctx.get() : nullptr;
            take_room_status_guard::s_ws_credit_dev   = credit_freed_kv ? &igpu.device : nullptr;
            take_room_status_guard::s_ws_reclaim_base = credit_freed_kv
                ? ctx->get_memory()->reclaimable_device_f16_bytes(&igpu.device)
                : 0;
            take_room_status_guard::s_ws_intercepted  = 0;
            take_room_status_guard::s_ws_active       = true;
            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            const int rc = llama_decode(ctx.get(), batch);
            llama_synchronize(ctx.get());
            take_room_status_guard::s_ws_active     = false;
            take_room_status_guard::s_ws_credit_ctx = nullptr;
            take_room_status_guard::s_ws_credit_dev = nullptr;

            bool sub_ok = true;
            sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                             llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023 &&
                             take_room_status_guard::s_ws_intercepted > 0,
                             (std::string(tag) + ": decoded all 1024 tokens at expected ubatch after workspace refusal").c_str()) && sub_ok;
            sub_ok = require(kv->get_n_layers_quantized() == expected_q8_layers &&
                             kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                             !kv->has_ssd_backing() && ehomes->held_bytes() == homes_before,
                             (std::string(tag) + ": matched expected KV quantization count with zero expert evictions").c_str()) && sub_ok;
            return sub_ok;
        };

        // 10i-1: Insufficient savings (96 MiB deficit > 7.5 MiB reclaimable while host->measure(0) == 0).
        ok = run_ws_subcase("10i-1", { SSD_RESERVE_FAIL_RESOURCE, true, 96 * MiB, true }, false, 512, 0) && ok;
        // 10i-2a: Unknown workspace deficit (has_deficit=false, e.g. std::bad_alloc / missing measurement).
        ok = run_ws_subcase("10i-2a", { SSD_RESERVE_FAIL_RESOURCE, false, 0, true }, false, 512, 0) && ok;
        // 10i-2b: Non-resource workspace failure (SSD_RESERVE_FAIL_OTHER, e.g. unreadable cgroup usage).
        ok = run_ws_subcase("10i-2b", { SSD_RESERVE_FAIL_OTHER, false, 0, true }, false, 512, 0) && ok;
        // 10i-3: Recoverable workspace deficit (3 MiB <= 7.5 MiB reclaimable) preserves full 1024 batch.
        ok = run_ws_subcase("10i-3", { SSD_RESERVE_FAIL_RESOURCE, true, 3 * MiB, true }, true, 1024, 1) && ok;

        // 10i-4: Zero homed expert layers (e.g. unified-memory GPU with held_expert_bytes == 0)
        //        plus spill-capable resident KV layers: an oversized prompt workspace refusal
        //        (ubatch = 1024 > 512) must refit ubatch to 512 directly instead of spilling
        //        resident KV layers to SSD during reserve_with_recovery().
        {
            std::string spill_dir_escaped;
            for (char c : directory.string()) {
                if (c == '\\' || c == '"') { spill_dir_escaped.push_back('\\'); }
                spill_dir_escaped.push_back(c);
            }
            const std::string spill_dir_json = "[\"" + spill_dir_escaped + "\"]";
            const llama_ssd_override zero_home_ovs[] = {
                { "expert.source",      expert_src.c_str() },
                { "vram.budget",        "0" },
                { "kv.spill_directory", spill_dir_json.c_str() },
            };
            char zerr[256] = {};
            std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> zero_home_opts(
                llama_ssd_options_create(nullptr, zero_home_ovs, 3, nullptr, zerr, sizeof(zerr)),
                llama_ssd_options_free);
            if (!require(bool(zero_home_opts), "10i-4: created zero-home SSD options with spill directory")) {
                ok = false;
            } else {
                fake_fit_gpu igpu("FakeWorkspaceGPU_10i-4", GGML_BACKEND_DEVICE_TYPE_IGPU, 84 * MiB, 128 * MiB);
                igpu.track_allocations = true;

                llama_model_params mp = llama_model_default_params();
                ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
                mp.devices       = devs;
                mp.n_gpu_layers  = 999;
                mp.defer_experts = true;
                std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                    llama_model_load_from_file(partial_path.string().c_str(), mp), llama_model_free);
                if (!require(bool(model), "10i-4: loaded partial-fit tiny moe model")) {
                    ok = false;
                } else {
                    llama_context_params cp = llama_context_default_params();
                    cp.n_ctx           = 0;
                    cp.n_batch         = 1024;
                    cp.n_ubatch        = 1024;
                    cp.type_k          = GGML_TYPE_F16;
                    cp.type_v          = GGML_TYPE_F16;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp.n_threads       = 1;
                    cp.n_threads_batch = 1;
                    cp.ssd_options     = zero_home_opts.get();

                    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                        llama_init_from_model(model.get(), cp), llama_free);
                    auto * kv = ctx ? get_kv(ctx.get()) : nullptr;
                    const auto * ehomes = model->expert_homes();
                    const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
                    if (!require(ctx && kv && homes_before == 0 &&
                                 llama_ssd_prefill_phase(ctx.get(), true, 1024, 1024) &&
                                 kv->grow_cells(16384) && kv->get_size() >= 16384 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                                 !kv->has_ssd_backing(),
                                 "10i-4: prepared 0 homed expert layers with 2 resident spill-capable KV layers")) {
                        ok = false;
                    } else {
                        take_room_status_guard::s_ws_min_tokens   = 512;
                        take_room_status_guard::s_ws_fail         = { SSD_RESERVE_FAIL_RESOURCE, true, 96 * MiB, true };
                        take_room_status_guard::s_ws_credit_ctx   = nullptr;
                        take_room_status_guard::s_ws_credit_dev   = nullptr;
                        take_room_status_guard::s_ws_reclaim_base = 0;
                        take_room_status_guard::s_ws_intercepted  = 0;
                        take_room_status_guard::s_ws_active       = true;

                        std::vector<llama_token> tokens(1024, 1);
                        llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
                        const int rc = llama_decode(ctx.get(), batch);
                        llama_synchronize(ctx.get());
                        take_room_status_guard::s_ws_active = false;

                        ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == 512 &&
                                     llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023 &&
                                     take_room_status_guard::s_ws_intercepted > 0,
                                     "10i-4: refitted ubatch 1024 -> 512 cleanly when held_expert_bytes == 0") && ok;
                        ok = require(kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 0 &&
                                     !kv->has_ssd_backing(),
                                     "10i-4: zero resident KV layers spilled during refittable >512 workspace refusal") && ok;
                    }
                }
            }
        }

        // 10i-5: Multi-batch prompt inside a single llama_ssd_prefill_phase(true) (such as a
        //        multimodal prompt decoding an image chunk followed by a larger text chunk in the
        //        same tick without re-entering llama_ssd_prefill_phase): batch 1 clears
        //        cpu_prefill_reserve_pending, and batch 2 MUST re-arm pass reservation so
        //        reserve_workspace/reserve_pass runs and triggers prefill_refit() on OOM.
        {
            fake_fit_gpu igpu("FakeWorkspaceGPU_10i-5", GGML_BACKEND_DEVICE_TYPE_IGPU, 84 * MiB, 128 * MiB);
            igpu.track_allocations = true;

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
            mp.devices       = devs;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(partial_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), "10i-5: loaded partial-fit tiny moe model")) {
                ok = false;
            } else {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx           = 0;
                cp.n_batch         = 1024;
                cp.n_ubatch        = 1024;
                cp.type_k          = GGML_TYPE_F16;
                cp.type_v          = GGML_TYPE_F16;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.n_threads       = 1;
                cp.n_threads_batch = 1;
                cp.ssd_options     = partial_opts.get();

                std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(model.get(), cp), llama_free);
                auto * kv = ctx ? get_kv(ctx.get()) : nullptr;
                if (!require(ctx && kv && llama_ssd_prefill_phase(ctx.get(), true, 1024, 1024) &&
                             kv->grow_cells(16384),
                             "10i-5: opened single prefill phase for multi-batch prompt")) {
                    ok = false;
                } else {
                    // Batch 1 (smaller chunk, e.g. image): succeeds and disarms cpu_prefill_reserve_pending.
                    std::vector<llama_token> batch1_tokens(64, 1);
                    llama_batch batch1 = llama_batch_get_one(batch1_tokens.data(), int32_t(batch1_tokens.size()));
                    const int rc1 = llama_decode(ctx.get(), batch1);
                    llama_synchronize(ctx.get());
                    ok = require(rc1 == 0 && llama_n_ubatch(ctx.get()) == 1024 &&
                                 llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 63,
                                 "10i-5: first prompt batch decoded cleanly") && ok;

                    // Batch 2 (larger trailing text chunk) WITHOUT calling llama_ssd_prefill_phase again:
                    // refuse pass workspace above 256 tokens; batch 2 must re-arm pass reservation and
                    // refit ubatch from 1024 -> 256 instead of skipping reserve_pass/reserve_workspace.
                    take_room_status_guard::s_ws_min_tokens   = 256;
                    take_room_status_guard::s_ws_fail         = { SSD_RESERVE_FAIL_RESOURCE, true, 96 * MiB, true };
                    take_room_status_guard::s_ws_credit_ctx   = nullptr;
                    take_room_status_guard::s_ws_credit_dev   = nullptr;
                    take_room_status_guard::s_ws_reclaim_base = 0;
                    take_room_status_guard::s_ws_intercepted  = 0;
                    take_room_status_guard::s_ws_active       = true;

                    std::vector<llama_token> batch2_tokens(512, 1);
                    llama_batch batch2 = llama_batch_get_one(batch2_tokens.data(), int32_t(batch2_tokens.size()));
                    const int rc2 = llama_decode(ctx.get(), batch2);
                    llama_synchronize(ctx.get());
                    take_room_status_guard::s_ws_active = false;

                    ok = require(rc2 == 0 && take_room_status_guard::s_ws_intercepted > 0 &&
                                 llama_n_ubatch(ctx.get()) == 256 &&
                                 llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 575,
                                 "10i-5: second prompt batch re-armed pass reserve and refitted ubatch 1024 -> 256") && ok;

                    // 10i-6: Non-causal batch inside the same prefill phase must still re-arm pass reserve
                    //        and NEVER shrink n_ubatch below its token count.
                    llama_set_causal_attn(ctx.get(), false);
                    take_room_status_guard::s_ws_min_tokens  = 128;
                    take_room_status_guard::s_ws_intercepted = 0;
                    take_room_status_guard::s_ws_active      = true;

                    std::vector<llama_token> nc_tokens(256, 1);
                    llama_batch nc_batch = llama_batch_get_one(nc_tokens.data(), int32_t(nc_tokens.size()));
                    const int rc_nc = llama_decode(ctx.get(), nc_batch);
                    take_room_status_guard::s_ws_active = false;
                    llama_set_causal_attn(ctx.get(), true);

                    ok = require(rc_nc < 0 && take_room_status_guard::s_ws_intercepted > 0 &&
                                 llama_n_ubatch(ctx.get()) >= 256,
                                 "10i-6: non-causal batch re-armed pass reserve without shrinking n_ubatch below n_tokens") && ok;
                }
            }
        }
    }

    // 10j: Backend scratch refusal across two discrete GPUs (clean context per subcase).
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        auto run_scratch_subcase = [&](const char * tag,
                                       bool report_last_failure,
                                       bool fail_unknown_size,
                                       bool fail_non_memory,
                                       size_t admission_reserve,
                                       size_t init_free_vram,
                                       size_t scratch_req_bytes,
                                       uint32_t expected_ubatch,
                                       uint32_t expected_q8_layers) -> bool {
            fake_fit_gpu dgpu0(std::string("FakeScratchGPU0_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
            fake_fit_gpu dgpu1(std::string("FakeScratchGPU1_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU,  64 * MiB, 1024 * MiB);
            dgpu0.track_allocations           = true;
            dgpu1.track_allocations           = true;
            dgpu1.enable_scratch_reserve      = true;
            dgpu1.scratch_report_last_failure = report_last_failure;

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
            const float split[2] = { 0.5f, 0.5f };
            mp.devices       = devs;
            mp.tensor_split  = split;
            mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded 2-GPU tiny moe model").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created 2-GPU SSD MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            const auto * ehomes = model->expert_homes();
            const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0 &&
                         model->dev_layer(1) == &dgpu0.device && model->dev_layer(3) == &dgpu1.device &&
                         llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384) &&
                         kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared 16384-cell F16 KV across dgpu0 (1) and dgpu1 (3)").c_str())) {
                return false;
            }

            {
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu1.free_vram                 = init_free_vram;
                dgpu1.admission_reserve_bytes   = admission_reserve;
                dgpu1.scratch_required_bytes    = scratch_req_bytes;
                dgpu1.scratch_fail_unknown_size = fail_unknown_size;
                dgpu1.scratch_fail_non_memory   = fail_non_memory;
                dgpu1.scratch_reserve_calls     = 0;
            }
            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            const int rc = llama_decode(ctx.get(), batch);
            llama_synchronize(ctx.get());

            bool sub_ok = true;
            sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                             llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023 &&
                             dgpu1.scratch_reserve_calls > 0,
                             (std::string(tag) + ": decoded all 1024 tokens at expected ubatch after scratch refusal").c_str()) && sub_ok;
            sub_ok = require(!kv->is_layer_quantized(1) &&
                             kv->get_n_layers_quantized() == expected_q8_layers &&
                             (expected_q8_layers == 0 || kv->is_layer_quantized(3)) &&
                             ehomes->held_bytes() == homes_before,
                             (std::string(tag) + ": matched expected per-GPU KV quantization with zero expert evictions").c_str()) && sub_ok;
            return sub_ok;
        };

        // 10j-1a: Unknown scratch deficit (omitted get_last_reserve_failure proc): even though the
        //         actual shortfall (~3.0 MiB <= 3.75 MiB) would fit if measured, missing deficit must NOT
        //         speculatively convert KV (0/2 quantized through refit to 512).
        ok = run_scratch_subcase("10j-1a", /*report=*/false, /*unknown=*/false, /*non_mem=*/false, 0,
                                 (9 * MiB) + (512ull << 10), (6 * MiB) + (512ull << 10), 512, 0) && ok;
        // 10j-1b: Unknown scratch deficit (has_deficit=false, e.g. cuBLAS handle OOM) -> 0/2 quantized through refit.
        ok = run_scratch_subcase("10j-1b", /*report=*/true, /*unknown=*/true, /*non_mem=*/false, 0,
                                 (9 * MiB) + (512ull << 10), (6 * MiB) + (512ull << 10), 512, 0) && ok;
        // 10j-2: Known scratch deficit with insufficient savings (~4.5 MiB free after 6.04 MiB compute buffer,
        //        12 MiB scratch -> ~7.5 MiB shortfall > 3.75 MiB reclaimable on dgpu1) -> 0/2 quantized through refit.
        ok = run_scratch_subcase("10j-2", /*report=*/true, /*unknown=*/false, /*non_mem=*/false, 0,
                                 (10 * MiB) + (512ull << 10), 12 * MiB, 512, 0) && ok;
        // 10j-3: Non-memory scratch failure (is_memory_pressure=false, e.g. VMM cap) -> 0/2 quantized through refit.
        ok = run_scratch_subcase("10j-3", /*report=*/true, /*unknown=*/false, /*non_mem=*/true, 0,
                                 (10 * MiB) + (512ull << 10), (6 * MiB) + (512ull << 10), 512, 0) && ok;
        // 10j-4: Recoverable known scratch deficit (~4.5 MiB free after 6.04 MiB compute buffer,
        //        6.5 MiB scratch -> ~2.0 MiB shortfall <= 3.75 MiB reclaimable on dgpu1): compresses ONLY dgpu1
        //        (layer 3 -> +3.75 MiB -> ~8.25 MiB >= 6.5 MiB), preserves full 1024 batch, keeps dgpu0 F16.
        ok = run_scratch_subcase("10j-4", /*report=*/true, /*unknown=*/false, /*non_mem=*/false, 0,
                                 (10 * MiB) + (512ull << 10), (6 * MiB) + (512ull << 10), 1024, 1) && ok;
        // 10j-5: Two-reserve scratch admission (device reserve 24 MiB > context's own 0 reserve; ~22 MiB free
        //        after 6.04 MiB compute buffer >> 7 MiB scratch so raw-free would compute 0, while actual
        //        admission deficit is ~9 MiB > 3.75 MiB reclaimable) -> 0/2 quantized through refit to 512.
        ok = run_scratch_subcase("10j-5", /*report=*/true, /*unknown=*/false, /*non_mem=*/false, 24 * MiB,
                                 28 * MiB, 7 * MiB, 512, 0) && ok;
        // 10j-6: Recoverable two-reserve scratch admission (24 MiB reserve, ~29 MiB free after compute buffer,
        //        7 MiB scratch -> ~2 MiB admission deficit <= 3.75 MiB reclaimable) -> compresses ONLY dgpu1
        //        and preserves full 1024 batch with dgpu0 staying F16.
        ok = run_scratch_subcase("10j-6", /*report=*/true, /*unknown=*/false, /*non_mem=*/false, 24 * MiB,
                                 35 * MiB, 7 * MiB, 1024, 1) && ok;
    }

    return ok;
}

// Test 10k, 10l, 10m:
//   - F8:  Vulkan heap overage + attainable gather-enabled pass input sequence
//   - F11: Vulkan OOM reclaimer callback request contract (partly free heap + low watermark)
//   - F10: VMM-rounded & reallocated backend sizing + one-time rotation storage pool delta
//   - F12: Strict over-budget replacement admission feasibility before destructive conversion
bool test_vulkan_admission_and_vmm_rounding(
        const std::filesystem::path & moe_path,
        const std::filesystem::path & directory,
        const llama_ssd_options * opts) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t KiB = size_t(1) << 10;

    // Direct production helper checks (exact counterexamples from F8 & F11):
    // 1. Vulkan heap overage: usage = budget + 32 MiB, need = 16 MiB -> 48 MiB (not clamped 16 MiB).
    ok = require(ssd::gpu::vk_heap_budget_deficit(1024 * MiB, 1056 * MiB, 16 * MiB) == 48 * MiB &&
                 ssd::gpu::vk_heap_budget_deficit(1024 * MiB, 1014 * MiB, 16 * MiB) == 6 * MiB &&
                 ssd::gpu::vk_heap_budget_deficit(1024 * MiB, 1004 * MiB, 16 * MiB) == 0,
                 "10k-unit: vk_heap_budget_deficit preserves full heap overage") && ok;

    // 2. F11: Vulkan OOM reclaimer request contract on a partly free heap with low watermark enabled.
    //    384 MiB free (budget 1024 MiB, usage 640 MiB), 512 MiB request, 256 MiB low watermark,
    //    128 MiB blocks: callback receives 512 MiB request (not 128 MiB deficit), computes
    //    shortfall = 512 + 256 - 384 = 384 MiB -> reclaims 3 blocks (384 MiB), preserving 256 MiB
    //    watermark after 512 MiB admission, while pre-reclaim deficit stays 128 MiB.
    {
        const size_t deficit_part = ssd::gpu::vk_heap_budget_deficit(1024 * MiB, 640 * MiB, 512 * MiB);
        const size_t reclaim_req  = ssd::gpu::vk_reclaim_request_bytes(1024 * MiB, 640 * MiB, 512 * MiB);
        const size_t shortfall    = ssd::gpu::vk_reclaim_shortfall_bytes(reclaim_req, 384 * MiB, 256 * MiB);
        const size_t blocks       = (shortfall + 128 * MiB - 1) / (128 * MiB);
        const size_t free_after   = 384 * MiB + blocks * 128 * MiB - 512 * MiB;
        ok = require(deficit_part == 128 * MiB && reclaim_req == 512 * MiB &&
                     shortfall == 384 * MiB && blocks == 3 && free_after == 256 * MiB,
                     "10k-reclaim: partly free heap passes request size and reclaims 3 blocks preserving watermark") && ok;
        // Over-budget heap (usage = budget + 32 MiB, free = 0, 16 MiB request, 256 MiB watermark):
        // passes full 48 MiB (overage + need) so reclaim clears overage, request, and watermark.
        const size_t over_req       = ssd::gpu::vk_reclaim_request_bytes(1024 * MiB, 1056 * MiB, 16 * MiB);
        const size_t over_shortfall = ssd::gpu::vk_reclaim_shortfall_bytes(over_req, 0, 256 * MiB);
        ok = require(over_req == 48 * MiB && over_shortfall == 304 * MiB,
                     "10k-reclaim: over-budget heap includes overage in reclaim request") && ok;

        // 2b. Headroom-aware proactive reclaim (Issue #804): allocation fits raw free VRAM
        //     (strict_deficit == 0) but would leave free VRAM below prefill headroom (384 MiB
        //     driver margin + vram.reserve_mib). vk_heap_reclaim_deficit triggers proactive
        //     reclaim while vk_heap_budget_deficit stays 0 so hard admission never falsely
        //     rejects when no elastic tier can free more blocks.
        const size_t strict_fit  = ssd::gpu::vk_heap_budget_deficit(16384 * MiB, 14984 * MiB, 1128 * MiB);
        const size_t reclaim_fit = ssd::gpu::vk_heap_reclaim_deficit(16384 * MiB, 14984 * MiB, 1128 * MiB, 1408 * MiB);
        const size_t req_fit     = ssd::gpu::vk_reclaim_request_bytes(16384 * MiB, 14984 * MiB, 1128 * MiB);
        const size_t sf_fit      = ssd::gpu::vk_reclaim_shortfall_bytes(req_fit, 1400 * MiB, 1408 * MiB);
        const size_t reclaim_ok  = ssd::gpu::vk_heap_reclaim_deficit(16384 * MiB, 13800 * MiB, 1128 * MiB, 1408 * MiB);
        const size_t reclaim_ov  = ssd::gpu::vk_heap_reclaim_deficit(1024 * MiB, 1056 * MiB, 16 * MiB, 384 * MiB);
        const size_t reclaim_sat = ssd::gpu::vk_heap_reclaim_deficit(1024 * MiB, 0, SIZE_MAX - 16, 64);
        ok = require(strict_fit == 0 && reclaim_fit == 1136 * MiB &&
                     req_fit == 1128 * MiB && sf_fit == 1136 * MiB &&
                     reclaim_ok == 0 && reclaim_ov == 432 * MiB &&
                     reclaim_sat == SIZE_MAX - 1024 * MiB,
                     "10k-reclaim: vk_heap_reclaim_deficit protects headroom without tightening strict deficit") && ok;

        // 2c. Lagged / budget-coupled VK_EXT_memory_budget accounting (F10, e.g. Linux RADV BO cache):
        //     - Accurate driver (usage drops, budget unchanged) -> 0 uncredited bytes.
        //     - Frozen telemetry (usage and budget both unchanged) -> full freed bytes credited.
        //     - Budget-coupled lag (usage and budget drop together, keeping free flat) -> coupled drop credited,
        //       dropping effective reclaim deficit to 0 once freed bytes cover the shortfall.
        //     - Genuine concurrent allocation in-process (usage rises or drops less than freed with flat budget)
        //       -> 0 uncredited bytes, so admission continues reclaiming for real new pressure.
        //     - External process pressure during budget-coupled lag (budget drops more than usage)
        //       -> credits only our own freed bytes while preserving the external deficit increase.
        const size_t uncred_accurate = ssd::gpu::vk_heap_uncredited_freed_bytes(
            32555 * MiB, 32028 * MiB, 32555 * MiB, 31824 * MiB, 204 * MiB);
        const size_t uncred_frozen = ssd::gpu::vk_heap_uncredited_freed_bytes(
            32555 * MiB, 32028 * MiB, 32555 * MiB, 32028 * MiB, 204 * MiB);
        const size_t uncred_radv = ssd::gpu::vk_heap_uncredited_freed_bytes(
            32555 * MiB, 32028 * MiB, 32351 * MiB, 31824 * MiB, 204 * MiB);
        const size_t uncred_partial = ssd::gpu::vk_heap_uncredited_freed_bytes(
            32555 * MiB, 32028 * MiB, 32247 * MiB, 31620 * MiB, 408 * MiB);
        const size_t uncred_concurrent = ssd::gpu::vk_heap_uncredited_freed_bytes(
            32555 * MiB, 32028 * MiB, 32555 * MiB, 32124 * MiB, 204 * MiB);
        const size_t uncred_external = ssd::gpu::vk_heap_uncredited_freed_bytes(
            32555 * MiB, 32028 * MiB, 32051 * MiB, 31824 * MiB, 204 * MiB);
        const uint64_t eff_radv_b = ssd::gpu::vk_heap_effective_budget(32351 * MiB, uncred_radv);
        const size_t eff_radv_def = ssd::gpu::vk_heap_reclaim_deficit(eff_radv_b, 31824 * MiB, 462 * MiB, 256 * MiB);
        const uint64_t eff_ext_b  = ssd::gpu::vk_heap_effective_budget(32051 * MiB, uncred_external);
        const size_t eff_ext_def  = ssd::gpu::vk_heap_reclaim_deficit(eff_ext_b, 31824 * MiB, 462 * MiB, 256 * MiB);
        ok = require(uncred_accurate == 0 &&
                     uncred_frozen == 204 * MiB &&
                     uncred_radv == 204 * MiB &&
                     uncred_partial == 308 * MiB &&
                     uncred_concurrent == 0 &&
                     uncred_external == 204 * MiB &&
                     eff_radv_def == 0 &&
                     eff_ext_def == 287 * MiB,
                     "10k-reclaim: vk_heap_uncredited_freed_bytes bounds lagged/coupled reclaim while preserving real pressure") && ok;

        // 2d. Reconciling uncredited bytes between calls:
        //     - Allocation satisfied from cached BOs (usage +77, budget +77, raw free flat at 65)
        //       retires 77 MiB of credit so effective free drops by exact 77 MiB.
        //     - Driver catch-up (raw free rises +200, usage unchanged) retires 200 MiB (no double-count).
        //     - Combined allocation (+77 from BO cache) + catch-up (+123 flushed) retires 200 MiB.
        //     - Direct kernel allocation (usage +77, budget flat, raw free drops -77) retires 0 credit.
        const size_t rec_bo_alloc = ssd::gpu::vk_heap_reconcile_uncredited_bytes(
            32351 * MiB, 32286 * MiB, 32428 * MiB, 32363 * MiB, 204 * MiB);
        const size_t rec_catchup = ssd::gpu::vk_heap_reconcile_uncredited_bytes(
            1000 * MiB, 900 * MiB, 1200 * MiB, 900 * MiB, 500 * MiB);
        const size_t rec_both = ssd::gpu::vk_heap_reconcile_uncredited_bytes(
            1000 * MiB, 900 * MiB, 1200 * MiB, 977 * MiB, 500 * MiB);
        const size_t rec_kernel = ssd::gpu::vk_heap_reconcile_uncredited_bytes(
            1000 * MiB, 900 * MiB, 1000 * MiB, 977 * MiB, 500 * MiB);
        ok = require(rec_bo_alloc == 127 * MiB &&
                     rec_catchup == 300 * MiB &&
                     rec_both == 300 * MiB &&
                     rec_kernel == 500 * MiB,
                     "10k-reclaim: vk_heap_reconcile_uncredited_bytes tracks BO-cache reuse and catch-up accurately") && ok;

        // 2e. Settling asynchronous driver/kernel BO unmaps (e.g. AMDGPU/RADV delayed delete):
        //     - Fast path (0 uncredited or raw free already covers need + headroom): 0 sleeps/queries.
        //     - Delayed release: polls until raw free rises to cover need + headroom and retires credit.
        //     - Concurrent external allocation (10 MiB): stops as soon as raw free covers need + headroom
        //       instead of burning remaining polls waiting on unrelated external usage.
        //     - Frozen telemetry: caps at max_polls and preserves uncredited bytes.
        //     - Full credit retired while raw free still short (external pressure): stops immediately
        //       once remaining credit hits 0 so caller can reclaim again.
        {
            uint64_t b = 32566 * MiB, u = 31800 * MiB; // raw free = 766 MiB >= 248 + 256
            size_t polls = 99, sleeps = 0, queries = 0;
            const size_t rem_fast = ssd::gpu::vk_settle_uncredited_reclaim(
                b, u, 248 * MiB, 256 * MiB, 490 * MiB, 50,
                [&](uint64_t &, uint64_t &) { ++queries; return true; },
                [&]() { ++sleeps; return true; },
                &polls);
            ok = require(rem_fast == 490 * MiB && polls == 0 && sleeps == 0 && queries == 0,
                         "10k-reclaim: vk_settle_uncredited_reclaim skips polling when raw free already covers need+headroom") && ok;
            b = u;
            const size_t rem_empty = ssd::gpu::vk_settle_uncredited_reclaim(
                b, u, 248 * MiB, 256 * MiB, 0, 50,
                [&](uint64_t &, uint64_t &) { ++queries; return true; },
                [&]() { ++sleeps; return true; },
                &polls);
            ok = require(rem_empty == 0 && polls == 0 && sleeps == 0 && queries == 0,
                         "10k-reclaim: no polling without outstanding credit") && ok;
        }
        {
            // Simulated RADV two-block delayed unmap: coupled for 3 polls, block 1 frees on poll 4,
            // block 2 frees on poll 5 -> settles on poll 4 once raw free (518 MiB) >= 248 + 256 MiB.
            uint64_t b = 32076 * MiB, u = 31803 * MiB; // raw free = 273 MiB < 504 MiB
            size_t polls = 0, sleeps = 0;
            const size_t rem = ssd::gpu::vk_settle_uncredited_reclaim(
                b, u, 248 * MiB, 256 * MiB, 490 * MiB, 50,
                [&](uint64_t & nb, uint64_t & nu) {
                    if (sleeps < 4) { nb = 32076 * MiB; nu = 31803 * MiB; }
                    else if (sleeps == 4) { nb = 32321 * MiB; nu = 31803 * MiB; } // +245 MiB -> 518 MiB free
                    else { nb = 32566 * MiB; nu = 31803 * MiB; }
                    return true;
                },
                [&]() { ++sleeps; return true; },
                &polls);
            ok = require(polls == 4 && sleeps == 4 && b == 32321 * MiB && u == 31803 * MiB && rem == 245 * MiB,
                         "10k-reclaim: vk_settle_uncredited_reclaim stops as soon as delayed release restores need+headroom") && ok;
        }
        {
            // External process takes 10 MiB while 490 MiB frees -> raw free jumps to 753 MiB (>= 504 MiB)
            // with 10 MiB residual uncredited; stops immediately without burning remaining polls.
            uint64_t b = 32076 * MiB, u = 31803 * MiB;
            size_t polls = 0, sleeps = 0;
            const size_t rem = ssd::gpu::vk_settle_uncredited_reclaim(
                b, u, 248 * MiB, 256 * MiB, 490 * MiB, 50,
                [&](uint64_t & nb, uint64_t & nu) {
                    if (sleeps == 1) { nb = 32556 * MiB; nu = 31803 * MiB; }
                    else { nb = 32076 * MiB; nu = 31803 * MiB; }
                    return true;
                },
                [&]() { ++sleeps; return true; },
                &polls);
            ok = require(polls == 1 && sleeps == 1 && rem == 10 * MiB && (b - u) == 753 * MiB,
                         "10k-reclaim: vk_settle_uncredited_reclaim does not spin on residual external budget drop") && ok;
        }
        {
            // Permanently frozen telemetry caps at max_polls and preserves uncredited credit.
            uint64_t b = 32076 * MiB, u = 31803 * MiB;
            size_t polls = 0, sleeps = 0;
            const size_t rem = ssd::gpu::vk_settle_uncredited_reclaim(
                b, u, 248 * MiB, 256 * MiB, 490 * MiB, 5,
                [&](uint64_t & nb, uint64_t & nu) { nb = 32076 * MiB; nu = 31803 * MiB; return true; },
                [&]() { ++sleeps; return true; },
                &polls);
            ok = require(polls == 5 && sleeps == 5 && rem == 490 * MiB,
                         "10k-reclaim: vk_settle_uncredited_reclaim bounds permanently frozen telemetry at max_polls") && ok;
        }
        {
            // A slow wake can consume the whole deadline before the poll count is exhausted.
            uint64_t b = 32076 * MiB, u = 31803 * MiB;
            size_t polls = 0, queries = 0;
            const size_t rem = ssd::gpu::vk_settle_uncredited_reclaim(
                b, u, 248 * MiB, 256 * MiB, 490 * MiB, 50,
                [&](uint64_t & nb, uint64_t & nu) { ++queries; nb = b; nu = u; return true; },
                [&]() { return queries == 0; },
                &polls);
            ok = require(polls == 1 && queries == 1 && rem == 490 * MiB,
                         "10k-reclaim: no further polls after the settle deadline") && ok;
        }
        {
            // All 245 MiB freed BOs settle via coupled allocation by another thread/process (usage +245,
            // budget +245, raw free flat at 273 < 504): remaining drops to 0 on poll 1 and stops immediately.
            uint64_t b = 32076 * MiB, u = 31803 * MiB;
            size_t polls = 0, sleeps = 0;
            const size_t rem = ssd::gpu::vk_settle_uncredited_reclaim(
                b, u, 248 * MiB, 256 * MiB, 245 * MiB, 50,
                [&](uint64_t & nb, uint64_t & nu) { nb = 32321 * MiB; nu = 32048 * MiB; return true; },
                [&]() { ++sleeps; return true; },
                &polls);
            ok = require(polls == 1 && sleeps == 1 && rem == 0 && (b - u) == 273 * MiB,
                         "10k-reclaim: vk_settle_uncredited_reclaim exits immediately once credit fully reconciles") && ok;
        }

        // 2f. Over-budget Bank-1-then-block transition (F4) and signed headroom catch-up (B4):
        //     - Case A (2x 408 MiB blocks, 84 MiB Bank 1, 32 MiB overage, 448 MiB request):
        //       Step 1 passes req1 = 480 MiB; freeing Bank 1 leaves 52 MiB free (both immediate
        //       and lagged eff_budget = budget + 84 MiB). Refreshing from need = 448 MiB computes
        //       raw_sf = 396 MiB -> 1 block (not stale 480 - 52 = 428 MiB -> 2 blocks).
        //     - Case B (1x 408 MiB block, 84 MiB Bank 1, 32 MiB overage, 32 MiB request):
        //       Freeing Bank 1 leaves 52 MiB free and final-block headroom drops to 0 -> 0 blocks.
        //     - Signed headroom gain catches up accurately across and within an over-budget heap.
        {
            constexpr size_t vk_page_bytes = 2 * MiB;
            const uint64_t budget = 4096 * MiB;
            const uint64_t usage_over = budget + 32 * MiB;
            const size_t bank1 = 84 * MiB;
            const size_t block = 408 * MiB;

            // Case A: immediate and lagged transitions.
            const size_t need_a = 448 * MiB;
            const size_t req1_a = ssd::gpu::vk_reclaim_request_bytes(budget, usage_over, need_a);
            const size_t stale_sf_a = ssd::gpu::vk_reclaim_shortfall_bytes(req1_a, bank1 - 32 * MiB, 0, vk_page_bytes);
            const size_t stale_blocks_a = (stale_sf_a + block - 1) / block;
            const size_t req2_imm_a = ssd::gpu::vk_reclaim_request_bytes(budget, usage_over - bank1, need_a);
            const size_t fresh_sf_imm_a = ssd::gpu::vk_reclaim_shortfall_bytes(req2_imm_a, bank1 - 32 * MiB, 0, vk_page_bytes);
            const size_t fresh_blocks_imm_a = (fresh_sf_imm_a + block - 1) / block;
            const size_t uncred_a = ssd::gpu::vk_heap_uncredited_freed_bytes(budget, usage_over, budget, usage_over, bank1);
            const uint64_t eff_b_a = ssd::gpu::vk_heap_effective_budget(budget, uncred_a);
            const size_t req2_lag_a = ssd::gpu::vk_reclaim_request_bytes(eff_b_a, usage_over, need_a);
            const size_t fresh_sf_lag_a = ssd::gpu::vk_reclaim_shortfall_bytes(req2_lag_a, size_t(eff_b_a - usage_over), 0, vk_page_bytes);
            const size_t fresh_blocks_lag_a = (fresh_sf_lag_a + block - 1) / block;
            ok = require(req1_a == 480 * MiB && stale_sf_a == 428 * MiB && stale_blocks_a == 2 &&
                         req2_imm_a == 448 * MiB && fresh_sf_imm_a == 396 * MiB && fresh_blocks_imm_a == 1 &&
                         uncred_a == bank1 && req2_lag_a == 448 * MiB && fresh_sf_lag_a == 396 * MiB &&
                         fresh_blocks_lag_a == 1,
                         "10k-reclaim: F4 over-budget Bank-1 release refreshes request and keeps 1 block") && ok;

            // Case B: final block untouched after Bank-1 release covers overage + request.
            const size_t need_b = 32 * MiB;
            const size_t req1_b = ssd::gpu::vk_reclaim_request_bytes(budget, usage_over, need_b);
            const size_t stale_sf_b = ssd::gpu::vk_reclaim_shortfall_bytes(req1_b, bank1 - 32 * MiB, 0, vk_page_bytes);
            const size_t def2_imm_b = ssd::gpu::vk_heap_reclaim_deficit(budget, usage_over - bank1, need_b, 0);
            const size_t def2_lag_b = ssd::gpu::vk_heap_reclaim_deficit(eff_b_a, usage_over, need_b, 0);
            ok = require(req1_b == 64 * MiB && stale_sf_b == 12 * MiB &&
                         def2_imm_b == 0 && def2_lag_b == 0,
                         "10k-reclaim: F4 over-budget Bank-1 release preserves the final block") && ok;

            // B4: signed headroom catch-up across and within an over-budget heap.
            const uint64_t gain_cross = ssd::gpu::vk_heap_headroom_gain(1000 * MiB, 1032 * MiB, 1000 * MiB, 948 * MiB);
            const uint64_t gain_over  = ssd::gpu::vk_heap_headroom_gain(1000 * MiB, 1100 * MiB, 1000 * MiB, 1016 * MiB);
            const uint64_t gain_both  = ssd::gpu::vk_heap_headroom_gain(1000 * MiB, 1040 * MiB, 1020 * MiB, 990 * MiB);
            const uint64_t gain_drop  = ssd::gpu::vk_heap_headroom_gain(1000 * MiB, 900 * MiB, 980 * MiB, 920 * MiB);
            const size_t rec_cross = ssd::gpu::vk_heap_reconcile_uncredited_bytes(1000 * MiB, 1032 * MiB, 1000 * MiB, 948 * MiB, 84 * MiB);
            const size_t rec_over  = ssd::gpu::vk_heap_reconcile_uncredited_bytes(1000 * MiB, 1100 * MiB, 1000 * MiB, 1016 * MiB, 84 * MiB);
            ok = require(gain_cross == 84 * MiB && gain_over == 84 * MiB &&
                         gain_both == 70 * MiB && gain_drop == 0 &&
                         rec_cross == 0 && rec_over == 0,
                         "10k-reclaim: B4 vk_heap_headroom_gain retires full uncredited bytes across over-budget boundary") && ok;
        }
    }

    // 3. F8: Exact production allocation sequence boundary (1024 tokens, width 4096, 256-byte alignment):
    //    in_need = 16 MiB + 4 KiB, x_need = 16 MiB, idx_need = 8 KiB, w_need = 8 KiB, norm_need = 16 KiB.
    //    When post-output space is exactly 16 MiB + 4 KiB, GPU gather (x + idx) rolls back x cleanly and
    //    prefill_in_buf succeeds BEFORE optional idx/w/norm allocations; 1 byte less fails with deficit 1.
    {
        const auto req = ssd::gpu::vk_prefill_min_input_requirement(
            /*gpu_gather_ok=*/true, /*ntokens=*/1024, /*x_rows=*/1024,
            /*x_need=*/16 * MiB, /*idx_need=*/8 * KiB, /*in_need=*/16 * MiB + 4 * KiB, /*buft_max_size=*/256 * MiB);
        const ggml_backend_alloc_failure_info out_short = { true, false, true, 4 * MiB - 4 * KiB };
        const auto fail = ssd::gpu::vk_prefill_pass_failure(out_short, true, req.possible, req.min_bytes);
        ok = require(req.possible && req.min_bytes == 16 * MiB + 4 * KiB &&
                     fail.cause == SSD_RESERVE_FAIL_RESOURCE && fail.has_deficit &&
                     fail.deficit_bytes == 20 * MiB && !fail.host_pool,
                     "10k-unit: gather-enabled Vulkan pass includes full input path in output-refusal deficit") && ok;

        const auto imposs = ssd::gpu::vk_prefill_min_input_requirement(
            true, 1024, 1024, 16 * MiB, 8 * KiB, 16 * MiB + 4 * KiB, /*buft_max_size=*/8 * MiB);
        const auto fail_imposs = ssd::gpu::vk_prefill_pass_failure(out_short, true, imposs.possible, imposs.min_bytes);
        ok = require(!imposs.possible && fail_imposs.cause == SSD_RESERVE_FAIL_OTHER && !fail_imposs.has_deficit,
                     "10k-unit: over-cap input path marks pass failure non-resource/unmeasured") && ok;

        auto run_seq = [&](size_t avail_bytes, ssd_reserve_failure & out_fail,
                           ssd::gpu::vk_prefill_mandatory_allocs<size_t> & out_bufs) -> bool {
            size_t cur_free = avail_bytes;
            ggml_backend_alloc_failure_info lf = {};
            bool have_lf = false;
            auto alloc = [&](size_t sz) -> size_t {
                have_lf = false;
                lf = {};
                if (sz > cur_free) {
                    have_lf = true;
                    lf = { true, false, true, sz - cur_free };
                    return 0;
                }
                cur_free -= sz;
                return sz;
            };
            auto release = [&](size_t sz) { cur_free += sz; };
            auto last_fail = [&](ggml_backend_alloc_failure_info * out) -> bool {
                if (!have_lf) { return false; }
                *out = lf;
                return true;
            };
            const ssd::gpu::vk_prefill_mandatory_spec spec = {
                /*gpu_gather_ok=*/true, 1024, 1024,
                /*work=*/4 * MiB, /*out=*/4 * MiB,
                /*x=*/16 * MiB, /*idx=*/8 * KiB, /*in=*/16 * MiB + 4 * KiB, /*max=*/256 * MiB,
            };
            const bool res = ssd::gpu::vk_reserve_prefill_mandatory_buffers(
                spec, alloc, release, last_fail, out_bufs, out_fail);
            if (!res) {
                // Rollback must return every byte cleanly.
                ok = require(cur_free == avail_bytes, "10k-seq: failed sequence rolls back all allocations") && ok;
            } else {
                // Best-effort optional allocations run strictly after mandatory buffers succeed.
                (void) alloc(8 * KiB);
                (void) alloc(16 * KiB);
            }
            return res;
        };

        ssd_reserve_failure f_exact = {}, f_short = {}, f_out = {};
        ssd::gpu::vk_prefill_mandatory_allocs<size_t> b_exact = {}, b_short = {}, b_out = {};
        const size_t min_total = 4 * MiB + 4 * MiB + (16 * MiB + 4 * KiB);
        // Output fails by 4 MiB - 4 KiB -> reports exact 20 MiB deficit.
        const bool ok_out = run_seq(min_total - 20 * MiB, f_out, b_out);
        ok = require(!ok_out && f_out.cause == SSD_RESERVE_FAIL_RESOURCE &&
                     f_out.has_deficit && f_out.deficit_bytes == 20 * MiB,
                     "10k-seq: output refusal reports exact 20 MiB deficit") && ok;
        // Exact boundary (+20 MiB -> leaves 16 MiB + 4 KiB after out): succeeds via rolled-back CPU input!
        const bool ok_exact = run_seq(min_total, f_exact, b_exact);
        ok = require(ok_exact && b_exact.in == 16 * MiB + 4 * KiB && b_exact.x == 0 && b_exact.idx == 0,
                     "10k-seq: exact minimum post-output space is attainable through real sequence") && ok;
        // 1 byte below minimum: fails cleanly with exact deficit 1 byte.
        const bool ok_short = run_seq(min_total - 1, f_short, b_short);
        ok = require(!ok_short && f_short.cause == SSD_RESERVE_FAIL_RESOURCE &&
                     f_short.has_deficit && f_short.deficit_bytes == 1,
                     "10k-seq: 1 byte below minimum fails cleanly with deficit=1") && ok;

        // 10k-seq-scratch: mandatory backend scratch requirement must be included in every early
        // refusal (work, out, scratch, input), exact boundary is attainable without gather crowding
        // out scratch, and unmeasured/impossible scratch suppresses exact deficit.
        auto run_seq_scratch = [&](size_t avail_bytes, size_t scratch_need, bool scratch_possible, bool scratch_exact,
                                   ssd_reserve_failure & out_fail) -> bool {
            size_t cur_free = avail_bytes;
            size_t scratch_held = 0;
            ggml_backend_alloc_failure_info lf = {};
            bool have_lf = false;
            auto alloc = [&](size_t sz) -> size_t {
                have_lf = false;
                lf = {};
                if (sz > cur_free) {
                    have_lf = true;
                    lf = { true, false, true, sz - cur_free };
                    return 0;
                }
                cur_free -= sz;
                return sz;
            };
            auto release = [&](size_t sz) { cur_free += sz; };
            auto last_fail = [&](ggml_backend_alloc_failure_info * out) -> bool {
                if (!have_lf) { return false; }
                *out = lf;
                return true;
            };
            auto reserve_scratch = [&]() -> bool {
                have_lf = false;
                lf = {};
                if (!scratch_possible) {
                    have_lf = true;
                    lf = { false, false, false, 0 };
                    return false;
                }
                if (scratch_need == 0) {
                    return true;
                }
                if (scratch_need > cur_free) {
                    have_lf = true;
                    lf = { true, false, scratch_exact, scratch_exact ? (scratch_need - cur_free) : 0 };
                    return false;
                }
                cur_free -= scratch_need;
                scratch_held = scratch_need;
                return true;
            };
            auto release_scratch = [&]() {
                cur_free += scratch_held;
                scratch_held = 0;
            };
            const ssd::gpu::vk_prefill_mandatory_spec spec = {
                /*gpu_gather_ok=*/true, 1024, 1024,
                /*work=*/4 * MiB, /*out=*/4 * MiB,
                /*x=*/16 * MiB, /*idx=*/8 * KiB, /*in=*/16 * MiB + 4 * KiB, /*max=*/256 * MiB,
                /*scratch_need=*/scratch_need, /*scratch_possible=*/scratch_possible, /*scratch_exact=*/scratch_exact,
            };
            ssd::gpu::vk_prefill_mandatory_allocs<size_t> bufs = {};
            const bool res = ssd::gpu::vk_reserve_prefill_mandatory_buffers(
                spec, alloc, release, last_fail, reserve_scratch, release_scratch, last_fail, bufs, out_fail);
            if (!res) {
                ok = require(cur_free == avail_bytes && scratch_held == 0,
                             "10k-seq-scratch: failed sequence rolls back all buffers and scratch") && ok;
                return false;
            }
            return true;
        };

        const size_t scratch_req = 2 * MiB;
        const size_t min_with_scratch = min_total + scratch_req;
        ssd_reserve_failure fs_work = {}, fs_out = {}, fs_scratch = {}, fs_in = {}, fs_exact = {}, fs_short = {};
        ssd_reserve_failure fs_unmeas = {}, fs_imposs = {};
        // Work refusal: 2 MiB available (work needs 4 MiB) -> deficit = min_with_scratch - 2 MiB.
        ok = require(!run_seq_scratch(2 * MiB, scratch_req, true, true, fs_work) &&
                     fs_work.cause == SSD_RESERVE_FAIL_RESOURCE && fs_work.has_deficit &&
                     fs_work.deficit_bytes == min_with_scratch - 2 * MiB,
                     "10k-seq-scratch: work refusal includes mandatory scratch_need in exact deficit") && ok;
        // Output refusal: 6 MiB available (work=4 MiB succeeds, out=4 MiB short by 2 MiB) -> includes in + scratch.
        ok = require(!run_seq_scratch(6 * MiB, scratch_req, true, true, fs_out) &&
                     fs_out.cause == SSD_RESERVE_FAIL_RESOURCE && fs_out.has_deficit &&
                     fs_out.deficit_bytes == min_with_scratch - 6 * MiB,
                     "10k-seq-scratch: output refusal includes mandatory scratch_need in exact deficit") && ok;
        // Scratch refusal: 9 MiB available (work+out=8 MiB succeed, scratch=2 MiB short by 1 MiB) -> includes in.
        ok = require(!run_seq_scratch(9 * MiB, scratch_req, true, true, fs_scratch) &&
                     fs_scratch.cause == SSD_RESERVE_FAIL_RESOURCE && fs_scratch.has_deficit &&
                     fs_scratch.deficit_bytes == min_with_scratch - 9 * MiB,
                     "10k-seq-scratch: scratch refusal includes remaining input path in exact deficit") && ok;
        // Input refusal: 12 MiB available (work+out+scratch=10 MiB succeed, in=16 MiB+4 KiB fails).
        ok = require(!run_seq_scratch(12 * MiB, scratch_req, true, true, fs_in) &&
                     fs_in.cause == SSD_RESERVE_FAIL_RESOURCE && fs_in.has_deficit &&
                     fs_in.deficit_bytes == min_with_scratch - 12 * MiB,
                     "10k-seq-scratch: input refusal reports exact remaining deficit after scratch succeeds") && ok;
        // Exact boundary with scratch succeeds (gather rolls back x so in_buf fits after scratch); 1 byte below fails with deficit = 1.
        ok = require(run_seq_scratch(min_with_scratch, scratch_req, true, true, fs_exact),
                     "10k-seq-scratch: exact boundary including scratch succeeds") && ok;
        ok = require(!run_seq_scratch(min_with_scratch - 1, scratch_req, true, true, fs_short) &&
                     fs_short.cause == SSD_RESERVE_FAIL_RESOURCE && fs_short.has_deficit &&
                     fs_short.deficit_bytes == 1,
                     "10k-seq-scratch: 1 byte below scratch-inclusive minimum fails with deficit=1") && ok;
        // Unmeasured scratch suppresses exact deficit (ineligible for KV conversion).
        ok = require(!run_seq_scratch(6 * MiB, scratch_req, true, false, fs_unmeas) &&
                     fs_unmeas.cause == SSD_RESERVE_FAIL_RESOURCE && !fs_unmeas.has_deficit &&
                     fs_unmeas.deficit_bytes == 0,
                     "10k-seq-scratch: unmeasured scratch clears has_deficit on early refusal") && ok;
        // Impossible scratch classifies pass failure as non-resource OTHER.
        ok = require(!run_seq_scratch(6 * MiB, 0, false, false, fs_imposs) &&
                     fs_imposs.cause == SSD_RESERVE_FAIL_OTHER && !fs_imposs.has_deficit,
                     "10k-seq-scratch: impossible scratch marks early refusal SSD_RESERVE_FAIL_OTHER") && ok;

        // 10k-seq-two-heap: two eligible DEVICE_LOCAL heaps where primary is 4 MiB over budget and
        // secondary BAR is full (0 free). A 16 MiB work allocation sees 20 MiB deficit on primary and
        // 16 MiB on secondary: the tracker must preserve the primary heap's 20 MiB deficit (never
        // taking the smaller secondary deficit), so adding out + in + exact scratch yields the true
        // primary shortfall (never understating by 4 MiB to KV compression).
        {
            const uint64_t pri_budget = 64 * MiB;
            const uint64_t pri_usage  = 68 * MiB; // 4 MiB over budget
            const uint64_t sec_budget = 32 * MiB;
            const uint64_t sec_usage  = 32 * MiB; // exactly full after reclaim

            const size_t work_sz = 16 * MiB;
            const size_t out_sz  = 4 * MiB;
            const size_t x_sz    = 16 * MiB;
            const size_t idx_sz  = 8 * KiB;
            const size_t in_sz   = 16 * MiB + 4 * KiB;
            const size_t scr_sz  = 2 * MiB;

            // 1) Scratch planner marks scratch as primary and exact (secondary BAR cannot absorb it).
            const ssd::gpu::vk_scratch_alloc_req scr_reqs[1] = { { scr_sz, 0b11u, false } };
            const ssd::gpu::vk_heap_budget_snapshot heaps[2] = {
                { true, true,  pri_budget, pri_usage },
                { true, false, sec_budget, sec_usage },
            };
            const auto scr_plan = ssd::gpu::vk_plan_scratch_batch_admission(scr_reqs, 1, heaps, 2);
            ok = require(scr_plan.action == ssd::gpu::vk_batch_admit_action::reclaim_and_check &&
                         scr_plan.primary_heap_idx == 0 && scr_plan.primary_need_bytes == scr_sz &&
                         scr_plan.deficit_exact,
                         "10k-seq-two-heap: full secondary BAR marks scratch primary and exact") && ok;

            // 2) Single-buffer tracker preserves primary 20 MiB deficit over secondary 16 MiB deficit.
            auto run_two_heap_alloc = [&](uint64_t cur_pri_usage, uint64_t cur_sec_usage, size_t sz,
                                          bool allow_primary, bool unmeasured_secondary,
                                          ggml_backend_alloc_failure_info & out_lf,
                                          bool & out_on_primary) -> bool {
                out_lf = {};
                out_on_primary = true;
                ssd::gpu::vk_single_alloc_deficit_tracker tracker{ 0 };
                if (allow_primary) {
                    const size_t d0 = ssd::gpu::vk_heap_budget_deficit(pri_budget, cur_pri_usage, sz);
                    if (d0 == 0) {
                        out_on_primary = true;
                        return true;
                    }
                    tracker.note_device_local_budget_reject(0, d0);
                }
                if (unmeasured_secondary) {
                    tracker.note_unmeasured_failure();
                } else {
                    const size_t d1 = ssd::gpu::vk_heap_budget_deficit(sec_budget, cur_sec_usage, sz);
                    if (d1 == 0) {
                        out_on_primary = false;
                        return true;
                    }
                    tracker.note_device_local_budget_reject(1, d1);
                }
                out_lf = { true, false, tracker.has_exact_primary_deficit(), tracker.exact_primary_deficit_bytes() };
                return false;
            };

            ggml_backend_alloc_failure_info lf = {};
            bool have_lf = false;
            struct two_heap_buf { size_t sz = 0; bool on_primary = true; explicit operator bool() const { return sz > 0; } };
            uint64_t live_pri = pri_usage;
            uint64_t live_sec = sec_usage;
            const ssd::gpu::vk_prefill_mandatory_spec spec2 = {
                /*gpu_gather_ok=*/true, 1024, 1024,
                work_sz, out_sz, x_sz, idx_sz, in_sz, /*max=*/256 * MiB,
                scr_plan.primary_need_bytes, /*scratch_possible=*/true, scr_plan.deficit_exact,
            };
            ssd::gpu::vk_prefill_mandatory_allocs<two_heap_buf> bufs2 = {};
            ssd_reserve_failure fail2 = {};
            const bool ok2 = ssd::gpu::vk_reserve_prefill_mandatory_buffers(
                spec2,
                [&](size_t sz) -> two_heap_buf {
                    have_lf = false;
                    bool on_pri = true;
                    if (!run_two_heap_alloc(live_pri, live_sec, sz, true, false, lf, on_pri)) {
                        have_lf = true;
                        return {};
                    }
                    if (on_pri) { live_pri += sz; } else { live_sec += sz; }
                    return { sz, on_pri };
                },
                [&](two_heap_buf b) {
                    if (b.on_primary) { live_pri -= b.sz; } else { live_sec -= b.sz; }
                },
                [&](ggml_backend_alloc_failure_info * out) -> bool {
                    if (!have_lf) { return false; }
                    *out = lf;
                    return true;
                },
                []() { return false; },
                []() {},
                [](ggml_backend_alloc_failure_info *) { return false; },
                [](const two_heap_buf & b) { return b.on_primary; },
                []() { return true; },
                bufs2, fail2);
            const size_t expected_primary_shortfall =
                (pri_usage - pri_budget) + work_sz + out_sz + std::min(x_sz + idx_sz, in_sz) + scr_sz;
            ok = require(!ok2 && fail2.cause == SSD_RESERVE_FAIL_RESOURCE && fail2.has_deficit &&
                         fail2.deficit_bytes == expected_primary_shortfall,
                         "10k-seq-two-heap: primary 4 MiB overage + full secondary BAR reports exact primary shortfall (not secondary's)") && ok;

            // 3) Secondary-only rejection (primary ineligible) and unmeasured failure both clear has_deficit.
            ggml_backend_alloc_failure_info lf_sec_only = {}, lf_unmeas = {};
            bool dummy_pri = true;
            ok = require(!run_two_heap_alloc(pri_usage, sec_usage, work_sz, /*allow_primary=*/false, false, lf_sec_only, dummy_pri) &&
                         !lf_sec_only.has_deficit && lf_sec_only.deficit_bytes == 0,
                         "10k-seq-two-heap: secondary-only refusal never reports primary deficit") && ok;
            ok = require(!run_two_heap_alloc(pri_usage, sec_usage, work_sz, /*allow_primary=*/true, /*unmeasured=*/true, lf_unmeas, dummy_pri) &&
                         !lf_unmeas.has_deficit && lf_unmeas.deficit_bytes == 0,
                         "10k-seq-two-heap: unmeasured failure alongside primary rejection clears exact deficit") && ok;

            // 4) If an earlier mandatory buffer (work) landed on secondary BAR and a later buffer (out)
            // fails on primary, rollback frees secondary rather than primary so exact deficit must be cleared.
            live_pri = pri_usage;
            live_sec = sec_budget - work_sz; // secondary has room for work (16 MiB), then becomes full
            ssd_reserve_failure fail_spill = {};
            const bool ok_spill = ssd::gpu::vk_reserve_prefill_mandatory_buffers(
                spec2,
                [&](size_t sz) -> two_heap_buf {
                    have_lf = false;
                    bool on_pri = true;
                    if (!run_two_heap_alloc(live_pri, live_sec, sz, true, false, lf, on_pri)) {
                        have_lf = true;
                        return {};
                    }
                    if (on_pri) { live_pri += sz; } else { live_sec += sz; }
                    return { sz, on_pri };
                },
                [&](two_heap_buf b) {
                    if (b.on_primary) { live_pri -= b.sz; } else { live_sec -= b.sz; }
                },
                [&](ggml_backend_alloc_failure_info * out) -> bool {
                    if (!have_lf) { return false; }
                    *out = lf;
                    return true;
                },
                []() { return false; },
                []() {},
                [](ggml_backend_alloc_failure_info *) { return false; },
                [](const two_heap_buf & b) { return b.on_primary; },
                []() { return true; },
                bufs2, fail_spill);
            ok = require(!ok_spill && fail_spill.cause == SSD_RESERVE_FAIL_RESOURCE &&
                         !fail_spill.has_deficit && fail_spill.deficit_bytes == 0 &&
                         live_pri == pri_usage && live_sec == sec_budget - work_sz,
                         "10k-seq-two-heap: prior work on secondary BAR clears has_deficit when out fails on primary") && ok;
        }
    }

    auto get_kv = [](llama_context * ctx) -> llama_kv_cache * {
        auto * mem = ctx->get_memory();
        if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) { return kv; }
        if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) { return hyb->get_mem_attn(); }
        return nullptr;
    };

    // 10k-1..10k-4b: End-to-end refit tests for Vulkan heap overage (with strict replacement admission)
    //                and gather-enabled pass exact-sequence boundary.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        auto run_vk_pass_subcase = [&](const char * tag,
                                       bool heap_mode,
                                       uint64_t heap_budget,
                                       uint64_t heap_usage,
                                       size_t pass_req,
                                       bool gather_mode,
                                       size_t init_free_vram,
                                       size_t work_need,
                                       size_t out_need,
                                       size_t x_need,
                                       size_t idx_need,
                                       size_t in_need,
                                       uint32_t expected_ubatch,
                                       uint32_t expected_q8_layers) -> bool {
            fake_fit_gpu dgpu0(std::string("FakeVkPassGPU0_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
            fake_fit_gpu dgpu1(std::string("FakeVkPassGPU1_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU,  64 * MiB, 1024 * MiB);
            dgpu0.track_allocations = true;
            dgpu1.track_allocations = true;
            dgpu0.enable_ssd_provider(0);
            dgpu1.enable_ssd_provider(1);

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
            const float split[2] = { 0.5f, 0.5f };
            mp.devices       = devs;
            mp.tensor_split  = split;
            mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded 2-GPU tiny moe model").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created 2-GPU SSD MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            const auto * ehomes = model->expert_homes();
            const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0 &&
                         model->dev_layer(1) == &dgpu0.device && model->dev_layer(3) == &dgpu1.device &&
                         llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384) &&
                         kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared 16384-cell F16 KV on dgpu1").c_str())) {
                return false;
            }
            {
                std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu0.pass_vram_required_bytes = 2 * MiB;
                dgpu1.free_vram                = init_free_vram;
                dgpu1.pass_vram_required_bytes = pass_req;
                dgpu1.pass_vk_heap_mode        = heap_mode;
                dgpu1.strict_kv_admission      = heap_mode;
                dgpu1.pass_vk_heap_budget      = heap_budget;
                dgpu1.pass_vk_heap_usage       = heap_usage;
                dgpu1.pass_vk_gather_mode      = gather_mode;
                dgpu1.pass_vk_work_need        = work_need;
                dgpu1.pass_vk_out_need         = out_need;
                dgpu1.pass_vk_x_need           = x_need;
                dgpu1.pass_vk_idx_need         = idx_need;
                dgpu1.pass_vk_in_need          = in_need;
                dgpu1.pass_vk_w_need           = 32 * KiB;
                dgpu1.pass_vk_norm_need        = 32 * KiB;
                dgpu1.pass_reserve_calls       = 0;
            }
            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            const int rc = llama_decode(ctx.get(), batch);
            llama_synchronize(ctx.get());
            {
                std::lock_guard<std::mutex> lk0(dgpu0.alloc_mtx);
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu0.pass_vram_required_bytes = 0;
                dgpu1.pass_vram_required_bytes = 0;
                dgpu1.pass_vk_heap_mode        = false;
                dgpu1.strict_kv_admission      = false;
                dgpu1.pass_vk_gather_mode      = false;
            }

            bool sub_ok = true;
            sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                             llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023 &&
                             dgpu1.pass_reserve_calls > 0,
                             (std::string(tag) + ": decoded all 1024 tokens at expected ubatch").c_str()) && sub_ok;
            sub_ok = require(!kv->is_layer_quantized(1) &&
                             kv->get_n_layers_quantized() == expected_q8_layers &&
                             (expected_q8_layers == 0 || kv->is_layer_quantized(3)) &&
                             kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                             ehomes->held_bytes() == homes_before,
                             (std::string(tag) + ": matched expected per-GPU KV quantization with zero spill/eviction").c_str()) && sub_ok;
            return sub_ok;
        };

        // 10k-1: Vulkan heap overage (3 MiB overage + 3 MiB pass = 6 MiB > 3.75 MiB - 16 KiB reclaimable;
        //        clamping free to 0 would falsely report 3 MiB <= reclaimable and quantize!) -> 0 conversions.
        ok = run_vk_pass_subcase("10k-1", /*heap=*/true, 64 * MiB, 67 * MiB, 3 * MiB,
                                 /*gather=*/false, 64 * MiB, 0, 0, 0, 0, 0, 512, 0) && ok;
        // 10k-2: Recoverable Vulkan heap overage with strict admission on replacement itself
        //        (1 MiB overage + 2 MiB pass = 3 MiB <= 3.75 MiB - 16 KiB; 1 MiB overage <= 3.75 MiB saving) -> recovers 1024.
        ok = run_vk_pass_subcase("10k-2", /*heap=*/true, 64 * MiB, 65 * MiB, 2 * MiB,
                                 /*gather=*/false, 64 * MiB, 0, 0, 0, 0, 0, 1024, 1) && ok;
        // 10k-3: Gather-enabled Vulkan pass output fails 2 MiB short + 4 MiB pending input = 6 MiB > reclaimable -> 0 conversions.
        ok = run_vk_pass_subcase("10k-3", /*heap=*/false, 0, 0, 0,
                                 /*gather=*/true, 2 * MiB + 4 * KiB, 4 * KiB, 4 * MiB, 4 * MiB, 8 * KiB, 4 * MiB + 4 * KiB, 512, 0) && ok;
        // 10k-4: Exact-boundary gather-enabled Vulkan pass through the real allocation sequence:
        //        work=4 KiB, out=2 MiB, x=2 MiB, idx=32 KiB, in=2 MiB + 16 KiB (min_total = 4 MiB + 20 KiB),
        //        plus optional w=32 KiB, norm=32 KiB (96 KiB total optional metadata). Reclaimable on dgpu1 =
        //        3.75 MiB - 16 KiB (3 MiB + 752 KiB). Starting at 292 KiB free leaves 2 MiB + 22.4 KiB after
        //        out (including ~6.4 KiB released decode buffer), strictly less than 32 KiB optional idx +
        //        in_need, so 1024 succeeds ONLY because optional idx/w/norm run strictly after in_buf!
        ok = run_vk_pass_subcase("10k-4", /*heap=*/false, 0, 0, 0,
                                 /*gather=*/true, 292 * KiB, 4 * KiB, 2 * MiB, 2 * MiB, 32 * KiB, 2 * MiB + 16 * KiB, 1024, 1) && ok;
        // 10k-4b: Below the boundary (276 KiB: even after releasing ~6.4 KiB decode buffer, deficit still
        //         exceeds reclaimable) -> 0 conversions through refit to 512.
        ok = run_vk_pass_subcase("10k-4b", /*heap=*/false, 0, 0, 0,
                                 /*gather=*/true, 276 * KiB, 4 * KiB, 2 * MiB, 2 * MiB, 32 * KiB, 2 * MiB + 16 * KiB, 512, 0) && ok;
    }

    // 10l-1..10l-4: VMM-rounded commitment granularity (2 MiB) feasibility, selection, and actual savings tracking.
    {
        host_fixture fixture(opts, /*unified=*/false);
        ok = fixture.ok && ok;
        auto run_vmm_subcase = [&](const char * tag,
                                   uint32_t kv_cells,
                                   size_t commit_gran,
                                   bool report_gran,
                                   size_t expected_reclaimable,
                                   size_t init_free_vram,
                                   size_t scratch_req_bytes,
                                   uint32_t expected_ubatch,
                                   uint32_t expected_q8_layers) -> bool {
            fake_fit_gpu dgpu0(std::string("FakeVmmGPU0_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
            fake_fit_gpu dgpu1(std::string("FakeVmmGPU1_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU,  64 * MiB, 1024 * MiB);
            dgpu0.track_allocations           = true;
            dgpu1.track_allocations           = true;
            dgpu1.commit_granularity_bytes    = commit_gran;
            dgpu1.report_commit_granularity   = report_gran;
            dgpu1.enable_scratch_reserve      = true;
            dgpu1.scratch_report_last_failure = true;

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[3] = { &dgpu0.device, &dgpu1.device, nullptr };
            const float split[2] = { 0.5f, 0.5f };
            mp.devices       = devs;
            mp.tensor_split  = split;
            mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded 2-GPU tiny moe model").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts;

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created 2-GPU SSD MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            const auto * ehomes = model->expert_homes();
            const size_t homes_before = ehomes ? ehomes->held_bytes() : 0;
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() && homes_before > 0 &&
                         model->dev_layer(1) == &dgpu0.device && model->dev_layer(3) == &dgpu1.device &&
                         llama_ssd_prefill_phase(ctx.get(), true, kv_cells, kv_cells) &&
                         kv->get_size() >= kv_cells && kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared F16 KV across dgpu0 and dgpu1").c_str())) {
                return false;
            }

            const size_t got_reclaimable = ctx->get_memory()->reclaimable_device_f16_bytes(&dgpu1.device);
            bool sub_ok = true;
            sub_ok = require(got_reclaimable == expected_reclaimable,
                             (std::string(tag) + ": reclaimable_device_f16_bytes reflects VMM-rounded commitment and rotation").c_str()) && sub_ok;
            if (expected_reclaimable == 0) {
                int64_t probe_freed = 12345;
                sub_ok = require(!ctx->get_memory()->compress_one_device_f16_layer(&dgpu1.device, &probe_freed) &&
                                 probe_freed == 0 && kv->get_n_layers_quantized() == 0,
                                 (std::string(tag) + ": layer selection skips zero-savings mapping").c_str()) && sub_ok;
            }

            {
                std::lock_guard<std::mutex> lk1(dgpu1.alloc_mtx);
                dgpu1.free_vram              = init_free_vram;
                dgpu1.scratch_min_tokens     = 896;
                dgpu1.scratch_required_bytes = scratch_req_bytes;
                dgpu1.scratch_reserve_calls  = 0;
            }
            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            const int rc = llama_decode(ctx.get(), batch);
            llama_synchronize(ctx.get());

            sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                             llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == 1023 &&
                             dgpu1.scratch_reserve_calls > 0,
                             (std::string(tag) + ": decoded all 1024 tokens at expected ubatch").c_str()) && sub_ok;
            sub_ok = require(!kv->is_layer_quantized(1) &&
                             kv->get_n_layers_quantized() == expected_q8_layers &&
                             (expected_q8_layers == 0 || kv->is_layer_quantized(3)) &&
                             ehomes->held_bytes() == homes_before,
                             (std::string(tag) + ": matched expected per-GPU KV quantization with zero expert evictions").c_str()) && sub_ok;
            return sub_ok;
        };

        // 10l-1: 8,192 cells, 2 MiB VMM granularity: K & V go 2 MiB F16 -> 1.0625 MiB Q8_0 (still 2 MiB mapped!).
        //        Releasable = 0; 1.04 MiB deficit must refit to 896 with ZERO conversions.
        ok = run_vmm_subcase("10l-1", 8192, 2 * MiB, /*report=*/true, /*reclaimable=*/0,
                             12 * MiB, 7 * MiB, 896, 0) && ok;
        // 10l-2: 24,576 cells, 2 MiB VMM granularity: K & V go 6 MiB F16 -> 4 MiB Q8_0 (4 MiB store saving)
        //        minus 16 KiB newly allocated 64x64 F32 rotation matrix = 4 MiB - 16 KiB (< 5.04 MiB deficit).
        ok = run_vmm_subcase("10l-2", 24576, 2 * MiB, /*report=*/true, /*reclaimable=*/4 * MiB - 16 * KiB,
                             12 * MiB, 11 * MiB, 896, 0) && ok;
        // 10l-3: 24,576 cells, 2 MiB VMM granularity: net releasable = 4 MiB - 16 KiB >= ~3.04 MiB deficit -> preserves 1024.
        ok = run_vmm_subcase("10l-3", 24576, 2 * MiB, /*report=*/true, /*reclaimable=*/4 * MiB - 16 * KiB,
                             12 * MiB, 9 * MiB, 1024, 1) && ok;
        // 10l-4: Unexported commit granularity proc on growable buffer at 24,576 cells -> reclaimable = 0 -> 0 conversions.
        ok = run_vmm_subcase("10l-4", 24576, 2 * MiB, /*report=*/false, /*reclaimable=*/0,
                             12 * MiB, 7 * MiB, 896, 0) && ok;
    }

    // 10l-5: Reported release matches exact tracked pool delta on BOTH first conversion (allocating 16 KiB
    //        shared 64x64 F32 rotation matrix on the GPU) and subsequent conversion (reusing rotation matrix).
    {
        fake_fit_gpu dgpu("FakeRotDeltaGPU", GGML_BACKEND_DEVICE_TYPE_GPU, 256 * MiB, 512 * MiB);
        dgpu.track_allocations        = true;
        dgpu.commit_granularity_bytes = 2 * MiB;

        auto model = make_model(/*layers=*/2, /*n_head_kv=*/2, /*head_dim_k=*/64, /*head_dim_v=*/64);
        model->hparams.n_ctx_train = 32768;

        auto kv = std::make_unique<llama_kv_cache>(
            *model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false,
            /*unified=*/true, /*kv_size=*/32768, /*n_seq_max=*/1, /*n_pad=*/1,
            /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, llama_memory_i::layer_filter_cb{}, llama_memory_i::layer_reuse_cb{},
            "", /*n_grow=*/8192, &dgpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->dynamic_q8 = true;
        budget->host_buft  = llama_kv_growable_buft(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        budget->device_limit[&dgpu.device]  = 512 * MiB;
        budget->device_shared[&dgpu.device] = false;
        budget->host_limit                  = 512 * MiB;

        ok = require(kv->set_kv_spill(budget) && kv->grow_cells(24576) && kv->get_n_layers_quantized() == 0,
                     "10l-5: prepared 2-layer 24576-cell F16 KV on 2 MiB VMM GPU") && ok;

        // Before 1st conversion: 2 * 4 MiB store reduction - 16 KiB rotation matrix once.
        ok = require(kv->reclaimable_device_f16_bytes(&dgpu.device) == 8 * MiB - 16 * KiB,
                     "10l-5: pre-check accounts for 16 KiB rotation matrix once across 2 layers") && ok;

        size_t free_before_1 = 0, total = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_before_1, &total);
        int64_t freed_1 = 0;
        const bool ok_1 = kv->compress_one_device_f16_layer(&dgpu.device, &freed_1);
        size_t free_after_1 = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_after_1, &total);
        const int64_t delta_1 = int64_t(free_after_1) - int64_t(free_before_1);
        ok = require(ok_1 && freed_1 == int64_t(4 * MiB - 16 * KiB) && freed_1 == delta_1,
                     "10l-5: 1st conversion reported release matches exact tracked pool delta (4 MiB - 16 KiB)") && ok;

        // Before 2nd conversion: rotation matrix is already resident -> full 4 MiB reclaimable.
        ok = require(kv->reclaimable_device_f16_bytes(&dgpu.device) == 4 * MiB,
                     "10l-5: subsequent pre-check does not re-deduct existing rotation matrix") && ok;

        size_t free_before_2 = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_before_2, &total);
        int64_t freed_2 = 0;
        const bool ok_2 = kv->compress_one_device_f16_layer(&dgpu.device, &freed_2);
        size_t free_after_2 = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_after_2, &total);
        const int64_t delta_2 = int64_t(free_after_2) - int64_t(free_before_2);
        ok = require(ok_2 && freed_2 == int64_t(4 * MiB) && freed_2 == delta_2,
                     "10l-5: 2nd conversion reported release matches exact tracked pool delta (4 MiB)") && ok;
    }

    // 10l-6: Discrete non-VMM reallocated stores (HIP/CUDA without VMM, width 256, 131,072 cells):
    //        F16 = 64 MiB per store (128 MiB pair); raw Q8 = 34 MiB + 272 B quantized row-padding tail
    //        -> padded to 128 B alignment (34 MiB + 384 B) -> rounded to 2 MiB device pages = 36 MiB per
    //        store (72 MiB pair -> 56 MiB store saving, NOT 60 MiB!), plus 2 MiB page-rounded rotation
    //        storage once (54 MiB net on 1st conversion, 56 MiB on 2nd). A 58 MiB deficit is rejected.
    {
        fake_fit_gpu dgpu("FakeReallocHipGPU", GGML_BACKEND_DEVICE_TYPE_GPU, 512 * MiB, 1024 * MiB);
        dgpu.track_allocations       = true;
        dgpu.enable_growable_buft    = false; // forces home_realloc = true (non-VMM reallocated stores)
        dgpu.alloc_granularity_bytes = 2 * MiB;
        dgpu.buft_alignment_bytes    = 128;
        dgpu.quantized_row_padding   = 512;   // MATRIX_ROW_PADDING -> adds 272 B tail for width=256 Q8_0

        auto model = make_model(/*layers=*/2, /*n_head_kv=*/4, /*head_dim_k=*/64, /*head_dim_v=*/64);
        model->hparams.n_ctx_train = 262144;

        auto kv = std::make_unique<llama_kv_cache>(
            *model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false,
            /*unified=*/true, /*kv_size=*/262144, /*n_seq_max=*/1, /*n_pad=*/1,
            /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, llama_memory_i::layer_filter_cb{}, llama_memory_i::layer_reuse_cb{},
            "", /*n_grow=*/131072, &dgpu.device);
        auto budget = std::make_shared<llama_kv_spill_budget>();
        budget->dynamic_q8 = true;
        budget->host_buft  = llama_kv_growable_buft(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        budget->device_limit[&dgpu.device]  = 1024 * MiB;
        budget->device_shared[&dgpu.device] = false;
        budget->host_limit                  = 512 * MiB;

        ok = require(kv->set_kv_spill(budget) && kv->get_size() == 131072 && kv->get_n_layers_quantized() == 0,
                     "10l-6: prepared 2-layer 131072-cell width-256 non-VMM reallocated F16 KV") && ok;

        // 2 layers * 56 MiB - 2 MiB rot = 110 MiB (unpadded raw Q8 estimate would falsely give 120 MiB!).
        ok = require(kv->reclaimable_device_f16_bytes(&dgpu.device) == 110 * MiB,
                     "10l-6: reallocated estimate includes quantized tail, alignment, 2 MiB pages, and 2 MiB rot") && ok;

        size_t free_before_1 = 0, total = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_before_1, &total);
        int64_t freed_1 = 0;
        const bool ok_1 = kv->compress_one_device_f16_layer(&dgpu.device, &freed_1);
        size_t free_after_1 = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_after_1, &total);
        const int64_t delta_1 = int64_t(free_after_1) - int64_t(free_before_1);
        ok = require(ok_1 && freed_1 == int64_t(54 * MiB) && freed_1 == delta_1,
                     "10l-6: 1st reallocated conversion releases exact 54 MiB (56 MiB KV - 2 MiB rot)") && ok;

        // Remaining single layer saves exact 56 MiB (< 58 MiB deficit, NOT 60 MiB!).
        const size_t rem_reclaimable = kv->reclaimable_device_f16_bytes(&dgpu.device);
        ok = require(rem_reclaimable == 56 * MiB && rem_reclaimable < 58 * MiB,
                     "10l-6: single reallocated layer saves 56 MiB (< 58 MiB deficit)") && ok;

        size_t free_before_2 = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_before_2, &total);
        int64_t freed_2 = 0;
        const bool ok_2 = kv->compress_one_device_f16_layer(&dgpu.device, &freed_2);
        size_t free_after_2 = 0;
        ggml_backend_dev_memory(&dgpu.device, &free_after_2, &total);
        const int64_t delta_2 = int64_t(free_after_2) - int64_t(free_before_2);
        ok = require(ok_2 && freed_2 == int64_t(56 * MiB) && freed_2 == delta_2,
                     "10l-6: 2nd reallocated conversion releases exact 56 MiB matching tracked pool delta") && ok;
    }

    // 10m-1..10m-3 (F12): Strict admission enforced on Q8 replacement itself on an over-budget heap.
    //   8 attention layers (16-layer MoE, interval=2) on one discrete GPU, 16,384 cells x width 128:
    //   each layer holds 8 MiB F16 -> 4.25 MiB Q8_0 (3.75 MiB saving; 30 MiB - 16 KiB aggregate).
    //   - 10m-1: 12 MiB over budget + 8 MiB graph request = 20 MiB deficit (<= 30 MiB aggregate),
    //            but freeing the 1st F16 pair releases 8 MiB leaving 4 MiB over budget so strict
    //            admission refuses even next_k! Must report reclaimable=0 and refit cleanly with
    //            0 layers quantized, 0 spilled, and no throw.
    //   - 10m-2: 2 MiB over budget (<= 3.75 MiB single-layer saving) + 5 MiB pass request = 7 MiB
    //            deficit: strict admission passes on next_k, next_v, and attn_rot, all 8 layers
    //            stay RESIDENT, and ubatch=1024 is preserved!
    //   - 10m-3: Unestablished admission headroom (e.g. Vulkan without VK_EXT_memory_budget):
    //            must report reclaimable=0 and refit cleanly with 0 conversions.
    {
        const auto moe16_path = directory / "tiny-moe-16l-f12.gguf";
        if (!write_tiny_moe_gguf(moe16_path, /*n_expert=*/2, /*n_layer=*/16)) {
            return false;
        }
        std::string escaped;
        for (char c : moe16_path.string()) {
            if (c == '\\' || c == '"') { escaped.push_back('\\'); }
            escaped.push_back(c);
        }
        const std::string expert_src = "[\"" + escaped + "\"]";
        const llama_ssd_override ovs[] = {
            { "expert.source", expert_src.c_str() },
        };
        char err_buf[256] = {};
        std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts16(
            llama_ssd_options_create(nullptr, ovs, 1, nullptr, err_buf, sizeof(err_buf)),
            llama_ssd_options_free);
        if (!require(bool(opts16), "10m: created SSD options for 16-layer MoE")) { return false; }

        auto run_f12_subcase = [&](const char * tag,
                                   uint64_t heap_budget,
                                   uint64_t heap_usage,
                                   size_t pass_req,
                                   bool report_headroom,
                                   size_t expected_reclaimable,
                                   uint32_t expected_ubatch,
                                   uint32_t expected_q8_min,
                                   uint32_t expected_q8_max) -> bool {
            fake_fit_gpu dgpu(std::string("FakeStrictOverageGPU_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU, 256 * MiB, 512 * MiB);
            dgpu.track_allocations = true;
            dgpu.enable_ssd_provider(0);

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &dgpu.device, nullptr };
            mp.devices       = devs;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe16_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded 16-layer MoE model").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts16.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created 16-layer MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() &&
                         llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384) &&
                         kv->get_size() >= 16384 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                         kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared 8 resident 16384-cell F16 KV layers").c_str())) {
                return false;
            }

            {
                std::lock_guard<std::mutex> lk(dgpu.alloc_mtx);
                dgpu.pass_vk_heap_mode         = true;
                dgpu.strict_heap_admission     = true;
                dgpu.strict_kv_admission       = true;
                dgpu.strict_heap_min_alloc     = 0;
                dgpu.strict_alloc_refusals     = 0;
                dgpu.pass_vk_heap_budget       = heap_budget;
                dgpu.pass_vk_heap_usage        = heap_usage;
                dgpu.free_vram                 = heap_usage < heap_budget ? size_t(heap_budget - heap_usage) : 0;
                dgpu.pass_vram_required_bytes  = pass_req;
                dgpu.report_admission_headroom = report_headroom;
                dgpu.pass_reserve_calls        = 0;
            }

            bool sub_ok = true;
            sub_ok = require(ctx->get_memory()->reclaimable_device_f16_bytes(&dgpu.device) == expected_reclaimable,
                             (std::string(tag) + ": reclaimable reflects strict resident replacement feasibility").c_str()) && sub_ok;

            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            if (expected_q8_max == 0) {
                // Step 1: With strict admission active on ALL allocations (graph buffers, KV replacements, and
                // rotation storage), reserving ubatch=1024 refuses cleanly without converting, spilling, or throwing.
                const bool ok_1024 = ctx->reserve_graph_ubatch(1024, 16384);
                sub_ok = require(!ok_1024 && dgpu.strict_alloc_refusals > 0 &&
                                 kv->get_n_layers_quantized() == 0 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 0,
                                 (std::string(tag) + ": over-budget 1024 refusal retained all 8 F16 layers resident without throw/spill").c_str()) && sub_ok;
                // Step 2: Allow the smaller <=512 compute buffer (~3.1 MiB) while keeping strict admission active on
                // >4 MiB graph buffers and ALL KV replacements -> refit lands cleanly at 512 with 0 conversions.
                {
                    std::lock_guard<std::mutex> lk(dgpu.alloc_mtx);
                    dgpu.strict_heap_min_alloc = 4 * MiB;
                    dgpu.strict_alloc_refusals = 0;
                }
                const int rc = llama_decode(ctx.get(), batch);
                llama_synchronize(ctx.get());
                sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                                 dgpu.strict_alloc_refusals > 0 &&
                                 kv->get_n_layers_quantized() == 0 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 0,
                                 (std::string(tag) + ": refit completed cleanly with 0 conversions and all 8 layers resident F16").c_str()) && sub_ok;
            } else {
                // On 10m-2 (2 MiB overage + 6.21 MiB compute buffer = 8.21 MiB deficit): strict admission stays
                // active on EVERY allocation (KV replacement next_k/next_v, attn_rot, and compute buffers).
                const int rc = llama_decode(ctx.get(), batch);
                llama_synchronize(ctx.get());
                const uint32_t q8_n = kv->get_n_layers_quantized();
                sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                                 dgpu.strict_alloc_refusals > 0 &&
                                 q8_n >= expected_q8_min && q8_n <= expected_q8_max &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::SSD) == 0,
                                 (std::string(tag) + ": strict overage recovery kept all 8 layers resident and preserved 1024").c_str()) && sub_ok;
            }
            {
                std::lock_guard<std::mutex> lk(dgpu.alloc_mtx);
                dgpu.pass_vram_required_bytes  = 0;
                dgpu.pass_vk_heap_mode         = false;
                dgpu.strict_heap_admission     = false;
                dgpu.strict_kv_admission       = false;
                dgpu.strict_heap_min_alloc     = 0;
                dgpu.report_admission_headroom = true;
            }
            return sub_ok;
        };

        {
            host_fixture fixture(opts, /*unified=*/false);
            ok = fixture.ok && ok;
            // 10m-1: 12 MiB over budget (usage=76 MiB, budget=64 MiB) + 6.21 MiB compute buffer = 18.21 MiB deficit
            //        (<= 30 MiB aggregate), single-layer saving 3.75 MiB < 12 MiB overage -> reclaimable=0, 0 conversions, 0 spills, no throw!
            ok = run_f12_subcase("10m-1", 64 * MiB, 76 * MiB, 8 * MiB, /*report=*/true,
                                 /*expected_reclaimable=*/0, /*expected_ubatch=*/640, 0, 0) && ok;
            // 10m-2: 2 MiB over budget (usage=130 MiB, budget=128 MiB) + 6.21 MiB compute buffer = 8.21 MiB deficit;
            //        3.75 MiB single-layer saving >= 2 MiB overage -> strict admission passes on next_k, next_v,
            //        attn_rot, AND compute buffers, keeping all 8 layers resident and preserving 1024!
            ok = run_f12_subcase("10m-2", 128 * MiB, 130 * MiB, 5 * MiB, /*report=*/true,
                                 /*expected_reclaimable=*/30 * MiB - 16 * KiB, /*expected_ubatch=*/1024, 2, 8) && ok;
            // 10m-3: Unestablished admission headroom (report_headroom=false) -> reclaimable=0, 0 conversions!
            ok = run_f12_subcase("10m-3", 64 * MiB, 66 * MiB, 5 * MiB, /*report=*/false,
                                 /*expected_reclaimable=*/0, /*expected_ubatch=*/640, 0, 0) && ok;
        }

        // 10n-unit (F12 unified CUDA + shared-DRAM staging):
        //   Exact unified-memory boundary: 1,024 MiB effective reserve, 2 MiB VMM pages, 16,384 cells,
        //   8 KV heads x 128 head_dim (1024 width). Each layer holds 64 MiB F16 -> two 18 MiB Q8_0 stores
        //   (28 MiB store saving) while staging two live 17 MiB host Q8 copies (34 MiB) on the SAME pool.
        //   - 960 MiB free (64 MiB below reserve): refuses conversion, both F16 layers stay intact.
        //   - 1025 MiB free (1 MiB above reserve, but 1 + 28 = 29 MiB < 34 MiB live staging -> V would fail
        //     5 MiB short and throw): refuses BEFORE releasing either F16 store!
        //   - 1030 MiB free (6 MiB above reserve -> 6 + 28 == 34 MiB exact boundary): commits both K and V
        //     cleanly while all 34 MiB staging is charged to the same pool and 1024 MiB reserve is enforced!
        {
            fake_fit_gpu ugpu("FakeUnifiedCudaF12", GGML_BACKEND_DEVICE_TYPE_GPU, 2048 * MiB, 4096 * MiB);
            ugpu.track_allocations           = true;
            ugpu.shares_host_memory_override = true;
            ugpu.commit_granularity_bytes    = 2 * MiB;
            ugpu.enforce_reserve_on_commit   = true;
            ugpu.charge_shared_kv_staging    = true;

            auto model = make_model(/*layers=*/2, /*n_head_kv=*/8, /*head_dim_k=*/128, /*head_dim_v=*/128);
            model->hparams.n_ctx_train = 32768;

            auto kv = std::make_unique<llama_kv_cache>(
                *model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false,
                /*unified=*/true, /*kv_size=*/32768, /*n_seq_max=*/1, /*n_pad=*/1,
                /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, llama_memory_i::layer_filter_cb{}, llama_memory_i::layer_reuse_cb{},
                "", /*n_grow=*/16384, &ugpu.device);
            auto budget = std::make_shared<llama_kv_spill_budget>();
            budget->dynamic_q8 = true;
            budget->host_buft  = llama_kv_growable_buft(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
            budget->device_limit[&ugpu.device]  = 4096 * MiB;
            budget->device_shared[&ugpu.device] = true;
            budget->host_limit                  = 4096 * MiB;

            ok = require(kv->set_kv_spill(budget) && kv->get_size() == 16384 && kv->get_n_layers_quantized() == 0,
                         "10n-unit: prepared 2-layer 16384-cell width-1024 unified-CUDA F16 KV") && ok;

            // Case 1: 960 MiB free vs 1024 MiB reserve (overage = 64 MiB).
            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.free_vram               = 960 * MiB;
                ugpu.admission_reserve_bytes = 1024 * MiB;
            }
            int64_t freed = 999;
            ok = require(kv->reclaimable_device_f16_bytes(&ugpu.device) == 0 &&
                         !kv->compress_one_device_f16_layer(&ugpu.device, &freed) &&
                         freed == 0 && kv->get_n_layers_quantized() == 0 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2,
                         "10n-unit: unified CUDA 960 MiB free vs 1024 MiB reserve refuses conversion intact") && ok;

            // Case 2: 1025 MiB free vs 1024 MiB reserve (1 MiB above reserve, 34 MiB shared staging > 29 MiB).
            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.free_vram = 1025 * MiB;
            }
            freed = 999;
            ok = require(kv->reclaimable_device_f16_bytes(&ugpu.device) == 0 &&
                         !kv->compress_one_device_f16_layer(&ugpu.device, &freed) &&
                         freed == 0 && kv->get_n_layers_quantized() == 0 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                         ugpu.shared_staging_held == 0,
                         "10n-unit: unified CUDA 1025 MiB free refuses before releasing F16 when 34 MiB staging would fail V") && ok;

            // Case 3: 1030 MiB free vs 1024 MiB reserve (6 MiB above reserve -> exact 34 MiB staging boundary).
            //         Rotation for head_dim 128: nrot_k=128 (64 KiB) + nrot_v=64 (16 KiB) = 80 KiB.
            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.free_vram = 1030 * MiB;
            }
            ok = require(kv->reclaimable_device_f16_bytes(&ugpu.device) == 2 * 28 * MiB - 80 * KiB,
                         "10n-unit: 1030 MiB free qualifies both layers with exact net savings (56 MiB - 80 KiB rot)") && ok;
            size_t free_before = 0, total = 0;
            ggml_backend_dev_memory(&ugpu.device, &free_before, &total);
            freed = 0;
            const bool conv_ok = kv->compress_one_device_f16_layer(&ugpu.device, &freed);
            size_t free_after = 0;
            ggml_backend_dev_memory(&ugpu.device, &free_after, &total);
            ok = require(conv_ok && freed == int64_t(28 * MiB - 80 * KiB) &&
                         freed == int64_t(free_after) - int64_t(free_before) &&
                         kv->get_n_layers_quantized() == 1 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                         ugpu.shared_staging_held == 0,
                         "10n-unit: 1030 MiB free commits both K & V above reserve while 34 MiB staging is live") && ok;
        }

        // 10n-grow-shared (shared-GPU growth without host or SSD spill):
        //   Mirrors production fit_context on a shared-GPU-only host (unified multi-sequence,
        //   n_seq_max=2, host_spill=false, host_buft=nullptr, device_shared=true, no SSD dir).
        //   A) At 1,025 MiB free vs 1,024 MiB reserve: grow_cells(32768) must refuse cleanly
        //      without throwing or dropping K/V, leaving live F16 rows bit-exact and tier/budget
        //      accounting untouched.
        //   B) At 1,030 MiB free vs 1,024 MiB reserve: tight-memory Q8_0 conversion succeeds cleanly
        //      and grows the cache with readable Q8_0 live rows and exact budget accounting.
        //   C) With admission headroom unreported and a mid-conversion V commit refusal (still
        //      host_buft=nullptr): emergency host Q8_0 preservation keeps live rows readable without
        //      throwing and maintains consistent tier & budget accounting.
        {
            const uint32_t init_cells = 16384;
            const int64_t  row_ne0    = 1024;
            const size_t   f16_row    = ggml_row_size(GGML_TYPE_F16, row_ne0);
            const size_t   q8_row     = ggml_row_size(GGML_TYPE_Q8_0, row_ne0);
            const uint32_t probe_rows = 4;

            auto make_pattern = [&](uint32_t il, int kind) {
                std::vector<float> vals(size_t(row_ne0) * probe_rows);
                for (uint32_t r = 0; r < probe_rows; ++r) {
                    for (int64_t c = 0; c < row_ne0; ++c) {
                        vals[size_t(r) * size_t(row_ne0) + size_t(c)] =
                            0.125f * float(((il * 7 + kind * 13 + r * 3 + c) % 15) - 7);
                    }
                }
                return vals;
            };
            auto seed_probe_rows = [&](llama_kv_cache & kv_ref) {
                ggml_context_ptr vctx(ggml_init({ ggml_tensor_overhead() * 16, nullptr, true }));
                const llama_kv_cache::slot_info sinfo = { 0, 0, { 0 }, { {} } };
                for (uint32_t il = 0; il < 2; ++il) {
                    for (int kind = 0; kind < 2; ++kind) {
                        const auto pat = make_pattern(il, kind);
                        std::vector<ggml_fp16_t> raw(pat.size());
                        ggml_fp32_to_fp16_row(pat.data(), raw.data(), int64_t(pat.size()));
                        ggml_tensor * t = kind == 0 ? kv_ref.get_k(vctx.get(), il, init_cells, sinfo)
                                                    : kv_ref.get_v(vctx.get(), il, init_cells, sinfo);
                        ggml_backend_tensor_set(t, raw.data(), 0, raw.size() * sizeof(ggml_fp16_t));
                    }
                }
            };
            auto verify_probe_rows = [&](llama_kv_cache & kv_ref, fake_fit_gpu & mock_gpu, float tol) -> bool {
                bool prev_charge = false;
                {
                    std::lock_guard<std::mutex> lk(mock_gpu.alloc_mtx);
                    prev_charge = mock_gpu.charge_shared_kv_staging;
                    mock_gpu.charge_shared_kv_staging = false;
                }
                bool rows_ok = true;
                for (uint32_t il = 0; il < 2 && rows_ok; ++il) {
                    for (int kind = 0; kind < 2; ++kind) {
                        const auto expect = make_pattern(il, kind);
                        const auto got    = dequant_layer_to_unrotated_f32(kv_ref, kind, int32_t(il), probe_rows, row_ne0);
                        if (got.size() != expect.size()) {
                            rows_ok = false;
                            break;
                        }
                        for (size_t i = 0; i < expect.size(); ++i) {
                            if (!std::isfinite(got[i]) || std::fabs(got[i] - expect[i]) > tol) {
                                rows_ok = false;
                                break;
                            }
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mock_gpu.alloc_mtx);
                    mock_gpu.charge_shared_kv_staging = prev_charge;
                }
                return rows_ok;
            };

            // Subcases A (1,025 MiB refusal) and B (1,030 MiB tight-memory conversion + growth)
            fake_fit_gpu ugpu("FakeUnifiedCudaGrowShared", GGML_BACKEND_DEVICE_TYPE_GPU, 2048 * MiB, 4096 * MiB);
            ugpu.track_allocations           = true;
            ugpu.shares_host_memory_override = true;
            ugpu.commit_granularity_bytes    = 2 * MiB;
            ugpu.enforce_reserve_on_commit   = true;
            ugpu.charge_shared_kv_staging    = true;

            auto model = make_model(/*layers=*/2, /*n_head_kv=*/8, /*head_dim_k=*/128, /*head_dim_v=*/128);
            model->hparams.n_ctx_train = 32768;

            auto kv = std::make_unique<llama_kv_cache>(
                *model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false,
                /*unified=*/true, /*kv_size=*/32768, /*n_seq_max=*/2, /*n_pad=*/1,
                /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, llama_memory_i::layer_filter_cb{}, llama_memory_i::layer_reuse_cb{},
                "", /*n_grow=*/init_cells, &ugpu.device);
            auto budget = std::make_shared<llama_kv_spill_budget>();
            budget->dynamic_q8 = true;
            budget->host_spill = false;
            budget->host_buft  = nullptr; // exact production shared-GPU fit_context setting
            budget->device_limit[&ugpu.device]  = 4096 * MiB;
            budget->device_shared[&ugpu.device] = true;
            budget->host_limit                  = 4096 * MiB;

            ok = require(kv->set_kv_spill(budget) && kv->get_size() == init_cells && kv->get_n_layers_quantized() == 0,
                         "10n-grow-shared: prepared 2-seq unified shared-GPU F16 KV with null host_buft") && ok;
            seed_probe_rows(*kv);

            const size_t f16_total_bytes = size_t(2) * (f16_row * 2) * init_cells;
            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.free_vram               = 1025 * MiB;
                ugpu.admission_reserve_bytes = 1024 * MiB;
            }
            bool threw_a = false;
            bool grew_a  = true;
            try {
                grew_a = kv->grow_cells(32768);
            } catch (...) {
                threw_a = true;
            }
            ok = require(!threw_a && !grew_a &&
                         kv->get_size() == init_cells &&
                         kv->get_n_layers_quantized() == 0 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                         ugpu.shared_staging_held == 0 &&
                         budget->device_used[&ugpu.device] == f16_total_bytes &&
                         budget->host_used == f16_total_bytes &&
                         budget->total_spilled_layers == 0 &&
                         verify_probe_rows(*kv, ugpu, 0.0f),
                         "10n-grow-shared-A: 1025 MiB grow_cells refuses cleanly intact with bit-exact F16 rows") && ok;

            // Subcase B: 1,030 MiB free preserves the exact tight-memory conversion boundary:
            //   grow_cells(32768) converts both F16 layers cleanly to RESIDENT Q8_0 (+56 MiB - 80 KiB
            //   net freed, leaving 61.92 MiB above reserve < 72 MiB needed for 32768 Q8 cells), then
            //   with +12 MiB more headroom grow_cells(32768) completes cleanly with intact Q8_0 rows.
            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.free_vram = 1030 * MiB;
            }
            const bool grew_b1 = kv->grow_cells(32768);
            const size_t q8_total_16k = size_t(2) * (q8_row * 2) * init_cells;
            ok = require(!grew_b1 &&
                         kv->get_size() == init_cells &&
                         kv->get_n_layers_quantized() == 2 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                         ugpu.shared_staging_held == 0 &&
                         budget->device_used[&ugpu.device] == q8_total_16k &&
                         budget->host_used == q8_total_16k &&
                         budget->total_spilled_layers == 0 &&
                         verify_probe_rows(*kv, ugpu, 0.05f),
                         "10n-grow-shared-B1: 1030 MiB tight-memory conversion commits both Q8_0 layers cleanly") && ok;
            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.free_vram += 12 * MiB;
            }
            const bool grew_b2 = kv->grow_cells(32768);
            const size_t q8_total_32k = size_t(2) * (q8_row * 2) * 32768;
            ok = require(grew_b2 &&
                         kv->get_size() == 32768 &&
                         kv->get_n_layers_quantized() == 2 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                         budget->device_used[&ugpu.device] == q8_total_32k &&
                         budget->host_used == q8_total_32k &&
                         budget->total_spilled_layers == 0 &&
                         verify_probe_rows(*kv, ugpu, 0.05f),
                         "10n-grow-shared-B2: subsequent grow_cells(32768) completes cleanly with intact Q8_0 rows") && ok;

            // Subcase C: Headroom unreported + mid-conversion V commit refusal with null host_buft
            // must preserve live Q8_0 rows in emergency host RAM instead of throwing with cleared stores.
            fake_fit_gpu ugpu_c("FakeUnifiedCudaGrowEmg", GGML_BACKEND_DEVICE_TYPE_GPU, 2048 * MiB, 4096 * MiB);
            ugpu_c.track_allocations           = true;
            ugpu_c.shares_host_memory_override = true;
            ugpu_c.commit_granularity_bytes    = 2 * MiB;
            ugpu_c.enforce_reserve_on_commit   = true;
            ugpu_c.report_admission_headroom   = false;

            auto kv_c = std::make_unique<llama_kv_cache>(
                *model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false,
                /*unified=*/true, /*kv_size=*/32768, /*n_seq_max=*/2, /*n_pad=*/1,
                /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, llama_memory_i::layer_filter_cb{}, llama_memory_i::layer_reuse_cb{},
                "", /*n_grow=*/init_cells, &ugpu_c.device);
            auto budget_c = std::make_shared<llama_kv_spill_budget>();
            budget_c->dynamic_q8 = true;
            budget_c->host_spill = false;
            budget_c->host_buft  = nullptr;
            budget_c->device_limit[&ugpu_c.device]  = 4096 * MiB;
            budget_c->device_shared[&ugpu_c.device] = true;
            budget_c->host_limit                    = 4096 * MiB;

            ok = require(kv_c->set_kv_spill(budget_c) && kv_c->get_size() == init_cells,
                         "10n-grow-shared-C: prepared unreported-headroom shared-GPU F16 KV") && ok;
            seed_probe_rows(*kv_c);

            // Releasing 64 MiB F16 lifts 984 MiB -> 1,048 MiB (24 MiB above 1,024 MiB reserve):
            // K Q8_0 commits 18 MiB (leaving 6 MiB), then V Q8_0 needs 18 MiB and fails.
            {
                std::lock_guard<std::mutex> lk(ugpu_c.alloc_mtx);
                ugpu_c.free_vram               = 984 * MiB;
                ugpu_c.admission_reserve_bytes = 1024 * MiB;
            }
            // First refuse the second host store. K alone cannot preserve the layer.
            // Use a local copy of the buffer type so the CPU backend stays unchanged.
            {
                struct host_limit {
                    ggml_backend_buffer_type_t cpu;
                    unsigned allocations;
                } limit{llama_kv_growable_buft(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)), 0};
                ggml_backend_buffer_type limited = *limit.cpu;
                limited.context = &limit;
                limited.iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t bytes) -> ggml_backend_buffer_t {
                    auto & state = *static_cast<host_limit *>(buft->context);
                    return ++state.allocations == 1 ? ggml_backend_buft_alloc_buffer(state.cpu, bytes) : nullptr;
                };
                budget_c->host_buft = &limited;
                const bool grew = kv_c->grow_cells(32768);
                budget_c->host_buft = nullptr;
                ok = require(!grew && limit.allocations == 2 && kv_c->get_size() == init_cells &&
                             kv_c->get_n_layers_quantized() == 0 &&
                             kv_c->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                             budget_c->device_used[&ugpu_c.device] == f16_total_bytes &&
                             budget_c->host_used == f16_total_bytes && budget_c->total_spilled_layers == 0 &&
                             verify_probe_rows(*kv_c, ugpu_c, 0.0f),
                             "10n-grow-shared-C: host V refusal preserves both resident F16 stores for retry") && ok;
            }
            bool threw_c = false;
            bool grew_c  = true;
            try {
                grew_c = kv_c->grow_cells(32768);
            } catch (...) {
                threw_c = true;
            }
            const uint32_t res_c   = kv_c->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT);
            const uint32_t host_c  = kv_c->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST);
            const uint32_t q8_c    = kv_c->get_n_layers_quantized();
            const uint32_t cells_c = kv_c->get_size();
            const size_t expect_dev_c  = size_t(res_c) * (q8_c > host_c ? q8_row : f16_row) * 2 * cells_c;
            const size_t expect_host_c = expect_dev_c + size_t(host_c) * (q8_row * 2) * cells_c;
            ok = require(!threw_c && grew_c &&
                         cells_c == 32768 &&
                         host_c == 1 && res_c == 1 && q8_c == 2 &&
                         budget_c->total_spilled_layers == host_c &&
                         budget_c->device_used[&ugpu_c.device] == expect_dev_c &&
                         budget_c->host_used == expect_host_c &&
                         verify_probe_rows(*kv_c, ugpu_c, 0.05f),
                         "10n-grow-shared-C: unreported-headroom V refusal preserves readable Q8_0 in host RAM without throwing") && ok;

            // Subcase D (GPU-only admission pool on UMA, e.g. Vulkan VK_EXT_memory_budget or Metal
            // currentAllocatedSize at 0 MiB free while host RAM has room): plain CPU host staging
            // does NOT consume the GPU admission counter (`admission_includes_host == false`), so
            // proactive Q8_0 compression and reclaimable_device_f16_bytes() must succeed at 0 MiB
            // free instead of refusing every layer and keeping resident F16.
            {
                ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
                auto * cpu_inc_host = cpu_reg ? reinterpret_cast<ggml_backend_dev_admission_includes_host_fn>(
                    ggml_backend_reg_get_proc_address(cpu_reg, GGML_BACKEND_DEV_ADMISSION_INCLUDES_HOST_PROC_NAME)) : nullptr;
                ok = require(cpu_inc_host != nullptr && cpu_inc_host(cpu_dev),
                             "10n-grow-shared-D: CPU backend reports admission_includes_host == true") && ok;

                fake_fit_gpu igpu_d("FakeVulkanUmaZeroFree", GGML_BACKEND_DEVICE_TYPE_IGPU, 2048 * MiB, 4096 * MiB);
                igpu_d.track_allocations         = true;
                igpu_d.commit_granularity_bytes  = 64 * KiB;
                igpu_d.enforce_reserve_on_commit = false;
                igpu_d.charge_shared_kv_staging  = false; // GPU-only admission counter (Vulkan/Metal UMA)

                auto kv_d = std::make_unique<llama_kv_cache>(
                    *model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false,
                    /*unified=*/true, /*kv_size=*/32768, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, llama_memory_i::layer_filter_cb{}, llama_memory_i::layer_reuse_cb{},
                    "", /*n_grow=*/init_cells, &igpu_d.device);
                auto budget_d = std::make_shared<llama_kv_spill_budget>();
                budget_d->dynamic_q8 = true;
                budget_d->host_spill = false;
                budget_d->host_buft  = nullptr;
                budget_d->device_limit[&igpu_d.device]    = 4096 * MiB;
                budget_d->device_q8_limit[&igpu_d.device] = 0; // proactive soft ceiling (as when homed experts fill GPU)
                budget_d->device_shared[&igpu_d.device]   = true;
                budget_d->host_limit                      = 4096 * MiB;

                ok = require(kv_d->set_kv_spill(budget_d) && kv_d->get_size() == init_cells &&
                             kv_d->get_n_layers_quantized() == 0,
                             "10n-grow-shared-D: prepared GPU-only-admission UMA F16 KV") && ok;
                seed_probe_rows(*kv_d);

                {
                    std::lock_guard<std::mutex> lk(igpu_d.alloc_mtx);
                    igpu_d.free_vram = 0;
                }
                igpu_d.report_admission_includes_host = false;
                ok = require(kv_d->reclaimable_device_f16_bytes(&igpu_d.device) == 0,
                             "10n-grow-shared-D: a shared backend without the optional proc still charges host staging") && ok;
                igpu_d.report_admission_includes_host = true;
                // Each 16,384-cell F16 layer is 64 MiB -> 34 MiB Q8_0 (30 MiB saved/layer, 80 KiB rot).
                ok = require(kv_d->reclaimable_device_f16_bytes(&igpu_d.device) == 2 * 30 * MiB - 80 * KiB,
                             "10n-grow-shared-D: GPU-only UMA admission reports full Q8 savings at 0 MiB free") && ok;
                const bool grew_d = kv_d->grow_cells(32768);
                ok = require(grew_d &&
                             kv_d->get_size() == 32768 &&
                             kv_d->get_n_layers_quantized() == 2 &&
                             kv_d->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                             kv_d->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                             budget_d->device_used[&igpu_d.device] == q8_total_32k &&
                             budget_d->host_used == q8_total_32k &&
                             budget_d->total_spilled_layers == 0 &&
                             verify_probe_rows(*kv_d, igpu_d, 0.05f),
                             "10n-grow-shared-D: UMA GPU-only admission at 0 MiB free compresses to RESIDENT Q8_0 and grows") && ok;
            }

            // Subcase E (defer_homes_evict retry): When Q8_0 compression is genuinely refused under
            // tight unified-CUDA admission headroom (1,025 MiB free vs 1,024 MiB reserve) while
            // evictable homed expert layers exist, grow_cells() must not deadlock behind
            // defer_homes_evict=true — it must retry commit() allowing homes eviction to succeed.
            {
                fake_fit_gpu ugpu_e("FakeUnifiedCudaDeferRetry", GGML_BACKEND_DEVICE_TYPE_GPU, 2048 * MiB, 4096 * MiB);
                ugpu_e.track_allocations           = true;
                ugpu_e.shares_host_memory_override = true;
                ugpu_e.commit_granularity_bytes    = 2 * MiB;
                ugpu_e.enforce_reserve_on_commit   = true;
                ugpu_e.charge_shared_kv_staging    = true;

                auto kv_e = std::make_unique<llama_kv_cache>(
                    *model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans=*/false, /*offload=*/false,
                    /*unified=*/true, /*kv_size=*/32768, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, llama_memory_i::layer_filter_cb{}, llama_memory_i::layer_reuse_cb{},
                    "", /*n_grow=*/init_cells, &ugpu_e.device);
                auto budget_e = std::make_shared<llama_kv_spill_budget>();
                budget_e->dynamic_q8 = true;
                budget_e->host_spill = false;
                budget_e->host_buft  = nullptr;
                budget_e->device_limit[&ugpu_e.device]  = 4096 * MiB;
                budget_e->device_shared[&ugpu_e.device] = true;
                budget_e->host_limit                    = 4096 * MiB;

                ok = require(kv_e->set_kv_spill(budget_e) && kv_e->get_size() == init_cells &&
                             kv_e->get_n_layers_quantized() == 0,
                             "10n-grow-shared-E: prepared unified-CUDA F16 KV with evictable homes") && ok;
                seed_probe_rows(*kv_e);

                int deferred_calls = 0;
                int evicted_layers = 0;
                kv_e->set_commit([&](size_t, size_t device_bytes, bool, const std::function<bool()> & allocate) {
                    if (allocate()) {
                        return true;
                    }
                    if (device_bytes && budget_e->defer_homes_evict) {
                        ++deferred_calls;
                        return false;
                    }
                    if (device_bytes && evicted_layers == 0) {
                        ++evicted_layers;
                        {
                            std::lock_guard<std::mutex> lk(ugpu_e.alloc_mtx);
                            ugpu_e.free_vram += 256 * MiB;
                        }
                        return allocate();
                    }
                    return false;
                });

                {
                    std::lock_guard<std::mutex> lk(ugpu_e.alloc_mtx);
                    ugpu_e.free_vram               = 1025 * MiB;
                    ugpu_e.admission_reserve_bytes = 1024 * MiB;
                }
                const bool grew_e = kv_e->grow_cells(32768);
                const size_t f16_total_32k = size_t(2) * (f16_row * 2) * 32768;
                ok = require(grew_e &&
                             deferred_calls == 1 &&
                             evicted_layers == 1 &&
                             kv_e->get_size() == 32768 &&
                             kv_e->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                             kv_e->get_n_layers_in_tier(llama_kv_cache::kv_tier::HOST) == 0 &&
                             budget_e->device_used[&ugpu_e.device] == f16_total_32k &&
                             budget_e->host_used == f16_total_32k &&
                             verify_probe_rows(*kv_e, ugpu_e, 0.0f),
                             "10n-grow-shared-E: grow_cells retries commit without defer_homes_evict when Q8_0 compression is refused") && ok;
            }
        }

        // 10n-e2e-1..10n-e2e-3: End-to-end prefill refit on unified-CUDA shared pool (8 attention layers,
        //   24,576 cells x width 128, 2 MiB VMM pages, 128 MiB effective reserve):
        //   each layer holds 12 MiB F16 -> 8 MiB Q8_0 (4 MiB saving) with 6.375 MiB live shared staging
        //   (needs >= 2.375 MiB above the 128 MiB reserve for both K and V to commit cleanly!).
        auto run_unified_f12_subcase = [&](const char * tag,
                                           size_t init_free_vram,
                                           size_t expected_reclaimable,
                                           uint32_t expected_ubatch,
                                           uint32_t expected_q8_min,
                                           uint32_t expected_q8_max) -> bool {
            fake_fit_gpu ugpu(std::string("FakeUnifiedCudaE2E_") + tag, GGML_BACKEND_DEVICE_TYPE_GPU, 256 * MiB, 512 * MiB);
            ugpu.track_allocations           = true;
            ugpu.shares_host_memory_override = true;
            ugpu.commit_granularity_bytes    = 2 * MiB;
            ugpu.enforce_reserve_on_commit   = true;
            ugpu.charge_shared_kv_staging    = true;

            llama_model_params mp = llama_model_default_params();
            ggml_backend_dev_t devs[2] = { &ugpu.device, nullptr };
            mp.devices       = devs;
            mp.n_gpu_layers  = 999;
            mp.defer_experts = true;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(moe16_path.string().c_str(), mp), llama_model_free);
            if (!require(bool(model), (std::string(tag) + ": loaded 16-layer MoE on unified CUDA GPU").c_str())) { return false; }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 0;
            cp.n_batch         = 1024;
            cp.n_ubatch        = 1024;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.n_threads       = 1;
            cp.n_threads_batch = 1;
            cp.ssd_options     = opts16.get();

            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!require(bool(ctx), (std::string(tag) + ": created 16-layer MoE context").c_str())) { return false; }

            auto * kv = get_kv(ctx.get());
            if (!require(kv != nullptr && kv->get_can_dynamic_q8() &&
                         llama_ssd_prefill_phase(ctx.get(), true, 24576, 24576) &&
                         kv->get_size() >= 24576 &&
                         kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                         kv->get_n_layers_quantized() == 0,
                         (std::string(tag) + ": prepared 8 resident 24576-cell F16 KV layers").c_str())) {
                return false;
            }

            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.free_vram               = init_free_vram;
                ugpu.admission_reserve_bytes = 128 * MiB;
                ugpu.fail_alloc_over_free    = true;
                ugpu.fail_alloc_min_size     = 0;
                ugpu.strict_alloc_refusals   = 0;
            }

            bool sub_ok = true;
            sub_ok = require(ctx->get_memory()->reclaimable_device_f16_bytes(&ugpu.device) == expected_reclaimable,
                             (std::string(tag) + ": reclaimable respects unified reserve and shared staging").c_str()) && sub_ok;

            std::vector<llama_token> tokens(1024, 1);
            llama_batch batch = llama_batch_get_one(tokens.data(), 1024);
            if (expected_q8_max == 0) {
                const bool ok_1024 = ctx->reserve_graph_ubatch(1024, 24576);
                sub_ok = require(!ok_1024 && ugpu.strict_alloc_refusals > 0 &&
                                 kv->get_n_layers_quantized() == 0 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                                 ugpu.shared_staging_held == 0,
                                 (std::string(tag) + ": 1024 refusal kept all 8 F16 layers intact without throw").c_str()) && sub_ok;
                {
                    std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                    ugpu.fail_alloc_min_size   = 4 * MiB;
                    ugpu.strict_alloc_refusals = 0;
                }
                const int rc = llama_decode(ctx.get(), batch);
                llama_synchronize(ctx.get());
                sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                                 ugpu.strict_alloc_refusals > 0 &&
                                 kv->get_n_layers_quantized() == 0 &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8,
                                 (std::string(tag) + ": refit completed cleanly with 0 conversions and intact F16").c_str()) && sub_ok;
            } else {
                const int rc = llama_decode(ctx.get(), batch);
                llama_synchronize(ctx.get());
                const uint32_t q8_n = kv->get_n_layers_quantized();
                sub_ok = require(rc == 0 && llama_n_ubatch(ctx.get()) == expected_ubatch &&
                                 ugpu.strict_alloc_refusals > 0 &&
                                 q8_n >= expected_q8_min && q8_n <= expected_q8_max &&
                                 kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 8 &&
                                 ugpu.shared_staging_held == 0,
                                 (std::string(tag) + ": unified recovery committed above reserve with live staging and preserved 1024").c_str()) && sub_ok;
            }
            {
                std::lock_guard<std::mutex> lk(ugpu.alloc_mtx);
                ugpu.fail_alloc_over_free      = false;
                ugpu.enforce_reserve_on_commit = false;
                ugpu.charge_shared_kv_staging  = false;
                ugpu.admission_reserve_bytes   = 0;
            }
            return sub_ok;
        };

        {
            host_fixture fixture(opts, /*unified=*/true);
            ok = fixture.ok && ok;
            // 10n-e2e-1: Over-reserve (120 MiB free < 128 MiB reserve) -> 0 conversions, refits cleanly.
            ok = run_unified_f12_subcase("10n-e2e-1", 120 * MiB, /*reclaimable=*/0, /*ubatch=*/640, 0, 0) && ok;
            // 10n-e2e-2: Above reserve (129 MiB free = +1 MiB) but < 2.375 MiB needed for 6.375 MiB live staging -> 0 conversions.
            ok = run_unified_f12_subcase("10n-e2e-2", 129 * MiB, /*reclaimable=*/0, /*ubatch=*/640, 0, 0) && ok;
            // 10n-e2e-3: Recoverable (131 MiB free = +3 MiB >= 2.375 MiB staging margin; 6.21 MiB compute buffer needs 3.21 MiB
            //            more -> 1 layer frees 4 MiB - 16 KiB while staging is charged against the same pool) -> preserves 1024!
            ok = run_unified_f12_subcase("10n-e2e-3", 131 * MiB, /*reclaimable=*/32 * MiB - 16 * KiB, /*ubatch=*/1024, 1, 8) && ok;
        }
    }

    return ok;
}

// Test 11: End-to-end soft_q8_limit preserves runtime_headroom + prefill compute headroom on a
//   shared-memory GPU with homed experts: short KV stays lossless F16, while KV growing into
//   the runtime_headroom band proactively compresses to Q8_0 before graph allocation fails.
bool test_soft_q8_limit_preserves_prefill_headroom(const std::filesystem::path & moe_path, const llama_ssd_options * opts) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    // 11a: 32 MiB free on a 256 MiB unified GPU -> runtime_headroom = 256 MiB / 16 = 16 MiB.
    // With ~30 MiB hard limit and ~1 MiB homed experts:
    //   - without prefill headroom: soft_q8_limit ≈ 29 MiB (16 MiB F16 KV stays uncompressed, starving headroom!)
    //   - with prefill headroom:    soft_q8_limit ≈ 13 MiB (8 MiB F16 stays lossless; 16 MiB compresses to Q8_0!)
    {
        fake_fit_gpu igpu("FakeHeadroomUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 32 * MiB, 256 * MiB);
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "11a: loaded tiny moe model")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "11a: created SSD MoE context")) { return false; }

        auto * mem = ctx->get_memory();
        auto * kv  = dynamic_cast<llama_kv_cache *>(mem);
        if (!kv) {
            if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
                kv = hyb->get_mem_attn();
            }
        }
        if (!require(kv != nullptr && kv->get_can_dynamic_q8(), "11a: dynamic Q8 KV armed")) { return false; }

        // 8192 cells = 8 MiB F16 <= soft (~12 MiB): stays lossless F16.
        ok = require(kv->grow_cells(8192) && kv->get_n_layers_quantized() == 0,
                     "11a: 8 MiB F16 KV below soft_q8_limit stays lossless F16") && ok;
        // 16384 cells = 16 MiB F16 > soft (~12 MiB, yet < hard - held ≈ 31 MiB): proactively compresses to Q8_0!
        ok = require(kv->grow_cells(16384) && kv->get_n_layers_quantized() > 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "11a: 16 MiB F16 KV proactively compresses to RESIDENT Q8_0 to preserve runtime_headroom") && ok;
    }

    // 11b: Context-sized one-pass MoE configuration (n_batch = n_ubatch = 32768) with all 4 trunk
    //      routed layers held: causal prefill caps the effective target at 2048 tokens (granularity 1),
    //      NOT 32768. Both the cold estimate (~6 MiB instead of 96 MiB) and the measured prefill_memo
    //      estimate (~12.4 MiB instead of ~198 MiB) must price the effective capped target so KV stays
    //      lossless F16 until the effective headroom (16 MiB runtime reserve + capped prefill graph) is
    //      actually needed.
    {
        ok = require(llama_prefill_target_ubatch(32768, 32768,   1, true, 0) == 2048 &&
                     llama_prefill_target_ubatch(32768, 32768, 384, true, 0) == 1920 &&
                     llama_prefill_target_ubatch(32768, 32768,   1, true, 1) == 32768,
                     "11b: llama_prefill_target_ubatch enforces trunk residency cap and granularity") && ok;

        fake_fit_gpu igpu("FakeContextMaxUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 56 * MiB, 256 * MiB);
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
        mp.devices       = devs;
        mp.n_gpu_layers  = 999;
        mp.defer_experts = true;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
        if (!require(bool(model), "11b: loaded tiny moe model")) { return false; }

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 0;
        cp.n_batch         = 32768;
        cp.n_ubatch        = 32768;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!require(bool(ctx), "11b: created context-sized SSD MoE context")) { return false; }

        auto * mem = ctx->get_memory();
        auto * kv  = dynamic_cast<llama_kv_cache *>(mem);
        if (!kv) {
            if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
                kv = hyb->get_mem_attn();
            }
        }
        const auto * ehomes = model->expert_homes();
        ok = require(llama_n_ctx(ctx.get()) == 32768 && ehomes != nullptr &&
                     ehomes->total_layers_before(4) == 4 && ehomes->held_layers_before(4) == 4,
                     "11b: n_ctx=32768 with all 4 trunk routed layers held") && ok;
        if (!require(kv != nullptr && kv->get_can_dynamic_q8(), "11b: dynamic Q8 KV armed")) { return false; }

        // Cold estimate: soft ≈ 55.8 - 0.8 - (16 + 5.8) = 33.2 MiB (would be 0 if scaled to 32768!).
        // 16384 cells (16 MiB F16) must stay 100% lossless F16.
        ok = require(llama_ssd_prefill_phase(ctx.get(), true, 16384, 16384) &&
                     kv->get_size() >= 16384 && kv->get_n_layers_quantized() == 0,
                     "11b: cold soft_q8_limit caps at 2048 tokens so 16 MiB F16 KV stays uncompressed") && ok;

        // Populate prefill_memo via a 1024-token prompt reserve (~6.2 MiB -> ~6.2 KiB/tok -> ~12.4 MiB
        // at effective target 2048, so soft ≈ 55.8 - 0.8 - (16 + 12.2) = 26.8 MiB; would be 0 at 32768!).
        ok = require(ctx->reserve_graph_ubatch(1024, 16384),
                     "11b: 1024-token prompt reserve succeeded and populated prefill_memo") && ok;
        ok = require(kv->grow_cells(24576) && kv->get_n_layers_quantized() == 0,
                     "11b: measured prefill_memo caps at 2048 tokens so 24 MiB F16 KV stays uncompressed") && ok;
        // 32768 cells (32 MiB F16 > ~26.8 MiB effective soft limit) compresses proactively to Q8_0!
        ok = require(kv->grow_cells(32768) && kv->get_n_layers_quantized() > 0 &&
                     kv->get_n_layers_in_tier(llama_kv_cache::kv_tier::RESIDENT) == 2 &&
                     !kv->has_ssd_backing(),
                     "11b: 32 MiB F16 KV proactively compresses to RESIDENT Q8_0 once effective headroom is needed") && ok;
    }

    return ok;
}

// Test 12 (F1): A decode graph built over mapped RAM-cache slots that fits GPU working set only after
// reserve_compute_graph() calls release_host_imports() must invalidate and rebuild against the new slot
// generation (CPU expert path) instead of allocating/executing tensors backed by freed slot buffers.
bool test_mapped_slots_release_rebuilds_decode_graph(const std::filesystem::path & moe_path, const llama_ssd_options * opts) {
    bool ok = true;
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;

    fake_fit_gpu igpu("FakeSlotsUnifiedGPU", GGML_BACKEND_DEVICE_TYPE_IGPU, 64 * MiB, 256 * MiB);
    igpu.enable_slot_mapping   = true;
    igpu.slot_map_charge_bytes = 2 * MiB;
    igpu.enable_ssd_provider(0);

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
    mp.devices       = devs;
    mp.n_gpu_layers  = 999;
    mp.defer_experts = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(moe_path.string().c_str(), mp), llama_model_free);
    if (!require(bool(model), "12: loaded tiny moe model")) { return false; }

    // Keep all routed layers off GPU homes so decode exercises the RAM-cache slot mapping path.
    if (llama_expert_homes * homes = model->expert_homes()) {
        for (size_t il = 0; il < model->layers.size(); ++il) {
            if (model->layers[il].ffn_down_exps) {
                homes->add_tensor(int(il), nullptr, model->layers[il].ffn_down_exps);
            }
        }
        homes->finish();
    }

    struct eval_counts {
        int resolve_ops  = 0;
        int cpu_sink_ops = 0;
    } counts;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 8192;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = 1;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.ssd_options     = opts;
    cp.cb_eval         = [](ggml_tensor * t, bool ask, void * ud) {
        auto & c = *static_cast<eval_counts *>(ud);
        if (ask && t->op == GGML_OP_CUSTOM) {
            if (t->type == GGML_TYPE_I32) { ++c.resolve_ops; }
            else { ++c.cpu_sink_ops; }
        }
        return false;
    };
    cp.cb_eval_user_data = &counts;

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!require(bool(ctx), "12: created SSD MoE context for mapped-slot rebuild test")) { return false; }

    auto * mem = ctx->get_memory();
    if (!require(mem != nullptr, "12: located KV memory")) { return false; }

    auto run_tokens = [&](llama_pos p0, int32_t n_tok, bool all_logits = false) -> int {
        llama_batch batch = llama_batch_init(n_tok, 0, 1);
        for (int32_t i = 0; i < n_tok; ++i) {
            batch.token[i]     = (llama_token) ((p0 + i) % 32 + 1);
            batch.pos[i]       = p0 + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (all_logits || i + 1 == n_tok) ? 1 : 0;
        }
        batch.n_tokens = n_tok;
        const int rc = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        return rc;
    };

    // Prompt pass -> opens decode phase cleanly.
    ok = require(llama_ssd_prefill_phase(ctx.get(), true, 4, 4), "12: begin prompt phase") && ok;
    ok = require(run_tokens(0, 4) == 0, "12: prompt pass decoded") && ok;
    ok = require(llama_ssd_prefill_phase(ctx.get(), false, 0, 0), "12: end prompt phase") && ok;

    // Decode token 1 populates cache / starts async mapping; token 2 executes in mapped slots.
    ok = require(run_tokens(4, 1) == 0, "12: decode token 1 succeeded") && ok;
    counts = {};
    ok = require(run_tokens(5, 1) == 0, "12: decode token 2 succeeded") && ok;
    ok = require(counts.resolve_ops > 0 && counts.cpu_sink_ops == 0 &&
                 igpu.slot_maps_created >= 4 && igpu.slot_maps_freed == 0,
                 "12: decode token 2 ran in mapped RAM-cache slots") && ok;

    // Commit 4096 tokens into KV with non-FA attention so n_kv outgrows the initial decode compute buffer
    // (needs_realloc=true inside process_ubatch() -> reserve_compute_graph()), then tighten free_vram so the
    // graph only fits after release_host_imports() drops the 4 mapped slot buffers (returning 8 MiB).
    ok = require(apply_tokens(*mem, model->vocab, model->hparams.n_embd, 6, 4096),
                 "12: committed KV tokens to trigger compute buffer realloc on 1-token decode") && ok;
    {
        std::lock_guard<std::mutex> lk(igpu.alloc_mtx);
        igpu.free_vram = 32 * KiB;
    }
    counts = {};
    ok = require(run_tokens(4102, 1) == 0,
                 "12: decode graph rebuilt on CPU path and succeeded after releasing slot mappings") && ok;
    ok = require(igpu.slot_maps_freed >= 4 && counts.resolve_ops == 0 && counts.cpu_sink_ops > 0,
                 "12: release_host_imports dropped mappings and rebuilt graph without dangling slot tensors") && ok;

    return ok;
}

// Test 13 (F6): Retaining prompt compute buffers across decode on unified memory must NOT let
// host-pressure scratch admission inside ggml_backend_sched_reserve_cpu_work() destroy the
// scheduler mid-traversal via shrink_idle_compute_buffers().
bool test_retained_sched_survives_cpu_scratch_reclaim(const std::filesystem::path & directory) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    // Use Q4_K for ffn_down_shexp.weight so CPU MUL_MAT has non-zero cplan.work_size
    // (row_size(Q8_K, nelements(src1)) + CACHE_LINE_SIZE * n_threads), guaranteeing that
    // raising n_threads from 1 -> 16 on 1-token decode strictly grows work_size above the
    // 2-token prompt pass and enters ggml_backend_cpu_allocate_work() -> host->take().
    const auto f6_path = directory / "tiny-moe-f6-q4k.gguf";
    if (!write_tiny_moe_gguf(f6_path, /*n_expert=*/2, /*n_layer=*/4, /*shexp_q4k=*/true)) {
        return false;
    }
    std::string escaped;
    for (char c : f6_path.string()) {
        if (c == '\\' || c == '"') { escaped.push_back('\\'); }
        escaped.push_back(c);
    }
    const std::string expert_src = "[\"" + escaped + "\"]";
    const llama_ssd_override ovs[] = {
        { "expert.source", expert_src.c_str() },
    };
    char err[256] = {};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, ovs, 1, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    if (!require(bool(opts), "13: created SSD options for Q4_K shexp F6 model")) { return false; }

    host_fixture fixture(opts.get(), /*unified=*/true);
    ok = fixture.ok && ok;

    fake_fit_gpu igpu("FakeRetainedSchedF6", GGML_BACKEND_DEVICE_TYPE_IGPU, 128 * MiB, 256 * MiB);
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
    mp.devices       = devs;
    mp.n_gpu_layers  = 999;
    mp.defer_experts = true;
    // Place one Q4_K shared FFN matmul on CPU so every decode graph has a CPU split whose scratch
    // work_size grows when n_threads increases, while all routed experts remain homed on GPU so
    // end_prefill() retains the prompt compute buffers (cpu_prefill_compute_retained == true).
    const llama_model_tensor_buft_override buft_ovs[] = {
        { "blk\\.0\\.ffn_down_shexp\\.weight", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    mp.tensor_buft_overrides = buft_ovs;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(f6_path.string().c_str(), mp), llama_model_free);
    if (!require(bool(model), "13: loaded tiny moe model with Q4_K CPU shared-FFN split")) { return false; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = 1;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    cp.ssd_options     = opts.get();

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!require(bool(ctx), "13: created unified SSD context for retained-scheduler F6 test")) { return false; }

    auto run_tokens = [&](llama_pos p0, int32_t n_tok) -> int {
        llama_batch batch = llama_batch_init(n_tok, 0, 1);
        for (int32_t i = 0; i < n_tok; ++i) {
            batch.token[i]     = (llama_token) ((p0 + i) % 32 + 1);
            batch.pos[i]       = p0 + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (i + 1 == n_tok) ? 1 : 0;
        }
        batch.n_tokens = n_tok;
        const int rc = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        return rc;
    };

    // Short 2-token prompt pass -> release prefill phase: when host headroom is readable and >= 3x
    // compute, end_prefill() retains compute buffers (cpu_prefill_compute_retained == true).
    // CPU work_size after 2 tokens at 1 thread is 2*292 + 64 = 648 bytes.
    ok = require(llama_ssd_prefill_phase(ctx.get(), true, 2, 2), "13: begin 2-token prompt phase") && ok;
    ok = require(run_tokens(0, 2) == 0, "13: 2-token prompt pass decoded") && ok;
    ok = require(llama_ssd_prefill_phase(ctx.get(), false, 0, 0), "13: end prompt phase") && ok;

    // Decode 1 token at 1 thread (work_size = 292 + 64 = 356 <= 648) so the decode graph with its
    // CPU split is cached on `sched`.
    ok = require(run_tokens(2, 1) == 0, "13: initial 1-thread decode succeeded") && ok;
    ggml_backend_sched_t retained_sched = ctx->get_sched();
    ok = require(retained_sched != nullptr && model->expert_homes() && model->expert_homes()->held_bytes() > 0,
                 "13: scheduler is alive and routed experts are held before scratch growth") && ok;

    // Check whether host headroom is readable before raising the peer reserve.
    bool host_headroom_readable = false;
    {
        llama_ssd_context probe_peer(*opts);
        ssd::host::client_config base_cfg;
        base_cfg.unified = true;
        const auto base_conf = probe_peer.host->configure(base_cfg);
        ok = require(bool(base_conf), "13: configured baseline peer on shared arbiter") && ok;
        const auto base_measured = probe_peer.host->measure(0, /*full_boost=*/true);
        host_headroom_readable = base_measured && base_measured.value.surplus() >= (16 * MiB);
    }

    // Raise host pressure on the shared process arbiter via a fresh peer client with a 1 TiB reserve
    // so ggml_backend_cpu_allocate_work() -> host->take() synchronously invokes ctx's homes_reclaimer
    // while ggml_backend_sched_reserve_cpu_work() traverses splits.
    {
        llama_ssd_context pressure_peer(*opts);
        ssd::host::client_config pcfg;
        pcfg.unified       = true;
        pcfg.reserve_bytes = 1024ull << 30; // 1 TiB -> forces surplus == 0 -> invokes homes_reclaimer
        const auto pconf = pressure_peer.host->configure(pcfg);
        ok = require(bool(pconf), "13: configured high-reserve peer to force synchronous homes_reclaimer") && ok;

        // Grow CPU threads 1 -> 16 so cplan.work_size = 292 + 16*64 = 1316 > 648 and enters
        // ggml_backend_cpu_allocate_work() -> host->take() inside ggml_backend_sched_reserve_cpu_work().
        // homes_reclaimer must fire (evicting routed expert layers: held_bytes == 0), while
        // in_sched_scratch_reserve blocks shrink_idle_compute_buffers() so `sched` stays alive!
        llama_set_n_threads(ctx.get(), 16, 16);
        const int rc_pressured = run_tokens(3, 1);
        ok = require(rc_pressured == 0 && model->expert_homes()->held_bytes() == 0 &&
                     ctx->get_sched() == retained_sched,
                     "13 (F6): scratch growth ran homes_reclaimer while keeping retained scheduler alive mid-traversal") && ok;

        // Now trigger ctx's own host->take() OUTSIDE process_ubatch() (idle): when host headroom
        // was readable (so end_prefill retained compute buffers), shrink_idle_compute_buffers()
        // must drop `sched` cleanly now that in_sched_scratch_reserve is false.
        const auto idle_ticket = ctx->host_take(1 * MiB);
        (void) idle_ticket;
        if (host_headroom_readable) {
            ok = require(ctx->get_sched() == nullptr,
                         "13 (F6): idle host pressure cleanly reclaimed retained compute scheduler") && ok;
        }
    }

    // Once host pressure lifts, restore single-threaded execution and verify clean decode.
    llama_set_n_threads(ctx.get(), 1, 1);
    ok = require(run_tokens(4, 1) == 0,
                 "13 (F6): subsequent decode after pressure cleared succeeded cleanly") && ok;

    return ok;
}

bool write_tiny_minicpm5_moe_gguf(const std::filesystem::path & path, uint32_t n_expert, uint32_t n_layer = 4) {
    constexpr uint32_t n_embd   = 256;
    constexpr uint32_t n_ff     = 256;
    constexpr uint32_t n_head   = 4;
    constexpr uint32_t n_kv     = 2;
    constexpr uint32_t head_dim = n_embd / n_head; // 64
    constexpr uint32_t n_used   = 1;
    constexpr uint32_t n_vocab  = 64;
    constexpr uint32_t n_train  = 4096;

    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", "minicpm5_moe");
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "no_vocab");
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.vocab_size", n_vocab);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.context_length", n_train);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.embedding_length", n_embd);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.block_count", n_layer);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.feed_forward_length", n_ff);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.leading_dense_block_count", 0);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.expert_feed_forward_length", n_ff);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.expert_count", n_expert);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.expert_used_count", n_used);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.expert_shared_count", 0);
    gguf_set_val_f32(gguf.get(), "minicpm5_moe.expert_weights_scale", 1.0f);
    gguf_set_val_bool(gguf.get(), "minicpm5_moe.expert_weights_norm", true);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.attention.head_count", n_head);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.attention.key_length", head_dim);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.attention.value_length", head_dim);
    gguf_set_val_f32(gguf.get(), "minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "minicpm5_moe.rope.dimension_count", head_dim);

    const size_t ctx_bytes = (size_t(32) << 20) + size_t(n_expert) * (size_t(1) << 20);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> w(ggml_init({ ctx_bytes, nullptr, false }), ggml_free);
    if (!require(w != nullptr, "14 (F2): alloc tiny minicpm5_moe ggml context")) {
        return false;
    }
    const auto add1 = [&](const std::string & name, int64_t ne0) {
        auto * t = ggml_new_tensor_1d(w.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
        return t;
    };
    const auto add2 = [&](const std::string & name, int64_t ne0, int64_t ne1) {
        auto * t = ggml_new_tensor_2d(w.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
        return t;
    };
    const auto add3_q4k = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2) {
        auto * t = ggml_new_tensor_3d(w.get(), GGML_TYPE_Q4_K, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gguf.get(), t);
        return t;
    };

    auto * tok = add2("token_embd.weight", n_embd, n_vocab);
    auto * tok_f32 = static_cast<float *>(tok->data);
    for (int64_t i = 0; i < ggml_nelements(tok); ++i) {
        tok_f32[i] = det_signal(i + 71) * 0.25f;
    }
    add1("output_norm.weight", n_embd);
    add2("output.weight", n_embd, n_vocab);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add1(p + "attn_norm.weight", n_embd);
        add2(p + "attn_q.weight", n_embd, head_dim * n_head);
        add2(p + "attn_k.weight", n_embd, head_dim * n_kv);
        add2(p + "attn_v.weight", n_embd, head_dim * n_kv);
        add2(p + "attn_output.weight", head_dim * n_head, n_embd);
        add2(p + "attn_gate.weight", n_embd, head_dim * n_head);
        add1(p + "ffn_norm.weight", n_embd);
        add2(p + "ffn_gate_inp.weight", n_embd, n_expert);
        add1(p + "exp_probs_b.bias", n_expert);
        add3_q4k(p + "ffn_gate_exps.weight", n_embd, n_ff, n_expert);
        add3_q4k(p + "ffn_up_exps.weight", n_embd, n_ff, n_expert);
        add3_q4k(p + "ffn_down_exps.weight", n_ff, n_embd, n_expert);
    }
    return require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "14 (F2): write tiny minicpm5_moe gguf");
}

// Test 14 (F2): Lazy device-tap materialization via llama_get_embeddings_layer_inp() under
// unified-memory host pressure must NOT let shrink_idle_compute_buffers() destroy the retained
// scheduler / gf_res_prev while live layer-input tensors are being allocated and copied.
bool test_retained_sched_survives_layer_inp_host_reclaim(const std::filesystem::path & directory) {
    bool ok = true;
    constexpr size_t MiB = size_t(1) << 20;

    const auto f2_path = directory / "tiny-moe-f2-layer-inp.gguf";
    if (!write_tiny_minicpm5_moe_gguf(f2_path, /*n_expert=*/2, /*n_layer=*/4)) {
        return false;
    }
    std::string escaped;
    for (char c : f2_path.string()) {
        if (c == '\\' || c == '"') { escaped.push_back('\\'); }
        escaped.push_back(c);
    }
    const std::string expert_src = "[\"" + escaped + "\"]";
    const llama_ssd_override ovs[] = {
        { "expert.source", expert_src.c_str() },
    };
    char err[256] = {};
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> opts(
        llama_ssd_options_create(nullptr, ovs, 1, nullptr, err, sizeof(err)),
        llama_ssd_options_free);
    if (!require(bool(opts), "14 (F2): created SSD options")) { return false; }

    host_fixture fixture(opts.get(), /*unified=*/true);
    ok = fixture.ok && ok;

    fake_fit_gpu igpu("FakeRetainedLayerInpF2", GGML_BACKEND_DEVICE_TYPE_IGPU, 128 * MiB, 256 * MiB);
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { &igpu.device, nullptr };
    mp.devices       = devs;
    mp.n_gpu_layers  = 999;
    mp.defer_experts = true;

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(f2_path.string().c_str(), mp), llama_model_free);
    if (!require(bool(model), "14 (F2): loaded tiny moe model")) { return false; }

    auto make_ctx = [&](bool lazy) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 1024;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_seq_max       = 1;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        cp.ssd_options     = opts.get();
        std::unique_ptr<llama_context, decltype(&llama_free)> c(
            llama_init_from_model(model.get(), cp), llama_free);
        if (c) {
            llama_set_embeddings_layer_inp(c.get(), 0, true);
            llama_set_embeddings_layer_inp_lazy(c.get(), lazy);
        }
        return c;
    };

    auto run_tokens = [](llama_context * c, llama_pos p0, int32_t n_tok) -> int {
        llama_batch batch = llama_batch_init(n_tok, 0, 1);
        for (int32_t i = 0; i < n_tok; ++i) {
            batch.token[i]     = (llama_token) ((p0 + i) % 32 + 1);
            batch.pos[i]       = p0 + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (i + 1 == n_tok) ? 1 : 0;
        }
        batch.n_tokens = n_tok;
        const int rc = llama_decode(c, batch);
        llama_batch_free(batch);
        return rc;
    };

    // Reference non-lazy run to capture expected layer-0 input floats on token pos=2.
    std::vector<float> ref_tap(256, 0.0f);
    {
        auto ref_ctx = make_ctx(/*lazy=*/false);
        if (!require(bool(ref_ctx), "14 (F2): created reference context")) { return false; }
        ok = require(run_tokens(ref_ctx.get(), 0, 2) == 0, "14 (F2): ref prompt decoded") && ok;
        ok = require(run_tokens(ref_ctx.get(), 2, 1) == 0, "14 (F2): ref decode succeeded") && ok;
        llama_synchronize(ref_ctx.get());
        const float * ptr = llama_get_embeddings_layer_inp(ref_ctx.get(), 0);
        if (!require(ptr != nullptr, "14 (F2): ref layer-0 tap non-null")) { return false; }
        ref_tap.assign(ptr, ptr + 256);
        bool any_nonzero = false;
        for (float v : ref_tap) {
            if (v != 0.0f) { any_nonzero = true; break; }
        }
        ok = require(any_nonzero, "14 (F2): ref layer-0 tap contains non-zero embedding signal") && ok;
    }

    // Lazy run with retained compute buffers + host pressure forcing synchronous homes_reclaimer.
    auto ctx = make_ctx(/*lazy=*/true);
    if (!require(bool(ctx), "14 (F2): created lazy unified SSD context")) { return false; }

    ok = require(llama_ssd_prefill_phase(ctx.get(), true, 2, 2), "14 (F2): begin 2-token prompt phase") && ok;
    ok = require(run_tokens(ctx.get(), 0, 2) == 0, "14 (F2): 2-token prompt pass decoded") && ok;
    ok = require(llama_ssd_prefill_phase(ctx.get(), false, 0, 0), "14 (F2): end prompt phase") && ok;
    ok = require(run_tokens(ctx.get(), 2, 1) == 0, "14 (F2): 1-token lazy decode succeeded") && ok;

    ggml_backend_sched_t retained_sched = ctx->get_sched();
    ok = require(retained_sched != nullptr && model->expert_homes() && model->expert_homes()->held_bytes() > 0,
                 "14 (F2): scheduler is alive and routed experts are held before on-demand tap materialization") && ok;

    bool host_headroom_readable = false;
    {
        llama_ssd_context probe_peer(*opts);
        ssd::host::client_config base_cfg;
        base_cfg.unified = true;
        const auto base_conf = probe_peer.host->configure(base_cfg);
        ok = require(bool(base_conf), "14 (F2): configured baseline peer on shared arbiter") && ok;
        const auto base_measured = probe_peer.host->measure(0, /*full_boost=*/true);
        host_headroom_readable = base_measured && base_measured.value.surplus() >= (16 * MiB);
    }

    {
        llama_ssd_context pressure_peer(*opts);
        ssd::host::client_config pcfg;
        pcfg.unified       = true;
        pcfg.reserve_bytes = 1024ull << 30; // 1 TiB -> forces surplus == 0 -> invokes homes_reclaimer
        const auto pconf = pressure_peer.host->configure(pcfg);
        ok = require(bool(pconf), "14 (F2): configured high-reserve peer") && ok;

        // First on-demand host materialization allocates buf_layer_inp_host via host_take().
        // homes_reclaimer must fire (evicting routed experts), while in_layer_inp_read prevents
        // shrink_idle_compute_buffers() from dropping `sched` / `gf_res_prev` before the copy completes.
        const float * got = llama_get_embeddings_layer_inp(ctx.get(), 0);
        ok = require(got != nullptr && ctx->get_sched() == retained_sched &&
                     model->expert_homes()->held_bytes() == 0,
                     "14 (F2): on-demand tap materialization ran homes_reclaimer while keeping retained scheduler alive") && ok;
        if (got != nullptr) {
            bool exact = true;
            for (size_t i = 0; i < ref_tap.size(); ++i) {
                if (got[i] != ref_tap[i]) {
                    exact = false;
                    break;
                }
            }
            ok = require(exact, "14 (F2): materialized layer-0 tap matches non-lazy reference bitwise") && ok;
        }

        // Now that in_layer_inp_read has cleared, idle host pressure must cleanly reclaim `sched`.
        const auto idle_ticket = ctx->host_take(1 * MiB);
        (void) idle_ticket;
        if (host_headroom_readable) {
            ok = require(ctx->get_sched() == nullptr,
                         "14 (F2): idle host pressure reclaimed retained scheduler after tap materialization finished") && ok;
        }
    }

    ok = require(run_tokens(ctx.get(), 3, 1) == 0,
                 "14 (F2): subsequent decode after pressure cleared succeeded cleanly") && ok;

    return ok;
}

// 9: restore_dynamic_q8_layers() guards against destructive device/host rollback failure when live
// memory tightens right after releasing old Q8_0 buffers (e.g. Vulkan WDDM memory budget dips).
bool test_q8_restore_rollback_fallback(ggml_backend_t cpu, fake_gpu_growable & gpu, const std::filesystem::path & directory) {
    bool ok = true;
    struct reset_hooks {
        ~reset_hooks() {
            fake_gpu_growable::s_fail_commit  = false;
            fake_gpu_growable::s_commit_calls = 0;
            fake_gpu_growable::s_use_mock_mem = false;
            fake_gpu_growable::s_mock_free    = 0;
            fake_gpu_growable::s_mock_total   = 0;
        }
    } guard;

    constexpr uint32_t n_layer  = 1;
    constexpr uint32_t n_head   = 2;
    constexpr uint32_t head_dim = 64;
    constexpr int64_t  row      = int64_t(n_head) * int64_t(head_dim);
    constexpr uint32_t grow     = 16;
    constexpr uint32_t kv_size  = 64;
    const size_t q8_row  = 2 * ggml_row_size(GGML_TYPE_Q8_0, row);
    const size_t f16_row = 2 * ggml_row_size(GGML_TYPE_F16, row);
    using T = llama_kv_cache::kv_tier;

    auto make_resident_q8_case = [&](std::unique_ptr<llama_model> & model,
                                     std::unique_ptr<llama_kv_cache> & kv,
                                     std::shared_ptr<llama_kv_spill_budget> & budget,
                                     int32_t & spilled_count,
                                     ggml_backend_buffer_type_t host_buft,
                                     size_t init_dev_limit,
                                     size_t init_host_limit) -> bool {
        kv.reset();
        model.reset();
        spilled_count = 0;
        model = make_model(n_layer, n_head, head_dim, head_dim);
        llama_vocab vocab;
        kv.reset(new llama_kv_cache(*model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false,
                /*offload*/ false, /*unified*/ true, kv_size, /*n_seq_max*/ 1, /*n_pad*/ 1, /*n_swa*/ 0,
                LLAMA_SWA_TYPE_NONE, {}, {}, "", grow, &gpu.device));
        budget = std::make_shared<llama_kv_spill_budget>();
        budget->spill_directory            = directory.u8string();
        budget->host_spill                 = true;
        budget->host_buft                  = host_buft;
        budget->dynamic_q8                 = true;
        budget->device_limit[&gpu.device]  = init_dev_limit;
        budget->device_shared[&gpu.device] = false;
        budget->host_limit                 = init_host_limit;
        budget->synchronize                = [&](int32_t delta) { spilled_count += delta; };
        return kv->set_kv_spill(budget) &&
               apply_tokens(*kv, vocab, uint32_t(row), 0, int32_t(grow)) &&
               kv->grow_cells(2 * grow);
    };

    const uint32_t cells = 2 * grow;
    const size_t q8_only_limit = q8_row * cells + 64;
    const size_t ample_limit   = f16_row * kv_size * 4;
    ggml_backend_buffer_type_t cpu_growable = llama_kv_growable_buft(ggml_backend_get_device(cpu));

    // 9a: Live device memory pre-check keeps RESIDENT Q8_0 in place without touching set_committed.
    {
        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, cpu_growable, q8_only_limit, ample_limit),
                     "9a: setup resident Q8_0") && ok;
        ok = require(kv->get_n_layers_in_tier(T::RESIDENT) == 1 && kv->get_n_layers_quantized() == 1,
                     "9a: layer compressed to RESIDENT Q8_0") && ok;
        budget->device_limit[&gpu.device] = ample_limit;
        fake_gpu_growable::s_use_mock_mem = true;
        fake_gpu_growable::s_mock_total   = ample_limit;
        fake_gpu_growable::s_mock_free    = 0; // old_dev (q8) + 0 < new_dev (f16)
        fake_gpu_growable::s_commit_calls = 0;
        kv->clear(true);
        ok = require(kv->get_n_layers_in_tier(T::RESIDENT) == 1 && kv->get_n_layers_quantized() == 1 &&
                     fake_gpu_growable::s_commit_calls == 0 && spilled == 0,
                     "9a: tight live device memory kept RESIDENT Q8_0 without freeing/reallocating") && ok;
        fake_gpu_growable::s_use_mock_mem = false;
    }

    // 9b: Failed RESIDENT F16 upgrade + failed RESIDENT Q8_0 rollback demotes cleanly to HOST Q8_0.
    {
        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, cpu_growable, q8_only_limit, ample_limit),
                     "9b: setup resident Q8_0") && ok;
        budget->device_limit[&gpu.device] = ample_limit;
        fake_gpu_growable::s_fail_commit  = true;
        kv->clear(true);
        fake_gpu_growable::s_fail_commit  = false;
        ok = require(kv->get_n_layers_in_tier(T::HOST) == 1 && kv->get_n_layers_quantized() == 1 &&
                     spilled == 1 && budget->device_used[&gpu.device] == 0 &&
                     budget->host_used == q8_row * cells,
                     "9b: RESIDENT Q8 rollback failure demoted cleanly to HOST Q8_0 with exact accounting") && ok;
        llama_vocab vocab;
        ok = require(apply_tokens(*kv, vocab, uint32_t(row), 0, 4),
                     "9b: cache remained usable after demotion to HOST Q8_0") && ok;
    }

    // 9c: Same RESIDENT rollback failure with host_limit = 0 demotes straight to SSD Q8_0.
    {
        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, cpu_growable, q8_only_limit, 0),
                     "9c: setup resident Q8_0 with host_limit=0") && ok;
        budget->device_limit[&gpu.device] = ample_limit;
        fake_gpu_growable::s_fail_commit  = true;
        kv->clear(true);
        fake_gpu_growable::s_fail_commit  = false;
        ok = require(kv->get_n_layers_in_tier(T::SSD) == 1 && kv->get_n_layers_quantized() == 1 &&
                     spilled == 1 && budget->device_used[&gpu.device] == 0 &&
                     budget->host_used == 0 && kv->has_ssd_backing(),
                     "9c: RESIDENT Q8 rollback failure with host_limit=0 demoted cleanly to SSD Q8_0") && ok;
    }

    // 9d: Failed HOST F16 upgrade + failed HOST Q8_0 rollback demotes cleanly to SSD Q8_0.
    {
        static bool s_fail_host_commit = false;
        static bool (*s_real_set_committed)(ggml_backend_buffer_t, size_t) = fake_gpu_growable::s_cpu_set_committed;
        static size_t (*s_real_get_committed)(ggml_backend_buffer_t)       = fake_gpu_growable::s_cpu_get_committed;
        static size_t (*s_real_get_gran)(ggml_backend_buffer_t)            = fake_gpu_growable::s_cpu_get_commit_granularity;
        s_fail_host_commit = false;
        ggml_backend_reg host_reg = *ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        host_reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, "ggml_backend_buffer_set_committed") == 0) {
                return reinterpret_cast<void *>(+[](ggml_backend_buffer_t buf, size_t bytes) -> bool {
                    return (s_fail_host_commit && bytes > 0) ? false : s_real_set_committed(buf, bytes);
                });
            }
            if (std::strcmp(name, "ggml_backend_buffer_get_committed") == 0) {
                return reinterpret_cast<void *>(s_real_get_committed);
            }
            if (std::strcmp(name, GGML_BACKEND_BUFFER_GET_COMMIT_GRANULARITY_PROC_NAME) == 0) {
                return reinterpret_cast<void *>(s_real_get_gran);
            }
            return nullptr;
        };
        ggml_backend_device host_dev = *ggml_backend_get_device(cpu);
        host_dev.reg = &host_reg;
        ggml_backend_buffer_type host_buft = *cpu_growable;
        host_buft.device = &host_dev;

        std::unique_ptr<llama_model> model;
        std::unique_ptr<llama_kv_cache> kv;
        std::shared_ptr<llama_kv_spill_budget> budget;
        int32_t spilled = 0;
        ok = require(make_resident_q8_case(model, kv, budget, spilled, &host_buft, 0, ample_limit),
                     "9d: setup HOST Q8_0") && ok;
        // Compress on device first if HOST layer started unquantized by shrinking device_limit from q8_only -> 0.
        if (kv->get_n_layers_quantized() == 0) {
            ok = require(make_resident_q8_case(model, kv, budget, spilled, &host_buft, q8_only_limit, ample_limit),
                         "9d: setup resident Q8_0 before moving to HOST") && ok;
            budget->device_limit[&gpu.device] = 0;
            ok = require(kv->grow_cells(2 * grow + grow), "9d: spilled Q8_0 layer to HOST") && ok;
        }
        ok = require(kv->get_n_layers_in_tier(T::HOST) == 1 && kv->get_n_layers_quantized() == 1 && spilled == 1,
                     "9d: layer placed in HOST Q8_0") && ok;
        s_fail_host_commit = true;
        kv->clear(true);
        s_fail_host_commit = false;
        ok = require(kv->get_n_layers_in_tier(T::SSD) == 1 && kv->get_n_layers_quantized() == 1 &&
                     spilled == 1 && budget->host_used == 0 && kv->has_ssd_backing(),
                     "9d: HOST Q8 rollback failure demoted cleanly to SSD Q8_0 without changing spilled delta") && ok;
    }

    return ok;
}

// Test 11: Q8_0 cache rows are stored rotated. The rotation must take the strided V view that a fused QKV
// projection gives (it is written without a norm or RoPE that would make it contiguous).
void fused_qkv_init_tensor(ggml_tensor * t, void *) {
    std::vector<float> values(size_t(ggml_nelements(t)));
    const std::string name = t->name;
    const bool norm = name.find("norm.weight") != std::string::npos;
    uint32_t state = 2166136261u;
    for (const char c : name) { state = (state ^ uint8_t(c)) * 16777619u; }
    for (float & value : values) {
        state = state * 1664525u + 1013904223u;
        value = norm ? 1.0f : (float(state >> 8) / float(1u << 24) - 0.5f) * 0.25f;
    }
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
}

bool test_fused_qkv_rotation() {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_GPTNEOX, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_GPTNEOX));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(256));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(192));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,       true);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mp.devices = devs;
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), fused_qkv_init_tensor, nullptr, mp));
    if (!require(bool(model) && model->layers[0].wqkv && !model->layers[0].wv, "11: load a model with a fused QKV")) {
        return false;
    }

    std::vector<llama_token> tokens(24);
    for (size_t i = 0; i < tokens.size(); ++i) { tokens[i] = llama_token((i * 7 + 3) % 64); }
    std::vector<float> logits[2];
    const ggml_type types[2] = { GGML_TYPE_F16, GGML_TYPE_Q8_0 };
    for (int k = 0; k < 2; ++k) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = types[k];
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!require(bool(ctx), "11: create a context")) { return false; }
        // a prompt, then one token that reads the cached rows
        const int prompt = int(tokens.size()) - 1;
        if (!require(llama_decode(ctx.get(), llama_batch_get_one(tokens.data(), prompt)) == 0 &&
                     llama_decode(ctx.get(), llama_batch_get_one(tokens.data() + prompt, 1)) == 0,
                     "11: decode with a fused QKV")) {
            return false;
        }
        const float * out = llama_get_logits_ith(ctx.get(), -1);
        if (!require(out != nullptr, "11: logits")) { return false; }
        logits[k].assign(out, out + 64);
    }
    double error = 0.0, norm = 0.0;
    for (size_t i = 0; i < logits[0].size(); ++i) {
        const double d = double(logits[1][i]) - double(logits[0][i]);
        error += d * d;
        norm  += double(logits[0][i]) * double(logits[0][i]);
    }
    std::printf("11: fused QKV, Q8_0 against F16 cache: relative error %.5f\n", std::sqrt(error / norm));
    return require(norm > 0.0 && std::sqrt(error / norm) < 0.02, "11: the rotated Q8_0 cache matches the F16 cache");
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    if (!llama_kv_growable_buft(ggml_backend_get_device(cpu))) {
        std::printf("kv_dynamic_q8: skipped, the CPU's cache does not grow here\n");
        ggml_backend_free(cpu);
        return 0;
    }

    std::error_code error;
    const auto directory = std::filesystem::temp_directory_path() /
        ("inferssd-kv-dynamic-q8-test-" + std::to_string(std::rand()));
    std::filesystem::create_directories(directory, error);

    fake_gpu_growable gpu(cpu);

    bool ok = require(!error, "temp spill directory created");
    if (ok) {
        ok = test_hadamard_conversion_equivalence(cpu) && ok;
        ok = test_mixed_layer_attention_accuracy(cpu) && ok;
        ok = test_four_tier_progression(cpu, gpu, directory) && ok;
        ok = test_clear_and_seq_rm_restore(cpu, gpu, directory) && ok;
        ok = test_state_checkpoint_roundtrip() && ok;
        ok = test_ineligible_caches_and_fit_context() && ok;
        ok = test_quota_coordination_and_proactive_q8(cpu, gpu, directory) && ok;
        ok = test_ssd_q8_retention_and_recovery(cpu, gpu, directory) && ok;
        ok = test_ssd_moe_admission(directory) && ok;
        ok = test_q8_restore_rollback_fallback(cpu, gpu, directory) && ok;
        ok = test_fused_qkv_rotation() && ok;
    }

    std::filesystem::remove_all(directory, error);
    ggml_backend_free(cpu);
    if (ok) {
        std::printf("kv_dynamic_q8: ok\n");
    }
    return ok ? 0 : 1;
}
