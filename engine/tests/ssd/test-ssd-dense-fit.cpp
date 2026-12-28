// Regression tests for pre-load Dense GPU placement via common_fit_params():
// 1. A parsed server launch (with 4096-padded tensor_buft_overrides) on a non-streaming discrete
//    GPU with ample host RAM and insufficient VRAM fits n_gpu_layers to actual free VRAM before
//    load, keeps cparams.n_ctx == 0 for automatic SSD KV sizing, and loads cleanly.
// 2. Explicit --fit off leaves params.fit_params == false and user -ngl untouched.
// 3. Explicit -ngl N is preserved (common_fit_params() refuses to overwrite user layer count).
// 4. A single streaming GPU (llama_ssd_device_streams() == true) with ssd_homes=true keeps all
//    layers eligible when non-homed weights + initial KV fit (4a), yet still lets the fitter
//    offload layers when a fixed explicit context exceeds VRAM (4b).
// 5. A non-streaming GPU with ample VRAM for weights + initial 8,192-cell KV keeps all layers on
//    GPU and preserves cparams.n_ctx == 0 even when n_ctx_train (131072) would overflow if static.
// 6. Multi-sequence fixed KV (-np 2 --no-kv-unified -c 0) is NOT treated as elastic.
// 7. A VRAM budget between 4,096-cell and 8,192-cell KV offloads layers so live context init
//    (which commits 8,192 initial grow cells up front) fits within VRAM.
// 8. Larger --fit-ctx minima and smaller model n_ctx_train limits are both respected.
// 9. Single-sequence -c 0 with -fa off (transposed V -> non-growable fixed KV up to 32,768 cells)
//    offloads layers so live context initialization stays within the target VRAM budget while
//    preserving cparams.n_ctx == 0.

#include "arg.h"
#include "common.h"
#include "fit.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-ext.h"
#include "llama-ssd.h"
#include "llama.h"

#if !defined(_WIN32) || !defined(LLAMA_SHARED)
#include "llama-model-loader.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

struct fake_fit_device {
    std::string               name;
    size_t                    free_vram  = 0;
    size_t                    total_vram = 0;
    bool                      streams    = false;
    enum ggml_backend_dev_type type      = GGML_BACKEND_DEVICE_TYPE_GPU;

    ggml_backend_buffer_type buft   = {};
    ggml_backend_reg         reg    = {};
    ggml_backend_device      device = {};
    ggml_backend_dev_t       cpu_dev = nullptr;
    ggml_backend_reg_t       cpu_reg = nullptr;

    static fake_fit_device * from_dev(ggml_backend_dev_t dev) {
        return static_cast<fake_fit_device *>(dev->context);
    }
    static fake_fit_device * from_reg(ggml_backend_reg_t reg) {
        return static_cast<fake_fit_device *>(reg->context);
    }
    static fake_fit_device * from_buft(ggml_backend_buffer_type_t b) {
        return static_cast<fake_fit_device *>(b->device->context);
    }

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static const char * buft_name(ggml_backend_buffer_type_t b) { return from_buft(b)->name.c_str(); }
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

    static const ssd::gpu::provider_v1 * get_stream_provider(ggml_backend_dev_t dev) {
        auto * self = from_dev(dev);
        if (!self || !self->streams) {
            return nullptr;
        }
        static const ssd::gpu::transport_v2 dummy_transport = {};
        static const ssd::gpu::provider_v1 provider = []() {
            ssd::gpu::provider_v1 p = {};
            p.version   = 2;
            p.size      = sizeof(p);
            p.transport = &dummy_transport;
            return p;
        }();
        return &provider;
    }
    static void * reg_get_proc_address(ggml_backend_reg_t reg, const char * proc) {
        auto * self = from_reg(reg);
        if (self && self->streams && std::strcmp(proc, "ggml_backend_ssd_dev_provider_v1") == 0) {
            return reinterpret_cast<void *>(&get_stream_provider);
        }
        return nullptr;
    }

    fake_fit_device(std::string dev_name_in, size_t free_bytes, size_t total_bytes, bool streams_in,
                    enum ggml_backend_dev_type type_in = GGML_BACKEND_DEVICE_TYPE_GPU)
        : name(std::move(dev_name_in)), free_vram(free_bytes), total_vram(total_bytes),
          streams(streams_in), type(type_in) {
        cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        buft = *ggml_backend_cpu_buffer_type();
        buft.iface.get_name = buft_name;
        buft.iface.is_host  = is_host_false;
        buft.device         = &device;

        reg = *cpu_reg;
        reg.iface.get_name         = reg_name;
        reg.iface.get_device_count = reg_dev_count;
        reg.iface.get_device       = reg_dev_get;
        reg.iface.get_proc_address = reg_get_proc_address;
        reg.context                = this;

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

// Write an 8-layer dense LLaMA GGUF (~105 MiB total weights, ~13 MiB/layer) with configurable
// trained context length. At F16 K/V (n_embd=512, 8 layers), KV is 16 KiB/cell:
//   - 4,096 cells   =    64 MiB
//   - 8,192 cells   =   128 MiB (llama_kv_cache::n_grow_default)
//   - 16,384 cells  =   256 MiB
//   - 32,768 cells  =   512 MiB (fixed-cache fit_context() startup cap)
//   - 131,072 cells = 2,048 MiB
void write_dense_test_gguf(const fs::path & path, uint32_t n_layer = 8, uint32_t n_ctx_train = 131072) {
    constexpr int n_embd   = 512;
    constexpr int n_ff     = 1536;
    constexpr int n_head   = 4;
    constexpr int n_vocab  = 259;

    const size_t ctx_bytes = size_t(160) << 20;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ctx_bytes, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "failed to allocate dense test gguf context");

    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", n_ctx_train);
    gguf_set_val_u32(model.get(), "llama.embedding_length", n_embd);
    gguf_set_val_u32(model.get(), "llama.block_count", n_layer);
    gguf_set_val_u32(model.get(), "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(model.get(), "llama.attention.head_count", n_head);
    gguf_set_val_u32(model.get(), "llama.attention.head_count_kv", n_head);
    gguf_set_val_f32(model.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);

    std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
    for (unsigned i = 0; i < 256; ++i) {
        char text[8];
        std::snprintf(text, sizeof(text), "<0x%02X>", i);
        words.emplace_back(text);
    }
    std::vector<const char *> tokens;
    tokens.reserve(words.size());
    for (const auto & w : words) {
        tokens.push_back(w.c_str());
    }
    std::vector<int32_t> types(words.size(), 6);
    types[0] = 2;
    types[1] = types[2] = 3;
    const std::vector<float> scores(words.size(), 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    const auto add_1d = [&](const std::string & name, int ne0) {
        auto * t = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        std::fill_n(static_cast<float *>(t->data), ggml_nelements(t), 0.125f);
        gguf_add_tensor(model.get(), t);
    };
    const auto add_2d = [&](const std::string & name, int ne0, int ne1) {
        auto * t = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::fill_n(static_cast<float *>(t->data), ggml_nelements(t), 0.125f);
        gguf_add_tensor(model.get(), t);
    };

    add_2d("token_embd.weight", n_embd, n_vocab);
    add_1d("output_norm.weight", n_embd);
    add_2d("output.weight", n_embd, n_vocab);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_1d(p + "attn_norm.weight",   n_embd);
        add_2d(p + "attn_q.weight",      n_embd, n_embd);
        add_2d(p + "attn_k.weight",      n_embd, n_embd);
        add_2d(p + "attn_v.weight",      n_embd, n_embd);
        add_2d(p + "attn_output.weight", n_embd, n_embd);
        add_1d(p + "ffn_norm.weight",    n_embd);
        add_2d(p + "ffn_gate.weight",    n_embd, n_ff);
        add_2d(p + "ffn_up.weight",      n_embd, n_ff);
        add_2d(p + "ffn_down.weight",    n_ff,   n_embd);
    }

    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "failed to write dense test gguf");
}

common_params parse_server_args(const std::vector<std::string> & args) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (const auto & a : args) {
        argv.push_back(const_cast<char *>(a.c_str()));
    }
    common_params params;
    require(common_params_parse(int(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SERVER),
            "common_params_parse failed");
    return params;
}

struct temp_dir_guard {
    fs::path path;
    ~temp_dir_guard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

} // namespace

int main() {
    llama_backend_init();

    constexpr size_t MiB = size_t(1) << 20;
    constexpr uint32_t N_LAYER = 8;

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::random_device rd;
    const std::string unique_suffix = std::to_string(stamp) + "-" + std::to_string(rd());
    temp_dir_guard tmp{ fs::temp_directory_path() / ("inferssd-test-ssd-dense-fit-" + unique_suffix) };
    std::error_code ec;
    require(fs::create_directories(tmp.path, ec), "failed to create unique temp directory");

    const fs::path model_path     = tmp.path / "dense-8l.gguf";
    const fs::path model_4k_path  = tmp.path / "dense-8l-4k.gguf";
    const fs::path settings_path  = tmp.path / "settings.ssd";
    write_dense_test_gguf(model_path, N_LAYER, 131072);
    write_dense_test_gguf(model_4k_path, N_LAYER, 4096);
    {
        std::ofstream out(settings_path);
        out << "inferssd-settings 1\n";
    }

    // Check host RAM is ample compared to the ~105 MiB test model (sanity check for Case 1).
    size_t cpu_free = 0, cpu_total = 0;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_memory(cpu_dev, &cpu_free, &cpu_total);
    require(cpu_free > 256 * MiB, "expected ample host RAM for dense fit test");

    // Case 1: Parsed server launch on a non-streaming discrete GPU with ample host RAM and
    // insufficient VRAM (free = 1200 MiB with default 1024 MiB --fit-target => 176 MiB usable,
    // less than full 8-layer weights + 8,192-cell initial KV + compute (~245 MiB), but enough
    // for a partial subset of layers). Verify 4096-padded tensor_buft_overrides works,
    // n_gpu_layers is fitted strictly within (0, N_LAYER + 1), cparams.n_ctx remains 0, and
    // model loads cleanly.
    {
        fake_fit_device non_stream_gpu("FakeNonStreamGPU", 1200 * MiB, 1536 * MiB, /*streams=*/false);
        require(!llama_ssd_device_streams(&non_stream_gpu.device),
                "Case 1: fake non-streaming GPU must report llama_ssd_device_streams() == false");

        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-b", "512",
            "-ub", "512",
            "-np", "1",
        });
        // Confirm server parser padded tensor_buft_overrides to llama_max_tensor_buft_overrides() (4096).
        require(params.tensor_buft_overrides.size() == llama_max_tensor_buft_overrides(),
                "Case 1: expected server parser to pad tensor_buft_overrides");
        require(params.fit_params && params.n_gpu_layers == -1 && params.n_ctx == 0,
                "Case 1: parsed launch must enable fit_params, auto ngl, and elastic n_ctx == 0");
        require(params.ssd_enabled && params.ssd_options != nullptr,
                "Case 1: parsed --ssd-settings must populate ssd_enabled and ssd_options");

        params.devices = { &non_stream_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 1: common_fit_params must succeed on non-streaming GPU with tight VRAM");
        require(mparams.n_gpu_layers > 0 && mparams.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 1: expected partial GPU layer offload (got ngl=" + std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 0,
                "Case 1: SSD elastic context (n_ctx == 0) must be preserved after fitting (got " +
                std::to_string(cparams.n_ctx) + ")");

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            common_model_load(params.model.get_paths(), mparams, params.model.mtp_path),
            llama_model_free);
        require(model != nullptr, "Case 1: fitted model must load cleanly");
    }

    // Case 2: Explicit --fit off preserves user settings without running pre-load fitting.
    {
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "off",
            "-ngl", "99",
            "-c", "0",
            "-np", "1",
        });
        require(!params.fit_params, "Case 2: explicit --fit off must disable fit_params");
        require(params.n_gpu_layers == 99, "Case 2: explicit -ngl 99 must be preserved");
    }

    // Case 3: Explicit -ngl N with --fit on is preserved (fitter refuses to overwrite user -ngl).
    {
        fake_fit_device non_stream_gpu("FakeNonStreamGPU", 1120 * MiB, 1536 * MiB, /*streams=*/false);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "6",
            "-c", "0",
            "-np", "1",
        });
        params.devices = { &non_stream_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_FAILURE,
                "Case 3: common_fit_params must refuse to overwrite explicit -ngl");
        require(mparams.n_gpu_layers == 6,
                "Case 3: explicit -ngl 6 must stay untouched");
        require(cparams.n_ctx == 0,
                "Case 3: elastic n_ctx == 0 must stay untouched when fitting aborts");
    }

    // Case 4a: Single streaming GPU (CUDA/ROCm with llama_ssd_device_streams() == true) with
    // free = 1200 MiB (176 MiB usable above 1024 MiB margin): eligible repeating MUL_MAT matrices
    // (~104 MiB) are homed on CPU via llama_dense_homes, so non-homed GPU weights (~1 MiB) +
    // 8,192-cell initial KV (128 MiB) + compute fit within 176 MiB and all layers stay eligible
    // (n_gpu_layers == -1), whereas a non-streaming GPU at the same 1200 MiB must offload layers.
    {
        fake_fit_device stream_gpu("FakeStreamGPU", 1200 * MiB, 1536 * MiB, /*streams=*/true);
        require(llama_ssd_device_streams(&stream_gpu.device),
                "Case 4a: fake streaming GPU must report llama_ssd_device_streams() == true");

        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        params.devices = { &stream_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 4a: streaming GPU fit must succeed when non-homed weights + initial KV fit");
        require(mparams.n_gpu_layers == -1,
                "Case 4a: streaming GPU must keep n_gpu_layers == -1 (all layers eligible for dense_homes)");
        require(cparams.n_ctx == 0,
                "Case 4a: streaming GPU must preserve elastic n_ctx == 0");

        // Control: non-streaming GPU at identical 1200 MiB free cannot keep all 8 layers (~248 MiB > 176 MiB).
        fake_fit_device non_stream_ctrl("FakeNonStream1200", 1200 * MiB, 1536 * MiB, /*streams=*/false);
        common_params ctrl = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        ctrl.devices = { &non_stream_ctrl.device, nullptr };
        auto ctrl_mp = common_model_params_to_llama(ctrl);
        auto ctrl_cp = common_context_params_to_llama(ctrl);
        const auto ctrl_st = common_fit_params(
            ctrl.model.get_paths(), &ctrl_mp, &ctrl_cp,
            ctrl.tensor_split,
            ctrl.tensor_buft_overrides.data(),
            ctrl.fit_params_target.data(),
            ctrl.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, ctrl.model.mtp_path);
        require(ctrl_st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 4a control: non-streaming fit must succeed");
        require(ctrl_mp.n_gpu_layers > 0 && ctrl_mp.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 4a control: non-streaming GPU at 1200 MiB must offload layers (got ngl=" +
                std::to_string(ctrl_mp.n_gpu_layers) + ")");
    }

    // Case 4b: Same streaming GPU with explicit fixed context (-c 131072 -fa off -np 1 -ngl auto):
    // transposed V disables KV growth so fixed KV needs 2,048 MiB >> 176 MiB usable. Streaming
    // must NOT bypass the budget for fixed allocations; the fitter must reduce n_gpu_layers.
    {
        fake_fit_device stream_gpu("FakeStreamGPUFixedKV", 1200 * MiB, 1536 * MiB, /*streams=*/true);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "131072",
            "-fa", "off",
            "-np", "1",
        });
        params.devices = { &stream_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 4b: streaming GPU with oversized fixed KV must fit by adjusting placement");
        require(mparams.n_gpu_layers >= 0 && mparams.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 4b: streaming GPU must NOT keep all layers when fixed KV exceeds VRAM (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 131072,
                "Case 4b: explicit -c 131072 must remain unchanged");
    }

    // Case 5: Non-streaming GPU with enough VRAM for all weights (~105 MiB) + 8,192-cell initial
    // KV (128 MiB) + compute (~15 MiB) => 1320 MiB free (296 MiB usable), far below static
    // 131,072-cell KV (2,048 MiB). Under single-sequence elastic SSD KV, all layers stay on GPU
    // and cparams.n_ctx remains 0.
    {
        fake_fit_device roomy_gpu("FakeRoomyNonStreamGPU", 1320 * MiB, 1536 * MiB, /*streams=*/false);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        params.devices = { &roomy_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 5: roomy non-streaming GPU must succeed");
        require(mparams.n_gpu_layers == -1,
                "Case 5: all layers must stay on GPU when weights + 8192-cell KV fit (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 0,
                "Case 5: elastic n_ctx == 0 must not be clamped when static n_ctx_train KV would overflow");
    }

    // Case 6: Fixed multi-sequence KV (-np 2 --no-kv-unified -c 0) on the same 1320 MiB GPU must
    // NOT be treated as elastic: live llama_context allocates all 2 * 65,536 cells up front
    // (2,048 MiB F16 KV alone), so the fitter must offload layers rather than keeping all 8 on GPU.
    {
        fake_fit_device roomy_gpu("FakeRoomyFixedMultiSeq", 1320 * MiB, 1536 * MiB, /*streams=*/false);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-np", "2",
            "--no-kv-unified",
        });
        params.devices = { &roomy_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 6: multi-sequence fixed-KV fit must succeed");
        require(mparams.n_gpu_layers >= 0 && mparams.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 6: fixed multi-sequence KV must NOT keep all layers on GPU (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
    }

    // Case 7: VRAM budget strictly between 4,096-cell KV (~184 MiB total) and 8,192-cell initial
    // KV (~248 MiB total): 1232 MiB free (208 MiB usable above 1024 MiB margin). The fitter must
    // account for the 8,192-cell initial KV allocation and offload layers; loading the model and
    // initializing a live SSD context must succeed with actual GPU allocation <= 208 MiB.
    {
        constexpr size_t margin_bytes = size_t(1024) * MiB;
        constexpr size_t usable_bytes = size_t(208) * MiB;
        fake_fit_device mid_gpu("FakeMidNonStreamGPU", margin_bytes + usable_bytes, 1536 * MiB, /*streams=*/false);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-b", "512",
            "-ub", "512",
            "-np", "1",
        });
        params.devices = { &mid_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 7: fit between 4096-cell and 8192-cell budgets must succeed");
        require(mparams.n_gpu_layers > 0 && mparams.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 7: must offload layers for 8192-cell initial KV (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 0,
                "Case 7: elastic n_ctx == 0 must be preserved");

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            common_model_load(params.model.get_paths(), mparams, params.model.mtp_path),
            llama_model_free);
        require(model != nullptr, "Case 7: fitted model must load cleanly");

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cparams), llama_free);
        require(ctx != nullptr, "Case 7: live SSD context must initialize cleanly after fitting");

        const auto breakdown = llama_get_memory_breakdown(ctx.get());
        size_t gpu_total = 0;
        for (const auto & [buft, mb] : breakdown) {
            if (!ggml_backend_buft_is_host(buft) && ggml_backend_buft_get_device(buft) == &mid_gpu.device) {
                gpu_total += mb.total();
            }
        }
        require(gpu_total > 0 && gpu_total <= usable_bytes,
                "Case 7: live GPU footprint (" + std::to_string(gpu_total / MiB) +
                " MiB) must stay within usable VRAM budget (" + std::to_string(usable_bytes / MiB) + " MiB)");

        llama_token toks[4] = { 1, 2, 3, 4 };
        llama_batch batch = llama_batch_get_one(toks, 4);
        require(llama_decode(ctx.get(), batch) == 0, "Case 7: llama_decode must succeed on fitted live context");
    }

    // Case 8: Respect both larger requested --fit-ctx minima and smaller model n_ctx_train limits.
    // 8a: With --fit-ctx 16384 (256 MiB KV + 105 MiB weights > 296 MiB usable on 1320 MiB GPU),
    //     fitter must honor the larger minimum and offload layers.
    // 8b: On a 4,096-context model (64 MiB KV + 105 MiB weights + ~15 MiB compute <= 208 MiB usable
    //     on 1232 MiB GPU), probing clamps to n_ctx_train (4,096) so all layers stay on GPU.
    {
        fake_fit_device roomy_gpu("FakeRoomyMinCtx", 1320 * MiB, 1536 * MiB, /*streams=*/false);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "--fit-ctx", "16384",
            "-np", "1",
        });
        params.devices = { &roomy_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS, "Case 8a: fit with --fit-ctx 16384 must succeed");
        require(mparams.n_gpu_layers > 0 && mparams.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 8a: larger --fit-ctx 16384 must offload layers (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
    }
    {
        fake_fit_device mid_gpu("FakeMid4kModel", 1232 * MiB, 1536 * MiB, /*streams=*/false);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_4k_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        params.devices = { &mid_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS, "Case 8b: fit on 4K-trained model must succeed");
        require(mparams.n_gpu_layers == -1,
                "Case 8b: probe must clamp to n_ctx_train=4096 so all layers fit in 208 MiB (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 0, "Case 8b: elastic n_ctx == 0 must be preserved");
    }

    // Case 9 (F5): Single-sequence -c 0 with -fa off on the 1320 MiB (296 MiB usable) GPU.
    // Disabling Flash Attention transposes V on this LLaMA model, making the KV cache fixed
    // (non-growable): live fit_context() commits up to 32,768 cells up front (512 MiB for all 8
    // layers, exceeding 296 MiB before weights). The fitter must detect !can_grow via the memory
    // module, account for the 32,768-cell fixed startup allocation, offload layers while keeping
    // cparams.n_ctx == 0, and produce a live context whose GPU breakdown stays within 296 MiB.
    {
        constexpr size_t margin_bytes = size_t(1024) * MiB;
        constexpr size_t usable_bytes = size_t(296) * MiB;
        fake_fit_device fa_off_gpu("FakeFixedSingleSeqGPU", margin_bytes + usable_bytes, 1536 * MiB, /*streams=*/false);
        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-fa", "off",
            "-b", "32",
            "-ub", "32",
            "-np", "1",
        });
        params.devices = { &fa_off_gpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 9: single-sequence -fa off fit must succeed");
        require(mparams.n_gpu_layers > 0 && mparams.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 9: fixed-KV (-fa off) single-sequence launch must offload layers (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 0,
                "Case 9: caller's -c 0 must remain preserved for fixed-KV single-sequence launch");

        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            common_model_load(params.model.get_paths(), mparams, params.model.mtp_path),
            llama_model_free);
        require(model != nullptr, "Case 9: fitted -fa off model must load cleanly");

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cparams), llama_free);
        require(ctx != nullptr, "Case 9: live -fa off SSD context must initialize cleanly");
        require(llama_n_ctx(ctx.get()) == 32768,
                "Case 9: live fixed-KV context must commit 32,768 cells up front (got n_ctx=" +
                std::to_string(llama_n_ctx(ctx.get())) + ")");

        const auto breakdown = llama_get_memory_breakdown(ctx.get());
        size_t gpu_total = 0;
        for (const auto & [buft, mb] : breakdown) {
            if (!ggml_backend_buft_is_host(buft) && ggml_backend_buft_get_device(buft) == &fa_off_gpu.device) {
                gpu_total += mb.total();
            }
        }
        require(gpu_total > 0 && gpu_total <= usable_bytes,
                "Case 9: live -fa off GPU footprint (" + std::to_string(gpu_total) +
                " B) must stay within usable VRAM budget (" + std::to_string(usable_bytes) + " B)");

        llama_token toks[4] = { 1, 2, 3, 4 };
        llama_batch batch = llama_batch_get_one(toks, 4);
        require(llama_decode(ctx.get(), batch) == 0, "Case 9: llama_decode must succeed on fitted -fa off context");
    }

    // Case 10: Streaming IGPU (Vulkan UMA / Metal iGPU with provider->transport != nullptr) must be
    // recognized by llama_ssd_device_streams() and keep all layers eligible under common_fit_params()
    // when non-homed weights + initial KV fit, whereas a non-streaming IGPU must offload layers.
    {
        fake_fit_device stream_igpu("FakeStreamIGPU", 1200 * MiB, 1536 * MiB,
                                    /*streams=*/true, GGML_BACKEND_DEVICE_TYPE_IGPU);
        fake_fit_device non_stream_igpu("FakeNonStreamIGPU", 1200 * MiB, 1536 * MiB,
                                        /*streams=*/false, GGML_BACKEND_DEVICE_TYPE_IGPU);
        require(llama_ssd_device_streams(&stream_igpu.device),
                "Case 10: streaming IGPU must report llama_ssd_device_streams() == true");
        require(!llama_ssd_device_streams(&non_stream_igpu.device),
                "Case 10: non-streaming IGPU must report llama_ssd_device_streams() == false");

        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        params.devices = { &stream_igpu.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 10: streaming IGPU fit must succeed when non-homed weights + initial KV fit");
        require(mparams.n_gpu_layers == -1,
                "Case 10: streaming IGPU must keep n_gpu_layers == -1 (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 0,
                "Case 10: streaming IGPU must preserve elastic n_ctx == 0");

        common_params ctrl = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        ctrl.devices = { &non_stream_igpu.device, nullptr };
        auto ctrl_mp = common_model_params_to_llama(ctrl);
        auto ctrl_cp = common_context_params_to_llama(ctrl);
        const auto ctrl_st = common_fit_params(
            ctrl.model.get_paths(), &ctrl_mp, &ctrl_cp,
            ctrl.tensor_split,
            ctrl.tensor_buft_overrides.data(),
            ctrl.fit_params_target.data(),
            ctrl.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, ctrl.model.mtp_path);
        require(ctrl_st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 10 control: non-streaming IGPU fit must succeed");
        require(ctrl_mp.n_gpu_layers > 0 && ctrl_mp.n_gpu_layers < int32_t(N_LAYER + 1),
                "Case 10 control: non-streaming IGPU at 1200 MiB must offload layers (got ngl=" +
                std::to_string(ctrl_mp.n_gpu_layers) + ")");
    }

    // Case 11a: Two asymmetric streaming GPUs with --split-mode layer and ssd_homes=true where the
    // default proportional split overflows the smaller secondary GPU (entering Step 3 back-to-front
    // fitting). Intermediate single-GPU probes on GPU1 must NOT keep single-GPU dense homing active
    // and hide GPU1's repeating-layer weights on host, which would over-assign layers to GPU1 and
    // blow past GPU1's free VRAM once GPU0 receives a layer and homing switches off.
    {
        constexpr size_t margin_bytes = size_t(1024) * MiB;
        constexpr size_t gpu0_usable  = size_t(155) * MiB;
        constexpr size_t gpu1_usable  = size_t(40) * MiB;
        fake_fit_device gpu0("FakeMultiStreamGPU0", margin_bytes + gpu0_usable, 2048 * MiB, /*streams=*/true);
        fake_fit_device gpu1("FakeMultiStreamGPU1", margin_bytes + gpu1_usable, 1536 * MiB, /*streams=*/true);

        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_4k_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "--split-mode", "layer",
            "-ngl", "auto",
            "-c", "2048",
            "-np", "1",
        });
        params.devices = { &gpu0.device, &gpu1.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 11a: multi-GPU streaming dense fit must succeed");
        require(mparams.n_gpu_layers == int32_t(N_LAYER + 1),
                "Case 11a: combined multi-GPU VRAM fits all layers (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(mparams.tensor_split != nullptr && mparams.tensor_split[0] > 0.0f && mparams.tensor_split[1] > 0.0f,
                "Case 11a: both GPUs must receive layers (got split=" +
                std::to_string(mparams.tensor_split ? mparams.tensor_split[0] : -1.0f) + "," +
                std::to_string(mparams.tensor_split ? mparams.tensor_split[1] : -1.0f) + ")");

        // Probe the resulting fitted placement with the real model/context memory breakdown:
        // neither GPU may exceed its usable VRAM budget (regression: GPU1 previously received
        // almost all layers during single-GPU homed probes and jumped far past gpu1_usable once
        // GPU0 received a layer and disabled single-GPU dense homing).
        mparams.no_alloc  = true;
        mparams.use_mmap  = false;
        mparams.use_mlock = false;
        cparams.ssd_options = nullptr;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            common_model_load(params.model.get_paths(), mparams, params.model.mtp_path),
            llama_model_free);
        require(model != nullptr, "Case 11a: fitted multi-GPU model must load");
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cparams), llama_free);
        require(ctx != nullptr, "Case 11a: fitted multi-GPU context must initialize");

        const auto breakdown = llama_get_memory_breakdown(ctx.get());
        size_t gpu0_total = 0;
        size_t gpu1_total = 0;
        for (const auto & [buft, mb] : breakdown) {
            if (ggml_backend_buft_is_host(buft)) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (dev == &gpu0.device) {
                gpu0_total += mb.total();
            } else if (dev == &gpu1.device) {
                gpu1_total += mb.total();
            }
        }
        require(gpu0_total > 0 && gpu0_total <= gpu0_usable,
                "Case 11a: GPU0 fitted footprint (" + std::to_string(gpu0_total) +
                " B) must stay within usable VRAM (" + std::to_string(gpu0_usable) + " B)");
        require(gpu1_total > 0 && gpu1_total <= gpu1_usable,
                "Case 11a: GPU1 fitted footprint (" + std::to_string(gpu1_total) +
                " B) must stay within usable VRAM (" + std::to_string(gpu1_usable) + " B)");
    }

    // Case 11b: Two streaming GPUs where GPU1 has no usable headroom below its margin (gets 0 layers)
    // and GPU0 can fit all layers only via single-GPU dense layer homing (same 1200 MiB budget as
    // Case 4a). Because GPU0 is the sole GPU receiving layers, Step 3 preserves ssd_homes=true for
    // GPU0 and keeps all layers on GPU0.
    {
        fake_fit_device gpu0("FakeFallbackStreamGPU0", 1200 * MiB, 1536 * MiB, /*streams=*/true);
        fake_fit_device gpu1("FakeFullStreamGPU1",    512 * MiB, 1536 * MiB, /*streams=*/true);

        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "--split-mode", "layer",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        params.devices = { &gpu0.device, &gpu1.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 11b: single-GPU fallback streaming fit must succeed");
        require(mparams.n_gpu_layers == int32_t(N_LAYER + 1),
                "Case 11b: sole streaming GPU0 must keep all layers via dense homing (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(mparams.tensor_split != nullptr && mparams.tensor_split[0] == float(N_LAYER + 1) && mparams.tensor_split[1] == 0.0f,
                "Case 11b: GPU1 below margin must receive 0 layers while GPU0 takes all layers");
    }

    // Case 11c: Reversed Case 11b — GPU0 is below its safety margin (0 layers) and GPU1 is the
    // sole streaming GPU with usable headroom (1200 MiB total free, 176 MiB above 1024 MiB margin).
    // Step 3 must revisit GPU1 with ssd_homes=true once the final split places layers on GPU1 alone,
    // keeping all [0, 9] layers on GPU1 within its 176 MiB budget and avoiding host KV spill.
    {
        constexpr size_t margin_bytes = size_t(1024) * MiB;
        constexpr size_t gpu1_usable  = size_t(176) * MiB;
        fake_fit_device gpu0("FakeFullStreamGPU0",     512 * MiB, 1536 * MiB, /*streams=*/true);
        fake_fit_device gpu1("FakeFallbackStreamGPU1", margin_bytes + gpu1_usable, 1536 * MiB, /*streams=*/true);

        common_params params = parse_server_args({
            "inferssd-server",
            "-m", model_path.string(),
            "--ssd-settings", settings_path.string(),
            "--fit", "on",
            "--split-mode", "layer",
            "-ngl", "auto",
            "-c", "0",
            "-np", "1",
        });
        params.devices = { &gpu0.device, &gpu1.device, nullptr };
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);

        const auto st = common_fit_params(
            params.model.get_paths(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            GGML_LOG_LEVEL_ERROR, params.model.mtp_path);
        require(st == COMMON_PARAMS_FIT_STATUS_SUCCESS,
                "Case 11c: reversed single-GPU fallback streaming fit must succeed");
        require(mparams.n_gpu_layers == int32_t(N_LAYER + 1),
                "Case 11c: sole streaming GPU1 must keep all layers via dense homing (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(mparams.tensor_split != nullptr && mparams.tensor_split[0] == 0.0f && mparams.tensor_split[1] == float(N_LAYER + 1),
                "Case 11c: GPU0 below margin must receive 0 layers while GPU1 takes all [0, 9] layers (got split=" +
                std::to_string(mparams.tensor_split ? mparams.tensor_split[0] : -1.0f) + "," +
                std::to_string(mparams.tensor_split ? mparams.tensor_split[1] : -1.0f) + ")");

        mparams.no_alloc  = true;
        mparams.use_mmap  = false;
        mparams.use_mlock = false;
        cparams.n_ctx     = 8192;
        cparams.ssd_options = nullptr;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            common_model_load(params.model.get_paths(), mparams, params.model.mtp_path),
            llama_model_free);
        require(model != nullptr, "Case 11c: fitted sole-GPU1 model must load");
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cparams), llama_free);
        require(ctx != nullptr, "Case 11c: fitted sole-GPU1 context must initialize");

        const auto breakdown = llama_get_memory_breakdown(ctx.get());
        size_t gpu1_total = 0;
        size_t host_ctx   = 0;
        for (const auto & [buft, mb] : breakdown) {
            if (ggml_backend_buft_is_host(buft)) {
                host_ctx += mb.context;
                continue;
            }
            if (ggml_backend_buft_get_device(buft) == &gpu1.device) {
                gpu1_total += mb.total();
            }
        }
        require(gpu1_total > 0 && gpu1_total <= gpu1_usable,
                "Case 11c: GPU1 homed footprint (" + std::to_string(gpu1_total) +
                " B) must stay within usable VRAM (" + std::to_string(gpu1_usable) + " B)");
        require(host_ctx == 0,
                "Case 11c: sole streaming GPU1 must keep all KV on GPU1 without host KV spill (got host_ctx=" +
                std::to_string(host_ctx) + " B)");
    }

#if !defined(_WIN32) || !defined(LLAMA_SHARED)
    // The Windows DLL does not export llama_model_loader.
    // Case 12: Dense layer matrices homed in host memory (homed_matrices) sit between layer norms
    // in the GGUF file. mapping_range_encloses_unpinned(gpu_ctx) must report true so Metal uses
    // compact GPU allocation instead of wrapping the entire GGUF range in one MTL0_Mapped buffer,
    // while returning false for the host context holding those matrices and when none are homed.
    {
        std::vector<std::string> splits;
        llama_model_loader ml(
            /*metadata=*/nullptr,
            /*set_tensor_data=*/nullptr,
            /*set_tensor_data_ud=*/nullptr,
            model_path.string(),
            splits,
            /*file=*/nullptr,
            /*use_mmap=*/true,
            /*use_direct_io=*/false,
            /*check_tensors=*/false,
            /*defer_experts=*/false,
            /*no_alloc=*/false,
            /*param_overrides_p=*/nullptr,
            /*param_tensor_buft_overrides_p=*/nullptr);
        ml.init_mappings(/*prefetch=*/false);

        const size_t meta_bytes = ggml_tensor_overhead() * 16;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> gpu_ctx(
            ggml_init({ meta_bytes, nullptr, true }), ggml_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> host_ctx(
            ggml_init({ meta_bytes, nullptr, true }), ggml_free);
        require(gpu_ctx && host_ctx, "Case 12: failed to allocate test ggml contexts");

        auto dup_into = [&](ggml_context * dst, const char * name) -> ggml_tensor * {
            const ggml_tensor * meta = ml.get_tensor_meta(name);
            require(meta != nullptr, std::string("Case 12: missing tensor meta ") + name);
            ggml_tensor * t = ggml_dup_tensor(dst, meta);
            ggml_set_name(t, name);
            return t;
        };

        // GPU context spans layer 0 norm through layer 7 norm, enclosing layer 1's homed matrix.
        dup_into(gpu_ctx.get(), "blk.0.attn_norm.weight");
        dup_into(gpu_ctx.get(), "blk.7.ffn_norm.weight");
        ggml_tensor * homed_q = dup_into(host_ctx.get(), "blk.1.attn_q.weight");

        require(!ml.mapping_range_encloses_unpinned(gpu_ctx.get()),
                "Case 12: resident dense model without homed matrices must allow mapped Metal buffer");

        ml.homed_matrices.emplace_back(1, homed_q);
        require(ml.mapping_range_encloses_unpinned(gpu_ctx.get()),
                "Case 12: GPU mapping range enclosing homed dense layer matrix must trigger compact Metal allocation");
        require(!ml.mapping_range_encloses_unpinned(host_ctx.get()),
                "Case 12: host context owning the homed matrix must not report it as outside ctx");
    }
#endif

    llama_backend_free();
    std::printf("test-ssd-dense-fit: PASS\n");
    return 0;
}
