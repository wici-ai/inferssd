// Regression tests for pre-load Dense GPU placement via common_fit_params():
// 1. A parsed server launch (with 4096-padded tensor_buft_overrides) on a non-streaming discrete
//    GPU with ample host RAM and insufficient VRAM fits n_gpu_layers to actual free VRAM before
//    load, keeps cparams.n_ctx == 0 for elastic SSD KV sizing, and loads cleanly.
// 2. Explicit --fit off leaves params.fit_params == false and user -ngl untouched.
// 3. Explicit -ngl N is preserved (common_fit_params() refuses to overwrite user layer count).
// 4. A single streaming GPU (llama_ssd_device_streams() == true) with ssd_homes=true keeps all
//    layers eligible (n_gpu_layers == -1) and cparams.n_ctx == 0 even under tight VRAM so
//    llama_dense_homes can home and stream layers dynamically after graph reservation.
// 5. A non-streaming GPU with ample VRAM for weights + working KV keeps all layers on GPU and
//    preserves cparams.n_ctx == 0 even when n_ctx_train (131072) would overflow VRAM if static.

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

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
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
    std::string name;
    size_t      free_vram  = 0;
    size_t      total_vram = 0;
    bool        streams    = false;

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
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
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
    static void * reg_get_proc_address(ggml_backend_reg_t, const char * proc) {
        if (std::strcmp(proc, "ggml_backend_ssd_dev_provider_v1") == 0) {
            return reinterpret_cast<void *>(&get_stream_provider);
        }
        return nullptr;
    }

    fake_fit_device(std::string dev_name_in, size_t free_bytes, size_t total_bytes, bool streams_in)
        : name(std::move(dev_name_in)), free_vram(free_bytes), total_vram(total_bytes), streams(streams_in) {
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

// Write an 8-layer dense LLaMA GGUF (~105 MiB total weights, ~13 MiB/layer) with a large
// trained context (131072) so static full-context KV (~2 GiB) would exceed tight test VRAM while
// working KV (n_ctx=4096, ~64 MiB) fits comfortably.
void write_dense_test_gguf(const fs::path & path, uint32_t n_layer = 8) {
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
    gguf_set_val_u32(model.get(), "llama.context_length", 131072);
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

    temp_dir_guard tmp{ fs::temp_directory_path() / "inferssd-test-ssd-dense-fit" };
    std::error_code ec;
    fs::remove_all(tmp.path, ec);
    require(fs::create_directories(tmp.path, ec), "failed to create temp directory");

    const fs::path model_path    = tmp.path / "dense-8l.gguf";
    const fs::path settings_path = tmp.path / "settings.ssd";
    write_dense_test_gguf(model_path, N_LAYER);
    {
        std::ofstream out(settings_path);
        out << "inferssd-settings 1\n";
    }

    // Check host RAM is ample compared to the 20 MiB test model (sanity check for Case 1).
    size_t cpu_free = 0, cpu_total = 0;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_memory(cpu_dev, &cpu_free, &cpu_total);
    require(cpu_free > 64 * MiB, "expected ample host RAM for dense fit test");

    // Case 1: Parsed server launch on a non-streaming discrete GPU with ample host RAM and
    // insufficient VRAM (free = 1120 MiB with default 1024 MiB --fit-target => 96 MiB usable,
    // less than full 8-layer weights + working KV (~170 MiB), but enough for a partial subset of
    // layers). Verify 4096-padded tensor_buft_overrides works, n_gpu_layers is fitted strictly
    // within (0, N_LAYER + 1), cparams.n_ctx remains 0, and model loads cleanly.
    {
        fake_fit_device non_stream_gpu("FakeNonStreamGPU", 1120 * MiB, 1536 * MiB, /*streams=*/false);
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

    // Case 4: Single streaming GPU (CUDA/ROCm with llama_ssd_device_streams() == true) keeps
    // all layers eligible (n_gpu_layers == -1) and cparams.n_ctx == 0 even under tight VRAM
    // where a non-streaming GPU would offload layers, because llama_dense_homes streams matrices.
    {
        fake_fit_device stream_gpu("FakeStreamGPU", 1120 * MiB, 1536 * MiB, /*streams=*/true);
        require(llama_ssd_device_streams(&stream_gpu.device),
                "Case 4: fake streaming GPU must report llama_ssd_device_streams() == true");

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
                "Case 4: streaming GPU fit must succeed immediately");
        require(mparams.n_gpu_layers == -1,
                "Case 4: streaming GPU must keep n_gpu_layers == -1 (all layers eligible for dense_homes)");
        require(cparams.n_ctx == 0,
                "Case 4: streaming GPU must preserve elastic n_ctx == 0");
    }

    // Case 5: Non-streaming GPU with enough VRAM for all weights + 4K working KV (1280 MiB free =>
    // 256 MiB usable), but far less than static 131072-token KV (~2 GiB). Under SSD elastic KV,
    // all layers must stay on GPU and cparams.n_ctx must remain 0.
    {
        fake_fit_device roomy_gpu("FakeRoomyNonStreamGPU", 1280 * MiB, 1536 * MiB, /*streams=*/false);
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
                "Case 5: all layers must stay on GPU when weights + working KV fit (got ngl=" +
                std::to_string(mparams.n_gpu_layers) + ")");
        require(cparams.n_ctx == 0,
                "Case 5: elastic n_ctx == 0 must not be clamped when static n_ctx_train KV would overflow");
    }

    llama_backend_free();
    std::printf("test-ssd-dense-fit: PASS\n");
    return 0;
}
