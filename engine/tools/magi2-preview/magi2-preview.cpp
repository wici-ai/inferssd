// SPDX-License-Identifier: Apache-2.0
#include "llama-magi2.h"
#include "common.h"
#include "fit.h"
#include "ggml-cpu.h"
#include "llama-ext.h"
#include "models/magi2-preview-conditioning.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#  include <shellapi.h>
#endif

namespace {
using options = std::map<std::string, std::string>;
namespace fs = std::filesystem;
volatile std::sig_atomic_t interrupted = 0;
constexpr size_t max_prompt_bytes = 1 << 20;

void on_interrupt(int) { interrupted = 1; }

void usage() {
    std::puts(
        "Usage: inferssd-magi2-preview --model PREVIEW_INDEX --text-encoder QWEN_GGUF\n"
        "    --turbo TURBO_INDEX --audio AUDIO_INDEX --prompt-file UTF8_FILE\n"
        "    --output-dir EMPTY_DIR --device GGML_NAME [options]\n"
        "Options:\n"
        "    --negative-prompt-file FILE  Override the official negative prompt (empty file disables it)\n"
        "    --width N --height N         Multiples of 16, default 448 by 256\n"
        "    --steps N --seed N           Denoising steps (1-100), default 100, seed 42\n"
        "    --device GGML_NAME           Denoiser device; text placement uses its own GGUF fit\n"
        "    --threads N                  CPU decode threads\n"
        "    --batch-threads N            CPU prefill and media graph threads\n"
        "    --cpu-mask MASK              Strict hexadecimal CPU mask for both pools\n"
        "    --decode-cpu-mask MASK       Strict hexadecimal CPU mask for decode only\n"
        "    --dense-device-budget BYTES  Bound native Windows CUDA dense staging\n"
        "    --ssd-settings FILE          InferSSD settings\n"
        "    --telemetry FILE             InferSSD JSONL telemetry\n"
        "Inputs are NFC UTF-8. The tool writes video.rgb and audio.f32le.");
}

std::vector<std::string> arguments(int argc, char ** argv) {
#ifdef _WIN32
    (void) argv;
    std::unique_ptr<wchar_t *, decltype(&LocalFree)> wide(
        CommandLineToArgvW(GetCommandLineW(), &argc), LocalFree);
    if (!wide) { throw std::runtime_error("cannot read Windows command line"); }
    std::vector<std::string> result;
    for (int i = 1; i < argc; ++i) {
        const auto * arg = wide.get()[i];
        const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, nullptr, 0, nullptr, nullptr);
        if (size <= 0) { throw std::runtime_error("invalid Windows command line argument"); }
        std::string value(size, '\0');
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, value.data(), size, nullptr, nullptr)) {
            throw std::runtime_error("cannot convert Windows command line to UTF-8");
        }
        value.pop_back();
        result.push_back(std::move(value));
    }
    return result;
#else
    return {argv + 1, argv + argc};
#endif
}

options parse(const std::vector<std::string> & args) {
    const std::array<std::string, 20> allowed = { "--model", "--text-encoder", "--turbo", "--audio",
        "--prompt-file", "--negative-prompt-file", "--output-dir", "--device", "--width", "--height",
        "--steps", "--seed", "--threads", "--batch-threads", "--cpu-mask", "--decode-cpu-mask",
        "--ssd-settings", "--dense-device-budget", "--telemetry", "--encoder-vram-reserve-mib" };
    options result;
    for (size_t i = 0; i < args.size(); i += 2) {
        const auto & key = args[i];
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
            throw std::runtime_error("unknown option " + key);
        }
        if (i + 1 >= args.size() || args[i + 1].empty() || args[i + 1].compare(0, 2, "--") == 0 ||
                !result.emplace(key, args[i + 1]).second) {
            throw std::runtime_error("missing value or duplicate option " + key);
        }
    }
    return result;
}

const std::string & required(const options & args, const char * name) {
    const auto it = args.find(name);
    if (it == args.end()) { throw std::runtime_error(std::string("missing ") + name); }
    return it->second;
}

const char * optional(const options & args, const char * name) {
    const auto it = args.find(name);
    return it == args.end() ? nullptr : it->second.c_str();
}

template<class T>
T number(const options & args, const char * name, T fallback, T minimum, T maximum) {
    const auto it = args.find(name);
    if (it == args.end()) { return fallback; }
    const auto & input = it->second;
    T value{};
    const char * end = input.data() + input.size();
    const auto parsed = std::from_chars(input.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < minimum || value > maximum) {
        throw std::runtime_error(std::string("invalid number for ") + name);
    }
    return value;
}

std::string prompt_file(const std::string & path) {
    std::ifstream file(fs::u8path(path), std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open prompt file " + path); }
    std::string text(max_prompt_bytes + 1, '\0');
    file.read(text.data(), text.size());
    if (file.bad() || size_t(file.gcount()) > max_prompt_bytes) {
        throw std::runtime_error("prompt must be a readable UTF-8 file of at most 1 MiB");
    }
    text.resize(size_t(file.gcount()));
    return text;
}

std::vector<llama_token> tokenize(const llama_model * model, const std::string & text) {
    const auto bytes = int32_t(text.size());
    const auto count = llama_magi2_preview_text_tokenize(model, text.data(), bytes, nullptr, 0);
    if (count == std::numeric_limits<int32_t>::min()) { throw std::runtime_error("cannot tokenize MAGI-2 prompt"); }
    if (count == 0) { return {}; }
    std::vector<llama_token> ids(size_t(-count), 0);
    if (llama_magi2_preview_text_tokenize(model, text.data(), bytes, ids.data(), -count) != -count) {
        throw std::runtime_error("cannot tokenize MAGI-2 prompt");
    }
    return ids;
}

struct conditioning {
    std::vector<float> positive, negative;
    int32_t positive_rows = 0, negative_rows = 0;
};

ggml_threadpool_params pool_parameters(int32_t count, const char * mask) {
    common_cpu_params cpu;
    cpu.n_threads = count;
    if (mask) {
        cpu.mask_valid = parse_cpu_mask(mask, cpu.cpumask);
        if (!cpu.mask_valid || std::count(std::begin(cpu.cpumask), std::end(cpu.cpumask), true) < count) {
            throw std::runtime_error("strict CPU mask must name at least as many CPUs as threads");
        }
        cpu.strict_cpu = true;
    }
    auto params = ggml_threadpool_params_from_cpu_params(cpu);
    params.paused = true;
    return params;
}

common_params text_encoder_params(const char * path) {
    common_params params;
    params.model.path = path;
    params.kv_overrides.resize(2);
    auto & pretokenizer = params.kv_overrides.front();
    pretokenizer.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::snprintf(pretokenizer.key, sizeof(pretokenizer.key), "tokenizer.ggml.pre");
    std::snprintf(pretokenizer.val_str, sizeof(pretokenizer.val_str), "magi2-qwen35");
    return params;
}

llama_model_ptr open_text_encoder_vocab(common_params & params) {
    auto vocab_params = common_model_params_to_llama(params);
    ggml_backend_dev_t no_devices[] = { nullptr };
    vocab_params.devices = no_devices;
    vocab_params.vocab_only = true;
    llama_model_ptr vocab(common_model_load(params.model.get_paths(), vocab_params));
    if (!vocab) { throw std::runtime_error("cannot read Qwen3.5 text encoder vocabulary"); }
    return vocab;
}

conditioning encode_text(const char * path, const std::string & prompt, const std::string & negative,
        int32_t threads, int32_t batch_threads, ggml_threadpool_t decode, ggml_threadpool_t batch,
        std::shared_ptr<llama_ssd_options> ssd, int32_t reserve_mib) {
    auto params = text_encoder_params(path);
    // Tokenize before fitting so context and batch sizes reflect this request.
    auto vocab = open_text_encoder_vocab(params);
    const auto positive_ids = tokenize(vocab.get(), prompt);
    const auto negative_ids = tokenize(vocab.get(), negative);
    if (positive_ids.empty()) { throw std::runtime_error("positive prompt has no tokens"); }
    vocab.reset();

    params.n_batch = int32_t(std::max(positive_ids.size(), negative_ids.size()));
    params.n_ctx = params.n_batch;
    params.n_ubatch = std::min(params.n_batch, 256);
    params.cpuparams.n_threads = threads;
    params.cpuparams_batch.n_threads = batch_threads;
    params.ssd_enabled = true;
    params.ssd_options = std::move(ssd);
    uint64_t host_room = 0;
    // The native fitter charges the actual device commitment after placement.
    if (llama_ssd_host_room_after_device_fit(host_room, 0)) {
        // A long text request leaves room for pressure changes across physical batches on a shared Metal GPU.
        auto * metal = ggml_backend_dev_by_name("MTL0");
        uint64_t shared_room = 0;
        if (params.n_batch > params.n_ubatch && metal && llama_ssd_shared_device_room(metal, shared_room)) {
            host_room = common_ssd_weight_room(std::min(host_room, shared_room));
        }
        params.ssd_weight_auto_host_bytes = host_room;
    }
    if (reserve_mib >= 0 && llama_supports_gpu_offload()) {
        std::fill(params.fit_params_target.begin(), params.fit_params_target.end(), size_t(reserve_mib) << 20);
    }
    params.ssd_context_options = [&params](const llama_model * model) -> std::shared_ptr<llama_ssd_options> {
        for (int32_t i = 0; i < llama_model_n_devices(model); ++i) {
            const auto device = llama_model_get_device(model, i);
            const auto registry = ggml_backend_dev_backend_reg(device);
            const std::string_view backend = registry ? ggml_backend_reg_name(registry) : "";
            if (backend != "CUDA" && backend != "ROCm" && backend != "Vulkan") { continue; }
            if (!ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_dev_provider_v1") &&
                    !ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_provider_v1")) { continue; }
            const int32_t fitted_reserve = int32_t(params.fit_params_target.at(size_t(i)) >> 20);
            char error[512]{};
            std::shared_ptr<llama_ssd_options> options(
                llama_magi2_preview_encoder_gpu_options(params.ssd_options.get(), fitted_reserve, error, sizeof(error)),
                llama_ssd_options_free);
            if (!options) { throw std::runtime_error(error); }
            std::fprintf(stderr, "MAGI-2 text VRAM reserve on %s: %d MiB\n", ggml_backend_dev_name(device), fitted_reserve);
            return options;
        }
        return nullptr;
    };
    params.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides());
    params.warmup = false;
    const auto encoder = common_init_from_params(params);
    auto * context = encoder->context();
    if (!context) { throw std::runtime_error("cannot initialize Qwen3.5 text encoder"); }
    llama_attach_threadpool(context, decode, batch);

    char error[512]{};
    const auto branch = [&](const char * name, const std::vector<llama_token> & ids, std::vector<float> & values) {
        if (ids.empty()) { return; }
        const size_t elements = ids.size() * LLAMA_MAGI2_PREVIEW_TEXT_CHANNELS;
        auto * grant = llama_ssd_host_reserve(context, elements * sizeof(float), error, sizeof(error));
        if (!grant) { throw std::runtime_error(error); }
        try { values.resize(elements); }
        catch (...) { llama_ssd_host_reservation_finish(grant, false); throw; }
        llama_ssd_host_reservation_finish(grant, true);
        const auto started = ggml_time_us();
        if (!llama_magi2_preview_text_encode(context, ids.data(), ids.size(), values.data(),
                values.size(), error, sizeof(error))) {
            throw std::runtime_error(error);
        }
        const double seconds = std::max<int64_t>(1, ggml_time_us() - started) / 1e6;
        std::fprintf(stderr, "MAGI-2 text prefill %s: %zu tokens, %.3f s, %.3f tokens/s\n",
            name, ids.size(), seconds, ids.size() / seconds);
    };
    conditioning result;
    branch("positive", positive_ids, result.positive);
    branch("negative", negative_ids, result.negative);
    result.positive_rows = int32_t(positive_ids.size());
    result.negative_rows = int32_t(negative_ids.size());
    return result;
}

bool progress(size_t step, int32_t layer, uint64_t, void *) {
    if (layer == 0) { std::fprintf(stderr, "MAGI-2 denoising step %zu\n", step + 1); }
    return !interrupted;
}

void write_raw(const fs::path & path, const void * data, size_t size) {
    if (size > size_t(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("raw output exceeds supported file size");
    }
    auto temporary = path;
    temporary += ".partial";
    std::ofstream file(temporary, std::ios::binary);
    file.write(static_cast<const char *>(data), std::streamsize(size));
    file.close();
    if (!file) { throw std::runtime_error("cannot write raw output"); }
    fs::rename(temporary, path);
}

int inspect(const options & args) {
    const auto & model = required(args, "--model");
    char error[512]{};
    const auto write = [](const char * data, size_t length, void *) {
        std::fwrite(data, 1, length, stdout);
        std::fputc('\n', stdout);
    };
    const char * text_encoder = optional(args, "--text-encoder");
    const char * prompt_path = optional(args, "--prompt-file");
    const char * negative_path = optional(args, "--negative-prompt-file");
    if ((text_encoder == nullptr) != (prompt_path == nullptr) || (negative_path && !prompt_path)) {
        throw std::invalid_argument("prompt-specific MAGI-2 facts require both --text-encoder and --prompt-file");
    }
    int32_t cond_rows = 1, uncond_rows = 0;
    if (text_encoder) {
        ggml_backend_load_all();
        auto params = text_encoder_params(text_encoder);
        const auto vocab = open_text_encoder_vocab(params);
        cond_rows = int32_t(tokenize(vocab.get(), prompt_file(prompt_path)).size());
        const auto negative = negative_path ? prompt_file(negative_path) : llama_magi2_preview_default_negative_prompt();
        uncond_rows = int32_t(tokenize(vocab.get(), negative).size());
        if (!cond_rows) { throw std::runtime_error("positive prompt has no tokens"); }
    }
    if (!llama_magi2_preview_facts_for_request(model.c_str(),
            number<int32_t>(args, "--width", 448, 16, INT32_MAX),
            number<int32_t>(args, "--height", 256, 16, INT32_MAX),
            number<int32_t>(args, "--steps", 100, 1, 100), cond_rows, uncond_rows, write, nullptr, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    return 0;
}

int run(const options & args) {
    const auto & model = required(args, "--model");
    const auto & text_encoder = required(args, "--text-encoder");
    const auto & turbo = required(args, "--turbo");
    const auto & audio = required(args, "--audio");
    const auto & device = required(args, "--device");
    const auto out = fs::u8path(required(args, "--output-dir"));
    const auto prompt = prompt_file(required(args, "--prompt-file"));
    const char * negative_file = optional(args, "--negative-prompt-file");
    const auto negative = negative_file ? prompt_file(negative_file) : llama_magi2_preview_default_negative_prompt();
    if (prompt.empty()) { throw std::runtime_error("prompt is empty"); }
    if (!fs::is_directory(out) || !fs::is_empty(out)) {
        throw std::runtime_error("output directory must already exist and be empty");
    }
    for (const auto * file : { &model, &text_encoder, &turbo, &audio }) {
        if (!fs::is_regular_file(fs::u8path(*file))) { throw std::runtime_error("missing model input " + *file); }
    }
    const int32_t width = number<int32_t>(args, "--width", 448, 16, INT32_MAX);
    const int32_t height = number<int32_t>(args, "--height", 256, 16, INT32_MAX);
    const int32_t steps = number<int32_t>(args, "--steps", 100, 1, 100);
    const uint64_t seed = number<uint64_t>(args, "--seed", 42, 0, UINT64_MAX);
    const uint64_t dense_budget = number<uint64_t>(args, "--dense-device-budget", 0, 1, UINT64_MAX);
    const auto default_threads = std::clamp(common_cpu_get_num_math(), 1, GGML_MAX_N_THREADS);
    const int32_t threads = number<int32_t>(args, "--threads", default_threads, 1, GGML_MAX_N_THREADS);
    const int32_t batch_threads = number<int32_t>(args, "--batch-threads", threads, 1, GGML_MAX_N_THREADS);

    char error[512]{};
    size_t nv = 0, na = 0;
    if (!llama_magi2_preview_latent_sizes(width, height, &nv, &na, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    constexpr size_t rgb_stride = 3 * 125;
    const uint16_t little = 1;
    if (*reinterpret_cast<const uint8_t *>(&little) != 1 || sizeof(float) != 4) {
        throw std::runtime_error("raw media requires little-endian float32");
    }
    if (size_t(width) > SIZE_MAX / rgb_stride / size_t(height)) {
        throw std::runtime_error("raw video output is too large");
    }

    ggml_backend_load_all();
    if (!ggml_backend_dev_by_name(device.c_str())) { throw std::runtime_error("GGML device not found: " + device); }
    const auto * cpu_mask = optional(args, "--cpu-mask");
    const auto * decode_mask = optional(args, "--decode-cpu-mask");
    if (cpu_mask && decode_mask) { throw std::runtime_error("the CPU and decode masks are mutually exclusive"); }
    auto decode_params = pool_parameters(threads, decode_mask ? decode_mask : cpu_mask);
    auto batch_params = pool_parameters(batch_threads, cpu_mask);
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto * reg = cpu ? ggml_backend_dev_backend_reg(cpu) : nullptr;
    const auto make_pool = reg ? reinterpret_cast<decltype(ggml_threadpool_new) *>(
            ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new")) : nullptr;
    const auto free_pool = reg ? reinterpret_cast<decltype(ggml_threadpool_free) *>(
            ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free")) : nullptr;
    if (!make_pool || !free_pool) { throw std::runtime_error("MAGI-2 Preview requires CPU threadpool support"); }
    std::unique_ptr<ggml_threadpool, decltype(free_pool)> decode(make_pool(&decode_params), free_pool);
    const bool shared_pool = ggml_threadpool_params_match(&decode_params, &batch_params);
    std::unique_ptr<ggml_threadpool, decltype(free_pool)> batch(shared_pool ? nullptr : make_pool(&batch_params), free_pool);
    if (!decode || (!shared_pool && !batch)) { throw std::runtime_error("cannot create MAGI-2 CPU threadpools"); }
    const char * settings = optional(args, "--ssd-settings");
    const char * telemetry = optional(args, "--telemetry");
    std::unique_ptr<llama_ssd_options, decltype(&llama_ssd_options_free)> ssd(
        llama_ssd_options_create(settings, nullptr, 0, telemetry, error, sizeof(error)), llama_ssd_options_free);
    if (!ssd) { throw std::runtime_error(error); }

    std::fprintf(stderr, "MAGI-2 encoding text\n");
    // The wrapper distinguishes explicit settings from its denoiser's derived reserve.
    int32_t encoder_reserve = llama_magi2_preview_encoder_explicit_vram_reserve(ssd.get());
    if (const char * setting = optional(args, "--encoder-vram-reserve-mib")) {
        encoder_reserve = std::string_view(setting) == "auto" ? -1 :
            number<int32_t>(args, "--encoder-vram-reserve-mib", -1, 0, 8192);
    }
    std::shared_ptr<llama_ssd_options> text_ssd(
        llama_magi2_preview_encoder_options(ssd.get(), error, sizeof(error)), llama_ssd_options_free);
    if (!text_ssd) { throw std::runtime_error(error); }
    const auto text = encode_text(text_encoder.c_str(), prompt, negative, threads, batch_threads,
        decode.get(), batch.get(), std::move(text_ssd), encoder_reserve);
    if (interrupted) { return 130; }
    const llama_magi2_preview_dense_budget budget{dense_budget, width, height, steps, text.positive_rows, text.negative_rows};
    std::unique_ptr<llama_magi2_preview_session, decltype(&llama_magi2_preview_close)> session(
        llama_magi2_preview_open_budgeted(model.c_str(), device.c_str(), batch_threads, ssd.get(),
            &budget, error, sizeof(error)),
        llama_magi2_preview_close);
    if (!session) { throw std::runtime_error(error); }
    if (!llama_magi2_preview_set_threadpool(session.get(), shared_pool ? decode.get() : batch.get(), error, sizeof(error))) {
        throw std::runtime_error(error);
    }

    std::vector<float> v(nv), a(na), out_v(nv), out_a(na);
    if (!llama_magi2_preview_initialize_noise(width, height, seed, {v.data(), nv}, {a.data(), na}, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    const llama_magi2_preview_request request{ width, height, steps, text.positive_rows, text.negative_rows,
        {v.data(), nv}, {a.data(), na}, {text.positive.data(), text.positive.size()},
        {text.negative.data(), text.negative.size()}, {out_v.data(), nv}, {out_a.data(), na} };
    llama_magi2_preview_stats stats{};
    const auto status = llama_magi2_preview_denoise(session.get(), &request, &stats, progress, nullptr, error, sizeof(error));
    if (status == LLAMA_MAGI2_PREVIEW_CANCELLED || interrupted) { return 130; }
    if (status != LLAMA_MAGI2_PREVIEW_OK) { throw std::runtime_error(error); }
    std::fprintf(stderr, "MAGI-2 denoise %.3f s, %llu expert reads, %llu read bytes\n",
        stats.denoise_us / 1e6, (unsigned long long) stats.expert_reads, (unsigned long long) stats.expert_read_bytes);
    if (!llama_magi2_preview_begin_media(session.get(), error, sizeof(error))) {
        throw std::runtime_error(error);
    }

    std::fprintf(stderr, "MAGI-2 decoding video\n");
    std::vector<uint8_t> rgb(size_t(width) * size_t(height) * rgb_stride);
    if (!llama_magi2_preview_decode_video_rgb8(session.get(), turbo.c_str(), width, height, {out_v.data(), nv},
            rgb.data(), rgb.size(), nullptr, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    if (interrupted) { return 130; }
    std::fprintf(stderr, "MAGI-2 decoding audio\n");
    std::vector<float> pcm(441000 * 2);
    if (!llama_magi2_preview_decode_audio_pcm(session.get(), audio.c_str(), {out_a.data(), na},
            {pcm.data(), pcm.size()}, nullptr, error, sizeof(error))) {
        throw std::runtime_error(error);
    }
    if (interrupted) { return 130; }
    write_raw(out / "video.rgb", rgb.data(), rgb.size());
    write_raw(out / "audio.f32le", pcm.data(), pcm.size() * sizeof(float));
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        const auto args = arguments(argc, argv);
        if (args.empty() || (args.size() == 1 && args.front() == "--help")) {
            usage();
            return args.empty() ? 2 : 0;
        }
        if (args.front() == "--model-facts") {
            return inspect(parse({args.begin() + 1, args.end()}));
        }
        common_init();
        std::signal(SIGINT, on_interrupt);
        return run(parse(args));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "MAGI-2 Preview: %s\n", e.what());
        return 1;
    }
}
