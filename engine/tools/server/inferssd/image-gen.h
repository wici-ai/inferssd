#pragma once

// OpenAI-compatible POST /v1/images/generations support inside inferssd-server.
//
// Supports:
//   - Direct forwarding to an external OpenAI-compatible image server (--image-gen-url / INFERSSD_IMAGE_GEN_URL / WICI_IMAGE_GEN_URL)
//   - Lazy on-demand local Z-Image-Turbo generation via stable-diffusion.cpp (`sd-server`)
//     with automatic hardware backend selection (`--list-devices`: CUDA > Metal > Vulkan > ROCm > SYCL > CPU),
//     Z-Image-Turbo defaults (`--cfg-scale 1`, `--steps 8`, `--sampling-method euler`),
//     VRAM-friendly coexistence (`--offload-to-cpu`, `--vae-tiling`, `--weight-residency-ttl`),
//     serialized 1-at-a-time execution, and automatic idle shutdown so VRAM is released back to inferssd.

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

struct common_params;

struct server_image_gen_config {
    std::string external_url;
    std::string sd_server_path;
    std::string zimage_dir;
    std::string diffusion_model_path;
    std::string llm_path;
    std::string vae_path;
    std::string tae_path;
    std::string backend            = "auto";
    std::string host_ip            = "127.0.0.1";
    int         base_port          = 8082;
    int         port_range         = 16;
    std::string default_size       = "1024x1024";
    int         steps              = 0;     // 0 = auto (8 for turbo, 20 for base)
    double      cfg_scale          = 0.0;   // <=0 = auto (1.0 for turbo, 5.0 for base)
    std::string sampling_method    = "euler";
    bool        offload_to_cpu     = true;
    bool        vae_tiling         = true;
    std::string flash_attn         = "auto";
    int         weight_residency_ttl_sec = 60;
    int         idle_shutdown_seconds    = 120; // 0 disables automatic idle shutdown
    int         startup_timeout_ms       = 60000;
    int         request_timeout_ms       = 600000;
    std::vector<std::string> extra_args;

    static server_image_gen_config from_params_and_env(const common_params & params);
};

struct server_image_gen_device {
    std::string name;
    std::string description;
    std::string backend; // "cuda", "metal", "vulkan", "rocm", "sycl", "cpu"
};

struct server_image_gen_models {
    bool        ready = false;
    std::string model_dir;
    std::string diffusion_model;
    std::string llm;
    std::string vae;
    std::string tae;
    std::string variant = "turbo"; // "turbo" or "base"
    std::vector<std::string> missing;
    std::vector<std::string> searched_dirs;
};

struct server_image_gen_size {
    int         width  = 1024;
    int         height = 1024;
    std::string size_str = "1024x1024";
};

struct server_image_gen_response {
    int         status = 200;
    std::string body;
};

// Pure helpers (unit-tested directly)
server_image_gen_size                server_image_gen_normalize_size(const std::string & size, const std::string & default_size = "1024x1024");
int                                  server_image_gen_resolve_steps(const std::string & quality, int base_steps, bool is_turbo = true);
std::string                          server_image_gen_strip_data_uri(const std::string & b64);
std::string                          server_image_gen_classify_backend(const std::string & name, const std::string & description = "");
std::vector<server_image_gen_device> server_image_gen_parse_devices(const std::vector<std::string> & lines);
server_image_gen_device              server_image_gen_select_device(const std::vector<server_image_gen_device> & devices, const std::string & requested = "auto");

std::string                          server_image_gen_discover_binary(const server_image_gen_config & cfg);
server_image_gen_models              server_image_gen_discover_models(const server_image_gen_config & cfg);
std::vector<std::string>             server_image_gen_build_args(
        const server_image_gen_config & cfg,
        int port,
        const server_image_gen_models & models,
        const std::string & backend_device);
json                                 server_image_gen_build_payload(
        const json & req_body,
        const server_image_gen_config & cfg,
        bool use_sd_cpp_extra_args,
        bool is_turbo);

class server_image_gen {
public:
    explicit server_image_gen(server_image_gen_config cfg);
    ~server_image_gen();

    server_image_gen(const server_image_gen &)             = delete;
    server_image_gen & operator=(const server_image_gen &) = delete;

    // Handles an OpenAI POST /v1/images/generations JSON request body.
    server_image_gen_response handle_generations(
            const std::string & raw_body,
            const std::function<bool()> & should_stop = {});

    // Immediately stops any managed sd-server process and idle watchdog thread.
    void shutdown();

    bool        is_running() const;
    int         active_port() const;
    std::string active_backend() const;

private:
    struct managed_proc;

    bool ensure_managed_running(const std::function<bool()> & should_stop, std::string & err_out, int & err_status);
    void terminate_managed_locked();
    void start_watchdog_locked();
    void watchdog_loop();
    std::string resolve_backend_device(const std::string & binary_path);
    int pick_free_port(const std::function<bool()> & should_stop) const;

    server_image_gen_config cfg;

    // Protects the single generation slot, managed subprocess and idle watchdog.
    mutable std::mutex          proc_mutex;
    std::condition_variable     proc_cv;
    std::unique_ptr<managed_proc> proc;
    std::thread                 watchdog_thread;
    bool                        watchdog_started = false;
    std::atomic<bool>           stopping{ false };
    bool                        in_flight        = false;
    int                         bound_port       = 0;
    std::string                 bound_backend;
    std::string                 bound_variant    = "turbo";
    std::chrono::steady_clock::time_point last_activity;

    // Cached --list-devices result for the discovered sd-server binary.
    std::string                          cached_devices_binary;
    std::vector<server_image_gen_device> cached_devices;
};
