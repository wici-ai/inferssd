#include <cpp-httplib/httplib.h>

#include "inferssd/image-gen.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void touch_file(const fs::path & p) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary);
    ofs << "placeholder";
}

static void test_size_quality_and_data_uri() {
    {
        const auto s = server_image_gen_normalize_size("");
        require(s.width == 1024 && s.height == 1024 && s.size_str == "1024x1024", "default size mismatch");
    }
    {
        const auto s = server_image_gen_normalize_size("auto", "512x512");
        require(s.width == 512 && s.height == 512 && s.size_str == "512x512", "auto size should use default_size");
    }
    {
        const auto s = server_image_gen_normalize_size("700x500");
        require(s.width == 704 && s.height == 496 && s.size_str == "704x496", "non-16px size alignment mismatch");
    }
    {
        const auto s = server_image_gen_normalize_size("32x4096");
        require(s.width == 64 && s.height == 2048 && s.size_str == "64x2048", "size clamping mismatch");
    }
    {
        const auto s = server_image_gen_normalize_size("not-a-size", "768x512");
        require(s.size_str == "768x512", "invalid size should fall back to default_size");
    }

    require(server_image_gen_resolve_steps("", 8, true) == 8, "turbo default steps mismatch");
    require(server_image_gen_resolve_steps("low", 8, true) == 4, "turbo low quality steps mismatch");
    require(server_image_gen_resolve_steps("medium", 8, true) == 8, "turbo medium quality steps mismatch");
    require(server_image_gen_resolve_steps("high", 8, true) == 12, "turbo high quality steps mismatch");
    require(server_image_gen_resolve_steps("high", 20, false) == 30, "base high quality steps mismatch");

    require(server_image_gen_strip_data_uri("data:image/png;base64,iVBORw0KGgo=") == "iVBORw0KGgo=", "data URI strip failed");
    require(server_image_gen_strip_data_uri("  iVBORw0KGgo=  ") == "iVBORw0KGgo=", "raw base64 trim failed");
}

static void test_device_parsing_and_ranking() {
    const std::vector<std::string> lines = {
        "ggml_vulkan: Found 1 Vulkan devices:",
        "ggml_vulkan: 0 = Intel(R) Arc(TM) 140T GPU (16GB) (Intel Corporation)",
        "load_backend: loaded Vulkan backend from C:\\bin\\ggml-vulkan.dll",
        "Vulkan0\tIntel(R) Arc(TM) 140T GPU (16GB)",
        "CPU\tIntel(R) Core(TM) Ultra 7 255H",
    };
    const auto devs = server_image_gen_parse_devices(lines);
    require(devs.size() == 2, "expected 2 parsed devices");
    require(devs[0].name == "Vulkan0" && devs[0].backend == "vulkan", "expected Vulkan0 device");
    require(devs[1].name == "CPU" && devs[1].backend == "cpu", "expected CPU device");

    require(server_image_gen_select_device(devs, "auto").name == "Vulkan0", "auto must prefer Vulkan over CPU");
    require(server_image_gen_select_device(devs, "cpu").name == "CPU", "explicit cpu override failed");

    const auto multi = server_image_gen_parse_devices({
        "CPU\tAMD Ryzen",
        "Vulkan0\tNVIDIA RTX 4090",
        "CUDA0\tNVIDIA RTX 4090",
    });
    require(server_image_gen_select_device(multi, "auto").name == "CUDA0", "auto must prefer CUDA over Vulkan");
    require(server_image_gen_select_device(multi, "vulkan").name == "Vulkan0", "explicit vulkan override failed");

    const auto apple = server_image_gen_parse_devices({
        "MTL0\tApple M4 Max",
        "CPU\tApple M4 Max",
    });
    const auto chosen_apple = server_image_gen_select_device(apple, "auto");
    require(chosen_apple.name == "MTL0" && chosen_apple.backend == "metal", "auto must classify and prefer Metal");
}

static void test_model_discovery_and_args() {
    const fs::path tmp_root = fs::temp_directory_path() /
                              ("inferssd-test-image-gen-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct cleanup_guard {
        fs::path p;
        ~cleanup_guard() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } guard{ tmp_root };

    // 1. Category layout: prefers quantized GGUF turbo weights over bf16 and Q4_K_M over F16
    const fs::path cat_dir = tmp_root / "cat";
    touch_file(cat_dir / "diffusion_models" / "z_image_bf16.safetensors");
    touch_file(cat_dir / "diffusion_models" / "z_image_turbo-Q4_0.gguf");
    touch_file(cat_dir / "text_encoders" / "Qwen3-4B-Instruct-2507-F16.gguf");
    touch_file(cat_dir / "text_encoders" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
    touch_file(cat_dir / "vae" / "ae.safetensors");

    server_image_gen_config cfg;
    cfg.zimage_dir = cat_dir.generic_string();
    const auto found = server_image_gen_discover_models(cfg);
    require(found.ready, "expected category layout models to be discovered");
    require(found.variant == "turbo", "expected turbo variant");
    require(found.diffusion_model.find("z_image_turbo-Q4_0.gguf") != std::string::npos, "expected Q4_0 turbo gguf");
    require(found.llm.find("Qwen3-4B-Instruct-2507-Q4_K_M.gguf") != std::string::npos, "expected Q4_K_M llm");
    require(found.vae.find("ae.safetensors") != std::string::npos, "expected ae.safetensors vae");

    // Verify sd-server CLI args
    const auto args = server_image_gen_build_args(cfg, 8082, found, "Vulkan0");
    auto has_pair = [&](const std::string & k, const std::string & v) -> bool {
        for (size_t i = 0; i + 1 < args.size(); ++i) {
            if (args[i] == k && args[i + 1] == v) {
                return true;
            }
        }
        return false;
    };
    auto has_flag = [&](const std::string & f) -> bool {
        for (const auto & a : args) {
            if (a == f) {
                return true;
            }
        }
        return false;
    };
    require(has_pair("--listen-port", "8082"), "missing --listen-port 8082");
    require(has_pair("--backend", "Vulkan0"), "missing --backend Vulkan0");
    require(has_pair("--cfg-scale", "1"), "missing --cfg-scale 1");
    require(has_pair("--steps", "8"), "missing --steps 8");
    require(has_pair("--sampling-method", "euler"), "missing --sampling-method euler");
    require(has_flag("--offload-to-cpu"), "missing --offload-to-cpu");
    require(has_flag("--vae-tiling"), "missing --vae-tiling");
    require(has_pair("--weight-residency-ttl", "60"), "missing --weight-residency-ttl 60");

    // Verify OpenAI payload building (managed vs external)
    const json req = { { "prompt", "a blue cube" }, { "size", "auto" }, { "quality", "low" } };
    cfg.default_size = "512x512";
    const json managed_payload = server_image_gen_build_payload(req, cfg, true, true);
    require(managed_payload.at("size") == "512x512", "managed payload size mismatch");
    require(managed_payload.at("prompt").get<std::string>().find("<sd_cpp_extra_args>") != std::string::npos,
            "managed payload must embed sd_cpp_extra_args");
    require(managed_payload.at("prompt").get<std::string>().find("\"sample_steps\":4") != std::string::npos,
            "managed payload low quality should set 4 steps");

    const json external_payload = server_image_gen_build_payload(req, cfg, false, true);
    require(external_payload.at("prompt") == "a blue cube", "external payload must not inject sd_cpp_extra_args");

    // 2. Flat layout with TAE fallback
    const fs::path flat_dir = tmp_root / "flat";
    touch_file(flat_dir / "z_image_turbo-Q5_0.gguf");
    touch_file(flat_dir / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
    touch_file(flat_dir / "taef1.safetensors");
    server_image_gen_config flat_cfg;
    flat_cfg.zimage_dir = flat_dir.generic_string();
    const auto flat_found = server_image_gen_discover_models(flat_cfg);
    require(flat_found.ready && flat_found.vae.empty() && !flat_found.tae.empty(), "flat TAE fallback failed");

    // 3. Incomplete layout reports exact missing components
    const fs::path partial_dir = tmp_root / "partial";
    touch_file(partial_dir / "z_image_turbo-Q4_0.gguf");
    server_image_gen_config partial_cfg;
    partial_cfg.zimage_dir = partial_dir.generic_string();
    const auto partial_found = server_image_gen_discover_models(partial_cfg);
    require(!partial_found.ready && partial_found.missing.size() == 2, "incomplete models must report missing llm + vae");
}

// The test binary doubles as sd-server. Its slow job deliberately keeps running
// after a socket closes, so cancellation must stop the process before retry.
static int mock_sd_server(int port) {
    httplib::Server server;
    server.Get("/v1/models", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(R"({"data":[{"id":"sd-cpp-local"}]})", "application/json");
    });
    server.Post("/v1/images/generations", [](const httplib::Request & req, httplib::Response & res) {
        if (req.body.find("hold") != std::string::npos) {
            std::this_thread::sleep_for(std::chrono::seconds(3));
        }
        res.set_content(R"({"data":[{"b64_json":"iVBORw0KGgo="}]})", "application/json");
    });
    return server.listen("127.0.0.1", port) ? 0 : 1;
}

static int test_validation_and_external_http_serialization() {
    // Validation & unconfigured errors
    {
        server_image_gen_config empty_cfg;
        empty_cfg.sd_server_path = "/nonexistent/sd-server-missing";
        empty_cfg.zimage_dir     = "/nonexistent/zimage-missing";
        server_image_gen gen(empty_cfg);

        const auto bad_json = gen.handle_generations("{invalid");
        require(bad_json.status == 400, "invalid JSON must return 400");

        const auto empty_prompt = gen.handle_generations(R"({"prompt":"   "})");
        require(empty_prompt.status == 400, "empty prompt must return 400");
        require(gen.handle_generations(R"({"prompt":"test <sd_cpp_extra_args>{}</sd_cpp_extra_args>"})").status == 400,
                "a client cannot inject worker arguments");
        require(gen.handle_generations(R"({"prompt":"test"})").status == 503,
                "a missing configured executable must not select another binary");
    }

    // Real loopback HTTP server acting as --image-gen-url
    httplib::Server mock_srv;
    std::atomic<int> active{ 0 };
    std::atomic<int> max_concurrent{ 0 };
    std::atomic<int> call_count{ 0 };
    std::atomic<int> blocked{ 0 };
    std::atomic<bool> release{ false };

    mock_srv.Post("/v1/images/generations", [&](const httplib::Request & req, httplib::Response & res) {
        const int cur = ++active;
        int prev_max = max_concurrent.load();
        while (cur > prev_max && !max_concurrent.compare_exchange_weak(prev_max, cur)) {}
        ++call_count;

        const json body = json::parse(req.body);
        if (body.at("prompt") == "hold") {
            ++blocked;
            while (!release && !req.is_connection_closed()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        if (body.at("prompt") == "trigger_error") {
            --active;
            res.status = 500;
            res.set_content("upstream boom", "text/plain");
            return;
        }
        require(body.at("size") == "512x512", "expected normalized 512x512 size");
        require(body.at("response_format") == "b64_json", "expected b64_json response_format");
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        --active;

        const json reply = {
            { "created", 1700000000 },
            { "data", json::array({
                {
                    { "b64_json", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==" },
                    { "revised_prompt", "refined: " + body.at("prompt").get<std::string>() },
                }
            }) },
        };
        res.status = 200;
        res.set_content(reply.dump(), "application/json");
    });

    const int port = mock_srv.bind_to_any_port("127.0.0.1");
    require(port > 0, "failed to bind loopback mock image server");
    std::thread srv_thread([&]() { mock_srv.listen_after_bind(); });

    server_image_gen_config cfg;
    cfg.external_url = "http://127.0.0.1:" + std::to_string(port);
    cfg.default_size = "512x512";
    server_image_gen gen(cfg);

    server_image_gen_response r1;
    server_image_gen_response r2;
    std::thread t1([&]() {
        r1 = gen.handle_generations(R"({"prompt":"first robot","size":"auto"})");
    });
    std::thread t2([&]() {
        r2 = gen.handle_generations(R"({"prompt":"second robot","size":"512x512"})");
    });
    t1.join();
    t2.join();

    require(r1.status == 200 && r2.status == 200, "both serialized requests must succeed");
    require(call_count.load() == 2, "expected 2 upstream calls");
    require(max_concurrent.load() == 1, "concurrent image generation calls must be serialized (max concurrency 1)");

    const json j1 = json::parse(r1.body);
    require(j1.at("created") == 1700000000, "created timestamp mismatch");
    require(j1.at("output_format") == "png", "output_format mismatch");
    require(j1.at("data")[0].at("b64_json") == "iVBORw0KGgoAAAANSUhEUg==", "data URI prefix must be stripped");
    require(j1.at("data")[0].at("revised_prompt") == "refined: first robot", "revised_prompt mismatch");

    const auto err_res = gen.handle_generations(R"({"prompt":"trigger_error"})");
    require(err_res.status == 500, "upstream 500 should propagate");
    require(err_res.body.find("upstream boom") != std::string::npos, "upstream error message missing");

    using namespace std::chrono_literals;
    const auto wait_for_hold = [&](int count) {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (blocked < count && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(10ms);
        }
        return blocked == count;
    };
    std::atomic<bool> cancel{ false };
    auto running = std::async(std::launch::async, [&] {
        return gen.handle_generations(R"({"prompt":"hold"})", [&] { return cancel.load(); });
    });
    const bool started = wait_for_hold(1);
    auto queued = std::async(std::launch::async, [&] {
        int checks = 0;
        return gen.handle_generations(R"({"prompt":"queued"})", [&] { return ++checks > 1; });
    });
    const bool left_queue = queued.wait_for(1s) == std::future_status::ready;
    cancel = true;
    const bool stopped = running.wait_for(1s) == std::future_status::ready;
    release = true;
    const auto first = running.get();
    const auto second = queued.get();
    const int sent = call_count;
    const auto retry = gen.handle_generations(R"({"prompt":"after cancel"})");

    release = false;
    auto pending = std::async(std::launch::async, [&] {
        return gen.handle_generations(R"({"prompt":"hold"})");
    });
    const bool restarted = wait_for_hold(2);
    gen.shutdown();
    const bool interrupted = pending.wait_for(1s) == std::future_status::ready;
    release = true;
    const auto shutdown_response = pending.get();
    mock_srv.stop();
    if (srv_thread.joinable()) {
        srv_thread.join();
    }
    require(started && restarted, "slow requests must reach the mock server");
    require(left_queue && second.status == 499 && sent == 4, "cancelled waiter must leave promptly without an upstream request");
    require(stopped && first.status == 499, "in-flight cancellation must interrupt the blocking POST");
    require(retry.status == 200, "the image slot must be available after cancellation");
    require(interrupted && shutdown_response.status == 503, "shutdown must interrupt an external POST");
    return port;
}

static void test_managed_cancellation(const std::string & self, int port) {
    server_image_gen_config cfg;
    cfg.base_port = port;
    cfg.port_range = 1;
    cfg.startup_timeout_ms = 5000;
    cfg.sd_server_path = self;
    // The mock accepts any existing file as a placeholder for each model.
    cfg.diffusion_model_path = cfg.llm_path = cfg.vae_path = self;
    server_image_gen gen(cfg);
    const auto result = gen.handle_generations(R"({"prompt":"hold"})", [&]() { return gen.is_running(); });
    require(result.status == 499 && !gen.is_running(), "cancel must reap the managed process");
    const auto retry = gen.handle_generations(R"({"prompt":"retry"})");
    require(retry.status == 200 && gen.active_port() == port, "retry must be able to restart on the same port");
    gen.shutdown();
    require(!gen.is_running(), "shutdown must reap the replacement process");
}

int main(int argc, char ** argv) try {
    if (argc > 1 && std::string(argv[1]) == "--list-devices") {
        std::puts("CPU\tTest device");
        return 0;
    }
    if (argc > 4 && std::string(argv[1]) == "--listen-ip" && std::string(argv[3]) == "--listen-port") {
        return mock_sd_server(std::stoi(argv[4]));
    }
    test_size_quality_and_data_uri();
    test_device_parsing_and_ranking();
    test_model_discovery_and_args();
    const int port = test_validation_and_external_http_serialization();
    test_managed_cancellation(fs::absolute(argv[0]).string(), port);
    std::printf("test-server-image-gen: ALL PASS\n");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "test-server-image-gen: %s\n", e.what());
    return 1;
}
