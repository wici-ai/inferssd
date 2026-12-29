#include <cpp-httplib/httplib.h>

#include "inferssd/image-gen.h"
#include "server-common.h"
#include "server-context.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void test_route_usage(const common_params & cfg, const std::atomic<int> & calls) {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("inferssd-image-usage-" + std::to_string(std::random_device{}()));
    require(fs::create_directory(dir), "could not create usage directory");
    struct cleanup {
        const fs::path & dir;
        ~cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } remove_dir{dir};
#if defined(_WIN32)
    _wputenv_s(L"INFERSSD_USAGE_DIR", dir.c_str());
#else
    setenv("INFERSSD_USAGE_DIR", dir.c_str(), 1);
#endif
    {
        server_context context;
        server_routes routes(cfg, context);
        int checks = 0;
        const std::function<bool()> disconnected = [&] { return ++checks >= 2; };
        server_http_req req{{}, {}, "/v1/images/generations", {}, R"({"prompt":"leaving"})", {}, disconnected};
        const int before = calls;
        // The first poll admits the waiter. It disconnects before the slot is handed over.
        require(routes.post_images_generations_oai(req)->status == 499 && calls == before,
                "a disconnect during slot acquisition must prevent the POST");
        req.body = "{}";
        require(routes.post_images_generations_oai(req)->status == 400, "invalid prompt should fail");
        routes.shutdown();
        checks = 0;
        req.body = R"({"prompt":"stopping"})";
        require(routes.post_images_generations_oai(req)->status == 503 && calls == before,
                "a stopped route must refuse new work");
    }
    std::ifstream in(dir / "usage-events.jsonl");
    std::vector<json> results;
    for (std::string line; std::getline(in, line);) {
        auto event = json::parse(line);
        if (event.at("type") == "usage_finalized") {
            results.push_back(std::move(event));
        }
    }
    require(results.size() == 3, "each image request must finalize exactly once");
    for (const auto i : {0, 2}) {
        require(results[i].at("outcome") == "cancelled" && !results[i].contains("error"),
                "a disconnected or stopped request is cancelled");
    }
    require(results[1].at("outcome") == "failed" && results[1].at("error") == "A non-empty image prompt is required.",
            "usage records the failure message");
}

static void test_validation_and_external_http_serialization() {
    // Validation & unconfigured errors
    {
        server_image_gen gen(common_params{});
        const auto bad_json = gen.handle_generations("{invalid");
        require(bad_json.status == 400, "invalid JSON must return 400");

        const auto empty_prompt = gen.handle_generations(R"({"prompt":"   "})");
        require(empty_prompt.status == 400, "empty prompt must return 400");
        require(gen.handle_generations(R"({"prompt":"test","url":"http://example.org"})").status == 503,
                "only the operator can enable the image route");
    }

    // Real loopback HTTP server acting as --image-gen-url
    httplib::Server mock_srv;
    std::atomic<int> active{ 0 };
    std::atomic<int> max_concurrent{ 0 };
    std::atomic<int> call_count{ 0 };
    std::atomic<int> blocked{ 0 };
    std::atomic<bool> release{ false };
    const json controls = {
        {"seed", 0}, {"steps", 4}, {"cfg_scale", 1.25}, {"sampler_name", "euler_a"}, {"scheduler", "simple"},
        {"negative_prompt", "blurry"}, {"background", "transparent"},
    };

    mock_srv.Post("/proxy/v1/images/generations", [&](const httplib::Request & req, httplib::Response & res) {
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
        if (body.at("prompt") == "first robot") {
            require(body.at("size") == "auto", "let the configured provider select the size");
            require(body.at("model") == "test-model" && !body.contains("url"), "only forward image fields");
            for (const auto & field : controls.items()) {
                require(body.contains(field.key()) && body.at(field.key()) == field.value(),
                        "forward explicit image controls unchanged");
            }
        } else if (body.at("prompt") == "second robot") {
            for (const auto & field : controls.items()) {
                require(!body.contains(field.key()), "let the image service default omitted controls");
            }
        }
        require(body.at("response_format") == "b64_json", "expected b64_json response_format");
        require(body.at("output_format") == "png", "expected png output_format");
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
    struct stop_server {
        httplib::Server & server;
        std::thread & thread;
        ~stop_server() { server.stop(); thread.join(); }
    } stop{mock_srv, srv_thread};

    common_params cfg;
    cfg.image_gen_url = "http://127.0.0.1:" + std::to_string(port) + "/proxy/";
    server_image_gen gen(cfg);

    server_image_gen_response r1;
    server_image_gen_response r2;
    std::thread t1([&]() {
        json request = {
            {"prompt", "first robot"}, {"size", "auto"}, {"model", "test-model"}, {"url", "http://example.org"},
            {"response_format", "url"}, {"output_format", "jpeg"},
        };
        request.update(controls);
        r1 = gen.handle_generations(request.dump());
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

    require(j1.at("data")[0].at("b64_json") == "iVBORw0KGgoAAAANSUhEUg==", "data URI prefix must be stripped");
    require(j1.at("data")[0].at("revised_prompt") == "refined: first robot", "revised_prompt mismatch");

    const auto err_res = gen.handle_generations(R"({"prompt":"trigger_error"})");
    require(err_res.status == 500, "upstream 500 should propagate");
    require(err_res.body.find("upstream boom") == std::string::npos, "keep upstream diagnostics private");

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
    test_route_usage(cfg, call_count);
    require(started && restarted, "slow requests must reach the mock server");
    require(left_queue && second.status == 499 && sent == 4, "cancelled waiter must leave promptly without an upstream request");
    require(stopped && first.status == 499, "in-flight cancellation must interrupt the blocking POST");
    require(retry.status == 200, "the image slot must be available after cancellation");
    require(interrupted && shutdown_response.status == 503, "shutdown must interrupt an external POST");
}

int main() try {
    test_validation_and_external_http_serialization();
    std::printf("test-server-image-gen: ALL PASS\n");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "test-server-image-gen: %s\n", e.what());
    return 1;
}
