#include <cpp-httplib/httplib.h>

#include "inferssd/image-gen.h"
#include "server-common.h"

#include <chrono>
#include <future>

server_image_gen::server_image_gen(const common_params & params)
    : url(params.image_gen_url), timeout_read(params.timeout_read), timeout_write(params.timeout_write) {}

void server_image_gen::shutdown() {
    request_stop();
    std::lock_guard<std::timed_mutex> wait(slot);
}

static server_image_gen_response image_error(int status, const std::string & message, bool cancelled = false) {
    const char * type = status == 400 ? "invalid_request_error" : status == 499 ? "cancelled_error" : "server_error";
    return {status, safe_json_to_str({{"error", {{"message", message}, {"type", type}, {"code", status}}}}),
            message, cancelled};
}

server_image_gen_response server_image_gen::handle_generations(
        const std::string & body, const std::function<bool()> & should_stop) {
    const auto request = json::parse(body, nullptr, false);
    if (!request.is_object() || !request.contains("prompt") || !request.at("prompt").is_string() ||
            request.at("prompt").get_ref<const std::string &>().find_first_not_of(" \t\r\n") == std::string::npos) {
        return image_error(400, "A non-empty image prompt is required.");
    }
    if (url.empty()) {
        return image_error(503, "Image generation requires --image-gen-url.");
    }

    httplib::detail::UrlComponents target;
    if (!httplib::detail::parse_url(url, target) || target.host.empty() ||
            (target.scheme != "http" && target.scheme != "https") ||
            url.find_first_of("?#@\r\n") != std::string::npos) {
        return image_error(500, "Invalid image generation URL.");
    }
#ifndef CPPHTTPLIB_SSL_ENABLED
    if (target.scheme == "https") {
        return image_error(500, "This build lacks HTTPS support for image generation.");
    }
#endif
    while (!target.path.empty() && target.path.back() == '/') {
        target.path.pop_back();
    }
    const std::string path = target.path + "/v1/images/generations";

    // The image server chooses its own defaults and capacity limits. Only forward image parameters.
    json payload = {{"prompt", request.at("prompt")}, {"response_format", "b64_json"}, {"output_format", "png"}};
    for (const auto * key : {"model", "n", "size", "quality", "style", "background", "negative_prompt",
                             "seed", "steps", "cfg_scale", "sampler_name", "scheduler"}) {
        if (request.contains(key)) {
            payload[key] = request.at(key);
        }
    }

    // A disconnected client must be able to leave the queue or interrupt a blocked POST.
    using namespace std::chrono_literals;
    const auto cancelled = [&]() { return should_stop && should_stop(); };
    std::unique_lock<std::timed_mutex> lock(slot, std::defer_lock);
    for (;;) {
        if (stopping) {
            return image_error(503, "Image service is stopping.", true);
        }
        if (cancelled()) {
            return image_error(499, "Image request cancelled.", true);
        }
        // A client may have left during the final wait, even when the lock was acquired.
        if (lock.owns_lock()) {
            break;
        }
        lock.try_lock_for(50ms);
    }

    httplib::Client client(url);
    if (!client.is_valid()) {
        return image_error(500, "Invalid image generation endpoint.");
    }
    client.set_connection_timeout(timeout_read, 0);
    client.set_read_timeout(timeout_read, 0);
    client.set_write_timeout(timeout_write, 0);
    auto pending = std::async(std::launch::async, [&]() {
        return client.Post(path, safe_json_to_str(payload), "application/json");
    });
    bool aborted = false;
    while (pending.wait_for(50ms) != std::future_status::ready) {
        aborted = aborted || cancelled();
        if (aborted || stopping) {
            client.stop();
        }
    }
    // Join the request before releasing its client and the shared slot.
    auto result = pending.get();
    if (stopping) {
        return image_error(503, "Image service is stopping.", true);
    }
    if (aborted) {
        return image_error(499, "Image request cancelled.", true);
    }
    if (!result) {
        return image_error(502, "Cannot reach the configured image service.");
    }
    if (result->status < 200 || result->status >= 300) {
        const int status = result->status >= 400 && result->status < 600 ? result->status : 502;
        return image_error(status, "Image service returned HTTP " + std::to_string(result->status));
    }

    auto reply = json::parse(result->body, nullptr, false);
    if (!reply.is_object() || !reply.contains("data") || !reply.at("data").is_array() || reply.at("data").empty()) {
        return image_error(502, "Image service returned no images.");
    }
    for (auto & item : reply.at("data")) {
        if (!item.is_object() || !item.contains("b64_json") || !item.at("b64_json").is_string()) {
            return image_error(502, "Image service returned invalid image data.");
        }
        auto & image = item.at("b64_json").get_ref<std::string &>();
        if (image.rfind("data:image/", 0) == 0) {
            const auto prefix = image.find(";base64,");
            if (prefix == std::string::npos) {
                return image_error(502, "Image service returned an invalid data URI.");
            }
            image.erase(0, prefix + sizeof(";base64,") - 1);
        }
        if (image.empty()) {
            return image_error(502, "Image service returned an empty image.");
        }
    }
    return {200, safe_json_to_str(reply), {}};
}
