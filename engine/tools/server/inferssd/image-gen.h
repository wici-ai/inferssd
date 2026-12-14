#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <string>

struct common_params;

struct server_image_gen_response {
    int status;
    std::string body;
    std::string error_message;
    bool cancelled = false;
};

// The operator owns the image service. Only a single outgoing request is active at a time.
class server_image_gen {
public:
    explicit server_image_gen(const common_params & params);
    server_image_gen_response handle_generations(const std::string & body,
            const std::function<bool()> & should_stop = {});
    // The signal handler can interrupt a thread that holds the slot. Wait only during cleanup.
    void request_stop() noexcept { stopping.store(true); }
    void shutdown();

private:
    const std::string url;
    const int timeout_read;
    const int timeout_write;
    std::timed_mutex slot;
    static_assert(std::atomic<bool>::is_always_lock_free);
    std::atomic<bool> stopping{false};
};
