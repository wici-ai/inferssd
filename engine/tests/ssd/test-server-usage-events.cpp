// A usage event says which route a request came to and who sent it, and why it failed, so a host can show each
// request without reading the server log. The caller is known by its API key: a name the host gave it, written
// inferssd-<name>, or the first 10 characters of any other key, which may be a secret. Writes the events of a few
// requests to a temporary directory and reads them back. The server's part (which routes count, the counts it
// gives each request and how a request ends) runs on a one-layer model written here, on the CPU.
#include "inferssd/usage.h"
#include "server-context.h"
#include "server-http.h"
#include "gguf.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;
using namespace std::chrono_literals;

static void require(bool ok, const std::string & message) {
    if (!ok) { throw std::runtime_error(message); }
}

static server_usage_caller caller(const std::map<std::string, std::string> & headers) {
    return server_usage_caller::from_request("/v1/responses", headers);
}

static void test_caller() {
    require(caller({}).route == "/v1/responses", "the route is kept");
    require(caller({}).client.empty() && caller({}).user_agent.empty(), "no headers give no caller");
    require(caller({ { "Authorization", "Bearer inferssd-codex" } }).client == "codex", "a bearer key names the caller");
    require(caller({ { "authorization", "Bearer inferssd-claude-desktop" } }).client == "claude-desktop", "the header's case does not matter");
    require(caller({ { "x-api-key", "inferssd-my_tool2" } }).client == "my_tool2", "X-Api-Key names the caller too");
    require(caller({ { "Authorization", "Bearer inferssd-a" }, { "X-Api-Key", "inferssd-b" } }).client == "a", "Authorization comes first");
    // any other key may be a secret: its first 10 characters name the caller, and no more is kept
    require(caller({ { "Authorization", "Bearer sk-proj-abcdef0123456789" } }).client == "sk-proj-ab", "another key is cut to 10");
    require(caller({ { "Authorization", "Bearer inferssd" } }).client == "inferssd", "the bare prefix is a key of its own");
    require(caller({ { "Authorization", "Bearer inferssd-" } }).client == "inferssd-", "the prefix with no name too");
    require(caller({ { "X-Api-Key", "My Tool" } }).client == "My Tool", "a short key need not look like a name");
    require(caller({ { "Authorization", "Bearer inferssd-" + std::string(200, 'k') } }).client.size() == 64, "a long name is cut to 64");
    require(caller({ { "Authorization", "Bearer a\tb\x01" "c" } }).client == "abc", "only printable ASCII is kept");
    require(caller({ { "User-Agent", "codex_cli_rs/0.169.0 (Mac OS 26.2; arm64)" } }).user_agent == "codex_cli_rs/0.169.0 (Mac OS 26.2; arm64)",
            "the User-Agent is kept");
    require(caller({ { "user-agent", std::string(300, 'a') } }).user_agent.size() == 120, "a long User-Agent is cut");
    require(caller({ { "User-Agent", "a\tb\xc3\xa9\x01" "c" } }).user_agent == "abc", "only printable ASCII is kept");
}

// INFERSSD_USAGE_DIR set to the directory, or unset with nullptr
static void set_usage_dir(const fs::path * directory) {
#if defined(_WIN32)
    _wputenv_s(L"INFERSSD_USAGE_DIR", directory ? directory->c_str() : L"");
#else
    if (directory) {
        setenv("INFERSSD_USAGE_DIR", directory->c_str(), 1);
    } else {
        unsetenv("INFERSSD_USAGE_DIR");
    }
#endif
}

static std::vector<json> events(const std::filesystem::path & directory) {
    std::ifstream      in(directory / "usage-events.jsonl", std::ios::binary);
    std::vector<json>  result;
    for (std::string line; std::getline(in, line);) {
        require(!in.eof(), "a usage record must end with a newline");
        result.push_back(json::parse(line));
    }
    return result;
}

static void test_events() {
    const auto directory = std::filesystem::temp_directory_path() / ("inferssd-usage-test-" + std::to_string(std::rand()));
    std::filesystem::remove_all(directory);
    set_usage_dir(&directory);
    const auto log = server_usage_log::from_environment();
    require(log != nullptr, "the log opens in a new directory");
    {
        // completed: its counts, what the slot already held and the times
        auto request = log->begin(server_usage_caller::from_request(
            "/v1/responses", { { "Authorization", "Bearer inferssd-codex" }, { "User-Agent", "codex_cli_rs/0.169.0" } }));
        require(request->id().rfind("req-", 0) == 0, "a request has an ID");
        request->add(812, 28);
        request->add_work(700, 1234.9, 2000.2);
        request->set_outcome(SERVER_USAGE_COMPLETED);
    }
    {
        // failed before it ran, from a caller with no key: the first reason is the one kept
        auto request = log->begin(server_usage_caller::from_request("/v1/chat/completions", {}));
        request->set_error("image input is not supported");
        request->set_error("a later reason");
    }
    const auto lines = events(directory);
    std::filesystem::remove_all(directory);
    require(lines.size() == 4, "two requests write four events");
    require(lines[0].dump() == json({ { "event_id", lines[0].at("event_id") }, { "type", "request_received" },
                                      { "request_id", lines[0].at("request_id") }, { "occurred_at", lines[0].at("occurred_at") },
                                      { "route", "/v1/responses" }, { "client", "codex" }, { "user_agent", "codex_cli_rs/0.169.0" } }).dump(),
            "request_received names the route and the caller: " + lines[0].dump());
    require(lines[1].at("request_id") == lines[0].at("request_id") && lines[1].at("type") == "usage_finalized", "the two events pair");
    require(lines[1].at("input_tokens") == 812 && lines[1].at("output_tokens") == 28 && lines[1].at("token_count") == 840, "counts");
    require(lines[1].at("cached_tokens") == 700 && lines[1].at("prompt_ms") == 1234 && lines[1].at("output_ms") == 2000, "work");
    require(lines[1].at("outcome") == "completed" && !lines[1].contains("error"), "a completed request has no error");
    require(lines[2].at("route") == "/v1/chat/completions" && !lines[2].contains("client") && !lines[2].contains("user_agent"),
            "an unnamed caller leaves the fields out: " + lines[2].dump());
    require(lines[3].at("outcome") == "failed" && lines[3].at("error") == "image input is not supported", "the first reason is kept");
    require(lines[3].at("cached_tokens") == 0 && lines[3].at("prompt_ms") == 0 && lines[3].at("output_ms") == 0, "nothing ran");

    // without the variable nothing is written
    set_usage_dir(nullptr);
    require(server_usage_log::from_environment() == nullptr, "no log without INFERSSD_USAGE_DIR");
}

// One llama layer with a byte vocabulary: enough for the server to tokenize, decode and sample on the CPU.
static void write_model(const fs::path & path) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 1u << 20, nullptr, false }), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "could not create the model fixture");
    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", 512);
    gguf_set_val_u32(model.get(), "llama.embedding_length", 32);
    gguf_set_val_u32(model.get(), "llama.block_count", 1);
    gguf_set_val_u32(model.get(), "llama.feed_forward_length", 32);
    gguf_set_val_u32(model.get(), "llama.attention.head_count", 1);
    gguf_set_val_f32(model.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(model.get(), "tokenizer.ggml.eos_token_id", 2);
    std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
    for (unsigned i = 0; i < 256; ++i) {
        char text[7];
        std::snprintf(text, sizeof(text), "<0x%02X>", i);
        words.emplace_back(text);
    }
    std::vector<const char *> tokens;
    for (const auto & word : words) {
        tokens.push_back(word.c_str());
    }
    std::vector<int32_t> types(words.size(), 6);
    types[0] = 2;
    types[1] = types[2] = 3;
    const std::vector<float> scores(words.size(), 0.0f);
    gguf_set_arr_str(model.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(model.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    const auto add = [&](const char * name, int rows) {
        auto * tensor = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 32, rows) :
                               ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, 32);
        ggml_set_name(tensor, name);
        auto * values = static_cast<float *>(tensor->data);
        std::fill(values, values + ggml_nelements(tensor), 0.25f);
        gguf_add_tensor(model.get(), tensor);
    };
    add("token_embd.weight", 259);
    add("output_norm.weight", 0);
    add("output.weight", 259);
    add("blk.0.attn_norm.weight", 0);
    add("blk.0.attn_q.weight", 32);
    add("blk.0.attn_k.weight", 32);
    add("blk.0.attn_v.weight", 32);
    add("blk.0.attn_output.weight", 32);
    add("blk.0.ffn_norm.weight", 0);
    add("blk.0.ffn_gate.weight", 32);
    add("blk.0.ffn_down.weight", 32);
    add("blk.0.ffn_up.weight", 32);
    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "could not write the model fixture");
}

// A server with two slots of 256 tokens whose usage events go to a directory; its routes are called as the HTTP
// server calls them.
struct usage_server {
    common_params params;
    server_context context;
    std::unique_ptr<server_routes> routes;
    std::thread loop;
    bool stopped = false;

    explicit usage_server(const fs::path & model) {
        params.model.path = model.string();
        params.devices = { nullptr };
        params.n_gpu_layers = 0;
        params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
        params.n_ctx = 512;
        params.n_batch = params.n_ubatch = 32;
        params.n_parallel = 2;
        params.ctx_shift = true;
        params.fit_params = params.warmup = false;
        params.use_jinja = true;
        params.chat_template = "chatml";
        require(context.load_model(params), "could not load the model fixture");
        routes = std::make_unique<server_routes>(params, context);
        routes->update_meta(context);
        loop = std::thread([this] { context.start_loop(); });
    }

    // what the server does when it exits: the loop stops, then the open requests are finished
    void stop() {
        if (!stopped) {
            stopped = true;
            context.terminate();
            loop.join();
            context.finish_usage();
        }
    }

    ~usage_server() { stop(); }
};

static const std::function<bool()> keep_going = [] { return false; };

// A request and its response. The request lives as long as the response, as in the HTTP server: a stream reads
// it while it is sent.
struct exchange {
    std::unique_ptr<server_http_req> req;
    server_http_res_ptr res;

    server_http_res * operator->() const { return res.get(); }
    // the HTTP server lets the response go once it is sent or the client has left
    void reset() {
        res.reset();
        req.reset();
    }
};

static exchange call(const server_http_context::handler_t & route, const std::string & path,
        const std::string & body, std::map<std::string, std::string> headers = {}) {
    exchange x;
    x.req = std::make_unique<server_http_req>(server_http_req{ {}, std::move(headers), path, "", body, {}, keep_going });
    x.res = route(*x.req);
    return x;
}

static exchange call(const server_http_context::handler_t & route, const std::string & path,
        const json & body, std::map<std::string, std::string> headers = {}) {
    return call(route, path, body.dump(), std::move(headers));
}

// a response's body, all of a stream's chunks included
static std::string body_of(server_http_res & res) {
    if (!res.is_stream()) {
        return res.data;
    }
    std::string data;
    for (bool more = true; more;) {
        std::string chunk;
        more = res.next(chunk);
        data += chunk;
    }
    return data;
}

// the body of a response the HTTP server has sent: the request's record is finished once the response goes
static std::string sent(exchange & x) {
    std::string data = body_of(*x.res);
    x.reset();
    return data;
}

static std::string send(const server_http_context::handler_t & route, const std::string & path,
        const std::string & body, std::map<std::string, std::string> headers = {}) {
    auto x = call(route, path, body, std::move(headers));
    return sent(x);
}

static std::string send(const server_http_context::handler_t & route, const std::string & path, const json & body,
        std::map<std::string, std::string> headers = {}) {
    return send(route, path, body.dump(), std::move(headers));
}

// the JSON of each server-sent event of a stream, [DONE] left out
static std::vector<json> stream_events(const std::string & data) {
    std::vector<json> result;
    std::istringstream lines(data);
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("data: ", 0) == 0 && line != "data: [DONE]") {
            result.push_back(json::parse(line.substr(6)));
        }
    }
    return result;
}

// the events written since the first `seen`, once n requests among them have their usage_finalized line
static std::vector<json> wait_finalized(const fs::path & directory, size_t seen, int n) {
    const auto deadline = std::chrono::steady_clock::now() + 15s;
    while (true) {
        auto all = events(directory);
        std::vector<json> fresh(all.begin() + std::min(seen, all.size()), all.end());
        const auto done = std::count_if(fresh.begin(), fresh.end(),
                [](const json & e) { return e.at("type") == "usage_finalized"; });
        if (done >= n || std::chrono::steady_clock::now() > deadline) {
            return fresh;
        }
        std::this_thread::sleep_for(20ms);
    }
}

// the two events of one request, checked for what every request's events have
static std::pair<json, json> single_request(const std::vector<json> & lines) {
    require(lines.size() == 2 && lines[0].at("type") == "request_received" && lines[1].at("type") == "usage_finalized",
            "expected the two events of one request");
    const json & received = lines[0];
    const json & finalized = lines[1];
    require(received.at("request_id") == finalized.at("request_id"), "the two events name one request");
    const auto check_fields = [](const json & event, std::initializer_list<const char *> required,
                                 std::initializer_list<const char *> optional) {
        size_t expected = required.size();
        for (const char * key : required) {
            require(event.contains(key), std::string("missing field ") + key);
        }
        for (const char * key : optional) {
            expected += event.contains(key);
        }
        require(event.size() == expected, "unexpected fields in " + event.dump());
    };
    check_fields(received, { "event_id", "type", "request_id", "occurred_at", "route" }, { "client", "user_agent" });
    check_fields(finalized, { "event_id", "type", "request_id", "occurred_at", "token_count", "input_tokens",
                              "output_tokens", "cached_tokens", "prompt_ms", "output_ms", "outcome" }, { "error" });
    require(finalized.contains("error") == (finalized.at("outcome") == "failed"), "only a failed request has an error");
    const std::string id = received.at("event_id");
    const auto colon = id.rfind(':');
    require(finalized.at("event_id") == id.substr(0, colon) + ":" + std::to_string(std::stoll(id.substr(colon + 1)) + 1),
            "the events of a run are numbered in order");
    for (const auto & event : lines) {
        const std::string at = event.at("occurred_at");
        std::tm parsed{};
        std::istringstream text(at);
        text >> std::get_time(&parsed, "%Y-%m-%dT%H:%M:%SZ");
        require(!text.fail() && at.size() == 20 && at.back() == 'Z', "a UTC time to the second: " + at);
    }
    require(finalized.at("token_count") == finalized.at("input_tokens").get<int64_t>() +
            finalized.at("output_tokens").get<int64_t>(), "the token count adds up");
    return { received, finalized };
}

static std::string read_text(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// a completion that would not end by itself, left after `chunks` chunks; the response is returned unfinished
static exchange endless_stream(usage_server & server, int chunks) {
    auto res = call(server.routes->post_completions, "/completion",
            json{ { "prompt", "Once upon a time" }, { "n_predict", -1 }, { "ignore_eos", true }, { "stream", true } });
    require(res->status == 200 && res->is_stream(), "the endless completion did not stream");
    int seen = 0;
    std::string data;
    while (seen < chunks) {
        std::string chunk;
        require(res->next(chunk), "the endless stream ended");
        data += chunk;
        seen = (int) stream_events(data).size();
    }
    return res;
}

static void test_server(const fs::path & work) {
    const auto model = work / "usage-model.gguf";
    const auto directory = work / "usage";
    const auto log_path = work / "server.log";
    write_model(model);
    set_usage_dir(&directory);
    // the server log, to find the request IDs in
    common_log_set_file(common_log_main(), log_path.string().c_str());
    usage_server server(model);
    auto & routes = *server.routes;
    size_t seen = 0;
    const auto next_request = [&](int n = 1) {
        auto fresh = wait_finalized(directory, seen, n);
        seen += fresh.size();
        return fresh;
    };

    // a completion counts its prompt and its output
    {
        auto res = call(routes.post_completions, "/completion",
                json{ { "prompt", "I believe the meaning of life is" }, { "n_predict", 8 }, { "ignore_eos", true } });
        require(res->status == 200, "the completion failed");
        const json body = json::parse(sent(res));
        const auto [received, finalized] = single_request(next_request());
        require(finalized.at("outcome") == "completed", "a completion completes");
        require(finalized.at("input_tokens") == body.at("tokens_evaluated"), "the prompt is counted");
        require(finalized.at("output_tokens") == body.at("tokens_predicted") && body.at("tokens_predicted") == 8,
                "the output is counted");
        // the server log names the request where it starts and on the slot that took its task
        common_log_flush(common_log_main());
        const std::string log = read_text(log_path);
        const std::string id = received.at("request_id");
        require(log.find("usage events: request " + id + " to /completion") != std::string::npos &&
                log.find("| usage events: request " + id) != std::string::npos, "the server log names the request");
    }

    // a streamed chat counts what its last chunk reports
    {
        auto res = call(routes.post_chat_completions, "/v1/chat/completions",
                json{ { "max_tokens", 8 }, { "ignore_eos", true }, { "stream", true },
                      { "stream_options", { { "include_usage", true } } },
                      { "messages", json::array({ { { "role", "user" }, { "content", "What is the best book" } } }) } });
        json usage;
        for (const auto & chunk : stream_events(sent(res))) {
            if (chunk.contains("usage") && !chunk.at("usage").is_null()) {
                usage = chunk.at("usage");
            }
        }
        require(!usage.is_null(), "the stream reported its usage");
        const auto [received, finalized] = single_request(next_request());
        require(finalized.at("outcome") == "completed", "a streamed chat completes");
        require(finalized.at("input_tokens") == usage.at("prompt_tokens") &&
                finalized.at("output_tokens") == usage.at("completion_tokens") && usage.at("completion_tokens") == 8,
                "the streamed chat's counts are the ones it reported");
    }

    // the route and the caller: a key the host named, less its inferssd- prefix, or another key's first 10 characters
    {
        const json chat = { { "max_tokens", 4 }, { "ignore_eos", true },
                            { "messages", json::array({ { { "role", "user" }, { "content", "What is the best book" } } }) } };
        send(routes.post_chat_completions, "/v1/chat/completions", chat,
                { { "Authorization", "Bearer inferssd-codex" }, { "User-Agent", "codex_cli_rs/0.169.0" } });
        json message = chat;
        message["model"] = "x";
        send(routes.post_anthropic_messages, "/v1/messages", message,
                { { "X-Api-Key", "sk-ant-secret" }, { "User-Agent", "" } });
        auto fresh = next_request(2);
        std::vector<json> received;
        std::copy_if(fresh.begin(), fresh.end(), std::back_inserter(received),
                [](const json & e) { return e.at("type") == "request_received"; });
        require(received.size() == 2 && received[0].at("route") == "/v1/chat/completions" &&
                received[1].at("route") == "/v1/messages", "each request names its route");
        require(received[0].at("client") == "codex" && received[0].at("user_agent") == "codex_cli_rs/0.169.0",
                "a key the host named gives the caller");
        require(received[1].at("client") == "sk-ant-sec", "another key gives its first 10 characters");
        require(read_text(directory / "usage-events.jsonl").find("sk-ant-secret") == std::string::npos,
                "a key is never written whole");
    }

    // Anthropic's input_tokens leaves out the cache hits; the event counts the whole prompt and the hits apart
    {
        // a prompt no earlier request sent: the second message finds all of it in a slot
        const json message = { { "model", "x" }, { "max_tokens", 8 }, { "ignore_eos", true },
                               { "messages", json::array({ { { "role", "user" }, { "content", "Which book should I read first" } } }) } };
        std::vector<json> usage;
        for (int i = 0; i < 2; ++i) {
            auto res = call(routes.post_anthropic_messages, "/v1/messages", message);
            require(res->status == 200, "the message failed");
            usage.push_back(json::parse(sent(res)).at("usage"));
        }
        auto fresh = next_request(2);
        std::vector<json> finalized;
        std::copy_if(fresh.begin(), fresh.end(), std::back_inserter(finalized),
                [](const json & e) { return e.at("type") == "usage_finalized"; });
        require(finalized.size() == 2, "two messages");
        for (int i = 0; i < 2; ++i) {
            const int64_t cached = usage[i].value("cache_read_input_tokens", 0);
            require(finalized[i].at("input_tokens") == usage[i].at("input_tokens").get<int64_t>() + cached &&
                    finalized[i].at("output_tokens") == usage[i].at("output_tokens") &&
                    finalized[i].at("cached_tokens") == cached,
                    "the event counts the whole prompt and the cache hits the response reports: " +
                    finalized[i].dump() + " " + usage[i].dump());
        }
        require(finalized[1].at("cached_tokens").get<int64_t>() > finalized[0].at("cached_tokens").get<int64_t>(),
                "the second message reuses the first one's prompt");
    }

    // Responses
    {
        auto res = call(routes.post_responses_oai, "/v1/responses",
                json{ { "input", "What is the best book" }, { "max_output_tokens", 8 }, { "ignore_eos", true } });
        require(res->status == 200, "the response failed");
        const json usage = json::parse(sent(res)).at("usage");
        const auto [received, finalized] = single_request(next_request());
        require(finalized.at("outcome") == "completed" && finalized.at("input_tokens") == usage.at("input_tokens") &&
                finalized.at("output_tokens") == usage.at("output_tokens"), "a response counts what it reports");
    }

    // every completion route
    const std::vector<std::pair<std::string, const server_http_context::handler_t *>> completion_routes = {
        { "/completion", &routes.post_completions },
        { "/completions", &routes.post_completions },
        { "/v1/completions", &routes.post_completions_oai },
    };
    for (const auto & [path, route] : completion_routes) {
        auto res = call(*route, path, json{ { "prompt", "I believe" }, { "max_tokens", 4 }, { "n_predict", 4 } });
        require(res->status == 200, "a completion route failed");
        sent(res);
        const auto [received, finalized] = single_request(next_request());
        require(received.at("route") == path, "the completion route is named");
    }

    // the candidates of one request add up and share its prompt
    {
        auto res = call(routes.post_chat_completions, "/v1/chat/completions",
                json{ { "max_tokens", 8 }, { "n", 2 }, { "ignore_eos", true },
                      { "messages", json::array({ { { "role", "user" }, { "content", "What is the best book" } } }) } });
        const json body = json::parse(sent(res));
        require(body.at("choices").size() == 2, "two candidates");
        const auto [received, finalized] = single_request(next_request());
        require(finalized.at("input_tokens") == body.at("usage").at("prompt_tokens") &&
                finalized.at("output_tokens") == 16, "the candidates' outputs add up over one prompt");
    }

    // the prompts of one request add up
    {
        auto res = call(routes.post_completions, "/completion",
                json{ { "prompt", json::array({ "I believe", "The sky is" }) }, { "n_predict", 4 }, { "ignore_eos", true } });
        const json body = json::parse(sent(res));
        require(body.is_array() && body.size() == 2, "two results");
        const auto [received, finalized] = single_request(next_request());
        require(finalized.at("input_tokens") == body[0].at("tokens_evaluated").get<int64_t>() +
                body[1].at("tokens_evaluated").get<int64_t>() && finalized.at("output_tokens") == 8,
                "the prompts and outputs add up");
    }

    // a request whose body cannot be read fails with no tokens and keeps the reason the response gives
    {
        std::string reason;
        try {
            call(routes.post_chat_completions, "/v1/chat/completions", std::string("{"));
        } catch (const std::exception & e) {
            reason = e.what();
        }
        require(!reason.empty(), "an unreadable body is refused");
        const auto [received, finalized] = single_request(next_request());
        require(finalized.at("outcome") == "failed" && finalized.at("input_tokens") == 0 &&
                finalized.at("output_tokens") == 0 && finalized.at("error") == reason,
                "the failure keeps the response's reason: " + finalized.dump());
    }

    // other routes are not counted
    {
        const json chat = json::array({ { { "role", "user" }, { "content", "hi" } } });
        send(routes.get_health, "/health", std::string());
        send(routes.get_models, "/v1/models", std::string());
        send(routes.get_props, "/props", std::string());
        send(routes.post_tokenize, "/tokenize", json{ { "content", "hello" } });
        send(routes.post_apply_template, "/apply-template", json{ { "messages", chat } });
        send(routes.post_anthropic_count_tokens, "/v1/messages/count_tokens",
                json{ { "model", "x" }, { "messages", chat } });
        // A completion after them: its two events must be the only new ones.
        auto res = call(routes.post_completions, "/completion", json{ { "prompt", "hi" }, { "n_predict", 1 } });
        require(res->status == 200, "the completion failed");
        sent(res);
        const auto [received, finalized] = single_request(next_request());
        require(received.at("route") == "/completion", "only inference routes are counted");
    }

    // a stream the client leaves is cancelled and keeps its counts
    {
        auto res = endless_stream(server, 5);
        res.reset();
        const auto [received, finalized] = single_request(next_request());
        require(finalized.at("outcome") == "cancelled" && finalized.at("input_tokens").get<int64_t>() > 0 &&
                finalized.at("output_tokens").get<int64_t>() >= 5, "a left stream keeps its counts: " + finalized.dump());
    }

    // stopping the server finishes the requests still open
    {
        auto res = endless_stream(server, 5);
        server.stop();
        auto fresh = events(directory);
        fresh.erase(fresh.begin(), fresh.begin() + seen);
        const auto [received, finalized] = single_request(fresh);
        require(finalized.at("outcome") == "cancelled" && finalized.at("output_tokens").get<int64_t>() >= 5,
                "a request open when the server stops is finished as cancelled: " + finalized.dump());
        res.reset();
        require(events(directory).size() == seen + 2, "a finished request is written once");
    }
    set_usage_dir(nullptr);
    common_log_set_file(common_log_main(), nullptr);
}

int main(int argc, char **) {
    const auto work = fs::temp_directory_path() / ("inferssd-usage-server-" + std::to_string(std::random_device{}()));
    try {
        require(argc == 1, "usage: test-server-usage-events");
        test_caller();
        test_events();
        require(fs::create_directory(work), "could not create the test directory");
        struct cleanup {
            const fs::path & path;
            ~cleanup() { std::error_code error; fs::remove_all(path, error); }
        } remove_work{ work };
        test_server(work);
        std::puts("usage events: PASS");
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
