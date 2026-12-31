#include "server-context.h"
#include "server-http.h"
#include "gguf.h"
#include "log.h"

#include <cpp-httplib/httplib.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

// The real route needs a vocabulary and context. A single CPU layer supplies
// both without a download; the queue supplies the scripted results.
static void write_model(const fs::path & path) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({1u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_empty(), gguf_free);
    require(weights && model, "could not create stream fixture");
    gguf_set_val_str(model.get(), "general.architecture", "llama");
    gguf_set_val_str(model.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(model.get(), "llama.context_length", 128);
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
    require(gguf_write_to_file(model.get(), path.string().c_str(), false), "could not write stream fixture");
}

enum class outcome { normal, early_error, late_error, message_error };

struct wire_probe {
    std::mutex mutex;
    std::condition_variable changed;
    size_t pings = 0;
    std::atomic<outcome> selected{outcome::normal};

    void send_result(server_response & queue, const server_task & request) {
        const outcome scenario = selected.load();
        const auto fail = [&] {
            auto result = std::make_unique<server_task_result_error>();
            result->id = request.id;
            result->index = request.index;
            result->err_type = ERROR_TYPE_INVALID_REQUEST;
            result->err_msg = "scripted request error";
            queue.send(std::move(result));
        };
        if (scenario == outcome::early_error) {
            fail();
            return;
        }

        auto begin = std::make_unique<server_task_result_cmpl_partial>();
        begin->id = request.id;
        begin->index = request.index;
        begin->is_begin = true;
        begin->res_type = TASK_RESPONSE_TYPE_ANTHROPIC;
        queue.send(std::move(begin));

        const auto send_text = [&] {
            auto partial = std::make_unique<server_task_result_cmpl_partial>();
            partial->id = request.id;
            partial->index = request.index;
            partial->res_type = TASK_RESPONSE_TYPE_ANTHROPIC;
            partial->content = "Ready.";
            partial->n_decoded = 1;
            partial->oaicompat_model = "test-model";
            partial->oaicompat_cmpl_id = "wire-test";
            queue.send(std::move(partial));
        };
        if (scenario == outcome::message_error) {
            send_text();
            fail();
            return;
        }

        // Cap the wait even if the stream stopped sending heartbeat events.
        {
            std::unique_lock<std::mutex> lock(mutex);
            const size_t count = scenario == outcome::normal ? 2 : 1;
            changed.wait_for(lock, 6s, [&] { return pings >= count; });
        }
        if (scenario == outcome::late_error) {
            fail();
            return;
        }

        send_text();

        auto final = std::make_unique<server_task_result_cmpl_final>();
        final->id = request.id;
        final->index = request.index;
        final->stream = true;
        final->res_type = TASK_RESPONSE_TYPE_ANTHROPIC;
        final->stop = STOP_TYPE_EOS;
        final->n_decoded = 1;
        final->oaicompat_model = "test-model";
        final->oaicompat_cmpl_id = "wire-test";
        queue.send(std::move(final));
    }

    void check(httplib::Client & client, outcome scenario) {
        selected.store(scenario);
        {
            std::lock_guard<std::mutex> lock(mutex);
            pings = 0;
        }
        std::string received;
        constexpr char ping[] = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
        size_t scan = 0;
        const auto response = client.Post("/v1/messages", httplib::Headers{},
            R"({"model":"test-model","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"Hello"}]})",
            "application/json", [&](const char * data, size_t size) {
                received.append(data, size);
                std::lock_guard<std::mutex> lock(mutex);
                while (true) {
                    const auto at = received.find(ping, scan);
                    if (at == std::string::npos) { break; }
                    ++pings;
                    scan = at + sizeof(ping) - 1;
                    changed.notify_all();
                }
                return true;
            });
        require(bool(response), "HTTP request did not complete");
        if (scenario == outcome::early_error) {
            require(response->status == 400, "error before slot start must remain HTTP 400");
            require(received.find("scripted request error") != std::string::npos && pings == 0,
                    "early error did not arrive as JSON without a ping");
            return;
        }

        require(response->status == 200 &&
                response->get_header_value("Content-Type").find("text/event-stream") == 0,
                "slot-start did not open an SSE response");
        if (scenario == outcome::late_error || scenario == outcome::message_error) {
            constexpr char event[] = "event: error\ndata: ";
            const auto error = received.find(event);
            require(error != std::string::npos, "missing SSE error");
            if (scenario == outcome::late_error) {
                require(pings >= 1 && received.find(ping) < error,
                        "late error must follow the ping inside the HTTP 200 stream");
            } else {
                require(pings == 0 && received.find("event: message_start\n") < error,
                        "error must follow the message on the stream with no pings");
            }
            const auto start = error + sizeof(event) - 1;
            const auto end = received.find("\n\n", start);
            require(end != std::string::npos, "incomplete SSE error");
            const auto payload = json::parse(received.substr(start, end - start));
            require(payload.value("type", "") == "invalid_request_error" &&
                    payload.value("message", "") == "scripted request error" && !payload.contains("error"),
                    "streamed error changed the inherited Anthropic payload");
            return;
        }

        const auto first = received.find(ping);
        const auto second = first == std::string::npos ? first : received.find(ping, first + sizeof(ping) - 1);
        const auto start = received.find("event: message_start\n");
        const auto stop = received.find("event: message_stop\n");
        require(pings >= 2 && second < start && start < stop && stop != std::string::npos,
                "expected two pings before a normal message start and stop");
        require(received.find("Ready.") != std::string::npos, "completion text did not reach the client");
    }
};

static void check_slot_start_preserves_first_delta() {
    common_chat_parser_params parser;
    parser.generation_prompt = "The template supplies the beginning of this reply. ";
    task_result_state state(parser);
    server_task_result_cmpl_partial begin{};
    begin.is_begin = true;
    begin.update(state);

    server_task_result_cmpl_partial first{};
    first.content = "Hello";
    first.update(state);
    require(first.oaicompat_msg_diffs.size() == 1 &&
            first.oaicompat_msg_diffs.front().content_delta == parser.generation_prompt + first.content,
            "slot-start consumed part of the first chat delta");
}

// A request that does not fit the slot is refused with the counts a client needs to shorten it, in the body
// the HTTP layer sends with status 400, and the slot serves the next request. The fixture's slot holds 128
// tokens: 128 leaves no room for a generated token and 129 does not fit at all.
static void check_context_limit_keeps_slot(server_context & context) {
    for (int count : {128, 129}) {
        auto rejected = context.get_response_reader();
        server_task over(SERVER_TASK_TYPE_COMPLETION);
        over.id = rejected.get_new_id();
        over.tokens = server_tokens(llama_tokens(count, 42), false);
        over.params.n_predict = 1;
        rejected.post_task(std::move(over));
        auto result = rejected.next([] { return false; });
        auto * error = dynamic_cast<server_task_result_error *>(result.get());
        require(error && error->err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE &&
                error->n_ctx == 128 && error->n_prompt_tokens == count, "wrong context boundary error");
        const json body = error->to_json();
        require(body.at("code") == 400 && body.at("type") == "exceed_context_size_error" &&
                body.at("n_ctx") == 128 && body.at("n_prompt_tokens") == count,
                "context boundary error lost its HTTP status or counts");
    }
    auto reader = context.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.tokens = server_tokens(llama_tokens(4, 42), false);
    task.params.n_predict = 1;
    reader.post_task(std::move(task));
    auto served = reader.next([] { return false; });
    require(dynamic_cast<server_task_result_cmpl_final *>(served.get()) != nullptr,
            "the slot did not serve a request after context boundary errors");
}

// The cases that need a slot of the fixture model: one loaded context and one loop for both.
static void check_slot(common_params params) {
    server_context context;
    require(context.load_model(params), "could not load slot fixture");
    auto reader = context.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.cli = true;
    task.cli_prompt = "Hello";
    task.params.stream = true;
    task.params.n_predict = 1;
    reader.post_task(std::move(task));

    struct worker {
        server_context & context;
        std::thread thread;
        ~worker() {
            context.terminate();
            thread.join();
        }
    } run{context, std::thread([&] { context.start_loop(); })};
    auto first = reader.next([] { return false; });
    auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(first.get());
    require((partial && !partial->tokens.empty()) || dynamic_cast<server_task_result_cmpl_final *>(first.get()),
            "CLI received a header marker before model output");
    check_context_limit_keeps_slot(context);
}

static void test_wire(const fs::path & model) {
    common_params params;
    params.model.path = model.string();
    params.devices = { nullptr };
    params.n_gpu_layers = 0;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
    params.n_ctx = 128;
    params.n_parallel = 1;
    params.fit_params = params.warmup = false;
    params.hostname = "127.0.0.1";
    params.port = 0;
    params.sse_ping_interval = 1;

    check_slot(params);
    server_context context;
    require(context.load_model(params), "could not load stream fixture");
    auto channel = context.get_response_reader();
    wire_probe probe;
    channel.queue_tasks.on_new_task([&](server_task && task) {
        if (task.type == SERVER_TASK_TYPE_COMPLETION) {
            probe.send_result(channel.queue_results, task);
        }
    });
    channel.queue_tasks.on_update_slots([] {});

    server_routes routes(params, context);
    routes.init_routes();
    routes.update_meta(context);
    server_http_context http;
    require(http.init(params), "could not initialize HTTP server");
    http.post("/v1/messages", routes.post_anthropic_messages);
    http.is_ready.store(true);
    require(http.start(), "could not start HTTP server");

    std::thread worker([&] { context.start_loop(); });
    struct cleanup {
        server_context & context;
        server_http_context & http;
        std::thread & worker;
        ~cleanup() {
            http.stop();
            http.thread.join();
            context.terminate();
            worker.join();
        }
    } stop{context, http, worker};
    httplib::Client client("127.0.0.1", http.port);
    client.set_read_timeout(9s);
    probe.check(client, outcome::early_error);
    probe.check(client, outcome::message_error);
    probe.check(client, outcome::normal);
    probe.check(client, outcome::late_error);
}

static void test_stream_abort_logging() {
    const auto log_path = fs::temp_directory_path() / ("inferssd-stream-abort-" +
        std::to_string(std::random_device{}()) + ".log");
    struct log_guard {
        const fs::path & path;
        ~log_guard() {
            common_log_flush(common_log_main());
            common_log_set_file(common_log_main(), nullptr);
            std::error_code ec;
            fs::remove(path, ec);
        }
    } guard{log_path};

    common_log_set_file(common_log_main(), log_path.string().c_str());
    common_log_set_verbosity_thold(LOG_LEVEL_INFO);

    common_params params;
    params.hostname = "127.0.0.1";
    params.port = 0;

    server_http_context http;
    require(http.init(params), "stream abort test: could not init HTTP server");

    http.get("/stream-ok", [](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        auto step = std::make_shared<int>(0);
        res->next = [step](std::string & out) -> bool {
            if (*step == 0) {
                ++(*step);
                out = "data: ok\n\n";
                return true;
            }
            out = "data: [DONE]\n\n";
            return false;
        };
        return res;
    });

    std::mutex mu;
    std::condition_variable cv;
    bool client_closed = false;
    bool abort_handler_done = false;
    http.get("/stream-abort", [&](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        auto count = std::make_shared<int>(0);
        auto done_flag = std::shared_ptr<void>(nullptr, [&](void *) {
            std::lock_guard<std::mutex> lock(mu);
            abort_handler_done = true;
            cv.notify_all();
        });
        res->next = [&, count, done_flag](std::string & out) -> bool {
            if (*count == 1) {
                // Hold the second chunk until the client has returned from Get and closed the socket.
                std::unique_lock<std::mutex> lock(mu);
                if (!cv.wait_for(lock, 5s, [&] { return client_closed; })) {
                    return false;
                }
            }
            if (++(*count) > 256) {
                return false;
            }
            out.assign(65536, 'a');
            return true;
        };
        return res;
    });

    http.is_ready.store(true);
    require(http.start(), "stream abort test: could not start HTTP server");
    {
        struct stop_http {
            server_http_context & http;
            ~stop_http() {
                http.stop();
                http.thread.join();
            }
        } stop{http};

        httplib::Client client("127.0.0.1", http.port);
        client.set_read_timeout(5s);
        auto head = client.Head("/stream-ok");
        require(head && head->status == 200 && head->body.empty(),
                "stream abort test: HEAD should complete without a body");
        auto ok_res = client.Get("/stream-ok");
        require(ok_res && ok_res->status == 200 && ok_res->body.find("[DONE]") != std::string::npos,
                "stream abort test: normal stream should complete");

        size_t received = 0;
        client.Get("/stream-abort", [&](const char *, size_t len) {
            received += len;
            return false; // close connection immediately after first chunk
        });
        {
            std::unique_lock<std::mutex> lock(mu);
            client_closed = true;
            cv.notify_all();
            require(received > 0, "stream abort test: expected at least one chunk before client disconnect");
            require(cv.wait_for(lock, 5s, [&] { return abort_handler_done; }),
                    "stream abort test: server stream response did not complete after disconnect");
        }
    }

    common_log_flush(common_log_main());
    std::ifstream in(log_path);
    std::ostringstream buf;
    buf << in.rdbuf();
    const std::string logs = buf.str();

    require(logs.find("http: stream write failed on /stream-ok") == std::string::npos &&
            logs.find("http: stream aborted on /stream-ok") == std::string::npos,
            "stream abort test: normal stream completion must not emit abort warnings");
    const bool logged_abort =
        logs.find("http: stream write failed on /stream-abort") != std::string::npos ||
        logs.find("http: stream aborted on /stream-abort") != std::string::npos;
    require(logged_abort,
            "stream abort test: expected abnormal stream termination warning in server log");
}

// Verifies two SSE liveness/diagnostic invariants over real HTTP:
// 1. Consecutive empty-SSE partial chunks arriving faster than sse_ping_interval must NOT starve
//    periodic SSE pings, and must emit a privacy-safe [srv_stream_silent] warning + recovery line.
// 2. Complete silence (zero results arriving past sse_ping_interval) must emit an SSE ping and
//    a privacy-safe [srv_stream_stall] diagnostic line reporting numeric loop-phase state only.
static void test_empty_chunk_ping_and_stall_logging(const fs::path & model) {
    const auto log_path = fs::temp_directory_path() / ("inferssd-stream-ping-stall-" +
        std::to_string(std::random_device{}()) + ".log");
    struct log_guard {
        const fs::path & path;
        ~log_guard() {
            common_log_flush(common_log_main());
            common_log_set_file(common_log_main(), nullptr);
            std::error_code ec;
            fs::remove(path, ec);
        }
    } lguard{log_path};

    common_log_set_file(common_log_main(), log_path.string().c_str());
    common_log_set_verbosity_thold(LOG_LEVEL_INFO);

    common_params params;
    params.model.path = model.string();
    params.devices = { nullptr };
    params.n_gpu_layers = 0;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
    params.n_ctx = 128;
    params.n_parallel = 1;
    params.fit_params = params.warmup = false;
    params.hostname = "127.0.0.1";
    params.port = 0;
    params.sse_ping_interval = 1;

    server_context context;
    require(context.load_model(params), "ping/stall test: could not load fixture model");
    auto channel = context.get_response_reader();

    std::atomic<int> mode{0}; // 0 = empty chunks every 80ms; 1 = stalled silence for 1.3s
    std::atomic<bool> stop_sender{false};
    std::thread sender;
    channel.queue_tasks.on_new_task([&](server_task && task) {
        if (task.type != SERVER_TASK_TYPE_COMPLETION) {
            return;
        }
        if (sender.joinable()) {
            sender.join();
        }
        const int cur_mode = mode.load();
        const int tid = task.id;
        const size_t idx = task.index;
        sender = std::thread([&, cur_mode, tid, idx] {
            auto begin = std::make_unique<server_task_result_cmpl_partial>();
            begin->id = tid;
            begin->index = idx;
            begin->is_begin = true;
            begin->res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
            channel.queue_results.send(std::move(begin));

            if (cur_mode == 0) {
                // Stream 20 empty chunks every 80ms (~1.6s total > 1s sse_ping_interval).
                // Each result arrives well within the 1s interval, so resetting the ping timer per
                // result would emit zero pings; preserving last_emit_ms emits a ping at ~1s.
                for (int k = 1; k <= 20 && !stop_sender.load(); ++k) {
                    std::this_thread::sleep_for(80ms);
                    auto empty_chunk = std::make_unique<server_task_result_cmpl_partial>();
                    empty_chunk->id = tid;
                    empty_chunk->index = idx;
                    empty_chunk->res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
                    empty_chunk->content = "";
                    empty_chunk->n_decoded = k;
                    empty_chunk->oaicompat_model = "test-model";
                    empty_chunk->oaicompat_cmpl_id = "ping-test";
                    channel.queue_results.send(std::move(empty_chunk));
                }
            } else {
                std::this_thread::sleep_for(1300ms);
            }

            auto text = std::make_unique<server_task_result_cmpl_partial>();
            text->id = tid;
            text->index = idx;
            text->res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
            text->content = "OK_PAYLOAD";
            text->n_decoded = 21;
            text->oaicompat_model = "test-model";
            text->oaicompat_cmpl_id = "ping-test";
            channel.queue_results.send(std::move(text));

            auto fin = std::make_unique<server_task_result_cmpl_final>();
            fin->id = tid;
            fin->index = idx;
            fin->stream = true;
            fin->res_type = TASK_RESPONSE_TYPE_OAI_CHAT;
            fin->stop = STOP_TYPE_EOS;
            fin->n_decoded = 21;
            fin->oaicompat_model = "test-model";
            fin->oaicompat_cmpl_id = "ping-test";
            channel.queue_results.send(std::move(fin));
        });
    });
    channel.queue_tasks.on_update_slots([] {});

    server_routes routes(params, context);
    routes.init_routes();
    routes.update_meta(context);
    server_http_context http;
    require(http.init(params), "ping/stall test: could not init HTTP server");
    http.post("/v1/chat/completions", routes.post_chat_completions);
    http.is_ready.store(true);
    require(http.start(), "ping/stall test: could not start HTTP server");

    std::thread worker([&] { context.start_loop(); });
    {
        struct cleanup {
            server_context & context;
            server_http_context & http;
            std::thread & worker;
            std::thread & sender;
            std::atomic<bool> & stop_sender;
            ~cleanup() {
                stop_sender.store(true);
                http.stop();
                http.thread.join();
                context.terminate();
                worker.join();
                if (sender.joinable()) {
                    sender.join();
                }
            }
        } stop{context, http, worker, sender, stop_sender};

        httplib::Client client("127.0.0.1", http.port);
        client.set_read_timeout(8s);

        const std::string canary = "PRIVATE_CANARY_PROMPT_948271";
        const std::string body =
            std::string("{\"model\":\"test-model\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"") +
            canary + "\"}]}";

        // 1. Empty-chunk stream must still emit SSE keepalive ping and complete normally.
        mode.store(0);
        std::string wire_empty;
        auto res0 = client.Post("/v1/chat/completions", httplib::Headers{}, body, "application/json",
            [&](const char * data, size_t len) {
                wire_empty.append(data, len);
                return true;
            });
        require(res0 && res0->status == 200, "ping/stall test: empty-chunk request failed");
        require(wire_empty.find(":\n\n") != std::string::npos,
                "ping/stall test: empty chunks starved SSE keepalive ping");
        require(wire_empty.find("OK_PAYLOAD") != std::string::npos &&
                wire_empty.find("[DONE]") != std::string::npos,
                "ping/stall test: empty-chunk stream did not deliver final payload");

        // 2. Stalled stream must emit SSE keepalive ping and log [srv_stream_stall].
        mode.store(1);
        std::string wire_stall;
        auto res1 = client.Post("/v1/chat/completions", httplib::Headers{}, body, "application/json",
            [&](const char * data, size_t len) {
                wire_stall.append(data, len);
                return true;
            });
        require(res1 && res1->status == 200, "ping/stall test: stall request failed");
        require(wire_stall.find(":\n\n") != std::string::npos,
                "ping/stall test: stalled stream did not emit SSE keepalive ping");
        require(wire_stall.find("OK_PAYLOAD") != std::string::npos,
                "ping/stall test: stalled stream did not deliver final payload");
    }

    common_log_flush(common_log_main());
    std::ifstream in(log_path);
    std::ostringstream buf;
    buf << in.rdbuf();
    const std::string logs = buf.str();

    require(logs.find("[srv_stream_silent]") != std::string::npos &&
            logs.find("empty_chunks=") != std::string::npos &&
            logs.find("silent_ms=") != std::string::npos &&
            logs.find("[srv_stream_silent] recovered") != std::string::npos,
            "ping/stall test: missing [srv_stream_silent] warning or recovery log");
    require(logs.find("[srv_stream_stall]") != std::string::npos &&
            logs.find("stall_timeouts=1") != std::string::npos &&
            logs.find("loop_phase=") != std::string::npos &&
            logs.find("decode_calls=") != std::string::npos,
            "ping/stall test: missing [srv_stream_stall] diagnostic log");
    require(logs.find("PRIVATE_CANARY_PROMPT_948271") == std::string::npos &&
            logs.find("OK_PAYLOAD") == std::string::npos,
            "ping/stall test: diagnostic log leaked prompt or completion text");
}

// Exercises real server_context::update_slots() (not a scripted no-op) to verify:
// 1. A reused slot running a multi-batch prompt reports n_decoded=0 during prefill rather than
//    leaking the previous request's decoded token count into loop_diag and [srv_stream_stall].
// 2. loop_diag.decode_calls increments 1-to-1 with actual llama_decode() invocations, reports
//    phase=decode inside llama_decode(), and returns to phase=idle once slots drain.
static void test_loop_diag_real_update_slots(const fs::path & model) {
    const auto log_path = fs::temp_directory_path() / ("inferssd-loop-diag-real-" +
        std::to_string(std::random_device{}()) + ".log");
    struct log_guard {
        const fs::path & path;
        ~log_guard() {
            common_log_flush(common_log_main());
            common_log_set_file(common_log_main(), nullptr);
            std::error_code ec;
            fs::remove(path, ec);
        }
    } lguard{log_path};

    common_log_set_file(common_log_main(), log_path.string().c_str());
    common_log_set_verbosity_thold(LOG_LEVEL_INFO);

    struct eval_probe {
        server_context * ctx = nullptr;
        std::mutex mu;
        std::vector<server_loop_diag_snapshot> snaps;
        uint64_t eval_decodes = 0;
        std::atomic<bool> stall_next_prefill{false};
        bool stalled_once = false;
    } probe;

    common_params params;
    params.model.path = model.string();
    params.devices = { nullptr };
    params.n_gpu_layers = 0;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
    params.n_ctx = 128;
    params.n_batch = 4;
    params.n_ubatch = 4;
    params.n_parallel = 1;
    params.fit_params = params.warmup = false;
    params.hostname = "127.0.0.1";
    params.port = 0;
    params.sse_ping_interval = 1;
    params.cb_eval = [](ggml_tensor * t, bool ask, void * user_data) -> bool {
        if (!t || !user_data) {
            return true;
        }
        const bool is_target = std::strcmp(t->name, "attn_norm-0") == 0;
        if (ask) {
            return is_target;
        }
        if (!is_target) {
            return true;
        }
        auto * p = static_cast<eval_probe *>(user_data);
        const auto snap = p->ctx->get_loop_diag_snapshot();
        bool do_sleep = false;
        {
            std::lock_guard<std::mutex> lock(p->mu);
            ++p->eval_decodes;
            p->snaps.push_back(snap);
            // SLOT_STATE_PROCESSING_PROMPT == 3
            if (p->stall_next_prefill.load() && !p->stalled_once && snap.active_slot_state == 3) {
                p->stalled_once = true;
                do_sleep = true;
            }
        }
        if (do_sleep) {
            // Hold inside real llama_decode() past sse_ping_interval so the HTTP stream
            // emits an SSE ping and logs [srv_stream_stall] from live loop_diag state.
            std::this_thread::sleep_for(1250ms);
        }
        return true;
    };
    params.cb_eval_user_data = &probe;

    server_context context;
    probe.ctx = &context;
    require(context.load_model(params), "real loop_diag test: could not load fixture model");
    {
        std::lock_guard<std::mutex> lock(probe.mu);
        probe.eval_decodes = 0;
        probe.snaps.clear();
    }

    server_routes routes(params, context);
    routes.init_routes();
    routes.update_meta(context);
    server_http_context http;
    require(http.init(params), "real loop_diag test: could not init HTTP server");
    http.post("/v1/chat/completions", routes.post_chat_completions);
    http.is_ready.store(true);
    require(http.start(), "real loop_diag test: could not start HTTP server");

    std::thread worker([&] { context.start_loop(); });
    {
        struct cleanup {
            server_context & context;
            server_http_context & http;
            std::thread & worker;
            ~cleanup() {
                http.stop();
                http.thread.join();
                context.terminate();
                worker.join();
            }
        } stop{context, http, worker};

        auto wait_idle = [&]() {
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (std::chrono::steady_clock::now() < deadline) {
                if (context.get_loop_diag_snapshot().phase == 0) {
                    return true;
                }
                std::this_thread::sleep_for(5ms);
            }
            return false;
        };

        // 1. First request on slot 0 decodes 3 tokens so slot.n_decoded == 3 before release.
        {
            auto reader = context.get_response_reader();
            server_task task(SERVER_TASK_TYPE_COMPLETION);
            task.id = reader.get_new_id();
            task.tokens = server_tokens(llama_tokens(4, 42), false);
            task.params.n_predict = 3;
            task.params.sampling.temp = 0;
            task.params.sampling.ignore_eos = true;
            reader.post_task(std::move(task));
            auto res = reader.next([] { return false; });
            auto * fin = dynamic_cast<server_task_result_cmpl_final *>(res.get());
            require(fin != nullptr && fin->n_decoded == 3,
                    "real loop_diag test: first request did not decode 3 tokens");
            require(wait_idle(), "real loop_diag test: loop did not return to idle after request 1");

            const auto snap = context.get_loop_diag_snapshot();
            std::lock_guard<std::mutex> lock(probe.mu);
            require(snap.decode_calls == probe.eval_decodes && snap.decode_calls == 3,
                    "real loop_diag test: decode_calls did not match actual llama_decode count on request 1");
            require(snap.last_decode_ms > 0, "real loop_diag test: last_decode_ms was not recorded");
            bool saw_gen_progress = false;
            for (const auto & s : probe.snaps) {
                require(s.phase == 2, "real loop_diag test: phase was not decode inside llama_decode");
                // SLOT_STATE_GENERATING == 5
                if (s.active_slot_state == 5 && s.n_decoded >= 1) {
                    saw_gen_progress = true;
                }
            }
            require(saw_gen_progress, "real loop_diag test: did not observe generation n_decoded progress");
            probe.snaps.clear();
        }

        // 2. Second request reuses slot 0 over real HTTP SSE with a long prompt (> n_batch=4) so
        //    slot.state == SLOT_STATE_PROCESSING_PROMPT while llama_decode() stalls > 1s.
        probe.stall_next_prefill.store(true);
        httplib::Client client("127.0.0.1", http.port);
        client.set_read_timeout(10s);
        std::string wire;
        const std::string req_body =
            R"({"model":"test-model","stream":true,"max_tokens":1,"messages":[{"role":"user","content":"0123456789abcdefghijklmnopqrstuvwxyz"}]})";
        auto http_res = client.Post("/v1/chat/completions", httplib::Headers{}, req_body, "application/json",
            [&](const char * data, size_t len) {
                wire.append(data, len);
                return true;
            });
        require(http_res && http_res->status == 200, "real loop_diag test: HTTP request 2 failed");
        require(wire.find(":\n\n") != std::string::npos && wire.find("[DONE]") != std::string::npos,
                "real loop_diag test: HTTP request 2 did not emit SSE ping and complete");
        require(wait_idle(), "real loop_diag test: loop did not return to idle after request 2");

        const auto snap2 = context.get_loop_diag_snapshot();
        std::lock_guard<std::mutex> lock(probe.mu);
        require(probe.stalled_once, "real loop_diag test: did not stall inside multi-batch prompt prefill");
        require(snap2.decode_calls == probe.eval_decodes && snap2.decode_calls > 3,
                "real loop_diag test: decode_calls diverged from actual llama_decode count on request 2");
        int prefill_batches = 0;
        for (const auto & s : probe.snaps) {
            require(s.phase == 2, "real loop_diag test: phase was not decode during request 2");
            // SLOT_STATE_PROCESSING_PROMPT == 3
            if (s.active_slot_state == 3) {
                ++prefill_batches;
                require(s.n_decoded == 0,
                        "real loop_diag test: reused slot leaked previous request n_decoded during prefill");
            }
        }
        require(prefill_batches >= 2, "real loop_diag test: expected multi-batch prefill on reused slot");
    }

    common_log_flush(common_log_main());
    std::ifstream in(log_path);
    bool saw_prefill_stall = false;
    for (std::string line; std::getline(in, line);) {
        if (line.find("[srv_stream_stall]") != std::string::npos &&
            line.find("loop_phase=decode ") != std::string::npos &&
            line.find("slot_state=3 ") != std::string::npos &&
            line.find("n_decoded=0 ") != std::string::npos) {
            saw_prefill_stall = true;
            break;
        }
    }
    require(saw_prefill_stall,
            "real loop_diag test: [srv_stream_stall] did not report live decode phase with n_decoded=0 during prefill");
}

// Whether prompt progress can be reported right after this node: the CPU backend checks the abort callback
// after each node it computes. Views compute nothing, and BLAS (Accelerate on macOS) takes matrix products
// without checking it, so delays after a run of those would add up to one gap with no progress.
static bool reports_progress(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_MUL_MAT:
        case GGML_OP_OUT_PROD:
            return false;
        default:
            return true;
    }
}

// Intra-batch prompt progress: a long single-batch llama_decode() with return_progress=true must
// emit throttled, strictly monotonic prompt_progress events (0 < processed < total) before the
// batch finishes, refreshing the stream so healthy long prefills do not trigger [srv_stream_stall]
// or client stream_idle_timeout. Covers both multi-ubatch (real fractional ubatch progress) and
// single-ubatch prefill. A gap lasts at most the 500ms interval plus one delay, so the delays stay well
// under the other 500ms of the 1s stall limit: a sleep can take 100ms longer on a hosted macOS runner.
static void test_intra_batch_prefill_progress(const fs::path & model) {
    auto run_case = [&](int32_t n_ubatch, bool multi_ubatch_sleep) {
        const auto log_path = fs::temp_directory_path() / ("inferssd-prefill-progress-" +
            std::to_string(n_ubatch) + "-" + std::to_string(std::random_device{}()) + ".log");
        struct restore_log {
            fs::path path;
            ~restore_log() {
                common_log_set_file(common_log_main(), nullptr);
                std::error_code ec;
                fs::remove(path, ec);
            }
        } log_guard{log_path};
        common_log_set_file(common_log_main(), log_path.string().c_str());

        struct eval_delay {
            bool multi_ubatch = false;
            int  sleeps       = 0;
        } delay{multi_ubatch_sleep, 0};

        common_params params;
        params.model.path = model.string();
        params.devices = { nullptr };
        params.n_gpu_layers = 0;
        params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
        params.n_ctx = 128;
        params.n_batch = 64;
        params.n_ubatch = n_ubatch;
        params.n_parallel = 1;
        params.fit_params = params.warmup = false;
        params.hostname = "127.0.0.1";
        params.port = 0;
        params.sse_ping_interval = 1; // intra-batch progress interval = 500ms
        params.cb_eval = [](ggml_tensor * t, bool ask, void * user_data) -> bool {
            if (!t || !user_data) {
                return true;
            }
            auto * d = static_cast<eval_delay *>(user_data);
            if (d->multi_ubatch) {
                const bool hit = std::strcmp(t->name, "attn_norm-0") == 0;
                if (ask) {
                    return hit;
                }
                if (hit && d->sleeps < 8) {
                    ++d->sleeps;
                    std::this_thread::sleep_for(200ms);
                }
                return true;
            }
            const bool delayed = d->sleeps < 10 && reports_progress(t);
            if (ask) {
                return delayed;
            }
            if (delayed) {
                ++d->sleeps;
                std::this_thread::sleep_for(150ms);
            }
            return true;
        };
        params.cb_eval_user_data = &delay;

        server_context context;
        require(context.load_model(params), "prefill progress test: could not load fixture model");
        delay.sleeps = 0;

        server_routes routes(params, context);
        routes.init_routes();
        routes.update_meta(context);
        server_http_context http;
        require(http.init(params), "prefill progress test: could not init HTTP server");
        http.post("/v1/chat/completions", routes.post_chat_completions);
        http.is_ready.store(true);
        require(http.start(), "prefill progress test: could not start HTTP server");

        std::thread worker([&] { context.start_loop(); });
        {
            struct cleanup {
                server_context & context;
                server_http_context & http;
                std::thread & worker;
                ~cleanup() {
                    http.stop();
                    http.thread.join();
                    context.terminate();
                    worker.join();
                }
            } stop{context, http, worker};

            httplib::Client client("127.0.0.1", http.port);
            client.set_read_timeout(15s);
            std::string wire;
            const std::string req_body =
                R"({"model":"test-model","stream":true,"return_progress":true,"max_tokens":1,"messages":[{"role":"user","content":"0123456789abcdefghijklmnopqrstuvwxyz"}]})";
            auto http_res = client.Post("/v1/chat/completions", httplib::Headers{}, req_body, "application/json",
                [&](const char * data, size_t len) {
                    wire.append(data, len);
                    return true;
                });
            require(http_res && http_res->status == 200, "prefill progress test: HTTP request failed");
            require(wire.find("[DONE]") != std::string::npos, "prefill progress test: stream did not finish");

            std::vector<int32_t> processed;
            int32_t expected_total = -1;
            int32_t expected_cache = -1;
            size_t pos = 0;
            while (pos < wire.size()) {
                size_t nl = wire.find('\n', pos);
                if (nl == std::string::npos) {
                    nl = wire.size();
                }
                std::string line = wire.substr(pos, nl - pos);
                pos = nl + 1;
                if (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                if (line.rfind("data: ", 0) != 0) {
                    continue;
                }
                const std::string payload = line.substr(6);
                if (payload == "[DONE]") {
                    continue;
                }
                const json obj = json::parse(payload);
                if (!obj.contains("prompt_progress")) {
                    continue;
                }
                const auto & pp = obj.at("prompt_progress");
                const int32_t tot  = pp.at("total").get<int32_t>();
                const int32_t cach = pp.at("cache").get<int32_t>();
                const int32_t proc = pp.at("processed").get<int32_t>();
                if (expected_total < 0) {
                    expected_total = tot;
                    expected_cache = cach;
                } else {
                    require(tot == expected_total && cach == expected_cache,
                            "prefill progress test: total/cache changed mid-stream");
                }
                processed.push_back(proc);
            }

            require(expected_total > 8, "prefill progress test: prompt too short for single-batch check");
            const std::string min_events_msg =
                "prefill progress test (ubatch=" + std::to_string(n_ubatch) +
                "): expected >= 3 prompt_progress events (start + intra-batch + end), got " +
                std::to_string(processed.size());
            require(processed.size() >= 3, min_events_msg.c_str());
            require(processed.front() == expected_cache,
                    "prefill progress test: first progress did not match cache count");
            require(processed.back() == expected_total,
                    "prefill progress test: final progress did not reach total");

            bool saw_interior = false;
            for (size_t k = 1; k < processed.size(); ++k) {
                require(processed[k] > processed[k - 1],
                        "prefill progress test: processed was not strictly increasing");
                if (processed[k] > expected_cache && processed[k] < expected_total) {
                    saw_interior = true;
                }
            }
            require(saw_interior,
                    "prefill progress test: did not observe interior intra-batch progress (0 < processed < total)");
            if (multi_ubatch_sleep) {
                // Multi-ubatch fractional progress should jump beyond +1 (at least one ubatch).
                bool saw_fractional_jump = false;
                for (size_t k = 1; k + 1 < processed.size(); ++k) {
                    if (processed[k] - expected_cache >= n_ubatch) {
                        saw_fractional_jump = true;
                        break;
                    }
                }
                require(saw_fractional_jump,
                        "prefill progress test: multi-ubatch interior progress did not reflect ubatch fraction");
            }
        }

        common_log_flush(common_log_main());
        std::ifstream in(log_path);
        for (std::string line; std::getline(in, line);) {
            require(line.find("[srv_stream_stall]") == std::string::npos,
                    "prefill progress test: actively progressing prefill triggered false [srv_stream_stall]");
        }
    };

    run_case(/*n_ubatch=*/8,  /*multi_ubatch_sleep=*/true);
    run_case(/*n_ubatch=*/64, /*multi_ubatch_sleep=*/false);

    // Case 3 (F1): Refit splits a staged 64-token prompt into two 32-token views. View 1 must
    // report only its completed prefix (32, not 64), and a slow View 2 must still emit interior
    // progress strictly between 32 and 64 before emitting the single final total 64.
    {
        const auto log_path = fs::temp_directory_path() / ("inferssd-prefill-refit-" +
            std::to_string(std::random_device{}()) + ".log");
        struct restore_log {
            fs::path path;
            ~restore_log() {
                common_log_set_file(common_log_main(), nullptr);
                std::error_code ec;
                fs::remove(path, ec);
            }
        } log_guard{log_path};
        common_log_set_file(common_log_main(), log_path.string().c_str());

        struct refit_delay {
            int calls = 0;
        } delay;

        common_params params;
        params.model.path = model.string();
        params.devices = { nullptr };
        params.n_gpu_layers = 0;
        params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
        params.n_ctx = 128;
        params.n_batch = 64;
        params.n_ubatch = 16;
        params.n_parallel = 1;
        params.fit_params = params.warmup = false;
        params.sse_ping_interval = 1; // 500ms progress interval
        params.cb_eval = [](ggml_tensor * t, bool ask, void * user_data) -> bool {
            if (!t || !user_data) {
                return true;
            }
            const bool hit = std::strcmp(t->name, "attn_norm-0") == 0;
            if (ask) {
                return hit;
            }
            if (hit) {
                auto * d = static_cast<refit_delay *>(user_data);
                // 4 ubatches total across 2 views (16+16, then 16+16): sleep past 500ms in BOTH views.
                if (d->calls < 4) {
                    ++d->calls;
                    std::this_thread::sleep_for(600ms);
                }
            }
            return true;
        };
        params.cb_eval_user_data = &delay;

        server_context context;
        require(context.load_model(params), "prefill refit test: could not load fixture model");
        delay.calls = 0;
        context.set_refit_once_for_test(32);

        auto reader = context.get_response_reader();
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = reader.get_new_id();
        task.tokens = server_tokens(llama_tokens(64, 42), false);
        task.params.stream = true;
        task.params.return_progress = true;
        task.params.n_predict = 1;
        task.params.sampling.temp = 0;
        task.params.sampling.ignore_eos = true;
        reader.post_task(std::move(task));

        std::thread worker([&] { context.start_loop(); });
        struct stop_worker {
            server_context & ctx;
            std::thread & th;
            ~stop_worker() { ctx.terminate(); th.join(); }
        } stop{context, worker};

        std::vector<int32_t> processed;
        while (auto res = reader.next([] { return false; })) {
            if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(res.get())) {
                if (part->is_progress) {
                    require(part->progress.total == 64 && part->progress.cache == 0,
                            "prefill refit test: unexpected total/cache");
                    processed.push_back(int32_t(part->progress.processed));
                }
            }
            if (res->is_stop()) {
                break;
            }
        }

        require(processed.size() >= 4,
                "prefill refit test: expected start + view1 + view2 interior + single final total");
        require(processed.front() == 0 && processed.back() == 64,
                "prefill refit test: progress endpoints must be 0 and 64");
        int total_count = 0;
        bool saw_view1_boundary = false;
        bool saw_view2_interior = false;
        for (size_t k = 0; k < processed.size(); ++k) {
            if (k > 0) {
                require(processed[k] > processed[k - 1],
                        "prefill refit test: processed must be strictly increasing");
            }
            if (processed[k] == 32) {
                saw_view1_boundary = true;
            }
            if (processed[k] > 32 && processed[k] < 64) {
                saw_view2_interior = true;
            }
            if (processed[k] == 64) {
                ++total_count;
            }
        }
        require(total_count == 1, "prefill refit test: final total 64 must appear exactly once");
        require(saw_view1_boundary, "prefill refit test: view 1 boundary did not report 32");
        require(saw_view2_interior, "prefill refit test: slow second view after refit emitted no interior progress");
    }

    // Case 4 (F2): Two uncached prompts A and B batched together on unified KV (n_ubatch=16).
    // While only A's ubatches are running, A emits interior progress while B must stay at cache (0)
    // until B's own rows begin executing.
    {
        struct two_slot_probe {
            llama_context *       lctx = nullptr;
            std::atomic<int64_t>  t_b_active_ms { 0 };
            std::atomic<int>      a_sleeps      { 0 };
        } probe;

        common_params params;
        params.model.path = model.string();
        params.devices = { nullptr };
        params.n_gpu_layers = 0;
        params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
        params.n_ctx = 256;
        params.n_batch = 128;
        params.n_ubatch = 16;
        params.n_parallel = 2;
        params.kv_unified = true;
        params.fit_params = params.warmup = false;
        params.sse_ping_interval = 1; // 500ms progress interval
        params.cb_eval = [](ggml_tensor * t, bool ask, void * user_data) -> bool {
            if (!t || !user_data) {
                return true;
            }
            const bool hit = std::strcmp(t->name, "attn_norm-0") == 0;
            if (ask) {
                return hit;
            }
            if (hit) {
                auto * p = static_cast<two_slot_probe *>(user_data);
                const auto dp_b = llama_ssd_decode_progress_get_seq(p->lctx, 1);
                if (dp_b.ubatch_tokens > 0 || dp_b.tokens_done > 0) {
                    int64_t zero = 0;
                    p->t_b_active_ms.compare_exchange_strong(zero, ggml_time_ms(), std::memory_order_release);
                } else if (p->a_sleeps.fetch_add(1, std::memory_order_relaxed) < 2) {
                    // Sleep while ONLY slot 0 (A) is running and slot 1 (B) has 0 active/completed tokens.
                    std::this_thread::sleep_for(600ms);
                }
            }
            return true;
        };
        params.cb_eval_user_data = &probe;

        server_context context;
        require(context.load_model(params), "two-slot prefill test: could not load fixture model");
        probe.lctx = context.get_llama_context();
        probe.t_b_active_ms.store(0, std::memory_order_relaxed);
        probe.a_sleeps.store(0, std::memory_order_relaxed);

        auto make_prompt_task = [](int id, int id_slot, llama_token tok) {
            server_task t(SERVER_TASK_TYPE_COMPLETION);
            t.id = id;
            t.id_slot = id_slot;
            t.tokens = server_tokens(llama_tokens(32, tok), false);
            t.params.stream = true;
            t.params.return_progress = true;
            t.params.n_predict = 1;
            t.params.sampling.temp = 0;
            t.params.sampling.ignore_eos = true;
            return t;
        };

        auto reader_a = context.get_response_reader();
        auto reader_b = context.get_response_reader();
        // Queue both tasks pinned to slots 0 (A) and 1 (B) before starting the loop so update_slots()
        // batches A's rows [0..31] ahead of B's rows [32..63] in a single unified-KV decode.
        reader_a.post_task(make_prompt_task(reader_a.get_new_id(), 0, 42));
        reader_b.post_task(make_prompt_task(reader_b.get_new_id(), 1, 43));

        std::vector<std::pair<int64_t, int32_t>> events_a;
        std::vector<std::pair<int64_t, int32_t>> events_b;
        auto drain = [](server_response_reader & rd, std::vector<std::pair<int64_t, int32_t>> & out) {
            while (auto res = rd.next([] { return false; })) {
                if (auto * part = dynamic_cast<server_task_result_cmpl_partial *>(res.get())) {
                    if (part->is_progress) {
                        out.emplace_back(ggml_time_ms(), int32_t(part->progress.processed));
                    }
                }
                if (res->is_stop()) {
                    break;
                }
            }
        };

        std::thread ta([&] { drain(reader_a, events_a); });
        std::thread tb([&] { drain(reader_b, events_b); });
        std::thread worker([&] { context.start_loop(); });
        ta.join();
        tb.join();
        context.terminate();
        worker.join();

        const int64_t t_b_active = probe.t_b_active_ms.load(std::memory_order_acquire);
        require(t_b_active > 0, "two-slot prefill test: slot B never became active");
        require(!events_a.empty() && events_a.front().second == 0 && events_a.back().second == 32,
                "two-slot prefill test: slot A progress endpoints mismatch");
        require(!events_b.empty() && events_b.front().second == 0 && events_b.back().second == 32,
                "two-slot prefill test: slot B progress endpoints mismatch");

        bool a_advanced_before_b = false;
        for (const auto & [ts, proc] : events_a) {
            if (proc > 0 && proc < 32 && ts <= t_b_active) {
                a_advanced_before_b = true;
            }
        }
        require(a_advanced_before_b,
                "two-slot prefill test: slot A did not emit interior progress while running before slot B");

        for (const auto & [ts, proc] : events_b) {
            require(proc == 0 || ts >= t_b_active,
                    "two-slot prefill test: slot B reported progress before its own rows started running");
        }

        // With the server loop stopped, exercise the same unified context with a sparse sequence ID.
        // The second ubatch must see the first 16 rows complete and the last row active.
        struct sparse_probe {
            llama_context * ctx;
            llama_seq_id id;
            bool seen = false;
        } sparse{probe.lctx, llama_seq_id(llama_n_seq_max(probe.lctx))};
        llama_set_abort_callback(sparse.ctx, [](void * data) {
            auto & p = *static_cast<sparse_probe *>(data);
            const auto dp = llama_ssd_decode_progress_get_seq(p.ctx, p.id);
            if (dp.tokens_total == 17 && dp.tokens_done == 16 && dp.ubatch_tokens == 1) {
                p.seen = true;
            }
            return false;
        }, &sparse);
        llama_batch batch = llama_batch_init(17, 0, 1);
        for (int i = 0; i < 17; ++i) {
            common_batch_add(batch, 42, i, {sparse.id}, i == 16);
        }
        const int rc = llama_decode(sparse.ctx, batch);
        llama_batch_free(batch);
        llama_set_abort_callback(sparse.ctx, nullptr, nullptr);
        require(rc == 0 && sparse.seen, "unified KV progress missed a sparse sequence ID");
        const auto idle = llama_ssd_decode_progress_get_seq(sparse.ctx, sparse.id);
        require(!idle.tokens_total && !idle.tokens_done && !idle.ubatch_tokens,
                "sparse sequence progress survived decode");
    }
}

int main() {
    const auto model = fs::temp_directory_path() / ("inferssd-anthropic-stream-" +
        std::to_string(std::random_device{}()) + ".gguf");
    struct cleanup {
        const fs::path & path;
        ~cleanup() { std::error_code ec; fs::remove(path, ec); }
    } remove_model{model};
    try {
        ggml_backend_load_all();
        llama_backend_init();
        check_slot_start_preserves_first_delta();
        write_model(model);
        test_wire(model);
        test_empty_chunk_ping_and_stall_logging(model);
        test_loop_diag_real_update_slots(model);
        test_intra_batch_prefill_progress(model);
        test_stream_abort_logging();
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
