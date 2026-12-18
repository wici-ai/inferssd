#!/usr/bin/env python3
"""The benchmark's request: one greedy completion of a fixed one-message chat on a running native server.

Standard library only: it runs inside the launcher's process, with whatever Python the framework uses.
"""
import hashlib
import http.client
import io
import json
import math
import socket
import time
import urllib.parse


def decode_json(data):
    """Strict JSON: no NaN or infinities, no duplicate fields."""
    def invalid(value):
        raise ValueError(f"non-finite JSON value: {value}")

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            invalid(value)
        return number

    def unique_members(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    return json.loads(data, parse_constant=invalid, parse_float=finite, object_pairs_hook=unique_members)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Budget:
    """One deadline for a whole request: each connect, send and socket read is given only what is left of it,
    so neither slow setup calls, nor a reply that arrives a byte at a time, nor heartbeats can stretch it."""

    def __init__(self, timeout):
        self.timeout = timeout
        self.end = time.monotonic() + timeout

    def expired(self):
        return TimeoutError(f"request exceeded its {self.timeout}s deadline")

    def left(self):
        left = self.end - time.monotonic()
        if left <= 0:
            raise self.expired()
        return left


class _BoundedReader(io.RawIOBase):
    """A socket's reads, each one bounded by what is left of the budget: an HTTP response reads its status
    line, headers, chunk framing and body through this."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def readable(self):
        return True

    def readinto(self, buffer):
        sock, budget = self.owner.sock, self.owner.budget
        sock.settimeout(budget.left())
        try:
            return sock.recv_into(buffer)
        except socket.timeout as error:
            raise budget.expired() from error

    def close(self):
        if not self.closed:
            self.owner.release()
        super().close()


class _BoundedSocket:
    """The socket http.client sees: sends and the reads of its responses stay within the budget. As with
    socket.makefile, a response still reading keeps the socket open after the connection lets it go."""

    def __init__(self, sock, budget):
        self.sock, self.budget = sock, budget
        self.readers, self.closed = 0, False

    def sendall(self, data):
        self.sock.settimeout(self.budget.left())
        try:
            self.sock.sendall(data)
        except socket.timeout as error:
            raise self.budget.expired() from error

    def makefile(self, mode="rb", *_args, **_kwargs):
        if mode != "rb":
            raise ValueError("only binary reads are bounded")
        self.readers += 1
        return io.BufferedReader(_BoundedReader(self))

    def release(self):
        self.readers -= 1
        if self.closed and not self.readers:
            self.sock.close()

    def close(self):
        self.closed = True
        if not self.readers:
            self.sock.close()


class _Connection(http.client.HTTPConnection):
    def __init__(self, base_url, budget):
        url = urllib.parse.urlsplit(base_url)
        super().__init__(url.hostname, url.port)
        self.budget = budget

    def connect(self):
        try:
            sock = socket.create_connection((self.host, self.port), self.budget.left())
        except socket.timeout as error:
            raise self.budget.expired() from error
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = _BoundedSocket(sock, self.budget)


def _send(connection, method, endpoint, body, expected=200):
    if body is None:
        connection.request(method, endpoint)
    else:
        connection.request(method, endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != expected:
        detail = response.read(500)
        response.close()
        raise ValueError(f"{endpoint} returned HTTP {response.status}: {detail!r}")
    return response


def fetch(base_url, method, endpoint, body, budget, *, expected=200):
    """One JSON call, connect to the last byte of the reply, within BUDGET."""
    connection = _Connection(base_url, budget)
    try:
        response = _send(connection, method, endpoint, body, expected)
        try:
            return decode_json(response.read())
        finally:
            response.close()
    finally:
        connection.close()


def chat_request(content, props):
    """The benchmark's chat request. Thinking is off where the chat template can turn it off; a template that
    always thinks, as Muse's does, takes its first reasoning_effort, its least. /props reports both."""
    chat = {"messages": [{"role": "user", "content": content}]}
    reasoning = props.get("reasoning") if isinstance(props, dict) else None
    if isinstance(reasoning, dict) and reasoning.get("can_turn_off") is False:
        if reasoning.get("efforts"):
            chat["reasoning_effort"] = reasoning["efforts"][0]
        return chat
    chat.update({"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"})
    return chat


def lines(response, budget):
    """A streamed response's lines. Its reads are bounded already; the end of the stream counts only if it came
    within the budget."""
    while True:
        line = response.readline(1024 * 1024 + 1)
        if not line:
            budget.left()
            return
        yield line


def events(response):
    """Read SSE data records, including multiline data and comment heartbeats."""
    data = []
    size = 0
    done = False
    for line in response:
        if len(line) > 1024 * 1024:
            raise ValueError("SSE line exceeds 1 MiB")
        line = line.rstrip(b"\r\n")
        if not line:
            if data:
                payload = b"\n".join(data)
                data = []
                size = 0
                if done:
                    raise ValueError("data follows SSE DONE marker")
                if payload == b"[DONE]":
                    done = True
                    continue
                yield decode_json(payload)
        elif line.startswith(b"data:"):
            value = line[5:]
            value = value[1:] if value.startswith(b" ") else value
            size += len(value)
            if size > 1024 * 1024:
                raise ValueError("SSE event exceeds 1 MiB")
            data.append(value)
    if data:
        raise ValueError("unterminated SSE record")


def token_list(value):
    return isinstance(value, list) and all(type(v) is int and v >= 0 for v in value)


def validate_probability(value, token):
    """Validate the exact pre-sampling top-five record, without rounding it."""
    def entry(item):
        return (isinstance(item, dict) and type(item.get("id")) is int and item["id"] >= 0
                and type(item.get("logprob")) in (int, float)
                and math.isfinite(item["logprob"]) and item["logprob"] <= 0)

    if not entry(value) or value["id"] != token:
        raise ValueError("missing or mismatched token probabilities")
    top = value.get("top_logprobs")
    if not isinstance(top, list) or len(top) != 5 or not all(entry(item) for item in top):
        raise ValueError("expected five valid pre-sampling top probabilities")
    if len({item["id"] for item in top}) != 5:
        raise ValueError("duplicate top probability token IDs")
    if any(a["logprob"] < b["logprob"] for a, b in zip(top, top[1:])):
        raise ValueError("top probabilities are not sorted")
    for item in top:
        if item["id"] == token and item["logprob"] != value["logprob"]:
            raise ValueError("sampled token probability differs from its top entry")


def summarize(records, start_ns, end_ns, prompt_ids, output_tokens):
    """Check a completed stream against the protocol and return its tokens, probabilities and clocks."""
    tokens, probabilities, milestones = [], [], {}
    final = None
    for row in records:
        event, timestamp = row["event"], row["monotonic_ns"]
        if not isinstance(event, dict) or "error" in event:
            raise ValueError("server returned an invalid event or error")
        if final is not None:
            raise ValueError("data follows the final response")
        if event.get("stop") is True:
            final = event
            continue
        if event.get("prompt_progress"):
            continue
        values = event.get("tokens")
        # The server sends one native partial per sampled token, even when its text is empty.
        # Do not count text chunks or guess missing milestones.
        if not token_list(values) or len(values) != 1:
            raise ValueError("expected one token ID per native partial")
        count = len(tokens) + 1
        if (count > output_tokens or type(event.get("tokens_predicted")) is not int
                or event["tokens_predicted"] != count):
            raise ValueError("token indices are missing, repeated or out of order")
        if timestamp <= (milestones[count - 1] if count > 1 else start_ns):
            raise ValueError("token timestamps are not strictly increasing")
        probs = event.get("completion_probabilities")
        if not isinstance(probs, list) or len(probs) != 1:
            raise ValueError("missing or mismatched token probabilities")
        validate_probability(probs[0], values[0])
        tokens.extend(values)
        probabilities.extend(probs)
        milestones[count] = timestamp
    if not final or len(tokens) != output_tokens:
        raise ValueError("stream ended before the requested completion")
    timings = final.get("timings", {})
    if not isinstance(timings, dict):
        raise ValueError("final timings must be an object")
    if (final.get("stop_type") != "limit" or final.get("truncated") is not False
            or final.get("tokens_predicted") != output_tokens
            or final.get("tokens_evaluated") != len(prompt_ids)
            or timings.get("prompt_n") != len(prompt_ids)
            or timings.get("predicted_n") != output_tokens):
        raise ValueError("final counts, stop reason or context differ from the protocol")
    if end_ns < milestones[output_tokens]:
        raise ValueError("invalid stream end time")
    prompt_ms = timings.get("prompt_ms")
    if type(prompt_ms) not in (int, float) or not math.isfinite(prompt_ms) or prompt_ms <= 0:
        raise ValueError("invalid prompt timing")
    return {"tokens": tokens, "probabilities": probabilities, "timings": timings,
            "milestones_ns": milestones, "start_ns": start_ns, "end_ns": end_ns}


def validate_context(prompt_ids, props, output_tokens, *, flag_hint="--context"):
    """The authoritative prompt token IDs, and a server context that holds them and the output."""
    if not token_list(prompt_ids) or not prompt_ids:
        raise ValueError("template must return nonempty authoritative token IDs")
    if not isinstance(props, dict) or not isinstance(props.get("default_generation_settings"), dict):
        raise ValueError("server /props must return default_generation_settings object")
    context = props["default_generation_settings"].get("n_ctx")
    if type(context) is not int or context < len(prompt_ids) + output_tokens:
        raise ValueError(
            f"server context ({context}) cannot hold {len(prompt_ids)} prompt + {output_tokens} output tokens; "
            f"increase {flag_hint} or test with a model whose trained context fits this prompt"
        )
    return context


def check_overflow(base_url, ids, n_ctx, budget):
    """Probe the already bounded numeric slot. Only the subsequent measured request should prefill."""
    if not 0 < n_ctx <= 4096:
        raise ValueError(f"overflow probe requires a small numeric context, got {n_ctx}")
    count = n_ctx + 1
    body = {"prompt": (ids * (count // len(ids) + 1))[:count], "n_predict": 1, "cache_prompt": False}
    error = fetch(base_url, "POST", "/completion", body, budget, expected=400).get("error", {})
    if (error.get("type"), error.get("n_ctx"), error.get("n_prompt_tokens")) != (
            "exceed_context_size_error", n_ctx, count):
        raise ValueError(f"unexpected overflow response: {error}")
    return count


def complete(base_url, prompt_text, output_tokens, fields=None, timeout=600,
             *, min_input_tokens=None, context_flag_hint="--context", probe_overflow=False):
    """One greedy completion of PROMPT_TEXT as a one-message chat: the server renders the chat and returns its
    authoritative token IDs, which are sent unchanged to /completion with EOS ignored and no prompt cache.
    FIELDS are added to the completion request. Every token's arrival is timed from the request's start, and
    TIMEOUT bounds the whole request, through the end of the stream."""
    budget = Budget(timeout)
    props = fetch(base_url, "GET", "/props", None, budget)
    templated = fetch(base_url, "POST", "/apply-template", chat_request(prompt_text, props), budget)
    ids = templated.get("tokens")
    n_ctx = validate_context(ids, props, output_tokens, flag_hint=context_flag_hint)
    if min_input_tokens is not None and len(ids) < min_input_tokens:
        raise ValueError(f"rendered prompt has only {len(ids)} tokens, below required floor {min_input_tokens}")
    rejected = check_overflow(base_url, ids, n_ctx, budget) if probe_overflow else None
    body = {
        "prompt": ids, "n_predict": output_tokens, "stream": True,
        "temperature": 0, "top_k": 1, "samplers": ["top_k"], "seed": 0,
        "n_probs": 5, "post_sampling_probs": False,
        "ignore_eos": True, "cache_prompt": False, "return_tokens": True, "timings_per_token": True,
    }
    body.update(fields or {})
    records = []
    connection = _Connection(base_url, budget)
    # perf_counter_ns: on Windows time.monotonic_ns advances in 15.6 ms ticks, too coarse for token times
    start_ns = time.perf_counter_ns()
    response = None
    try:
        response = _send(connection, "POST", "/completion", body)
        for event in events(lines(response, budget)):
            records.append({"event": event, "monotonic_ns": time.perf_counter_ns()})
    finally:
        if response is not None:
            response.close()
        connection.close()
    end_ns = time.perf_counter_ns()
    summary = summarize(records, start_ns, end_ns, ids, output_tokens)
    probs = [
        [[c["id"], c["logprob"]] for c in p["top_logprobs"]] + [[p["id"], p["logprob"]]]
        for p in summary["probabilities"]
    ]
    tokens = summary["tokens"]
    milestones = summary["milestones_ns"]
    timings = summary["timings"]
    return {
        "input_tokens": len(ids),
        **({"rejected_prompt_tokens": rejected} if rejected is not None else {}),
        "n_ctx": n_ctx,
        "prompt_ids": ids,
        "prompt_ids_sha256": digest(json.dumps(ids).encode()),
        "tokens": tokens,
        "probs": probs,
        "output_sha256": digest(json.dumps([tokens, probs]).encode()),
        "token_s": [round((milestones[i] - start_ns) / 1e9, 6) for i in range(1, output_tokens + 1)],
        "ttft_s": round((milestones[1] - start_ns) / 1e9, 3),
        "total_s": round((end_ns - start_ns) / 1e9, 3),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
    }
