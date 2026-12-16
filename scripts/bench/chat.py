#!/usr/bin/env python3
"""The benchmark's request: one greedy completion of a fixed one-message chat on a running native server.

Standard library only: it runs inside the launcher's process, with whatever Python the framework uses.
"""
import hashlib
import http.client
import json
import math
import socket
import time
import urllib.parse
import urllib.request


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


def request(url, body):
    return urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})


def post(base, endpoint, body, timeout):
    with urllib.request.urlopen(request(base + endpoint, body), timeout=timeout) as response:
        return decode_json(response.read())


def get(base, endpoint, timeout):
    with urllib.request.urlopen(base + endpoint, timeout=timeout) as response:
        return decode_json(response.read())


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


class Deadline:
    """A stream's lines, each read given only what is left of one deadline for the whole stream, so that
    heartbeats and a late end of the stream count against it too."""

    def __init__(self, response, sock, deadline, timeout):
        self.response, self.sock, self.deadline, self.timeout = response, sock, deadline, timeout

    def __iter__(self):
        while True:
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"request exceeded its {self.timeout}s deadline")
            self.sock.settimeout(left)
            try:
                line = self.response.readline(1024 * 1024 + 1)
            except socket.timeout as error:
                raise TimeoutError(f"request exceeded its {self.timeout}s deadline") from error
            if not line:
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


def complete(base_url, prompt_text, output_tokens, fields=None, timeout=600,
             *, min_input_tokens=None, context_flag_hint="--context"):
    """One greedy completion of PROMPT_TEXT as a one-message chat: the server renders the chat and returns its
    authoritative token IDs, which are sent unchanged to /completion with EOS ignored and no prompt cache.
    FIELDS are added to the completion request. Every token's arrival is timed from the request's start, and
    TIMEOUT bounds the whole request, through the end of the stream."""
    deadline = time.monotonic() + timeout

    def remaining():
        return max(1.0, deadline - time.monotonic())

    props = get(base_url, "/props", remaining())
    templated = post(base_url, "/apply-template", chat_request(prompt_text, props), remaining())
    ids = templated.get("tokens")
    n_ctx = validate_context(ids, props, output_tokens, flag_hint=context_flag_hint)
    if min_input_tokens is not None and len(ids) < min_input_tokens:
        raise ValueError(f"rendered prompt has only {len(ids)} tokens, below required floor {min_input_tokens}")
    body = {
        "prompt": ids, "n_predict": output_tokens, "stream": True,
        "temperature": 0, "top_k": 1, "samplers": ["top_k"], "seed": 0,
        "n_probs": 5, "post_sampling_probs": False,
        "ignore_eos": True, "cache_prompt": False, "return_tokens": True, "timings_per_token": True,
    }
    body.update(fields or {})
    records = []
    url = urllib.parse.urlsplit(base_url)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=remaining())
    # perf_counter_ns: on Windows time.monotonic_ns advances in 15.6 ms ticks, too coarse for token times
    start_ns = time.perf_counter_ns()
    try:
        connection.connect()
        sock = connection.sock
        connection.request("POST", "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        sock.settimeout(remaining())
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"/completion returned HTTP {response.status}: {response.read(500)!r}")
        for event in events(Deadline(response, sock, deadline, timeout)):
            records.append({"event": event, "monotonic_ns": time.perf_counter_ns()})
    finally:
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
