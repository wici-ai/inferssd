#!/usr/bin/env python3
"""Unit tests for scripts/bench/run.py and scripts/bench/chat.py."""

import contextlib
import copy
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

spec = importlib.util.spec_from_file_location("bench_run", Path(__file__).resolve().parents[1] / "bench" / "run.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
chat = bench.chat


def _probs(token):
    return {"id": token, "logprob": -0.25,
            "top_logprobs": [{"id": token + j, "logprob": -0.25 - j} for j in range(5)]}


def _records(count=256):
    """A valid stream of COUNT tokens, one a second, for a three-token prompt."""
    records = []
    for index in range(1, count + 1):
        records.append({"monotonic_ns": index * 1_000_000_000,
                        "event": {"stop": False, "content": "" if index == 1 else "x", "tokens": [index],
                                  "tokens_predicted": index, "completion_probabilities": [_probs(index)]}})
    records.append({"monotonic_ns": (count + 1) * 1_000_000_000,
                    "event": {"stop": True, "tokens": [], "tokens_predicted": count, "tokens_evaluated": 3,
                              "truncated": False, "stop_type": "limit",
                              "timings": {"prompt_n": 3, "predicted_n": count, "prompt_ms": 500}}})
    return records


def _summarize(records, count=256):
    return chat.summarize(records, 0, (count + 1) * 1_000_000_000, [7, 8, 9], count)


def _make_fake_repo(root: Path, revision_marker: str, template_text: str):
    """A minimal git repo + fake build dir accepted by scripts/dev/engine-resources.py."""
    engine = root / "engine"
    tpl_dir = engine / "models" / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    (tpl_dir / "unsloth-DeepSeek-V4.1-Flash-1017.jinja").write_text(template_text + "\n", encoding="utf-8")
    (tpl_dir / "muse-spark.jinja").write_text(template_text + " muse\n", encoding="utf-8")
    (root / "framework" / "src").mkdir(parents=True, exist_ok=True)
    env = {"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "test",
           "GIT_COMMITTER_EMAIL": "t@example.com", "PATH": "/usr/bin:/bin:/opt/homebrew/bin"}
    subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True, env=env)
    subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", revision_marker], check=True, env=env)
    build = root / "build"
    bin_dir = build / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\nGGML_CUDA:BOOL=OFF\n", encoding="utf-8")
    exe = ".exe" if sys.platform == "win32" else ""
    srv = bin_dir / ("inferssd-server" + exe)
    if sys.platform == "win32":
        srv.write_bytes(b"")
    else:
        srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        srv.chmod(srv.stat().st_mode | stat.S_IEXEC)
    return build, root / "framework" / "src"


def _fake_engine(root: Path):
    """A descriptor the framework accepts, whose engine never starts (a model the loader refuses), a model file
    and the frozen machine profile of this OS."""
    plat = "darwin" if sys.platform == "darwin" else ("windows" if sys.platform == "win32" else "linux")
    fixture_name = {"darwin": "macos-m5.json", "windows": "windows-x64-igpu.json",
                    "linux": "linux-x86-rtx5090.json"}[plat]
    resources = root / "engine-resources.json"
    resources.write_text(json.dumps({
        "schema": "inferssd-engine 1", "binary": sys.executable, "revision": "deadbeef",
        "capabilities": {"settings": "inferssd-settings 1", "telemetry": 1, "platform": plat, "gpu_backends": []},
        "probes": {},
    }), encoding="utf-8")
    model = root / "dummy.gguf"
    model.write_bytes(b"GGUF")
    return resources, model, bench.ROOT / "framework" / "tests" / "fixtures" / "machine" / fixture_name


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class _ScriptedServer:
    """A loopback HTTP/1.1 server that answers each path with a script: byte strings it sends as they are and
    pauses (seconds) between them, so a reply can arrive in pieces, as chunks or a byte at a time."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._answer, args=(conn,), daemon=True).start()

    def _answer(self, conn):
        with conn:
            data = b""
            while b"\r\n\r\n" not in data:
                piece = conn.recv(65536)
                if not piece:
                    return
                data += piece
            head, _, body = data.partition(b"\r\n\r\n")
            length = next((int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                           if line.lower().startswith(b"content-length:")), 0)
            while len(body) < length:
                body += conn.recv(65536)
            try:
                for step in self.scripts[head.split()[1].decode()]:
                    if isinstance(step, float):
                        time.sleep(step)
                    else:
                        conn.sendall(step)
            except OSError:
                pass  # the client gave up

    def close(self):
        self.sock.close()


def _json_reply(value):
    body = json.dumps(value).encode()
    return b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)


def _chunk(data):
    return b"%x\r\n%s\r\n" % (len(data), data)


class ChatTests(unittest.TestCase):
    def test_a_valid_stream_keeps_every_token_and_its_clock(self):
        result = _summarize(_records())
        self.assertEqual(result["tokens"], list(range(1, 257)))
        self.assertEqual(result["milestones_ns"][128], 128_000_000_000)
        self.assertEqual(result["timings"]["prompt_ms"], 500)

    def test_an_incomplete_or_changed_stream_fails(self):
        changes = [
            lambda r: r.pop(),
            lambda r: r.pop(20),
            lambda r: r.insert(2, copy.deepcopy(r[1])),
            lambda r: r[0]["event"].update(tokens=[1, 2]),
            lambda r: r[0]["event"].pop("completion_probabilities"),
            lambda r: r[1].update(monotonic_ns=r[0]["monotonic_ns"]),
            lambda r: r[-1]["event"].update(truncated=True),
            lambda r: r[-1]["event"].update(stop_type="eos"),
            lambda r: r[-1]["event"].update(tokens_evaluated=2),
            lambda r: r[-1]["event"]["timings"].update(predicted_n=255),
            lambda r: r[-1]["event"]["timings"].update(prompt_ms=float("nan")),
            lambda r: r.append(copy.deepcopy(r[0])),
        ]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                records = _records()
                change(records)
                with self.assertRaises(ValueError):
                    _summarize(records)

    def test_the_probability_record_is_validated_exactly(self):
        changes = [
            lambda p: p.update(id=p["id"] + 1),
            lambda p: p["top_logprobs"].pop(),
            lambda p: p["top_logprobs"].append(copy.deepcopy(p["top_logprobs"][0])),
            lambda p: p["top_logprobs"].__setitem__(0, None),
            lambda p: p["top_logprobs"][0].update(id=-1),
            lambda p: p["top_logprobs"][1].update(id=p["id"]),
            lambda p: p["top_logprobs"][0].update(logprob=-0.5),
            lambda p: p["top_logprobs"].reverse(),
        ]
        for index, change in enumerate(changes):
            with self.subTest(change=index):
                records = _records(8)
                change(records[0]["event"]["completion_probabilities"][0])
                with self.assertRaises(ValueError):
                    _summarize(records, 8)

    def test_sse_comments_multiline_done_and_bad_tail(self):
        source = b': ping\r\ndata: {"stop":\r\ndata:true}\r\n\r\ndata: [DONE]\n\n: end\n\n'
        self.assertEqual(list(chat.events(io.BytesIO(source))), [{"stop": True}])
        for data, message in ((b'data: [DONE]\n\ndata: {}\n\n', "follows SSE DONE"),
                              (b'data: {}\n', "unterminated"),
                              (b'data: {"x":NaN}\n\n', "non-finite")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                list(chat.events(io.BytesIO(data)))

    def test_json_rejects_ambiguous_records_and_keeps_numeric_types(self):
        for record, message in ((b'{"tokens":[1],"tokens":[2]}', "duplicate JSON field: tokens"),
                                (b'{"timings":{"prompt_ms":1e400}}', "non-finite JSON value"),
                                (b'{"timings":{"prompt_ms":NaN}}', "non-finite JSON value")):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, message):
                chat.decode_json(record)
        self.assertEqual(chat.decode_json(b'{"tokens":[1,2],"timings":{"prompt_ms":1.2e2}}'),
                         {"tokens": [1, 2], "timings": {"prompt_ms": 120.0}})

    def test_chat_request_turns_thinking_off_or_takes_the_least_effort(self):
        content = "Passage."
        off = {"messages": [{"role": "user", "content": content}],
               "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
        self.assertEqual(chat.chat_request(content, {"reasoning": {"can_turn_off": True, "efforts": ["low"]}}), off)
        self.assertEqual(chat.chat_request(content, {"reasoning": None}), off)
        self.assertEqual(chat.chat_request(content, {}), off)
        muse = {"reasoning": {"can_turn_off": False, "efforts": ["low", "medium", "high", "xhigh"]}}
        self.assertEqual(chat.chat_request(content, muse),
                         {"messages": [{"role": "user", "content": content}], "reasoning_effort": "low"})
        self.assertEqual(chat.chat_request(content, {"reasoning": {"can_turn_off": False, "efforts": []}}),
                         {"messages": [{"role": "user", "content": content}]})

    def test_validate_context_rejects_insufficient_n_ctx(self):
        props = {"default_generation_settings": {"n_ctx": 4096}}
        with self.assertRaisesRegex(ValueError, "--numeric-context"):
            chat.validate_context(list(range(4100)), props, 256, flag_hint="--numeric-context")
        self.assertEqual(chat.validate_context(list(range(100)), props, 32), 4096)

    def test_complete_enforces_the_protocol_and_times_each_token(self):
        mode = {"kind": "valid"}
        final = {"stop": True, "stop_type": "limit", "truncated": False, "tokens_predicted": 2, "tokens_evaluated": 3,
                 "timings": {"prompt_n": 3, "predicted_n": 2, "prompt_ms": 12.5, "predicted_ms": 8.0}}

        class FixtureHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def reply(self, value):
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/props":
                    return self.reply({"default_generation_settings": {"n_ctx": 4096}})
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/apply-template":
                    return self.reply({"prompt": "rendered", "tokens": [10, 11, 12]})
                if self.path != "/completion":
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                tokens = [{"tokens": [42], "tokens_predicted": 1, "completion_probabilities": [_probs(42)]},
                          {"tokens": [43], "tokens_predicted": 2, "completion_probabilities": [_probs(43)]}]
                if mode["kind"] == "no_probs":
                    tokens[1].pop("completion_probabilities")
                stream = tokens + ([] if mode["kind"] == "no_final" else
                                   [dict(final, truncated=mode["kind"] == "truncated")])
                self.wfile.write(b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in stream))

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            # A coarse Windows GetTickCount64 monotonic_ns clock (15.6 ms ticks) must not decide token times.
            orig_mono_ns = chat.time.monotonic_ns
            chat.time.monotonic_ns = lambda: 1_000_000_000
            try:
                res = chat.complete(url, "hello", 2, timeout=10)
            finally:
                chat.time.monotonic_ns = orig_mono_ns
            self.assertEqual(res["tokens"], [42, 43])
            self.assertEqual(len(res["probs"]), 2)
            self.assertEqual((res["prompt_ms"], res["n_ctx"], res["input_tokens"]), (12.5, 4096, 3))
            self.assertEqual(res["prompt_ids"], [10, 11, 12])
            self.assertEqual(len(res["token_s"]), 2)
            self.assertLessEqual(res["token_s"][0], res["token_s"][1])
            for bad in ("no_final", "truncated", "no_probs"):
                with self.subTest(bad=bad):
                    mode["kind"] = bad
                    with self.assertRaises(ValueError):
                        chat.complete(url, "hello", 2, timeout=10)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_one_deadline_covers_heartbeats_and_the_end_of_the_stream(self):
        mode = {"kind": "pings"}
        final = {"stop": True, "stop_type": "limit", "truncated": False, "tokens_predicted": 1, "tokens_evaluated": 3,
                 "timings": {"prompt_n": 3, "predicted_n": 1, "prompt_ms": 12.5, "predicted_ms": 8.0}}

        class SlowHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def reply(self, value):
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply({"default_generation_settings": {"n_ctx": 4096}})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/apply-template":
                    return self.reply({"tokens": [10, 11, 12]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    if mode["kind"] == "pings":  # an idle server's heartbeats, past the deadline
                        for _ in range(15):
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                            time.sleep(0.2)
                    else:  # a complete reply whose stream ends late
                        token = {"tokens": [42], "tokens_predicted": 1, "completion_probabilities": [_probs(42)]}
                        self.wfile.write(f"data: {json.dumps(token)}\n\ndata: {json.dumps(final)}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(3)
                except OSError:
                    pass  # the client gave up

        srv, url = _serve(SlowHandler)
        try:
            for kind in ("pings", "late_end"):
                with self.subTest(kind=kind):
                    mode["kind"] = kind
                    start = time.monotonic()
                    with self.assertRaisesRegex(TimeoutError, "deadline"):
                        chat.complete(url, "hello", 1, timeout=1)
                    self.assertLess(time.monotonic() - start, 1.25)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_the_deadline_bounds_every_read_of_a_chunked_reply_and_the_calls_before_it(self):
        """The native server streams with chunked transfer. A reply that arrives in pieces, its headers, a line
        or the stream's last chunk, and slow calls before the completion all count against one deadline: the
        request fails when it runs out, not when the reply is finished."""
        final = {"stop": True, "stop_type": "limit", "truncated": False, "tokens_predicted": 1, "tokens_evaluated": 3,
                 "timings": {"prompt_n": 3, "predicted_n": 1, "prompt_ms": 12.5, "predicted_ms": 8.0}}
        token = {"tokens": [42], "tokens_predicted": 1, "completion_probabilities": [_probs(42)]}
        reply = f"data: {json.dumps(token)}\n\ndata: {json.dumps(final)}\n\n".encode()
        head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
        props = _json_reply({"default_generation_settings": {"n_ctx": 4096}})
        template = _json_reply({"tokens": [10, 11, 12]})

        def pieces(data, size, pause):
            steps = []
            for at in range(0, len(data), size):
                steps += [data[at:at + size], pause]
            return steps

        cases = {
            "whole": ({}, [head, _chunk(reply), b"0\r\n\r\n"]),
            # a valid reply, then its terminating chunk split in two, late
            "split last chunk": ({}, [head, _chunk(reply), 0.65, b"0\r\n", 0.65, b"\r\n"]),
            # a heartbeat comment, one byte to a chunk
            "line in pieces": ({}, [head] + pieces(b"".join(_chunk(bytes([b])) for b in b": ping\n"), 4, 0.36)),
            "headers in pieces": ({}, pieces(head, 10, 0.3)),
            "slow calls before": ({"/props": [0.7, props], "/apply-template": [0.7, template]},
                                  [head, _chunk(reply), b"0\r\n\r\n"]),
        }
        for name, (before, stream) in cases.items():
            with self.subTest(name):
                srv = _ScriptedServer(dict({"/props": [props], "/apply-template": [template]}, **before,
                                           **{"/completion": stream}))
                try:
                    start = time.monotonic()
                    if name == "whole":
                        self.assertEqual(chat.complete(srv.url, "hello", 1, timeout=1)["tokens"], [42])
                        continue
                    with self.assertRaisesRegex(TimeoutError, "deadline"):
                        chat.complete(srv.url, "hello", 1, timeout=1)
                    elapsed = time.monotonic() - start
                    self.assertGreaterEqual(elapsed, 0.95)
                    self.assertLess(elapsed, 1.25)
                finally:
                    srv.close()


class RunTests(unittest.TestCase):
    def test_fixed_prompts_verify_sha256_and_size_the_numeric_context(self):
        for tier in ("512", "4096"):
            path, text, digest = bench.resolve_prompt(tier)
            self.assertTrue(path.is_file())
            self.assertGreater(len(text), 100)
            self.assertEqual(digest, bench.PROMPTS[tier][1])
        with self.assertRaises(ValueError):
            bench.resolve_prompt("1024")
        _, text512, _ = bench.resolve_prompt("512")
        _, text4096, _ = bench.resolve_prompt("4096")
        self.assertEqual(bench.numeric_context_for("512", text512, 32), 4096)
        self.assertGreaterEqual(bench.numeric_context_for("4096", text4096, 256), 8192)
        self.assertEqual(bench.numeric_context_for("4096", text4096, 256, explicit=16384), 16384)

    def test_rates_use_the_server_prompt_time_and_output_tokens_129_to_256(self):
        stamps = [10.0 + 0.5 * i for i in range(256)]  # token 1 at 10 s, then one every 0.5 s
        request = {"input_tokens": 4000, "prompt_ms": 8000.0, "token_s": stamps}
        self.assertEqual(bench.rates(request), {"prefill_tokens_per_s": 500.0, "decode_129_256_tokens_per_s": 2.0})
        self.assertEqual(bench.rates(dict(request, token_s=stamps[:32])), {"prefill_tokens_per_s": 500.0})

    def test_parse_counters_and_timestamped_server_log(self):
        with tempfile.TemporaryDirectory() as td:
            ev_path = Path(td) / "native-events.jsonl"
            events = [
                {"ev": "ssd.prefill.graph", "requested_tokens": 512, "configured_max": 512, "selected_ubatch": 512},
                {"ev": "ssd.place.layer", "epoch": 1, "token": 0, "layer": 0, "decode": False,
                 "selected_experts": [1, 2], "demand_bytes": 200, "read_bytes": 180, "read_requests": 2,
                 "cache_hit_bytes": 20, "cache_hits": 1, "cache_misses": 1, "vram_hits": 1,
                 "wall_us": 500, "wait_io_us": 200, "compute_us": 300},
                {"ev": "ssd.place.layer", "epoch": 1, "token": 1, "layer": 0, "decode": True,
                 "selected_experts": [3], "demand_bytes": 100, "read_bytes": 100, "read_requests": 1,
                 "cache_hit_bytes": 0, "cache_hits": 0, "cache_misses": 1, "vram_hits": 0,
                 "wall_us": 150, "wait_io_us": 50, "compute_us": 100},
            ]
            ev_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            c = bench.parse_counters(ev_path)
            self.assertEqual(c["demand_bytes"], 300)
            self.assertEqual(c["wall_us"], 650)
            self.assertEqual(c["phases"]["prefill"]["layers"], 1)
            self.assertEqual(c["phases"]["decode"]["compute_us"], 100)
            self.assertEqual(c["prefill_graphs"][0]["selected_ubatch"], 512)
            self.assertEqual(bench.parse_counters(Path(td) / "absent.jsonl"), {"missing": True})

            log_path = Path(td) / "server.log"
            log_path.write_text("2026-12-14 00:20:30.272 I [ssd_cpu_sink_total] calls=10 read_bytes=1000\n"
                                "[ssd_vram_tier] reason=destroy hits=42\n", encoding="utf-8")
            lc = bench.parse_log_counters(log_path)
            self.assertEqual(lc["ssd_cpu_sink_total"]["calls"], "10")
            self.assertEqual(lc["ssd_vram_tier.destroy"]["hits"], "42")

    def test_parse_log_counters_captures_vulkan_summaries_and_ignores_diagnostics(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(bench.parse_log_counters(root / "absent.log"), {"missing": True})

            log_path = root / "server.log"
            log_path.write_text(
                "2026-12-17 13:18:25.195 I [ssd_host_ledger] unified=0 reserve=512 cgroup=-\n"
                "2026-12-17 13:18:25.200 I [ssd_vram_tier] event=threads cpus=8 first_cpu=0\n"
                "2026-12-17 13:18:25.411 I [ssd_vk_vram] reason=allocated device=0 rebar=1 slots=21 blocks=1 hits=0\n"
                "[ssd_vk_vram] reason=phase_release device=0 rebar=1 slots=10 hits=50\n"
                "[ssd_vk_vram] reason=phase_release device=0 rebar=1 slots=0 hits=99\n"
                "2026-12-17 13:19:26.477 I [ssd_cpu_sink_total] calls=10 read_bytes=1000\n"
                "2026-12-17 13:19:26.477 I [ssd_cpu_sink_cache] reason=before_destroy hits=5\n"
                "[ssd_vram_tier] reason=destroy hits=42\n"
                "2026-12-17 13:19:26.648 I [ssd_vk_vram] reason=destroy device=0 rebar=1 slots=0 blocks=0 "
                "hits=71704 cpu_requests=16736 uploads=2329 upload_bytes=4545454080 prefill_layers=40\n"
                "2026-12-17 13:19:26.649 W [ssd_vk_vram] format=IQ2_XXS is not supported by Vulkan device; "
                "layers using this format will fall back to CPU/RAM\n"
                "[ssd_vk_vram] format=IQ2_XXS unsupported; reason=no_shader\n"
                "2026-12-17 13:19:26.650 E [ssd_vk_vram] destroy error: Vulkan device lost\n"
                "2026-12-17 13:19:26.651 E [ssd_vk_vram] destroy error: vkResult=-4 reason=lost\n"
                "[ssd_vk_vram] event=set_homed_layers status=fail error=busy\n"
                "[ssd_vk_vram] event=release_storage status=fail error=busy\n"
                "[ssd_vk_vram] event=release_tier status=skip reason=busy\n"
                "[ssd_vk_vram] device=0 hits=1\n"
                "[ssd_vk_vram] reason= device=0\n"
                "[ssd_vk_vram] =bad reason=destroy hits=0\n",
                encoding="utf-8",
            )
            lc = bench.parse_log_counters(log_path)
            vk_keys = {k for k in lc if k.startswith("ssd_vk_vram")}
            self.assertEqual(
                vk_keys,
                {"ssd_vk_vram.allocated", "ssd_vk_vram.phase_release", "ssd_vk_vram.destroy"},
            )
            self.assertEqual(lc["ssd_vk_vram.allocated"]["slots"], "21")
            self.assertEqual(lc["ssd_vk_vram.phase_release"]["hits"], "99")
            self.assertEqual(lc["ssd_vk_vram.destroy"]["device"], "0")
            self.assertEqual(lc["ssd_vk_vram.destroy"]["rebar"], "1")
            self.assertEqual(lc["ssd_vk_vram.destroy"]["hits"], "71704")
            self.assertEqual(lc["ssd_vk_vram.destroy"]["uploads"], "2329")
            self.assertEqual(lc["ssd_vk_vram.destroy"]["upload_bytes"], "4545454080")
            self.assertEqual(lc["ssd_vk_vram.destroy"]["prefill_layers"], "40")
            # Pre-existing tags keep their exact behavior.
            self.assertEqual(lc["ssd_host_ledger"]["unified"], "0")
            self.assertEqual(lc["ssd_vram_tier"]["event"], "threads")
            self.assertEqual(lc["ssd_vram_tier.destroy"]["hits"], "42")
            self.assertEqual(lc["ssd_cpu_sink_total"]["calls"], "10")
            self.assertEqual(lc["ssd_cpu_sink_cache.before_destroy"]["hits"], "5")

            gz_dir = root / "compressed"
            gz_dir.mkdir()
            with gzip.open(gz_dir / "server.log.gz", "wt", encoding="utf-8") as f:
                f.write("2026-12-17 13:19:26.648 I [ssd_vk_vram] reason=destroy device=0 hits=123\n")
            lc_gz = bench.parse_log_counters(gz_dir / "server.log")
            self.assertEqual(lc_gz["ssd_vk_vram.destroy"]["hits"], "123")

    def test_launch_decisions_ignore_the_strategy_notes(self):
        strategy = {"inputs": {"platform": "linux"},
                    "chosen": {"settings": {"vram.budget": {"value": "16GiB", "reason": "fit"}},
                               "threads": {"decode": 61, "batch": 61}},
                    "kept": [], "dropped": [], "notes": ["measured at 10:00"]}
        changed = json.loads(json.dumps(strategy))
        changed["chosen"]["threads"]["decode"] = 60
        self.assertEqual(bench.extract_launch_decisions(strategy),
                         bench.extract_launch_decisions(dict(strategy, notes=["measured at 10:05"])))
        self.assertNotEqual(bench.extract_launch_decisions(strategy), bench.extract_launch_decisions(changed))

    @unittest.skipIf(sys.platform == "win32", "shell stub server binary requires POSIX")
    def test_prepare_side_resources_uses_each_sides_own_source_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_build, b_fw = _make_fake_repo(root / "base-repo", "base commit", "base-template")
            c_build, c_fw = _make_fake_repo(root / "cand-repo", "cand commit", "cand-template")
            b_res, b_err = bench.prepare_side_resources(b_build, c_fw, root / "out-base")
            c_res, c_err = bench.prepare_side_resources(c_build, c_fw, root / "out-cand")
            self.assertIsNone(b_err)
            self.assertIsNone(c_err)
            b_doc = json.loads(b_res.read_text(encoding="utf-8"))
            c_doc = json.loads(c_res.read_text(encoding="utf-8"))
            self.assertNotEqual(b_doc["revision"], c_doc["revision"])

            (b_build / "CMakeCache.txt").write_text(
                f"CMAKE_HOME_DIRECTORY:INTERNAL={b_build.parent / 'engine'}\nGGML_CUDA:BOOL=OFF\n", encoding="utf-8")
            direct_res, direct_err = bench.prepare_side_resources(b_build, c_fw, root / "out-direct")
            self.assertIsNone(direct_err)
            direct_doc = json.loads(direct_res.read_text(encoding="utf-8"))
            self.assertEqual(direct_doc["revision"], b_doc["revision"])

            exp_res, exp_err = bench.prepare_side_resources(c_build, c_fw, root / "out-explicit",
                                                            explicit_resources=b_res)
            self.assertIsNone(exp_err)
            self.assertEqual(exp_res, b_res.resolve())

            (b_build / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=OFF\n", encoding="utf-8")
            fw_res, fw_err = bench.prepare_side_resources(b_build, b_fw, root / "out-from-fw")
            self.assertIsNone(fw_err)
            fw_doc = json.loads(fw_res.read_text(encoding="utf-8"))
            self.assertEqual(fw_doc["revision"], b_doc["revision"])

    def test_an_installed_release_runs_with_the_python_beside_its_descriptor(self):
        for layout in ("python/python.exe", "python/bin/python3", "venv/bin/python"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as td:
                release = Path(td) / "current"
                (release / layout).parent.mkdir(parents=True)
                (release / layout).write_bytes(b"")
                (release / "engine-resources.json").write_text("{}", encoding="utf-8")
                self.assertEqual(bench.installed_python(release / "engine-resources.json"), release / layout)
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(bench.installed_python(Path(td) / "engine-resources.json"))
            missing = str(Path(td) / "nothing" / "engine-resources.json")
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as cm:
                bench.main(["--model", "m.gguf", "--resources", missing, "--out", str(Path(td) / "out")])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("no engine descriptor", err.getvalue())

    def test_each_tier_is_measured_once(self):
        with tempfile.TemporaryDirectory() as td:
            resources = Path(td) / "engine-resources.json"
            resources.write_text("{}", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as cm:
                bench.main(["--model", "m.gguf", "--build", td, "--resources", str(resources),
                            "--tier", "512", "--tier", "512", "--out", str(Path(td) / "out")])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("give each --tier once", err.getvalue())
            self.assertFalse((Path(td) / "out" / "512").exists())

    def test_more_memory_than_the_machine_has_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            resources, model, machine = _fake_engine(root)
            report = bench.measure(model=model, out_dir=root / "run", prompt_text="hello", output_tokens=1,
                                   framework=bench.ROOT / "framework" / "src", resources=resources, machine=machine,
                                   memory_budget=1 << 60, timeout=15, drop_cache=False)
            self.assertIn("is more than this machine's", report["error"])
            self.assertFalse((root / "run" / "policy.json").exists())

    @unittest.skipIf(os.name == "nt", "sends POSIX signals")
    def test_an_interrupted_run_stops_its_launcher_before_it_ends(self):
        """Ctrl+C (SIGINT to the tool) or a stop request (SIGTERM) reaches a launcher that is starting the server
        or waiting for the reply: the tool asks it to stop (SIGTERM, which it handles as Ctrl+C), waits, and only
        then passes the interruption on. A launcher that does not stop in time is killed."""
        driver = """
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("bench_run", sys.argv[1])
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.STOP_GRACE = 2
bench.LAUNCH_SNIPPET = sys.argv[3]
out = Path(sys.argv[2])
try:
    bench.launch(python=sys.executable, framework_src=None, launch_argv=[], session=(sys.argv[1], "session"),
                 config={}, out_dir=out, timeout=600, drop_cache=False)
except KeyboardInterrupt:
    (out / "driver-interrupted").write_text("")
    sys.exit(130)
"""
        # The launcher's stand-in: its stop handler records the request and, unless told to hang, exits.
        launcher = """
import os, signal, sys, time
from pathlib import Path
out = Path(sys.argv[4])
def stop(number, _frame):
    (out / "launcher-stopped").write_text(str(number))
    if not (out / "hang").exists():
        sys.exit(130)
signal.signal(signal.SIGTERM, stop)
(out / "launcher.pid").write_text(str(os.getpid()))
time.sleep(60)
"""
        for name, sig, hang in (("ctrl-c", signal.SIGINT, False), ("stop request", signal.SIGTERM, False),
                                ("hung launcher", signal.SIGINT, True)):
            with self.subTest(name), tempfile.TemporaryDirectory() as td:
                out = Path(td)
                if hang:
                    (out / "hang").write_text("")
                proc = subprocess.Popen(
                    # Ctrl+C raises KeyboardInterrupt even if the shell that ran the tests ignores SIGINT, as a
                    # shell does for a background job; SIGTERM raises it as the tool's handler does.
                    [sys.executable, "-c", "import signal\nsignal.signal(signal.SIGINT, signal.default_int_handler)\n"
                     "signal.signal(signal.SIGTERM, lambda n, f: (_ for _ in ()).throw(KeyboardInterrupt()))\n"
                     "exec(open(0).read())",
                     str(Path(bench.__file__)), str(out), launcher], stdin=subprocess.PIPE, start_new_session=True)
                proc.stdin.write(driver.encode())
                proc.stdin.close()
                for _ in range(100):
                    if (out / "launcher.pid").exists():
                        break
                    time.sleep(0.1)
                pid = int((out / "launcher.pid").read_text())
                proc.send_signal(sig)
                self.assertEqual(proc.wait(timeout=30), 130)
                self.assertTrue((out / "driver-interrupted").exists())
                self.assertEqual((out / "launcher-stopped").read_text(), str(int(signal.SIGTERM)))
                with self.assertRaises(ProcessLookupError):  # gone, also when it hung
                    for _ in range(50):
                        os.kill(pid, 0)
                        time.sleep(0.1)

    def test_markdown_reports_each_tier_and_its_failure(self):
        summary = {"model": "m.gguf", "config": "default", "output_tokens": 256, "memory_budget_bytes": None,
                   "engine": {"version": "261215.665", "revision": "7da63328abcdef", "platform": "windows",
                              "gpu_backends": ["vulkan"]},
                   "tiers": [{"tier": "512", "input_tokens": 523, "prefill_tokens_per_s": 0.305,
                              "decode_129_256_tokens_per_s": 0.375, "ttft_s": 1712.9, "total_s": 2346.2,
                              "load_s": 4.1},
                             {"tier": "4096", "error": "owned server run exceeded timeout (5400s)"}]}
        text = bench.markdown(summary)
        self.assertIn("InferSSD 261215.665 (7da63328abcd), windows, GPU backends: vulkan", text)
        self.assertIn("| 512 | 523 | 0.305 | 0.375 | 1712.900 | 2346.200 | 4.100 |", text)
        self.assertIn("| 4096 | failed: owned server run exceeded timeout (5400s)", text)
        self.assertIn("Interrupted", bench.markdown(dict(summary, interrupted=True)))

    def test_occupied_port_refuses_launch_with_zero_completions_sent_to_fixture(self):
        hits = []

        class OccupiedPortHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                hits.append(self.path)
                self.send_response(200)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), OccupiedPortHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                fake_res, model, machine = _fake_engine(root)
                report = bench.measure(model=model, out_dir=root / "numeric", prompt_text="hello", output_tokens=1,
                                       config="numeric", framework=bench.ROOT / "framework" / "src",
                                       resources=fake_res, machine=machine, port=port, timeout=15, drop_cache=False)
                self.assertIn("error", report)
                self.assertIn("owned listener port is already in use", report["error"])
                self.assertEqual(hits, [])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_ple_and_shard_options_forward_to_launcher(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            resources, model, machine = _fake_engine(root)
            captured = []

            def fake_launch(**kwargs):
                captured.append(kwargs["launch_argv"])
                return {"cold_page_cache": False, "wall_s": 0.1, "error": "stopped"}

            with unittest.mock.patch.object(bench, "launch", side_effect=fake_launch):
                bench.measure(model=model, out_dir=root / "plain", prompt_text="hello", output_tokens=1,
                              framework=bench.ROOT / "framework" / "src", resources=resources, machine=machine,
                              timeout=15, drop_cache=False)
                bench.measure(model=model, out_dir=root / "with-ple", prompt_text="hello", output_tokens=1,
                              framework=bench.ROOT / "framework" / "src", resources=resources, machine=machine,
                              shards=["engram.gguf", 'a.gguf,"b,c.gguf"'], timeout=15, drop_cache=False)
            self.assertNotIn("--shard", captured[0])
            self.assertEqual(
                [captured[1][i + 1] for i, tok in enumerate(captured[1]) if tok == "--shard"],
                ["engram.gguf", 'a.gguf,"b,c.gguf"'],
            )

            seen = []

            def fake_measure(**kwargs):
                Path(kwargs["out_dir"]).mkdir(parents=True, exist_ok=True)
                seen.append(kwargs["shards"])
                return {"config": kwargs["config"], "error": "stopped"}

            with unittest.mock.patch.object(bench, "measure", side_effect=fake_measure), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = bench.main(["--model", str(model), "--build", str(root), "--resources", str(resources),
                                 "--tier", "512", "--ple", "engram.gguf", "--shard", "extra.gguf",
                                 "--out", str(root / "cli-out")])
            self.assertEqual(rc, 1)
            self.assertEqual(seen, [["engram.gguf", "extra.gguf"]])


if __name__ == "__main__":
    unittest.main()
