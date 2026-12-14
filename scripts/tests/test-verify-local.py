#!/usr/bin/env python3
"""Unit tests for scripts/dev/verify-local.py."""

import base64
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest

spec = importlib.util.spec_from_file_location(
    "verify_local", Path(__file__).resolve().parents[1] / "dev" / "verify-local.py"
)
verify_local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_local)


def _sample_probs(tok_id):
    return {
        "id": tok_id,
        "logprob": -0.1,
        "top_logprobs": [
            {"id": tok_id, "logprob": -0.1},
            {"id": tok_id + 1, "logprob": -1.0},
            {"id": tok_id + 2, "logprob": -2.0},
            {"id": tok_id + 3, "logprob": -3.0},
            {"id": tok_id + 4, "logprob": -4.0},
        ],
    }


def _make_fake_repo(root: Path, revision_marker: str, template_text: str):
    """Create a minimal git repo + fake build dir accepted by scripts/dev/engine-resources.py."""
    engine = root / "engine"
    tpl_dir = engine / "models" / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    (tpl_dir / "deepseek-ai-DeepSeek-V4.1.jinja").write_text(template_text + "\n", encoding="utf-8")
    (tpl_dir / "muse-spark.jinja").write_text(template_text + " muse\n", encoding="utf-8")
    (root / "framework" / "src").mkdir(parents=True, exist_ok=True)

    env = {
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
    }
    subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True, env=env)
    subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", revision_marker], check=True, env=env)

    build = root / "build"
    bin_dir = build / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={root}\nGGML_CUDA:BOOL=OFF\n",
        encoding="utf-8",
    )
    exe = ".exe" if sys.platform == "win32" else ""
    srv = bin_dir / ("inferssd-server" + exe)
    if sys.platform == "win32":
        srv.write_bytes(b"")
    else:
        srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        srv.chmod(srv.stat().st_mode | stat.S_IEXEC)
    return build, root / "framework" / "src"


class VerifyLocalTests(unittest.TestCase):
    def test_fixed_prompts_and_traces_verify_sha256_and_context_sizing(self):
        for tier in ("512", "4096"):
            path, text, digest = verify_local.resolve_prompt(tier)
            self.assertTrue(path.is_file())
            self.assertTrue(len(text) > 100)
            self.assertEqual(digest, verify_local.PROMPTS[tier][1])
        self.assertEqual(set(verify_local.TRACES), {"claude_code", "codex_cli"})
        for key in ("claude_code", "codex_cli"):
            tpath, trace, tdigest = verify_local.resolve_trace(key)
            self.assertTrue(tpath.is_file())
            self.assertEqual(tdigest, verify_local.TRACES[key][1])
            self.assertEqual(trace["schema"], "inferssd-trace/1")
            self.assertTrue(trace["headers"].get("user-agent"))
            self.assertGreaterEqual(len(trace["turns"]), 3)
        _, cc_trace, _ = verify_local.resolve_trace("claude_code")
        self.assertEqual(cc_trace["endpoint"], "/v1/messages")
        self.assertGreaterEqual(len(verify_local._trace_turn(cc_trace, "turn1_initial")["tools"]), 10)
        cc_long = verify_local._trace_turn(cc_trace, "turn3_long_36k")
        self.assertGreaterEqual(len(cc_long["messages"]), 6)
        _, cx_trace, _ = verify_local.resolve_trace("codex_cli")
        self.assertEqual(cx_trace["endpoint"], "/v1/responses")
        self.assertIn("format", verify_local._trace_turn(cx_trace, "turn3_output_schema").get("text") or {})

        _, text512, _ = verify_local.resolve_prompt("512")
        _, text4096, _ = verify_local.resolve_prompt("4096")
        self.assertEqual(verify_local.numeric_context_for("512", text512, 32), 4096)
        self.assertGreaterEqual(verify_local.numeric_context_for("4096", text4096, 256), 8192)
        self.assertEqual(verify_local.numeric_context_for("4096", text4096, 256, explicit=16384), 16384)
        self.assertIsNone(verify_local.e2e_context_for())
        self.assertEqual(verify_local.e2e_context_for(90112), 90112)
        with self.assertRaises(ValueError):
            verify_local.e2e_context_for(0)
        for removed_flag in (["--long-prompt", "36k"], ["--base", "main"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                verify_local.main(["--candidate-build", "/tmp/b", "--model", "/tmp/m", *removed_flag])
            self.assertEqual(cm.exception.code, 2)

        with tempfile.TemporaryDirectory() as td:
            tampered_dir = Path(td) / "bench" / "traces"
            tampered_dir.mkdir(parents=True, exist_ok=True)
            (tampered_dir / "claude-code-multiturn.json").write_text('{"schema":"inferssd-trace/1"}\n', encoding="utf-8")
            orig_root = verify_local.ROOT
            verify_local.ROOT = Path(td)
            try:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    verify_local.resolve_trace("claude_code")
            finally:
                verify_local.ROOT = orig_root

    def test_traces_are_sanitized_consistently(self):
        uuid_re = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
        for key in verify_local.TRACES:
            tpath, trace, _ = verify_local.resolve_trace(key)
            raw = tpath.read_text(encoding="utf-8")
            uuids = set(uuid_re.findall(raw))
            self.assertTrue(uuids, f"{key} should contain placeholder UUIDs")
            for u in uuids:
                self.assertTrue(
                    u.startswith("00000000-0000-4000-8000-00000000"),
                    f"{key} contains non-placeholder UUID {u!r}",
                )
            for forbidden in ("Co-Authored-By", "Generated with", "noreply@anthropic.com"):
                self.assertNotIn(forbidden, raw, f"{key} contains forbidden attribution text {forbidden!r}")
            self.assertIsNone(re.search(r"(?<![<])/root\b", raw), f"{key} contains capture host /root path")
            self.assertNotIn("179724", raw, f"{key} contains capture unix timestamp")

            if key == "codex_cli":
                for turn in trace["turns"]:
                    body = turn["body"]
                    cm = body["client_metadata"]
                    nested = json.loads(cm["x-codex-turn-metadata"])
                    self.assertEqual(body["prompt_cache_key"], cm["session_id"])
                    self.assertEqual(nested["session_id"], cm["session_id"])
                    self.assertEqual(nested["thread_id"], cm["thread_id"])
                    self.assertEqual(nested["turn_id"], cm["turn_id"])
                    self.assertEqual(nested["root_turn_id"], cm["root_turn_id"])
                    self.assertEqual(nested["installation_id"], cm["x-codex-installation-id"])
                    self.assertEqual(nested["window_id"], cm["x-codex-window-id"])
                    self.assertEqual(nested["agent_name"], "/Users/infer")

    def test_check_prefill_ubatch_fallback_catches_single_token_degradation(self):
        ok_events = [
            {"requested_tokens": 1, "configured_max": 512, "selected_ubatch": 1},
            {"requested_tokens": 1, "configured_max": 0, "selected_ubatch": 1},
            {"requested_tokens": 4096, "configured_max": 4096, "selected_ubatch": 512},
            {"requested_tokens": 37044, "configured_max": 2048, "selected_ubatch": 2048},
        ]
        self.assertEqual(verify_local.check_prefill_ubatch_fallback(ok_events), [])
        # Trailing-batch explicit refit below 256 tokens (e.g., 180 remaining tokens -> ubatch=1) must fail.
        trailing_refit = ok_events + [
            {"requested_tokens": 180, "configured_max": 0, "selected_ubatch": 1},
        ]
        hits_tail = verify_local.check_prefill_ubatch_fallback(trailing_refit)
        self.assertEqual(len(hits_tail), 1)
        self.assertEqual(hits_tail[0]["requested_tokens"], 180)

        # Full-size collapse also fails.
        full_collapse = ok_events + [
            {"requested_tokens": 4096, "configured_max": 4096, "selected_ubatch": 1},
        ]
        hits_full = verify_local.check_prefill_ubatch_fallback(full_collapse)
        self.assertEqual(len(hits_full), 1)
        self.assertEqual(hits_full[0]["selected_ubatch"], 1)

    def test_validate_context_rejects_insufficient_n_ctx(self):
        props = {"default_generation_settings": {"n_ctx": 4096}}
        with self.assertRaises(ValueError):
            verify_local.validate_context(list(range(4100)), props, 256)
        self.assertEqual(verify_local.validate_context(list(range(100)), props, 32), 4096)

    def test_tiny_png_data_uri_is_valid_png(self):
        uri = verify_local._make_tiny_png_data_uri()
        self.assertTrue(uri.startswith("data:image/png;base64,"))
        raw = base64.b64decode(uri.split(",", 1)[1])
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn(b"IHDR", raw)
        self.assertIn(b"IEND", raw)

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
            c = verify_local.parse_counters(ev_path)
            self.assertEqual(c["demand_bytes"], 300)
            self.assertEqual(c["wall_us"], 650)
            self.assertEqual(c["phases"]["prefill"]["layers"], 1)
            self.assertEqual(c["phases"]["decode"]["compute_us"], 100)
            self.assertEqual(c["prefill_graphs"][0]["selected_ubatch"], 512)

            log_path = Path(td) / "server.log"
            log_path.write_text(
                "2026-12-14 00:20:30.272 I [ssd_cpu_sink_total] calls=10 read_bytes=1000\n"
                "[ssd_vram_tier] reason=destroy hits=42\n",
                encoding="utf-8",
            )
            lc = verify_local.parse_log_counters(log_path)
            self.assertEqual(lc["ssd_cpu_sink_total"]["calls"], "10")
            self.assertEqual(lc["ssd_vram_tier.destroy"]["hits"], "42")

    def test_extract_launch_decisions_uses_real_strategy_schema_and_ignores_notes(self):
        base_strat = {
            "inputs": {"platform": "linux"},
            "chosen": {
                "settings": {"vram.budget": {"value": "16GiB", "reason": "fit"}},
                "threads": {"decode": 61, "batch": 61},
                "server_args": ["--ctx-size", "4096"],
            },
            "kept": [],
            "dropped": [],
            "notes": ["measured at 10:00"],
        }
        same_decision_new_notes = dict(base_strat, notes=["measured at 10:05"])
        changed_threads = json.loads(json.dumps(base_strat))
        changed_threads["chosen"]["threads"]["decode"] = 60

        d1 = verify_local.extract_launch_decisions(base_strat)
        d2 = verify_local.extract_launch_decisions(same_decision_new_notes)
        d3 = verify_local.extract_launch_decisions(changed_threads)
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, d3)

        req = {
            "prompt_ids_sha256": "p", "output_sha256": "o", "tokens": [1, 2],
            "probs": [[[1, -0.1]], [[2, -0.2]]],
            "ttft_s": 1.0, "total_s": 2.0, "prompt_ms": 1000.0, "predicted_ms": 500.0,
        }
        counters = {
            "demand_bytes": 1000, "read_bytes": 1000000000, "read_requests": 10,
            "cache_hit_bytes": 0, "cache_hits": 0, "cache_misses": 10, "vram_hits": 2,
            "routes_sha256": "r", "wall_us": 1000, "wait_io_us": 400, "compute_us": 600,
        }
        h1 = verify_local.hashlib.sha256(json.dumps(d1, sort_keys=True).encode()).hexdigest()
        h3 = verify_local.hashlib.sha256(json.dumps(d3, sort_keys=True).encode()).hexdigest()
        base_run = {"cold_page_cache": True, "load_s": 10.0, "request": req, "counters": counters,
                    "launch_sha256": h1, "launch_strategy": d1, "settings_ssd_sha256": "s1", "settings_ssd": "a=1"}
        notes_only_run = dict(base_run)
        changed_run = dict(base_run, launch_sha256=h3, launch_strategy=d3)

        self.assertTrue(verify_local.compare_runs(base_run, notes_only_run)["launch_equal"])
        cmp = verify_local.compare_runs(base_run, changed_run)
        self.assertFalse(cmp["launch_equal"])
        self.assertEqual(cmp["launch_diff"]["strategy"]["chosen.threads.decode"], [61, 60])

    def test_compare_runs_rejects_mismatched_prompt_missing_probs_and_missing_evidence(self):
        good_req = {
            "prompt_ids_sha256": "p1", "output_sha256": "o1", "tokens": [1, 2],
            "probs": [[[1, -0.1]], [[2, -0.2]]],
            "ttft_s": 1.0, "total_s": 2.0, "prompt_ms": 100.0, "predicted_ms": 50.0,
        }
        bad_prompt_req = dict(good_req, prompt_ids_sha256="p2")
        missing_probs_req = dict(good_req, probs=[])
        run_a = {"request": good_req, "counters": {"missing": True}}
        run_b_prompt = {"request": bad_prompt_req, "counters": {"missing": True}}
        run_b_probs = {"request": missing_probs_req, "counters": {"missing": True}}

        cmp_prompt = verify_local.compare_runs(run_a, run_b_prompt)
        self.assertIn("error", cmp_prompt)
        self.assertFalse(cmp_prompt["same_prompt"])

        cmp_probs = verify_local.compare_runs(run_a, run_b_probs)
        self.assertIn("error", cmp_probs)
        self.assertEqual(verify_local.first_difference(good_req, missing_probs_req), 0)

        cmp_missing = verify_local.compare_runs(run_a, dict(run_a))
        self.assertFalse(cmp_missing["routes_equal"])
        self.assertFalse(cmp_missing["launch_equal"])
        self.assertEqual(cmp_missing["counters_missing"], [True, True])

    def test_send_request_enforces_stream_chat_protocol_and_rejects_invalid_streams(self):
        mode = {"kind": "valid"}

        class FixtureHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                if self.path == "/props":
                    body = json.dumps({"default_generation_settings": {"n_ctx": 4096}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/apply-template":
                    body = json.dumps({"tokens": [10, 11, 12]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/completion":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    if mode["kind"] == "valid":
                        ev1 = {"tokens": [42], "tokens_predicted": 1, "completion_probabilities": [_sample_probs(42)]}
                        ev2 = {
                            "stop": True, "stop_type": "limit", "truncated": False,
                            "tokens_predicted": 1, "tokens_evaluated": 3,
                            "timings": {"prompt_n": 3, "predicted_n": 1, "prompt_ms": 12.5, "predicted_ms": 8.0},
                        }
                        self.wfile.write(f"data: {json.dumps(ev1)}\n\ndata: {json.dumps(ev2)}\n\n".encode())
                    elif mode["kind"] == "no_final":
                        ev1 = {"tokens": [42], "tokens_predicted": 1, "completion_probabilities": [_sample_probs(42)]}
                        self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode())
                    elif mode["kind"] == "truncated":
                        ev1 = {"tokens": [42], "tokens_predicted": 1, "completion_probabilities": [_sample_probs(42)]}
                        ev2 = {
                            "stop": True, "stop_type": "limit", "truncated": True,
                            "tokens_predicted": 1, "tokens_evaluated": 3,
                            "timings": {"prompt_n": 3, "predicted_n": 1, "prompt_ms": 12.5, "predicted_ms": 8.0},
                        }
                        self.wfile.write(f"data: {json.dumps(ev1)}\n\ndata: {json.dumps(ev2)}\n\n".encode())
                    elif mode["kind"] == "no_probs":
                        ev1 = {"tokens": [42], "tokens_predicted": 1}
                        ev2 = {
                            "stop": True, "stop_type": "limit", "truncated": False,
                            "tokens_predicted": 1, "tokens_evaluated": 3,
                            "timings": {"prompt_n": 3, "predicted_n": 1, "prompt_ms": 12.5, "predicted_ms": 8.0},
                        }
                        self.wfile.write(f"data: {json.dumps(ev1)}\n\ndata: {json.dumps(ev2)}\n\n".encode())
                    return
                self.send_response(404)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            # Simulate a coarse Windows GetTickCount64 monotonic_ns clock (15.6 ms ticks):
            # _send_request must use high-resolution perf_counter_ns just like bench/stream_chat.py.
            orig_mono_ns = verify_local.time.monotonic_ns
            verify_local.time.monotonic_ns = lambda: 1_000_000_000
            try:
                res = verify_local._send_request(url, "hello", 1, timeout=10)
            finally:
                verify_local.time.monotonic_ns = orig_mono_ns
            self.assertEqual(res["tokens"], [42])
            self.assertEqual(len(res["probs"]), 1)
            self.assertEqual(res["prompt_ms"], 12.5)

            for bad in ("no_final", "truncated", "no_probs"):
                with self.subTest(bad=bad):
                    mode["kind"] = bad
                    with self.assertRaises(ValueError):
                        verify_local._send_request(url, "hello", 1, timeout=10)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_collect_run_metadata_and_markdown_summary_header(self):
        mac_machine = verify_local.ROOT / "framework" / "tests" / "fixtures" / "machine" / "macos-m5.json"
        win_machine = verify_local.ROOT / "framework" / "tests" / "fixtures" / "machine" / "windows-x64-igpu.json"
        lin_machine = verify_local.ROOT / "framework" / "tests" / "fixtures" / "machine" / "linux-arm-gb10.json"
        with tempfile.TemporaryDirectory() as td:
            b = Path(td)
            (b / "CMakeCache.txt").write_text("GGML_METAL:BOOL=ON\n", encoding="utf-8")
            meta = verify_local.collect_run_metadata(
                candidate_build=b,
                candidate_framework=verify_local.ROOT / "framework" / "src",
                candidate_engine=verify_local.ROOT / "engine",
                machine_path=mac_machine,
                model_path="/tmp/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            )
            self.assertEqual(meta["backend"], "Metal")
            self.assertIn("macOS arm64", meta["device"])
            self.assertIn("Apple M5", meta["device"])
            self.assertEqual(meta["model"], "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf")
            self.assertNotIn("/tmp/", meta["model"])
            self.assertTrue(meta["head_commit"] and meta["head_commit"] != "unknown")
            md = verify_local.format_markdown_summary(
                e2e={"actual_n_ctx": 131072, "e2e_context": None, "wall_s": 12.3, "scenarios": {}},
                metadata=meta,
            )
            self.assertIn("### Verification Summary", md)
            self.assertIn(f"**Head commit:** `{meta['head_commit']}`", md)
            self.assertIn("**Backend:** `Metal`", md)
            self.assertIn("**Model:** `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`", md)
            self.assertIn("n_ctx=131072", md)
            self.assertNotIn("tier=", md)

            (b / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=ON\n", encoding="utf-8")
            meta_lin = verify_local.collect_run_metadata(
                candidate_build=b,
                candidate_framework=verify_local.ROOT / "framework" / "src",
                candidate_engine=verify_local.ROOT / "engine",
                machine_path=lin_machine,
                model_path="model.gguf",
            )
            self.assertEqual(meta_lin["backend"], "CUDA")
            self.assertIn("NVIDIA GB10", meta_lin["device"])

            (b / "CMakeCache.txt").write_text("GGML_VULKAN:BOOL=ON\n", encoding="utf-8")
            meta_win = verify_local.collect_run_metadata(
                candidate_build=b,
                candidate_framework=verify_local.ROOT / "framework" / "src",
                candidate_engine=verify_local.ROOT / "engine",
                machine_path=win_machine,
                model_path="model.gguf",
            )
            self.assertEqual(meta_win["backend"], "Vulkan")
            self.assertIn("Windows AMD64", meta_win["device"])

            # Explicit resource descriptors override checkout HEAD and machine-profile fallback backend (F5).
            no_cmake_build = b / "no-cmake"
            no_cmake_build.mkdir()
            cand_res = b / "cand-resources.json"
            cand_res.write_text(json.dumps({
                "schema": "inferssd-engine 1",
                "revision": "1234567890abcdef1234567890abcdef12345678",
                "capabilities": {"gpu_backends": []},
            }), encoding="utf-8")
            base_res = b / "base-resources.json"
            base_res.write_text(json.dumps({
                "schema": "inferssd-engine 1",
                "revision": "fedcba9876543210fedcba9876543210fedcba98",
                "capabilities": {"gpu_backends": ["ROCm", "Vulkan"]},
            }), encoding="utf-8")
            meta_res = verify_local.collect_run_metadata(
                candidate_build=no_cmake_build,
                candidate_framework=verify_local.ROOT / "framework" / "src",
                candidate_resources=cand_res,
                base_build=no_cmake_build,
                base_resources=base_res,
                machine_path=mac_machine,
                model_path="model.gguf",
            )
            self.assertEqual(meta_res["head_commit"], "1234567890ab")
            self.assertEqual(meta_res["base_commit"], "fedcba987654")
            self.assertEqual(meta_res["backend"], "CPU")

            # Descriptor with unknown revision and multi-backend capabilities reports them faithfully.
            cand_res.write_text(json.dumps({
                "schema": "inferssd-engine 1",
                "revision": "unknown",
                "capabilities": {"gpu_backends": ["ROCm", "Vulkan"]},
            }), encoding="utf-8")
            meta_multi = verify_local.collect_run_metadata(
                candidate_build=no_cmake_build,
                candidate_framework=verify_local.ROOT / "framework" / "src",
                candidate_resources=cand_res,
                machine_path=mac_machine,
                model_path="model.gguf",
            )
            self.assertEqual(meta_multi["head_commit"], "unknown")
            self.assertEqual(meta_multi["backend"], "ROCm+Vulkan")

            # Older descriptor omitting optional gpu_backends resolves its own binary's build CMakeCache.txt,
            # NOT the CLI --candidate-build directory (F5).
            cpu_build = b / "cpu-build"
            (cpu_build / "bin").mkdir(parents=True)
            (cpu_build / "bin" / "inferssd-server").write_text("", encoding="utf-8")
            (cpu_build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n", encoding="utf-8")
            metal_build = b / "metal-build"
            metal_build.mkdir()
            (metal_build / "CMakeCache.txt").write_text("GGML_METAL:BOOL=ON\n", encoding="utf-8")
            desc_dir = b / "desc"
            desc_dir.mkdir()
            older_cpu_res = desc_dir / "engine-resources.json"
            older_cpu_res.write_text(json.dumps({
                "schema": "inferssd-engine 1",
                "binary": "../cpu-build/bin/inferssd-server",
                "revision": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
                "capabilities": {"settings": "inferssd-settings 1", "telemetry": 1},
            }), encoding="utf-8")
            meta_older_cpu = verify_local.collect_run_metadata(
                candidate_build=metal_build,
                candidate_framework=verify_local.ROOT / "framework" / "src",
                candidate_resources=older_cpu_res,
                machine_path=mac_machine,
                model_path="model.gguf",
            )
            self.assertEqual(meta_older_cpu["head_commit"], "aaaa1111bbbb")
            self.assertEqual(meta_older_cpu["backend"], "CPU")

            # Same check in reverse: older descriptor pointing to a CUDA build wins over a Metal --candidate-build.
            cuda_build = b / "cuda-build"
            (cuda_build / "bin").mkdir(parents=True)
            (cuda_build / "bin" / "inferssd-server").write_text("", encoding="utf-8")
            (cuda_build / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=ON\n", encoding="utf-8")
            older_cuda_res = desc_dir / "cuda-resources.json"
            older_cuda_res.write_text(json.dumps({
                "schema": "inferssd-engine 1",
                "binary": "../cuda-build/bin/inferssd-server",
                "revision": "9999888877776666555544443333222211110000",
                "capabilities": {"settings": "inferssd-settings 1", "telemetry": 1},
            }), encoding="utf-8")
            meta_older_cuda = verify_local.collect_run_metadata(
                candidate_build=metal_build,
                candidate_framework=verify_local.ROOT / "framework" / "src",
                candidate_resources=older_cuda_res,
                machine_path=mac_machine,
                model_path="model.gguf",
            )
            self.assertEqual(meta_older_cuda["head_commit"], "999988887777")
            self.assertEqual(meta_older_cuda["backend"], "CUDA")

    def test_run_e2e_session_full_matrix_and_negative_assertions(self):
        state = {
            "n_ctx": 131072,
            "cc_turn2_cached": 15200,
            "cx_turn2_cached": 14100,
            "post_cancel_cc_cached": 16150,
            "long_cached_tokens": 16150,
            "long_uncached_tokens": 44000,
            "count_tokens_enabled": True,
            "cc_stream_mode": "ok",
            "cx_stream_mode": "ok",
            "cancel_mode": "ok",
            "schema_mode": "ok",
            "draft_mode": "ok",
            "seen_anthropic_ua": False,
            "seen_codex_ua": False,
            "seen_vision": False,
            "seen_long_turn3": False,
            "isolation_mode": "ok",
            "req_seq": 0,
            "cc_turn2_calls": 0,
            "last_abort_id": None,
            "track_cancel_close": False,
        }
        state_lock = threading.Lock()
        cancel_release = threading.Event()
        first_cancel_closed = threading.Event()

        def _sse_event(name, obj):
            return f"event: {name}\ndata: {json.dumps(obj)}\n\n".encode("utf-8")

        class MockE2EHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                return

            def _send_json(self, code, obj):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_sse_payload(self, payload):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/props":
                    self._send_json(200, {"default_generation_settings": {"n_ctx": state["n_ctx"]}})
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                ua = self.headers.get("User-Agent", "")

                if self.path == "/v1/messages/count_tokens":
                    if not state["count_tokens_enabled"]:
                        self.send_response(404)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    msgs = req.get("messages") or []
                    if len(msgs) >= 6:
                        n_tok = state["long_cached_tokens"] + state["long_uncached_tokens"]
                    elif 4 <= len(msgs) < 6:
                        n_tok = 16180
                    elif req.get("tools") or req.get("system"):
                        n_tok = 15300
                    else:
                        n_tok = 12
                    self._send_json(200, {"input_tokens": n_tok})
                    return

                if self.path.startswith("/v1/messages"):
                    if "claude-cli/" in ua:
                        state["seen_anthropic_ua"] = True
                    with state_lock:
                        state["req_seq"] += 1
                        mid = f"msg-{state['req_seq']}"
                    msgs = req.get("messages") or []
                    is_cancel_probe = len(msgs) <= 2 and req.get("max_tokens") == 512
                    is_long_turn3 = len(msgs) >= 6
                    is_turn2 = 4 <= len(msgs) < 6

                    if is_cancel_probe:
                        with state_lock:
                            state["last_abort_id"] = mid
                        track_close = bool(state["track_cancel_close"])
                        self.close_connection = True
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()

                        def send_sse(raw_bytes):
                            self.wfile.write(f"{len(raw_bytes):x}\r\n".encode() + raw_bytes + b"\r\n")
                            self.wfile.flush()

                        ev_start = _sse_event("message_start", {
                            "type": "message_start",
                            "message": {
                                "id": mid, "type": "message", "role": "assistant", "content": [],
                                "model": req.get("model", "inferssd"), "stop_reason": None,
                                "usage": {"input_tokens": 100, "cache_read_input_tokens": 15200, "output_tokens": 0},
                            },
                        })
                        ev_delta = _sse_event("content_block_delta", {
                            "type": "content_block_delta", "index": 0,
                            "delta": {"type": "thinking_delta", "thinking": "step"},
                        })
                        ev_end = _sse_event("message_delta", {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": 4},
                        }) + _sse_event("message_stop", {"type": "message_stop"})
                        try:
                            cm = state["cancel_mode"]
                            if cm == "eof":
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                                return
                            if cm == "coalesced_finish":
                                send_sse(ev_start + ev_delta + ev_end)
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                                return
                            send_sse(ev_start)
                            send_sse(ev_delta)
                            if cm == "ok":
                                while not cancel_release.wait(0.02):
                                    send_sse(ev_delta)
                                return
                            send_sse(ev_end)
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            if track_close:
                                first_cancel_closed.set()
                        return

                    if is_long_turn3:
                        state["seen_long_turn3"] = True
                        cached = state["long_cached_tokens"]
                        uncached = state["long_uncached_tokens"]
                    elif is_turn2:
                        with state_lock:
                            state["cc_turn2_calls"] += 1
                            is_replay = state["cc_turn2_calls"] >= 3 and (req.get("output_config") or {}).get("effort") != "high"
                        cached = state["post_cancel_cc_cached"] if is_replay else state["cc_turn2_cached"]
                        total_in = 16180
                        uncached = max(0, total_in - cached)
                    else:
                        cached = 0
                        uncached = 15300

                    mode = state["cc_stream_mode"]
                    if mode == "sse_error":
                        self._send_sse_payload(_sse_event("error", {"type": "error", "error": {"message": "anthropic failure"}}))
                        return
                    parts = [
                        _sse_event("message_start", {
                            "type": "message_start",
                            "message": {
                                "id": mid, "type": "message", "role": "assistant", "content": [],
                                "model": req.get("model", "inferssd"), "stop_reason": None,
                                "usage": {"input_tokens": uncached, "cache_read_input_tokens": cached, "output_tokens": 0},
                            },
                        }),
                        _sse_event("content_block_start", {
                            "type": "content_block_start", "index": 0,
                            "content_block": {"type": "text", "text": ""},
                        }),
                        _sse_event("content_block_delta", {
                            "type": "content_block_delta", "index": 0,
                            "delta": {"type": "text_delta", "text": "OK"},
                        }),
                        _sse_event("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        _sse_event("message_delta", {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": 4},
                        }),
                    ]
                    if mode != "eof":
                        parts.append(_sse_event("message_stop", {"type": "message_stop"}))
                    self._send_sse_payload(b"".join(parts))
                    return

                if self.path == "/v1/responses":
                    if "codex" in ua.lower():
                        state["seen_codex_ua"] = True
                    with state_lock:
                        state["req_seq"] += 1
                        rid = f"resp-{state['req_seq']}"
                    inp = req.get("input") or []
                    has_func_out = any(isinstance(it, dict) and it.get("type") == "function_call_output" for it in inp)
                    has_schema = isinstance(req.get("text"), dict) and isinstance(req["text"].get("format"), dict)
                    imode = state["isolation_mode"]
                    if has_func_out and state["last_abort_id"] is not None:
                        if imode == "duplicate_concurrent_id":
                            rid = state["last_abort_id"]

                    mode = state["cx_stream_mode"]
                    if mode == "sse_error":
                        self._send_sse_payload(_sse_event("error", {"type": "error", "error": {"message": "responses failure"}}))
                        return

                    if has_func_out:
                        if imode == "short_peer_tokens" and state["last_abort_id"] is not None:
                            in_tok = 100
                            cached = 0
                        elif imode == "peer_gets_abort_tokens" and state["last_abort_id"] is not None:
                            in_tok = 15300
                            cached = 0
                        elif imode == "cached_exceeds_input" and state["last_abort_id"] is not None:
                            in_tok = 15040
                            cached = 16180
                        else:
                            in_tok = 15040
                            cached = state["cx_turn2_cached"]
                    elif has_schema:
                        in_tok = 14250
                        cached = 0
                    else:
                        in_tok = 14280
                        cached = 0

                    status = "completed"
                    msg_item_id = f"msg_{rid}"
                    out_text = "OK"
                    stream_chunks = ["OK"]
                    out_items = [{
                        "type": "message", "status": "completed", "id": msg_item_id, "role": "assistant",
                        "content": [{"type": "output_text", "text": out_text, "annotations": []}],
                    }]
                    if has_schema:
                        smode = state["schema_mode"]
                        if smode == "bad_values":
                            out_text = '{"component":"bad","passed":42,"summary":"x"}'
                            stream_chunks = [out_text]
                        elif smode == "reasoning_only":
                            out_items = [{"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "thinking..."}]}]
                            stream_chunks = []
                        elif smode == "extra_key":
                            out_text = '{"component":"KV001","passed":true,"summary":"layout ok","extra":1}'
                            stream_chunks = [out_text]
                        elif smode == "truncated":
                            status = "incomplete"
                            out_text = '{"component":"KV001","passed":true,"summary":"layout ok"}'
                            stream_chunks = [out_text]
                        elif smode == "stream_mismatch":
                            out_text = '{"component":"KV001","passed":true,"summary":"layout ok"}'
                            stream_chunks = ["OK"]
                        elif smode == "late_delta":
                            out_text = '{"component":"KV001","passed":true,"summary":"layout ok"}'
                            stream_chunks = ['{"component":"KV001","passed":true,"summary":"layout ok"']
                        else:
                            out_text = '{"component":"KV001","passed":true,"summary":"layout ok"}'
                            stream_chunks = ['{"component":"KV001",', '"passed":true,"summary":"layout ok"}']
                        if smode != "reasoning_only":
                            out_items[0]["content"][0]["text"] = out_text

                    usage = None if mode == "no_usage" else {
                        "input_tokens": in_tok, "output_tokens": 8, "total_tokens": in_tok + 8,
                        "input_tokens_details": {"cached_tokens": cached},
                    }
                    parts = []
                    if mode != "completed_only":
                        parts.extend([
                            _sse_event("response.created", {
                                "type": "response.created",
                                "response": {"id": rid, "object": "response", "status": "in_progress", "output": []},
                            }),
                            _sse_event("response.in_progress", {
                                "type": "response.in_progress",
                                "response": {"id": rid, "object": "response", "status": "in_progress", "output": []},
                            }),
                        ])
                        if stream_chunks:
                            parts.append(_sse_event("response.output_item.added", {
                                "type": "response.output_item.added",
                                "item": {"type": "message", "id": msg_item_id, "role": "assistant", "status": "in_progress", "content": []},
                            }))
                            for delta_txt in stream_chunks:
                                parts.append(_sse_event("response.output_text.delta", {
                                    "type": "response.output_text.delta",
                                    "item_id": msg_item_id,
                                    "delta": delta_txt,
                                }))
                    if mode != "eof":
                        comp_id = f"{rid}-other" if mode == "mixed_id" else rid
                        completed_resp = {"id": comp_id, "object": "response", "status": status, "output": out_items}
                        if usage is not None:
                            completed_resp["usage"] = usage
                        parts.append(_sse_event("response.completed", {
                            "type": "response.completed", "response": completed_resp,
                        }))
                        if has_schema and state["schema_mode"] == "late_delta":
                            parts.append(_sse_event("response.output_text.delta", {
                                "type": "response.output_text.delta",
                                "item_id": msg_item_id,
                                "delta": "}",
                            }))
                    self._send_sse_payload(b"".join(parts))
                    return

                if self.path == "/v1/chat/completions":
                    msgs = req.get("messages") or []
                    for m in msgs:
                        if isinstance(m.get("content"), list):
                            if any(part.get("type") == "image_url" for part in m["content"]):
                                state["seen_vision"] = True
                    timings = {"cache_n": 0, "predicted_n": 8}
                    if state["draft_mode"] == "ok":
                        timings["draft_n"] = 6
                        timings["draft_n_accepted"] = 4
                    resp = {
                        "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens_details": {"cached_tokens": 0}},
                        "timings": timings,
                    }
                    self._send_json(200, resp)
                    return

                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockE2EHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            traces = {k: verify_local.resolve_trace(k)[1] for k in verify_local.TRACES}
            cfg = {
                "base_url": url,
                "traces": traces,
                "e2e_output_tokens": 2,
                "timeout": 15,
                "cancel_order_timeout_s": 0.4,
                "skip_scenarios": [],
                "run_mtp": True,
                "run_vision": True,
            }
            res = verify_local._run_e2e_session(cfg)
            self.assertNotIn("long_prompt_tier", res)
            self.assertNotIn("long_prompt_reason", res)
            scenarios = res["scenarios"]
            self.assertEqual(
                set(scenarios),
                {
                    "claude_code_trace", "codex_cli_trace",
                    "concurrent_cancel_and_cache", "long_prompt",
                    "mtp_multiturn", "vision_prefix",
                },
            )
            for name, info in scenarios.items():
                self.assertEqual(info["status"], "pass", f"{name} failed: {info}")
            self.assertTrue(state["seen_anthropic_ua"])
            self.assertTrue(state["seen_codex_ua"])
            self.assertTrue(state["seen_long_turn3"])
            self.assertTrue(state["seen_vision"])
            self.assertEqual(scenarios["claude_code_trace"]["turn2_cache_read_tokens"], 15200)
            self.assertEqual(scenarios["codex_cli_trace"]["turn2_cached_tokens"], 14100)
            self.assertEqual(scenarios["codex_cli_trace"]["schema_component"], "KV001")
            self.assertEqual(scenarios["concurrent_cancel_and_cache"]["claude_turn2_cached_tokens"], 16150)
            self.assertEqual(res["actual_n_ctx"], 131072)
            self.assertNotIn("tier", scenarios["long_prompt"])
            self.assertEqual(scenarios["long_prompt"]["trace_turn"], "turn3_long_36k")
            self.assertEqual(scenarios["long_prompt"]["n_ctx"], 131072)
            self.assertEqual(scenarios["long_prompt"]["input_tokens"], 60150)
            self.assertEqual(scenarios["long_prompt"]["cached_tokens"], 16150)
            self.assertEqual(scenarios["long_prompt"]["uncached_tokens"], 44000)
            self.assertEqual(scenarios["mtp_multiturn"]["turns"][0]["draft_n"], 6)
            self.assertEqual(scenarios["mtp_multiturn"]["turns"][0]["draft_n_accepted"], 4)
            md = verify_local.format_markdown_summary(e2e=res)
            self.assertIn("Phase 2: Candidate E2E Real-Trace Checks", md)
            self.assertNotIn("tier=", md)
            self.assertIn("`claude_code_trace` | PASS", md)
            self.assertIn("`codex_cli_trace` | PASS", md)
            self.assertIn("`concurrent_cancel_and_cache` | PASS", md)
            self.assertIn("`long_prompt` | PASS", md)

            # Default E2E session (no optional flags) always runs all 4 core scenarios including long_prompt.
            state["cc_turn2_calls"] = 0
            state["last_abort_id"] = None
            res_default = verify_local._run_e2e_session(
                dict(cfg, run_mtp=False, run_vision=False)
            )
            self.assertEqual(
                set(res_default["scenarios"]),
                {"claude_code_trace", "codex_cli_trace", "concurrent_cancel_and_cache", "long_prompt"},
            )
            for name, info in res_default["scenarios"].items():
                self.assertEqual(info["status"], "pass", f"default {name} failed: {info}")

            # F2 negatives (Anthropic /v1/messages): SSE error, premature EOF, and zero cache_read_input_tokens.
            for sm in ("sse_error", "eof"):
                with self.subTest(cc_stream_mode=sm):
                    state["cc_stream_mode"] = sm
                    neg = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["codex_cli_trace", "concurrent_cancel_and_cache", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg["scenarios"]["claude_code_trace"]["status"], "fail")
            state["cc_stream_mode"] = "ok"

            # Anthropic /v1/messages negatives: zero or template-only (1 tok) cache_read_input_tokens.
            for bad_cc in (0, 1):
                with self.subTest(cc_turn2_cached=bad_cc):
                    state["cc_turn2_cached"] = bad_cc
                    state["cc_turn2_calls"] = 0
                    neg_cc_cache = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["codex_cli_trace", "concurrent_cancel_and_cache", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg_cc_cache["scenarios"]["claude_code_trace"]["status"], "fail")
            state["cc_turn2_cached"] = 15200

            # OpenAI /v1/responses negatives: SSE error, premature EOF, missing usage, completed-only, mixed ID.
            for sm in ("sse_error", "eof", "no_usage", "completed_only", "mixed_id"):
                with self.subTest(cx_stream_mode=sm):
                    state["cx_stream_mode"] = sm
                    neg = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["claude_code_trace", "concurrent_cancel_and_cache", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg["scenarios"]["codex_cli_trace"]["status"], "fail")
            state["cx_stream_mode"] = "ok"

            # Zero, template-only (1 tok), or >input_tokens cached_tokens must fail codex_cli_trace.
            for bad_cx in (0, 1, 16180):
                with self.subTest(cx_turn2_cached=bad_cx):
                    state["cx_turn2_cached"] = bad_cx
                    neg_cx_cache = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["claude_code_trace", "concurrent_cancel_and_cache", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg_cx_cache["scenarios"]["codex_cli_trace"]["status"], "fail")
            state["cx_turn2_cached"] = 14100

            # Schema negatives: bad values, reasoning-only, extra key, incomplete status, mismatch, and late delta after completed.
            for scm in ("bad_values", "reasoning_only", "extra_key", "truncated", "stream_mismatch", "late_delta"):
                with self.subTest(schema_mode=scm):
                    state["schema_mode"] = scm
                    neg = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["claude_code_trace", "concurrent_cancel_and_cache", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg["scenarios"]["codex_cli_trace"]["status"], "fail")
            state["schema_mode"] = "ok"

            # F4 & F9 negatives on concurrent_cancel_and_cache: EOF, coalesced terminal, and lost/template-only cache.
            state["cancel_mode"] = "eof"
            neg_eof = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_eof["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
            self.assertIn("non-terminal generation event", neg_eof["scenarios"]["concurrent_cancel_and_cache"]["error"])

            state["cancel_mode"] = "coalesced_finish"
            neg_cf = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_cf["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
            self.assertIn("terminal message event", neg_cf["scenarios"]["concurrent_cancel_and_cache"]["error"])
            state["cancel_mode"] = "ok"

            for bad_cached in (0, 1, 500):
                with self.subTest(post_cancel_cc_cached=bad_cached):
                    state["cc_turn2_calls"] = 0
                    state["last_abort_id"] = None
                    state["post_cancel_cc_cached"] = bad_cached
                    neg_fg = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg_fg["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
                    self.assertIn("cache_read_input_tokens", neg_fg["scenarios"]["concurrent_cancel_and_cache"]["error"])

            # F3 regression: both initial turn2 and post-cancel hits confined to 1 template token must fail BOTH scenarios,
            # and standalone post-cancel with cached=1 must fail whether count_tokens is enabled or 404.
            state["cc_turn2_cached"] = 1
            state["post_cancel_cc_cached"] = 1
            state["cc_turn2_calls"] = 0
            state["last_abort_id"] = None
            neg_both_small = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_both_small["scenarios"]["claude_code_trace"]["status"], "fail")
            self.assertEqual(neg_both_small["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
            for ct_on in (True, False):
                with self.subTest(standalone_small_cache_count_tokens=ct_on):
                    state["count_tokens_enabled"] = ct_on
                    state["cc_turn2_calls"] = 2
                    state["last_abort_id"] = None
                    neg_sa = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg_sa["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
            state["count_tokens_enabled"] = True
            state["cc_turn2_cached"] = 15200
            state["post_cancel_cc_cached"] = 16150

            # F5 negative: unavailable/disabled drafter (missing timings.draft_n) must fail mtp_multiturn.
            state["draft_mode"] = "none"
            neg_mtp = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "concurrent_cancel_and_cache", "long_prompt"], run_mtp=True, run_vision=False)
            )
            self.assertEqual(neg_mtp["scenarios"]["mtp_multiturn"]["status"], "fail")
            self.assertIn("timings.draft_n", neg_mtp["scenarios"]["mtp_multiturn"]["error"])
            state["draft_mode"] = "ok"

            # F2 positive targeted rerun: skipping codex_cli_trace still measures peer reference cleanly and passes.
            state["cc_turn2_calls"] = 0
            state["last_abort_id"] = None
            state["isolation_mode"] = "ok"
            res_targeted = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["codex_cli_trace", "long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(res_targeted["scenarios"]["claude_code_trace"]["status"], "pass")
            self.assertEqual(res_targeted["scenarios"]["concurrent_cancel_and_cache"]["status"], "pass")
            self.assertEqual(res_targeted["scenarios"]["concurrent_cancel_and_cache"]["peer_input_tokens"], 15040)

            # F2/F7 negatives: duplicate stream ID, short peer tokens, cancelled-request tokens on peer, and cached > input —
            # both in full runs AND in targeted reruns skipping codex_cli_trace.
            for skip_list in (["long_prompt"], ["codex_cli_trace", "long_prompt"]):
                for im in ("duplicate_concurrent_id", "short_peer_tokens", "peer_gets_abort_tokens", "cached_exceeds_input"):
                    with self.subTest(skip_scenarios=skip_list, isolation_mode=im):
                        state["cc_turn2_calls"] = 0
                        state["last_abort_id"] = None
                        state["isolation_mode"] = im
                        neg_iso = verify_local._run_e2e_session(
                            dict(cfg, skip_scenarios=skip_list, run_mtp=False, run_vision=False)
                        )
                        self.assertEqual(neg_iso["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
            state["isolation_mode"] = "ok"

            # F8 negative 1: active Claude stream finishes before peer arrives.
            state["cancel_mode"] = "finish_early"
            neg_fin = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_fin["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
            self.assertIn("before peer submission", neg_fin["scenarios"]["concurrent_cancel_and_cache"]["error"])
            state["cancel_mode"] = "ok"

            # F8 negative 2: peer POST held until after the active stream closes -> must fail ordering.
            first_cancel_closed.clear()
            state["track_cancel_close"] = True
            orig_sse_ev = verify_local._http_post_sse_events

            def delayed_peer_sse(base_url, path, body, timeout, *, headers=None, on_request_sent=None):
                if on_request_sent is not None:
                    first_cancel_closed.wait(timeout=2.0)
                return orig_sse_ev(base_url, path, body, timeout, headers=headers, on_request_sent=on_request_sent)

            verify_local._http_post_sse_events = delayed_peer_sse
            try:
                neg_ord = verify_local._run_e2e_session(
                    dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "long_prompt"], run_mtp=False, run_vision=False)
                )
            finally:
                verify_local._http_post_sse_events = orig_sse_ev
                state["track_cancel_close"] = False
            self.assertEqual(neg_ord["scenarios"]["concurrent_cancel_and_cache"]["status"], "fail")
            self.assertIn("ordering failed", neg_ord["scenarios"]["concurrent_cancel_and_cache"]["error"])

            # Long-turn negative 1: total > 32768 but uncached (total - cached) <= 32768 MUST FAIL!
            state["long_cached_tokens"] = 16150
            state["long_uncached_tokens"] = 30000
            neg_uncached = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "concurrent_cancel_and_cache"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_uncached["scenarios"]["long_prompt"]["status"], "fail")
            self.assertIn("uncached tokens", neg_uncached["scenarios"]["long_prompt"]["error"])

            # Long-turn negative 2: actual n_ctx smaller than total (cached + uncached + out) MUST FAIL
            # explicitly with actual n_ctx and required token count (both via count_tokens pre-check and post-check).
            state["long_uncached_tokens"] = 44000
            state["n_ctx"] = 57344
            for ct_on in (True, False):
                with self.subTest(count_tokens_enabled=ct_on):
                    state["count_tokens_enabled"] = ct_on
                    neg_ctx = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["claude_code_trace", "codex_cli_trace", "concurrent_cancel_and_cache"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg_ctx["scenarios"]["long_prompt"]["status"], "fail")
                    err = neg_ctx["scenarios"]["long_prompt"]["error"]
                    self.assertIn("actual n_ctx=57344", err)
                    self.assertIn("60152 tokens", err)
            state["count_tokens_enabled"] = True
        finally:
            cancel_release.set()
            srv.shutdown()
            srv.server_close()

    def test_concurrent_cancel_id_consistency_and_buffered_completion_regressions(self):
        """Regression tests for F7 (Anthropic ID transitions before/after peer) and F8 (buffered vs. fast live streams)."""
        state = {
            "mode": "fast_live_3ms",
            "n_events": 512,
            "req_seq": 0,
            "aborted_emitted": 0,
        }
        lock = threading.Lock()
        abort_started = threading.Event()
        peer_arrived = threading.Event()
        abort_disconnected = threading.Event()
        post_peer_leaked = threading.Event()
        precomplete_done = threading.Event()
        stop_all = threading.Event()

        def _ev(name, obj):
            return f"event: {name}\ndata: {json.dumps(obj)}\n\n".encode("utf-8")

        class ChunkedHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                with lock:
                    state["req_seq"] += 1
                    seq = state["req_seq"]

                if self.path == "/v1/responses":
                    rid = f"resp-r-{seq}"
                    if abort_started.is_set():
                        peer_arrived.set()
                        if state["mode"] == "fast_live_3ms":
                            abort_disconnected.wait(2.0)
                        elif state["mode"] == "post_peer_id_leak":
                            rid = "msg-leaked-peer"
                    payload = (
                        _ev("response.created", {"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}})
                        + _ev("response.output_text.delta", {"type": "response.output_text.delta", "delta": "ok"})
                        + _ev("response.completed", {
                            "type": "response.completed",
                            "response": {
                                "id": rid, "status": "completed",
                                "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
                                "usage": {"input_tokens": 15000, "output_tokens": 2, "total_tokens": 15002, "input_tokens_details": {"cached_tokens": 14000}},
                            },
                        })
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if self.path == "/v1/messages/count_tokens" or not self.path.startswith("/v1/messages"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                mid = f"msg-r-{seq}"
                msgs = req.get("messages") or []
                is_cancel = len(msgs) <= 2 and req.get("max_tokens") == 512
                if not is_cancel:
                    payload = (
                        _ev("message_start", {"type": "message_start", "message": {"id": mid, "usage": {"input_tokens": 100, "cache_read_input_tokens": 16000, "output_tokens": 0}}})
                        + _ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}})
                        + _ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}})
                        + _ev("message_stop", {"type": "message_stop"})
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                abort_started.set()
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_sse(raw):
                    self.wfile.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
                    self.wfile.flush()

                def end_chunked():
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()

                mode = state["mode"]
                try:
                    if mode == "id_change":
                        send_sse(_ev("message_start", {"type": "message_start", "message": {"id": "msg-a"}}))
                        send_sse(_ev("message_start", {"type": "message_start", "message": {"id": "msg-b"}}))
                        send_sse(_ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}))
                        stop_all.wait(0.5)
                        return
                    if mode == "post_peer_id_leak":
                        send_sse(_ev("message_start", {"type": "message_start", "message": {"id": mid}}))
                        send_sse(_ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}))
                        peer_arrived.wait(2.0)
                        send_sse(_ev("message_start", {"type": "message_start", "message": {"id": "msg-leaked-peer"}}))
                        post_peer_leaked.set()
                        stop_all.wait(0.5)
                        return
                    if mode == "precompleted":
                        send_sse(_ev("message_start", {"type": "message_start", "message": {"id": mid}}))
                        for i in range(state["n_events"]):
                            send_sse(_ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"t{i}"}}))
                        send_sse(_ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": state["n_events"]}}))
                        send_sse(_ev("message_stop", {"type": "message_stop"}))
                        end_chunked()
                        precomplete_done.set()
                        return
                    if mode == "fast_live_3ms":
                        send_sse(_ev("message_start", {"type": "message_start", "message": {"id": mid}}))
                        for i in range(512):
                            send_sse(_ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": f"t{i}"}}))
                            state["aborted_emitted"] = i + 1
                            if stop_all.wait(0.003):
                                break
                        return
                except (BrokenPipeError, ConnectionResetError, OSError):
                    abort_disconnected.set()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ChunkedHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            traces = {k: verify_local.resolve_trace(k)[1] for k in verify_local.TRACES}
            base_cfg = {
                "base_url": url,
                "traces": traces,
                "e2e_output_tokens": 2,
                "timeout": 10,
                "cancel_order_timeout_s": 2.0,
            }

            # 1. Fast live stream (3 ms/tok, 512 tokens) + single-slot queued Codex peer MUST PASS and abort early.
            state["mode"] = "fast_live_3ms"
            state["aborted_emitted"] = 0
            abort_started.clear()
            peer_arrived.clear()
            abort_disconnected.clear()
            res_fast = verify_local._e2e_concurrent_cancel_and_cache(base_cfg)
            self.assertNotEqual(res_fast["aborted_id"], res_fast["peer_id"])
            self.assertLess(state["aborted_emitted"], 100)

            # 2. F7 regression A: Anthropic message id changes mid-stream -> FAIL.
            state["mode"] = "id_change"
            abort_started.clear()
            with self.assertRaises(RuntimeError) as ctx_id:
                verify_local._e2e_concurrent_cancel_and_cache(base_cfg)
            self.assertIn("changed message id mid-stream", str(ctx_id.exception))

            # 3. F7 regression B: canceled stream receives a different message id after peer submission -> FAIL.
            state["mode"] = "post_peer_id_leak"
            abort_started.clear()
            peer_arrived.clear()
            post_peer_leaked.clear()
            orig_sse = verify_local._http_post_sse_events

            def peer_wait_leak(base_url, path, body, timeout, *, headers=None, on_request_sent=None):
                def _signal_after_leak():
                    post_peer_leaked.wait(2.0)
                    time.sleep(0.01)
                    if on_request_sent is not None:
                        on_request_sent()
                return orig_sse(
                    base_url, path, body, timeout,
                    headers=headers,
                    on_request_sent=_signal_after_leak if on_request_sent is not None else None,
                )

            verify_local._http_post_sse_events = peer_wait_leak
            try:
                with self.assertRaises(RuntimeError) as ctx_leak:
                    verify_local._e2e_concurrent_cancel_and_cache(base_cfg)
                self.assertIn("changed message id mid-stream", str(ctx_leak.exception))
            finally:
                verify_local._http_post_sse_events = orig_sse

            # 4. F8 regression: stream pre-completes with 9, 16, or 512 deltas + message_stop before peer POST -> FAIL.
            state["mode"] = "precompleted"
            for n_ev in (9, 16, 512):
                with self.subTest(precompleted_events=n_ev):
                    state["n_events"] = n_ev
                    abort_started.clear()
                    precomplete_done.clear()

                    def peer_after_precomplete(base_url, path, body, timeout, *, headers=None, on_request_sent=None):
                        if on_request_sent is not None:
                            precomplete_done.wait(2.0)
                            time.sleep(0.02)
                        return orig_sse(base_url, path, body, timeout, headers=headers, on_request_sent=on_request_sent)

                    verify_local._http_post_sse_events = peer_after_precomplete
                    try:
                        with self.assertRaises(RuntimeError) as ctx_pre:
                            verify_local._e2e_concurrent_cancel_and_cache(base_cfg)
                        self.assertIn("before peer submission", str(ctx_pre.exception))
                    finally:
                        verify_local._http_post_sse_events = orig_sse
        finally:
            stop_all.set()
            srv.shutdown()
            srv.server_close()

    @unittest.skipIf(sys.platform == "win32", "shell stub server binary requires POSIX")
    def test_prepare_side_resources_uses_each_sides_own_source_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_build, b_fw = _make_fake_repo(root / "base-repo", "base commit", "base-template")
            c_build, c_fw = _make_fake_repo(root / "cand-repo", "cand commit", "cand-template")

            b_res, b_err = verify_local.prepare_side_resources(b_build, c_fw, root / "out-base")
            c_res, c_err = verify_local.prepare_side_resources(c_build, c_fw, root / "out-cand")
            self.assertIsNone(b_err)
            self.assertIsNone(c_err)

            b_doc = json.loads(b_res.read_text(encoding="utf-8"))
            c_doc = json.loads(c_res.read_text(encoding="utf-8"))
            self.assertNotEqual(b_doc["revision"], c_doc["revision"])
            self.assertIn("base-repo", b_doc["templates"]["dsv"])
            self.assertIn("cand-repo", c_doc["templates"]["dsv"])

            (b_build / "CMakeCache.txt").write_text(
                f"CMAKE_HOME_DIRECTORY:INTERNAL={b_build.parent / 'engine'}\nGGML_CUDA:BOOL=OFF\n",
                encoding="utf-8",
            )
            direct_res, direct_err = verify_local.prepare_side_resources(b_build, c_fw, root / "out-direct")
            self.assertIsNone(direct_err)
            direct_doc = json.loads(direct_res.read_text(encoding="utf-8"))
            self.assertEqual(direct_doc["revision"], b_doc["revision"])
            self.assertEqual(direct_doc["templates"], b_doc["templates"])

            exp_res, exp_err = verify_local.prepare_side_resources(
                c_build, c_fw, root / "out-explicit", explicit_resources=b_res
            )
            self.assertIsNone(exp_err)
            self.assertEqual(exp_res, b_res.resolve())

            (b_build / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=OFF\n", encoding="utf-8")
            fw_res, fw_err = verify_local.prepare_side_resources(b_build, b_fw, root / "out-from-fw")
            self.assertIsNone(fw_err)
            fw_doc = json.loads(fw_res.read_text(encoding="utf-8"))
            self.assertEqual(fw_doc["revision"], b_doc["revision"])
            self.assertIn("base-repo", fw_doc["templates"]["dsv"])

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
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                plat = "darwin" if sys.platform == "darwin" else ("windows" if sys.platform == "win32" else "linux")
                fixture_name = {
                    "darwin": "macos-m5.json",
                    "windows": "windows-x64-igpu.json",
                    "linux": "linux-x86-rtx5090.json",
                }[plat]
                machine = verify_local.ROOT / "framework" / "tests" / "fixtures" / "machine" / fixture_name
                dsv_tpl = verify_local.ROOT / "engine" / "models" / "templates" / "deepseek-ai-DeepSeek-V4.1.jinja"
                muse_tpl = verify_local.ROOT / "engine" / "models" / "templates" / "muse-spark.jinja"
                fake_res = root / "engine-resources.json"
                fake_res.write_text(
                    json.dumps({
                        "schema": "inferssd-engine 1",
                        "binary": sys.executable,
                        "revision": "deadbeef",
                        "capabilities": {
                            "settings": "inferssd-settings 1",
                            "telemetry": 1,
                            "platform": plat,
                            "gpu_backends": [],
                        },
                        "templates": {"dsv": str(dsv_tpl), "muse": str(muse_tpl)},
                        "probes": {},
                    }),
                    encoding="utf-8",
                )
                model = root / "dummy.gguf"
                model.write_bytes(b"GGUF")
                report = verify_local.run_one(
                    "base",
                    "numeric",
                    build_dir=root,
                    framework_src=verify_local.ROOT / "framework" / "src",
                    model_path=model,
                    machine_path=machine,
                    prompt_text="hello",
                    output_tokens=1,
                    port=port,
                    out_dir=root / "numeric-base",
                    extra_sets=None,
                    timeout=15,
                    drop_cache=False,
                    explicit_resources=fake_res,
                )
                self.assertIn("error", report)
                self.assertIn("owned listener port is already in use", report["error"])
                self.assertEqual(hits, [])
                cmp = verify_local.compare_runs(report, report)
                self.assertIn("error", cmp)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
