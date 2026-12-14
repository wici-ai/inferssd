#!/usr/bin/env python3
"""Unit tests for scripts/dev/verify-local.py."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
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
    def test_fixed_prompts_verify_sha256_and_context_sizing(self):
        for tier in ("512", "4096", "36864"):
            path, text, digest = verify_local.resolve_prompt(tier)
            self.assertTrue(path.is_file())
            self.assertTrue(len(text) > 100)
            self.assertEqual(digest, verify_local.PROMPTS[tier][1])
        _, text512, _ = verify_local.resolve_prompt("512")
        _, text4096, _ = verify_local.resolve_prompt("4096")
        _, text36k, _ = verify_local.resolve_prompt("36864")
        self.assertEqual(verify_local.numeric_context_for("512", text512, 32), 4096)
        self.assertGreaterEqual(verify_local.numeric_context_for("4096", text4096, 256), 8192)
        self.assertEqual(verify_local.numeric_context_for("4096", text4096, 256, explicit=16384), 16384)
        self.assertGreaterEqual(verify_local.e2e_context_for("4096", text4096, 16), 8192)
        self.assertEqual(verify_local.e2e_context_for("36864", text36k, 16), 57344)
        self.assertEqual(verify_local.e2e_context_for("36864", text36k, 16, explicit=65536), 65536)

    def test_select_long_prompt_tier_auto_and_explicit(self):
        t_ggml, _ = verify_local.select_long_prompt_tier("auto", changed_files=["engine/ggml/src/ggml-cuda/fattn.cu"])
        self.assertEqual(t_ggml, "36864")
        t_src, _ = verify_local.select_long_prompt_tier("auto", changed_files=["engine/src/llama-kv-cache.cpp"])
        self.assertEqual(t_src, "36864")
        t_srv, _ = verify_local.select_long_prompt_tier("auto", changed_files=["engine/tools/server/server-chat.cpp"])
        self.assertEqual(t_srv, "4096")
        t_fw, _ = verify_local.select_long_prompt_tier("auto", changed_files=["framework/src/inferssd/cli.py"])
        self.assertEqual(t_fw, "4096")
        self.assertEqual(verify_local.select_long_prompt_tier("4k")[0], "4096")
        self.assertEqual(verify_local.select_long_prompt_tier("36k")[0], "36864")
        with self.assertRaises(ValueError):
            verify_local.select_long_prompt_tier("24k")

    def test_select_long_prompt_tier_auto_with_real_git_repo(self):
        git_env = {
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "t@example.com",
            "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
        }

        def git(repo, *args):
            subprocess.run(["git", "-C", str(repo), *args], check=True, env=git_env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            git(repo, "init", "-b", "main")
            (repo / "engine" / "src").mkdir(parents=True)
            (repo / "docs").mkdir(parents=True)
            (repo / "engine" / "src" / "keep.cpp").write_text("int a = 1;\n", encoding="utf-8")
            (repo / "docs" / "note.md").write_text("hello\n", encoding="utf-8")
            git(repo, "add", ".")
            git(repo, "commit", "-m", "init")

            # Docs-only branch selects 4K.
            git(repo, "checkout", "-b", "docs-only")
            (repo / "docs" / "note.md").write_text("updated\n", encoding="utf-8")
            git(repo, "add", "docs/note.md")
            git(repo, "commit", "-m", "docs")
            self.assertEqual(verify_local.select_long_prompt_tier("auto", repo_root=repo)[0], "4096")

            # Committed engine/src edit selects 36K.
            git(repo, "checkout", "-b", "eng-edit", "main")
            (repo / "engine" / "src" / "keep.cpp").write_text("int a = 2;\n", encoding="utf-8")
            git(repo, "add", "engine/src/keep.cpp")
            git(repo, "commit", "-m", "engine edit")
            self.assertEqual(verify_local.select_long_prompt_tier("auto", repo_root=repo)[0], "36864")

            # Committed rename OUT of engine/src/ still selects 36K (checks both old and new path).
            git(repo, "checkout", "-b", "eng-rename", "main")
            git(repo, "mv", "engine/src/keep.cpp", "docs/moved.cpp")
            git(repo, "commit", "-m", "move out of engine/src")
            self.assertEqual(verify_local.select_long_prompt_tier("auto", repo_root=repo)[0], "36864")

            # Unresolved --base fails explicitly with actionable guidance instead of falling back to 4K.
            with self.assertRaises(ValueError) as ctx:
                verify_local.select_long_prompt_tier("auto", base_ref="no-such-ref", repo_root=repo)
            self.assertIn("--base", str(ctx.exception))
            self.assertIn("--long-prompt", str(ctx.exception))

            # Repo with neither main nor origin/main fails explicitly instead of falling back to 4K.
            repo_nomain = Path(td) / "nomain"
            repo_nomain.mkdir()
            git(repo_nomain, "init", "-b", "feature-only")
            (repo_nomain / "readme.txt").write_text("hi\n", encoding="utf-8")
            git(repo_nomain, "add", ".")
            git(repo_nomain, "commit", "-m", "init")
            with self.assertRaises(ValueError) as ctx2:
                verify_local.select_long_prompt_tier("auto", repo_root=repo_nomain)
            self.assertIn("--base", str(ctx2.exception))
            self.assertIn("--long-prompt", str(ctx2.exception))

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

    def test_run_e2e_session_full_matrix_and_negative_assertions(self):
        state = {
            "n_ctx": 57344,
            "cached_tokens_turn2": 420,
            "fg_cached_tokens": 380,
            "long_token_count": 35000,
            "stream_mode": "ok",
            "cancel_mode": "ok",
            "schema_mode": "ok",
            "draft_mode": "ok",
            "seen_responses": False,
            "seen_vision": False,
            "seen_tool": False,
            "concurrent_streams": 0,
            "isolation_mode": "ok",
            "req_seq": 0,
            "last_abort_id": None,
            "last_abort_tokens": None,
            "track_cancel_close": False,
        }
        state_lock = threading.Lock()
        cancel_release = threading.Event()
        first_cancel_closed = threading.Event()

        def _mock_tokenize(msgs):
            """Deterministic mock chat tokenizer: shared BOS [1], distinct role tokens, per-word token IDs."""
            if msgs and len(str(msgs[0].get("content", ""))) > 50000:
                return list(range(1, state["long_token_count"] + 1))
            role_id = {"system": 2, "user": 3, "assistant": 4}
            toks = [1]  # shared template start token (<|im_start|>)
            for m in msgs or []:
                toks.append(role_id.get(m.get("role"), 5))
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(str(p.get("text", "img")) for p in content if isinstance(p, dict))
                for word in str(content).split():
                    toks.append(100 + (sum(ord(ch) for ch in word) % 9000))
                toks.append(9)  # turn end marker
            toks.append(10)  # generation prompt marker
            return toks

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
                if self.path == "/apply-template":
                    msgs = req.get("messages") or []
                    self._send_json(200, {"tokens": _mock_tokenize(msgs)})
                    return
                if self.path == "/completion":
                    n_out = int(req.get("n_predict", 1))
                    n_in = len(req.get("prompt") or [])
                    parts = []
                    for i in range(n_out):
                        ev = {
                            "tokens": [40 + i],
                            "tokens_predicted": i + 1,
                            "completion_probabilities": [_sample_probs(40 + i)],
                        }
                        parts.append(f"data: {json.dumps(ev)}\n\n".encode())
                    final = {
                        "stop": True,
                        "stop_type": "limit",
                        "truncated": False,
                        "tokens_predicted": n_out,
                        "tokens_evaluated": n_in,
                        "timings": {"prompt_n": n_in, "predicted_n": n_out, "prompt_ms": 25.0, "predicted_ms": 10.0},
                    }
                    parts.append(f"data: {json.dumps(final)}\n\n".encode())
                    payload = b"".join(parts)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/v1/responses":
                    state["seen_responses"] = True
                    self._send_json(200, {"id": "resp_1", "output": [{"type": "message", "content": "AB123"}]})
                    return
                if self.path == "/v1/chat/completions":
                    if req.get("tools"):
                        state["seen_tool"] = True
                    msgs = req.get("messages") or []
                    for m in msgs:
                        if isinstance(m.get("content"), list):
                            if any(part.get("type") == "image_url" for part in m["content"]):
                                state["seen_vision"] = True
                    if req.get("stream"):
                        is_cancel_probe = bool(req.get("ignore_eos"))
                        track_close = bool(state["track_cancel_close"])
                        with state_lock:
                            state["req_seq"] += 1
                            cid = f"cmpl-{state['req_seq']}"
                        pt = len(_mock_tokenize(msgs))
                        last_content = str(msgs[-1].get("content", "")) if msgs else ""
                        is_alpha = "ALPHA" in last_content
                        is_bravo = "BRAVO" in last_content
                        is_peer = "concurrent peer recovery" in last_content
                        if not req.get("tools") and not is_cancel_probe:
                            with state_lock:
                                state["concurrent_streams"] += 1
                        if is_cancel_probe:
                            with state_lock:
                                state["last_abort_id"] = cid
                                state["last_abort_tokens"] = pt

                        # Inject F7 isolation faults when requested by negative subtests.
                        imode = state["isolation_mode"]
                        if imode == "duplicate_alpha" and (is_alpha or is_bravo):
                            cid = "cmpl-shared-alpha"
                            pt = len(_mock_tokenize([{"role": "user", "content": "Reply with one concise sentence naming rail corridor ALPHA."}]))
                        elif imode == "swapped_ab" and (is_alpha or is_bravo):
                            if is_alpha:
                                pt = pt + 100
                            else:
                                pt = max(1, pt - 100)
                        elif imode == "peer_gets_abort_both" and is_peer:
                            cid = state["last_abort_id"] or cid
                            pt = state["last_abort_tokens"] or pt
                        elif imode == "peer_gets_abort_id" and is_peer:
                            cid = state["last_abort_id"] or cid
                        elif imode == "peer_gets_abort_tokens" and is_peer:
                            pt = state["last_abort_tokens"] or pt

                        self.close_connection = True
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()

                        def send_sse(raw_bytes):
                            self.wfile.write(f"{len(raw_bytes):x}\r\n".encode() + raw_bytes + b"\r\n")
                            self.wfile.flush()

                        try:
                            if is_cancel_probe and state["cancel_mode"] == "eof":
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                                return
                            mode = state["stream_mode"]
                            chunk1 = {"id": cid, "choices": [{"delta": {"content": "hello"}, "finish_reason": None}]}
                            chunk2 = {"id": cid, "choices": [{"delta": {}, "finish_reason": "stop"}]}
                            if is_cancel_probe and state["cancel_mode"] == "coalesced_finish":
                                # The final chat result can flush a pending delta and finish_reason together.
                                send_sse(f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\n".encode())
                                send_sse(b"data: [DONE]\n\n")
                                self.wfile.write(b"0\r\n\r\n")
                                return
                            send_sse(f"data: {json.dumps(chunk1)}\n\n".encode())
                            if mode == "sse_error":
                                send_sse(b'data: {"error":{"message":"stream failure"}}\n\n')
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                                return
                            if mode == "eof":
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                                return
                            if is_cancel_probe and state["cancel_mode"] == "ok":
                                # Hold active generation open until client disconnects (or test cleanup).
                                while not cancel_release.wait(0.02):
                                    send_sse(f"data: {json.dumps(chunk1)}\n\n".encode())
                                return
                            send_sse(f"data: {json.dumps(chunk2)}\n\n".encode())
                            if (req.get("stream_options") or {}).get("include_usage") and mode != "no_usage":
                                usage_chunk = {
                                    "id": cid,
                                    "choices": [],
                                    "usage": {"prompt_tokens": pt, "completion_tokens": 4, "total_tokens": pt + 4},
                                }
                                send_sse(f"data: {json.dumps(usage_chunk)}\n\n".encode())
                            send_sse(b"data: [DONE]\n\n")
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            if is_cancel_probe and track_close:
                                first_cancel_closed.set()
                        return

                    # Non-streaming /v1/chat/completions
                    if req.get("response_format"):
                        smode = state["schema_mode"]
                        if smode == "bad_values":
                            msg = {"role": "assistant", "content": '{"station":"bad","ok":42}'}
                            fr = "stop"
                        elif smode == "reasoning_only":
                            msg = {"role": "assistant", "content": None, "reasoning_content": "thinking..."}
                            fr = "stop"
                        elif smode == "extra_key":
                            msg = {"role": "assistant", "content": '{"station":"AB123","ok":true,"extra":1}'}
                            fr = "stop"
                        elif smode == "truncated":
                            msg = {"role": "assistant", "content": '{"station":"AB123","ok":true}'}
                            fr = "length"
                        else:
                            msg = {"role": "assistant", "content": '{"station":"AB123","ok":true}'}
                            fr = "stop"
                        resp = {"choices": [{"message": msg, "finish_reason": fr}]}
                    else:
                        last_user = str(msgs[-1].get("content", "")) if msgs else ""
                        if "telemetry store" in last_user:
                            cached = state["fg_cached_tokens"]
                        elif len(msgs) >= 4:
                            cached = state["cached_tokens_turn2"]
                        else:
                            cached = 0
                        timings = {"cache_n": cached, "predicted_n": 8}
                        if state["draft_mode"] == "ok":
                            timings["draft_n"] = 6
                            timings["draft_n_accepted"] = 4
                        resp = {
                            "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens_details": {"cached_tokens": cached}},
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
            _, short_text, _ = verify_local.resolve_prompt("512")
            _, long_text, _ = verify_local.resolve_prompt("36864")
            cfg = {
                "base_url": url,
                "short_prompt_text": short_text,
                "long_prompt_tier": "36864",
                "long_prompt_text": long_text,
                "long_prompt_reason": "unit test",
                "e2e_output_tokens": 2,
                "timeout": 15,
                "cancel_order_timeout_s": 0.4,
                "skip_scenarios": [],
                "run_mtp": True,
                "run_vision": True,
            }
            res = verify_local._run_e2e_session(cfg)
            scenarios = res["scenarios"]
            self.assertEqual(
                set(scenarios),
                {
                    "stream_contract", "tool_and_grammar", "prefix_cache_multiturn",
                    "cancel_and_slot_hygiene", "concurrent_queue_and_cancel",
                    "long_prompt", "mtp_multiturn", "vision_prefix",
                },
            )
            for name, info in scenarios.items():
                self.assertEqual(info["status"], "pass", f"{name} failed: {info}")
            self.assertTrue(state["seen_tool"])
            self.assertTrue(state["seen_responses"])
            self.assertTrue(state["seen_vision"])
            self.assertGreaterEqual(state["concurrent_streams"], 3)
            self.assertEqual(scenarios["cancel_and_slot_hygiene"]["recovery_shared_tokens"], 1)
            self.assertEqual(scenarios["mtp_multiturn"]["turns"][0]["draft_n"], 6)
            self.assertEqual(scenarios["mtp_multiturn"]["turns"][0]["draft_n_accepted"], 4)
            md = verify_local.format_markdown_summary(e2e=res)
            self.assertIn("Phase 2: Candidate E2E", md)
            self.assertIn("`long_prompt` | PASS", md)
            self.assertIn("`concurrent_queue_and_cancel` | PASS", md)

            # F2 negatives: SSE error, premature EOF, and omitted usage must fail tool_and_grammar.
            for sm in ("sse_error", "eof", "no_usage"):
                with self.subTest(stream_mode=sm):
                    state["stream_mode"] = sm
                    neg = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["stream_contract", "prefix_cache_multiturn", "cancel_and_slot_hygiene", "concurrent_queue_and_cancel", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg["scenarios"]["tool_and_grammar"]["status"], "fail")
            state["stream_mode"] = "ok"

            # F3 negatives: invalid schema values, reasoning-only null content, extra keys, and length truncation.
            for scm in ("bad_values", "reasoning_only", "extra_key", "truncated"):
                with self.subTest(schema_mode=scm):
                    state["schema_mode"] = scm
                    neg = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["stream_contract", "prefix_cache_multiturn", "cancel_and_slot_hygiene", "concurrent_queue_and_cancel", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg["scenarios"]["tool_and_grammar"]["status"], "fail")
            state["schema_mode"] = "ok"

            # F4 negatives: immediate EOF (0 bytes), zero cached tokens, AND recovery-only template prefix (cached=1).
            state["cancel_mode"] = "eof"
            neg_eof = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["stream_contract", "tool_and_grammar", "concurrent_queue_and_cancel", "long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_eof["scenarios"]["cancel_and_slot_hygiene"]["status"], "fail")
            self.assertIn("non-terminal generation event", neg_eof["scenarios"]["cancel_and_slot_hygiene"]["error"])

            state["cancel_mode"] = "coalesced_finish"
            with self.assertRaisesRegex(RuntimeError, "finish_reason"):
                verify_local._e2e_cancel_and_slot_hygiene(cfg)
            state["cancel_mode"] = "ok"

            for bad_fg_cached in (0, 1):
                with self.subTest(bad_fg_cached=bad_fg_cached):
                    state["fg_cached_tokens"] = bad_fg_cached
                    neg_fg = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["stream_contract", "tool_and_grammar", "concurrent_queue_and_cancel", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg_fg["scenarios"]["cancel_and_slot_hygiene"]["status"], "fail")
                    self.assertIn("recovery shared prefix", neg_fg["scenarios"]["cancel_and_slot_hygiene"]["error"])
            state["fg_cached_tokens"] = 380

            # F5 negative: unavailable/disabled drafter (missing timings.draft_n) must fail mtp_multiturn.
            state["draft_mode"] = "none"
            neg_mtp = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["stream_contract", "tool_and_grammar", "prefix_cache_multiturn", "cancel_and_slot_hygiene", "concurrent_queue_and_cancel", "long_prompt"], run_mtp=True, run_vision=False)
            )
            self.assertEqual(neg_mtp["scenarios"]["mtp_multiturn"]["status"], "fail")
            self.assertIn("timings.draft_n", neg_mtp["scenarios"]["mtp_multiturn"]["error"])
            state["draft_mode"] = "ok"

            # F7 negatives: duplicate ALPHA id/payload, swapped A/B, and misrouted peer (abort id / abort tokens / both).
            for im in ("duplicate_alpha", "swapped_ab", "peer_gets_abort_both", "peer_gets_abort_id", "peer_gets_abort_tokens"):
                with self.subTest(isolation_mode=im):
                    state["isolation_mode"] = im
                    neg_iso = verify_local._run_e2e_session(
                        dict(cfg, skip_scenarios=["stream_contract", "tool_and_grammar", "prefix_cache_multiturn", "cancel_and_slot_hygiene", "long_prompt"], run_mtp=False, run_vision=False)
                    )
                    self.assertEqual(neg_iso["scenarios"]["concurrent_queue_and_cancel"]["status"], "fail")
            state["isolation_mode"] = "ok"

            # F8 negative 1: active stream finishes with finish_reason + [DONE] before peer arrives.
            state["cancel_mode"] = "finish_early"
            neg_fin = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["stream_contract", "tool_and_grammar", "prefix_cache_multiturn", "cancel_and_slot_hygiene", "long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_fin["scenarios"]["concurrent_queue_and_cancel"]["status"], "fail")
            self.assertIn("before peer submission", neg_fin["scenarios"]["concurrent_queue_and_cancel"]["error"])
            state["cancel_mode"] = "ok"

            # F8 negative 2: peer POST is held until after the active stream closes its socket -> must fail ordering.
            first_cancel_closed.clear()
            state["track_cancel_close"] = True
            orig_sse = verify_local._http_post_sse

            def delayed_peer_sse(base_url, path, body, timeout, *, on_request_sent=None):
                if on_request_sent is not None:
                    first_cancel_closed.wait(timeout=2.0)
                return orig_sse(base_url, path, body, timeout, on_request_sent=on_request_sent)

            verify_local._http_post_sse = delayed_peer_sse
            try:
                neg_ord = verify_local._run_e2e_session(
                    dict(cfg, skip_scenarios=["stream_contract", "tool_and_grammar", "prefix_cache_multiturn", "cancel_and_slot_hygiene", "long_prompt"], run_mtp=False, run_vision=False)
                )
            finally:
                verify_local._http_post_sse = orig_sse
                state["track_cancel_close"] = False
            self.assertEqual(neg_ord["scenarios"]["concurrent_queue_and_cancel"]["status"], "fail")
            self.assertIn("ordering failed", neg_ord["scenarios"]["concurrent_queue_and_cancel"]["error"])

            # Concurrency negative: SSE error on concurrent stream fails concurrent_queue_and_cancel.
            state["stream_mode"] = "sse_error"
            neg_conc = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["stream_contract", "tool_and_grammar", "prefix_cache_multiturn", "cancel_and_slot_hygiene", "long_prompt"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg_conc["scenarios"]["concurrent_queue_and_cancel"]["status"], "fail")
            state["stream_mode"] = "ok"

            # Negative check: zero cached_tokens on turn 2 must fail prefix_cache_multiturn.
            state["cached_tokens_turn2"] = 0
            neg1 = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["long_prompt", "concurrent_queue_and_cancel"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg1["scenarios"]["prefix_cache_multiturn"]["status"], "fail")
            state["cached_tokens_turn2"] = 420

            # Negative check: 36K tier rendering below 32769 tokens must fail long_prompt.
            state["long_token_count"] = 24000
            neg2 = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["concurrent_queue_and_cancel"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg2["scenarios"]["long_prompt"]["status"], "fail")
            self.assertIn("below required floor 32769", neg2["scenarios"]["long_prompt"]["error"])

            # Negative check: n_ctx smaller than rendered prompt must fail explicitly.
            state["long_token_count"] = 35000
            state["n_ctx"] = 32768
            neg3 = verify_local._run_e2e_session(
                dict(cfg, skip_scenarios=["concurrent_queue_and_cancel"], run_mtp=False, run_vision=False)
            )
            self.assertEqual(neg3["scenarios"]["long_prompt"]["status"], "fail")
            self.assertIn("cannot hold", neg3["scenarios"]["long_prompt"]["error"])
        finally:
            cancel_release.set()
            srv.shutdown()
            srv.server_close()

    def test_concurrent_cancel_id_consistency_and_buffered_completion_regressions(self):
        """Regression tests for F7 (ID transitions before/after peer) and F8 (buffered vs. fast live streams)."""
        state = {
            "mode": "fast_live_3ms",
            "n_events": 512,
            "req_seq": 0,
            "aborted_emitted": 0,
        }
        lock = threading.Lock()
        peer_arrived = threading.Event()
        abort_disconnected = threading.Event()
        post_peer_leaked = threading.Event()
        precomplete_done = threading.Event()
        stop_all = threading.Event()

        def _tok(msgs):
            toks = [1]
            for m in msgs or []:
                for w in str(m.get("content", "")).split():
                    toks.append(100 + (sum(ord(ch) for ch in w) % 9000))
                toks.append(9)
            return toks

        class ChunkedHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                return

            def _json(self, obj):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = req.get("messages") or []
                if self.path == "/apply-template":
                    self._json({"tokens": _tok(msgs)})
                    return
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                with lock:
                    state["req_seq"] += 1
                    cid = f"cmpl-r-{state['req_seq']}"
                pt = len(_tok(msgs))
                last_text = str(msgs[-1].get("content", "")) if msgs else ""
                is_cancel = bool(req.get("ignore_eos"))
                is_peer = "concurrent peer recovery" in last_text

                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_sse(raw):
                    b = raw if isinstance(raw, bytes) else f"data: {json.dumps(raw)}\n\n".encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()

                def end_chunked():
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()

                mode = state["mode"]
                try:
                    if is_cancel:
                        if mode == "role_id_change":
                            send_sse({"id": "cmpl-role-a", "choices": [{"delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
                            send_sse({"id": "cmpl-content-b", "choices": [{"delta": {"content": "hi"}, "finish_reason": None}]})
                            stop_all.wait(0.5)
                            return
                        if mode == "post_peer_id_leak":
                            send_sse({"id": cid, "choices": [{"delta": {"content": "hi"}, "finish_reason": None}]})
                            peer_arrived.wait(2.0)
                            send_sse({"id": "cmpl-leaked-peer", "choices": [{"delta": {"content": "peer-leak"}, "finish_reason": None}]})
                            post_peer_leaked.set()
                            stop_all.wait(0.5)
                            return
                        if mode == "precompleted":
                            for i in range(state["n_events"]):
                                send_sse({"id": cid, "choices": [{"delta": {"content": f"t{i}"}, "finish_reason": None}]})
                            send_sse({"id": cid, "choices": [{"delta": {}, "finish_reason": "stop"}]})
                            send_sse(b"data: [DONE]\n\n")
                            end_chunked()
                            precomplete_done.set()
                            return
                        if mode == "fast_live_3ms":
                            # Fast live stream emitting every 3 ms; stops as soon as client disconnects.
                            for i in range(512):
                                send_sse({"id": cid, "choices": [{"delta": {"content": f"t{i}"}, "finish_reason": None}]})
                                state["aborted_emitted"] = i + 1
                                if stop_all.wait(0.003):
                                    break
                            return
                    if is_peer:
                        peer_arrived.set()
                        if mode == "fast_live_3ms":
                            # Single-slot behavior: queued peer waits until the canceled stream disconnects.
                            abort_disconnected.wait(2.0)
                        elif mode == "post_peer_id_leak":
                            cid = "cmpl-leaked-peer"
                    send_sse({"id": cid, "choices": [{"delta": {"content": "ok"}, "finish_reason": None}]})
                    send_sse({"id": cid, "choices": [{"delta": {}, "finish_reason": "stop"}]})
                    if (req.get("stream_options") or {}).get("include_usage"):
                        send_sse({"id": cid, "choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": 2, "total_tokens": pt + 2}})
                    send_sse(b"data: [DONE]\n\n")
                    end_chunked()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    if is_cancel:
                        abort_disconnected.set()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ChunkedHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            _, short_text, _ = verify_local.resolve_prompt("512")
            base_cfg = {
                "base_url": url,
                "short_prompt_text": short_text,
                "e2e_output_tokens": 2,
                "timeout": 10,
                "cancel_order_timeout_s": 2.0,
            }

            # 1. Fast live stream (3 ms/tok, 512 tokens) + single-slot queued peer MUST PASS and abort early.
            state["mode"] = "fast_live_3ms"
            state["aborted_emitted"] = 0
            peer_arrived.clear()
            abort_disconnected.clear()
            res_fast = verify_local._e2e_concurrent_queue_and_cancel(base_cfg)
            self.assertNotEqual(res_fast["aborted_id"], res_fast["peer_id"])
            self.assertLess(state["aborted_emitted"], 100)

            # 2. F7 regression A: ID changes between initial role chunk and first content chunk -> FAIL.
            state["mode"] = "role_id_change"
            with self.assertRaises(RuntimeError) as ctx_role:
                verify_local._e2e_concurrent_queue_and_cancel(base_cfg)
            self.assertIn("changed completion id mid-stream", str(ctx_role.exception))

            # 3. F7 regression B: canceled stream receives a delta with peer's ID after peer submission -> FAIL.
            state["mode"] = "post_peer_id_leak"
            peer_arrived.clear()
            post_peer_leaked.clear()
            orig_sse = verify_local._http_post_sse

            def peer_wait_leak(base_url, path, body, timeout, *, on_request_sent=None):
                def _signal_after_leak():
                    post_peer_leaked.wait(2.0)
                    time.sleep(0.01)
                    if on_request_sent is not None:
                        on_request_sent()
                return orig_sse(
                    base_url, path, body, timeout,
                    on_request_sent=_signal_after_leak if on_request_sent is not None else None,
                )

            verify_local._http_post_sse = peer_wait_leak
            try:
                with self.assertRaises(RuntimeError) as ctx_leak:
                    verify_local._e2e_concurrent_queue_and_cancel(base_cfg)
                self.assertIn("changed completion id mid-stream", str(ctx_leak.exception))
            finally:
                verify_local._http_post_sse = orig_sse

            # 4. F8 regression: stream pre-completes with 9, 16, or 512 events + [DONE] before peer POST -> FAIL.
            state["mode"] = "precompleted"
            for n_ev in (9, 16, 512):
                with self.subTest(precompleted_events=n_ev):
                    state["n_events"] = n_ev
                    precomplete_done.clear()

                    def peer_after_precomplete(base_url, path, body, timeout, *, on_request_sent=None):
                        if on_request_sent is not None:
                            precomplete_done.wait(2.0)
                            time.sleep(0.02)
                        return orig_sse(base_url, path, body, timeout, on_request_sent=on_request_sent)

                    verify_local._http_post_sse = peer_after_precomplete
                    try:
                        with self.assertRaises(RuntimeError) as ctx_pre:
                            verify_local._e2e_concurrent_queue_and_cancel(base_cfg)
                        self.assertIn("before peer submission", str(ctx_pre.exception))
                    finally:
                        verify_local._http_post_sse = orig_sse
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
