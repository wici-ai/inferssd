#!/usr/bin/env python3
"""Unit tests for scripts/dev/compare-local.py."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest

spec = importlib.util.spec_from_file_location("compare_local", Path(__file__).resolve().parents[1] / "dev" / "compare-local.py")
compare_local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_local)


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

    env = {"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "t@example.com",
           "PATH": "/usr/bin:/bin:/opt/homebrew/bin"}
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


class CompareLocalTests(unittest.TestCase):
    def test_fixed_prompts_verify_sha256_and_numeric_context_sizing(self):
        for tier in ("512", "4096"):
            path, text, digest = compare_local.resolve_prompt(tier)
            self.assertTrue(path.is_file())
            self.assertTrue(len(text) > 100)
            self.assertEqual(digest, compare_local.PROMPTS[tier][1])
        _, text512, _ = compare_local.resolve_prompt("512")
        _, text4096, _ = compare_local.resolve_prompt("4096")
        self.assertEqual(compare_local.numeric_context_for("512", text512, 32), 4096)
        # 4K prompt (~4147 tokens on Qwen2 before templating) + 256 outputs must exceed 4096.
        ctx4k = compare_local.numeric_context_for("4096", text4096, 256)
        self.assertGreaterEqual(ctx4k, 8192)
        self.assertEqual(compare_local.numeric_context_for("4096", text4096, 256, explicit=16384), 16384)

    def test_validate_context_rejects_insufficient_n_ctx(self):
        props = {"default_generation_settings": {"n_ctx": 4096}}
        with self.assertRaises(ValueError):
            compare_local.validate_context(list(range(4100)), props, 256)
        self.assertEqual(compare_local.validate_context(list(range(100)), props, 32), 4096)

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
            c = compare_local.parse_counters(ev_path)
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
            lc = compare_local.parse_log_counters(log_path)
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

        d1 = compare_local.extract_launch_decisions(base_strat)
        d2 = compare_local.extract_launch_decisions(same_decision_new_notes)
        d3 = compare_local.extract_launch_decisions(changed_threads)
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
        h1 = compare_local.hashlib.sha256(json.dumps(d1, sort_keys=True).encode()).hexdigest()
        h3 = compare_local.hashlib.sha256(json.dumps(d3, sort_keys=True).encode()).hexdigest()
        base_run = {"cold_page_cache": True, "load_s": 10.0, "request": req, "counters": counters,
                    "launch_sha256": h1, "launch_strategy": d1, "settings_ssd_sha256": "s1", "settings_ssd": "a=1"}
        notes_only_run = dict(base_run)
        changed_run = dict(base_run, launch_sha256=h3, launch_strategy=d3)

        self.assertTrue(compare_local.compare_runs(base_run, notes_only_run)["launch_equal"])
        cmp = compare_local.compare_runs(base_run, changed_run)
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

        # Mismatched prompt IDs must surface an error even if output_sha256 matches.
        cmp_prompt = compare_local.compare_runs(run_a, run_b_prompt)
        self.assertIn("error", cmp_prompt)
        self.assertFalse(cmp_prompt["same_prompt"])

        # Missing probability stream must error cleanly (never raise IndexError).
        cmp_probs = compare_local.compare_runs(run_a, run_b_probs)
        self.assertIn("error", cmp_probs)
        self.assertEqual(compare_local.first_difference(good_req, missing_probs_req), 0)

        # Missing telemetry/launch receipts must NEVER report routes_equal or launch_equal as True.
        cmp_missing = compare_local.compare_runs(run_a, dict(run_a))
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
            res = compare_local._send_request(url, "hello", 1, timeout=10)
            self.assertEqual(res["tokens"], [42])
            self.assertEqual(len(res["probs"]), 1)
            self.assertEqual(res["prompt_ms"], 12.5)

            for bad in ("no_final", "truncated", "no_probs"):
                with self.subTest(bad=bad):
                    mode["kind"] = bad
                    with self.assertRaises(ValueError):
                        compare_local._send_request(url, "hello", 1, timeout=10)
        finally:
            srv.shutdown()
            srv.server_close()

    @unittest.skipIf(sys.platform == "win32", "shell stub server binary requires POSIX")
    def test_prepare_side_resources_uses_each_sides_own_source_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_build, b_fw = _make_fake_repo(root / "base-repo", "base commit", "base-template")
            c_build, c_fw = _make_fake_repo(root / "cand-repo", "cand commit", "cand-template")

            # The default CLI uses the same framework for both builds.
            b_res, b_err = compare_local.prepare_side_resources(b_build, c_fw, root / "out-base")
            c_res, c_err = compare_local.prepare_side_resources(c_build, c_fw, root / "out-cand")
            self.assertIsNone(b_err)
            self.assertIsNone(c_err)

            b_doc = json.loads(b_res.read_text(encoding="utf-8"))
            c_doc = json.loads(c_res.read_text(encoding="utf-8"))
            self.assertNotEqual(b_doc["revision"], c_doc["revision"])
            self.assertIn("base-repo", b_doc["templates"]["dsv"])
            self.assertIn("cand-repo", c_doc["templates"]["dsv"])

            # With cmake -S engine, CMAKE_HOME_DIRECTORY is the engine itself.
            (b_build / "CMakeCache.txt").write_text(
                f"CMAKE_HOME_DIRECTORY:INTERNAL={b_build.parent / 'engine'}\nGGML_CUDA:BOOL=OFF\n",
                encoding="utf-8",
            )
            direct_res, direct_err = compare_local.prepare_side_resources(b_build, c_fw, root / "out-direct")
            self.assertIsNone(direct_err)
            direct_doc = json.loads(direct_res.read_text(encoding="utf-8"))
            self.assertEqual(direct_doc["revision"], b_doc["revision"])
            self.assertEqual(direct_doc["templates"], b_doc["templates"])

            # Explicit --base-resources overrides generation directly.
            exp_res, exp_err = compare_local.prepare_side_resources(
                c_build, c_fw, root / "out-explicit", explicit_resources=b_res
            )
            self.assertIsNone(exp_err)
            self.assertEqual(exp_res, b_res.resolve())

            # Inference from --base-framework works even when CMakeCache.txt lacks CMAKE_HOME_DIRECTORY.
            (b_build / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=OFF\n", encoding="utf-8")
            fw_res, fw_err = compare_local.prepare_side_resources(b_build, b_fw, root / "out-from-fw")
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
                machine = compare_local.ROOT / "framework" / "tests" / "fixtures" / "machine" / fixture_name
                dsv_tpl = compare_local.ROOT / "engine" / "models" / "templates" / "deepseek-ai-DeepSeek-V4.1.jinja"
                muse_tpl = compare_local.ROOT / "engine" / "models" / "templates" / "muse-spark.jinja"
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
                report = compare_local.run_one(
                    "base",
                    "numeric",
                    build_dir=root,
                    framework_src=compare_local.ROOT / "framework" / "src",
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
                cmp = compare_local.compare_runs(report, report)
                self.assertIn("error", cmp)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
